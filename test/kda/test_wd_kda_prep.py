"""Warpdrive KDA prep (``kda_prep``) against its record formulas evaluated in torch.

Runs on the ``[linear]`` CuTeDSL floor.
"""

from __future__ import annotations

import math
from unittest.mock import Mock

import pytest
import torch

from attn_gym._backends.arch import cuda_runs_sm100_kernels
from attn_gym.testing.kda import assert_matches_low_precision_reference

pytestmark = pytest.mark.skipif(
    not cuda_runs_sm100_kernels(),
    reason="the warpdrive KDA prep requires an SM100-family GPU",
)

B_T = 16


def _inputs(lens, heads, q_heads, key_heads, d, dtype, gate_dtype, beta_dtype, seed=0):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    tokens = sum(lens)

    def normal(*shape):
        return torch.randn(*shape, device="cuda", generator=gen)

    q = torch.nn.functional.normalize(normal(tokens, q_heads, d), dim=-1).to(dtype)
    k = torch.nn.functional.normalize(normal(tokens, key_heads, d), dim=-1).to(dtype)
    gate = (-0.3 * torch.rand(tokens, heads, d, device="cuda", generator=gen)).to(gate_dtype)
    beta = torch.rand(tokens, heads, device="cuda", generator=gen).to(beta_dtype)
    cu = torch.tensor([0, *torch.tensor(lens).cumsum(0).tolist()], dtype=torch.int32).cuda()
    return q, k, gate, beta, cu


def _run(q, k, gate, beta, cu, intra_chunk_dtypes="tf32"):
    from attn_gym.linear._delta_rule.warpdrive import kda_prep

    return kda_prep.kda_prep(q, k, gate, beta, cu, intra_chunk_dtypes=intra_chunk_dtypes)


def _chunks(x, rows, heads):
    """``x [T, h, ...]`` gathered per valid row-table entry as ``[R, heads, 16, ...]`` (heads
    expanded from ``h``), zero past each sequence end."""
    chunk, _, start, end = rows.long().unbind(1)
    tok = start[:, None] + chunk[:, None] * B_T + torch.arange(B_T, device=x.device)
    valid = tok < end[:, None]
    g = x[tok.clamp(max=x.shape[0] - 1)].double()
    g = g.repeat_interleave(heads // x.shape[1], dim=2)
    g = torch.where(valid.view(*valid.shape, *([1] * (g.dim() - 2))), g, 0.0)
    return g.transpose(1, 2)  # [R, heads, 16, ...]


def _tf32(x):
    """``x`` rounded to tf32 (nearest, ties away from zero) as fp64."""
    bits = x.float().view(torch.int32)
    return ((bits + 0x1000) & ~0x1FFF).view(torch.float32).double()


def _reference(q, k, gate, beta, rows, round_dtype=None, a_dtype=None, tf32_decay=False):
    """Compute the prep records in FP64. For a rounding-aware comparison, ``round_dtype``
    models 16-bit stores, ``tf32_decay`` rounds the KK/A inputs to TF32, and ``a_dtype``
    sets the operands of the final ``a`` product."""

    def rnd(x, dtype=round_dtype):
        if isinstance(dtype, str):  # "tf32"
            return _tf32(x)
        return x if dtype is None else x.to(dtype).double()

    rnd_decay = _tf32 if round_dtype is not None and tf32_decay else rnd

    heads = gate.shape[1]
    qc, kc = _chunks(q, rows, heads), _chunks(k, rows, heads)
    g = torch.cumsum(_chunks(gate, rows, heads) / math.log(2), dim=2)
    b = _chunks(beta[..., None], rows, heads)[..., 0]  # [R, H, 16]
    k_decay = kc * torch.exp2(g)
    q_decay = qc * torch.exp2(g)
    k_inv = rnd_decay(kc * torch.exp2(-g))
    k_restore = rnd(kc * torch.exp2(g[:, :, -1:] - g))
    eye = torch.eye(B_T, dtype=torch.float64, device=q.device)
    lower = torch.tril(torch.ones(B_T, B_T, dtype=torch.float64, device=q.device))
    kk = rnd_decay(k_decay) @ k_inv.transpose(-1, -2)
    L = b[..., :, None] * kk * (lower - eye)
    inv_beta = torch.linalg.inv(eye + L) * b[..., None, :]
    a_left = (rnd_decay(q_decay) @ k_inv.transpose(-1, -2)) * lower
    return {
        "k_decay": rnd(k_decay),
        "q_decay": rnd(q_decay),
        "t": rnd(inv_beta).transpose(-1, -2) @ k_restore,
        "a": rnd(a_left, a_dtype) @ rnd(inv_beta, a_dtype),
        "diag": torch.exp2(g[:, :, -1]),
    }


def _decode(out, a_dtype):
    """Decode valid prep records. The ``a`` tile is K-major for TF32 or 32-byte swizzled
    for 16-bit operands."""
    rows = out["rows"][: int(out["row_count"][0])]
    tile_row = (rows[:, 2] // B_T + rows[:, 1] + rows[:, 0]).long()
    rec = {name: out[name][tile_row] for name in ("k_decay", "q_decay", "t", "diag")}
    row = torch.arange(B_T)[:, None]
    col = torch.arange(B_T)[None, :]
    swz = ((col // 8) ^ ((row >> 2) & 1)) * 8 + col % 8
    if a_dtype == "tf32":
        flat = out["a"][tile_row].view(torch.float32)  # [R, H, 256] K-major words
        index = 4 * (row % 8) + 128 * (row // 8) + col % 4 + 32 * (col // 4)
    else:
        flat = out["a"][tile_row].view(a_dtype)  # [R, H, 256] 16-bit SW32 image
        index = row * B_T + swz
    rec["a"] = flat[..., index.flatten().cuda()].unflatten(-1, (B_T, B_T))
    return rows, rec


CASES = {
    # Partial, exact and one-past chunks around B_T = 16.
    "boundaries": ((1, 15, 16, 17, 63, 64, 65, 129), 4, 4, 4, 128, torch.bfloat16, "f32"),
    # Grouped q and k heads, fp16.
    "fp16-gqa": ((300, 77), 8, 4, 2, 128, torch.float16, "f32"),
    # d = 64: one key box, 16 channels per warp.
    "d64": ((500, 31), 4, 4, 4, 64, torch.bfloat16, "f32"),
    # 16-bit gate and beta (the gate exchanges through its own fp32 tile).
    "bf16-gate-beta": ((200, 9), 2, 2, 2, 128, torch.bfloat16, "io"),
    "fp16-gate-beta": ((300, 5), 4, 4, 4, 128, torch.float16, "io"),
    # Several items per CTA: the two-stage raw ring wraps its stages and phases.
    "ring-wrap": ((6000, 3000) + (7,) * 40, 4, 4, 1, 128, torch.bfloat16, "f32"),
}


@pytest.mark.parametrize("intra_chunk_dtypes", ["tf32", "tf32+bf16", "bf16"])
@pytest.mark.parametrize("case", CASES, ids=list(CASES))
def test_kda_prep_matches_reference(case, intra_chunk_dtypes):
    lens, heads, q_heads, key_heads, d, dtype, aux = CASES[case]
    if dtype == torch.float16:
        if intra_chunk_dtypes != "tf32":
            pytest.skip("fp16 operands have one precision")
        intra_chunk_dtypes = "tf32+fp16"
    aux_dtype = torch.float32 if aux == "f32" else dtype
    q, k, gate, beta, cu = _inputs(lens, heads, q_heads, key_heads, d, dtype, aux_dtype, aux_dtype)
    out = _run(q, k, gate, beta, cu, intra_chunk_dtypes)
    # The dtype of the ``a`` record and of its product's operands.
    a_dtype = "tf32" if intra_chunk_dtypes == "tf32" else dtype
    rows, rec = _decode(out, a_dtype)
    hi = _reference(q, k, gate, beta, rows)
    tf32_decay = intra_chunk_dtypes.startswith("tf32")
    lo = _reference(q, k, gate, beta, rows, round_dtype=dtype, a_dtype=a_dtype, tf32_decay=tf32_decay)
    for name in ("k_decay", "q_decay", "t", "a", "diag"):
        assert_matches_low_precision_reference(rec[name], hi[name], lo[name], name, source_dtype=dtype)


def test_kda_prep_fp16_matches_reference_where_the_inverse_decay_overflows_fp16():
    """At a uniform gate of -2 the in-chunk inverse decay reaches exp(32), past the FP16 maximum
    65504: the records stay finite and match the tf32-operand reference."""
    f32 = torch.float32
    q, k, gate, beta, cu = _inputs((300, 77), 4, 4, 4, 128, torch.float16, f32, f32)
    gate.fill_(-2.0)
    out = _run(q, k, gate, beta, cu)
    rows, rec = _decode(out, torch.float16)
    hi = _reference(q, k, gate, beta, rows)
    lo = _reference(q, k, gate, beta, rows, round_dtype=torch.float16, tf32_decay=True)
    for name in ("t", "a"):
        assert torch.isfinite(lo[name]).all(), name
        assert_matches_low_precision_reference(rec[name], hi[name], lo[name], name, source_dtype=torch.float16)


def test_kda_prep_ignores_the_next_sequence_past_a_ragged_tail():
    """Non-finite values in the next sequence must not reach a ragged sequence's records: its
    loads stop at its end."""
    q, k, gate, beta, cu = _inputs((37, 100), 4, 4, 4, 128, torch.bfloat16, torch.float32, torch.float32)
    clean = _run(q, k, gate, beta, cu)
    for t in (q, k, gate, beta):
        t[37:] = float("nan")
    poisoned = _run(q, k, gate, beta, cu)
    rows = 37 // B_T + 1  # the first sequence's record rows
    for name in ("k_decay", "q_decay", "t", "a", "diag"):
        assert torch.equal(poisoned[name][:rows], clean[name][:rows]), name


def test_warm_kda_prep_skips_canonical_keys(monkeypatch):
    from attn_gym.warpdrive import kernel
    from attn_gym.warpdrive.cache import jit

    inputs = _inputs((64,), 2, 2, 2, 128, torch.bfloat16, torch.float32, torch.float32)
    _run(*inputs)
    fallbacks = Mock(wraps=kernel.canonical_key), Mock(wraps=jit._make_runtime_key)
    monkeypatch.setattr(kernel, "canonical_key", fallbacks[0])
    monkeypatch.setattr(jit, "_make_runtime_key", fallbacks[1])
    _run(*inputs)
    assert [fallback.call_count for fallback in fallbacks] == [0, 0]


def test_kda_prep_reuses_one_compile_across_runtime_shapes():
    """Tokens, sequence count, head counts and record rows stay runtime values."""
    from attn_gym.linear._delta_rule.warpdrive import kda_prep

    shapes = [
        ((100,), 2, 2, 1),
        ((64, 64, 1), 6, 3, 3),
        ((5000, 1, 17), 16, 16, 16),
        ((16,) * 20, 1, 1, 1),
    ]
    kda_prep.compile_kda_prep.cache_clear()
    for lens, heads, q_heads, key_heads in shapes:
        f32 = torch.float32
        _run(*_inputs(lens, heads, q_heads, key_heads, 128, torch.bfloat16, f32, f32))
    info = kda_prep.compile_kda_prep.cache_info()
    assert info.currsize == 1, info
    assert info.hits + info.misses == len(shapes), info
