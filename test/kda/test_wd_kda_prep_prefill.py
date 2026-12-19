"""Warpdrive prep-fed KDA prefill (``kda_prep_prefill``) against the fp64 recurrent oracle.

The prep records are built here in torch from the upstream ``kda_prep_f16`` definitions, so the
test needs no prep kernel. Runs on the ``[linear]`` CuTeDSL floor.
"""

from __future__ import annotations

import math

import pytest
import torch

from attn_gym._backends.arch import cuda_runs_sm100_kernels
from attn_gym.testing.kda import assert_kda_prefill_matches_reference, make_kda_prefill_inputs

pytestmark = pytest.mark.skipif(
    not cuda_runs_sm100_kernels(),
    reason="the warpdrive KDA prep prefill requires an SM100-family GPU",
)

B_T = 16


def _swizzle32(rows, cols):
    """Element offset of ``(row, col)`` in a 32-byte swizzled 16 x 16 16-bit tile."""
    return rows * B_T + ((cols // 8) ^ ((rows >> 2) & 1)) * 8 + cols % 8


def _records(q, k, gate, beta, cu, intra_chunk_dtypes="tf32"):
    """``(k_decay, q_decay, t, a, diag)`` of ``kda_prep_f16`` in fp32 math, rows past a sequence
    end zero (sequence ``b`` chunk ``j`` at row ``cu[b] // 16 + b + j``); ``a`` is a K-major tf32
    tile under ``intra_chunk_dtypes="tf32"`` and an io-dtype SW32 tile otherwise (``kda_prep``'s
    option)."""
    dtype, heads, d = q.dtype, gate.shape[1], q.shape[-1]
    tf32 = intra_chunk_dtypes == "tf32" and dtype != torch.float16  # fp16 io: fp16 records
    a_dtype = torch.float32 if tf32 else dtype
    k = k.repeat_interleave(heads // k.shape[1], dim=1)
    num_seqs = cu.shape[0] - 1
    rows = q.shape[0] // B_T + num_seqs
    out = [torch.zeros(rows, heads, B_T, d, dtype=dtype, device="cuda") for _ in range(3)]
    a_tiles = torch.zeros(rows, heads, B_T * B_T, dtype=a_dtype, device="cuda")
    diag = torch.zeros(rows, heads, d, device="cuda")
    r, c = torch.meshgrid(torch.arange(B_T), torch.arange(B_T), indexing="ij")
    if tf32:  # kda_common.tf32_k_major_tile
        a_index = (4 * (r % 8) + 128 * (r // 8) + c % 4 + 32 * (c // 4)).flatten().cuda()
    else:
        a_index = _swizzle32(r, c).flatten().cuda()
    eye = torch.eye(B_T, device="cuda")
    for b in range(num_seqs):
        start, end = int(cu[b]), int(cu[b + 1])
        chunks = math.ceil((end - start) / B_T)
        if not chunks:
            continue
        pad = chunks * B_T - (end - start)

        def chunked(x, s=start, e=end, p=pad, n=chunks):
            x = torch.nn.functional.pad(x[s:e].float(), (0, 0) * (x.dim() - 1) + (0, p))
            return x.reshape(n, B_T, *x.shape[1:]).transpose(1, 2)  # (chunk, head, t, ...)

        qc, kc, gc, bc = chunked(q), chunked(k), chunked(gate), chunked(beta)
        g = torch.cumsum(gc * math.log2(math.e), dim=2)
        k_decay = kc * torch.exp2(g)
        k_inv = kc * torch.exp2(-g)
        k_restore = kc * torch.exp2(g[:, :, -1:] - g)
        lower = torch.tril(k_decay @ k_inv.transpose(-1, -2), -1) * bc[..., None]
        inv_beta = torch.linalg.inv(eye + lower) * bc[..., None, :]
        a_full = torch.tril(qc * torch.exp2(g) @ k_inv.transpose(-1, -2)) @ inv_beta
        row0 = start // B_T + b
        rows_b = slice(row0, row0 + chunks)
        out[0][rows_b] = k_decay.to(dtype)
        out[1][rows_b] = (qc * torch.exp2(g)).to(dtype)
        out[2][rows_b] = (inv_beta.transpose(-1, -2) @ k_restore).to(dtype)
        a_flat = a_full.flatten(-2)
        if tf32:  # nearest, ties away (the kernel's tf32_round)
            a_flat = ((a_flat.view(torch.int32) + 0x1000) & ~0x1FFF).view(torch.float32)
        a_tiles[rows_b, :, a_index] = a_flat.to(a_dtype)
        diag[rows_b] = torch.exp2(g[:, :, -1])
    return (*out, a_tiles.view(torch.int32), diag)


def _run(v, records, cu, scale, state=None, final=False, intra_chunk_dtypes="tf32"):
    from attn_gym.linear._delta_rule.warpdrive import kda_prep_prefill

    return kda_prep_prefill.kda_prep_prefill(
        v,
        *records,
        cu,
        scale=scale,
        initial_state=state,
        output_final_state=final,
        intra_chunk_dtypes=intra_chunk_dtypes,
    )


@pytest.mark.parametrize(
    ("lens", "heads", "key_heads", "d", "dtype", "state_dtype"),
    [
        # Partial, exact and one-past chunks around B_T = 16 and the 8-stage raw ring.
        ((1, 15, 16, 17, 63, 64, 65, 129), 4, 4, 128, torch.bfloat16, None),
        # Grouped keys, fp16, carried fp32 state in and out.
        ((300, 77), 8, 2, 128, torch.float16, torch.float32),
        # d_k = 64 with row-wise BF16 and coalesced FP32 seeds.
        ((500, 31), 4, 4, 64, torch.bfloat16, torch.bfloat16),
        ((1, 17), 2, 2, 64, torch.bfloat16, torch.float32),
        # Many chunks per CTA: every ring wraps its stages and phases; more items than CTAs.
        ((3000, 1000) + (7,) * 40, 2, 1, 128, torch.bfloat16, torch.float32),
    ],
    ids=["boundaries", "fp16-gqa-state", "d64-bf16-state", "d64-fp32-state", "ring-wrap"],
)
@pytest.mark.parametrize("operands", ["tf32", "bf16"])
def test_kda_prep_prefill_matches_reference(lens, heads, key_heads, d, dtype, state_dtype, operands):
    if dtype == torch.float16:
        if operands == "bf16":
            pytest.skip("fp16 operands have one precision")
        operands = "tf32+fp16"
    inputs = make_kda_prefill_inputs(lens, heads, key_heads, d, dtype, value_dim=128)
    q, k, v, gate, beta, cu = inputs
    state = None
    if state_dtype is not None:
        gen = torch.Generator(device="cuda").manual_seed(7)
        state = 0.1 * torch.randn(len(lens), heads, 128, d, device="cuda", generator=gen)
        state = state.to(state_dtype)
    records = _records(q, k, gate, beta, cu, operands)
    scale = d**-0.5
    o, final = _run(v, records, cu, scale, state, state is not None, operands)
    assert_kda_prefill_matches_reference(o, final, inputs, state, scale=scale, output_final_state=state is not None)


@pytest.mark.parametrize("with_state", [False, True], ids=["fresh", "seeded"])
def test_kda_prep_prefill_reuses_ctas_across_empty_and_unseeded_items(with_state):
    """More items than CTAs with empty sequences between them: each CTA runs several items, so
    an unseeded item starts while its predecessor's last O GEMM may still read the U operand,
    and empty items must leave every barrier phase untouched; final states come out with and
    without a seed (empty sequences pass theirs through)."""
    lens = (0, 50, 0, 33, 16, 0, 200, 1, 0, 17) * 2
    heads = 8
    inputs = make_kda_prefill_inputs(lens, heads, heads, 128, torch.bfloat16, seed=3)
    q, k, v, gate, beta, cu = inputs
    state = None
    if with_state:
        gen = torch.Generator(device="cuda").manual_seed(9)
        state = 0.1 * torch.randn(len(lens), heads, 128, 128, device="cuda", generator=gen)
    scale = q.shape[-1] ** -0.5
    o, final = _run(v, _records(q, k, gate, beta, cu), cu, scale, state, final=True)
    assert_kda_prefill_matches_reference(o, final, inputs, state, scale=scale, output_final_state=True)


def test_kda_prep_prefill_ignores_the_next_sequence_past_a_ragged_tail():
    """Non-finite V in the next sequence must not reach a ragged sequence: its loads stop at
    its end."""
    q, k, v, gate, beta, cu = make_kda_prefill_inputs((37, 100), 4, 4, 128, torch.bfloat16)
    records = _records(q, k, gate, beta, cu)
    clean, _ = _run(v, records, cu, 128**-0.5)
    v[37:] = float("nan")
    poisoned, _ = _run(v, records, cu, 128**-0.5)
    assert torch.equal(poisoned[:37], clean[:37])


def test_kda_prep_prefill_reuses_one_compile_across_runtime_shapes():
    """Tokens, sequence count, head counts, record rows and work rows stay runtime values."""
    from attn_gym.linear._delta_rule.warpdrive import kda_prep_prefill

    shapes = [((100,), 2, 1), ((64, 64, 1), 6, 3), ((5000, 1, 17), 16, 16), ((16,) * 20, 1, 1)]
    kda_prep_prefill.compile_kda_prep_prefill.cache_clear()
    for lens, heads, key_heads in shapes:
        q, k, v, gate, beta, cu = make_kda_prefill_inputs(lens, heads, key_heads, 128, torch.bfloat16)
        _run(v, _records(q, k, gate, beta, cu), cu, 128**-0.5)
    info = kda_prep_prefill.compile_kda_prep_prefill.cache_info()
    assert info.currsize == 1, info
    assert info.hits + info.misses == len(shapes), info
