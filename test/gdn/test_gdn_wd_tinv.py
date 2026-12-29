"""Warpdrive GDN T pass (``gdn_tinv``) against an fp64 chunk-inverse reference.

Runs on the ``[linear]`` CuTeDSL floor.
"""

from __future__ import annotations

import pytest
import torch
from gdn_kernel_inputs import chunk_inverses

from attn_gym._backends.arch import cuda_runs_sm100_kernels
from attn_gym.testing import cumulative_sequence_offsets
from attn_gym.testing.kda import assert_relative_rms_within

pytestmark = pytest.mark.skipif(
    not cuda_runs_sm100_kernels(),
    reason="the warpdrive GDN T pass requires an SM100-family GPU",
)

B_T = 64


def _inputs(lens, heads, key_heads, d_k, dtype, beta_dtype, seed=0):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    tokens = sum(lens)
    k = torch.randn(tokens, key_heads, d_k, device="cuda", generator=gen)
    k = torch.nn.functional.normalize(k, dim=-1).to(dtype)
    gate = -0.3 * torch.rand(tokens, heads, device="cuda", generator=gen)
    beta = torch.rand(tokens, heads, device="cuda", generator=gen).to(beta_dtype)
    return k, gate, beta, cumulative_sequence_offsets(lens)


def _reference(k, gate, beta, lens, heads):
    """fp64 ``(I + strict_lower(M))^-1 * beta[j]`` per chunk, ``M = KK^T * decay * beta[i]``;
    returns ``{tile row: (tile [heads, n, n], n valid rows)}``."""
    group = heads // k.shape[1]
    out, start = {}, 0
    for b, length in enumerate(lens):
        for c in range((length + B_T - 1) // B_T):
            n = min(B_T, length - c * B_T)
            t = slice(start + c * B_T, start + c * B_T + n)
            kk = k[t].double().repeat_interleave(group, dim=1).transpose(0, 1)  # [h, n, d]
            g = gate[t].double().cumsum(0).T  # [h, n]
            bt = beta[t].double().T
            m = kk @ kk.transpose(1, 2) * torch.exp(g[:, :, None] - g[:, None, :])
            m = torch.tril(m * bt[:, :, None], -1)
            eye = torch.eye(n, dtype=torch.float64, device="cuda")
            out[start // B_T + b + c] = (torch.linalg.inv(eye + m) * bt[:, None, :], n)
        start += length
    return out


def _assert_valid_tiles_match(tinv, reference):
    atol = 1e-2 if tinv.dtype is torch.bfloat16 else 2e-3
    for row, (ref, n) in reference.items():
        got = tinv[row, :, :n, :n].double()
        name = f"tile row {row}"
        torch.testing.assert_close(got, ref, atol=atol, rtol=0, msg=name)
        assert_relative_rms_within(got, ref, name, source_dtype=tinv.dtype, max_eps=atol / torch.finfo(tinv.dtype).eps)


@pytest.mark.parametrize(
    ("lens", "heads", "key_heads", "d_k", "dtype", "beta_dtype"),
    [
        # Partial, exact and one-past chunks; GQA 2.
        ((1, 63, 64, 65, 128, 129), 4, 2, 128, torch.bfloat16, torch.float32),
        ((300, 77), 8, 2, 64, torch.float16, torch.float16),
        # Just one tile, through the clipped descriptor at the head of the tensor.
        ((31,), 1, 1, 64, torch.bfloat16, torch.float32),
        # Row-table scan carry and mixed full/short pairs: 396 tiles give two or three per
        # CTA on 148-160 SMs, including short pairs reusing a clipped row descriptor.
        ((7,) * 40 + (200,), 9, 1, 128, torch.bfloat16, torch.bfloat16),
        # Many pairs per CTA: every channel ring wraps its stages and phases.
        ((16384, 3000), 16, 4, 64, torch.bfloat16, torch.float32),
    ],
    ids=["boundaries-gqa2", "fp16-dk64-gqa4", "single-tile", "many-seqs-mixed-blocks", "ring-wrap"],
)
def test_gdn_tinv_matches_reference(lens, heads, key_heads, d_k, dtype, beta_dtype):
    k, gate, beta, cu = _inputs(lens, heads, key_heads, d_k, dtype, beta_dtype)
    tinv, table, count = chunk_inverses(k, gate, beta, cu)

    expected_rows = [
        (c, b, start, start + length)
        for b, (start, length) in enumerate(zip(cu[:-1].tolist(), lens, strict=True))
        for c in range((length + B_T - 1) // B_T)
    ]
    assert count.item() == len(expected_rows)
    assert table[: len(expected_rows)].tolist() == [list(r) for r in expected_rows]

    _assert_valid_tiles_match(tinv, _reference(k, gate, beta, lens, heads))


def test_gdn_tinv_switches_beta_dtype_through_the_cache():
    """Beta's dtype is a constructor argument: FP32, BF16, then FP32 beta (K and the shape
    fixed) each match the reference for the beta passed, from two compiles, and the second FP32
    run repeats the first bit for bit."""
    from attn_gym.linear._delta_rule.warpdrive import gdn_tinv

    lens, heads = (300, 77), 4
    k, gate, beta, cu = _inputs(lens, heads, 2, 128, torch.bfloat16, torch.float32)
    gdn_tinv.compile_gdn_tinv.cache_clear()
    results = []
    for passed in (beta, beta.bfloat16(), beta):
        tinv, _, _ = chunk_inverses(k, gate, passed, cu)
        _assert_valid_tiles_match(tinv, _reference(k, gate, passed, lens, heads))
        results.append(tinv.view(torch.int16))  # Compare unwritten NaN sentinels by their bits.
    assert torch.equal(results[0], results[2])
    assert not torch.equal(results[0][0], results[1][0])  # The first tile has 64 valid tokens.
    assert gdn_tinv.compile_gdn_tinv.cache_info().currsize == 2


def test_gdn_tinv_chunk_limits_compute_only_the_leading_tiles():
    """Strided chunk limits, like the summary work items' chunk column, list each sequence's
    first ``limit`` chunks and none at zero, past the row-table warp's first 32 sequences too;
    those tiles are bitwise the full pass's at the same rows and the other rows stay
    unwritten."""
    from attn_gym.linear._delta_rule.warpdrive.gdn_tinv import gdn_tinv

    lens = (7,) * 40 + (200, 65, 0)
    k, gate, beta, cu = _inputs(lens, 3, 1, 128, torch.bfloat16, torch.float32)
    full_tinv, full_table, full_count = chunk_inverses(k, gate, beta, cu)
    limit = {3: 1, 40: 2, 41: 5, 42: 1}  # 200 tokens: 2 of 4 chunks; 65 tokens: both
    columns = torch.zeros(len(lens), 3, dtype=torch.int32)
    columns[list(limit), 1] = torch.tensor(list(limit.values()), dtype=torch.int32)
    limits = columns.cuda()[:, 1]
    tinv, table, count = chunk_inverses(k, gate, beta, cu, chunk_limits=limits)

    every = full_table[: full_count.item()].tolist()
    expected = [row for row in every if row[0] < limit.get(row[1], 0)]
    assert count.item() == len(expected) == 5
    assert table[: len(expected)].tolist() == expected
    for chunk, sequence, start, _ in every:
        row = start // B_T + sequence + chunk
        if chunk < limit.get(sequence, 0):
            assert torch.equal(tinv[row], full_tinv[row]), row
        else:
            assert tinv[row].isnan().all(), row

    # An empty selection must overwrite the previous count without publishing any rows.
    limits.zero_()
    table.fill_(-1)
    gdn_tinv(k, gate, beta, cu, tinv, table, count, chunk_limits=limits)
    assert count.item() == 0
    assert (table == -1).all()


def test_gdn_tinv_reuses_one_compile_across_runtime_shapes():
    """Tokens, sequence count and head counts stay runtime values of one specialization."""
    from attn_gym.linear._delta_rule.warpdrive import gdn_tinv

    shapes = [((100,), 2, 1), ((64, 64, 1), 6, 3), ((5000, 1, 17), 16, 16)]
    gdn_tinv.compile_gdn_tinv.cache_clear()
    for lens, heads, key_heads in shapes:
        chunk_inverses(*_inputs(lens, heads, key_heads, 128, torch.bfloat16, torch.float32))
    info = gdn_tinv.compile_gdn_tinv.cache_info()  # one specialization, looked up per launch
    assert info.currsize == 1, info
    assert info.hits + info.misses == len(shapes), info
