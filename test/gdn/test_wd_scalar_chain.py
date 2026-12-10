"""warpdrive scalar-transition piece chain (Mamba2): ``state_chain`` with a ``[slots, HO]`` log2
decay ``L`` per piece in place of a transition matrix, compared with an FP64 recurrence::

    X_{j+1} = 2**L_j * X_j + H_j        (forward; transposed: the same, last slot first)
"""

from __future__ import annotations

import pytest
import torch
from test_wd_piece_chain import chain_buffers, pc
from test_wd_work_tables import cu_of

from attn_gym._backends.arch import cuda_runs_sm100_kernels
from attn_gym.testing.kda import relative_rms_error

pytestmark = pytest.mark.skipif(
    not cuda_runs_sm100_kernels(),
    reason="the warpdrive piece chain targets an SM100-family GPU",
)

# (lens, pieces, heads, dim_v, dim_k): one long sequence, piece counts from 1 (short and empty
# sequences) to 3, the Mamba2 state [P=64, N=128] and N=P=64, and a 128 x 128 state.
SCALAR_CASES = [
    ([32768], 4, 2, 64, 128),
    ([20000, 0, 3000, 70, 9000], 3, 3, 64, 128),
    ([100, 5000, 64], 5, 1, 64, 64),
    ([4096, 4096], 6, 2, 128, 128),
]
SEEDS = [(None, False), (torch.float32, False), (torch.bfloat16, True)]
# Relative RMS against FP64: the three ex2.approx factors per step leave a few ulp.
SCALAR_CHAIN_RMS_BUDGET = 1e-6


def scalar_case(lens, pieces, heads, dim_v, dim_k, seed_dtype, routed, seed=0):
    """``(main_rows, h, log2_decay, seed_state, indices)`` of a random chain; every third
    piece decays by exactly one (``L = 0``)."""
    _, buf = chain_buffers(len(lens), pieces, heads)
    pc().build_chain_tables(cu_of(lens), buf, pieces=pieces, heads_out=heads, b_t=64)
    slots = len(lens) * pieces
    gen = torch.Generator(device="cuda").manual_seed(seed)
    h = torch.randn(slots, heads, dim_v, dim_k, device="cuda", generator=gen)
    log2_decay = -8 * torch.rand(slots, heads, device="cuda", generator=gen)
    log2_decay[::3] = 0
    seed_state = indices = None
    if seed_dtype is not None:
        rows = len(lens) + 2 if routed else len(lens)
        seed_state = torch.randn(rows, heads, dim_v, dim_k, device="cuda", generator=gen)
        seed_state = seed_state.to(seed_dtype)
        if routed:
            indices = torch.randperm(rows, device="cuda", generator=gen)[: len(lens)]
            indices = indices.to(torch.int32)
    return buf["main_rows"], h, log2_decay, seed_state, indices


def scalar_chain_reference(main_rows, h, log2_decay, seed_state, indices, transpose):
    """``(x, final)`` in FP64: every filled slot's incoming state (NaN elsewhere) and the state
    leaving each sequence's walk, a one-slot sequence's included."""
    heads = h.shape[1]
    main_rows = main_rows.tolist()
    x = torch.full_like(h, float("nan"), dtype=torch.float64)
    finals = []
    for seq in range(len(main_rows) - 1):
        base = main_rows[seq] // heads
        count = max((main_rows[seq + 1] - main_rows[seq]) // heads, 1)
        if seed_state is None:
            cur = torch.zeros_like(h[0], dtype=torch.float64)
        else:
            cur = seed_state[seq if indices is None else indices[seq].item()].double()
        for step in reversed(range(count)) if transpose else range(count):
            slot = base + step
            x[slot] = cur
            decay = torch.exp2(log2_decay[slot].double())[:, None, None]
            cur = decay * cur + h[slot].double()
        finals.append(cur)
    return x, torch.stack(finals)


def walk_rows(dim_v, dim_k):
    """Explicit row blocks every thread splits evenly, plus the default (None)."""
    threads = pc().CHAIN_THREADS
    cols = pc().CHAIN_SCALAR_COLS
    valid = [r for r in (8, 16, 32, dim_v) if dim_v % r == 0 and r * dim_k // threads in cols]
    return [None, *dict.fromkeys(valid)]


def assert_matches(got, want):
    torch.testing.assert_close(got.double(), want, atol=1e-5, rtol=1e-5)
    assert relative_rms_error(got, want) < SCALAR_CHAIN_RMS_BUDGET


@pytest.mark.parametrize(("lens", "pieces", "heads", "dim_v", "dim_k"), SCALAR_CASES)
@pytest.mark.parametrize("transpose", [False, True])
@pytest.mark.parametrize(("seed_dtype", "routed"), SEEDS)
def test_scalar_chain_matches_fp64(
    lens, pieces, heads, dim_v, dim_k, transpose, seed_dtype, routed
):
    """Every slot's incoming state lands in ``X`` (unfilled slots untouched), and ``final``
    receives each sequence's state leaving its walk; without ``X`` the same final bits."""
    main_rows, h, log2_decay, seed_state, indices = scalar_case(
        lens, pieces, heads, dim_v, dim_k, seed_dtype, routed
    )
    ref, ref_final = scalar_chain_reference(
        main_rows, h, log2_decay, seed_state, indices, transpose
    )
    filled = ~torch.isnan(ref[:, 0, 0, 0])
    for rows in walk_rows(dim_v, dim_k):
        x = torch.full_like(h, float("nan"))
        final = torch.full_like(ref_final, float("nan"), dtype=torch.float32)
        pc().state_chain(
            h, log2_decay, x, main_rows, seed=seed_state, seed_indices=indices,
            transpose=transpose, rows=rows, final=final,
        )  # fmt: skip
        assert_matches(x[filled], ref[filled])
        assert torch.isnan(x[~filled]).all()
        assert_matches(final, ref_final)
        final_only = torch.full_like(final, float("nan"))
        pc().state_chain(
            h, log2_decay, None, main_rows, seed=seed_state, seed_indices=indices,
            transpose=transpose, rows=rows, final=final_only,
        )  # fmt: skip
        assert torch.equal(final_only.view(torch.int32), final.view(torch.int32))


@pytest.mark.parametrize(("lens", "pieces", "heads", "dim_v", "dim_k"), SCALAR_CASES)
@pytest.mark.parametrize(("seed_dtype", "routed"), SEEDS)
def test_paired_scalar_chains_match_fp64(lens, pieces, heads, dim_v, dim_k, seed_dtype, routed):
    """One launch running the forward chain of ``h`` and the transposed chain of ``g`` over the
    same decays (the backward's pair) matches both references."""
    main_rows, h, log2_decay, seed_state, indices = scalar_case(
        lens, pieces, heads, dim_v, dim_k, seed_dtype, routed
    )
    _, g, _, dseed, _ = scalar_case(lens, pieces, heads, dim_v, dim_k, seed_dtype, routed, seed=1)
    ref, _ = scalar_chain_reference(main_rows, h, log2_decay, seed_state, indices, False)
    ref_t, _ = scalar_chain_reference(main_rows, g, log2_decay, dseed, indices, True)
    filled = ~torch.isnan(ref[:, 0, 0, 0])
    for rows in walk_rows(dim_v, dim_k):
        x, dx = torch.full_like(h, float("nan")), torch.full_like(g, float("nan"))
        pc().state_chain(
            h, log2_decay, x, main_rows, seed=seed_state, seed_indices=indices, rows=rows,
            reverse=(g, dx, dseed),
        )  # fmt: skip
        for out, expected in ((x, ref), (dx, ref_t)):
            assert_matches(out[filled], expected[filled])
            assert torch.isnan(out[~filled]).all()


# Per head of a four-slot sequence: (seed, log2 decay per slot). A 2**79 state decayed by
# 2**-155 (the Mamba2 numerical contract), a 2**100 state by 2**-200 (two split factors) and
# then by a decay past any FP32 exp2, a state near FLT_MAX through fractional decays, and
# 2**127 by 2**-253 to the smallest normal (only reachable through the third factor).
EXTREME_HEADS = [
    (2.0**79, [-155.0, 0.0, -40.0, -5.0]),
    (2.0**100, [-200.0, -1e30, 0.0, -7.25]),
    (1.5 * 2.0**127, [0.0, 0.0, -0.37, -250.0]),
    (2.0**127, [-253.0, 0.0, 0.0, 0.0]),
]


@pytest.mark.parametrize("transpose", [False, True])
def test_scalar_chain_survives_extreme_decays(transpose):
    """With ``H = 0`` each step is a pure decay of a huge state: the split product keeps every
    normal result, where one underflowing ``exp2`` would zero the state. Subnormal results
    round once per factor, as in Triton, and are out of scope here."""
    lens, pieces, dim_v, dim_k = [4096], 4, 64, 128
    heads = len(EXTREME_HEADS)
    _, buf = chain_buffers(len(lens), pieces, heads)
    pc().build_chain_tables(cu_of(lens), buf, pieces=pieces, heads_out=heads, b_t=64)
    main_rows = buf["main_rows"]
    assert main_rows.tolist() == [0, pieces * heads]
    h = torch.zeros(pieces, heads, dim_v, dim_k, device="cuda")
    seed = torch.tensor([s for s, _ in EXTREME_HEADS], device="cuda")
    seed = seed[None, :, None, None].expand(1, heads, dim_v, dim_k).contiguous()
    log2_decay = torch.tensor([d for _, d in EXTREME_HEADS], device="cuda").T.contiguous()
    ref, ref_final = scalar_chain_reference(main_rows, h, log2_decay, seed, None, transpose)
    x, final = torch.full_like(h, float("nan")), torch.full_like(seed, float("nan"))
    pc().state_chain(h, log2_decay, x, main_rows, seed=seed, transpose=transpose, final=final)
    # Every reference value is zero or a normal FP32 number, so relative error alone decides.
    assert ((ref == 0) | (ref.abs() >= 2.0**-126)).all()
    torch.testing.assert_close(x.double(), ref, atol=0, rtol=1e-5)
    torch.testing.assert_close(final.double(), ref_final, atol=0, rtol=1e-5)


def test_scalar_chain_reuses_one_compile_across_runtime_shapes():
    """Sequences, pieces and heads are runtime values; the scalar and matrix chains compile
    separately."""
    pc().compile_state_chain.cache_clear()
    cases = [([32768], 4, 2), ([1, 2, 3, 4], 3, 5), ([900] * 20, 2, 1), ([64], 1, 3)]
    for lens, pieces, heads in cases:
        main_rows, h, log2_decay, seed_state, _ = scalar_case(
            lens, pieces, heads, 64, 128, torch.float32, False
        )
        pc().state_chain(h, log2_decay, torch.empty_like(h), main_rows, seed=seed_state, rows=8)
    info = pc().compile_state_chain.cache_info()
    assert info.currsize == 1, info
    assert info.hits + info.misses == len(cases), info
    matrix = torch.zeros(*h.shape[:2], 128, 128, device="cuda")
    pc().state_chain(h, matrix, torch.empty_like(h), main_rows, seed=seed_state, rows=8)
    assert pc().compile_state_chain.cache_info().currsize == 2


@pytest.mark.parametrize(
    ("dim_k", "rows", "bias_rows", "match"),
    [(128, 8, 64, "composes no maps"), (64, 4, None, "do not split over threads")],
    ids=["map-chain", "one-element-per-thread"],
)
def test_scalar_chain_rejects_what_it_cannot_walk(dim_k, rows, bias_rows, match):
    with pytest.raises(ValueError, match=match):
        pc().StateChain(64, dim_k, rows, False, bias_rows=bias_rows, scalar=True)


@pytest.mark.parametrize("bad_shape", [(4, 1), (3, 2)], ids=["broadcast-heads", "short-slots"])
def test_scalar_chain_rejects_decays_that_do_not_cover_every_slot_and_head(bad_shape):
    """A broadcast or short ``L`` would read another slot's decay, or past the end."""
    main_rows, h, _, seed_state, _ = scalar_case([4096, 4096], 2, 2, 64, 128, torch.float32, False)
    log2_decay = torch.zeros(bad_shape, device="cuda")
    with pytest.raises(ValueError, match="one log2 decay per slot and head"):
        pc().state_chain(h, log2_decay, torch.empty_like(h), main_rows, seed=seed_state)


@pytest.mark.parametrize(("dim_v", "dim_k"), [(64, 64), (64, 128), (128, 128)])
@pytest.mark.parametrize(("num_seqs", "heads", "chains"), [(1, 1, 1), (1, 8, 2), (4, 32, 1)])
def test_scalar_chain_rows_fill_the_sms(dim_v, dim_k, num_seqs, heads, chains):
    """The default scalar block is walkable and the largest whose grid still fills the SMs
    (the smallest when even that grid does not)."""
    num_sm = 148
    rows = pc().chain_rows_per_cta(dim_v, dim_k, num_seqs, heads, num_sm, chains, scalar=True)
    pc().StateChain(dim_v, dim_k, rows, False, scalar=True)

    def grid(r):
        return chains * num_seqs * heads * dim_v // r

    assert rows == 8 or grid(rows) >= num_sm
    try:
        pc().StateChain(dim_v, dim_k, 2 * rows, False, scalar=True)
    except ValueError:
        return
    assert grid(2 * rows) < num_sm


def test_scalar_chain_default_rows_start_at_first_row():
    """The default block divides ``first_row``, and the rows before it stay untouched."""
    lens, pieces, heads, first_row = [4096] * 4, 2, 32, 8
    main_rows, h, log2_decay, seed_state, _ = scalar_case(
        lens, pieces, heads, 64, 128, torch.float32, False
    )
    ref, ref_final = scalar_chain_reference(main_rows, h, log2_decay, seed_state, None, False)
    x, final = torch.full_like(h, float("nan")), torch.full_like(seed_state, float("nan"))
    pc().state_chain(
        h, log2_decay, x, main_rows, seed=seed_state, final=final, first_row=first_row
    )
    for out, expected in ((x, ref), (final, ref_final)):
        assert torch.isnan(out[:, :, :first_row]).all()
        assert_matches(out[:, :, first_row:], expected[:, :, first_row:])


def test_chain_buffers_hold_scalar_decays():
    from attn_gym.linear._delta_rule.warpdrive.drivers.plan import chain_buffers as plan_buffers

    args = (2, 3, 4, 64, 128, "cuda")
    scalar = plan_buffers(*args, backward=True, scalar_transition=True)
    matrix = plan_buffers(*args, backward=True)
    assert scalar["state_m"].shape == (6, 4) and scalar["state_m"].dtype == torch.float32
    assert matrix["state_m"].shape == (6, 4, 128, 128)
    for key in ("state_h", "state_x", "state_g", "state_dx_end"):
        assert scalar[key].shape == matrix[key].shape == (6, 4, 64, 128)
