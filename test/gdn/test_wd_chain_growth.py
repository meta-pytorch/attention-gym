"""warpdrive scalar-transition piece chain under growth: a Mamba2 piece whose signed steps sum
to a positive log2 transition ``L`` scales its incoming state up::

    X_{j+1} = 2**L_j * X_j + H_j        (forward; transposed: the same, last slot first)

One ``exp2`` of a large ``L`` is infinite, which turns a zero state into NaN and a small state
whose product is representable into infinity.
"""

from __future__ import annotations

import pytest
import torch
from test_wd_piece_chain import chain_buffers, pc
from test_wd_scalar_chain import SCALAR_CHAIN_RMS_BUDGET, scalar_case, scalar_chain_reference
from test_wd_work_tables import cu_of

from attn_gym._backends.arch import cuda_runs_sm100_kernels
from attn_gym.testing.kda import relative_rms_error

pytestmark = pytest.mark.skipif(
    not cuda_runs_sm100_kernels(),
    reason="the warpdrive piece chain targets an SM100-family GPU",
)

INF = float("inf")
# Per head of a four-slot sequence: (seed, log2 transition per slot), finite in either walk
# order unless the name says otherwise.
GROWTH_HEADS = {
    "zero-stays-zero": (0.0, [150.0, 0.0, 0.0, 0.0]),
    "small-state-grows": (2.0**-100, [150.0, 0.0, 0.0, 0.0]),
    # 127.5 splits into 126 + 1.5, and 253 reaches 2**127 only through the third factor.
    "past-one-factor": (1.0, [0.0, 127.5, 0.0, 0.0]),
    "three-factors": (2.0**-126, [0.0, 0.0, 253.0, 0.0]),
    # Forward 2**-100, 2**50, 2**-70, 2**-10; transposed 2**60, 2**-60, 2**90, 2**-10.
    "mixed-signs": (1.0, [-100.0, 150.0, -120.0, 60.0]),
    "zero-through-unbounded-growth": (0.0, [INF, 1e30, 400.0, -INF]),
    "overflow-is-infinite": (2.0**-140, [0.0, 400.0, 0.0, 0.0]),
}


def pure_scaling_reference(seed, log2_transition, transpose):
    """FP32 ``(x, final)`` of a chain with ``H = 0``: each state is its seed times the
    transitions walked so far, and a zero seed stays zero whatever the transition."""
    steps = log2_transition.double().flip(0) if transpose else log2_transition.double()
    before = torch.cat((torch.zeros_like(steps[:1]), steps.cumsum(0)[:-1]))
    scale = torch.cat((before, steps.sum(0, keepdim=True)))
    states = torch.where(seed == 0, 0.0, seed.double() * torch.exp2(scale)).float()
    x, final = states[:-1], states[-1]
    return (x.flip(0) if transpose else x), final


@pytest.mark.parametrize("transpose", [False, True])
def test_scalar_chain_scales_states_up(transpose):
    """Growth splits over the factors like decay: zero stays zero, a small state reaches its
    representable product, and only a product past FP32 is infinite."""
    lens, pieces, dim_v, dim_k = [4096], 4, 64, 128
    heads = len(GROWTH_HEADS)
    _, buf = chain_buffers(len(lens), pieces, heads)
    pc().build_chain_tables(cu_of(lens), buf, pieces=pieces, heads_out=heads, b_t=64)
    main_rows = buf["main_rows"]
    assert main_rows.tolist() == [0, pieces * heads]
    h = torch.zeros(pieces, heads, dim_v, dim_k, device="cuda")
    seed = torch.tensor([s for s, _ in GROWTH_HEADS.values()], device="cuda")
    log2_transition = torch.tensor([t for _, t in GROWTH_HEADS.values()], device="cuda")
    log2_transition = log2_transition.T.contiguous()
    want_x, want_final = pure_scaling_reference(seed, log2_transition, transpose)
    seed = seed[None, :, None, None].expand(1, heads, dim_v, dim_k).contiguous()
    x, final = torch.full_like(h, float("nan")), torch.full_like(seed, float("nan"))
    pc().state_chain(h, log2_transition, x, main_rows, seed=seed, transpose=transpose, final=final)
    for head, name in enumerate(GROWTH_HEADS):
        for got, want in ((x[:, head], want_x[:, head]), (final[0, head], want_final[head])):
            want = want[..., None, None].expand_as(got)
            torch.testing.assert_close(got, want, atol=0, rtol=1e-5, msg=f"{name} mismatch")


def assert_matches_at_tile_scale(got, want):
    """Growth amplifies the terms that cancel in a state element, so the absolute budget is a
    few FP32 ulp of the largest state of the element's (slot, head) tile."""
    scale = want.abs().amax(dim=(-2, -1), keepdim=True)
    error = (got.double() - want).abs()
    assert (error <= 1e-5 * want.abs() + 2e-6 * scale).all(), (error / scale).max()
    assert relative_rms_error(got, want) < SCALAR_CHAIN_RMS_BUDGET


@pytest.mark.parametrize("transpose", [False, True])
def test_mixed_sign_scalar_chain_matches_fp64(transpose):
    """Ragged sequences whose pieces grow and decay, with nonzero updates and seeds."""
    main_rows, h, _, seed_state, _ = scalar_case(
        [20000, 0, 3000, 70, 9000], 3, 3, 64, 128, torch.float32, False
    )
    gen = torch.Generator(device="cuda").manual_seed(2)
    log2_transition = 16 * torch.rand(h.shape[:2], device="cuda", generator=gen) - 8
    ref, ref_final = scalar_chain_reference(
        main_rows, h, log2_transition, seed_state, None, transpose
    )
    filled = ~torch.isnan(ref[:, 0, 0, 0])
    x, final = torch.full_like(h, float("nan")), torch.full_like(seed_state, float("nan"))
    pc().state_chain(
        h, log2_transition, x, main_rows, seed=seed_state, transpose=transpose, final=final
    )
    assert_matches_at_tile_scale(x[filled], ref[filled])
    assert_matches_at_tile_scale(final, ref_final)
