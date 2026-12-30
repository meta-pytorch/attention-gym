"""Gate and state gradients through the public warpdrive 128-token training path."""

from functools import partial
from itertools import product

import pytest
import torch

from attn_gym.linear import chunk_mamba2, recurrent_mamba2
from attn_gym.testing.kda import assert_relative_rms_within, cumulative_sequence_offsets
from attn_gym.testing.mamba2 import fp64_reference, make_mamba2_inputs, runs_warpdrive

from .test_mamba2_fused import GRADIENT_TOLERANCE, assert_gradients_match_reference, random_state
from .test_mamba2_warpdrive import BACKEND_RMS_EPS_LIMIT, _assert_close

pytestmark = pytest.mark.skipif(not runs_warpdrive(), reason="requires CuTeDSL and SM100")


def warpdrive_with(**precision: bool):
    return partial(chunk_mamba2, kernel_options={"backend": "warpdrive", **precision})


warpdrive = warpdrive_with()


@pytest.mark.parametrize(("range_safe", "fp32_partials", "direct_gate_grad"), list(product([True, False], repeat=3)))
def test_ordinary_gradients_with_bwd_precision(range_safe, fp32_partials, direct_gate_grad):
    # One full store and a ragged tail, with shared B/C and non-negligible inter-chunk terms.
    inputs = make_mamba2_inputs(1, 131, heads=2, groups=1, state_dim=128, dtype=torch.float16)
    inputs["A"] *= 0.01
    op = warpdrive_with(
        bwd_range_safe=range_safe,
        bwd_fp32_partials=fp32_partials,
        bwd_direct_gate_grad=direct_gate_grad,
    )
    assert_gradients_match_reference(inputs, op=op, dt_softplus=True)


@pytest.mark.parametrize("backend", ["warpdrive", "fused"])
def test_zero_step_write_derivative_with_precision_options(backend):
    # y[0] = dt for this single token. Only the 128-token row-dot backward recovers the
    # write derivative by dividing by the step, defining the quotient at zero as zero.
    with torch.device("cuda"):
        x = torch.ones(1, 1, 1, 64, dtype=torch.float16)
        projection = torch.zeros(1, 1, 1, 128, dtype=x.dtype)
        projection[..., 0] = 1
        dt = torch.zeros(1, 1, 1, requires_grad=True)
        a = torch.zeros(1)
    if backend == "fused":
        y, _ = chunk_mamba2(x, dt, a, projection, projection, kernel_options={"backend": "fused", "autotune": False})
        (ddt,) = torch.autograd.grad(y[..., 0].sum(), dt)
        assert ddt.item() == 1.0
        for full in (True, False):
            with pytest.raises(ValueError, match="fused.*bwd_range_safe"):
                chunk_mamba2(
                    x,
                    dt,
                    a,
                    projection,
                    projection,
                    kernel_options={
                        "backend": "fused",
                        "autotune": False,
                        "bwd_range_safe": full,
                        "bwd_direct_gate_grad": full,
                        "bwd_fp32_partials": full,
                    },
                )
        return
    for full in (True, False):
        options = {
            "backend": backend,
            "autotune": False,
            "bwd_range_safe": full,
            "bwd_direct_gate_grad": full,
            "bwd_fp32_partials": full,
        }
        y, _ = chunk_mamba2(x, dt, a, projection, projection, kernel_options=options)
        (ddt,) = torch.autograd.grad(y[..., 0].sum(), dt)
        assert ddt.item() == (1.0 if full else 0.0)


@pytest.mark.parametrize(
    ("lengths", "range_safe", "fp32_partials"),
    [([131], True, True), ([1, 0, 131], False, False)],
    ids=["wide", "clipped-io-store"],
)
def test_row_dot_with_initial_and_terminal_state_gradients(lengths, range_safe, fp32_partials):
    # The terminal cotangent crosses a chunk boundary. The first one-token IO-dtype TMA
    # store must clip dB/dC at the sequence end, not overwrite the following sequence.
    inputs = make_mamba2_inputs(1, sum(lengths), heads=2, groups=1, state_dim=128, dtype=torch.float16)
    inputs["A"] *= 0.01
    inputs["initial_state"] = random_state(len(lengths), 2, 64, 128)
    assert_gradients_match_reference(
        inputs,
        op=warpdrive_with(bwd_range_safe=range_safe, bwd_fp32_partials=fp32_partials, bwd_direct_gate_grad=False),
        cu_seqlens=cumulative_sequence_offsets(lengths) if len(lengths) > 1 else None,
        dt_softplus=True,
        output_final_state=True,
    )


@pytest.mark.parametrize(
    ("lengths", "dtype", "transform"),
    [
        ([129, 0, 3], torch.bfloat16, "biased-softplus"),
        ([777, 0, 3329], torch.float16, "biased-softplus"),
        ([777, 0, 4097], torch.bfloat16, "biased-softplus"),
        ([777, 0, 4097], torch.float16, "signed"),
        ([777, 0, 4097], torch.bfloat16, "clamped-softplus"),
    ],
    ids=["uncut", "split", "split-both-directions", "split-signed", "split-clamped"],
)
def test_packed_state_gradients(lengths, dtype, transform):
    active = sum(lengths)
    inputs = make_mamba2_inputs(1, active + 7, heads=2, groups=1, state_dim=128, dtype=dtype)
    # Preserve contributions across piece boundaries instead of decaying them to zero.
    inputs["A"] *= 1e-3
    if transform == "signed":
        # Center on zero to exercise growth and decay without exponential blowup on long packs.
        inputs["dt"] = ((inputs["dt"] + 2.0) / 8).to(dtype)
    if transform != "biased-softplus":
        inputs.pop("dt_bias")
    inputs["initial_state"] = random_state(len(lengths), 2, 64, 128)
    grads = assert_gradients_match_reference(
        inputs,
        tolerance=GRADIENT_TOLERANCE * torch.finfo(dtype).eps / torch.finfo(torch.bfloat16).eps,
        op=warpdrive,
        compare_op=partial(chunk_mamba2, kernel_options={"backend": "fused", "autotune": False}),
        cu_seqlens=cumulative_sequence_offsets(lengths),
        dt_softplus=transform != "signed",
        dt_limit=(0.06, 0.15) if transform == "clamped-softplus" else (0.0, float("inf")),
        output_final_state=True,
    )
    for name in ("x", "dt", "B", "C", "z"):
        assert not grads[name][:, active:].any(), name


@pytest.mark.parametrize(
    ("heads", "rows", "skip_shape", "live", "out_dtype"),
    [
        (64, 133, (64,), 5, torch.float64),
        (8, 33, (8, 64), 0, torch.float16),  # Per-channel skip, empty pack.
        (1, 32, None, 7, torch.bfloat16),  # No skip, no slack.
        (64, 2049, (64,), 3, torch.float32),  # Many row tiles.
    ],
)
def test_parameter_sums_match_fp64_and_only_clear_slack(heads, rows, skip_shape, live, out_dtype):
    from attn_gym.linear.mamba2.impl.warpdrive_train import _finish_gradients

    gen = torch.Generator(device="cuda").manual_seed(451)
    with torch.device("cuda"):
        a = torch.empty(heads, dtype=out_dtype)
        bias = None if live == 0 else torch.empty_like(a)
        skip = None if skip_shape is None else torch.empty(skip_shape, dtype=out_dtype)
        params = (a, bias, skip)
        partials = tuple(
            None if param is None else torch.randn(rows, *param.shape, dtype=dtype, generator=gen)
            for param, dtype in zip(params, (torch.float64, torch.float64, torch.float32))
        )
        if skip is not None:
            # Summing these FP32 partials in FP32 can lose the unit residual before cancellation.
            partials[2].flatten(1)[:, 0] = 0
            partials[2].flatten(1)[:3, 0] = torch.tensor([2.0**25, 1.0, -(2.0**25)])
        tokens = 7
        grads = [
            torch.full(shape, 2.5)
            for shape in (
                (tokens, heads, 64),
                (tokens, heads, 128),
                (tokens, heads, 128),
                (tokens, heads),
            )
        ]
        for grad in grads:
            grad[live:] = float("nan")
        cu = torch.tensor([0, 0, live], dtype=torch.int32)
    actual = _finish_gradients(partials, params, grads, cu, 4)
    for part, param, got in zip(partials, params, actual):
        if part is None:
            assert got is None
        else:
            expected = part.double().sum(0).to(param.dtype)
            # Final casts agree for these inputs; two FP64 trees can round differently.
            atol = 2 * rows * torch.finfo(torch.float64).eps
            torch.testing.assert_close(got, expected, atol=atol, rtol=0)
    if skip is not None:
        assert actual[2].flatten()[0].item() == 1.0
    for grad in grads:
        assert (grad[:live] == 2.5).all()
        assert (grad[live:] == 0).all()


def test_parameter_finish_reuses_kernel_across_shapes(triton_compiles):
    from attn_gym.linear.mamba2.impl.warpdrive_train import _finish_gradients

    with torch.device("cuda"):
        a = torch.empty(64)
        # Include the old row-tree boundary as well as all Triton int specialization classes.
        for rows, tokens, sequences in (
            (1, 1, 1),
            (16, 16, 16),
            (127, 31, 3),
            (128, 2, 1),
            (131, 17, 2),
        ):
            da = torch.ones(rows, 64, dtype=torch.float64)
            token_grads = tuple(torch.empty(tokens, 64, n) for n in (64, 128, 128))
            cu = torch.zeros(sequences + 1, dtype=torch.int32)
            result, _, _ = _finish_gradients(
                (da, None, None), (a, None, None), (*token_grads, torch.empty(tokens, 64)), cu, 4
            )
            assert (result == rows).all()
    assert triton_compiles["_finish_parameters"] == 1


GROUPED_HEADS = [(g * ratio, g) for g in (1, 2, 8) for ratio in (1, 4, 8)] + [(32, 1)]


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize(("heads", "groups"), GROUPED_HEADS, ids=[f"H{h}-G{g}" for h, g in GROUPED_HEADS])
def test_grouped_ragged_gradients_match_fp64(dtype, heads, groups):
    # Exercise a one-token sequence, an empty sequence, a chunk boundary and a ragged tail.
    lengths = [1, 0, 129, 7]
    active = sum(lengths)
    inputs = make_mamba2_inputs(1, active + 7, heads=heads, groups=groups, state_dim=128, dtype=dtype)
    inputs["A"] *= 1e-3
    inputs["initial_state"] = random_state(len(lengths), heads, 64, 128)
    gradients = assert_gradients_match_reference(
        inputs,
        op=warpdrive,
        cu_seqlens=cumulative_sequence_offsets(lengths),
        dt_softplus=True,
        output_final_state=True,
    )
    for name in ("x", "dt", "B", "C", "z"):
        assert not gradients[name][:, active:].any(), name


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize(("heads", "groups"), [(8, 8), (32, 1), (64, 8)])
def test_grouped_gradients_repeat_bitwise(dtype, heads, groups):
    lengths = [129, 0, 3]
    inputs = make_mamba2_inputs(1, sum(lengths) + 7, heads=heads, groups=groups, state_dim=128, dtype=dtype)
    leaves = {name: value.requires_grad_() for name, value in inputs.items()}
    generator = torch.Generator(device="cuda").manual_seed(3)
    dy = torch.randn(inputs["x"].shape, generator=generator, device="cuda", dtype=dtype)
    dy[:, sum(lengths) :] = 0
    kwargs = {"cu_seqlens": cumulative_sequence_offsets(lengths), "dt_softplus": True}
    y, _ = warpdrive(**leaves, **kwargs)
    first = torch.autograd.grad(y, tuple(leaves.values()), dy, retain_graph=True)
    retained = torch.autograd.grad(y, tuple(leaves.values()), dy)
    full = warpdrive_with(bwd_range_safe=True, bwd_fp32_partials=True, bwd_direct_gate_grad=True)
    fresh_y, _ = full(**leaves, **kwargs)
    fresh = torch.autograd.grad(fresh_y, tuple(leaves.values()), dy)
    for name, expected, replayed, rebuilt in zip(leaves, first, retained, fresh, strict=True):
        assert torch.isfinite(expected).all(), name
        for actual in (replayed, rebuilt):
            assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8)), name


def assert_seeded_bc_gradients(
    x: torch.Tensor,
    dy: torch.Tensor,
    expected: torch.Tensor,
    *,
    io_sum: torch.Tensor | None = None,
) -> None:
    heads = x.shape[2]
    inputs = {
        "x": x,
        "dt": torch.ones(1, 1, heads, device=x.device),
        "A": torch.zeros(heads, device=x.device),
        "B": torch.zeros_like(expected, requires_grad=True),
        "C": torch.zeros_like(expected, requires_grad=True),
        "initial_state": x[0, 0, :, :, None].float().expand(1, heads, 64, 128).contiguous(),
    }
    # Seeds make both gradients dot products of exact low-precision operands, without
    # passing through the separately rounded intra-chunk dR tile: dC=s0·dy, dB=x·ds.
    ds = dy[0, 0, :, :, None].float().expand(1, heads, 64, 128).contiguous()
    output = warpdrive(**inputs, output_final_state=True)
    assert all(torch.isfinite(value).all() for value in output)
    actual = torch.autograd.grad(output, (inputs["B"], inputs["C"]), (dy, ds))
    reference_inputs = {name: value.detach().double() for name, value in inputs.items()}
    reference_inputs["B"].requires_grad_()
    reference_inputs["C"].requires_grad_()
    reference_output = fp64_reference(reference_inputs, output_final_state=True)
    reference = torch.autograd.grad(
        reference_output,
        (reference_inputs["B"], reference_inputs["C"]),
        (dy.double(), ds.double()),
    )
    for got, want in zip(actual, reference, strict=True):
        torch.testing.assert_close(want, expected.double(), rtol=0, atol=0)
        torch.testing.assert_close(got, expected, rtol=0, atol=0)
    if io_sum is not None:
        output = warpdrive_with(bwd_fp32_partials=False)(**inputs, output_final_state=True)
        for got in torch.autograd.grad(output, (inputs["B"], inputs["C"]), (dy, ds)):
            torch.testing.assert_close(got, io_sum, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("residual", [False, True], ids=["exact-zero", "once-rounded"])
def test_grouped_bc_gradients_round_only_after_head_sum(dtype, residual):
    # The first head contributes 1 + eps/4 and the next -1. Rounding heads to the input
    # dtype before the grouped sum erases the residual; FP32 per-head arithmetic is exact.
    small = torch.finfo(dtype).eps / 4 if residual else 0.0
    with torch.device("cuda"):
        x = torch.zeros(1, 1, 8, 64, dtype=dtype)
        x[0, 0, (0, 4), 0] = 1
        x[0, 0, (1, 5), 0] = -1
        x[0, 0, 0, 1] = small
        x[0, 0, 4, 1] = -small
        dy = torch.ones_like(x)
        expected = torch.tensor([small, -small], dtype=dtype).view(1, 1, 2, 1)
        expected = expected.expand(1, 1, 2, 128)
    assert_seeded_bc_gradients(x, dy, expected, io_sum=torch.zeros_like(expected) if residual else None)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("heads_per_group", [4, 8, 32])
def test_grouped_bc_sum_preserves_small_terms_between_large_heads(dtype, heads_per_group):
    # Each group permutes the exact per-head gradients [2**25, 1, -2**25]. No
    # low-precision cast or ordinary fixed FP32 reduction tree preserves all three groups.
    with torch.device("cuda"):
        heads = 3 * heads_per_group
        x = torch.zeros(1, 1, heads, 64, dtype=dtype)
        dy = torch.zeros_like(x)
        for group, order in enumerate(((0, 1, 2), (1, 0, 2), (0, 2, 1))):
            for head, source in enumerate(order):
                index = group * heads_per_group + head
                x[0, 0, index, 0] = (1024, 1, -1024)[source]
                dy[0, 0, index, 0] = (32768, 1, 32768)[source]
        expected = torch.ones(1, 1, 3, 128, dtype=dtype)
    assert_seeded_bc_gradients(x, dy, expected)


@pytest.mark.parametrize(
    ("dtype", "softplus", "has_bias", "limits"),
    [
        (torch.bfloat16, True, False, (0.0, float("inf"))),
        (torch.bfloat16, True, False, (0.0, 3.0)),
        (torch.float16, False, True, (0.25, 2.0)),
        (torch.float16, False, False, (0.0, float("inf"))),
    ],
    ids=["softplus-tails", "clamped-subnormal-softplus", "strict-clamp-bounds", "signed-default"],
)
def test_one_token_step_and_slope(dtype, softplus, has_bias, limits):
    """One token per sequence gives y = (C·B) * step * x with no accumulation error.

    A BF16 power-of-two projection amplifies the subnormal softplus(-90) before the score
    is rounded. For the finite clamp the chosen subgradient is zero *at* either bound.
    """
    with torch.device("cuda"):
        shifted = torch.tensor([-90.0, -20.0, -1.0, 0.25, 1.0, 2.0, 20.0, 100.0])
        shifted = torch.stack((shifted, shifted.flip(0)), dim=1).unsqueeze(0)
        bias = torch.tensor([-2.0, 0.5], requires_grad=True) if has_bias else None
        raw = (shifted if bias is None else shifted - bias.detach()).requires_grad_()
        x = torch.ones(1, shifted.shape[1], 2, 64, dtype=dtype)
        b = torch.zeros(1, shifted.shape[1], 1, 128, dtype=dtype)
        projection = 2**26 if softplus else 1.0
        b[..., 0] = projection
        y, _ = warpdrive(
            x,
            raw,
            torch.zeros(2),
            b,
            b,
            dt_bias=bias,
            dt_softplus=softplus,
            dt_limit=limits,
            cu_seqlens=cumulative_sequence_offsets([1] * shifted.shape[1]),
        )
        grads = torch.autograd.grad(y[..., 0].sum(), (raw,) if bias is None else (raw, bias))
    step = shifted.double()
    slope = torch.ones_like(step)
    if softplus:
        slope = torch.where(step > 20, 1.0, step.sigmoid())
        step = torch.nn.functional.softplus(step)
    if limits != (0.0, float("inf")):
        slope *= (step > limits[0]) & (step < limits[1])
        step = step.clamp(*limits)
    # Powers of two do not round before the final cast except at the subnormal step itself.
    expected = (step.float().double() * projection**2).to(dtype)
    torch.testing.assert_close(y, expected.unsqueeze(-1).expand_as(y), rtol=0, atol=0)
    torch.testing.assert_close(grads[0].double(), slope * projection**2, rtol=3e-6, atol=0)
    if has_bias:
        torch.testing.assert_close(grads[1].double(), slope.sum((0, 1)), rtol=0, atol=0)


@pytest.mark.parametrize(
    ("dtype", "has_skip", "split", "dim", "heads"),
    [
        (torch.bfloat16, False, False, 64, 2),
        (torch.float16, True, False, 64, 2),
        (torch.float16, False, True, 64, 2),
        (torch.bfloat16, True, True, 64, 2),
        (torch.bfloat16, False, False, 128, 2),
        (torch.float16, True, False, 128, 64),
    ],
    ids=[
        "uncut-bf16",
        "uncut-fp16-skip",
        "chain-fp16",
        "chain-bf16-skip",
        "p128-two-tiles",
        "p128-one-tile",
    ],
)
def test_save_pre_gate_matches_fp64(dtype, has_skip, split, dim, heads):
    """With zero steps, O is an exact two-term dot. Its small term is lost in 16-bit storage.
    A large per-channel D makes even silu(-100) * pre representable in both IO dtypes.
    """
    from attn_gym.linear._delta_rule.warpdrive.bundles.mamba2_chain import Mamba2Chain
    from attn_gym.linear._delta_rule.warpdrive.drivers.mamba2 import mamba2_forward
    from attn_gym.linear._delta_rule.warpdrive.drivers.plan import PieceTable

    lengths = [1, 0, 391 if split else 129, 3]
    active = sum(lengths)
    inputs = make_mamba2_inputs(1, active + 5, heads=heads, groups=2, head_dim=dim, state_dim=128, dtype=dtype)
    x, c, b, z, steps = (inputs[name][0] for name in ("x", "C", "B", "z", "dt"))
    x.sign_()
    x[..., 0] = 1
    steps.zero_()
    inputs.pop("dt_bias")
    c[..., 0].sign_()
    c[..., 1] = 1
    state = torch.zeros(len(lengths), heads, dim, 128, device="cuda")
    state[..., 0] = torch.arange(1, dim + 1, device="cuda")
    state[..., 1] = 2**-13
    z.round_().clamp_(-2, 2)
    z[..., 0], z[..., 1] = -100, 100
    skip = None
    if has_skip:
        skip = torch.full((heads, dim), 0.5, device="cuda")
        skip[:, 0] = 2.0**126
        inputs["D"] = skip
    else:
        inputs.pop("D")
    cu = cumulative_sequence_offsets(lengths)
    pre = torch.full_like(x, torch.nan, dtype=torch.float32)
    kwargs = {
        "initial_state": state,
        "output_final_state": False,
        "skip": skip,
        "out_gate": z,
        "pre_gate_out": pre,
    }
    if split:
        y, _ = Mamba2Chain.prefill(
            c, b, x, steps, inputs["A"], cu, table=PieceTable(3 * len(lengths)), prefixes=False, **kwargs
        )
    else:
        y, _ = mamba2_forward(c, b, x, steps * inputs["A"], steps, cu, **kwargs)

    inputs.pop("z")
    ref_pre, _ = chunk_mamba2(
        **{k: t.double() for k, t in inputs.items()},
        initial_state=state.double(),
        cu_seqlens=cu,
        impl="reference",
    )
    ref_pre = ref_pre[0, :active]
    ref_y = ref_pre * torch.nn.functional.silu(z[:active].double())
    if has_skip:
        assert ref_y[..., 0].to(dtype).ne(0).all()
    torch.testing.assert_close(pre[:active], ref_pre.float(), rtol=0, atol=0)
    torch.testing.assert_close(y[:active], ref_y.to(dtype), rtol=0, atol=0)


@pytest.mark.parametrize("split", [False, True], ids=["uncut", "chain"])
@pytest.mark.parametrize("invalid", ["alias", "shape"])
def test_raw_prefill_rejects_invalid_step_tape(split, invalid):
    from attn_gym.linear._delta_rule.warpdrive.bundles.mamba2_chain import Mamba2Chain
    from attn_gym.linear._delta_rule.warpdrive.drivers.mamba2 import mamba2_forward
    from attn_gym.linear._delta_rule.warpdrive.drivers.plan import PieceTable

    inputs = make_mamba2_inputs(1, 7, heads=1, groups=1, state_dim=128)
    c, b, x, dt = (inputs[name][0] for name in ("C", "B", "x", "dt"))
    cu = cumulative_sequence_offsets([7])
    tape = dt.view_as(dt) if invalid == "alias" else dt.new_empty(dt.numel())
    with pytest.raises(ValueError, match=f"dt_eff_out.*{invalid}"):
        if split:
            Mamba2Chain.prefill(
                c,
                b,
                x,
                dt,
                inputs["A"],
                cu,
                table=PieceTable(2),
                prefixes=False,
                initial_state=None,
                output_final_state=False,
                skip=None,
                out_gate=None,
                dt_eff_out=tape,
            )
        else:
            mamba2_forward(c, b, x, None, dt, cu, a=inputs["A"], dt_eff_out=tape)


@pytest.mark.parametrize("layout", ["strided_channels", "misaligned_rows"])
def test_training_normalizes_z_for_vector_loads(layout):
    """The driver rejects rows unsafe for 16-byte loads; the public operator normalizes them."""
    from attn_gym.linear._delta_rule.warpdrive.drivers.mamba2 import mamba2_forward

    inputs = make_mamba2_inputs(1, 7, heads=2, groups=1, state_dim=128)
    z = inputs.pop("z")
    if layout == "strided_channels":
        view = torch.stack((z, torch.full_like(z, torch.nan)), -1)[..., 0]
    else:
        view = torch.nn.functional.pad(z, (0, 1), value=torch.nan)[..., :-1]
    x, dt, b, c = (inputs[name][0] for name in ("x", "dt", "B", "C"))
    with pytest.raises(ValueError, match="out_gate.*stride"):
        mamba2_forward(
            c,
            b,
            x,
            dt * inputs["A"],
            dt,
            cumulative_sequence_offsets([7]),
            out_gate=view[0],
            pre_gate_out=torch.empty_like(x, dtype=torch.float32),
        )
    inputs["x"].requires_grad_()
    expected, _ = warpdrive(**inputs, z=z, dt_softplus=True)
    actual, _ = warpdrive(**inputs, z=view, dt_softplus=True)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize(
    ("lengths", "initial", "final", "gate"),
    [
        ((0, 63, 6145, 1), True, True, "training"),
        ((0, 63, 6145, 1), False, True, "inference"),
        ((0, 63, 6145, 1), False, False, None),
        ((1, 0, 3), False, True, "training"),
        ((0, 0), True, True, "training"),
    ],
    ids=[
        "ragged-chain-state",
        "ragged-chain-inference-gate",
        "ragged-chain-no-state",
        "short",
        "all-empty",
    ],
)
def test_packed_forward(lengths, initial, final, gate, dtype):
    active = sum(lengths)
    # All-empty offsets may still arrive with enough physical capacity to select a chain.
    capacity = active + 7 if active else 4096
    inputs = make_mamba2_inputs(1, capacity, heads=2, groups=1, state_dim=128, dtype=dtype)
    for name in ("x", "dt", "B", "C", "z"):
        inputs[name][:, active:] = torch.nan
    # Weak decay makes an omitted piece carry visible deep into the long sequence.
    inputs["A"] *= 1e-3
    if initial:
        inputs["initial_state"] = random_state(len(lengths), 2, 64, 128)
    if gate is None:
        inputs.pop("z")
    inputs["x"].requires_grad_(gate == "training")
    kwargs = {
        "cu_seqlens": cumulative_sequence_offsets(lengths),
        "dt_softplus": True,
        "output_final_state": final,
    }
    y, state = warpdrive(**inputs, **kwargs)
    with torch.no_grad():
        ty, ts = chunk_mamba2(**inputs, **kwargs, kernel_options={"backend": "fused"})
        refs = [
            recurrent_mamba2(**{k: t.to(precision) for k, t in inputs.items()}, **kwargs, impl="reference")
            for precision in (torch.float64, torch.float32)
        ]
    assert y.shape == inputs["x"].shape and y.dtype == dtype
    assert (state is not None) == final
    values = []
    if active:
        values.append(("output", y[:, :active], ty[:, :active], *(r[0][:, :active] for r in refs)))
    if final:
        assert state.dtype == torch.float32 and state.shape == (len(lengths), 2, 64, 128)
        for i, length in enumerate(lengths):
            if not length:
                expected = inputs["initial_state"][i] if initial else torch.zeros_like(state[i])
                assert torch.equal(state[i], expected)
        values.append(("final state", state, ts, *(r[1] for r in refs)))
    for name, actual, triton, high, low in values:
        _assert_close(actual.detach(), high, low, name, dtype)
        # The two implementations may each differ from FP64 by one RMS budget.
        assert_relative_rms_within(actual, triton, name, max_eps=BACKEND_RMS_EPS_LIMIT, source_dtype=dtype)


@pytest.mark.parametrize("mode", ["affine", "prefix", "paired"])
def test_chain_carves_one_allocation(mode):
    """Mamba2Chain carves its workspace, TMA slots, and caller scratch from one allocation."""
    from attn_gym.linear._delta_rule.paged_state import tensors_overlap
    from attn_gym.linear._delta_rule.warpdrive.bundles.mamba2_chain import Mamba2Chain
    from attn_gym.linear._delta_rule.warpdrive.drivers.plan import PieceTable
    from attn_gym.linear._delta_rule.warpdrive.scratch import SCRATCH_ALIGN

    cu = cumulative_sequence_offsets([128, 256])
    extra = {"checkpoints": ((4, 4, 64, 128), torch.bfloat16), "crossing": ((384, 4), torch.float32)}
    chain = Mamba2Chain.allocate(cu, 4, PieceTable(4), mode=mode, tma_tensors=7, scratch=extra)
    assert ("state_h" in chain.buffers) == (mode != "prefix")
    assert ("state_m" in chain.buffers) == (mode != "prefix")
    base = chain.tma_slots.untyped_storage().data_ptr()
    views = [chain.tma_slots, *(v for v in chain.buffers.values() if v is not None)]
    assert all(v.untyped_storage().data_ptr() == base for v in views)
    independent = [
        chain.tma_slots,
        chain.buffers["work_items"],
        chain.buffers["work_items_summary"],
        chain.buffers["state_x"],
        chain.buffers["scheduler_all"],
        chain.buffers["checkpoints"],
        chain.buffers["crossing"],
    ]
    for view in independent:
        assert view.storage_offset() * view.element_size() % SCRATCH_ALIGN == 0
    for i, left in enumerate(independent):
        for right in independent[i + 1 :]:
            assert not tensors_overlap(left, right)
