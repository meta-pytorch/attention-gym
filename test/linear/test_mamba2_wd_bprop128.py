# SPDX-License-Identifier: BSD-3-Clause

"""128-token Mamba2 bprop against an FP64 token recurrence.

Supply entering checkpoints independently and fold each protocol's published tapes in FP64 so
state regeneration and gate finalization cannot hide a backward-kernel error.
"""

from __future__ import annotations

import math
from importlib.util import find_spec
from itertools import pairwise
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

pytest.importorskip("cutlass.cute")

from attn_gym.linear._delta_rule.warpdrive.mamba2_chunk128 import (
    FULL_BWD_PRECISION,
    TRAIN_B_T,
    Mamba2BwdPrecision,
    N,
    P,
    exit_slot_rows,
)
from attn_gym.linear.mamba2.api import NO_DT_LIMIT, resolve_dt
from attn_gym.testing.kda import assert_relative_rms_within, cumulative_sequence_offsets
from attn_gym.testing.mamba2 import make_mamba2_inputs, runs_warpdrive

from .test_mamba2_numerics import evaluate as public_gradients
from .test_mamba2_wd_ranges import ATOL, CASES, LIMITS, RTOL, _case

pytestmark = pytest.mark.skipif(not runs_warpdrive(), reason="bprop128 requires CuTeDSL and SM100")


@pytest.mark.parametrize("kernel", ["recompute", "bprop_summary", "gate_grad", "bprop128"])
def test_backward_compile_cache_is_independent_of_prefill(kernel):
    from attn_gym.warpdrive.cache._key import module_closure

    name = f"attn_gym.linear._delta_rule.warpdrive.mamba2_{kernel}"
    deps = {p.stem for p in module_closure(Path(find_spec(name).origin))}
    assert "mamba2_decay" in deps
    assert deps.isdisjoint({"mamba2_prefill", "gdn_prefill", "gdn_prefill_gmem"})


def fp64_grads(c, b, x, gate, dt, d_skip, do, cu_seqlens, state_in, dstate_in, heads):
    """FP64 gradients of ``<y, do> + <S_final, dstate_in>`` by autograd of the recurrence."""
    groups = b.shape[1]
    leaves = [t.double().requires_grad_() for t in (c, b, x, gate, dt)]
    c64, b64, x64, g64, dt64 = leaves
    s0 = None if state_in is None else state_in.double().requires_grad_()
    rep = heads // groups
    cs, bs = c64.repeat_interleave(rep, 1), b64.repeat_interleave(rep, 1)
    loss = 0.0
    for seq, (start, end) in enumerate(pairwise(cu_seqlens.tolist())):
        state = torch.zeros(heads, x.shape[2], b.shape[2], dtype=torch.float64, device=c.device)
        if s0 is not None:
            state = s0[seq]
        for t in range(start, end):
            u = (dt64[t, :, None] * x64[t])[:, :, None] * bs[t][:, None, :]
            state = g64[t].exp()[:, None, None] * state + u
            y = torch.einsum("hpn,hn->hp", state, cs[t])
            loss = loss + (y * do[t].double()).sum()
        if dstate_in is not None:
            loss = loss + (state * dstate_in[seq].double()).sum()
    if d_skip is not None:
        loss = loss + (d_skip.double() * x64 * do.double()).sum()
    grads = torch.autograd.grad(loss, [*leaves] + ([s0] if s0 is not None else []))
    return grads


def _steps(data, opts):
    bias = data.get("dt_bias")
    return resolve_dt(
        data["dt"][0].double(),
        None if bias is None else bias.double(),
        opts.get("dt_softplus", False),
        opts.get("dt_limit", NO_DT_LIMIT),
    )


def _checkpoints(data, cu, step):
    """The state *before* each chunk, rounded once from an FP64 token walk. Poison slack."""
    from attn_gym.linear._delta_rule.warpdrive.common import chunk_series_rows

    x, b = data["x"][0], data["B"][0].double()
    tokens, heads, _ = x.shape
    rows = chunk_series_rows(tokens, len(cu) - 1, TRAIN_B_T)
    tape = x.new_full((rows, heads, P, N), math.nan)
    b = b.repeat_interleave(heads // b.size(1), dim=1)
    for seq, (start, end) in enumerate(pairwise(cu.tolist())):
        state = (
            x.new_zeros((heads, P, N), dtype=torch.float64)
            if "initial_state" not in data
            else data["initial_state"][seq].double()
        )
        for pos in range(start, end, TRAIN_B_T):
            tape[start // TRAIN_B_T + seq + (pos - start) // TRAIN_B_T] = state
            if pos + TRAIN_B_T < end:
                for t in range(pos, pos + TRAIN_B_T):
                    decay = (step[t] * data["A"].double()).exp()
                    state = (
                        state * decay[:, None, None]
                        + (x[t].double() * step[t, :, None])[:, :, None] * b[t, :, None]
                    )
    return tape


def _launch(
    data,
    do,
    cu,
    ds_end,
    opts,
    *,
    checked=False,
    max_ctas=None,
    explicit_empty=False,
    regenerate=False,
    partial_offset=0,
    precision=FULL_BWD_PRECISION,
):
    from attn_gym.linear._delta_rule.warpdrive.common import chunk_series_rows, uncut_work_items
    from attn_gym.linear._delta_rule.warpdrive.mamba2_bprop128 import (
        compile_mamba2_bprop128,
        get_bprop_kernel,
    )
    from attn_gym.linear._delta_rule.warpdrive.ragged import new_tma_slots
    from attn_gym.linear._delta_rule.wd_support import IO_DTYPE_NAMES

    x, b, c, dt = (data[key][0] for key in ("x", "B", "C", "dt"))
    tokens, heads, _ = x.shape
    items, count = uncut_work_items(cu, heads, b_t=TRAIN_B_T, dstate_dst="initial_state" in data)
    if explicit_empty:
        # The default uncut planner compacts empties. An explicit empty row exercises zero trips
        # on the SAME persistent CTA as the odd- and even-trip items around it.
        empty = [
            [seq, h, 0, 0, 0, 0, lo, hi, seq, seq]
            for seq, (lo, hi) in enumerate(pairwise(cu.tolist()))
            if lo == hi
            for h in range(heads)
        ]
        assert empty
        items = torch.cat((items[:1], items.new_tensor(empty), items[1:]))
        count = count + len(empty)
    # The training backward consumes either raw, untransformed [T,H] steps or the forward's
    # token-contiguous transformed tape, not the forward's raw-step transform arguments.
    prepared = resolve_dt(
        dt, data.get("dt_bias"), opts.get("dt_softplus", False), opts.get("dt_limit", NO_DT_LIMIT)
    )
    if prepared is not dt:
        prepared = prepared.T.contiguous().T
    if regenerate:
        from attn_gym.linear._delta_rule.warpdrive.mamba2_recompute import (
            mamba2_recompute,
        )

        rows = chunk_series_rows(tokens, len(cu) - 1, TRAIN_B_T)
        ckpt = x.new_full((rows, heads, P, N), math.nan)
        mamba2_recompute(
            b,
            x,
            prepared,
            data["A"],
            None,
            items,
            count,
            cu.new_zeros(2),
            ckpt,
            num_sequences=len(cu) - 1,
            state_in=data.get("initial_state"),
            max_ctas=max_ctas,
        )
    else:
        ckpt = _checkpoints(data, cu, _steps(data, opts))
    out = {k: torch.full_like(dt, math.nan) for k in ("dbeta", "w", "dg")}
    if precision.direct_gate_grad:
        out["beta"], out["g"] = torch.full_like(dt, math.nan), torch.full_like(dt, math.nan)
    out["dx"] = torch.full_like(x, math.nan)
    final_bc = heads == b.shape[1]
    partials = dt if precision.fp32_partials and not final_bc else x
    for key in ("dc", "db"):
        storage = partials.new_full((tokens, heads, N + 2 * partial_offset), math.nan)
        out[key] = storage[..., partial_offset : partial_offset + N]
    out["carry"] = dt.new_full((exit_slot_rows(tokens, len(cu) - 1), heads), math.nan)
    ds0 = None
    if "initial_state" in data:
        ds0 = torch.full_like(data["initial_state"], math.nan)
        # A compacted empty row has no work; its passthrough belongs to the caller.
        if not explicit_empty:
            for seq, (lo, hi) in enumerate(pairwise(cu.tolist())):
                if lo == hi:
                    ds0[seq] = 0 if ds_end is None else ds_end[seq]
        out["dstate0"] = ds0
    d = data.get("D")
    check_options = {}
    if checked:
        check_options = {
            "checked": True,
            "alias_check": "strict" if precision.direct_gate_grad else "warn",
            "liveness_check": "strict",
        }
    op = get_bprop_kernel(
        IO_DTYPE_NAMES[x.dtype],
        precision=precision,
        final_bc=final_bc,
        has_d=d is not None,
        scalar_d=d is not None and d.ndim == 1,
        has_seed=ds_end is not None,
        write_dstate=ds0 is not None,
        **check_options,
    )
    if max_ctas is None:
        max_ctas = torch.cuda.get_device_properties(x.device).multi_processor_count
    compile_mamba2_bprop128(op)(
        c,
        b,
        x,
        do,
        prepared,
        data["A"],
        items,
        count,
        cu.new_zeros(2),
        ckpt,
        *(out[k] for k in ("dc", "db", "dx", "dbeta", "w", "dg", "carry")),
        out.get("beta"),
        out.get("g"),
        ds_end,
        ds0,
        d,
        new_tma_slots(op.tma_slot_rows(heads), x.device),
        min(max_ctas, items.shape[0]),
    )
    if checked:
        from attn_gym.testing.warpdrive import assert_checked_pipeline

        # The raw dq_read and u_ready waits order the row-dot U'/dQ overlay.
        assert_checked_pipeline(
            op,
            tma=("q", "k", "x", "o", "s"),
            waive_alias=None if precision.direct_gate_grad else ("u", "dq"),
        )
    return out


def _crossings(out, c, b, x, do, cu):
    """Strictly crossing pairs evaluated in FP64 on the kernel's published beta/g tapes."""
    tokens, heads = out["g"].shape
    result = out["g"].new_empty((tokens, heads), dtype=torch.float64)
    group_size = heads // b.size(1)
    b, c = (v.double().repeat_interleave(group_size, dim=1) for v in (b, c))
    for start, end in pairwise(cu.tolist()):
        for pos in range(start, end, TRAIN_B_T):
            s = slice(pos, min(pos + TRAIN_B_T, end))

            g, beta, q, k, dy, v = (
                t[s].transpose(0, 1).double() for t in (out["g"], out["beta"], c, b, do, x)
            )
            r = q @ k.transpose(-2, -1)
            z = dy @ v.transpose(-2, -1)
            i = torch.arange(g.size(1), device=g.device)
            valid = i[:, None] > i
            e = (g[:, :, None] - g[:, None, :]).masked_fill(~valid, -math.inf).exp2()
            pairs = torch.where(valid, r * z * e * beta[:, None], 0.0)
            # Prefix in columns EXCLUDES k, suffix in rows INCLUDES k. Their diagonal is
            # sum_{j < k <= i} pairs[i,j].
            exclusive = F.pad(pairs.cumsum(-1)[:, :, :-1], (1, 0))
            result[s] = exclusive.flip((1,)).cumsum(1).flip((1,)).diagonal(dim1=1, dim2=2).T
    return result


def _add_inter_terms(crossing, out, cu):
    """Exclude each key's own write by indexing, never by subtracting two inclusive sums."""
    da = torch.empty_like(crossing, dtype=torch.float64)
    for seq, (start, end) in enumerate(pairwise(cu.tolist())):
        for chunk, pos in enumerate(range(start, end, TRAIN_B_T)):
            s = slice(pos, min(pos + TRAIN_B_T, end))
            dg = out["dg"][s].double().flip((0,)).cumsum(0).flip((0,))
            w = F.pad(out["w"][s].double().cumsum(0)[:-1], (0, 0, 1, 0))
            da[s] = crossing[s] + dg + w + out["carry"][start // TRAIN_B_T + 2 * seq + chunk]
    return da


def _natural_gate_gradient(out, c, b, x, do, cu):
    return _add_inter_terms(_crossings(out, c, b, x, do, cu), out, cu)


def _rowdot_gate_gradient(out, cu):
    """Recover each log-decay gradient from the exit-state dot and the suffix of row dots."""
    gate = torch.empty_like(out["dg"], dtype=torch.float64)
    for seq, (start, end) in enumerate(pairwise(cu.tolist())):
        for chunk, pos in enumerate(range(start, end, TRAIN_B_T)):
            s = slice(pos, min(end, pos + TRAIN_B_T))
            carry = out["carry"][start // TRAIN_B_T + 2 * seq + chunk]
            exit_dot = carry + out["dbeta"][s].double().sum(0)
            differences = out["dg"][s].double() - out["w"][s].double()
            gate[s] = exit_dot + differences.flip((0,)).cumsum(0).flip((0,))
    return gate


def _evaluate(data, do, cu, ds_end, opts, *, precision=FULL_BWD_PRECISION, **launch_opts):
    from attn_gym.linear._delta_rule.triton.group_sum import group_sum

    x, b, c = (data[k][0] for k in ("x", "B", "C"))
    heads, groups = x.size(1), b.size(1)
    step = _steps(data, opts)
    gate = step * data["A"].double()
    out = _launch(data, do, cu, ds_end, opts, precision=precision, **launch_opts)
    actual = {"x": out["dx"]}
    for name, tile in (("B", out["db"]), ("C", out["dc"])):
        actual[name] = (
            tile if heads == groups else group_sum(tile, heads // groups, out_dtype=b.dtype)
        )
    if precision.direct_gate_grad:
        beta = out["beta"].double()
        actual["gate"] = _natural_gate_gradient(out, c, b, x, do, cu)
        actual["dbeta"] = out["dbeta"]
    else:
        beta = step
        actual["gate"] = _rowdot_gate_gradient(out, cu)
        actual["dbeta"] = torch.where(beta != 0, out["w"].double() / beta, 0.0)
    skip = data.get("D")
    if skip is not None:
        skip = skip.reshape(heads, -1)
    grads = fp64_grads(c, b, x, gate, step, skip, do, cu, data.get("initial_state"), ds_end, heads)
    expected = dict(zip(("C", "B", "x", "gate", "dbeta"), grads[:5], strict=True))
    if "dstate0" in out:
        actual["initial_state"], expected["initial_state"] = out["dstate0"], grads[5]
    # A raw step has an independent direct derivative even when A or the step itself is zero.
    for vals, steps in ((actual, beta), (expected, step)):
        vals["A"] = (steps * vals["gate"]).sum(0)
        partial = vals["dbeta"].double() + data["A"].double() * vals["gate"]
        raw = data["dt"][0].double().requires_grad_()
        bias = data.get("dt_bias")
        inputs = [raw] if bias is None else [raw, bias.double().requires_grad_()]
        transformed = resolve_dt(
            raw,
            None if bias is None else inputs[1],
            opts.get("dt_softplus", False),
            opts.get("dt_limit", NO_DT_LIMIT),
        )
        derivatives = torch.autograd.grad(transformed, inputs, partial)
        vals.update(zip(("dt", "dt_bias")[: len(inputs)], derivatives, strict=True))
    if precision.direct_gate_grad:
        expected_g = torch.empty_like(step)
        for lo, hi in pairwise(cu.tolist()):
            for begin in range(lo, hi, TRAIN_B_T):
                s = slice(begin, min(hi, begin + TRAIN_B_T))
                expected_g[s] = gate[s].cumsum(0) * math.log2(math.e)
        for key, value in (("beta", step), ("g", expected_g)):
            torch.testing.assert_close(out[key].double(), value, rtol=2e-5, atol=2e-7)
    return actual, expected


def _set_skip(data: dict[str, torch.Tensor], ndim: int) -> None:
    if ndim == 0:
        del data["D"]
    elif ndim == 2:
        heads, dim = data["x"].shape[-2:]
        data["D"] = torch.randn(heads, dim, device=data["x"].device)


def _random(lengths, dtype, weak_decay=False, groups=1, skip_ndim=1, **launch_opts):
    torch.manual_seed(773)
    cu = cumulative_sequence_offsets(lengths)
    data = make_mamba2_inputs(1, sum(lengths), heads=2, groups=groups, dtype=dtype, state_dim=N)
    data.pop("z")  # standalone bprop consumes the post-output-gate dO
    if weak_decay:
        data["A"].fill_(-0.002)  # the entry seed still matters at later chunk boundaries
    _set_skip(data, skip_ndim)
    data["initial_state"] = torch.randn(len(lengths), 2, P, N, device="cuda")
    ds = torch.randn_like(data["initial_state"])
    do = torch.randn_like(data["x"][0])
    actual, expected = _evaluate(data, do, cu, ds, {"dt_softplus": True}, **launch_opts)
    eps = torch.finfo(dtype).eps
    for k, ref in expected.items():
        err = (actual[k].double() - ref).abs()
        # The accumulating gradients include up to three low-precision operands (rounded
        # entering state, scaled intermediate tiles, and the rounded public result).
        assert_relative_rms_within(actual[k], ref, k, max_eps=2, source_dtype=dtype)
        assert err.max() <= 4 * eps * ref.abs().max(), k
    return actual


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_ragged_grouped_gradients(dtype):
    _random([1, 127, 0, 128, 129, 387], dtype, explicit_empty=True, max_ctas=1)


def test_ordinary_range_bprop_with_io_partials():
    # Shared B/C heads can also request IO-dtype partials before the group reduction.
    _random(
        [7, 129],
        torch.bfloat16,
        weak_decay=True,
        precision=Mamba2BwdPrecision(range_safe=False, fp32_partials=False),
    )


def test_regenerated_series_with_retained_seed():
    # Distinguishes padded rows from compact chunk indices: three chunks after an empty row.
    _random([3, 0, 257, 129], torch.bfloat16, weak_decay=True, regenerate=True, max_ctas=1)


PROTOCOLS = pytest.mark.parametrize(
    ("precision", "groups", "skip_ndim"),
    [
        pytest.param(
            Mamba2BwdPrecision(range_safe=safe, fp32_partials=wide, direct_gate_grad=direct),
            groups,
            skip_ndim,
            id=f"{gate}-{protocol}",
        )
        for direct, gate in ((True, "direct"), (False, "rowdot"))
        for safe, wide, groups, skip_ndim, protocol in (
            (True, True, 1, 1, "range_safe-fp32_bc-scalar_skip"),
            (True, True, 2, 2, "range_safe-final_bc-channel_skip"),
            (False, True, 1, 0, "ordinary-fp32_bc-no_skip"),
            (False, False, 2, 2, "ordinary-final_bc-channel_skip"),
        )
    ],
)
IO_DTYPES = pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])


@PROTOCOLS
@IO_DTYPES
def test_checked_zero_one_and_wrapping_trips(dtype, precision, groups, skip_ndim):
    _random(
        [1, 0, 129, 385],
        dtype,
        groups=groups,
        precision=precision,
        weak_decay=True,
        skip_ndim=skip_ndim,
        checked=True,
        explicit_empty=True,
        max_ctas=1,
    )


@PROTOCOLS
@IO_DTYPES
def test_compile_reuse(dtype, precision, groups, skip_ndim):
    from attn_gym.linear._delta_rule.warpdrive.mamba2_bprop128 import compile_mamba2_bprop128

    compile_mamba2_bprop128.cache_clear()
    shapes = ([1], [16], [1, 0, 129])
    for lengths in shapes:
        cu = cumulative_sequence_offsets(lengths)
        data = make_mamba2_inputs(
            1, sum(lengths), heads=2, groups=groups, dtype=dtype, state_dim=N
        )
        del data["dt_bias"]
        _set_skip(data, skip_ndim)
        data["dt"].fill_(1)
        data["A"].zero_()
        for name in ("B", "C"):
            data[name].zero_()
            data[name][..., 0] = 1
        # With B=C=e0 and no state, each output reads all preceding x plus its own skip.
        do = torch.ones_like(data["x"][0])
        out = _launch(data, do, cu, None, {}, precision=precision)
        counts = torch.cat([torch.arange(n, 0, -1, device=do.device) for n in lengths])
        expected = counts[:, None, None].expand_as(do)
        if skip_ndim:
            expected = expected + data["D"].reshape(2, -1)
        torch.testing.assert_close(out["dx"], expected.to(dtype), rtol=0, atol=0)
    info = compile_mamba2_bprop128.cache_info()
    assert (info.currsize, info.hits + info.misses) == (1, len(shapes)), info


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("balanced", [True, False], ids=["balanced", "unbalanced"])
def test_range_contract(case, balanced):
    with torch.device("cuda"):
        data, cot = CASES[case](balanced)
    for key in data.keys() & {"B", "C", "initial_state"}:
        data[key] = F.pad(data[key], (0, N - data[key].size(-1)))
    ds = None if len(cot) == 1 else F.pad(cot[1], (0, N - cot[1].size(-1)))
    cu = cumulative_sequence_offsets([data["x"].size(1)])
    actual, expected = _evaluate(data, cot[0][0], cu, ds, {})
    limited = {name for name in data if (case, balanced, name) in LIMITS}
    if limited:
        # The documented narrow-tile losses are not carte blanche: the port's worst error
        # must not exceed the pinned Triton backend's on the identical operands.
        fused = public_gradients(
            data,
            [cot[0]] if ds is None else [cot[0], ds],
            None,
            cu_seqlens=cu,
            kernel_options={"backend": "fused", "autotune": False},
        )
    for name in data:
        if name in limited:
            ref = expected[name]
            fused_err = (fused[name].reshape_as(ref).double() - ref).abs().max()
            assert (actual[name].double() - ref).abs().max() <= fused_err, name
        else:
            ref = expected[name].to(actual[name].dtype).double()
            torch.testing.assert_close(
                actual[name].double(),
                ref,
                rtol=RTOL,
                atol=ATOL,
                msg=lambda msg, key=name: f"{key}: {msg}",
            )


@pytest.mark.parametrize("source", ["inter", "intra"])
@pytest.mark.parametrize("sign", [1, -1], ids=["overflow", "underflow"])
def test_zero_step_write_gradient_contracts_before_unscaling(source, sign):
    with torch.device("cuda"):
        data, cot = _case(1, [0.0], -1.0, final=source == "inter", state_dim=N)
    data["x"][..., 0] = 2.0 ** (-80 * sign)
    if source == "inter":
        data["B"][..., 0] = cot[1][..., 0, 0] = 2.0 ** (80 * sign)
    else:
        data["B"][..., 0] = data["C"][..., 0] = 2.0 ** (50 * sign)
        cot[0][..., 0] = 2.0 ** (60 * sign)
    ds = cot[1] if source == "inter" else None
    out = _launch(data, cot[0][0], cumulative_sequence_offsets([1]), ds, {})
    # The raw write derivative is 2**(+/-160) before contracting with x.
    assert out["dbeta"].item() == 2.0 ** (80 * sign)
    for key in ("dx", "db"):
        assert (out[key] == 0).all(), key


@pytest.mark.parametrize(
    ("gradient", "query"), [("C", 0), ("A", 0), ("A", -2)], ids=["C", "A", "A-nonzero-query"]
)
def test_decayed_entry_read_has_finite_gradients(gradient, query):
    with torch.device("cuda"):
        data, cot = _case(1, [100 * math.log(2)], -1.0, initial_state=True, state_dim=N)
    data["initial_state"][..., 37, 79] = cot[0][..., 37] = 2.0**80
    data["C"][..., 79] = query
    # Raw dO @ S is 2**160, but dC is 2**60. Its dot with the query feeds dA.
    actual, expected = _evaluate(data, cot[0][0], cumulative_sequence_offsets([1]), None, {})
    torch.testing.assert_close(actual[gradient].double(), expected[gradient], rtol=RTOL, atol=0)


@pytest.mark.parametrize(
    ("log2_decay", "state", "terminal", "carry"),
    [
        pytest.param(-80, 2.0**100, 2.0**-120, 2.0**-100, id="underflowed-cotangent"),
        pytest.param(1100, 0.0, 0.0, 0.0, id="zero-times-growth"),
    ],
)
def test_carry_survives_unrepresentable_intermediate(log2_decay, state, terminal, carry):
    with torch.device("cuda"):
        data, (dy, ds) = _case(
            1, [-log2_decay * math.log(2)], -1.0, initial_state=True, final=True, state_dim=N
        )
    data["initial_state"][..., 0, 0] = state
    ds[..., 0, 0] = terminal
    out = _launch(data, dy[0], cumulative_sequence_offsets([1]), ds, {})
    assert out["carry"][0, 0].item() == pytest.approx(carry, rel=2e-5, abs=0)
    # The propagated state cotangent itself rounds to zero in both cases.
    assert (out["dstate0"] == 0).all()


def test_pitched_terminal_writes_compact_initial_gradient():
    with torch.device("cuda"):
        data, (dy,) = _case(1, [0.0], -1.0, initial_state=True, state_dim=N)
        ds = torch.arange(P * (N + 8), dtype=torch.float32).view(1, 1, P, N + 8)[..., :N]
    out = _launch(data, dy[0], cumulative_sequence_offsets([1]), ds, {})
    assert out["dstate0"].is_contiguous()
    torch.testing.assert_close(out["dstate0"], ds, atol=0, rtol=0)


@pytest.mark.parametrize("large_term", ["diagonal", "final_write"])
def test_decay_does_not_differentiate_own_write(large_term):
    data = make_mamba2_inputs(1, 2, heads=1, groups=1, state_dim=N, dtype=torch.bfloat16)
    for key in ("z", "D", "dt_bias"):
        data.pop(key)
    for key in ("x", "B", "C"):
        data[key].zero_()
        data[key][..., 0] = 1
    data["dt"].fill_(1)
    data["A"].fill_(-1)
    do = data["x"][0].clone()
    ds_end = None
    if large_term == "diagonal":
        do[0, 0, 0] = 1e8
    else:
        do.zero_()
        data["x"][0, 1, 0, 0] = 1e8
        ds_end = data["dt"].new_zeros((1, 1, P, N))
        ds_end[..., 0, 0] = 1
    cu = cumulative_sequence_offsets([2])
    out = _launch(data, do, cu, ds_end, {})
    da = _natural_gate_gradient(out, data["C"][0], data["B"][0], data["x"][0], do, cu)
    # The large term does not cross a decay. Only token 0's unit write crosses token 1.
    torch.testing.assert_close(da[:, 0], da.new_tensor([0, math.exp(-1)]), rtol=RTOL, atol=0)


def test_steep_span_needs_both_halves():
    """The full 128-token span is 155 log2 units; neither half alone requires splitting."""
    data = make_mamba2_inputs(1, TRAIN_B_T, heads=1, groups=1, state_dim=N)
    for key in ("z", "D", "dt_bias"):
        data.pop(key)
    for key in ("x", "B", "C"):
        data[key].zero_()
    data["C"][0, -1, 0, 0] = 1
    data["initial_state"] = data["dt"].new_zeros((1, 1, P, N))
    data["initial_state"][..., 0, 0] = 2.0**60
    data["dt"].fill_(155 * math.log(2) / TRAIN_B_T)
    data["A"].fill_(-1.0)
    do = torch.zeros_like(data["x"][0])
    do[-1, 0, 0] = 2.0**60
    out = _launch(data, do, cumulative_sequence_offsets([TRAIN_B_T]), None, {})
    decay = (-data["dt"][0, :, 0].double().sum()).exp()
    for key, last, restored in (
        ("dc", (-1, 0, 0), 2.0**120),
        ("dg", (-1, 0), 2.0**120),
        ("dstate0", (0, 0, 0, 0), 2.0**60),
    ):
        torch.testing.assert_close(out[key][last].double(), restored * decay, rtol=RTOL, atol=0)


def test_fp16_decay_after_contraction():
    """Narrowing U'=x*2^-26 or O'=dO*2^-26 erases the representable inter gradients."""
    with torch.device("cuda"):
        data = make_mamba2_inputs(1, 2, heads=1, groups=1, state_dim=N, dtype=torch.float16)
        for key in ("z", "D", "dt_bias"):
            data.pop(key)
        for key in ("x", "B", "C"):
            data[key].zero_()
        data["x"][0, 0, 0, 0] = 1
        data["dt"].fill_(1)
        data["A"].fill_(-26 * math.log(2))
        data["initial_state"] = torch.zeros((1, 1, P, N))
        data["initial_state"][..., 0, 0] = 2.0**14
    out = _launch(data, data["x"][0], cumulative_sequence_offsets([2]), data["initial_state"], {})
    for key in ("dc", "db"):
        expected = torch.zeros_like(out[key])
        expected[0, 0, 0] = 2.0**-12
        torch.testing.assert_close(out[key], expected, rtol=2e-5, atol=0)


def test_fp32_pre_gate_and_post_gate_cotangent():
    """A finite FP16 output can have a pre-z residual too large for the activation dtype.

    Drive bprop128 with the actual production gate epilogue: dz uses the FP32 residual,
    dD the unrounded gated cotangent, and only the scan/skip dx sees the FP16 cotangent.
    """
    from attn_gym.linear.mamba2.triton.chunk_bwd import GATE_ROWS, mamba2_gate_bwd_kernel

    data = make_mamba2_inputs(1, 1, heads=1, groups=1, state_dim=N, dtype=torch.float16)
    data.pop("dt_bias")
    for key in ("B", "C"):
        data[key].zero_()
        data[key][..., 0] = 1
    data["x"].fill_(1)
    data["dt"].fill_(1)
    data["A"].zero_()
    data["z"].fill_(0.01)
    data["D"] = data["dt"].new_full((1, P), 0.25)
    data["D"][:, : P // 2] = 1e5
    cu = cumulative_sequence_offsets([1])
    x, z = (data[key][0] for key in ("x", "z"))
    dy, do, dz = torch.ones_like(x), torch.empty_like(x), torch.empty_like(x)
    # For this one-token scan B=C=e0 and beta=1, the state read is exactly x.
    pre = x.float() * (1 + data["D"])
    assert pre.max() > torch.finfo(x.dtype).max
    dD = torch.empty_like(pre)
    mamba2_gate_bwd_kernel[(1, 1)](
        dy,
        z,
        pre,
        x,
        do,
        dz,
        dD,
        cu,
        1,
        1,
        H=1,
        P=P,
        BLOCK_T=GATE_ROWS,
        BLOCK_P=P,
        HAS_D=True,
        D_PER_CHANNEL=True,
        IS_VARLEN=True,
    )
    out = _launch(data, do, cu, None, {})
    ref = public_gradients(data, [dy[None]], torch.float64, cu_seqlens=cu)
    for name, value in (("x", out["dx"][None]), ("z", dz[None]), ("D", dD[0])):
        torch.testing.assert_close(
            value.double(), ref[name], rtol=2 * torch.finfo(value.dtype).eps, atol=0
        )


def test_strided_partials_with_only_16_byte_alignment():
    """A storage offset of four floats is valid for the wide-partial ABI."""
    data = make_mamba2_inputs(1, 7, heads=2, groups=1, state_dim=N, dtype=torch.bfloat16)
    do = torch.randn_like(data["x"][0])
    cu = cumulative_sequence_offsets([3, 4])
    aligned = _launch(data, do, cu, None, {})
    offset = _launch(data, do, cu, None, {}, partial_offset=4)
    for key in ("dc", "db"):
        assert offset[key].data_ptr() % 32 == 16
        torch.testing.assert_close(offset[key], aligned[key], rtol=0, atol=0)


def test_fp32_group_partials_survive_cancellation():
    data = make_mamba2_inputs(1, 1, heads=2, groups=1, state_dim=N, dtype=torch.float16)
    for key in ("z", "D", "dt_bias"):
        data.pop(key)
    data["x"].fill_(1)
    data["A"].zero_()
    data["dt"].fill_(1)
    for key in ("B", "C"):
        data[key].zero_()
        data[key][..., 0] = 1024
    do = torch.full_like(data["x"][0], 2)
    do[:, 1] = -2
    out = _launch(data, do, cumulative_sequence_offsets([1]), None, {})
    for key in ("dc", "db"):
        assert out[key].dtype == torch.float32
        head_partials = out[key].new_tensor([[131072.0, -131072.0]])
        torch.testing.assert_close(out[key][..., 0], head_partials, rtol=0, atol=0)


def test_signed_and_zero_steps_have_direct_write_derivatives():
    with torch.device("cuda"):
        data, cot = CASES["causal_mask"](True)
    for name in ("B", "C"):
        data[name] = torch.zeros(1, 2, 1, N, dtype=torch.bfloat16, device="cuda")
        data[name][..., 0] = 1
    data["dt"][0, :, 0] = data["dt"].new_tensor([0.0, -1.0])
    data["A"].zero_()
    out = _launch(data, cot[0][0], cumulative_sequence_offsets([2]), None, {})
    torch.testing.assert_close(
        out["dx"][:, 0, 0], out["dx"].new_tensor([0.0, -1.0]), rtol=0, atol=0
    )
    torch.testing.assert_close(
        out["dbeta"][:, 0], out["dbeta"].new_tensor([2.0, 1.0]), rtol=0, atol=0
    )


@PROTOCOLS
@IO_DTYPES
def test_production_ptx(tmp_path, dtype, precision, groups, skip_ndim):
    from attn_gym.linear._delta_rule.warpdrive.mamba2_bprop128 import (
        compile_mamba2_bprop128,
        get_bprop_kernel,
    )
    from attn_gym.linear._delta_rule.wd_support import IO_DTYPE_NAMES
    from attn_gym.testing.warpdrive import assert_state_pipeline_ptx

    op = get_bprop_kernel(
        IO_DTYPE_NAMES[dtype],
        precision=precision,
        final_bc=groups == 2,
        has_d=skip_ndim != 0,
        scalar_d=skip_ndim == 1,
        has_seed=True,
        write_dstate=True,
    )
    assert_state_pipeline_ptx(tmp_path, compile_mamba2_bprop128, op)
