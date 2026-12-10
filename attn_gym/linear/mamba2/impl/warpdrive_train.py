"""Warpdrive launchers for the registered Mamba2 training scan.

The prefill gate warp transforms raw steps and optionally saves them for the backward; the
output epilogue applies the skip and SiLU gate before rounding, optionally saving its FP32
residual. Training at P=64, N=128 uses 128-token checkpoints and optional direct gate
crossings. Long, underfilled training scans split into pieces.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from attn_gym._backends.arch import get_device_properties
from attn_gym._backends.cute.utils import normalize_tma_tensor, requires_int64_abi
from attn_gym.linear._delta_rule.triton.group_sum import group_sum_pair
from attn_gym.linear._delta_rule.warpdrive.bundles.mamba2_chain import Mamba2Chain
from attn_gym.linear._delta_rule.warpdrive.common import chunk_series_rows
from attn_gym.linear._delta_rule.warpdrive.drivers.mamba2_plan import mamba2_chain_plan
from attn_gym.linear._delta_rule.warpdrive.drivers.plan import counters, tma_slots, work_table
from attn_gym.linear._delta_rule.warpdrive.mamba2_bprop128 import (
    compile_mamba2_bprop128,
    get_bprop_kernel,
)
from attn_gym.linear._delta_rule.warpdrive.mamba2_chunk128 import (
    TRAIN_B_T,
    Mamba2BwdPrecision,
    N,
    P,
    exit_slot_rows,
)
from attn_gym.linear._delta_rule.warpdrive.mamba2_gate_grad import mamba2_gate_grad
from attn_gym.linear._delta_rule.warpdrive.mamba2_recompute import mamba2_recompute
from attn_gym.linear._delta_rule.warpdrive.scratch import carve
from attn_gym.linear._delta_rule.warpdrive.work_tables import build_work_table
from attn_gym.linear._delta_rule.wd_support import IO_DTYPE_NAMES
from attn_gym.linear.mamba2.impl.warpdrive import (
    chunk_forward_warpdrive,
    compact,
    pack_tokens,
    scan_packed,
    sequence_offsets,
)
from attn_gym.linear.mamba2.triton.chunk_bwd import (
    GATE_ROWS,
    mamba2_gate_bwd_kernel,
    transform_dt_grad,
)
from attn_gym.linear.mamba2.triton.chunk_fwd import locate_chunk
from attn_gym.linear.mamba2.validation import has_dt_limit, has_dt_transform
from attn_gym.warpdrive.cache.target import compile_target_scope, detect_compile_target


@triton.jit(do_not_specialize=["num_pieces", "tokens"])
def _finish_gate_kernel(
    cross, dg, w, carry, dbeta, beta, raw_dt, a, bias, cu, ddt, da_parts, dbias_parts,
    num_pieces, tokens, H: tl.constexpr, BT: tl.constexpr, BH: tl.constexpr,
    HAS_BIAS: tl.constexpr, SOFTPLUS: tl.constexpr, DT_MIN: tl.constexpr, DT_MAX: tl.constexpr,
    LIMIT: tl.constexpr, TRANSPOSED_STEP: tl.constexpr,
):  # fmt: skip
    """Differentiate the step transform, folding the gate tapes for the 128-token backward."""
    slot = tl.program_id(0).to(tl.int64)
    bos, length, chunk = locate_chunk(slot, cu, num_pieces, 0, BT, True, True)
    piece = slot - chunk - bos // BT
    row = tl.arange(0, BT)
    hs = tl.program_id(1).to(tl.int64) * BH + tl.arange(0, BH)
    token = (bos + chunk * BT + row).to(tl.int64)
    ptr = token[:, None] * H + hs[None, :]
    valid = ((chunk * BT + row) < length)[:, None] & (hs < H)[None, :]
    step_ptr = token[:, None] + hs[None, :] * tokens if TRANSPOSED_STEP else ptr
    step = tl.load(beta + step_ptr, mask=valid, other=0.0)
    if cross is not None:
        read = tl.load(dg + ptr, mask=valid, other=0.0).to(tl.float64)
        # Strictly earlier writes only: subtracting the current write from an inclusive sum
        # would erase small preceding terms in the presence of a large diagonal.
        write = tl.load(w + ptr - H, mask=valid & (row > 0)[:, None], other=0.0).to(tl.float64)
        carry_part = tl.load(carry + (slot + piece) * H + hs, mask=(hs < H) & (chunk * BT < length), other=0.0)
        dlog = tl.load(cross + ptr, mask=valid, other=0.0).to(tl.float64)
        dlog += tl.cumsum(read, axis=0, reverse=True) + tl.cumsum(write, axis=0) + carry_part[None, :]
        direct = tl.load(dbeta + ptr, mask=valid, other=0.0).to(tl.float64)
    else:
        # Row dots include both inter- and intra-chunk interactions. In their reverse
        # difference, the boundary condition is <S_out, dS_out>, not the direct carry.
        read = tl.load(dg + ptr, mask=valid, other=0.0)
        key = tl.load(w + ptr, mask=valid, other=0.0)
        carry_part = tl.load(carry + (slot + piece) * H + hs, mask=(hs < H) & (chunk * BT < length), other=0.0)
        exit_writes = tl.load(dbeta + ptr, mask=valid, other=0.0)
        exit_dot = carry_part + tl.sum(exit_writes, axis=0)
        dlog = tl.cumsum(read - key, axis=0, reverse=True) + exit_dot[None, :]
        direct = tl.where(step != 0.0, key / step, 0.0)
    rate = tl.load(a + hs, mask=hs < H, other=0.0)
    raw = tl.load(raw_dt + ptr, mask=valid, other=0.0).to(tl.float32)
    shift = tl.load(bias + hs, mask=hs < H, other=0.0)[None, :] if HAS_BIAS else 0.0
    slope = transform_dt_grad(raw, shift, SOFTPLUS, DT_MIN, DT_MAX, False)
    if LIMIT:
        # Use the gate warp's actual FP32 step. Re-evaluating softplus here can flush
        # a positive subnormal to the lower bound and incorrectly zero its gradient.
        slope = tl.where((step > DT_MIN) & (step < DT_MAX), slope, 0.0)
    d_raw = (direct + rate[None, :] * dlog) * slope
    tl.store(ddt + ptr, d_raw, mask=valid)
    da = step.to(tl.float64) * dlog
    tl.store(da_parts + slot * H + hs, tl.sum(tl.where(valid, da, 0.0), 0), hs < H)
    if HAS_BIAS:
        tl.store(dbias_parts + slot * H + hs, tl.sum(tl.where(valid, d_raw, 0.0), 0), hs < H)


@triton.jit(do_not_specialize=["rows"])
def _sum_partial_rows(parts, out, rows, NC: tl.constexpr, FIRST: tl.constexpr):
    """Reduce one parameter column in FP64, independently of the runtime tape length."""
    BLOCK: tl.constexpr = 512
    column = tl.program_id(0).to(tl.int64) - FIRST
    offsets = tl.arange(0, BLOCK)
    acc = tl.full((BLOCK,), 0.0, tl.float64)
    for block in range(tl.cdiv(rows, BLOCK)):
        row = block.to(tl.int64) * BLOCK + offsets
        acc += tl.load(parts + row * NC + column, row < rows, other=0.0).to(tl.float64)
    tl.store(out + column, tl.sum(acc, 0))


@triton.jit(do_not_specialize=["rows", "skip_rows", "tokens", "sequences"])
def _finish_parameters(
    da, dbias, dskip, out_a, out_bias, out_skip, dx, dc, db, ddt, cu,
    rows, skip_rows, tokens, sequences, H: tl.constexpr, SKIP_COLS: tl.constexpr,
    P: tl.constexpr, N: tl.constexpr, G: tl.constexpr, TAIL_BLOCK: tl.constexpr,
):  # fmt: skip
    pid = tl.program_id(0).to(tl.int64)
    if pid < H:
        _sum_partial_rows(da, out_a, rows, H, 0)
        if dbias is not None:
            _sum_partial_rows(dbias, out_bias, rows, H, 0)
    elif pid < H + SKIP_COLS:
        if dskip is not None:
            _sum_partial_rows(dskip, out_skip, skip_rows, SKIP_COLS, H)
    else:
        # The chunk kernels only write live rows. Start at the device-resident end so a
        # full pack does no stores and a large capacity tail is cleared in parallel.
        end = tl.load(cu + sequences).to(tl.int64)
        worker = pid - H - SKIP_COLS
        workers = tl.num_programs(0) - H - SKIP_COLS
        tail = tokens - end
        offsets = tl.arange(0, TAIL_BLOCK)
        for base in range(worker * TAIL_BLOCK, tail * max(G * N, H * P), workers.to(tl.int64) * TAIL_BLOCK):
            i = base + offsets
            tl.store(dc + end * (G * N) + i, 0.0, i < tail * (G * N))
            tl.store(db + end * (G * N) + i, 0.0, i < tail * (G * N))
            tl.store(dx + end * (H * P) + i, 0.0, i < tail * (H * P))
            tl.store(ddt + end * H + i, 0.0, i < tail * H)


def _output_gate(x, dy, skip, z, pre_gate, cu):
    """Return the scan cotangent, skip gradient (per-block partials when gated), and dz."""
    tokens, heads, head_dim = x.shape
    d_skip = dz = None
    if z is not None:
        blocks = triton.cdiv(tokens, GATE_ROWS)
        d_skip = None if skip is None else x.new_empty((blocks, *skip.shape), dtype=torch.float32)
        dpre = torch.empty_like(dy)
        dz = torch.empty_like(dy)
        mamba2_gate_bwd_kernel[(blocks, heads)](
            dy, z.contiguous(), pre_gate.contiguous(), x.contiguous(), dpre, dz, d_skip, cu,
            tokens, cu.numel() - 1, H=heads, P=head_dim, BLOCK_T=GATE_ROWS, BLOCK_P=head_dim,
            HAS_D=skip is not None, D_PER_CHANNEL=skip is not None and skip.ndim == 2,
            IS_VARLEN=True,
        )  # fmt: skip
        dz = dz.view_as(z)
    else:
        dpre = dy
        if skip is not None:
            valid = torch.arange(tokens, device=x.device) < cu[-1]
            product = torch.where(valid[:, None, None], dy.float() * x.float(), 0.0)
            d_skip = product.sum((0, 2) if skip.ndim == 1 else 0)
    return dpre, d_skip, dz


def _skip_grad_buffer(
    parts: torch.Tensor | None, skip: torch.Tensor | None
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Return dD's output and the row tape still to reduce, if the gate produced one."""
    if parts is None:
        return None, None
    assert skip is not None
    if parts.ndim == skip.ndim:  # The ungated gradient is already reduced.
        return parts.to(skip.dtype), None
    return skip.new_empty(skip.shape), parts


_Parameters = tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]


def _finish_gradients(
    partials: _Parameters,
    parameters: _Parameters,
    token_grads: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    cu: torch.Tensor,
    workers: int,
) -> _Parameters:
    """Reduce the A/bias/skip partials and zero only the unused token-gradient rows."""
    da, dbias, dskip = partials
    a, bias, skip = parameters
    dx, dc, db, ddt = token_grads
    tokens, heads = ddt.shape
    out_a = a.new_empty(a.shape)
    out_bias = None if bias is None else bias.new_empty(bias.shape)
    out_skip, dskip = _skip_grad_buffer(dskip, skip)
    skip_rows, skip_cols = (dskip.shape[0], out_skip.numel()) if dskip is not None else (0, 0)
    _finish_parameters[(heads + skip_cols + workers,)](
        da, dbias, dskip, out_a, out_bias, out_skip, dx, dc, db, ddt, cu,
        da.shape[0], skip_rows, tokens, cu.numel() - 1, H=heads, SKIP_COLS=skip_cols,
        P=dx.shape[-1], N=dc.shape[-1], G=dc.shape[1], TAIL_BLOCK=1024,
    )  # fmt: skip
    return out_a, out_bias, out_skip


def _scan_backward128(
    c, b, x, do, steps, a32, skip, cu, initial32, terminal32, precision: Mamba2BwdPrecision,
    *, need_dinitial: bool, has_bias: bool,
):  # fmt: skip
    tokens, heads, _ = x.shape
    seqs = cu.numel() - 1
    device = x.device
    # The summaries must precede the piece-local recompute: they seed both ends of each piece.
    plan = mamba2_chain_plan(tokens, seqs, heads, device, backward=True)
    capacity = plan.chain.slots if plan.chain else seqs
    rows = chunk_series_rows(tokens, capacity, TRAIN_B_T)
    final_bc = heads == b.shape[1]
    partial_dtype = torch.float32 if precision.fp32_partials and not final_bc else b.dtype
    # Outputs (dx, dinitial, and G==H dc/db) stay separate so callers never retain scratch.
    scratch = {
        "checkpoints": ((rows, heads, P, N), x.dtype),
        "tapes": ((5 if precision.direct_gate_grad else 3, tokens, heads), torch.float32),
        "carry": ((exit_slot_rows(tokens, capacity), heads), torch.float32),
        "crossing": ((tokens, heads), torch.float32) if precision.direct_gate_grad else None,
        "dc": None if final_bc else ((tokens, heads, N), partial_dtype),
        "db": None if final_bc else ((tokens, heads, N), partial_dtype),
        "da": ((rows, heads), torch.float64),
        "dbias": ((rows, heads), torch.float64) if has_bias else None,
    }
    if plan.chain:
        chain = Mamba2Chain.allocate(cu, heads, plan.chain, mode="paired", tma_tensors=7, scratch=scratch)
        chain.prepare_backward(b, x, c, do, steps, a32, None, cu, initial_state=initial32, final_cotangent=terminal32)
        buf = chain.buffers
        slots = chain.tma_slots
        pieces, items, count = buf["cu_pieces"], buf["work_items"], buf["main_count"]
        fwd_seed, bwd_seed = buf["state_x"], buf["state_dx_end"]
        recompute_counter, bprop_counter = buf["scheduler_series"], buf["scheduler_bwd"]
    else:
        pieces = cu
        uncut_specs = {
            "work_items": work_table(seqs * heads),
            "work_count": counters(1),
            "scheduler": counters(4),
            "tma_slots": tma_slots(tensors=7, b_t=TRAIN_B_T, keys=heads),
            **scratch,
        }
        buf = dict(zip(uncut_specs, carve(device, *uncut_specs.values()), strict=True))
        items, count, sched, slots = buf["work_items"], buf["work_count"], buf["scheduler"], buf["tma_slots"]
        build_work_table(cu, items, count, n_heads_out=heads, b_t=TRAIN_B_T, scheduler=sched, tokens=tokens)
        recompute_counter, bprop_counter = sched[:2], sched[2:]
        fwd_seed, bwd_seed = initial32, terminal32

    checkpoints = buf["checkpoints"]
    mamba2_recompute(
        b,
        x,
        steps,
        a32,
        None,
        items,
        count,
        recompute_counter,
        checkpoints,
        state_in=fwd_seed,
        max_ctas=plan.num_sm,
        tma_slots=slots,
    )
    if final_bc:
        dc = b.new_empty(tokens, heads, N, dtype=partial_dtype)
        db = torch.empty_like(dc)
    else:
        dc, db = buf["dc"], buf["db"]
    dx = x.new_empty(tokens, heads, P)
    if precision.direct_gate_grad:
        dbeta, w, dg, beta, prefix = buf["tapes"].unbind()
    else:
        # Row-dot writes no direct crossing tapes; its finalization reads the step tape.
        dbeta, w, dg = buf["tapes"].unbind()
        beta = prefix = None
    carry = buf["carry"]
    dinitial = None
    if need_dinitial and initial32 is not None:
        if plan.chain:
            # The table routes the first piece's write (an empty sequence's included) to its
            # original sequence index, so every row is written.
            dinitial = steps.new_empty(seqs, heads, P, N)
        else:
            # The uncut table omits empty sequences: pass their cotangents through unchanged.
            dinitial = (
                torch.zeros_like(initial32, memory_format=torch.contiguous_format)
                if terminal32 is None
                else terminal32.clone(memory_format=torch.contiguous_format)
            )
    op = get_bprop_kernel(
        IO_DTYPE_NAMES[x.dtype],
        precision=precision,
        has_d=skip is not None,
        scalar_d=skip is not None and skip.ndim == 1,
        has_seed=bwd_seed is not None,
        write_dstate=dinitial is not None,
        final_bc=final_bc,
    )
    compile_mamba2_bprop128(op)(
        c,
        b,
        x,
        do,
        steps,
        a32,
        items,
        count,
        bprop_counter,
        checkpoints,
        dc,
        db,
        dx,
        dbeta,
        w,
        dg,
        carry,
        beta,
        prefix,
        bwd_seed,
        dinitial,
        None if skip is None else _int32_layout(compact(skip.float())),
        slots,
        min(plan.num_sm, items.shape[0]),
    )
    crossing = (
        mamba2_gate_grad(c, b, x, do, beta, prefix, pieces, out=buf["crossing"]) if precision.direct_gate_grad else None
    )
    # Direct crossings finalize against the gate warp's token-major step copy.
    step_tape = beta if precision.direct_gate_grad else steps
    return dx, db, dc, dinitial, (crossing, dg, w, carry, dbeta), step_tape, pieces, buf["da"], buf["dbias"]


def _int32_layout(tensor: torch.Tensor) -> torch.Tensor:
    """The backward's logical extents fit in int32, but callers' strided views need not."""
    return tensor.clone(memory_format=torch.contiguous_format) if requires_int64_abi(tensor) else tensor


def chunk_fwd(
    x, dt, A, B, C, D, z, initial_state, dt_bias, cu_seqlens, dt_softplus, dt_min, dt_max,
    training, scan_grads, autotune, *, output_final_state,
) -> tuple[torch.Tensor, ...]:  # fmt: skip
    """Return output, optional final state, pre-gate residual and flat FP32 step tape."""
    limits = (dt_min, dt_max)
    pre = steps = None
    if not training:
        y, final = chunk_forward_warpdrive(
            x, dt, A, B, C, D, z, initial_state, dt_bias=dt_bias, dt_softplus=dt_softplus,
            dt_limit=limits, cu_seqlens=cu_seqlens, output_final_state=output_final_state,
        )  # fmt: skip
    else:
        batch, length, heads, dim = x.shape
        tokens = batch * length
        # The gate warp owns adjacent tokens of a single head on both writes and reads.
        if scan_grads and has_dt_transform(dt_bias, dt_softplus, *limits):
            steps = x.new_empty((heads, tokens), dtype=torch.float32).mT
        if z is not None:
            pre = x.new_empty((tokens, heads, dim), dtype=torch.float32)
        y, final = scan_packed(
            x, dt, A, B, C, D, z, cu_seqlens, dt_bias, dt_softplus, limits, split=True,
            training=True, initial_state=initial_state, output_final_state=output_final_state,
            pre_gate_out=pre, dt_eff_out=steps,
        )  # fmt: skip
    pre = x.new_empty(0) if pre is None else pre.view_as(x)
    tape = x.new_empty(0, dtype=torch.float32) if steps is None else steps.mT.view(-1)
    output = y.view_as(x)
    return (output, pre, tape) if final is None else (output, final, pre, tape)


def chunk_bwd(
    x, dt, A, B, C, D, z, initial_state, dt_bias, cu_seqlens, pre_gate, dt_eff, d_output,
    d_final_state, dt_softplus, dt_min, dt_max, scan_grads, need_dinitial, autotune,
    bwd_range_safe, bwd_fp32_partials, bwd_direct_gate_grad,
) -> tuple[torch.Tensor, ...]:  # fmt: skip
    """Return compact gradients in schema order, with an empty tensor per omitted gradient."""
    with torch.cuda.device(x.device), compile_target_scope(detect_compile_target(x.device.index)):
        cu = sequence_offsets(x, cu_seqlens)
        xp = pack_tokens(x)
        do = d_output.reshape(xp.shape).contiguous()
        dpre, dskip_parts, dz = _output_gate(xp, do, D, z, pre_gate, cu)
        if not scan_grads:
            dskip, parts = _skip_grad_buffer(dskip_parts, D)
            if parts is not None:
                _sum_partial_rows[(D.numel(),)](parts, dskip, parts.shape[0], D.numel(), 0)
            grads = (None, None, None, None, None, dskip, dz, None, None)
        else:
            c, b, xp, dpre = (
                _int32_layout(t) for t in (pack_tokens(C), pack_tokens(B), xp, normalize_tma_tensor(dpre))
            )
            tokens, heads, _ = xp.shape
            initial, terminal = (
                None if s is None else _int32_layout(normalize_tma_tensor(s.float()))
                for s in (initial_state, d_final_state)
            )
            raw = compact(dt.reshape(tokens, heads))
            # The forward saved transformed steps head-major; raw steps stay token-major.
            head_major_steps = dt_eff.numel() != 0
            steps = dt_eff.view(heads, tokens).mT if head_major_steps else _int32_layout(raw.float())
            a32 = compact(A.float())
            precision = Mamba2BwdPrecision(
                range_safe=bwd_range_safe,
                fp32_partials=bwd_fp32_partials,
                direct_gate_grad=bwd_direct_gate_grad,
            )
            dx, db, dc, dinitial, tapes, step_tape, pieces, da, dbias = _scan_backward128(
                c, b, xp, dpre, steps, a32, D, cu, initial, terminal, precision,
                need_dinitial=need_dinitial, has_bias=dt_bias is not None,
            )  # fmt: skip
            capacity = pieces.numel() - 1
            rows = chunk_series_rows(tokens, capacity, TRAIN_B_T)
            ddt = dt.new_empty((tokens, heads))
            _finish_gate_kernel[(rows, triton.cdiv(heads, 8))](
                *tapes, step_tape, raw, a32, None if dt_bias is None else compact(dt_bias.float()),
                pieces, ddt, da, dbias, capacity, tokens, H=heads, BT=TRAIN_B_T, BH=8,
                HAS_BIAS=dt_bias is not None, SOFTPLUS=dt_softplus, DT_MIN=dt_min, DT_MAX=dt_max,
                LIMIT=has_dt_limit(dt_min, dt_max),
                TRANSPOSED_STEP=head_major_steps and step_tape is steps,
            )  # fmt: skip
            da, dbias, dskip = _finish_gradients(
                (da, dbias, dskip_parts),
                (A, dt_bias, D),
                (dx, dc, db, ddt),
                cu,
                get_device_properties(x.device).multi_processor_count,
            )
            if dc.shape[1] != b.shape[1]:
                dc, db = group_sum_pair(dc, db, heads // b.shape[1], out_dtype=b.dtype)
            grads = (
                dx.view_as(x),
                ddt.view_as(dt),
                da,
                db.view_as(B),
                dc.view_as(C),
                dskip,
                dz,
                dbias,
                dinitial.to(initial_state.dtype) if need_dinitial and dinitial is not None else None,
            )
    return tuple(x.new_empty(0) if grad is None else grad for grad in grads)


__all__ = ["chunk_bwd", "chunk_fwd"]
