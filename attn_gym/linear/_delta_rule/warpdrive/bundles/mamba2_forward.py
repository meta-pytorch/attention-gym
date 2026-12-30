# SPDX-License-Identifier: BSD-3-Clause

"""One compiled launch for the uncut Mamba2 forward: the work-table prologue (``work_tables``)
and the prefill (``mamba2_prefill``), issued from a single host as the GDN uncut forward
(``gdn_warmup_forward``) does, so the Python side crosses into the DSL once per call."""

from functools import partial

import cuda.bindings.driver as cuda
import cutlass
from cutlass import cute

from attn_gym._backends.cute.utils import requires_int64_abi
from attn_gym.warpdrive.cache import (
    compile_tvm_ffi,
    get_compile_target,
    jit_cache,
    make_fake_strided_tensor,
)

from .. import work_tables
from ..common import CUTE_NAMES
from ..contract import get_dtype, paged_state_align
from ..mamba2_decay import NO_DT_LIMIT, SCAN_B_T, step_name_suffix
from ..mamba2_prefill import Mamba2Prefill
from ..scratch import cute_views, warmup_specs
from ..state_rows import state_align_suffix
from .tvm_ffi import (
    make_counter_signature,
    make_dynamic_signature_tensor,
    make_paged_route_signatures,
    paged_pool_signature,
    scratch_signature,
)

OPT_LEVEL = 2


def scratch_specs(tokens, num_seqs, heads_out, item_rows, tiles_per_head: int, split: bool = False):
    """The launch's scratch (``scratch.warmup_specs``): the driver allocates it, the launch views it."""
    return warmup_specs(
        tokens,
        num_seqs,
        heads_out,
        item_rows,
        b_t=SCAN_B_T,
        tiles_per_head=tiles_per_head,
        slot_tensors=4,
        split=split,
    )


@cute.jit
def mamba2_forward_host(
    prefill_cfg: cutlass.Constexpr,
    use_int64_offsets: cutlass.Constexpr[bool],
    c: cute.Tensor,
    b: cute.Tensor,
    x: cute.Tensor,
    gate: cute.Tensor,
    dt: cute.Tensor,
    y: cute.Tensor,
    cu_seqlens: cute.Tensor,
    state_in: cute.Tensor | None,
    state_out: cute.Tensor | None,
    state_indices: cute.Tensor | None,
    has_initial_state: cute.Tensor | None,
    scratch: cute.Tensor,
    item_rows: cutlass.Int64,
    skip: cute.Tensor | None,
    out_gate: cute.Tensor | None,
    pre_gate_out: cute.Tensor | None,
    dt_bias: cute.Tensor | None,
    dt_eff_out: cute.Tensor | None,
    stream: cuda.CUstream,
) -> None:
    """``prefill_cfg`` is ``(op, num_sms)``; ``gate`` is the natural-log decay ``dt * A``,
    or raw steps when the gate warp prepares them (in which case ``dt`` holds per-head A).
    ``scratch`` holds the ``scratch_specs`` buffers."""
    op, num_sms = prefill_cfg
    specs = scratch_specs(
        cutlass.Int64(gate.shape[0]),
        cutlass.Int64(cu_seqlens.shape[0]) - 1,
        cutlass.Int64(gate.shape[1]),
        item_rows,
        op.tiles_per_head,
    )
    views = cute_views(scratch, specs, use_int64_offsets)
    # There is no longest-first scheduling decision when every row has its own CTA.
    max_ctas = cutlass.min(cutlass.Int32(num_sms), cutlass.Int32(views["work_items"].shape[0]))
    work_tables.launch_work_table(
        SCAN_B_T,
        cutlass.Int32(gate.shape[1]) * cutlass.Int32(op.tiles_per_head),
        cutlass.Int32(gate.shape[0]),
        cu_seqlens,
        None,
        views["work_count"],
        views["work_items"],
        views["scheduler"],
        stream,
        num_ctas=num_sms,
        state_indices=state_indices if cutlass.const_expr(has_initial_state is not None) else None,
        has_initial_state=has_initial_state,
    )
    op.launch(
        c,
        b,
        x,
        gate,
        (dt, dt_bias, dt_eff_out) if cutlass.const_expr(op.raw_dt) else dt,
        y,
        state_in,
        state_out,
        state_indices,
        has_initial_state,
        None,
        views["work_items"],
        views["work_count"],
        views["scheduler"],
        views["tma_slots"],
        cutlass.Float32(1.0),
        max_ctas,
        stream,
        skip=skip,
        out_gate=out_gate,
        pre_gate_out=pre_gate_out,
    )


@jit_cache
def _compile_mamba2_forward(
    io_dtype,
    state_dtype,
    num_sms: int,
    use_initial_state: bool,
    store_final_state: bool,
    paged_state: bool,
    has_initial_state: bool,
    d_k: int,
    d_v: int,
    tiles_per_head: int,
    use_int64_offsets: bool,
    state_align: int = 16,
    has_skip: bool = False,
    has_out_gate: bool = False,
    save_pre_gate: bool = False,
    raw_dt: bool = False,
    has_dt_bias: bool = False,
    dt_softplus: bool = False,
    dt_limit: tuple[float, float] = NO_DT_LIMIT,
    save_dt: bool = False,
):
    """Compile the uncut Mamba2 forward for one static configuration (dtypes, state flags,
    head dims, d_v split, int64 extents, paged row alignment, step transform, skip, gate and
    optional training tapes); every extent is symbolic."""
    extent = cute.sym_int64 if use_int64_offsets else cute.sym_int
    tensor = partial(make_dynamic_signature_tensor, use_int64_offsets=use_int64_offsets)

    def state():
        if paged_state:
            return paged_pool_signature(state_dtype, extent, state_align)
        return tensor(state_dtype, 4, assumed_align=state_align)

    op = Mamba2Prefill(
        CUTE_NAMES[io_dtype],
        CUTE_NAMES[state_dtype],
        d_k,
        d_v // tiles_per_head,
        tiles_per_head,
        use_initial_state,
        store_final_state,
        paged_state,
        state_align,
        has_skip=has_skip,
        has_out_gate=has_out_gate,
        save_pre_gate=save_pre_gate,
        raw_dt=raw_dt,
        has_dt_bias=has_dt_bias,
        dt_softplus=dt_softplus,
        dt_limit=dt_limit,
        save_dt=save_dt,
    )
    routes, mask = (None, None)
    if paged_state:
        routes, mask = make_paged_route_signatures(extent(), has_initial_state=has_initial_state)
    flags = (num_sms, use_initial_state, store_final_state, paged_state, has_initial_state)
    flags += (d_k, d_v, tiles_per_head, use_int64_offsets, has_skip, has_out_gate)
    name = "mamba2_forward_" + "_".join(str(int(flag)) for flag in flags)
    name += f"_{CUTE_NAMES[io_dtype]}_{CUTE_NAMES[state_dtype]}" + state_align_suffix(state_align)
    name += "_savepre" * save_pre_gate
    name += "_rawdt" * raw_dt + step_name_suffix(has_dt_bias, dt_softplus, dt_limit, save_dt)
    # A scalar D per head can be broadcast across channels without a copy.
    skip_sig = None
    if has_skip:
        skip_sig = make_fake_strided_tensor(cutlass.Float32, (extent(), extent()), contiguous_dim=None)
    return compile_tvm_ffi(
        mamba2_forward_host,
        (op, num_sms),
        use_int64_offsets,
        *(tensor(io_dtype, 3) for _ in range(3)),  # C, B, x
        tensor(cutlass.Float32, 2),  # dt * A or raw dt
        tensor(cutlass.Float32, 1 if raw_dt else 2),  # A or effective dt
        tensor(io_dtype, 3),  # y
        make_counter_signature(extent()),  # cu_seqlens
        state() if use_initial_state else None,
        state() if store_final_state else None,
        routes,
        mask,
        scratch_signature(),
        cutlass.Int64(0),  # item_rows
        skip_sig,
        tensor(io_dtype, 3) if has_out_gate else None,  # z
        tensor(cutlass.Float32, 3) if save_pre_gate else None,
        tensor(cutlass.Float32, 1) if has_dt_bias else None,
        make_fake_strided_tensor(cutlass.Float32, (extent(), extent()), contiguous_dim=0) if save_dt else None,
        name=name,
        opt_level=OPT_LEVEL,
        gpu_arch=get_compile_target().gpu_arch,
    )


def build_mamba2_forward(
    *,
    c,
    b,
    x,
    gate,
    dt,
    y,
    state_in,
    state_out,
    paged_state,
    has_initial_state,
    tiles_per_head,
    num_sm,
    skip,
    out_gate,
    pre_gate_out,
    a=None,
    dt_bias=None,
    dt_softplus=False,
    dt_limit=NO_DT_LIMIT,
    dt_eff_out=None,
    scratch_int64: bool = False,
):
    """The compiled launch over one call's buffers: compiled (and persisted) once per static
    configuration, so every shape-dependent value is a launch argument."""
    state_src = state_in if state_in is not None else state_out
    state_dtype = get_dtype(state_src.dtype) if state_src is not None else cutlass.Float32
    return _compile_mamba2_forward.by_args(
        get_dtype(x.dtype),
        state_dtype,
        int(num_sm),
        state_in is not None,
        state_out is not None,
        bool(paged_state),
        has_initial_state is not None,
        int(c.shape[2]),
        int(x.shape[2]),
        int(tiles_per_head),
        requires_int64_abi(
            c,
            b,
            x,
            gate,
            dt,
            y,
            state_in,
            state_out,
            skip,
            out_gate,
            pre_gate_out,
            a,
            dt_bias,
            dt_eff_out,
        )
        or scratch_int64,
        paged_state_align(state_in) if paged_state else 16,
        skip is not None,
        out_gate is not None,
        pre_gate_out is not None,
        a is not None,
        dt_bias is not None,
        dt_softplus,
        dt_limit,
        dt_eff_out is not None,
    )
