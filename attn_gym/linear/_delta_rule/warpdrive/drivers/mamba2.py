# SPDX-License-Identifier: BSD-3-Clause

"""Torch driver for the warpdrive Mamba2 (SSD) forward.

At P=64, N=128, long, underfilled scans with non-paged state (dense or packed) can split into
pieces: inference enters each piece through a direct prefix from the original seed, training
through 128-token affine summaries. Paged state uses the uncut table because its pool routes
and fresh/null masks address original sequences, not piece slots. Both uncut routes retain the
value split for P=128.
"""

from __future__ import annotations

import torch

from attn_gym._backends.arch import get_device_properties
from attn_gym._backends.cute.utils import align_tensor_base, normalize_tma_tensor
from attn_gym.warpdrive.cache.target import compile_target_scope, detect_compile_target

from ..bundles.mamba2_chain import Mamba2Chain, normalize_dense_state
from ..bundles.mamba2_forward import build_mamba2_forward
from ..contract import validate_dt_eff_out, validate_mamba2_steps, validate_pre_gate_out
from ..mamba2_chunk128 import N, P
from ..mamba2_decay import NO_DT_LIMIT, SCAN_B_T
from .mamba2_plan import mamba2_chain_plan
from .plan import ForwardPlan, int32, tma_slots, work_item_table


def mamba2_forward(
    c: torch.Tensor,
    b: torch.Tensor,
    x: torch.Tensor,
    gate: torch.Tensor | None,
    dt: torch.Tensor,
    cu_seqlens: torch.Tensor,
    *,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    state_indices: torch.Tensor | None = None,
    has_initial_state: torch.Tensor | None = None,
    skip: torch.Tensor | None = None,
    out_gate: torch.Tensor | None = None,
    pre_gate_out: torch.Tensor | None = None,
    a: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    dt_softplus: bool = False,
    dt_limit: tuple[float, float] = NO_DT_LIMIT,
    dt_eff_out: torch.Tensor | None = None,
    split: bool = False,
    training: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Packed SSD scan of ``c, b [T, G, N]`` and ``x [T, H, P]`` with the natural-log decay
    ``gate = dt * A`` and step sizes ``dt``, both ``[T, H]`` FP32. Returns the output
    ``y [T, H, P]``, ``(S C + skip * x) * silu(out_gate)`` in FP32 before its rounding (the
    optional ``skip`` is the FP32 ``[H, P]`` D, ``out_gate`` the ``[T, H, P]`` z), and the
    ``[sequences, H, P, N]`` FP32 final state. With a dense gated output, ``pre_gate_out`` can
    also receive ``S C + skip * x`` in FP32. Alternatively pass ``gate=None``, per-head ``a``
    and raw FP32 ``dt`` to prepare the steps inside the scan. With ``split=True`` the planner
    can cut long sequences with non-paged state, using direct prefixes for inference or affine
    summaries for training.

    ``state_indices`` switches to paged state: ``initial_state`` is a ``[slots, H, P, N]`` pool
    that sequence ``s`` reads from and writes back to slot ``state_indices[s]`` in place
    (``common.resolve_paged_state``: non-positive routes produce zero output and leave the pool
    untouched; the optional uint8 ``has_initial_state`` marks fresh slots).
    """
    if (gate is None) == (a is None):
        raise ValueError("pass either a prepared gate or per-head A for raw steps")
    if a is None and (
        dt_bias is not None or dt_softplus or dt_limit != NO_DT_LIMIT or dt_eff_out is not None
    ):
        raise ValueError("only raw steps accept a step transform")
    c, b, x, dt, cu_seqlens = (align_tensor_base(t) for t in (c, b, x, dt, cu_seqlens))
    gate, a, dt_bias = (None if t is None else align_tensor_base(t) for t in (gate, a, dt_bias))
    skip = None if skip is None else align_tensor_base(skip)
    if out_gate is not None:
        # Callers supplying a residual opt into the strict vector layout validated below.
        out_gate = (
            align_tensor_base(out_gate)
            if pre_gate_out is not None
            else normalize_tma_tensor(out_gate)
        )
    paged = state_indices is not None
    if paged and (initial_state is None or output_final_state):
        raise ValueError("paged state needs the pool as initial_state and no final state")
    if not paged and has_initial_state is not None:
        raise ValueError("has_initial_state requires state_indices")
    tokens, _, dim_k = c.shape
    heads, dim_v = x.shape[1], x.shape[2]
    num_seqs = cu_seqlens.shape[0] - 1
    device = x.device
    num_sm = get_device_properties(device).multi_processor_count
    if split and not paged and a is not None and (dim_v, dim_k) == (P, N):
        inference = not training
        candidate = mamba2_chain_plan(
            tokens, num_seqs, heads, device, backward=False, inference=inference
        )
        if candidate.chain:
            with (
                torch.cuda.device(device),
                compile_target_scope(detect_compile_target(device.index)),
            ):
                result = Mamba2Chain.prefill(
                    c, b, x, dt, a, cu_seqlens, pieces=candidate.pieces, prefixes=inference,
                    initial_state=initial_state, output_final_state=output_final_state,
                    skip=skip, out_gate=out_gate, pre_gate_out=pre_gate_out,
                    dt_bias=dt_bias, dt_softplus=dt_softplus, dt_limit=dt_limit,
                    dt_eff_out=dt_eff_out,
                )  # fmt: skip
                if result is not None:
                    return result
    plan = ForwardPlan.uncut(num_seqs, heads, dim_v, num_sm)
    if a is not None:
        validate_mamba2_steps(x, dt, a, dt_bias, dt_limit)
    if pre_gate_out is not None:
        validate_pre_gate_out(
            pre_gate_out, out_gate, x, c, b, gate, dt, cu_seqlens, initial_state, skip, a, dt_bias
        )
    if dt_eff_out is not None:
        validate_dt_eff_out(
            dt_eff_out, dt, c, b, x, a, dt_bias, cu_seqlens, initial_state, skip, out_gate,
            pre_gate_out, state_indices, has_initial_state,
        )  # fmt: skip
    if not paged:
        initial_state = normalize_dense_state(initial_state)
    y = torch.empty(tokens, heads, dim_v, dtype=x.dtype, device=device)
    final_state = None
    if output_final_state:
        # The compacted table skips empty sequences: their rows start at the entry state.
        if initial_state is not None:
            final_state = initial_state.clone(memory_format=torch.contiguous_format)
        else:
            final_state = torch.zeros(
                num_seqs, heads, dim_v, dim_k, dtype=torch.float32, device=device
            )
    state_out = initial_state if paged else final_state
    work_items = work_item_table(num_seqs * heads * plan.tiles_per_head, device)
    slots = tma_slots(tensors=4, b_t=SCAN_B_T, keys=heads * plan.tiles_per_head, device=device)
    with torch.cuda.device(device), compile_target_scope(detect_compile_target(device.index)):
        compiled = build_mamba2_forward(
            c=c,
            b=b,
            x=x,
            gate=gate,
            dt=dt,
            y=y,
            state_in=initial_state,
            state_out=state_out,
            paged_state=paged,
            has_initial_state=has_initial_state,
            tiles_per_head=plan.tiles_per_head,
            num_sm=plan.num_sm,
            skip=skip,
            out_gate=out_gate,
            pre_gate_out=pre_gate_out,
            a=a,
            dt_bias=dt_bias,
            dt_softplus=dt_softplus,
            dt_limit=dt_limit,
            dt_eff_out=dt_eff_out,
        )
        compiled(
            c,
            b,
            x,
            dt if gate is None else gate,
            a if gate is None else dt,
            y,
            cu_seqlens,
            initial_state,
            state_out,
            state_indices,
            has_initial_state,
            work_items,
            int32(1, device),
            int32(2, device),
            slots,
            skip,
            out_gate,
            pre_gate_out,
            dt_bias,
            dt_eff_out,
        )
    return y, final_state
