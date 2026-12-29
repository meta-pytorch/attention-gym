# SPDX-License-Identifier: BSD-3-Clause

"""Caller-owned, fixed-layout paged forwards shared by GDN and KDA.

The builders run the public and operator checks without dispatching. Reuse checks the layout and
properties that may change even for identical layouts, then binds new tensors to the saved launch.
Keep the optional warpdrive backend behind the same lazy import as the registered operator.
"""

from __future__ import annotations

from collections.abc import Callable
from types import ModuleType
from typing import Literal

import torch

from attn_gym._backends.cute.utils import TMA_ALIGNMENT_BYTES, tensor_supports_tma
from attn_gym.linear._delta_rule.operand_layout import check_packed_forward
from attn_gym.linear._delta_rule.paged_call import (
    PagedChunkArgs,
    paged_output_rows,
    validate_paged_operator_call,
)
from attn_gym.linear._delta_rule.paged_state import PagedState, validate_paged_output_storage, validate_pool_aliasing
from attn_gym.linear._delta_rule.state_checkpoints import state_checkpoint_op_args
from attn_gym.linear._delta_rule.validation import require_inference_only

Family = Literal["KDA", "GDN"]
_INFERENCE_ONLY = "paged chunk plans are inference-only; call under torch.no_grad() or torch.inference_mode()"


_PLAN_TYPES = (torch.Tensor, torch.nn.Parameter)


def _require_eager_plan() -> None:
    """Plans launch the kernels directly, which neither torch.compile nor a dispatch mode sees."""
    if torch.compiler.is_compiling() or torch._C._len_torch_dispatch_stack():
        raise RuntimeError("paged chunk plans run eagerly, outside torch.compile and dispatch modes")


def _kernel_base(tensor: torch.Tensor) -> int | None:
    """The address a plan hands the kernels for ``tensor``, or None when it cannot. Plans bypass the
    dispatcher, so they take only exact strided tensors whose storage holds their values (no lazy
    negation, and no null storage as of a ZeroTensor or a functionalized tensor) at an element-aligned base."""
    if type(tensor) not in _PLAN_TYPES or tensor.layout != torch.strided or tensor.is_neg():
        return None
    base, size = tensor.data_ptr(), tensor.element_size()
    # A view of a null storage starts at its offset, not at zero.
    if base % size or (tensor.numel() and base == tensor.storage_offset() * size):
        return None
    return base


def _layout(arg, check_alignment: bool = True):
    """Type, shape, strides, dtype, device and base alignment of a tensor or each tensor of a container,
    else the typed value; ``None`` for a tensor without a ``_kernel_base``, which matches no plan. The
    kernels may assume a TMA-aligned base of a floating-point tensor, and assume only element alignment of
    the integer and mask vectors."""
    if isinstance(arg, tuple):
        return type(arg), *map(_layout, arg)
    if not isinstance(arg, torch.Tensor):
        return type(arg), arg
    base = _kernel_base(arg)
    if base is None:
        return None
    aligned = base % TMA_ALIGNMENT_BYTES == 0 if check_alignment and arg.is_floating_point() else None
    return type(arg), arg.shape, arg.stride(), arg.dtype, arg.device, aligned


def _layouts(family: Family, args: PagedChunkArgs) -> tuple:
    # Both KDA bundles load beta at element alignment. GDN's scalar gate and beta use 16 bytes.
    return tuple(_layout(t, family != "KDA" or name != "beta") for name, t in zip(args._fields, args))


def require_plannable(args: PagedChunkArgs) -> None:
    """Raise unless planning runs eagerly on tensors with a ``_kernel_base`` only. Call it before
    any other check reads ``args``."""
    _require_eager_plan()
    for name, arg in zip(args._fields, args):
        for tensor in arg if isinstance(arg, tuple) else (arg,):
            if isinstance(tensor, torch.Tensor) and _kernel_base(tensor) is None:
                raise ValueError(
                    "a paged chunk plan takes only strided torch.Tensor and nn.Parameter arguments whose "
                    f"storage holds their values at an element-aligned base; {name} is not"
                )


class PagedChunkPlan:
    """A reusable warpdrive launch for one layout of either paged GDN or paged KDA.

    Build with :func:`~attn_gym.linear.paged_chunk_gdn_plan` or :func:`~attn_gym.linear.paged_chunk_kda_plan`
    and pass as ``plan=`` to the matching operation. The plan owns scratch, not the tensors it was built
    with. It fixes kernel options and GDN's scale, but each call reads the current tensors, including
    lengths, routes and checkpoint requests. With ``device_plan=True``, eligible layouts keep scratch
    for both schedules so CUDA graph replays can choose between them from the current lengths.

    Use packed FP16 or BF16 Q/K/V with FP32 gate and beta and no replay state. Plans run eagerly, outside
    ``torch.compile`` and dispatch modes. Each tensor must keep its type, shape, strides, dtype and device,
    and each floating-point base its 16-byte alignment class, except for KDA beta. KDA beta and
    routing vectors can start at any element.
    A layout mismatch raises ``ValueError`` before the call moves state.

    Scratch is allocated on the building stream. Order calls on one plan (including CUDA graph replays);
    use one plan per concurrent stream. Before a first call on another stream, make that stream wait on
    the building stream. Keep the plan alive until its last call completes and as long as a graph that
    captured it. A plan is not thread-safe.
    """

    def __init__(self, family: Family, launch: Callable[..., None], args: PagedChunkArgs) -> None:
        self._family = family
        self._launch = launch
        self._layouts = _layouts(family, args)


def run_paged_plan(plan: PagedChunkPlan, family: Family, args: PagedChunkArgs) -> torch.Tensor:
    """Check the call against the plan, then launch it on the current stream."""
    _require_eager_plan()
    if not isinstance(plan, PagedChunkPlan) or plan._family != family:
        op = f"paged_chunk_{family.lower()}"
        raise ValueError(f"{op} needs a plan from {op}_plan")
    layouts = _layouts(family, args)
    if layouts != plan._layouts:
        name, got, want = next(row for row in zip(args._fields, layouts, plan._layouts) if row[1] != row[2])
        raise ValueError(f"{name} does not match the plan: got {got}, planned {want}")
    q, k, v, gate, beta, state_cache, state_indices, cu_seqlens, has_initial_state, state_checkpoints, out = args
    mutated = (state_cache,) if state_checkpoints is None else (state_cache, state_checkpoints.state_pool)
    require_inference_only((q, k, v, gate, beta, *mutated), _INFERENCE_ONLY)
    # The normal path's address checks (``validate_paged_chunk_call``, ``validate_paged_operator_call``).
    state = PagedState(state_cache, state_indices, has_initial_state, state_checkpoints)
    read_only = (q, k, v, gate, beta, cu_seqlens)
    validate_pool_aliasing(state_cache, read_only + state.routing)
    if out is None:
        out = rows = v.new_empty(v.shape)
    else:
        rows = paged_output_rows(out, v, q.dtype)
        validate_paged_output_storage(rows, read_only + state.operands)
    plan._launch(q, k, v, gate, beta, rows, cu_seqlens, state)
    torch.autograd.graph.increment_version((*mutated, out))
    return out


def build_paged_plan(
    family: Family,
    args: PagedChunkArgs,
    backend: str,
    load: Callable[[torch.Tensor], ModuleType],
    *,
    scale: float,
    batch_invariant: bool,
    device_plan: bool,
    **options,
) -> PagedChunkPlan:
    """Run the packed operator's checks and build its launch, without the operator's casts or copies."""
    op = f"paged_chunk_{family.lower()}_plan"
    if backend != "warpdrive":
        raise ValueError(f"{op} needs the warpdrive backend; this call resolves to {backend}")
    q, k, v, gate, beta, pool, routes, cu, resumed, checkpoints, out = args
    require_inference_only((q, k, v, gate, beta, pool), _INFERENCE_ONLY)
    if cu is None:
        raise ValueError(f"{op} needs cu_seqlens: dense batches are packed into a copy")
    check_packed_forward(family, q, k, v, gate, beta, None, cu, scale, False, batch_invariant, False, device_plan)
    launcher = load(q)
    state, rows = validate_paged_operator_call(
        q,
        k,
        v,
        gate,
        beta,
        pool,
        routes,
        resumed,
        cu,
        v.new_empty(v.shape) if out is None else out,
        *state_checkpoint_op_args(checkpoints),
    )
    # Scalar operands use contiguous heads, not TMA. The GDN bundles require aligned bases.
    for name, tensor in zip(args._fields[:5], args[:5], strict=True):
        scalar = name == "beta" or (name == "gate" and family == "GDN")
        if scalar:
            supported = tensor.stride(-1) == 1 and (family == "KDA" or tensor.data_ptr() % TMA_ALIGNMENT_BYTES == 0)
            layout = "contiguous heads" + (" and a 16-byte aligned base" if family == "GDN" else "")
        else:
            supported = tensor_supports_tma(tensor)
            layout = "contiguous channels and a 16-byte aligned base and outer strides"
        if not supported:
            raise ValueError(f"a planned call cannot read {name} in place: it needs {layout}")
    launch = launcher.ForwardLaunch.paged(
        q,
        k,
        v,
        gate,
        beta,
        rows,
        cu,
        state,
        scale=scale,
        batch_invariant=batch_invariant,
        device_plan=device_plan,
        **options,
    )
    return PagedChunkPlan(family, launch, args)
