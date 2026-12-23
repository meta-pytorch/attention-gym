# Copyright (c) 2025 Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""KDA bound to the delta-rule context-parallel recipe."""

from __future__ import annotations

from functools import partial

import torch
import torch.distributed as dist

from attn_gym.linear._delta_rule.validation import resolve_chunk_backend
from attn_gym.linear.context_parallel import (
    ContextParallelRouting,
    StagedOp,
    context_parallel_chunk,
)
from attn_gym.linear.kda.stages import chunk_kda_prepare, chunk_kda_prepare_backward
from attn_gym.linear.kda.validation import resolve_kernel_options
from attn_gym.linear.types import KDA_STAGED_OPTION_SPEC, KDAStagedOptions


def context_parallel_kda(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    gate: torch.Tensor,
    beta: torch.Tensor,
    *,
    routing: ContextParallelRouting,
    group: dist.ProcessGroup,
    scale: float | None = None,
    fastmath: bool = True,
    kernel_options: KDAStagedOptions | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run ``chunk_kda`` over this rank's span with state exchanged by all-gather.

    See ``attn_gym.linear.context_parallel.context_parallel_chunk`` for the argument contract;
    ``scale``, ``fastmath``, and ``kernel_options`` follow ``chunk_kda``, without the split
    schedules or ``device_plan``.
    Forward, backward, and their summaries share the same math policy.
    ``"backend"`` selects the kernels of the local pass and summaries as in
    ``chunk_kda_prepare``. On warpdrive, ``"exact_recompute"`` defaults to ``True``: grad mode is
    off inside the autograd function that runs the stages, so ``prepare`` cannot infer it.
    """
    options = resolve_kernel_options(kernel_options, KDA_STAGED_OPTION_SPEC, op_name="context_parallel_kda")
    if options.exact_recompute is None and resolve_chunk_backend(options.backend, q) == "warpdrive":
        kernel_options = {**(kernel_options or {}), "exact_recompute": True}
    stages = StagedOp(
        partial(chunk_kda_prepare, scale=scale, fastmath=fastmath, kernel_options=kernel_options),
        chunk_kda_prepare_backward,  # inherits the forward's options from its tape
    )
    return context_parallel_chunk(stages, q, k, v, gate, beta, routing=routing, group=group)


__all__ = ["context_parallel_kda"]
