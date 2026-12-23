# Copyright (c) 2025 Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Inference-only KDA wrappers for recurrent prefill and fused decode.

The vector-gate prefill specialization uses the shared recurrent delta-rule scan;
use ``chunk_kda`` for training.
"""

from __future__ import annotations

from functools import partial

import torch

from attn_gym.linear._delta_rule.decode import GateTransform, launch_recurrent_delta_rule_decode
from attn_gym.linear._delta_rule.recurrent import (
    GateKind,
    recurrent_fwd_cuda,
    recurrent_fwd_no_state_cuda,
    recurrent_fwd_paged_cuda,
)

# Recurrent KDA is the vector-gate specialization of the shared scan.
_kda_recurrent_fwd_cuda = partial(recurrent_fwd_cuda, gate_kind=GateKind.VECTOR)
_kda_recurrent_fwd_no_state_cuda = partial(recurrent_fwd_no_state_cuda, gate_kind=GateKind.VECTOR)
_kda_recurrent_fwd_paged_cuda = partial(recurrent_fwd_paged_cuda, gate_kind=GateKind.VECTOR)


def _kda_recurrent_decode_cuda(
    packed_qkv: torch.Tensor,
    raw_gate: torch.Tensor,
    raw_beta: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    state_cache: torch.Tensor,
    state_indices: torch.Tensor,
    has_initial_state: torch.Tensor | None,
    output: torch.Tensor,
    lower_bound: float,
    use_lower_bound: bool,
    scale: float,
    batch_invariant: bool = False,
) -> None:
    launch_recurrent_delta_rule_decode(
        packed_qkv,
        # The shared boundary takes token-major gates; drop KDA's leading unit token dim.
        raw_gate.select(0, 0),
        raw_beta.select(0, 0),
        A_log,
        dt_bias,
        state_cache,
        state_indices,
        output,
        gate_kind=GateKind.VECTOR,
        gate_transform=GateTransform.BOUNDED if use_lower_bound else GateTransform.SOFTPLUS,
        key_heads=state_cache.shape[1],
        lower_bound=lower_bound,
        scale=scale,
        batch_invariant=batch_invariant,
        has_initial_state=has_initial_state,
        op_name="recurrent_kda_decode",
    )
