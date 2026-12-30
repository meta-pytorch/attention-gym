# Copyright (c) 2025 Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Inference-only KDA wrappers for recurrent prefill.

The vector-gate prefill specialization uses the shared recurrent delta-rule scan;
use ``chunk_kda`` for training.
"""

from __future__ import annotations

from functools import partial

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
