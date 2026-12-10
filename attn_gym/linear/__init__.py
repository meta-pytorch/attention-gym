# Copyright (c) 2025 Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Linear attention operations."""

import importlib
from typing import TYPE_CHECKING

from attn_gym.linear._delta_rule.gate import gate_transform
from attn_gym.linear._delta_rule.replay import copy_replay_tails
from attn_gym.linear.gdn import chunk_gdn, paged_chunk_gdn, paged_gdn_prefill, recurrent_gdn, recurrent_gdn_decode
from attn_gym.linear.kda import (
    KernelOptions,
    active_token_mask,
    chunk_kda,
    mask_inactive_token_gradients,
    mask_inactive_tokens,
    paged_chunk_kda,
    paged_kda_prefill,
    recurrent_kda,
    recurrent_kda_decode,
)
from attn_gym.linear.mamba2 import (
    chunk_mamba2,
    paged_chunk_mamba2,
    recurrent_mamba2,
    recurrent_mamba2_decode,
)
from attn_gym.linear.short_conv import causal_conv1d, causal_conv1d_decode, paged_causal_conv1d
from attn_gym.linear.types import (
    DecodeKernelOptions,
    GateTransform,
    Impl,
    Mamba2Options,
    RecurrentKernelOptions,
    ReplayState,
    SpecDecodeCheckpoints,
    StateCheckpoints,
    TuningOptions,
)

# Note: Lazy Imports
# Backend-backed names load on first use, keeping reference imports torch-only.
# Missing backends raise an actionable ImportError.
if TYPE_CHECKING:
    from attn_gym.linear.kda import l2norm
    from attn_gym.linear.short_conv import register_activation

KDA_OPS = [
    "chunk_kda",
    "paged_chunk_kda",
    "paged_kda_prefill",
    "recurrent_kda",
    "recurrent_kda_decode",
]

GDN_OPS = [
    "chunk_gdn",
    "paged_chunk_gdn",
    "paged_gdn_prefill",
    "recurrent_gdn",
    "recurrent_gdn_decode",
]

MAMBA2_OPS = [
    "Mamba2Options",
    "chunk_mamba2",
    "paged_chunk_mamba2",
    "recurrent_mamba2",
    "recurrent_mamba2_decode",
]

# Model-agnostic building blocks.
GENERIC_OPS = [
    "DecodeKernelOptions",
    "GateTransform",
    "Impl",
    "KernelOptions",
    "RecurrentKernelOptions",
    "ReplayState",
    "SpecDecodeCheckpoints",
    "StateCheckpoints",
    "TuningOptions",
    "active_token_mask",
    "causal_conv1d",
    "causal_conv1d_decode",
    "copy_replay_tails",
    "gate_transform",
    "l2norm",
    "paged_causal_conv1d",
    "mask_inactive_token_gradients",
    "mask_inactive_tokens",
    "register_activation",
]

__all__ = GDN_OPS + GENERIC_OPS + KDA_OPS + MAMBA2_OPS  # noqa: PLE0605 -- built from the op groups above

_SHORT_CONV_EXPORTS = {"register_activation"}


def __getattr__(name: str):
    # Names in __all__ that are not bound eagerly above resolve through their
    # owning module; see the lazy-imports note.
    if name in _SHORT_CONV_EXPORTS:
        return getattr(importlib.import_module("attn_gym.linear.short_conv"), name)
    if name in __all__:
        return getattr(importlib.import_module("attn_gym.linear.kda"), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
