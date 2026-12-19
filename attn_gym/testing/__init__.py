"""Shared test utilities for Attention Gym implementations."""

from .bitwise import assert_bitwise
from .gdn import make_gdn_test_inputs
from .kda import (
    CHECKPOINT_SENTINEL,
    assert_checkpoints_into_cache_match,
    cumulative_sequence_offsets,
    int32_tensor,
    sentinel_state_checkpoints,
    strided_state_pool,
    token_strided_like,
)
from .paged import (
    clone_replay_state,
    make_paged_test_inputs,
    paged_chunk_reference,
    paged_operations,
    uncut_sequence_count,
    unstorable_outputs,
    zero_replay_state,
)
from .profiling import (
    TraceFormat,
    annotate_kernels,
    kernel_stage,
    profile_trace,
    record_distributed_profile,
    record_function,
)

__all__ = [
    "CHECKPOINT_SENTINEL",
    "TraceFormat",
    "annotate_kernels",
    "assert_bitwise",
    "assert_checkpoints_into_cache_match",
    "clone_replay_state",
    "cumulative_sequence_offsets",
    "int32_tensor",
    "kernel_stage",
    "make_gdn_test_inputs",
    "make_paged_test_inputs",
    "paged_chunk_reference",
    "paged_operations",
    "profile_trace",
    "record_distributed_profile",
    "record_function",
    "sentinel_state_checkpoints",
    "strided_state_pool",
    "token_strided_like",
    "uncut_sequence_count",
    "unstorable_outputs",
    "zero_replay_state",
]
