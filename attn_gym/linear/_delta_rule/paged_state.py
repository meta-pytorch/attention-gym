# SPDX-License-Identifier: BSD-3-Clause

"""Backend-neutral metadata for mutable paged recurrent state."""

from __future__ import annotations

from collections.abc import Iterable
from typing import NamedTuple

import torch

from attn_gym._backends.layout import overlaps_any, tensors_overlap
from attn_gym.linear.types import StateCheckpoints


def validate_sequence_vector(
    name: str, tensor: torch.Tensor, num_sequences: int, device: torch.device, dtype: torch.dtype = torch.int32
) -> None:
    """Check a per-sequence device vector: contiguous ``dtype`` of shape ``[N]`` on ``device``."""
    if (
        tensor.shape != (num_sequences,)
        or tensor.dtype != dtype
        or not tensor.is_contiguous()
        or tensor.device != device
    ):
        raise ValueError(f"{name} must be a contiguous {dtype} tensor of shape ({num_sequences},) on {device}")


def validate_has_initial_state(
    has_initial_state: torch.Tensor | None,
    num_sequences: int,
    device: torch.device,
) -> None:
    """Validate the public bool mask."""
    if has_initial_state is not None:
        validate_sequence_vector("has_initial_state", has_initial_state, num_sequences, device, torch.bool)


def validate_state_indices(indices: torch.Tensor, num_sequences: int, device: torch.device) -> None:
    validate_sequence_vector("state_indices", indices, num_sequences, device)


def validate_state_pool(
    cache: torch.Tensor,
    *,
    heads: int,
    value_dim: int,
    key_dim: int,
    device: torch.device,
    name: str = "the paged state pool",
    any_unit_dim_stride: bool = False,
) -> None:
    """Validate an FP32 or BF16 ``[slots, H, V, K]`` pool with contiguous, disjoint slots.

    ``any_unit_dim_stride`` accepts any stride on size-one slot dimensions, as
    :meth:`torch.Tensor.is_contiguous` does, for writers that address slots only through
    their slot stride.
    """
    slot = (heads, value_dim, key_dim)
    if cache.ndim != 4 or cache.shape[1:] != slot:
        raise ValueError(f"{name} must have shape [slots, {heads}, {value_dim}, {key_dim}]")
    if cache.dtype not in (torch.float32, torch.bfloat16):
        raise TypeError(f"{name} must use float32 or bfloat16")
    if cache.device != device:
        raise ValueError(f"{name} must be on the inputs' device")
    slot_stride, *strides = cache.stride()
    dense_strides = [value_dim * key_dim, key_dim, 1]
    if strides != dense_strides and not (
        any_unit_dim_stride and all(size == 1 or have == want for size, have, want in zip(slot, strides, dense_strides))
    ):
        raise TypeError(f"{name} must be contiguous within each [H, V, K] slot")
    if slot_stride < heads * value_dim * key_dim:
        raise ValueError(f"{name} slots must not overlap")


def validate_paged_output_alignment(out: torch.Tensor, *, token_dim: int = 1) -> None:
    """Check that paged output rows ``out`` (``[1, tokens, H, V]``) have the 16-byte aligned base and
    token stride the kernels store through. Reads the data pointer: call it on a real tensor."""
    if out.data_ptr() % 16 or (out.shape[token_dim] > 1 and out.stride(token_dim) * out.element_size() % 16):
        raise ValueError("out must have a 16-byte aligned base and token stride")


def validate_paged_output_storage(out: torch.Tensor, operands: Iterable[torch.Tensor | None]) -> None:
    """Check what the layout of caller-owned paged output rows ``out`` (``[1, tokens, H, V]``) does
    not show: writable in the current inference mode, aligned (``validate_paged_output_alignment``),
    and no byte shared with an operand the call reads or writes. Reads data pointers: call it on real
    tensors, eagerly or inside an operator."""
    if out.is_inference() and not torch.is_inference_mode_enabled():
        raise RuntimeError("an out allocated under torch.inference_mode() must be written under it")
    validate_paged_output_alignment(out)
    if overlaps_any(out, operands):
        raise ValueError("out must not alias the call's inputs, state pool, checkpoints or replay state")


class PagedState(NamedTuple):
    """A mutable state pool and its per-sequence device routing metadata.

    Attributes:
        cache: FP32 or BF16 state pool shaped ``[slots, heads, value_dim, key_dim]``.
            Active routes update their selected slots in place.
        indices: Contiguous int32 route for each sequence. Positive values
            select cache slots; non-positive values produce zero output and
            leave the cache untouched. Positive routes must be in bounds and
            unique among concurrently processed sequences.
        has_initial_state: Optional bool mask with one value per sequence.
            ``True`` resumes the selected slot. ``False`` starts from zero and
            overwrites the slot; if omitted, every active route resumes.
        checkpoints: Optional validated prefix-cache destinations for a paged chunk forward.
        commit_boundary: Internal replay mode (see NOTE [Boundary commit]).

    NOTE [Boundary commit]: replay keeps each active slot at its sequence's last complete
    64-token boundary instead of its exit state. The replay cache holds the tokens after it.
    With no complete chunk, leave a resumed slot untouched and zero a fresh one. A chain
    commits its own checkpoint bits, which can differ from an uncut scan's rounding;
    ``batch_invariant`` pins the uncut scan.
    """

    cache: torch.Tensor
    indices: torch.Tensor
    has_initial_state: torch.Tensor | None
    checkpoints: StateCheckpoints | None = None
    commit_boundary: bool = False

    @property
    def routing(self) -> tuple[torch.Tensor, ...]:
        """The routes and the optional resume mask."""
        return (self.indices,) if self.has_initial_state is None else (self.indices, self.has_initial_state)

    @property
    def operands(self) -> tuple[torch.Tensor, ...]:
        """Every state tensor a paged call reads or writes: pool, routing and checkpoints."""
        return (self.cache, *self.routing, *(self.checkpoints or ()))

    @property
    def byte_mask(self) -> torch.Tensor | None:
        """Expose the bool mask through byte-oriented foreign-function ABIs."""
        return None if self.has_initial_state is None else self.has_initial_state.view(torch.uint8)


__all__ = [
    "PagedState",
    "overlaps_any",
    "tensors_overlap",
    "validate_has_initial_state",
    "validate_paged_output_alignment",
    "validate_paged_output_storage",
    "validate_sequence_vector",
    "validate_state_indices",
    "validate_state_pool",
]
