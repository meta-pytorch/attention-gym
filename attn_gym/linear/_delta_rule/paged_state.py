# SPDX-License-Identifier: BSD-3-Clause

"""Backend-neutral metadata for mutable paged recurrent state."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from attn_gym.linear.types import StateCheckpoints


def _validate_sequence_mask(
    mask: torch.Tensor | None,
    name: str,
    num_sequences: int,
    device: torch.device,
    *,
    dtype: torch.dtype = torch.bool,
) -> None:
    if mask is None:
        return
    if mask.shape != (num_sequences,) or mask.dtype != dtype or not mask.is_contiguous() or mask.device != device:
        raise ValueError(
            f"{name} must be a contiguous {dtype} tensor with one entry per sequence on the inputs' device"
        )


def validate_has_initial_state(
    has_initial_state: torch.Tensor | None,
    num_sequences: int,
    device: torch.device,
    *,
    dtype: torch.dtype = torch.bool,
) -> None:
    """Validate the public bool mask or its byte-oriented driver ABI."""
    _validate_sequence_mask(has_initial_state, "has_initial_state", num_sequences, device, dtype=dtype)


def validate_write_state(
    write_state: torch.Tensor | None,
    num_sequences: int,
    device: torch.device,
    *,
    dtype: torch.dtype = torch.bool,
) -> None:
    """Validate the optional per-sequence state-commit mask (bool or uint8 driver ABI)."""
    _validate_sequence_mask(write_state, "write_state", num_sequences, device, dtype=dtype)


def validate_state_indices(indices: torch.Tensor, num_sequences: int, device: torch.device) -> None:
    if (
        indices.shape != (num_sequences,)
        or indices.dtype != torch.int32
        or not indices.is_contiguous()
        or indices.device != device
    ):
        raise ValueError(f"state_indices must be contiguous int32 of shape ({num_sequences},) on {device}")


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
    if cache.ndim != 4 or cache.shape[1:] != (heads, value_dim, key_dim):
        raise ValueError(f"{name} must have shape [slots, {heads}, {value_dim}, {key_dim}]")
    if cache.dtype not in (torch.float32, torch.bfloat16):
        raise TypeError(f"{name} must use float32 or bfloat16")
    if cache.device != device:
        raise ValueError(f"{name} must be on q.device")
    dense_strides = (value_dim * key_dim, key_dim, 1)
    if any(
        stride != expected and not (any_unit_dim_stride and size == 1)
        for size, stride, expected in zip(cache.shape[1:], cache.stride()[1:], dense_strides)
    ):
        raise TypeError(f"{name} must be contiguous within each [H, V, K] slot")
    if cache.stride(0) < heads * value_dim * key_dim:
        raise ValueError(f"{name} slots must not overlap")


@dataclass(frozen=True, slots=True)
class PagedState:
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
        write_state: Optional bool mask per sequence. ``True`` writes the computed exit state to
            ``cache[slot]``. ``False`` leaves resumed slots untouched and zeroes fresh slots
            (``has_initial_state[b] == False``). When omitted, every active route writes its exit
            state.
    """

    cache: torch.Tensor
    indices: torch.Tensor
    has_initial_state: torch.Tensor | None
    checkpoints: StateCheckpoints | None = None
    write_state: torch.Tensor | None = None

    @classmethod
    def validate(
        cls,
        cache: torch.Tensor,
        indices: torch.Tensor,
        has_initial_state: torch.Tensor | None,
        *,
        num_sequences: int,
        heads: int,
        value_dim: int,
        key_dim: int,
        device: torch.device,
        read_only_inputs: tuple[torch.Tensor, ...] = (),
        checkpoints: StateCheckpoints | None = None,
        write_state: torch.Tensor | None = None,
    ) -> PagedState:
        """Validate the common pool ABI and return its routing metadata."""
        validate_state_pool(cache, heads=heads, value_dim=value_dim, key_dim=key_dim, device=device)
        validate_state_indices(indices, num_sequences, device)
        validate_has_initial_state(has_initial_state, num_sequences, device)
        validate_write_state(write_state, num_sequences, device)
        # Alias checks use a non-traceable C++ predicate, so only opaque backend
        # implementations request them. Public graph-visible validation stays structural.
        if read_only_inputs:
            read_only_inputs += (indices,)
            if has_initial_state is not None:
                read_only_inputs += (has_initial_state,)
            if write_state is not None:
                read_only_inputs += (write_state,)
            if any(torch._C._overlaps(cache, tensor) for tensor in read_only_inputs):
                raise ValueError("the paged state pool must not alias read-only inputs")
        return cls(cache, indices, has_initial_state, checkpoints, write_state)

    @property
    def byte_mask(self) -> torch.Tensor | None:
        """Expose the bool mask through byte-oriented foreign-function ABIs."""
        return None if self.has_initial_state is None else self.has_initial_state.view(torch.uint8)

    @property
    def write_byte_mask(self) -> torch.Tensor | None:
        """Expose the optional state-write mask through byte-oriented foreign-function ABIs."""
        return None if self.write_state is None else self.write_state.view(torch.uint8)


__all__ = [
    "PagedState",
    "validate_has_initial_state",
    "validate_state_indices",
    "validate_state_pool",
    "validate_write_state",
]
