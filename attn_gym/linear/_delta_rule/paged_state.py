# SPDX-License-Identifier: BSD-3-Clause

"""Backend-neutral metadata for mutable paged recurrent state."""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

import torch

from attn_gym.linear.types import StateCheckpoints


def validate_has_initial_state(
    has_initial_state: torch.Tensor | None,
    num_sequences: int,
    device: torch.device,
    *,
    dtype: torch.dtype = torch.bool,
) -> None:
    """Validate the public bool mask or its byte-oriented driver ABI."""
    if has_initial_state is None:
        return
    if (
        has_initial_state.shape != (num_sequences,)
        or has_initial_state.dtype != dtype
        or not has_initial_state.is_contiguous()
        or has_initial_state.device != device
    ):
        raise ValueError(
            f"has_initial_state must be a contiguous {dtype} tensor with one entry per sequence on the inputs' device"
        )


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


def _byte_rows(tensor: torch.Tensor) -> tuple[int, int, int, int]:
    """Return ``(first byte address, row stride, rows, row span)`` in bytes. Rows run along the
    first axis left after dropping leading size-one axes and merging leading axes that step over
    whole rows of the next; a row spans from its first to its last byte."""
    sizes, strides = list(tensor.shape), list(tensor.stride())
    while len(sizes) > 1 and (sizes[0] == 1 or strides[0] == sizes[1] * strides[1]):
        sizes[1] *= sizes[0]
        del sizes[0], strides[0]
    rows, row_stride = (sizes[0], strides[0]) if sizes else (1, 0)
    span = 1 + sum((size - 1) * stride for size, stride in zip(sizes[1:], strides[1:], strict=True))
    element_size = tensor.element_size()
    return tensor.data_ptr(), row_stride * element_size, rows, span * element_size


def tensors_overlap(left: torch.Tensor, right: torch.Tensor) -> bool:
    """Whether two tensors may share a byte. Compares absolute byte ranges on one device, so
    separately wrapped views of one allocation (``torch.from_dlpack``) count, not only views of
    one storage. Intersecting ranges are disjoint when both are row views and, at a common divisor of
    their row strides, each row's span (first to last byte, gaps between heads included) sits in the
    other's gaps, as the padded token rows of one buffer do. Reads data pointers: call it on real tensors, eagerly or
    inside an operator."""
    if left.device != right.device or not left.numel() or not right.numel():
        return False
    # Disjoint allocations, the common case, need no layout.
    left_storage, right_storage = left.untyped_storage(), right.untyped_storage()
    if (
        left_storage.data_ptr() + left_storage.nbytes() <= right_storage.data_ptr()
        or right_storage.data_ptr() + right_storage.nbytes() <= left_storage.data_ptr()
    ):
        return False
    left_start, left_stride, left_rows, left_span = _byte_rows(left)
    right_start, right_stride, right_rows, right_span = _byte_rows(right)
    left_end = left_start + (left_rows - 1) * left_stride + left_span
    right_end = right_start + (right_rows - 1) * right_stride + right_span
    if left_end <= right_start or right_end <= left_start:
        return False
    # Rows at a stride are a subset of rows at any divisor of it (a single row fits any stride), so
    # one common divisor tests both row sets.
    strides = [stride for stride, rows in ((left_stride, left_rows), (right_stride, right_rows)) if rows > 1]
    if not strides or min(strides) <= 0:
        return True
    stride = math.gcd(*strides)
    if max(left_span, right_span) > stride:
        return True
    offset = (right_start - left_start) % stride
    return offset < left_span or stride - offset < right_span


def validate_paged_output_alignment(out: torch.Tensor) -> None:
    """Check that paged output rows ``out`` (``[tokens, H, V]``) have the 16-byte aligned base and
    token stride the kernels store through. Reads the data pointer: call it on a real tensor."""
    if out.data_ptr() % 16 or (out.shape[0] > 1 and out.stride(0) * out.element_size() % 16):
        raise ValueError("out must have a 16-byte aligned base and token stride")


def validate_paged_output_storage(out: torch.Tensor, operands: Iterable[torch.Tensor | None]) -> None:
    """Check what the layout of caller-owned paged output rows ``out`` (``[tokens, H, V]``) does
    not show: writable in the current inference mode, aligned (``validate_paged_output_alignment``),
    and no byte shared with an operand the call reads or writes. Reads data pointers: call it on real
    tensors, eagerly or inside an operator."""
    if out.is_inference() and not torch.is_inference_mode_enabled():
        raise RuntimeError("an out allocated under torch.inference_mode() must be written under it")
    validate_paged_output_alignment(out)
    if any(operand is not None and tensors_overlap(out, operand) for operand in operands):
        raise ValueError("out must not alias the call's inputs, state pool, checkpoints or replay state")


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
        commit_boundary: Internal replay mode. Each active slot receives the state at the
            sequence's last complete 64-token boundary instead of its exit state; with no
            complete chunk, a resumed slot is left untouched and a fresh one is zeroed.
    """

    cache: torch.Tensor
    indices: torch.Tensor
    has_initial_state: torch.Tensor | None
    checkpoints: StateCheckpoints | None = None
    commit_boundary: bool = False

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
        commit_boundary: bool = False,
    ) -> PagedState:
        """Validate the common pool ABI and return its routing metadata. Only opaque
        implementations pass ``read_only_inputs``, which the pool must not alias: the alias check
        reads data pointers."""
        validate_state_pool(cache, heads=heads, value_dim=value_dim, key_dim=key_dim, device=device)
        validate_state_indices(indices, num_sequences, device)
        validate_has_initial_state(has_initial_state, num_sequences, device)
        state = cls(cache, indices, has_initial_state, checkpoints, commit_boundary)
        if read_only_inputs and any(tensors_overlap(cache, tensor) for tensor in read_only_inputs + state.routing):
            raise ValueError("the paged state pool must not alias read-only inputs")
        return state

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
    "tensors_overlap",
    "validate_has_initial_state",
    "validate_paged_output_alignment",
    "validate_paged_output_storage",
    "validate_state_indices",
    "validate_state_pool",
]
