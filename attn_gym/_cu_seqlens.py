# Copyright (c) 2025 Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Validation of packed ``cu_seqlens`` offsets shared by the linear and sparse operations."""

from __future__ import annotations

import torch
from torch import Tensor, int32


def validate_packed_offsets(
    cu_seqlens: Tensor,
    device: torch.device | None = None,
    *,
    name: str = "cu_seqlens",
    require_cuda: bool = False,
    alignment_bytes: int = 1,
) -> None:
    """Check packed-offset metadata without reading the device-resident boundaries."""
    if cu_seqlens.dtype is not int32 or cu_seqlens.stride() != (1,) or cu_seqlens.numel() < 2:
        if cu_seqlens.ndim != 1 or cu_seqlens.numel() < 2:
            raise ValueError(f"{name} must have shape [num_sequences + 1]")
        raise ValueError(f"{name} must be contiguous int32")
    if device is not None and cu_seqlens.device != device:
        raise ValueError(f"{name} must be on the same device as the input ({device})")
    if require_cuda and not cu_seqlens.is_cuda:
        raise ValueError(f"{name} must be a CUDA tensor")
    if alignment_bytes != 1 and cu_seqlens.data_ptr() % alignment_bytes:
        raise ValueError(f"{name} must be {alignment_bytes}-byte aligned")


def validate_cu_seqlens(batch: int, device: torch.device, **offsets: object) -> None:
    """Check batch-one packing and that each named offsets tensor is ``[N + 1]`` int32."""
    if batch != 1:
        raise ValueError("packed cu_seqlens require q to have batch size one")
    for name, tensor in offsets.items():
        if not isinstance(tensor, Tensor):
            raise TypeError(f"{name} must be a torch.Tensor")
        validate_packed_offsets(tensor, device, name=name)


def validate_cu_seqlens_pair(
    cu_seqlens: Tensor | None,
    cu_seqlens_k: Tensor | None,
    *,
    batch: int,
    device: torch.device,
) -> None:
    """Validate optional query/key packed offsets that must be supplied together."""
    if (cu_seqlens is None) != (cu_seqlens_k is None):
        raise ValueError("cu_seqlens and cu_seqlens_k must be supplied together")
    if cu_seqlens is None:
        return
    validate_cu_seqlens(batch, device, cu_seqlens=cu_seqlens, cu_seqlens_k=cu_seqlens_k)
    if cu_seqlens.shape != cu_seqlens_k.shape:
        raise ValueError("cu_seqlens and cu_seqlens_k must describe the same number of sequences")


def validate_paged_metadata(
    cu_seqlens_q: Tensor,
    seqused_k: Tensor,
    *block_tables: tuple[str, Tensor | None],
    device: torch.device,
    reference_name: str,
) -> None:
    """Check paged decode/indexer metadata, including the zero-sequence case.

    Page-table strides are backend-specific. No sequence lengths or page IDs are read here.
    """
    if seqused_k.ndim != 1:
        raise ValueError(f"seqused_k must have shape [num_sequences], got {list(seqused_k.shape)}")
    num_sequences = seqused_k.shape[0]
    if cu_seqlens_q.shape != (num_sequences + 1,):
        raise ValueError(
            "cu_seqlens_q must have shape [num_sequences + 1] and seqused_k [num_sequences], "
            f"got {list(cu_seqlens_q.shape)} and {list(seqused_k.shape)}"
        )
    for name, tensor in (("cu_seqlens_q", cu_seqlens_q), ("seqused_k", seqused_k)):
        if tensor.dtype is not int32:
            raise TypeError(f"{name} must have dtype int32, got {tensor.dtype}")
        if not tensor.is_contiguous():
            raise ValueError(f"{name} must be contiguous")
        if tensor.device != device:
            raise ValueError(f"{name} must be on {reference_name}.device ({device})")
    for name, table in block_tables:
        if table is None:
            continue
        if table.ndim != 2 or table.shape[0] != num_sequences:
            raise ValueError(
                f"{name} must have shape [{num_sequences}, max_pages], got {list(table.shape)}"
            )
        if table.dtype is not int32:
            raise TypeError(f"{name} must be int32, got {table.dtype}")
        if table.device != device:
            raise ValueError(f"{name} must be on {reference_name}.device ({device})")
