"""Host-side contracts for packed and paged sequence metadata."""

import pytest
import torch

from attn_gym._cu_seqlens import validate_packed_offsets, validate_paged_metadata


def test_packed_offsets_stride_and_address_alignment_are_distinct():
    storage = torch.arange(6, dtype=torch.int32)
    validate_packed_offsets(storage[1:])
    validate_packed_offsets(storage[2:], alignment_bytes=8)
    with pytest.raises(ValueError, match="8-byte aligned"):
        validate_packed_offsets(storage[1:], alignment_bytes=8)
    with pytest.raises(ValueError, match="contiguous int32"):
        validate_packed_offsets(storage[::2])


def test_paged_metadata_accepts_empty_sequences_and_strided_page_tables():
    cu = torch.zeros(3, dtype=torch.int32)
    lengths = torch.zeros(2, dtype=torch.int32)
    table = torch.zeros((2, 4), dtype=torch.int32)[:, ::2]
    validate_paged_metadata(
        cu[:1], lengths[:0], ("block_table", table[:0]), device=cu.device, reference_name="query"
    )
    validate_paged_metadata(
        cu,
        lengths,
        ("block_table", table),
        ("window_table", table),
        device=cu.device,
        reference_name="query",
    )
