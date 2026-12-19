"""Bitwise tensor comparisons for tests."""

from collections.abc import Sequence

import torch


def bits(tensor: torch.Tensor) -> torch.Tensor:
    """The raw bits of ``tensor``: unlike ``torch.equal``, comparing them tells -0.0 from +0.0 and
    matches NaN payloads."""
    return tensor.view({1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[tensor.element_size()])


def assert_bitwise(
    actual: torch.Tensor | Sequence[torch.Tensor],
    expected: torch.Tensor | Sequence[torch.Tensor],
    label: str = "tensor",
) -> None:
    """Assert that each tensor of ``actual`` has the shape, dtype and bits of its ``expected`` peer."""
    if isinstance(actual, torch.Tensor):
        actual, expected = (actual,), (expected,)
    for index, (left, right) in enumerate(zip(actual, expected, strict=True)):
        assert (left.shape, left.dtype) == (right.shape, right.dtype), f"{label} {index}: metadata differs"
        mismatches = (bits(left) != bits(right)).sum().item()
        assert mismatches == 0, f"{label} {index}: {mismatches} elements differ"
