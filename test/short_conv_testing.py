"""Helpers shared by the short-convolution tests."""

import torch


def bits(tensor):
    """The raw bits of ``tensor``: unlike ``torch.equal``, comparing them tells -0.0 from +0.0."""
    return tensor.view({2: torch.int16, 4: torch.int32}[tensor.element_size()])


def assert_bitwise(actual, expected, label="tensor"):
    """Assert that each tensor of ``actual`` has the shape, dtype and bits of its ``expected`` peer."""
    for index, (left, right) in enumerate(zip(actual, expected, strict=True)):
        assert (left.shape, left.dtype) == (right.shape, right.dtype), f"{label} {index}: metadata differs"
        mismatches = (bits(left) != bits(right)).sum().item()
        assert mismatches == 0, f"{label} {index}: {mismatches} elements differ"
