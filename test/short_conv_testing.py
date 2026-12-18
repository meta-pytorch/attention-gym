"""Helpers shared by the short-convolution tests."""

import importlib.util

import pytest
import torch

# Keyword arguments selecting each kernel backend of an inference operation.
KERNEL_BACKENDS = [
    pytest.param({"kernel_options": {"backend": "fused"}}, id="fused"),
    pytest.param(
        {"kernel_options": {"backend": "warpdrive"}},
        id="warpdrive",
        marks=pytest.mark.skipif(
            importlib.util.find_spec("cutlass") is None or torch.version.hip is not None,
            reason="needs CuTeDSL on an NVIDIA GPU",
        ),
    ),
]


def bits(tensor):
    """The raw bits of ``tensor``: unlike ``torch.equal``, comparing them tells -0.0 from +0.0."""
    return tensor.view({2: torch.int16, 4: torch.int32}[tensor.element_size()])


def assert_bitwise(actual, expected, label="tensor"):
    """Assert that each tensor of ``actual`` has the shape, dtype and bits of its ``expected`` peer."""
    for index, (left, right) in enumerate(zip(actual, expected, strict=True)):
        assert (left.shape, left.dtype) == (right.shape, right.dtype), f"{label} {index}: metadata differs"
        mismatches = (bits(left) != bits(right)).sum().item()
        assert mismatches == 0, f"{label} {index}: {mismatches} elements differ"


def padded_pool(slots, width, channels, dtype):
    """Return a random ``[slots, width - 1, channels]`` history pool with padding between slots, and its storage."""
    elements = (width - 1) * channels
    storage = torch.randn(slots, elements + 3, device="cuda", dtype=dtype)
    return storage[:, :elements].view(slots, width - 1, channels), storage


def clone_pool(state, storage):
    """Return a copy of a ``padded_pool``, padding included."""
    storage = storage.clone()
    return storage[:, : state[0].numel()].view_as(state), storage
