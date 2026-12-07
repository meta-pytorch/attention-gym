"""Device backends for fused Attention Gym operations.

Installed plugins register handlers through the ``attn_gym.backends`` entry-point group at
import time. Operations pass handlers validated inputs, resolved scale and raw kernel options.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from importlib.metadata import entry_points
from typing import Any, ParamSpec, TypeVar

import torch

__all__ = [
    "ENTRY_POINT_GROUP",
    "dispatch_fused",
    "get_device_backend",
    "register_device_backend",
    "unregister_device_backend",
]

ENTRY_POINT_GROUP = "attn_gym.backends"
_HANDLERS: dict[tuple[str, str], Callable[..., Any]] = {}

P = ParamSpec("P")
R = TypeVar("R")


def register_device_backend(op_name: str, device_type: str, handler: Callable[..., Any]) -> None:
    """Route ``impl="fused"`` calls of ``op_name`` on ``device_type`` tensors to ``handler``."""
    if not isinstance(op_name, str) or not op_name:
        raise ValueError(f"op_name must be a non-empty string, got {op_name!r}")
    if (
        not isinstance(device_type, str)
        or not device_type
        or device_type != device_type.lower()
        or ":" in device_type
    ):
        raise ValueError(
            f"device_type must be a lowercase device type without an index, got {device_type!r}"
        )
    if device_type == "cuda":
        raise ValueError("cannot register an external device backend for built-in 'cuda'")
    if not callable(handler):
        raise TypeError(f"handler must be callable, got {type(handler).__name__}")
    _HANDLERS[(op_name, device_type)] = handler


def unregister_device_backend(op_name: str, device_type: str) -> None:
    """Remove the handler of ``(op_name, device_type)``, if any."""
    _HANDLERS.pop((op_name, device_type), None)


def get_device_backend(op_name: str, device_type: str) -> Callable[..., Any] | None:
    """Return the handler of ``(op_name, device_type)``, or ``None`` for the built-in path."""
    return _HANDLERS.get((op_name, device_type))


def dispatch_fused(
    op_name: str,
    device: torch.device,
    cuda_impl: Callable[P, R],
    *args: P.args,
    **kwargs: P.kwargs,
) -> R:
    """Call the registered handler for the device, or the built-in CUDA implementation."""
    if (handler := get_device_backend(op_name, device.type)) is not None:
        return handler(*args, **kwargs)
    return cuda_impl(*args, **kwargs)


def _load_entry_points() -> None:
    for entry_point in entry_points(group=ENTRY_POINT_GROUP):
        try:
            entry_point.load()()
        except Exception as exc:  # noqa: BLE001 -- third-party plugin load must not break import
            warnings.warn(
                f"Failed to load {ENTRY_POINT_GROUP!r} entry point "
                f"{entry_point.name!r} ({entry_point.value}): {exc!r}",
                RuntimeWarning,
                stacklevel=2,
            )
