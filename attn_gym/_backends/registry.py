"""Registry of fused backends for devices other than CUDA.

``impl="fused"`` runs CUDA kernels. A package that owns another device type (for example a
``torch`` backend whose tensors report ``device.type == "neuron"``) can supply its own kernels for
a public operation without patching this package. It registers a handler either with
:func:`register_device_backend` or through an entry point named after the device type::

    [project.entry-points."attn_gym.backends"]
    neuron = "my_package.attn_gym:register"

The entry point is a callable with no arguments that calls :func:`register_device_backend`. It
loads the first time a fused operation sees a tensor of that device type.

A handler receives the public arguments of its operation after validation, with ``scale`` and
``kernel_options`` resolved, and returns what the public operation returns. Operations that
consult the registry: ``chunk_kda`` and ``chunk_gdn``.
"""

from __future__ import annotations

from collections.abc import Callable
from importlib.metadata import entry_points
from typing import Any

import torch

ENTRY_POINT_GROUP = "attn_gym.backends"

_HANDLERS: dict[tuple[str, str], Callable[..., Any]] = {}
_DISCOVERED: set[str] = set()


def register_device_backend(op_name: str, device_type: str, handler: Callable[..., Any]) -> None:
    """Route ``impl="fused"`` calls of ``op_name`` on ``device_type`` tensors to ``handler``."""
    _HANDLERS[(op_name, device_type)] = handler


def unregister_device_backend(op_name: str, device_type: str) -> None:
    """Remove the handler of ``(op_name, device_type)``, if any."""
    _HANDLERS.pop((op_name, device_type), None)


def get_device_backend(op_name: str, device_type: str) -> Callable[..., Any] | None:
    """Return the handler of ``(op_name, device_type)``, or ``None`` for the built-in path."""
    handler = _HANDLERS.get((op_name, device_type))
    if handler is not None or device_type in _DISCOVERED or torch.compiler.is_compiling():
        return handler
    _DISCOVERED.add(device_type)
    for entry_point in entry_points(group=ENTRY_POINT_GROUP, name=device_type):
        entry_point.load()()
    return _HANDLERS.get((op_name, device_type))


__all__ = [
    "ENTRY_POINT_GROUP",
    "get_device_backend",
    "register_device_backend",
    "unregister_device_backend",
]
