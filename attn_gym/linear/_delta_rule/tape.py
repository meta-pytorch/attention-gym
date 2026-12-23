# Copyright (c) 2025 Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The option policy a staged forward hands to its backward."""

from __future__ import annotations

import functools
from types import MappingProxyType
from typing import TypeVar

Tape = TypeVar("Tape", bound=tuple)

# Values that request nothing in particular, so a backward given one still inherits its forward's.
_UNPINNED = {"backend": "auto", "batch_invariant": False, "autotune": True, "schedule": "auto"}


# NOTE [Tape policy]
# A staged backward runs the options its forward ran. A tape's fields are all tensors, so that an
# autograd function can pass them to ``ctx.save_for_backward`` and rebuild the tape with
# ``type(saved)._make(ctx.saved_tensors)``; the options therefore live on the tape's type, where that
# round trip keeps them. ``autotune`` is saved as requested: each launch applies deterministic mode,
# which can change after the forward. A tape built from a bare base class has an empty policy, and
# its backward runs the options it is given.
@functools.cache
def tape_type(base: type[Tape], **policy: object) -> type[Tape]:
    """Return the subclass of ``base`` whose ``policy`` holds the forward's options (NOTE [Tape
    policy]). Equal policies share one type."""

    def reduce(saved):  # pickle cannot import a type made here by name
        return _rebuild_tape, (base, policy, tuple(saved))

    namespace = {"__slots__": (), "__module__": base.__module__, "__doc__": base.__doc__, "__reduce__": reduce}
    return type(base.__name__, (base,), {**namespace, "policy": MappingProxyType(policy)})


def _rebuild_tape(base: type[Tape], policy: dict[str, object], fields: tuple) -> Tape:
    return tape_type(base, **policy)._make(fields)


def inherit_option(name: str, requested: object, saved: object, *, op_name: str) -> object:
    """Return the forward's ``saved`` value of an option, rejecting a backward request that
    contradicts it. ``None`` (omitted) and a value that pins nothing always inherit."""
    if requested is None or requested == saved or requested == _UNPINNED.get(name):
        return saved
    raise ValueError(f"{op_name}: {name}={requested!r} does not match the saved forward, which ran {name}={saved!r}")


__all__ = ["inherit_option", "tape_type"]
