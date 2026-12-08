# Copyright (c) 2025 Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Device-side CuTeDSL helpers imported only by CuTe kernel modules."""

from __future__ import annotations

from cutlass import Int32, cute


@cute.jit
def upper_bound(
    values: cute.Tensor,
    query: Int32,
    begin: Int32,
    end: Int32,
) -> Int32:
    """Return the first index in ``[begin, end)`` whose value exceeds ``query``."""
    low = begin
    high = end
    while low < high:
        middle = (low + high) // 2
        if Int32(values[middle]) <= query:
            low = middle + 1
        else:
            high = middle
    return low


__all__ = ["upper_bound"]
