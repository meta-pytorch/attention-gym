# Copyright (c) 2025 Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Keep host-only option validation out of the CuTeDSL kernels' source cache keys."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ShortConvConfig:
    """Compile-time launch and register-tiling specialization."""

    threads: int
    channels_per_thread: int
    times_per_block: int

    def as_tuple(self) -> tuple[int, int, int]:
        """The fields as plain ints, as the operator schemas pass them; ``validate_config`` admits
        any integer type."""
        return int(self.threads), int(self.channels_per_thread), int(self.times_per_block)

    def __cute_runtime_key__(self) -> tuple[int, int, int]:
        return self.threads, self.channels_per_thread, self.times_per_block
