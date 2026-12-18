# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Derived from cudnn-frontend v1.30.0 (python/cudnn/linear_attention/frost/kernel/
# gdn_bprop_f16.py, gdn_recompute_f16.py), moved by Attention Gym in 2026 out of the warpdrive
# GDN bprop and recompute kernels into one helper.

"""Named raw mbarrier signals of a TMEM chain, each tracked by one bit of a parity mask.

A kernel whose roles hand TMEM accumulators to each other without managed channels keeps one
mbarrier per signal (``Barriers(len(names), ...)``) and, per role, an integer mask holding the
parity each signal's next wait expects. A wait passes at the role's parity, then flips only that
signal's bit. Every signal hands TMEM between threads, so waits end with
``tcgen05.fence::after_thread_sync`` and fenced arrivals start with
``tcgen05.fence::before_thread_sync``.
"""

import cutlass
from cutlass import Int32, cute

from attn_gym.warpdrive.protocol import current_trace
from attn_gym.warpdrive.thread_sync import tcgen05_after_thread_sync, tcgen05_before_thread_sync
from attn_gym.warpdrive.tracing import wait_range


class RawSignals:
    """The signals ``names`` in barrier order; ``parity`` is the mask's integer type (wide
    enough for one bit per signal)."""

    def __init__(self, names, parity=Int32):
        self.index = {name: i for i, name in enumerate(names)}
        self.parity = parity

    def phases(self, *names):
        """Parity mask whose ``names`` bits start at 1: waits that pass on a fresh barrier."""
        return self.parity(sum(1 << self.index[name] for name in set(names)))

    def flip(self, phases, name: str):
        """``phases`` with signal ``name``'s bit flipped: counts a phase this role never waits."""
        return phases ^ self.parity(1 << self.index[name])

    @cute.jit
    def wait(self, bars, phases, name: cutlass.Constexpr[str], fence: cutlass.Constexpr[bool] = True):
        """Wait for signal ``name`` at this role's parity; returns the flipped mask. A
        ``<name>.wait`` range when the kernel traces waits. ``fence=False`` omits the after fence
        where a later one precedes the role's next tcgen05 op."""
        i = self.index[name]
        with wait_range(current_trace(), f"{name}.wait"):
            cute.arch.mbarrier_wait(bars + i, Int32((phases >> i) & 1))
        if cutlass.const_expr(fence):
            tcgen05_after_thread_sync()
        return phases ^ self.parity(1 << i)

    @cute.jit
    def arrive(self, bars, name: cutlass.Constexpr[str]):
        """Arrive on signal ``name`` without a fence: only where an earlier before fence already
        follows the role's last tcgen05 op."""
        cute.arch.mbarrier_arrive(bars + self.index[name])

    @cute.jit
    def before_sync_and_arrive(self, bars, name: cutlass.Constexpr[str]):
        """``tcgen05.fence::before_thread_sync``, then arrive on signal ``name``."""
        tcgen05_before_thread_sync()
        cute.arch.mbarrier_arrive(bars + self.index[name])

    @cute.jit
    def commit(self, bars, name: cutlass.Constexpr[str]):
        """``tcgen05.commit`` to signal ``name``; the caller elects the issuing thread.

        A waited commit that frees an SMEM operand for generic stores relies on assumption H1,
        and one that nothing waits for before exit on H2 (docs/warpdrive/guarantees.md#assumptions).
        """
        cute.nvgpu.tcgen05.commit(bars + self.index[name])
