"""Constants and device helpers shared by the FA4 forward, backward and decode examples.

A separate module keeps each kernel's compile key off the others' sources.
"""

import math

from cutlass import cute
from cutlass.cute.nvgpu import tcgen05

from attn_gym.warpdrive import Local, ProtocolError

LOG2_E = math.log2(math.e)
LN2 = math.log(2.0)


def umma(tiled_mma, acc, a, b, accumulate, ks=None):
    """Issue a tile's tcgen05.mma K blocks, optionally restricted to ``ks``.

    ``accumulate`` may be dynamic and applies to the first issued block.
    """
    atom = cute.make_mma_atom(tiled_mma.op)
    ks = range(cute.size(a.shape[2])) if ks is None else ks
    for k in ks:
        atom.set(tcgen05.Field.ACCUMULATE, accumulate if k == ks[0] else True)
        cute.gemm(atom, acc, a[None, None, k], b[None, None, k], acc)


def tile_row(me: Local, role_name: str):
    """Return this thread's TMEM row of a 128-row tile, which takes 4 warps."""
    if me.warps != 4:
        raise ProtocolError(
            f"{role_name}: a 128-row TMEM tile is one row per thread of 4 warps, got "
            f"{me.warps} warps"
        )
    return me.tmem_row
