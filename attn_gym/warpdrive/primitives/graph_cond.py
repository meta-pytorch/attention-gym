"""Set a CUDA-graph conditional node's value from a kernel.

The driver resolves ``cudaGraphSetConditional`` when it loads the module, so this needs neither
cudadevrt nor a link step. A kernel that calls it carries a driver-resolved symbol: keep the call
behind the ``const_expr`` branch of the feature that needs it, so other builds do not.
"""

from cutlass import Uint32, Uint64, cute
from cutlass.cute.ffi import ffi


@cute.jit
def set_graph_conditional(handle: Uint64, value: Uint32) -> None:
    """Set a condition of the executing graph and context. Designate one thread across the
    grid to set it on every replay: concurrent setters are undefined even with equal values.
    The node reads the condition after the kernel completes. Zero is a no-op sentinel for
    uncaptured launches; passing it to the driver would kill the context."""
    if handle != 0:
        ffi(name="cudaGraphSetConditional", params_types=[Uint64, Uint32], inline=False)(handle, value)
