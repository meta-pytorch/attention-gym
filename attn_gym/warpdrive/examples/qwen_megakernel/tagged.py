"""Cross-CTA dependencies: publish the fp32 value and its step epoch in a single int64.

A relaxed GPU-scope store and load are enough: a matching epoch identifies the value
in that same atomic word. Distinct scratch per layer lets dependent launches overlap.
"""

import cutlass
from cutlass import Float32, Int32, Int64, cute
from cutlass._mlir import ir
from cutlass._mlir.dialects import arith, vector
from cutlass._mlir.extras import types as T
from cutlass._mlir_helpers.arith import bitcast


@cute.jit
def publish(buf, index, value, epoch):
    low = arith.extui(T.i64(), bitcast(Float32(value).ir_value(), T.i32()))
    high = arith.shli(arith.extui(T.i64(), Int32(epoch).ir_value()), arith.constant(T.i64(), 32))
    word = Int64(arith.ori(low, high))
    cute.arch.store(buf.iterator + index, word, sem="relaxed", scope="gpu")


def load_vector(ptr, n: int) -> list:
    """``n`` (2 or 4) int64 words from ``ptr`` (``8 * n``-byte aligned) in one relaxed load."""
    vec = cute.arch.load(ptr, ir.VectorType.get([n], Int64.mlir_type), sem="relaxed", scope="gpu")
    return [Int64(vector.extract(vec, dynamic_position=[], static_position=[k])) for k in range(n)]


@cute.jit
def load_words(buf, index, count: cutlass.Constexpr):
    """Load a segment in aligned 32 B, 16 B and scalar chunks; each load is one L2 request per lane."""
    words = []
    quads = count // 4 * 4
    for e in cutlass.range_constexpr(0, quads, 4):
        words += load_vector(buf.iterator + (index + e), 4)
    for e in cutlass.range_constexpr(quads, count - 1, 2):
        words += load_vector(buf.iterator + (index + e), 2)
    if cutlass.const_expr(count % 2):
        words.append(cute.arch.load(buf.iterator + (index + count - 1), Int64, sem="relaxed", scope="gpu"))
    return words


@cute.jit
def fetch(segments, out, epoch):
    """Poll until every word of the ``(buffer, start, count)`` segments is current; unpack in order."""
    ready = Int32(0)
    while ready == 0:
        ready = Int32(1)
        start = 0
        for s in cutlass.range_constexpr(len(segments)):
            buf, index, count = segments[s]
            words = load_words(buf, index, count)
            for e in cutlass.range_constexpr(count):
                bits = words[e].ir_value()
                low = arith.trunci(T.i32(), bits)
                high = arith.trunci(T.i32(), arith.shrui(bits, arith.constant(T.i64(), 32)))
                out[start + e] = Float32(bitcast(low, T.f32()))
                ready = ready & Int32(Int32(high) == epoch)
            start += count


@cute.jit
def advance_epoch(state, epoch, tid, launch):
    """Each launch keeps its own epoch and counts its own CTAs because launches overlap. The
    last CTA to finish publishes the epoch the launch advances from in the next step.

    Only this launch reads its epoch word, so every reader finishes before the write: the
    caller's CTA barrier orders its threads' reads before thread 0's acq_rel count, which the
    last count acquires. The next step reads it after its launch 0's wait.

    The launches' epochs stay equal, as ``fetch`` requires, only because every step runs every
    launch: after a step that stops partway, the next step's polls never match (assumption E2,
    docs/warpdrive/guarantees.md#assumptions)."""
    if tid == 0:
        ctas = cute.arch.grid_dim()[0]
        counter = state.iterator + 2 * launch + 1
        finished = cute.arch.atomic_add(counter, Int32(1), sem="acq_rel", scope="gpu")
        if finished == ctas - 1:
            cute.arch.atomic_exch(counter, Int32(0), scope="gpu")
            state[2 * launch] = epoch
