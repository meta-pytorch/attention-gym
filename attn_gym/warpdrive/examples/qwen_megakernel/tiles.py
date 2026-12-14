"""The shared 16 KiB ring and CUDA-core GEMV. A stage holds either 32 weight rows
of 256 bf16 columns or 64 cached positions of one 128-dimensional head."""

import cutlass
from cutlass import Float32, Int32, Int64, Uint32, cute
from cutlass._mlir_helpers.arith import bitcast
from cutlass.cutlass_dsl import T

ROWS, TILE_K, BLOCK, HEAD_DIM = 32, 256, 64, 128
STAGE_BYTES = ROWS * TILE_K * 2
COMPUTE_WARPS = 8
COMPUTE_THREADS = 32 * COMPUTE_WARPS
ROWS_PER_WARP = ROWS // COMPUTE_WARPS
LOG2E = 1.4426950408889634
EVICT_FIRST = 0x12F0000000000000  # CUTLASS CacheHintSm90::EVICT_FIRST


@cute.jit
def load_tiles(w, atom, tiles, row, k0, count: cutlass.Constexpr, buffer: cutlass.Constexpr):
    """Stream the row's ``count`` stages from column tile ``k0``. Weights and KV tiles are
    consumed once per row; prefer evicting them to evicting the shared activations."""
    for k in cutlass.range_constexpr(count):
        with w.produce() as h:
            cute.copy(
                atom,
                tiles[None, row, k0 + k],
                h.view(buffer, write=True, by="tma"),
                tma_bar_ptr=h.barrier,
                cache_policy=Int64(EVICT_FIRST),
            )
    return w


@cute.jit
def bf16_round(x):
    """Round to nearest bf16 (ties to even), kept in fp32. Integer ops instead of F2F:
    conversion is quarter-rate and the norms round every element."""
    bits = Int32(bitcast(Float32(x).ir_value(), T.i32()))
    rounded = (bits + 0x7FFF + ((bits >> 16) & 1)) & Int32(-65536)
    return Float32(bitcast(rounded.ir_value(), T.f32()))


@cute.jit
def load_tile(src, tile, n: cutlass.Constexpr):
    """Elements ``n * tile .. n * tile + n - 1`` of a 1-D tensor in one vector load."""
    frag = cute.make_rmem_tensor((n,), src.element_type)
    cute.autovec_copy(cute.local_tile(src, (n,), (tile,)), frag)
    return frag


@cute.jit
def load_vec(src, offset, n: cutlass.Constexpr):
    out = cute.make_rmem_tensor((n,), Float32)
    out.store(load_tile(src, offset // n, n).load().to(Float32))
    return out


@cute.jit
def store_vec(dst, offset, frag, n: cutlass.Constexpr):
    cast = cute.make_rmem_tensor((n,), dst.element_type)
    cast.store(frag.load().to(dst.element_type))
    cute.autovec_copy(cast, cute.local_tile(dst, (n,), (offset // n,)))


def group_sum(v, width: int):
    """Sum over aligned groups of ``width`` lanes in ascending butterfly order."""
    for step in range(width.bit_length() - 1):
        v = v + cute.arch.shuffle_sync_bfly(v, offset=1 << step)
    return v


@cute.jit
def bf16x8_to_f32(frag):
    """8 bf16 registers as fp32: element 2j = word j << 16, 2j + 1 = word j & 0xffff0000."""
    words = cute.recast_tensor(frag, Uint32)
    bits = cute.make_rmem_tensor((8,), Uint32)
    for j in cutlass.range_constexpr(4):
        bits[2 * j] = words[j] << Uint32(16)
        bits[2 * j + 1] = words[j] & Uint32(0xFFFF0000)
    return cute.recast_tensor(bits, Float32)


@cute.jit
def warp_transpose_reduce(acc, lane, n: cutlass.Constexpr):
    """Warp-sum each of ``n`` per-lane values; lane l ends with the sum of value
    ``l // (32 // n)``. Halving exchanges, then one full reduction: 6 shuffles for
    n = 4 instead of 20."""
    a = [acc[r] for r in range(n)]
    halvings = n.bit_length() - 1
    for step in cutlass.range_constexpr(halvings):
        level = 16 >> step
        width = n >> (step + 1)
        hi = (lane & level) != 0
        out = []
        for j in cutlass.range_constexpr(width):
            send = cutlass.select_(hi, a[j], a[j + width])
            keep = cutlass.select_(hi, a[j + width], a[j])
            out.append(keep + cute.arch.shuffle_sync_bfly(send, offset=level))
        a = out
    v = a[0]
    for step in cutlass.range_constexpr(halvings, 5):
        v = v + cute.arch.shuffle_sync_bfly(v, offset=16 >> step)
    return v


@cute.jit
def gemv_tile(w, xs, k_tiles, warp, lane):
    """One vector against a tile of 32 weight rows. Warp w owns rows 4w .. 4w+3, lane l
    owns columns 8l .. 8l+7 in each 256-column stage. Even and odd columns accumulate
    separately in packed FFMA2s. The warp reduction leaves each row on its owner lane."""
    acc = cute.make_rmem_tensor((ROWS_PER_WARP, 2), Float32)
    acc.fill(0.0)
    # Fully unrolled: the rolled loop kept acc in a 32-byte stack frame.
    for kt in cutlass.range(k_tiles, unroll_full=True):
        with w.consume() as h:
            sW = h.view("W", read=True)
            wf = [load_tile(sW[warp * ROWS_PER_WARP + r, None], lane, 8) for r in range(ROWS_PER_WARP)]
            xv = bf16x8_to_f32(load_tile(xs, kt * 32 + lane, 8))
            for r in cutlass.range_constexpr(ROWS_PER_WARP):
                wv = bf16x8_to_f32(wf[r])
                a0, a1 = acc[r, 0], acc[r, 1]
                for e in cutlass.range_constexpr(0, 8, 2):
                    a0, a1 = cute.arch.fma_packed_f32x2((wv[e], wv[e + 1]), (xv[e], xv[e + 1]), (a0, a1))
                acc[r, 0], acc[r, 1] = a0, a1
    for r in cutlass.range_constexpr(ROWS_PER_WARP):
        acc[r, 0] = acc[r, 0] + acc[r, 1]
    v = warp_transpose_reduce(acc[None, 0], lane, ROWS_PER_WARP)
    return v, warp * ROWS_PER_WARP + lane // (32 // ROWS_PER_WARP), w
