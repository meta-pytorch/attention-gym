# SPDX-License-Identifier: BSD-3-Clause

"""Row-j replay decode for scalar GDN on SM100: one token per sequence, bitwise identical to the
warpdrive chunk forward over the slot's replayed 64-token chunk.

Replay-backed paged decode (`replay.py`) keeps a slot's state at its last complete 64-token
boundary and the unfinished tokens 0 .. j - 1 in `ReplayState`. The general decode path re-runs
the paged chunk forward over all j + 1 tokens and keeps row j of its output; this kernel computes
only that row. Per (value head, sequence), with S the boundary state, g the in-chunk log2 gate
cumsum and tokens past j zero (the chunk kernels' padding)::

    T      = (I + strict_lower(beta * decay * K K^T))^-1 * beta     (the GDN T pass)
    A_j    = scale * decay(j, :) * (q_j K^T)                        (row j of the causal scores)
    Y      = V - exp2(g) * (S K^T)^T                                (rows 0 .. j)
    U      = T Y
    o_j    = scale * exp2(g_j) * S q_j + A_j U
    S_next = exp2(g_63) * S + (exp2(g_63 - g) * U)^T K              (only when j == 63)

Each product rounds where the chunk forward rounds (BF16 operands into FP32 `mma.sync`
accumulators; BF16 T, U and Y), so output and state equal `chunk_gdn`'s with
`batch_invariant=True` bit for bit, up to the sign of exact zeros: the kernel skips products the
chunk forward multiplies by zero, and starts accumulators at +0 where it overwrites. Bit
equality also needs `mma.sync` and `tcgen05.mma` to give identical BF16 products, which the
parity tests check on SM100 (GB200). The kernel also appends token j to the replay tail (j < 63), zeroes a fresh slot's
state, and at j == 63 stores the new boundary state and an optional checkpoint.

Layout: one CTA of four warps per (value head, sequence) on a 1-D grid, value heads fastest so
heads sharing a key head run together. Warp w owns value rows 16 w .. 16 w + 15 of each
64-column value half; the halves run in turn. Only the j // 16 + 1 blocks of 16 tokens holding
rows 0 .. j are loaded or multiplied. SMEM holds K (64 x d_k), one V half (64 x 64), T (64 x 64)
and two 16 x 16 S tiles per warp: 36 KB at d_k = 128, so six CTAs share an SM100 SM. Gate, beta,
q_j and A_j live in the part of T the decode never reads (NOTE [Upper T block]).

Pipelining: `cp.async` commit groups order the global loads. K goes first, then the first V half
and each warp's first two S tiles, whose latency hides behind KK and the inverse. Each warp
streams its S rows in 16 x 16 tiles through a two-tile ring, and the second half's V and first
S tiles load while the first half computes U. Wait counts below follow that issue order.

Performance (GB200, December 2026; Qwen3.5 heads HK = 16, HV = 32, d = 128; 128 sequences; a
CUDA graph of 64 `paged_chunk_gdn` decode steps, j = 0 .. 63): 69 us per step with a BF16 pool
and 105 us with an FP32 pool, both including the Triton counts kernel, against 199 us and 229 us
for the chunk replay. The kernel is latency bound (0.6 eligible warps per scheduler, 2.2 TB/s
of DRAM); occupancy is what paid off.

Addressing: tiles and scalars use raw shared addresses because they feed `ldmatrix`, `stmatrix`
and `mma.sync` through gdn_prefill's 128-byte swizzle helpers, and the scalars deliberately alias
T. Global strides are int64 in the single compile, as in the warpdrive bundles' signatures, so
no pool or replay size wraps an address; only batch, head and slot counts are int32.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial

import cutlass
import torch
from cuda.bindings import driver as cuda
from cutlass import Float32, Int32, Int64, cute

from attn_gym.linear._delta_rule.wd_support import HEAD_DIMS
from attn_gym.warpdrive import Local, NamedBarrier, OneShot, SmemPlan, WarpSpecialized, WorkStream, role
from attn_gym.warpdrive.cache import compile_tvm_ffi, jit_cache, make_fake_strided_tensor
from attn_gym.warpdrive.primitives.tma_tiles import smem_box

from .blockwise_inverse import (
    blockwise_8x8_to_16x16,
    blockwise_16x16_to_32x32,
    blockwise_32x32_to_64x64,
    flat_smem_tile,
    invert_diagonal_8x8,
)
from .common import CUTE_DTYPES, STATE_NAMES, TORCH_NAMES
from .common import GDN_B_T as B_T
from .gate_scan import log2_cumsum
from .gdn_prefill import decay_tile, store_scaled
from .ptx import (
    cp_async_16,
    f16x2_to_f32,
    fmul2,
    fp32_to_fp16,
    inline_ptx,
    ld_global_v,
    ldmatrix,
    mma_step,
    opaque_f32_zero,
    opaque_i32_zero,
    st_global_v,
    st_shared_v4,
    stmatrix,
    sub_f16x2,
    swizzle_xor_128b,
)

IO_DTYPE = cutlass.BFloat16  # replay buffers hold BF16, so decode inputs arrive as BF16
WARPS = 4
THREADS = 32 * WARPS
BLOCKS = B_T // 16  # 16-token blocks per chunk
V_HALF = 16 * WARPS  # value rows per half, 16 per warp
TILE_BYTES = 16 * 16 * 2  # one BF16 16 x 16 S tile
S_STAGES = 2  # S tiles in flight per warp: four gained 2% and cost the sixth CTA per SM
CTAS_PER_SM = 6  # SM100 residency the SMEM budget allows; ptxas caps registers to keep it

# NOTE [Upper T block]
# The decode never reads T's 32 x 32 block above the diagonal (rows 0-31, columns 32-63): the
# inverse touches only diagonal and lower blocks, and the KK store skips that block. Under the
# 128-byte swizzle the block is one contiguous 64-byte half of each of rows 0-31: bytes 64-127
# when row % 8 < 4, bytes 0-63 otherwise. The per-CTA scalars live there:
#   rows 0-3   (bytes 64-127): gate log2 cumsum   rows 4-7   (bytes 0-63): its exp2
#   rows 8-11  (bytes 64-127): beta               rows 12-15 (bytes 0-63): q_j
#   rows 16-17 (bytes 64-127): A_j                row 18     (bytes 64-79): sixteen zero bytes
# Moving these 1.3 KB out of buffers of their own let a sixth CTA fit on an SM, which took a
# prototype decode step from 80 us to 71 us at 128 sequences (BF16 pool).
_GATE_BYTE = 64
_EXP2_BYTE = 4 * 128
_BETA_BYTE = 8 * 128 + 64
_Q_BYTE = 12 * 128
_A_BYTE = 16 * 128 + 64
_ZERO_BYTE = 18 * 128 + 64


@cute.jit
def _q_addr(t_smem, col):
    """Shared address of the 16-byte chunk of q_j holding column `col` (a multiple of 8)."""
    return t_smem + _Q_BYTE + (col // 32) * 128 + ((col // 8) % 4) * 16


@cute.jit
def _a_addr(t_smem, col):
    """Shared address of column `col` of A_j."""
    return t_smem + _A_BYTE + (col // 32) * 128 + (col % 32) * 2


@cute.jit
def _zero_addr(t_smem):
    """Sixteen zero bytes: the ldmatrix rows of a one-row operand past its first."""
    return t_smem + _ZERO_BYTE


@cute.jit
def _swizzle_32b(row, col):
    """Column of (row, col) in a 16 x 16 16-bit tile whose two 16-byte chunks swap on odd rows,
    which keeps its ldmatrix conflict-free."""
    return col ^ ((row & Int32(1)) * Int32(8))


@cute.jit
def _addr(row: cute.Tensor, col):
    """Global address of element `col` of a contiguous row view."""
    return row.iterator.toint() + Int64(col) * Int64(row.element_type.width // 8)


@cute.jit
def _k_addr(k_smem, row, col, d_k: cutlass.Constexpr[int]):
    """Shared address of K[row, col] in its 128-byte swizzled tile."""
    return k_smem + (row * d_k + swizzle_xor_128b(row, col)) * 2


@cute.jit
def _zero_t_blocks(t_smem, band: cutlass.Constexpr[int], lane, blocks: cutlass.Constexpr):
    """Zero the 16 x 16 blocks `blocks` (column block indices) of T's 16-row band from `band`."""
    zero = opaque_i32_zero()
    row = band + lane % 16
    for c in blocks:
        col = (lane // 16) * 8 + c * 16
        stmatrix(t_smem + (row * B_T + swizzle_xor_128b(row, col)) * 2, [zero, zero, zero, zero])


@cute.jit
def _zeros(n: cutlass.Constexpr[int]):
    """A zeroed FP32 register fragment of `n` values."""
    frag = cute.make_rmem_tensor((n,), Float32)
    for i in cutlass.range_constexpr(n):
        frag[i] = Float32(0.0)
    return frag


@dataclass(frozen=True)
class DecodeParams:
    q: cute.Tensor  # (B, HK, d_k)
    k: cute.Tensor  # (B, HK, d_k)
    v: cute.Tensor  # (B, H, d_v)
    gate: cute.Tensor  # (B, H) natural-log gate, fp32
    beta: cute.Tensor  # (B, H) fp32
    out: cute.Tensor  # (B, H, d_v)
    replay_q: cute.Tensor  # (slots, 64, HK, d_k)
    replay_k: cute.Tensor  # (slots, 64, HK, d_k)
    replay_v: cute.Tensor  # (slots, 64, H, d_v)
    replay_gate: cute.Tensor  # (slots, 64, H)
    replay_beta: cute.Tensor  # (slots, 64, H)
    state: cute.Tensor  # (slots, H, d_v, d_k)
    state_indices: cute.Tensor  # (B,)
    counts: cute.Tensor  # (B,) tokens buffered before this one
    has_initial_state: cute.Tensor | None  # (B,) uint8
    checkpoint_states: cute.Tensor | None  # (checkpoint slots, H, d_v, d_k)
    checkpoint_slots: cute.Tensor | None  # (B,) destination of a completed chunk, or <= 0
    scale: Float32
    k_smem: cute.Tensor
    v_smem: cute.Tensor
    t_smem: cute.Tensor
    s_smem: cute.Tensor
    gate_smem: cute.Tensor  # (64, 2, 1): log2 cumsum and its exp2
    beta_smem: cute.Tensor  # (64, 1)


class GdnReplayDecode(WarpSpecialized):
    """Row-j GDN replay decode, one uniform role of four warps (see the module docstring).

    `state_dtype` names the pool dtype (`"fp32"` or `"bf16"`), `checkpoint_dtype` the optional
    checkpoint pool's. Q/K/V rows (current and replayed) and pool rows move through 16-byte
    vector accesses and must be 16-byte aligned; gate, beta and checkpoint values are scalar.
    """

    def __init__(
        self,
        d_k: int,
        d_v: int,
        state_dtype: str,
        *,
        has_initial_state: bool,
        checkpoint_dtype: str | None = None,
    ):
        super().__init__()
        if d_k not in HEAD_DIMS or d_v not in HEAD_DIMS:
            raise ValueError(f"the replay decode serves d_k and d_v in {HEAD_DIMS}, got {d_k} and {d_v}")
        if state_dtype not in STATE_NAMES.values():
            raise ValueError(f"state_dtype must be one of {tuple(STATE_NAMES.values())}, got {state_dtype!r}")
        self.d_k, self.d_v = d_k, d_v
        self.state_dtype, self.checkpoint_dtype = state_dtype, checkpoint_dtype
        self.has_initial_state = has_initial_state
        self.smem_plan = SmemPlan()
        for name in ("K", "V", "T", "S"):
            self.smem_plan.buffer(name, IO_DTYPE, align=128)
        # Space (heads, 1, batch) on the 1-D grid: any batch size, value heads adjacent.
        self.work = WorkStream(schedule=OneShot(grid="2d"))
        self.inverse = NamedBarrier(threads=64)  # warps 0-1, the pair of the 32 -> 64 inverse step

    def get_name(self) -> str:
        return (
            f"wd_gdn_replay_decode_dk{self.d_k}_dv{self.d_v}_{self.state_dtype}"
            f"_init{int(self.has_initial_state)}_ckpt_{self.checkpoint_dtype or 'none'}"
        )

    def smem_layouts(self) -> dict:
        return {
            "K": cute.make_layout(B_T * self.d_k),
            "V": cute.make_layout(B_T * V_HALF),
            "T": cute.make_layout(B_T * B_T),
            "S": cute.make_layout(WARPS * S_STAGES * 16 * 16),
        }

    # ---- loads ----------------------------------------------------------------------------

    @cute.jit
    def _load_rows(self, smem, width: cutlass.Constexpr[int], col0, replay, current, j, tid, keep):
        """Rows 0 .. 16 (j // 16) + 15 of a (64, width) BF16 operand into 128-byte swizzled SMEM:
        rows below j from the replay tail by cp.async, row j from the current token (appended to
        the tail when `keep`), zeros above. `replay` is (64, D) and `current` (D,); the operand's
        columns start at `col0`. Commits one group."""
        chunks = width // 8
        rows_per_pass = THREADS // chunks  # divides 16, so passes cover whole token blocks
        row_in_pass = tid // chunks
        col = (tid % chunks) * 8
        for it in cutlass.range_constexpr(B_T // rows_per_pass):
            if it * rows_per_pass < (j // 16 + 1) * 16:
                r = it * rows_per_pass + row_in_pass
                dst = smem + (r * width + swizzle_xor_128b(r, col)) * 2
                if r < j:
                    cp_async_16(dst, _addr(replay[r, None], col0 + col))
                elif r == j:
                    words = ld_global_v(_addr(current, col0 + col), Int32, 4)
                    if keep:
                        st_global_v(_addr(replay[j, None], col0 + col), words, Int32)
                    st_shared_v4(dst, words)
                else:
                    st_shared_v4(dst, (Int32(0), Int32(0), Int32(0), Int32(0)))
        cute.arch.cp_async_commit_group()

    @cute.jit
    def _load_token_scalars(self, replay, current, slot, b, h, j, lane, keep):
        """This lane's two tokens (lane, lane + 32) of a per-head scalar: replayed below j, the
        current token's at j (appended to the tail when `keep`), zero above."""
        vals = []
        for i in (lane, lane + 32):
            val = Float32(0.0)
            if i < j:
                val = Float32(replay[slot, i, h])
            elif i == j:
                val = Float32(current[b, h])
                if keep:
                    replay[slot, j, h] = val
            vals.append(val)
        return vals

    @cute.jit
    def _issue_s_tile(self, state, row0, buf, lane, k_col):
        """One BF16 16 x 16 tile of S (rows from `row0`, columns from `k_col`) into `buf` by
        cp.async, one 16-byte chunk per lane; commits one group."""
        r = lane // 2
        col = (lane % 2) * 8
        cp_async_16(buf + (r * 16 + _swizzle_32b(r, col)) * 2, _addr(state[row0 + r, None], k_col + col))
        cute.arch.cp_async_commit_group()

    @cute.jit
    def _prime_s_ring(self, state, row0, s_warp, lane):
        """The first S_STAGES tiles of the warp's rows (BF16 pools), once every lane has read
        the ring's previous tiles."""
        cute.arch.sync_warp()
        for t in cutlass.range_constexpr(S_STAGES):
            self._issue_s_tile(state, row0, s_warp + t * TILE_BYTES, lane, t * 16)

    @cute.jit
    def _s_tile(self, state, row0, s_warp, lane, k16: cutlass.Constexpr[int]):
        """Shared address of S tile `k16` once it holds BF16 values. A BF16 pool's tile streams
        through the ring (`_refill_s_ring` reuses its slot); an FP32 pool's is loaded now and
        rounded to BF16, as the chunk kernels round S for the tensor cores."""
        buf = s_warp + (k16 % S_STAGES) * TILE_BYTES
        if cutlass.const_expr(self.state_dtype == "fp32"):
            for half in cutlass.range_constexpr(2):
                r = lane // 4 + 8 * half
                col = (lane % 4) * 4
                vals = ld_global_v(_addr(state[row0 + r, None], k16 * 16 + col), Float32, 4)
                inline_ptx(
                    "st.shared.v2.b32 [$0], {$1, $2};",
                    read_only_args=[
                        Int32(buf + (r * 16 + _swizzle_32b(r, col - col % 8) + col % 8) * 2),
                        fp32_to_fp16(vals[0], vals[1], dtype=IO_DTYPE),
                        fp32_to_fp16(vals[2], vals[3], dtype=IO_DTYPE),
                    ],
                )
        else:
            cute.arch.cp_async_wait_group(min(S_STAGES - 1, self.d_k // 16 - 1 - k16))
        cute.arch.sync_warp()
        return buf

    @cute.jit
    def _refill_s_ring(self, state, row0, buf, lane, k16: cutlass.Constexpr[int]):
        """Once tile `k16` is consumed, load tile k16 + S_STAGES into its slot (BF16 pools)."""
        if cutlass.const_expr(self.state_dtype != "fp32" and k16 + S_STAGES < self.d_k // 16):
            cute.arch.sync_warp()
            self._issue_s_tile(state, row0, buf, lane, (k16 + S_STAGES) * 16)

    # ---- math -----------------------------------------------------------------------------

    @cute.jit
    def _mma_key_blocks(self, accs, a_frag, k_smem, k_col, lane, last_block):
        """`accs[blk] += a_frag @ K[16 blk : 16 blk + 16, k_col : k_col + 16]^T` for the token
        blocks `blk <= last_block` (a runtime bound)."""
        row = (lane // 16) * 8 + lane % 8
        col = k_col + ((lane // 8) % 2) * 8
        for blk in cutlass.range_constexpr(BLOCKS):
            if blk <= last_block:
                b_frag = ldmatrix(_k_addr(k_smem, blk * 16 + row, col, self.d_k), 4)
                mma_step(accs[blk], a_frag, b_frag, k_step=0, M=16, N=16, dtype=IO_DTYPE)

    @cute.jit
    def _kk(self, p: DecodeParams, warp, lane, j, mask_zero):
        """Warp w's 16-row band of beta * decay * K K^T into T. Bands 0-1 skip T's upper-right
        32 x 32 block (NOTE [Upper T block]); the other blocks above the diagonal are zero."""
        k_smem = p.k_smem.iterator.toint()
        t_smem = p.t_smem.iterator.toint()
        band = warp * 16
        if band <= j:
            accs = [_zeros(8) for _ in range(BLOCKS)]
            row = band + lane % 16
            for ks in cutlass.range_constexpr(self.d_k // 16):
                a_frag = ldmatrix(_k_addr(k_smem, row, ks * 16 + (lane // 16) * 8, self.d_k), 4)
                self._mma_key_blocks(accs, a_frag, k_smem, ks * 16, lane, warp)
            rows = (band + lane // 4, band + lane // 4 + 8)
            decay = decay_tile(p.gate_smem, 0, rows, lane, mask_zero)
            betas = (p.beta_smem[rows[0], 0], p.beta_smem[rows[1], 0])
            factors = [betas[k % 2] for k in range(16)]
            vals = [acc[i] for acc in accs for i in range(8)]
            col0 = (lane // 16) * 8
            if warp < 2:
                store_scaled(t_smem, row, col0, vals, decay, factors, IO_DTYPE, BLOCKS // 2)
            else:
                store_scaled(t_smem, row, col0, vals, decay, factors, IO_DTYPE, BLOCKS)
        elif warp == 3 and j >= 32:
            # Rows 48-63 enter the 32 -> 64 step with rows 32-47 but have no tokens.
            _zero_t_blocks(t_smem, 48, lane, range(BLOCKS))

    @cute.jit
    def _a_row(self, p: DecodeParams, lane, j, mask_zero):
        """A_j = scale * decay(j, :) * (q_j K^T) into its T-block slot (one warp)."""
        k_smem = p.k_smem.iterator.toint()
        t_smem = p.t_smem.iterator.toint()
        accs = [_zeros(8) for _ in range(BLOCKS)]
        for ks in cutlass.range_constexpr(self.d_k // 16):
            q_chunk = _q_addr(t_smem, ks * 16 + (lane // 16) * 8)
            a_frag = ldmatrix(q_chunk if lane % 16 == 0 else _zero_addr(t_smem), 4)
            self._mma_key_blocks(accs, a_frag, k_smem, ks * 16, lane, j // 16)
        if lane < 4:  # these lanes hold fragment row 0, q_j's
            g_j = p.gate_smem[j, 0, 0]
            for blk in cutlass.range_constexpr(BLOCKS):
                if blk * 16 <= j:
                    for nf in cutlass.range_constexpr(2):
                        c0 = blk * 16 + nf * 8 + lane * 2
                        d0 = cute.math.exp2(g_j - p.gate_smem[c0, 0, 0], fastmath=True) if j >= c0 else mask_zero
                        d1 = cute.math.exp2(g_j - p.gate_smem[c0 + 1, 0, 0], fastmath=True) if j > c0 else mask_zero
                        a0, a1 = fmul2(accs[blk][nf * 4], accs[blk][nf * 4 + 1], d0, d1)
                        a0, a1 = fmul2(a0, a1, p.scale, p.scale)
                        inline_ptx(
                            "st.shared.b32 [$0], $1;",
                            read_only_args=[Int32(_a_addr(t_smem, c0)), fp32_to_fp16(a0, a1, dtype=IO_DTYPE)],
                        )

    @cute.jit
    def _invert_t(self, p: DecodeParams, warp, lane, tid, j, mask_zero):
        """Invert T in place over the blocks rows 0 .. j need (8 -> 16 -> 32 -> 64) and fold beta
        into its columns, while warp 2 computes A_j. Ends on a CTA barrier."""
        t = flat_smem_tile(IO_DTYPE, p.t_smem.iterator.toint(), B_T)
        if warp == 0 or (warp == 1 and j >= 32):
            invert_diagonal_8x8(t, (warp * 32 + lane) // 8, tid, B_T, IO_DTYPE)
        elif warp == 2:
            self._a_row(p, lane, j, mask_zero)
        cute.arch.barrier()
        if warp * 16 <= j:
            blockwise_8x8_to_16x16(t, warp * 16, lane, B_T, IO_DTYPE)
        if j >= 16:
            cute.arch.barrier()
            if warp == 0 or (warp == 1 and j >= 32):
                blockwise_16x16_to_32x32(t, warp * 32, lane, B_T, IO_DTYPE)
        if j >= 32:
            cute.arch.barrier()
            if warp < 2:
                blockwise_32x32_to_64x64(t, warp, lane, self.inverse, B_T, IO_DTYPE)
        cute.arch.barrier()
        if warp * 16 <= j:
            t_smem = p.t_smem.iterator.toint()
            row = warp * 16 + lane % 16
            for c in cutlass.range_constexpr(BLOCKS):
                if c <= warp:
                    addr = t_smem + (row * B_T + swizzle_xor_128b(row, (lane // 16) * 8 + c * 16)) * 2
                    words = ldmatrix(addr, 4)
                    scaled = []
                    for w in cutlass.range_constexpr(4):
                        col = c * 16 + (lane % 4) * 2 + (w // 2) * 8
                        lo, hi = f16x2_to_f32(words[w], dtype=IO_DTYPE)
                        lo, hi = fmul2(lo, hi, p.beta_smem[col, 0], p.beta_smem[col + 1, 0])
                        scaled.append(fp32_to_fp16(lo, hi, dtype=IO_DTYPE))
                    stmatrix(addr, scaled)
        cute.arch.barrier()

    @cute.jit
    def _ks(self, p: DecodeParams, ks, qs, state, row0, s_warp, lane, j):
        """Accumulate S K^T (per token block) and S q_j for the warp's 16 value rows from
        `row0`, streaming S tile by tile."""
        k_smem = p.k_smem.iterator.toint()
        t_smem = p.t_smem.iterator.toint()
        s_row = lane % 16
        s_col = (lane // 16) * 8
        for k16 in cutlass.range_constexpr(self.d_k // 16):
            buf = self._s_tile(state, row0, s_warp, lane, k16)
            s_frag = ldmatrix(buf + (s_row * 16 + _swizzle_32b(s_row, s_col)) * 2, 4)
            q_chunk = _q_addr(t_smem, k16 * 16 + ((lane // 8) % 2) * 8)
            q_frag = ldmatrix(q_chunk if lane % 8 == 0 else _zero_addr(t_smem), 2)
            mma_step(qs, s_frag, q_frag, k_step=0, M=16, N=8, dtype=IO_DTYPE)
            self._mma_key_blocks(ks, s_frag, k_smem, k16 * 16, lane, j // 16)
            self._refill_s_ring(state, row0, buf, lane, k16)

    @cute.jit
    def _y(self, p: DecodeParams, ks, warp, lane, j, has_state):
        """Y^T fragments, V - exp2(g) * (S K^T)^T, for the warp's value rows as BF16 words."""
        v_smem = p.v_smem.iterator.toint()
        row = (lane // 16) * 8 + lane % 8
        col = warp * 16 + ((lane // 8) % 2) * 8
        y = [Int32(0)] * (4 * BLOCKS)
        for blk in cutlass.range_constexpr(BLOCKS):
            if blk * 16 <= j:
                r = blk * 16 + row
                v = ldmatrix(v_smem + (r * V_HALF + swizzle_xor_128b(r, col)) * 2, 4, trans=True)
                for w in cutlass.range_constexpr(4):
                    if has_state:
                        c = blk * 16 + (lane % 4) * 2 + (w // 2) * 8
                        lo, hi = fmul2(
                            ks[blk][2 * w], ks[blk][2 * w + 1], p.gate_smem[c, 1, 0], p.gate_smem[c + 1, 1, 0]
                        )
                        y[blk * 4 + w] = sub_f16x2(v[w], fp32_to_fp16(lo, hi, dtype=IO_DTYPE), dtype=IO_DTYPE)
                    else:
                        y[blk * 4 + w] = v[w]
        return y

    @cute.jit
    def _output(self, p: DecodeParams, y, qs, lane, j, completes_chunk):
        """o_j for the warp's value rows (values 0 and 2 of the lanes with `lane % 4 == 0`) and,
        when the chunk completes, the decayed U^T fragments the state update multiplies."""
        t_smem = p.t_smem.iterator.toint()
        exp_gj = p.gate_smem[j, 1, 0]
        out = _zeros(4)
        o0, o2 = fmul2(qs[0], qs[2], exp_gj, exp_gj)
        out[0], out[2] = fmul2(o0, o2, p.scale, p.scale)
        row = (lane // 16) * 8 + lane % 8
        col = ((lane // 8) % 2) * 8
        g_last = p.gate_smem[B_T - 1, 0, 0]
        ud = cute.make_rmem_tensor((4 * BLOCKS,), Int32)
        for n16 in cutlass.range_constexpr(BLOCKS):
            if n16 * 16 <= j:
                u = _zeros(8)
                r = n16 * 16 + row
                for ks in cutlass.range_constexpr(n16 + 1):
                    t_frag = ldmatrix(t_smem + (r * B_T + swizzle_xor_128b(r, ks * 16 + col)) * 2, 4)
                    mma_step(u, y[ks * 4 : ks * 4 + 4], t_frag, k_step=0, M=16, N=16, dtype=IO_DTYPE)
                u_words = [fp32_to_fp16(u[2 * w], u[2 * w + 1], dtype=IO_DTYPE) for w in range(4)]
                a_frag = ldmatrix(_a_addr(t_smem, n16 * 16 + col) if lane % 8 == 0 else _zero_addr(t_smem), 2)
                mma_step(out, u_words, a_frag, k_step=0, M=16, N=8, dtype=IO_DTYPE)
                if completes_chunk:
                    for w in cutlass.range_constexpr(4):
                        c = n16 * 16 + (lane % 4) * 2 + (w // 2) * 8
                        d0 = cute.math.exp2(g_last - p.gate_smem[c, 0, 0], fastmath=True)
                        d1 = cute.math.exp2(g_last - p.gate_smem[c + 1, 0, 0], fastmath=True)
                        lo, hi = fmul2(u[2 * w], u[2 * w + 1], d0, d1)
                        ud[n16 * 4 + w] = fp32_to_fp16(lo, hi, dtype=IO_DTYPE)
        return out, ud

    @cute.jit
    def _update_state(self, p: DecodeParams, state, checkpoint, row0, ud, s_warp, lane, has_state):
        """S_next = exp2(g_63) S + (decayed U)^T K for the warp's 16 value rows, one 16 x 16
        tile at a time in the FP32 accumulator layout (fragment word w holds row
        lane // 4 + 8 (w % 2), columns 2 (lane % 4) + 8 (w // 2) + {0, 1}). Each tile goes to
        the pool and, when `checkpoint = (rows, publish)` publishes, to the checkpoint pool."""
        k_smem = p.k_smem.iterator.toint()
        decay_total = p.gate_smem[B_T - 1, 1, 0]
        rows = (row0 + lane // 4, row0 + lane // 4 + 8)
        if cutlass.const_expr(self.state_dtype != "fp32"):  # noqa: SIM102 (static)
            if has_state:
                self._prime_s_ring(state, row0, s_warp, lane)
        for k16 in cutlass.range_constexpr(self.d_k // 16):
            cols = [k16 * 16 + (lane % 4) * 2 + (w // 2) * 8 for w in range(4)]
            acc = _zeros(8)
            if has_state:
                if cutlass.const_expr(self.state_dtype == "fp32"):
                    for w in cutlass.range_constexpr(4):
                        lo, hi = ld_global_v(_addr(state[rows[w % 2], None], cols[w]), Float32, 2)
                        acc[2 * w], acc[2 * w + 1] = fmul2(lo, hi, decay_total, decay_total)
                else:
                    buf = self._s_tile(state, row0, s_warp, lane, k16)
                    s_row = lane % 16
                    words = ldmatrix(buf + (s_row * 16 + _swizzle_32b(s_row, (lane // 16) * 8)) * 2, 4)
                    for w in cutlass.range_constexpr(4):
                        lo, hi = f16x2_to_f32(words[w], dtype=IO_DTYPE)
                        acc[2 * w], acc[2 * w + 1] = fmul2(lo, hi, decay_total, decay_total)
                    self._refill_s_ring(state, row0, buf, lane, k16)
            for ks in cutlass.range_constexpr(BLOCKS):
                k_frag = ldmatrix(
                    _k_addr(k_smem, ks * 16 + lane % 16, k16 * 16 + (lane // 16) * 8, self.d_k), 4, trans=True
                )
                mma_step(acc, [ud[ks * 4 + w] for w in range(4)], k_frag, k_step=0, M=16, N=16, dtype=IO_DTYPE)
            for w in cutlass.range_constexpr(4):
                dst = _addr(state[rows[w % 2], None], cols[w])
                if cutlass.const_expr(self.state_dtype == "fp32"):
                    st_global_v(dst, [acc[2 * w], acc[2 * w + 1]], Float32)
                else:
                    st_global_v(dst, [fp32_to_fp16(acc[2 * w], acc[2 * w + 1], dtype=IO_DTYPE)], Int32)
                if cutlass.const_expr(checkpoint is not None):
                    checkpoint_rows, publish = checkpoint
                    if publish:
                        dtype = checkpoint_rows.element_type
                        checkpoint_rows[rows[w % 2], cols[w]] = acc[2 * w].to(dtype)
                        checkpoint_rows[rows[w % 2], cols[w] + 1] = acc[2 * w + 1].to(dtype)

    @cute.jit
    def _zero_state(self, state, row0, lane):
        """Zero the warp's 16 value rows of a fresh slot whose chunk stays open."""
        per_chunk = 16 // (state.element_type.width // 8)
        chunks = self.d_k // per_chunk
        for it in cutlass.range_constexpr(16 * chunks // 32):
            idx = it * 32 + lane
            st_global_v(_addr(state[row0 + idx // chunks, None], (idx % chunks) * per_chunk), [Int32(0)] * 4, Int32)

    # ---- role -----------------------------------------------------------------------------

    @role(warps=range(WARPS), raw=True)
    @cute.jit
    def decode(self, p: DecodeParams, me: Local):
        _, (h, _, b) = self.work.single_item()
        slot = Int32(p.state_indices[b])
        j = Int32(p.counts[b])
        has_state = True
        if cutlass.const_expr(self.has_initial_state):
            has_state = Int32(p.has_initial_state[b]) != 0
        if slot <= 0:
            if me.tid < self.d_v // 8:
                st_global_v(_addr(p.out[b, h, None], me.tid * 8), [Int32(0)] * 4, Int32)
        else:
            self._decode_row(p, me, b, h, slot, j, has_state)

    @cute.jit
    def _decode_row(self, p: DecodeParams, me: Local, b, h, slot, j, has_state):
        tid, warp, lane = me.tid, me.warp, me.lane
        bf16_pool = self.state_dtype != "fp32"
        keep_tail = j < B_T - 1
        completes_chunk = j == B_T - 1
        group = p.out.shape[1] // p.q.shape[1]
        hk = h // group
        keep_qk = keep_tail and h % group == 0  # one value head per key head appends q and k
        t_smem = p.t_smem.iterator.toint()
        s_warp = p.s_smem.iterator.toint() + warp * (S_STAGES * TILE_BYTES)
        state = p.state[slot, h, None, None]
        v_rows = p.replay_v[slot, None, h, None]

        # K first: everything before the first barrier waits on it.
        self._load_rows(
            p.k_smem.iterator.toint(), self.d_k, 0, p.replay_k[slot, None, hk, None], p.k[b, hk, None], j, tid, keep_qk
        )
        # While K lands: gate (warp 0), beta (warp 1), q_j (warp 2), the zero row (warp 3).
        if warp == 0:
            g = self._load_token_scalars(p.replay_gate, p.gate, slot, b, h, j, lane, keep_tail)
            cumsum = log2_cumsum(g[0], g[1], lane)
            for i, c in zip((lane, lane + 32), cumsum):
                p.gate_smem[i, 0, 0] = c
                p.gate_smem[i, 1, 0] = cute.math.exp2(c, fastmath=True)
        elif warp == 1:
            betas = self._load_token_scalars(p.replay_beta, p.beta, slot, b, h, j, lane, keep_tail)
            for i, val in zip((lane, lane + 32), betas):
                p.beta_smem[i, 0] = val
            if j < 16:  # rows 16-31 enter the 8 x 8 inverse with rows 0-15 but have no tokens
                _zero_t_blocks(t_smem, 16, lane, (1,))
        elif warp == 2:
            if lane < self.d_k // 8:
                words = ld_global_v(_addr(p.q[b, hk, None], lane * 8), Int32, 4)
                if keep_qk:
                    st_global_v(_addr(p.replay_q[slot, j, hk, None], lane * 8), words, Int32)
                st_shared_v4(_q_addr(t_smem, lane * 8), words)
        elif lane == 0:
            st_shared_v4(_zero_addr(t_smem), (Int32(0), Int32(0), Int32(0), Int32(0)))
        # Groups after K's: V half 0, then (BF16 pools with state) the S ring of half 0.
        self._load_rows(p.v_smem.iterator.toint(), V_HALF, 0, v_rows, p.v[b, h, None], j, tid, keep_tail)
        if cutlass.const_expr(bf16_pool):
            if has_state:
                self._prime_s_ring(state, warp * 16, s_warp, lane)
                cute.arch.cp_async_wait_group(S_STAGES + 1)
            else:
                cute.arch.cp_async_wait_group(1)
        else:
            cute.arch.cp_async_wait_group(1)
        cute.arch.barrier()

        mask_zero = opaque_f32_zero()
        self._kk(p, warp, lane, j, mask_zero)
        cute.arch.barrier()
        self._invert_t(p, warp, lane, tid, j, mask_zero)

        ks = [_zeros(8) for _ in range(BLOCKS)]
        qs = _zeros(4)
        for half in cutlass.range_constexpr(self.d_v // V_HALF):
            row0 = half * V_HALF + warp * 16
            if cutlass.const_expr(half > 0 and bf16_pool):  # noqa: SIM102 (static)
                if has_state and completes_chunk:  # otherwise primed while the last half ran
                    self._prime_s_ring(state, row0, s_warp, lane)
            if cutlass.const_expr(half > 0):
                for acc in ks + [qs]:
                    for i in cutlass.range_constexpr(cute.size(acc)):
                        acc[i] = Float32(0.0)
            if has_state:
                self._ks(p, ks, qs, state, row0, s_warp, lane, j)
            cute.arch.cp_async_wait_group(0)  # this half's V
            cute.arch.barrier()
            y = self._y(p, ks, warp, lane, j, has_state)
            if cutlass.const_expr(half + 1 < self.d_v // V_HALF):
                cute.arch.barrier()  # every warp has read this half's V
                col0 = (half + 1) * V_HALF
                self._load_rows(p.v_smem.iterator.toint(), V_HALF, col0, v_rows, p.v[b, h, None], j, tid, keep_tail)
                if cutlass.const_expr(bf16_pool):  # noqa: SIM102 (static)
                    if has_state and not completes_chunk:
                        self._prime_s_ring(state, row0 + V_HALF, s_warp, lane)
            out, ud = self._output(p, y, qs, lane, j, completes_chunk)
            if lane % 4 == 0:  # this warp's 16 outputs share one 32-byte sector
                p.out[b, h, row0 + lane // 4] = out[0].to(IO_DTYPE)
                p.out[b, h, row0 + lane // 4 + 8] = out[2].to(IO_DTYPE)
            if completes_chunk:
                checkpoint = None
                if cutlass.const_expr(self.checkpoint_dtype is not None):
                    target = Int32(p.checkpoint_slots[b])
                    checkpoint = (p.checkpoint_states[cutlass.max(target, 0), h, None, None], target > 0)
                self._update_state(p, state, checkpoint, row0, ud, s_warp, lane, has_state)
            elif not has_state:
                self._zero_state(state, row0, lane)

    # ---- launch ---------------------------------------------------------------------------

    @cute.kernel
    def kernel(
        self,
        q: cute.Tensor,
        k: cute.Tensor,
        v: cute.Tensor,
        gate: cute.Tensor,
        beta: cute.Tensor,
        out: cute.Tensor,
        replay_q: cute.Tensor,
        replay_k: cute.Tensor,
        replay_v: cute.Tensor,
        replay_gate: cute.Tensor,
        replay_beta: cute.Tensor,
        state: cute.Tensor,
        state_indices: cute.Tensor,
        counts: cute.Tensor,
        has_initial_state: cute.Tensor | None,
        checkpoint_states: cute.Tensor | None,
        checkpoint_slots: cute.Tensor | None,
        scale: Float32,
        bound,
    ):
        self.begin_roles(work=bound, layouts=self.smem_layouts())
        t_smem = self.buffer("T").iterator.toint()
        exp2_stride = (_EXP2_BYTE - _GATE_BYTE) // 4  # FP32 elements from the cumsum to its exp2
        gate_layout = cute.make_layout(((16, 4), 2, 1), stride=((1, 32), exp2_stride, 0))
        beta_layout = cute.make_layout(((16, 4), 1), stride=((1, 32), 0))
        params = DecodeParams(
            q=q, k=k, v=v, gate=gate, beta=beta, out=out, replay_q=replay_q, replay_k=replay_k,
            replay_v=replay_v, replay_gate=replay_gate, replay_beta=replay_beta, state=state,
            state_indices=state_indices, counts=counts, has_initial_state=has_initial_state,
            checkpoint_states=checkpoint_states, checkpoint_slots=checkpoint_slots, scale=scale,
            k_smem=self.buffer("K"), v_smem=self.buffer("V"), t_smem=self.buffer("T"), s_smem=self.buffer("S"),
            gate_smem=smem_box(Float32, t_smem + _GATE_BYTE, gate_layout, align=64),
            beta_smem=smem_box(Float32, t_smem + _BETA_BYTE, beta_layout, align=64),
        )  # fmt: skip
        self.run_roles(params, entry_sync=False)

    @cute.jit
    def __call__(
        self,
        q: cute.Tensor,
        k: cute.Tensor,
        v: cute.Tensor,
        gate: cute.Tensor,
        beta: cute.Tensor,
        out: cute.Tensor,
        replay_q: cute.Tensor,
        replay_k: cute.Tensor,
        replay_v: cute.Tensor,
        replay_gate: cute.Tensor,
        replay_beta: cute.Tensor,
        state: cute.Tensor,
        state_indices: cute.Tensor,
        counts: cute.Tensor,
        has_initial_state: cute.Tensor | None,
        checkpoint_states: cute.Tensor | None,
        checkpoint_slots: cute.Tensor | None,
        scale: Float32,
        stream: cuda.CUstream,
    ):
        bound = self.work.bind((out.shape[1], Int32(1), out.shape[0]))
        config = self.launch_config(bound, min_blocks_per_mp=CTAS_PER_SM)
        # Launch without a cluster attribute, like the other single-CTA warpdrive kernels: an
        # explicit 1x1x1 cluster measured 0.1-0.35 us slower per small launch (piece_chain.py).
        del config["cluster"]
        self.kernel.set_name_prefix(self.get_name())
        self.kernel(
            q, k, v, gate, beta, out, replay_q, replay_k, replay_v, replay_gate, replay_beta, state,
            state_indices, counts, has_initial_state, checkpoint_states, checkpoint_slots, scale, bound,
        ).launch(**config, stream=stream)  # fmt: skip


@jit_cache
def compile_gdn_replay_decode(op: GdnReplayDecode):
    """Compile for dynamic batch, heads and slots. Inputs, replay rows and pool rows promise
    16-byte alignment; checkpoint rows only element alignment."""
    batch, heads_k, heads, slots, checkpoint_slots = (cute.sym_int() for _ in range(5))

    def rows(*shape):
        return make_fake_strided_tensor(IO_DTYPE, shape, stride_divisibility=8, assumed_align=16)

    def scalars(*shape):
        return make_fake_strided_tensor(Float32, shape, contiguous_dim=None, assumed_align=4)

    def routes(dtype=cutlass.Int32):
        return make_fake_strided_tensor(dtype, (batch,), assumed_align=dtype.width // 8)

    state_dtype = CUTE_DTYPES[op.state_dtype]
    state = make_fake_strided_tensor(
        state_dtype, (slots, heads, op.d_v, op.d_k), stride_divisibility=128 // state_dtype.width, assumed_align=16
    )
    checkpoint_states = None
    if op.checkpoint_dtype is not None:
        dtype = CUTE_DTYPES[op.checkpoint_dtype]
        checkpoint_states = make_fake_strided_tensor(
            dtype, (checkpoint_slots, heads, op.d_v, op.d_k), assumed_align=dtype.width // 8
        )
    return compile_tvm_ffi(
        op,
        rows(batch, heads_k, op.d_k),
        rows(batch, heads_k, op.d_k),
        rows(batch, heads, op.d_v),
        scalars(batch, heads),
        scalars(batch, heads),
        rows(batch, heads, op.d_v),
        rows(slots, B_T, heads_k, op.d_k),
        rows(slots, B_T, heads_k, op.d_k),
        rows(slots, B_T, heads, op.d_v),
        scalars(slots, B_T, heads),
        scalars(slots, B_T, heads),
        state,
        routes(),
        routes(),
        routes(cutlass.Uint8) if op.has_initial_state else None,
        checkpoint_states,
        routes() if op.checkpoint_dtype is not None else None,
        Float32(1.0),
        name=op.get_name(),
    )


def build_gdn_replay_decode(
    d_k: int,
    d_v: int,
    state_dtype: torch.dtype,
    *,
    has_initial_state: bool,
    checkpoint_dtype: torch.dtype | None,
):
    """Compile (or load) the decode for one configuration and return its launcher, so callers
    resolve the kernel before mutating replay counts.

    The launcher takes the BF16 output `[B, H, V]` to fill (allocated before the counts kernel
    commits the token), BF16 `q`, `k` `[B, HK, K]` and `v` `[B, H, V]`, FP32 `gate`, `beta`
    `[B, H]`, the replay rows and pool, routes, `counts` (each sequence's buffered tokens before
    this one, zero for a fresh slot) and `checkpoint_slots` (the destination of a sequence whose
    chunk completes, else <= 0), both from the replay counts kernel, and returns the output. The
    caller checks shapes and routes, and that the inputs, replay rows and pool have contiguous,
    16-byte aligned rows.
    """
    op = GdnReplayDecode.get_or_build(
        d_k,
        d_v,
        TORCH_NAMES[state_dtype],
        has_initial_state=has_initial_state,
        checkpoint_dtype=None if checkpoint_dtype is None else TORCH_NAMES[checkpoint_dtype],
    )
    return partial(_launch, compile_gdn_replay_decode(op))


def _launch(
    compiled,
    out: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    gate: torch.Tensor,
    beta: torch.Tensor,
    replay_q: torch.Tensor,
    replay_k: torch.Tensor,
    replay_v: torch.Tensor,
    replay_gate: torch.Tensor,
    replay_beta: torch.Tensor,
    state_cache: torch.Tensor,
    state_indices: torch.Tensor,
    counts: torch.Tensor,
    has_initial_state: torch.Tensor | None,
    checkpoint_states: torch.Tensor | None,
    checkpoint_slots: torch.Tensor | None,
    *,
    scale: float,
) -> torch.Tensor:
    if has_initial_state is not None:
        has_initial_state = has_initial_state.view(torch.uint8)
    compiled(
        q, k, v, gate, beta, out, replay_q, replay_k, replay_v, replay_gate, replay_beta, state_cache,
        state_indices, counts, has_initial_state, checkpoint_states, checkpoint_slots, scale,
    )  # fmt: skip
    return out


__all__ = ["GdnReplayDecode", "build_gdn_replay_decode", "compile_gdn_replay_decode"]
