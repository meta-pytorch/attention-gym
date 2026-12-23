"""Paged GDN decode and ragged speculative verification for 128-wide heads.

A CTA owns one sequence, one value head and a slab of independent [V, K] state
rows. A group of lanes owns consecutive rows, with 4 or 8 adjacent K channels per
lane. Each token scales those rows by the decay, projects them onto k, adds the
rank-one correction, then projects the unrounded rows onto q. Every step is FP32;
only checkpoint stores round to the pool dtype.
"""

from dataclasses import dataclass

import cutlass
import torch
from cutlass import Float32, Int32, Int64, cute

from attn_gym._backends.cute.utils import cute_dtype, requires_int64_abi, tensor_supports_contiguous_dim
from attn_gym.linear._delta_rule.constants import LOG2_E
from attn_gym.linear._delta_rule.validation import validate_decode_aliases
from attn_gym.warpdrive import Local, OneShot, RoleConfig, SmemPlan, WarpSpecialized, WorkStream, role
from attn_gym.warpdrive.cache import (
    compile_tvm_ffi,
    get_compile_target,
    jit_cache,
    make_fake_compact_tensor,
    make_fake_strided_tensor,
)
from attn_gym.warpdrive.cache.target import compile_target_scope, detect_cuda_compile_target
from attn_gym.warpdrive.kernel import REGS_PER_SM

_STATE_VECTOR = 8  # elements
_QKV_ALIGNMENT = 16  # bytes


@dataclass(frozen=True)
class DecodeParams:
    qkv: cute.Tensor
    gate: cute.Tensor
    beta: cute.Tensor
    a_log: cute.Tensor
    bias: cute.Tensor
    pool: cute.Tensor
    slots: cute.Tensor
    initial: cute.Tensor | None
    cu: cute.Tensor | None
    table: cute.Tensor | None
    out: cute.Tensor
    scale: Float32


@cute.jit
def _normalize(x, lanes: cutlass.Constexpr[int], scale):
    norm = (x * x).reduce(cute.ReductionOp.ADD, Float32(0.0), 0)
    norm = cute.arch.warp_reduction_sum(norm, threads_in_group=lanes)
    return x * (cute.math.rsqrt(norm + 1e-6, fastmath=True) * scale)


@cute.jit
def _exp(x):
    # Like tl.exp, use ex2.approx without flushing subnormals to zero.
    return cute.math.exp2(x * LOG2_E, approx=True)


@cute.jit
def _gates(p, token, head):
    x = Float32(p.gate[0, token, head]) + p.bias[head]
    beta = Float32(p.beta[0, token, head])
    # Keep the log1p outside the select so it can overlap the state loads.
    step = cute.math.log1p(_exp(x))
    step = x if x > 20.0 else step
    return _exp(-_exp(p.a_log[head]) * step), cute.math.rcp(1.0 + _exp(-beta), approx=True)


@cute.jit
def _project(row, vector):
    """Accumulate even and odd channels in parallel, then sum across the row's lanes."""
    pair = (Float32(0.0), Float32(0.0))
    for i in cutlass.range_constexpr(0, cute.size(row), 2):
        pair = cute.arch.fma_packed_f32x2((row[i], row[i + 1]), (vector[i], vector[i + 1]), pair)
    return cute.arch.warp_reduction_sum(pair[0] + pair[1], threads_in_group=128 // cute.size(row))


class GDNDecode(WarpSpecialized):
    """One uniform role. Plain decode stays in registers. In verify, warp w prepares
    token w of a window in shared memory. A CTA barrier publishes each window to all
    warps and a second one protects reuse. Only valid tokens are read. These are raw
    synchronous accesses; there are no channels or outstanding async operations.
    """

    def __init__(
        self,
        heads: int,
        key_heads: int,
        dtype: torch.dtype,
        gate_dtype: torch.dtype,
        beta_dtype: torch.dtype,
        pool_dtype: torch.dtype,
        speculative: bool,
        has_initial: bool,
        rows: int,
        aligned: bool,
        pool_wide: bool,
        use_int64_offsets: bool,
    ):
        self.heads, self.key_heads = heads, key_heads
        self.dtype, self.pool_dtype = cute_dtype(dtype), cute_dtype(pool_dtype)
        self.gate_dtype, self.beta_dtype = cute_dtype(gate_dtype), cute_dtype(beta_dtype)
        self.speculative, self.has_initial = speculative, has_initial
        self.rows, self.aligned = rows, aligned
        self.pool_wide, self.use_int64_offsets = pool_wide, use_int64_offsets
        self.warps = 4 if speculative else 1
        self.lanes = 32 if not speculative and pool_dtype == torch.float32 else 16
        self.vec = 128 // self.lanes
        self.tile_rows = rows if speculative else min(8, rows)
        self.tiles = rows // self.tile_rows
        self.ilp = self.tile_rows // (32 * self.warps // self.lanes)  # Independent rows per lane group.
        self.roles = {"decode": RoleConfig(range(self.warps), raw=True)}
        self.work = WorkStream(schedule=OneShot(grid="1d"))
        self.smem_plan = SmemPlan()
        if speculative:
            for name in ("Q", "K", "V", "gates"):
                self.smem_plan.buffer(name, Float32, align=16)
            self.smem_plan.buffer("dst", Int32)

    def get_name(self) -> str:
        return (
            f"gdn_decode_h{self.heads}_{self.key_heads}_{self.dtype.name}_{self.pool_dtype.name}"
            f"_{self.gate_dtype.name}_{self.beta_dtype.name}_s{int(self.speculative)}i{int(self.has_initial)}"
            f"_v{self.rows}_a{int(self.aligned)}w{int(self.pool_wide)}{int(self.use_int64_offsets)}"
        )

    @cute.jit
    def _index(self, value):
        return Int64(value) if cutlass.const_expr(self.use_int64_offsets) else value

    @cute.jit
    def _state_head(self, pool, slot, head):
        # Widen only the scalar base. Row and lane offsets within [V, K] stay int32.
        if cutlass.const_expr(self.pool_wide):
            return pool[Int64(slot), Int64(head), None, None]
        else:
            return pool[slot, head, None, None]

    @cute.jit
    def _qk(self, p, token, head, lane, lanes: cutlass.Constexpr[int]):
        hk = head // (self.heads // self.key_heads)
        chunks = cute.zipped_divide(p.qkv[self._index(token), None], (128 // lanes,))
        q = chunks[None, hk * lanes + lane].load().to(Float32)
        k = chunks[None, (self.key_heads + hk) * lanes + lane].load().to(Float32)
        return _normalize(q, lanes, p.scale), _normalize(k, lanes, Float32(1.0))

    @cute.jit
    def _prepare(self, p, seq, head, base, start, first, end, tid):
        warp, lane = tid // 32, tid % 32
        sq, sk, sv = self.buffer("Q"), self.buffer("K"), self.buffer("V")
        gates, slots = self.buffer("gates"), self.buffer("dst")
        if warp < end - first:
            token = first + warp
            col = token - start
            dst = Int32(0)
            if col < p.table.shape[1]:
                dst = p.table[self._index(seq), self._index(col)]
            decay, beta = _gates(p, self._index(token), head)
            q, k = self._qk(p, token, head, lane, 32)
            # Store the two float4 halves separately: each group of eight reader
            # lanes gets a contiguous 128 bytes per load without bank conflicts.
            chunk = lane // 2 + (lane % 2) * 16
            sq[None, chunk, warp].store(q)
            sk[None, chunk, warp].store(k)
            if lane < self.rows:
                sv[lane, warp] = Float32(p.qkv[self._index(token), (2 * self.key_heads + head) * 128 + base + lane])
            if lane == 0:
                gates[0, warp] = decay
                gates[1, warp] = beta
                slots[0, warp] = dst

    @cute.jit
    def _load(self, source, row, lane, load):
        tile = cute.make_rmem_tensor((self.vec, self.ilp), source.element_type)
        if load:
            for r in cutlass.range_constexpr(self.ilp):
                chunk = cute.local_tile(source, (1, self.vec), (row + r, lane))
                tile[None, r].store(chunk[0, None].load())
        else:
            tile.fill(0.0)
        return tile

    @cute.jit
    def _update(self, state, q, k, v, decay, beta, dst, p, token, head, row, lane):
        for r in cutlass.range_constexpr(self.ilp):
            x = state[None, r]
            for j in cutlass.range_constexpr(0, self.vec, 2):
                x[j], x[j + 1] = cute.arch.mul_packed_f32x2((x[j], x[j + 1]), (decay, decay))
            delta = (v[r] - _project(x, k)) * beta
            for j in cutlass.range_constexpr(0, self.vec, 2):
                x[j], x[j + 1] = cute.arch.fma_packed_f32x2((delta, delta), (k[j], k[j + 1]), (x[j], x[j + 1]))
        if dst > 0:
            target = self._state_head(p.pool, dst, head)
            for r in cutlass.range_constexpr(self.ilp):
                tile = cute.local_tile(target, (1, self.vec), (row + r, lane))
                tile[0, None].store(state[None, r].load().to(target.element_type))
        for r in cutlass.range_constexpr(self.ilp):
            result = _project(state[None, r], q)
            if lane == 0:
                p.out[0, self._index(token), head, row + r] = result.to(p.out.element_type)

    @cute.jit
    def _verify(self, p, state, seq, head, base, start, end, tid):
        offset, lane = tid // 16 * self.ilp, tid % 16
        first = start
        self._prepare(p, seq, head, base, start, first, end, tid)
        while first < end:
            cute.arch.barrier()
            count = cutlass.min(end - first, self.warps)
            for t in cutlass.range(count, unroll=1):
                q = cute.make_rmem_tensor((8,), Float32)
                k = cute.make_rmem_tensor((8,), Float32)
                for half in cutlass.range_constexpr(2):
                    cute.local_tile(q, (4,), (half,)).store(self.buffer("Q")[None, lane + 16 * half, t].load())
                    cute.local_tile(k, (4,), (half,)).store(self.buffer("K")[None, lane + 16 * half, t].load())
                v = cute.make_rmem_tensor((self.ilp,), Float32)
                for r in cutlass.range_constexpr(self.ilp):
                    v[r] = self.buffer("V")[offset + r, t]
                decay, beta = self.buffer("gates")[0, t], self.buffer("gates")[1, t]
                dst = self.buffer("dst")[0, t]
                self._update(state, q, k, v, decay, beta, dst, p, first + t, head, base + offset, lane)
            first += count
            if first < end:
                cute.arch.barrier()
                self._prepare(p, seq, head, base, start, first, end, tid)

    @role(warps=0, raw=True)
    @cute.jit
    def decode(self, p: DecodeParams, me: Local):
        _, (slab, head, seq) = self.work.single_item()
        # Stagger the first slab across heads to spread four-tile state traffic.
        if cutlass.const_expr(self.tiles == 4):
            slab = (slab + head) % (128 // self.rows)
        base = slab * self.rows
        lane, row = me.tid % self.lanes, base + me.tid // self.lanes * self.ilp
        slot = p.slots[self._index(seq)]
        if cutlass.const_expr(self.speculative):
            start = p.cu[seq]
            end = cutlass.min(p.cu[seq + 1], p.qkv.shape[0])
        else:
            start, end = seq, seq + 1
        if slot <= 0:
            if me.tid < self.rows:
                for t in cutlass.range(start, end):
                    p.out[0, self._index(t), head, base + me.tid] = p.out.element_type(0.0)
        elif start < end:
            if cutlass.const_expr(not self.speculative):
                decay, beta = _gates(p, self._index(seq), head)
                q, k = self._qk(p, seq, head, lane, self.lanes)
            source = self._state_head(p.pool, slot, head)
            load = p.initial[seq] if cutlass.const_expr(self.has_initial) else cutlass.Boolean(True)
            tile = self._load(source, row, lane, load)
            state = cute.make_rmem_tensor((self.vec, self.ilp), Float32)
            if cutlass.const_expr(self.speculative):
                state.store(tile.load().to(Float32))
                self._verify(p, state, seq, head, base, start, end, me.tid)
            else:
                values = p.qkv[self._index(seq), None]
                for i in cutlass.range_constexpr(self.tiles):
                    state.store(tile.load().to(Float32))
                    # Issue the next tile's loads before the current tile's two reductions.
                    if cutlass.const_expr(i + 1 < self.tiles):
                        tile = self._load(source, row + self.tile_rows, lane, load)
                    col = (2 * self.key_heads + head) * 128 + row
                    v = cute.local_tile(values, (self.ilp,), (col // self.ilp,)).load().to(Float32)
                    self._update(state, q, k, v, decay, beta, slot, p, seq, head, row, lane)
                    row += self.tile_rows
        if cutlass.const_expr(self.speculative):
            n = p.slots.shape[0]
            # One four-warp CTA covers the whole value head for each padding token.
            if base == 0:
                for t in cutlass.range(seq, p.cu[0], n):
                    p.out[0, self._index(t), head, me.tid] = p.out.element_type(0.0)
                for t in cutlass.range(seq, p.qkv.shape[0] - p.cu[n], n):
                    p.out[0, self._index(p.cu[n] + t), head, me.tid] = p.out.element_type(0.0)

    @cute.kernel
    def kernel(self, params, work):
        layouts = {}
        if cutlass.const_expr(self.speculative):
            layouts = {
                "Q": cute.make_layout((4, 32, self.warps)),
                "K": cute.make_layout((4, 32, self.warps)),
                "V": cute.make_layout((self.rows, self.warps)),
                "gates": cute.make_layout((2, self.warps)),
                "dst": cute.make_layout((1, self.warps)),
            }
        self.begin_roles(work=work, layouts=layouts)
        self.run_roles(params, entry_sync=False)

    @cute.jit
    def __call__(self, qkv, gate, beta, a_log, bias, pool, slots, initial, cu, table, out, scale, stream):
        params = DecodeParams(qkv, gate, beta, a_log, bias, pool, slots, initial, cu, table, out, scale)
        work = self.work.bind((128 // self.rows, self.heads, slots.shape[0]))
        # SM100/103 ptxas spills FP32 verify at 48 registers. Budget 56 per lane instead.
        # SM107 compiles it without spills and needs no hint.
        min_blocks = None
        if cutlass.const_expr(
            self.speculative
            and self.pool_dtype.cute_type is Float32
            and get_compile_target().effective_capability in ((10, 0), (10, 3))
        ):
            min_blocks = REGS_PER_SM // (56 * self.num_threads)
        config = self.launch_config(work, min_blocks_per_mp=min_blocks)
        del config["cluster"]  # A single independent CTA, no cluster attribute.
        self.kernel.set_name_prefix(self.get_name())
        self.kernel(params, work).launch(**config, stream=stream)


@jit_cache
def compile_decode(op: GDNDecode):
    h, hk = op.heads, op.key_heads
    sym = cute.sym_int64 if op.use_int64_offsets else cute.sym_int
    dtype, pool = op.dtype.cute_type, op.pool_dtype.cute_type
    pool_sym = cute.sym_int64 if op.pool_wide else cute.sym_int
    slot_alignment = _STATE_VECTOR if op.aligned else 1
    seq, tok = cute.sym_int(), cute.sym_int()
    return compile_tvm_ffi(
        op,
        make_fake_strided_tensor(
            dtype,
            (tok, (2 * hk + h) * 128),
            stride_divisibility=_QKV_ALIGNMENT // (dtype.width // 8) if op.aligned else 1,
            use_int64_strides=op.use_int64_offsets,
        ),
        make_fake_strided_tensor(op.gate_dtype.cute_type, (1, tok, h), use_int64_strides=op.use_int64_offsets),
        make_fake_strided_tensor(op.beta_dtype.cute_type, (1, tok, h), use_int64_strides=op.use_int64_offsets),
        make_fake_compact_tensor(Float32, (h,), assumed_align=4),
        make_fake_compact_tensor(Float32, (h,), assumed_align=4),
        cute.runtime.make_fake_tensor(
            pool,
            (pool_sym(), h, 128, 128),
            stride=(pool_sym(divisibility=slot_alignment), 128 * 128, 128, 1),
            assumed_align=slot_alignment * (pool.width // 8),
        ),
        make_fake_strided_tensor(Int32, (seq,), contiguous_dim=None, use_int64_strides=op.use_int64_offsets),
        make_fake_compact_tensor(cutlass.Boolean, (seq,), assumed_align=1) if op.has_initial else None,
        make_fake_compact_tensor(Int32, (cute.sym_int(),), assumed_align=4) if op.speculative else None,
        make_fake_strided_tensor(Int32, (seq, sym()), contiguous_dim=None, use_int64_strides=op.use_int64_offsets)
        if op.speculative
        else None,
        make_fake_compact_tensor(dtype, (1, tok, h, 128), assumed_align=dtype.width // 8),
        Float32(0.0),
        gpu_arch=get_compile_target().gpu_arch,
    )


def _decode_rows(work: int, pool_dtype: torch.dtype, speculative: bool, num_sms: int) -> int:
    """Balance grid fill against sharing q/k and gate preprocessing across state rows."""
    fp32 = pool_dtype == torch.float32
    if speculative:
        return 16 if fp32 or work <= num_sms else 32
    # At 8 rows per warp, FP32 pools need about twice the grid of BF16 to break even
    # with 4 rows. Pipeline 2 or 4 tiles only when there are enough independent heads.
    if work * (128 // 8) < (10 if fp32 else 5) * num_sms:
        return 4
    if fp32 or work <= 2 * num_sms:
        return 8
    return 16 if work * (128 // 32) < 14 * num_sms else 32


def launch_decode(
    qkv: torch.Tensor,
    gate: torch.Tensor,
    beta: torch.Tensor,
    a_log: torch.Tensor,
    bias: torch.Tensor,
    pool: torch.Tensor,
    slots: torch.Tensor,
    initial: torch.Tensor | None,
    cu: torch.Tensor | None,
    table: torch.Tensor | None,
    out: torch.Tensor,
    scale: float,
) -> None:
    validate_decode_aliases("recurrent_gdn_decode", out, pool, qkv, gate, beta, a_log, bias, slots, initial, cu, table)
    h = pool.shape[1]
    hk = (qkv.shape[1] // 128 - h) // 2
    spec = cu is not None
    aligned = tensor_supports_contiguous_dim(
        pool, alignment_bytes=_STATE_VECTOR * pool.element_size()
    ) and tensor_supports_contiguous_dim(qkv, alignment_bytes=_QKV_ALIGNMENT)
    pool_wide = requires_int64_abi(pool)
    wide = requires_int64_abi(qkv, gate, beta, slots, table, out)
    # NOTE [GDN decode batch invariance]: the mode and pool dtype fix the K
    # lanes per row. Every tile uses the same packed FP32 multiply, paired
    # FMA chains and butterfly reductions; only independent V rows move.
    # A verify window always normalizes each token in one warp.
    target = detect_cuda_compile_target(qkv.device.index)
    assert target.sm_count is not None
    rows = _decode_rows(slots.shape[0] * h, pool.dtype, spec, target.sm_count)
    op = GDNDecode.get_or_build(
        h, hk, qkv.dtype, gate.dtype, beta.dtype, pool.dtype, spec, initial is not None, rows, aligned, pool_wide, wide
    )
    with compile_target_scope(target):
        compile_decode(op)(qkv, gate, beta, a_log, bias, pool, slots, initial, cu, table, out, scale)
