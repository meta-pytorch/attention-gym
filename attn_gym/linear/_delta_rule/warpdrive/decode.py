"""Paged delta-rule decode and ragged speculative verification.

Serves both scalar-gated (GDN) and vector-gated (KDA) recurrences with either softplus
or bounded gate transforms across any ``K`` in ``[1, 256]`` and ``V >= 1`` on NVIDIA SM80+
GPUs. A CTA owns one sequence, one value head and a slab of independent [V, K] state rows.
A group of lanes owns consecutive rows, with 4 or 8 adjacent K channels per lane. Each
token scales those rows by the decay, projects them onto k, adds the rank-one correction,
then projects the unrounded rows onto q. Every step is FP32; only checkpoint stores round
to the pool dtype.
"""

from dataclasses import dataclass

import cutlass
import torch
from cutlass import Float32, Int32, Int64, cute

from attn_gym._backends.cute.utils import cute_dtype, requires_int64_abi, tensor_supports_contiguous_dim
from attn_gym.linear._delta_rule.constants import L2_NORM_EPS, LOG2_E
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
    lower_bound: Float32


def _pool_alignment(aligned: bool, key_dim: int, vec: int) -> int:
    """Element alignment shared by pool slot/head/row strides when vectorized loads apply."""
    if not aligned:
        return 1
    if key_dim % _STATE_VECTOR == 0:
        return _STATE_VECTOR
    if key_dim % vec == 0:
        return vec
    return 1


def _plain_tile_unit(k_pad: int) -> int:
    """Base rows per plain-decode tile and slab schedule unit for a given k_pad bucket."""
    return 4 if k_pad == 256 else 8


def _k_geometry(key_dim: int, pool_dtype: torch.dtype, speculative: bool) -> tuple[int, int, int]:
    """Return ``(k_pad, lanes, vec)`` so ``lanes * vec == k_pad`` with power-of-two lane groups."""
    if key_dim <= 64:
        if not speculative and pool_dtype == torch.bfloat16:
            return 64, 8, 8
        return 64, 16, 4
    if key_dim <= 128:
        if not speculative and pool_dtype == torch.float32:
            return 128, 32, 4
        return 128, 16, 8
    return 256, 32, 8


@cute.jit
def _normalize(x, lanes: cutlass.Constexpr[int], scale):
    """L2-normalize a K-slice distributed across ``lanes`` and multiply by ``scale``."""
    norm = (x * x).reduce(cute.ReductionOp.ADD, Float32(0.0), 0)
    norm = cute.arch.warp_reduction_sum(norm, threads_in_group=lanes)
    return x * (cute.math.rsqrt(norm + L2_NORM_EPS, fastmath=True) * scale)


@cute.jit
def _exp(x):
    """Compute ``exp(x)`` via ``ex2.approx`` without flushing subnormals, matching ``tl.exp``."""
    return cute.math.exp2(x * LOG2_E, approx=True)


@cute.jit
def _decay(x, a, lower_bound, use_lower_bound: cutlass.Constexpr[bool]):
    """Compute multiplicative state decay from ``raw_gate + dt_bias`` and ``exp(A_log)``."""
    if cutlass.const_expr(use_lower_bound):
        return _exp(lower_bound * cute.math.rcp(Float32(1.0) + _exp(-(a * x)), approx=True))
    # See NOTE [Softplus log1p expansion] in decode.py; compute log2(e) * softplus(x) directly
    # so ln(2) * log2(e) cancels in exp2.
    ex = _exp(x)
    poly = ex * (Float32(1.0) + ex * (Float32(-0.5) + ex * (Float32(1.0 / 3.0) - Float32(0.25) * ex))) * LOG2_E
    log2_step = cute.math.log2(Float32(1.0) + ex, fastmath=True)
    log2_step = cutlass.select_(x < -3.0, poly, log2_step)
    log2_step = cutlass.select_(x > 20.0, x * LOG2_E, log2_step)
    return cute.math.exp2(-a * log2_step, approx=True)


@cute.jit
def _beta(p, token, head):
    """Load ``raw_beta`` for one token and head and return ``sigmoid(raw_beta)``."""
    return cute.math.rcp(Float32(1.0) + _exp(-Float32(p.beta[0, token, head])), approx=True)


@cute.jit
def _read_smem_vec(buf, lane, token, vec: cutlass.Constexpr[int], lanes: cutlass.Constexpr[int]):
    """Load a lane's ``vec``-wide K-slice for ``token`` from the staged shared-memory buffer."""
    if cutlass.const_expr(vec == 4):
        return buf[None, lane, token].load()
    out = cute.make_rmem_tensor((8,), Float32)
    for half in cutlass.range_constexpr(2):
        cute.local_tile(out, (4,), (half,)).store(buf[None, lane + lanes * half, token].load())
    return out


@cute.jit
def _write_smem_vec(buf, value, lane, warp, k_pad: cutlass.Constexpr[int]):
    """Store warp ``warp``'s staged K-slice into shared memory in float4 chunks for conflict-free reads."""
    if cutlass.const_expr(k_pad == 64):
        if lane < 16:
            buf[None, lane, warp].store(value)
    elif cutlass.const_expr(k_pad == 128):
        # Store the two float4 halves separately: each group of eight reader
        # lanes gets a contiguous 128 bytes per load without bank conflicts.
        chunk = lane // 2 + (lane % 2) * 16
        buf[None, chunk, warp].store(value)
    else:
        reg = cute.make_rmem_tensor((8,), Float32)
        reg.store(value)
        for half in cutlass.range_constexpr(2):
            buf[None, lane + 32 * half, warp].store(cute.local_tile(reg, (4,), (half,)).load())


@cute.jit
def _project(row, vector, lanes: cutlass.Constexpr[int], packed_f32x2: cutlass.Constexpr[bool]):
    """Accumulate even and odd channels in parallel, then sum across the row's lanes."""
    if cutlass.const_expr(packed_f32x2):
        pair = (Float32(0.0), Float32(0.0))
        for i in cutlass.range_constexpr(0, cute.size(row), 2):
            pair = cute.arch.fma_packed_f32x2((row[i], row[i + 1]), (vector[i], vector[i + 1]), pair)
        total = pair[0] + pair[1]
    else:
        acc0, acc1 = Float32(0.0), Float32(0.0)
        for i in cutlass.range_constexpr(0, cute.size(row), 2):
            acc0 = row[i] * vector[i] + acc0
            acc1 = row[i + 1] * vector[i + 1] + acc1
        total = acc0 + acc1
    return cute.arch.warp_reduction_sum(total, threads_in_group=lanes)


class DeltaRuleDecode(WarpSpecialized):
    """One uniform role. Plain decode stays in registers. In verify, warp w prepares
    token w of a window in shared memory. A CTA barrier publishes each window to all
    warps and a second one protects reuse. Only valid tokens are read. These are raw
    synchronous accesses; there are no channels or outstanding async operations.
    """

    def __init__(
        self,
        heads: int,
        key_heads: int,
        key_dim: int,
        value_dim: int,
        dtype: torch.dtype,
        gate_dtype: torch.dtype,
        beta_dtype: torch.dtype,
        pool_dtype: torch.dtype,
        scalar_gate: bool,
        use_lower_bound: bool,
        speculative: bool,
        has_initial: bool,
        rows: int,
        aligned: bool,
        pool_wide: bool,
        use_int64_offsets: bool,
    ):
        self.heads, self.key_heads = heads, key_heads
        self.key_dim, self.value_dim = key_dim, value_dim
        self.dtype, self.pool_dtype = cute_dtype(dtype), cute_dtype(pool_dtype)
        self.gate_dtype, self.beta_dtype = cute_dtype(gate_dtype), cute_dtype(beta_dtype)
        self.scalar_gate, self.use_lower_bound = scalar_gate, use_lower_bound
        self.speculative, self.has_initial = speculative, has_initial
        self.rows, self.aligned = rows, aligned
        self.pool_wide, self.use_int64_offsets = pool_wide, use_int64_offsets
        self.warps = 4 if speculative else 1
        self.k_pad, self.lanes, self.vec = _k_geometry(key_dim, pool_dtype, speculative)
        self.masked_k = key_dim != self.k_pad
        self.k_vec_aligned = key_dim % self.vec == 0
        self.num_slabs = (value_dim + rows - 1) // rows
        self.masked_v = value_dim % rows != 0
        self.tile_rows = rows if speculative else min(_plain_tile_unit(self.k_pad), rows)
        self.tiles = rows // self.tile_rows
        self.ilp = self.tile_rows // (32 * self.warps // self.lanes)  # Independent rows per lane group.
        self.v_vec_aligned = (
            (not self.masked_v) and ((2 * key_heads * key_dim) % self.ilp == 0) and (value_dim % self.ilp == 0)
        )
        self.roles = {"decode": RoleConfig(range(self.warps), raw=True)}
        self.work = WorkStream(schedule=OneShot(grid="1d"))
        self.smem_plan = SmemPlan()
        if speculative:
            for name in ("Q", "K", "V", "gates") + (() if scalar_gate else ("G",)):
                self.smem_plan.buffer(name, Float32, align=16)
            self.smem_plan.buffer("dst", Int32)

    def get_name(self) -> str:
        """Build a compact kernel symbol name within Linux filename limits."""
        gate = f"{'s' if self.scalar_gate else 'v'}{'b' if self.use_lower_bound else 'p'}"
        dt = {cutlass.Float16: "h", cutlass.BFloat16: "b", cutlass.Float32: "f"}
        dtypes = "".join(dt[t.cute_type] for t in (self.dtype, self.pool_dtype, self.gate_dtype, self.beta_dtype))
        return (
            f"delta_rule_decode_{gate}_h{self.heads}_{self.key_heads}_k{self.key_dim}v{self.value_dim}"
            f"_{dtypes}_s{int(self.speculative)}i{int(self.has_initial)}_v{self.rows}"
            f"_a{int(self.aligned)}w{int(self.pool_wide)}{int(self.use_int64_offsets)}"
        )

    @cute.jit
    def _index(self, value):
        """Widen a token index to int64 when compiled with the int64 offset ABI."""
        return Int64(value) if cutlass.const_expr(self.use_int64_offsets) else value

    @cute.jit
    def _zero_padding_col(self, p, seq, head, col, n):
        """Zero leading and trailing CUDA-Graph padding rows for one output column."""
        for t in cutlass.range(seq, p.cu[0], n):
            p.out[0, self._index(t), head, col] = p.out.element_type(0.0)
        for t in cutlass.range(seq, p.qkv.shape[0] - p.cu[n], n):
            p.out[0, self._index(p.cu[n] + t), head, col] = p.out.element_type(0.0)

    @cute.jit
    def _state_head(self, pool, slot, head):
        """Slice ``pool[slot, head]`` while widening only the scalar base when the pool is int64-indexed."""
        # Widen only the scalar base. Row and lane offsets within [V, K] stay int32.
        if cutlass.const_expr(self.pool_wide):
            return pool[Int64(slot), Int64(head), None, None]
        else:
            return pool[slot, head, None, None]

    @cute.jit
    def _load_qkv_vec(
        self,
        row_1d,
        base_elem,
        lane,
        vec: cutlass.Constexpr[int],
        base_divisible: cutlass.Constexpr[bool],
    ):
        """Load a lane's FP32 q or k vector from packed QKV, zero-padding past ``key_dim``."""
        if cutlass.const_expr(not self.masked_k and base_divisible):
            chunks = cute.zipped_divide(row_1d, (vec,))
            return chunks[None, base_elem // vec + lane].load().to(Float32)
        if cutlass.const_expr(self.key_dim % vec == 0 and base_divisible):
            chunks = cute.zipped_divide(row_1d, (vec,))
            out = cute.make_rmem_tensor((vec,), Float32)
            if lane < self.key_dim // vec:
                out.store(chunks[None, base_elem // vec + lane].load().to(Float32))
            else:
                out.fill(0.0)
            return out.load()
        out = cute.make_rmem_tensor((vec,), Float32)
        for j in cutlass.range_constexpr(vec):
            k_idx = lane * vec + j
            out[j] = Float32(row_1d[base_elem + k_idx]) if k_idx < self.key_dim else Float32(0.0)
        return out.load()

    @cute.jit
    def _qk(self, p, token, head, lane, lanes: cutlass.Constexpr[int]):
        """Load and L2-normalize ``q`` (scaled by ``p.scale``) and ``k`` for one token and head."""
        vec = self.k_pad // lanes
        hk = head // (self.heads // self.key_heads)
        row_1d = p.qkv[self._index(token), None]
        base_div = self.key_dim % vec == 0
        q = self._load_qkv_vec(row_1d, hk * self.key_dim, lane, vec, base_div)
        k = self._load_qkv_vec(row_1d, (self.key_heads + hk) * self.key_dim, lane, vec, base_div)
        return _normalize(q, lanes, p.scale), _normalize(k, lanes, Float32(1.0))

    @cute.jit
    def _gate_decay(self, p, token, head, lane, lanes: cutlass.Constexpr[int]):
        """Compute the scalar (GDN) or per-channel vector (KDA) decay for one token and head."""
        a = _exp(p.a_log[head])
        if cutlass.const_expr(self.scalar_gate):
            x = Float32(p.gate[0, token, head]) + p.bias[head]
            return _decay(x, a, p.lower_bound, self.use_lower_bound)
        vec = self.k_pad // lanes
        out = cute.make_rmem_tensor((vec,), Float32)
        if cutlass.const_expr(not self.masked_k):
            raw = cute.local_tile(p.gate[0, token, head, None], (vec,), (lane,)).load().to(Float32)
            bias = cute.local_tile(p.bias[head, None], (vec,), (lane,)).load()
            for j in cutlass.range_constexpr(vec):
                out[j] = _decay(raw[j] + bias[j], a, p.lower_bound, self.use_lower_bound)
            return out.load()
        if cutlass.const_expr(self.key_dim % vec == 0):
            raw_tile = cute.local_tile(p.gate[0, token, head, None], (vec,), (lane,))
            bias_tile = cute.local_tile(p.bias[head, None], (vec,), (lane,))
            raw_buf = cute.make_rmem_tensor((vec,), Float32)
            bias_buf = cute.make_rmem_tensor((vec,), Float32)
            if lane < self.key_dim // vec:
                raw_buf.store(raw_tile.load().to(Float32))
                bias_buf.store(bias_tile.load())
                for j in cutlass.range_constexpr(vec):
                    out[j] = _decay(raw_buf[j] + bias_buf[j], a, p.lower_bound, self.use_lower_bound)
            else:
                # Neutralize padded K lanes so inf * 0 cannot produce NaN at extreme A_log.
                out.fill(1.0)
            return out.load()
        for j in cutlass.range_constexpr(vec):
            k_idx = lane * vec + j
            if k_idx < self.key_dim:
                out[j] = _decay(
                    Float32(p.gate[0, token, head, k_idx]) + p.bias[head, k_idx],
                    a,
                    p.lower_bound,
                    self.use_lower_bound,
                )
            else:
                out[j] = Float32(1.0)
        return out.load()

    @cute.jit
    def _prepare(self, p, seq, head, base, start, first, end, tid):
        """Stage up to four verify tokens (q, k, v, decays, beta, checkpoint slots) into shared memory."""
        warp, lane = tid // 32, tid % 32
        sq, sk, sv = self.buffer("Q"), self.buffer("K"), self.buffer("V")
        gates, slots = self.buffer("gates"), self.buffer("dst")
        if warp < end - first:
            token = first + warp
            idx = self._index(token)
            col = token - start
            dst = Int32(0)
            if col < p.table.shape[1]:
                dst = p.table[self._index(seq), self._index(col)]
            beta = _beta(p, idx, head)
            prep_lanes = 16 if self.k_pad == 64 else 32
            prep_lane = lane % 16 if cutlass.const_expr(self.k_pad == 64) else lane
            decay = self._gate_decay(p, idx, head, prep_lane, prep_lanes)
            q, k = self._qk(p, token, head, prep_lane, prep_lanes)
            _write_smem_vec(sq, q, lane, warp, self.k_pad)
            _write_smem_vec(sk, k, lane, warp, self.k_pad)
            if cutlass.const_expr(not self.scalar_gate):
                _write_smem_vec(self.buffer("G"), decay, lane, warp, self.k_pad)
            elif lane == 0:
                gates[0, warp] = decay
            v_col_base = 2 * self.key_heads * self.key_dim + head * self.value_dim + base
            if lane < self.rows:
                if cutlass.const_expr(not self.masked_v) or base + lane < self.value_dim:
                    sv[lane, warp] = Float32(p.qkv[idx, v_col_base + lane])
                else:
                    sv[lane, warp] = Float32(0.0)
            if lane == 0:
                if cutlass.const_expr(self.scalar_gate):
                    gates[1, warp] = beta
                else:
                    gates[0, warp] = beta
                slots[0, warp] = dst

    @cute.jit
    def _load(self, source, row, lane, load):
        """Load this lane's ``(vec, ilp)`` state tile from ``source``, zeroing out-of-bounds or fresh rows."""
        tile = cute.make_rmem_tensor((self.vec, self.ilp), source.element_type)
        if cutlass.const_expr(not self.masked_k and not self.masked_v):
            if load:
                for r in cutlass.range_constexpr(self.ilp):
                    chunk = cute.local_tile(source, (1, self.vec), (row + r, lane))
                    tile[None, r].store(chunk[0, None].load())
            else:
                tile.fill(0.0)
            return tile
        tile.fill(0.0)
        if load and (
            cutlass.const_expr(not self.masked_k or not self.k_vec_aligned) or lane < self.key_dim // self.vec
        ):
            for r in cutlass.range_constexpr(self.ilp):
                if cutlass.const_expr(not self.masked_v) or row + r < self.value_dim:
                    if cutlass.const_expr(self.k_vec_aligned):
                        tile[None, r].store(cute.local_tile(source, (1, self.vec), (row + r, lane))[0, None].load())
                    else:
                        for j in cutlass.range_constexpr(self.vec):
                            k_idx = lane * self.vec + j
                            if k_idx < self.key_dim:
                                tile[j, r] = source[row + r, k_idx]
        return tile

    @cute.jit
    def _update(
        self,
        state,
        q,
        k,
        v,
        decay,
        beta,
        dst,
        p,
        token,
        head,
        row,
        lane,
        packed_f32x2: cutlass.Constexpr[bool],
    ):
        """Advance ``state`` by one delta-rule token, store the checkpoint if requested, and write ``out``."""
        for r in cutlass.range_constexpr(self.ilp):
            x = state[None, r]
            for j in cutlass.range_constexpr(0, self.vec, 2):
                d = (decay, decay) if cutlass.const_expr(self.scalar_gate) else (decay[j], decay[j + 1])
                if cutlass.const_expr(packed_f32x2):
                    x[j], x[j + 1] = cute.arch.mul_packed_f32x2((x[j], x[j + 1]), d)
                else:
                    x[j], x[j + 1] = x[j] * d[0], x[j + 1] * d[1]
            delta = (v[r] - _project(x, k, self.lanes, packed_f32x2)) * beta
            for j in cutlass.range_constexpr(0, self.vec, 2):
                if cutlass.const_expr(packed_f32x2):
                    x[j], x[j + 1] = cute.arch.fma_packed_f32x2((delta, delta), (k[j], k[j + 1]), (x[j], x[j + 1]))
                else:
                    x[j] = delta * k[j] + x[j]
                    x[j + 1] = delta * k[j + 1] + x[j + 1]
        if dst > 0 and (
            cutlass.const_expr(not self.masked_k or not self.k_vec_aligned) or lane < self.key_dim // self.vec
        ):
            target = self._state_head(p.pool, dst, head)
            for r in cutlass.range_constexpr(self.ilp):
                if cutlass.const_expr(not self.masked_v) or row + r < self.value_dim:
                    if cutlass.const_expr(self.k_vec_aligned):
                        cute.local_tile(target, (1, self.vec), (row + r, lane))[0, None].store(
                            state[None, r].load().to(target.element_type)
                        )
                    else:
                        for j in cutlass.range_constexpr(self.vec):
                            k_idx = lane * self.vec + j
                            if k_idx < self.key_dim:
                                target[row + r, k_idx] = state[j, r].to(target.element_type)
        for r in cutlass.range_constexpr(self.ilp):
            result = _project(state[None, r], q, self.lanes, packed_f32x2)
            if lane == 0 and (cutlass.const_expr(not self.masked_v) or row + r < self.value_dim):
                p.out[0, self._index(token), head, row + r] = result.to(p.out.element_type)

    @cute.jit
    def _verify(self, p, state, seq, head, base, start, end, tid, packed_f32x2: cutlass.Constexpr[bool]):
        """Step a slab of state rows across all verify tokens of ``seq`` in four-token windows."""
        offset, lane = tid // self.lanes * self.ilp, tid % self.lanes
        first = start
        self._prepare(p, seq, head, base, start, first, end, tid)
        while first < end:
            cute.arch.barrier()
            count = cutlass.min(end - first, self.warps)
            for t in cutlass.range(count, unroll=1):
                q = _read_smem_vec(self.buffer("Q"), lane, t, self.vec, self.lanes)
                k = _read_smem_vec(self.buffer("K"), lane, t, self.vec, self.lanes)
                v = cute.make_rmem_tensor((self.ilp,), Float32)
                for r in cutlass.range_constexpr(self.ilp):
                    v[r] = self.buffer("V")[offset + r, t]
                if cutlass.const_expr(self.scalar_gate):
                    decay, beta = self.buffer("gates")[0, t], self.buffer("gates")[1, t]
                else:
                    decay = _read_smem_vec(self.buffer("G"), lane, t, self.vec, self.lanes)
                    beta = self.buffer("gates")[0, t]
                dst = self.buffer("dst")[0, t]
                self._update(state, q, k, v, decay, beta, dst, p, first + t, head, base + offset, lane, packed_f32x2)
            first += count
            if first < end:
                cute.arch.barrier()
                self._prepare(p, seq, head, base, start, first, end, tid)

    @role(warps=0, raw=True)
    @cute.jit
    def decode(self, p: DecodeParams, me: Local):
        """CTA entry role for both plain single-token decode and ragged speculative verification."""
        cap = get_compile_target().effective_capability
        packed_f32x2 = cap is not None and cap[0] >= 10
        _, (slab, head, seq) = self.work.single_item()
        # Stagger the first slab across heads to spread four-tile state traffic.
        if cutlass.const_expr(self.tiles == 4 and self.num_slabs > 1):
            slab = (slab + head) % self.num_slabs
        base = slab * self.rows
        lane, row = me.tid % self.lanes, base + me.tid // self.lanes * self.ilp
        slot = p.slots[self._index(seq)]
        if cutlass.const_expr(self.speculative):
            start = p.cu[seq]
            end = cutlass.min(p.cu[seq + 1], p.qkv.shape[0])
        else:
            start, end = seq, seq + 1
        if slot <= 0:
            if me.tid < self.rows and (cutlass.const_expr(not self.masked_v) or base + me.tid < self.value_dim):
                for t in cutlass.range(start, end):
                    p.out[0, self._index(t), head, base + me.tid] = p.out.element_type(0.0)
        elif start < end:
            if cutlass.const_expr(not self.speculative):
                idx = self._index(seq)
                beta = _beta(p, idx, head)
                decay = self._gate_decay(p, idx, head, lane, self.lanes)
                q, k = self._qk(p, seq, head, lane, self.lanes)
            source = self._state_head(p.pool, slot, head)
            load = p.initial[seq] if cutlass.const_expr(self.has_initial) else cutlass.Boolean(True)
            tile = self._load(source, row, lane, load)
            state = cute.make_rmem_tensor((self.vec, self.ilp), Float32)
            if cutlass.const_expr(self.speculative):
                state.store(tile.load().to(Float32))
                self._verify(p, state, seq, head, base, start, end, me.tid, packed_f32x2)
            else:
                values = p.qkv[self._index(seq), None]
                v_head_base = 2 * self.key_heads * self.key_dim + head * self.value_dim
                for i in cutlass.range_constexpr(self.tiles):
                    state.store(tile.load().to(Float32))
                    # Issue the next tile's loads before the current tile's two reductions.
                    if cutlass.const_expr(i + 1 < self.tiles):
                        tile = self._load(source, row + self.tile_rows, lane, load)
                    col = v_head_base + row
                    if cutlass.const_expr(self.v_vec_aligned):
                        v = cute.local_tile(values, (self.ilp,), (col // self.ilp,)).load().to(Float32)
                    else:
                        v_reg = cute.make_rmem_tensor((self.ilp,), Float32)
                        for r in cutlass.range_constexpr(self.ilp):
                            v_reg[r] = (
                                Float32(values[col + r])
                                if (cutlass.const_expr(not self.masked_v) or row + r < self.value_dim)
                                else Float32(0.0)
                            )
                        v = v_reg.load()
                    self._update(state, q, k, v, decay, beta, slot, p, seq, head, row, lane, packed_f32x2)
                    row += self.tile_rows
        if cutlass.const_expr(self.speculative):
            n = p.slots.shape[0]
            # One four-warp CTA covers 128 value rows per pass for each padding token.
            if base == 0:
                if cutlass.const_expr(self.value_dim == 128):
                    self._zero_padding_col(p, seq, head, me.tid, n)
                elif cutlass.const_expr(self.value_dim < 128):
                    if me.tid < self.value_dim:
                        self._zero_padding_col(p, seq, head, me.tid, n)
                else:
                    for d in cutlass.range(me.tid, self.value_dim, 128):
                        self._zero_padding_col(p, seq, head, d, n)

    @cute.kernel
    def kernel(self, params, work):
        """Declare shared-memory buffers for speculative decode and dispatch the uniform decode role."""
        layouts = {}
        if cutlass.const_expr(self.speculative):
            smem_chunks = self.k_pad // 4
            layouts = {
                "Q": cute.make_layout((4, smem_chunks, self.warps)),
                "K": cute.make_layout((4, smem_chunks, self.warps)),
                "V": cute.make_layout((self.rows, self.warps)),
                "gates": cute.make_layout((2 if self.scalar_gate else 1, self.warps)),
                "dst": cute.make_layout((1, self.warps)),
            }
            if cutlass.const_expr(not self.scalar_gate):
                layouts["G"] = cute.make_layout((4, smem_chunks, self.warps))
        self.begin_roles(work=work, layouts=layouts)
        self.run_roles(params, entry_sync=False)

    @cute.jit
    def __call__(self, qkv, gate, beta, a_log, bias, pool, slots, initial, cu, table, out, scale, lower_bound, stream):
        params = DecodeParams(qkv, gate, beta, a_log, bias, pool, slots, initial, cu, table, out, scale, lower_bound)
        work = self.work.bind((self.num_slabs, self.heads, slots.shape[0]))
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
def compile_decode(op: DeltaRuleDecode):
    """Compile and cache the TVM-FFI launcher for one static ``DeltaRuleDecode`` configuration."""
    h, hk, k, v = op.heads, op.key_heads, op.key_dim, op.value_dim
    sym = cute.sym_int64 if op.use_int64_offsets else cute.sym_int
    dtype, pool = op.dtype.cute_type, op.pool_dtype.cute_type
    gate_dt = op.gate_dtype.cute_type
    pool_sym = cute.sym_int64 if op.pool_wide else cute.sym_int
    qkv_align = _QKV_ALIGNMENT // (dtype.width // 8)
    qkv_div = qkv_align if op.aligned and (2 * hk * k + h * v) % qkv_align == 0 else 1
    slot_alignment = _pool_alignment(op.aligned, k, op.vec)
    seq, tok = cute.sym_int(), cute.sym_int()
    if op.scalar_gate:
        fake_gate = make_fake_strided_tensor(gate_dt, (1, tok, h), use_int64_strides=op.use_int64_offsets)
        fake_bias = make_fake_compact_tensor(Float32, (h,), assumed_align=4)
    else:
        gate_vec = _QKV_ALIGNMENT // (gate_dt.width // 8)
        gate_align = gate_vec if op.aligned and k % gate_vec == 0 else 1
        fake_gate = cute.runtime.make_fake_tensor(
            gate_dt,
            (1, tok, h, k),
            stride=(sym(), sym(divisibility=gate_align), k, 1),
            assumed_align=gate_align * (gate_dt.width // 8),
        )
        bias_align = _QKV_ALIGNMENT if op.aligned and k % 4 == 0 else 4
        fake_bias = make_fake_compact_tensor(Float32, (h, k), assumed_align=bias_align)
    return compile_tvm_ffi(
        op,
        make_fake_strided_tensor(
            dtype,
            (tok, 2 * hk * k + h * v),
            stride_divisibility=qkv_div,
            use_int64_strides=op.use_int64_offsets,
        ),
        fake_gate,
        make_fake_strided_tensor(op.beta_dtype.cute_type, (1, tok, h), use_int64_strides=op.use_int64_offsets),
        make_fake_compact_tensor(Float32, (h,), assumed_align=4),
        fake_bias,
        cute.runtime.make_fake_tensor(
            pool,
            (pool_sym(), h, v, k),
            stride=(pool_sym(divisibility=slot_alignment), v * k, k, 1),
            assumed_align=slot_alignment * (pool.width // 8),
        ),
        make_fake_strided_tensor(Int32, (seq,), contiguous_dim=None, use_int64_strides=op.use_int64_offsets),
        make_fake_compact_tensor(cutlass.Boolean, (seq,), assumed_align=1) if op.has_initial else None,
        make_fake_compact_tensor(Int32, (cute.sym_int(),), assumed_align=4) if op.speculative else None,
        make_fake_strided_tensor(Int32, (seq, sym()), contiguous_dim=None, use_int64_strides=op.use_int64_offsets)
        if op.speculative
        else None,
        make_fake_compact_tensor(dtype, (1, tok, h, v), assumed_align=dtype.width // 8),
        Float32(0.0),
        Float32(0.0),
        gpu_arch=get_compile_target().gpu_arch,
    )


def _decode_rows(
    work: int,
    pool_dtype: torch.dtype,
    speculative: bool,
    num_sms: int,
    key_dim: int = 128,
    value_dim: int = 128,
) -> int:
    """Balance grid fill against sharing q/k and gate preprocessing across state rows."""
    fp32 = pool_dtype == torch.float32
    k_pad, lanes, _ = _k_geometry(key_dim, pool_dtype, speculative)
    warps = 4 if speculative else 1
    min_rows = (32 * warps) // lanes
    unit = _plain_tile_unit(k_pad)
    if speculative:
        rows = 2 * unit if fp32 or work <= num_sms else 4 * unit
    # At unit rows per warp, FP32 pools need about twice the grid of BF16 to break even
    # with unit // 2 rows. Pipeline 2 or 4 tiles only when there are enough independent heads.
    elif work * max(1, value_dim // unit) < (10 if fp32 else 5) * num_sms:
        rows = unit // 2
    elif fp32 or work <= 2 * num_sms:
        rows = unit
    else:
        rows = 2 * unit if work * max(1, value_dim // (4 * unit)) < 14 * num_sms else 4 * unit
    # Cap slab size at the smallest power-of-two multiple of min_rows covering value_dim
    # so small V never launches oversized mostly-masked slabs.
    while rows > min_rows and rows // 2 >= value_dim:
        rows //= 2
    return max(min_rows, rows)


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
    *,
    key_heads: int,
    scalar_gate: bool,
    use_lower_bound: bool,
    lower_bound: float,
    op_name: str,
) -> None:
    """Validate aliasing, select the tile/ABI config, and launch the compiled warpdrive decode kernel."""
    validate_decode_aliases(op_name, out, pool, qkv, gate, beta, a_log, bias, slots, initial, cu, table)
    h, v, k = pool.shape[1:]
    hk = key_heads
    spec = cu is not None
    _, _, vec = _k_geometry(k, pool.dtype, spec)
    pool_align_bytes = _pool_alignment(True, k, vec) * pool.element_size()
    aligned = (
        (k % vec == 0)
        and tensor_supports_contiguous_dim(pool, alignment_bytes=pool_align_bytes)
        and tensor_supports_contiguous_dim(qkv, alignment_bytes=_QKV_ALIGNMENT)
        and (
            scalar_gate
            or (
                tensor_supports_contiguous_dim(gate, alignment_bytes=_QKV_ALIGNMENT)
                and tensor_supports_contiguous_dim(bias, alignment_bytes=_QKV_ALIGNMENT)
            )
        )
    )
    pool_wide = requires_int64_abi(pool)
    wide = requires_int64_abi(qkv, gate, beta, slots, table, out)
    # NOTE [Delta-rule decode batch invariance]: the mode, key_dim and pool dtype fix the K
    # lanes per row. Every tile uses the same paired FMA chains and butterfly reductions;
    # only independent V rows move. A verify window always normalizes each token in one warp.
    target = detect_cuda_compile_target(qkv.device.index)
    assert target.sm_count is not None
    rows = _decode_rows(slots.shape[0] * h, pool.dtype, spec, target.sm_count, k, v)
    op = DeltaRuleDecode.get_or_build(
        h,
        hk,
        k,
        v,
        qkv.dtype,
        gate.dtype,
        beta.dtype,
        pool.dtype,
        scalar_gate,
        use_lower_bound,
        spec,
        initial is not None,
        rows,
        aligned,
        pool_wide,
        wide,
    )
    with compile_target_scope(target):
        compile_decode(op)(qkv, gate, beta, a_log, bias, pool, slots, initial, cu, table, out, scale, lower_bound)
