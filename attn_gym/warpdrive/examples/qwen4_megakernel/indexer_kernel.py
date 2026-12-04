"""Qwen4 indexed-attention projections, cache append and complete-group scores.

The four GEMVs publish bf16 rows. One warp then owns each query, KV, indexer query or
pooled-key head. The pooled-key warp reads three previous raw keys and takes the fourth
from the projection, so no warp consumes a cache entry another warp is writing. Scoring
and selection run on the same stream *after* the append; the incomplete tail is not scored.
"""

from dataclasses import dataclass
from importlib import import_module

import cutlass
import torch
from cuda.bindings import driver as cuda
from cutlass import BFloat16, Float32, Int32, cute

from attn_gym.warpdrive import Local, WarpSpecialized, WorkStream, role
from attn_gym.warpdrive.cache import compile_tvm_ffi, jit_cache, make_fake_compact_tensor
from attn_gym.warpdrive.examples.megakernel.regmath import bf16_round, fp32_reciprocal, group_sum

HEADS, KV_HEADS, DIM = 16, 2, 256
INDEX_HEADS, INDEX_DIM, GROUP = 4, 128, 4
SCORE_WARPS = 8
PROJ_WIDTHS = (2 * HEADS * DIM, KV_HEADS * DIM, KV_HEADS * DIM, (INDEX_HEADS + 1) * INDEX_DIM)


@cute.jit
def _read_head(src, offset, lane, dim: cutlass.Constexpr):
    frag = cute.make_rmem_tensor(dim // 32, Float32)
    for i in cutlass.range_constexpr(dim // 32):
        frag[i] = Float32(src[offset + lane + 32 * i])
    return frag


@cute.jit
def _write_norm_rope(frag, norm, dst, inv_freq, pos, lane, eps: cutlass.Constexpr):
    """Lane l owns dimensions l, l+32, ...: its first two values form one rotary pair."""
    parts = cute.size(frag)
    ssq = Float32(0)
    for i in cutlass.range_constexpr(parts):
        ssq += frag[i] * frag[i]
    scale = cute.math.rsqrt(group_sum(ssq, 32) * (1.0 / (32 * parts)) + eps)
    for i in cutlass.range_constexpr(parts):
        frag[i] = bf16_round(frag[i] * scale * (1.0 + Float32(norm[lane + 32 * i])))
    angle = Float32(pos) * inv_freq[lane]
    c, s = bf16_round(cute.math.cos(angle)), bf16_round(cute.math.sin(angle))
    a, b = frag[0], frag[1]
    # HF multiplies two bf16 tensors twice, then adds their rounded products.
    frag[0] = bf16_round(a * c) - bf16_round(b * s)
    frag[1] = bf16_round(b * c) + bf16_round(a * s)
    for i in cutlass.range_constexpr(parts):
        dst[lane + 32 * i] = BFloat16(frag[i])


@dataclass(frozen=True)
class AppendParams:
    rows: tuple
    norms: tuple
    caches: tuple
    outputs: tuple
    inv_freq: cute.Tensor
    position: cute.Tensor


class AppendHeads(WarpSpecialized):
    """One warp per head; no channels or inter-warp dependencies."""

    def __init__(self, eps: float):
        self.eps = eps
        self.work = WorkStream()

    def get_name(self) -> str:
        return f"warpdrive_qwen4_append_heads{self.trace_key()}"

    @role(warps=0, raw=True)
    @cute.jit
    def append(self, p: AppendParams, *, me: Local):
        _, (head, _, _) = self.work.single_item()
        self.append_head(p, head, me.lane)

    @cute.jit
    def append_head(self, p: AppendParams, head, lane):
        qg, k, v, iqk = p.rows
        q_norm, k_norm, iq_norm, ik_norm = p.norms
        k_cache, v_cache, raw_keys, pooled = p.caches
        queries, gate, index_queries = p.outputs
        pos, inv_freq = p.position[0], p.inv_freq
        if head < HEADS:
            q = _read_head(qg, head * 2 * DIM, lane, DIM)
            _write_norm_rope(q, q_norm, queries[head, None], inv_freq, pos, lane, self.eps)
            for i in cutlass.range_constexpr(DIM // 32):
                d = lane + 32 * i
                gate[head * DIM + d] = qg[(head * 2 + 1) * DIM + d]
        elif head < HEADS + KV_HEADS:
            h = head - HEADS
            key = _read_head(k, h * DIM, lane, DIM)
            _write_norm_rope(key, k_norm, k_cache[h, pos, None], inv_freq, pos, lane, self.eps)
            for i in cutlass.range_constexpr(DIM // 32):
                d = lane + 32 * i
                v_cache[h, pos, d] = v[h * DIM + d]
        elif head < HEADS + KV_HEADS + INDEX_HEADS:
            h = head - HEADS - KV_HEADS
            iq = _read_head(iqk, h * INDEX_DIM, lane, INDEX_DIM)
            _write_norm_rope(iq, iq_norm, index_queries[h, None], inv_freq, pos, lane, self.eps)
        else:
            key = _read_head(iqk, INDEX_HEADS * INDEX_DIM, lane, INDEX_DIM)
            for i in cutlass.range_constexpr(INDEX_DIM // 32):
                raw_keys[pos, lane + 32 * i] = BFloat16(key[i])
            if (pos + 1) % GROUP == 0:
                start = pos - (GROUP - 1)
                for i in cutlass.range_constexpr(INDEX_DIM // 32):
                    total = Float32(0)
                    for j in cutlass.range_constexpr(GROUP - 1):
                        total += Float32(raw_keys[start + j, lane + 32 * i])
                    key[i] = bf16_round((total + key[i]) * (1.0 / GROUP))
                _write_norm_rope(
                    key, ik_norm, pooled[pos // GROUP, None], inv_freq, start, lane, self.eps
                )

    @cute.kernel
    def kernel(self, rows, norms, caches, outputs, inv_freq, pos, bound):
        self.begin_roles(work=bound)
        self.run_roles(AppendParams(rows, norms, caches, outputs, inv_freq, pos))

    @cute.jit
    def __call__(
        self, qg, k, v, iqk, q_norm, k_norm, iq_norm, ik_norm, k_cache, v_cache, raw_keys,
        pooled, q, gate, iq, inv_freq, pos, stream: cuda.CUstream,
    ):  # fmt: skip
        bound = self.work.bind((HEADS + KV_HEADS + INDEX_HEADS + 1, 1, 1))
        self.kernel.set_name_prefix(self.get_name())
        self.kernel(
            (qg, k, v, iqk),
            (q_norm, k_norm, iq_norm, ik_norm),
            (k_cache, v_cache, raw_keys, pooled),
            (q, gate, iq),
            inv_freq,
            pos,
            bound,
        ).launch(**self.launch_config(bound), stream=stream)


@jit_cache
def compile_append(op: AppendHeads):
    def bf(*shape):
        return make_fake_compact_tensor(BFloat16, shape, assumed_align=2)

    length, groups = cute.sym_int(divisibility=GROUP), cute.sym_int()
    return compile_tvm_ffi(
        op,
        *(bf(width) for width in PROJ_WIDTHS),
        bf(DIM),
        bf(DIM),
        bf(INDEX_DIM),
        bf(INDEX_DIM),
        bf(KV_HEADS, length, DIM),
        bf(KV_HEADS, length, DIM),
        bf(length, INDEX_DIM),
        bf(groups, INDEX_DIM),
        bf(HEADS, DIM),
        bf(HEADS * DIM),
        bf(INDEX_HEADS, INDEX_DIM),
        make_fake_compact_tensor(Float32, (32,), assumed_align=4),
        make_fake_compact_tensor(Int32, (1,), assumed_align=4),
    )


@cute.jit
def group_score(q, keys, g, lane):
    key = _read_head(keys[g, None], 0, lane, INDEX_DIM)
    total = Float32(0)
    for h in cutlass.range_constexpr(INDEX_HEADS):
        dot = Float32(0)
        for i in cutlass.range_constexpr(INDEX_DIM // 32):
            dot += Float32(q[h, lane + 32 * i]) * key[i]
        total += cute.arch.fmax(group_sum(dot, 32), Float32(0))
    return total * fp32_reciprocal(INDEX_DIM**0.5)


@dataclass(frozen=True)
class ScoreParams:
    q: cute.Tensor
    keys: cute.Tensor
    scores: cute.Tensor
    pos: cute.Tensor
    budget: Int32


class ScoreGroups(WarpSpecialized):
    """One warp per group, loading its key once for the four fp32 query dot products."""

    def __init__(self):
        self.work = WorkStream()

    def get_name(self) -> str:
        return f"warpdrive_qwen4_score_groups{self.trace_key()}"

    @role(warps=range(SCORE_WARPS), raw=True)
    @cute.jit
    def score(self, p: ScoreParams, *, me: Local):
        _, (cta, _, _) = self.work.single_item()
        count = (p.pos[0] + 1) // GROUP
        if count > p.budget:
            g = cta * SCORE_WARPS + me.warp
            while g < count:
                score = group_score(p.q, p.keys, g, me.lane)
                if me.lane == 0:
                    p.scores[g] = score
                g += cute.arch.grid_dim()[0] * SCORE_WARPS

    @cute.kernel
    def kernel(self, q, keys, scores, pos, budget, bound):
        self.begin_roles(work=bound)
        self.run_roles(ScoreParams(q, keys, scores, pos, budget))

    @cute.jit
    def __call__(self, q, keys, scores, pos, budget: Int32, stream: cuda.CUstream):
        ctas = min(256, cute.ceil_div(keys.shape[0], SCORE_WARPS))
        bound = self.work.bind((ctas, 1, 1))
        self.kernel.set_name_prefix(self.get_name())
        self.kernel(q, keys, scores, pos, budget, bound).launch(
            **self.launch_config(bound), stream=stream
        )


@jit_cache
def compile_scores(op: ScoreGroups):
    capacity = cute.sym_int()
    return compile_tvm_ffi(
        op,
        make_fake_compact_tensor(BFloat16, (INDEX_HEADS, INDEX_DIM), assumed_align=2),
        make_fake_compact_tensor(BFloat16, (capacity, INDEX_DIM), assumed_align=2),
        make_fake_compact_tensor(Float32, (capacity,), assumed_align=4),
        make_fake_compact_tensor(Int32, (1,), assumed_align=4),
        Int32(1),
    )


class AttnFront:
    """Per-decoder scratch for projections and selected groups, reusable across indexed layers."""

    def __init__(self, config, *, max_len: int, device="cuda", checked: bool = False):
        if (
            config.num_q_heads,
            config.num_kv_heads,
            config.head_dim,
            config.index_heads,
            config.index_head_dim,
            config.index_group,
            config.rotary_dim,
        ) != (HEADS, KV_HEADS, DIM, INDEX_HEADS, INDEX_DIM, GROUP, 64):
            raise ValueError(
                "AttnFront requires Qwen4's 16/2x256 main and 4/1x128 index heads, "
                "groups of 4, rotary width 64"
            )
        import_module(".geometry", __package__).check_capacity(max_len, GROUP)
        if config.index_budget % GROUP or not 0 < config.index_budget <= 2048:
            raise ValueError("index_budget must be a positive multiple of 4 and at most 2048")
        self.budget = config.index_budget // GROUP
        # Host-only setup of sibling launches is not part of this module's device compile key.
        self.gemv = import_module(".head_kernel", __package__).RowGemv(
            config.hidden_size, device=device, checked=checked
        )
        self.select = import_module(".select_kernel", __package__).GroupSelector(
            self.budget, max_len=max_len, device=device, checked=checked
        )
        self.append = AppendHeads.get_or_build(config.rms_eps, checked=checked)
        self.score = ScoreGroups.get_or_build(checked=checked)
        self.rows = tuple(torch.empty(n, device=device, dtype=torch.bfloat16) for n in PROJ_WIDTHS)
        self.index_q = torch.empty((INDEX_HEADS, INDEX_DIM), device=device, dtype=torch.bfloat16)
        self.scores = torch.empty(max_len // GROUP, device=device, dtype=torch.float32)
        self.inv_freq = import_module(".ref", __package__).inverse_frequencies(
            config.rope_theta, config.rotary_dim, self.scores.device
        )

    def kernels(self) -> list[tuple]:
        return [
            *self.gemv.kernels(),
            (compile_append, self.append),
            (compile_scores, self.score),
            *self.select.kernels(),
        ]

    def __call__(self, w, x, k_cache, v_cache, index_k, index_groups, pos, q, gate, groups):
        for matrix, out in zip((w.q, w.k, w.v, w.index_qk), self.rows):
            self.gemv(matrix, x, out)
        compile_append(self.append)(
            *self.rows,
            w.q_norm,
            w.k_norm,
            w.index_q_norm,
            w.index_k_norm,
            k_cache,
            v_cache,
            index_k,
            index_groups,
            q,
            gate,
            self.index_q,
            self.inv_freq,
            pos,
        )
        compile_scores(self.score)(self.index_q, index_groups, self.scores, pos, self.budget)
        self.select(self.scores, pos, groups)
