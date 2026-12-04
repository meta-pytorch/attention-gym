"""One-token Qwen4 attention over the indexer's selected four-token groups and unfinished tail.

Four stream-ordered launches keep HF eager's bf16 rounding boundaries without reading masked
K/V (including the newest group when it closes but is not selected):

* Score: a warp gathers a four-row K group, scoring its KV head's eight queries in fp32.
* Softmax: a warp normalizes one head over the entire selected list, not within each split.
* PV: a warp gathers up to 32 V rows and multiplies all eight heads' **bf16** probabilities.
* Gate: sum each output column's fp32 partials in split order, round to bf16, and multiply
  by the bf16 sigmoid. The shared row GEMV consumes the resulting 4096-vector.

A complete QK dot is rounded to bf16 before scaling. PV partials stay fp32 until the
final sum. The reduction trees can round differently from cuBLAS/PyTorch. Only the front
writes K/V, in a previous launch. These phases need no cross-CTA synchronization.
"""

from dataclasses import dataclass
from importlib import import_module

import cutlass
import torch
from cuda.bindings import driver as cuda
from cutlass import BFloat16, Float32, Int32, cute

from attn_gym.warpdrive import Local, OneShot, WarpSpecialized, WorkCursor, WorkStream, role
from attn_gym.warpdrive.cache import compile_tvm_ffi, jit_cache, make_fake_compact_tensor
from attn_gym.warpdrive.examples.megakernel.regmath import group_reduce, group_sum, load_vec

DIM, HEADS, KV_HEADS = 256, 16, 2
GQA = HEADS // KV_HEADS
GROUP, BUDGET = 4, 512  # tokens per group, selected complete groups
SLOTS = (BUDGET + 1) * GROUP  # the final four slots can hold the implicit tail
SPLIT = 32  # selected-list rows per PV partial
SPLITS = (SLOTS + SPLIT - 1) // SPLIT


@cute.jit
def selected_rows(length):
    return cutlass.min(length // GROUP, Int32(BUDGET)) * GROUP + length % GROUP


@cute.jit
def physical_group(groups, slot, length):
    """A logical slot's physical group (-1 for padding); called only within the active span."""
    complete = length // GROUP
    gid = complete  # implicit tail
    if slot < cutlass.min(complete, Int32(BUDGET)):
        gid = groups[slot]
        gid = cutlass.select_(gid < complete, gid, Int32(-1))
    return gid


@dataclass(frozen=True)
class PhaseParams:
    tensors: tuple


class AttentionRows(WarpSpecialized):
    """One warp per independent tile. All communication between phases is by stream order."""

    def __init__(self):
        self.work = WorkStream(schedule=OneShot(grid="3d"))

    def get_name(self):
        return f"warpdrive_qwen4_attn_{type(self).__name__.lower()}{self.trace_key()}"

    @role(warps=0)
    @cute.jit
    def compute(self, p: PhaseParams, *, work: WorkCursor, me: Local):
        while work.valid:
            x, y, _ = work.item
            self.tile(p.tensors, x, y, me.lane)
            work.advance()
        return work

    @cute.kernel
    def kernel(self, args, bound):
        self.begin_roles(work=bound)
        self.run_roles(PhaseParams(args))

    @cute.jit
    def launch(self, args, grid, stream):
        bound = self.work.bind(grid)
        self.kernel.set_name_prefix(self.get_name())
        self.kernel(args, bound).launch(**self.launch_config(bound), stream=stream)


class Score(AttentionRows):
    @cute.jit
    def __call__(self, q, cache, groups, pos, scores, stream: cuda.CUstream):
        capacity = cutlass.min(cache.shape[1], Int32(SLOTS))
        self.launch(
            (q, cache, groups, pos, scores), (cute.ceil_div(capacity, GROUP), KV_HEADS, 1), stream
        )

    @cute.jit
    def tile(self, args, slot, kvh, lane):
        q, cache, groups, pos, scores = args
        length = pos[0] + 1
        n = selected_rows(length)
        logical = slot * GROUP
        if logical < n:
            gid = physical_group(groups, slot, length)
            queries = cute.make_rmem_tensor((GQA, 8), Float32)
            for h in cutlass.range_constexpr(GQA):
                v = load_vec(q[kvh * GQA + h, None], lane * 8, 8)
                for e in cutlass.range_constexpr(8):
                    queries[h, e] = v[e]
            for j in cutlass.range_constexpr(GROUP):
                if (gid >= 0) & (logical + j < n):
                    key = load_vec(cache[kvh, gid * GROUP + j, None], lane * 8, 8)
                    for h in cutlass.range_constexpr(GQA):
                        dot = Float32(0.0)
                        for e in cutlass.range_constexpr(8):
                            dot += queries[h, e] * key[e]
                        rounded = BFloat16(group_sum(dot, 32))
                        if lane == 0:
                            scores[kvh * GQA + h, logical + j] = BFloat16(Float32(rounded) / 16.0)
                else:
                    if lane < GQA:
                        scores[kvh * GQA + lane, logical + j] = BFloat16(-Float32.inf)


class Softmax(AttentionRows):
    @cute.jit
    def __call__(self, scores, pos, stream: cuda.CUstream):
        self.launch((scores, pos), (HEADS, 1, 1), stream)

    @cute.jit
    def tile(self, args, head, unused, lane):
        scores, pos = args
        n = selected_rows(pos[0] + 1)
        maximum = Float32(-Float32.inf)
        for i in cutlass.range(lane, n, 32, unroll=1):
            maximum = cutlass.max(maximum, Float32(scores[head, i]))
        maximum = group_reduce(cutlass.max, maximum, 32)
        # The selector always supplies a visible token. An entirely padded list has zero PV.
        if maximum != -Float32.inf:
            denom = Float32(0.0)
            for i in cutlass.range(lane, n, 32, unroll=1):
                denom += cute.math.exp(Float32(scores[head, i]) - maximum)
            denom = group_sum(denom, 32)
            for i in cutlass.range(lane, n, 32, unroll=1):
                prob = cute.math.exp(Float32(scores[head, i]) - maximum) / denom
                scores[head, i] = BFloat16(prob)


class Values(AttentionRows):
    @cute.jit
    def __call__(self, cache, groups, pos, probs, partial, stream: cuda.CUstream):
        capacity = cutlass.min(cache.shape[1], Int32(SLOTS))
        self.launch(
            (cache, groups, pos, probs, partial),
            (cute.ceil_div(capacity, SPLIT), KV_HEADS, 1),
            stream,
        )

    @cute.jit
    def tile(self, args, split, kvh, lane):
        cache, groups, pos, probs, partial = args
        length = pos[0] + 1
        n = selected_rows(length)
        if split * SPLIT < n:
            acc = cute.make_rmem_tensor((GQA, 8), Float32)
            acc.fill(0.0)
            end = cute.ceil_div(cutlass.min(n, (split + 1) * SPLIT), GROUP)
            for slot in cutlass.range(split * (SPLIT // GROUP), end, unroll=1):
                gid = physical_group(groups, slot, length)
                if gid >= 0:
                    for j in cutlass.range_constexpr(GROUP):
                        row = slot * GROUP + j
                        if row < n:
                            v = load_vec(cache[kvh, gid * GROUP + j, None], lane * 8, 8)
                            for h in cutlass.range_constexpr(GQA):
                                prob = Float32(probs[kvh * GQA + h, row])
                                for e in cutlass.range_constexpr(8):
                                    acc[h, e] += prob * v[e]
            for h in cutlass.range_constexpr(GQA):
                for e in cutlass.range_constexpr(8):
                    partial[kvh * GQA + h, split, lane * 8 + e] = acc[h, e]


class Gate(AttentionRows):
    @cute.jit
    def __call__(self, partial, pos, gate, gated, stream: cuda.CUstream):
        self.launch((partial, pos, gate, gated), (DIM // 32, HEADS, 1), stream)

    @cute.jit
    def tile(self, args, stripe, head, lane):
        partial, pos, gate, gated = args
        d = stripe * 32 + lane
        v = Float32(0.0)
        for s in cutlass.range(cute.ceil_div(selected_rows(pos[0] + 1), SPLIT), unroll=1):
            v += partial[head, s, d]
        i = head * DIM + d
        sig = BFloat16(1.0 / (1.0 + cute.math.exp(-Float32(gate[i]))))
        gated[i] = BFloat16(Float32(BFloat16(v)) * Float32(sig))


@jit_cache
def compile_attention(op: AttentionRows):
    """max_len is runtime, compact, divisible by four; all device positions share this build."""
    pos = make_fake_compact_tensor(Int32, (1,), assumed_align=4)
    groups = make_fake_compact_tensor(Int32, (BUDGET,), assumed_align=4)
    scores = make_fake_compact_tensor(BFloat16, (HEADS, SLOTS))
    cache = make_fake_compact_tensor(BFloat16, (KV_HEADS, cute.sym_int(divisibility=GROUP), DIM))
    partial = make_fake_compact_tensor(Float32, (HEADS, SPLITS, DIM))
    if isinstance(op, Score):
        args = (make_fake_compact_tensor(BFloat16, (HEADS, DIM)), cache, groups, pos, scores)
    elif isinstance(op, Softmax):
        args = (scores, pos)
    elif isinstance(op, Values):
        args = (cache, groups, pos, scores, partial)
    elif isinstance(op, Gate):
        vector = make_fake_compact_tensor(BFloat16, (HEADS * DIM,), assumed_align=2)
        args = (partial, pos, vector, vector)
    else:
        raise TypeError(f"unknown attention phase: {type(op).__name__}")
    return compile_tvm_ffi(op, *args)


class AttnBack:
    """Device-only selected attention and O projection. One private workspace per decoder.

    Accepts compact bf16 Q[16,256], gate[4096], K/V[2,max_len,256], O[2048,4096], and
    scratch/output on the same device. The front supplies the 512 distinct group IDs (padded
    with -1), and 0 <= pos < max_len <= 1048576. The unfinished group is always implicit.
    """

    def __init__(self, config, *, device="cuda", checked: bool = False):
        if (config.num_q_heads, config.num_kv_heads, config.head_dim) != (HEADS, KV_HEADS, DIM):
            raise ValueError("indexed attention needs 16 query and 2 KV heads of dimension 256")
        if (config.index_budget, config.index_group, config.hidden_size) != (
            BUDGET * GROUP,
            GROUP,
            2048,
        ):
            raise ValueError(
                "indexed attention needs 512 four-token groups and a 2048-wide output"
            )
        self.score, self.softmax, self.values, self.gate = (
            phase.get_or_build(checked=checked, alias_check="strict")
            for phase in (Score, Softmax, Values, Gate)
        )
        self.prob = torch.empty((HEADS, SLOTS), device=device, dtype=torch.bfloat16)
        self.partial = torch.empty((HEADS, SPLITS, DIM), device=device, dtype=torch.float32)
        self.gated = torch.empty(HEADS * DIM, device=device, dtype=torch.bfloat16)
        self.project = import_module(".head_kernel", __package__).RowGemv(
            HEADS * DIM, device=device, checked=checked
        )

    def kernels(self) -> list[tuple]:
        return [
            (compile_attention, op) for op in (self.score, self.softmax, self.values, self.gate)
        ] + self.project.kernels()

    def __call__(self, w, q, gate, k_cache, v_cache, groups, pos, out) -> None:
        compile_attention(self.score)(q, k_cache, groups, pos, self.prob)
        compile_attention(self.softmax)(self.prob, pos)
        compile_attention(self.values)(v_cache, groups, pos, self.prob, self.partial)
        compile_attention(self.gate)(self.partial, pos, gate, self.gated)
        self.project(w.o, self.gated, out)
