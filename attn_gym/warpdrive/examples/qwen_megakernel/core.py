"""One persistent launch per Qwen3-0.6B layer, then the tied LM head.

The host assigns each CTA a dependency-ordered list of (opcode, layer, tile, split)
rows. Warp 8 streams the row's weights or KV blocks into the same TMA ring while
warps 0–7 poll for activations, consume stages, and publish the row's results.
"""

import math
from dataclasses import dataclass

import cutlass
from cuda.bindings import driver as cuda
from cutlass import BFloat16, Float32, Int32, Int64, cute
from cutlass._mlir.dialects import llvm
from cutlass.cute.nvgpu import cpasync

from attn_gym.warpdrive import (
    Consumer,
    Local,
    NamedBarrier,
    Producer,
    Ring,
    SmemPlan,
    StageView,
    StaticPersistent,
    Tma,
    Warps,
    WarpSpecialized,
    WorkCursor,
    WorkMap,
    WorkStream,
    role,
)
from attn_gym.warpdrive.cache import compile_tvm_ffi, get_compile_target, jit_cache, make_fake_compact_tensor
from attn_gym.warpdrive.primitives.tma_tiles import tma_partition_tiles

from .attention import attention, combine_attention, publish_empty_partial, split_blocks
from .ref import QwenConfig
from .tagged import advance_epoch, fetch, publish
from .tiles import (
    BLOCK,
    COMPUTE_THREADS,
    COMPUTE_WARPS,
    HEAD_DIM,
    LOG2E,
    ROWS,
    ROWS_PER_WARP,
    STAGE_BYTES,
    TILE_K,
    bf16_round,
    gemv_tile,
    group_sum,
    load_tiles,
    load_vec,
    store_vec,
)

QWEN3_0_6B = QwenConfig()
QKV, ATTN, OPROJ, GATEUP, DOWN, LMHEAD = range(6)
O_SPLITS, DOWN_SPLITS = 4, 4
SMEM_BYTES = 232448  # SM100's opt-in per-block limit; the runner queries its device


@dataclass(frozen=True)
class InstructionTable(WorkMap):
    words = 4  # op, layer, tile, split
    skips = True

    def count64(self, space):
        return Int64(space.shape[0])

    def decode(self, index, space, state):
        words = tuple(space[index, i] for i in range(self.words))
        return words[0] >= 0, words, state  # a negative op pads a short CTA list

    def get_key(self) -> str:
        return "qwen_instructions"


class ScratchLayout:
    """Distinct per-layer ranges of tagged int64 words; vector-poll starts are 128 B aligned."""

    def __init__(self, op):
        layers, h, g, s = op.layers, op.hidden, op.kv_heads, op.splits
        shapes = {
            "h_in": (layers + 1, h),  # last layer's output feeds the LM head
            "qkv": (layers, op.qkv_rows),
            "attn_o": (layers, g, s, op.per_row, HEAD_DIM),
            "attn_ml": (layers, g, op.per_row, s, 2),  # log2 maxima and denominator sums
            "o_part": (layers, O_SPLITS, h), "h_mid": (layers, h),
            "act": (layers, op.inter), "d_part": (layers, DOWN_SPLITS, h),
        }  # fmt: skip
        self.ranges = {}
        offset = 0
        for name, shape in shapes.items():
            n = math.prod(shape)
            self.ranges[name] = (offset, n)
            offset += (n + 15) // 16 * 16
        self.size = offset

    def views(self, scratch) -> dict:
        return {
            name: cute.make_tensor(scratch.iterator + offset, cute.make_layout((n,)))
            for name, (offset, n) in self.ranges.items()
        }


@dataclass(frozen=True)
class MegakernelParams:
    tma: tuple  # wqkv, wo, wgu, wd, embed (LM head), k cache, v cache
    gmem: tuple  # matching TMA partitions: (TMA, row tiles, column tiles)
    sW: StageView
    sKV: StageView
    xs: cute.Tensor  # two shared GEMV input vectors, alternating on input changes
    red: cute.Tensor  # one partial RMSNorm sum per warp
    att: cute.Tensor  # per-warp online-softmax states, plus the new token's
    qkvs: cute.Tensor  # the new token's two query heads, key and value
    h_in: cute.Tensor
    qkv: cute.Tensor
    attn_o: cute.Tensor
    attn_ml: cute.Tensor
    o_part: cute.Tensor
    h_mid: cute.Tensor
    act: cute.Tensor
    d_part: cute.Tensor
    logits: cute.Tensor
    state: cute.Tensor  # per launch: its epoch, then its completed-CTA counter
    step: cute.Tensor  # current token and position
    embed: cute.Tensor
    ln_in: cute.Tensor
    ln_post: cute.Tensor
    q_norm: cute.Tensor
    k_norm: cute.Tensor
    final_norm: cute.Tensor
    rope: cute.Tensor
    k_cache: cute.Tensor
    v_cache: cute.Tensor
    launch: Int32


class QwenDecodeMegakernel(WarpSpecialized):
    rows = ROWS
    splits = 16  # 128 attention items (8 KV heads) independent of the runtime context

    def __init__(self, *, model: QwenConfig = QWEN3_0_6B, smem_bytes: int = SMEM_BYTES):
        """The dense 0.6B layer geometry; small tests may use fewer layers and vocabulary tiles."""
        if model.num_layers < 1 or model.vocab_size < ROWS or model.vocab_size % ROWS:
            raise ValueError(f"need at least one layer and a vocabulary of whole {ROWS}-row tiles")
        self.layers, self.hidden, self.inter = model.num_layers, model.hidden_size, model.intermediate_size
        self.vocab, self.rms_eps = model.vocab_size, model.rms_eps
        self.q_heads, self.kv_heads = model.num_q_heads, model.num_kv_heads
        self.per_row = self.q_heads // self.kv_heads
        self.qkv_rows = (self.q_heads + 2 * self.kv_heads) * HEAD_DIM
        self.heads_per_split = self.q_heads // O_SPLITS
        self.hidden_k_tiles = self.hidden // TILE_K
        self.oproj_k_tiles = self.heads_per_split * HEAD_DIM // TILE_K
        self.down_k_tiles = self.inter // DOWN_SPLITS // TILE_K
        self.att_stride = self.per_row * (HEAD_DIM + 2)  # numerators, maxima, denominators
        self.scratch_layout = ScratchLayout(self)

        floats = COMPUTE_WARPS + (COMPUTE_WARPS + 1) * self.att_stride + (self.per_row + 2) * HEAD_DIM
        fixed = 2 * self.hidden * 2 + floats * 4  # two bf16 GEMV inputs and the fp32 scratch
        fit = (smem_bytes - fixed - 1024) // STAGE_BYTES  # leave room for barriers and alignment
        self.stages = min(9, fit)
        if self.stages < 2:
            raise ValueError(f"need at least two ring stages, but only {fit} fit in {smem_bytes} bytes")
        self.smem_plan = SmemPlan()
        w = self.smem_plan.buffer("W", BFloat16, align=1024)
        kv = self.smem_plan.buffer("KV", BFloat16, align=1024, overlaps=w)
        self.smem_plan.buffer("X", BFloat16, align=16)
        self.smem_plan.buffer("RED", Float32, align=16)
        self.smem_plan.buffer("ATT", Float32, align=16)
        self.smem_plan.buffer("QKVS", Float32, align=16)
        # Both views describe the same stage: TMA fills it, then every compute warp
        # finishes its generic loads before the ring's release permits a refill.
        self.w = Ring(self.stages, Tma(STAGE_BYTES), Warps, buffer={"W": w, "KV": kv})
        self.csync = NamedBarrier(threads=COMPUTE_THREADS)
        self.work = WorkStream(mapping=InstructionTable(), schedule=StaticPersistent())

    @property
    def launches(self) -> int:
        return self.layers + 1

    @property
    def state_words(self) -> int:
        return 2 * self.launches

    def get_name(self) -> str:
        return f"warpdrive_qwen_decode_s{self.stages}_kv{self.splits}"

    # Give the register-heavy reductions two warpgroups at 232 regs/thread. Warp 8
    # uses only 40; setmaxnreg operates on whole warpgroups, so warps 9–11 are idle.
    # The resulting 12-warp CTA fits one per SM, as the cross-CTA polls require (assumption
    # E1, docs/warpdrive/guarantees.md#assumptions).
    @role(warps=COMPUTE_WARPS, regs=40)
    @cute.jit
    def load(self, p: MegakernelParams, *, w: Producer, work: WorkCursor):
        w = w.views(W=p.sW, KV=p.sKV)
        tma_qkv, tma_o, tma_gu, tma_d, tma_lm, tma_k, tma_v = p.tma
        g_qkv, g_o, g_gu, g_d, g_lm, g_k, g_v = p.gmem
        max_len = p.k_cache.shape[0] // (self.layers * self.kv_heads)
        # The previous step stored K/V rows with generic stores. PTX asks for fence.proxy.async
        # between generic and async-proxy accesses to one location and lets only CUDA API
        # synchronization (stream order), not griddepcontrol, carry proxy ordering: fence after
        # the launch chain (see kernel), before this warp's first TMA read.
        cute.arch.fence_proxy("async.global")
        while work.valid:
            op, layer, a, b = work.item
            if op == ATTN:
                blk0, blk1, _ = split_blocks(p.step[1], b, self.splits)
                row0 = (layer * self.kv_heads + a) * (max_len // BLOCK)
                for blk in cutlass.range(blk0, blk1, unroll=1):
                    w = load_tiles(w, tma_k, g_k, row0 + blk, 0, 1, "KV")
                    w = load_tiles(w, tma_v, g_v, row0 + blk, 0, 1, "KV")
            elif op == QKV:
                tile = layer * (self.qkv_rows // ROWS) + a
                w = load_tiles(w, tma_qkv, g_qkv, tile, 0, self.hidden_k_tiles, "W")
            elif op == OPROJ:
                tile = layer * (self.hidden // ROWS) + a
                w = load_tiles(w, tma_o, g_o, tile, b * self.oproj_k_tiles, self.oproj_k_tiles, "W")
            elif op == GATEUP:
                tile = layer * (2 * self.inter // ROWS) + a
                w = load_tiles(w, tma_gu, g_gu, tile, 0, self.hidden_k_tiles, "W")
            elif op == DOWN:
                tile = layer * (self.hidden // ROWS) + a
                w = load_tiles(w, tma_d, g_d, tile, b * self.down_k_tiles, self.down_k_tiles, "W")
            else:
                w = load_tiles(w, tma_lm, g_lm, a, 0, self.hidden_k_tiles, "W")
            work.advance()
        return w, work

    @role(warps=range(COMPUTE_WARPS), regs=232)
    @cute.jit
    def compute(self, p: MegakernelParams, *, w: Consumer, work: WorkCursor, me: Local):
        tid, warp, lane = me.tid, me.warp, me.lane
        epoch = p.state[2 * p.launch] + 1
        xkey, xbuf = Int32(-1), Int32(0)
        while work.valid:
            op, layer, a, b = work.item
            if op == ATTN:
                pos = p.step[1]
                blk0, blk1, _ = split_blocks(pos, b, self.splits)
                if blk0 == blk1:
                    publish_empty_partial(self, p, layer, a, b, epoch, tid)
                else:
                    w = attention(self, p, w, layer, a, b, pos, epoch, tid, warp, lane)
            else:
                ks = cutlass.select_((op == OPROJ) | (op == DOWN), b, 0)
                key = (op * (self.layers + 1) + layer) * 8 + ks
                # A row may reuse its CTA's last input, except when it must also publish
                # the embedding (first QKV tile) or the residual (first gate/up tile).
                publishes = (a == 0) & (((op == QKV) & (layer == 0)) | (op == GATEUP))
                if (key != xkey) | publishes:
                    xkey, xbuf = key, 1 - xbuf
                    self.prologue(p, op, layer, a, ks, epoch, p.xs[xbuf, None], tid, warp, lane)
                    self.csync.sync()
                k_tiles = self.hidden_k_tiles
                if op == OPROJ:
                    k_tiles = self.oproj_k_tiles
                if op == DOWN:
                    k_tiles = self.down_k_tiles
                v, row, w = gemv_tile(w, p.xs[xbuf, None], k_tiles, warp, lane)
                self.epilogue(p, op, layer, a, b, v, row, epoch, lane)
                if (op == DOWN) & (b == DOWN_SPLITS - 1) & (tid < ROWS):
                    self.reduce_down(p, layer, a * ROWS + tid, epoch)
            work.advance()
        # Order every compute warp's read of the epoch (above, even in a CTA with no work)
        # before thread 0 counts the CTA as finished; see advance_epoch.
        self.csync.sync()
        advance_epoch(p.state, epoch, tid, p.launch)
        return w, work

    @cute.jit
    def prologue(self, p, op, layer, a, ks, epoch, xs, tid, warp, lane):
        """Build the GEMV input from tagged partials (OPROJ, DOWN) or a residual RMSNorm."""
        if op == OPROJ:
            combine_attention(self, p, layer, ks, epoch, xs, warp, lane)
        elif op == DOWN:
            span = self.inter // DOWN_SPLITS  # 768 activation columns, three per thread
            base = layer * self.inter + ks * span + tid
            rounds = span // COMPUTE_THREADS
            vals = cute.make_rmem_tensor((rounds,), Float32)
            fetch([(p.act, base + r * COMPUTE_THREADS, 1) for r in range(rounds)], vals, epoch)
            for r in cutlass.range_constexpr(rounds):
                xs[r * COMPUTE_THREADS + tid] = BFloat16(vals[r])
        else:
            self.normalize(p, op, layer, a, xs, tid, warp, lane, epoch)

    @cute.jit
    def normalize(self, p, op, layer, tile, xs, tid, warp, lane, epoch):
        c = self.hidden // COMPUTE_THREADS  # four adjacent hidden columns per thread
        col = tid * c
        base = layer * self.hidden + col
        x = cute.make_rmem_tensor((c,), Float32)
        weight = p.final_norm
        if op == QKV:
            weight = p.ln_in[layer, None]
        elif op == GATEUP:
            weight = p.ln_post[layer, None]
        if (op == QKV) & (layer == 0):
            for e in cutlass.range_constexpr(c):
                x[e] = Float32(p.embed[p.step[0], col + e])
                if tile == 0:
                    publish(p.h_in, col + e, x[e], epoch)
        elif op == GATEUP:
            # Add o_proj's split-K partials in split order. The first gate/up tile
            # also publishes this residual for the down projection's final addition.
            parts = [(p.o_part, (layer * O_SPLITS + k) * self.hidden + col, c) for k in range(O_SPLITS)]
            vals = cute.make_rmem_tensor(((O_SPLITS + 1) * c,), Float32)
            fetch([(p.h_in, base, c)] + parts, vals, epoch)
            for e in cutlass.range_constexpr(c):
                total = vals[c + e]
                for k in cutlass.range_constexpr(1, O_SPLITS):
                    total = total + vals[(k + 1) * c + e]
                x[e] = bf16_round(vals[e] + bf16_round(total))
                if tile == 0:
                    publish(p.h_mid, base + e, x[e], epoch)
        else:
            fetch([(p.h_in, base, c)], x, epoch)
        ss = Float32(0.0)
        for e in cutlass.range_constexpr(c):
            ss = ss + x[e] * x[e]
        ss = group_sum(ss, 32)
        if lane == 0:
            p.red[warp] = ss
        self.csync.sync()
        ss = Float32(0.0)
        for wi in cutlass.range_constexpr(COMPUTE_WARPS):
            ss = ss + p.red[wi]
        rinv = cute.math.rsqrt(ss / self.hidden + self.rms_eps)
        weights = load_vec(weight, col, c)
        for e in cutlass.range_constexpr(c):
            x[e] = bf16_round(weights[e] * bf16_round(x[e] * rinv))
        store_vec(xs, col, x, c)

    @cute.jit
    def epilogue(self, p, op, layer, a, b, v, row, epoch, lane):
        lanes_per_row = 32 // ROWS_PER_WARP
        col = a * ROWS + row
        if op == GATEUP:
            # Weight rows alternate gate and up. Send each up result to its gate's lane.
            up = cute.arch.shuffle_sync_down(v, offset=lanes_per_row)
            if lane % (2 * lanes_per_row) == 0:
                g = bf16_round(v)
                silu = bf16_round(g / (1.0 + cute.math.exp2(-g * LOG2E)))
                out = bf16_round(silu * bf16_round(up))
                publish(p.act, layer * self.inter + col // 2, out, epoch)
        elif lane % lanes_per_row == 0:
            if op == QKV:
                publish(p.qkv, layer * self.qkv_rows + col, bf16_round(v), epoch)
            elif op == OPROJ:
                publish(p.o_part, (layer * O_SPLITS + b) * self.hidden + col, v, epoch)
            elif op == DOWN:
                publish(p.d_part, (layer * DOWN_SPLITS + b) * self.hidden + col, v, epoch)
            else:
                p.logits[col] = bf16_round(v)

    @cute.jit
    def reduce_down(self, p, layer, col, epoch):
        """The last down split publishes the next residual, so each QKV/LM-head
        consumer needs to poll only one word per element."""
        vals = cute.make_rmem_tensor((DOWN_SPLITS + 1,), Float32)
        parts = [(p.d_part, (layer * DOWN_SPLITS + k) * self.hidden + col, 1) for k in range(DOWN_SPLITS)]
        fetch([(p.h_mid, layer * self.hidden + col, 1)] + parts, vals, epoch)
        total = vals[1]
        for k in cutlass.range_constexpr(2, DOWN_SPLITS + 1):
            total = total + vals[k]
        publish(p.h_in, (layer + 1) * self.hidden + col, bf16_round(vals[0] + bf16_round(total)), epoch)

    @cute.kernel
    def kernel(self, tma, gtiles, scratch, tensors, bound, launch):
        # Launches of one step exchange data only through tagged words (tag and value in one
        # word, read with relaxed gpu loads). Every other input is written before the step and
        # stays stable while read: a launch's epoch word changes only after its last reader
        # (advance_epoch), and the last KV block's TMA also loads rows at and past pos,
        # which attention masks and stores (row pos) only after that load. Launch 0 waits at
        # entry, and a release fence before CTA 0's trigger carries the inputs to each next
        # launch. That fence runs in one lane of one CTA instead of every thread; the other
        # CTAs trigger unfenced (assumption E2, docs/warpdrive/guarantees.md#assumptions).
        if launch == 0:
            cute.arch.griddepcontrol_wait()
        if cute.arch.block_idx()[0] != 0:
            cute.arch.griddepcontrol_launch_dependents()
        elif cute.arch.thread_idx()[0] == self.num_threads - 32:
            llvm.fence(llvm.AtomicOrdering.release, syncscope="device")  # fence.release.gpu
            cute.arch.griddepcontrol_launch_dependents()
        layouts = {
            "W": cute.make_ordered_layout((ROWS, TILE_K, self.stages), order=(1, 0, 2)),
            "KV": cute.make_ordered_layout((BLOCK, HEAD_DIM, self.stages), order=(1, 0, 2)),
            "X": cute.make_layout((2, self.hidden), stride=(self.hidden, 1)),
            "RED": cute.make_layout((COMPUTE_WARPS,)),
            "ATT": cute.make_layout((COMPUTE_WARPS + 1, self.att_stride), stride=(self.att_stride, 1)),
            "QKVS": cute.make_layout(((self.per_row + 2) * HEAD_DIM,)),
        }
        self.begin_roles(work=bound, layouts=layouts)
        sW, sKV = self.buffer("W"), self.buffer("KV")
        parts = [tma_partition_tiles(a, sW if i < 5 else sKV, g, 2) for i, (a, g) in enumerate(zip(tma, gtiles))]
        # CuTe materializes tensor iterators/layouts lazily. Force them in converged
        # code so a first use in one role dominates their uses in both roles.
        names = (
            "logits",
            "state",
            "step",
            "embed",
            "ln_in",
            "ln_post",
            "q_norm",
            "k_norm",
            "final_norm",
            "rope",
            "k_cache",
            "v_cache",
        )
        params = MegakernelParams(
            tma=tuple(tma),
            gmem=tuple(part[1] for part in parts),
            sW=StageView(parts[0][0], axis=1),
            sKV=StageView(parts[5][0], axis=1),
            xs=self.buffer("X"),
            red=self.buffer("RED"),
            att=self.buffer("ATT"),
            qkvs=self.buffer("QKVS"),
            **self.scratch_layout.views(scratch),
            **dict(zip(names, (cute.make_tensor(t.iterator, t.layout) for t in tensors))),
            launch=launch,
        )
        self.run_roles(params)
        # PTX requires every dependent grid to run griddepcontrol.wait. Later launches run it
        # before exit in one idle lane per CTA, which reaches it right after dispatch, so no
        # role waits. Each launch then completes only after its predecessor, so the next step's
        # launch 0 waits for the whole step (E2).
        if (launch != 0) & (cute.arch.thread_idx()[0] == self.num_threads - 32):
            cute.arch.griddepcontrol_wait()

    @cute.jit
    def __call__(
        self,
        wqkv: cute.Tensor,
        wo: cute.Tensor,
        wgu: cute.Tensor,
        wd: cute.Tensor,
        embed: cute.Tensor,
        k_cache: cute.Tensor,
        v_cache: cute.Tensor,
        scratch: cute.Tensor,
        logits: cute.Tensor,
        state: cute.Tensor,
        step: cute.Tensor,
        ln_in: cute.Tensor,
        ln_post: cute.Tensor,
        q_norm: cute.Tensor,
        k_norm: cute.Tensor,
        final_norm: cute.Tensor,
        rope: cute.Tensor,
        table: cute.Tensor,
        workspace: cute.Tensor,
        max_ctas: Int32,
        launch: Int32,
        stream: cuda.CUstream,
    ):
        tma, gtiles = make_tma_tiles((wqkv, wo, wgu, wd, embed), (k_cache, v_cache))
        bound = self.work.bind(table, workspace, max_ctas)
        tensors = (logits, state, step, embed, ln_in, ln_post, q_norm, k_norm, final_norm, rope, k_cache, v_cache)
        self.kernel.set_name_prefix(self.get_name())
        self.kernel(tma, gtiles, scratch, tensors, bound, launch).launch(
            **self.launch_config(bound), stream=stream, use_pdl=True
        )


def make_tma_tiles(weights, caches):
    """The five weight descriptors and two KV descriptors with their row/column tile views."""
    op = cpasync.CopyBulkTensorTileG2SOp()
    atoms, tiles = [], []
    for tensors, box in ((weights, (ROWS, TILE_K)), (caches, (BLOCK, HEAD_DIM))):
        layout = cute.make_ordered_layout(box, order=(1, 0))
        for src in tensors:
            atom, g = cpasync.make_tiled_tma_atom(op, src, layout, box)
            atoms.append(atom)
            tiles.append(cute.local_tile(g, box, (None, None)))
    return tuple(atoms), tuple(tiles)


@jit_cache
def compile_megakernel(op: QwenDecodeMegakernel):
    """One compile serves every context length and cache capacity."""
    bf16 = BFloat16
    cache_rows = cute.sym_int(divisibility=BLOCK)
    layers, hidden, vocab = op.layers, op.hidden, op.vocab
    return compile_tvm_ffi(
        op,
        make_fake_compact_tensor(bf16, (layers * op.qkv_rows, hidden)),
        make_fake_compact_tensor(bf16, (layers * hidden, op.q_heads * HEAD_DIM)),
        make_fake_compact_tensor(bf16, (layers * 2 * op.inter, hidden)),
        make_fake_compact_tensor(bf16, (layers * hidden, op.inter)),
        make_fake_compact_tensor(bf16, (vocab, hidden)),  # tied embedding and LM head
        make_fake_compact_tensor(bf16, (cache_rows, HEAD_DIM)),
        make_fake_compact_tensor(bf16, (cache_rows, HEAD_DIM)),
        make_fake_compact_tensor(Int64, (op.scratch_layout.size,), assumed_align=32),  # four tagged words per poll
        make_fake_compact_tensor(Float32, (vocab,)),
        make_fake_compact_tensor(Int32, (op.state_words,), assumed_align=4),
        make_fake_compact_tensor(Int32, (2,), assumed_align=4),
        make_fake_compact_tensor(bf16, (layers, hidden)),
        make_fake_compact_tensor(bf16, (layers, hidden)),
        make_fake_compact_tensor(bf16, (layers, HEAD_DIM)),
        make_fake_compact_tensor(bf16, (layers, HEAD_DIM)),
        make_fake_compact_tensor(bf16, (hidden,)),
        make_fake_compact_tensor(bf16, (cute.sym_int(), 2, HEAD_DIM)),
        make_fake_compact_tensor(Int32, (cute.sym_int(), InstructionTable.words)),
        make_fake_compact_tensor(Int32, (cute.sym_int(),)),
        Int32(1),
        Int32(0),
        name=op.get_name(),
        gpu_arch=get_compile_target().gpu_arch,
    )
