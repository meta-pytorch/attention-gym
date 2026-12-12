"""Device code shared by the Inkling 2 Mini megakernel launches (``visit_kernel`` with its
halves ``attn_half`` and ``mlp_half``, ``msg_kernel``, ``head_kernel``): sizes, tagged-word
polling, CTA reductions, TMA plumbing, the block-residual prologue and the message-gate work
items, and the launches whose items are row tiles of one matrix (``MatrixRowsKernel``).

Message gates (core passes after the first, ``ref.message_gate``) run inside the visit launch
as two kinds of work items before the rows of the half whose input they gate (gates 0-2: the
attention's q, k and v streams; gate 3, ``MLP_GATE``: the MLP's input)::

    MSGDOWN  6 per gate  32 rows of the gate's down projection x a third of the x half of its
                         input (bf16 rms(x), from the half's prologue) -> fp32 partials (tagged)
    GATEMIX  36 per gate 64 elements: h = bf16(partials + message half), then
                         (1 - tanh(F h)) x + tanh(G h) m            -> fp32 stream (tagged)

The message half of each down projection (its columns on bf16 rms(m)) and the messages ``m``
themselves depend only on the previous pass, so ``msg_kernel`` computes them once per pass for
every core layer. The CTAs then gather the gated streams and RMS-normalize them into the GEMV
inputs (``gather``) before their first own row of the half.

Sized so that a half's message items (126 in attention, 42 in the MLP) fit one per CTA:
every GATEMIX item then waits for the last MSGDOWN item, not for another GATEMIX item of its CTA.
In a globaltimer trace of a sliding attention launch with messages (GB300, Inkling 2 Mini's
shapes, context 1100; 2026-11-21) the gather ended ~6.5 us after the prologue (whole-K
MSGDOWN tiles and 32-row GATEMIX items, two on some CTAs: ~9 us).
"""

import math
from dataclasses import dataclass

import cutlass
from cutlass import BFloat16, Float32, Int32, Uint32, cute

from attn_gym.warpdrive import (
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
    WorkStream,
    role,
)
from attn_gym.warpdrive.cache import make_fake_compact_tensor
from attn_gym.warpdrive.examples.megakernel.constants import (
    BOX,
    COMPUTE_THREADS,
    COMPUTE_WARPS,
    DBUF_FLOATS,
    RED_VALUES,
    ROWS,
    ROWS_PER_WARP,
    STAGE_BYTES,
    TILE_K,
    X_PAD,
)
from attn_gym.warpdrive.examples.megakernel.gemv import gemv_tile, owns_row
from attn_gym.warpdrive.examples.megakernel.regmath import (
    as_float,
    bf16_round,
    cta_sum,
    fast_tanh,
    fp32,
    fp32_reciprocal,
    group_sum,
    rcp_approx,
    red_layout,
)
from attn_gym.warpdrive.examples.megakernel.ring import (
    box_layout,
    load_boxes,
    load_tiles,
    ring_stages,
    swizzled_atom,
    tma_atom,
    tma_partition,
    weight_stages,
)
from attn_gym.warpdrive.examples.megakernel.table import InstructionTable
from attn_gym.warpdrive.examples.megakernel.tagged import (
    fetch,
    publish,
)

WORDS = 4  # table words: op, a, b, table row
MAX_BLOCKS = 4  # completed blocks of a block residual; the partial block is the fifth state
STATES = MAX_BLOCKS + 1
RING = 16  # ref.CONV_RING: positions of the convolution input rings
# cta_sum slots: state norms, query dots, the inputs' norms. The prologue's reductions use
# distinct slots; a later reuse follows the prologue's closing barrier or another cta_sum.
REDUCTIONS = 3
MSGDOWN, GATEMIX = 6, 7  # message-gate ops, after the visit's own ops 0-5
GATES = 4  # message gates per core layer: query, key, value, MLP
MLP_GATE = 3
GATE_RANK = 64  # rows of a gate's down projection: 8 lanes x 8 values in GATEMIX
GATE_TILES = GATE_RANK // ROWS  # MSGDOWN row tiles per gate
GATE_SPLITS = 3  # MSGDOWN split-K: k tiles of the x half per item = hidden / 256 / GATE_SPLITS
MIX_STAGES = 2  # GATEMIX: 32-row stages of [F | G] per item
# MIX: the prologue's state scale factors (STATES), then each query's state weights (STATES).
MIX_FLOATS = STATES * 4


def state_probabilities(dots, num_blocks, scale) -> list[Float32]:
    """Softmax over the completed blocks and the (always present) partial state."""
    scores = [
        cutlass.select_(n < num_blocks, dots[n] * scale, -Float32.inf) for n in range(MAX_BLOCKS)
    ] + [dots[MAX_BLOCKS] * scale]
    top = scores[-1]
    for score in scores[:-1]:
        top = cutlass.max(top, score)
    exps = [cute.math.exp(score - top) for score in scores]
    inv_total = rcp_approx(sum(exps, Float32(0.0)))
    return [e * inv_total for e in exps]


@cute.jit
def conv_inputs(ring, taps, col, pos, kernel: cutlass.Constexpr):
    """Column ``col``'s inputs of a post-attention or post-MLP short convolution (``post_conv``):
    its fp32 ``(channel, kernel)`` taps and the ``kernel - 1`` ring rows before position
    ``pos``, oldest first (rows before position 0 are read but unused)."""
    weights = cute.make_rmem_tensor((kernel,), Float32)
    past = cute.make_rmem_tensor((kernel - 1,), BFloat16)
    for j in cutlass.range_constexpr(kernel):
        weights[j] = taps[col, j]
    for j in cutlass.range_constexpr(kernel - 1):
        past[j] = ring[(pos - (kernel - 1) + j + RING) % RING, col]
    return weights, past


@cute.jit
def post_conv(ring, weights, past, col, pos, y, kernel: cutlass.Constexpr):
    """``ref.short_conv`` of column ``col`` at position ``pos`` on the bf16 value ``y``, from
    ``conv_inputs``: writes ``y`` to the ring row of ``pos``, then returns the bf16
    ``(conv + y) / sqrt(kernel + 1)``, the last tap on ``y`` and positions before 0 zero."""
    ring[pos % RING, col] = BFloat16(y)
    conv = Float32(0.0)
    for j in cutlass.range_constexpr(kernel - 1):
        src = pos - (kernel - 1) + j  # >= -(kernel - 1): positions before 0 read zero
        conv = conv + weights[j] * cutlass.select_(src >= 0, Float32(past[j]), Float32(0.0))
    conv = conv + weights[kernel - 1] * y
    return bf16_round((conv + y) * fp32_reciprocal(math.sqrt(kernel + 1)))


def fake_gate_args(hidden: int, tokens: int = 1) -> tuple:
    """Fake compile arguments of a core layer's message gates (``gate_atoms``, ``GateParams``):
    the down projections ``(GATES * GATE_RANK, 2 * hidden)`` bf16, the bf16 ``(GATES * hidden,
    2 * GATE_RANK)`` ``[F | G]`` rows, the message halves ``(GATES * GATE_RANK,)`` (T=1;
    unused when ``tokens > 1``), the ``(GATES, hidden)`` fp32 messages (T=1) or message queries
    (``tokens > 1``), and the previous pass's ``(tokens * hidden,)`` bf16 block and partial
    states (read when ``tokens > 1``)."""
    mhalf_len = GATES * GATE_RANK if tokens == 1 else 1
    return (
        make_fake_compact_tensor(BFloat16, (GATES * GATE_RANK, 2 * hidden)),
        make_fake_compact_tensor(BFloat16, (GATES * hidden, 2 * GATE_RANK)),
        make_fake_compact_tensor(Float32, (mhalf_len,), assumed_align=4),
        make_fake_compact_tensor(Float32, (GATES, hidden), assumed_align=16),
        make_fake_compact_tensor(BFloat16, (tokens * hidden,), assumed_align=16),
        make_fake_compact_tensor(BFloat16, (tokens * hidden,), assumed_align=16),
    )


def gate_atoms(down, fg, hidden: int, x_atom, tokens: int) -> list:
    """TMA atoms of the down projections and the bf16 ``[F | G]`` rows. One-token launches
    load the down projections' x halves and pack two ``[F | G]`` rows per ``TILE_K`` row into
    ``(ROWS, TILE_K)`` bf16 tiles (one stage: 64 rows). Multi-token launches also run the m-half
    MSGDOWN, so they load the full ``2 * hidden`` columns, and load both operands as
    ``x_atom`` boxes."""
    if tokens > 1:
        return [x_atom(down), x_atom(fg)]
    down_src = cute.local_tile(down, (GATES * GATE_RANK, hidden), (0, 0))
    fg_packed = cute.make_tensor(
        fg.iterator, cute.make_layout((GATES * hidden // 2, TILE_K), stride=(TILE_K, 1))
    )
    return [x_atom(down_src), tma_atom(fg_packed, (ROWS, TILE_K))]


@dataclass(frozen=True)
class GateParams:
    """A launch's message-gate operands for one core layer (``InklingKernel.messages``)."""

    tma: tuple  # TMA atoms: the down projections (x half, or full 2*hidden), the [F | G] rows
    gmem: tuple  # their tile partitions: (TMA, row tiles, k tiles)
    h_part: cute.Tensor  # tagged int64 x-half (and, when tokens > 1, m-half) partial dots
    gated: cute.Tensor  # tagged int64 (GATES * hidden,) gated streams
    mhalf: cute.Tensor  # (GATES * GATE_RANK,) fp32 message-half dots (T=1: msg_kernel)
    messages: cute.Tensor  # (GATES, hidden) fp32 messages (T=1) or message queries (T>1)
    msg_block: cute.Tensor  # (tokens * hidden,) bf16 previous pass's in12 (T>1)
    msg_partial: cute.Tensor  # (tokens * hidden,) bf16 previous pass's out17 (T>1)


class InklingKernel(WarpSpecialized):
    """Device helpers of the Inkling launches. Subclasses call ``init_hidden``, set
    ``stages`` (``ring_stages``) and ``csync`` (the compute warps' barrier), and define
    ``scratch_shapes`` (tagged words by buffer, for ``examples.megakernel.launch.Launch``)
    when they publish any; launches with message gates call ``init_messages`` and implement
    ``stream_value``. Their params carry ``xs`` (GEMV inputs), ``red`` (``cta_sum``'s
    ``REDUCTIONS`` slots), ``mix`` (``(MIX_FLOATS,)`` fp32), ``blocks`` and ``gate``
    (``GateParams`` or None)."""

    messages = False
    tokens = 1  # consecutive tokens of one sequence per launch
    x_pad = 0  # bf16 elements after each row of X (multi-token launches skew rows' banks)

    def init_hidden(self, hidden: int, rms_eps: float):
        """The hidden size (whole compute-thread strides and GEMV k tiles) and RMSNorm eps."""
        if hidden % COMPUTE_THREADS or hidden % TILE_K:
            raise ValueError(f"hidden size must be a multiple of {COMPUTE_THREADS} and {TILE_K}")
        self.hidden, self.rms_eps = hidden, rms_eps
        self.hidden_k_tiles = hidden // TILE_K

    def init_messages(self, messages: bool, gate_query: tuple[int, ...]):
        """All GATES message gates when ``messages``; ``gate_query[s]`` is the prologue query
        whose block residual gate s's x is (the xs row and MIX weights its prologue wrote)."""
        if messages and (
            (self.hidden // TILE_K) % GATE_SPLITS or self.hidden % (ROWS * MIX_STAGES)
        ):
            raise ValueError(
                f"message gates need hidden / {TILE_K} divisible by {GATE_SPLITS} and hidden "
                f"divisible by {ROWS * MIX_STAGES}"
            )
        if len(gate_query) != GATES:
            raise ValueError(f"need a prologue query for each of the {GATES} gates")
        self.messages, self.gate_query = messages, gate_query

    def core_layouts(self, x_rows: int) -> dict:
        """SMEM layouts of the weight stages ``W``, the GEMV inputs ``X`` (``x_rows`` rows) and
        the reductions ``RED``."""
        return {
            "W": weight_stages(self.stages),
            "X": cute.make_layout((x_rows, self.hidden), stride=(self.hidden + self.x_pad, 1)),
            "RED": red_layout(REDUCTIONS),
        }

    @property
    def scratch_shapes(self) -> dict[str, int]:
        """Tagged int64 words of each per-launch intermediate."""
        return {}

    def gate_scratch_shapes(self) -> dict[str, int]:
        """Tagged words of the message items: MSGDOWN partials (split, gate, row) and the gated
        streams (gate, element); none without messages."""
        if not self.messages:
            return {}
        return {"h_part": GATE_SPLITS * GATES * GATE_RANK, "gated": GATES * self.hidden}

    def gate_rows(self, gates: range) -> list[list[int]]:
        """Table rows ``[op, a, b]`` of the message items of ``gates`` in dependency order:
        MSGDOWN (tile, split; tile ``a`` of gate ``a // GATE_TILES``), then GATEMIX (tile,
        gate); none without messages."""
        if not self.messages:
            return []
        tiles = range(gates.start * GATE_TILES, gates.stop * GATE_TILES)
        rows = [[MSGDOWN, t, k] for t in tiles for k in range(GATE_SPLITS)]
        mix_tiles = self.hidden // (ROWS * MIX_STAGES)
        return rows + [[GATEMIX, t, s] for s in gates for t in range(mix_tiles)]

    def stream_value(self, p, s, i, token=0):
        """Element ``i`` of gate ``s``'s input stream: its prologue's block residual of query
        ``gate_input(s)``, recomputed in that prologue's operation order (``mixed_state``)."""
        raise NotImplementedError

    @cute.jit
    def load_stages(self, w, atom, tiles, row, k0, count: cutlass.Constexpr,
                    buffer: cutlass.Constexpr, *, pad_k: cutlass.Constexpr = False):  # fmt: skip
        """Load whole TMA stages: a partial last stage is already a valid tile for pad_k."""
        return load_tiles(w, atom, tiles, row, k0, count, buffer)

    @cute.jit
    def load_states(self, p, num_blocks, partial, tid, load_partial=True, token=0):
        """``(STATES, hidden // COMPUTE_THREADS)`` fp32 registers: the first ``num_blocks``
        completed blocks (zeros past them), then ``partial`` (a ``(hidden,)`` tensor; zeros if
        None or ``load_partial`` is false: the caller fills it). Thread t holds elements
        ``r * 256 + t``. ``token``: of a multi-token launch, whose states are ``(tokens *
        hidden,)``, token-major."""
        per = self.hidden // COMPUTE_THREADS
        base = token * self.hidden
        x = cute.make_rmem_tensor((STATES, per), Float32)
        x.fill(0.0)
        for n in cutlass.range_constexpr(MAX_BLOCKS):
            if n < num_blocks:
                for r in cutlass.range_constexpr(per):
                    x[n, r] = Float32(p.blocks[n][base + r * COMPUTE_THREADS + tid])
        if cutlass.const_expr(partial is not None):
            if load_partial:
                for r in cutlass.range_constexpr(per):
                    x[MAX_BLOCKS, r] = Float32(partial[base + r * COMPUTE_THREADS + tid])
        return x

    @cute.jit
    def state_sums(self, p, values, slot: cutlass.Constexpr, warp, lane):
        """Reduce the state-wise RMS sums or query dots in compute-warp order."""
        return cta_sum(p.red, self.csync, values, slot, warp, lane)

    @cute.jit
    def normalize_states(
        self,
        p,
        x,
        num_blocks,
        query,
        norms,
        nq: cutlass.Constexpr,
        queries,
        tid,
        warp,
        lane,
        token=0,
        xraw=None,
    ):
        """``xs[q]`` for each of the ``nq`` queries: the block residual ``y_q`` of fp32 ``query[q]``
        over ``load_states``'s ``x`` (``ref.block_residual`` over ``num_blocks`` blocks;
        ``queries == 0``: the partial block itself), then ``bf16(norms[q] * rms_norm(y_q))``
        (the half's input norm) or, in a launch with message gates, ``bf16(rms_norm(y_q))``
        (the x half of the gates' down inputs). For message gates, a one-token launch saves
        the state scales and weights in MIX for ``mixed_state``; a block launch saves ``y_q``
        in ``xraw``. In a block, both ``xs`` and ``xraw`` use row ``q * tokens + token``;
        for a single sliced query, ``token`` is its absolute output row."""
        h = self.hidden
        per = h // COMPUTE_THREADS
        weighted = not self.messages
        mix0 = token * MIX_FLOATS
        # Every load first, so their latencies overlap: the queries and norm weights.
        qv = cute.make_rmem_tensor((nq, per), Float32)
        weights = cute.make_rmem_tensor((nq, per), BFloat16)
        for q in cutlass.range_constexpr(nq):
            for r in cutlass.range_constexpr(per):
                qv[q, r] = query[q, r * COMPUTE_THREADS + tid]
                if cutlass.const_expr(weighted):
                    weights[q, r] = norms[q, r * COMPUTE_THREADS + tid]
        inv_h = fp32_reciprocal(h)
        y = cute.make_rmem_tensor((nq, per), Float32)
        if queries == 0:
            for r in cutlass.range_constexpr(per):
                y[0, r] = x[MAX_BLOCKS, r]
        else:
            squares = []
            for n in cutlass.range_constexpr(STATES):
                ss = Float32(0.0)
                for r in cutlass.range_constexpr(per):
                    ss = ss + x[n, r] * x[n, r]
                squares.append(ss)
            squares = self.state_sums(p, squares, 0, warp, lane)
            # Unweighted RMSNorm of every state (eps 1e-6, as ref.block_residual), then each
            # query's scores against them; empty block slots are masked out of the softmax.
            rinvs = []
            for n in cutlass.range_constexpr(STATES):
                rinvs.append(cute.math.rsqrt(squares[n] * inv_h + Float32(1e-6)))
                for r in cutlass.range_constexpr(per):
                    x[n, r] = x[n, r] * rinvs[n]
            dots = []
            for q in cutlass.range_constexpr(nq):
                for n in cutlass.range_constexpr(STATES):
                    dot = Float32(0.0)
                    for r in cutlass.range_constexpr(per):
                        dot = dot + qv[q, r] * x[n, r]
                    dots.append(dot)
            dots = self.state_sums(p, dots, 1, warp, lane)
            scale = fp32(h**-0.5)
            for q in cutlass.range_constexpr(nq):
                probs = state_probabilities(dots[q * STATES : (q + 1) * STATES], num_blocks, scale)
                for r in cutlass.range_constexpr(per):
                    acc = Float32(0.0)
                    for n in cutlass.range_constexpr(STATES):
                        acc = acc + probs[n] * x[n, r]
                    y[q, r] = acc
                if cutlass.const_expr(self.messages and xraw is None):
                    if tid == 0:
                        for n in cutlass.range_constexpr(STATES):
                            p.mix[mix0 + STATES * (q + 1) + n] = probs[n]
            if cutlass.const_expr(self.messages and xraw is None):
                if tid == 0:
                    for n in cutlass.range_constexpr(STATES):
                        p.mix[mix0 + n] = rinvs[n]
        if cutlass.const_expr(self.messages and xraw is not None):
            for q in cutlass.range_constexpr(nq):
                row = q * self.tokens + token
                for r in cutlass.range_constexpr(per):
                    xraw[row * h + r * COMPUTE_THREADS + tid] = y[q, r]
        squares = []
        for q in cutlass.range_constexpr(nq):
            ss = Float32(0.0)
            for r in cutlass.range_constexpr(per):
                ss = ss + y[q, r] * y[q, r]
            squares.append(ss)
        squares = cta_sum(p.red, self.csync, squares, 2, warp, lane)
        for q in cutlass.range_constexpr(nq):
            rinv = cute.math.rsqrt(squares[q] * inv_h + Float32(self.rms_eps))
            row = q * self.tokens + token
            for r in cutlass.range_constexpr(per):
                k = r * COMPUTE_THREADS + tid
                if cutlass.const_expr(weighted):
                    p.xs[row, k] = BFloat16(Float32(weights[q, r]) * (y[q, r] * rinv))
                else:
                    p.xs[row, k] = BFloat16(y[q, r] * rinv)
        self.csync.sync()

    @cute.jit
    def mixed_state(self, p, query, num_blocks, partial, i, token=0):
        """Element ``i`` of ``normalize_states``' block residual of ``query`` over ``num_blocks``
        blocks and the partial block's element ``partial``, recomputed from the states and MIX
        in its operation order (the same fp32 value); ``token`` as ``normalize_states``'."""
        mix0 = token * MIX_FLOATS
        weights = mix0 + STATES * (query + 1)
        i = token * self.hidden + i
        acc = Float32(0.0)
        for n in cutlass.range_constexpr(MAX_BLOCKS):
            if n < num_blocks:
                acc = acc + p.mix[weights + n] * (Float32(p.blocks[n][i]) * p.mix[mix0 + n])
        return acc + p.mix[weights + MAX_BLOCKS] * (partial * p.mix[mix0 + MAX_BLOCKS])

    # ------------------------------------------------------------ message gates

    @cute.jit
    def gate_input(self, s):
        """The prologue query (xs row and MIX weights) of gate ``s``."""
        query = Int32(self.gate_query[0])
        for g in cutlass.range_constexpr(1, GATES):
            query = cutlass.select_(s == g, Int32(self.gate_query[g]), query)
        return query

    @cute.jit
    def load_gate_item(self, p, w, op, a, b):
        """The load warp's stages of a MSGDOWN (tile ``a``, split ``b``) or GATEMIX (tile ``a``
        of gate ``b``) item."""
        g = p.gate
        if op == MSGDOWN:
            per = self.hidden // TILE_K // GATE_SPLITS
            w = self.load_stages(w, g.tma[0], g.gmem[0], a, b * per, per, "W")
        else:
            row = b * (self.hidden // (MIX_STAGES * ROWS)) + a
            w = load_tiles(w, g.tma[1], g.gmem[1], row, 0, 1, "W")
        return w

    @cute.jit
    def msgdown(self, p, w, a, split, epoch, warp, lane):
        """MSGDOWN tile ``a``, split ``split``: 32 rows of gate ``a // GATE_TILES``'s down
        projection against a third of the x half of its input (``xs`` row of its query),
        published unrounded."""
        per = self.hidden // TILE_K // GATE_SPLITS
        xbuf = self.gate_input(a // GATE_TILES)
        value = Float32(0.0)
        row = Int32(0)
        # One branch per split: the GEMV input starts at a constant (aligned) column.
        for k in cutlass.range_constexpr(GATE_SPLITS):
            if split == k:
                xs = cute.domain_offset((0, k * per * TILE_K), p.xs)
                value, row, w = gemv_tile(w, xs, xbuf, per, warp, lane)
        if owns_row(lane):
            index = (split * GATES * GATE_TILES + a) * ROWS + row
            publish(p.gate.h_part, index, value, epoch)
        return w

    @cute.jit
    def gatemix(self, p, w, tile, s, epoch, warp, lane):
        """GATEMIX tile ``tile`` of gate ``s``: elements i of its MIX_STAGES * 32 rows,
        ``ref.message_gate``'s ``(1 - tanh(F_i . h)) x_i + tanh(G_i . h) m_i`` with ``h =
        bf16(x-half partials in split order + message half)`` of the gate's down projection.
        One 16 KB stage holds 32 packed pairs (64 rows) of bf16 ``[F | G]``: warp w takes
        packed rows 4w .. 4w + 3, lane group lane // 8 a pair (2*row, 2*row + 1), lane j =
        lane % 8 columns 8j .. 8j + 7 of F and of G."""
        g = p.gate
        j = lane % 8
        row = ROWS_PER_WARP * warp + lane // 8
        hv = cute.make_rmem_tensor((GATE_SPLITS * 8,), Float32)
        stride = GATES * GATE_RANK
        segments = [(g.h_part, k * stride + s * GATE_RANK + 8 * j, 8) for k in range(GATE_SPLITS)]
        fetch(segments, hv, epoch, uniform=True)
        for e in cutlass.range_constexpr(8):
            acc = hv[e]
            for k in cutlass.range_constexpr(1, GATE_SPLITS):
                acc = acc + hv[8 * k + e]
            hv[e] = bf16_round(acc + g.mhalf[s * GATE_RANK + 8 * j + e])
        with w.consume() as h:
            # (ROWS, 2 * GATE_RANK) uint32: 2 packed bf16 [F | G] rows per SMEM row.
            rows = cute.recast_tensor(h.view("W"), Uint32)
            for sub in cutlass.range_constexpr(MIX_STAGES):
                off = sub * GATE_RANK
                f = Float32(0.0)
                gn = Float32(0.0)
                for e in cutlass.range_constexpr(4):
                    fw = rows[row, off + 4 * j + e]
                    f = f + as_float(fw << Uint32(16)) * hv[2 * e]
                    f = f + as_float(fw & Uint32(0xFFFF0000)) * hv[2 * e + 1]
                    gw = rows[row, off + GATE_RANK // 2 + 4 * j + e]
                    gn = gn + as_float(gw << Uint32(16)) * hv[2 * e]
                    gn = gn + as_float(gw & Uint32(0xFFFF0000)) * hv[2 * e + 1]
                f = group_sum(f, 8)
                gn = group_sum(gn, 8)
                if j == 0:
                    i = tile * (MIX_STAGES * ROWS) + MIX_STAGES * row + sub
                    x = self.stream_value(p, s, i)
                    m = g.messages[s, i]
                    out = (Float32(1.0) - fast_tanh(f)) * x + fast_tanh(gn) * m
                    publish(g.gated, s * self.hidden + i, out, epoch)
        return w

    @cute.jit
    def gather(self, p, epoch, tid, warp, lane, *, mlp: cutlass.Constexpr, token=0,
               backoff: cutlass.Constexpr = 0):  # fmt: skip
        """RMS-normalize a token's gated streams into its GEMV inputs (row ``s * tokens + token``)
        once GATEMIX has published: the attention streams or the single MLP stream."""
        first, n = (MLP_GATE, 1) if mlp else (0, self.streams)
        norms = p.post_norm if mlp else p.attn_norms
        h = self.hidden
        per = h // COMPUTE_THREADS
        vals = cute.make_rmem_tensor((n * per,), Float32)
        segments = [
            (p.gate.gated, (token * GATES + first + s) * h + r * COMPUTE_THREADS + tid, 1)
            for s in range(n)
            for r in range(per)
        ]
        weights = cute.make_rmem_tensor((n, per), BFloat16)
        for s in cutlass.range_constexpr(n):
            for r in cutlass.range_constexpr(per):
                weights[s, r] = norms[s, r * COMPUTE_THREADS + tid]
        fetch(segments, vals, epoch, uniform=True, backoff=backoff)
        squares = []
        for s in cutlass.range_constexpr(n):
            ss = Float32(0.0)
            for r in cutlass.range_constexpr(per):
                ss = ss + vals[s * per + r] * vals[s * per + r]
            squares.append(ss)
        squares = cta_sum(p.red, self.csync, squares, 2, warp, lane)
        for s in cutlass.range_constexpr(n):
            rinv = cute.math.rsqrt(squares[s] * fp32_reciprocal(h) + Float32(self.rms_eps))
            for r in cutlass.range_constexpr(per):
                k = r * COMPUTE_THREADS + tid
                p.xs[s * self.tokens + token, k] = BFloat16(
                    Float32(weights[s, r]) * (vals[s * per + r] * rinv)
                )
        self.csync.sync()


class MatrixRowsKernel(InklingKernel):
    """A launch whose items are 32-row tiles (table word ``a``) of one bf16 ``(rows, hidden)``
    matrix against the GEMV input ``xs[0]``: ``msg_kernel`` and ``head_kernel``. Items depend
    on nothing outside the CTA, so the load warp streams every item's stages at once
    (its ``load`` role). Their params carry ``tma``/``gmem`` (the matrix's atom and tile
    partition), ``sW``, ``xs`` (a row per token) and ``red`` (``matrix_params``)."""

    def init_matrix_rows(
        self, hidden: int, rms_eps: float, stages: int | None, tokens: int, smem_bytes: int
    ):
        """``stages``: weight ring depth in 16 KB stages; ``tokens``: GEMV input rows (one per
        token of a multi-token launch)."""
        self.init_hidden(hidden, rms_eps)
        self.tokens = tokens
        if tokens > 1:  # tensor-core GEMVs (``examples.megakernel.multi_gemv``)
            self.x_pad = X_PAD
        fixed = 2 * tokens * (hidden + self.x_pad) + 4 * REDUCTIONS * COMPUTE_WARPS * RED_VALUES
        fixed += 4 * DBUF_FLOATS if tokens > 1 else 0
        self.stages = ring_stages(fixed, stages, smem_bytes=smem_bytes)
        self.smem_plan = SmemPlan()
        w = self.smem_plan.buffer("W", BFloat16, align=1024)
        stage_buffers = {"W": w}
        if tokens > 1:
            stage_buffers["WS"] = self.smem_plan.buffer("WS", BFloat16, align=1024, overlaps=w)
            self.smem_plan.buffer("DBUF", Float32, align=16)
        self.smem_plan.buffer("X", BFloat16, align=16)
        self.smem_plan.buffer("RED", Float32, align=16)
        # Compute reads stages with generic loads before TMA refills them; the layer emits the
        # fence.proxy.async on a Warps release of a Tma-filled ring.
        self.w = Ring(self.stages, Tma(STAGE_BYTES), Warps, buffer=stage_buffers)
        self.csync = NamedBarrier(threads=COMPUTE_THREADS)
        self.work = WorkStream(mapping=InstructionTable(words=WORDS), schedule=StaticPersistent())

    @role(warps=COMPUTE_WARPS)
    @cute.jit
    def load(self, p, *, w: Producer, work: WorkCursor):
        """Every item's weight stages (multi-token: swizzled boxes)."""
        if cutlass.const_expr(self.tokens > 1):
            w = w.views(WS=p.sW)
        else:
            w = w.views(W=p.sW)
        while work.valid:
            _op, tile, _b, _row = work.item
            if cutlass.const_expr(self.tokens > 1):
                w = load_boxes(w, p.tma[0], p.gmem[0], tile, 0, self.hidden_k_tiles, "WS")
            else:
                w = load_tiles(w, p.tma[0], p.gmem[0], tile, 0, self.hidden_k_tiles, "W")
            work.advance()
        return w, work

    def matrix_atom(self, src) -> tuple:
        """TMA ``(atom, tensor)`` of the matrix's stages (multi-token: swizzled boxes)."""
        if self.tokens > 1:
            return swizzled_atom(src, BFloat16)
        return tma_atom(src, (ROWS, TILE_K))

    def matrix_layouts(self) -> dict:
        """The SMEM layouts for ``begin_roles``."""
        layouts = self.core_layouts(self.tokens)
        if self.tokens > 1:
            layouts |= {
                "WS": box_layout(BFloat16, self.stages),
                "DBUF": cute.make_layout((DBUF_FLOATS,)),
            }
        return layouts

    def matrix_params(self, atom, gtensor) -> dict:
        """The params fields of the matrix (TMA ``atom`` over ``gtensor``, ``matrix_atom``) and
        the SMEM buffers, after ``begin_roles(layouts=self.matrix_layouts())``; ``dbuf`` is
        ``examples.megakernel.multi_gemv.finish``'s buffer of multi-token launches."""
        if self.tokens > 1:
            smem, gmem = tma_partition(atom, self.buffer("WS"), gtensor, (ROWS, BOX))
        else:
            smem, gmem = tma_partition(atom, self.buffer("W"), gtensor, (ROWS, TILE_K))
        return {
            "tma": (atom,),
            "gmem": (gmem,),
            "sW": StageView(smem, axis=cute.rank(smem) - 1),
            "xs": self.buffer("X"),
            "red": self.buffer("RED"),
            "dbuf": self.buffer("DBUF") if self.tokens > 1 else None,
        }
