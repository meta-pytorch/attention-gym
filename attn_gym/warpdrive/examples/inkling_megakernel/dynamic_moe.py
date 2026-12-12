"""A phase-ordered expert queue for native T=8 NVFP4 visits.

Each CTA has one GATEUP marker, where its eight compute warps and its load, MMA and scheduler
warps rendezvous at ``union_built`` (352 threads). Warp 10 schedules the expert phases:

    [all W13 tiles] [T * top_k real routed rows] [all W2 tiles], each phase slot-major

Each CTA starts with blockIdx.x. Claimed offsets form the prefix [0, counter) until reset;
with the grid's seed tickets, assignments form [0, gridDim.x + counter). A CTA's tickets
strictly increase, including the successor buffered in its one-stage ring. Consumers release
the stage on read. With all CTAs resident, the smallest unfinished ticket can progress:
its cross-CTA dependencies are earlier-phase tickets, whose tagged results are complete.
Visits sharing scratch run in stream order, without programmatic dependent launch overlap.

The full folded-message prologue copies one token per compute warp to avoid spilling row
addresses.
"""

import cutlass
from cutlass import Int32, Int64, cute

from attn_gym.warpdrive import (
    Consumer,
    Local,
    Producer,
    Ring,
    Tmem,
    Warps,
    WorkCursor,
    role,
)
from attn_gym.warpdrive.examples.inkling_megakernel.mlp_half import DOWN, GATEUP
from attn_gym.warpdrive.examples.inkling_megakernel.multi_kernel import (
    UNION_EXPERTS,
    InklingMultiVisitKernel,
)
from attn_gym.warpdrive.examples.inkling_megakernel.multi_tc_kernel import (
    SLOT_LINE_I64,
    InklingMultiTcVisitKernel,
    TcVisitParams,
)
from attn_gym.warpdrive.examples.inkling_megakernel.visit_kernel import COMPUTE_REGS, LOAD_REGS
from attn_gym.warpdrive.examples.megakernel.constants import COMPUTE_WARPS
from attn_gym.warpdrive.examples.megakernel.formats import NVFP4
from attn_gym.warpdrive.examples.megakernel.tagged import load_vector

ROW_QUANT = -1


@cute.jit
def receive_ticket(tickets):
    with tickets.consume() as h:
        ticket = h.data[0]
    return tickets, ticket


@cute.jit
def claim_ticket_offset(counter, total):
    """Lane 0's successor offset from gridDim.x (the seed tickets need no claim)."""
    # Each valid ticket claims once, even if its successor is terminal. The last claimant
    # resets the counter for the next stream-ordered visit; no host fill or CTA reports.
    old = cute.arch.atomic_add(counter, Int32(1), sem="relaxed", scope="gpu")
    if old == total - 1:
        cute.arch.atomic_exch(counter, Int32(0), scope="gpu")
    return old


class InklingDynamicTcVisitKernel(InklingMultiTcVisitKernel):
    """Native visit whose GATEUP marker runs all three expert phases."""

    union_reader_warps = 3  # load, MMA, scheduler
    expert_spans = True  # A single GATEUP marker starts the whole queue.

    @staticmethod
    def supports(tokens: int, experts_format: str) -> bool:
        return tokens == 8 and experts_format == NVFP4

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        if not self.supports(self.tokens, self.experts_format):
            raise ValueError("the dynamic expert queue requires native NVFP4 at T=8")
        assert self.tokens == COMPUTE_WARPS  # copy_xs_rows assigns one token per warp.
        assert self.tokens < SLOT_LINE_I64  # Leave act_ready's last word free for the counter.
        self.tickets = Ring(1, Warps, Warps, payload=(Int32, (1,)))

    def get_name(self) -> str:
        return super().get_name() + "_dynamic"

    @cute.jit
    def copy_xs_rows(self, p, source, first_row, nq: cutlass.Constexpr, tid):
        if cutlass.const_expr(nq == 1 or not self.messages):
            InklingMultiVisitKernel.copy_xs_rows(self, p, source, first_row, nq, tid)
        else:
            # One warp per token keeps a single padded row address live through the copy.
            # The flat three-query copy spills these addresses in full folded-message visits.
            chunks = self.hidden // 16
            for q in cutlass.range_constexpr(nq):
                row = q * self.tokens + tid // 32
                dst = cute.recast_tensor(p.xs[row, None], Int64)
                src = source.iterator + 4 * (first_row + row) * chunks
                for i in cutlass.range_constexpr(cute.ceil_div(chunks, 32)):
                    chunk = 32 * i + tid % 32
                    if chunk < chunks:
                        words = load_vector(src + 4 * chunk, 4)
                        for k in cutlass.range_constexpr(4):
                            dst[4 * chunk + k] = words[k]

    def handles_expert_row(self, op, slot, union):
        # At T=8 every CTA has exactly one GATEUP span, even when its seed is terminal.
        return op == GATEUP

    @property
    def routed_rows(self) -> int:
        """Rows over all slots: each token routes to top_k distinct experts."""
        return self.tokens * self.top_k

    def queue_size(self, union):
        return union * (self.gate_tiles + self.down_items_per_slot) + self.routed_rows

    @cute.jit
    def decode_ticket(self, flat, union):
        """Return (phase, slot, tile), or (ROW_QUANT, -1, routed row) for the middle phase."""
        n13 = union * self.gate_tiles
        kind, slot, tile = Int32(GATEUP), flat // self.gate_tiles, flat % self.gate_tiles
        if flat >= n13:
            kind, slot, tile = Int32(ROW_QUANT), Int32(-1), flat - n13
            if tile >= self.routed_rows:
                down = tile - self.routed_rows
                kind = Int32(DOWN)
                slot = down // self.down_items_per_slot
                tile = down % self.down_items_per_slot
        return kind, slot, tile

    @cute.jit
    def routed_row_coords(self, p, q, lane):
        """Resolve a routed row to (slot, row within slot). Padded union slots have count zero."""
        slot, base, starts = Int32(0), Int32(0), []
        for i in cutlass.range_constexpr(self.slot_words // 32):
            count = Int32(p.uni[UNION_EXPERTS + self.slot_words + 32 * i + lane])
            inclusive = count
            for offset in (1, 2, 4, 8, 16):
                other = cute.arch.shuffle_sync_up(inclusive, offset)
                inclusive = inclusive + cutlass.select_(lane >= offset, other, Int32(0))
            inclusive = inclusive + base
            starts.append(inclusive - count)
            # Slots ending at or before q precede q's slot.
            slot = slot + cute.arch.popc(cute.arch.vote_ballot_sync(inclusive <= q))
            base = cute.arch.shuffle_sync(inclusive, 31)
        return slot, q - self.slot_value(starts, slot)

    @role(warps=COMPUTE_WARPS + 2, regs=LOAD_REGS)
    @cute.jit
    def schedule(self, p: TcVisitParams, *, tickets: Producer, work: WorkCursor):
        while work.valid:
            op, _, _, _ = work.item
            if op == GATEUP:
                self.union_built.sync()
                total = self.queue_size(Int32(p.uni[0]))
                flat = cute.arch.block_idx()[0]
                # The low int32 of the final padded act_ready word is initially zero and
                # never holds a row tag (at most 8 live tags per 16-word slot).
                counter = cute.recast_ptr(
                    p.act_ready.iterator + self.slots * SLOT_LINE_I64 - 1, dtype=Int32
                )
                grid = cute.arch.grid_dim()[0]
                while flat < total:
                    with tickets.produce() as h:
                        offset = Int32(0)
                        if cute.arch.lane_idx() == 0:
                            offset = claim_ticket_offset(counter, total)
                            h.data[0] = offset + grid
                        flat = cute.arch.shuffle_sync(offset, 0) + grid
            work.advance()
        return tickets, work

    @role(warps=COMPUTE_WARPS, regs=LOAD_REGS)
    @cute.jit
    def load(
        self, p: TcVisitParams, *, w: Producer, ew: Producer, tickets: Consumer, work: WorkCursor
    ):
        w, (ew, tickets), work = self.load_rows(p, w, (ew, tickets), work)
        return w, ew, tickets, work

    def expert_load_views(self, p, w, state):
        ew, tickets = state
        w, ew = super().expert_load_views(p, w, ew)
        return w, (ew, tickets)

    @cute.jit
    def load_expert_item(self, p, w, state, op, a, expert):
        ew, tickets = state
        flat = cute.arch.block_idx()[0]
        union = Int32(p.uni[0])
        while flat < self.queue_size(union):
            kind, slot, tile = self.decode_ticket(flat, union)
            if kind != ROW_QUANT:
                ew = self.load_expert_tile(p, ew, kind, tile, Int32(p.uni[UNION_EXPERTS + slot]))
            tickets, flat = receive_ticket(tickets)
        return w, (ew, tickets)

    @role(warps=COMPUTE_WARPS + 1, regs=LOAD_REGS)
    @cute.jit
    def mma(
        self,
        p: TcVisitParams,
        *,
        ew: Consumer,
        down_b: Consumer,
        acc: Producer,
        tickets: Consumer,
        work: WorkCursor,
        tmem: Tmem,
    ):
        ew, operands = self.mma_operands(p, ew, tmem)
        w13_sfb_loaded = Int32(0)
        while work.valid:
            op, _, _, _ = work.item
            if op == GATEUP:
                self.union_built.sync()
                union = Int32(p.uni[0])
                flat = cute.arch.block_idx()[0]
                while flat < self.queue_size(union):
                    kind, _, _ = self.decode_ticket(flat, union)
                    if kind != ROW_QUANT:
                        ew, down_b, acc, w13_sfb_loaded = self.mma_tile(
                            p, operands, kind, ew, down_b, acc, w13_sfb_loaded
                        )
                    tickets, flat = receive_ticket(tickets)
            work.advance()
        return ew, down_b, acc, tickets, work

    @role(warps=range(COMPUTE_WARPS), regs=COMPUTE_REGS)
    @cute.jit
    def compute(
        self,
        p: TcVisitParams,
        *,
        w: Consumer,
        down_b: Producer,
        acc: Consumer,
        tickets: Consumer,
        work: WorkCursor,
        me: Local,
        tmem: Tmem,
    ):
        state = (self.expert_compute_state(p, down_b, acc, tmem), tickets)
        w, (experts, tickets), work = self.compute_rows(p, w, state, work, me)
        return w, experts[0], experts[1], tickets, work

    def mlp_row_tokens(self, p, w, experts, op, a, b, union, pos, epoch, tid, warp, lane, item):
        # Row tickets quantize in expert_row instead of the static tcgen05 post-GATEUP pass.
        return InklingMultiVisitKernel.mlp_row_tokens(
            self, p, w, experts, op, a, b, union, pos, epoch, tid, warp, lane, item
        )

    @cute.jit
    def expert_row(self, p, w, state, op, a, slot, epoch, tid, warp, lane):
        experts, tickets = state
        union = Int32(p.uni[0])
        flat = cute.arch.block_idx()[0]
        while flat < self.queue_size(union):
            kind, slot, tile = self.decode_ticket(flat, union)
            if kind == ROW_QUANT:
                slot, row = self.routed_row_coords(p, tile, lane)
                self.publish_nvfp4_row(p, slot, row, epoch, tid, warp, lane)
            else:
                experts = self.expert_tile(p, experts, kind, tile, slot, epoch, tid, warp, lane)
            tickets, flat = receive_ticket(tickets)
        return w, (experts, tickets)

    @cute.jit
    def drain_down(self, p, state, epoch, warp, lane):
        experts, tickets = state
        experts = InklingMultiTcVisitKernel.drain_down(self, p, experts, epoch, warp, lane)
        return experts, tickets
