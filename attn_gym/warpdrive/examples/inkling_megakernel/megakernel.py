"""Host side of the Inkling 2 Mini decode megakernel: the whole batch-one decode step as
warpdrive launches (``InklingDecoder``), and runners of each launch kind:

- ``InklingVisitMegakernel``: a visit's attention and MLP halves in one launch
  (``visit_kernel``), with the token's embedding at layer 0 and the message gates in core
  passes after the first;
- ``InklingMsgMegakernel``: a core pass's messages and message halves (``msg_kernel``);
- ``InklingHeadMegakernel``: the final block residual, norm, LM head and softcap
  (``head_kernel``).

``InklingDecoder.decode_block`` runs the same step over a block of consecutive tokens (the
speculative-decoding verify block, a prefill chunk). Inkling 2 Mini takes 51 model launches per
single token: 48 visits, two core-pass messages and the head. A block folds the messages into
its 48 multi-token visits and ends with separate final-norm and projection launches. A verify
also packs the drafter's features from per-visit buffers and the final normalized states.
Launches read every input from device memory (token and position too) and sync nothing, so a
step is CUDA-graph capturable, and every launch kind compiles once for all positions.

A visit launch's CTAs wait on each other's tagged words, so it needs its whole grid (one CTA
per SM) resident: it launches cooperatively, which the driver admits only when every CTA can
be resident (it fails with CUDA error 720 under a smaller SM limit, such as an MPS or green
context partition). The message and head launches' CTAs wait on nothing outside themselves.

The experts compute the checkpoint's declared numerics (``ref.ExpertQuant``: quantized
inputs, vLLM's SM100 semantics; ``expert_numerics``), and the launches reject layers without
them. They stream in each layer's stored format: bf16 tensors of the weights' block values
(``quant.dense_layer``), or ``quant.QuantExperts`` as ``quant.load_quantized_inkling_weights``
keeps them (NVFP4 layers 0-19, MXFP8 20-23 for Inkling 2 Mini). Register-dequantized launches
compute the same dot products, bit for bit, as bf16 launches on ``QuantExperts.block_values()``.
Eligible multi-token launches use native block-scaled MMA instead: scales are applied inside
the MMA and its fp32 accumulation need not match the register-dequantized dot bit for bit.

Numerics follow the oracle with ``start=None``; outputs differ by fp32 summation order (block
residuals, GEMV accumulation, convolutions, routing weights, message gates) and, in attention,
by the flash merge (probabilities are not rounded to bf16 before the value sum), which can flip
a bf16 rounding; a flipped rounding of an expert input can move its quantization (a code,
rarely a block scale or the amax).

Kernels compile from the kernel modules and their imports, so host-side edits here recompile
nothing.
"""

import copy
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import NamedTuple

import torch

from attn_gym.warpdrive import compat
from attn_gym.warpdrive.examples.inkling_megakernel import quant, ref
from attn_gym.warpdrive.examples.inkling_megakernel.attn_half import (
    ATTN,
    GATE,
    OPROJ,
    QKV,
    REL,
    K,
    Q,
    V,
)
from attn_gym.warpdrive.examples.inkling_megakernel.common import (
    GATE_RANK,
    GATE_TILES,
    GATES,
    MAX_BLOCKS,
    MLP_GATE,
    RING,
    WORDS,
)
from attn_gym.warpdrive.examples.inkling_megakernel.dynamic_moe import InklingDynamicTcVisitKernel
from attn_gym.warpdrive.examples.inkling_megakernel.head_kernel import (
    LMHEAD,
    InklingHeadKernel,
    compile_head_kernel,
)
from attn_gym.warpdrive.examples.inkling_megakernel.mlp_half import (
    DOWN,
    GATEUP,
    ROUTER,
)
from attn_gym.warpdrive.examples.inkling_megakernel.msg_kernel import (
    MSG,
    InklingMsgKernel,
    compile_msg_kernel,
)
from attn_gym.warpdrive.examples.inkling_megakernel.multi_kernel import (
    DOWN_TILES,
    REDUCE,
    UNION_EXPERTS,
    InklingMultiVisitKernel,
    multi_visit_kernel_class,
)
from attn_gym.warpdrive.examples.inkling_megakernel.multi_tc_kernel import (
    TC_M,
    InklingMultiTcVisitKernel,
    tc_tile_k,
)
from attn_gym.warpdrive.examples.inkling_megakernel.ref import (
    InklingCache,
    InklingConfig,
    InklingWeights,
    LayerWeights,
)
from attn_gym.warpdrive.examples.inkling_megakernel.spec import BLOCK_TOKENS
from attn_gym.warpdrive.examples.inkling_megakernel.visit_kernel import (
    InklingVisitKernel,
    compile_visit_kernel,
    visit_kernel_class,
)
from attn_gym.warpdrive.examples.megakernel.constants import BLOCK, HEAD_DIM, ROWS, SMEM_BYTES
from attn_gym.warpdrive.examples.megakernel.formats import BF16, BLOCK_COLUMNS, MXFP8, NVFP4
from attn_gym.warpdrive.examples.megakernel.launch import (
    Launch,
    deal,
    device_gpu_arch,
    device_smem_bytes,
    table_of,
)
from attn_gym.warpdrive.examples.megakernel.ring import InsufficientSharedMemory
from attn_gym.warpdrive.profiler.host import ProfileSession
from attn_gym.warpdrive.tmem import TMEM_COLS
from attn_gym.warpdrive.trace_session import trace_session

__all__ = [
    "GateArgs",
    "InklingDecoder",
    "InklingHeadMegakernel",
    "InklingMsgMegakernel",
    "InklingVisitMegakernel",
    "MessageGates",
    "build_visit_table",
    "check_block_tokens",
    "check_feature_visits",
    "expert_numerics",
    "experts_format",
    "visit_kernel_for",
]

# Visits whose inputs (with the final normalized state) feed the DSpark drafter.
FEATURE_VISITS = (5, 23, 41)
# Default KV splits per q head. A sliding layer reads at most window / 64 + 1 = 17 blocks, so 4
# splits keep an item at 5 blocks or fewer; full layers read every cached block.
SLIDING_SPLITS, FULL_SPLITS = 4, 8
# Multi-token launches: an ATTN item scores a kv head's q heads for every token, so 18 splits
# (144 items for 8 kv heads) keep one item per CTA with a sliding window's block or two each.
BLOCK_SPLITS = 18


def supports_tcgen05(gpu_arch: str) -> bool:
    """Native block-scaled experts target the datacenter SM100 family; CuTeDSL 4.8 added Rubin."""
    return gpu_arch in ("sm_100a", "sm_103a") or (
        gpu_arch == "sm_107a" and compat.CUTEDSL_VERSION.release[:2] >= (4, 8)
    )


def tcgen05_operand_shapes_fit(
    config: InklingConfig, experts_fmt: str, activation_fmt: str, tokens: int
) -> bool:
    """The native expert MMA's operand constraints, independent of the launch resources."""
    if tokens <= 1 or experts_fmt not in (NVFP4, MXFP8) or activation_fmt != experts_fmt:
        return False
    tile_k = tc_tile_k(experts_fmt)
    # These K multiples also make the hidden and gate/up rows whole 128-row MMA tiles.
    return config.hidden_size % tile_k == 0 and config.moe_intermediate_size % 128 == 0


def native_expert_scales_fit(q: quant.QuantExperts) -> bool:
    """NVFP4 needs unsigned UE4M3 scales. For MXFP8, check the verified E8M0 range 110..118
    (checkpoint: 113..118), excluding the final subtile's padding. An extreme scale can
    overflow bf16 before a fallback dot but is applied inside a native MMA."""
    if q.format == NVFP4:
        return not bool((q.scale & 0x80).any())
    blocks = q.columns // BLOCK_COLUMNS[MXFP8]
    if blocks == q.subtiles * q.scale.shape[-2]:
        lo, hi = torch.aminmax(q.scale)
    else:
        # Keep only the (subtile, block) axes so the padding can be sliced off without
        # materializing the row-major scale tensor that packing will need on success.
        row_axes = (0, 1, 3, 5)  # expert, row tile, warp, row within warp
        lo = q.scale.amin(row_axes).flatten()[:blocks].amin()
        hi = q.scale.amax(row_axes).flatten()[:blocks].amax()
    return bool((lo >= 110) & (hi <= 118))


def repack_tc_scales(q: quant.QuantExperts) -> torch.Tensor:
    """Repack ``QuantExperts.scale`` into CUTLASS ``BlockScaledBasicChunk`` ``(E * row_tiles_128
    * k_stages, sf_atoms, 128)`` int32 for 3D TMA into ``tcgen05`` SMEM."""
    sf_vec = BLOCK_COLUMNS[q.format]
    k_stage_blocks = tc_tile_k(q.format) // sf_vec
    atoms = k_stage_blocks // 4
    sf_rm = quant.untile_scales(q.scale, q.columns // sf_vec)
    experts, rows, kb = sf_rm.shape
    if pad := -kb % k_stage_blocks:
        sf_rm = torch.nn.functional.pad(sf_rm, (0, pad))
    # Row r = 32 * r4 + r32 -> atom_stride ((16, 4), (0, 1)) for ((r32, r4), (sf_vec, k4)).
    t = sf_rm.view(experts, rows // TC_M, 4, 32, -1, atoms, 4)
    return t.permute(0, 1, 4, 5, 3, 2, 6).contiguous().view(torch.int32).view(-1, atoms, TC_M)


def tc_expert_args(w: LayerWeights) -> tuple[torch.Tensor, ...]:
    """``w``'s quantized experts in ``InklingMultiTcVisitKernel``'s form: raw ``uint8`` weights
    and CUTLASS-repacked ``int32`` scales."""
    pair = (w.w13, w.w2)
    weights = tuple(q.weight.view(q.experts * q.rows, -1) for q in pair)
    scales = tuple(repack_tc_scales(q) for q in pair)
    return weights + scales


def multi_grid_error(op: InklingMultiVisitKernel, ctas: int) -> str | None:
    router_tiles = op.tokens * (op.experts // ROWS)
    if router_tiles > ctas:
        return f"the {router_tiles} router tiles need CTAs of their own, got {ctas} CTAs"
    # Every CTA builds the union at its first GATEUP item. A span table gives every CTA
    # a marker, even if its span contains no physical tile.
    spans = isinstance(op, InklingMultiTcVisitKernel) and op.expert_spans
    gate_tiles = op.slots * op.gate_tiles
    if not spans and gate_tiles < ctas:
        return f"each CTA needs a gate/up row, got {gate_tiles} tiles for {ctas} CTAs"
    return None


def visit_kernel_for(
    config: InklingConfig,
    full: bool,
    messages: bool = False,
    experts_format: str = BF16,
    activation_format: str = NVFP4,
    tokens: int = 1,
    *,
    smem_bytes: int = SMEM_BYTES,
    checked: bool = False,
    tcgen05: bool = False,
    max_ctas: int | None = None,
) -> InklingVisitKernel:
    """The visit kernel for ``config``'s full (``full``) or sliding layers, with message gates
    (``messages``) or without, streaming experts in ``experts_format`` and quantizing their
    inputs to ``activation_format``, over ``tokens`` consecutive tokens (``multi_kernel`` when
    more than one). ``tcgen05=True`` prefers native experts: the dynamic queue at T=8 NVFP4,
    the static schedule otherwise. If the native operands or launch resources do not fit,
    fall back to warp-MMA."""
    if config.conv_kernel > RING or ref.CONV_RING != RING:
        raise ValueError(f"the kernels' convolution rings hold {RING} positions")
    if config.head_dim != HEAD_DIM:
        raise ValueError(f"head dim must be {HEAD_DIM}, got {config.head_dim}")
    kwargs = {
        "checked": checked,
        "smem_bytes": smem_bytes,
        "hidden": config.hidden_size,
        "q_heads": config.num_q_heads,
        "kv_heads": config.num_kv_heads,
        "d_rel": config.d_rel,
        "rel_width": config.rel_extent,
        "extent": config.rel_extent if full else config.sliding_window,
        "conv_kernel": config.conv_kernel,
        "rms_eps": config.rms_eps,
        "qk_clip": config.qk_clip,
        "rel_clip": config.rel_clip,
        "splits": (FULL_SPLITS if full else SLIDING_SPLITS) if tokens == 1 else BLOCK_SPLITS,
        "full": full,
        "width": config.moe_intermediate_size,
        "experts": config.num_experts,
        "top_k": config.experts_per_token,
        "gate_softcap": config.gate_softcap,
        "up_softcap": config.up_softcap,
        "route_scale": config.route_scale,
        "window": 0 if full else config.sliding_window,
        "log_alpha": config.log_scaling_alpha if full else 0.0,
        "log_floor": config.log_scaling_floor if full else 0,
        "messages": messages,
        "experts_format": experts_format,
        "activation_format": activation_format,
    }
    if tokens == 1:
        return visit_kernel_class(experts_format).get_or_build(**kwargs)
    if tcgen05 and tcgen05_operand_shapes_fit(config, experts_format, activation_format, tokens):
        # The queue cost 40 us/step at T=4 (Inkling 2 Mini chat, ctx1001, GB200).
        # Both native schedules use the same SMEM budget and TMEM plan; the static grid
        # requirements are no weaker, so retrying static cannot rescue a rejected queue.
        cls = (
            InklingDynamicTcVisitKernel
            if InklingDynamicTcVisitKernel.supports(tokens, experts_format)
            else InklingMultiTcVisitKernel
        )
        try:
            op = cls.get_or_build(tokens=tokens, **kwargs)
        except InsufficientSharedMemory:
            pass  # The warp-MMA kernel can fit a smaller per-CTA budget.
        else:
            if op.tmem_plan.used_cols <= TMEM_COLS and (
                max_ctas is None or multi_grid_error(op, max_ctas) is None
            ):
                return op
    op = multi_visit_kernel_class(experts_format).get_or_build(tokens=tokens, **kwargs)
    if max_ctas is not None and (error := multi_grid_error(op, max_ctas)):
        raise ValueError(error)
    return op


def experts_format(w: LayerWeights) -> str:
    """The format of ``w``'s experts: ``"bf16"`` tensors or ``quant.QuantExperts``' format."""
    dense = isinstance(w.w13, torch.Tensor)
    if dense != isinstance(w.w2, torch.Tensor) or (not dense and w.w13.format != w.w2.format):
        raise ValueError("w13 and w2 must have the same format")
    return BF16 if dense else w.w13.format


def expert_numerics(config: InklingConfig, w: LayerWeights) -> tuple[str, torch.Tensor]:
    """``(activation_format, expert_scales)`` of ``w``'s declared expert numerics
    (``ref.ExpertQuant``), which the kernels compute: the format the experts' inputs quantize
    to, and fp32 ``(2, experts + 1)`` per matrix (w13, w2) the factors of the NVFP4 row scale
    (``ref.ExpertQuant.row_factors``). Raises for layers with HF's numerics."""
    if not w.declared_experts:
        raise ValueError(
            "the megakernels compute the checkpoint's declared expert numerics: the layer needs "
            "ref.ExpertQuant (load a checkpoint that declares them, activation_quant=None)"
        )
    activation = w.w13_quant.activation.format
    if w.w2_quant.activation.format != activation:
        raise ValueError("w13 and w2 must quantize their inputs to the same format")
    factors = [q.row_factors(config.num_experts, w.wq.device) for q in (w.w13_quant, w.w2_quant)]
    return activation, torch.stack(factors).contiguous()


def expert_args(w: LayerWeights) -> tuple[torch.Tensor, ...]:
    """``w``'s experts as the visit kernel's arguments (``mlp_half.fake_expert_args``): bf16
    tensors as they are, ``quant.QuantExperts`` as Int32 views of their weights and scales;
    placeholders for what a format has not."""
    if experts_format(w) == BF16:
        stub = torch.zeros(1, 1, 4, device=w.wq.device, dtype=torch.int32)
        return (w.w13, w.w2, stub, stub)
    pair = (w.w13, w.w2)
    weights = tuple(q.weight.view(torch.int32).view(q.experts * q.rows, -1) for q in pair)
    scales = tuple(
        q.scale.view(torch.int32).view(q.experts * q.rows // ROWS, q.subtiles, -1) for q in pair
    )
    return weights + scales


def mlp_lists(op: InklingVisitKernel, ctas: int) -> list[list[list[int]]]:
    """Each CTA's MLP rows in dependency order: ROUTER tiles, GATEUP and DOWN rows, both
    slot-major, dealt round-robin over the CTAs; a row tile's last-slot DOWN row, which
    reduces the tile, follows the rows it polls.

    Round-robin gate/up rows complete the slots in waves (slots 0 and 1 with the first row of
    every CTA), so a CTA's first down rows, of early slots, wait for nothing; only its last one
    (slot 6 or 7) waits for the last wave. Down rows start where gate/up rows end, so the
    CTAs with one row fewer of each kind are mostly different ones; the router's single-row
    items go to the least loaded CTAs. This measured about 1.5 us per launch faster than
    contiguous runs of rows per CTA, which reuse a down slot's activation fetch but leave every
    slot's down rows waiting for its last gate/up rows (CUDA-graph replay of an MLP-only
    launch, GB300, Inkling 2 Mini; 2026-11-21)."""
    gate_up = [[GATEUP, t, s] for s in range(op.top_k) for t in range(op.gate_tiles)]
    down_rows = [[DOWN, t, s] for s in range(op.top_k) for t in range(op.row_tiles)]
    lists = deal(gate_up + down_rows, ctas)
    cost = {GATEUP: op.hidden_k_tiles, DOWN: op.down_k_tiles}
    load = [sum(cost[row[0]] for row in rows) for rows in lists]
    for tile in range(op.experts // ROWS):
        cta = min(range(ctas), key=lambda c: (load[c], c))
        lists[cta].insert(0, [ROUTER, tile, 0])
        load[cta] += op.hidden_k_tiles
    return lists


def mlp_lists_tokens(
    op: InklingMultiVisitKernel, ctas: int, busy: set[int] | frozenset[int] = frozenset()
) -> list[list[list[int]]]:
    """``mlp_lists`` of a multi-token launch: GATEUP and DOWN rows of every union slot (those
    past the union's size are skipped at run time; the active ones are each list's first rows,
    so they spread evenly), each token's ROUTER tiles (one per CTA: a router CTA computes its
    token's router input itself) to the least loaded CTAs (preferring CTAs not in ``busy``,
    which run MLP message-gate work), and the REDUCE row tiles last."""
    if error := multi_grid_error(op, ctas):
        raise ValueError(error)
    native = isinstance(op, InklingMultiTcVisitKernel)
    if native:
        down_tiles = op.down_items_per_slot
        reduce_tiles = 2 * op.row_tiles if op.split_reduce else op.row_tiles
        cost = {GATEUP: op.w13_k_stages, DOWN: op.w2_k_stages, REDUCE: 1}
    else:
        down_tiles = op.row_tiles // DOWN_TILES
        reduce_tiles = op.row_tiles
        cost = {GATEUP: op.hidden_k_tiles, DOWN: DOWN_TILES * op.down_k_tiles, REDUCE: 1}
    gate_up = [[GATEUP, t, s] for s in range(op.slots) for t in range(op.gate_tiles)]
    down_rows = [[DOWN, t, s] for s in range(op.slots) for t in range(down_tiles)]
    reduce_rows = [[REDUCE, a, 0] for a in range(reduce_tiles)]
    if native:
        # Deal GATEUP forward, DOWN backward, and REDUCE from the middle so extra active
        # GATEUP/DOWN/REDUCE tiles land on disjoint CTAs for every union size.
        lists = deal(gate_up, ctas)
        for idx, row in enumerate(down_rows):
            lists[ctas - 1 - (idx % ctas)].append(row)
        mid = ctas // 2
        for idx, row in enumerate(reduce_rows):
            lists[(mid + idx) % ctas].append(row)
    else:
        lists = deal(gate_up + down_rows + reduce_rows, ctas)
    load = [sum(cost[row[0]] for row in rows) for rows in lists]
    if native and op.expert_spans:
        # Router placement uses the uncompressed costs above. The queue runs all three
        # expert phases at GATEUP; only static spans need a separate DOWN marker.
        dynamic = isinstance(op, InklingDynamicTcVisitKernel)
        for c, rows in enumerate(lists):
            markers = [[GATEUP, c, 0]]
            if not dynamic:
                markers.append([DOWN, ctas - 1 - c, 0])
            lists[c] = markers + [r for r in rows if r[0] == REDUCE]
    # Each router takes a different CTA. Stable sort breaks equal priorities by CTA index.
    routers = iter(sorted(range(ctas), key=lambda c: (c in busy, load[c])))
    for token in range(op.tokens):
        for tile in range(op.experts // ROWS):
            lists[next(routers)].insert(0, [ROUTER, tile, token])
    return lists


# GATE tiles each split-free CTA takes from split CTAs in the T=8 placement (measured on GB200).
GATES_PER_SPARE = 2


def block_attention_lists(op: InklingMultiVisitKernel, ctas: int) -> list[list[list[int]]]:
    """Place a block visit's projections, attention splits (including merges), and O tiles.

    Per CTA, projections precede ATTN, which precedes O tiles, and each CTA's O reducers come
    last: a merge polls GATE/SINK projections and ATTN/OPROJ reuse the projection input
    buffer, so no projection may follow them on its CTA. On a full grid (one CTA per split)
    each CTA holds at most one ATTN item, as the distributed merge requires."""
    rows = op.attention_rows()
    pre = [r for r in rows if r[0] != OPROJ]
    o_rows = [r for r in rows if r[0] == OPROJ]
    tiles = op.proj_tiles
    native_block = isinstance(op, InklingMultiTcVisitKernel) and op.tokens in (4, 8)
    if (
        native_block
        and tiles[Q] + tiles[REL] <= ctas < tiles[Q] + tiles[K] + tiles[V] + tiles[REL]
    ):
        # Every split needs Q and REL; only the newest needs new K/V. Fit Q and REL in
        # the first projection wave (measured on the native kernel at T=4/8).
        pre.sort(key=lambda r: r[0] != QKV or r[2] not in (Q, REL))
        # ``tokens == 8`` is the measured scope (T=4 regressed); it implies a second O wave.
        if op.tokens == 8 and (queues := split_free_lists(op, ctas, pre, o_rows)) is not None:
            return queues
    return [p + o for p, o in zip(deal(pre, ctas), deal(o_rows, ctas))]


def split_free_lists(op, ctas: int, pre: list, o_rows: list) -> list | None:
    """The T=8 placement for a grid of one CTA per split plus one split-free CTA per KV head
    (``ctas == kv_heads * (splits + 1)``, GB200's 152), or None for any other grid. The O
    tiles need a second wave, so the split-free CTAs take work both waves wait on:
    ``GATES_PER_SPARE`` GATE tiles each from split CTAs, and the O tile-0 rows, which also
    wait for the cache readers and commit K/V, alone. Measured at ctx 1001/1025/1190."""
    spare = ctas - op.kv_heads * op.splits
    if spare != op.kv_heads or len(o_rows) <= ctas:
        return None
    queues = deal([r for r in pre if r[0] == QKV], ctas)
    gates = [c for c, q in enumerate(queues) if q and q[-1][2] == GATE]
    donors = gates[: GATES_PER_SPARE * spare]
    # A recipient starting on the Q stream stays on it across its GATE tiles, saving a
    # stream switch where a visit has three input streams (full or message layers).
    receivers = [c for c in gates[GATES_PER_SPARE * spare :] if queues[c][0][2] in (Q, REL)][
        -spare:
    ]
    # Every O tile-0 row needs its own split-free CTA (kv_heads is a multiple of 4).
    if len(receivers) != spare or spare < op.o_splits:
        return None
    for src, dst in zip(donors, receivers * GATES_PER_SPARE):
        queues[dst].append(queues[src].pop())

    # Prefer light projection queues for both short-context splits and the tail of a full
    # sliding window. Position stays on-device; no split is assumed empty.
    split_ctas = sorted(
        (c for c in range(ctas) if c not in receivers), key=lambda c: len(queues[c])
    )
    for i, c in enumerate(split_ctas):
        rank, head = divmod(i, op.kv_heads)
        split = rank // 2 if rank % 2 == 0 else op.splits - 1 - rank // 2
        queues[c].append([ATTN, head, split])

    # Don't queue another O tile behind a tile 0. The other tiles stay split-major, with
    # their reducers last.
    writers = receivers[: op.o_splits]
    workers = [c for c in range(ctas) if c not in writers]
    for split, c in enumerate(writers):
        queues[c].append([OPROJ, 0, split])
    for c, jobs in zip(workers, deal([r for r in o_rows if r[1] != 0], len(workers))):
        queues[c].extend(jobs)
    return queues


def build_visit_table(op: InklingVisitKernel, ctas: int) -> torch.Tensor:
    """Deal each CTA's visit in dependency order: attention gates, attention, MLP gates, MLP.

    For a block, deal OPROJ separately so the last CTAs can finish attention early. Deal the
    MLP gates from that end and prefer CTAs without gate or prologue work for the router.
    With all CTAs resident, the earliest unfinished row has its producers finished.
    """
    attn_gates = deal(op.gate_rows(range(MLP_GATE)), ctas)
    mlp_gates = deal(op.gate_rows(range(MLP_GATE, GATES)), ctas)
    if op.tokens == 1:
        attention = deal(op.attention_rows(), ctas)
        mlp = mlp_lists(op, ctas)
    else:
        attention = block_attention_lists(op, ctas)
        mlp_gates.reverse()
        busy = {
            c
            for c, gates in enumerate(mlp_gates)
            if op.messages and (gates or c < op.tokens or c >= ctas - op.tokens)
        }
        mlp = mlp_lists_tokens(op, ctas, busy)
    return table_of(
        [ag + a + mg + m for ag, a, mg, m in zip(attn_gates, attention, mlp_gates, mlp)], WORDS
    )


def bf16_exact(tensor: torch.Tensor, name: str) -> torch.Tensor:
    """``tensor`` as bf16; exact only when every fp32 value is representable in bf16 (Inkling
    2 Mini's router and message-gate F/G weights are)."""
    if tensor.dtype == torch.bfloat16:
        return tensor.contiguous()
    packed = tensor.to(torch.bfloat16)
    if not torch.equal(packed.float(), tensor):
        raise ValueError(f"{name}'s fp32 weights are not exactly representable in bf16")
    return packed.contiguous()


def bf16_router(router: torch.Tensor) -> torch.Tensor:
    """The router as bf16; the kernel streams it so, which is exact only when every fp32 weight
    is a bf16 value (Inkling 2 Mini's are)."""
    return bf16_exact(router, "the router")


class GateArgs(NamedTuple):
    """One core layer's message gates in the kernels' form (``common.fake_gate_args``) and the
    current pass's message state: at ``tokens == 1``, ``mhalf`` and ``messages`` filled by
    ``msg_kernel`` (``msg_block``/``msg_partial`` unread); at ``tokens > 1``, ``messages`` is
    the layer's message queries and ``msg_block``/``msg_partial`` are the previous pass's
    states, folded into the visit launch (``mhalf`` unread)."""

    down: torch.Tensor  # (GATES * GATE_RANK, 2 * hidden) bf16
    fg: torch.Tensor  # (GATES * hidden, 2 * GATE_RANK) bf16 [F | G] rows
    mhalf: torch.Tensor  # T=1: (GATES * GATE_RANK,) fp32; T>1: (1,) placeholder
    messages: torch.Tensor  # (GATES, hidden) fp32 messages (T=1) or message queries (T>1)
    msg_block: torch.Tensor  # (tokens * hidden,) bf16 previous pass's in12 (T>1)
    msg_partial: torch.Tensor  # (tokens * hidden,) bf16 previous pass's out17 (T>1)

    @classmethod
    def placeholder(cls, hidden: int, device, tokens: int = 1) -> "GateArgs":
        """Operands of the right shapes for launches without message gates (never read)."""
        rows = GATES * GATE_RANK
        mhalf_len = rows if tokens == 1 else 1
        state = torch.zeros(tokens * hidden, device=device, dtype=torch.bfloat16)
        return cls(
            torch.zeros(rows, 2 * hidden, device=device, dtype=torch.bfloat16),
            torch.zeros(GATES * hidden, 2 * GATE_RANK, device=device, dtype=torch.bfloat16),
            torch.zeros(mhalf_len, device=device),
            torch.zeros(GATES, hidden, device=device),
            state,
            state,
        )


class MessageGates:
    """The message gates of the core layers ``core`` (in order) in the kernels' form and one
    pass's message state. Single-token passes read buffers filled by ``InklingMsgMegakernel``;
    block visits combine ``message_queries`` (``(layers, GATES, hidden)`` fp32) with the previous
    pass's states in the visit itself. The kernels stream forget and gain weights as bf16:
    fp32 weights must be exactly representable in bf16, as they are in Inkling 2 Mini."""

    def __init__(
        self, core: tuple[LayerWeights, ...], message_queries: torch.Tensor, tokens: int = 1
    ):
        down = torch.stack([torch.stack([g.down for g in w.gates]) for w in core])
        if down.shape[2] != GATE_RANK:
            raise ValueError(f"the kernels' message gates have rank {GATE_RANK}")
        layers, hidden = len(core), down.shape[-1] // 2
        self.down = down.reshape(layers * GATES * GATE_RANK, 2 * hidden).contiguous()
        fg = torch.stack(
            [torch.stack([torch.cat((g.forget, g.gain), 1) for g in w.gates]) for w in core]
        )  # (layers, GATES, hidden, 2 * GATE_RANK) fp32 (bf16-exact)
        self.fg = bf16_exact(fg, "message gate F/G").reshape(layers, GATES * hidden, 2 * GATE_RANK)
        self.queries = message_queries.reshape(layers * GATES, hidden).contiguous()
        self.with_buffers(tokens)

    def with_buffers(self, tokens: int):
        """Allocates the message buffers of ``tokens`` tokens."""
        self.tokens = tokens
        device = self.queries.device
        self.messages = self.mhalf = None
        self._mhalf_unused = torch.zeros(1, device=device)
        self._empty_state = torch.zeros(
            self.queries.shape[-1], device=device, dtype=torch.bfloat16
        )
        if tokens == 1:
            self.allocate_standalone_outputs()

    def allocate_standalone_outputs(self):
        """Folded block visits never materialize the standalone per-pass messages or halves."""
        if self.messages is None:
            rows, hidden = self.queries.shape
            self.messages = self.queries.new_zeros(rows, self.tokens * hidden)
            self.mhalf = self.queries.new_zeros(rows * GATE_RANK * self.tokens)

    def for_tokens(self, tokens: int) -> "MessageGates":
        """These gates (weights shared) with message buffers of ``tokens`` tokens."""
        other = copy.copy(self)
        other.with_buffers(tokens)
        return other

    def layer(
        self,
        core: int,
        msg_block: torch.Tensor | None = None,
        msg_partial: torch.Tensor | None = None,
    ) -> GateArgs:
        """Core layer ``core``'s gates and the current pass's message state."""
        rows = slice(core * GATES * GATE_RANK, (core + 1) * GATES * GATE_RANK)
        gate_slice = slice(core * GATES, (core + 1) * GATES)
        if self.tokens > 1:
            if msg_block is None or msg_partial is None:
                raise ValueError("multi-token message visits take msg_block and msg_partial")
            return GateArgs(
                self.down[rows],
                self.fg[core],
                self._mhalf_unused,
                self.queries[gate_slice],
                msg_block.reshape(-1),
                msg_partial.reshape(-1),
            )
        return GateArgs(
            self.down[rows],
            self.fg[core],
            self.mhalf[rows],
            self.messages[gate_slice],
            self._empty_state,
            self._empty_state,
        )


def device_position(positions: torch.Tensor) -> torch.Tensor:
    """The one-element int32 device position the kernels read (a view when already int32)."""
    return positions.reshape(1).to(torch.int32)


@dataclass(frozen=True)
class VisitLayer:
    """A layer's arguments in the visit kernel's form: per-query block-residual queries,
    per-stream norm weights (one query in sliding layers, three in full ones; three streams in
    full layers and in launches with message gates, where sliding layers repeat their input
    norm), the dynamic tap projections (placeholders in sliding layers, which read none), the
    k/v taps, the relative-bias projection transposed (a row per distance), the router as
    bf16 and the experts' formats and scales."""

    query: torch.Tensor  # (queries, hidden) fp32; zeros (unread) at layer 0
    norms: torch.Tensor  # (queries, hidden) bf16
    gated_norms: torch.Tensor  # (3, hidden) bf16
    k_dynamic: torch.Tensor  # (kv_heads * kernel, hidden) bf16
    v_dynamic: torch.Tensor
    k_taps: torch.Tensor  # sliding: (kv_dim, kernel) fp32; full: (kernel, kv_dim) bf16
    v_taps: torch.Tensor
    rel_proj: torch.Tensor  # (rel_extent, d_rel) bf16
    router: torch.Tensor  # (experts, hidden) bf16 (``bf16_router``)
    experts_format: str  # ``experts_format``
    activation_format: str  # ``expert_numerics``
    expert_scales: torch.Tensor  # (2, experts + 1) fp32 (``expert_numerics``)
    experts: tuple[torch.Tensor, ...]  # ``expert_args``
    full: bool  # a full-attention layer (it has q/k/v norms), else a sliding one

    @classmethod
    def of(cls, config: InklingConfig, w: LayerWeights) -> "VisitLayer":
        query = w.attn_query
        full = w.q_norm is not None
        if full:
            norms = gated_norms = torch.stack((w.q_norm, w.k_norm, w.v_norm))
            k_dynamic, v_dynamic = w.k_dynamic, w.v_dynamic
            k_taps, v_taps = w.k_static, w.v_static
        else:
            if query is None:
                query = torch.zeros(1, config.hidden_size, device=w.wq.device)
            norms, gated_norms = w.input_norm[None], w.input_norm.expand(3, -1)
            k_dynamic = v_dynamic = w.wk[: config.num_kv_heads * config.conv_kernel]
            k_taps, v_taps = w.k_conv, w.v_conv
        activation_format, expert_scales = expert_numerics(config, w)
        return cls(
            query=query.contiguous(),
            norms=norms.contiguous(),
            gated_norms=gated_norms.contiguous(),
            k_dynamic=k_dynamic,
            v_dynamic=v_dynamic,
            k_taps=k_taps.contiguous(),
            v_taps=v_taps.contiguous(),
            rel_proj=w.rel_proj.T.contiguous(),
            router=bf16_router(w.router),
            experts_format=experts_format(w),
            activation_format=activation_format,
            expert_scales=expert_scales,
            experts=expert_args(w),
            full=full,
        )


class EmbedArgs(NamedTuple):
    """The token's (tokens') embedding, read by layer 0's visit launch."""

    table: torch.Tensor  # (vocab rows, hidden) bf16
    norm: torch.Tensor  # (hidden,) bf16
    token: torch.Tensor  # (tokens,) int64


class InklingVisitMegakernel:
    """Launch state of the visit kernels for ``config`` (per layer kind: sliding or full,
    without or with message gates, and each pair of expert and activation formats of
    ``layers``) and the kernel-form
    arguments of ``layers``. Launches of one runner must run one at a time in stream order
    (each kind's launches share a scratch and an epoch). Each launch is cooperative: it
    occupies every SM until it finishes and fails (CUDA error 720) where its one-CTA-per-SM
    grid cannot be resident at once (see the module docstring). ``trace``: compile with ranges
    for the work items and ``trace_region``s, recorded by ``"globaltimer"`` (``traced``) or
    ``"iket"``; ``trace_events``: per-role capacity (see ``Launch``; raise it for long contexts).
    ``tokens``: consecutive tokens of one sequence per launch (``multi_kernel`` when more than
    one); ``args``: another runner's kernel-form layer arguments to share (same layers).
    ``checked=True`` builds the visit kernels with bounds checks. ``tcgen05=None`` selects
    native block-scaled experts for eligible multi-token visits on supported targets; ``False``
    disables them. ``True`` requires a supported target, not native execution: single-token
    visits and ineligible formats, scales, geometry or resource budgets still fall back."""

    def __init__(
        self,
        config: InklingConfig,
        layers: tuple[LayerWeights, ...],
        device="cuda",
        trace: str | None = None,
        trace_events: int | None = None,
        tokens: int = 1,
        args: dict | None = None,
        *,
        checked: bool = False,
        tcgen05: bool | None = None,
    ):
        self.config, self.tokens = config, tokens
        self.args = args or {id(w): VisitLayer.of(config, w) for w in layers}
        self.layers = layers  # keeps the ids of ``args`` valid
        self.gpu_arch = device_gpu_arch(device)
        native_target = supports_tcgen05(self.gpu_arch)
        if tcgen05 is True and not native_target:
            raise ValueError(
                f"tcgen05=True needs SM100, SM103 or SM107 with CuTeDSL 4.8+, got {self.gpu_arch}"
            )
        want_tc = tokens > 1 and tcgen05 is not False and native_target
        smem_bytes = device_smem_bytes(device)
        # A visit occupies one CTA per SM (the single-CTA StaticPersistent launch grid).
        max_ctas = torch.cuda.get_device_properties(device).multi_processor_count

        def select(a, messages, tc):
            return visit_kernel_for(
                config, a.full, messages, a.experts_format, a.activation_format, tokens,
                smem_bytes=smem_bytes, checked=checked, tcgen05=tc, max_ctas=max_ctas,
            )  # fmt: skip

        self.launches = {}
        self.tc_experts = {}
        shared = {}
        for w in layers:
            a = self.args[id(w)]
            native = want_tc
            for messages in (False, True):
                op = select(a, messages, native)
                if isinstance(op, InklingMultiTcVisitKernel) and id(w) not in self.tc_experts:
                    # Only inspect/pack weights for an otherwise eligible layer, never for T=1.
                    if not (native_expert_scales_fit(w.w13) and native_expert_scales_fit(w.w2)):
                        native = False
                        op = select(a, messages, False)
                    else:
                        self.tc_experts[id(w)] = tc_expert_args(w)
                if op not in shared:
                    shared[op] = Launch(
                        op, build_visit_table, device, trace, trace_events, epoch_per_cta=True
                    )
                self.launches[id(w), messages] = shared[op]
        self.last: Launch | None = None  # the launch state of the last call
        hidden = config.hidden_size
        self.no_gates = GateArgs.placeholder(hidden, device, tokens)
        self.no_embed = EmbedArgs(
            torch.zeros(1, hidden, device=device, dtype=torch.bfloat16),
            torch.zeros(hidden, device=device, dtype=torch.bfloat16),
            torch.zeros(tokens, device=device, dtype=torch.int64),
        )

    def launch_of(self, w: LayerWeights, layer: int, messages: bool) -> Launch:
        """The launch state of layer ``layer`` (weights ``w``, one of the runner's layers), with
        message gates or without."""
        args = self.args.get(id(w))
        if args is None:
            raise ValueError("w must be one of the layers this runner was built with")
        if args.full != self.config.is_full(layer):
            kind = "full" if args.full else "sliding"
            raise ValueError(f"layer {layer}'s weights are a {kind} layer's, unlike config's")
        return self.launches[id(w), messages]

    def __call__(
        self,
        w: LayerWeights,
        layer: int,
        visit: int,
        h: torch.Tensor,
        blocks: list[torch.Tensor],
        cache: InklingCache,
        positions: torch.Tensor,
        out: torch.Tensor | None = None,
        gates: GateArgs | None = None,
        embed: EmbedArgs | None = None,
    ) -> torch.Tensor:
        """``ref.attention_block`` (``start=None``) then ``ref.mlp_block`` of one token: bf16
        ``h`` and ``blocks`` (0 to MAX_BLOCKS, the attention's; the MLP's add ``h`` when the
        layer starts a block) of ``hidden`` elements, ``visit``'s caches (written at the
        position) and the one-element device ``positions``. In core passes after the first,
        ``gates`` holds the layer's message gates (messages 0-2 gate q, k, v, message 3 the MLP
        input). With ``embed`` (layer 0 only), the launch computes ``h`` itself,
        ``ref.hidden_states``' normalized embedding of the token, and stores it into ``h``.
        Returns the bf16 ``(hidden,)`` visit output (into ``out`` if given); ``residual()``
        holds the post-attention residual. A ``tokens``-token runner takes ``(tokens, hidden)``
        states (token t at position ``positions + t``) and returns ``(tokens, hidden)``; then
        ``pos + tokens <= cache.max_len`` is the contract.

        The position must satisfy ``0 <= pos < cache.max_len``: the caller owns it and the
        launch reads it on the device, so it is not checked here. Only ``pos >= max_len`` is
        guarded (the cache-row store skips it rather than write past the visit's rows); a
        negative position writes before the visit's cache rows and convolution rings."""
        config, hidden = self.config, self.config.hidden_size
        if cache.max_len % BLOCK:
            raise ValueError(f"the cache capacity must be a multiple of {BLOCK}")
        launch = self.launch_of(w, layer, gates is not None)
        args = self.args[id(w)]
        if embed is not None and (w.attn_query is not None or blocks):
            raise ValueError("only layer 0 (no query, no blocks) reads the embedding")
        if gates is not None and w.attn_query is None:
            raise ValueError("message gates need a layer with a block-residual query")
        boundary = layer % config.block_layers == 0
        if not h.is_contiguous() or (out is not None and not out.is_contiguous()):
            raise ValueError("the launch writes h and out in place: they must be contiguous")
        size = self.tokens * hidden
        h = h.view(size)
        states = [b.reshape(size) for b in blocks] + ([h] if boundary else [])
        if len(states) > MAX_BLOCKS:
            raise ValueError(f"the MLP half reads at most {MAX_BLOCKS} blocks")
        # Multi-token attention may load all pointers together, masking the unused slots.
        states += [h] * (MAX_BLOCKS - len(states))
        if out is None:
            shape = (hidden,) if self.tokens == 1 else (self.tokens, hidden)
            out = torch.empty(shape, device=h.device, dtype=torch.bfloat16)
        self.last = launch
        table, norm, token = embed or self.no_embed
        experts = (
            self.tc_experts[id(w)]
            if isinstance(launch.op, InklingMultiTcVisitKernel)
            else args.experts
        )
        compile_visit_kernel(launch.op, self.gpu_arch)(
            w.wq,
            w.wk,
            w.wv,
            w.wrel,
            args.k_dynamic,
            args.v_dynamic,
            w.wgate,
            w.wsink,
            w.wo,
            cache.k[visit].view(-1, HEAD_DIM),
            cache.v[visit].view(-1, HEAD_DIM),
            args.query,
            args.norms if gates is None else args.gated_norms,
            w.q_scale,
            w.rel_scale,
            args.rel_proj,
            args.k_taps,
            args.v_taps,
            w.attn_conv,
            args.router,
            *experts,
            w.router_bias,
            args.expert_scales,
            w.mlp_query[None],
            w.post_norm[None],
            w.mlp_conv,
            *(gates or self.no_gates),
            table,
            norm,
            h,
            *states,
            len(blocks),
            int(w.attn_query is not None),
            int(boundary),
            int(embed is not None),
            cache.conv_k[visit],
            cache.conv_v[visit],
            cache.conv_attn[visit],
            cache.conv_mlp[visit],
            token.reshape(self.tokens),
            device_position(positions),
            out.view(size),
            launch.trace_buffer,
            launch.scratch,
            launch.state,
            launch.table,
            launch.workspace,
            launch.max_ctas,
        )
        return out

    @contextmanager
    def traced(
        self, w: LayerWeights, layer: int, messages: bool = False
    ) -> Iterator[ProfileSession]:
        """A ``trace_session`` of a ``trace="globaltimer"`` runner's launch of layer ``layer``
        (weights ``w``, with message gates or without): launch it once inside the block; after
        exit, ``session.ranges`` hold its ranges (work-item payloads index ``launch_of(...)
        .table``)."""
        launch = self.launch_of(w, layer, messages)
        placeholder = launch.trace_buffer
        with torch.cuda.device(launch.device):  # the session allocates on the current device
            # The session reads range names from the compile.
            compile_visit_kernel(launch.op, self.gpu_arch)
            with trace_session(launch.op, launch.max_ctas) as session:
                launch.trace_buffer = session.prof.tensor
                try:
                    yield session
                finally:
                    launch.trace_buffer = placeholder

    def residual(self) -> torch.Tensor:
        """The fp32 ``(hidden,)`` (``(tokens, hidden)``) post-attention residual of the last
        launch, from its tagged words (valid until the next launch)."""
        resid = self.last.values("resid")
        return resid if self.tokens == 1 else resid.view(self.tokens, -1)

    def union_size(self) -> torch.Tensor:
        """A multi-token runner's last launch: the number of distinct experts its tokens
        routed to, as a one-element fp32 device tensor (valid until the next launch)."""
        return self.last.values("union")[:1]

    def activations(self) -> torch.Tensor:
        """The bf16 ``(rows, width)`` down inputs of the last launch, ``bf16(swiglu * routing
        weight)`` per routed (token, expert) row, the experts ascending and each expert's
        tokens in order (``ref.declared_activations``' rows), from the launch scratch (valid
        until the next launch; a multi-token runner syncs to read the union)."""
        if isinstance(self.last.op, InklingMultiTcVisitKernel):
            if self.last.op.is_nvfp4:
                words = self.last.values("act").contiguous()
            else:
                offset = self.last.offsets["act"]
                size = self.last.op.scratch_shapes["act"]
                words = self.last.scratch[offset : offset + size]
            act = words.view(torch.bfloat16)
        else:
            act = self.last.values("act").to(torch.bfloat16)
        if self.tokens == 1:
            return act.view(self.last.op.top_k, -1)
        act = act.view(self.last.op.slots, self.tokens, -1)
        return torch.cat([act[s, :rows] for s, (_, rows) in enumerate(self.routed_rows())])

    def routed_rows(self) -> list[tuple[int, int]]:
        """``(expert, rows)`` of each expert the last multi-token launch routed to, in its union
        order (ascending), from its tagged words (syncs)."""
        op, union = self.last.op, self.last.values("union").int()
        size = int(union[0])
        experts = union[UNION_EXPERTS:][:size].tolist()
        counts = union[UNION_EXPERTS + op.slot_words :][:size].tolist()
        return list(zip(experts, counts))

    def routed_experts(self, w: LayerWeights) -> torch.Tensor:
        """The ``(experts_per_token,)`` experts the last launch (which must be of layer weights
        ``w``) routed to, ascending: the top-k of its published router logits' scores plus ``w``'s
        correction bias, recomputed here with the kernel's tie rule (equal keys go to the lower
        expert index; ``torch.topk`` does not promise an order among ties). A diagnostic of the
        published logits, not the IDs the kernel dispatched: each CTA selects those in shared
        memory and publishes none."""
        logits = self.last.values("logits")
        if self.tokens > 1:  # (tokens, experts)
            logits = logits.view(self.tokens, -1)
        keys = torch.sigmoid(logits) + w.router_bias
        order = torch.sort(keys, descending=True, stable=True).indices
        return order[..., : self.last.op.top_k].sort().values


class InklingMsgMegakernel:
    """Launch state of the message kernel over ``gates``' core layers: each call fills
    ``gates.messages`` and ``gates.mhalf`` for the next pass (of ``gates.tokens`` tokens)."""

    def __init__(self, config: InklingConfig, gates: MessageGates, device="cuda"):
        op = InklingMsgKernel.get_or_build(
            hidden=config.hidden_size,
            rms_eps=config.rms_eps,
            smem_bytes=device_smem_bytes(device),
            tokens=gates.tokens,
        )
        tiles = gates.queries.shape[0] * GATE_TILES

        def build(op, ctas):
            return table_of(deal([[MSG, t, 0] for t in range(tiles)], ctas), WORDS)

        self.gpu_arch = device_gpu_arch(device)
        self.launch = Launch(op, build, device)
        gates.allocate_standalone_outputs()
        self.gates = gates

    def __call__(self, block: torch.Tensor, partial: torch.Tensor):
        """The messages of the previous pass's bf16 ``block`` (its in12) and ``partial``
        (its out17)."""
        g, launch = self.gates, self.launch
        compile_msg_kernel(launch.op, self.gpu_arch)(
            g.down,
            g.queries,
            block.reshape(-1),
            partial.reshape(-1),
            g.messages,
            g.mhalf,
            launch.table,
            launch.workspace,
            launch.max_ctas,
        )


class InklingHeadMegakernel:
    """Launch state of the head kernel (final block residual, norm, LM head, softcap) for
    ``weights``, over ``tokens`` tokens."""

    def __init__(self, weights: InklingWeights, device="cuda", tokens: int = 1):
        config = weights.config
        self.tokens = tokens
        op = InklingHeadKernel.get_or_build(
            hidden=config.hidden_size,
            vocab=config.vocab_size,
            smem_bytes=device_smem_bytes(device),
            rms_eps=config.rms_eps,
            softcap=config.logit_softcap,
            tokens=tokens,
            fp32_lm_head=config.fp32_lm_head,
        )

        def build(op, ctas):
            return table_of(deal([[LMHEAD, t, 0] for t in range(op.row_tiles)], ctas), WORDS)

        self.gpu_arch = device_gpu_arch(device)
        self.launch = Launch(op, build, device)
        self.weights = weights
        self.query = weights.final_query[None].contiguous()
        self.norm = weights.final_norm[None].contiguous()
        shape = (config.vocab_size,) if tokens == 1 else (tokens, config.vocab_size)
        self.logits = torch.empty(shape, device=device)
        # Multi-token heads also export the final normalized states (DSpark's features).
        self.normed = torch.zeros(tokens, config.hidden_size, device=device, dtype=torch.bfloat16)

    def __call__(self, blocks: list[torch.Tensor], h: torch.Tensor) -> torch.Tensor:
        """``ref.logits_of`` of ``ref.hidden_states``' last block residual and norm over bf16
        ``blocks`` (1 to MAX_BLOCKS) and the last visit's output ``h``: fp32 ``(vocab,)``
        logits (a buffer the next call overwrites); ``(tokens, vocab)`` from ``(tokens,
        hidden)`` states for a multi-token head."""
        hidden = self.tokens * self.weights.config.hidden_size
        if not 1 <= len(blocks) <= MAX_BLOCKS:
            raise ValueError(f"need 1 to {MAX_BLOCKS} blocks, got {len(blocks)}")
        states = [b.reshape(hidden) for b in blocks]
        states += [states[0]] * (MAX_BLOCKS - len(states))  # unread
        launch = self.launch
        compile_head_kernel(launch.op, self.gpu_arch, launch.op.final_norm)(
            self.weights.lm_head,
            self.query,
            self.norm,
            h.reshape(hidden),
            *states,
            len(blocks),
            self.logits.view(-1),
            self.normed.view(-1),
            launch.table,
            launch.workspace,
            launch.max_ctas,
        )
        return self.logits


def check_block_tokens(block_tokens: int):
    """``InklingDecoder``'s block sizes: ``spec.BLOCK_TOKENS``."""
    if block_tokens not in BLOCK_TOKENS:
        raise ValueError(f"block_tokens must be one of {BLOCK_TOKENS}, got {block_tokens}")


def check_feature_visits(config: InklingConfig):
    """``InklingDecoder.decode_block``'s features read the input of each visit in
    ``FEATURE_VISITS`` as the previous visit's output (``block_states``): the visits must exist,
    and none may restart a core pass (whose input is the prelude's output)."""
    if max(FEATURE_VISITS) >= config.num_visits:
        raise ValueError(
            f"feature visits {FEATURE_VISITS} need more than {config.num_visits} visits"
        )
    restarts = {v for v, layer, p in config.visits() if layer == config.loop_start and p}
    if restarts & set(FEATURE_VISITS):
        raise ValueError(f"feature visits {FEATURE_VISITS} must not restart a core pass")


@dataclass
class StepRunners:
    """What one decoder step over a fixed token count launches and writes: the visit, message
    and head runners, the message gates whose buffers they share, and the per-visit states
    (bf16 ``(visits + 1, tokens, hidden)``: [0] the tokens' normalized embedding, [v + 1] visit
    v's output, which later block residuals read)."""

    visit: InklingVisitMegakernel
    msg: InklingMsgMegakernel | None
    head: InklingHeadMegakernel
    gates: MessageGates
    states: torch.Tensor


class InklingDecoder:
    """The batch-one decode step of ``weights`` as megakernel launches only: ``ref.hidden_states``
    and ``ref.logits_of`` of one token at a device position, ``start=None``. With
    ``block_tokens``, ``decode_block`` runs the same step over that many consecutive tokens
    (``multi_kernel``; the speculative-decoding verify block and a chunked prefill), with
    runners of its own sharing the layers' kernel-form arguments and gate weights. Calls must
    run one at a time in stream order (they share the runners' state and the step buffers).
    For the block runner, ``tcgen05=None`` auto-selects native experts per eligible visit,
    ``False`` disables them, and ``True`` additionally rejects unsupported targets (see
    ``InklingVisitMegakernel``). The one-token step never uses native experts."""

    def __init__(
        self,
        weights: InklingWeights,
        device="cuda",
        block_tokens: int | None = None,
        *,
        tcgen05: bool | None = None,
    ):
        if block_tokens is not None:
            check_block_tokens(block_tokens)
        config = weights.config
        blocks = config.block_layers
        # A pass's messages read two states (the core's second block input and its output), and
        # the final block residual reads every block: the kernels' layout.
        if config.loop_start % blocks or config.loop_layers != 2 * blocks:
            raise ValueError("the core must start a block and span exactly two blocks")
        if config.num_layers > blocks * MAX_BLOCKS:
            raise ValueError(f"the kernels' block residuals read at most {MAX_BLOCKS} blocks")
        self.weights, self.config = weights, config
        hidden = config.hidden_size

        def zeros(*shape) -> torch.Tensor:
            return torch.zeros(shape, device=device, dtype=torch.bfloat16)

        def runners(
            tokens: int,
            gates: MessageGates,
            args: dict | None = None,
            *,
            use_tc: bool | None = None,
        ) -> StepRunners:
            return StepRunners(
                InklingVisitMegakernel(
                    config,
                    weights.layers,
                    device=device,
                    tokens=tokens,
                    args=args,
                    tcgen05=use_tc,
                ),
                InklingMsgMegakernel(config, gates, device) if tokens == 1 else None,
                InklingHeadMegakernel(weights, device=device, tokens=tokens),
                gates,
                zeros(config.num_visits + 1, tokens, hidden),
            )

        core = weights.layers[config.loop_start : config.loop_end]
        self.token_runners = runners(1, MessageGates(core, weights.message_queries))
        self.block_tokens = block_tokens
        if block_tokens is not None:
            gates, args = self.token_runners.gates, self.token_runners.visit.args
            self.block_runners = runners(
                block_tokens, gates.for_tokens(block_tokens), args, use_tc=tcgen05
            )
            self.block_features = zeros(block_tokens, len(FEATURE_VISITS) + 1, hidden)

    def kernels(self, block: bool = False) -> list[tuple]:
        """The compile calls ``(compile_fn, *args)`` of ``__call__`` or, with ``block``,
        of ``decode_block`` (``attn_gym.warpdrive.cache.precompile_calls``' items):
        the visit kinds ``step`` launches, the messages between core passes, the head."""
        if block and self.block_tokens is None:
            raise ValueError("this decoder was built without block_tokens")
        runners = self.block_runners if block else self.token_runners
        config, layers = self.config, self.weights.layers
        # Core passes after the first read message gates (``step``).
        visits = dict.fromkeys(
            runners.visit.launch_of(layers[layer], layer, config.is_loop(layer) and p > 0).op
            for _, layer, p in config.visits()
        )
        calls = [(compile_visit_kernel, op, runners.visit.gpu_arch) for op in visits]
        if config.num_passes > 1 and runners.msg is not None:
            calls.append((compile_msg_kernel, runners.msg.launch.op, runners.msg.gpu_arch))
        head = runners.head.launch.op
        return calls + [(compile_head_kernel, head, runners.head.gpu_arch, head.final_norm)]

    def __call__(
        self, token: torch.Tensor, pos: torch.Tensor, cache: InklingCache
    ) -> torch.Tensor:
        """One decode step of the one-element int64 ``token`` at the one-element device
        position ``pos`` (int32 avoids a cast); writes the caches there and returns fp32 logits
        ``(vocab,)`` (a buffer the next step overwrites). Syncs nothing, so ``pos`` is not
        checked: the caller keeps ``0 <= pos < cache.max_len``."""
        return self.step(self.token_runners, token.reshape(1), pos, cache)

    def decode_block(
        self, tokens: torch.Tensor, pos: torch.Tensor, cache: InklingCache, features=False
    ):
        """The step over ``block_tokens`` consecutive int64 ``tokens`` at positions ``pos ..
        pos + block_tokens - 1`` (``pos`` a one-element device position): writes the caches
        there and returns fp32 logits ``(block_tokens, vocab)``, token t's at row t (a buffer
        the next call overwrites), as ``ref.forward_tokens(..., all_logits=True)`` with
        ``start=None``. Syncs nothing: the caller keeps ``0 <= pos`` and ``pos +
        block_tokens <= cache.max_len``. With ``features``, returns ``(logits, features)``:
        bf16 ``(block_tokens, 4, hidden)`` of each token's inputs to visits ``FEATURE_VISITS``
        and its final normalized state (the DSpark drafter's target features; a buffer the
        next call overwrites), which needs ``check_feature_visits``' model shape."""
        if self.block_tokens is None:
            raise ValueError("this decoder was built without block_tokens")
        if features:
            check_feature_visits(self.config)
        tokens = tokens.reshape(-1)
        if tokens.numel() != self.block_tokens:
            raise ValueError(f"need {self.block_tokens} tokens, got {tokens.numel()}")
        runners = self.block_runners
        logits = self.step(runners, tokens, pos, cache)
        if not features:
            return logits
        taps = [runners.states[visit] for visit in FEATURE_VISITS]
        torch.stack([*taps, runners.head.normed], dim=1, out=self.block_features)
        return logits, self.block_features

    def step(
        self, runners: StepRunners, tokens: torch.Tensor, pos: torch.Tensor, cache: InklingCache
    ) -> torch.Tensor:
        """The launches of one step of ``tokens`` (as many as ``runners`` take) on
        ``runners``; the head's logits."""
        config, weights = self.config, self.weights
        positions = device_position(pos)
        embed = EmbedArgs(weights.embed, weights.embed_norm, tokens)
        h = runners.states[0]
        blocks: list[torch.Tensor] = []
        pre_loop = None  # the prelude's output and blocks, where every core pass restarts
        msg_states = None  # multi-token: (block, partial) folded into each message visit
        for visit, layer, p in config.visits():
            gates = None
            if config.is_loop(layer):
                core = layer - config.loop_start
                if core == 0 and p == 0:
                    pre_loop = (h, blocks)
                elif core == 0:
                    # The finished pass's messages: its core's second block input and output.
                    (block,) = blocks[len(pre_loop[1]) + 1 :]
                    if runners.msg is not None:
                        runners.msg(block, h)
                    else:
                        msg_states = (block, h)
                    h, blocks = pre_loop
                if p > 0:
                    gates = (
                        runners.gates.layer(core)
                        if msg_states is None
                        else runners.gates.layer(core, *msg_states)
                    )
            out = runners.states[visit + 1]
            runners.visit(
                weights.layers[layer], layer, visit, h, blocks, cache, positions, out, gates,
                embed if visit == 0 else None,
            )  # fmt: skip
            if layer % config.block_layers == 0:  # h completes a block
                blocks = blocks + [h]
            h = out
        return runners.head(blocks, h)
