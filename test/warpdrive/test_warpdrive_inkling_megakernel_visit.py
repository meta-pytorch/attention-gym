"""The Inkling 2 Mini visit launch (``inkling_megakernel.megakernel.InklingVisitMegakernel``) on
random weights at the real shapes, streaming quantized experts as the checkpoint stores them
(``quant.QuantExperts``): its attention half against ``ref.attention_block`` with ``start=None``
(for sliding and full layers; the cache and ring rows it writes), its MLP half against
``ref.mlp_block`` on the launch's own post-attention residual and the experts' bf16 block values,
a core visit after the first pass through its message gates, and a CUDA graph replay with compile
reuse across positions. The helpers here are shared with the decoder and multi-token tests."""

import dataclasses

import pytest
import torch
import torch.nn.functional as F

pytest.importorskip("cutlass.cute")

from attn_gym.testing.kda import assert_relative_rms_within
from attn_gym.warpdrive.examples.inkling_megakernel import quant, ref
from attn_gym.warpdrive.examples.inkling_megakernel.act_quant import ActivationQuant
from attn_gym.warpdrive.examples.inkling_megakernel.common import GATE_SPLITS, GATES, MLP_GATE
from attn_gym.warpdrive.examples.inkling_megakernel.fast import FAST
from attn_gym.warpdrive.examples.inkling_megakernel.megakernel import (
    GateArgs,
    InklingMsgMegakernel,
    InklingVisitMegakernel,
    MessageGates,
)
from attn_gym.warpdrive.examples.inkling_megakernel.visit_kernel import compile_visit_kernel
from attn_gym.warpdrive.examples.megakernel.formats import MXFP8, NVFP4
from attn_gym.warpdrive.examples.megakernel.launch import Launch

pytestmark = pytest.mark.usefixtures(
    "requires_sm100_or_sm121", "fp32_bf16_matmul_reductions", "release_cuda_memory"
)

CONFIG = ref.InklingConfig()
# The residual differs from the oracle mainly through the flash merge: the oracle rounds the
# softmax probabilities to bf16 before the value sum, the kernel sums unrounded ones. The
# attention output then differs by an ulp in many elements, which o_proj spreads into bf16
# rounding flips of about half the outputs on the checkpoint (max 7 ulps, median <= 0.25, in
# ``ulps`` of the post-attention output; against an oracle with fp32 probabilities: max 2).
MAX_ULPS, MAX_MEDIAN_ULPS = 8.0, 0.5
# The k/v ring rows hold raw projections, whose fp32 order can flip a bf16 rounding; the
# convolution, clip and norm can carry such a flip of a large element into a few ulps of a
# smaller cache element (3 at the checkpoint's visit 8: a raw v element 0.54 moved its
# normalized cache element 0.9 by 3 ulps).
RING_ULPS, CACHE_ULPS = 1.0, 3.0
# The MLP half is checked in two parts on the launch's own residual. Its activations (the
# gate/up rows' bf16 SwiGLU times the routing weight) differ from the oracle's only through fp32
# summation order and the kernel's transcendental functions, which can flip a bf16 rounding of
# a gate/up output or an activation: in ``ulps`` of the expected activations, at most 2 in at
# most 0.6% of the elements on random weights and the checkpoint's visits. The rest (each
# activation row quantized with its own amax, the down rows, their fp32 sum, the post-MLP
# convolution and residual) is checked against the oracle on the launch's own activations: a
# flipped activation that is its row's amax rescales every down output of its slot (all of a
# visit's outputs moved, up to 8 ulps, in a message visit checked end to end). Measured at most
# 0.5 ulps of a bf16 value at the output's RMS, in at most 0.05% of the outputs.
MLP_ULPS, MLP_MAX_CHANGED = 2.0, 0.01
ACT_ULPS, ACT_MAX_CHANGED = 3.0, 0.02


def random_attention(config: ref.InklingConfig, layer: int, gen) -> dict:
    """Attention weights of ``layer`` (full or sliding, with or without a block-residual query)
    at ``config``'s shapes, scaled so q clips sometimes, scores and biases spread over a few
    units and outputs have unit scale."""
    h, heads, kv, d = config.hidden_size, config.num_q_heads, config.kv_dim, config.head_dim
    kernel, rel = config.conv_kernel, config.d_rel

    def randn(*shape, scale=1.0):
        return torch.randn(*shape, device=gen.device, generator=gen) * scale

    def weight(rows, cols, scale=1.0):
        return randn(rows, cols, scale=scale * cols**-0.5).bfloat16()

    def norm():
        return (1 + randn(h, scale=0.1)).bfloat16()

    fields = {
        "wq": weight(heads * d, h),
        "wk": weight(kv, h, 0.5),
        "wv": weight(kv, h),
        "wo": weight(h, heads * d),
        "wgate": weight(heads * d, h, 2.0),
        "wrel": weight(heads * rel, h),
        "wsink": weight(heads, h, 2.0),
        "q_scale": (1 + 2 * torch.rand(heads, d, device=gen.device, generator=gen)).bfloat16(),
        "rel_scale": (1 + randn(heads, rel, scale=0.2)).bfloat16(),
        "rel_proj": randn(rel, config.rel_extent, scale=0.5).bfloat16(),
        "attn_conv": randn(h, kernel, scale=0.3),
    }
    if layer > 0:
        queries = 3 if config.is_full(layer) else 1
        fields["attn_query"] = randn(queries, h)
    if config.is_full(layer):
        fields.update(
            q_norm=norm(),
            k_norm=norm(),
            v_norm=norm(),
            k_static=randn(kernel, kv, scale=0.3).bfloat16(),
            v_static=randn(kernel, kv, scale=0.3).bfloat16(),
            k_dynamic=weight(config.num_kv_heads * kernel, h, 0.3),
            v_dynamic=weight(config.num_kv_heads * kernel, h, 0.3),
        )
    else:
        fields.update(
            input_norm=norm(),
            k_conv=randn(kv, kernel, scale=0.3),
            v_conv=randn(kv, kernel, scale=0.3),
        )
    return fields


def activation_format(layer: int) -> str:
    """The activation quantization Inkling 2 Mini declares for ``layer``'s experts."""
    return NVFP4 if layer < 20 else MXFP8


def random_mlp(config: ref.InklingConfig, gen, activation: str = NVFP4) -> dict:
    """MLP weights at ``config``'s shapes, scaled like a trained layer's (unit gate/up and down
    outputs), with declared numerics quantizing the experts' inputs to ``activation``
    (``ref.ExpertQuant``; bf16 weights without global scales)."""
    h, width, experts = config.hidden_size, config.moe_intermediate_size, config.num_experts
    numerics = ref.ExpertQuant(ActivationQuant(activation))

    def randn(*shape, scale=1.0):
        return torch.randn(*shape, device=gen.device, generator=gen) * scale

    return {
        "mlp_conv": randn(h, config.conv_kernel, scale=0.3),
        "post_norm": (1 + randn(h, scale=0.1)).bfloat16(),
        "mlp_query": randn(h),
        "router": randn(experts, h, scale=h**-0.5).bfloat16().float(),  # bf16-exact, as Inkling's
        "router_bias": randn(experts, scale=0.05),
        "w13": randn(experts, 2 * width, h, scale=h**-0.5).bfloat16(),
        "w2": randn(experts, h, width, scale=width**-0.5).bfloat16(),
        "w13_quant": numerics,
        "w2_quant": numerics,
    }


def random_layer(config: ref.InklingConfig, layer: int, seed: int) -> ref.LayerWeights:
    """Both halves' random weights of ``layer`` (no message gates)."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    attention = random_attention(config, layer, gen)
    return ref.LayerWeights(**attention, **random_mlp(config, gen, activation_format(layer)))


def random_cache(config: ref.InklingConfig, visits: int, max_len: int, seed: int):
    """A cache of ``visits`` visits with random keys, values and rings everywhere: rows at and
    past the position must be masked, ring rows before position 0 read as zeros."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    kv, d = config.num_kv_heads, config.head_dim

    def randn(*shape, scale=1.0):
        return (torch.randn(*shape, device="cuda", generator=gen) * scale).bfloat16()

    ring = ref.CONV_RING
    return ref.InklingCache(
        k=randn(visits, kv, max_len, d, scale=0.7),
        v=randn(visits, kv, max_len, d),
        conv_k=randn(visits, ring, config.kv_dim, scale=0.5),
        conv_v=randn(visits, ring, config.kv_dim),
        conv_attn=randn(visits, ring, config.hidden_size),
        conv_mlp=randn(visits, ring, config.hidden_size),
    )


def random_inputs(config: ref.InklingConfig, blocks: int, seed: int, *, tokens: int = 1):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    h = config.hidden_size
    states = [
        torch.randn(tokens, h, device="cuda", generator=gen).bfloat16() for _ in range(blocks + 1)
    ]
    return states[-1], states[:-1]


def ulps(out: torch.Tensor, expected: torch.Tensor) -> torch.Tensor:
    """|out - expected| in bf16 ulps of each expected element, at least the ulp of a value at
    the expected tensor's RMS (an element that cancelled to near zero keeps its inputs' scale)."""
    expected = expected.float()
    rms = expected.square().mean().sqrt()
    exponent = torch.floor(torch.log2(expected.abs().clamp(min=rms.item())))
    return (out.float() - expected).abs() / 2.0 ** (exponent - 7)


def scale_ulps(out: torch.Tensor, expected: torch.Tensor) -> torch.Tensor:
    """|out - expected| in ulps of a bf16 value at the expected tensor's RMS."""
    rms = expected.float().square().mean().sqrt()
    return (out.float() - expected.float()).abs() / 2.0 ** (torch.floor(torch.log2(rms)) - 7)


def clone(cache: ref.InklingCache) -> ref.InklingCache:
    return ref.InklingCache(**{k: v.clone() for k, v in vars(cache).items()})


def restore(cache: ref.InklingCache, initial: ref.InklingCache):
    """Copy ``initial``'s contents into ``cache``'s buffers."""
    for name, tensor in vars(cache).items():
        tensor.copy_(getattr(initial, name))


def assert_caches_equal(cache: ref.InklingCache, expected: ref.InklingCache, *context):
    for name, tensor in vars(cache).items():
        assert torch.equal(tensor, getattr(expected, name)), (*context, name)


def capture(fn):
    """``(graph, result)``: a CUDA graph of one call of ``fn`` and that call's result, after a
    warm-up call on the capture stream."""
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        fn()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            result = fn()
    torch.cuda.current_stream().wait_stream(stream)
    return graph, result


def check_activations(runner, config, w, x, experts, weights):
    """Check the gate/up rows' bf16 SwiGLU on the given MLP inputs. Return the launch's own
    activation rows for the independent down-projection check: a single flipped activation can
    rescale its whole quantized row."""
    routed, acts = ref.declared_activations(config, w, x, experts, weights)
    mine = runner.activations()
    errors = ulps(mine, acts)
    changed = (errors > 0).float().mean()
    assert errors.max() <= ACT_ULPS and changed <= ACT_MAX_CHANGED, (errors.max(), changed)
    return routed, mine


def check_visit(
    runner,
    w,
    layer,
    visit,
    h,
    blocks,
    cache,
    pos: int,
    *,
    launch_w,
    messages=None,
    gates=None,
    cache_ulps: float = CACHE_ULPS,
):
    """One launch against the oracle on a copy of ``cache``. Attention: ``ref.attention_block``
    (``start=None``) on the consecutive tokens in ``h``: the residual and the attention ring
    rows within ``MAX_ULPS``, the k/v cache and ring rows within theirs, every other row
    untouched. MLP, on the launch's own residual: the oracle's experts (and union size for a
    block), the activations within ``ACT_ULPS`` (``ref.declared_activations``), and the output
    and new MLP ring rows within ``MLP_ULPS`` of ``ref.mlp_block`` on the launch's activations,
    every other ring row untouched. A visit with ``messages`` (the oracle's ``(tokens, 4,
    hidden)``) launches with the matching ``gates`` (``megakernel.GateArgs``). The runner
    launches ``launch_w``: quantized experts whose bf16 block values ``w`` holds."""
    config, tokens = runner.config, h.shape[0]
    positions = torch.arange(pos, pos + tokens, device=h.device)
    theirs = clone(cache)
    expected, mlp_blocks = ref.attention_block(
        config, w, layer, visit, h, blocks, messages, theirs, positions, None, FAST
    )
    out = runner(launch_w, layer, visit, h, blocks, cache, positions[:1], gates=gates)
    residual = runner.residual()
    if tokens == 1:  # The one-token launch returns vectors; the oracle always has a token axis.
        out, residual = out[None], residual[None]
    assert out.shape == residual.shape == h.shape
    boundary = layer % config.block_layers == 0
    attn_out = expected if boundary else expected - h.float()
    actual_attn = residual - expected + attn_out
    errors = ulps(actual_attn, attn_out)
    # The flash merge need not round every softmax probability as the oracle does.
    assert_relative_rms_within(actual_attn, attn_out, "visit attention", max_eps=2)
    rows = torch.zeros(cache.max_len, dtype=torch.bool, device=h.device)
    rows[pos : pos + tokens] = True
    for name in ("k", "v"):
        mine, ref_rows = getattr(cache, name)[visit], getattr(theirs, name)[visit]
        assert ulps(mine[:, rows], ref_rows[:, rows]).max() <= cache_ulps, name
        assert torch.equal(mine[:, ~rows], ref_rows[:, ~rows]), name
    slots = torch.zeros(ref.CONV_RING, dtype=torch.bool, device=h.device)
    slots[positions % ref.CONV_RING] = True
    for name in ("conv_k", "conv_v", "conv_attn"):
        mine, ref_ring = getattr(cache, name)[visit], getattr(theirs, name)[visit]
        assert torch.equal(mine[~slots], ref_ring[~slots]), name
        budget = MAX_ULPS if name == "conv_attn" else RING_ULPS
        assert ulps(mine[slots], ref_ring[slots]).max() <= budget, name
    assert errors.max() <= MAX_ULPS and errors.median() <= MAX_MEDIAN_ULPS, (
        errors.max(),
        errors.median(),
    )

    message = None if messages is None else messages[:, MLP_GATE]
    x = ref.block_residual(w.mlp_query[None], mlp_blocks, residual)[:, 0]
    if message is not None:
        attn_streams = ref.block_residual(w.attn_query, blocks, h).expand(-1, MLP_GATE, -1)
        streams = torch.cat((attn_streams, x[:, None]), dim=1)
        gated = check_gates(
            config, runner.launch_of(launch_w, layer, True), w, streams, messages, gates
        )
        x = ref.message_gate(w.gates[MLP_GATE], x, message, config.rms_eps)
    x = ref.rms_norm(x, w.post_norm, config.rms_eps).to(torch.bfloat16)
    experts, weights = ref.route(config, w, x)
    selected = runner.routed_experts(launch_w)
    if tokens == 1:
        selected = selected[None]
    else:
        assert runner.union_size().item() == experts.unique().numel()
    assert torch.equal(selected, experts.sort(dim=-1).values)
    if message is not None:
        # A down-projection rounding flip can move the whole gated stream. Isolate the
        # activation check from it, including the routing weights that multiply the SwiGLU.
        x = ref.rms_norm(gated[:, MLP_GATE], w.post_norm, config.rms_eps).to(torch.bfloat16)
        experts, weights = ref.route(config, w, x)
    routed, mine = check_activations(runner, config, w, x, experts, weights)

    def experts_on_launch_activations(config, w, x, experts, weights):
        return ref.declared_down(w, x, routed, mine)

    kernels = dataclasses.replace(ref.REFERENCE, experts=experts_on_launch_activations)
    expected = ref.mlp_block(
        config, w, visit, residual, mlp_blocks, message, theirs, positions, kernels
    )
    out_errors = scale_ulps(out, expected)
    changed = (out_errors > 0).float().mean()
    assert out_errors.max() <= MLP_ULPS and changed <= MLP_MAX_CHANGED, (out_errors.max(), changed)
    ring, ref_ring = cache.conv_mlp[visit], theirs.conv_mlp[visit]
    assert torch.equal(ring[~slots], ref_ring[~slots])
    assert scale_ulps(ring[slots], ref_ring[slots]).max() <= MLP_ULPS


# MXFP8 scale bytes giving weights of a trained layer's scale (the checkpoint's are 113 .. 118).
MX_SCALES = (110, 118)


def with_quantized_experts(
    w: ref.LayerWeights, fmt: str, seed: int, *, unsigned_nvfp4: bool = False
) -> tuple[ref.LayerWeights, ref.LayerWeights]:
    """Return ``w`` with random checkpoint-format experts and its dense bf16-block oracle.

    Both use ``fmt`` activation quantization and, for NVFP4, the checkpoint's global scales.
    Sample all finite codes and NVFP4 scale bytes; ``unsigned_nvfp4`` clears their sign bit
    for the native block-scaled MMA.
    """
    w13, w2 = (
        quant.QuantExperts.from_checkpoint(
            *quant.random_checkpoint_experts(fmt, *weight.shape, seed + i, MX_SCALES)
        )
        for i, weight in enumerate((w.w13, w.w2))
    )
    if unsigned_nvfp4 and fmt == NVFP4:
        for matrix in (w13, w2):
            matrix.scale.bitwise_and_(0x7F)
    numerics = [ref.ExpertQuant(ActivationQuant(fmt), q.amax, q.denominator) for q in (w13, w2)]
    quantized = dataclasses.replace(w, w13=w13, w2=w2, w13_quant=numerics[0], w2_quant=numerics[1])
    return quantized, quant.dense_layer(quantized)


def random_core_layer(
    config: ref.InklingConfig, layer: int, seed: int, *, device: torch.device | str = "cuda"
) -> ref.LayerWeights:
    """A core layer at ``config``'s shapes: the visit tests' random weights and four message
    gates whose down projections give unit-scale ``h`` and whose forget and gain projections
    spread ``tanh`` over its range."""
    gen = torch.Generator(device=device).manual_seed(seed)
    h, rank = config.hidden_size, config.gate_rank

    def randn(*shape, scale=1.0):
        return torch.randn(*shape, device=gen.device, generator=gen) * scale

    gates = tuple(
        ref.MessageGate(
            down=randn(rank, 2 * h, scale=(2 * h) ** -0.5).bfloat16(),
            forget=randn(h, rank, scale=rank**-0.5).bfloat16().float(),  # bf16-exact, as Inkling's
            gain=randn(h, rank, scale=rank**-0.5).bfloat16().float(),
        )
        for _ in range(4)
    )
    attention = random_attention(config, layer, torch.Generator(device=device).manual_seed(seed))
    gen = torch.Generator(device=device).manual_seed(seed)
    mlp = random_mlp(config, gen, activation_format(layer))
    return ref.LayerWeights(**attention, **mlp, gates=gates)


def random_pass(config: ref.InklingConfig, layers: int, seed: int, *, tokens: int = 1):
    """``(queries, in12, out17)``: message queries of ``layers`` core layers and the previous
    pass's two states."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    h = config.hidden_size
    queries = torch.randn(layers, 4, h, device="cuda", generator=gen)
    states = [
        (torch.randn(tokens, h, device="cuda", generator=gen) * 3).bfloat16() for _ in range(2)
    ]
    return queries, *states


def oracle_messages(queries, block, partial):
    """``ref.hidden_states``' messages: (layers, tokens, 4, hidden) fp32."""
    return torch.stack([ref.block_residual(q, [block], partial) for q in queries])


def block_gate_streams(launch: Launch, normalized: torch.Tensor) -> torch.Tensor:
    """Check the block's bf16 gate inputs before projecting them. FP32 reductions can put a
    normalized stream on either side of a bf16 midpoint, changing a near-cancelling dot by
    more than one output ulp. The block publishes the operands it actually projected in xin."""
    tokens, _, hidden = normalized.shape
    xin = launch.scratch.narrow(0, launch.offsets["xin"], launch.op.scratch_shapes["xin"])
    rows = xin.view(torch.bfloat16).view(-1, tokens, hidden)
    queries = launch.op.queries  # one shared attention stream or separate q, k, v, then MLP
    attn = rows[:queries].expand(MLP_GATE, -1, -1)
    streams = torch.cat((attn, rows[queries : queries + 1])).transpose(0, 1)
    # Apply the fp32 stream tolerance before rounding, not to the projection result.
    tol = 1e-5 * (1 + normalized.abs())
    lo, hi = (normalized - tol).bfloat16(), (normalized + tol).bfloat16()
    assert ((lo <= streams) & (streams <= hi)).all()
    return streams


def check_gates(
    config: ref.InklingConfig,
    launch: Launch,
    w: ref.LayerWeights,
    streams: torch.Tensor,
    messages: torch.Tensor,
    gates: GateArgs,
) -> torch.Tensor:
    """Check and return the launch's gated streams (tokens, gates, hidden). Allow one bf16
    ulp in the down projection: one token uses the oracle end to end; a block projects its
    checked stream rows and messages. Conditioned on that projection the gate must match in fp32.
    """
    tokens, _, hidden = streams.shape
    rank = config.gate_rank
    h_part = launch.values("h_part").view(tokens, -1, GATE_SPLITS, GATES, rank)
    halves = h_part[:, :, 0]
    for k in range(1, GATE_SPLITS):  # each half in the kernel's summation order
        halves = halves + h_part[:, :, k]
    mhalf = halves[:, 1] if tokens > 1 else gates.mhalf.view(tokens, GATES, rank)
    mine = (halves[:, 0] + mhalf).bfloat16().float()
    gated = launch.values("gated").view(tokens, GATES, hidden)
    normalized = ref.rms_norm(streams, None, config.rms_eps)
    projection_messages = messages
    if tokens > 1:
        normalized = block_gate_streams(launch, normalized)
        folded = (
            launch.scratch.narrow(
                0, launch.offsets["msg_raw"], launch.op.scratch_shapes["msg_raw"]
            )
            .view(torch.float32)
            .view(GATES, tokens, hidden)
            .transpose(0, 1)
        )
        torch.testing.assert_close(folded, messages, rtol=1e-5, atol=1e-5)
        projection_messages = folded
    inputs = torch.cat((normalized, ref.rms_norm(projection_messages, None, config.rms_eps)), -1)
    for s, gate in enumerate(w.gates):
        x, m = streams[:, s], messages[:, s]
        expected = F.linear(inputs[:, s].bfloat16(), gate.down).float()
        ulp = 2.0 ** (torch.floor(torch.log2(expected.abs())) - 7)
        assert ((mine[:, s] - expected).abs() <= ulp).all(), s
        forget, gain = (F.linear(mine[:, s], weight).tanh() for weight in (gate.forget, gate.gain))
        torch.testing.assert_close(gated[:, s], (1 - forget) * x + gain * m, rtol=1e-5, atol=1e-5)
    return gated


# (layer, blocks, positions): a sliding NVFP4 layer inside a block at position 0 (only the new
# token and the sink), across a KV block edge and past the sliding window (1100 keys: only the
# last 1024 are read); a full MXFP8 block-boundary layer reading 4 blocks, also past
# ``log_scaling_floor``, where queries and relative states scale up.
CASES = [(1, 1, (0, 64, 1100)), (23, 4, (130, 9000))]


@pytest.mark.parametrize("layer,blocks,positions", CASES)
@torch.no_grad()
def test_visit_random_weights(layer, blocks, positions):
    """Several launches through one runner (the epoch advances), each within ``check_visit``'s
    budgets of the oracle on the experts' block values."""
    w = random_layer(CONFIG, layer, seed=layer)
    quantized, dense = with_quantized_experts(w, activation_format(layer), seed=10)
    runner = InklingVisitMegakernel(CONFIG, (quantized,))
    cache = random_cache(CONFIG, visits=2, max_len=9024, seed=layer)
    for case, pos in enumerate(positions):
        h, states = random_inputs(CONFIG, blocks, seed=100 * layer + case)
        check_visit(runner, dense, layer, 1, h, states, cache, pos, launch_w=quantized)


@torch.no_grad()
def test_quantized_launch_equals_block_value_launch():
    """Streaming NVFP4 experts as stored, every launch output (visit output, post-attention
    residual, routing, cache and ring rows) equals the same launch on the experts' bf16 block
    values bit for bit: ``quant_gemv`` decodes to the block values and accumulates in the bf16
    GEMV's order."""
    quantized, dense = with_quantized_experts(random_layer(CONFIG, 1, seed=1), NVFP4, seed=10)
    cache = random_cache(CONFIG, visits=1, max_len=1152, seed=1)
    h, states = random_inputs(CONFIG, 1, seed=2)
    results = []
    for w in (quantized, dense):
        runner, mine = InklingVisitMegakernel(CONFIG, (w,)), clone(cache)
        out = runner(w, 1, 0, h, states, mine, torch.tensor([1100], device="cuda")).clone()
        results.append((out, runner.residual().clone(), runner.routed_experts(w), mine))
    (out, residual, experts, mine), (out_d, residual_d, experts_d, theirs) = results
    assert torch.equal(out.view(torch.int16), out_d.view(torch.int16))
    assert torch.equal(residual.view(torch.int32), residual_d.view(torch.int32))
    assert torch.equal(experts, experts_d)
    assert_caches_equal(mine, theirs)


@torch.no_grad()
def test_message_visit_random_weights():
    """A full core visit after the first pass: the message launch (messages against
    ``ref.block_residual``), then the visit launch (q, k, v gates on the attention's inputs, the
    MLP gate on the MLP's) within the plain visits' budgets of the oracle with its messages, and
    the gates themselves against ``ref.message_gate``."""
    config, layer, blocks = CONFIG, 11, 2
    w = random_core_layer(config, layer, seed=layer)
    quantized, dense = with_quantized_experts(w, NVFP4, seed=20)
    queries, block, partial = random_pass(config, 1, seed=layer)
    # The scalar message path accepts contiguous state views at bf16 alignment.
    block = F.pad(block, (1, 0))[:, 1:]
    assert block.is_contiguous() and block.data_ptr() % 16 == block.element_size()
    gates = MessageGates((quantized,), queries)
    InklingMsgMegakernel(config, gates)(block, partial)
    messages = oracle_messages(queries, block, partial)[0]  # (1, 4, hidden)
    torch.testing.assert_close(gates.messages.view_as(messages), messages, atol=1e-5, rtol=1e-5)
    runner = InklingVisitMegakernel(config, (quantized,))
    cache = random_cache(config, visits=2, max_len=1152, seed=layer)
    for case, pos in enumerate((3, 1100)):
        h, states = random_inputs(config, blocks, seed=100 * layer + case)
        check_visit(
            runner,
            dense,
            layer,
            1,
            h,
            states,
            cache,
            pos,
            launch_w=quantized,
            messages=messages,
            gates=gates.layer(0),
        )


@torch.no_grad()
def test_graph_replay_and_compile_reuse():
    """The launch replays bit-identically to eager launches inside a CUDA graph, at device
    positions that change the KV splits, and positions, block counts and cache capacities are
    runtime values: varying them compiles nothing."""
    w, _ = with_quantized_experts(random_layer(CONFIG, 1, seed=1), NVFP4, seed=10)
    runner = InklingVisitMegakernel(CONFIG, (w,))
    cache = random_cache(CONFIG, visits=1, max_len=1152, seed=1)
    initial = clone(cache)
    h, states = random_inputs(CONFIG, 1, seed=2)
    positions = torch.tensor([1030], device="cuda")
    out = torch.empty(CONFIG.hidden_size, device="cuda", dtype=torch.bfloat16)
    runner(w, 1, 0, h, states, cache, positions, out)
    entries = compile_visit_kernel.cache_info().currsize

    graph, _ = capture(lambda: runner(w, 1, 0, h, states, cache, positions, out))
    for pos in (1030, 70):
        positions.fill_(pos)
        expected_cache = clone(initial)
        expected = runner(w, 1, 0, h, states, expected_cache, positions).clone()
        expected_residual = runner.residual().clone()
        restore(cache, initial)
        out.zero_()
        graph.replay()
        assert torch.equal(out, expected), pos
        assert torch.equal(runner.residual(), expected_residual), pos
        assert_caches_equal(cache, expected_cache, pos)

    before = compile_visit_kernel.cache_info()
    other = random_cache(CONFIG, visits=1, max_len=2048, seed=3)
    for pos, blocks, target in [(0, 0, cache), (64, 4, cache), (2000, 2, other)]:
        positions.fill_(pos)
        h, states = random_inputs(CONFIG, blocks, seed=pos)
        runner(w, 1, 0, h, states, target, positions)
    info = compile_visit_kernel.cache_info()
    assert info.currsize == entries
    assert info.misses == before.misses
    assert info.hits + info.misses == before.hits + before.misses + 3  # one per eager launch
