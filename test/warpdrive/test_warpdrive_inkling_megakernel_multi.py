"""The multi-token Inkling 2 Mini visit launch (``inkling_megakernel.multi_kernel``, a runner
with ``tokens`` > 1) on quantized experts against the oracle over a block of consecutive tokens:
its attention half against ``ref.attention_block`` (``start=None``; causal inside the block, the
block's new keys crossing a 64-key block and the sliding window, convolutions reaching back into
the block and the rings), its MLP half against ``ref.mlp_block`` on the launch's own residual
(each token's routing, the union of their experts), with message gates, and stale cache rows it
must ignore; and the multi-token message launch. Both expert engines are checked at 4 and 8
tokens; native block-scaled MMA is also checked at 2."""

import pytest
import torch

pytest.importorskip("cutlass.cute")

from test_warpdrive_inkling_megakernel_visit import (
    CACHE_ULPS,
    CONFIG,
    activation_format,
    check_visit,
    clone,
    oracle_messages,
    random_cache,
    random_core_layer,
    random_inputs,
    random_layer,
    random_pass,
    ulps,
    with_quantized_experts,
)

from attn_gym.warpdrive.examples.inkling_megakernel import quant, ref
from attn_gym.warpdrive.examples.inkling_megakernel.dynamic_moe import (
    InklingDynamicTcVisitKernel,
)
from attn_gym.warpdrive.examples.inkling_megakernel.fast import FAST
from attn_gym.warpdrive.examples.inkling_megakernel.megakernel import (
    InklingMsgMegakernel,
    InklingVisitMegakernel,
    MessageGates,
)
from attn_gym.warpdrive.examples.inkling_megakernel.multi_kernel import (
    InklingMultiQuantVisitKernel,
)
from attn_gym.warpdrive.examples.inkling_megakernel.multi_tc_kernel import (
    InklingMultiTcVisitKernel,
)
from attn_gym.warpdrive.examples.megakernel.formats import NVFP4

pytestmark = pytest.mark.usefixtures(
    "requires_sm100_or_sm121", "fp32_bf16_matmul_reductions", "release_cuda_memory"
)


# (tokens, layer, blocks, positions, checked): a sliding NVFP4 layer at the chat's default block of 4
# tokens from position 0 (convolutions and keys only inside the block), across a 64-key block
# edge and past the sliding window; a full MXFP8 block-boundary layer at 8 tokens (two 16-row MMA
# tiles of query rows, o_proj split in quarters) reading 4 blocks, also past
# ``log_scaling_floor`` (each token's own log scale). Positions 200, 448, 1001 and 1200 put
# the newest split at 4, 7, 16 and 10: partial and complete groups of four in the merge.
CASES = [
    (4, 1, 1, (0, 60, 200, 1001, 1100), True),
    (4, 23, 4, (130, 8990), True),
    (8, 23, 4, (130, 200, 448, 1001, 1200, 8990), False),
]


@pytest.mark.parametrize(
    "native,tokens,layer,blocks,positions,checked",
    [(native, *case) for native in (False, True) for case in CASES]
    + [
        (True, 2, 1, 1, (60, 62, 200), False),
        (True, 2, 23, 4, (60,), False),  # Six (query, token) prologue owners on a full layer.
        (True, 8, 1, 1, (60, 68), False),
    ],
)
@torch.no_grad()
def test_block_visit_random_weights(request, native, tokens, layer, blocks, positions, checked):
    if native:
        request.getfixturevalue("requires_blackwell")
    if tokens == 8 and CONFIG.is_full(layer) and torch.cuda.get_device_capability() == (12, 1):
        pytest.skip("8 tokens' input rows exceed GB10 shared memory on full layers")
    w = random_layer(CONFIG, layer, seed=layer)
    quantized, dense = with_quantized_experts(
        w, activation_format(layer), 10, unsigned_nvfp4=native
    )
    runner = InklingVisitMegakernel(
        CONFIG, (quantized,), tokens=tokens, checked=checked, tcgen05=None if native else False
    )
    engine = InklingMultiTcVisitKernel if native else InklingMultiQuantVisitKernel
    assert isinstance(runner.launch_of(quantized, layer, messages=False).op, engine)
    cache = random_cache(CONFIG, visits=2, max_len=9024, seed=layer)
    for case, pos in enumerate(positions):
        h, states = random_inputs(CONFIG, blocks, seed=100 * layer + case, tokens=tokens)
        check_visit(runner, dense, layer, 1, h, states, cache, pos, launch_w=quantized)


# A gate's h rounding flip moves its whole gated stream by ~1e-3 relative, which reaches the k/v
# cache rows: 3 ulps measured on a block's rows.
MESSAGE_CACHE_ULPS = 4.0


@pytest.mark.parametrize(
    "tokens,engine",
    [
        pytest.param(4, InklingMultiQuantVisitKernel, id="warp-mma-t4"),
        pytest.param(4, InklingMultiTcVisitKernel, id="tcgen05-static-t4"),
        pytest.param(8, InklingDynamicTcVisitKernel, id="tcgen05-dynamic-t8"),
    ],
)
@torch.no_grad()
def test_block_message_visit_random_weights(request, tokens, engine):
    """Compare the standalone messages and the full NVFP4 visit's q, k, v and MLP gates
    with the oracle, including the dynamic visit's three-query prologue copy at T=8."""
    config, layer, pos = CONFIG, 11, 60
    native = engine is not InklingMultiQuantVisitKernel
    if native:
        request.getfixturevalue("requires_blackwell")
    w = random_core_layer(config, layer, seed=layer)
    quantized, dense = with_quantized_experts(w, NVFP4, 20, unsigned_nvfp4=native)
    queries, block, partial = random_pass(config, 1, seed=layer, tokens=tokens)
    gates = MessageGates((quantized,), queries, tokens=tokens)
    InklingMsgMegakernel(config, gates)(block, partial)
    messages = oracle_messages(queries, block, partial)[0]  # (tokens, 4, hidden)
    torch.testing.assert_close(
        gates.messages.view(4, tokens, -1).transpose(0, 1), messages, atol=1e-5, rtol=1e-5
    )
    runner = InklingVisitMegakernel(
        config, (quantized,), tokens=tokens, tcgen05=None if native else False
    )
    assert type(runner.launch_of(quantized, layer, messages=True).op) is engine
    cache = random_cache(config, visits=2, max_len=1216, seed=layer)
    h, states = random_inputs(config, 2, seed=layer, tokens=tokens)
    check_visit(
        runner, dense, layer, 1, h, states, cache, pos, launch_w=quantized,
        messages=messages, gates=gates.layer(0, block, partial), cache_ulps=MESSAGE_CACHE_ULPS,
    )  # fmt: skip


@torch.no_grad()
def test_block_visit_ignores_stale_cache_rows():
    """Cache rows from the block's position on hold no keys yet, and in sliding layers rows
    before the first token's window are out of every token's (zero probabilities): NaNs there
    give the outputs, residual and stored rows of zeros there, bit for bit. At 1100 the window's
    first key falls inside a KV block."""
    tokens, layer, pos = 4, 1, 1100
    w, _ = with_quantized_experts(random_layer(CONFIG, layer, seed=layer), NVFP4, seed=10)
    runner = InklingVisitMegakernel(CONFIG, (w,), tokens=tokens)
    cache = random_cache(CONFIG, visits=1, max_len=1216, seed=layer)
    h, states = random_inputs(CONFIG, 1, seed=layer, tokens=tokens)
    lo = pos - (CONFIG.sliding_window - 1)
    results = []
    for fill in (0.0, float("nan")):
        mine = clone(cache)
        for rows in (slice(None, lo), slice(pos, None)):
            mine.k[:, :, rows] = fill
            mine.v[:, :, rows] = fill
        out = runner(w, layer, 0, h, states, mine, torch.tensor([pos], device="cuda")).clone()
        results.append((out, runner.residual().clone(), mine.k[:, :, lo : pos + tokens],
                        mine.v[:, :, lo : pos + tokens]))  # fmt: skip
    for zero, nan in zip(*results):
        assert torch.equal(zero, nan)


@torch.no_grad()
def test_block_visit_kv_commit_crossing_max_len():
    """Only the real prefix of a padded final block fits in the cache. An unguarded store
    would overwrite the start of the next head, or the next visit for the last head."""
    tokens, layer, pos = 4, 1, 126
    w, dense = with_quantized_experts(random_layer(CONFIG, layer, seed=layer), NVFP4, seed=10)
    runner = InklingVisitMegakernel(CONFIG, (w,), tokens=tokens, tcgen05=False)
    cache = random_cache(CONFIG, visits=2, max_len=128, seed=layer)
    expected = clone(cache)
    h, blocks = random_inputs(CONFIG, 1, seed=layer, tokens=tokens)
    valid = cache.max_len - pos
    positions = torch.arange(pos, cache.max_len, device=h.device)
    ref.attention_block(
        CONFIG, dense, layer, 0, h[:valid], [b[:valid] for b in blocks], None, expected,
        positions, None, FAST,
    )  # fmt: skip
    runner(w, layer, 0, h, blocks, cache, positions[:1])
    for name in ("k", "v"):
        actual, wanted = getattr(cache, name), getattr(expected, name)
        assert torch.equal(actual[1], wanted[1]), name
        assert torch.equal(actual[0, :, :pos], wanted[0, :, :pos]), name
        assert ulps(actual[0, :, pos:], wanted[0, :, pos:]).max() <= CACHE_ULPS, name


@pytest.mark.usefixtures("requires_blackwell")
@torch.no_grad()
def test_block_visit_mxfp8_extreme_weight_scale_falls_back():
    """A checkpoint-legal E8M0 scale can overflow before the reference dot."""
    layer = 23
    w, _ = with_quantized_experts(
        random_layer(CONFIG, layer, seed=layer), activation_format(layer), seed=10
    )
    for matrix, scale in ((w.w13, 109), (w.w2, 254)):
        byte = matrix.scale.view(-1)[:1]
        saved = byte.clone()
        byte.fill_(scale)
        runner = InklingVisitMegakernel(CONFIG, (w,), tokens=4)
        for messages in (False, True):
            assert isinstance(
                runner.launch_of(w, layer, messages).op, InklingMultiQuantVisitKernel
            )
        byte.copy_(saved)


@pytest.mark.usefixtures("requires_blackwell")
@torch.no_grad()
def test_block_visit_tcgen05_fallback():
    """Negative NVFP4 scales (``bit 7 == 1``) and ``tcgen05=False`` fall back cleanly to
    ``InklingMultiQuantVisitKernel`` while matching the oracle."""
    layer, tokens, pos = 1, 4, 60
    w = random_layer(CONFIG, layer, seed=layer)
    quantized, dense = with_quantized_experts(w, NVFP4, seed=10)
    quantized.w13.scale.view(-1)[0] |= 0x80
    dense = quant.dense_layer(quantized)
    runner_neg = InklingVisitMegakernel(CONFIG, (quantized,), tokens=tokens)
    assert isinstance(
        runner_neg.launch_of(quantized, layer, messages=False).op, InklingMultiQuantVisitKernel
    )
    cache = random_cache(CONFIG, visits=2, max_len=256, seed=layer)
    h, states = random_inputs(CONFIG, 1, seed=100, tokens=tokens)
    check_visit(runner_neg, dense, layer, 1, h, states, cache, pos, launch_w=quantized)

    q_pos, dense_pos = with_quantized_experts(w, NVFP4, seed=10, unsigned_nvfp4=True)
    runner_off = InklingVisitMegakernel(CONFIG, (q_pos,), tokens=tokens, tcgen05=False)
    assert isinstance(
        runner_off.launch_of(q_pos, layer, messages=False).op, InklingMultiQuantVisitKernel
    )
    check_visit(runner_off, dense_pos, layer, 1, h, states, cache, pos, launch_w=q_pos)
