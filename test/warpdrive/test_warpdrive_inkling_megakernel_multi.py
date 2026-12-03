"""The multi-token Inkling 2 Mini visit launch (``inkling_megakernel.multi_kernel``, a runner
with ``tokens`` > 1) on quantized experts against the oracle over a block of consecutive tokens:
its attention half against ``ref.attention_block`` (``start=None``; causal inside the block, the
block's new keys crossing a 64-key block and the sliding window, convolutions reaching back into
the block and the rings), its MLP half against ``ref.mlp_block`` on the launch's own residual
(each token's routing, the union of their experts), with message gates, and stale cache rows it
must ignore; and the multi-token message launch. The chat's default block (4) and 8 are tested."""

import pytest
import torch

pytest.importorskip("cutlass.cute")

from test_warpdrive_inkling_megakernel_visit import (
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
    with_quantized_experts,
)

from attn_gym.warpdrive.examples.inkling_megakernel.megakernel import (
    InklingMsgMegakernel,
    InklingVisitMegakernel,
    MessageGates,
)
from attn_gym.warpdrive.examples.megakernel.formats import NVFP4

pytestmark = pytest.mark.usefixtures(
    "requires_sm100_or_sm121", "fp32_bf16_matmul_reductions", "release_cuda_memory"
)


# (tokens, layer, blocks, positions, checked): a sliding NVFP4 layer at the chat's default block of 4
# tokens from position 0 (convolutions and keys only inside the block), across a 64-key block
# edge and past the sliding window; a full MXFP8 block-boundary layer at 8 tokens (two 16-row MMA
# tiles of query rows, o_proj split in quarters) reading 4 blocks, also past
# ``log_scaling_floor`` (each token's own log scale).
CASES = [
    (4, 1, 1, (0, 60, 1100), True),
    (4, 23, 4, (130, 8990), True),
    (8, 23, 4, (130, 8990), False),
]


@pytest.mark.parametrize("tokens,layer,blocks,positions,checked", CASES)
@torch.no_grad()
def test_block_visit_random_weights(tokens, layer, blocks, positions, checked):
    if tokens == 8 and torch.cuda.get_device_capability() == (12, 1):
        pytest.skip("8 tokens' input rows exceed GB10 shared memory on full layers")
    w = random_layer(CONFIG, layer, seed=layer)
    quantized, dense = with_quantized_experts(w, activation_format(layer), seed=10)
    # Check both packed weight formats at four tokens; keep the eight-token production build.
    runner = InklingVisitMegakernel(CONFIG, (quantized,), tokens=tokens, checked=checked)
    cache = random_cache(CONFIG, visits=2, max_len=9024, seed=layer)
    for case, pos in enumerate(positions):
        h, states = random_inputs(CONFIG, blocks, seed=100 * layer + case, tokens=tokens)
        check_visit(runner, dense, layer, 1, h, states, cache, pos, launch_w=quantized)


# A gate's h rounding flip moves its whole gated stream by ~1e-3 relative, which reaches the k/v
# cache rows: 3 ulps measured on a block's rows.
MESSAGE_CACHE_ULPS = 4.0


@torch.no_grad()
def test_block_message_visit_random_weights():
    """A full core visit after the first pass over a block of 4: the multi-token message launch
    against the oracle's messages, then the visit with its q, k, v and MLP gates."""
    config, tokens, layer, pos = CONFIG, 4, 11, 60
    w = random_core_layer(config, layer, seed=layer)
    quantized, dense = with_quantized_experts(w, NVFP4, seed=20)
    queries, _, _ = random_pass(config, 1, seed=layer)
    gen = torch.Generator(device="cuda").manual_seed(layer)
    block, partial = ((torch.randn(tokens, config.hidden_size, device="cuda", generator=gen) * 3)
                      .bfloat16() for _ in range(2))  # fmt: skip
    gates = MessageGates((quantized,), queries, tokens=tokens)
    InklingMsgMegakernel(config, gates)(block, partial)
    messages = oracle_messages(queries, block, partial)[0]  # (tokens, 4, hidden)
    torch.testing.assert_close(
        gates.messages.view(4, tokens, -1).transpose(0, 1), messages, atol=1e-5, rtol=1e-5
    )
    runner = InklingVisitMegakernel(config, (quantized,), tokens=tokens)
    cache = random_cache(config, visits=2, max_len=1216, seed=layer)
    h, states = random_inputs(config, 2, seed=layer, tokens=tokens)
    check_visit(
        runner, dense, layer, 1, h, states, cache, pos, launch_w=quantized,
        messages=messages, gates=gates.layer(0), cache_ulps=MESSAGE_CACHE_ULPS,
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
