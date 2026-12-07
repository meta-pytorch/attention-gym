"""The cooperative indexed half against the stream-ordered kernels on the same cache."""

from dataclasses import replace

import pytest
import torch

pytest.importorskip("cutlass.cute")

from cutlass.base_dsl.common import DSLCudaRuntimeError

from attn_gym.warpdrive.examples.qwen4_megakernel import ref
from attn_gym.warpdrive.examples.qwen4_megakernel.indexed_attn_kernel import BUDGET, AttnBack
from attn_gym.warpdrive.examples.qwen4_megakernel.indexed_half import IndexedHalf
from attn_gym.warpdrive.examples.qwen4_megakernel.indexer_kernel import AttnFront
from attn_gym.warpdrive.examples.qwen4_megakernel.mixer_kernel import Mixer
from attn_gym.warpdrive.examples.qwen_megakernel.ref import compare_logits

pytestmark = pytest.mark.usefixtures(
    "requires_blackwell", "release_cuda_memory", "fp32_bf16_matmul_reductions"
)


class StagedIndexed:
    def __init__(self, c, max_len):
        self.mix = Mixer(c)
        self.front = AttnFront(c, max_len=max_len)
        # The staged attention back has the checkpoint's fixed 512 slots; -1 is an empty row.
        self.back = AttnBack(replace(c, index_budget=BUDGET * c.index_group))
        self.groups = torch.full((BUDGET,), -1, device="cuda", dtype=torch.int32)
        self.active_groups = self.groups[: c.index_budget // c.index_group]

        def empty(*shape):
            return torch.empty(shape, device="cuda", dtype=torch.bfloat16)

        self.x, self.scales, self.block = (
            empty(c.hidden_size),
            empty(c.hc_count),
            empty(c.hidden_size),
        )
        self.q, self.gate = empty(c.num_q_heads, c.head_dim), empty(c.num_q_heads * c.head_dim)

    def __call__(self, hc, w, k, v, raw, pooled, h, pos, out):
        self.mix.pre(hc, h, self.x, self.scales)
        self.front(w, self.x, k, v, raw, pooled, pos, self.q, self.gate, self.active_groups)
        self.back(w, self.q, self.gate, k, v, self.groups, pos, self.block)
        self.mix.inject(h, self.block, self.scales, out)


def check_attention_and_inject(half, staged, baseline, h, w, position, actual):
    # The front is unchanged. Both QK and PV use bf16 MMA inputs and a different fp32
    # reduction tree from the staged SIMT attention. The O projection sums two fp32 slabs.
    q, gate = half.workspace.buffers["iq"], half.workspace.buffers["igate"]
    assert torch.equal(q, staged.q) and torch.equal(gate, staged.gate)
    groups = staged.groups[staged.groups >= 0].long()
    rows = (groups[:, None] * 4 + torch.arange(4, device=h.device)).flatten()
    tail = torch.arange((position + 1) // 4 * 4, position + 1, device=h.device)
    rows = torch.cat((rows, tail))
    keys, values = (cache.index_select(1, rows) for cache in baseline[:2])
    selected = torch.ones((1, rows.numel()), device=h.device, dtype=torch.bool)
    args = q[None, :, None], gate[None], keys, values
    low = ref.selected_attention(*args, selected, w.o, grouped=False)[0]
    high = ref.selected_attention(
        *(x.float() for x in args), selected, w.o.float(), grouped=False
    )[0]
    slabs = half.launch.values("iout_partial").reshape(2, -1)
    block = (slabs[0] + slabs[1]).bfloat16()
    metrics = compare_logits(block, low, high)
    assert metrics["passed"], (position, metrics)
    # Inject's rounding/order have not changed: check the residual bit-for-bit using
    # the independently read block and the staged mixer's inject scales.
    torch.testing.assert_close(actual, ref.inject(h, block, staged.scales), rtol=0, atol=0)


@pytest.fixture(scope="module")
def indexed_layer():
    weights = ref.random_weights(ref.KERNEL_TEST_CONFIG, seed=45)
    return weights.layers[weights.config.attention_layers[0]]


@pytest.mark.parametrize(("token_budget", "checked"), [(2048, False), (8, True)])
def test_indexed_replay_selection_cache_and_residual(indexed_layer, token_budget, checked):
    c = replace(ref.KERNEL_TEST_CONFIG, index_budget=token_budget)
    hc, w = indexed_layer.attn_hc, indexed_layer.mixer
    rng = torch.Generator(device="cuda").manual_seed(888)
    h = hc.norm.new_empty(c.hc_size)
    pos = torch.zeros(1, dtype=torch.int32, device="cuda")
    actual, expected = torch.empty_like(h), torch.empty_like(h)
    for cap, positions in [
        (4, (0, 1, 3)),
        (8200, (4, 2043, 2047, 2051, 2052, 4099, 8192, 8196, 2051, 1)),
        # 131072 groups: no packed dense/sparse front rows, and a nine-level merge tree. Stop
        # below its top merge, on a one-group right subtree, at the last position, then rewind.
        (524288, (1, 2051, 262143, 262148, 524287, 3)),
    ]:
        half, staged = IndexedHalf(c, max_len=cap, checked=checked), StagedIndexed(c, cap)
        cache = tuple(
            h.new_empty(shape)
            for shape in ((2, cap, 256), (2, cap, 256), (cap, 128), (cap // 4, 128))
        )
        baseline = tuple(torch.empty_like(t) for t in cache)
        fused_args = hc, w, *cache, h, pos, actual
        [(compile_fn, op)] = half.kernels()
        compile_fn(op)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            half(*fused_args)
        for now in positions:
            h.normal_(generator=rng)
            pos.fill_(now)
            for t in cache:
                t.normal_(generator=rng)
            k, v, raw, pooled = cache
            # This step must produce its own row. A stale or padded row must not participate.
            k[:, now:] = v[:, now:] = torch.nan
            raw[now:] = pooled[(now + 1) // 4 :] = torch.nan
            if now % 4 == 3:
                pooled[now // 4] = torch.nan
            if now in (8192, 8196, 262148):
                # Tied scores on both sides of 2048 groups; keep the implicit tail live.
                pooled[: (now + 1) // 4].zero_()
            for original, copy in zip(cache, baseline):
                copy.copy_(original)
            staged(hc, w, *baseline, h, pos, expected)
            # Poison even historical K/V for groups the oracle excluded. Reusing the expected
            # selector for the poison does not feed the fused code its selection.
            complete = (now + 1) // 4
            if complete > token_budget // 4:
                unused = torch.ones(complete, device="cuda", dtype=torch.bool)
                unused[staged.active_groups.long()] = False
                old = unused.repeat_interleave(4)[:now]
                for t, copy in zip(cache[:2], baseline[:2]):
                    t[:, : old.numel()][:, old] = torch.nan
                    copy[:, : old.numel()][:, old] = torch.nan
            actual.fill_(torch.nan)
            graph.replay()
            assert torch.equal(half.workspace.buffers["igroups"], staged.groups), now
            assert torch.isfinite(actual).all(), now
            check_attention_and_inject(half, staged, baseline, h, w, now, actual)
            for result, oracle in zip(cache, baseline):
                torch.testing.assert_close(result, oracle, rtol=0, atol=0, equal_nan=True)
        info = compile_fn.cache_info()
        if cap == 4:
            first = info
        else:
            assert info.currsize == first.currsize and info.hits > first.hits
        assert (
            half.launch.max_ctas
            == torch.cuda.get_device_properties(h.device).multi_processor_count
        )
        assert op.checks().channels["w"].tma == "verified"


def test_cooperative_launch_rejects_oversubscribed_grid(indexed_layer):
    """An impossible cooperative grid fails admission instead of spinning on unstarted CTAs."""
    c = ref.KERNEL_TEST_CONFIG
    half = IndexedHalf(c, max_len=4)
    device = indexed_layer.attn_hc.norm.device
    # Use only padding rows. If cooperative=True were dropped this would complete in waves
    # (not deadlock a shared GPU), and the expected admission error would be missing.
    n = 64 * half.launch.max_ctas
    half.launch.table = torch.full((n, 4), -1, dtype=torch.int32, device=device)
    half.launch.max_ctas = n
    h = indexed_layer.attn_hc.norm.new_empty(c.hc_size)
    k = h.new_empty((2, 4, 256))
    raw = h.new_empty((4, 128))
    pos = torch.zeros(1, dtype=torch.int32, device=device)
    # A fresh compile raises the DSL's error, a disk-loaded TVM-FFI artifact a RuntimeError.
    with pytest.raises((DSLCudaRuntimeError, RuntimeError), match=r"\b720\b"):
        half(indexed_layer.attn_hc, indexed_layer.mixer, k, k, raw, raw[:1], h, pos, h)
        torch.cuda.synchronize()
