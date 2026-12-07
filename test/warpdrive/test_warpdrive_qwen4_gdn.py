"""One-token GDN front and back, in isolation from the state recurrence."""

import pytest
import torch
import torch.nn.functional as F

pytest.importorskip("cutlass.cute")

from attn_gym.warpdrive.examples.qwen4_megakernel import ref
from attn_gym.warpdrive.examples.qwen4_megakernel.gdn_kernel import GdnBack, GdnFront
from attn_gym.warpdrive.examples.qwen_megakernel.ref import compare_logits

pytestmark = pytest.mark.usefixtures(
    "requires_blackwell", "release_cuda_memory", "fp32_bf16_matmul_reductions"
)
CONFIG = ref.KERNEL_TEST_CONFIG


@pytest.fixture
def weights():
    return ref.random_weights(CONFIG, seed=37).layers[0].mixer


def check_projection(actual, x, weight):
    eager = F.linear(x[None], weight)[0]
    high = F.linear(x.float()[None], weight.float())[0]
    metrics = compare_logits(actual, eager, high)
    assert metrics["passed"], metrics


@pytest.mark.parametrize("checked", [False, True], ids=["production", "checked"])
def test_front_projects_and_updates_only_current_ring_row(weights, checked):
    """The consumed history can span a wrap, but never reaches unwritten/negative positions."""
    front = GdnFront(CONFIG, device="cuda", checked=checked)
    rng = torch.Generator(device="cuda").manual_seed(671)
    qkv, z, a, b = (
        w.new_empty(w.shape[0]) for w in (weights.qkv, weights.z, weights.a, weights.b)
    )
    channels = CONFIG.linear_conv_dim
    ring = qkv.new_empty((ref.CONV_RING, channels))
    pos = torch.empty(1, dtype=torch.int32, device="cuda")
    counts = {}
    for now in (0, 1, 3, 4, 31, 32, 33):
        pos.fill_(now)
        x = torch.randn(CONFIG.hidden_size, generator=rng, device="cuda").bfloat16()
        ring.fill_(torch.nan)
        for past in range(max(0, now - 3), now):
            ring[past % ref.CONV_RING].normal_(generator=rng)
        before = ring.clone()
        front(weights, x, ring, pos, qkv, z, a, b)
        raw = ring[now % ref.CONV_RING]
        for actual, weight in ((raw, weights.qkv), (z, weights.z), (a, weights.a), (b, weights.b)):
            check_projection(actual, x, weight)

        # Pin the conv's actual GEMV input: another legal FP32 reduction can round one
        # projection differently. The eager oracle masks by multiplication, hence its clean ring.
        expected = ref.causal_conv(
            before.nan_to_num(), raw[None], weights.conv, pos, None, state=4, update=True
        )[0]
        assert torch.equal(qkv.view(torch.int16), expected.view(torch.int16)), now
        before[now % ref.CONV_RING].copy_(raw)
        assert torch.equal(ring.view(torch.int16), before.view(torch.int16)), now

        for fn, _op in front.kernels():
            info = fn.cache_info()
            if now:
                size, hits = counts[fn]
                assert info.currsize == size and info.hits > hits
            counts[fn] = info.currsize, info.hits


@pytest.mark.parametrize("checked", [False, True], ids=["production", "checked"])
def test_back_preserves_gated_norm_rounding_and_projects_heads(weights, checked):
    back = GdnBack(CONFIG, device="cuda", checked=checked)
    dim, heads = CONFIG.linear_v_dim, CONFIG.linear_v_heads
    rng = torch.Generator(device="cuda").manual_seed(23)
    y = torch.randn(heads, dim, device="cuda", generator=rng)
    # Distinct RMS per head, including heads small enough for epsilon to matter.
    y = (y * torch.logspace(-4, 2, heads, device="cuda")[:, None]).bfloat16()
    z = (3 * torch.randn(heads, dim, device="cuda", generator=rng)).bfloat16()
    expected = ref.gated_rms_norm(y, z, weights.norm, CONFIG.rms_eps, CONFIG.output_gate).flatten()
    y, z = y.flatten(), z.flatten()
    out = y.new_empty(CONFIG.hidden_size)
    back(weights, y, z, out)
    assert torch.equal(back.normed.view(torch.int16), expected.view(torch.int16))
    check_projection(out, expected, weights.out)
