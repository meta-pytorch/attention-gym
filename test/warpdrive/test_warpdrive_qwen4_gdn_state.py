"""Qwen4's one-token fp32 state update, including ring wrap and rollback."""

from types import SimpleNamespace

import pytest
import torch
from torch.nn import functional as F

from attn_gym.warpdrive.examples.qwen4_megakernel import ref

pytest.importorskip("cutlass.cute")
from attn_gym.warpdrive.examples.qwen4_megakernel.gdn_state_kernel import (
    GdnState,
    compile_state_kernel,
)

pytestmark = pytest.mark.usefixtures("requires_blackwell")


def oracle(w, qkv, a, b, previous):
    q, k, v = qkv.split((2048, 2048, 4096))
    g = -w.A_log.float().exp() * F.softplus(a.float() + w.dt_bias)
    return ref.recurrent_gated_delta_rule(
        q.view(1, 1, 16, 128),
        k.view(1, 1, 16, 128),
        v.view(1, 1, 32, 128),
        g.view(1, 1, 32),
        b.sigmoid().view(1, 1, 32),
        previous.unsqueeze(0),
    )


@pytest.mark.parametrize("checked", [False, True], ids=["production", "checked"])
def test_state_ring_update_and_rewind(checked):
    config = ref.KERNEL_TEST_CONFIG
    stage = GdnState(config, device="cuda", checked=checked)
    generator = torch.Generator(device="cuda").manual_seed(121)

    def randn(*shape):
        return torch.randn(shape, device="cuda", generator=generator)

    w = SimpleNamespace(A_log=randn(32).bfloat16(), dt_bias=randn(32).bfloat16())
    ring = torch.full((ref.STATE_RING, 32, 128, 128), torch.nan, device="cuda")
    # Resume as if prefilled to position 15, with a state asymmetric in K and V.
    ring[14] = randn(32, 128, 128)
    expected_ring = ring.clone()
    pos = torch.empty(1, device="cuda", dtype=torch.int32)
    y = torch.empty(4096, device="cuda", dtype=torch.bfloat16)
    compile_state_kernel.cache_clear()
    for token in (0, 1, 15, 16, 17, 15, 16, 17):
        qkv, a, b = (randn(n).bfloat16() for n in (8192, 32, 32))
        # Tiny vectors expose eps outside the rsqrt or normalization before fp32 promotion.
        qkv[:128] *= 1e-4
        qkv[2048:2176] *= 1e-4
        # Exercise both softplus tails as well as the usual gate range.
        a[:2] = torch.tensor([-24.0, 21.0], device="cuda", dtype=a.dtype)
        pos.fill_(token)
        stage(w, qkv, a, b, ring, pos, y)
        previous = expected_ring[(token - 1) % ref.STATE_RING]
        out, state = oracle(w, qkv, a, b, previous if token else torch.zeros_like(previous))
        expected_ring[token % ref.STATE_RING] = state[0]
        torch.testing.assert_close(ring[token % ref.STATE_RING], state[0], rtol=1e-5, atol=1e-6)
        # A different fp32 sum can round to the adjacent bf16, or cancel near zero.
        torch.testing.assert_close(
            y.float(), out.flatten().float(), rtol=torch.finfo(torch.bfloat16).eps, atol=1e-7
        )
    torch.testing.assert_close(ring, expected_ring, rtol=1e-5, atol=1e-6, equal_nan=True)
    cache = compile_state_kernel.cache_info()
    assert cache.currsize == 1 and cache.hits + cache.misses == 8


def test_graph_replay_reads_device_position_without_respecializing():
    stage = GdnState(ref.KERNEL_TEST_CONFIG, device="cuda")
    qkv, a, b, log, bias = (
        torch.randn(n, device="cuda").bfloat16() for n in (8192, 32, 32, 32, 32)
    )
    w = SimpleNamespace(A_log=log, dt_bias=bias)
    pos = torch.zeros(1, device="cuda", dtype=torch.int32)
    y = torch.empty(4096, device="cuda", dtype=torch.bfloat16)
    compile_state_kernel.cache_clear()
    for slots in (4, ref.STATE_RING):
        ring = torch.full((slots, 32, 128, 128), torch.nan, device="cuda")
        stage(w, qkv, a, b, ring, pos.zero_(), y)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            stage(w, qkv, a, b, ring, pos, y)
        previous = ring[0].clone()
        pos.fill_(1)
        graph.replay()
        out, state = oracle(w, qkv, a, b, previous)
        torch.testing.assert_close(ring[1], state[0], rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(
            y.float(), out.flatten().float(), rtol=torch.finfo(torch.bfloat16).eps, atol=1e-7
        )
        saved_state, saved_y = ring[1].clone(), y.clone()
        ring[1].fill_(torch.nan)
        y.fill_(torch.nan)
        graph.replay()
        assert torch.equal(ring[1], saved_state) and torch.equal(y, saved_y)
    cache = compile_state_kernel.cache_info()
    assert cache.currsize == 1 and cache.hits + cache.misses == 4
