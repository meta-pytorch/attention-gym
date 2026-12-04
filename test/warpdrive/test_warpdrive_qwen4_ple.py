"""Qwen4 hashed embedding, projection and dilated residual at the checkpoint's widths."""

from dataclasses import fields, replace
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("cutlass.cute")

from attn_gym.warpdrive.examples.qwen4_megakernel import ref
from attn_gym.warpdrive.examples.qwen4_megakernel.ple_kernel import (
    NgramGather,
    Ple,
    compile_gather,
)

pytestmark = pytest.mark.usefixtures(
    "requires_blackwell", "fp32_bf16_matmul_reductions", "release_cuda_memory"
)
CFG = ref.KERNEL_TEST_CONFIG


def assert_in_budget(actual, eager, high):
    """The stage's max and RMS errors may be at most twice eager BF16's against FP32."""
    a, e = (x.float() - high for x in (actual, eager))
    slack = torch.finfo(torch.float32).eps * high.abs().max().clamp_min(1)
    for err, baseline in (
        (a.abs().max(), e.abs().max()),
        (a.square().mean().sqrt(), e.square().mean().sqrt()),
    ):
        assert err <= 2 * baseline + slack, (err.item(), baseline.item(), slack.item())


@pytest.mark.parametrize("checked", [False, True], ids=["production", "checked"])
def test_decode_ple_and_rewind(checked):
    w = ref.random_weights(CFG, seed=42).layers[CFG.ple_layers[0]].ple
    stage = Ple(CFG, checked=checked)
    if checked:  # Include signed, overflowing int64 hashes in the checked build.
        w = replace(w, multipliers=torch.tensor([2**62 + 11, -2000029, 3000017], device="cuda"))
    w32 = replace(
        w,
        **{
            f.name: getattr(w, f.name).float()
            for f in fields(w)
            if getattr(w, f.name).is_floating_point()
        },
    )
    gen = torch.Generator(device="cuda").manual_seed(13)
    tokens = torch.randint(0, CFG.vocab_size, (40,), device="cuda", generator=gen)
    tokens[3:5] = CFG.eos_token_id
    pos = torch.empty(1, device="cuda", dtype=torch.int32)
    ring = torch.full((ref.CONV_RING, CFG.hc_size), torch.nan, device="cuda", dtype=torch.bfloat16)
    cache = SimpleNamespace(ple_conv=torch.zeros_like(ring)[None], tokens=tokens)
    high_cache = SimpleNamespace(ple_conv=cache.ple_conv.float(), tokens=tokens)
    out = torch.empty_like(ring[0])
    # End after rollback and a fresh token. A stale raw token or a later conv slot must not leak in.
    for step, t in enumerate([*range(35), 29, 30, 31, 32]):
        if step > t:
            tokens[t] = 123 + t
        h = torch.randn(CFG.hc_size, generator=gen, device="cuda").bfloat16()
        pos.fill_(t)
        stage(w, h, tokens, ring, pos, out)
        # The kernel must skip poisoned taps. The oracle masks by multiplication, so its
        # unwritten history starts at zero.
        positions = pos.long()
        ids = ref.ngram_ids(CFG, w, tokens, positions)[0]
        assert torch.equal(stage.ids, ids)
        assert torch.equal(stage.embed, w.table[ids].flatten())
        expected = h + ref.ple(CFG, w, cache, 0, h[None], positions, t)[0]
        high = h.float() + ref.ple(CFG, w32, high_cache, 0, h[None].float(), positions, t)[0]
        assert_in_budget(out, expected, high)
        slot = t % ref.CONV_RING
        assert_in_budget(ring[slot], cache.ple_conv[0, slot], high_cache.ple_conv[0, slot])
        if step == t < ref.CONV_RING:
            assert torch.isnan(ring[t + 1 :]).all()

    # Reuse every stage compile for a different token capacity and position, including the
    # GEMV that runs once for the 8192 key rows and again for the 2048 value rows.
    calls = [(f, f.cache_info()) for f, _ in stage.kernels()]
    for length in (4, 32):
        stage(w, h, tokens[:length], ring, pos.fill_(length - 1), out)
    for f, before in calls:
        after = f.cache_info()
        assert before.currsize == after.currsize and before.misses == after.misses
        assert after.hits > before.hits


def test_ple_rounding_on_exact_projections():
    # Each projection row has one nonzero, so a different GEMV reduction cannot explain a
    # flipped output bit. Stream-specific norm weights and history expose rounding before SiLU,
    # before adding the convolution, and before adding the original streams.
    dtype = {"device": "cuda", "dtype": torch.bfloat16}
    width, streams = CFG.hidden_size, CFG.hc_count
    col = torch.arange(width, device="cuda")
    row = torch.arange(CFG.hc_size, device="cuda")
    eye = torch.eye(width, **dtype)
    w = ref.PLE(
        table=((col % 11 - 5).bfloat16() / 7).view(16, 128),
        multipliers=torch.ones(3, device="cuda", dtype=torch.long),
        vocab_sizes=torch.ones(16, device="cuda", dtype=torch.long),
        offsets=torch.arange(16, device="cuda"),
        key=eye.repeat(streams, 1),
        value=eye,
        norm_key=(row % 7 - 3).bfloat16() / 13,
        norm_query=(row % 5 - 2).bfloat16() / 17,
        norm_conv=(row % 3).bfloat16() / 11,
        conv=(torch.arange(4 * CFG.hc_size, device="cuda").view(-1, 4) % 17 - 8).bfloat16() / 9,
    )
    shape = (ref.CONV_RING, CFG.hc_size)
    ring = (
        (torch.arange(shape[0], device="cuda")[:, None] + row[None, :]) % 13 - 6
    ).bfloat16() / 7
    tokens = torch.ones(12, device="cuda", dtype=torch.int64)
    pos = torch.tensor([11], device="cuda", dtype=torch.int32)
    cache = SimpleNamespace(tokens=tokens, ple_conv=ring.clone()[None])
    x = w.table.flatten()
    h = torch.cat([x, -2 * x, torch.zeros_like(x), x.roll(1) / 8])
    out = torch.empty_like(h)
    Ple(CFG)(w, h, tokens, ring, pos, out)
    expected = h + ref.ple(CFG, w, cache, 0, h[None], pos.long(), 11)[0]
    torch.testing.assert_close(ring, cache.ple_conv[0], rtol=0, atol=0)
    torch.testing.assert_close(out, expected, rtol=0, atol=0)


def test_gather_above_int32_row_offset():
    # 2^32 elements from the low sentinels: a truncated offset would still be a legal address
    # but would return the wrong row. Only the 32 sentinel rows are ever initialized/read.
    base = 2**32 // 128
    nheads = 16
    table = torch.empty((base + nheads, 128), device="cuda", dtype=torch.bfloat16)
    expected = torch.arange(nheads * 128, device="cuda").view(nheads, 128).bfloat16()
    table[:nheads] = -1
    table[base:] = expected
    offsets = torch.arange(base, base + nheads, device="cuda")
    ids = torch.empty_like(offsets)
    embed = torch.empty_like(expected).flatten()
    op = NgramGather.get_or_build(CFG.eos_token_id)
    for small in (True, False):
        start = offsets - base if small else offsets
        compile_gather(op)(
            table[:nheads] if small else table,
            torch.ones(3, device="cuda", dtype=torch.int64),
            torch.ones_like(offsets),
            start,
            torch.tensor([17], device="cuda"),
            torch.zeros(1, device="cuda", dtype=torch.int32),
            ids,
            embed,
        )
        assert torch.equal(ids, start)
        if small:
            assert (embed == -1).all()
            before = compile_gather.cache_info()
        else:
            assert torch.equal(embed, expected.flatten())
            assert compile_gather.cache_info().hits == before.hits + 1
