"""The Inkling 2 Mini decode step's head launch (``megakernel.InklingHeadMegakernel``: final
block residual, norm, LM head, softcap) against the oracle on random weights at the real
shapes."""

import dataclasses
import multiprocessing
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("cutlass.cute")

from test_warpdrive_inkling_megakernel_visit import CONFIG

from attn_gym.testing.kda import assert_relative_rms_within
from attn_gym.warpdrive.examples.inkling_megakernel import ref
from attn_gym.warpdrive.examples.inkling_megakernel.head_kernel import compile_head_kernel
from attn_gym.warpdrive.examples.inkling_megakernel.megakernel import InklingHeadMegakernel

pytestmark = pytest.mark.usefixtures(
    "requires_sm100_or_sm121", "fp32_bf16_matmul_reductions", "release_cuda_memory"
)

# Logits differ from the oracle's where a bf16 rounding of an LM-head output or of the
# normalized final state flips: one bf16 ulp of a logit (2 ** -3 at |logit| in [16, 32)), at
# most, compressed by the softcap.
HEAD_ATOL = 0.13


@pytest.mark.parametrize("tokens", [1, 8])
def test_declared_fp32_head_breaks_bf16_tie(tokens):
    config = dataclasses.replace(CONFIG, vocab_size=2, fp32_lm_head=True)
    hidden = config.hidden_size
    matrix = torch.zeros(2, hidden, device="cuda", dtype=torch.bfloat16)
    matrix[:, 0] = 1
    matrix[1, 1] = 2**-10
    state = torch.ones(tokens, hidden, dtype=torch.bfloat16, device="cuda")
    weights = SimpleNamespace(
        config=config, lm_head=matrix, final_query=state[0].float() * 0, final_norm=state[0]
    )
    logits = InklingHeadMegakernel(weights, tokens=tokens)([state], state)
    assert logits.argmax(-1).reshape(-1).tolist() == [1] * tokens


@torch.no_grad()
def test_real_vocab_fp32_projection():
    config = dataclasses.replace(CONFIG, fp32_lm_head=True)
    h = config.hidden_size
    gen = torch.Generator(device="cuda").manual_seed(618)

    def integers(low, high, shape):
        return torch.randint(low, high, shape, device="cuda", dtype=torch.int8, generator=gen)

    # A signed unit residual normalizes back to the same sign in bf16. Every head, including
    # the fused T=1 path, thus projects exactly the same features, independently of RMS order.
    signs = integers(0, 2, (8, h)).bfloat16().mul_(2).sub_(1)
    norm = integers(32, 127, (h,)).bfloat16().div_(64)
    features = signs * norm
    weights = SimpleNamespace(
        config=config,
        lm_head=integers(-32, 33, (config.vocab_size, h)).bfloat16().div_(64),
        final_query=torch.zeros(h, device="cuda"),
        final_norm=norm,
    )
    expected = ref.logits_of(weights, features)
    # After scaling by 64**2 the largest possible absolute partial sum fits in 24 bits:
    # both orders accumulate exactly in fp32. Only the reciprocal, tanh and final scale round.
    assert h * 126 * 32 < 2**24
    atol = 8 * torch.finfo(torch.float32).eps * config.logit_softcap
    for tokens in (1, 4, 8):
        head = InklingHeadMegakernel(weights, tokens=tokens)
        row = signs[:tokens]
        logits = head([row], row).view(tokens, -1)
        if tokens > 1:
            assert torch.equal(head.normed, features[:tokens])
        torch.testing.assert_close(logits, expected[:tokens], atol=atol, rtol=0)


def head_norm_report():
    config = dataclasses.replace(CONFIG, hidden_size=256, vocab_size=37)
    h = torch.ones((2, config.hidden_size), device="cuda", dtype=torch.bfloat16)
    weights = SimpleNamespace(
        config=config,
        lm_head=h[:1].expand(config.vocab_size, -1).contiguous(),
        final_query=h[0].float(),
        final_norm=h[0],
    )
    compile_head_kernel.cache_clear()
    head = InklingHeadMegakernel(weights, tokens=len(h))
    head([h], h)
    info = compile_head_kernel.cache_info()
    norm = head.launch.op.final_norm
    return (info.misses, info.hits), norm.checks(), norm.describe()


def test_final_norm_report_survives_disk_hit(tmp_path, monkeypatch):
    monkeypatch.setenv("WARPDRIVE_CACHE_DIR", str(tmp_path))
    monkeypatch.delenv("CUTE_DSL_NO_CACHE", raising=False)
    cold, checks, description = head_norm_report()
    assert cold == (1, 0)
    assert "compile to see bytes" not in description
    # A new interpreter can only get the norm's resolved SMEM layout from the disk record.
    with multiprocessing.get_context("spawn").Pool(1) as pool:
        warm, restored_checks, restored_description = pool.apply_async(head_norm_report).get(90)
    assert warm == (0, 1)
    assert restored_checks == checks
    assert restored_description == description


@pytest.mark.parametrize(
    ("tokens", "block_counts"), [(1, (4, 1, 3)), (4, (3,))], ids=["one-token", "verify-block"]
)
@torch.no_grad()
def test_head_random_weights(tokens, block_counts):
    """The head launch against ``ref.hidden_states``' last block residual and norm and
    ``ref.logits_of`` on a random LM head at the real vocabulary (its last tile partial), with
    logits spread over the softcap's range. A verify block must also match one-token launches
    up to a bf16 rounding from the tensor cores' different summation order."""
    config, h = CONFIG, CONFIG.hidden_size
    gen = torch.Generator(device="cuda").manual_seed(0)

    def randn(*shape, scale=1.0):
        return torch.randn(*shape, device="cuda", generator=gen) * scale

    weights = SimpleNamespace(
        config=config,
        lm_head=randn(config.vocab_size, h, scale=20 * h**-0.5).bfloat16(),
        final_query=randn(h),
        final_norm=(1 + randn(h, scale=0.1)).bfloat16(),
    )
    runner = InklingHeadMegakernel(weights, tokens=tokens)
    for count in block_counts:
        states = [(randn(tokens, h) * 2).bfloat16() for _ in range(count + 1)]
        blocks, partial = states[:-1], states[-1]
        logits = runner(blocks, partial)
        x = ref.block_residual(weights.final_query[None], blocks, partial)[:, 0]
        x = ref.rms_norm(x, weights.final_norm, config.rms_eps).to(torch.bfloat16)
        expected = ref.logits_of(weights, x)
        if tokens == 1:
            expected = expected[0]
            assert logits.argmax() == expected.argmax()
        else:
            single = InklingHeadMegakernel(weights)
            for t in range(tokens):
                separate = single([block[t] for block in blocks], partial[t])
                assert (logits[t] - separate).abs().max() <= HEAD_ATOL, t
        assert logits.shape == expected.shape
        assert (logits - expected).abs().max() <= HEAD_ATOL
        assert_relative_rms_within(logits, expected, "head logits", max_eps=1)
