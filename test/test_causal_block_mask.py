"""Tests for efficient causal block mask generation."""

import pytest
import torch
from torch.nn.attention.flex_attention import create_block_mask, flex_attention

from attn_gym.masks.causal import causal_mask, create_causal_block_mask_fast

DEVICES = [
    "cpu",
    pytest.param(
        "cuda",
        marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available"),
    ),
]


@pytest.mark.parametrize(
    "separate_full_blocks", [True, False], ids=["full-blocks", "partial-only"]
)
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "batch,heads,q_len,kv_len,block_size",
    [
        (1, 1, 32, 32, 64),  # smaller than one block
        (2, 1, 128, 128, 128),  # exactly one block
        (1, 4, 512, 512, 64),  # multiple full blocks
        (2, 4, 232, 232, 128),  # partial last block
        (1, 1, 45, 67, 32),  # more KV blocks than Q blocks
        (2, 4, 250, 180, 96),  # more Q blocks; non-power-of-two block size
        (1, 1, 1, 1000, 128),  # singleton query
        (1, 1, 1000, 1, 128),  # singleton key: even the diagonal block is full
        (1, 1, 193, 161, (128, 64)),  # one Q tile intersects multiple partial KV tiles
        (1, 1, 193, 201, (64, 128)),  # two Q tiles can straddle the same KV tile
        (1, 1, 321, 65, (128, 64)),  # later Q tiles fully see the single-token tail KV tile
    ],
)
def test_causal_block_mask_matches_create_block_mask(
    device, batch, heads, q_len, kv_len, block_size, separate_full_blocks
):
    actual = create_causal_block_mask_fast(
        batch_size=batch,
        num_heads=heads,
        q_seq_len=q_len,
        kv_seq_len=kv_len,
        device=torch.device(device),
        block_size=block_size,
        separate_full_blocks=separate_full_blocks,
    )
    expected = create_block_mask(
        causal_mask, batch, heads, q_len, kv_len, device=device, BLOCK_SIZE=block_size
    )
    assert actual.shape == (batch, heads, q_len, kv_len)
    assert torch.equal(actual.to_dense(), expected.to_dense())
    assert actual.sparsity() == expected.sparsity()
    if not separate_full_blocks:
        assert actual.full_kv_num_blocks is None
        assert actual.full_kv_indices is None
        return
    # The fast builder classifies real tokens; create_block_mask may keep padded edges partial.
    q_size, kv_size = block_size if isinstance(block_size, tuple) else (block_size, block_size)
    q_start = torch.arange(0, q_len, q_size, device=device)[:, None]
    kv_start = torch.arange(0, kv_len, kv_size, device=device)
    full = q_start >= (kv_start + kv_size - 1).clamp(max=kv_len - 1)
    active = (q_start + q_size - 1).clamp(max=q_len - 1) >= kv_start
    for counts, indices, wanted in (
        (actual.full_kv_num_blocks, actual.full_kv_indices, full),
        (actual.kv_num_blocks, actual.kv_indices, active & ~full),
    ):
        used = torch.arange(indices.size(-1), device=device) < counts[..., None]
        members = torch.zeros_like(indices).scatter_add_(
            -1, indices.long(), used.to(indices.dtype)
        )
        torch.testing.assert_close(members, wanted.to(indices.dtype).expand_as(members))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
@pytest.mark.parametrize(
    "q_len,kv_len,block_size",
    [
        (256, 256, 128),
        (232, 232, 128),
        (232, 232, (128, 64)),
        (232, 232, (64, 128)),
        (321, 65, (128, 64)),
    ],
)
def test_causal_block_mask_with_flex_attention(q_len, kv_len, block_size):
    """The fast mask gives flex_attention the same outputs and gradients as create_block_mask."""
    B, H, HEAD_DIM = 2, 4, 64
    inputs = [
        torch.randn(B, H, length, HEAD_DIM, device="cuda", requires_grad=True)
        for length in (q_len, kv_len, kv_len)
    ]
    block_mask_fast = create_causal_block_mask_fast(
        B, H, q_len, kv_len, "cuda", block_size=block_size
    )
    block_mask_standard = create_block_mask(
        causal_mask, B, H, q_len, kv_len, device="cuda", BLOCK_SIZE=block_size
    )

    compiled_attention = torch.compile(flex_attention)
    out_fast = compiled_attention(*inputs, block_mask=block_mask_fast)
    out_standard = compiled_attention(*inputs, block_mask=block_mask_standard)
    torch.testing.assert_close(out_fast, out_standard, atol=1e-5, rtol=1e-4)

    grad_output = torch.randn_like(out_fast)
    grads_fast = torch.autograd.grad(out_fast, inputs, grad_output)
    grads_standard = torch.autograd.grad(out_standard, inputs, grad_output)
    for name, fast, standard in zip("qkv", grads_fast, grads_standard):
        torch.testing.assert_close(fast, standard, atol=1e-5, rtol=1e-4, msg=f"d{name} differs")
