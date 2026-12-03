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
    assert actual.full_kv_num_blocks is not None
    assert actual.full_kv_indices is not None
    if kv_len == 1:
        assert (actual.full_kv_num_blocks == 1).all()
        assert (actual.kv_num_blocks == 0).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
@pytest.mark.parametrize("seq_len", [256, 232])
def test_causal_block_mask_with_flex_attention(seq_len):
    """The fast mask gives flex_attention the same outputs and gradients as create_block_mask."""
    B, H, HEAD_DIM, BLOCK_SIZE = 2, 4, 64, 128
    inputs = [
        torch.randn(B, H, seq_len, HEAD_DIM, device="cuda", requires_grad=True) for _ in range(3)
    ]
    block_mask_fast = create_causal_block_mask_fast(
        B, H, seq_len, seq_len, "cuda", block_size=BLOCK_SIZE
    )
    block_mask_standard = create_block_mask(
        causal_mask, B, H, seq_len, seq_len, device="cuda", BLOCK_SIZE=BLOCK_SIZE
    )

    out_fast = flex_attention(*inputs, block_mask=block_mask_fast)
    out_standard = flex_attention(*inputs, block_mask=block_mask_standard)
    torch.testing.assert_close(out_fast, out_standard, atol=1e-5, rtol=1e-4)

    grad_output = torch.randn_like(out_fast)
    grads_fast = torch.autograd.grad(out_fast, inputs, grad_output)
    grads_standard = torch.autograd.grad(out_standard, inputs, grad_output)
    for name, fast, standard in zip("qkv", grads_fast, grads_standard):
        torch.testing.assert_close(fast, standard, atol=1e-5, rtol=1e-4, msg=f"d{name} differs")
