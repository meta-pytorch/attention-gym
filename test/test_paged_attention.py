"""CPU checks of the ``PagedAttention`` example cache against unpaged attention."""

import pytest
import torch
from torch.nn.attention.flex_attention import create_block_mask, flex_attention

from attn_gym.masks import causal_mask
from examples.flex_attention.paged_attention import PagedAttention

PAGE_SIZE, HEADS, HEAD_DIM = 4, 2, 8


def _reserve_and_assign(cache, caches, sequence, tokens):
    """Fill ``tokens`` positions of one sequence and return its unpaged keys and values."""
    key, value = (torch.randn(1, HEADS, tokens, HEAD_DIM) for _ in range(2))
    cache.reserve(torch.tensor(sequence), torch.tensor(tokens))
    cache.assign(torch.tensor([sequence]), torch.arange(tokens)[None], key, value, *caches)
    return key, value


@pytest.mark.parametrize("batch_idx", [torch.tensor([0]), torch.tensor(0)], ids=["one_element", "scalar"])
def test_erased_pages_stay_hidden_after_reuse(batch_idx):
    """A sequence reusing an erased slot must not see pages that now belong to another one."""
    torch.manual_seed(0)
    cache = PagedAttention(n_pages=4, page_size=PAGE_SIZE, max_batch_size=2, device="cpu")
    caches = [torch.zeros(1, HEADS, 4 * PAGE_SIZE, HEAD_DIM) for _ in range(2)]

    _reserve_and_assign(cache, caches, 0, 2 * PAGE_SIZE)
    cache.erase(batch_idx)
    assert sorted(cache.empty_pages) == [0, 1, 2, 3]
    assert (cache.page_table == -1).all()
    assert (cache.physical_to_logical == -1).all()

    # Sequence 1 takes the freed pages, then sequence 0 starts over on the remaining ones.
    unpaged = {sequence: _reserve_and_assign(cache, caches, sequence, 2 * PAGE_SIZE) for sequence in (1, 0)}
    query = torch.randn(2, HEADS, 2 * PAGE_SIZE, HEAD_DIM)
    shape = {"H": 1, "Q_LEN": 2 * PAGE_SIZE, "device": "cpu", "BLOCK_SIZE": PAGE_SIZE}
    block_mask = create_block_mask(cache.get_mask_mod(causal_mask), B=2, KV_LEN=4 * PAGE_SIZE, **shape)
    actual = flex_attention(query, *caches, block_mask=block_mask)
    logical_mask = create_block_mask(causal_mask, B=1, KV_LEN=2 * PAGE_SIZE, **shape)
    for sequence, (key, value) in unpaged.items():
        expected = flex_attention(query[[sequence]], key, value, block_mask=logical_mask)
        torch.testing.assert_close(actual[[sequence]], expected)
