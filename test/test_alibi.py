import math

import pytest
import torch
import torch.nn.functional as F
from torch.nn.attention.flex_attention import flex_attention

from attn_gym.mods import generate_alibi_bias


def paper_slopes(num_heads: int) -> list[float]:
    """``get_slopes`` from the ALiBi reference implementation (ofirpress/attention_with_linear_biases)."""

    def power_of_2_slopes(n: int) -> list[float]:
        start = 2 ** (-(2 ** -(math.log2(n) - 3)))
        return [start * start**i for i in range(n)]

    if math.log2(num_heads).is_integer():
        return power_of_2_slopes(num_heads)
    closest = 2 ** math.floor(math.log2(num_heads))
    return power_of_2_slopes(closest) + paper_slopes(2 * closest)[0::2][: num_heads - closest]


@pytest.mark.parametrize("num_heads", [1, 2, 6, 8, 12, 16, 20, 40, 112])
def test_alibi_slopes_match_paper(num_heads: int) -> None:
    alibi = generate_alibi_bias(num_heads)
    heads = torch.arange(num_heads)
    # One position back from the query, the bias is minus the head's slope.
    bias = alibi(
        torch.zeros(num_heads), torch.zeros_like(heads), heads, torch.ones_like(heads), torch.zeros_like(heads)
    )
    expected = -torch.tensor(paper_slopes(num_heads), dtype=bias.dtype)
    torch.testing.assert_close(bias, expected, rtol=1e-6, atol=0)


def test_alibi_flex_attention_matches_dense_bias() -> None:
    num_heads, seq_len, head_dim = 12, 16, 8
    query, key, value = torch.randn(3, 1, num_heads, seq_len, head_dim).unbind(0)
    positions = torch.arange(seq_len)
    slopes = torch.tensor(paper_slopes(num_heads))
    bias = (positions[None, :] - positions[:, None]) * slopes[:, None, None]
    expected = F.scaled_dot_product_attention(query, key, value, attn_mask=bias)
    out = flex_attention(query, key, value, score_mod=generate_alibi_bias(num_heads))
    torch.testing.assert_close(out, expected)
