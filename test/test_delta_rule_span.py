import pytest
import torch

pytest.importorskip("triton")
from attn_gym.linear._delta_rule.span import dense_cu_seqlens


@pytest.mark.parametrize(("batch", "tokens"), [(3, 65), (7, 1), (1, 2**31 - 1)])
def test_dense_cu_seqlens_holds_one_boundary_per_row(batch, tokens):
    offsets = dense_cu_seqlens(batch, tokens, torch.device("cpu"))
    assert offsets.dtype == torch.int32
    assert offsets.tolist() == [row * tokens for row in range(batch + 1)]


def test_dense_cu_seqlens_rejects_token_counts_past_int32():
    with pytest.raises(ValueError, match="int32"):
        dense_cu_seqlens(2, 2**30, torch.device("cpu"))
