"""``group_sum``, the grouped-head q/k gradient reduction of the delta-rule backwards."""

from __future__ import annotations

import pytest
import torch

from attn_gym.linear._delta_rule.triton.group_sum import group_sum, group_sum_pair

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def test_group_sum_cancels_partials_beyond_the_fp32_range():
    """Finite FP32 partials ``[2**127, 2**127, -2**127, -2**127]`` sum to zero; an FP32
    running sum overflows at the second."""
    partials = torch.tensor([2.0**127, 2.0**127, -(2.0**127), -(2.0**127)], device="cuda")
    x = partials.view(1, 4, 1).expand(3, 4, 16).contiguous()
    out = group_sum(x, 4, out_dtype=torch.float32)
    assert torch.equal(out, torch.zeros(3, 1, 16, device="cuda")), out


@pytest.mark.parametrize("out_dtype", [torch.float32, torch.bfloat16])
def test_group_sum_pair(out_dtype):
    # Independent non-identical inputs, including a partial final block of grouped rows.
    gen = torch.Generator(device="cuda").manual_seed(123)
    x, y = torch.randn(2, 3, 6, 13, device="cuda", generator=gen).unbind()
    a, b = group_sum_pair(x, y, 2, out_dtype=out_dtype)
    for result, parts in ((a, x), (b, y)):
        expected = parts.double().unflatten(-2, (-1, 2)).sum(-2).to(out_dtype)
        torch.testing.assert_close(result, expected, rtol=0, atol=0)
    assert not torch._C._overlaps(a, b)
