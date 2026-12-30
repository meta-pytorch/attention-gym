"""Triton movement of paged recurrent states (attn_gym/linear/_delta_rule/triton/paged_state.py)."""

import re

import pytest
import torch

pytest.importorskip("triton")

from attn_gym.linear._delta_rule.triton.paged_state import _move_state_tile, gather_paged_states, scatter_paged_states
from attn_gym.testing import cumulative_sequence_offsets

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def test_gather_treats_nonzero_byte_masks_as_resumed() -> None:
    # A serving pool can have padding between slots, but the gathered states are compact FP32.
    pool = torch.arange(5 * 5, device="cuda", dtype=torch.bfloat16).reshape(5, 5)[:, :3].view(5, 1, 1, 3)
    routes = torch.tensor([2, 3, -1, 1], device="cuda", dtype=torch.int32)
    resumed = torch.tensor([2, 0, 1, 255], device="cuda", dtype=torch.uint8)
    out = torch.empty((len(routes), *pool.shape[1:]), device="cuda")
    gather_paged_states(pool, routes, resumed, out)
    zero = torch.zeros_like(pool[0])
    assert torch.equal(out, torch.stack([pool[2], zero, zero, pool[1]]).float())


@pytest.mark.parametrize("packed", [False, True], ids=["rows", "packed"])
def test_scatter_stores_routes_and_zeroes_null_route_rows(monkeypatch, packed: bool) -> None:
    heads, dim_v, dim_k = 2, 32, 17
    lengths = (5, 700, 0, 3)
    cu_seqlens = cumulative_sequence_offsets(lengths)
    routes = torch.tensor([2, 0, 1, -1], dtype=torch.int32, device="cuda")
    final_state = torch.randn(len(lengths), heads, dim_v, dim_k, device="cuda")
    # The driver preserves a dense head-major value's strides in its [T, H, V] output.
    output = torch.randn(heads, sum(lengths), dim_v, device="cuda", dtype=torch.bfloat16).transpose(0, 1)
    pool = torch.randn(3, heads, dim_v, dim_k, device="cuda", dtype=torch.bfloat16)
    expected_output, expected_pool = output.clone(), pool.clone()
    expected_pool[2] = final_state[0]  # Empty resumed slot 1 stays untouched.
    expected_output[cu_seqlens[1] : cu_seqlens[2]] = 0
    expected_output[cu_seqlens[3] :] = 0

    run = _move_state_tile.run

    def check_null_loop_width(*args, **kwargs):
        kernel = run(*args, **kwargs)
        # Even if the last element fits in i32, advancing past it can wrap.
        assert re.search(r"scf\.for [^\n]+ step %\S+\s+: i64 \{", kernel.asm["ttir"])
        return kernel

    monkeypatch.setattr(_move_state_tile, "run", check_null_loop_width)
    scatter_paged_states(final_state, output.unsqueeze(0) if packed else output, cu_seqlens, routes, pool, None)
    assert torch.equal(output, expected_output)
    assert torch.equal(pool, expected_pool)
