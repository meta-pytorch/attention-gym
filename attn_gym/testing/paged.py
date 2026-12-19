"""Operand builders shared by the paged chunk GDN and KDA tests."""

from typing import Literal

import torch

from attn_gym.linear.types import ReplayState
from attn_gym.testing.gdn import make_gdn_test_inputs
from attn_gym.testing.kda import make_kda_test_inputs


def make_paged_test_inputs(
    family: Literal["gdn", "kda"],
    tokens: int,
    *,
    batch: int = 1,
    heads: int = 2,
    dtype: torch.dtype = torch.bfloat16,
) -> tuple[torch.Tensor, ...]:
    """Q, K, V, gate and beta with ``heads`` heads of width 128. GDN uses slow decay (gates near -1e-4
    per token), so entry states stay visible in every output row and checkpoint."""
    if family == "kda":
        return make_kda_test_inputs(tokens, batch=batch, heads=heads, gate_scale=0.1, dtype=dtype)
    return make_gdn_test_inputs(
        tokens, batch=batch, key_heads=heads, value_heads=heads, gate_pattern="near_zero", dtype=dtype
    )[:5]


def unstorable_outputs(
    shape: tuple[int, int, int, int], dtype: torch.dtype = torch.bfloat16
) -> dict[str, torch.Tensor]:
    """``[B, T, H, V]`` outputs no paged chunk kernel can store into: a misaligned base, token rows that
    overlap by 16 bytes (aligned, so only the overlap is wrong) and a zero token stride."""
    batch, tokens, heads, dim = shape
    kw = {"dtype": dtype, "device": "cuda"}
    elements = batch * tokens * heads * dim
    token_stride = heads * dim - 16 // kw["dtype"].itemsize
    return {
        "misaligned_base": torch.empty(elements + 1, **kw)[1:].view(shape),
        "overlapping_token_rows": torch.empty(elements, **kw).as_strided(
            shape, (tokens * token_stride, token_stride, dim, 1)
        ),
        "zero_token_stride": torch.empty(1, 1, heads, dim, **kw).expand(shape),
    }


def zero_replay_state(family: Literal["gdn", "kda"], slots: int, heads: int = 2, dim: int = 128) -> ReplayState:
    """Empty replay buffers for ``slots`` slots in the family's layout (GDN: scalar gates)."""
    layout = ReplayState.slot_layout(heads, dim, scalar_gate=family == "gdn")
    return ReplayState(*(torch.zeros((slots, *shape), device="cuda", dtype=dtype) for shape, dtype in layout))
