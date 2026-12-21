"""Operand builders and the routing oracle shared by the paged chunk GDN and KDA tests."""

from collections.abc import Callable
from typing import Literal

import torch

from attn_gym.linear import chunk_gdn, chunk_kda, paged_chunk_gdn, paged_chunk_kda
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
    key_heads: int | None = None,
    dim: int = 128,
) -> tuple[torch.Tensor, ...]:
    """Q, K, V, gate and beta with ``heads`` heads of width ``dim``. GDN uses slow decay (gates near
    -1e-4 per token), so entry states stay visible in every output row and checkpoint, and may group
    its value heads over ``key_heads``. KDA supports only ungrouped heads of width 128."""
    if family == "kda":
        if key_heads not in (None, heads) or dim != 128:
            raise ValueError("KDA test inputs have ungrouped heads of width 128")
        return make_kda_test_inputs(tokens, batch=batch, heads=heads, gate_scale=0.1, dtype=dtype)
    return make_gdn_test_inputs(
        tokens,
        batch=batch,
        key_heads=heads if key_heads is None else key_heads,
        value_heads=heads,
        key_dim=dim,
        gate_pattern="near_zero",
        dtype=dtype,
    )[:5]


def paged_operations(family: Literal["gdn", "kda"]) -> tuple[Callable, Callable]:
    """The family's public ``(paged_chunk, chunk)`` calls."""
    return (paged_chunk_gdn, chunk_gdn) if family == "gdn" else (paged_chunk_kda, chunk_kda)


def paged_chunk_reference(
    chunk: Callable,
    inputs: tuple[torch.Tensor, ...],
    cu_seqlens: torch.Tensor,
    pool: torch.Tensor,
    routes: torch.Tensor,
    has_initial_state: torch.Tensor | None,
    kernel_options: dict[str, object],
) -> tuple[torch.Tensor, torch.Tensor]:
    """The paged contract, computed by the unpaged ``chunk`` call on gathered seeds.

    Resumed positive routes seed from their slot and every other sequence from zeros. Null
    (non-positive) routes zero their output rows; every other route stores its final state into
    ``pool``, updated in place, unless its sequence is empty and resumed. Returns the output and
    the per-sequence final states.
    """
    loads = routes > 0 if has_initial_state is None else (routes > 0) & has_initial_state
    seed = torch.where(loads[:, None, None, None], pool[routes.clamp_min(0).long()].float(), 0)
    output, final = chunk(*inputs, seed, cu_seqlens=cu_seqlens, output_final_state=True, kernel_options=kernel_options)
    offsets, loaded = cu_seqlens.tolist(), loads.tolist()
    for sequence, slot in enumerate(routes.tolist()):
        start, end = offsets[sequence], offsets[sequence + 1]
        if slot <= 0:
            output[:, start:end] = 0
        elif start != end or not loaded[sequence]:
            pool[slot] = final[sequence]
    return output, final


def uncut_sequence_count() -> int:
    """A sequence count that fills the SM100 grid with two heads, so warpdrive drops the value-dimension split."""
    return torch.cuda.get_device_properties().multi_processor_count // 2 + 1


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


def clone_replay_state(replay: ReplayState) -> ReplayState:
    """An independent copy of every replay buffer."""
    return ReplayState(*(tensor.clone() for tensor in replay))


def zero_replay_state(
    family: Literal["gdn", "kda"], slots: int, heads: int = 2, dim: int = 128, key_heads: int | None = None
) -> ReplayState:
    """Empty replay buffers for ``slots`` slots in the family's layout (GDN: scalar gates, and
    ``key_heads`` Q/K heads when grouped)."""
    layout = ReplayState.slot_layout(heads, dim, key_heads=key_heads, scalar_gate=family == "gdn")
    return ReplayState(*(torch.zeros((slots, *shape), device="cuda", dtype=dtype) for shape, dtype in layout))
