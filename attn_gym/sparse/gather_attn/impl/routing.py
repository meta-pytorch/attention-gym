"""Schedule and index-format constraints shared by gather attention and its backends."""

from collections.abc import Sequence

import torch

from attn_gym._backends.arch import _SM100_FAMILY, get_device_properties


def query_map_offset_dtype(seq_len: int, topk: int) -> torch.dtype:
    """Query IDs are int32; exclusive offsets may reach seq_len * topk."""
    if topk and seq_len > 2**31:
        raise ValueError("Gather reverse-map query IDs must fit in int32.")
    return torch.int32 if seq_len * topk < 2**31 else torch.int64


def uses_grouped_schedule(heads: int, kv_heads: int, separate_values: bool) -> bool:
    """Whether inputs need the Triton grouped schedule: separate values or 1 < kv_heads < heads.

    Backend choice, the forward schedule, the forward's query map, and the backward launcher
    all route on this one predicate so they cannot disagree.
    """
    return separate_values or kv_heads not in (1, heads)


def grouped_schedule_violation(
    query: torch.Tensor, kv_tensors: Sequence[torch.Tensor], *, sliding_window_size: int
) -> str | None:
    """Return the first Triton grouped-schedule constraint violated by these inputs, or None."""
    head_dim = query.shape[-1]
    # Meta tensors trace shapes only, so only CUDA tensors have a GPU to check.
    if (
        query.is_cuda
        and (
            (properties := get_device_properties(query.device)).major,
            properties.minor,
        )
        not in _SM100_FAMILY
    ):
        return f"an SM100-family GPU, got SM{properties.major}{properties.minor}"
    if query.dtype != torch.bfloat16:
        return f"bfloat16 inputs, got {query.dtype}"
    if any(tensor.stride(-1) != 1 for tensor in kv_tensors):
        return "unit inner strides"
    if head_dim % 16 or head_dim > 256:
        return f"head_dim <= 256 and divisible by 16, got {head_dim}"
    if sliding_window_size > 2048:
        return f"sliding_window_size <= 2048, got {sliding_window_size}"
    return None


def require_grouped_schedule(
    query: torch.Tensor, kv_tensors: Sequence[torch.Tensor], *, sliding_window_size: int
) -> None:
    """Raise unless the grouped Blackwell schedule can run these inputs.

    Reads metadata only; ``check_fused_inputs`` runs it for the forward operator and its
    fake. ``kv_tensors`` holds every key and value
    pool the kernels gather from in place; the backend makes the query contiguous itself.
    Head dimensions above 256 are excluded because separate K and V tiles then exceed shared
    memory, and the dense tiles' 128-row operands need datacenter Blackwell's shared memory.
    """
    violation = grouped_schedule_violation(query, kv_tensors, sliding_window_size=sliding_window_size)
    if violation is not None:
        raise ValueError(
            "Triton gather_attn supports separate values and grouped KV heads only with "
            f"{violation}; use impl='reference'"
        )


def shared_kv_schedule_supported(
    query: torch.Tensor,
    sparse_kv: torch.Tensor,
    local_kv: torch.Tensor | None,
    sliding_window_size: int,
    query_rope: torch.Tensor | None = None,
    sparse_rope: torch.Tensor | None = None,
    local_rope: torch.Tensor | None = None,
    *,
    require_unit_query_stride: bool = True,
) -> bool:
    """Whether Triton's shared-KV schedule supports these device, layout, and shape metadata."""
    _, heads, _, head_dim = query.shape
    rope_tensors = (sparse_rope, local_rope) if sliding_window_size else (sparse_rope,)
    rope_ok = query_rope is None or (
        query_rope.shape[-1] in (16, 32, 64, 128)
        and query_rope.dtype == torch.bfloat16
        and all(
            rope is not None
            and rope.dtype == torch.bfloat16
            and rope.shape[-1] == query_rope.shape[-1]
            and (rope.shape[1] == 1 or rope.stride(1) == 0)
            for rope in rope_tensors
        )
    )
    return (
        query.dtype == torch.bfloat16
        and (sparse_kv.shape[1] == 1 or sparse_kv.stride(1) == 0)
        and (not require_unit_query_stride or query.stride(-1) == 1)
        and sparse_kv.stride(-1) == 1
        # Without a window the kernels never read local KV, so it may be absent.
        and (
            sliding_window_size == 0
            or (
                local_kv is not None
                and (local_kv.shape[1] == 1 or local_kv.stride(1) == 0)
                and local_kv.stride(-1) == 1
            )
        )
        and (1 if query_rope is not None else 16) <= heads <= 128
        and head_dim % 16 == 0
        and (head_dim <= 128 or head_dim == 512)
        and rope_ok
        and sliding_window_size <= 2048
        and (not query.is_cuda or get_device_properties(query.device).major >= 8)
    )
