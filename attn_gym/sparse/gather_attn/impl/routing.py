"""Schedule and index-format constraints shared by gather attention and its backends."""

from collections.abc import Sequence

import torch

from attn_gym._backends.arch import get_device_properties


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


def require_grouped_schedule(
    query: torch.Tensor, kv_tensors: Sequence[torch.Tensor], *, sliding_window_size: int
) -> None:
    """Raise unless the grouped Blackwell schedule can run these inputs.

    Reads metadata only; ``check_fused_inputs`` runs it for the public API and the forward
    operator and its fake. ``kv_tensors`` holds every key and value
    pool the kernels gather from in place; the backend makes the query contiguous itself.
    Head dimensions above 256 are excluded because separate K and V tiles then exceed shared
    memory, and the dense tiles' 128-row operands need datacenter Blackwell's shared memory.
    """
    head_dim = query.shape[-1]
    violation = None
    # Meta tensors trace shapes only, so only CUDA tensors have a GPU to check.
    if query.is_cuda and (properties := get_device_properties(query.device)).major != 10:
        violation = f"an SM100-family GPU, got SM{properties.major}{properties.minor}"
    elif query.dtype != torch.bfloat16:
        violation = f"bfloat16 inputs, got {query.dtype}"
    elif any(tensor.stride(-1) != 1 for tensor in kv_tensors):
        violation = "unit inner strides"
    elif head_dim % 16 or head_dim > 256:
        violation = f"head_dim <= 256 and divisible by 16, got {head_dim}"
    elif sliding_window_size > 2048:
        violation = f"sliding_window_size <= 2048, got {sliding_window_size}"
    if violation is not None:
        raise ValueError(
            "Triton gather_attn supports separate values and grouped KV heads only with "
            f"{violation}; use impl='reference'"
        )
