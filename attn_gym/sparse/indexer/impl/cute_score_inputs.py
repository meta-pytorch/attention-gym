"""Symbolic operands shared by the dense ordinary and MXFP8 scorer compilers."""

from typing import TYPE_CHECKING

import cutlass
from cutlass import cute

from attn_gym._backends.cute import TMA_ALIGNMENT_BYTES
from attn_gym.warpdrive.cache import make_fake_strided_tensor

if TYPE_CHECKING:
    from cutlass.cute.runtime import _FakeTensor


def fake_score_operands(
    io_dtype: type,
    weight_dtype: type,
    heads: int,
    head_dim: int,
    use_int64_offsets: bool,
    contiguous_weight_heads: bool,
) -> tuple["_FakeTensor", "_FakeTensor", "_FakeTensor", "_FakeTensor"]:
    sym = cute.sym_int64 if use_int64_offsets else cute.sym_int
    batch, tokens, candidates, pairs = sym(), sym(), sym(), sym()
    q = make_fake_strided_tensor(
        io_dtype,
        (batch, tokens, heads, head_dim),
        stride_divisibility=TMA_ALIGNMENT_BYTES // (io_dtype.width // 8),
        use_int64_strides=use_int64_offsets,
    )
    k = make_fake_strided_tensor(
        io_dtype,
        (batch, candidates, head_dim),
        stride_divisibility=TMA_ALIGNMENT_BYTES // (io_dtype.width // 8),
        use_int64_strides=use_int64_offsets,
    )
    weights = make_fake_strided_tensor(
        weight_dtype,
        (batch, tokens, heads),
        contiguous_dim=-1 if contiguous_weight_heads else None,
        use_int64_strides=use_int64_offsets,
    )
    scores = cute.runtime.make_fake_compact_tensor(
        cutlass.Float32,
        (pairs, 2, candidates),
        stride_order=(2, 1, 0),
        assumed_align=TMA_ALIGNMENT_BYTES,
        use_32bit_stride=not use_int64_offsets,
    )
    return q, k, weights, scores
