"""Shared selection and output math for the Triton paged attention schedules."""

import triton
import triton.language as tl


@triton.jit
def window_start(position, WINDOW: tl.constexpr):
    """First window entry, before any alignment to shared sparse blocks."""
    return tl.maximum(position + 1 - WINDOW, 0)


@triton.jit
def selection_budget(length_ptr, topk, valid, HAS_TOPK_LENGTH: tl.constexpr):
    if HAS_TOPK_LENGTH:
        return tl.minimum(tl.maximum(tl.load(length_ptr, mask=valid, other=0), 0), topk)
    return topk


@triton.jit
def sink_weight(sink, m):
    """Weight of a base-2 sink under the running maximum; a +inf sink is that maximum."""
    return tl.where(sink == float("inf"), 1.0, tl.math.exp2(sink - m))


@triton.jit
def finish_attention(acc, m_i, l_i, sink_ptr, valid, HAS_SINK: tl.constexpr):
    """Normalize the value sum, including the optional zero-value sink once."""
    if HAS_SINK:
        sink = tl.load(sink_ptr, mask=valid, other=0.0).to(tl.float32)
        sink = sink * 1.4426950408889634
        m_new = tl.maximum(m_i, sink)
        alpha = tl.math.exp2(m_i - m_new)
        l_i = l_i * alpha + sink_weight(sink, m_new)
        # The unnormalized value sum can overflow even for finite BF16 inputs.
        acc = tl.where((sink == float("inf"))[:, None], 0.0, acc * alpha[:, None])
        m_i = m_new
    return tl.where(l_i[:, None] > 0, acc / l_i[:, None], 0.0), m_i, l_i


@triton.jit
def natural_lse(m, l):
    """Convert base-2 softmax statistics to natural-log LSE; an empty sum gives ``-inf``."""
    return tl.where(l > 0, (m + tl.math.log2(l)) * 0.6931471805599453, float("-inf"))
