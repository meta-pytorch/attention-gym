"""Range fixtures shared by the Mamba2 backward and exact gate crossing tests."""

import math

import torch

LN2 = math.log(2)
# One rounding to the activation dtype, plus the FP32 decay sums.
RTOL = 2**-7
# FP64 values below FP32's normal range may flush.
ATOL = 2.0**-126


def _zeros(tokens, dim=64, dtype=torch.bfloat16):
    return torch.zeros(1, tokens, 1, dim, dtype=dtype)


def _case(tokens, dt, A, dtype=torch.bfloat16, *, initial_state=False, final=False, state_dim=64):
    """Zero x, B, C and cotangents for one head with P = 64, filled in by each case."""
    inputs = {
        "x": _zeros(tokens, dtype=dtype),
        "dt": torch.tensor(dt, dtype=torch.float32).view(1, tokens, 1),
        "A": torch.full((1,), A),
        "B": _zeros(tokens, state_dim, dtype),
        "C": _zeros(tokens, state_dim, dtype),
    }
    if initial_state:
        inputs["initial_state"] = torch.zeros(1, 1, 64, state_dim)
    cot = [_zeros(tokens, dtype=dtype)]
    if final:
        cot.append(torch.zeros(1, 1, 64, state_dim))
    return inputs, cot


def fp16_dp_tile(balanced):
    """One FP16 token, ``B = C = e_0 / 64``: ``dO x^T = 65536`` exceeds FP16 while ``dB_0 =
    dC_0 = 1024``. Balanced: ``x = dy = 32`` per channel; unbalanced: ``x = 1024``, ``dy = 1``."""
    inputs, cot = _case(1, [1.0], -1.0, torch.float16)
    inputs["B"][..., 0] = inputs["C"][..., 0] = 1 / 64
    inputs["x"].fill_(32.0 if balanced else 1024.0)
    cot[0].fill_(32.0 if balanced else 1.0)
    return inputs, cot


def fp16_score_tile(balanced):
    """One FP16 token with ``QK dt = 65536`` (beyond FP16), ``x = 2**-4`` and ``dy = 2**-8``:
    ``dx = 256``. Balanced: ``C = B = 32`` on all 64 features; unbalanced: ``C = 2**12``,
    ``B = 16`` on one."""
    inputs, cot = _case(1, [1.0], -1.0, torch.float16)
    if balanced:
        inputs["B"].fill_(32.0)
        inputs["C"].fill_(32.0)
    else:
        inputs["C"][..., 0] = 2.0**12
        inputs["B"][..., 0] = 16.0
    inputs["x"].fill_(2.0**-4)
    cot[0].fill_(2.0**-8)
    return inputs, cot


def fp16_state_tile(balanced):
    """One FP16 token whose final-state cotangent ``2**20`` (beyond FP16) the write reads, with
    an initial state: ``dB_0 = 2**20 x_0`` and ``dx_0 = 2**20 B_0``. Balanced: ``x_0 = B_0 =
    2**-10``; unbalanced: ``x_0 = 2**-14``, ``B_0 = 2**-6``."""
    inputs, cot = _case(1, [1.0], -1.0, torch.float16, initial_state=True, final=True)
    inputs["x"][..., 0] = 2.0**-10 if balanced else 2.0**-14
    inputs["B"][..., 0] = 2.0**-10 if balanced else 2.0**-6
    cot[1][0, 0, 0, 0] = 2.0**20
    return inputs, cot


def causal_mask(balanced):
    """Two tokens, ``C_0 B_1`` beyond FP32 on one feature and ``B_0 = C_1 = 0``: every causal
    score is zero, and the masked noncausal one must not turn into ``0 * inf``."""
    inputs, cot = _case(2, [1.0, 1.0], -1.0)
    inputs["C"][0, 0, 0, 0] = 2.0**70 if balanced else 2.0**120
    inputs["B"][0, 1, 0, 0] = 2.0**70 if balanced else 2.0**20
    inputs["x"][..., 0] = 1
    cot[0][..., 0] = 1
    return inputs, cot


def steep_score(balanced):
    """``g_1 - g_0 = -155`` (log2) between two tokens with ``x_0 = 1``, a zero trainable initial
    state and a ``2**120`` product spread over ``B_0 C_1`` and ``dy_1``. Balanced: ``B_0 = C_1
    = 2**60``, ``dy_1 = 1``; unbalanced: ``B_0 = C_1 = 1``, ``dy_1 = 2**120``."""
    inputs, cot = _case(2, [1.0, 155 * LN2], -1.0, initial_state=True)
    scale = 2.0**60 if balanced else 1.0
    inputs["B"][0, 0, 0, 0] = inputs["C"][0, 1, 0, 0] = scale
    inputs["x"][0, 0, 0, 0] = 1
    cot[0][0, 1] = 1 if balanced else 2.0**120
    return inputs, cot


def dp_step(balanced):
    """``dA_10 E_10 dt_0 = 2**70 2**-64 2**60``: ``dC_1 = 2**66``, where ``dA dt`` overflows
    first. Unbalanced moves the ``2**70`` from ``dy_1`` to ``x_0``."""
    inputs, cot = _case(2, [2.0**60, 64 * LN2 * 2.0**60], -(2.0**-60))
    inputs["B"][0, 0, 0, 0] = 1
    inputs["x"][0, 0, 0, 0] = 1 if balanced else 2.0**70
    cot[0][0, 1, 0, 0] = 2.0**70 if balanced else 1
    return inputs, cot


def final_state_write(balanced):
    """A final-state cotangent read by the write of token 0 across a ``2**-155`` decay with
    ``dt_0 = 2**120``: ``dB_0 = dt_0 2^(g_1 - g_0) <x_0, dS> = 2**-35``; unbalanced swaps ``x``
    and ``B`` so the same value reaches ``dx_0``."""
    inputs, cot = _case(2, [2.0**120, 155 * LN2 * 2.0**120], -(2.0**-120), final=True)
    if balanced:
        inputs["x"][0, 0, 0, 0] = 1
    else:
        inputs["B"][0, 0, 0, 0] = 1
    cot[1][0, 0, 0, 0] = 1
    return inputs, cot


def final_state_step(balanced):
    """``x_0 = 1``, a ``2**70`` final-state cotangent, ``dt_0 = 2**60`` and a ``2**-64`` tail
    decay: ``dB_0 = 2**66``, where ``dt_0 <x_0, dS>`` alone overflows. Unbalanced moves the
    ``2**70`` to ``x_0``."""
    inputs, cot = _case(2, [2.0**60, 64 * LN2 * 2.0**60], -(2.0**-60), final=True)
    inputs["x"][0, 0, 0, 0] = 1 if balanced else 2.0**70
    cot[1][0, 0, 0, 0] = 2.0**70 if balanced else 1
    return inputs, cot


def undecayed_write(balanced):
    """A ``2**80`` write ``x_0 B_0`` contracted with a ``2**80`` final-state cotangent across a
    ``2**-100`` decay: ``dB_0 = 2**66``. Unbalanced puts the ``2**80`` in ``B_0`` instead of
    ``x_0``, giving ``dx_0 = 2**66``."""
    inputs, cot = _case(2, [1.0, 100 * LN2], -1.0, initial_state=True, final=True)
    if balanced:
        inputs["x"][:, 0] = 2.0**80
        inputs["B"].fill_(1.0)
    else:
        inputs["x"][:, 0] = 1.0
        inputs["B"][:, 0] = 2.0**80
    cot[1].fill_(2.0**80)
    return inputs, cot


def undecayed_state(balanced):
    """An entry state contracted with a final-state cotangent across a ``2**-155`` decay: their
    ``2**160`` product overflows FP32 before the decay brings dt and dA back. Balanced: both
    ``2**80``; unbalanced: ``2**40`` and ``2**120``."""
    inputs, cot = _case(64, [155 * LN2 / 64] * 64, -1.0, initial_state=True, final=True)
    inputs["initial_state"].fill_(2.0**80 if balanced else 2.0**40)
    cot[1].fill_(2.0**80 if balanced else 2.0**120)
    return inputs, cot


def steep_entry_state(balanced):
    """An entry state decayed by ``2**-155`` over one chunk and read by the last output:
    balanced ``2**60`` state and cotangent give ``d_initial = 2**-95``; unbalanced ``2**20``
    and ``2**100`` give ``2**-55``."""
    inputs, cot = _case(64, [155 * LN2 / 64] * 64, -1.0, initial_state=True)
    inputs["C"].fill_(1.0)
    inputs["initial_state"].fill_(2.0**60 if balanced else 2.0**20)
    cot[0][0, -1] = 2.0**60 if balanced else 2.0**100
    return inputs, cot


def subnormal_step(balanced):
    """A subnormal FP32 ``dt_0 = 2**-127`` writing token 0, read by a ``2**40`` final-state
    cotangent across a near-unit decay: ``dB_0 = dt_0 <x_0, dS> = 2**-87`` (a flushed
    ``log2 dt_0`` zeroed it). Unbalanced swaps ``x`` and ``B`` so the same value reaches
    ``dx_0``."""
    inputs, cot = _case(2, [2.0**-127, 2.0**-10], -1.0, final=True)
    if balanced:
        inputs["x"][0, 0, 0, 0] = 1
    else:
        inputs["B"][0, 0, 0, 0] = 1
    cot[1][0, 0, 0, 0] = 2.0**40
    return inputs, cot


CASES = {
    fn.__name__: fn
    for fn in (
        fp16_dp_tile,
        fp16_score_tile,
        fp16_state_tile,
        causal_mask,
        steep_score,
        dp_step,
        final_state_write,
        final_state_step,
        undecayed_write,
        undecayed_state,
        steep_entry_state,
        subnormal_step,
    )
}
# (case, balanced, gradient) pairs out of the documented range (docs/linear.md, "Mamba2
# precision"): a steep in-chunk decay narrowed into a 16-bit MMA operand (the dP, dO' or A' tile)
# flushes a term that the other operand, B, C or dy, would bring back into range.
TILE_DECAY = "a steep in-chunk decay flushes the 16-bit {} tile before the MMA restores it"
LIMITS = {
    ("steep_score", True, "B"): TILE_DECAY.format("dP"),
    ("steep_score", True, "C"): TILE_DECAY.format("dP"),
    ("steep_score", True, "initial_state"): TILE_DECAY.format("dO'"),
}
