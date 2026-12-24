# Copyright (c) 2025 Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Types shared by public linear-attention operations."""

from enum import Enum
from typing import Literal, NamedTuple, TypedDict, get_args

import torch

from attn_gym.linear._delta_rule.constants import DEFAULT_CHUNK_SIZE
from attn_gym.types import (
    BATCH_INVARIANT_OPTION_SPEC,
    TUNING_OPTION_SPEC,
    BatchInvariantOptions,
    Impl,
    KernelOptionSpec,
    TuningOptions,
    resolve_impl,
)


class StateCheckpoints(NamedTuple):
    """Publish one selected prefix per sequence into a caller-owned recurrent-state pool.

    For sequence i, ``checkpoint_positions[i]`` counts new tokens in this call and
    ``checkpoint_slots[i]`` names the destination. Both are contiguous int32 vectors of
    shape ``[N]`` on the input device. Without replay, only positive multiples of 64
    within the sequence are written; other positions do not round down. Non-positive slots
    and inactive sequences do not write. An invalid position for a selected slot is a caller
    error: debug kernels can assert, and an untouched slot must not be published.

    With replay, the stored state is the last 64-token boundary reached by the requested
    position, counting the slot's previously buffered tokens. No state is published before
    the first completed chunk or past the sequence. To resume mid-chunk, the caller must also
    preserve the trailing replay inputs and count; an exact boundary needs a zero count.

    ``state_pool`` is an FP32 or BF16 ``[slots, H, V, K]`` tensor, contiguous within
    disjoint slots. It may be the running state cache, but no other input. Positive destination
    slots must be in bounds, distinct among writers and, if sharing the cache, not routed by
    this call. Neither request vector may overlap storage the call modifies (including replay
    counts). These are caller guarantees, not host-side checks of device values.

    Paged chunk calls use the same backend with or without checkpoints.
    """

    state_pool: torch.Tensor
    checkpoint_positions: torch.Tensor
    checkpoint_slots: torch.Tensor


class RawInputs(NamedTuple):
    """Gate parameters that mark ``q``, ``k``, ``gate`` and ``beta`` of a paged chunk call as raw projections.

    The warpdrive kernels apply these transforms themselves::

        gate = lower_bound * sigmoid(exp(A_log) * (gate + dt_bias))  # paged_chunk_kda, gate_transform(kind="bounded")
        gate = -exp(A_log) * softplus(gate + dt_bias)                # paged_chunk_gdn, gate_transform(kind="softplus")
        beta = sigmoid(beta)                                         # beta.float().sigmoid()
        q, k = x * rsqrt(sum(x**2) + 1e-6)                           # l2norm, over the last dimension

    ``A_log`` is FP32 shaped ``[H]`` and ``dt_bias`` FP32 shaped like one token's gate. Q, K, V, gate and beta share
    one dtype. They may be columns of a wider projection: Q, K, V and KDA's gate need 16-byte aligned rows, the
    per-head gate and beta only contiguous heads. Other layouts are copied. Raw calls need the warpdrive backend
    without ``replay_state``.

    KDA takes FP16 or BF16 and returns the bits of a call on inputs prepared by the operations named above.
    ``lower_bound`` is a finite, nonpositive Python number. The gates it bounds have the range limit of prepared
    ones: FP32 decay needs each aligned 16-token sum above ``-126 * ln(2)``, so at most about 5.45 per saturated
    token.

    GDN takes BF16, and ``lower_bound`` stays None. It applies the norms of Q and K to FP32 intermediate results
    instead of rounding normalized rows, so results differ from prepared ones by that rounding, about 0.5%
    (relative). ``paged_chunk_gdn`` therefore raises unless the call passes ``exact_raw_inputs=False``. Squared key
    norms must fit FP32.
    """

    A_log: torch.Tensor
    dt_bias: torch.Tensor
    lower_bound: float | None = None


class SpecDecodeCheckpoints(NamedTuple):
    """Select speculative decode in ``recurrent_gdn_decode`` or ``causal_conv1d_decode`` and
    name its checkpoint slots.

    ``packed_qkv`` holds ``N`` ragged verify rows (a token and its drafts) packed by the int32
    ``[N + 1]`` offsets ``cu_seqlens``. Row ``i`` starts from the state in
    ``state_indices[i]`` and writes the state after its token ``t`` to
    ``checkpoint_slots[i, t]``, an int32 ``[N, K]`` table that may be strided. Non-positive
    entries save nothing, and tokens past column ``K - 1`` still produce output but save
    nothing, so they never reach another row's slots. The read slot may also appear in the
    table: it is loaded before the row writes anything.

    A caller holding vLLM-style ``(state_table [N, K], num_accepted_tokens [N])`` buffers
    gathers the read slots once per step, before the layer loop, and passes ``state_table``
    as ``checkpoint_slots``::

        state_indices = state_table.gather(1, (num_accepted_tokens - 1).long()[:, None])[:, 0]

    For a short convolution of width ``W`` and ``k`` drafts per row (``K = k + 1``), checkpoints
    are ``[W - 1, C]`` slots of the same pool layout. Its histories after consecutive tokens
    share ``W - 2`` rows, so ``causal_conv1d_decode`` also takes a sliding view of a vLLM-style
    buffer, whose blocks hold ``W - 1 + k`` contiguous rows and start ``P`` elements apart. ``P`` may
    include padding: vLLM pads a hybrid model's state page to its attention page. A checkpoint one
    row after the previous token's writes only its newest row. With ``block = state_table[:, 0]``
    and null block zero, build both index tensors once per step, before the layer loop::

        S = math.gcd(P, C)            # slot spacing: C when P is a whole number of rows
        page, row = P // S, C // S    # in slots; dividing first keeps block * page in int32
        num_slots = (num_blocks - 1) * page + k * row + 1
        conv_state = conv_buffer.as_strided((num_slots, W - 1, C), (S, C, 1))
        live = (block > 0)[:, None]
        state_indices = torch.where(live[:, 0], block * page + (num_accepted_tokens - 1) * row, 0)
        steps = torch.arange(k + 1, device=block.device, dtype=torch.int32) * row
        checkpoint_slots = torch.where(live, block[:, None] * page + steps, 0)

    In general the convolution's pool is ``[num_slots, W - 1, C]`` with strides ``(S, C, 1)``:
    ``state[s, r, c]`` is element ``s * S + r * C + c``. ``S`` is the spacing of the places a slot
    may start::

        S >= C * (W - 1)       ordinary pool: separate slots, packed end to end when equal
        S == C                 sliding view: a slot may start at any row
        S < C, C % S == 0      sliding view over padded blocks: S = gcd(P, C) reaches every row
                               of every block, and most slot numbers go unused

    Any two slots ``a`` and ``b`` that one sequence reads or writes must be either::

        disjoint               abs(a - b) * S >= C * (W - 1)
        whole rows apart       (a - b) * S % C == 0

    so an element they share is the same channel in both. With ``W = 3`` and ``C = 4``::

        element          0  1  2  3 | 4  5  6  7 | 8  9 10 11
        slot a          c0 c1 c2 c3  c0 c1 c2 c3
        one row on                   c0 c1 c2 c3  c0 c1 c2 c3     ok
        half a row on         c0 c1  c2 c3 c0 c1  c2 c3           not allowed: threads race

    Where a sequence's checkpoint slots overlap, the later token's history wins. A slot one
    sequence writes must not overlap any slot another reads or writes, so sequences need distinct
    blocks. These device values are not checked.
    """

    cu_seqlens: torch.Tensor
    checkpoint_slots: torch.Tensor


class ReplayState(NamedTuple):
    """Persistent token cache used by replay-backed paged KDA and GDN.

    The Q, K, and V caches use BF16, gate and beta use FP32, and count uses int32.
    """

    q: torch.Tensor
    k: torch.Tensor
    v: torch.Tensor
    gate: torch.Tensor
    beta: torch.Tensor
    count: torch.Tensor

    @staticmethod
    def slot_layout(
        num_heads: int,
        head_dim: int,
        *,
        value_dim: int | None = None,
        key_heads: int | None = None,
        scalar_gate: bool = False,
    ) -> tuple[tuple[tuple[int, ...], torch.dtype], ...]:
        """Return per-slot (shape, dtype) pairs in q, k, v, gate, beta, count order.

        The slot dimension is excluded. Value width defaults to the key width, and ``key_heads``
        defaults to ``num_heads`` (the value-head count). Set ``scalar_gate=True`` for
        scalar-gate operations such as GDN, whose gate cache has shape ``(64, num_heads)``
        instead of ``(64, num_heads, head_dim)``. Count has one element per slot; paged replay
        also accepts a flat count vector.
        """
        value_dim = head_dim if value_dim is None else value_dim
        key_heads = num_heads if key_heads is None else key_heads
        if num_heads < 1 or head_dim < 1 or value_dim < 1 or key_heads < 1:
            raise ValueError("replay slot head count and dimensions must be positive")
        if num_heads % key_heads != 0:
            raise ValueError(f"num_heads ({num_heads}) must be divisible by key_heads ({key_heads})")
        value_token_heads = (DEFAULT_CHUNK_SIZE, num_heads)
        key = ((DEFAULT_CHUNK_SIZE, key_heads, head_dim), torch.bfloat16)
        gate_shape = value_token_heads if scalar_gate else (*value_token_heads, head_dim)
        return (
            key,
            key,
            ((*value_token_heads, value_dim), torch.bfloat16),
            (gate_shape, torch.float32),
            (value_token_heads, torch.float32),
            ((1,), torch.int32),
        )


Backend = Literal["auto", "fused", "warpdrive"]


class GDNDecodeKernelOptions(BatchInvariantOptions, total=False):
    """Backend and batch invariance for ordinary and speculative GDN decode."""

    backend: Backend
    """Use warpdrive automatically for 128-wide heads on supported NVIDIA GPUs,
    or request ``"warpdrive"`` or ``"fused"`` (Triton) explicitly. Changes rounding."""


class BackendOptions(TuningOptions, total=False):
    """Backend selection and tuning shared by optimized linear-attention operations."""

    backend: Backend
    """Choose the optimized chunk backend. With CuTeDSL and TVM-FFI installed, ``"auto"`` prefers warpdrive on
    SM100 and SM103, and on SM107 with CuTeDSL 4.8+.
    Set ``"warpdrive"`` or ``"fused"`` (Triton) to require that backend.
    See "Chunk backend selection" in ``docs/linear.md``."""


class SplitOptions(BackendOptions, total=False):
    """Plan options of chunk KDA and chunk GDN.

    The split schedules default to ``False`` and require explicit ``backend="warpdrive"``. The approximate
    forgetting-horizon split schedules reject calls with recurrent state; they help only when
    ``B * H`` does not fill the GPU and every head forgets quickly.
    """

    split_backward: bool
    """Split the backward recurrence."""

    split_forward: bool
    """Split the forward recurrence."""

    batch_invariant: bool
    """Keep a sequence's results bitwise independent of its neighbors on the same hardware and
    software. Covers outputs, final states and gradients; paged updates (including replay);
    and staged summaries and ``run``. The default is ``False``: plans follow the packed shape
    and SM count. With ``True``, warpdrive scans whole sequences and Triton uses pinned packed
    kernels without autotuning. Both backends scan summaries without splitting. This can be
    slower for a few long sequences. Do not combine this option with split schedules.
    See "Batch invariance" in ``docs/linear.md``."""


class DevicePlanOptions(TypedDict, total=False):
    """Replay-time scheduling shared by the non-staged chunk operations."""

    device_plan: bool
    """Under CUDA-graph capture, allow each replay to choose its forward schedule on the GPU
    from ``cu_seqlens`` rather than locking in one plan from the static shape at capture time.
    When a graph replays variable-length batches, uneven sequence lengths can split long
    sequences across SMs while balanced lengths scan each sequence whole.

    Default ``False``. Capture-only: eager calls accept and ignore it, and shapes where one
    schedule always wins still capture a single plan. Forward outputs, final states,
    checkpoints, and updated cache slots match the chosen schedule bit for bit, so they may
    round differently from ``device_plan=False``; backward is unaffected. ``chunk_kda`` with
    ``exact_recompute=True`` (the default when autograd records it) also keeps a single plan.
    Captures that branch on device allocate scratch for both schedules. Requires explicit
    ``"backend": "warpdrive"`` and excludes ``batch_invariant`` and ``split_forward``.
    See "Device plan choice" in ``docs/linear.md``."""


class GDNKernelOptions(SplitOptions, DevicePlanOptions, total=False):
    """Plan options of ``chunk_gdn`` and ``paged_chunk_gdn``."""


IntraChunkDtypes = Literal["tf32+bf16", "tf32", "bf16"]


class KDAStagedOptions(SplitOptions, total=False):
    """KDA backend controls and experimental scheduling options."""

    schedule: Literal["auto", "static", "persistent"]
    """Launch grids of the packed Triton kernels. On packed inputs it changes speed only.
    Set ``"persistent"`` for CUDA graphs whose replays can carry far fewer tokens than the
    captured capacity: the default static grid pays one CTA per capacity chunk even when empty,
    while the persistent grid strides over active work only and wins below ~1/4 of capacity
    active. It covers the W/U and output kernels, needs Hopper or newer, and makes a dense call
    run the packed kernels, which may round gradients differently. The warpdrive backend rejects
    ``"static"`` and ``"persistent"``: its grids follow the SM count and always stride over the
    active work only."""

    intra_chunk_dtypes: IntraChunkDtypes
    """Operand precision inside each warpdrive KDA chunk, in forward and backward. Changes
    rounding. The first dtype is for products of decayed queries and keys; the second is for the
    triangular solve and its contribution to the output. One dtype sets both. State products still
    use the Q/K/V kernel dtype, and all matrix products accumulate in FP32.

    BF16 kernels accept ``"tf32+bf16"`` (default), ``"tf32"`` or ``"bf16"``. FP16 kernels
    have one fixed set (TF32 decay products, FP16 solve and state operands) and reject the
    option. Replay casts Q/K/V to BF16 before choosing. Triton rejects the option; the reference
    implementation validates and ignores it.
    See "Operand precision" in ``docs/linear.md``."""

    exact_recompute: bool
    """Keep a warpdrive forward off the shared-prep plan, whose states the backward's recompute does
    not reproduce. Changes rounding. Omit to infer from grad mode: ``True`` when autograd records the
    forward (under ``torch.compile``, while tracing).

    With ``True`` the warpdrive KDA forward runs the per-tile kernels its backward recomputes,
    and an uncut forward hands a chain backward its FP32 states at the backward's piece starts,
    so the recomputed states match the forward's bit for bit. ``split_backward`` is the exception: it
    rebuilds states approximately from a warmup window.
    With ``False`` a small pack may share one prep pass between its two value tiles even under
    autograd: faster, but that forward rounds its chunk states apart from the recompute, so its
    gradients are not exactly those of its output. ``split_forward`` never shares prep, and its
    backward differentiates the unsplit recurrence, so there ``True`` changes nothing.

    ``chunk_kda_prepare`` infers the option at ``prepare``; a caller that differentiates ``run``
    inside its own autograd function, where grad mode is off, passes ``True`` (as
    ``context_parallel_kda`` does). Triton rejects the option, and so does paged KDA, which has no
    backward. See "Operand precision" in ``docs/linear.md``."""


class KernelOptions(KDAStagedOptions, DevicePlanOptions, total=False):
    """Options of ``chunk_kda`` and ``paged_chunk_kda``."""


class L2NormKernelOptions(TuningOptions, BatchInvariantOptions, total=False):
    """L2 normalization always fixes forward order. Batch invariance also pins backward."""


class RecurrentKernelOptions(TuningOptions, total=False):
    """Options shared by the fused ``recurrent_gdn`` and ``recurrent_kda`` scans."""

    batch_invariant: bool
    """Keep output and final-state bits identical across batches on the same GPU model and
    software stack. Defaults to ``False`` for speed; ``"autotune": False`` alone is not enough.
    Token-by-token equivalence requires FP32 state; BF16 state rounds between calls.
    Autotuning and prefetching remain available. Fused decode has its own invariant mode;
    the two operations need not agree bit for bit.
    See ``docs/determinism.md`` for the full contract and performance costs."""


# Accepted values and defaults of the option dicts above; see ``KernelOptionSpec``.
GDN_DECODE_OPTION_SPEC: KernelOptionSpec = {
    **BATCH_INVARIANT_OPTION_SPEC,
    "backend": (get_args(Backend), "auto"),
}
SPLIT_OPTION_SPEC: KernelOptionSpec = {
    **TUNING_OPTION_SPEC,
    "backend": (get_args(Backend), "auto"),
    "split_backward": (bool, False),
    "split_forward": (bool, False),
    **BATCH_INVARIANT_OPTION_SPEC,
}
DEVICE_PLAN_OPTION_SPEC: KernelOptionSpec = {"device_plan": (bool, False)}
GDN_KERNEL_OPTION_SPEC: KernelOptionSpec = {**SPLIT_OPTION_SPEC, **DEVICE_PLAN_OPTION_SPEC}
KDA_STAGED_OPTION_SPEC: KernelOptionSpec = {
    **SPLIT_OPTION_SPEC,
    "schedule": (("auto", "static", "persistent"), "auto"),
    # ``None``: the default by input dtype (``resolve_intra_chunk_dtypes``, ``kda/validation.py``).
    "intra_chunk_dtypes": (get_args(IntraChunkDtypes), None),
    # ``None``: inferred from grad mode at the call (``chunk_forward``, ``chunk_kda_prepare``).
    "exact_recompute": (bool, None),
}
KERNEL_OPTION_SPEC: KernelOptionSpec = {**KDA_STAGED_OPTION_SPEC, **DEVICE_PLAN_OPTION_SPEC}
RECURRENT_OPTION_SPEC: KernelOptionSpec = {**TUNING_OPTION_SPEC, **BATCH_INVARIANT_OPTION_SPEC}
L2NORM_OPTION_SPEC: KernelOptionSpec = {**TUNING_OPTION_SPEC, **BATCH_INVARIANT_OPTION_SPEC}


class GateTransform(str, Enum):
    """Pointwise transform from a raw gate projection to a natural-log decay.

    Both kinds apply to per-head (``[B, T, H]``) and per-channel (``[B, T, H, D]``) gates;
    the kind is independent of the gate shape.
    """

    BOUNDED = "bounded"  # lower_bound * sigmoid(exp(A_log) * (raw_gate + dt_bias))
    SOFTPLUS = "softplus"  # -exp(A_log) * softplus(raw_gate + dt_bias)


def resolve_gate_transform(kind: GateTransform | str) -> GateTransform:
    """Normalize a gate transform selector and report the valid values."""
    try:
        return GateTransform(kind)
    except ValueError:
        valid = ", ".join(repr(member.value) for member in GateTransform)
        raise ValueError(f"unknown gate transform kind {kind!r}; expected one of {valid}") from None


__all__ = [
    "BackendOptions",
    "GDNDecodeKernelOptions",
    "GDNKernelOptions",
    "GateTransform",
    "Impl",
    "KDAStagedOptions",
    "KernelOptions",
    "L2NormKernelOptions",
    "RawInputs",
    "RecurrentKernelOptions",
    "ReplayState",
    "SpecDecodeCheckpoints",
    "SplitOptions",
    "StateCheckpoints",
    "TuningOptions",
    "resolve_gate_transform",
    "resolve_impl",
]
