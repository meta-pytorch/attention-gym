"""Caller-owned outputs (``out=``) for the paged chunk operations."""

from __future__ import annotations

import importlib
from collections import UserString
from functools import partial
from unittest.mock import Mock

import pytest
import torch

from attn_gym.linear import StateCheckpoints, paged_chunk_kda
from attn_gym.linear._delta_rule import paged_call
from attn_gym.linear._delta_rule.paged_state import tensors_overlap
from attn_gym.testing import (
    assert_bitwise,
    clone_replay_state,
    cumulative_sequence_offsets,
    int32_tensor,
    make_paged_test_inputs,
    paged_operations,
    unstorable_outputs,
    zero_replay_state,
)

HEADS, DIM = 2, 128
ROW = HEADS * DIM
SENTINEL = 7.0
BF16 = {"dtype": torch.bfloat16, "device": "cuda"}
# A long sequence the warpdrive planners chain on a full SM100 grid, and a mixed pack with an
# empty sequence, a null route and spare token capacity past cu_seqlens[-1].
PACKS = {
    "long": ((4096,), [1], 0),
    "mixed": ((1000, 0, 300, 64), [1, 2, -1, 3], 37),
}
FAMILIES = ["gdn", "kda"]
pytestmark = pytest.mark.usefixtures("cuda")


def _options(backend: str) -> dict[str, object]:
    return {"backend": backend} if backend == "warpdrive" else {"backend": backend, "autotune": False}


def _paged(family: str):
    return paged_operations(family)[0]


def _pool(slots: int) -> torch.Tensor:
    return torch.randn(slots, HEADS, DIM, DIM, device="cuda") * 0.01


def _rows(buffer: torch.Tensor) -> torch.Tensor:
    """``[1, T, H, V]`` token rows over the leading ``ROW`` columns of a ``[T, >= ROW]`` buffer."""
    return buffer[:, :ROW].unflatten(-1, (HEADS, DIM)).unsqueeze(0)


def _routed_rows(tensor: torch.Tensor, dtype: torch.dtype = torch.bfloat16, tokens: int = 64) -> torch.Tensor:
    """The first ``tokens`` token rows of slot 1's storage, viewed as ``dtype``."""
    return tensor[1].view(dtype).flatten()[: tokens * ROW].view(1, tokens, HEADS, DIM)


# Padded rows on the chained pack (warpdrive's chain bundle) and compact rows on the mixed one; padded
# rows through the warmup bundle run in ``test_out_packs_dense_batches`` and
# ``test_out_shares_storage_with_disjoint_operands``.
@pytest.mark.parametrize(("pack", "gap"), [("long", 64), ("mixed", 0)], ids=["long-gapped", "mixed-compact"])
@pytest.mark.parametrize("family", FAMILIES)
@torch.no_grad()
def test_out_slice_matches_returned_output(family, checkpoint_backend, pack, gap, monkeypatch) -> None:
    lengths, slots, spare = PACKS[pack]
    tokens = sum(lengths) + spare
    inputs = make_paged_test_inputs(family, tokens)
    cu = cumulative_sequence_offsets(lengths)
    routes = int32_tensor(slots)
    pool = _pool(len(lengths) + 2)
    expected_pool = pool.clone()
    paged, opts = _paged(family), _options(checkpoint_backend)
    expected = paged(*inputs, expected_pool, routes, cu_seqlens=cu, kernel_options=opts)
    # A slice of a larger serving buffer whose token rows may be padded (an aligned token stride
    # wider than H * V): rows before and after it, and the padding, must stay untouched.
    offset = 8
    buffer = torch.full((offset + tokens + 5, ROW + gap), SENTINEL, **BF16)
    out = _rows(buffer[offset : offset + tokens])
    chains, chained = [], False
    if checkpoint_backend == "warpdrive":
        # Where the planner chains the pack (the long one on a full SM100 grid), the driver
        # must run the chain into ``out``.
        from attn_gym.linear._delta_rule.warpdrive.drivers import gdn as gdn_driver
        from attn_gym.linear._delta_rule.warpdrive.drivers import kda as kda_driver

        driver = gdn_driver if family == "gdn" else kda_driver
        chained = bool(driver.ForwardPlan.build(tokens, len(lengths), HEADS, DIM, "cuda").chain)
        run_chain = driver.run_chain_forward
        monkeypatch.setattr(driver, "run_chain_forward", lambda *a, **kw: chains.append(1) or run_chain(*a, **kw))
    result = paged(*inputs, pool, routes, cu_seqlens=cu, kernel_options=opts, out=out)
    assert result is out
    assert len(chains) == chained
    end = int(cu[-1])
    assert_bitwise((out[:, :end], pool), (expected[:, :end], expected_pool), "output and pool")
    assert torch.all(buffer[:offset] == SENTINEL) and torch.all(buffer[offset + tokens :] == SENTINEL)
    assert torch.all(buffer[:, ROW:] == SENTINEL)
    for sequence, slot in enumerate(slots):
        if slot <= 0:
            assert torch.all(out[:, cu[sequence] : cu[sequence + 1]] == 0)


@pytest.mark.parametrize("shape", [(2, 192), (2, 1), (1, 1)], ids=["prefill", "decode", "one-token"])
@pytest.mark.parametrize("family", FAMILIES)
@torch.no_grad()
def test_out_packs_dense_batches(family, checkpoint_backend, shape) -> None:
    """Dense batch rows taken from a buffer with padded token rows. One-token rows come from
    ``unsqueeze(1)``, whose size-one token axis carries no layout; a single token's row stride is
    unused, so an unaligned one is accepted."""
    batch, tokens = shape
    inputs = make_paged_test_inputs(family, tokens, batch=batch)
    routes = torch.arange(batch, 0, -1, dtype=torch.int32, device="cuda")
    pool = _pool(batch + 1)
    expected_pool = pool.clone()
    paged, opts = _paged(family), _options(checkpoint_backend)
    expected = paged(*inputs, expected_pool, routes, kernel_options=opts)
    if batch * tokens == 1:
        buffer = torch.full((2, ROW + 1), SENTINEL, **BF16)
        out = buffer.as_strided((1, 1, HEADS, DIM), (ROW + 1, ROW + 1, DIM, 1))
    else:
        buffer = torch.full((batch * tokens, ROW + 64), SENTINEL, **BF16)
        rows = _rows(buffer)[0]
        out = rows.unsqueeze(1) if tokens == 1 else rows.unflatten(0, (batch, tokens))
    assert paged(*inputs, pool, routes, kernel_options=opts, out=out) is out
    assert_bitwise((out, pool), (expected, expected_pool), "output and pool")
    assert torch.all(buffer[:, ROW:] == SENTINEL)


@pytest.mark.parametrize("family", FAMILIES)
@torch.no_grad()
def test_out_ignores_a_single_heads_stride(family, checkpoint_backend) -> None:
    """With one head, each token's row is contiguous whatever the unused head stride, as in a
    transposed ``[1, H, T, V]`` buffer."""
    inputs = make_paged_test_inputs(family, 64, heads=1)
    routes = torch.ones(1, dtype=torch.int32, device="cuda")
    pool = torch.randn(2, 1, DIM, DIM, device="cuda") * 0.01
    expected_pool = pool.clone()
    paged, opts = _paged(family), _options(checkpoint_backend)
    expected = paged(*inputs, expected_pool, routes, kernel_options=opts)
    out = torch.empty(1, 1, 64, DIM, **BF16).transpose(1, 2)
    assert paged(*inputs, pool, routes, kernel_options=opts, out=out) is out
    assert_bitwise((out, pool), (expected, expected_pool), "output and pool")


@pytest.mark.parametrize("gap", [0, 64], ids=["compact", "gapped"])
@pytest.mark.parametrize("family", FAMILIES)
@torch.no_grad()
def test_out_with_replay_matches_returned_output(family, checkpoint_backend, gap) -> None:
    """Replay routes its output through its own packs; ``out`` must still receive it, for a
    streaming prefill that leaves unfinished chunks and a decode step that completes none, in
    token rows that may be padded."""
    paged, opts = _paged(family), _options(checkpoint_backend)
    replay, pool = zero_replay_state(family, 3), _pool(3)
    routes = int32_tensor([2, 1])
    expected_replay, expected_pool = clone_replay_state(replay), pool.clone()
    steps = (
        (make_paged_test_inputs(family, 300), {"cu_seqlens": cumulative_sequence_offsets([200, 100])}),
        (make_paged_test_inputs(family, 1, batch=2), {}),
    )
    for inputs, extra in steps:
        expected = paged(*inputs, expected_pool, routes, kernel_options=opts, replay_state=expected_replay, **extra)
        buffer = torch.full((expected.shape[0] * expected.shape[1], ROW + gap), SENTINEL, **BF16)
        out = _rows(buffer).view(expected.shape)
        result = paged(*inputs, pool, routes, kernel_options=opts, replay_state=replay, out=out, **extra)
        assert result is out
        assert_bitwise((out, pool, *replay), (expected, expected_pool, *expected_replay), "output, pool and replay")
        assert torch.all(buffer[:, ROW:] == SENTINEL)


@pytest.mark.parametrize("replay", [False, True], ids=["plain", "replay"])
@torch.no_grad()
def test_kda_out_receives_cast_fp32_output(requires_blackwell, replay) -> None:
    pytest.importorskip("cutlass.cute")
    tokens = 250 if replay else 256  # replay leaves an unfinished chunk
    inputs = make_paged_test_inputs("kda", tokens, dtype=torch.float32)
    cu = cumulative_sequence_offsets([tokens])
    routes = torch.ones(1, dtype=torch.int32, device="cuda")
    pool = torch.zeros(2, HEADS, DIM, DIM, device="cuda")
    replay_state = zero_replay_state("kda", 2) if replay else None
    expected_replay = clone_replay_state(replay_state) if replay else None
    expected_pool = pool.clone()
    opts = _options("warpdrive")
    expected = paged_chunk_kda(
        *inputs, expected_pool, routes, cu_seqlens=cu, kernel_options=opts, replay_state=expected_replay
    )
    out = torch.empty_like(expected)
    paged_chunk_kda(*inputs, pool, routes, cu_seqlens=cu, kernel_options=opts, replay_state=replay_state, out=out)
    assert_bitwise((out, pool), (expected, expected_pool), "output and pool")
    if replay:
        assert_bitwise(tuple(replay_state), tuple(expected_replay), "replay")


@pytest.mark.parametrize("family", FAMILIES)
@torch.no_grad()
def test_fresh_output_is_compact_for_head_major_value(family, checkpoint_backend) -> None:
    """Without ``out`` the call returns a contiguous output whatever V's layout, with the bits of
    a token-major V."""
    q, k, v, gate, beta = make_paged_test_inputs(family, 128)
    cu = cumulative_sequence_offsets([64, 64])
    routes = int32_tensor([1, 2])
    pool = _pool(3)
    paged, opts = _paged(family), _options(checkpoint_backend)
    expected = paged(q, k, v, gate, beta, pool.clone(), routes, cu_seqlens=cu, kernel_options=opts)
    head_major = v.transpose(1, 2).contiguous().transpose(1, 2)
    output = paged(q, k, head_major, gate, beta, pool, routes, cu_seqlens=cu, kernel_options=opts)
    assert output.is_contiguous()
    assert_bitwise(output, expected, "output")


# Both public calls check ``out`` through ``validate_paged_chunk_call`` before they select a
# backend, so one backend covers all and the cases alternate between the families.
@pytest.mark.parametrize(
    ("family", "bad"),
    [
        ("gdn", "misaligned_base"),
        ("kda", "misaligned_token_stride"),
        ("gdn", "dtype"),
        ("kda", "shape"),
        ("gdn", "head_rows"),
        ("kda", "batch_rows"),
        ("gdn", "overlapping_token_rows"),
        ("kda", "zero_token_stride"),
        ("gdn", "requires_grad"),
        ("kda", "inference_tensor"),
    ],
)
def test_out_rejects_unusable_outputs_before_the_update(family, bad) -> None:
    """These outputs are rejected before the pool advances, including the ones whose copy into
    ``out`` would silently overwrite rows or fail after the update."""
    batch = 2 if bad == "batch_rows" else 1
    inputs = make_paged_test_inputs(family, 64, batch=batch)
    shape = (batch, 64, HEADS, DIM)
    with torch.inference_mode():
        inference_tensor = torch.empty(shape, **BF16)
    out = {
        **unstorable_outputs(shape),
        "misaligned_token_stride": torch.empty(*shape[:2], ROW + 1, **BF16)[..., :ROW].view(shape),
        "dtype": torch.empty(shape, dtype=torch.float32, device="cuda"),
        "shape": torch.empty(1, 63, HEADS, DIM, **BF16),
        "head_rows": torch.empty(1, 64, DIM, HEADS, **BF16).transpose(-1, -2),
        "batch_rows": torch.empty(64, 2, HEADS, DIM, **BF16).transpose(0, 1),
        "requires_grad": torch.zeros(shape, **BF16, requires_grad=True),
        # Written outside inference mode, the copy paths' copy_ would raise after the update.
        "inference_tensor": inference_tensor,
    }[bad]
    pool = _pool(batch + 1)
    expected_pool = pool.clone()
    routes = torch.arange(1, batch + 1, dtype=torch.int32, device="cuda")
    with torch.no_grad(), pytest.raises((ValueError, TypeError, RuntimeError), match="out"):
        _paged(family)(*inputs, pool, routes, kernel_options=_options("fused"), out=out)
    assert_bitwise(pool, expected_pool, "pool")


@pytest.mark.parametrize("replay", [False, True], ids=["plain", "replay"])
@pytest.mark.parametrize("compile_backend", [None, "eager", "inductor"], ids=["eager", "dynamo", "inductor"])
@pytest.mark.parametrize("family", FAMILIES)
def test_out_write_invalidates_saved_tensors(family, checkpoint_backend, compile_backend, replay) -> None:
    """Every path bumps ``out``'s autograd version, compiled too, so a graph that saved it raises on
    backward instead of differentiating through the new values."""
    inputs = make_paged_test_inputs(family, 64)
    routes = torch.ones(1, dtype=torch.int32, device="cuda")
    out = torch.ones(1, 64, HEADS, DIM, **BF16)
    weight = torch.ones_like(out, requires_grad=True)
    loss = (weight * out).sum()
    paged = partial(_paged(family), kernel_options=_options(checkpoint_backend))
    if compile_backend is not None:
        paged = torch.compile(paged, backend=compile_backend, fullgraph=True)
    replay_state = zero_replay_state(family, 2) if replay else None
    with torch.no_grad():
        paged(*inputs, _pool(2), routes, replay_state=replay_state, out=out)
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        loss.backward()


@pytest.mark.parametrize("family", FAMILIES)
def test_inference_tensor_out_is_written_under_inference_mode(family, checkpoint_backend) -> None:
    inputs = make_paged_test_inputs(family, 64)
    routes = torch.ones(1, dtype=torch.int32, device="cuda")
    with torch.inference_mode():
        pool = _pool(2)
        expected = _paged(family)(*inputs, pool.clone(), routes, kernel_options=_options(checkpoint_backend))
        out = torch.empty_like(expected)
        assert _paged(family)(*inputs, pool, routes, kernel_options=_options(checkpoint_backend), out=out) is out
    assert_bitwise(out, expected, "output")


# The alias check runs in ``validate_paged_chunk_call`` before backend selection, like the
# layout checks above: one backend, with the cases alternating between the families.
@pytest.mark.parametrize(
    ("family", "target", "replay"),
    [
        ("gdn", "v", False),
        ("kda", "v", True),
        ("kda", "state_cache", False),
        ("gdn", "state_cache", True),
        ("gdn", "wrapped_state_cache", False),
        ("kda", "checkpoints", False),
        ("gdn", "checkpoints", True),
        ("kda", "replay_v", True),
    ],
)
@torch.no_grad()
def test_out_rejects_aliasing_an_operand(family, target, replay) -> None:
    """An ``out`` overlapping anything the call reads or writes raises before any state moves,
    whether the kernels store into it directly (warpdrive, replay) or the call copies its result
    there (fused). A separately wrapped view of an operand's memory (``torch.from_dlpack``) counts.
    The call leaves an unfinished chunk, so replay counts would move if it ran."""
    q, k, v, gate, beta = make_paged_test_inputs(family, 63)
    pool = _pool(2)
    routes = torch.ones(1, dtype=torch.int32, device="cuda")
    one = torch.ones(1, dtype=torch.int32, device="cuda")
    checkpoints = StateCheckpoints(torch.zeros_like(pool), one * 64, one)
    replay_state = zero_replay_state(family, 2) if replay else None
    out = {
        # A fused-QKV style buffer: storing O over V would race with other CTAs still reading it.
        "v": lambda: v,
        "state_cache": lambda: _routed_rows(pool, tokens=63),
        "wrapped_state_cache": lambda: _routed_rows(torch.from_dlpack(pool), tokens=63),
        "checkpoints": lambda: _routed_rows(checkpoints.state_pool, tokens=63),
        "replay_v": lambda: replay_state.v[1, :63].unsqueeze(0),
    }[target]()
    mutable = (pool, checkpoints.state_pool, *(replay_state or ()))
    snapshot = [tensor.clone() for tensor in mutable]
    version = out._version
    with pytest.raises(ValueError, match="alias"):
        _paged(family)(
            q,
            k,
            v,
            gate,
            beta,
            pool,
            routes,
            cu_seqlens=cumulative_sequence_offsets([63]),
            kernel_options=_options("fused"),
            replay_state=replay_state,
            state_checkpoints=checkpoints,
            out=out,
        )
    assert_bitwise(mutable, snapshot, "state")
    assert out._version == version


@pytest.mark.parametrize(
    ("family", "path"),
    [("gdn", "fused"), ("kda", "fused"), ("gdn", "replay"), ("kda", "replay"), ("kda", "fp32")],
)
@torch.no_grad()
def test_compiled_late_writes_reject_an_out_over_the_routed_slot(family, path, request) -> None:
    """Under ``torch.compile`` some paths write ``out`` only after advancing the state (the fused
    and FP32-input KDA copies, replay's unpack); the alias check still runs on the real operands
    first, before replay counts move (the call leaves an unfinished chunk). The ``out`` wraps
    the routed slot's memory separately (``torch.from_dlpack``), so no graph input aliases."""
    backend = "fused" if path == "fused" else "warpdrive"
    if backend == "warpdrive":
        request.getfixturevalue("requires_blackwell")
        pytest.importorskip("cutlass.cute")
    dtype = torch.float32 if path == "fp32" else torch.bfloat16
    tokens = 63 if path == "replay" else 64
    q, k, v, gate, beta = make_paged_test_inputs(family, tokens, dtype=dtype)
    pool = _pool(2)
    one = torch.ones(1, dtype=torch.int32, device="cuda")
    checkpoints = StateCheckpoints(torch.zeros_like(pool), one * 64, one)
    replay_state = zero_replay_state(family, 2) if path == "replay" else None
    paged, opts = _paged(family), _options(backend)

    def run(pool, out):
        return paged(
            q,
            k,
            v,
            gate,
            beta,
            pool,
            one,
            cu_seqlens=cumulative_sequence_offsets([tokens]),
            kernel_options=opts,
            replay_state=replay_state,
            state_checkpoints=checkpoints,
            out=out,
        )

    compiled = torch.compile(run, fullgraph=True)
    compiled(pool.clone(), torch.empty(1, tokens, HEADS, DIM, dtype=dtype, device="cuda"))
    mutable = (pool, checkpoints.state_pool, *(replay_state or ()))
    snapshot = [tensor.clone() for tensor in mutable]
    with pytest.raises(ValueError, match="alias"):
        compiled(pool, _routed_rows(torch.from_dlpack(pool), dtype, tokens))
    assert_bitwise(mutable, snapshot, "state")


@pytest.mark.parametrize("layout", ["interleaved", "separate_rows", "head_spaced"])
@pytest.mark.parametrize("family", FAMILIES)
@torch.no_grad()
def test_out_shares_storage_with_disjoint_operands(family, checkpoint_backend, layout) -> None:
    """An ``out`` carved from the buffer holding ``v`` is accepted when no element overlaps: in
    the padding between ``v``'s token rows, in rows of its own, or past the last head of a ``v``
    whose heads are spaced apart (heads at columns 0 and 384 of a 768-column row: the token stride
    is a multiple of the head stride)."""
    q, k, v, gate, beta = make_paged_test_inputs(family, 64)
    cu = cumulative_sequence_offsets([64])
    routes = torch.ones(1, dtype=torch.int32, device="cuda")
    pool = _pool(2)
    expected_pool = pool.clone()
    paged, opts = _paged(family), _options(checkpoint_backend)
    expected = paged(q, k, v, gate, beta, expected_pool, routes, cu_seqlens=cu, kernel_options=opts)
    if layout == "head_spaced":
        buffer = torch.full((64, 3 * ROW), SENTINEL, **BF16)
        shared_v = buffer.unflatten(-1, (HEADS, 3 * DIM))[..., :DIM].unsqueeze(0)
        out = _rows(buffer[:, 2 * ROW :])
    else:
        buffer = torch.full((128, 2 * ROW), SENTINEL, **BF16)
        shared_v = _rows(buffer[:64])
        out = _rows(buffer[:64, ROW:] if layout == "interleaved" else buffer[64:])
    shared_v.copy_(v)
    assert paged(q, k, shared_v, gate, beta, pool, routes, cu_seqlens=cu, kernel_options=opts, out=out) is out
    assert_bitwise((out, pool, shared_v), (expected, expected_pool, v), "output, pool and v")


# The registered warpdrive (chunk, paged) forward operators each implementation module dispatches.
FORWARD_OPS = {
    "gdn": ("chunk_gdn_warpdrive_packed_fwd_op", "chunk_gdn_warpdrive_packed_fwd_paged_op"),
    "kda": ("chunk_warpdrive_packed_fwd_op", "chunk_warpdrive_packed_fwd_paged_op"),
}


def _run_direct_then_dispatched(monkeypatch, family: str, paged: bool, call) -> list:
    """Run ``call`` eagerly with the warpdrive forward operator (and the paged ``out`` check)
    forbidden, so it must run their implementations directly, then under a ``torch.device``
    context, whose torch-function mode must send it through the operators."""
    pytest.importorskip("cutlass.cute")
    impl = importlib.import_module(f"attn_gym.linear.{family}.impl.warpdrive")
    name = FORWARD_OPS[family][paged]
    ops = [(impl, name), (paged_call, "_validate_paged_output_op")] if paged else [(impl, name)]
    with monkeypatch.context() as patch:
        for module, attribute in ops:
            patch.setattr(module, attribute, Mock(side_effect=AssertionError(f"an eager call dispatched {attribute}")))
        direct = call()
    spies = [Mock(wraps=getattr(module, attribute)) for module, attribute in ops]
    for (module, attribute), spy in zip(ops, spies, strict=True):
        monkeypatch.setattr(module, attribute, spy)
    with torch.device("cuda"):
        dispatched = call()
    for spy in spies:
        spy.assert_called_once()
    return [direct, dispatched]


@pytest.mark.parametrize("family", FAMILIES)
@torch.no_grad()
def test_eager_paged_call_runs_the_operator_directly(family, requires_blackwell, monkeypatch) -> None:
    """Plain eager calls run the paged operator and the ``out`` check without the dispatcher, with
    ``nn.Parameter`` pools and output alike, and advance the same autograd versions as dispatched
    calls."""
    inputs = make_paged_test_inputs(family, 64)
    routes = int32_tensor([1])
    initial = _pool(2)

    def call():
        pool = torch.nn.Parameter(initial.clone(), requires_grad=False)
        checkpoint_pool = torch.nn.Parameter(torch.zeros_like(initial), requires_grad=False)
        checkpoints = StateCheckpoints(checkpoint_pool, int32_tensor([64]), int32_tensor([1]))
        out = torch.nn.Parameter(torch.full_like(inputs[2], SENTINEL), requires_grad=False)
        mutated = (out, pool, checkpoint_pool)
        before = [tensor._version for tensor in mutated]
        result = _paged(family)(
            *inputs, pool, routes, kernel_options={"backend": "warpdrive"}, state_checkpoints=checkpoints, out=out
        )
        assert result is out
        return mutated, [tensor._version - start for tensor, start in zip(mutated, before, strict=True)]

    (direct, direct_versions), (dispatched, dispatched_versions) = _run_direct_then_dispatched(
        monkeypatch, family, True, call
    )
    assert_bitwise(direct, dispatched, "output and pools")
    assert direct_versions == dispatched_versions


@pytest.mark.parametrize("family", FAMILIES)
@torch.no_grad()
def test_eager_replay_call_into_out_runs_the_operator_directly(family, requires_blackwell, monkeypatch) -> None:
    """Replay's one boundary-committing paged forward takes the route that the ``out`` check did."""
    inputs = make_paged_test_inputs(family, 100)  # leaves an unfinished chunk
    routes, initial = int32_tensor([1]), _pool(2)

    def call():
        pool, replay, out = initial.clone(), zero_replay_state(family, 2), torch.empty_like(inputs[2])
        options = {"backend": "warpdrive"}
        _paged(family)(*inputs, pool, routes, kernel_options=options, replay_state=replay, out=out)
        return out, pool, *replay

    direct, dispatched = _run_direct_then_dispatched(monkeypatch, family, True, call)
    assert_bitwise(direct, dispatched, "output, pool and replay")


@pytest.mark.parametrize("family", FAMILIES)
def test_eager_chunk_call_runs_the_operator_directly(family, requires_blackwell, monkeypatch) -> None:
    """The chunk forward's autograd Function runs its operator without the dispatcher in eager, with
    trainable ``nn.Parameter`` operands too; outputs and gradients match the dispatched operator's.
    A flag or dtype choice of the wrong type takes the operator, whose schema rejects it."""
    inputs = make_paged_test_inputs(family, 64)
    d_output = torch.randn_like(inputs[2])
    chunk = partial(paged_operations(family)[1], kernel_options={"backend": "warpdrive"})

    def call():
        weights = [torch.nn.Parameter(tensor.clone()) for tensor in inputs[:2]]
        operands = [*weights, *(tensor.clone().requires_grad_() for tensor in inputs[2:])]
        output, final_state = chunk(*operands, output_final_state=True)
        output.backward(d_output)
        return (output.detach(), final_state, *(operand.grad for operand in operands))

    direct, dispatched = _run_direct_then_dispatched(monkeypatch, family, False, call)
    assert_bitwise(direct, dispatched, "output, final state and gradients")
    flag = {"output_final_state": "yes"} if family == "gdn" else {"fastmath": "false"}
    with pytest.raises(RuntimeError, match="Expected a value of type 'bool'"):
        chunk(*inputs, **flag)
    if family == "kda":
        options = {"backend": "warpdrive", "intra_chunk_dtypes": UserString("bf16")}
        with pytest.raises(RuntimeError, match="Expected a value of type 'str'"):
            chunk(*inputs, kernel_options=options)


@pytest.mark.parametrize("batch", [1, 2])
def test_tensors_overlap_compares_bytes_and_interleaved_rows(batch) -> None:
    """Padded ``[B, T, H, V]`` rows of one buffer, heads spaced apart or not, are disjoint for any
    batch size; rows that share an element are not, nor is a separately wrapped view of one."""
    tokens = 64
    buffer = torch.zeros(batch * tokens, 3 * ROW)

    def view(first: int, head_stride: int = DIM) -> torch.Tensor:
        return buffer[:, first:].as_strided(
            (batch, tokens, HEADS, DIM), (tokens * 3 * ROW, 3 * ROW, head_stride, 1), buffer.storage_offset() + first
        )

    v = view(0)
    assert not tensors_overlap(view(ROW).flatten(0, 1), v)
    assert tensors_overlap(view(DIM).flatten(0, 1), v)
    for head_stride in (2 * DIM, 3 * DIM):  # 3 * DIM divides the token stride
        head_spaced = view(0, head_stride)
        assert not tensors_overlap(view(2 * ROW), head_spaced)
        assert tensors_overlap(view(ROW), head_spaced)
    assert tensors_overlap(torch.from_dlpack(buffer)[:, ROW:], view(ROW))


@pytest.mark.parametrize("family", FAMILIES)
@torch.no_grad()
def test_out_fullgraph_compile(family, requires_blackwell) -> None:
    pytest.importorskip("cutlass.cute")
    from torch._dynamo.utils import counters

    lengths, slots, spare = PACKS["mixed"]
    tokens = sum(lengths) + spare
    inputs = make_paged_test_inputs(family, tokens)
    cu = cumulative_sequence_offsets(lengths)
    routes = int32_tensor(slots)
    pool = _pool(len(lengths) + 2)
    expected_pool = pool.clone()
    paged, opts = _paged(family), _options("warpdrive")
    expected = paged(*inputs, expected_pool, routes, cu_seqlens=cu, kernel_options=opts)
    buffer = torch.full((tokens + 16, HEADS, DIM), SENTINEL, **BF16)

    def run(cache, buffer):
        return paged(
            *inputs, cache, routes, cu_seqlens=cu, kernel_options=opts, out=buffer[8 : 8 + tokens].unsqueeze(0)
        )

    counters.clear()
    out = torch.compile(run, fullgraph=True)(pool, buffer)
    # Inductor stores into the caller's buffer, not into a functionalized clone it copies back.
    assert counters["inductor"]["possibly_missed_reinplacing_opportunities"] == 0
    end = int(cu[-1])
    assert_bitwise((buffer[8 : 8 + end], pool), (expected[0, :end], expected_pool), "output and pool")
    assert out.data_ptr() == buffer[8:].data_ptr()
    assert torch.all(buffer[:8] == SENTINEL)


@pytest.mark.parametrize("family", FAMILIES)
@torch.no_grad()
def test_out_cuda_graph_replays_new_routes_and_offsets(family, checkpoint_backend) -> None:
    """A captured call stores into the same caller-owned rows on every replay."""
    lengths, slots, spare = PACKS["mixed"]
    tokens = sum(lengths) + spare
    inputs = make_paged_test_inputs(family, tokens)
    cu = cumulative_sequence_offsets(lengths)
    routes = int32_tensor(slots)
    pool = _pool(len(lengths) + 2)
    initial = pool.clone()
    paged, opts = _paged(family), _options(checkpoint_backend)
    buffer = torch.full((tokens + 16, ROW + 64), SENTINEL, **BF16)
    out = _rows(buffer[8 : 8 + tokens])

    def call():
        return paged(*inputs, pool, routes, cu_seqlens=cu, kernel_options=opts, out=out)

    call()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        call()
    pool.copy_(initial)
    routes.copy_(routes.new_tensor([3, -1, 1, 2]))
    cu.copy_(cumulative_sequence_offsets((300, 64, 0, 1000)))
    buffer.fill_(SENTINEL)
    graph.replay()
    expected_pool = initial.clone()
    expected = paged(*inputs, expected_pool, routes, cu_seqlens=cu, kernel_options=opts)
    end = int(cu[-1])
    assert_bitwise((out[:, :end], pool), (expected[:, :end], expected_pool), "output and pool")
    assert torch.all(buffer[:8] == SENTINEL) and torch.all(buffer[:, ROW:] == SENTINEL)
