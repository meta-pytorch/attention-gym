"""Caller-owned outputs (``out=``) for the paged chunk operations."""

from __future__ import annotations

import contextlib
import importlib
from functools import partial

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from attn_gym.linear import ReplayState, StateCheckpoints, paged_chunk_gdn, paged_chunk_kda
from attn_gym.linear._delta_rule.paged_state import tensors_overlap
from attn_gym.testing import (
    assert_bitwise,
    cumulative_sequence_offsets,
    make_paged_test_inputs,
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
    return paged_chunk_gdn if family == "gdn" else paged_chunk_kda


def _pool(slots: int) -> torch.Tensor:
    return torch.randn(slots, HEADS, DIM, DIM, device="cuda") * 0.01


def _rows(buffer: torch.Tensor) -> torch.Tensor:
    """``[1, T, H, V]`` token rows over the leading ``ROW`` columns of a ``[T, >= ROW]`` buffer."""
    return buffer[:, :ROW].unflatten(-1, (HEADS, DIM)).unsqueeze(0)


def _routed_rows(tensor: torch.Tensor, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    """The first 64 token rows of slot 1's storage, viewed as ``dtype``."""
    return tensor[1].view(dtype).flatten()[: 64 * ROW].view(1, 64, HEADS, DIM)


@pytest.mark.parametrize("gap", [0, 64], ids=["compact", "gapped"])
@pytest.mark.parametrize("pack", list(PACKS))
@pytest.mark.parametrize("family", FAMILIES)
@torch.no_grad()
def test_out_slice_matches_returned_output(family, checkpoint_backend, pack, gap, monkeypatch) -> None:
    lengths, slots, spare = PACKS[pack]
    tokens = sum(lengths) + spare
    inputs = make_paged_test_inputs(family, tokens)
    cu = cumulative_sequence_offsets(lengths)
    routes = torch.tensor(slots, dtype=torch.int32, device="cuda")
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


@pytest.mark.parametrize("family", FAMILIES)
@torch.no_grad()
def test_out_with_replay_matches_returned_output(family, checkpoint_backend) -> None:
    """Replay routes its output through its own packs; ``out`` must still receive it, for a
    streaming prefill that leaves unfinished chunks and a decode step that completes none."""
    paged, opts = _paged(family), _options(checkpoint_backend)
    replay, pool = zero_replay_state(family, 3), _pool(3)
    routes = torch.tensor([2, 1], dtype=torch.int32, device="cuda")
    expected_replay, expected_pool = ReplayState(*(t.clone() for t in replay)), pool.clone()
    steps = (
        (make_paged_test_inputs(family, 300), {"cu_seqlens": cumulative_sequence_offsets([200, 100])}),
        (make_paged_test_inputs(family, 1, batch=2), {}),
    )
    for inputs, extra in steps:
        expected = paged(*inputs, expected_pool, routes, kernel_options=opts, replay_state=expected_replay, **extra)
        out = torch.full_like(expected, SENTINEL)
        result = paged(*inputs, pool, routes, kernel_options=opts, replay_state=replay, out=out, **extra)
        assert result is out
        assert_bitwise((out, pool, *replay), (expected, expected_pool, *expected_replay), "output, pool and replay")


@torch.no_grad()
def test_kda_out_receives_cast_fp32_output(requires_blackwell) -> None:
    pytest.importorskip("cutlass.cute")
    inputs = make_paged_test_inputs("kda", 256, dtype=torch.float32)
    cu = cumulative_sequence_offsets([256])
    routes = torch.ones(1, dtype=torch.int32, device="cuda")
    pool = torch.zeros(2, HEADS, DIM, DIM, device="cuda")
    expected = paged_chunk_kda(*inputs, pool.clone(), routes, cu_seqlens=cu, kernel_options=_options("warpdrive"))
    out = torch.empty_like(expected)
    paged_chunk_kda(*inputs, pool, routes, cu_seqlens=cu, kernel_options=_options("warpdrive"), out=out)
    assert_bitwise(out, expected, "output")


@pytest.mark.parametrize("family", FAMILIES)
@torch.no_grad()
def test_fresh_output_is_compact_for_head_major_value(family, checkpoint_backend) -> None:
    """Without ``out`` the call returns a contiguous output whatever V's layout, with the bits of
    a token-major V."""
    q, k, v, gate, beta = make_paged_test_inputs(family, 128)
    cu = cumulative_sequence_offsets([64, 64])
    routes = torch.tensor([1, 2], dtype=torch.int32, device="cuda")
    pool = _pool(3)
    paged, opts = _paged(family), _options(checkpoint_backend)
    expected = paged(q, k, v, gate, beta, pool.clone(), routes, cu_seqlens=cu, kernel_options=opts)
    head_major = v.transpose(1, 2).contiguous().transpose(1, 2)
    output = paged(q, k, head_major, gate, beta, pool, routes, cu_seqlens=cu, kernel_options=opts)
    assert output.is_contiguous()
    assert_bitwise(output, expected, "output")


@pytest.mark.parametrize(
    "bad",
    [
        "misaligned_base",
        "misaligned_token_stride",
        "dtype",
        "shape",
        "head_rows",
        "batch_rows",
        "overlapping_token_rows",
        "zero_token_stride",
        "requires_grad",
        "inference_tensor",
    ],
)
@pytest.mark.parametrize("family", FAMILIES)
def test_out_rejects_unusable_outputs_before_the_update(family, checkpoint_backend, bad) -> None:
    """Every backend rejects these outputs before advancing the pool, including the ones whose
    copy into ``out`` would silently overwrite rows or fail after the update."""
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
        _paged(family)(*inputs, pool, routes, kernel_options=_options(checkpoint_backend), out=out)
    assert_bitwise(pool, expected_pool, "pool")


@pytest.mark.parametrize("compile_backend", [None, "eager", "inductor"], ids=["eager", "dynamo", "inductor"])
@pytest.mark.parametrize("family", FAMILIES)
def test_out_write_invalidates_saved_tensors(family, checkpoint_backend, compile_backend) -> None:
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
    with torch.no_grad():
        paged(*inputs, _pool(2), routes, out=out)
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


@pytest.mark.parametrize(
    ("target", "replay"),
    [
        ("v", False),
        ("v", True),
        ("state_cache", False),
        ("state_cache", True),
        ("wrapped_state_cache", False),
        ("checkpoints", False),
        ("checkpoints", True),
        ("replay_v", True),
    ],
)
@pytest.mark.parametrize("family", FAMILIES)
@torch.no_grad()
def test_out_rejects_aliasing_an_operand(family, checkpoint_backend, target, replay) -> None:
    """An ``out`` overlapping anything the call reads or writes raises before any state moves,
    whether the kernels store into it or the call copies its result there (replay, fused). A
    separately wrapped view of an operand's memory (``torch.from_dlpack``) counts."""
    q, k, v, gate, beta = make_paged_test_inputs(family, 64)
    pool = _pool(2)
    routes = torch.ones(1, dtype=torch.int32, device="cuda")
    one = torch.ones(1, dtype=torch.int32, device="cuda")
    checkpoints = StateCheckpoints(torch.zeros_like(pool), one * 64, one)
    replay_state = zero_replay_state(family, 2) if replay else None
    out = {
        # A fused-QKV style buffer: storing O over V would race with other CTAs still reading it.
        "v": lambda: v,
        "state_cache": lambda: _routed_rows(pool),
        "wrapped_state_cache": lambda: _routed_rows(torch.from_dlpack(pool)),
        "checkpoints": lambda: _routed_rows(checkpoints.state_pool),
        "replay_v": lambda: replay_state.v[1].unsqueeze(0),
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
            cu_seqlens=cumulative_sequence_offsets([64]),
            kernel_options=_options(checkpoint_backend),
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
def test_compiled_copy_paths_reject_an_out_over_the_routed_slot(family, path, request) -> None:
    """Under ``torch.compile`` the copy paths (fused, replay, FP32-input KDA) write ``out`` after
    advancing the state; the alias check still runs on the real operands first. The ``out`` wraps
    the routed slot's memory separately (``torch.from_dlpack``), so no graph input aliases."""
    backend = "fused" if path == "fused" else "warpdrive"
    if backend == "warpdrive":
        request.getfixturevalue("requires_blackwell")
        pytest.importorskip("cutlass.cute")
    dtype = torch.float32 if path == "fp32" else torch.bfloat16
    q, k, v, gate, beta = make_paged_test_inputs(family, 64, dtype=dtype)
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
            cu_seqlens=cumulative_sequence_offsets([64]),
            kernel_options=opts,
            replay_state=replay_state,
            state_checkpoints=checkpoints,
            out=out,
        )

    compiled = torch.compile(run, fullgraph=True)
    compiled(pool.clone(), torch.empty(1, 64, HEADS, DIM, dtype=dtype, device="cuda"))
    mutable = (pool, checkpoints.state_pool, *(replay_state or ()))
    snapshot = [tensor.clone() for tensor in mutable]
    with pytest.raises(ValueError, match="alias"):
        compiled(pool, _routed_rows(torch.from_dlpack(pool), dtype))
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


class _PassThroughMode(TorchDispatchMode):
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        return func(*args, **(kwargs or {}))


@pytest.mark.parametrize("family", FAMILIES)
@torch.no_grad()
def test_eager_call_skips_the_operator_check_only_without_modes(family, requires_blackwell, monkeypatch) -> None:
    """A public eager call runs the warpdrive operator's body directly: it already checked what the
    operator checks. A dispatch mode sends the call back through the checked operator, with the
    same results."""
    pytest.importorskip("cutlass")
    module = importlib.import_module(f"attn_gym.linear.{family}.impl.warpdrive_ops")
    checks = []
    check = module.validate_paged_operator_call
    monkeypatch.setattr(module, "validate_paged_operator_call", lambda *a: checks.append(1) or check(*a))
    inputs = make_paged_test_inputs(family, 64)
    routes = torch.ones(1, dtype=torch.int32, device="cuda")
    one = torch.ones(1, dtype=torch.int32, device="cuda")
    results, initial = [], _pool(2)
    for mode in (contextlib.nullcontext(), _PassThroughMode()):
        pool = initial.clone()
        checkpoints = StateCheckpoints(torch.zeros_like(pool), one * 64, one)
        with mode:
            out = _paged(family)(
                *inputs, pool, routes, kernel_options={"backend": "warpdrive"}, state_checkpoints=checkpoints
            )
        results.append((out, pool, checkpoints.state_pool))
    assert checks == [1]
    assert_bitwise(results[0], results[1], "output and pools")


@pytest.mark.parametrize("bypass", ["eager", "dispatch_mode", "parameter_gate"])
@pytest.mark.parametrize("family", FAMILIES)
@torch.no_grad()
def test_warpdrive_pool_aliasing_an_input_is_rejected(family, requires_blackwell, bypass) -> None:
    """The warpdrive operator checks the pool against the read-only inputs; an eager public call
    that runs its body directly checks instead. A gate the call casts out of a tensor subclass
    must not let the call skip both. Either raises before the pool moves."""
    pytest.importorskip("cutlass")
    q, k, _v, gate, beta = make_paged_test_inputs(family, 64)
    if bypass == "parameter_gate":
        gate = torch.nn.Parameter(gate.bfloat16(), requires_grad=False)
    pool = _pool(2)
    v = _routed_rows(pool)
    snapshot = pool.clone()
    mode = _PassThroughMode() if bypass == "dispatch_mode" else contextlib.nullcontext()
    with mode, pytest.raises(ValueError, match="alias"):
        _paged(family)(
            q,
            k,
            v,
            gate,
            beta,
            pool,
            torch.ones(1, dtype=torch.int32, device="cuda"),
            kernel_options={"backend": "warpdrive"},
        )
    assert_bitwise(pool, snapshot, "pool")


@pytest.mark.parametrize("family", FAMILIES)
@torch.no_grad()
def test_negative_view_routes_take_the_dispatcher(family, requires_blackwell) -> None:
    """A lazy negative view stores the negated value: only the dispatcher resolves it, so the
    call must not hand its storage to the kernels directly. Route 1 stored as -1 still advances
    slot 1."""
    pytest.importorskip("cutlass")
    inputs = make_paged_test_inputs(family, 64)
    routes = torch.ones(1, dtype=torch.int32, device="cuda")
    negated = torch._neg_view(-routes)
    assert negated.is_neg() and torch.equal(negated, routes)
    pool = _pool(2)
    expected_pool = pool.clone()
    paged = partial(_paged(family), kernel_options={"backend": "warpdrive"})
    expected = paged(*inputs, expected_pool, routes)
    assert_bitwise((paged(*inputs, pool, negated), pool), (expected, expected_pool), "output and pool")


@pytest.mark.parametrize("family", FAMILIES)
@torch.no_grad()
def test_eager_chunk_call_matches_the_dispatched_operator(family, requires_blackwell, monkeypatch) -> None:
    """The non-paged chunk forward runs its operator's body directly in eager, and through the
    checked operator under a dispatch mode, with the same results."""
    pytest.importorskip("cutlass")
    from attn_gym.linear import chunk_gdn, chunk_kda

    module = importlib.import_module(f"attn_gym.linear.{family}.impl.warpdrive_ops")
    checks = []
    check = module._check_forward
    monkeypatch.setattr(module, "_check_forward", lambda *a, **kw: checks.append(1) or check(*a, **kw))
    inputs = make_paged_test_inputs(family, 64)
    chunk = partial(chunk_gdn if family == "gdn" else chunk_kda, kernel_options={"backend": "warpdrive"})
    eager = chunk(*inputs, output_final_state=True)
    with _PassThroughMode():
        dispatched = chunk(*inputs, output_final_state=True)
    assert checks == [1]
    assert_bitwise(eager, dispatched, "output and final state")
    # A flag of the wrong type takes the operator, whose schema rejects it.
    flag = {"output_final_state": "yes"} if family == "gdn" else {"fastmath": "false"}
    with pytest.raises((TypeError, RuntimeError)):
        chunk(*inputs, **flag)


def _spy_runs_eagerly(monkeypatch, module, dispatched: bool) -> list[tuple[set[type], bool]]:
    """Record the tensor types each ``runs_eagerly`` call in ``module`` sees and its answer, or
    answer False (``dispatched``) to take the operator."""
    calls = []
    decide = module.runs_eagerly

    def spy(*tensors):
        eager = not dispatched and decide(*tensors)
        calls.append(({type(tensor) for tensor in tensors if tensor is not None}, eager))
        return eager

    monkeypatch.setattr(module, "runs_eagerly", spy)
    return calls


@pytest.mark.parametrize("family", FAMILIES)
@torch.no_grad()
def test_parameter_operands_run_the_paged_body_directly(family, requires_blackwell, monkeypatch) -> None:
    """Model weights are ``nn.Parameter``s, which need no dispatcher: a paged call with Parameter
    operands, pools and output runs the operator's body directly, and matches the dispatched
    operator in its results and the autograd versions it advances. Grad mode still rejects them."""
    pytest.importorskip("cutlass")
    module = importlib.import_module(f"attn_gym.linear.{family}.impl.warpdrive_ops")
    paged_call = importlib.import_module("attn_gym.linear._delta_rule.paged_call")
    checks = []
    check = module.validate_paged_operator_call
    monkeypatch.setattr(module, "validate_paged_operator_call", lambda *a: checks.append(1) or check(*a))
    inputs = make_paged_test_inputs(family, 64)
    routes = torch.ones(1, dtype=torch.int32, device="cuda")
    one = torch.ones(1, dtype=torch.int32, device="cuda")
    initial = _pool(2)
    results, versions = [], []
    for dispatched in (False, True):
        calls = _spy_runs_eagerly(monkeypatch, paged_call, dispatched)
        operands = [torch.nn.Parameter(tensor.clone()) for tensor in inputs]
        pool = torch.nn.Parameter(initial.clone(), requires_grad=False)
        checkpoints = StateCheckpoints(
            torch.nn.Parameter(torch.zeros_like(initial), requires_grad=False), one * 64, one
        )
        out = torch.nn.Parameter(torch.full_like(inputs[2], SENTINEL), requires_grad=False)
        mutated = (out, pool, checkpoints.state_pool)
        before = [tensor._version for tensor in mutated]
        result = _paged(family)(
            *operands, pool, routes, kernel_options={"backend": "warpdrive"}, state_checkpoints=checkpoints, out=out
        )
        assert result is out
        assert calls == [({torch.Tensor, torch.nn.Parameter}, not dispatched)]
        results.append(mutated)
        versions.append([tensor._version - start for tensor, start in zip(mutated, before)])
        with torch.enable_grad(), pytest.raises(RuntimeError, match="inference-only"):
            _paged(family)(*operands, pool, routes, kernel_options={"backend": "warpdrive"})
    assert checks == [1]
    assert_bitwise(results[0], results[1], "output and pools")
    assert versions[0] == versions[1]


@pytest.mark.parametrize("family", FAMILIES)
def test_trainable_parameters_run_the_chunk_body_directly(family, requires_blackwell, monkeypatch) -> None:
    """Trainable ``nn.Parameter`` operands in grad mode stay under the autograd Function, whose
    forward runs the operator's body directly; outputs and gradients match the dispatched operator."""
    pytest.importorskip("cutlass")
    from attn_gym.linear import chunk_gdn, chunk_kda

    module = importlib.import_module(f"attn_gym.linear.{family}.impl.warpdrive_ops")
    impl = importlib.import_module(f"attn_gym.linear.{family}.impl.warpdrive")
    checks = []
    check = module._check_forward
    monkeypatch.setattr(module, "_check_forward", lambda *a, **kw: checks.append(1) or check(*a, **kw))
    inputs = make_paged_test_inputs(family, 64)
    d_output = torch.randn_like(inputs[2])
    chunk = partial(
        chunk_gdn if family == "gdn" else chunk_kda,
        cu_seqlens=cumulative_sequence_offsets([64]),
        kernel_options={"backend": "warpdrive"},
    )
    results = []
    for dispatched in (False, True):
        calls = _spy_runs_eagerly(monkeypatch, impl, dispatched)
        weights = [torch.nn.Parameter(tensor.clone()) for tensor in inputs]
        output, _ = chunk(*weights)
        assert calls == [({torch.Tensor, torch.nn.Parameter}, not dispatched)]
        output.backward(d_output)
        results.append((output.detach(), *(weight.grad for weight in weights)))
    assert checks == [1]
    assert_bitwise(results[0], results[1], "output and gradients")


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
    routes = torch.tensor(slots, dtype=torch.int32, device="cuda")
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
    routes = torch.tensor(slots, dtype=torch.int32, device="cuda")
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
