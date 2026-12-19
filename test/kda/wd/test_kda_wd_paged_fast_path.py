"""Repeated paged KDA calls replay their validated layout (NOTE [Paged fast path])."""

from __future__ import annotations

from functools import partial

import pytest
import torch

pytest.importorskip("cutlass.cute", reason="the warpdrive backend requires CuTeDSL")

from attn_gym._backends.arch import cuda_runs_sm100_kernels
from attn_gym.linear import StateCheckpoints, paged_chunk_kda
from attn_gym.linear._delta_rule.warpdrive.drivers import kda
from attn_gym.linear.kda import api
from attn_gym.testing import cumulative_sequence_offsets, strided_state_pool
from attn_gym.testing.kda import make_kda_test_inputs

pytestmark = pytest.mark.skipif(not cuda_runs_sm100_kernels(), reason="warpdrive requires an SM100-family GPU")
WARPDRIVE = {"backend": "warpdrive"}
HEADS = 2
LENGTHS = (300, 0, 129, 64, 211)
ROUTES = (3, 0, 1, 4, 6)  # slot 0 is the null slot
RESUMED = (True, True, False, True, True)


def _force_plan(monkeypatch, route: str) -> None:
    sm = torch.cuda.get_device_properties().multi_processor_count
    plans = {
        "uncut": kda.ForwardPlan(None, 1, sm),
        "dv_split": kda.ForwardPlan(None, 2, sm),
        "dv_prep": kda.ForwardPlan(None, 2, sm),
        "chain": kda.ForwardPlan(kda.PieceTable(16), 1, sm),
    }
    monkeypatch.setattr(kda.ForwardPlan, "build", lambda *_: plans[route])
    monkeypatch.setattr(kda, "PREP_TILE_FRACTION", 1.0 if route == "dv_prep" else 0.0)


class _Call:
    """One paged call layout over a strided pool; ``refill`` changes the inputs, not the layout."""

    def __init__(
        self,
        pool_dtype: torch.dtype = torch.float32,
        checkpoints: bool = True,
        seed: int = 0,
        scale: int = 1,
        heads: int = HEADS,
    ) -> None:
        self.lengths, self.heads = tuple(scale * length for length in LENGTHS), heads
        self.inputs = self.make_inputs(seed)
        self.storage, self.pool = strided_state_pool(10, heads, 128, 128, prefix=0, suffix=32, dtype=pool_dtype)
        self.cu = cumulative_sequence_offsets(self.lengths)
        self.routes = torch.tensor(ROUTES, dtype=torch.int32, device="cuda")
        self.resumed = torch.tensor(RESUMED, device="cuda")
        self.checkpoints = None
        if checkpoints:
            positions = torch.tensor([128, 0, 64, 64, 192], dtype=torch.int32, device="cuda") * scale
            self.checkpoints = StateCheckpoints(self.pool, positions, self.routes.new_tensor([2, 5, 7, 8, 9]))

    def make_inputs(self, seed: int) -> tuple[torch.Tensor, ...]:
        return make_kda_test_inputs(sum(self.lengths), heads=self.heads, seed=seed)

    def refill(self, seed: int) -> None:
        for tensor, fresh in zip(self.inputs, self.make_inputs(seed)):
            tensor.copy_(fresh)

    def __call__(self) -> torch.Tensor:
        return paged_chunk_kda(
            *self.inputs,
            self.pool,
            self.routes,
            cu_seqlens=self.cu,
            has_initial_state=self.resumed,
            kernel_options=WARPDRIVE,
            state_checkpoints=self.checkpoints,
        )

    def validated(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Output and storage of the validated path from the current pool, which is restored.
        Grad mode keeps a call off the replay."""
        saved = self.storage.clone()
        with torch.inference_mode(False), torch.enable_grad():
            output = self()
        expected = self.storage.clone()
        self.storage.copy_(saved)
        return output, expected


def _assert_bitwise(actual: torch.Tensor, expected: torch.Tensor, name: str) -> None:
    assert actual.shape == expected.shape and actual.stride() == expected.stride(), name
    assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8)), name


def _count_validated_calls(monkeypatch) -> list[None]:
    calls = []
    forward = api._warpdrive_paged_chunk_forward

    def counted(*args, **kwargs):
        calls.append(None)
        return forward(*args, **kwargs)

    monkeypatch.setattr(api, "_warpdrive_paged_chunk_forward", counted)
    return calls


@pytest.mark.parametrize("checkpoints", [False, True], ids=["plain", "checkpoints"])
@pytest.mark.parametrize("pool_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("route", ["uncut", "dv_split", "dv_prep", "chain"])
@torch.no_grad()
def test_replay_matches_validated_path_bitwise(route, pool_dtype, checkpoints, monkeypatch) -> None:
    _force_plan(monkeypatch, route)
    call = _Call(pool_dtype, checkpoints)
    validated_calls = _count_validated_calls(monkeypatch)
    for step in range(3):
        call.refill(seed=step)
        expected_output, expected_storage = call.validated()
        _assert_bitwise(call(), expected_output, f"output {step}")
        _assert_bitwise(call.storage, expected_storage, f"pool {step}")
    # The three references and the layout's first call.
    assert len(validated_calls) == 4


@torch.inference_mode()
def test_layout_change_revalidates(monkeypatch) -> None:
    call = _Call()
    validated_calls = _count_validated_calls(monkeypatch)
    call()
    call()
    # Token-strided views of a fused QKV projection are a new layout, run without a copy.
    projection = torch.cat(call.inputs[:3], dim=-1)
    call.inputs = (*projection.split(128, dim=-1), *call.inputs[3:])
    expected_output, expected_storage = call.validated()
    _assert_bitwise(call(), expected_output, "strided output")
    _assert_bitwise(call.storage, expected_storage, "strided pool")
    call()
    assert len(validated_calls) == 3


@torch.inference_mode()
def test_replayed_options_still_reject_integer_flags() -> None:
    """``0 == False`` with equal hashes, but validation rejects integer flags."""
    call = _Call(checkpoints=False)

    def run(batch_invariant) -> torch.Tensor:
        options = {**WARPDRIVE, "batch_invariant": batch_invariant}
        args = (*call.inputs, call.pool, call.routes)
        return paged_chunk_kda(*args, cu_seqlens=call.cu, has_initial_state=call.resumed, kernel_options=options)

    run(False)
    run(False)
    with pytest.raises(TypeError, match="batch_invariant"):
        run(0)


@torch.inference_mode()
def test_replayed_layout_still_rejects_an_aliased_pool() -> None:
    """Aliasing depends on addresses, not on the remembered layout."""
    tokens = sum(LENGTHS)
    q, k, value, _, beta = make_kda_test_inputs(tokens, heads=HEADS, seed=3)
    state = HEADS * 128 * 128
    buffer = torch.zeros(tokens * HEADS * 128 + 8 * state, device="cuda")
    gate = buffer[: tokens * HEADS * 128].view(1, tokens, HEADS, 128).uniform_(-0.1, 0)
    routes = torch.tensor(ROUTES, dtype=torch.int32, device="cuda").clamp_max(7)
    cu = cumulative_sequence_offsets(LENGTHS)

    def call(pool: torch.Tensor) -> torch.Tensor:
        pool = pool[: 8 * state].view(8, HEADS, 128, 128)
        return paged_chunk_kda(q, k, value, gate, beta, pool, routes, cu_seqlens=cu, kernel_options=WARPDRIVE)

    separate = torch.zeros(8 * state, device="cuda")
    call(separate)
    call(separate)
    with pytest.raises(ValueError, match="must not alias"):
        call(buffer)


@torch.inference_mode()
def test_replayed_layout_still_rejects_a_pool_sharing_input_storage() -> None:
    """The validated path rejects a pool in an input's storage even where they are disjoint."""
    q, k, value, gate, beta = make_kda_test_inputs(sum(LENGTHS), heads=HEADS, seed=4)
    routes = torch.tensor(ROUTES, dtype=torch.int32, device="cuda").clamp_max(7)
    cu = cumulative_sequence_offsets(LENGTHS)
    buffer = torch.zeros(2 * gate.numel() + 8 * HEADS * 128 * 128, device="cuda")
    pools = (buffer[2 * gate.numel() :].view(8, HEADS, 128, 128), torch.zeros(8, HEADS, 128, 128, device="cuda"))
    for gate_storage, pool in ((buffer[gate.numel() :], pools[1]),) * 2 + ((buffer, pools[0]),):
        disjoint_gate = gate_storage[: gate.numel()].view_as(gate).copy_(gate)
        call = partial(paged_chunk_kda, q, k, value, disjoint_gate, beta, pool, routes, kernel_options=WARPDRIVE)
        if pool is pools[0]:
            with pytest.raises(ValueError, match="must not alias"):
                call(cu_seqlens=cu)
        else:
            call(cu_seqlens=cu)


@torch.inference_mode()
def test_copied_layouts_take_the_validated_path(monkeypatch) -> None:
    call = _Call(checkpoints=False)
    gate = call.inputs[3]
    call.inputs = (*call.inputs[:3], gate.transpose(-1, -2).contiguous().transpose(-1, -2), call.inputs[4])
    validated_calls = _count_validated_calls(monkeypatch)
    expected_output, expected_storage = call.validated()
    _assert_bitwise(call(), expected_output, "output")
    _assert_bitwise(call.storage, expected_storage, "pool")
    call()
    assert len(validated_calls) == 3


@torch.inference_mode()
def test_replayed_layout_still_rejects_other_checkpoint_containers() -> None:
    call = _Call()
    call()
    call()
    call.checkpoints = tuple(call.checkpoints)
    with pytest.raises(TypeError, match="StateCheckpoints instance"):
        call()


@pytest.mark.parametrize("route", ["dv_prep", "chain"])
@torch.inference_mode()
def test_streams_keep_their_own_scratch(route, monkeypatch) -> None:
    """Two streams replaying one layout at the same time match the validated path step by step."""
    _force_plan(monkeypatch, route)
    calls = [_Call(seed=index, scale=16, heads=8) for index in range(2)]
    initial = [call.storage.clone() for call in calls]
    inputs = [[call.make_inputs(10 * step + index) for step in range(4)] for index, call in enumerate(calls)]
    expected = [[], []]
    for call, call_inputs, steps in zip(calls, inputs, expected):
        for step_inputs in call_inputs:
            for tensor, fresh in zip(call.inputs, step_inputs):
                tensor.copy_(fresh)
            output, storage = call.validated()
            call.storage.copy_(storage)
            steps.append((output, storage))
        call()  # remember the layout
    for call, storage in zip(calls, initial):
        call.storage.copy_(storage)
    # Hold both streams until every step is queued, so their launches overlap.
    torch.cuda._sleep(100_000_000)
    streams = [torch.cuda.Stream() for _ in calls]
    for stream in streams:
        stream.wait_stream(torch.cuda.current_stream())
    outputs = [[], []]
    for step in range(4):
        for call, call_inputs, stream, steps in zip(calls, inputs, streams, outputs):
            with torch.cuda.stream(stream):
                for tensor, fresh in zip(call.inputs, call_inputs[step]):
                    tensor.copy_(fresh)
                steps.append((call(), call.storage.clone()))
    torch.cuda.synchronize()
    for index, (actual, want) in enumerate(zip(outputs, expected)):
        for step, ((output, storage), (want_output, want_storage)) in enumerate(zip(actual, want)):
            _assert_bitwise(output, want_output, f"stream {index} output {step}")
            _assert_bitwise(storage, want_storage, f"stream {index} pool {step}")


@pytest.mark.parametrize("route", ["dv_prep", "chain"])
@torch.inference_mode()
def test_graph_capture_replays_new_inputs(route, monkeypatch) -> None:
    """A capture after eager replays gets its own scratch; eager calls stay correct after it."""
    _force_plan(monkeypatch, route)
    call = _Call()
    initial = call.storage.clone()
    call()
    call()
    call.storage.copy_(initial)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = call()
    for seed in range(3):
        call.refill(seed)
        expected_output, expected_storage = call.validated()
        graph.replay()
        _assert_bitwise(captured, expected_output, f"replay {seed}")
        _assert_bitwise(call.storage, expected_storage, f"replay pool {seed}")
        call.storage.copy_(initial)
        _assert_bitwise(call(), expected_output, f"eager {seed}")
        call.storage.copy_(initial)
