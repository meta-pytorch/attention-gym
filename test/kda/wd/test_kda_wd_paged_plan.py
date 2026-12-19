"""Planned paged KDA calls (``paged_chunk_kda_plan``) match the validated path."""

from __future__ import annotations

import pytest
import torch

pytest.importorskip("cutlass.cute", reason="the warpdrive backend requires CuTeDSL")

from attn_gym._backends.arch import cuda_runs_sm100_kernels
from attn_gym.linear import PagedChunkKdaPlan, StateCheckpoints, paged_chunk_kda, paged_chunk_kda_plan
from attn_gym.linear._delta_rule.warpdrive.drivers import kda
from attn_gym.testing import assert_bitwise, cumulative_sequence_offsets, strided_state_pool
from attn_gym.testing.kda import make_kda_test_inputs

pytestmark = pytest.mark.skipif(not cuda_runs_sm100_kernels(), reason="warpdrive requires an SM100-family GPU")
WARPDRIVE = {"backend": "warpdrive"}
HEADS = 2
LENGTHS = (300, 0, 129, 64, 211)
ROUTES = (3, 0, 1, 4, 6)  # slot 0 is the null slot
RESUMED = (True, True, False, True, True)
POSITIONS = (128, 0, 64, 64, 192)
CHECKPOINT_SLOTS = (2, 5, 7, 8, 9)


def _force_route(monkeypatch, route: str) -> None:
    sm = torch.cuda.get_device_properties().multi_processor_count
    plans = {
        "uncut": kda.ForwardPlan(None, 1, sm),
        "dv_prep": kda.ForwardPlan(None, 2, sm),
        "chain": kda.ForwardPlan(kda.PieceTable(16), 1, sm),
    }
    monkeypatch.setattr(kda.ForwardPlan, "build", lambda *_: plans[route])
    monkeypatch.setattr(kda, "PREP_TILE_FRACTION", 1.0 if route == "dv_prep" else 0.0)


def _rotate(values: tuple, turns: int) -> tuple:
    turns %= len(values)
    return values[turns:] + values[:turns]


class _Call:
    """One paged call layout over a strided pool; ``refill`` changes the values, not the layout.
    ``distinct`` keeps checkpoints in their own pool."""

    def __init__(self, *, checkpoints=True, distinct=False, resumed=True, out=False, seed=0, scale=1, heads=HEADS):
        self.scale, self.heads = scale, heads
        self.inputs = self.make_inputs(seed)
        self.storage, self.pool = self.make_pool(seed)
        self.storages = [self.storage]
        self.kwargs = {
            "cu_seqlens": self.offsets(0),
            "has_initial_state": torch.tensor(RESUMED, device="cuda") if resumed else None,
            "state_checkpoints": None,
            "out": torch.empty_like(self.inputs[2]) if out else None,
        }
        self.routes = torch.tensor(ROUTES, dtype=torch.int32, device="cuda")
        if checkpoints:
            pool = self.pool
            if distinct:
                self.checkpoint_storage, pool = self.make_pool(seed + 1)
                self.storages.append(self.checkpoint_storage)
            positions = torch.tensor(POSITIONS, dtype=torch.int32, device="cuda") * scale
            self.kwargs["state_checkpoints"] = StateCheckpoints(
                pool, positions, self.routes.new_tensor(CHECKPOINT_SLOTS)
            )

    def make_inputs(self, seed: int) -> tuple[torch.Tensor, ...]:
        return make_kda_test_inputs(sum(LENGTHS) * self.scale, heads=self.heads, seed=seed)

    def make_pool(self, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
        storage, pool = strided_state_pool(10, self.heads, 128, 128, prefix=0, suffix=32)
        storage.normal_(generator=torch.Generator("cuda").manual_seed(seed))
        return storage, pool

    def offsets(self, turns: int) -> torch.Tensor:
        return cumulative_sequence_offsets([self.scale * length for length in _rotate(LENGTHS, turns)])

    def refill(self, seed: int) -> None:
        """New inputs, with the sequences, routes, resume flags and checkpoint slots rotated apart."""
        for tensor, fresh in zip(self.inputs, self.make_inputs(seed)):
            tensor.copy_(fresh)
        self.kwargs["cu_seqlens"].copy_(self.offsets(seed))
        self.routes.copy_(self.routes.new_tensor(_rotate(ROUTES, 2 * seed)))
        if (resumed := self.kwargs["has_initial_state"]) is not None:
            resumed.copy_(resumed.new_tensor(_rotate(RESUMED, seed + 1)))
        if (checkpoints := self.kwargs["state_checkpoints"]) is not None:
            checkpoints.checkpoint_positions.copy_(self.routes.new_tensor(_rotate(POSITIONS, seed)) * self.scale)
            checkpoints.checkpoint_slots.copy_(self.routes.new_tensor(_rotate(CHECKPOINT_SLOTS, 3 * seed)))

    def args(self) -> tuple[torch.Tensor, ...]:
        return *self.inputs, self.pool, self.routes

    def plan(self) -> PagedChunkKdaPlan:
        return paged_chunk_kda_plan(*self.args(), kernel_options=WARPDRIVE, **self.kwargs)

    def __call__(self, plan: PagedChunkKdaPlan | None = None, **changes) -> torch.Tensor:
        kwargs = {**self.kwargs, **changes}
        options = {"plan": plan} if plan is not None else {"kernel_options": WARPDRIVE}
        return paged_chunk_kda(*self.args(), **kwargs, **options)

    def validated(self) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Output and pools of the validated path from the current pools, which are restored. It
        writes a separate output, and NaNs fill ``out`` for the planned call to overwrite."""
        saved = [storage.clone() for storage in self.storages]
        out = self.kwargs["out"]
        output = self(out=None if out is None else torch.empty_like(out))
        expected = [storage.clone() for storage in self.storages]
        for storage, initial in zip(self.storages, saved):
            storage.copy_(initial)
        if out is not None:
            out.fill_(float("nan"))
        return output, expected


@pytest.mark.parametrize(
    ("checkpoints", "out", "resumed"), [(False, False, False), (True, True, True)], ids=["bare", "full"]
)
@pytest.mark.parametrize("route", ["uncut", "dv_prep", "chain"])
@torch.inference_mode()
def test_plan_matches_validated_path_bitwise(route, checkpoints, out, resumed, monkeypatch) -> None:
    """Repeated planned calls with new values and the advanced pool match the validated path."""
    _force_route(monkeypatch, route)
    call = _Call(checkpoints=checkpoints, distinct=True, out=out, resumed=resumed)
    storages = [storage.clone() for storage in call.storages]
    plan = call.plan()
    assert_bitwise(call.storages, storages, "planning moved state")
    for step in range(3):
        call.refill(seed=step)
        expected_output, expected_storages = call.validated()
        output = call(plan)
        assert output is call.kwargs["out"] or not out
        assert_bitwise(output, expected_output, f"output {step}")
        assert_bitwise(call.storages, expected_storages, f"pools {step}")


@pytest.mark.parametrize("route", ["uncut", "chain"])
@torch.inference_mode()
def test_plan_runs_other_tensors_of_its_layout(route, monkeypatch) -> None:
    """A plan runs any tensors laid out like the ones it was built from, as serving layers do."""
    _force_route(monkeypatch, route)
    planned, call = _Call(out=True), _Call(out=True, seed=1)
    storage = planned.storage.clone()
    plan = planned.plan()
    expected_output, expected_storages = call.validated()
    assert_bitwise(call(plan), expected_output, "output")
    assert_bitwise(call.storages, expected_storages, "pool")
    assert_bitwise(planned.storage, storage, "planned pool")


def _strided(tensor: torch.Tensor) -> torch.Tensor:
    return torch.cat((tensor, tensor), dim=-1)[..., :128]


class _Subclass(torch.Tensor):
    pass


def _negated_positions(call: _Call) -> dict:
    pool, positions, slots = call.kwargs["state_checkpoints"]
    return {"state_checkpoints": StateCheckpoints(pool, positions._neg_view(), slots)}


@pytest.mark.parametrize(
    ("name", "change"),
    [
        ("q", lambda call: {"q": _strided(call.inputs[0])}),
        ("gate", lambda call: {"gate": call.inputs[3].as_subclass(_Subclass)}),
        ("beta", lambda call: {"beta": call.inputs[4].to_sparse()}),
        ("state_cache", lambda call: {"state_cache": call.pool.clone()}),
        ("state_indices", lambda call: {"state_indices": call.routes._neg_view()}),
        ("cu_seqlens", lambda call: {"cu_seqlens": call.kwargs["cu_seqlens"][1:]}),
        ("has_initial_state", lambda call: {"has_initial_state": None}),
        ("state_checkpoints", lambda call: {"state_checkpoints": tuple(call.kwargs["state_checkpoints"])}),
        ("state_checkpoints", _negated_positions),
        ("out", lambda call: {"out": torch.empty_like(call.inputs[2])}),
    ],
)
@torch.inference_mode()
def test_layout_mismatch_names_the_argument(name, change) -> None:
    """Lazily negated views lay their raw storage out like the plan's tensors, but match no plan."""
    call = _Call()
    plan = call.plan()
    saved = call.storage.clone()
    changes = change(call)
    q, k, v, gate, beta = (changes.pop(key, value) for key, value in zip(("q", "k", "v", "gate", "beta"), call.inputs))
    pool, routes = changes.pop("state_cache", call.pool), changes.pop("state_indices", call.routes)
    with pytest.raises(ValueError, match=f"^{name} does not match the plan"):
        paged_chunk_kda(q, k, v, gate, beta, pool, routes, **{**call.kwargs, **changes}, plan=plan)
    assert_bitwise(call.storage, saved, "pool after a mismatch")


@torch.inference_mode()
def test_plan_fixes_options_and_excludes_replay() -> None:
    call = _Call(checkpoints=False)
    plan = call.plan()
    with pytest.raises(ValueError, match="no kernel_options or replay_state"):
        paged_chunk_kda(*call.args(), **call.kwargs, kernel_options=WARPDRIVE, plan=plan)
    with pytest.raises(ValueError, match="no kernel_options or replay_state"):
        paged_chunk_kda(*call.args(), **call.kwargs, replay_state=(), plan=plan)


def _misaligned_cu_seqlens(call: _Call) -> dict:
    """Offsets 8 bytes past a 16-byte boundary, which only the kernels' base alignment rejects."""
    cu = call.kwargs["cu_seqlens"]
    return {"cu_seqlens": torch.empty(cu.numel() + 2, dtype=cu.dtype, device="cuda")[2:].copy_(cu)}


def _dense(call: _Call) -> dict:
    """A valid one-token dense batch, which the default path packs into a copy."""
    call.inputs = tuple(tensor[:, :1] for tensor in call.inputs)
    call.routes = call.routes[:1]
    return {"cu_seqlens": ..., "has_initial_state": None}


@pytest.mark.parametrize(
    ("match", "change"),
    [
        ("warpdrive backend", lambda call: {"kernel_options": {"backend": "fused"}}),
        ("without a cast or copy", lambda call: {"q": call.inputs[0].float()}),
        ("without a cast or copy", lambda call: {"gate": call.inputs[3].bfloat16()}),
        ("without a cast or copy", lambda call: {"gate": torch.stack((call.inputs[3],) * 2, dim=-1)[..., 0]}),
        ("align", _misaligned_cu_seqlens),
        ("needs cu_seqlens", _dense),
        ("beta is not", lambda call: {"beta": call.inputs[4].to_sparse()}),
        ("q is not", lambda call: {"q": call.inputs[0].as_subclass(_Subclass)}),
        ("state_indices is not", lambda call: {"state_indices": call.routes._neg_view()}),
    ],
)
@torch.inference_mode()
def test_ineligible_calls_do_not_plan(match, change) -> None:
    """A rejected build allocates nothing, so it casts, copies and launches nothing either."""
    call = _Call(checkpoints=False)
    changes = change(call)
    q, k, v, gate, beta = (changes.pop(key, value) for key, value in zip(("q", "k", "v", "gate", "beta"), call.inputs))
    routes = changes.pop("state_indices", call.routes)
    kwargs = {"kernel_options": WARPDRIVE, **call.kwargs, **changes}
    kwargs = {key: value for key, value in kwargs.items() if value is not ...}
    allocations = torch.cuda.memory_stats()["allocation.all.allocated"]
    with pytest.raises(ValueError, match=match):
        paged_chunk_kda_plan(q, k, v, gate, beta, call.pool, routes, **kwargs)
    assert torch.cuda.memory_stats()["allocation.all.allocated"] == allocations


@torch.inference_mode()
def test_planned_calls_still_reject_aliasing() -> None:
    """Aliasing depends on addresses, which a layout does not fix."""
    call = _Call(distinct=True, out=True)
    q, k, v, gate, beta = call.inputs
    slot = HEADS * 128 * 128
    # A pool laid out like the planned one that overlaps gate's storage.
    buffer = torch.empty(gate.numel() + call.storage.numel(), device="cuda")
    buffer[: gate.numel()].view_as(gate).copy_(gate)
    shared_gate = buffer[: gate.numel()].view_as(gate)
    aliased = buffer[gate.numel() - slot :].as_strided(call.pool.shape, call.pool.stride())
    assert aliased.data_ptr() % 128 == call.pool.data_ptr() % 128
    out = call.kwargs["out"]
    # An output laid out like the planned one inside the checkpoint pool.
    checkpoint_out = call.checkpoint_storage.view(out.dtype).as_strided(out.shape, out.stride())
    assert checkpoint_out.data_ptr() % 128 == out.data_ptr() % 128
    plan = call.plan()
    saved = [storage.clone() for storage in call.storages]
    with pytest.raises(ValueError, match="must not alias"):
        paged_chunk_kda(q, k, v, shared_gate, beta, aliased, call.routes, **call.kwargs, plan=plan)
    for alias in (v, checkpoint_out):
        with pytest.raises(ValueError, match="out must not alias"):
            call(plan, out=alias)
    assert_bitwise(call.storages, saved, "pools after a rejected alias")


@torch.no_grad()
def test_planned_call_advances_versions_and_checks_writability() -> None:
    call = _Call(distinct=True, out=True)
    out, checkpoint_pool = call.kwargs["out"], call.kwargs["state_checkpoints"].state_pool
    plan = call.plan()
    versions = out._version, call.pool._version, checkpoint_pool._version
    assert call(plan) is out
    assert out._version > versions[0] and call.pool._version > versions[1] and checkpoint_pool._version > versions[2]
    saved = [storage.clone() for storage in call.storages]
    with torch.inference_mode():
        inference_out = torch.empty_like(out)
    with pytest.raises(RuntimeError, match="inference_mode"):
        call(plan, out=inference_out)
    with pytest.raises(ValueError, match="must not require grad"):
        call(plan, out=out.clone().requires_grad_())
    assert_bitwise(call.storages, saved, "pools after a rejected output")


@torch.no_grad()
def test_inference_pool_outside_inference_mode_matches_the_default_path() -> None:
    """Both paths write a pool allocated under inference mode, as the operator's schema allows."""
    call = _Call(checkpoints=False)
    plan = call.plan()
    initial = call.storage.clone()
    expected_output, (expected_storage,) = call.validated()
    for options in ({"plan": plan}, {}):
        with torch.inference_mode():
            call.storage = initial.clone()
            call.pool = call.storage.as_strided(call.pool.shape, call.pool.stride())
        assert_bitwise(call(**options), expected_output, f"output {options}")
        assert_bitwise(call.storage, expected_storage, f"pool {options}")


def test_planned_call_matches_grad_and_compile_rules() -> None:
    call = _Call(checkpoints=False)
    with torch.no_grad():
        plan = call.plan()
    call.inputs = (call.inputs[0].requires_grad_(), *call.inputs[1:])
    with pytest.raises(RuntimeError, match="inference-only"):
        call(plan)
    with torch.no_grad():
        with pytest.raises(RuntimeError, match="run eagerly"):
            torch.compile(call, fullgraph=True)(plan)
        with torch._subclasses.fake_tensor.FakeTensorMode(), pytest.raises(RuntimeError, match="run eagerly"):
            call(plan)


@pytest.mark.parametrize("route", ["dv_prep", "chain"])
@torch.inference_mode()
def test_graph_capture_replays_new_inputs(route, monkeypatch) -> None:
    """Replays read new values, offsets, routes and flags through the captured plan."""
    _force_route(monkeypatch, route)
    call = _Call(out=True)
    initial = call.storage.clone()
    plan = call.plan()
    call(plan)
    call.storage.copy_(initial)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = call(plan)
    for seed in range(1, 4):
        call.refill(seed)
        call.storage.copy_(initial)
        expected_output, expected_storages = call.validated()
        graph.replay()
        assert_bitwise(captured, expected_output, f"replay {seed}")
        assert_bitwise(call.storages, expected_storages, f"replay pool {seed}")
        call.storage.copy_(initial)
        captured.fill_(float("nan"))
        assert_bitwise(call(plan), expected_output, f"eager after capture {seed}")


@pytest.mark.parametrize("route", ["dv_prep", "chain"])
@torch.inference_mode()
def test_plans_on_two_streams(route, monkeypatch) -> None:
    """Two plans of one layout, each built and called on its own stream, overlap safely."""
    _force_route(monkeypatch, route)
    calls = [_Call(seed=index, scale=16, heads=8) for index in range(2)]
    initial = [call.storage.clone() for call in calls]
    inputs = [[call.make_inputs(10 * step + index) for step in range(4)] for index, call in enumerate(calls)]
    expected = [[], []]
    for call, call_inputs, steps in zip(calls, inputs, expected):
        for step_inputs in call_inputs:
            for tensor, fresh in zip(call.inputs, step_inputs):
                tensor.copy_(fresh)
            output, (storage,) = call.validated()
            call.storage.copy_(storage)
            steps.append((output, storage))
    for call, storage in zip(calls, initial):
        call.storage.copy_(storage)
    streams = [torch.cuda.Stream() for _ in calls]
    plans = []
    for call, stream in zip(calls, streams):
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            plans.append(call.plan())
    # Hold both streams until every step is queued, so their launches overlap.
    for stream in streams:
        with torch.cuda.stream(stream):
            torch.cuda._sleep(100_000_000)
    outputs = [[], []]
    for step in range(4):
        for call, plan, call_inputs, stream, steps in zip(calls, plans, inputs, streams, outputs):
            with torch.cuda.stream(stream):
                for tensor, fresh in zip(call.inputs, call_inputs[step]):
                    tensor.copy_(fresh)
                steps.append((call(plan), call.storage.clone()))
    torch.cuda.synchronize()
    for index, (actual, want) in enumerate(zip(outputs, expected)):
        for step, ((output, storage), (want_output, want_storage)) in enumerate(zip(actual, want)):
            assert_bitwise(output, want_output, f"stream {index} output {step}")
            assert_bitwise(storage, want_storage, f"stream {index} pool {step}")
