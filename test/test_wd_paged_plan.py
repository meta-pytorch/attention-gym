"""Planned paged GDN and KDA calls (``paged_chunk_<family>_plan``) match the validated path.

Both operations run one ``PagedChunkPlan``, so its layout, aliasing and write checks run on KDA alone."""

from __future__ import annotations

import pytest
import torch

pytest.importorskip("cutlass.cute", reason="the warpdrive backend requires CuTeDSL")

from attn_gym._backends.arch import cuda_runs_sm100_kernels
from attn_gym.linear import PagedChunkPlan, StateCheckpoints, paged_chunk_gdn_plan, paged_chunk_kda_plan
from attn_gym.linear._delta_rule.warpdrive.drivers import gdn, kda
from attn_gym.linear._delta_rule.warpdrive.drivers.plan import PieceTable
from attn_gym.testing import (
    assert_bitwise,
    cumulative_sequence_offsets,
    make_paged_test_inputs,
    paged_operations,
    strided_state_pool,
)

pytestmark = pytest.mark.skipif(not cuda_runs_sm100_kernels(), reason="warpdrive requires an SM100-family GPU")
WARPDRIVE = {"backend": "warpdrive"}
DRIVERS = {"gdn": gdn, "kda": kda}
PLANNERS = {"gdn": paged_chunk_gdn_plan, "kda": paged_chunk_kda_plan}
each_family = pytest.mark.parametrize("family", DRIVERS)
HEADS = 2
LENGTHS = (300, 0, 129, 64, 211)
ROUTES = (3, 0, 1, 4, 6)  # slot 0 is the null slot
RESUMED = (True, True, False, True, True)
POSITIONS = (128, 0, 64, 64, 192)
CHECKPOINT_SLOTS = (2, 0, 7, 8, 9)  # the empty sequence requests no checkpoint


def _force_route(monkeypatch, family: str, route: str) -> None:
    """Run every shape uncut, split over the value dimension (KDA: with the shared prep) or as a piece chain."""
    driver, split = DRIVERS[family], route == "dv_split"
    chain = PieceTable(16) if route == "chain" else None
    plan = driver.ForwardPlan(chain, 2 if split else 1, torch.cuda.get_device_properties().multi_processor_count)
    monkeypatch.setattr(driver.ForwardPlan, "build", lambda *_, **__: plan)
    monkeypatch.setattr(kda, "PREP_TILE_FRACTION", 1.0 if split else 0.0)


def _rotate(values: tuple, turns: int) -> tuple:
    turns %= len(values)
    return values[turns:] + values[:turns]


class _Call:
    """One paged call layout over a strided pool; ``refill`` changes the values, not the layout.
    ``distinct`` keeps checkpoints in their own pool and ``stretch`` multiplies the sequence lengths. GDN
    shares each key head between two value heads."""

    def __init__(
        self, family, *, checkpoints=True, distinct=False, resumed=True, out=False, seed=0, stretch=1, heads=HEADS
    ):
        self.family, self.stretch, self.heads = family, stretch, heads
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
            positions = torch.tensor(POSITIONS, dtype=torch.int32, device="cuda") * stretch
            self.kwargs["state_checkpoints"] = StateCheckpoints(
                pool, positions, self.routes.new_tensor(CHECKPOINT_SLOTS)
            )

    def make_inputs(self, seed: int) -> tuple[torch.Tensor, ...]:
        key_heads = self.heads // 2 if self.family == "gdn" else None
        inputs = make_paged_test_inputs(self.family, sum(LENGTHS) * self.stretch, heads=self.heads, key_heads=key_heads)
        return tuple(tensor.roll(13 * seed, dims=1) for tensor in inputs)

    def make_pool(self, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
        storage, pool = strided_state_pool(10, self.heads, 128, 128, prefix=0, suffix=32)
        storage.normal_(generator=torch.Generator("cuda").manual_seed(seed))
        return storage, pool

    def offsets(self, turns: int) -> torch.Tensor:
        return cumulative_sequence_offsets([self.stretch * length for length in _rotate(LENGTHS, turns)])

    def refill(self, seed: int) -> None:
        """New inputs, with checkpoints rotating with the lengths, independently of routes and flags."""
        for tensor, fresh in zip(self.inputs, self.make_inputs(seed)):
            tensor.copy_(fresh)
        self.kwargs["cu_seqlens"].copy_(self.offsets(seed))
        self.routes.copy_(self.routes.new_tensor(_rotate(ROUTES, 2 * seed)))
        if (resumed := self.kwargs["has_initial_state"]) is not None:
            resumed.copy_(resumed.new_tensor(_rotate(RESUMED, seed + 1)))
        if (checkpoints := self.kwargs["state_checkpoints"]) is not None:
            checkpoints.checkpoint_positions.copy_(self.routes.new_tensor(_rotate(POSITIONS, seed)) * self.stretch)
            checkpoints.checkpoint_slots.copy_(self.routes.new_tensor(_rotate(CHECKPOINT_SLOTS, seed)))

    def arguments(self, **changes) -> dict:
        """The call's arguments by name, with ``changes`` in place of its own."""
        inputs = dict(zip(("q", "k", "v", "gate", "beta"), self.inputs))
        return {**inputs, "state_cache": self.pool, "state_indices": self.routes, **self.kwargs, **changes}

    def plan(self, **changes) -> PagedChunkPlan:
        return PLANNERS[self.family](**self.arguments(**{"kernel_options": WARPDRIVE, **changes}))

    def __call__(self, plan: PagedChunkPlan | None = None, **changes) -> torch.Tensor:
        fixed = {"kernel_options": WARPDRIVE} if plan is None else {"plan": plan}
        paged, _ = paged_operations(self.family)
        return paged(**self.arguments(**{**fixed, **changes}))

    def validated(self, **build) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Output and pools of the validated path from the current pools, which are restored. It
        writes a separate output, and NaNs fill ``out`` for the planned call to overwrite."""
        saved = [storage.clone() for storage in self.storages]
        out = self.kwargs["out"]
        output = self(out=None if out is None else torch.empty_like(out), **build)
        expected = [storage.clone() for storage in self.storages]
        for storage, initial in zip(self.storages, saved):
            storage.copy_(initial)
        if out is not None:
            out.fill_(float("nan"))
        return output, expected

    def check(self, plan: PagedChunkPlan, label: str = "", **build) -> torch.Tensor:
        """Run the planned call: it returns ``out`` when given, with the output and pools of the validated
        path. ``build`` holds the arguments that only the plan was given."""
        expected_output, expected_storages = self.validated(**build)
        output = self(plan)
        assert self.kwargs["out"] is None or output is self.kwargs["out"]
        assert_bitwise(output, expected_output, f"output {label}")
        assert_bitwise(self.storages, expected_storages, f"pools {label}")
        return output


def _strided(tensor: torch.Tensor) -> torch.Tensor:
    return torch.cat((tensor, tensor), dim=-1)[..., :128]


class _Subclass(torch.Tensor):
    pass


def _offset_copy(tensor: torch.Tensor, elements: int = 1) -> torch.Tensor:
    """The same values and strides, on a base that many elements past an aligned one."""
    span = 1 + sum((size - 1) * stride for size, stride in zip(tensor.shape, tensor.stride()))
    buffer = torch.empty(span + elements, dtype=tensor.dtype, device=tensor.device)
    return buffer[elements:].as_strided(tensor.shape, tensor.stride()).copy_(tensor)


def _byte_offset(tensor: torch.Tensor) -> torch.Tensor:
    """Uninitialized memory of the same layout one byte past an aligned base, as DLPack imports can be."""
    size = tensor.element_size()
    span = 1 + sum((length - 1) * stride for length, stride in zip(tensor.shape, tensor.stride()))
    buffer = torch.empty(span * size + 1, dtype=torch.uint8, device=tensor.device)
    return torch.from_dlpack(buffer[1:]).view(tensor.dtype).as_strided(tensor.shape, tensor.stride())


def _negated_positions(call: _Call) -> dict:
    pool, positions, slots = call.kwargs["state_checkpoints"]
    return {"state_checkpoints": StateCheckpoints(pool, positions._neg_view(), slots)}


@pytest.mark.parametrize(
    ("checkpoints", "out", "resumed"), [(False, False, False), (True, True, True)], ids=["bare", "full"]
)
@pytest.mark.parametrize("route", ["uncut", "dv_split", "chain"])
@each_family
@torch.inference_mode()
def test_plan_matches_validated_path_bitwise(family, route, checkpoints, out, resumed, monkeypatch) -> None:
    """Repeated planned calls with new values and the advanced pool match the validated path."""
    _force_route(monkeypatch, family, route)
    call = _Call(family, checkpoints=checkpoints, distinct=True, out=out, resumed=resumed)
    storages = [storage.clone() for storage in call.storages]
    plan = call.plan()
    assert_bitwise(call.storages, storages, "planning moved state")
    for step in range(3):
        call.refill(seed=step)
        call.check(plan, label=f"step {step}")


@each_family
@torch.inference_mode()
def test_fp16_paged_plan(family) -> None:
    """Use the real selector on a long pack, including KDA's fixed FP16 operand precision."""
    call = _Call(family, stretch=32)
    q, k, v, gate, beta = call.inputs
    call.inputs = q.half(), k.half(), v.half(), gate, beta
    call.check(call.plan())


@pytest.mark.parametrize("route", ["uncut", "chain"])
@each_family
@torch.inference_mode()
def test_plan_runs_other_tensors_of_its_layout(family, route, monkeypatch) -> None:
    """Serving layers share a plan, and an engine slices routing vectors from batch buffers at any element."""
    _force_route(monkeypatch, family, route)
    planned, call = (_Call(family, distinct=True, out=True, seed=seed) for seed in range(2))
    saved = [storage.clone() for storage in planned.storages]
    pool, positions, slots = call.kwargs["state_checkpoints"]
    call.routes = _offset_copy(call.routes)
    call.kwargs |= {
        "cu_seqlens": _offset_copy(call.kwargs["cu_seqlens"]),
        "has_initial_state": _offset_copy(call.kwargs["has_initial_state"]),
        "state_checkpoints": StateCheckpoints(pool, _offset_copy(positions), _offset_copy(slots)),
    }
    if family == "kda":
        call.inputs = (*call.inputs[:-1], _offset_copy(call.inputs[-1]))  # beta also uses element alignment
    plans = {"aligned": planned.plan(), "offset": call.plan()}
    call.refill(seed=1)  # other offsets, routes, flags and checkpoint slots than the planned tensors hold
    for label, plan in plans.items():
        call.check(plan, f"of the plan built from {label} vectors")
    assert_bitwise(planned.storages, saved, "planned pools")


@pytest.mark.parametrize(
    ("family", "dtype"),
    [("gdn", torch.bfloat16), ("kda", torch.float32), ("kda", torch.bfloat16)],
    ids=["gdn-bf16", "kda-fp32", "kda-bf16"],
)
@pytest.mark.parametrize("route", ["uncut", "chain"])
@torch.inference_mode()
def test_plan_runs_a_misaligned_pool(family, route, dtype, monkeypatch) -> None:
    _force_route(monkeypatch, family, route)
    call = _Call(family, checkpoints=False)
    pool = call.pool.to(dtype).contiguous()
    call.pool = _offset_copy(pool, 2)
    plan = call.plan()
    call.pool = _offset_copy(pool, 1)  # per-layer pools may start at different elements
    call.storages = [call.pool]
    call.check(plan)
    with pytest.raises(ValueError, match="^state_cache does not match the plan"):
        call(plan, state_cache=_byte_offset(pool))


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
        ("state_cache", lambda call: {"state_cache": _offset_copy(call.pool)}),
        (
            "state_cache",
            lambda call: {
                "state_cache": call.storage.view(torch.bfloat16).as_strided(call.pool.shape, call.pool.stride())
            },
        ),
        ("cu_seqlens", lambda call: {"cu_seqlens": _byte_offset(call.kwargs["cu_seqlens"])}),
        ("state_checkpoints", _negated_positions),
        (
            "state_indices",  # a slice of a tensor without storage starts at its offset, not at zero
            lambda call: {
                "state_indices": torch._efficientzerotensor(len(ROUTES) + 1, dtype=torch.int32, device="cuda")[1:]
            },
        ),
        ("out", lambda call: {"out": torch.empty_like(call.inputs[2])}),
    ],
)
@torch.inference_mode()
def test_layout_mismatch_names_the_argument(name, change) -> None:
    """Lazily negated views lay their raw storage out like the plan's tensors, but match no plan."""
    call = _Call("kda")
    pool, *vectors = call.kwargs["state_checkpoints"]
    call.kwargs["state_checkpoints"] = StateCheckpoints(pool.contiguous(), *vectors)
    plan = call.plan()
    saved = call.storage.clone()
    changes = change(call)
    with pytest.raises(ValueError, match=f"^{name} does not match the plan"):
        call(plan, **changes)
    assert_bitwise(call.storage, saved, "pool after a mismatch")


@pytest.mark.parametrize("start", [0, 1])
@pytest.mark.parametrize("field", StateCheckpoints._fields)
@torch.no_grad()
def test_functionalized_tensors_match_no_plan(field, start) -> None:
    """``torch.func.functionalize`` hands over plain tensors with a null storage, outside any dispatch mode."""
    call = _Call("kda")
    pool, *vectors = call.kwargs["state_checkpoints"]
    checkpoints = call.kwargs["state_checkpoints"] = StateCheckpoints(pool.contiguous(), *vectors)
    plan = call.plan()

    def planned(buffer):
        return call(plan, state_checkpoints=checkpoints._replace(**{field: buffer[start:]}))

    tensor = getattr(checkpoints, field)
    with pytest.raises(ValueError, match="^state_checkpoints does not match the plan"):
        torch.func.functionalize(planned)(torch.cat((tensor[:start], tensor)))


@each_family
@torch.inference_mode()
def test_planned_call_rejects_build_arguments_and_the_other_family(family) -> None:
    call = _Call(family, checkpoints=False)
    other = _Call("kda" if family == "gdn" else "gdn", checkpoints=False)
    plan, other_plan = call.plan(), other.plan()
    assert type(plan) is type(other_plan) is PagedChunkPlan
    saved = call.storage.clone()
    build_arguments = [{"kernel_options": WARPDRIVE}, {"replay_state": ()}]
    if family == "gdn":
        build_arguments.append({"scale": 128**-0.5})  # rejected even at its default value
    for changes in build_arguments:
        with pytest.raises(ValueError, match=f"planned paged_chunk_{family} call takes no .*{next(iter(changes))}"):
            call(plan, **changes)
    with pytest.raises(ValueError, match=f"^paged_chunk_{family} needs a plan from paged_chunk_{family}_plan"):
        call(other_plan)
    assert_bitwise(call.storage, saved, "pool after a rejected call")


def _options(**options):
    return lambda call: {"kernel_options": {**WARPDRIVE, **options}}


def _dense(call: _Call) -> dict:
    """A valid one-token dense batch, which the default path packs into a copy."""
    call.inputs = tuple(tensor[:, :1] for tensor in call.inputs)
    call.routes = call.routes[:1]
    return {"cu_seqlens": None, "has_initial_state": None}


# Checks that each operation makes for itself.
INELIGIBLE = [
    (TypeError, "must share dtype", lambda call: {"q": call.inputs[0].float()}),
    (TypeError, "must be float32", lambda call: {"gate": call.inputs[3].bfloat16()}),
    (
        ValueError,
        "cannot read gate in place",
        lambda call: {"gate": torch.stack((call.inputs[3],) * 2, -1)[..., 0]},
    ),
    (ValueError, "needs cu_seqlens", _dense),
    (ValueError, "excludes device_plan", _options(device_plan=True)),
    (ValueError, "needs the warpdrive backend", _options(backend="fused")),
    (ValueError, "split schedules are not supported by paged_chunk_{family}_plan", _options(split_forward=True)),
]
KDA_INELIGIBLE = [
    (ValueError, "paged_chunk_kda_plan has no backward", _options(exact_recompute=True)),
    (ValueError, "schedule", _options(schedule="persistent")),
    # Tensors that no plan takes, from either operation.
    (ValueError, "beta is not", lambda call: {"beta": call.inputs[4].to_sparse()}),
    (ValueError, "q is not", lambda call: {"q": call.inputs[0].as_subclass(_Subclass)}),
    (
        ValueError,
        "state_indices is not",
        lambda call: {"state_indices": torch._efficientzerotensor(call.routes.shape, dtype=torch.int32, device="cuda")},
    ),
    (ValueError, "state_indices is not", lambda call: {"state_indices": call.routes._neg_view()}),
    (ValueError, "state_cache is not", lambda call: {"state_cache": _byte_offset(call.pool)}),
]


@pytest.mark.parametrize(
    ("family", "error", "match", "change"),
    [
        *((family, *case) for family in DRIVERS for case in INELIGIBLE),
        ("gdn", ValueError, "cannot read beta in place", lambda call: {"beta": _offset_copy(call.inputs[4])}),
        *(("kda", *case) for case in KDA_INELIGIBLE),
    ],
)
@torch.inference_mode()
def test_ineligible_calls_do_not_plan(family, error, match, change) -> None:
    """A plan cannot cast, copy or pack its operands as the unplanned call does, nor honor every option."""
    call = _Call(family, checkpoints=False)
    changes = change(call)
    with pytest.raises(error, match=match.format(family=family)):
        call.plan(**changes)


@pytest.mark.parametrize(
    ("family", "stretch", "build"),
    [
        ("gdn", 1, {"scale": 0.25}),
        ("gdn", 32, {"kernel_options": {**WARPDRIVE, "batch_invariant": True}}),  # long enough to chain by default
        ("kda", 8, {"kernel_options": {**WARPDRIVE, "batch_invariant": True}}),
        ("kda", 8, {"kernel_options": {**WARPDRIVE, "intra_chunk_dtypes": "bf16"}}),
    ],
    ids=["gdn-scale", "gdn-batch_invariant", "kda-batch_invariant", "kda-intra_chunk_dtypes"],
)
@torch.inference_mode()
def test_plan_fixes_its_build_arguments(family, stretch, build) -> None:
    """Planned output matches the unplanned call with the same arguments, which differ from the defaults' bits."""
    call = _Call(family, checkpoints=False, stretch=stretch)
    default, _ = call.validated()
    output = call.check(call.plan(**build), **build)
    assert not torch.equal(output, default)


@each_family
@torch.no_grad()
def test_plan_reads_parameters_without_tracking_them(family) -> None:
    call = _Call(family, checkpoints=False)
    call.inputs = tuple(map(torch.nn.Parameter, call.inputs))
    assert not call.check(call.plan()).requires_grad


@torch.inference_mode()
def test_planned_calls_still_reject_aliasing() -> None:
    """Aliasing depends on addresses, which a layout does not fix."""
    call = _Call("kda", distinct=True, out=True)
    _, _, v, gate, _ = call.inputs
    slot = HEADS * 128 * 128
    # A pool laid out like the planned one that overlaps gate's storage.
    buffer = torch.empty(gate.numel() + call.storage.numel(), device="cuda")
    buffer[: gate.numel()].view_as(gate).copy_(gate)
    shared_gate = buffer[: gate.numel()].view_as(gate)
    aliased = buffer[gate.numel() - slot :].as_strided(call.pool.shape, call.pool.stride())
    assert aliased.data_ptr() % 16 == call.pool.data_ptr() % 16
    out = call.kwargs["out"]
    # An output laid out like the planned one inside the checkpoint pool.
    checkpoint_out = call.checkpoint_storage.view(out.dtype).as_strided(out.shape, out.stride())
    assert checkpoint_out.data_ptr() % 16 == out.data_ptr() % 16
    plan = call.plan()
    saved = [storage.clone() for storage in call.storages]
    with pytest.raises(ValueError, match="must not alias"):
        call(plan, gate=shared_gate, state_cache=aliased)
    for alias in (v, checkpoint_out):
        with pytest.raises(ValueError, match="out must not alias"):
            call(plan, out=alias)
    assert_bitwise(call.storages, saved, "pools after a rejected alias")


@torch.no_grad()
def test_planned_call_advances_versions_and_checks_writability() -> None:
    call = _Call("kda", distinct=True, out=True)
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
    call = _Call("kda", checkpoints=False)
    plan = call.plan()
    initial = call.storage.clone()
    expected_output, (expected_storage,) = call.validated()
    for options in ({"plan": plan}, {}):
        with torch.inference_mode():
            call.storage = initial.clone()
            call.pool = call.storage.as_strided(call.pool.shape, call.pool.stride())
        assert_bitwise(call(**options), expected_output, f"output {options}")
        assert_bitwise(call.storage, expected_storage, f"pool {options}")


@each_family
def test_planned_call_matches_grad_and_compile_rules(family) -> None:
    call = _Call(family, checkpoints=False)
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


@pytest.mark.parametrize("route", ["dv_split", "chain"])
@each_family
@torch.inference_mode()
def test_graph_capture_replays_new_inputs(family, route, monkeypatch) -> None:
    """Replays read new values, offsets, routes and flags through the captured plan."""
    _force_route(monkeypatch, family, route)
    call = _Call(family, out=True)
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


@pytest.mark.parametrize("route", ["dv_split", "chain"])
@each_family
@torch.inference_mode()
def test_plans_on_two_streams(family, route, monkeypatch) -> None:
    """Two plans of one layout, each built and called on its own stream, overlap safely."""
    _force_route(monkeypatch, family, route)
    calls = [_Call(family, seed=index, stretch=16, heads=8) for index in range(2)]
    inputs = [[call.make_inputs(10 * step + index) for step in range(4)] for index, call in enumerate(calls)]

    def run(index, step, plan=None):
        for tensor, fresh in zip(calls[index].inputs, inputs[index][step]):
            tensor.copy_(fresh)
        return calls[index](plan), calls[index].storage.clone()

    initial = [call.storage.clone() for call in calls]
    expected = {(index, step): run(index, step) for step in range(4) for index in range(2)}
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
    outputs = {}
    for index, step in expected:
        with torch.cuda.stream(streams[index]):
            outputs[index, step] = run(index, step, plans[index])
    torch.cuda.synchronize()
    for key, want in expected.items():
        assert_bitwise(outputs[key], want, f"stream and step {key}, output and pool")
