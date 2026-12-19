"""``paged_chunk_kda`` raw-input transforms on vLLM's fused projection layout (NOTE [Fused input prep] in
``kda_common``)."""

from __future__ import annotations

import pytest
import torch

pytest.importorskip("cutlass.cute", reason="the warpdrive backend requires CuTeDSL")

from attn_gym._backends.arch import cuda_runs_sm100_kernels
from attn_gym.linear import ReplayState, paged_chunk_kda, paged_chunk_kda_plan
from attn_gym.linear._delta_rule.warpdrive.bundles.kda_warmup_forward import _compile_warmup_forward
from attn_gym.linear._delta_rule.warpdrive.drivers import kda
from attn_gym.linear.kda import bound_gate
from attn_gym.linear.kda.impl.warpdrive_ops import chunk_warpdrive_packed_fwd_paged_op
from attn_gym.testing import assert_bitwise, cumulative_sequence_offsets

pytestmark = pytest.mark.skipif(not cuda_runs_sm100_kernels(), reason="warpdrive requires an SM100-family GPU")
# The 9240-byte projection pitch needs the non-TMA load path even on aligned storage.
HEADS, DIM = 12, 128
LENGTHS = (300, 0, 129, 64, 211)
TOKENS = sum(LENGTHS)
ROUTES = (3, 0, 1, 4, 6)  # slot 0 is the null slot
RESUMED = (True, True, False, True, True)
ROUTE_PLANS = {
    "uncut": lambda sm: kda.ForwardPlan(None, 1, sm),
    "dv_prep": lambda sm: kda.ForwardPlan(None, 2, sm),
    "chain": lambda sm: kda.ForwardPlan(kda.PieceTable(16), 1, sm),
}


def _use_route(monkeypatch, route: str) -> None:
    plan = ROUTE_PLANS[route](torch.cuda.get_device_properties().multi_processor_count)
    monkeypatch.setattr(kda.ForwardPlan, "build", lambda *_: plan)
    monkeypatch.setattr(kda, "PREP_TILE_FRACTION", 1.0)


def _raw_inputs(seed: int = 0) -> tuple[tuple[torch.Tensor, ...], dict]:
    """Q, K, V and beta logits as views of one ``[T, 3 H K + H]`` projection, a raw gate and the
    transform arguments, as vLLM's Ling layer holds them."""
    generator = torch.Generator("cuda").manual_seed(seed)

    def randn(*shape):
        return torch.randn(shape, device="cuda", generator=generator)

    projection = randn(TOKENS, 3 * HEADS * DIM + HEADS).bfloat16()
    q, k, v = (block.view(1, TOKENS, HEADS, DIM) for block in projection[:, : 3 * HEADS * DIM].chunk(3, dim=-1))
    beta = projection[:, 3 * HEADS * DIM :].unsqueeze(0)
    gate = randn(1, TOKENS, HEADS, DIM).bfloat16()
    transforms = {
        "gate_transform": "bounded",
        "A_log": 0.5 * randn(HEADS),
        "dt_bias": 0.5 * randn(HEADS, DIM),
        "lower_bound": -5.0,
        "beta_sigmoid": True,
        "qk_l2norm": True,
    }
    return (q, k, v, gate, beta), transforms


def _call(inputs, pool, backend="warpdrive", **kwargs) -> torch.Tensor:
    return paged_chunk_kda(
        *inputs,
        pool,
        torch.tensor(ROUTES, dtype=torch.int32, device="cuda"),
        cu_seqlens=cumulative_sequence_offsets(LENGTHS),
        has_initial_state=torch.tensor(RESUMED, device="cuda"),
        kernel_options={"backend": backend},
        **kwargs,
    )


def _pool() -> torch.Tensor:
    generator = torch.Generator("cuda").manual_seed(1)
    return 0.05 * torch.randn(8, HEADS, DIM, DIM, device="cuda", generator=generator)


def _prepared(inputs, transforms) -> tuple[torch.Tensor, ...]:
    """The public unfused transforms, as vLLM applies them today."""
    from attn_gym.linear.kda import l2norm

    q, k, v, gate, beta = inputs
    gate = bound_gate(gate, transforms["A_log"], transforms["dt_bias"], lower_bound=transforms["lower_bound"])
    return l2norm(q), l2norm(k), v, gate, beta.float().sigmoid()


def _rel(actual: torch.Tensor, expected: torch.Tensor) -> float:
    actual, expected = actual.double(), expected.double()
    return ((actual - expected).norm() / expected.norm()).item()


def _max_error(actual: torch.Tensor, expected: torch.Tensor) -> float:
    """The largest elementwise error relative to the largest expected magnitude."""
    actual, expected = actual.double(), expected.double()
    return ((actual - expected).abs().max() / expected.abs().max()).item()


@pytest.mark.parametrize("route", ROUTE_PLANS)
@torch.no_grad()
def test_transforms_match_the_unfused_layer_bitwise(route, monkeypatch) -> None:
    """Raw projection views and a caller output, with no operand copies, match the grad-mode
    validated path bit for bit."""
    _use_route(monkeypatch, route)
    routed = torch.tensor(ROUTES, device="cuda")
    for step in range(3):
        inputs, transforms = _raw_inputs(seed=step)
        pools = [_pool() for _ in range(3)]
        outs = [torch.empty(1, TOKENS, HEADS, DIM, dtype=torch.bfloat16, device="cuda") for _ in range(2)]
        unfused = _call(_prepared(inputs, transforms), pools[2])
        with torch.inference_mode(False), torch.enable_grad():
            _call(inputs, pools[1], out=outs[1], **transforms)
        # A serving layer holds these inputs as Parameters; the validated path accepts them like plain tensors.
        if step:
            for name in ("A_log", "dt_bias"):
                transforms[name] = torch.nn.Parameter(transforms[name])
        clone = torch.Tensor.clone
        monkeypatch.setattr(torch.Tensor, "clone", lambda *a, **k: pytest.fail("operand copy"))
        assert _call(inputs, pools[0], out=outs[0], **transforms) is outs[0]
        monkeypatch.setattr(torch.Tensor, "clone", clone)
        assert_bitwise(outs[0], outs[1], f"output {step}")
        assert_bitwise(pools[0], pools[1], f"pool {step}")
        # The unfused layer rounds normalized Q and K to BF16; the kernels keep them in FP32.
        for actual, expected in ((outs[0], unfused), (pools[0][routed], pools[2][routed])):
            assert _rel(actual, expected) < 1e-2
            assert _max_error(actual, expected) < 5e-2


@torch.inference_mode()
def test_projection_alignment_specializes_once_per_load_path(monkeypatch) -> None:
    """Token count and pitch vary independently; the compiled bundle needs only alignment."""
    _use_route(monkeypatch, "uncut")
    inputs, transforms = _raw_inputs()
    pool = _pool()
    slots = torch.tensor([1], device="cuda", dtype=torch.int32)
    _compile_warmup_forward.cache_clear()
    for tokens, padding in ((1, 0), (16, 4), (37, 8), (31, 12), (9, 1)):
        q, k, v, gate, beta = (x[:, :tokens].half() for x in inputs)
        q = torch.nn.functional.pad(q, (0, padding))[..., :DIM]
        cu = cumulative_sequence_offsets([tokens])
        compact = (x.clone(memory_format=torch.contiguous_format) for x in (q, k, v))
        expected = paged_chunk_kda(*compact, gate, beta, pool.clone(), slots, cu_seqlens=cu, **transforms)
        actual = paged_chunk_kda(q, k, v, gate, beta, pool.clone(), slots, cu_seqlens=cu, **transforms)
        assert actual.stride(1) == HEADS * DIM
        assert_bitwise(actual, expected, f"output {tokens}")
    assert _compile_warmup_forward.cache_info().currsize == 2


@pytest.mark.parametrize("flag", ["gate_transform", "beta_sigmoid", "qk_l2norm"])
@torch.inference_mode()
def test_each_transform_alone(flag) -> None:
    inputs, transforms = _raw_inputs()
    prepared = _prepared(inputs, transforms)
    index = {"gate_transform": (3,), "beta_sigmoid": (4,), "qk_l2norm": (0, 1)}[flag]
    mixed = tuple(raw if i in index else prepared[i].contiguous() for i, raw in enumerate(inputs))
    kwargs = {
        name: transforms[name]
        for name in ((flag, "A_log", "dt_bias", "lower_bound") if flag == "gate_transform" else (flag,))
    }
    expected_pool, pool = _pool(), _pool()
    expected = _call(prepared, expected_pool)
    actual = _call(mixed, pool, **kwargs)
    tolerance = 1e-2 if flag == "qk_l2norm" else 1e-3
    for fused, unfused in ((actual, expected), (pool, expected_pool)):
        assert _rel(fused, unfused) < tolerance
        assert _max_error(fused, unfused) < 5 * tolerance


@pytest.mark.parametrize("path", ["fused", "replay"])
@torch.inference_mode()
def test_other_paths_apply_the_transforms_first(path) -> None:
    """The Triton backend and replay run the public unfused transforms, so they match bitwise."""
    inputs, transforms = _raw_inputs()
    kwargs = {}
    if path == "replay":
        slots = 8
        kwargs["replay_state"] = ReplayState(
            *(torch.zeros(slots, 64, HEADS, DIM, dtype=torch.bfloat16, device="cuda") for _ in range(3)),
            torch.zeros(slots, 64, HEADS, DIM, device="cuda"),
            torch.zeros(slots, 64, HEADS, device="cuda"),
            torch.zeros(slots, dtype=torch.int32, device="cuda"),
        )
    backend = "fused" if path == "fused" else "warpdrive"
    expected_pool, pool = _pool(), _pool()
    expected = _call(_prepared(inputs, transforms), expected_pool, backend, **kwargs)
    if path == "replay":
        kwargs["replay_state"] = ReplayState(*(torch.zeros_like(t) for t in kwargs["replay_state"]))
    actual = _call(inputs, pool, backend, **kwargs, **transforms)
    assert_bitwise(actual, expected, "output")
    assert_bitwise(pool, expected_pool, "pool")


@pytest.mark.parametrize(
    ("bad", "error"),
    [
        ({"gate_transform": "softplus"}, ValueError),
        ({"gate_transform": None}, ValueError),
        ({"lower_bound": 0.5}, ValueError),
        ({"lower_bound": float("nan")}, ValueError),
        ({"dt_bias": "column_major"}, ValueError),
        ({"beta_sigmoid": 1}, TypeError),
        ({"qk_l2norm": 1}, TypeError),
    ],
)
@torch.inference_mode()
def test_rejects_invalid_transforms_with_or_without_a_plan(bad, error) -> None:
    """A plan holds each transform argument's type and value, so it cannot admit an argument that
    validation rejects."""
    inputs, transforms = _raw_inputs()
    args = (*inputs, _pool(), torch.tensor(ROUTES, dtype=torch.int32, device="cuda"))
    cu_seqlens = cumulative_sequence_offsets(LENGTHS)
    plan = paged_chunk_kda_plan(*args, cu_seqlens=cu_seqlens, kernel_options={"backend": "warpdrive"}, **transforms)
    if bad.get("dt_bias") == "column_major":
        bad = {"dt_bias": transforms["dt_bias"].t().contiguous().t()}
    with pytest.raises(error):
        _call(inputs, args[5], **{**transforms, **bad})
    with pytest.raises(ValueError, match="does not match the plan"):
        paged_chunk_kda(*args, cu_seqlens=cu_seqlens, **{**transforms, **bad}, plan=plan)


@torch.inference_mode()
def test_beta_logit_rows_need_only_element_alignment() -> None:
    """Three heads put BF16 beta-logit rows 14 bytes apart."""
    heads, generator = 3, torch.Generator("cuda").manual_seed(5)
    q, k, v = torch.randn(3, 1, TOKENS, heads, DIM, device="cuda", generator=generator)
    q, k = torch.nn.functional.normalize(torch.stack((q, k)), dim=-1)
    q, k, v = (x.bfloat16() for x in (q, k, v))
    gate = -torch.rand(1, TOKENS, heads, DIM, device="cuda", generator=generator) * 0.1
    logits = torch.randn(TOKENS, 2 * heads + 1, device="cuda", generator=generator).bfloat16()[:, heads + 1 :]
    pool = torch.zeros(8, heads, DIM, DIM, device="cuda")
    expected = _call((q, k, v, gate, logits.float().sigmoid().unsqueeze(0)), pool.clone())
    actual = _call((q, k, v, gate, logits.unsqueeze(0)), pool, beta_sigmoid=True)
    assert _rel(actual, expected) < 1e-3


def test_gate_parameters_are_inference_only() -> None:
    inputs, transforms = _raw_inputs()
    pool, routes = _pool(), torch.tensor(ROUTES, dtype=torch.int32, device="cuda")
    expected_pool = pool.clone()
    with torch.no_grad():
        plan = paged_chunk_kda_plan(
            *inputs, pool, routes, cu_seqlens=cumulative_sequence_offsets(LENGTHS), **transforms
        )
        transforms["A_log"].requires_grad_()
    with pytest.raises(RuntimeError, match="inference-only"):
        _call(inputs, pool, **transforms)
    with pytest.raises(RuntimeError, match="inference-only"):
        paged_chunk_kda(*inputs, pool, routes, cu_seqlens=cumulative_sequence_offsets(LENGTHS), **transforms, plan=plan)
    assert_bitwise(pool, expected_pool, "pool")


@pytest.mark.parametrize("target", ["pool", "out"])
@torch.inference_mode()
def test_rejects_gate_parameters_aliasing_the_pool_or_output(target) -> None:
    """Planned calls check the gate parameters' addresses too, which a plan's layout does not fix."""
    inputs, transforms = _raw_inputs()
    pool, out = _pool(), torch.empty(1, TOKENS, HEADS, DIM, dtype=torch.bfloat16, device="cuda")
    args = (*inputs, pool, torch.tensor(ROUTES, dtype=torch.int32, device="cuda"))
    kwargs = {"cu_seqlens": cumulative_sequence_offsets(LENGTHS), "out": out, **transforms}
    plan = paged_chunk_kda_plan(*args, kernel_options={"backend": "warpdrive"}, **kwargs)
    words = pool.view(-1) if target == "pool" else out.view(-1).view(torch.float32)
    kwargs["dt_bias"] = words[: HEADS * DIM].view(HEADS, DIM)
    expected_pool = pool.clone()
    for options in ({"kernel_options": {"backend": "warpdrive"}}, {"plan": plan}):
        with pytest.raises(ValueError, match="alias"):
            paged_chunk_kda(*args, **kwargs, **options)
        assert_bitwise(pool, expected_pool, f"pool {options}")


@pytest.mark.parametrize("parameters", [False, True], ids=["tensors", "parameters"])
@pytest.mark.parametrize("route", ROUTE_PLANS)
@torch.inference_mode()
def test_plan_with_transforms_matches_the_validated_path_bitwise(route, parameters, monkeypatch) -> None:
    """A plan runs fresh projections, gate parameters (``nn.Parameter`` in vLLM), pools, resume flags
    and outputs laid out like its own."""
    _use_route(monkeypatch, route)
    routes, cu_seqlens = torch.tensor(ROUTES, dtype=torch.int32, device="cuda"), cumulative_sequence_offsets(LENGTHS)

    def layer(seed):
        inputs, transforms = _raw_inputs(seed)
        if parameters:
            for name in ("A_log", "dt_bias"):
                transforms[name] = torch.nn.Parameter(transforms[name], requires_grad=False)
        out = torch.empty(1, TOKENS, HEADS, DIM, dtype=torch.bfloat16, device="cuda")
        resumed = torch.tensor(RESUMED, device="cuda")
        kwargs = {"cu_seqlens": cu_seqlens, "has_initial_state": resumed, "out": out, **transforms}
        return (*inputs, _pool(), routes), kwargs

    args, kwargs = layer(0)
    plan = paged_chunk_kda_plan(*args, kernel_options={"backend": "warpdrive"}, **kwargs)
    for seed in (1, 2):
        args, kwargs = layer(seed)
        pool = args[5]
        initial = pool.clone()
        expected = paged_chunk_kda(*args, kernel_options={"backend": "warpdrive"}, **kwargs).clone()
        expected_pool = pool.clone()
        pool.copy_(initial)
        kwargs["out"].fill_(float("nan"))
        assert_bitwise(paged_chunk_kda(*args, **kwargs, plan=plan), expected, f"output {seed}")
        assert_bitwise(pool, expected_pool, f"pool {seed}")
    for name, value in (("lower_bound", -4.0), ("qk_l2norm", False), ("A_log", kwargs["A_log"][:1])):
        with pytest.raises(ValueError, match=f"^{name} does not match the plan"):
            paged_chunk_kda(*args, **{**kwargs, name: value}, plan=plan)


def test_operator_registration_with_transforms() -> None:
    inputs, transforms = _raw_inputs()
    q, k, v, gate, beta = inputs
    torch.library.opcheck(
        chunk_warpdrive_packed_fwd_paged_op,
        (
            q,
            k,
            v,
            gate,
            beta,
            _pool(),
            torch.tensor(ROUTES, dtype=torch.int32, device="cuda"),
            torch.tensor(RESUMED, device="cuda"),
            cumulative_sequence_offsets(LENGTHS),
            DIM**-0.5,
            torch.empty_like(v),
            "tf32+bf16",
            False,
            None,
            None,
            None,
            *transforms.values(),
        ),
    )
