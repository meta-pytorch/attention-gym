"""Fused KDA input prep on the paged warpdrive forward routes (NOTE [Fused input prep] in
``kda_common``): the bounded gate, beta sigmoid and Q/K L2 norm applied in the kernels to raw,
token-strided views of one fused projection."""

import pytest
import torch

pytest.importorskip("cutlass.cute", reason="the warpdrive backend requires CuTeDSL")

from attn_gym._backends.arch import cuda_runs_sm100_kernels
from attn_gym.linear import StateCheckpoints
from attn_gym.linear._delta_rule.warpdrive.bundles import kda_warmup_forward
from attn_gym.linear._delta_rule.warpdrive.drivers import kda
from attn_gym.linear.kda.naive import naive_recurrent_kda
from attn_gym.testing import CHECKPOINT_SENTINEL, cumulative_sequence_offsets

pytestmark = pytest.mark.skipif(not cuda_runs_sm100_kernels(), reason="warpdrive requires an SM100-family GPU")

# Eight heads keep the fused projection's row stride (3 H K + H BF16 values) 16-byte aligned.
HEADS, DIM = 8, 128
LOWER_BOUND = -5.0
# Null routes 0 and -1, fresh slots 2 and 1, an empty and a one-token sequence.
LENGTHS = (17, 0, 64, 33, 100, 1, 200)
ROUTES = (3, 2, 0, 5, -1, 1, 6)
RESUMED = (1, 0, 1, 1, 1, 0, 1)
PLANS = {
    "uncut": lambda sm: kda.ForwardPlan(None, 1, sm),
    "split_prep": lambda sm: kda.ForwardPlan(None, 2, sm),
    "split": lambda sm: kda.ForwardPlan(None, 2, sm),
    "chain": lambda sm: kda.ForwardPlan(kda.PieceTable(21), 1, sm),
    "chain_length_aware": lambda sm: kda.ForwardPlan(kda.PieceTable(15, span_budget=8), 1, sm),
}


def _use_route(monkeypatch, route: str) -> None:
    sm = torch.cuda.get_device_properties().multi_processor_count
    plan = PLANS[route](sm)
    monkeypatch.setattr(kda.ForwardPlan, "build", lambda *_: plan)
    # The pack is small enough for the shared prep; disable it for the plain d_v split.
    monkeypatch.setattr(kda, "PREP_TILE_FRACTION", 0.0 if route == "split" else 1.0)


def _raw_inputs(normalized_qk: bool, gate_dtype: torch.dtype):
    """Raw q, k, v and beta logits as views of one ``[T, 3 H K + H]`` projection, a raw gate and the
    bounded gate's parameters. Without the L2 norm the projection holds unit q and k rows."""
    generator = torch.Generator("cuda").manual_seed(0)
    tokens, width = sum(LENGTHS), HEADS * DIM

    def randn(*shape):
        return torch.randn(shape, device="cuda", generator=generator)

    qkv = randn(tokens, 3, HEADS, DIM)
    qkv[:, :2] = torch.nn.functional.normalize(qkv[:, :2], dim=-1) if normalized_qk else 0.3 * qkv[:, :2]
    projection = torch.cat([qkv.flatten(1), 2 * randn(tokens, HEADS)], dim=1).bfloat16()
    q, k, v = (projection[:, i * width : (i + 1) * width].unflatten(1, (HEADS, DIM)) for i in range(3))
    beta = projection[:, 3 * width :]
    gate = randn(tokens, HEADS, DIM).to(gate_dtype)
    bounded_gate = (0.5 * randn(HEADS), 0.5 * randn(HEADS, DIM), LOWER_BOUND)
    return (q, k, v, gate, beta), bounded_gate


def _prepare(inputs, bounded_gate, qk_l2norm: bool, dtype: torch.dtype):
    """The unfused transforms in ``dtype``; FP32 rounds normalized q and k to BF16 as vLLM does."""
    q, k, v, gate, beta = (x.to(dtype) for x in inputs)
    a_log, dt_bias, lower_bound = bounded_gate
    gate = lower_bound * torch.sigmoid(a_log.to(dtype).exp()[:, None] * (gate + dt_bias.to(dtype)))
    if qk_l2norm:
        q, k = (x * torch.rsqrt(x.square().sum(-1, keepdim=True) + 1e-6) for x in (q, k))
    if dtype == torch.float32:
        q, k, v = (x.bfloat16() for x in (q, k, v))
    return q, k, v, gate, beta.sigmoid()


def _pool(dtype: torch.dtype) -> torch.Tensor:
    generator = torch.Generator("cuda").manual_seed(1)
    return (0.1 * torch.randn(len(ROUTES), HEADS, DIM, DIM, device="cuda", generator=generator)).to(dtype)


def _forward(inputs, pool, **transforms):
    routes = torch.tensor(ROUTES, dtype=torch.int32, device="cuda")
    resumed = torch.tensor(RESUMED, dtype=torch.uint8, device="cuda")
    output, _ = kda.kda_forward(
        *inputs,
        cumulative_sequence_offsets(LENGTHS),
        scale=DIM**-0.5,
        initial_state=pool,
        state_indices=routes,
        has_initial_state=resumed,
        intra_chunk_dtypes="bf16",
        **transforms,
    )
    return output


def _fp64_reference(inputs, pool):
    """Token-by-token FP64 recurrence over the routed seeds; null routes output zeros."""
    q, k, v, gate, beta = inputs
    routes = torch.tensor(ROUTES, device="cuda")
    loads = (routes > 0) & torch.tensor(RESUMED, dtype=torch.bool, device="cuda")
    seeds = torch.where(loads[:, None, None, None], pool[routes.clamp_min(0)].double(), 0)
    log2_gate = gate * torch.tensor(1.0, dtype=torch.float64).exp().log2()
    output, state = naive_recurrent_kda(
        *(x[None] for x in (q, k, v, log2_gate, beta)),
        scale=DIM**-0.5,
        initial_state=seeds,
        output_final_state=True,
        cu_seqlens=cumulative_sequence_offsets(LENGTHS),
    )
    return torch.where(_routed_tokens(), output[0], 0), state


def _routed_tokens() -> torch.Tensor:
    routed = [route > 0 for route, length in zip(ROUTES, LENGTHS) for _ in range(length)]
    return torch.tensor(routed, device="cuda")[:, None, None]


def _rel(actual: torch.Tensor, expected: torch.Tensor) -> float:
    return ((actual.double() - expected.double()).norm() / expected.double().norm()).item()


def _assert_no_copy(monkeypatch, inputs) -> list[str]:
    """The bundles launch on the caller's q, k, v, gate and beta views; returns the launched
    routes."""
    launched_routes = []
    for name, first in (("run_warmup_forward", 2), ("run_chain_forward", 1)):
        run = getattr(kda, name)

        def check(*args, _run=run, _first=first, _name=name, **kwargs):
            for launched, given in zip(args[_first : _first + 5], inputs, strict=True):
                assert launched.data_ptr() == given.data_ptr() and launched.stride() == given.stride()
            launched_routes.append("chain" if _name == "run_chain_forward" else "prep" * ("prep_rows" in kwargs))
            return _run(*args, **kwargs)

        monkeypatch.setattr(kda, name, check)
    return launched_routes


@pytest.mark.parametrize("route", PLANS)
@pytest.mark.parametrize("pool_dtype", [torch.float32, torch.bfloat16], ids=["fp32_pool", "bf16_pool"])
@pytest.mark.parametrize("qk_l2norm", [False, True], ids=["gate_beta", "all"])
@torch.no_grad()
def test_fused_prep_matches_unfused(monkeypatch, route, pool_dtype, qk_l2norm) -> None:
    """Fused transforms of strided raw inputs against the unfused FP32 transforms on one route.

    The bounded gate and beta sigmoid differ only by FP32 rounding (an FP32 gate here). The L2
    norm also skips the unfused path's BF16 rounding of normalized q and k (a BF16 gate here), so
    it must be as accurate as the unfused path against an FP64 recurrence."""
    _use_route(monkeypatch, route)
    inputs, bounded_gate = _raw_inputs(not qk_l2norm, torch.bfloat16 if qk_l2norm else torch.float32)
    pool = _pool(pool_dtype)
    unfused_pool, rounded_pool, fused_pool = pool.clone(), pool.clone(), pool.clone()
    unfused = _forward(_prepare(inputs, bounded_gate, qk_l2norm, torch.float32), unfused_pool)
    # Rounding the transformed inputs from FP64 instead of computing them in FP32 measures how far
    # FP32 rounding alone moves the results (through the BF16 roundings of decayed operands).
    q, k, v, gate, beta = _prepare(inputs, bounded_gate, qk_l2norm, torch.float64)
    rounded = _forward((q.bfloat16(), k.bfloat16(), v.bfloat16(), gate.float(), beta.float()), rounded_pool)
    launched_routes = _assert_no_copy(monkeypatch, inputs)
    fused = _forward(inputs, fused_pool, bounded_gate=bounded_gate, beta_sigmoid=True, qk_l2norm=qk_l2norm)
    assert launched_routes == [{"split_prep": "prep", "split": "", "uncut": ""}.get(route, "chain")]

    assert torch.count_nonzero(torch.where(_routed_tokens(), 0, fused)) == 0
    untouched = [slot for slot in range(len(ROUTES)) if slot not in ROUTES]
    assert torch.equal(fused_pool[untouched], pool[untouched])
    if qk_l2norm or pool_dtype == torch.bfloat16:
        exact, state = _fp64_reference((q, k, v, gate, beta), pool)
    if qk_l2norm:
        assert _rel(fused, unfused) < 2e-2
        assert _rel(fused, exact) <= 1.05 * _rel(unfused, exact)
    else:
        assert _rel(fused, unfused) <= max(2 * _rel(rounded, unfused), 1e-6)
        if pool_dtype == torch.float32:
            assert _rel(fused_pool, unfused_pool) <= max(2 * _rel(rounded_pool, unfused_pool), 1e-6)
    if pool_dtype == torch.bfloat16:
        # Tiny FP32 differences can straddle a BF16 rounding boundary. Compare the written
        # slots to FP64 and allow at most one BF16 step at each head's scale in extra error.
        writes = [i for i, slot in enumerate(ROUTES) if slot > 0 and LENGTHS[i]]
        slots = [ROUTES[i] for i in writes]
        target = state[writes]
        actual, baseline = fused_pool[slots], unfused_pool[slots]
        assert _rel(actual, target) <= 1.05 * _rel(baseline, target)
        slack = torch.finfo(pool_dtype).eps * target.abs().amax(dim=(-2, -1), keepdim=True)
        assert torch.all((actual - target).abs() <= (baseline - target).abs() + slack)


@pytest.mark.parametrize("route", PLANS)
@torch.no_grad()
def test_fused_prep_loads_eight_byte_aligned_views(monkeypatch, route) -> None:
    """Offset bases and non-TMA pitches, including across head slices and ragged tails."""
    _use_route(monkeypatch, route)
    inputs, bounded_gate = _raw_inputs(False, torch.bfloat16)
    q, k, v, gate, beta = inputs
    views = tuple(torch.nn.functional.pad(x, (4, 0))[..., 4:] for x in (q, k, v))
    logits = torch.nn.functional.pad(beta, (1, 0))[..., 1:]
    strided = (*views, gate, logits)
    options = {"bounded_gate": bounded_gate, "beta_sigmoid": True, "qk_l2norm": True}
    pool = _pool(torch.float32)
    expected_pool = pool.clone()
    expected = _forward(inputs, expected_pool, **options)
    launched = _assert_no_copy(monkeypatch, strided)
    actual = _forward(strided, pool, **options)
    assert launched
    assert torch.equal(actual, expected)
    assert torch.equal(pool, expected_pool)


@pytest.mark.parametrize("route", ["uncut", "chain"])
@torch.no_grad()
def test_fused_prep_publishes_checkpoints(monkeypatch, route) -> None:
    """A selected prefix of a fused-prep forward holds the state of the unfused one; null routes
    and positions past a sequence publish nothing."""
    _use_route(monkeypatch, route)
    inputs, bounded_gate = _raw_inputs(True, torch.float32)
    positions = torch.tensor([16, 0, 64, 32, 64, 0, 128], dtype=torch.int32, device="cuda")
    slots = torch.arange(1, len(ROUTES) + 1, dtype=torch.int32, device="cuda")
    published = []
    for given, transforms in (
        (_prepare(inputs, bounded_gate, False, torch.float32), {}),
        (inputs, {"bounded_gate": bounded_gate, "beta_sigmoid": True}),
    ):
        checkpoints = StateCheckpoints(
            torch.full((len(ROUTES) + 1, HEADS, DIM, DIM), CHECKPOINT_SENTINEL, device="cuda"), positions, slots
        )
        _forward(given, _pool(torch.float32), state_checkpoints=checkpoints, **transforms)
        published.append(checkpoints.state_pool)
    unfused, fused = published
    # Only multiples of 64 publish, and sequence 2 has a null route.
    assert torch.all(fused[[0, 1, 2, 3, 4, 5, 6]] == CHECKPOINT_SENTINEL)
    assert _rel(fused[7], unfused[7]) < 1e-5


@torch.no_grad()
def test_lower_bound_is_a_runtime_value(monkeypatch) -> None:
    _use_route(monkeypatch, "uncut")
    inputs, (a_log, dt_bias, _) = _raw_inputs(True, torch.float32)
    compile_fn = kda_warmup_forward._compile_warmup_forward
    outputs = []
    for lower_bound in (-5.0, -2.0):
        outputs.append(_forward(inputs, _pool(torch.float32), bounded_gate=(a_log, dt_bias, lower_bound)))
        if lower_bound == -5.0:
            before = compile_fn.cache_info()
    assert compile_fn.cache_info().misses == before.misses
    assert not torch.equal(*outputs)


@pytest.mark.parametrize("bad", ["split", "exact_recompute", "entry_states", "lower_bound", "dt_bias"])
def test_rejects_unsupported_transforms(bad) -> None:
    inputs, (a_log, dt_bias, lower_bound) = _raw_inputs(True, torch.float32)
    options = {bad: True} if bad in ("split", "exact_recompute") else {}
    if bad == "entry_states":
        options = {"exact_recompute": True, "entry_states": torch.empty(1, device="cuda")}
    bounded_gate = (
        a_log,
        dt_bias[:, :64] if bad == "dt_bias" else dt_bias,
        1.0 if bad == "lower_bound" else lower_bound,
    )
    with pytest.raises(ValueError, match="fused input transforms|lower_bound|dt_bias"):
        kda.kda_forward(
            *inputs,
            cumulative_sequence_offsets(LENGTHS),
            scale=DIM**-0.5,
            intra_chunk_dtypes="bf16",
            bounded_gate=bounded_gate,
            **options,
        )
