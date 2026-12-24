"""Tests for raw-projection paged prefill (``paged_kda_prefill`` and ``paged_gdn_prefill``)."""

from __future__ import annotations

from functools import partial

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from attn_gym._backends.arch import cuda_runs_sm100_kernels
from attn_gym.linear import (
    StateCheckpoints,
    gate_transform,
    l2norm,
    paged_chunk_gdn,
    paged_chunk_kda,
    paged_gdn_prefill,
    paged_kda_prefill,
)
from attn_gym.linear._delta_rule.gate import RawInputs
from attn_gym.linear._delta_rule.validation import warpdrive_installed
from attn_gym.linear.gdn.impl.warpdrive_ops import chunk_gdn_warpdrive_packed_fwd_paged_op
from attn_gym.linear.kda.impl.warpdrive_ops import chunk_warpdrive_packed_fwd_paged_op
from attn_gym.testing import (
    assert_bitwise,
    cumulative_sequence_offsets,
    int32_tensor,
    paged_chunk_reference,
    paged_operations,
    zero_replay_state,
)
from attn_gym.testing.kda import assert_matches_low_precision_reference, assert_relative_rms_within

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
requires_warpdrive = pytest.mark.skipif(
    not (cuda_runs_sm100_kernels() and warpdrive_installed()),
    reason="warpdrive requires an SM100-family GPU with CuTeDSL and TVM-FFI",
)

OPERATORS = {"kda": chunk_warpdrive_packed_fwd_paged_op, "gdn": chunk_gdn_warpdrive_packed_fwd_paged_op}
HEADS, KEY_HEADS = 4, {"kda": 4, "gdn": 2}
# Null routes 0 and -1, fresh slots 2 and 1, an empty and a one-token sequence.
LENGTHS = (17, 0, 64, 33, 100, 1, 330)
ROUTES = (3, 2, 0, 5, -1, 1, 6)
RESUMED = (True, False, True, True, True, False, True)
TOKENS = sum(LENGTHS)
BF16, FP16 = torch.bfloat16, torch.float16


def _raw_layer(family: str, dtype: torch.dtype = BF16, dim: int = 128) -> tuple[tuple[torch.Tensor, ...], RawInputs]:
    """Raw operands laid out as a serving layer holds them: Q, K and V are columns of one projection and
    the per-head scalars narrow columns of another, whose rows start on any element."""
    generator = torch.Generator("cuda").manual_seed(0)

    def randn(*shape):
        return torch.randn(shape, device="cuda", generator=generator)

    key_heads = KEY_HEADS[family]
    q, k, v = randn(1, TOKENS, 2 * key_heads + HEADS, dim).to(dtype).split([key_heads, key_heads, HEADS], dim=2)
    # The inverse norms of neighboring rows run from 3e-3 to their limit, 1000.
    magnitudes = torch.tensor([1.0, 30.0, 0.0, 1e-2, 1.0, 1e-4, 1.0], device="cuda", dtype=dtype)
    for x, period in ((q, 5), (k, 7)):
        x *= magnitudes[torch.arange(TOKENS, device="cuda") % period][:, None, None]
    gate, beta = randn(1, TOKENS, 2 * HEADS + 1).to(dtype)[..., 1:].chunk(2, dim=-1)
    if family == "kda":
        gate = randn(1, TOKENS, HEADS, dim).to(dtype)
    A_log = torch.tensor([-4.0, -0.5, 0.5, 2.0], device="cuda")
    return (q, k, v, gate, beta), RawInputs(A_log, randn(*gate.shape[2:]) - 2, -5.0 if family == "kda" else None)


def _pool(dim: int = 128) -> torch.Tensor:
    generator = torch.Generator("cuda").manual_seed(1)
    return 0.1 * torch.randn(8, HEADS, dim, dim, device="cuda", generator=generator)


def _call_prefill(family: str, inputs, raw_inputs, pool, **kwargs) -> torch.Tensor:
    """Call ``paged_kda_prefill`` or ``paged_gdn_prefill``; slot 7 checkpoints token 128 of the last sequence."""
    A_log, dt_bias, lower_bound = raw_inputs
    kwargs = {"kernel_options": {"backend": "warpdrive"}, **kwargs}
    if family == "kda":
        kwargs.setdefault("lower_bound", lower_bound)
        fn = paged_kda_prefill
    else:
        fn = paged_gdn_prefill
    return fn(
        *inputs,
        A_log,
        dt_bias,
        pool,
        int32_tensor(ROUTES),
        cu_seqlens=cumulative_sequence_offsets(LENGTHS),
        has_initial_state=torch.tensor(RESUMED, device="cuda"),
        state_checkpoints=StateCheckpoints(pool, int32_tensor([0] * 6 + [128]), int32_tensor([0] * 6 + [7])),
        **kwargs,
    )


def _call_prepared(family: str, inputs, raw_inputs, pool, *, kind: str | None = None, **kwargs) -> torch.Tensor:
    q, k, v, gate, beta = inputs
    A_log, dt_bias, lower_bound = raw_inputs
    kind = kind or ("bounded" if family == "kda" else "softplus")
    gate = gate_transform(gate, A_log, dt_bias, kind=kind, lower_bound=lower_bound if kind == "bounded" else None)
    kwargs = {"kernel_options": {"backend": "warpdrive"}, **kwargs}
    fn = paged_chunk_kda if family == "kda" else paged_chunk_gdn
    return fn(
        l2norm(q),
        l2norm(k),
        v,
        gate,
        beta.float().sigmoid(),
        pool,
        int32_tensor(ROUTES),
        cu_seqlens=cumulative_sequence_offsets(LENGTHS),
        has_initial_state=torch.tensor(RESUMED, device="cuda"),
        state_checkpoints=StateCheckpoints(pool, int32_tensor([0] * 6 + [128]), int32_tensor([0] * 6 + [7])),
        **kwargs,
    )


def _force_plan(monkeypatch, family: str, plan: str) -> None:
    from attn_gym.linear._delta_rule.warpdrive.drivers import gdn, kda
    from attn_gym.linear._delta_rule.warpdrive.drivers.plan import PieceTable

    plans = {"uncut": (None, 1), "split": (None, 2), "shared-prep": (None, 2), "chain": (PieceTable(21), 1)}
    driver = kda if family == "kda" else gdn
    forced = driver.ForwardPlan(*plans[plan], 2)  # two SMs: every CTA runs several work items
    monkeypatch.setattr(driver.ForwardPlan, "build", lambda *_, **__: forced)
    monkeypatch.setattr(kda, "PREP_TILE_FRACTION", 100.0 if plan == "shared-prep" else 0.0)


def _forbid_copies(monkeypatch) -> None:
    monkeypatch.setattr(torch.Tensor, "clone", lambda *_, **__: pytest.fail("copied a raw operand"))


# Each plan runs another kernel: the two prefills, the shared prep and the piece summary.
@requires_warpdrive
@pytest.mark.parametrize(("plan", "dtype"), [("split", BF16), ("shared-prep", FP16), ("chain", FP16)], ids=str)
@torch.no_grad()
def test_kda_prefill_equals_separately_prepared_inputs(monkeypatch, plan, dtype) -> None:
    _force_plan(monkeypatch, "kda", plan)
    inputs, raw_inputs = _raw_layer("kda", dtype)
    pools = _pool(), _pool()
    expected = _call_prepared("kda", inputs, raw_inputs, pools[0])
    _forbid_copies(monkeypatch)
    actual = _call_prefill("kda", inputs, raw_inputs, pools[1])
    assert_bitwise((actual, pools[1]), (expected, pools[0]), "output and pool")


# The two prefills, the chunk-factor pass and the piece summary, with keys as wide as values and wider.
@requires_warpdrive
@pytest.mark.parametrize(("plan", "dim"), [("uncut", 64), ("split", 128), ("chain", 128)])
@torch.no_grad()
def test_gdn_prefill_matches_reference_on_prepared_inputs(monkeypatch, plan, dim) -> None:
    """GDN never rounds normalized Q and K, so its bits differ from the separate BF16 call's."""
    inputs, raw_inputs = _raw_layer("gdn", dim=dim)
    q, k, v, gate, beta = (x.float() for x in inputs)
    gate = gate_transform(gate, *raw_inputs[:2], kind="softplus", impl="reference")
    prepared = (l2norm(q), l2norm(k), v, gate, beta.sigmoid())
    pool = _pool(dim)
    pool[7] = pool[6]
    states = pool.clone()
    prefix = slice(TOKENS - LENGTHS[-1], TOKENS - LENGTHS[-1] + 128)
    expected, _ = paged_chunk_reference(
        partial(paged_operations("gdn")[1], impl="reference"),
        tuple(torch.cat((x, x[:, prefix]), dim=1) for x in prepared),
        cumulative_sequence_offsets((*LENGTHS, 128)),
        states,
        int32_tensor((*ROUTES, 7)),
        torch.tensor((*RESUMED, True), device="cuda"),
        {},
    )
    _force_plan(monkeypatch, "gdn", plan)
    _forbid_copies(monkeypatch)
    output = _call_prefill("gdn", inputs, raw_inputs, pool)
    for name, actual, want in (("output", output, expected[:, :TOKENS]), ("pool", pool, states)):
        assert_matches_low_precision_reference(actual, want, want, name)
        assert_relative_rms_within(actual, want, name, max_eps=0.7)


@pytest.mark.parametrize(
    ("family", "mode"),
    [
        ("kda", "fused"),
        pytest.param("kda", "softplus", marks=requires_warpdrive),
        pytest.param("kda", "replay", marks=requires_warpdrive),
        pytest.param("kda", "fp32_gate", marks=requires_warpdrive),
        ("gdn", "fused"),
        pytest.param("gdn", "fp16", marks=requires_warpdrive),
        pytest.param("gdn", "replay", marks=requires_warpdrive),
    ],
)
@torch.no_grad()
def test_prefill_fallback_matches_prepared_inputs(family: str, mode: str) -> None:
    """Non-warpdrive backends, softplus KDA, FP16 GDN, replay_state, and mixed dtypes fall back cleanly."""
    dtype = FP16 if mode == "fp16" else BF16
    inputs, raw_inputs = _raw_layer(family, dtype)
    if mode == "fp32_gate":
        inputs = (*inputs[:3], inputs[3].float(), inputs[4].float())
    pools = _pool(), _pool()
    if mode == "replay":
        cu = cumulative_sequence_offsets(LENGTHS)
        routes = int32_tensor(ROUTES)
        resumed = torch.tensor(RESUMED, device="cuda")
        replay_exp = zero_replay_state(family, len(pools[0]), HEADS, key_heads=KEY_HEADS[family])
        replay_act = zero_replay_state(family, len(pools[1]), HEADS, key_heads=KEY_HEADS[family])
        q, k, v, gate, beta = inputs
        A_log, dt_bias, lower_bound = raw_inputs
        kind = "bounded" if family == "kda" else "softplus"
        gate_prep = gate_transform(gate, A_log, dt_bias, kind=kind, lower_bound=lower_bound)
        chunk_fn = paged_chunk_kda if family == "kda" else paged_chunk_gdn
        prefill_fn = paged_kda_prefill if family == "kda" else paged_gdn_prefill
        extra = {"lower_bound": lower_bound} if family == "kda" else {}
        expected = chunk_fn(
            l2norm(q),
            l2norm(k),
            v,
            gate_prep,
            beta.float().sigmoid(),
            pools[0],
            routes,
            cu_seqlens=cu,
            has_initial_state=resumed,
            replay_state=replay_exp,
            kernel_options={"backend": "warpdrive"},
        )
        actual = prefill_fn(
            *inputs,
            A_log,
            dt_bias,
            pools[1],
            routes,
            cu_seqlens=cu,
            has_initial_state=resumed,
            replay_state=replay_act,
            kernel_options={"backend": "warpdrive"},
            **extra,
        )
        assert_bitwise(
            (actual, pools[1], *replay_act),
            (expected, pools[0], *replay_exp),
            f"{family} replay output, pool and state",
        )
        return

    extra = {"kernel_options": {"backend": "fused"}} if mode == "fused" else {}
    kind = "softplus" if mode == "softplus" or family == "gdn" else "bounded"
    if mode == "softplus":
        extra["gate_transform"] = "softplus"
    expected = _call_prepared(
        family, inputs, raw_inputs, pools[0], kind=kind, **{k: v for k, v in extra.items() if k != "gate_transform"}
    )
    actual = _call_prefill(family, inputs, raw_inputs, pools[1], **extra)
    assert_bitwise((actual, pools[1]), (expected, pools[0]), f"{family} {mode} output and pool")


@requires_warpdrive
@pytest.mark.parametrize("family", OPERATORS)
@torch.no_grad()
def test_compiled_call_with_strided_gate_parameters_matches_eager(family) -> None:
    inputs, raw_inputs = _raw_layer(family)
    A_log, dt_bias = (torch.stack((x, x), dim=-1)[..., 0] for x in raw_inputs[:2])
    strided = raw_inputs._replace(A_log=A_log, dt_bias=dt_bias)
    pools = _pool(), _pool()
    expected = _call_prefill(family, inputs, raw_inputs, pools[0])
    actual = torch.compile(_call_prefill, fullgraph=True)(family, inputs, strided, pools[1])
    assert_bitwise((actual, pools[1]), (expected, pools[0]), "output and pool")


def _operator_args(inputs, pool) -> tuple:
    resumed, cu = torch.tensor(RESUMED, device="cuda"), cumulative_sequence_offsets(LENGTHS)
    out = torch.empty_like(inputs[2], memory_format=torch.contiguous_format)
    return (*inputs, pool, int32_tensor(ROUTES), resumed, cu, 128**-0.5, out)


@requires_warpdrive
@pytest.mark.parametrize("family", OPERATORS)
def test_operator_registration(family) -> None:
    inputs, raw_inputs = _raw_layer(family)
    args = _operator_args(inputs, _pool())
    torch.library.opcheck(OPERATORS[family], args, raw_inputs._asdict())
    with pytest.raises(ValueError, match="both A_log and dt_bias"):
        OPERATORS[family](*args, lower_bound=-4.0)


# Requirements the operator owns: the raw operator and its fake share one check.
MALFORMED_OP = [
    ("kda", "have q's dtype", lambda x, raw: ((*x[:3], x[3].float(), x[4]), raw)),
    ("gdn", "have q's dtype", lambda x, raw: ((*x[:4], x[4].float()), raw)),
    ("gdn", "must be bfloat16", lambda x, raw: (tuple(t.half() for t in x), raw)),
    ("kda", "dt_bias must be", lambda x, raw: (x, raw._replace(dt_bias=raw.dt_bias[:, 0]))),
    ("gdn", "dt_bias must be", lambda x, raw: (x, raw._replace(dt_bias=raw.dt_bias[:, None]))),
    ("kda", "requires a real lower_bound", lambda x, raw: (x, raw._replace(lower_bound=None))),
    ("gdn", "only to kind='bounded'", lambda x, raw: (x, raw._replace(lower_bound=-5.0))),
]


@requires_warpdrive
@pytest.mark.parametrize(("family", "message", "change"), MALFORMED_OP)
def test_operator_rejects_malformed_raw_inputs(family, message, change) -> None:
    inputs, raw_inputs = change(*_raw_layer(family))
    args = _operator_args(inputs, _pool())
    with pytest.raises((TypeError, ValueError), match=message):
        OPERATORS[family](*args, **raw_inputs._asdict())
    with FakeTensorMode(allow_non_fake_inputs=True), pytest.raises((TypeError, ValueError), match=message):
        OPERATORS[family](*args, **raw_inputs._asdict())


@requires_warpdrive
@pytest.mark.parametrize("family", OPERATORS)
def test_prefill_rejects_invalid_args_and_aliasing(family) -> None:
    inputs, raw_inputs = _raw_layer(family)
    pool, out = _pool(), torch.empty_like(inputs[2], memory_format=torch.contiguous_format)
    in_pool = pool.view(-1)[: raw_inputs.dt_bias.numel()].view_as(raw_inputs.dt_bias)
    in_out = out.view(-1).view(torch.float32)[:HEADS]
    bad_bias = raw_inputs.dt_bias[:, 0] if family == "kda" else raw_inputs.dt_bias[:, None]
    cases = [
        ("dt_bias must be", raw_inputs._replace(dt_bias=bad_bias), {}),
        ("A_log and dt_bias must be tensors", raw_inputs._replace(A_log=None), {}),
        ("alias", raw_inputs._replace(dt_bias=in_pool), {}),
        ("alias", raw_inputs._replace(A_log=in_out), {"out": out}),
        ("alias", raw_inputs._replace(dt_bias=in_pool), {"kernel_options": {"backend": "fused"}}),
        ("alias", raw_inputs._replace(A_log=in_out), {"out": out, "kernel_options": {"backend": "fused"}}),
        ("inference-only", raw_inputs._replace(A_log=torch.nn.Parameter(raw_inputs.A_log)), {}),
        (
            "inference-only",
            raw_inputs._replace(A_log=torch.nn.Parameter(raw_inputs.A_log)),
            {"kernel_options": {"backend": "fused"}},
        ),
    ]
    if family == "kda":
        cases.extend(
            [
                ("lower_bound must be a real scalar", raw_inputs._replace(lower_bound=False), {}),
                ("lower_bound must be a real scalar", raw_inputs._replace(lower_bound=raw_inputs.A_log[0]), {}),
            ]
        )
    for message, bad, kwargs in cases:
        with pytest.raises((TypeError, ValueError, RuntimeError), match=message):
            _call_prefill(family, inputs, bad, pool, **kwargs)
    with pytest.raises(TypeError, match="raw_beta"):
        _call_prefill(
            family, (*inputs[:4], inputs[4].to(torch.int64)), raw_inputs, pool, kernel_options={"backend": "fused"}
        )
    for backend in ("warpdrive", "fused"):
        compiled = torch.compile(_call_prefill, fullgraph=True)
        warm_pool = _pool()
        compiled(family, inputs, raw_inputs, warm_pool, kernel_options={"backend": backend})
        aliased = torch.from_dlpack(pool).view(-1)[: raw_inputs.dt_bias.numel()].view_as(raw_inputs.dt_bias)
        with pytest.raises(ValueError, match="alias"):
            compiled(family, inputs, raw_inputs._replace(dt_bias=aliased), pool, kernel_options={"backend": backend})
    assert_bitwise(pool, _pool(), "pool")
