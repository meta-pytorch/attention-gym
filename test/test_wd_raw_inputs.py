"""Tests for raw-projection paged prefill (``paged_kda_prefill``, NOTE [Raw inputs] in ``kda_common``)."""

from __future__ import annotations

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from attn_gym._backends.arch import cuda_runs_sm100_kernels
from attn_gym.linear import StateCheckpoints, gate_transform, l2norm, paged_chunk_kda, paged_kda_prefill
from attn_gym.linear._delta_rule.gate import RawInputs
from attn_gym.linear._delta_rule.validation import warpdrive_installed
from attn_gym.linear.kda.impl.warpdrive_ops import chunk_warpdrive_packed_fwd_paged_op
from attn_gym.testing import (
    assert_bitwise,
    cumulative_sequence_offsets,
    int32_tensor,
    zero_replay_state,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
requires_warpdrive = pytest.mark.skipif(
    not (cuda_runs_sm100_kernels() and warpdrive_installed()),
    reason="warpdrive requires an SM100-family GPU with CuTeDSL and TVM-FFI",
)

HEADS = 4
# Null routes 0 and -1, fresh slots 2 and 1, an empty and a one-token sequence.
LENGTHS = (17, 0, 64, 33, 100, 1, 330)
ROUTES = (3, 2, 0, 5, -1, 1, 6)
RESUMED = (True, False, True, True, True, False, True)
TOKENS = sum(LENGTHS)
BF16, FP16 = torch.bfloat16, torch.float16


def _raw_kda_layer(dtype: torch.dtype = BF16, dim: int = 128) -> tuple[tuple[torch.Tensor, ...], RawInputs]:
    """Raw operands laid out as a serving layer holds them: Q, K and V are columns of one projection and
    beta is a narrow column of another, whose rows start on any element."""
    generator = torch.Generator("cuda").manual_seed(0)

    def randn(*shape):
        return torch.randn(shape, device="cuda", generator=generator)

    q, k, v = randn(1, TOKENS, 3 * HEADS, dim).to(dtype).split([HEADS, HEADS, HEADS], dim=2)
    magnitudes = torch.tensor([1.0, 30.0, 0.0, 1e-2, 1.0, 1e-4, 1.0], device="cuda", dtype=dtype)
    for x, period in ((q, 5), (k, 7)):
        x *= magnitudes[torch.arange(TOKENS, device="cuda") % period][:, None, None]
    _, beta = randn(1, TOKENS, 2 * HEADS + 1).to(dtype)[..., 1:].chunk(2, dim=-1)
    gate = randn(1, TOKENS, HEADS, dim).to(dtype)
    A_log = torch.tensor([-4.0, -0.5, 0.5, 2.0], device="cuda")
    return (q, k, v, gate, beta), RawInputs(A_log, randn(*gate.shape[2:]) - 2, -5.0)


def _pool(dim: int = 128) -> torch.Tensor:
    generator = torch.Generator("cuda").manual_seed(1)
    return 0.1 * torch.randn(8, HEADS, dim, dim, device="cuda", generator=generator)


def _call_prefill(inputs, raw_inputs, pool, **kwargs) -> torch.Tensor:
    """Call ``paged_kda_prefill``; slot 7 receives the last sequence's state after 128 tokens."""
    A_log, dt_bias, lower_bound = raw_inputs
    kwargs = {"kernel_options": {"backend": "warpdrive"}, "lower_bound": lower_bound, **kwargs}
    return paged_kda_prefill(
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


def _call_prepared(inputs, raw_inputs, pool, *, kind: str = "bounded", **kwargs) -> torch.Tensor:
    q, k, v, gate, beta = inputs
    A_log, dt_bias, lower_bound = raw_inputs
    gate = gate_transform(gate, A_log, dt_bias, kind=kind, lower_bound=lower_bound if kind == "bounded" else None)
    kwargs = {"kernel_options": {"backend": "warpdrive"}, **kwargs}
    return paged_chunk_kda(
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


def _force_plan(monkeypatch, plan: str) -> None:
    from attn_gym.linear._delta_rule.warpdrive.drivers import kda
    from attn_gym.linear._delta_rule.warpdrive.drivers.plan import PieceTable

    plans = {"uncut": (None, 1), "split": (None, 2), "shared-prep": (None, 2), "chain": (PieceTable(21), 1)}
    forced = kda.ForwardPlan(*plans[plan], 2)  # two SMs: every CTA runs several work items
    monkeypatch.setattr(kda.ForwardPlan, "build", lambda *_, **__: forced)
    monkeypatch.setattr(kda, "PREP_TILE_FRACTION", 100.0 if plan == "shared-prep" else 0.0)


def _forbid_copies(monkeypatch) -> None:
    monkeypatch.setattr(torch.Tensor, "clone", lambda *_, **__: pytest.fail("copied a raw operand"))


# Each plan runs another kernel: the two prefills, the shared prep and the piece summary.
@requires_warpdrive
@pytest.mark.parametrize(("plan", "dtype"), [("split", BF16), ("shared-prep", FP16), ("chain", FP16)], ids=str)
@torch.no_grad()
def test_kda_prefill_equals_separately_prepared_inputs(monkeypatch, plan, dtype) -> None:
    _force_plan(monkeypatch, plan)
    inputs, raw_inputs = _raw_kda_layer(dtype)
    pools = _pool(), _pool()
    expected = _call_prepared(inputs, raw_inputs, pools[0])
    _forbid_copies(monkeypatch)
    actual = _call_prefill(inputs, raw_inputs, pools[1])
    assert_bitwise((actual, pools[1]), (expected, pools[0]), "output and pool")


@pytest.mark.parametrize(
    "mode",
    [
        "fused",
        pytest.param("softplus", marks=requires_warpdrive),
        pytest.param("replay", marks=requires_warpdrive),
        pytest.param("fp32_gate", marks=requires_warpdrive),
    ],
)
@torch.no_grad()
def test_kda_prefill_fallback_matches_prepared_inputs(mode: str) -> None:
    """Non-warpdrive backends, softplus, replay_state, and mixed dtypes prepare inputs and match ``paged_chunk_kda``."""
    inputs, raw_inputs = _raw_kda_layer(BF16)
    if mode == "fp32_gate":
        inputs = (*inputs[:3], inputs[3].float(), inputs[4].float())
    pools = _pool(), _pool()
    if mode == "replay":
        cu = cumulative_sequence_offsets(LENGTHS)
        routes = int32_tensor(ROUTES)
        resumed = torch.tensor(RESUMED, device="cuda")
        replay_exp = zero_replay_state("kda", len(pools[0]), HEADS, key_heads=HEADS)
        replay_act = zero_replay_state("kda", len(pools[1]), HEADS, key_heads=HEADS)
        q, k, v, gate, beta = inputs
        A_log, dt_bias, lower_bound = raw_inputs
        gate_prep = gate_transform(gate, A_log, dt_bias, kind="bounded", lower_bound=lower_bound)
        expected = paged_chunk_kda(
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
        actual = paged_kda_prefill(
            *inputs,
            A_log,
            dt_bias,
            pools[1],
            routes,
            cu_seqlens=cu,
            has_initial_state=resumed,
            lower_bound=lower_bound,
            replay_state=replay_act,
            kernel_options={"backend": "warpdrive"},
        )
        assert_bitwise(
            (actual, pools[1], *replay_act), (expected, pools[0], *replay_exp), "replay output, pool and state"
        )
        return

    extra = {"kernel_options": {"backend": "fused"}} if mode == "fused" else {}
    kind = "softplus" if mode == "softplus" else "bounded"
    if mode == "softplus":
        extra["gate_transform"] = "softplus"
    expected = _call_prepared(
        inputs, raw_inputs, pools[0], kind=kind, **{k: v for k, v in extra.items() if k != "gate_transform"}
    )
    actual = _call_prefill(inputs, raw_inputs, pools[1], **extra)
    assert_bitwise((actual, pools[1]), (expected, pools[0]), f"{mode} output and pool")


@requires_warpdrive
@torch.no_grad()
def test_compiled_call_with_strided_gate_parameters_matches_eager() -> None:
    inputs, raw_inputs = _raw_kda_layer()
    A_log, dt_bias = (torch.stack((x, x), dim=-1)[..., 0] for x in raw_inputs[:2])
    strided = raw_inputs._replace(A_log=A_log, dt_bias=dt_bias)
    pools = _pool(), _pool()
    expected = _call_prefill(inputs, raw_inputs, pools[0])
    actual = torch.compile(_call_prefill, fullgraph=True)(inputs, strided, pools[1])
    assert_bitwise((actual, pools[1]), (expected, pools[0]), "output and pool")


def _operator_args(inputs, pool) -> tuple:
    resumed, cu = torch.tensor(RESUMED, device="cuda"), cumulative_sequence_offsets(LENGTHS)
    out = torch.empty_like(inputs[2], memory_format=torch.contiguous_format)
    return (*inputs, pool, int32_tensor(ROUTES), resumed, cu, 128**-0.5, out)


@requires_warpdrive
def test_operator_registration() -> None:
    inputs, raw_inputs = _raw_kda_layer()
    args = _operator_args(inputs, _pool())
    torch.library.opcheck(chunk_warpdrive_packed_fwd_paged_op, args, raw_inputs._asdict())
    with pytest.raises(ValueError, match="both A_log and dt_bias"):
        chunk_warpdrive_packed_fwd_paged_op(*args, lower_bound=-4.0)


# Requirements the operator owns: the raw operator and its fake share one check.
MALFORMED_OP = [
    ("have q's dtype", lambda x, raw: ((*x[:3], x[3].float(), x[4]), raw)),
    ("dt_bias must be", lambda x, raw: (x, raw._replace(dt_bias=raw.dt_bias[:, 0]))),
    ("requires a real lower_bound", lambda x, raw: (x, raw._replace(lower_bound=None))),
]


@requires_warpdrive
@pytest.mark.parametrize(("message", "change"), MALFORMED_OP)
def test_operator_rejects_malformed_raw_inputs(message, change) -> None:
    inputs, raw_inputs = change(*_raw_kda_layer())
    args = _operator_args(inputs, _pool())
    with pytest.raises((TypeError, ValueError), match=message):
        chunk_warpdrive_packed_fwd_paged_op(*args, **raw_inputs._asdict())
    with FakeTensorMode(allow_non_fake_inputs=True), pytest.raises((TypeError, ValueError), match=message):
        chunk_warpdrive_packed_fwd_paged_op(*args, **raw_inputs._asdict())


@requires_warpdrive
def test_kda_prefill_rejects_invalid_args_and_aliasing() -> None:
    inputs, raw_inputs = _raw_kda_layer()
    pool, out = _pool(), torch.empty_like(inputs[2], memory_format=torch.contiguous_format)
    in_pool = pool.view(-1)[: raw_inputs.dt_bias.numel()].view_as(raw_inputs.dt_bias)
    in_out = out.view(-1).view(torch.float32)[:HEADS]
    for message, bad, kwargs in (
        ("dt_bias must be", raw_inputs._replace(dt_bias=raw_inputs.dt_bias[:, 0]), {}),
        ("A_log and dt_bias must be tensors", raw_inputs._replace(A_log=None), {}),
        ("lower_bound must be a real scalar", raw_inputs._replace(lower_bound=False), {}),
        ("lower_bound must be a real scalar", raw_inputs._replace(lower_bound=raw_inputs.A_log[0]), {}),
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
    ):
        with pytest.raises((TypeError, ValueError, RuntimeError), match=message):
            _call_prefill(inputs, bad, pool, **kwargs)
    with pytest.raises(TypeError, match="raw_beta"):
        _call_prefill((*inputs[:4], inputs[4].to(torch.int64)), raw_inputs, pool, kernel_options={"backend": "fused"})
    for backend in ("warpdrive", "fused"):
        compiled = torch.compile(_call_prefill, fullgraph=True)
        warm_pool = _pool()
        compiled(inputs, raw_inputs, warm_pool, kernel_options={"backend": backend})
        aliased = torch.from_dlpack(pool).view(-1)[: raw_inputs.dt_bias.numel()].view_as(raw_inputs.dt_bias)
        with pytest.raises(ValueError, match="alias"):
            compiled(inputs, raw_inputs._replace(dt_bias=aliased), pool, kernel_options={"backend": backend})
    assert_bitwise(pool, _pool(), "pool")
