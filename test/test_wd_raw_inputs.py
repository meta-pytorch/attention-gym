"""``raw_inputs`` of the paged chunk calls (NOTE [Raw inputs] in ``kda_common``, NOTE [Raw GDN inputs] in ``gdn_raw``)."""

from __future__ import annotations

from functools import partial

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

pytest.importorskip("cutlass.cute", reason="the warpdrive backend requires CuTeDSL")

from attn_gym._backends.arch import cuda_runs_sm100_kernels
from attn_gym.linear import RawInputs, StateCheckpoints, gate_transform, l2norm
from attn_gym.linear._delta_rule.warpdrive.drivers import gdn, kda
from attn_gym.linear._delta_rule.warpdrive.drivers.plan import PieceTable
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

pytestmark = pytest.mark.skipif(not cuda_runs_sm100_kernels(), reason="warpdrive requires an SM100-family GPU")

OPERATORS = {"kda": chunk_warpdrive_packed_fwd_paged_op, "gdn": chunk_gdn_warpdrive_packed_fwd_paged_op}
HEADS, KEY_HEADS = 4, {"kda": 4, "gdn": 2}
# KDA is always exact and has no such option.
ACCEPT_DIFFERENCE = {"kda": {}, "gdn": {"exact_raw_inputs": False}}
# Null routes 0 and -1, fresh slots 2 and 1, an empty and a one-token sequence.
LENGTHS = (17, 0, 64, 33, 100, 1, 330)
ROUTES = (3, 2, 0, 5, -1, 1, 6)
RESUMED = (True, False, True, True, True, False, True)
TOKENS = sum(LENGTHS)
BF16, FP16 = torch.bfloat16, torch.float16
# (chain, value tiles per head)
PLANS = {"uncut": (None, 1), "split": (None, 2), "shared-prep": (None, 2), "chain": (PieceTable(21), 1)}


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


def _call(family, inputs, raw_inputs, pool, **kwargs) -> torch.Tensor:
    """The paged call; slot 7 receives the last sequence's state after 128 tokens."""
    paged, _ = paged_operations(family)
    kwargs = {"kernel_options": {"backend": "warpdrive"}, **ACCEPT_DIFFERENCE[family], **kwargs}
    return paged(
        *inputs,
        pool,
        int32_tensor(ROUTES),
        cu_seqlens=cumulative_sequence_offsets(LENGTHS),
        has_initial_state=torch.tensor(RESUMED, device="cuda"),
        state_checkpoints=StateCheckpoints(pool, int32_tensor([0] * 6 + [128]), int32_tensor([0] * 6 + [7])),
        raw_inputs=raw_inputs,
        **kwargs,
    )


def _force_plan(monkeypatch, driver, plan: str) -> None:
    forced = driver.ForwardPlan(*PLANS[plan], 2)  # two SMs: every CTA runs several work items
    monkeypatch.setattr(driver.ForwardPlan, "build", lambda *_, **__: forced)
    monkeypatch.setattr(kda, "PREP_TILE_FRACTION", 100.0 if plan == "shared-prep" else 0.0)


def _forbid_copies(monkeypatch) -> None:
    monkeypatch.setattr(torch.Tensor, "clone", lambda *_, **__: pytest.fail("copied a raw operand"))


# Each plan runs another kernel: the two prefills, the shared prep and the piece summary.
@pytest.mark.parametrize(("plan", "dtype"), [("split", BF16), ("shared-prep", FP16), ("chain", FP16)], ids=str)
@torch.no_grad()
def test_kda_equals_separately_prepared_inputs(monkeypatch, plan, dtype) -> None:
    _force_plan(monkeypatch, kda, plan)
    inputs, raw_inputs = _raw_layer("kda", dtype)
    q, k, v, gate, beta = inputs
    A_log, dt_bias, lower_bound = raw_inputs
    gate = gate_transform(gate, A_log, dt_bias, kind="bounded", lower_bound=lower_bound)
    pools = _pool(), _pool()
    expected = _call("kda", (l2norm(q), l2norm(k), v, gate, beta.float().sigmoid()), None, pools[0])
    _forbid_copies(monkeypatch)
    actual = _call("kda", inputs, raw_inputs, pools[1])
    assert_bitwise((actual, pools[1]), (expected, pools[0]), "output and pool")


# The two prefills, the chunk-factor pass and the piece summary, with keys as wide as values and wider.
@pytest.mark.parametrize(("plan", "dim"), [("uncut", 64), ("split", 128), ("chain", 128)])
@torch.no_grad()
def test_gdn_matches_reference_on_prepared_inputs(monkeypatch, plan, dim) -> None:
    """GDN never rounds normalized Q and K, so its bits differ from the separate call's."""
    inputs, raw_inputs = _raw_layer("gdn", dim=dim)
    q, k, v, gate, beta = (x.float() for x in inputs)
    gate = gate_transform(gate, *raw_inputs[:2], kind="softplus", impl="reference")
    prepared = (l2norm(q), l2norm(k), v, gate, beta.sigmoid())
    # The reference runs the checkpointed prefix as one more sequence, from the same seed.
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
    _force_plan(monkeypatch, gdn, plan)
    _forbid_copies(monkeypatch)
    output = _call("gdn", inputs, raw_inputs, pool)
    for name, actual, want in (("output", output, expected[:, :TOKENS]), ("pool", pool, states)):
        assert_matches_low_precision_reference(actual, want, want, name)
        assert_relative_rms_within(actual, want, name, max_eps=0.7)


@pytest.mark.parametrize("option", [{}, {"exact_raw_inputs": True}, {"exact_raw_inputs": None}], ids=str)
def test_gdn_raises_unless_the_difference_is_accepted(option) -> None:
    inputs, raw_inputs = _raw_layer("gdn")
    pool, cu = _pool(), cumulative_sequence_offsets(LENGTHS)
    with pytest.raises(ValueError, match=r"about 0\.5%.*Pass exact_raw_inputs=False"):
        paged_operations("gdn")[0](*inputs, pool, int32_tensor(ROUTES), cu_seqlens=cu, raw_inputs=raw_inputs, **option)
    assert_bitwise(pool, _pool(), "pool")


@pytest.mark.parametrize("family", OPERATORS)
@torch.no_grad()
def test_compiled_call_with_strided_gate_parameters_matches_eager(family) -> None:
    inputs, raw_inputs = _raw_layer(family)
    A_log, dt_bias = (torch.stack((x, x), dim=-1)[..., 0] for x in raw_inputs[:2])
    strided = raw_inputs._replace(A_log=A_log, dt_bias=dt_bias)
    pools = _pool(), _pool()
    expected = _call(family, inputs, raw_inputs, pools[0])
    actual = torch.compile(_call, fullgraph=True)(family, inputs, strided, pools[1])
    assert_bitwise((actual, pools[1]), (expected, pools[0]), "output and pool")


def _operator_args(inputs, pool) -> tuple:
    resumed, cu = torch.tensor(RESUMED, device="cuda"), cumulative_sequence_offsets(LENGTHS)
    out = torch.empty_like(inputs[2], memory_format=torch.contiguous_format)
    return (*inputs, pool, int32_tensor(ROUTES), resumed, cu, 128**-0.5, out)


@pytest.mark.parametrize("family", OPERATORS)
def test_operator_registration(family) -> None:
    inputs, raw_inputs = _raw_layer(family)
    args = _operator_args(inputs, _pool())
    torch.library.opcheck(OPERATORS[family], args, raw_inputs._asdict())
    with pytest.raises(ValueError, match="both A_log and dt_bias"):
        OPERATORS[family](*args, lower_bound=-4.0)


# Requirements the operator owns: the public call, the raw operator and its fake share one check.
MALFORMED = [
    ("kda", "have q's dtype", lambda x, raw: ((*x[:3], x[3].float(), x[4]), raw)),
    ("gdn", "have q's dtype", lambda x, raw: ((*x[:4], x[4].float()), raw)),
    ("gdn", "must be bfloat16", lambda x, raw: (tuple(t.half() for t in x), raw)),
    ("kda", "dt_bias must be", lambda x, raw: (x, raw._replace(dt_bias=raw.dt_bias[:, 0]))),
    ("gdn", "dt_bias must be", lambda x, raw: (x, raw._replace(dt_bias=raw.dt_bias[:, None]))),
    ("kda", "requires a real lower_bound", lambda x, raw: (x, raw._replace(lower_bound=None))),
    ("gdn", "only to kind='bounded'", lambda x, raw: (x, raw._replace(lower_bound=-5.0))),
]


@pytest.mark.parametrize(("family", "message", "change"), MALFORMED)
def test_rejects_malformed_raw_inputs(family, message, change) -> None:
    inputs, raw_inputs = change(*_raw_layer(family))
    args, pool = _operator_args(inputs, _pool()), _pool()
    with pytest.raises((TypeError, ValueError), match=message):
        _call(family, inputs, raw_inputs, pool)
    with pytest.raises((TypeError, ValueError), match=message):
        OPERATORS[family](*args, **raw_inputs._asdict())
    with FakeTensorMode(allow_non_fake_inputs=True), pytest.raises((TypeError, ValueError), match=message):
        OPERATORS[family](*args, **raw_inputs._asdict())


@pytest.mark.parametrize("family", OPERATORS)
def test_rejects_unsupported_raw_calls(family) -> None:
    inputs, raw_inputs = _raw_layer(family)
    pool, out = _pool(), torch.empty_like(inputs[2], memory_format=torch.contiguous_format)
    in_pool = pool.view(-1)[: raw_inputs.dt_bias.numel()].view_as(raw_inputs.dt_bias)
    in_out = out.view(-1).view(torch.float32)[:HEADS]
    replay_state = zero_replay_state(family, len(pool), HEADS, key_heads=KEY_HEADS[family])
    for message, bad, kwargs in (
        ("warpdrive backend", raw_inputs, {"kernel_options": {"backend": "fused"}}),
        ("without replay_state", raw_inputs, {"replay_state": replay_state}),
        ("must be a RawInputs", tuple(raw_inputs), {}),
        ("must be a RawInputs", raw_inputs._replace(A_log=None), {}),
        ("must be a RawInputs", raw_inputs._replace(lower_bound=False), {}),
        ("must be a RawInputs", raw_inputs._replace(lower_bound=raw_inputs.A_log[0]), {}),
        ("alias", raw_inputs._replace(dt_bias=in_pool), {}),
        ("alias", raw_inputs._replace(A_log=in_out), {"out": out}),
        ("inference-only", raw_inputs._replace(A_log=torch.nn.Parameter(raw_inputs.A_log)), {}),
    ):
        with pytest.raises((TypeError, ValueError, RuntimeError), match=message):
            _call(family, inputs, bad, pool, **kwargs)
    assert_bitwise(pool, _pool(), "pool")
