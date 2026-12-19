"""warpdrive paged GDN prefill plans like the unpaged chunk call.

On a shape the chunk planner chains, the paged call runs the same piece chain between a state
gather and scatter (NOTE [Paged piece chain]), so it matches ``chunk_gdn`` bit for bit. Bitwise
cases over mixed routes, checkpoints and graph replay live in ``test_wd_paged_chain.py``.
"""

from __future__ import annotations

import pytest
import torch

pytest.importorskip("cutlass.cute", reason="the warpdrive backend requires CuTeDSL")

from attn_gym._backends.arch import cuda_runs_sm100_kernels
from attn_gym.linear import chunk_gdn, paged_chunk_gdn
from attn_gym.linear._delta_rule.warpdrive.drivers import gdn
from attn_gym.testing import cumulative_sequence_offsets, make_gdn_test_inputs

pytestmark = pytest.mark.skipif(not cuda_runs_sm100_kernels(), reason="warpdrive requires an SM100-family GPU")

WARPDRIVE = {"backend": "warpdrive"}
TOKENS, HEADS = 4096, 2


def test_paged_prefill_runs_the_chain_on_a_chained_shape(monkeypatch) -> None:
    device = torch.device("cuda")
    if not gdn.ForwardPlan.build(TOKENS, 1, HEADS, 128, device).chain:
        pytest.skip("the planner does not chain this shape on this GPU")
    builds = []
    for name in ("build_chain_forward", "build_warmup_forward"):
        build = getattr(gdn, name)
        monkeypatch.setattr(gdn, name, lambda *a, _b=build, _n=name, **kw: builds.append(_n) or _b(*a, **kw))
    q, k, value, gate, beta = make_gdn_test_inputs((TOKENS,), key_heads=1, value_heads=HEADS)[:5]
    offsets = cumulative_sequence_offsets([TOKENS])
    pool = torch.full((2, HEADS, 128, 128), float("nan"), device=device)  # slot 0 is the null route
    with torch.no_grad():
        output = paged_chunk_gdn(
            q,
            k,
            value,
            gate,
            beta,
            pool,
            torch.ones(1, dtype=torch.int32, device=device),
            cu_seqlens=offsets,
            has_initial_state=torch.zeros(1, dtype=torch.bool, device=device),
            kernel_options=WARPDRIVE,
        )
        assert builds == ["build_chain_forward"]
        expected, final = chunk_gdn(
            q,
            k,
            value,
            gate,
            beta,
            cu_seqlens=offsets,
            output_final_state=True,
            kernel_options=WARPDRIVE,
        )
    assert torch.equal(output, expected)
    assert torch.equal(pool[1:], final)


def test_dead_zone_inference_keeps_the_uncut_plan(monkeypatch) -> None:
    """At two SMs per sequence and head only a forward that saves its piece states for a
    backward chains (NOTE [Paired dead-zone chain]); a skewed pack there would chain several
    times faster, a balanced pack of the same shape 1.2x slower. ``paged_chunk_gdn`` and no-grad
    ``chunk_gdn`` keep the uncut d_v split, the plan before the paired chain, bit for bit."""
    device = torch.device("cuda")
    lengths = [12000, 900, 0, 231]
    heads = torch.cuda.get_device_properties(device).multi_processor_count // (2 * len(lengths))
    plan_args = (sum(lengths), len(lengths), heads, 128, device)
    num_sm = torch.cuda.get_device_properties(device).multi_processor_count
    assert gdn.ForwardPlan.build(*plan_args) == gdn.ForwardPlan.uncut(len(lengths), heads, 128, num_sm)
    assert gdn.ForwardPlan.build(*plan_args, True).chain
    builds = []
    for name in ("build_chain_forward", "build_warmup_forward"):
        build = getattr(gdn, name)
        monkeypatch.setattr(gdn, name, lambda *a, _b=build, _n=name, **kw: builds.append(_n) or _b(*a, **kw))
    q, k, value, gate, beta = make_gdn_test_inputs(lengths, key_heads=1, value_heads=heads)[:5]
    offsets = cumulative_sequence_offsets(lengths)
    seed = torch.randn(len(lengths), heads, 128, 128, device=device) * 0.01
    pool = torch.cat([torch.full_like(seed[:1], float("nan")), seed])  # slot 0 is the null route
    routes = torch.arange(1, len(lengths) + 1, dtype=torch.int32, device=device)
    with torch.no_grad():
        output = paged_chunk_gdn(
            q, k, value, gate, beta, pool, routes, cu_seqlens=offsets, kernel_options=WARPDRIVE
        )  # fmt: skip
        expected, final = chunk_gdn(
            q, k, value, gate, beta, seed, cu_seqlens=offsets, output_final_state=True, kernel_options=WARPDRIVE
        )  # fmt: skip
        # The uncut plan forced explicitly, as the planner chose before the paired chain.
        monkeypatch.setattr(gdn.ForwardPlan, "build", lambda *a, **kw: gdn.ForwardPlan.uncut(*a[1:3], 128, num_sm))
        uncut, _ = chunk_gdn(
            q, k, value, gate, beta, seed, cu_seqlens=offsets, output_final_state=True, kernel_options=WARPDRIVE
        )  # fmt: skip
    assert builds == ["build_warmup_forward"] * 3
    assert torch.equal(output, expected) and torch.equal(expected, uncut)
    assert torch.equal(pool[1:], final)
