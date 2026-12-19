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
