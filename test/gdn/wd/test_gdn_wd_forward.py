"""Private forward validation for the warpdrive scalar-GDN kernel."""

from __future__ import annotations

from typing import Literal

import pytest
import torch

pytest.importorskip("cutlass.cute", reason="the warpdrive backend requires CuTeDSL")

from gdn_forward_oracle import check_forward

from attn_gym._backends.arch import cuda_runs_sm100_kernels
from attn_gym.testing import make_gdn_test_inputs
from attn_gym.testing.gdn import GatePattern

pytestmark = pytest.mark.skipif(
    not cuda_runs_sm100_kernels(),
    reason="the warpdrive GDN path requires an SM100-family GPU",
)

StateMode = Literal["none", "initial", "final", "initial_final"]


_FORWARD_CASES = (
    pytest.param(
        (1,),
        torch.float16,
        2,
        "mild",
        "none",
        id="t1-fp16-equal-mild-no-state",
    ),
    pytest.param(
        (63,),
        torch.bfloat16,
        1,
        "near_zero",
        "initial",
        id="t63-bf16-grouped-near-zero-initial",
    ),
    pytest.param(
        (64,),
        torch.bfloat16,
        2,
        "model_softplus",
        "final",
        id="t64-bf16-equal-model-gate-final",
    ),
    pytest.param(
        (65,),
        torch.float16,
        1,
        "isolated_negative_twenty",
        "initial_final",
        id="t65-fp16-grouped-isolated-spike-initial-final",
    ),
    pytest.param(
        (127,),
        torch.bfloat16,
        1,
        "mild",
        "initial_final",
        id="t127-bf16-grouped-mild-initial-final",
    ),
    pytest.param(
        (128,),
        torch.float16,
        2,
        "mild",
        "initial_final",
        id="t128-fp16-equal-mild-initial-final",
    ),
    pytest.param(
        (129,),
        torch.bfloat16,
        1,
        "uniform_negative_twenty",
        "none",
        id="t129-bf16-grouped-uniform-negative-twenty-no-state",
    ),
)


@pytest.mark.parametrize(
    ("lengths", "dtype", "key_heads", "gate_pattern", "state_mode"), _FORWARD_CASES
)
def test_gdn_wd_forward_matches_curated_boundary_matrix(
    lengths: tuple[int, ...],
    dtype: torch.dtype,
    key_heads: int,
    gate_pattern: GatePattern,
    state_mode: StateMode,
) -> None:
    """Check every BT64 boundary with a non-Cartesian dtype, head, gate, and state matrix."""
    inputs = make_gdn_test_inputs(
        lengths,
        key_heads=key_heads,
        value_heads=2,
        gate_pattern=gate_pattern,
        dtype=dtype,
        seed=lengths[0] + key_heads,
    )
    initial_state = inputs[5] if state_mode in ("initial", "initial_final") else None
    output_final_state = state_mode in ("final", "initial_final")
    check_forward(inputs, initial_state, output_final_state)


def test_gdn_wd_packed_second_sequence_uses_its_own_descriptors() -> None:
    """Regression for sequence-relative TMA descriptors after the first packed sequence."""
    inputs = make_gdn_test_inputs(
        (1, 65, 0),
        key_heads=1,
        value_heads=2,
        gate_pattern="mild",
        dtype=torch.bfloat16,
        seed=101,
    )
    state = check_forward(inputs, inputs[5], True, tokens=slice(1, 66), states=slice(1, 2))
    assert state is not None
    torch.testing.assert_close(state[2], inputs[5][2], rtol=0, atol=0)
