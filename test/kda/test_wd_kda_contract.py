"""Op geometry the warpdrive KDA backend rejects before anything compiles. Runs on the ``[linear]`` CuTeDSL
floor."""

from __future__ import annotations

import pytest

pytest.importorskip("cutlass.cute", reason="the warpdrive backend requires CuTeDSL")

from attn_gym.linear._delta_rule.warpdrive import (
    kda_bprop,
    kda_bprop_summary,
    kda_prefill,
    kda_prep,
    kda_prep_prefill,
    kda_recompute,
    kda_summary,
)
from attn_gym.linear._delta_rule.warpdrive.kda_common import OperandDtypes

DIM = 128
PRECISION = {"precision": OperandDtypes("tf32", "tf32")}
OPS = {
    "prefill": lambda io, gate, d: kda_prefill.KdaPrefill(io, gate, d, d, 1, True, True, 0, 148, **PRECISION),
    "prep": lambda io, gate, d: kda_prep.KdaPrep(io, gate, d, 148, **PRECISION),
    "prep_prefill": lambda io, gate, d: kda_prep_prefill.KdaPrepPrefill(io, d, 2, True, True, 0, 1, solve_dtype="tf32"),
    "summary": lambda io, gate, d: kda_summary.KdaSummary(io, gate, d, d, 148, **PRECISION),
    "recompute": lambda io, gate, d: kda_recompute.KdaRecompute(io, gate, d, d, True, 148, **PRECISION),
    "bprop": lambda io, gate, d: kda_bprop.KdaBprop(io, gate, d, d, True, True, True, 148),
}


@pytest.mark.parametrize("op", sorted(OPS))
@pytest.mark.parametrize("invalid", [None, "d_k", "gate"])
def test_kda_ops_reject_unsupported_geometry(op, invalid):
    """The KDA ops serve 64/128 head dims and an fp32 or io-dtype gate."""
    dim = 96 if invalid == "d_k" else DIM
    gate = "fp16" if invalid == "gate" else "fp32"
    if invalid is None:
        OPS[op]("bf16", gate, dim)
        return
    if invalid == "gate" and op == "prep_prefill":
        pytest.skip("the prep prefill reads the prep's decay records, not the gate")
    with pytest.raises(ValueError):
        OPS[op]("bf16", gate, dim)


def test_kda_bprop_summary_rejects_unsupported_geometry():
    import cutlass

    with pytest.raises(ValueError):
        kda_bprop_summary.bundle_hook(cutlass.BFloat16, cutlass.Float32, 96, 96)
