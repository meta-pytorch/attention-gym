# SPDX-License-Identifier: BSD-3-Clause
from dataclasses import FrozenInstanceError

import pytest

pytest.importorskip("cutlass.cute")

from attn_gym.linear._delta_rule.warpdrive.mamba2_chunk128 import Mamba2BwdPrecision


def test_bwd_precision_defaults_to_full_contract():
    precision = Mamba2BwdPrecision()
    assert precision.range_safe is precision.fp32_partials is precision.direct_gate_grad is True
    with pytest.raises(FrozenInstanceError):
        precision.range_safe = False


@pytest.mark.parametrize("field", ["range_safe", "fp32_partials", "direct_gate_grad"])
def test_bwd_precision_rejects_non_bool(field):
    with pytest.raises(TypeError, match=field):
        Mamba2BwdPrecision(**{field: 1})
