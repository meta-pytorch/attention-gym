"""Runtime oracles for the second, independently compiled TMA reuse witness."""

import pytest
import torch

pytest.importorskip("cutlass.cute")

from formal.warpdrive.experiments.second import InteriorSample, compile_interior_sample


@pytest.mark.parametrize("wait", ["suspend", "reuse"])
@pytest.mark.parametrize("checked", [False, True], ids=["prod", "checked"])
def test_samples_only_requested_tiles(requires_blackwell, wait, checked):
    # Encoding the location and epoch catches a wrong row, column or stale stage. These
    # integer codes are all exactly representable in bf16 and the result is a widening cast.
    tiles = torch.arange(7 * 64 * 64, device="cuda").reshape(7, 64, 64)
    src = ((tiles % 251) - 125).to(torch.bfloat16)
    op = InteriorSample.get_or_build(wait, checked=checked, alias_check="strict")
    run = compile_interior_sample(op)
    for n in (0, 1, 7):  # includes multiple wraps of both stage and parity
        out = torch.full((8,), float("inf"), device="cuda", dtype=torch.float32)
        run(src.view(-1, 64), out, n)
        assert torch.equal(out[:n], src[:n, 17, 5].float())
        assert torch.isposinf(out[n:]).all()
