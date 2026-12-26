"""Fixtures of the GDN tests."""

import functools

import pytest


@pytest.fixture(autouse=True)
def _checked_backward_launches(monkeypatch: pytest.MonkeyPatch) -> None:
    """Check the driver's buffers on every warpdrive GDN backward these tests launch."""
    pytest.importorskip("cutlass.cute", reason="the warpdrive backend requires CuTeDSL")
    from wd_launch_checks import RUN, check_backward_launch, launch_arguments

    from attn_gym.linear._delta_rule.warpdrive.drivers import gdn

    def checked(kind):
        @functools.wraps(RUN[kind])
        def run(*args, **kwargs):
            check_backward_launch(kind, launch_arguments(kind, *args, **kwargs))
            return RUN[kind](*args, **kwargs)

        return run

    for kind in RUN:
        monkeypatch.setattr(gdn, f"run_{kind}_backward", checked(kind))
