"""Constructor-call identity in WarpSpecialized.get_or_build, without compiling a kernel."""

from enum import IntEnum

import pytest

cutlass = pytest.importorskip("cutlass")

from attn_gym.warpdrive import kernel


class _Kernel(kernel.WarpSpecialized):
    def __init__(self, a=None, b=None, c=None):
        self.a = a
        self.b = b
        self.c = c


class _Mode(IntEnum):
    ON = 1


class _Config:
    def __cute_runtime_key__(self):
        return 64


@pytest.fixture(autouse=True)
def isolated_builds(monkeypatch):
    monkeypatch.setattr(kernel, "_BUILT", {})


def test_flat_calls_skip_recursive_keys_and_ignore_keyword_order(monkeypatch):
    def unexpected_key(value):
        pytest.fail(f"recursive lookup for flat constructor call: {value!r}")

    monkeypatch.setattr(kernel, "fast_key", unexpected_key)
    op = _Kernel.get_or_build(64, b=True, c=cutlass.BFloat16)
    assert _Kernel.get_or_build(64, c=cutlass.BFloat16, b=True) is op
    assert _Kernel.get_or_build("x", b"x", None) is _Kernel.get_or_build("x", b"x", None)
    assert _Kernel.get_or_build(int) is not _Kernel.get_or_build(bool)


def test_call_spelling_and_nested_positional_arguments_stay_distinct():
    positional = _Kernel.get_or_build(1, 2)
    mixed = _Kernel.get_or_build(1, b=2)
    keywords = _Kernel.get_or_build(a=1, b=2)
    assert len({positional, mixed, keywords, _Kernel.get_or_build(1, c=2)}) == 4
    # The nested arguments spell out the recursive representation of the mixed call.
    assert _Kernel.get_or_build((1,), (("b", 2),)) is not mixed
    mixed_float = _Kernel.get_or_build(1.5, b=2)
    assert _Kernel.get_or_build((1.5,), (("b", 2),)) is not mixed_float


@pytest.mark.parametrize(("left", "right"), [(1, True), (0, False), (1, _Mode.ON), (0.0, -0.0), ((1,), (True,))])
def test_equal_values_with_distinct_static_keys(left, right):
    assert _Kernel.get_or_build(left) is not _Kernel.get_or_build(right)
    assert _Kernel.get_or_build(64, b=left) is not _Kernel.get_or_build(64, b=right)


def test_nan_keeps_canonical_identity():
    nan = float("nan")
    op = _Kernel.get_or_build(nan)
    assert _Kernel.get_or_build(nan) is op
    assert _Kernel.get_or_build(float("nan")) is not op


def test_nested_containers_use_canonical_keys():
    config = {"tile": [(64, 32)], "stages": 2}
    op = _Kernel.get_or_build(64, b=config, c=True)
    assert _Kernel.get_or_build(64, c=True, b={"stages": 2, "tile": [(64, 32)]}) is op
    config["tile"].append((32, 16))
    assert _Kernel.get_or_build(64, b=config, c=True) is not op


def test_custom_runtime_keys_still_share_instances():
    op = _Kernel.get_or_build(_Config())
    assert _Kernel.get_or_build(_Config()) is op
    assert _Kernel.get_or_build(64) is not op


def test_clear_drops_flat_and_fallback_builds():
    flat = _Kernel.get_or_build(64, b=True)
    nested = _Kernel.get_or_build(64, b=[True])
    kernel._BUILT.clear()
    assert _Kernel.get_or_build(64, b=True) is not flat
    assert _Kernel.get_or_build(64, b=[True]) is not nested
