"""Hardware-independent launch policy tests for shared GDN and KDA decode."""

import pytest
import torch

pytest.importorskip("triton")

from attn_gym.linear._delta_rule.decode import DecodeLaunch, _decode_launch_config, _spec_decode_launch_config
from attn_gym.linear._delta_rule.recurrent import GateKind


@pytest.mark.parametrize("capability", [(10, 0), (10, 3), (10, 7)])
@pytest.mark.parametrize("num_sms", [132, 148, 152, 160, 212])
def test_pipelined_verify_grid_fill(capability, num_sms, monkeypatch):
    monkeypatch.setattr(torch.version, "hip", None)
    # A BV8 program covers eight of the 128 rows. Switch once it supplies six warps per SM.
    threshold = (6 * num_sms + 15) // 16
    for work, rows in ((threshold - 1, 4), (threshold, 8)):
        assert _spec_decode_launch_config(work, 1, 128, 128, torch.bfloat16, capability, num_sms) == (rows, 1, 3)


def test_pipelined_verify_skips_rocm(monkeypatch):
    monkeypatch.setattr(torch.version, "hip", "6.3")
    assert _spec_decode_launch_config(64, 1, 128, 128, torch.bfloat16, (10, 3), 152) == (16, 1, 1)


@pytest.mark.parametrize(
    ("key_dim", "value_dim", "sequence_heads", "dtype", "capability", "expected"),
    [
        (128, 128, 8, torch.bfloat16, (9, 0), (16, 2, 1)),
        (128, 128, 1024, torch.bfloat16, (12, 0), (16, 1, 1)),
        (128, 128, 1024, torch.bfloat16, (10, 1), (16, 1, 1)),
        (128, 128, 16, torch.float16, (10, 0), (16, 1, 1)),
        (96, 192, 16, torch.bfloat16, (10, 3), (16, 1, 1)),
        (24, 24, 8, torch.bfloat16, (10, 7), (8, 4, 1)),
    ],
)
def test_generic_verify_launch(key_dim, value_dim, sequence_heads, dtype, capability, expected):
    assert _spec_decode_launch_config(sequence_heads, 1, key_dim, value_dim, dtype, capability, 152) == expected


@pytest.mark.parametrize(
    ("value_dim", "sequence_heads", "major", "gate_kind", "expected"),
    [
        (32, 128, 8, GateKind.SCALAR, (8, 4)),
        (128, 8, 9, GateKind.SCALAR, (8, 2)),
        (128, 96, 9, GateKind.SCALAR, (8, 1)),
        (128, 104, 9, GateKind.SCALAR, (16, 1)),
        (128, 224, 9, GateKind.VECTOR, (8, 1)),
        (128, 232, 9, GateKind.VECTOR, (16, 1)),
        (128, 32, 10, GateKind.SCALAR, (8, 4)),
        (128, 34, 10, GateKind.SCALAR, (8, 2)),
        (128, 128, 10, GateKind.SCALAR, (8, 2)),
        (128, 130, 10, GateKind.SCALAR, (8, 1)),
        (128, 96, 8, GateKind.SCALAR, (16, 1)),
    ],
)
def test_decode_launch_config(
    value_dim: int,
    sequence_heads: int,
    major: int,
    gate_kind: GateKind,
    expected: tuple[int, int],
):
    assert _decode_launch_config(
        sequence_heads,
        1,
        128,
        value_dim,
        torch.bfloat16,
        torch.float32,
        (major, 0),
        gate_kind,
        supports_maxnreg=True,
    ) == DecodeLaunch(*expected)


@pytest.mark.parametrize(
    ("batch", "heads", "minor", "qkv_dtype", "state_dtype", "gate_kind", "expected"),
    [
        (15, 32, 3, torch.bfloat16, torch.bfloat16, GateKind.SCALAR, (8, 1, None)),
        (16, 32, 3, torch.bfloat16, torch.bfloat16, GateKind.SCALAR, (8, 1, None, 4)),
        (33, 32, 3, torch.bfloat16, torch.bfloat16, GateKind.SCALAR, (8, 1, None, 4)),
        (15, 32, 7, torch.bfloat16, torch.bfloat16, GateKind.SCALAR, (8, 1, None)),
        (16, 32, 7, torch.bfloat16, torch.bfloat16, GateKind.SCALAR, (8, 1, None, 4)),
        (31, 32, 7, torch.bfloat16, torch.bfloat16, GateKind.SCALAR, (8, 1, None, 4)),
        (32, 32, 7, torch.bfloat16, torch.bfloat16, GateKind.SCALAR, (16, 1, None, 4)),
        (4, 32, 0, torch.bfloat16, torch.bfloat16, GateKind.SCALAR, (8, 2, None)),
        (5, 32, 0, torch.bfloat16, torch.bfloat16, GateKind.SCALAR, (16, 2, None)),
        (15, 32, 0, torch.bfloat16, torch.bfloat16, GateKind.SCALAR, (16, 2, None)),
        (16, 32, 0, torch.bfloat16, torch.bfloat16, GateKind.SCALAR, (8, 1, None, 4)),
        (64, 8, 0, torch.bfloat16, torch.bfloat16, GateKind.SCALAR, (8, 1, None, 4)),
        (16, 32, 0, torch.bfloat16, torch.float32, GateKind.SCALAR, (8, 1, None)),
        (33, 32, 0, torch.bfloat16, torch.float32, GateKind.SCALAR, (16, 1, None)),
        (33, 32, 3, torch.bfloat16, torch.float32, GateKind.SCALAR, (16, 1, None)),
        (33, 32, 7, torch.bfloat16, torch.float32, GateKind.SCALAR, (16, 1, None)),
        (33, 32, 3, torch.float16, torch.bfloat16, GateKind.SCALAR, (16, 1, None)),
        (63, 1, 3, torch.bfloat16, torch.bfloat16, GateKind.VECTOR, (8, 2, None)),
        (64, 1, 3, torch.bfloat16, torch.bfloat16, GateKind.VECTOR, (16, 1, 128)),
        (32, 32, 3, torch.bfloat16, torch.bfloat16, GateKind.VECTOR, (16, 1, 128)),
        (33, 32, 3, torch.bfloat16, torch.bfloat16, GateKind.VECTOR, (16, 1, 128)),
        (4095, 1, 3, torch.bfloat16, torch.bfloat16, GateKind.VECTOR, (16, 1, 128)),
        (4096, 1, 3, torch.bfloat16, torch.bfloat16, GateKind.VECTOR, (8, 1, None, 4)),
        (32, 32, 0, torch.bfloat16, torch.bfloat16, GateKind.VECTOR, (8, 1, None)),
        (33, 32, 0, torch.bfloat16, torch.bfloat16, GateKind.VECTOR, (16, 1, 128)),
        (33, 32, 0, torch.bfloat16, torch.float32, GateKind.VECTOR, (16, 1, None)),
        (63, 1, 7, torch.bfloat16, torch.bfloat16, GateKind.VECTOR, (8, 2, None)),
        (64, 1, 7, torch.bfloat16, torch.bfloat16, GateKind.VECTOR, (16, 1, 128)),
        (511, 1, 7, torch.bfloat16, torch.bfloat16, GateKind.VECTOR, (16, 1, 128)),
        (512, 1, 7, torch.bfloat16, torch.bfloat16, GateKind.VECTOR, (8, 1, None, 4)),
        (33, 32, 7, torch.bfloat16, torch.bfloat16, GateKind.VECTOR, (8, 1, None, 4)),
        (33, 32, 7, torch.bfloat16, torch.float32, GateKind.VECTOR, (16, 1, None)),
        (33, 32, 3, torch.bfloat16, torch.float32, GateKind.VECTOR, (16, 1, None)),
        (256, 8, 3, torch.bfloat16, torch.float32, GateKind.SCALAR, (8, 1, None)),
        (257, 8, 3, torch.bfloat16, torch.float32, GateKind.SCALAR, (16, 1, None)),
        (63, 8, 3, torch.bfloat16, torch.bfloat16, GateKind.SCALAR, (8, 1, None)),
        (64, 8, 3, torch.bfloat16, torch.bfloat16, GateKind.SCALAR, (8, 1, None, 4)),
        (257, 8, 3, torch.bfloat16, torch.bfloat16, GateKind.SCALAR, (8, 1, None, 4)),
        (63, 8, 7, torch.bfloat16, torch.bfloat16, GateKind.SCALAR, (8, 1, None)),
        (64, 8, 7, torch.bfloat16, torch.bfloat16, GateKind.SCALAR, (8, 1, None, 4)),
        (128, 8, 7, torch.bfloat16, torch.bfloat16, GateKind.SCALAR, (16, 1, None, 4)),
        (256, 8, 7, torch.bfloat16, torch.bfloat16, GateKind.SCALAR, (16, 1, None, 4)),
    ],
)
def test_blackwell_decode_dispatch(
    batch: int,
    heads: int,
    minor: int,
    qkv_dtype: torch.dtype,
    state_dtype: torch.dtype,
    gate_kind: GateKind,
    expected: tuple[int, ...],
):
    assert _decode_launch_config(
        batch,
        heads,
        128,
        128,
        qkv_dtype,
        state_dtype,
        (10, minor),
        gate_kind,
        supports_maxnreg=True,
    ) == DecodeLaunch(*expected)


@pytest.mark.parametrize(
    ("key_dim", "value_dim", "supports_maxnreg"),
    [(64, 128, True), (128, 64, True), (128, 128, False)],
)
def test_kda_cap_requires_measured_dimensions_and_backend(key_dim: int, value_dim: int, supports_maxnreg: bool):
    launch = _decode_launch_config(
        33,
        32,
        key_dim,
        value_dim,
        torch.bfloat16,
        torch.bfloat16,
        (10, 3),
        GateKind.VECTOR,
        supports_maxnreg=supports_maxnreg,
    )
    assert launch.maxnreg is None


@pytest.mark.parametrize(
    ("batch", "heads", "minor", "expected"),
    [
        (32, 32, 3, (8, 1)),
        (128, 32, 3, (8, 1, None, 4)),
        (8, 32, 7, (8, 1)),
        (16, 32, 7, (8, 1, None, 4)),
    ],
)
def test_kda_without_maxnreg_keeps_value_tiles_and_falls_back_on_cap(
    batch: int, heads: int, minor: int, expected: tuple[int, ...]
):
    assert _decode_launch_config(
        batch,
        heads,
        128,
        128,
        torch.bfloat16,
        torch.bfloat16,
        (10, minor),
        GateKind.VECTOR,
        supports_maxnreg=False,
    ) == DecodeLaunch(*expected)
