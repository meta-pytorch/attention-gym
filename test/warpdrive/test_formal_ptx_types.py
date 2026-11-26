"""The launch explorer must validate operand forms even on paths no lane takes."""

from pathlib import Path

import pytest

from formal.warpdrive.experiments.reuse import BINDINGS, analyze

_FIXTURES = Path(__file__).resolve().parents[2] / "formal/warpdrive/fixtures"


@pytest.mark.parametrize(
    ("name", "abi", "indices"), [("first", "toy", (0, 4095)), ("second", "interior", (1093,))]
)
def test_captured_typed_launch(name, abi, indices):
    text = (_FIXTURES / f"reuse-{name}.ptx").read_text()
    assert analyze(text, BINDINGS[abi], n=7, source_tiles=7) == indices


@pytest.mark.parametrize(
    "bad",
    [
        "membar.cta;",  # no model for the opcode
        "mul.wide.u32 %rd2, %r4;",  # missing source
        "mul.wide.u32 %r2, %r3, %r4;",  # product destination is double width
        "setp.lt.s64 %p3, %rd2, %r4;",
        "mov.b32 %tid.x, 0;",  # read-only special register
        "mov.u32 %r2, %clock64;",
        "mov.b32 3, %r4;",
        "mov.b32 %r2, 4294967296;",
        "mov.pred %p3, 2;",
        "mov.u32 %r2, 0f447A0000;",  # FP literal in integer instruction
        "@%p3 fence.proxy.async.shared::cta;",
        "ld.shared.b16 %rs1, %r2;",
        "ld.shared.b16 %rs1, [%rd2];",
        "st.global.b32 [%r2], %r3;",
        "st.global.b32 [%rd2+2147483648], %r3;",
        "ld.param.b64 %rd2, [PARAM3];",  # 8-byte load from a 4-byte scalar
        "ld.param.b32 %r2, [PARAM3+4];",
        "cvt.f32.bf16 %r2, %r3;",
        "elect.sync %p3|%r2, -1;",
        "elect.sync %r2|%p3, 31;",
        "TMA [%r3], [%rd2,{%r3,%rs1}], [%r2], %rd2;",
        "TMA [%r3], [%rd2], [%r2], %rd2;",
    ],
)
def test_unreachable_instructions_still_need_typed_operands(bad):
    text = (_FIXTURES / "reuse-second.ptx").read_text()
    # Deliberately branch around the mutation for every path of every thread.
    param = next(line.strip().split()[-1] for line in text.splitlines() if ".param .u32 " in line)
    tma = next(line.split()[0] for line in text.splitlines() if "cp.async.bulk.tensor" in line)
    bad = bad.replace("PARAM3", param).replace("TMA", tma)
    before, ret = text.rsplit("ret;", 1)
    mutant = before + f"bra DONE;\n{bad}\nDONE: ret;" + ret
    with pytest.raises(ValueError, match="PTX line"):
        analyze(mutant, BINDINGS["interior"], n=1, source_tiles=1)


@pytest.mark.parametrize("control", ["1, 31, -1", "0, 30, -1", "0, 31, 1"])
def test_shuffle_requires_full_warp_lane_zero_broadcast(control):
    text = (_FIXTURES / "reuse-second.ptx").read_text().replace("0, 31, -1", control, 1)
    with pytest.raises(ValueError, match="shfl.sync.idx.b32"):
        analyze(text, BINDINGS["interior"], n=1, source_tiles=1)


def test_param_load_checks_base_alignment():
    text = (_FIXTURES / "reuse-second.ptx").read_text().replace(".align 8 .b8", ".align 4 .b8")
    with pytest.raises(ValueError, match="ld.param.b64"):
        analyze(text, BINDINGS["interior"], n=1, source_tiles=1)
