"""CPU unit tests for ``attn_gym.warpdrive.primitives.tcgen05_desc``."""

import pytest

cutlass = pytest.importorskip("cutlass")

from attn_gym.linear._delta_rule.warpdrive import umma as delta_umma
from attn_gym.warpdrive.primitives.tcgen05_desc import (
    SmemLayoutType,
    i64_to_u32x2,
    instr_desc,
    smem_desc,
    smem_layout_type,
)


@pytest.mark.parametrize(
    ("m", "n", "a_mn", "b_mn", "expected"),
    [
        # D=F32 (1<<4), A=BF16 (1<<7), B=BF16 (1<<10), a_mn<<15, b_mn<<16, (N>>3)<<17, (M>>4)<<24.
        (64, 64, False, False, 0x0410_0490),
        (64, 256, False, True, 0x0441_0490),
        (128, 128, True, False, 0x0820_8490),
        (128, 256, False, False, 0x0840_0490),
    ],
)
def test_instr_desc_matches_ptx_isa_and_shares_owner(m, n, a_mn, b_mn, expected):
    assert delta_umma.instr_desc is instr_desc
    assert delta_umma.smem_desc is smem_desc
    actual = instr_desc(cutlass.Float32, cutlass.BFloat16, cutlass.BFloat16, m=m, n=n, a_mn_major=a_mn, b_mn_major=b_mn)
    assert actual == expected


def test_instr_desc_rejects_invalid_tile():
    with pytest.raises(ValueError, match="unsupported tcgen05 tile"):
        instr_desc(cutlass.Float32, cutlass.BFloat16, cutlass.BFloat16, m=32, n=64)


def test_smem_layout_type_and_u32x2():
    from types import SimpleNamespace

    def swz(b, m, s):
        return SimpleNamespace(num_bits=b, num_base=m, num_shift=s)

    assert smem_layout_type(swz(0, 4, 3)) is SmemLayoutType.SWIZZLE_NONE
    assert smem_layout_type(swz(1, 4, 3)) is SmemLayoutType.SWIZZLE_32B
    assert smem_layout_type(swz(2, 4, 3)) is SmemLayoutType.SWIZZLE_64B
    assert smem_layout_type(swz(3, 4, 3)) is SmemLayoutType.SWIZZLE_128B
    assert smem_layout_type(swz(2, 5, 2)) is SmemLayoutType.SWIZZLE_128B_BASE32B
    with pytest.raises(ValueError, match="Unsupported SMEM swizzle"):
        smem_layout_type(swz(3, 5, 2))
    assert i64_to_u32x2((0xDEAD_BEEF << 32) | 0x1234_5678) == (0x1234_5678, 0xDEAD_BEEF)
