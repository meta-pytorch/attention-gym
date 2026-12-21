"""CPU unit tests for ``attn_gym.warpdrive.primitives.tcgen05_desc``."""

import pytest

cutlass = pytest.importorskip("cutlass")

from attn_gym.linear._delta_rule.warpdrive import umma as delta_umma
from attn_gym.warpdrive.primitives.tcgen05_desc import (
    SmemLayoutType,
    i64_to_u32x2,
    instr_desc,
    smem_layout_type,
)


@pytest.mark.parametrize("m,n", [(64, 64), (64, 256), (128, 128), (128, 256)])
@pytest.mark.parametrize("a_mn,b_mn", [(False, False), (False, True), (True, False)])
def test_instr_desc_matches_ptx_isa_and_delta_rule(m, n, a_mn, b_mn):
    actual = instr_desc(cutlass.Float32, cutlass.BFloat16, cutlass.BFloat16, m=m, n=n, a_mn_major=a_mn, b_mn_major=b_mn)
    expected = delta_umma.instr_desc(
        cutlass.Float32, cutlass.BFloat16, cutlass.BFloat16, m=m, n=n, a_mn_major=a_mn, b_mn_major=b_mn
    )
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
