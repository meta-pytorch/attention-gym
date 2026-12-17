"""Compile-only PTX checks of the dense MXFP8 score kernel, for sm_100a on any host."""

import pytest

pytest.importorskip("cutlass.cute.nvgpu.tcgen05", reason="CuTeDSL 4.7+ required")

from attn_gym.sparse.indexer.impl.cute_score_mxfp8 import IndexerMXFP8ScoreKernel, _compile_mxfp8_kernel
from attn_gym.testing.indexer import check_scale_rewrite_fences, scale_fence_mutants
from attn_gym.warpdrive.named import TMEM_TEARDOWN_BARRIER_ID
from attn_gym.warpdrive.ptx_check import capture_ptx, check_tcgen05_sync, check_tmem_handoffs, read_ptx


@pytest.mark.parametrize("heads", [32, 64])
def test_mxfp8_score_handoffs(heads, tmp_path, sm100_target):
    op = IndexerMXFP8ScoreKernel(heads, 128, causal=True, compress_ratio=4)
    with capture_ptx(tmp_path) as out:
        _compile_mxfp8_kernel.__wrapped__(op)
    (ptx_file,) = out.glob("*.ptx")
    ptx = read_ptx(ptx_file)
    findings = check_tcgen05_sync(ptx, teardown_barrier=TMEM_TEARDOWN_BARRIER_ID) + check_tmem_handoffs(ptx)
    assert not findings, "\n".join(f.describe() for f in findings)
    checks = op.checks()
    assert checks.channels["q"].tma == checks.channels["k"].tma == "verified", op.describe()
    assert checks.fences["acc", "release_fence"] == "covered", op.describe()
    check_scale_rewrite_fences(ptx, op)
    for mutant in scale_fence_mutants(ptx, op).values():
        with pytest.raises(AssertionError):
            check_scale_rewrite_fences(mutant, op)
