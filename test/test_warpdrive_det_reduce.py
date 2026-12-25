"""Standalone tests for deterministic private-slice reduction and MLA backward preprocess/dsink."""

import pytest
import torch

pytest.importorskip("cutlass.cute")

from attn_gym.sparse._warpdrive_det_reduce import (
    DeterministicAccumReduceKernel,
    choose_det_num_workers,
    compile_deterministic_reduce,
    reduce_deterministic_accum,
)
from attn_gym.sparse.gather_attn.impl.warpdrive_mla_bwd.gather import sparse_mla_qhead_tile
from attn_gym.sparse.gather_attn.impl.warpdrive_mla_bwd.preprocess import (
    run_bwd_dsink_reduce,
    run_bwd_preprocess,
)

requires_blackwell = pytest.mark.usefixtures("requires_blackwell")


def test_choose_det_num_workers_bounds():
    assert choose_det_num_workers(0, 148, 1024) == 1
    assert choose_det_num_workers(4, 148, 1024) == 4
    assert choose_det_num_workers(1000, 148, 1024) == 148
    assert choose_det_num_workers(1000, 148, 100, workspace_budget_bytes=1000) == 2
    assert choose_det_num_workers(1000, 148, 1000, workspace_budget_bytes=100) == 1


def test_sparse_mla_qhead_tile():
    assert sparse_mla_qhead_tile(1) == 64
    assert sparse_mla_qhead_tile(64) == 64
    assert sparse_mla_qhead_tile(65) == 128
    assert sparse_mla_qhead_tile(128) == 128


@pytest.mark.parametrize("out_dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize(
    "num_workers,num_elems,accumulate,checked",
    [(1, 16, False, True), (7, 512, True, True), (5, 13, False, True), (9, 515, True, True), (16, 1024, False, False)],
)
@requires_blackwell
def test_reduce_deterministic_accum_bitwise_oracle(out_dtype, num_workers, num_elems, accumulate, checked):
    gen = torch.Generator(device="cuda").manual_seed(42)
    accum = torch.randn((num_workers, num_elems), dtype=torch.float32, device="cuda", generator=gen)
    init = torch.randn((num_elems,), dtype=out_dtype, device="cuda", generator=gen)
    out = init.clone() if accumulate else torch.empty((num_elems,), dtype=out_dtype, device="cuda")
    reduce_deterministic_accum(accum, out, accumulate=accumulate, checked=checked)
    ref = init.to(torch.float32) if accumulate else torch.zeros((num_elems,), dtype=torch.float32, device="cuda")
    for w in range(num_workers):
        ref = ref + accum[w]
    assert torch.equal(out, ref.to(out_dtype))


@requires_blackwell
def test_reduce_deterministic_accum_cache_and_validation():
    compile_deterministic_reduce.cache_clear()
    for num_workers, num_elems in [(1, 1), (4, 16), (7, 515), (9, 1024)]:
        reduce_deterministic_accum(
            torch.ones((num_workers, num_elems), dtype=torch.float32, device="cuda"),
            torch.empty((num_elems,), dtype=torch.float32, device="cuda"),
        )
    info = compile_deterministic_reduce.cache_info()
    assert info.currsize == 1 and info.hits + info.misses == 4

    a = torch.arange(258, device="cuda", dtype=torch.float32).view(2, 129)
    with pytest.raises(ValueError, match="overlap"):
        reduce_deterministic_accum(a, a.flatten()[128:257])
    with pytest.raises(ValueError, match="must match out.shape"):
        reduce_deterministic_accum(
            torch.zeros((2, 8), device="cuda", dtype=torch.float32),
            torch.zeros((4,), device="cuda", dtype=torch.float32),
        )


@requires_blackwell
def test_reduce_deterministic_accum_ptx_vectorized_and_64bit(tmp_path):
    """Lock in 128-bit TensorSSA vector loads/stores and full 64-bit length ABI."""
    cutlass = pytest.importorskip("cutlass")
    from attn_gym.warpdrive.cache.target import compile_target_scope, detect_compile_target
    from attn_gym.warpdrive.ptx_check import capture_ptx, read_ptx

    op = DeterministicAccumReduceKernel.get_or_build(cutlass.Float32, accumulate=False, checked=False)
    with compile_target_scope(detect_compile_target(torch.cuda.current_device())), capture_ptx(tmp_path) as out:
        compile_deterministic_reduce.__wrapped__(op)
    ptx = read_ptx(next(out.glob("*.ptx")))
    assert any(op_ld in ptx for op_ld in ("ld.global.v2.b64", "ld.global.v4.b32", "ld.global.v4.f32"))
    assert any(op_st in ptx for op_st in ("st.global.v2.b64", "st.global.v4.b32", "st.global.v4.f32"))
    assert "oi64" in ptx and ".param .u64" in ptx


@pytest.mark.parametrize("heads", [24, 65])
@pytest.mark.parametrize("recompute_p", [True, False])
@requires_blackwell
def test_mla_bwd_preprocess_and_dsink_oracle(heads, recompute_p):
    """Preprocess (dpsum, lse_log2/scale_p) and dsink reduction match FP64 formulas."""
    torch.manual_seed(17 + heads + int(recompute_p))
    b, sq, d, groups = 2, 5, 512, 3
    scale = 576**-0.5
    out = torch.randn((b, sq, heads, d), device="cuda", dtype=torch.bfloat16)
    o_lo = torch.randn_like(out) * 1e-3
    dout = torch.randn_like(out)
    sink = torch.linspace(-2.0, 2.0, heads, device="cuda", dtype=torch.float32)
    lse = sink[None, None, :] + torch.rand((b, sq, heads), device="cuda", dtype=torch.float32) * 2.5 + 0.25
    row_max = torch.randn((b, sq, groups, heads), device="cuda", dtype=torch.float32) * 4.0 if not recompute_p else None
    dpsum, lse_log2, scale_p = run_bwd_preprocess(
        out, dout, lse, scale, recompute_p=recompute_p, row_max=row_max, o_lo=o_lo, checked=True
    )
    ref_dpsum = ((out.double() + o_lo.double()) * dout.double()).sum(dim=-1)
    torch.testing.assert_close(dpsum[..., :heads].double(), ref_dpsum, atol=2e-4, rtol=1e-4)
    if recompute_p:
        assert scale_p is None
        torch.testing.assert_close(lse_log2[..., :heads].double(), lse.double(), atol=1e-6, rtol=1e-6)
    else:
        assert lse_log2 is None
        ref_scale_p = (row_max.double() * scale - lse.double().unsqueeze(-2)).clamp_max(0.0).exp()
        torch.testing.assert_close(scale_p[..., :heads].double(), ref_scale_p, atol=1e-5, rtol=1e-5)
    dsink = run_bwd_dsink_reduce(dpsum[..., :heads], lse, sink, softmax_scale=scale, checked=True)
    p_sink = (sink.double()[None, None, :] - lse.double()).exp()
    ref_dsink = -(p_sink * ref_dpsum).sum(dim=(0, 1))
    torch.testing.assert_close(dsink.double(), ref_dsink, atol=2e-4, rtol=1e-4)
