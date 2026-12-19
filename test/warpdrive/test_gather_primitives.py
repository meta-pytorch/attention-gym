from dataclasses import dataclass

import pytest
import torch

from attn_gym._backends.arch import cuda_runs_sm100_kernels

pytest.importorskip("cutlass.cute")

import cutlass
from cuda.bindings import driver as cuda
from cutlass import Int32, Int64, cute

from attn_gym.warpdrive import (
    Local,
    NamedBarrier,
    OneShot,
    Raster,
    SmemPlan,
    WarpSpecialized,
    WorkCursor,
    WorkStream,
    role,
)
from attn_gym.warpdrive.cache import compile_tvm_ffi, jit_cache, make_fake_compact_tensor, make_fake_strided_tensor
from attn_gym.warpdrive.primitives.gather_copy import (
    DUP_NEXT_SHIFT,
    build_smem_dup_chain,
    cp_async_16b,
    find_sequence_warp,
    make_gather_smem_layout,
    swizzled_smem_addr,
)

pytestmark = pytest.mark.skipif(not cuda_runs_sm100_kernels(), reason="warpdrive primitives need SM100-family")


def fake_tensor(dtype, shape, align=4):
    return make_fake_compact_tensor(dtype, shape, assumed_align=align)


@dataclass(frozen=True)
class GatherParams:
    src: cute.Tensor
    indices: cute.Tensor
    dst: cute.Tensor
    num_src: Int32


class GatherProbe(WarpSpecialized):
    def __init__(self, rows: int, cols: int, pad_elems: int = 0):
        self.rows, self.cols, self.pad_elems = rows, cols, pad_elems
        self.work = WorkStream(mapping=Raster(), schedule=OneShot(grid="1d"))
        self.smem_plan = SmemPlan()
        if pad_elems > 0:
            self.smem_plan.buffer("pad", cutlass.BFloat16, align=1024)
        self.smem_plan.buffer("tile", cutlass.BFloat16, align=128 if pad_elems > 0 else 1024)

    @role(range(4))
    @cute.jit
    def copy_tile(self, params: GatherParams, local: Local, work: WorkCursor):
        s_tile = self.buffer("tile")
        cols_16b = self.cols // 8
        src_base, row_bytes = Int64(params.src.iterator.toint()), Int64(self.cols * 2)
        while work.valid:
            idx = local.tid
            while idx < self.rows * cols_16b:
                r, c16 = idx // cols_16b, idx % cols_16b
                src_row = params.indices[r]
                valid = (src_row >= 0) and (src_row < params.num_src)
                cp_async_16b(
                    swizzled_smem_addr(s_tile, r, c16 * 8, 0),
                    src_base + Int64(cutlass.select_(valid, src_row, Int32(0))) * row_bytes + Int64(c16 * 16),
                    valid,
                )
                idx = idx + 128
            cute.arch.cp_async_commit_group()
            cute.arch.cp_async_wait_group(0)
            cute.arch.barrier(barrier_id=1, number_of_threads=128)
            e = local.tid
            while e < self.rows * self.cols:
                r, c = e // self.cols, e % self.cols
                params.dst[r, c] = s_tile[r, c, 0]
                e = e + 128
            work.advance()
        return work

    @cute.jit
    def __call__(self, src: cute.Tensor, indices: cute.Tensor, dst: cute.Tensor, num_src: Int32, stream: cuda.CUstream):
        bound = self.work.bind((1, 1, 1), None, None)
        self.launch(GatherParams(src, indices, dst, num_src), bound).launch(**self.launch_config(bound), stream=stream)

    @cute.kernel
    def launch(self, params: GatherParams, bound):
        layouts = {"tile": make_gather_smem_layout(cutlass.BFloat16, self.rows, self.cols, 1)}
        if cutlass.const_expr(self.pad_elems > 0):
            layouts["pad"] = cute.make_layout((self.pad_elems,))
        self.begin_roles(work=bound, layouts=layouts)
        self.run_roles(params)


@jit_cache
def compile_gather_probe(op: GatherProbe):
    return compile_tvm_ffi(
        op,
        fake_tensor(cutlass.BFloat16, (cute.sym_int(), op.cols), 16),
        fake_tensor(cutlass.Int32, (op.rows,)),
        fake_tensor(cutlass.BFloat16, (op.rows, op.cols), 16),
        Int32(1),
        name="cp_async_gather_probe",
    )


@pytest.mark.parametrize(
    "cols,pad_elems,checked",
    [(16, 0, True), (32, 0, True), (64, 0, True), (64, 128, True), (128, 0, True), (256, 0, True), (512, 0, False)],
)
def test_cp_async_gather_swizzle_and_zero_fill(cols, pad_elems, checked):
    rows, num_src = 32, 20
    src = torch.randn((num_src, cols), dtype=torch.bfloat16, device="cuda")
    indices = torch.tensor(
        [i % num_src if i % 5 != 0 else (-1 if i % 2 == 0 else num_src + 3) for i in range(rows)],
        dtype=torch.int32,
        device="cuda",
    )
    dst = torch.full((rows, cols), 7.0, dtype=torch.bfloat16, device="cuda")
    compile_gather_probe(GatherProbe.get_or_build(rows, cols, pad_elems=pad_elems, checked=checked))(
        src, indices, dst, num_src
    )
    expected = torch.zeros_like(dst)
    valid = (indices >= 0) & (indices < num_src)
    expected[valid] = src[indices[valid].long()]
    torch.testing.assert_close(dst, expected, atol=0, rtol=0)


@dataclass(frozen=True)
class DupParams:
    idx1: cute.Tensor
    idx2: cute.Tensor
    chain_out: cute.Tensor
    has_dup1: cute.Tensor
    has_dup2: cute.Tensor
    seqlen_k_limit: Int32


class DupChainProbe(WarpSpecialized):
    """Runs build_smem_dup_chain back-to-back with no barrier between calls (guards sync_after=True)."""

    def __init__(self, tile_k: int, use_limit: bool = False):
        self.tile_k, self.use_limit = tile_k, use_limit
        self.work = WorkStream(mapping=Raster(), schedule=OneShot(grid="1d"))
        self.dup_bar = NamedBarrier(128)
        self.smem_plan = SmemPlan()
        for name in ("s_idx1", "s_idx2", "s_chain", "s_has_dup"):
            self.smem_plan.buffer(name, cutlass.Int32, align=16)

    @role(range(4))
    @cute.jit
    def worker(self, params: DupParams, local: Local, work: WorkCursor):
        s_idx1, s_idx2 = self.buffer("s_idx1"), self.buffer("s_idx2")
        s_chain, s_has_dup = self.buffer("s_chain"), self.buffer("s_has_dup")
        limit = params.seqlen_k_limit if cutlass.const_expr(self.use_limit) else None
        while work.valid:
            r = local.tid
            while r < self.tile_k:
                s_idx1[r], s_idx2[r] = params.idx1[r], params.idx2[r]
                r = r + 128
            self.dup_bar.sync(aligned=True)
            # Preloaded inputs let call 2 follow call 1 with no barrier between them.
            h1 = build_smem_dup_chain(s_idx1, s_chain, s_has_dup, self.tile_k, local.tid, self.dup_bar, limit)
            h2 = build_smem_dup_chain(s_idx2, s_chain, s_has_dup, self.tile_k, local.tid, self.dup_bar, limit)
            r = local.tid
            while r < self.tile_k:
                params.chain_out[r] = s_chain[r]
                r = r + 128
            params.has_dup1[local.tid], params.has_dup2[local.tid] = h1, h2
            work.advance()
        return work

    @role(4)
    @cute.jit
    def bystander(self, params: DupParams, work: WorkCursor):
        while work.valid:
            work.advance()
        return work

    @cute.jit
    def __call__(
        self,
        idx1: cute.Tensor,
        idx2: cute.Tensor,
        chain_out: cute.Tensor,
        has_dup1: cute.Tensor,
        has_dup2: cute.Tensor,
        seqlen_k_limit: Int32,
        stream: cuda.CUstream,
    ):
        bound = self.work.bind((1, 1, 1), None, None)
        self.launch(DupParams(idx1, idx2, chain_out, has_dup1, has_dup2, seqlen_k_limit), bound).launch(
            **self.launch_config(bound), stream=stream
        )

    @cute.kernel
    def launch(self, params: DupParams, bound):
        self.begin_roles(
            work=bound,
            layouts={
                "s_idx1": cute.make_layout((self.tile_k,)),
                "s_idx2": cute.make_layout((self.tile_k,)),
                "s_chain": cute.make_layout((self.tile_k,)),
                "s_has_dup": cute.make_layout((4,)),
            },
        )
        self.run_roles(params)


@jit_cache
def compile_dup_probe(op: DupChainProbe):
    return compile_tvm_ffi(
        op,
        fake_tensor(cutlass.Int32, (op.tile_k,)),
        fake_tensor(cutlass.Int32, (op.tile_k,)),
        fake_tensor(cutlass.Int32, (op.tile_k,)),
        fake_tensor(cutlass.Int32, (128,)),
        fake_tensor(cutlass.Int32, (128,)),
        Int32(1),
        name="dup_chain_probe",
    )


def reference_dup_chain(indices: list[int], limit: int | None = None) -> tuple[list[int], int]:
    tile_k, chain, has_dup = len(indices), [], 0
    for r, kv in enumerate(indices):
        if kv < 0 or (limit is not None and kv >= limit):
            chain.append(r | (tile_k << DUP_NEXT_SHIFT))
            continue
        owner = next(j for j in range(r + 1) if indices[j] == kv)
        nxt = next((j for j in range(r + 1, tile_k) if indices[j] == kv), tile_k)
        has_dup |= int(owner != r)
        chain.append(owner | (nxt << DUP_NEXT_SHIFT))
    return chain, has_dup


@pytest.mark.parametrize("limit", [None, 8])
@pytest.mark.parametrize(
    "indices_list",
    [list(range(64)), [5] * 64, [-1] * 64, [3, -1, 7, 3, 9, -1, 7, 3] * 8, [10] * 64],
)
def test_dup_chain_back_to_back_reuse_and_limits(indices_list, limit):
    tile_k = len(indices_list)
    idx1 = torch.zeros((tile_k,), dtype=torch.int32, device="cuda")
    idx2 = torch.tensor(indices_list, dtype=torch.int32, device="cuda")
    chain_out = torch.empty_like(idx2)
    h1, h2 = (torch.full((128,), -1, dtype=torch.int32, device="cuda") for _ in range(2))
    fn = compile_dup_probe(DupChainProbe.get_or_build(tile_k, use_limit=limit is not None, checked=True))
    exp_chain, exp_has_dup = reference_dup_chain(indices_list, limit=limit)
    for _ in range(8 if indices_list == list(range(64)) and limit is None else 1):
        fn(idx1, idx2, chain_out, h1, h2, limit or 0)
        assert chain_out.cpu().tolist() == exp_chain and torch.all(h1 == 1) and torch.all(h2 == exp_has_dup)


@dataclass(frozen=True)
class FindSeqParams:
    cu_seqlens: cute.Tensor
    num_seqs: Int32
    seq_out: cute.Tensor
    start_out: cute.Tensor
    end_out: cute.Tensor


class FindSeqProbe(WarpSpecialized):
    def __init__(self):
        self.work = WorkStream(mapping=Raster(), schedule=OneShot(grid="1d"))

    @role(0)
    @cute.jit
    def run(self, params: FindSeqParams, local: Local, work: WorkCursor):
        while work.valid:
            tok, _, _ = work.item
            seq, s, e = find_sequence_warp(params.cu_seqlens, params.num_seqs, tok, local.lane)
            if local.lane == 0:
                params.seq_out[tok], params.start_out[tok], params.end_out[tok] = seq, s, e
            work.advance()
        return work

    @cute.jit
    def __call__(
        self,
        cu_seqlens: cute.Tensor,
        num_seqs: Int32,
        total_tokens: Int32,
        seq_out: cute.Tensor,
        start_out: cute.Tensor,
        end_out: cute.Tensor,
        stream: cuda.CUstream,
    ):
        bound = self.work.bind((total_tokens, 1, 1), None, None)
        self.launch(FindSeqParams(cu_seqlens, num_seqs, seq_out, start_out, end_out), bound).launch(
            **self.launch_config(bound), stream=stream
        )

    @cute.kernel
    def launch(self, params: FindSeqParams, bound):
        self.begin_roles(work=bound)
        self.run_roles(params)


@jit_cache
def compile_find_seq(op: FindSeqProbe):
    t = cute.sym_int()
    return compile_tvm_ffi(
        op,
        make_fake_strided_tensor(cutlass.Int32, (cute.sym_int64(),), contiguous_dim=None),
        Int32(1),
        Int32(1),
        fake_tensor(cutlass.Int32, (t,)),
        fake_tensor(cutlass.Int32, (t,)),
        fake_tensor(cutlass.Int32, (t,)),
        name="find_seq_probe",
    )


def test_find_sequence_warp_multilevel_empty_and_int32_max():
    lengths = [0 if i % 7 == 0 else (i % 5 + 1) for i in range(45)]
    cu = [0]
    for length in lengths:
        cu.append(cu[-1] + length)
    probe_n = cu[-1] + 2
    seq_out, start_out, end_out = (torch.empty((probe_n,), dtype=torch.int32, device="cuda") for _ in range(3))
    fn = compile_find_seq(FindSeqProbe.get_or_build(checked=True))
    fn(torch.tensor(cu, dtype=torch.int32, device="cuda"), len(lengths), probe_n, seq_out, start_out, end_out)

    exp_seq = [next((s for s in range(len(lengths)) if cu[s + 1] > tok), len(lengths)) for tok in range(probe_n)]
    assert seq_out.cpu().tolist() == exp_seq
    assert start_out.cpu().tolist() == [cu[s] for s in exp_seq]
    assert end_out.cpu().tolist() == [cu[s + 1] if s < len(lengths) else cu[-1] for s in exp_seq]

    num_seqs = 2**31 - 2
    cu_virt = torch.zeros((1,), dtype=torch.int32, device="cuda").as_strided((num_seqs + 1,), (0,))
    s1, st1, e1 = (torch.empty((1,), dtype=torch.int32, device="cuda") for _ in range(3))
    fn(cu_virt, num_seqs, 1, s1, st1, e1)
    assert (int(s1.item()), int(st1.item()), int(e1.item())) == (num_seqs, 0, 0)
