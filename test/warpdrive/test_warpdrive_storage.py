"""Optional channel storage: SmemPlan buffers bound to channels, stage projection through
handles, registered partitions (StageView), overlaps, and the declaration/trace-time errors."""

from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("cutlass.cute")

import cutlass
from cutlass import cute

from attn_gym.testing.warpdrive import raises_protocol as _raises_protocol
from attn_gym.warpdrive import (
    Consumer,
    Local,
    Producer,
    ProtocolError,
    Ring,
    SmemPlan,
    StageView,
    StaticPersistent,
    Threads,
    Tma,
    WarpSpecialized,
    role,
)
from attn_gym.warpdrive.cache import compile_tvm_ffi, jit_cache, make_fake_compact_tensor

STAGES = 3


# Storage toy: warp 0 writes epoch i's value into the ring's X stage through ``h.data``; warp 1
# reads it back through a registered (4, 8) partition of X, through the whole buffer at
# ``h.index``, and through Y, a Float32 buffer overlapping X's bytes. ``mode`` injects errors.


class StorageToy(WarpSpecialized):
    def __init__(self, mode: str = "ok"):
        self.mode = mode
        self.smem_plan = SmemPlan()
        x = self.smem_plan.buffer("X", cutlass.Int32, align=128)
        y = self.smem_plan.buffer("Y", cutlass.Float32, overlaps=x)
        self.ch = Ring(STAGES, Threads, Threads, buffer={"X": x, "Y": y})

    @role(warps=0)
    @cute.jit
    def prod(self, ch: Producer, ctx):
        lane = cute.arch.lane_idx()
        for i in cutlass.range(ctx.n, unroll=1):
            with ch.produce() as h:
                if cutlass.const_expr(self.mode == "unnamed_view"):
                    h.view()[lane] = 0  # two buffers: the name is required
                h.data["X"][lane] = i * 32 + lane
        return ch

    @role(warps=1)
    @cute.jit
    def cons(self, ch: Consumer, ctx):
        lane = cute.arch.lane_idx()
        x = ctx.x  # (32, STAGES), column-major
        grid = cute.make_tensor(x.iterator, cute.make_layout((4, 8, STAGES), stride=(8, 1, 32)))
        if cutlass.const_expr(self.mode == "bad_extent"):
            grid = cute.make_tensor(x.iterator, cute.make_layout((4, 8, 2), stride=(8, 1, 32)))
        name = "Z" if self.mode == "unknown_view" else "X"
        ch = ch.views(**{name: StageView(grid, axis=2)})
        for i in cutlass.range(ctx.n, unroll=1):
            with ch.consume() as h:
                ctx.out[i * 32 + lane, 0] = h.view("X")[lane // 8, lane % 8]
                ctx.out[i * 32 + lane, 1] = x[lane, h.index]
                ctx.outf[i * 32 + lane] = h.view("Y")[lane]
        return ch

    @cute.kernel
    def kernel(self, out, outf, n: cutlass.Int32, x_layout, y_layout):
        layouts = {"X": x_layout, "Y": y_layout}
        if cutlass.const_expr(self.mode == "missing_layout"):
            layouts = {"X": x_layout}
        self.begin_roles(layouts=layouts)
        self.run_roles(SimpleNamespace(out=out, outf=outf, n=n, x=self.buffer("X")))

    @cute.jit
    def __call__(self, out: cute.Tensor, outf: cute.Tensor, n: cutlass.Int32, stream):
        stages = 2 if self.mode == "short_layout" else STAGES
        x_layout = cute.make_layout((32, stages))
        y_rows = 64 if self.mode == "overlap_too_big" else 32
        y_layout = cute.make_layout((y_rows, stages))
        if cutlass.const_expr(self.mode == "rank1_layout"):
            x_layout = y_layout = cute.make_layout(stages)
        if cutlass.const_expr(self.mode == "negative_tile"):
            x_layout = cute.make_layout((32, stages), stride=(-1, 32))
        if cutlass.const_expr(self.mode == "negative_stage"):
            y_layout = cute.make_layout((32, stages), stride=(1, -32))
        if cutlass.const_expr(self.mode == "misaligned_swizzle"):
            x_layout = cute.make_composed_layout(cute.make_swizzle(1, 0, 2), 0, x_layout)
        self.kernel.set_name_prefix("warpdrive_storage_toy")
        self.kernel(out, outf, n, x_layout, y_layout).launch(
            grid=(1, 1, 1), block=(self.num_threads, 1, 1), stream=stream
        )


@jit_cache
def compile_storage_toy(op):
    out = make_fake_compact_tensor(cutlass.Int32, (cute.sym_int(), 2), assumed_align=4)
    outf = make_fake_compact_tensor(cutlass.Float32, (cute.sym_int(),), assumed_align=4)
    return compile_tvm_ffi(op, out, outf, cutlass.Int32(1), name=f"storage_toy_{op.mode}")


def test_buffer_views_project_each_handles_stage(requires_blackwell):
    """Canonical views, a registered partition, the whole buffer at h.index, and an
    overlapping buffer all address the stage the handle owns, across ring wraps."""
    op = StorageToy()
    n = 2 * STAGES + 1
    out = torch.full((n * 32, 2), -1, device="cuda", dtype=torch.int32)
    outf = torch.zeros(n * 32, device="cuda", dtype=torch.float32)
    compile_storage_toy(op)(out, outf, n)
    expected = torch.arange(n * 32, device="cuda", dtype=torch.int32)
    torch.testing.assert_close(out[:, 0], expected)
    torch.testing.assert_close(out[:, 1], expected)
    assert torch.equal(outf.view(torch.int32), expected)  # Y reads X's bytes
    text = op.describe()
    assert "storage   buffer X, Y" in text
    assert "SMEM plan: 384 B in 1 buffer(s)" in text
    assert "X  Int32    384 B  3 stages (mode -1)  align 128   -> ch" in text
    assert "Y  Float32  384 B  3 stages (mode -1)  overlaps X  -> ch" in text


@pytest.mark.parametrize(
    "mode, message",
    [
        ("short_layout", r"buffer 'X': stage mode -1 of X's layout has 2 stages, but ch has 3"),
        ("bad_extent", r"ch\.views\(X=\.\.\.\): the view's stage mode 2 has 2 stages"),
        ("unknown_view", r"the channel has no buffer 'Z'"),
        ("unnamed_view", r"channel ch has buffers \['X', 'Y'\]; name the one to view"),
        ("missing_layout", r"needs a layout for each smem_plan buffer \['X', 'Y'\]"),
        ("rank1_layout", r"channel ch buffer 'X': a rank-1 layout is all stage mode"),
        ("overlap_too_big", r"SMEM buffer Y \(768 B\) overlaps X, which has only 384 B"),
        ("negative_tile", r"SMEM buffer X: layout reaches 31 elements before"),
        ("negative_stage", r"SMEM buffer Y: layout reaches 64 elements before"),
        ("misaligned_swizzle", r"SMEM buffer X: swizzle .* can misalign 4-byte elements"),
    ],
)
def test_storage_trace_time_errors(mode, message):
    _raises_protocol(message, lambda: compile_storage_toy(StorageToy(mode)))


class FlatBuffer(WarpSpecialized):
    """One raw warp over F, a buffer with a rank-1 layout: its only mode is the stage mode."""

    def __init__(self):
        self.smem_plan = SmemPlan()
        self.smem_plan.buffer("F", cutlass.Int32)

    @role(warps=0, raw=True)
    @cute.jit
    def walk(self, ctx):
        lane = cute.arch.lane_idx()
        ctx.f[lane] = lane
        ctx.out[lane] = ctx.f[lane]

    @cute.kernel
    def kernel(self, out):
        self.begin_roles(layouts={"F": cute.make_layout(32)})
        self.run_roles(SimpleNamespace(out=out, f=self.buffer("F")))

    @cute.jit
    def __call__(self, out: cute.Tensor, stream):
        self.kernel.set_name_prefix("warpdrive_flat_buffer")
        self.kernel(out).launch(grid=(1, 1, 1), block=(self.num_threads, 1, 1), stream=stream)


@jit_cache
def compile_flat_buffer(op):
    out = make_fake_compact_tensor(cutlass.Int32, (32,), assumed_align=4)
    return compile_tvm_ffi(op, out, name="flat_buffer")


def test_rank1_buffer_layout_is_its_stage_mode():
    """An unbound buffer may take a rank-1 layout (int shape/stride): 32 one-element stages."""
    compile_flat_buffer.cache_clear()  # stage facts are recorded only while tracing
    op = FlatBuffer()
    compile_flat_buffer.__wrapped__(op)
    res = op._ws_results.smem["F"]
    assert (res.nbytes, res.stages, res.stage_stride, res.stage_bytes) == (128, 32, 4, 4)


def test_storage_declaration_errors():
    plan = SmemPlan()
    a = plan.buffer("A", cutlass.BFloat16, align=1024)
    with pytest.raises(ValueError, match="already declared"):
        plan.buffer("A", cutlass.BFloat16)
    with pytest.raises(ValueError, match="power-of-two"):
        plan.buffer("B", cutlass.BFloat16, align=48)
    with pytest.raises(ValueError, match="needs 2048-byte alignment"):
        plan.buffer("B", cutlass.BFloat16, align=2048, overlaps=a)
    with pytest.raises(TypeError, match="overlaps must be a SmemBuffer"):
        plan.buffer("B", cutlass.BFloat16, overlaps="A")
    with pytest.raises(ProtocolError, match="not in this plan"):
        plan.buffer("B", cutlass.BFloat16, overlaps=SmemPlan().buffer("A", cutlass.BFloat16))
    with pytest.raises(ValueError, match="SmemBuffer or a non-empty"):
        Ring(2, buffer={"A": "not a buffer"})


def test_alias_needs_natural_element_alignment():
    plan = SmemPlan()
    root = plan.buffer("bytes", cutlass.Uint8, align=1)
    with pytest.raises(ValueError, match="needs 4-byte alignment"):
        plan.buffer("words", cutlass.Float32, align=1, overlaps=root)
    words = plan.buffer("words", cutlass.Int32, align=1)
    plan.buffer("floats", cutlass.Float32, align=1, overlaps=words)


def test_channel_buffer_must_belong_to_the_kernels_plan():
    class Foreign(StorageToy):
        def __init__(self):
            super().__init__()
            self.ch = Ring(STAGES, buffer=SmemPlan().buffer("X", cutlass.Int32))

    with pytest.raises(ProtocolError, match="is not a buffer of this kernel's smem_plan"):
        Foreign().describe()


def test_buffer_alone_does_not_imply_cluster_scope():
    """The default depends on the handoff, not just the presence of a buffer."""
    from attn_gym.warpdrive import CtaPair
    from attn_gym.warpdrive.examples.persistent_gemm import PersistentGemm

    x = SmemPlan().buffer("X", cutlass.Int32)
    assert Ring(2, buffer=x).remote_scope == "cta"
    assert Ring(2, Tma(16), Threads, buffer=x).remote_scope == "cta"
    assert Ring(2, remote_scope="cluster").remote_scope == "cluster"
    text = PersistentGemm(cluster=CtaPair()).describe()
    ab = text[text.index("  ab ") : text.index("  acc ")]
    assert "pair-scoped" in ab and "storage   buffer A, B" in ab


def test_fa4_o_over_q_runs_correctly(requires_blackwell):
    """FA4 with sO placed over sQ (one work item per CTA) matches the reference."""
    pytest.importorskip("flash_attn.cute")
    from attn_gym.warpdrive.examples.fa4_fwd import (
        LOG2_E,
        FlashAttentionForward,
        compile_fa4_fwd,
    )

    torch.manual_seed(0)
    b, h, sq, sk = 2, 3, 640, 512
    q, k, v = (torch.randn(b, s, h, 128, device="cuda", dtype=torch.bfloat16) for s in (sq, sk, sk))
    op = FlashAttentionForward(overlap_o_q=True)
    out, lse = torch.empty_like(q), torch.empty(b, h, sq, device="cuda", dtype=torch.float32)
    workspace, sms = op.work.launch_args(q.device)
    compile_fa4_fwd(op)(q, k, v, out, lse, 128**-0.5 * LOG2_E, workspace, sms)
    qf, kf, vf = (x.float().transpose(1, 2) for x in (q, k, v))
    ref = torch.nn.functional.scaled_dot_product_attention(qf, kf, vf).transpose(1, 2)
    assert (out.float() - ref).abs().max().item() <= 2**-7 * ref.abs().max().item() + 4e-3
    assert "O BFloat16 65536 B 2 stages (mode -1) overlaps Q" in " ".join(op.describe().split())
    with pytest.raises(ValueError, match="overlap_o_q needs one work item per CTA"):
        FlashAttentionForward(overlap_o_q=True, schedule=StaticPersistent())


class _SwizzleAliasKernel(WarpSpecialized):
    """Minimal kernel testing swizzled alias containment against root align and size."""

    def __init__(self, root_align: int, root_elems: int):
        self.root_align = root_align
        self.root_elems = root_elems
        self.smem_plan = SmemPlan()
        r = self.smem_plan.buffer("R", cutlass.Uint8, align=root_align)
        self.smem_plan.buffer("S", cutlass.Uint8, align=1, overlaps=r)

    @role(warps=0, raw=True)
    @cute.jit
    def body(self, ctx, me: Local):
        if me.tid < 32:
            ctx.r[me.tid] = cutlass.Uint8(0)
        cute.arch.sync_warp()
        if me.tid == 0:
            ctx.s[0] = cutlass.Uint8(7)
            ctx.out[0] = ctx.s[0]
            ctx.out[1] = ctx.r[0] + ctx.r[16]

    @cute.kernel
    def kernel(self, out):
        sw = cute.make_swizzle(1, 4, 1)  # 32-byte swizzle block
        s_layout = cute.make_composed_layout(sw, 0, cute.make_layout((8,)))
        self.begin_roles(layouts={"R": cute.make_layout((self.root_elems,)), "S": s_layout})
        self.run_roles(SimpleNamespace(out=out, r=self.buffer("R"), s=self.buffer("S")), entry_sync=False)

    @cute.jit
    def __call__(self, out: cute.Tensor, stream):
        self.kernel(out).launch(grid=(1, 1, 1), block=(self.num_threads, 1, 1), stream=stream)


def test_swizzled_alias_exceeding_root_alignment_or_size_rejected(requires_blackwell):
    """Swizzled aliases must respect the swizzle block's alignment and physical footprint."""
    fake = make_fake_compact_tensor(cutlass.Uint8, (2,), assumed_align=1)
    with pytest.raises(ProtocolError, match="requires 32-byte root alignment"):
        compile_tvm_ffi(_SwizzleAliasKernel(root_align=1, root_elems=8), fake, name="wd_sw_align_fail")
    with pytest.raises(ProtocolError, match="32 B.*only 8 B"):
        compile_tvm_ffi(_SwizzleAliasKernel(root_align=32, root_elems=8), fake, name="wd_sw_size_fail")
    out = torch.zeros(2, dtype=torch.uint8, device="cuda")
    compiled = compile_tvm_ffi(_SwizzleAliasKernel(root_align=32, root_elems=32), fake, name="wd_sw_ok")
    compiled(out)
    assert out.tolist() == [7, 7]


class _ComposedOffsetKernel(WarpSpecialized):
    """Kernel verifying ComposedLayout non-zero offset is preserved in SMEM root and alias."""

    def __init__(self, root_elems: int, alias: bool):
        self.root_elems = root_elems
        self.alias = alias
        self.smem_plan = SmemPlan()
        r = self.smem_plan.buffer("R", cutlass.Uint8, align=16)
        if alias:
            self.smem_plan.buffer("C", cutlass.Uint8, align=1, overlaps=r)

    @role(warps=0, raw=True)
    @cute.jit
    def body(self, ctx, me: Local):
        if me.tid < 8:
            ctx.r[me.tid] = cutlass.Uint8(0)
        cute.arch.sync_warp()
        if me.tid < 4:
            ctx.c[me.tid] = cutlass.Uint8(10 + me.tid)
        cute.arch.sync_warp()
        if me.tid < 8:
            ctx.out[me.tid] = ctx.r[me.tid]

    @cute.kernel
    def kernel(self, out):
        cl = cute.make_composed_layout(cute.make_swizzle(0, 4, 3), 4, cute.make_layout((4,)))
        if cutlass.const_expr(self.alias):
            self.begin_roles(layouts={"R": cute.make_layout((self.root_elems,)), "C": cl})
            self.run_roles(SimpleNamespace(out=out, r=self.buffer("R"), c=self.buffer("C")), entry_sync=False)
        else:
            self.begin_roles(layouts={"R": cl})
            self.run_roles(SimpleNamespace(out=out, r=self.buffer("R"), c=self.buffer("R")), entry_sync=False)

    @cute.jit
    def __call__(self, out: cute.Tensor, stream):
        self.kernel(out).launch(grid=(1, 1, 1), block=(self.num_threads, 1, 1), stream=stream)


class _SwizzledOffsetSliceKernel(WarpSpecialized):
    """Non-trivial SW128 BFloat16 ComposedLayout with nonzero offset must match slice addressing."""

    def __init__(self):
        self.smem_plan = SmemPlan()
        r = self.smem_plan.buffer("R", cutlass.BFloat16, align=1024)
        self.smem_plan.buffer("S", cutlass.BFloat16, align=1024, overlaps=r)

    @role(warps=0, raw=True)
    @cute.jit
    def body(self, ctx, me: Local):
        if me.tid == 0:
            ctx.r[3, 17, 1] = cutlass.BFloat16(42.0)
            ctx.out[0] = ctx.s[3, 17]
            ctx.s[5, 29] = cutlass.BFloat16(-7.5)
            ctx.out[1] = ctx.r[5, 29, 1]

    @cute.kernel
    def kernel(self, out):
        sw = cute.make_swizzle(3, 4, 3)  # SW128
        base = cute.make_composed_layout(sw, 0, cute.make_layout((8, 64, 2), stride=(64, 1, 512)))
        sl = cute.slice_(base, (None, None, 1))
        self.begin_roles(layouts={"R": base, "S": sl})
        self.run_roles(SimpleNamespace(out=out, r=self.buffer("R"), s=self.buffer("S")), entry_sync=False)

    @cute.jit
    def __call__(self, out: cute.Tensor, stream):
        self.kernel(out).launch(grid=(1, 1, 1), block=(self.num_threads, 1, 1), stream=stream)


def test_swizzled_composed_nonzero_offset_matches_slice(requires_blackwell):
    """A sliced SW128 BFloat16 ComposedLayout keeps byte-address swizzling with nonzero offset."""
    fake = make_fake_compact_tensor(cutlass.BFloat16, (2,), assumed_align=4)
    out = torch.zeros(2, dtype=torch.bfloat16, device="cuda")
    compiled = compile_tvm_ffi(_SwizzledOffsetSliceKernel(), fake, name="wd_sw128_slice_ok")
    compiled(out)
    assert out.tolist() == [42.0, -7.5]


def test_composed_layout_nonzero_offset_preserved(requires_blackwell):
    """ComposedLayout offsets must be retained in the view and counted in alias bounds."""
    fake = make_fake_compact_tensor(cutlass.Uint8, (8,), assumed_align=1)
    with pytest.raises(ProtocolError, match="8 B.*only 4 B"):
        compile_tvm_ffi(_ComposedOffsetKernel(root_elems=4, alias=True), fake, name="wd_cl_small_fail")
    out = torch.full((8,), 99, dtype=torch.uint8, device="cuda")
    compiled = compile_tvm_ffi(_ComposedOffsetKernel(root_elems=8, alias=True), fake, name="wd_cl_offset_ok")
    compiled(out)
    assert out.tolist() == [0, 0, 0, 0, 10, 11, 12, 13]


class _SubbyteAliasKernel(WarpSpecialized):
    """17 FP4 elements (68 bits -> 9 bytes) must not fit in an 8-byte root."""

    def __init__(self):
        self.smem_plan = SmemPlan()
        r = self.smem_plan.buffer("R", cutlass.Uint8, align=16)
        self.smem_plan.buffer("F", cutlass.Float4E2M1FN, align=1, overlaps=r)

    @role(warps=0, raw=True)
    @cute.jit
    def body(self, ctx, me: Local):
        pass

    @cute.kernel
    def kernel(self):
        self.begin_roles(layouts={"R": cute.make_layout((8,)), "F": cute.make_layout((17,))})
        self.run_roles(SimpleNamespace(), entry_sync=False)

    @cute.jit
    def __call__(self, stream):
        self.kernel().launch(grid=(1, 1, 1), block=(self.num_threads, 1, 1), stream=stream)


def test_subbyte_fp4_alias_rounds_up_bytes():
    """Sub-byte aliases round bit size up to whole bytes when checked against their root."""
    with pytest.raises(ProtocolError, match="9 B.*only 8 B"):
        compile_tvm_ffi(_SubbyteAliasKernel(), name="wd_fp4_ceil_fail")


class _BoolAliasKernel(WarpSpecialized):
    """Boolean alias over Uint8 root must preserve Boolean element_type."""

    def __init__(self):
        self.smem_plan = SmemPlan()
        r = self.smem_plan.buffer("R", cutlass.Uint8, align=16)
        self.smem_plan.buffer("B", cutlass.Boolean, align=1, overlaps=r)

    @role(warps=0, raw=True)
    @cute.jit
    def body(self, ctx, me: Local):
        if me.tid < 4:
            ctx.b[me.tid] = cutlass.Boolean((me.tid % 2) == 1)
        cute.arch.sync_warp()
        if me.tid < 4:
            ctx.out[me.tid] = cutlass.Uint8(1) if ctx.b[me.tid] else cutlass.Uint8(0)

    @cute.kernel
    def kernel(self, out):
        self.begin_roles(layouts={"R": cute.make_layout((4,)), "B": cute.make_layout((4,))})
        assert self.buffer("B").element_type is cutlass.Boolean
        self.run_roles(SimpleNamespace(out=out, b=self.buffer("B")), entry_sync=False)

    @cute.jit
    def __call__(self, out: cute.Tensor, stream):
        self.kernel(out).launch(grid=(1, 1, 1), block=(self.num_threads, 1, 1), stream=stream)


def test_boolean_alias_preserves_element_type(requires_blackwell):
    """Boolean SMEM aliases keep element_type=Boolean instead of degrading to Int8."""
    fake = make_fake_compact_tensor(cutlass.Uint8, (4,), assumed_align=1)
    out = torch.zeros(4, dtype=torch.uint8, device="cuda")
    compiled = compile_tvm_ffi(_BoolAliasKernel(), fake, name="wd_bool_alias_ok")
    compiled(out)
    assert out.tolist() == [0, 1, 0, 1]


class _OffsetParentAliasKernel(WarpSpecialized):
    """Alias over an offset root or an offset alias anchors at byte 0 of the root allocation."""

    def __init__(self, chained: bool):
        self.chained = chained
        self.smem_plan = SmemPlan()
        r = self.smem_plan.buffer("R", cutlass.Uint8, align=16)
        parent = self.smem_plan.buffer("A", cutlass.Uint8, align=1, overlaps=r) if chained else r
        self.smem_plan.buffer("C", cutlass.Uint8, align=1, overlaps=parent)
        self.smem_plan.buffer("N", cutlass.Uint8, align=1)

    @role(warps=0, raw=True)
    @cute.jit
    def body(self, ctx, me: Local):
        if me.tid < 8:
            ctx.n[me.tid] = cutlass.Uint8(99)
        cute.arch.sync_warp()
        if me.tid < 8:
            ctx.c[me.tid] = cutlass.Uint8(20 + me.tid)
        cute.arch.sync_warp()
        if me.tid == 0:
            ctx.meta[0] = cutlass.Int32(ctx.n.iterator.toint() - ctx.c.iterator.toint())
            ctx.meta[1] = cutlass.Int32(ctx.p.iterator.toint() - ctx.c.iterator.toint())
        if me.tid < 4:
            ctx.meta[2 + me.tid] = cutlass.Int32(ctx.p[me.tid])
        if me.tid < 8:
            ctx.meta[6 + me.tid] = cutlass.Int32(ctx.n[me.tid])

    @cute.kernel
    def kernel(self, meta):
        off4 = cute.make_composed_layout(cute.make_swizzle(0, 4, 3), 4, cute.make_layout((4,)))
        if cutlass.const_expr(self.chained):
            layouts = {"R": cute.make_layout((8,)), "A": off4, "C": cute.make_layout((8,)), "N": cute.make_layout((8,))}
            parent_name = "A"
        else:
            layouts = {"R": off4, "C": cute.make_layout((8,)), "N": cute.make_layout((8,))}
            parent_name = "R"
        self.begin_roles(layouts=layouts)
        self.run_roles(
            SimpleNamespace(meta=meta, p=self.buffer(parent_name), c=self.buffer("C"), n=self.buffer("N")),
            entry_sync=False,
        )

    @cute.jit
    def __call__(self, meta: cute.Tensor, stream):
        self.kernel(meta).launch(grid=(1, 1, 1), block=(self.num_threads, 1, 1), stream=stream)


@pytest.mark.parametrize("chained", [False, True])
def test_alias_of_offset_parent_anchors_at_root_byte_zero(requires_blackwell, chained):
    """Aliases over an offset root or chained through an offset alias start at root byte 0
    and never spill past root.nbytes into the next buffer."""
    fake = make_fake_compact_tensor(cutlass.Int32, (14,), assumed_align=4)
    meta = torch.zeros(14, dtype=torch.int32, device="cuda")
    compiled = compile_tvm_ffi(_OffsetParentAliasKernel(chained), fake, name=f"wd_offset_parent_{int(chained)}")
    compiled(meta)
    vals = meta.tolist()
    assert vals[0] >= 8  # N starts at or after byte 8 of root, so C[0..7] cannot overlap N
    assert vals[1] == 4  # offset-4 parent view starts 4 bytes past C (root byte 0)
    assert vals[2:6] == [24, 25, 26, 27]  # parent[0..3] aliases C[4..7]
    assert vals[6:14] == [99] * 8  # N untouched
