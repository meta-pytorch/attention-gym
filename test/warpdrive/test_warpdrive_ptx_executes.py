"""``check_executes``: whether an instruction executes on every path, for chosen threads.

Exercised on hand-written PTX. A required instruction counts only where it surely runs: a guard
that turns it off for a thread, or a branch around it on data, leaves a path without it, while
guards and branches on the thread index, the CTA index and given parameters are decided.
"""

import pytest

from attn_gym.warpdrive.ptx_check import check_executes, global_async_read, global_bulk_copy

WAIT = "\tgriddepcontrol.wait;"
FENCE = "\tfence.proxy.async.global;"
LOAD = "\tcp.async.bulk.tensor.1d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%r4], [%rd1, {%r6}], [%r8];"
# The warp index as CuTeDSL computes it, and the lane.
WARP = "\tmov.u32 %r1, %tid.x;\n\tshr.u32 %r2, %r1, 5;\n\tshfl.sync.idx.b32 %r3, %r2, 0, 31, -1;"
LANE = "\tmov.u32 %r5, %laneid;"
CTA = "\tmov.u32 %r7, %ctaid.x;"
PARAM = "\tld.param.u32 %r9, [k_param_1];"
DATA = "\tld.global.u32 %r6, [%rd1];"  # a value no thread index decides


def _kernel(*lines: str) -> str:
    registers = "\t.reg .b32 %r<16>;\n\t.reg .b64 %rd<4>;\n\t.reg .pred %p<9>;"
    body = "\n".join((registers, WARP, LANE, CTA, PARAM, DATA, *lines, "\tret;"))
    return (
        f".visible .entry k(\n\t.param .u64 k_param_0,\n\t.param .u32 k_param_1\n)\n.reqntid 64, 1, 1\n{{\n{body}\n}}\n"
    )


def _when(register: str, value: int, n: int, *lines: str) -> list[str]:
    """``lines`` run where ``register`` equals ``value``, as the kernel's ``n``-th such block."""
    return [f"\tsetp.eq.b32 %p{n}, {register}, {value};", f"\t@!%p{n} bra $L_{n};", *lines, f"$L_{n}:"]


def _missing(ptx: str, required=r"fence\.proxy\.async\.global", end=r"cp\.async\.bulk\.tensor", **kwargs) -> list:
    return [(f.text.split()[0], f.thread) for f in check_executes(ptx, required, end=end, **kwargs)]


def test_required_on_every_path():
    assert _missing(_kernel(FENCE, LOAD)) == []
    assert _missing(_kernel(LOAD, FENCE)) == [
        ("cp.async.bulk.tensor.1d.shared::cta.global.tile.mbarrier::complete_tx::bytes", 0)
    ]


@pytest.mark.parametrize(
    "lines",
    [
        ["\t@%p8 " + FENCE.strip(), LOAD],  # an undecided guard: it may not run
        ["\tsetp.eq.b32 %p1, %r6, 7;", "\t@%p1 bra $L_skip;", FENCE, "$L_skip:", LOAD],  # a branch on data
        [*_when("%r5", 0, 1, FENCE), LOAD],  # lane 0 only fences
        [*_when("%r7", 1, 1, FENCE), LOAD],  # CTA 1 only fences
    ],
    ids=["guarded", "branch-on-data", "lane-0-only", "other-cta"],
)
def test_path_without_required(lines):
    assert _missing(_kernel(*lines), ctaid=0) != []


def test_decided_by_thread_cta_and_param():
    # Only warp 1 loads; warp 0's lack of a fence does not matter.
    ptx = _kernel(*_when("%r3", 1, 1, FENCE, LOAD))
    assert _missing(ptx) == []
    # The fence runs in CTA 0 only: CTA 0 passes, CTA 1 does not.
    ptx = _kernel(*_when("%r7", 0, 1, FENCE), LOAD)
    assert _missing(ptx, ctaid=0) == []
    assert _missing(ptx, ctaid=1) != []
    # The wait runs when the last parameter is 0, before exit.
    ptx = _kernel(*_when("%r9", 0, 1, WAIT))
    assert _missing(ptx, r"griddepcontrol\.wait", r"ret", params={-1: 0}) == []
    assert _missing(ptx, r"griddepcontrol\.wait", r"ret", params={-1: 1}) == [("ret", 0)]
    assert _missing(ptx, r"griddepcontrol\.wait", r"ret") == [("ret", 0)]  # undecided


def test_threads_and_start():
    # Only lane 3 of warp 1 waits: thread 35 passes, thread 36 does not.
    ptx = _kernel(*_when("%r1", 35, 1, WAIT))
    assert _missing(ptx, r"griddepcontrol\.wait", r"ret", threads=[35]) == []
    assert _missing(ptx, r"griddepcontrol\.wait", r"ret", threads=[35, 36]) == [("ret", 36)]
    # A fence before the start does not count after it.
    ptx = _kernel(FENCE, WAIT, LOAD)
    assert _missing(ptx, start=r"griddepcontrol\.wait") != []
    assert _missing(_kernel(WAIT, FENCE, LOAD), start=r"griddepcontrol\.wait") == []


def test_register_reused_later():
    # The CTA index's register becomes a loop counter after the fence: the fence stays decided
    # on the path before the loop, and CTA 1 still misses it.
    loop = ["$L_loop:", "\tadd.s32 %r7, %r7, 1;", "\tsetp.lt.s32 %p2, %r7, 4;", "\t@%p2 bra $L_loop;"]
    ptx = _kernel(*_when("%r7", 0, 1, FENCE), LOAD, *loop)
    assert _missing(ptx, ctaid=0) == []
    assert _missing(ptx, ctaid=1) != []


@pytest.mark.parametrize(
    "inner",
    ["\t.reg .pred %p1;", "\t.reg .pred %p<2>;", "\t.reg .align 4 .pred %p1;", ""],
    ids=["shadowed", "range", "aligned", "outer"],
)
def test_registers_resolve_by_scope(inner):
    # A block that declares its own %p1 leaves the outer one false, so no thread fences.
    lines = ["\tmov.pred %p1, 0;", "\t{", inner, "\tmov.pred %p1, 1;", "\t}", "\t@%p1 " + FENCE.strip(), LOAD]
    assert (_missing(_kernel(*lines)) != []) == bool(inner)


@pytest.mark.parametrize(
    "declaration, fences",
    [("", True), ("\t.reg .b32 %ctaid;", False), ("\t.reg .v4 .b32 %tid;", False)],
    ids=["hardware", "declared-ctaid", "declared-tid"],
)
def test_declared_special_register_names_are_not_the_hardware_ones(declaration, fences):
    # The fence runs in CTA 0 and lane 0 of each warp; a variable declared with the name holds
    # neither index, so the guards are undecided.
    lines = ["	{", declaration, "	mov.u32 %r10, %ctaid.x;", "	mov.u32 %r11, %tid.x;", "	}"]
    lines += [*_when("%r10", 0, 1, *_when("%r11", 0, 2, FENCE)), LOAD]
    assert (_missing(_kernel(*lines), ctaid=0, threads=[0]) == []) == fences


def test_empty_kernel_returns():
    # The implicit return of an empty body is reached without the fence, and the threads must
    # still lie in the block.
    ptx = ".visible .entry k() .reqntid 64, 1, 1 { }"
    assert [(f.text, f.thread) for f in check_executes(ptx, "fence", end="ret")] == [("ret", 0)]
    with pytest.raises(ValueError, match="block"):
        check_executes(ptx, "fence", end="ret", threads=[64])


def test_register_spellings():
    # As ptxas reads them, %p01 is %p1 of the range %p<9>.
    lines = ["\tmov.pred %p1, 1;", "\tmov.pred %p01, 0;", "\t@%p1 " + FENCE.strip(), LOAD]
    assert _missing(_kernel(*lines)) != []
    # An inner %p1 is not an outer register whatever its name, here a former renaming.
    inner = ["\t{", "\t.reg .pred %p1;", "\tmov.pred %p1, 1;", "\t}"]
    lines = ["\t.reg .pred %p1$$1;", "\tmov.pred %p1$$1, 0;", *inner, "\tmov.pred %p1, %p1$$1;"]
    assert _missing(_kernel(*lines, "\t@%p1 " + FENCE.strip(), LOAD)) != []


@pytest.mark.parametrize("declaration", ["\t.reg .b32 %t = 1;", "\t.reg %t;", "\t.maxnreg 32;"])
def test_unparsed_declaration_raises(declaration):
    with pytest.raises(ValueError, match="unsupported directive"):
        _missing(_kernel("\t{", declaration, "\t}", FENCE, LOAD))


@pytest.mark.parametrize("exit", ["$L_a: { ret; }", "$L_a: $L_b: ret;"], ids=["block", "two-labels"])
def test_labels_end_before_their_statement(exit):
    # The return after the labels runs before any fence.
    assert _missing(_kernel(exit, "\tmov.u32 %r10, 0;", FENCE), end=r"ret") == [("ret", 0)]


@pytest.mark.parametrize("guard, fences", [("@%p1", True), ("@!%p1", False)])
def test_a_predicate_constant_is_true_when_nonzero(guard, fences):
    lines = ["\tmov.pred %p1, 2;", f"\t{guard} {FENCE.strip()}", LOAD]
    assert (_missing(_kernel(*lines)) == []) == fences


@pytest.mark.parametrize(
    "load, value, fences",
    [("ld.param.s16", -1, False), ("ld.param.u16", -1, True), ("ld.param.s16", 5, True)],
)
def test_narrow_parameter_extends_by_its_type(load, value, fences):
    # PTX sign-extends a signed load into the wider register and zero-extends an unsigned one.
    lines = [f"\t{load} %r10, [k_param_1];", "\tsetp.ge.s32 %p1, %r10, 0;", "\t@%p1 " + FENCE.strip(), LOAD]
    assert (_missing(_kernel(*lines), params={-1: value}) == []) == fences


def test_threads_apply_to_every_kernel():
    module = _kernel(FENCE, LOAD) + _kernel(LOAD).replace(".entry k(", ".entry k2(")
    assert [f.kernel for f in check_executes(module, "fence", end="cp", threads=iter([0]))] == ["k2"]
    for outside in ([64], [-1], []):
        with pytest.raises(ValueError, match="block|tid|no threads"):
            check_executes(module, "fence", end="cp", threads=outside)
    # A block of more than one dimension still bounds %tid.x.
    with pytest.raises(ValueError, match="block"):
        check_executes(module.replace(".reqntid 64, 1, 1", ".reqntid 32, 2, 1"), "fence", end="cp", threads=[32])


# Parameters a check does not read keep their slots: index 1 is which, not mode.
SIGNATURE = ".param .align 8 .b8 bytes[0x8], .param .u32 which, .param .u32 mode"
MODE_GUARD = ["\tld.param.u32 %r10, [mode];", "\tsetp.eq.u32 %p1, %r10, 0;", "\t@%p1 " + FENCE.strip(), LOAD]


def test_parameters_keep_their_slots():
    ptx = _kernel(*MODE_GUARD).replace("\t.param .u64 k_param_0,\n\t.param .u32 k_param_1", SIGNATURE)
    assert _missing(ptx, params={1: 0}) != []  # mode stays unknown
    assert _missing(ptx, params={2: 0}) == []
    for slot in (0, 3):  # an array, and no parameter
        with pytest.raises(ValueError, match="parameter"):
            _missing(ptx, params={slot: 0})
    with pytest.raises(ValueError, match="parameter"):  # a load wider than the parameter
        _missing(ptx.replace("ld.param.u32 %r10, [mode]", "ld.param.u64 %rd2, [mode]"), params={2: 0})


@pytest.mark.parametrize(
    "text, copy, read",
    [
        (LOAD.strip(), True, True),
        ("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%r4], [%rd1], 16, [%r8];", True, True),
        ("cp.async.bulk.global.shared::cta.bulk_group [%rd1], [%r4], 16;", False, False),  # reads shared memory
        ("cp.async.bulk.prefetch.L2.global [%rd1], 16;", False, True),
        ("cp.async.bulk.prefetch.tensor.1d.L2.global.tile [%rd1, {%r6}];", False, True),
        ("prefetch.global.L2 [%rd1];", False, False),
    ],
    ids=["tma-load", "bulk-load", "tma-store", "bulk-prefetch", "tensor-prefetch", "prefetch"],
)
def test_global_reads_through_the_async_proxy(text, copy, read):
    """A bulk prefetch reads global memory through the async proxy, so the fence queries count it
    (``global_async_read``), but it is no copy, so copy completion does not (``global_bulk_copy``)."""
    assert (global_bulk_copy(text), global_async_read(text)) == (copy, read)
    end = global_async_read if read else global_bulk_copy
    assert len(_missing(_kernel("\t" + text), end=end)) == int(read or copy)


def test_bulk_prefetch_needs_a_global_source():
    with pytest.raises(ValueError, match="unrecognized bulk prefetch"):
        global_async_read("cp.async.bulk.prefetch.L2 [%rd1], 16;")
