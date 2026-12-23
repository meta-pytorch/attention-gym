"""The IR check that keeps int64 Triton address arithmetic from multiplying in int32."""

import ast
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
import torch

triton = pytest.importorskip("triton")
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor

from attn_gym._backends.triton import utils
from attn_gym._backends.triton.utils import (
    bounded_launches,
    launch_addressed,
    offset_strides,
    ptr_offset,
    requires_int64_offsets,
)
from attn_gym.testing.triton_address_width import (
    forced_int64_offsets,
    linted_compiles,
    narrow_address_products,
)

ROWS, WIDTH = 8, 16
requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.fixture(autouse=True)
def _own_widths(monkeypatch):
    """These tests choose their widths, also in a ``--force-int64-offsets`` session."""
    monkeypatch.setattr(utils, "force_int64_offsets", False)


@pytest.mark.parametrize(
    "use",
    [
        "%p = tt.addptr %base, %product : !tt.ptr<i8>, i32",
        """
        %q = arith.divsi %product, %two : i32
        %p = tt.addptr %base, %q : !tt.ptr<i8>, i32
        """,
        """
        %r:2 = scf.if %flag -> (i32, i32) {
          scf.yield %two, %product : i32, i32
        } else {
          scf.yield %two, %two : i32, i32
        }
        %p = tt.addptr %base, %r#1 : !tt.ptr<i8>, i32
        """,
        """
        %r = scf.for %i = %start to %stop step %two iter_args(%carry = %product) -> (i32) {
          %p = tt.addptr %base, %carry : !tt.ptr<i8>, i32
          scf.yield %two : i32
        }
        """,
        """
        %r = scf.for %i = %start to %stop step %two iter_args(%carry = %two) -> (i32) {
          scf.yield %product : i32
        }
        %p = tt.addptr %base, %r : !tt.ptr<i8>, i32
        """,
        """
        %r = scf.for %i = %start to %stop step %two iter_args(%carry = %two) -> (i32) {
          %p = tt.addptr %base, %carry : !tt.ptr<i8>, i32
          scf.yield %product : i32
        }
        """,
        """
        cf.br ^bb1(%product : i32)
        ^bb1(%offset: i32):
          %p = tt.addptr %base, %offset : !tt.ptr<i8>, i32
        """,
    ],
    ids=[
        "direct",
        "division",
        "if-yield",
        "loop-initial-value",
        "loop-yield",
        "backedge",
        "branch",
    ],
)
def test_ir_reports_products_reaching_an_address(use):
    ttir = "%two = arith.constant 2 : i32\n%product = arith.muli %x, %two : i32\n" + use
    (finding,) = narrow_address_products(ttir)
    assert "%product = arith.muli" in finding


def test_ir_names_are_local_to_each_function_and_region():
    ttir = """
    tt.func @kernel(%base: !tt.ptr<i8>, %flag: i1, %x: i32) {
      %two = arith.constant 2 : i32
      %r = scf.if %flag -> (i32) {
        %product = arith.muli %x, %two : i32
        scf.yield %product : i32
      } else {
        %product = arith.constant 0 : i32
        scf.yield %product : i32
      }
      %p = tt.addptr %base, %r : !tt.ptr<i8>, i32
      tt.return
    }
    tt.func @other(%base: !tt.ptr<i8>) {
      %r = arith.constant 0 : i32
      %p = tt.addptr %base, %r : !tt.ptr<i8>, i32
      tt.return
    }
    """
    (finding,) = narrow_address_products(ttir)
    assert "%product = arith.muli" in finding


@pytest.mark.parametrize(
    ("index", "unsafe"),
    [
        ("arith.minsi %x, %two : i32", True),  # min(INT_MIN, 2) is still INT_MIN
        ("arith.andi %x, %minus_one : i32", True),
        ("arith.andi %x, %two : i32", False),
        ("arith.remsi %x, %two : i32", False),
        ("arith.select %flag, %minus_one, %two : i32", False),
    ],
)
def test_ir_requires_a_signed_range_proof(index, unsafe):
    ttir = f"""
    %two = arith.constant 2 : i32
    %minus_one = arith.constant -1 : i32
    %i = {index}
    %product = arith.muli %i, %two : i32
    %p = tt.addptr %base, %product : !tt.ptr<i8>, i32
    """
    assert bool(narrow_address_products(ttir)) == unsafe


@pytest.mark.parametrize(
    ("axis", "stride", "unsafe"),
    [("x", 2, True), ("y", 32769, False), ("z", 32769, False), ("z", 32770, True)],
)
def test_ir_proves_cuda_grid_y_and_z_bounds(axis, stride, unsafe):
    ttir = f"""
    %pid = tt.get_program_id {axis} : i32
    %stride = arith.constant {stride} : i32
    %offset = arith.muli %pid, %stride : i32
    %p = tt.addptr %base, %offset : !tt.ptr<i8>, i32
    """
    assert bool(narrow_address_products(ttir)) == unsafe
    assert narrow_address_products(ttir, backend="hip")  # do not assume CUDA's grid limits


@pytest.mark.parametrize(
    ("lower", "upper", "step", "unsafe"),
    [(-2, 2, 1, False), (-3, 2, 1, True), (0, 3, 1, True), (1, 2, 2**31 - 1, True)],
)
def test_ir_proves_constant_for_induction_range(lower, upper, step, unsafe):
    ttir = f"""
    %lower = arith.constant {lower} : i32
    %upper = arith.constant {upper} : i32
    %step = arith.constant {step} : i32
    %stride = arith.constant 1073741824 : i32
    scf.for %i = %lower to %upper step %step : i32 {{
      %offset = arith.muli %i, %stride : i32
      %p = tt.addptr %base, %offset : !tt.ptr<i8>, i32
    }}
    """
    assert bool(narrow_address_products(ttir)) == unsafe


def test_ir_proves_range_end_is_exclusive():
    ttir = """
    %i = tt.make_range {end = 2 : i32, start = 0 : i32} : tensor<2xi32>
    %scale = arith.constant dense<1073741824> : tensor<2xi32>
    %product = arith.muli %i, %scale : tensor<2xi32>
    %p = tt.addptr %base, %product : tensor<2x!tt.ptr<i8>>, tensor<2xi32>
    """
    assert not narrow_address_products(ttir)


def test_ir_does_not_treat_score_bits_as_rank_arithmetic():
    # A radix pass counts winning scores; the sign bit can be set without overflowing a rank.
    ttir = """
    %one = arith.constant dense<1> : tensor<32xi32>
    %trial = arith.shli %one, %bit : tensor<32xi32>
    %selected = arith.cmpi uge, %scores, %trial : tensor<32xi32>
    %count = arith.extui %selected : tensor<32xi1> to tensor<32xi32>
    %rank = "tt.scan"(%count) <{axis = 0 : i32, reverse = false}> ({
    ^bb0(%a: i32, %b: i32):
      %sum = arith.addi %a, %b : i32
      tt.scan.return %sum : i32
    }) : (tensor<32xi32>) -> tensor<32xi32>
    %p = tt.addptr %base, %rank : tensor<32x!tt.ptr<i8>>, tensor<32xi32>
    """
    assert not narrow_address_products(ttir)


@pytest.mark.parametrize(("cast", "unsafe"), [("extui", False), ("extsi", True)])
def test_ir_distinguishes_zero_and_sign_extended_predicates(cast, unsafe):
    ttir = f"""
    %flag = arith.cmpf olt, %x, %y : f32
    %i = arith.{cast} %flag : i1 to i32
    %min = arith.constant -2147483648 : i32
    %product = arith.muli %i, %min : i32
    %p = tt.addptr %base, %product : !tt.ptr<i8>, i32
    """
    assert bool(narrow_address_products(ttir)) == unsafe  # -1 * INT_MIN overflows; 1 * INT_MIN fits


@pytest.mark.parametrize(
    "summary",
    [
        'tt.extern_elementwise %word {symbol = "__nv_popc"} : (tensor<32xi32>) -> tensor<32xi32>',
        "tt.histogram %word : tensor<32xi32> -> tensor<32xi32>",
    ],
)
def test_ir_bounds_bit_and_bin_counts_not_their_input_values(summary):
    ttir = f"""
    %two = arith.constant dense<2> : tensor<32xi32>
    %word = arith.shli %two, %bit : tensor<32xi32>
    %count = {summary}
    %offset = arith.muli %count, %two : tensor<32xi32>
    %p = tt.addptr %base, %offset : tensor<32x!tt.ptr<i8>>, tensor<32xi32>
    """
    assert not narrow_address_products(ttir)


@pytest.mark.parametrize(("sign", "unsafe"), [(-1, False), (1, True)])
def test_ir_shift_respects_both_signed_endpoints(sign, unsafe):
    ttir = f"""
    %one = arith.constant {sign} : i32
    %shift = arith.constant 31 : i32
    %product = arith.shli %one, %shift : i32
    %p = tt.addptr %base, %product : !tt.ptr<i8>, i32
    """
    assert bool(narrow_address_products(ttir)) == unsafe


def test_ir_select_uses_the_value_type_not_the_tensor_condition_type():
    ttir = """
    %s = arith.select %flag, %x, %y : tensor<2xi1>, tensor<2xi32>
    %two = arith.constant dense<2> : tensor<2xi32>
    %product = arith.muli %s, %two : tensor<2xi32>
    %p = tt.addptr %base, %product : tensor<2x!tt.ptr<i8>>, tensor<2xi32>
    """
    assert narrow_address_products(ttir)


@triton.jit
def _row_sums(x, out, WIDTH: tl.constexpr, USE_INT64_OFFSETS: tl.constexpr):
    """The project idiom: strides typed once, so every index product has the address width."""
    strides = offset_strides((WIDTH, 1), USE_INT64_OFFSETS)
    row = tl.program_id(0)
    values = tl.load(x + ptr_offset((row, tl.arange(0, WIDTH)), strides))
    tl.store(out + row, tl.sum(values))


@triton.jit
def _row_sums_widened_late(x, out, WIDTH: tl.constexpr, USE_INT64_OFFSETS: tl.constexpr):
    row = tl.program_id(0)
    base = row * WIDTH
    if USE_INT64_OFFSETS:
        base = base.to(tl.int64)
    tl.store(out + row, tl.sum(tl.load(x + base + tl.arange(0, WIDTH))))


@triton.jit
def _row_sums_without_a_wide_path(x, out, WIDTH: tl.constexpr):
    row = tl.program_id(0)
    tl.store(out + row, tl.sum(tl.load(x + row * WIDTH + tl.arange(0, WIDTH))))


def _inputs():
    x = torch.arange(ROWS * WIDTH, device="cuda", dtype=torch.float32)
    return x, torch.empty(ROWS, device="cuda"), x.view(ROWS, WIDTH).sum(dim=1)


@requires_cuda
def test_typed_strides_pass_in_both_widths():
    x, out, expected = _inputs()
    with linted_compiles() as findings:
        launch_addressed(_row_sums[(ROWS,)], x, out, WIDTH=WIDTH)
        torch.testing.assert_close(out, expected)
    with forced_int64_offsets() as forced_findings:
        launch_addressed(_row_sums[(ROWS,)], x, out.zero_(), WIDTH=WIDTH)
        torch.testing.assert_close(out, expected)
    assert not findings and not forced_findings


@requires_cuda
def test_int32_specialization_of_a_flagged_kernel_is_not_checked():
    x, out, expected = _inputs()
    with linted_compiles() as findings:
        launch_addressed(_row_sums_widened_late[(ROWS,)], x, out, WIDTH=WIDTH)
    torch.testing.assert_close(out, expected)
    assert not findings


@requires_cuda
def test_product_widened_after_the_multiply_is_reported():
    x, out, _ = _inputs()
    with forced_int64_offsets() as findings, pytest.raises(AssertionError, match="arith.muli"):
        launch_addressed(_row_sums_widened_late[(ROWS,)], x, out, WIDTH=WIDTH)
    assert "test_triton_address_width.py" in findings["_row_sums_widened_late"][0]
    # The finding repeats on every launch, not only the one that compiled the kernel.
    with forced_int64_offsets(), pytest.raises(AssertionError, match="arith.muli"):
        launch_addressed(_row_sums_widened_late[(ROWS,)], x, out, WIDTH=WIDTH)


@requires_cuda
def test_kernel_without_a_wide_path_is_reported_at_any_width():
    x, out, _ = _inputs()
    with linted_compiles() as findings, pytest.raises(AssertionError, match="arith.muli"):
        _row_sums_without_a_wide_path[(ROWS,)](x, out, WIDTH=WIDTH)
    assert "_row_sums_without_a_wide_path" in findings


def test_every_tensor_argument_decides_the_width():
    """Extents come from shape metadata, so meta tensors stand in for large ones."""
    small = torch.empty(4, device="meta")
    broadcast = torch.empty(1, device="meta").expand(2**31 + 1)
    compact = torch.empty(2**31 + 1, device="meta")
    strided = torch.empty(2**32, device="meta")[:: 2**31]
    assert strided.shape == (2,) and not strided.is_contiguous()
    assert not requires_int64_offsets(small, None, 2**40, "name", broadcast, (4, 1), (small,))
    assert requires_int64_offsets(small, 3, compact)
    assert requires_int64_offsets(small, strided)
    # A bundle of tensors passed as one tuple argument, and a descriptor's base.
    assert requires_int64_offsets(small, (small, None, compact))
    descriptor = TensorDescriptor.__new__(TensorDescriptor)
    descriptor.base = compact
    assert requires_int64_offsets(small, descriptor)


def _is_width_kernel(node: ast.FunctionDef) -> bool:
    return any(arg.arg == "USE_INT64_OFFSETS" for arg in node.args.args) and any(
        ast.unparse(d.func if isinstance(d, ast.Call) else d) == "triton.jit" for d in node.decorator_list
    )


def _walk_with_function(
    node: ast.AST, owner: ast.FunctionDef | None = None
) -> Iterator[tuple[ast.AST, ast.FunctionDef | None]]:
    if isinstance(node, ast.FunctionDef):
        owner = node
    yield node, owner
    for child in ast.iter_child_nodes(node):
        yield from _walk_with_function(child, owner)


def test_launch_sites_leave_the_width_to_launch_addressed():
    """No launch names USE_INT64_OFFSETS or computes it from a hand-picked tensor list.

    A kernel may forward its own constexpr to a helper kernel; everything else goes through
    ``launch_addressed``, whose decision covers every tensor argument.
    """
    import attn_gym

    package = Path(attn_gym.__file__).parent
    kernel_names = set()
    direct_launches = []
    offenders = []
    for path in sorted(package.rglob("*.py")):
        tree = ast.parse(path.read_text())
        width_kernels = {
            node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and _is_width_kernel(node)
        }
        kernel_names.update(kernel.name for kernel in width_kernels)
        relative = path.relative_to(package.parent)
        imported = {
            alias.asname: alias.name
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom)
            for alias in node.names
            if alias.asname
        }
        for node, owner in _walk_with_function(tree):
            if not isinstance(node, ast.Call | ast.Dict):
                continue
            where = f"{relative}:{node.lineno}"
            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Subscript):
                    target = node.func.value
                    if isinstance(target, ast.Name | ast.Attribute):
                        name = target.id if isinstance(target, ast.Name) else target.attr
                        direct_launches.append((where, imported.get(name, name)))
                if (
                    path == package / "_backends" / "triton" / "utils.py"
                    and owner is not None
                    and owner.name == "launch_addressed"
                ):
                    continue
                for keyword in node.keywords:
                    forwarded = (
                        owner in width_kernels
                        and isinstance(keyword.value, ast.Name)
                        and keyword.value.id == "USE_INT64_OFFSETS"
                    )
                    if keyword.arg == "USE_INT64_OFFSETS" and not forwarded:
                        offenders.append(f"{where} passes USE_INT64_OFFSETS at a launch")
            elif isinstance(node, ast.Dict):
                for key in node.keys:
                    if isinstance(key, ast.Constant) and key.value == "USE_INT64_OFFSETS":
                        offenders.append(f"{where} computes USE_INT64_OFFSETS in a dict")
    offenders.extend(
        f"{where} launches {name} without launch_addressed" for where, name in direct_launches if name in kernel_names
    )
    assert not offenders, "\n".join(offenders)


def _launched_width(*args, **kwargs) -> bool:
    chosen = []
    launch_addressed(lambda *_args, USE_INT64_OFFSETS: chosen.append(USE_INT64_OFFSETS), *args, **kwargs)
    return chosen[0]


SMALL = torch.empty(4, device="meta")
LARGE = torch.empty(2**31, dtype=torch.int8, device="meta")


@pytest.mark.parametrize("elements, operands", [(2**31, (SMALL, None)), (4, (SMALL, LARGE))])
def test_a_block_past_int32_leaves_the_width_to_each_launch(elements, operands):
    with bounded_launches(elements, *operands):
        assert not _launched_width(SMALL)
        assert _launched_width(LARGE)


def test_a_fitting_block_skips_the_launch_check(monkeypatch):
    with bounded_launches(2**31 - 1, SMALL):
        monkeypatch.setattr(utils, "requires_int64_offsets", lambda *_args: pytest.fail("read the launch's tensors"))
        assert not _launched_width(SMALL)
        assert _launched_width(SMALL, int64_offsets=True)
        monkeypatch.setattr(utils, "force_int64_offsets", True)
        assert _launched_width(SMALL)


def test_a_nested_block_restores_the_outer_one_after_an_error():
    with bounded_launches(4):
        with pytest.raises(RuntimeError), bounded_launches(2**31):
            assert _launched_width(LARGE)
            raise RuntimeError
        # The outer bound is active again, so the check that covers every test rejects the launch.
        with pytest.raises(AssertionError, match="more than the 4 its"):
            _launched_width(LARGE)
    assert _launched_width(LARGE)


def test_a_block_covers_only_its_thread():
    with bounded_launches(4), ThreadPoolExecutor(1) as pool:
        assert pool.submit(_launched_width, LARGE).result()


@pytest.mark.parametrize("forced", [False, True])
def test_bound_check_reports_a_workspace_larger_than_the_bound(forced, monkeypatch):
    monkeypatch.setattr(utils, "force_int64_offsets", forced)
    operand, workspace = torch.empty(64, device="meta"), torch.empty(4, 4, device="meta")
    with bounded_launches(16, operand):
        assert _launched_width(operand.view(8, 8), workspace) is forced
    # A larger operand does not hide the workspace.
    with bounded_launches(8, operand), pytest.raises(AssertionError, match="addresses 16 elements"):
        _launched_width(operand, (workspace,))


@requires_cuda
@pytest.mark.parametrize("family", ["gdn", "kda"])
@pytest.mark.parametrize(
    "offsets, omitted",
    [
        pytest.param([0, 65], "chunks", id="more-chunks-than-sequences"),
        pytest.param([0] * 8 + [4], "sequences", id="more-sequences-than-tokens"),
    ],
)
def test_fused_bound_covers_the_states_of_both_passes(family, offsets, omitted, monkeypatch):
    """Leaving either kind of state out of the bound must fail here, forward and backward."""
    from attn_gym import linear
    from attn_gym.linear.gdn.impl import chunk as gdn_chunk
    from attn_gym.linear.kda.impl import chunk as kda_chunk

    tokens, sequences, heads = offsets[-1], len(offsets) - 1, 2
    q, k, v = torch.randn(3, 1, tokens, heads, 128, device="cuda", dtype=torch.bfloat16)
    gate = torch.full((1, tokens, heads, 128) if family == "kda" else (1, tokens, heads), -0.01, device="cuda")
    beta = torch.full((1, tokens, heads), 0.5, device="cuda")
    state = torch.zeros(sequences, heads, 128, 128, device="cuda")
    inputs = [tensor.requires_grad_() for tensor in (q, k, v, gate, beta, state)]

    def forward():
        return getattr(linear, f"chunk_{family}")(
            *inputs[:5],
            cu_seqlens=torch.tensor(offsets, device="cuda", dtype=torch.int32),
            initial_state=state,
            output_final_state=True,
            kernel_options={"backend": "fused", "autotune": False},
        )[0].sum()

    torch.autograd.grad(forward(), inputs)
    loss = forward()

    def without_a_term(q, v, metadata):
        states = metadata.cu_seqlens.shape[0] - 1 if omitted == "chunks" else metadata.capacity
        return states * v.shape[2] * q.shape[3] * v.shape[3]

    module = gdn_chunk if family == "gdn" else kda_chunk
    monkeypatch.setattr(module, "chunk_workspace_elements", without_a_term)
    with pytest.raises(AssertionError, match="bounded_launches block declares"):
        forward()
    with pytest.raises(AssertionError, match="bounded_launches block declares"):
        torch.autograd.grad(loss, inputs)
