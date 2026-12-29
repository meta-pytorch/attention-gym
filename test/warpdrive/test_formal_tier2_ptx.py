"""The syntax that ``wdcheck`` reads: all of the text is in the tree, and what the grammar does not know is refused.

CPU only. The fixture and the helpers are those of ``test_formal_tier2.py``.
"""

import re

import pytest

pytest.importorskip("cutlass.cute")

from test_formal_tier2 import (
    FENCE,
    FIXTURES,
    REQNTID,
    SHMEM,
    before,
    declare,
    kernel,
    pytestmark,
    refuses,
    swap,
    wdcheck,
)

__all__ = ["kernel", "pytestmark"]
INIT = r"fence\.mbarrier_init"


@pytest.mark.parametrize("path", sorted(FIXTURES.glob("reuse-*.ptx")), ids=lambda path: path.stem)
def test_tree_holds_each_fixture(kernel, tmp_path, path):
    """Exit status 2 would mean that the grammar or the comparison of the tree with the text failed."""
    result = wdcheck(tmp_path, path.read_text(), kernel("second")[1])
    assert result.returncode in (0, 1) and not result.stderr, result.stderr


def test_tree_holds_gemm(kernel, tmp_path):
    result = wdcheck(tmp_path, *kernel("gemm"))
    assert result.returncode in (0, 1) and not result.stderr, result.stderr


LAYOUTS = {
    "statement_on_two_lines": swap(FENCE, "\tfence.proxy.async.shared::cta // why\n;\n"),
    "guard_on_its_own_line": lambda ptx: re.sub(r"\t@(%p\d+) bra", r"\t@ \1\n\tbra", ptx),
    "blanks_in_operands": lambda ptx: re.sub(r"\[(%r\d+)\+(\d+)\]", r"[ \1 + \2 ]", ptx),
    "no_blanks": lambda ptx: ptx.replace(", ", ","),
    "one_line_block": swap(FENCE, "\t{" + FENCE.strip() + "}\n"),
    "carriage_returns": lambda ptx: ptx.replace("\n", "\r\n"),
    # ptxas ends a comment at a line feed only.
    "comment_with_other_line_breaks": swap(FENCE, FENCE + "\t// \\ \r \v \f \u2028 ret;\n"),
}


@pytest.mark.parametrize("layout", LAYOUTS)
def test_layout_changes_nothing(kernel, tmp_path, layout):
    ptx, cert = kernel("second")
    edited = LAYOUTS[layout](ptx)
    assert edited != ptx
    result = wdcheck(tmp_path, edited, cert)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "1 verified, 0 refused, 0 uncovered" in result.stdout


READ, OPCODE = "cannot read", "cannot tell the opcode from the operands"
REFUSED = {
    "empty_operand": ("add.s32 %r3,, %r3, 8;", READ),
    "trailing_comma": ("add.s32 %r3, %r3, 8,;", READ),
    "empty_statement": ("add.s32 %r3, %r3, 8;;", READ),
    "no_comma": ("add.s32 %r3 %r3, 8;", READ),
    "no_semicolon": ("add.s32 %r3, %r3, 8", READ),
    "split_sign": ("add.s32 %r3, %r3, - 8;", READ),
    "sum": ("add.s32 %r3, %r3, 4+4;", READ),
    "parentheses": ("add.s32 %r3, %r3, (8);", READ),
    "arguments_of_no_call": ("add.s32 (%r3), %r3, 8;", READ),
    "empty_arguments": ("call.uni foo, ();", READ),
    "open_arguments": ("call.uni foo, (%r3;", READ),
    "arguments_in_braces": ("call.uni foo, {%r3);", READ),
    "nested_arguments": ("call.uni foo, ((%r3));", READ),
    "two_call_variables": ("{ .param .b32 a, b; }", READ),
    "statement_behind_call_variable": (".param .b32 a; add.s32 %r3, %r3, 8;", READ),
    "difference_in_address": ("ld.shared.b32 %r3, [%r3-8];", READ),
    "open_bracket": ("ld.shared.b32 %r3, [%r3;", READ),
    "semicolon_in_braces": ("mov.b64 {%r3; %r3}, %rd1;", READ),
    "statement_behind_label": ("HERE: add.s32 %r3, %r3, 8;", READ),
    "label_in_statement": ("add.s32 %r3, HERE: %r3, 8;", READ),
    "statement_behind_block": ("{ add.s32 %r3, %r3, 8; } add.s32 %r3, %r3, 8;", READ),
    "statement_behind_loc": (".loc 1 2 3 add.s32 %r3, %r3, 8;", READ),
    "block_behind_statement": ("add.s32 %r3, %r3, 8; { add.s32 %r3, %r3, 8; }", READ),
    "guarded_block": ("@%p1 { add.s32 %r3, %r3, 8; }", READ),
    "guarded_label": ("@%p1 HERE:", READ),
    "two_guards": ("@%p1 @%p1 add.s32 %r3, %r3, 8;", READ),
    "two_strings": ('.pragma "a", "b";', READ),
    "malformed_drain_tag": ("{ .reg .b64 %warpdrive_tmem_drain_x; }", "a nested block may not declare"),
    "names_without_comma": ("{ .reg .b32 a b; }", READ),
    "form_feed_behind_guard": ("@%p1\fadd.s32 %r3, %r3, 8;", READ),
    "form_feed_in_declaration": ("{ .reg .b32\fa; }", READ),
    "two_types": ("{ .reg .b32.b64 a; }", READ),
    "directive_as_operand": ("add.s32 %r3, .align, 8;", READ),
    "blank_before_colons": ("mbarrier.init.shared ::cta.b64 [%r3], 1;", OPCODE),
    "blank_behind_colons": ("mbarrier.init.shared:: cta.b64 [%r3], 1;", OPCODE),
    "blank_behind_dot": ("add. s32 %r3, %r3, 8;", OPCODE),
    "no_break_space": ("add.s32\u00a0%r3, %r3, 8;", READ),
    "wide_semicolon": ("add.s32 %r3, %r3, 8\uff1b", READ),
    "letter_outside_ascii": ("add.s32 %r3, %r3\u0663, 8;", READ),
    "preprocessor": ("#define add sub", READ),
    "backslash": ("add.s32 %r3, \\\n%r3, 8;", READ),
    "half_a_comment": ("/ add.s32 %r3, %r3, 8;", READ),
    "block_comment_in_comment": ("// /*", "block comments"),
    # ptxas stops there.
    "nul": ("// \0", "a NUL character"),
}


@pytest.mark.parametrize("mutant", REFUSED)
def test_unknown_syntax_is_an_error(kernel, tmp_path, mutant):
    line, why = REFUSED[mutant]
    ptx, cert = kernel("second")
    result = wdcheck(tmp_path, before(INIT, line)(ptx), cert)
    assert result.returncode == 2, result.stdout + result.stderr
    assert why in result.stderr


HEADER = {
    "glued_directive": swap(REQNTID, ".reqntid 64, 1, 1.maxntid 64\n"),
    "octal_lanes": swap(REQNTID, ".reqntid 0100, 1, 1\n"),
    "two_dimensions": swap(REQNTID, ".reqntid 32, 2, 1\n"),
    "reqntid_ahead_of_entry": lambda ptx: swap(SHMEM, SHMEM + REQNTID)(swap(REQNTID, "")(ptx)),
    "aligned_otherwise": swap(".align 1024", ".align 16"),
    "sized_window": swap("__dynamic_shmem__0[];", "__dynamic_shmem__0[4096];"),
    "form_feed": swap(REQNTID, REQNTID + "\f"),
    "text_behind_entry": lambda ptx: ptx + '.pragma "nounroll";\n',
    "second_body": lambda ptx: ptx + "{\nret;\n}\n",
    "unclosed_entry": lambda ptx: ptx.rstrip().removesuffix("}"),
    "unclosed_block": before(INIT, "{"),
    "half_a_statement": lambda ptx: ptx.rstrip().removesuffix("}") + "add.s32 %r3",
}


@pytest.mark.parametrize("mutant", HEADER)
def test_module_is_read_whole(kernel, tmp_path, mutant):
    ptx, cert = kernel("second")
    result = wdcheck(tmp_path, HEADER[mutant](ptx), cert)
    assert result.returncode == 2 and result.stderr, result.stdout + result.stderr


def test_unread_literal_of_mma(kernel, tmp_path):
    """0X8000 makes an operand MN-major for ptxas. Such a literal is not a register, of which wdcheck may assume otherwise."""
    ptx, cert = kernel("gemm")
    ptx, count = re.subn(r"(\ttcgen05\.mma\.\S+\s+\[%r\d+\], %rd\d+, %rd\d+, )%r\d+", r"\g<1>0X8000", ptx)
    assert count
    refuses(wdcheck(tmp_path, ptx, cert), ptx, "ab", "tcgen05.mma", "unmodeled instruction tcgen05.mma")


BAR_SYNC = "\tbar.sync \t0;\n"
FIRST_INIT = r"mov\.u32 \t%r3, %laneid"
WHOLE_CTA = [
    "bar.sync 0;",
    "bar.sync 0x0;",
    "bar.cta.sync 0x0;",
    "barrier.sync 0x0;",
    "barrier.cta.sync 0;",
    "barrier.sync.aligned 0;",
    "barrier.cta.sync.aligned 0;",
]


@pytest.mark.parametrize("sync", WHOLE_CTA)
def test_barrier_zero_by_value(kernel, tmp_path, sync):
    ptx, cert = kernel("second")
    result = wdcheck(tmp_path, swap(BAR_SYNC, f"\t{sync}\n")(ptx), cert)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("sync", WHOLE_CTA)
def test_barrier_zero_ahead_of_init(kernel, tmp_path, sync):
    """Warp 0 waits once more, ahead of its inits: warp 1 passes its own barrier with that and finds no mbarriers."""
    ptx, cert = kernel("second")
    ptx = before(FIRST_INIT, sync)(ptx)
    why = "initializes an mbarrier twice or after bar.sync"
    refuses(wdcheck(tmp_path, ptx, cert), ptx, "tiles", "mbarrier.init", why)


OTHER_BARRIERS = [
    "bar.sync 1;",
    "bar.sync 0xf, 64;",
    "bar.cta.sync 2;",
    "barrier.sync 2, 32;",
    "barrier.cta.sync 3;",
    "barrier.sync.aligned 4;",
    "barrier.cta.sync.aligned 15;",
]


@pytest.mark.parametrize("sync", OTHER_BARRIERS)
def test_other_barriers_make_nobody_wait(kernel, tmp_path, sync):
    ptx, cert = kernel("second")
    result = wdcheck(tmp_path, before(FIRST_INIT, sync)(ptx), cert)
    assert result.returncode == 0, result.stdout + result.stderr
    ptx = swap(BAR_SYNC, f"\t{sync}\n")(ptx)
    refuses(wdcheck(tmp_path, ptx, cert), ptx, "tiles", "expect_tx", "arms before bar.sync")


UNKNOWN_BARRIERS = {
    "bar.sync %r16;": "bar.sync with an operand that is no literal",
    "barrier.sync %r16, 64;": "computed barrier 0 is not in 1..15",
    "bar.sync 1, %r16;": "bar.sync with an operand that is no literal",
    "bar.sync 0, 64;": "bar.sync on barrier 0 with a thread count",
    "barrier.cta.sync.aligned 0x0, 64;": "barrier.cta.sync.aligned on barrier 0 with a thread count",
    "bar.sync 16;": "bar.sync on barrier 16, and there are 16",
    "barrier.sync.aligned -1;": "barrier.sync.aligned on barrier 4294967295, and there are 16",
    "bar.sync 1, 5;": "bar.sync on barrier 1 for 5 threads",
}


@pytest.mark.parametrize("sync", UNKNOWN_BARRIERS)
def test_unknown_barrier(kernel, tmp_path, sync):
    """Each may be barrier 0, or is undefined."""
    ptx, cert = kernel("second")
    ptx = before(FIRST_INIT, "mov.b32 %r16, 0;", sync)(ptx)
    refuses(wdcheck(tmp_path, ptx, cert), ptx, "tiles", sync, UNKNOWN_BARRIERS[sync])


@pytest.mark.parametrize("multicast", ["", "::16b", "::32b"])
def test_multicast_copy(kernel, tmp_path, multicast):
    ptx, cert = kernel("second")
    ptx = swap("complete_tx::bytes.L2", f"complete_tx::bytes.multicast::cluster{multicast}.L2")(ptx)
    why = "unmodeled instruction cp.async.bulk.tensor.2d.shared::cta"
    refuses(wdcheck(tmp_path, ptx, cert), ptx, "tiles", "multicast::cluster", why)


DECLARATIONS = {
    "extern": ".extern .func foo();",
    "plain": ".func foo();",
    "parameters": ".extern .func foo(.param .b64 a, .param .align 8 .b8 b[16]);",
    "result": ".extern .func (.param .b32 r) foo(.param .b64 a);",
    "noreturn": ".extern .func foo(.param .b64 a) .noreturn;",
    "as_nvvm_prints_it": ".extern .func foo\n(\n\t.param .b64 foo_param_0,\n\t.param .b32 foo_param_1\n)\n;",
    "two": ".func foo();\n.extern .func bar();",
    "string": ".global .align 1 .b8 text[3] = {104, 105, 0};",
}


@pytest.mark.parametrize("name", DECLARATIONS)
def test_declaration_changes_nothing(kernel, tmp_path, name):
    ptx, cert = kernel("second")
    result = wdcheck(tmp_path, declare(DECLARATIONS[name])(ptx), cert)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "1 verified, 0 refused, 0 uncovered" in result.stdout


DEFINED, NAME = "functions are not modeled", "takes the name of a register or of the SMEM window"
NO_DECLARATION = {
    "definition": (".func foo() { ret; }", DEFINED),
    "extern_definition": (".extern .func foo()\n{\nret;\n}", DEFINED),
    "definition_behind_prototype": (".func foo();\n.func foo()\n{\nret;\n}", DEFINED),
    "definition_on_the_line_of_a_prototype": (".func foo(); .func foo() { ret; }", DEFINED),
    "definition_with_result": (".func (.param .b32 r) foo(.param .b32 a) { ret; }", DEFINED),
    # The entry's body would be the function's.
    "no_semicolon": (".extern .func foo()", DEFINED),
    "visible": (".visible .func foo();", READ),
    "weak": (".weak .func foo();", READ),
    "no_parameters": (".extern .func foo;", READ),
    "two_results": (".func (.param .b32 a, .param .b32 b) foo();", READ),
    "no_result": (".func () foo();", READ),
    "register_parameter": (".func foo(.reg .b32 a);", READ),
    "unknown_attribute": (".func foo() .abi_preserve 4;", READ),
    "statement_behind_semicolon": (".func foo(); ret;", READ),
    "function_named_window": (".extern .func __dynamic_shmem__0();", NAME),
    "function_named_register": (".extern .func %r3();", NAME),
    "parameter_named_window": (".extern .func foo(.param .b32 __dynamic_shmem__0);", NAME),
    "string_named_window": (".global .align 1 .b8 __dynamic_shmem__0[1] = {0};", NAME),
    "string_named_register": (".global .align 1 .b8 %laneid[1] = {0};", NAME),
    "string_with_address": (".global .align 8 .u64 a[1] = {b};", READ),
    "open_string": (".global .align 1 .b8 a[1] = {0;", READ),
    "shared_data": (".shared .align 1 .b8 a[1] = {0};", READ),
}


@pytest.mark.parametrize("mutant", NO_DECLARATION)
def test_other_module_text_is_an_error(kernel, tmp_path, mutant):
    text, why = NO_DECLARATION[mutant]
    ptx, cert = kernel("second")
    result = wdcheck(tmp_path, declare(text)(ptx), cert)
    assert result.returncode == 2, result.stdout + result.stderr
    assert why in result.stderr


ASSERT = declare(".extern .func foo(.param .b64 a, .param .b32 b);")
CALL = [
    "{",
    ".param .b64 a;",
    ".param .b32 b;",
    "st.param.b64 [a], 1;",
    "st.param.b32 [b], 0;",
    "call.uni foo, (a, b);",
    "}",
]


@pytest.mark.parametrize(
    "call",
    [CALL, ["call.uni foo;"], ["call foo;"], ["{", ".param .b32 r;", "call (r), foo;", "}"], ["@%p1 call foo;"]],
    ids=["assert", "uniform", "divergent", "result", "guarded"],
)
def test_reached_call_is_refused(kernel, tmp_path, call):
    """What a function does is unknown, declared or not. A call that no lane reaches does nothing."""
    ptx, cert = kernel("second")
    ptx = ASSERT(ptx)
    reached = before(INIT, *call)(ptx)
    refuses(wdcheck(tmp_path, reached, cert), reached, "tiles", "call", "call")
    result = wdcheck(tmp_path, before(INIT, "bra.uni PAST;", *call, "PAST:")(ptx), cert)
    assert result.returncode == 0, result.stdout + result.stderr


HIDING = {
    "window": ".param .b32 __dynamic_shmem__0;",
    "lane": ".param .b32 %laneid;",
    "register": ".param .b32 %r3;",
    "nested_register": ".reg .b32 a;\n{\n.param .b32 a;\n}",
    "register_of_range": ".reg .b32 a<4>;\n.param .b32 a2;",
    # ptxas takes both for register 2 of a<4>.
    "padded_register_of_range": ".reg .b32 a<4>;\n.param .b32 a02;",
    "register_of_range_or_not": ".reg .b32 a<4>;\n.param .b32 a7;",
    "parameter": ".param .b32 PARAMETER;",
}


@pytest.mark.parametrize("mutant", HIDING)
def test_call_variable_hides_nothing(kernel, tmp_path, mutant):
    """wdcheck looks up registers and the entry's parameters by name, and would miss a variable in between."""
    ptx, cert = kernel("second")
    parameter = re.search(r"ld\.param\.b32 .*, \[(\w+)", ptx)
    assert parameter
    line = HIDING[mutant].replace("PARAMETER", parameter[1])
    result = wdcheck(tmp_path, before(INIT, "{", line, "}")(ptx), cert)
    assert result.returncode == 2, result.stdout + result.stderr
    assert re.search("no variable for a call may be declared here|takes the name of a register", result.stderr)


def test_call_variable_of_the_entry(kernel, tmp_path):
    ptx, cert = kernel("second")
    result = wdcheck(tmp_path, before(INIT, ".param .b32 a;")(ptx), cert)
    assert result.returncode == 2 and "no variable for a call may be declared here" in result.stderr


OTHER = ".visible .entry other(\n\t.param .u32 a\n)\n.reqntid {}, 1, 1\n{{\nret;\n}}\n"


@pytest.mark.parametrize("ahead", [False, True])
def test_entry_of_the_certificate(kernel, tmp_path, ahead):
    """The verdict names the entry that it is about."""
    ptx, cert = kernel("second")
    other = OTHER.format(32)
    both = swap(SHMEM, SHMEM + other)(ptx) if ahead else ptx + other
    result = wdcheck(tmp_path, both, cert)
    assert result.returncode == 0, result.stdout + result.stderr
    assert re.search(r"selected \.entry warpdrive_interior_sample\w+ ", result.stdout)


OTHER_ENTRIES = {
    "as_many_lanes": (OTHER.format(64), "expected one .entry, not 2"),
    "same_line": (OTHER.format(32).replace("{\nret;\n}", "{ ret; }"), "expected one .entry, not 2"),
    "broken": (OTHER.format(32).replace("ret;", "ret,;"), "expected one .entry, not 2"),
    "lanes_twice": (OTHER.format(32).replace("{\n", ".reqntid 32, 1, 1\n{\n"), "expected one .entry, not 2"),
    "function_behind": (".func foo() { ret; }\n", DEFINED),
    "prototype_behind": (".func foo();\n", "text after the entry"),
}


@pytest.mark.parametrize("mutant", OTHER_ENTRIES)
def test_no_entry_is_guessed(kernel, tmp_path, mutant):
    text, why = OTHER_ENTRIES[mutant]
    ptx, cert = kernel("second")
    result = wdcheck(tmp_path, ptx + text, cert)
    assert result.returncode == 2, result.stdout + result.stderr
    assert why in result.stderr


# With the sign in the bits above the result, the load moves to the other stage, which the lane does not hold.
HIGH = ["and.b32 %r30, %r30, 8192;", "add.s32 %r29, %r29, %r30;"]
WIDE = {
    "s16_s8": (128, ["cvt.s16.s8 %r30, %rs1;", "shr.u32 %r30, %r30, 16;"]),
    "s32_s8": (128, ["cvt.s32.s8 %rd0, %rs1;", "mov.b64 {_, %r30}, %rd0;"]),
    "s32_s16": (32768, ["cvt.s32.s16 %rd0, %rs1;", "mov.b64 {_, %r30}, %rd0;"]),
    "s8_s32": (128, ["cvt.u32.u16 %r30, %rs1;", "cvt.s8.s32 %r30, %r30;", "shr.u32 %r30, %r30, 16;"]),
    # The width of a nested block's register is not known, so the result may be anything.
    "nested": (128, ["{", ".reg .b32 wide;", "cvt.s16.s8 wide, %rs1;", "shr.u32 %r30, wide, 16;", "}"]),
}


def converted(value: int, convert: list[str]):
    return before(r"ld\.shared\.b16", f"mov.b16 %rs1, {value};", *convert, *HIGH)


@pytest.mark.parametrize("mutant", WIDE)
def test_signed_result_in_wider_register(kernel, tmp_path, mutant):
    """``cvt`` extends the sign to the width of the register, not of its result (PTX ISA 9.5 §9.7.10.24)."""
    ptx, cert = kernel("second")
    ptx = converted(*WIDE[mutant])(ptx)
    refuses(wdcheck(tmp_path, ptx, cert), ptx, "tiles", "ld.shared.b16", "is outside held stage 0")


EXACT = {
    # No sign to extend.
    "s16_s8": (127, WIDE["s16_s8"][1]),
    "s32_s8": (127, WIDE["s32_s8"][1]),
    "s32_s16": (32767, WIDE["s32_s16"][1]),
    # As wide as the result. Bit 13 of the negative values is clear once the sign is gone.
    "s16_s8_same_width": (128, ["cvt.s16.s8 %rs1, %rs1;", "cvt.u32.u16 %r30, %rs1;", "add.s32 %r30, %r30, 128;"]),
    "s32_s8_same_width": (128, ["cvt.s32.s8 %r30, %rs1;", "add.s32 %r30, %r30, 128;"]),
    "s32_s16_same_width": (32768, ["cvt.s32.s16 %r30, %rs1;", "add.s32 %r30, %r30, 32768;"]),
    # Zeros above an unsigned result.
    "u32_u16": (32768, ["cvt.u32.u16 %rd0, %rs1;", "mov.b64 {_, %r30}, %rd0;"]),
}


@pytest.mark.parametrize("name", EXACT)
def test_known_conversion(kernel, tmp_path, name):
    ptx, cert = kernel("second")
    result = wdcheck(tmp_path, converted(*EXACT[name])(ptx), cert)
    assert result.returncode == 0, result.stdout + result.stderr


# Bytes 64 to 96 of the window belong to nothing.
SPARE = "mov.b32 %r16, __dynamic_shmem__0;"
COPIES = [
    "cp.async.ca.shared.global [%r16+68], [%rd1], 4;",
    "cp.async.ca.shared.global [%r16+72], [%rd1+8], 8;",
    "cp.async.ca.shared::cta.global [%r16+64], [%rd1], 16;",
    "cp.async.cg.shared.global [%r16+64], [%rd1], 16;",
    "cp.async.cg.shared.global.L2::64B [%r16+64], [%rd1], 0x10;",
    "cp.async.cg.shared.global.L2::128B [%r16+64], [%rd1], 16, 0;",
    "cp.async.cg.shared.global.L2::256B [%r16+64], [%rd1], 16, 16;",
    "cp.async.ca.shared.global [%r16+64], [%rd1], 4, %p1;",
    "cp.async.mbarrier.arrive.noinc.shared.b64 [%r16+64];",
    "cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%r16+72];",
]


@pytest.mark.parametrize("copy", COPIES)
def test_global_copy(kernel, tmp_path, copy):
    ptx, cert = kernel("second")
    result = wdcheck(tmp_path, before(INIT, SPARE, copy)(ptx), cert)
    assert result.returncode == 0, result.stdout + result.stderr


UNKNOWN_COPIES = [
    "cp.async.ca.shared.global [%r16+64], [%rd1], 1;",
    "cp.async.ca.shared.global [%r16+64], [%rd1], 12;",
    "cp.async.ca.shared.global [%r16+64], [%rd1], 32;",
    "cp.async.ca.shared.global [%r16+64], [%rd1], %r16;",
    "cp.async.cg.shared.global [%r16+64], [%rd1], 4;",
    "cp.async.cg.shared.global [%r16+64], [%rd1], 8;",
    "cp.async.ca.shared.global [%r16+64], [%rd1], 4, 5;",
    "cp.async.cg.shared.global [%r16+64], [%rd1], 16, -1;",
    "cp.async.cg.shared.global [%r16+64], [%rd1], 16, 0X10;",
    "cp.async.cg.shared.global [%r16+64], [%rd1], 16, 16, %rd1;",
    "cp.async.cg.shared.global [%r16+64], [%rd1];",
    "cp.async.cg.shared.global [%r16+64], %rd1, 16;",
    "cp.async.shared.global [%r16+64], [%rd1], 16;",
    "cp.async.cg.global.shared [%rd1], [%r16+64], 16;",
    "cp.async.cg.shared::cluster.global [%r16+64], [%rd1], 16;",
    "cp.async.cg.shared.global.L2::512B [%r16+64], [%rd1], 16;",
    "cp.async.cg.shared.global.L2::cache_hint [%r16+64], [%rd1], 16, %rd1;",
    "cp.async.commit_group;",
    "cp.async.wait_group 0;",
    "cp.async.wait_all;",
    # It raises the count, or its address may be of any state space.
    "cp.async.mbarrier.arrive.shared.b64 [%r16+64];",
    "cp.async.mbarrier.arrive.noinc.b64 [%r16+64];",
    "cp.async.mbarrier.arrive.noinc.shared::cluster.b64 [%r16+64];",
    "cp.async.mbarrier.arrive.noinc.shared.b64 [%r16+64], 1;",
]


@pytest.mark.parametrize("copy", UNKNOWN_COPIES)
def test_unknown_global_copy(kernel, tmp_path, copy):
    ptx, cert = kernel("second")
    ptx = before(INIT, SPARE, copy)(ptx)
    refuses(wdcheck(tmp_path, ptx, cert), ptx, "tiles", copy, f"unmodeled instruction {copy.split()[0].rstrip(';')}")


@pytest.mark.parametrize("copy", ["cp.async.cg.shared.global [%r16+64], [%rd1], 16;", COPIES[-1]])
def test_guarded_global_copy(kernel, tmp_path, copy):
    ptx, cert = kernel("second")
    ptx = before(INIT, SPARE, f"@%p1 {copy}")(ptx)
    refuses(wdcheck(tmp_path, ptx, cert), ptx, "tiles", copy, "guarded cp.async")
