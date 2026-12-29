"""The syntax that ``wdcheck`` reads: all of the text is in the tree, and what the grammar does not know is refused.

CPU only. The fixture and the helpers are those of ``test_formal_tier2.py``.
"""

import re

import pytest

pytest.importorskip("cutlass.cute")

from test_formal_tier2 import FENCE, FIXTURES, REQNTID, SHMEM, before, kernel, pytestmark, refuses, swap, wdcheck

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
    "barrier.sync %r16, 64;": "barrier.sync with an operand that is no literal",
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
