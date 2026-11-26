"""The launch checker must account for every instruction and every live lane value."""

from pathlib import Path

import pytest

from formal.warpdrive.experiments.ptx_program import Param, Program

FIXTURES = Path(__file__).resolve().parents[2] / "formal/warpdrive/fixtures"
HEADER = """
.version 9.4
.target sm_100a
.address_size 64
.extern .shared .align 128 .b8 stage[];
.visible .entry sample(.param .align 64 .b8 map[128], .param .u32 n)
.reqntid 64, 1, 1
"""
REGS = ".reg .b32 %r<8>; .reg .b64 %rd<2>; .reg .pred %p<4>;"
ISLAND = """{
  .reg .pred ready;
  retry: mbarrier.try_wait.parity.shared.b64 ready, [%r7], %r2, 42;
  @!ready bra retry;
}"""


def module(body: str) -> str:
    return HEADER + "{ " + REGS + " " + body + " }"


def test_scoped_wait_listing_and_branch_targets():
    text = module(f"@!%p1 bra next; {ISLAND} next: {ISLAND} /* ret; */ ret;")
    p = Program.parse(text)
    assert p.entry == "sample" and p.shared == "stage" and p.shared_align == 128
    assert p.params == (Param("map", 128, 64, "b8"), Param("n", 4, 4, "u32"))
    assert [(i.op, i.target, i.guard) for i in p.code] == [
        ("bra", 2, ("%p1", False)),
        ("wait", None, None),
        ("wait", None, None),
        ("ret", None, None),
    ]
    assert p.code[1].args == ("[%r7]", "%r2", "42")
    assert [(i.target, i.guard) for i in p.inventory if i.op == "bra"] == [
        (3, ("%p1", False)),
        (1, ("ready", False)),
        (3, ("ready", False)),
    ]
    assert p.live_in[0] == {"%p1", "%r2", "%r7"}
    assert not p.live_in[-1]


@pytest.mark.parametrize("name", ["reuse-first.ptx", "reuse-second.ptx"])
def test_production_listings_keep_each_executable_wait(name):
    p = Program.parse((FIXTURES / name).read_text())
    waits = [i for i in p.code if i.op == "wait"]
    raw = [i for i in p.inventory if i.op == "mbarrier.try_wait.parity.shared.b64"]
    assert len(waits) == len(raw) == 2
    assert [i.args for i in waits] == [i.args[1:] for i in raw]
    assert not p.live_in[0]  # every mutable register used is defined by the entry


def test_unknown_dead_instruction_remains_for_global_validation():
    p = Program.parse(module("bra end; @%p0 custom.effect [%rd1], %r2; end: ret;"))
    assert (p.code[1].op, p.code[1].guard, p.code[1].args) == (
        "custom.effect",
        ("%p0", True),
        ("[%rd1]", "%r2"),
    )
    assert p.live_in[1] == {"%p0", "%rd1", "%r2"}
    assert not p.live_in[0]


def test_liveness_across_predicated_overwrite_and_backedge():
    p = Program.parse(
        module("""
        top: @%p0 bra end;
        @%p1 mov.b32 %r2, %r1;
        st.global.b32 [%rd0+16], %r2;
        mov.b32 %r2, %r7;
        bra top;
        end: ret;
    """)
    )
    # On the next trip a skipped write exposes the incoming %r2. %r7 must survive
    # the trip including the store, and %r2 before its unguarded overwrite is dead.
    assert p.live_in[0] == {"%p0", "%p1", "%r1", "%r2", "%r7", "%rd0"}
    assert "%r2" not in p.live_in[3]


def test_election_redefines_both_outputs_but_keeps_coordinate_and_address_inputs():
    p = Program.parse(
        module("""
        elect.sync %r3|%p1, -1;
        @%p1 cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint
            [%r1+128], [%rd0, {%r2, %r3}], [%r4], %rd1;
        ret;
    """)
    )
    assert p.live_in[1] == {"%p1", "%r3", "%r1", "%rd0", "%r2", "%r4", "%rd1"}
    assert p.live_in[0] == p.live_in[1] - {"%r3", "%p1"}


@pytest.mark.parametrize(
    "bad",
    [
        "bra.uni retry;",
        "@ready bra retry;",
        "@!ready bra.uni retry;",
        "@!ready bra other;",
        "@!%p0 bra retry;",
        "@!ready bra retry; st.global.b32 [%rd0], %r1;",
    ],
)
def test_wait_summary_requires_failed_probe_to_retry_the_same_probe(bad):
    with pytest.raises(ValueError):
        Program.parse(module(ISLAND.replace("@!ready bra retry;", bad) + " ret;"))


@pytest.mark.parametrize(
    "body",
    [
        f"bra retry; {ISLAND} ret;",  # outer branch cannot see a private label
        f"retry: {ISLAND} ret;",  # no shadowing across scopes
        f"{ISLAND} @ready ret; ret;",  # private predicate did not escape
        "{ .reg .pred %p0; @%p0 ret; } ret;",
        ".reg .b32 %r0; ret;",  # collides after bank expansion
        ".reg .b32 %envreg0; ret;",  # a special register disguised as a local
        "mov.b32 %r8, 0; ret;",  # register just past bank end
        "@%r0 ret; ret;",  # guard must be a predicate
        "here: ret; here: ret;",
        "ret; trailing:",
        "mov.b32 %r0, 1 ret;",  # unterminated statement
        "ret; .shared .b8 hidden[16]; ret;",
        'ret; .pragma "other"; ret;',
        "st.global.b32 [%rd0+1}, %r0; ret;",  # mismatched operand brackets
        "wait [%r1], %r2, 42; ret;",  # cannot spoof an internal summarized PC
        "ret; /* unterminated comment",
        "ret; }\x0b{ ret;",  # non-PTX control text cannot be whitespace
        "// comment \\\nfence.proxy.async.shared::cta; ret;",  # ambiguous continued comment
        "// comment\rfence.proxy.async.shared::cta; ret;",  # CR alone is not a line ending here
    ],
)
def test_reject_unparsed_body_or_invalid_scope(body):
    with pytest.raises(ValueError):
        Program.parse(module(body))


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("9.4", "9.5"),
        ("sm_100a", "sm_100a, texmode_independent"),
        (".reqntid 64, 1, 1", ".maxntid 64, 1, 1"),
        (".reqntid 64", ".reqntid 32"),
        (".align 128", ".align 3"),
        ("stage[]", "stage[128]"),
        (".visible", ".global .u32 g; .visible"),
        (".visible", ".extern .shared .b8 t[]; .visible"),
        (".param .u32 n", ".param .u32 map"),
        (".param .u32 n", ".param .ptr .u64 n"),
        (".param .u32 n", ".param .u32 n, skipped"),
        ("map[128]", "map[0]"),
        ("%r<8>", "%r<9000000>"),
        ("ret;", "ret; } .entry other() { ret;"),
    ],
)
def test_reject_unparsed_or_out_of_domain_module(old, new):
    text = module("ret;")
    assert text.count(old) == 1
    with pytest.raises(ValueError):
        Program.parse(text.replace(old, new))
