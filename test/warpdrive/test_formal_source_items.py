"""Per-lap TMA source rows come from emitted coordinates, not from declared items."""

from pathlib import Path

import pytest

from formal.warpdrive.experiments.reuse import BINDINGS, NotCertified, Uses, analyze, analyze_uses

FIXTURES = Path(__file__).resolve().parents[2] / "formal/warpdrive/fixtures"
TOY_ROW = "shl.b32 \t%r24, %r23, 6;"  # row = 64 * (lap % source_tiles)
# %rd4 is the toy's unconstrained delay argument, so both branches are explored.
FORK = "setp.lt.s64 %p0, %rd4, 1;\n@%p0 bra ALT;\n" + TOY_ROW + "\nbra JOIN;\nALT: "


def ptx(name: str) -> str:
    return (FIXTURES / f"reuse-{name}.ptx").read_text()


def change(text: str, old: str, new: str) -> str:
    assert text.count(old) == 1
    return text.replace(old, new)


@pytest.mark.parametrize(
    ("name", "abi", "n", "source_tiles", "expected"),
    [
        ("first", "toy", 7, 3, Uses((0, 4095), (0, 1, 2, 0, 1, 2, 0))),
        ("first", "toy", 2, 5, Uses((0, 4095), (0, 1))),
        ("second", "interior", 7, 7, Uses((1093,), tuple(range(7)))),
        ("second", "interior", 1, 9, Uses((1093,), (0,))),
    ],
)
def test_fixture_source_items(name, abi, n, source_tiles, expected):
    uses = analyze_uses(ptx(name), BINDINGS[abi], n, source_tiles)
    assert uses == expected
    assert uses.reads == analyze(ptx(name), BINDINGS[abi], n, source_tiles)


@pytest.mark.parametrize(
    ("name", "abi", "old", "new", "source_tiles", "actual"),
    [
        # Every lap reloads tile 0.
        ("second", "interior", "%r34, %r34, 64;", "%r34, %r34, 0;", 5, (0,) * 5),
        # The stream starts one tile late.
        ("second", "interior", "%r34, %r37;", "%r34, 64;", 6, (1, 2, 3, 4, 5)),
        # The source cursor advances by two.
        ("first", "toy", "%r42, %r42, 1;", "%r42, %r42, 2;", 3, (0, 2, 1, 0, 2)),
    ],
)
def test_wrong_in_bounds_rows_are_reported_as_emitted(name, abi, old, new, source_tiles, actual):
    text = change(ptx(name), old, new)
    reads = analyze(text, BINDINGS[abi], 5, source_tiles)  # synchronization is intact
    assert analyze_uses(text, BINDINGS[abi], 5, source_tiles) == Uses(reads, actual)
    assert actual != tuple(lap % source_tiles for lap in range(5))


def test_paths_computing_the_same_row_agree():
    alt = "shl.b32 %r24, %r23, 5;\nadd.s32 %r24, %r24, %r24;\nJOIN:"
    text = change(ptx("first"), TOY_ROW, FORK + alt)
    assert analyze_uses(text, BINDINGS["toy"], 7, 3) == analyze_uses(
        ptx("first"), BINDINGS["toy"], 7, 3
    )


def test_path_dependent_row_is_not_a_source_item():
    alt = TOY_ROW + "\nxor.b32 %r24, %r24, 64;\nJOIN:"
    text = change(ptx("first"), TOY_ROW, FORK + alt)
    assert analyze(text, BINDINGS["toy"], 3, 4) == (0, 4095)  # both boxes are in bounds
    with pytest.raises(NotCertified, match=r"lap 0 depends on the path or elected lane: \[0, 1\]"):
        analyze_uses(text, BINDINGS["toy"], 3, 4)


def test_row_chosen_by_the_elected_lane_is_not_a_source_item():
    # Each lane alone issues one fixed row; only the election outcome picks among them.
    text = change(ptx("second"), "cvta.param.u64", "shl.b32 %r23, %r23, 6;\ncvta.param.u64")
    text = change(text, "{%r24, %r34}", "{%r24, %r23}")
    assert analyze(text, BINDINGS["interior"], 1, 32) == (1093,)
    with pytest.raises(NotCertified, match="lap 0 depends on the path or elected lane"):
        analyze_uses(text, BINDINGS["interior"], 1, 32)


@pytest.mark.parametrize("check", [analyze, analyze_uses])
def test_unknown_row_is_rejected(check):
    text = change(
        ptx("first"),
        TOY_ROW,
        TOY_ROW + "\nsetp.lt.s64 %p0, %rd4, 1;\nselp.b32 %r24, %r24, 0, %p0;",
    )
    # Lap 0 selects between two zeros; lap 1 between row 64 and row 0.
    assert analyze_uses(text, BINDINGS["toy"], 1, 3).source_items == (0,)
    with pytest.raises(NotCertified, match=r"\('copy', 1\): unknown TMA source coordinate"):
        check(text, BINDINGS["toy"], 2, 3)
