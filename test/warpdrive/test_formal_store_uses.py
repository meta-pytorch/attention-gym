"""The optional store profile counts events on a path, not distinct addresses at a PC."""

from pathlib import Path

import pytest

from formal.warpdrive.experiments.reuse import (
    BINDINGS,
    NotCertified,
    StoreUses,
    analyze,
    analyze_stores,
)

FIXTURE = Path(__file__).resolve().parents[2] / "formal/warpdrive/fixtures/reuse-second.ptx"
ABI = BINDINGS["interior"]
STORE = "st.global.b32 \t[%rd6], %r30;"
ADVANCE = "add.s64 \t%rd6, %rd6, 4;"
BRANCH = "setp.eq.b32 %p0, %r30, 0; @%p0 bra ALT;"  # loaded payload is unknown


def change(text: str, old: str, new: str) -> str:
    assert text.count(old) == 1
    return text.replace(old, new)


@pytest.mark.parametrize("stride", [0, 4])
def test_slots_from_emitted_address_across_stage_wraps(stride):
    text = change(FIXTURE.read_text(), ADVANCE, f"add.s64 %rd6, %rd6, {stride};")
    slots = (0,) * 7 if stride == 0 else tuple(range(7))
    assert analyze_stores(text, ABI, 7, 7) == StoreUses((1093,), slots)


@pytest.mark.parametrize(
    ("replacement", "reason"),
    [
        pytest.param(STORE + STORE, "expected fence.*saw store", id="duplicate-same-address"),
        pytest.param("", "expected store.*saw fence", id="no-store"),
        pytest.param(f"{BRANCH} {STORE} ALT:", "expected store.*saw fence", id="path-skips-store"),
    ],
)
def test_each_path_needs_exactly_one_store(replacement, reason):
    text = change(FIXTURE.read_text(), STORE, replacement)
    assert analyze(text, ABI, 3, 3) == (1093,)
    with pytest.raises(NotCertified, match=reason):
        analyze_stores(text, ABI, 3, 3)


def test_alternative_store_sites_must_agree_per_turn():
    text = change(FIXTURE.read_text(), ADVANCE, "")  # both out[0] and out[1] are in bounds
    same = f"{BRANCH} {STORE} bra END; ALT: st.global.b32 [%rd6], %r30; END:"
    assert analyze_stores(change(text, STORE, same), ABI, 2, 2).output_slots == (0, 0)
    different = change(same, "[%rd6], %r30; END:", "[%rd6+4], %r30; END:")
    text = change(text, STORE, different)
    assert analyze(text, ABI, 2, 2) == (1093,)
    with pytest.raises(NotCertified, match=r"output slot of lap \d+ depends on the path"):
        analyze_stores(text, ABI, 2, 2)


@pytest.mark.parametrize(
    ("in_grant", "reason"),
    [(False, "expected store.*saw fence"), (True, "expected full.*saw store")],
)
def test_store_after_return_is_neither_this_turns_store_nor_the_next(in_grant, reason):
    arrive = "mbarrier.arrive.shared.b64 %rd5, [%r8+16], %r32;"
    text = FIXTURE.read_text()
    if not in_grant:
        text = change(text, STORE, "")
    text = change(text, arrive, f"{arrive} @%p16 bra SKIP; {STORE} SKIP:")
    assert analyze(text, ABI, 3, 3) == (1093,)
    with pytest.raises(NotCertified, match=reason):
        analyze_stores(text, ABI, 3, 3)


def test_store_before_payload_read_is_not_in_profile():
    load = "ld.shared.b16 \t%rs1, [%r29+2314];"
    text = change(FIXTURE.read_text(), STORE, "")
    text = change(text, load, f"st.global.b32 [%rd6], %r9; {load}")
    assert analyze(text, ABI, 3, 3) == (1093,)
    with pytest.raises(NotCertified, match="store precedes payload load"):
        analyze_stores(text, ABI, 3, 3)


def test_one_good_branch_cannot_hide_a_stuck_reader():
    text = change(FIXTURE.read_text(), STORE, f"{BRANCH} STALL: bra STALL; ALT: {STORE}")
    with pytest.raises(NotCertified, match="no admitted continuation on a path of thread 32"):
        analyze_stores(text, ABI, 3, 3)
