"""Physical A/B footprints of the default Gemm's MMA operands; nothing is compiled or launched."""

import pytest

from formal.warpdrive.experiments.gemm_operand import (
    BOX_ROWS,
    CHUNK,
    ROW,
    WINDOW,
    check_turn,
    decode_idesc,
    fill_chunks,
    operand_chunks,
)

IDESC = 0x08400490  # the capture's instruction descriptor when no launch flag negates A or B
SW128 = 1 << 16 | 64 << 32 | 1 << 46 | 2 << 61  # LBO 1 (unused), SBO 1024, fixed 0b001, mode 2
EXTENT = 1024 + 3 * (16384 + 32768)  # shared bytes of the default Gemm from its root
ROOTS = range(0, WINDOW - EXTENT + 1, 1024)  # every aligned root that fits the descriptor range


def descriptor(start: int) -> int:
    return start >> 4 | SW128


def turn(root: int, stage: int):
    """A stage's fills and issues as gemm-default.ptx computes them from its shared root.

    Barrier words lead the allocation, the three A slots follow at 1024 and the B slots at
    50176. Issue k adds 2 * k to both start fields: 32 bytes along K.
    """
    a, b, full = root + 1024 + stage * 16384, root + 50176 + stage * 32768, root + 8 * stage
    mmas = [(descriptor(a) + 2 * k, descriptor(b) + 2 * k, IDESC) for k in range(4)]
    return ((1, a, full), (3, b, full)), mmas


def test_capture_descriptors():
    # Root 0: or.b64 with 4611756662049538048, start fields 64 and 3136, then +2, +4, +6.
    assert SW128 == 4611756662049538048
    _, mmas = turn(0, 0)
    assert [mma[:2] for mma in mmas] == [
        (0x4000404000010040 + k, 0x4000404000010C40 + k) for k in (0, 2, 4, 6)
    ]
    # The native trace's root: stage 0 has A at 2048 and B at 51200.
    assert turn(1024, 0)[1][0][:2] == (0x4000404000010080, 0x4000404000010C80)
    assert decode_idesc(IDESC) == (BOX_ROWS[1], BOX_ROWS[3])


def test_every_root_keeps_each_operand_in_its_own_stage():
    assert len(ROOTS) == 112 and 1024 in ROOTS
    for root in ROOTS:
        stages = [turn(root, stage) for stage in range(3)]
        for index, (fills, mmas) in enumerate(stages):
            others = [fill for fills, _ in stages[:index] + stages[index + 1 :] for fill in fills]
            reads = check_turn(fills, mmas, others + list(fills))  # and this slot's next use
            # Four K16 issues of 128 (A) and 256 (B) rows of 32 bytes each.
            assert [len(chunks) * CHUNK for chunks in reads.a] == [4096] * 4
            assert [len(chunks) * CHUNK for chunks in reads.b] == [8192] * 4


def test_issue_reads_its_sixteen_k_columns_of_every_row():
    # A tiled SW128 copy puts box element (row, k) at the swizzle of dst + row * 128 + 2 * k.
    fills, mmas = turn(1024, stage=1)
    dst = fills[0][1]
    for issue, chunks in enumerate(check_turn(fills, mmas).a):
        columns = range(16 * issue, 16 * issue + 16)
        elements = {dst + row * 128 + 2 * k for row in range(128) for k in columns}
        swizzled = {x ^ (x >> 7 & 7) << 4 for x in elements}
        assert {byte - byte % CHUNK for byte in swizzled} == chunks
        assert len(swizzled) * 2 == len(chunks) * CHUNK


@pytest.mark.parametrize("operand", [0, 1])
def test_last_operand_in_another_live_stage_is_refused(operand):
    # Stage 0 of the native trace. Only the last issue's descriptor changes, to the same K
    # slice of stage 1: the fills, the first three issues and the issue count stay correct.
    fills, mmas = turn(1024, 0)
    other_fills, other_mmas = turn(1024, 1)
    last = list(mmas[3])
    last[operand] = other_mmas[3][operand]
    rows = BOX_ROWS[fills[operand][0]]
    assert operand_chunks(last[operand], rows) <= fill_chunks(*other_fills[operand][:2])
    check_turn(fills, mmas, other_fills)
    with pytest.raises(ValueError, match=f"issue 3 operand {'AB'[operand]} reads byte"):
        check_turn(fills, [*mmas[:3], tuple(last)], other_fills)


@pytest.mark.parametrize(
    ("issue", "delta", "message"),
    [
        (3, -2, "issue 3 operand A rereads an earlier K slice"),
        (3, 1, "issue 3 operand A: K slice at 2160 leaves row 0"),
        (0, 8, "issue 0 operand A: K slice at 2176 leaves row 0"),  # row 1 of the same atom
        (1, 64, "issue 1 operand A reads byte 18464 outside its own fill"),  # one atom on
        (2, -64, "issue 2 operand A reads byte 1088 outside its own fill"),  # one atom back
    ],
)
def test_moved_k_slice_is_refused(issue, delta, message):
    fills, mmas = turn(1024, 0)
    a, b, idesc = mmas[issue]
    mmas[issue] = (a + delta, b, idesc)
    with pytest.raises(ValueError, match=message):
        check_turn(fills, mmas)


def test_turn_is_checked_against_its_fills_and_other_slots():
    (a_fill, b_fill), mmas = turn(1024, 0)
    assert check_turn((b_fill, a_fill), mmas) == check_turn((a_fill, b_fill), mmas)
    with pytest.raises(ValueError, match="do not read all of the A fill"):
        check_turn((a_fill, b_fill), mmas[:3])
    with pytest.raises(ValueError, match="exactly one A fill and one B fill"):
        check_turn((a_fill, a_fill), mmas)
    with pytest.raises(ValueError, match="different FULL words"):
        check_turn((a_fill, (3, b_fill[1], 1032)), mmas)
    with pytest.raises(ValueError, match="the A and B fills overlap"):
        check_turn((a_fill, (3, a_fill[1] + 8192, 1024)), mmas)
    with pytest.raises(ValueError, match="FULL word 1024 is armed for two different slots"):
        check_turn((a_fill, b_fill), mmas, [(1, a_fill[1] + 16384, 1024)])
    with pytest.raises(ValueError, match="stage 1024 overlaps the fill at 10240 of stage 1032"):
        check_turn((a_fill, b_fill), mmas, [(3, 10240, 1032)])
    with pytest.raises(ValueError, match="fill .* is misaligned or outside shared memory"):
        check_turn(((1, a_fill[1] + 64, 1024), b_fill), mmas)


def test_operand_past_the_descriptor_range_is_refused():
    last = WINDOW - 16384  # the last slot an A operand can address
    assert max(operand_chunks(descriptor(last), 128)) == WINDOW - CHUNK
    with pytest.raises(ValueError, match="leaves the 262144-byte descriptor range"):
        operand_chunks(descriptor(last + 1024), 128)
    # One root step past ROOTS, the last B stage ends outside the range.
    _, mmas = turn(ROOTS[-1] + 1024, 2)
    with pytest.raises(ValueError, match="operand at 230400 leaves the 262144-byte"):
        operand_chunks(mmas[0][1], 256)


@pytest.mark.parametrize(
    "changed",
    [
        SW128 | 1 << 14,  # start beyond the 14-bit encoding
        SW128 ^ 3 << 16,  # a leading offset other than the unused 1
        SW128 ^ 1 << 46,  # fixed constant
        SW128 | 1 << 49,  # base offset: the pattern does not start on a 1024-byte boundary
        SW128 | 1 << 52,  # absolute leading address
        SW128 ^ 6 << 61,  # 64-byte swizzle
        SW128 ^ 3 << 61,  # 128-byte swizzle with 32-byte atomicity
        SW128 ^ 2 << 61,  # no swizzle
        SW128 ^ 96 << 32,  # 512-byte stride offset
    ],
)
def test_other_descriptor_layouts_are_refused(changed):
    assert len(operand_chunks(2048 >> 4 | SW128, 128)) == 256
    with pytest.raises(ValueError):
        operand_chunks(2048 >> 4 | changed, 128)


@pytest.mark.parametrize("bit", [0, 2, 3, 5, 6, 8, 11, 15, 16, 23, 29, 30])
def test_other_instruction_descriptors_are_refused(bit):
    assert decode_idesc(IDESC | 3 << 13) == (128, 256)  # negating A and B
    with pytest.raises(ValueError, match="not dense K-major BF16"):
        decode_idesc(IDESC ^ 1 << bit)
    fills, mmas = turn(0, 0)
    mmas[2] = (*mmas[2][:2], IDESC ^ 1 << bit)
    with pytest.raises(ValueError, match="issue 2: instruction descriptor"):
        check_turn(fills, mmas)


def test_tensor_map_boxes_match_the_host_configuration():
    pytest.importorskip("cutlass.cute")
    from attn_gym.warpdrive.examples.gemm import Gemm

    op = Gemm()
    assert op.tile == (BOX_ROWS[1], BOX_ROWS[3], ROW // 2)
    assert op.ab.producer.tx_bytes == sum(BOX_ROWS.values()) * ROW == (EXTENT - 1024) // 3
