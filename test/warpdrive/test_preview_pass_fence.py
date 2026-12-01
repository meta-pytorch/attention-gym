"""Generic reads through a preview must be fenced before its stage is released for TMA refill."""

from pathlib import Path

import pytest

pytest.importorskip("cutlass.cute")

import cutlass
from cutlass import cute

from attn_gym.warpdrive import Consumer, Local, ptx_check, role
from formal.warpdrive.experiments.second import (
    SAMPLE,
    InteriorSample,
    TileStream,
    compile_interior_sample,
)


class PreviewPass(InteriorSample):
    """One CTA streams n tiles through two stages. Backedge needs n >= 1; zero_trip, n >= 3."""

    def __init__(self, mode: str):
        super().__init__(wait="suspend")
        self.mode = mode

    @role(warps=1)
    @cute.jit
    def sample(self, params: TileStream, tiles: Consumer, me: Local):
        if cutlass.const_expr(self.mode == "backedge"):
            for i in cutlass.range(params.n - 1, unroll=1):
                tiles.consume_unread()  # owns the preview from the previous trip
                stage = tiles.peek().view()
                if me.lane == 0:
                    params.out[i + 1] = stage[SAMPLE].to(cutlass.Float32)
            with tiles.consume():  # owns the final preview
                pass
        elif cutlass.const_expr(self.mode == "zero_trip"):
            stage = tiles.peek().view()
            if me.lane == 0:
                params.out[0] = stage[SAMPLE].to(cutlass.Float32)
            for _ in cutlass.range(params.n - 3, unroll=1):
                with tiles.consume():  # traced even if there are zero trips
                    pass
            tiles.consume_unread()  # owns the preview when n == 3
            for _ in cutlass.range_constexpr(2):  # tile 2 refills tile 0's stage
                with tiles.consume():
                    pass
        else:
            for i in cutlass.range(params.n, unroll=1):
                stage = tiles.peek().view()
                if me.lane == 0:
                    params.out[i] = stage[SAMPLE].to(cutlass.Float32)
                tiles.consume_unread()
        return tiles


def assert_preview_reads_fenced(path: Path) -> None:
    ((_, first, body, _),) = ptx_check._kernels(ptx_check.read_ptx(path))
    code, labels = ptx_check._parse(body, first, {})
    reads = [pc for pc, ins in enumerate(code) if ins.opcode.startswith("ld.shared.")]
    # The only ordinary arrivals are the consumer's EMPTY signals; the producer arms FULL
    # with arrive.expect_tx and completes it through the TMA copy.
    releases = {pc for pc, ins in enumerate(code) if ins.opcode == "mbarrier.arrive.shared.b64"}
    assert reads and releases
    assert any(ins.opcode.startswith("cp.async.bulk.tensor.") for ins in code)
    for pc in reads:
        work = [pc + 1]
        seen = set()
        while work:
            i = work.pop()
            if i in seen:
                continue
            seen.add(i)
            ins = code[i]
            if ins.opcode == "fence.proxy.async.shared::cta" and not ins.guard:
                continue
            assert i not in releases, f"{path}:{ins.line}: unfenced read at line {code[pc].line}"
            work.extend(ptx_check._next(code, labels, i, None if ins.guard else True))


@pytest.mark.parametrize("mode", ["backedge", "zero_trip", "straight_line"])
def test_preview_read_fenced_on_every_releasing_path(mode, tmp_path):
    with ptx_check.capture_ptx(tmp_path):
        compile_interior_sample.__wrapped__(PreviewPass(mode))
    (path,) = tmp_path.glob("*.ptx")
    assert_preview_reads_fenced(path)
