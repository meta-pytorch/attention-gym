"""Compare both roles of the existing ScheduleToy kernel with the Lean plain-Raster schedule.

Run on a reserved Blackwell GPU, after `lake build` with the pinned `lake` on PATH.
This compares observed outputs on small launches; it does not certify the compiled kernel.
"""

import json
import subprocess
from pathlib import Path

from attn_gym.warpdrive import Raster, StaticPersistent
from test.warpdrive.test_warpdrive_scheduling import ScheduleToy, run_toy


def lean_rows(shape: tuple[int, int, int], grid: int) -> list[list[int]]:
    m, n, l = shape
    program = f"""import Warpdrive.RasterWork
open Warpdrive Warpdrive.WorkCoverage Warpdrive.RasterWork
#eval let s : Shape := ⟨{m}, {n}, {l}⟩
      (List.finRange {grid}).map fun u =>
        (List.range (tripCount s.count u)).map fun k => s.linear (s.item (index u k))
"""
    result = subprocess.run(
        ["lake", "env", "lean", "--stdin"],
        input=program,
        text=True,
        stdout=subprocess.PIPE,
        cwd=Path(__file__).resolve().parents[1],
        check=True,
    )
    return json.loads(result.stdout)


def main() -> None:
    op = ScheduleToy(StaticPersistent(), mapping=Raster(along="m", swizzle=1))
    for shape, cap, grid in [((0, 1, 1), 4, 1), ((3, 2, 1), 4, 4), ((3, 2, 2), 5, 5)]:
        rows = lean_rows(shape, grid)
        log, hits, _ = run_toy(op, shape, cap)
        # Check the whole log (including untouched slots), not just agreement between roles.
        expected = [row + [-1] * (op.MAX_ITEMS - len(row)) for row in rows]
        if log.tolist() != [expected, expected] or not (hits == 1).all().item():
            raise ValueError(f"ScheduleToy disagrees with Lean for {shape=}, {grid=}")
        print(f"{shape=}, {grid=}: both roles matched {rows}; each tile had one hit per role")


if __name__ == "__main__":
    main()
