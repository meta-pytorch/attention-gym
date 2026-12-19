"""Compare every valid Python Raster.decode result in each case with Lean's Raster.decode."""

import shutil
from itertools import product

import pytest

pytest.importorskip("cutlass.cute")

from attn_gym.warpdrive import Raster
from formal.warpdrive.experiments.lean_certificate import PACKAGE, check_module

MODEL = "Warpdrive.Raster.Spec"
pytestmark = pytest.mark.skipif(
    not shutil.which("lake") or not (PACKAGE / ".lake/build/lib/lean/Warpdrive/Raster/Spec.olean").is_file(),
    reason="requires the pinned Lake on PATH and a built formal/warpdrive package",
)


def test_raster_decode_matches_spec():
    shapes = [(0, 7, 1), (1, 1, 1), (2, 10, 1), (10, 2, 1), (3, 5, 2)]
    claims = [f"import {MODEL}", "open Warpdrive.Raster Warpdrive.RasterWork"]
    for along, swizzle, shape in product("mn", (1, 3, 8), shapes):
        mapping = Raster(along, swizzle)
        space = mapping.bind(shape)
        words = []
        for index in range(mapping.count64(space)):
            keep, (m, n, layer), _ = mapping.decode(index, space, None)
            assert keep
            words.append(f"⟨{m}, {n}, {layer}⟩")
        claims.append(
            f"example : let s : Shape := ⟨{space[0]}, {space[1]}, {space[2]}⟩; "
            f"(List.range s.count).map (decode .{along} s {swizzle}) = [{', '.join(words)}] := by decide"
        )
    check_module("\n".join(claims), (MODEL,), None)
