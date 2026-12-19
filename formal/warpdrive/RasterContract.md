# The raster contract: every tile exactly once

[`Warpdrive.Raster.RasterContract`](Warpdrive/Raster/Spec.lean) is a closed proposition,
proved by [`Warpdrive.Raster.rasterContract`](Warpdrive/Raster/Proof.lean). For **either
orientation, every bound shape and every positive swizzle**, including 1, decoding indices
`[0, m*n*l)` is a bijection onto the box of `(m,n,l)` tile coordinates:

- `inside`: every valid index names a tile in the box.
- `covers`: every tile in the box has a valid index.
- `unique`: equal tiles from valid indices imply equal indices.

Empty shapes have no valid index or tile. The claim is per **logical index**, not per CTA:
cooperating ranks of a cluster intentionally receive the same work. A schedule still owes
exactly-once index assignment, as in [the static schedule proof](KernelContracts.md).

## Source and scope

The model follows [`Raster.decode`](../../attn_gym/warpdrive/scheduling.py) at `8067d60b`.
`swizzle = 1` uses [`Shape.item`](Warpdrive/RasterWork.lean) in the requested orientation;
otherwise [`RasterBand.item`](Warpdrive/RasterBand.lean) uses the actual final band width.
The proof uses their existing inverses, `Shape.linear` and `RasterBand.rank`. Neither inverse
appears in the statement. See [the ragged-band example](RasterBand.md) for the arithmetic.

This is [grade M](Verified.md). Inputs are already bound,
with natural-number arithmetic. The caller owes launch admission and representable operations.
The model excludes binding, machine arithmetic, generated code, filtered or limited streams,
progress and stores. A terminal index is not work, even if the implementation computes
unused words speculatively.

## Controls and fidelity

[Controls](Warpdrive/Raster/Controls.lean) checks three faults: a padded last band loses tile
`(1,8,0)` and leaves the box at index 18; discarding the layer repeats a tile at indices 0
and 6; changing the contract to include the end admits an out-of-range layer.
`zero_swizzle` shows why the width must be positive: index 3 leaves a 2×3×1 box.
[The CPU test](../../test/warpdrive/test_formal_raster_spec.py) compares all 426 valid
Python results across 30 cases with Lean's `decode` on the same bound inputs. It checks order
as well as coverage, not CuTeDSL lowering. From the repository root:

```sh
export PATH=$HOME/.elan/bin:$PATH
(cd formal/warpdrive && lake build)
.venv/bin/python -m pytest -q test/warpdrive/test_formal_raster_spec.py
```

## Review record

- **Verdict:** accepted for bound static extents, Nat arithmetic, valid indices, either
  orientation and positive swizzle, grade M.
- **Statement revision:** `635e82f5`; reviewed by an independent agent, not the proof
  author, following [SpecReview.md](SpecReview.md).
- **Source:** `scheduling.py:Raster.decode` at `8067d60b` (unchanged at review).
- **Evidence:** build and CPU comparison passed. Order is tested, not proved; machine
  arithmetic and lowering are excluded.
