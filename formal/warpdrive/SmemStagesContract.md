# One SMEM buffer, all its stages

**[Grade H](Verified.md):** this proves host allocation geometry, not kernel accesses. [`SmemStages.StageContract`](Warpdrive/SmemStages/Spec.lean)
is a closed proposition, proved by [`stageContract`](Warpdrive/SmemStages/Proof.lean).
For every profiled view, every valid stage has a nonempty half-open span in its root,
with the requested start alignment. The span covers every modeled physical element byte,
including after SW128. Earlier spans end at or before later ones start. An out-of-range
ordinal has no span. No iteration, scheduling or progress assumption is involved.

## Inputs and obligations

- `storage.py:allocate`, `_stage_stride` and `ResolvedBuffer.stage_span` supply the
  source calculation. [`SmemPlan`](SmemPlan.md) already models projection, root-relative
  placement, affine coordinates, pointer swizzling and byte lanes. We reuse `View.span?`
  and `View.span_sound`. The new result derives **existence and order for all stages**
  from layout inputs, without assuming that any individual span check succeeded.
- `Profile` requires one non-unit stage leaf, a pitch in elements beyond the largest tile
  offset, and a root large enough for the layout, not for trailing padding. The caller
  supplies an actual root address and a positive alignment dividing it and the **byte**
  pitch. An allocation's alignment alone is not a promise about later stages.
- Plain layouts and `S<3,4,3>` are covered. SW128 needs whole 128-byte blocks and an
  element-aligned base. Layouts are static, nonnegative, zero-offset and byte-addressable.
  This does not validate registered partitions, actual allocator placement, descriptor
  alignment, vector instructions, or ordering between aliases. Two views of one root
  still need a cross-view check such as `otherStagesSeparate`.

## Evidence

[`Controls`](Warpdrive/SmemStages/Controls.lean) starts with three padded FP32 tiles.
`baseOnly` exposes an unaligned middle stage, `shortRoot` removes the final byte,
`shortPitch` exhibits byte 192 in two stages, and `partialBlock` shows SW128 moving a
pointer out of the plain interval. The proof uses only standard Lean axioms.

[`test_formal_smem_stages.py`](../../test/warpdrive/test_formal_smem_stages.py) runs
CuTeDSL 4.8.1 in a CPU MLIR context. Lean resolves the same declarations at base zero
and checks the observed root, sizes and every span through the first invalid index:
padded root, first-axis alias, wider nested SW128 alias, overlapping stride and singleton.
`none` means no certificate, not necessarily a collision. No device instructions run.
The three certified buffers instantiate `Profile` and `Contract` with the allocator's
stage count and pitch. The short pitch and singleton fail `Profile`. `wholeBlocks` also
instantiates SW128 at a nonzero base. Source: `storage.py` at `b29aa08f`.

```sh
export PATH=$HOME/.elan/bin:$PATH
(cd formal/warpdrive && lake build)
CUTE_DSL_ARCH=sm_100a .venv/bin/python -m pytest -q test/warpdrive/test_formal_smem_stages.py
```

## Review record

- **Verdict:** accepted for [static, zero-offset, byte-addressable views with one non-unit
  stage leaf, plain or `S<3,4,3>`, caller-supplied root address and stage alignment; grade H].
  Independent re-review, not by the proof author, following [SpecReview.md](SpecReview.md),
  2026-12-19 at `b63a5b11`. The first review required changes.
- **Statement revision:** `47379f31`, unchanged since the first review.
- **Source:** `storage.py` at `b63a5b11`. `7ad1e547` changed `allocate` after the `b29aa08f`
  pin above: `_swizzle_preserves_alignment` replaced the element-misalignment guard. Old and
  new guards both accept every plain layout and every `S<3,4,3>` layout with elements of at
  most 16 bytes, so the modeled rows are unaffected. Allocator placement stays excluded.
- **Required items closed:** the test now proves `Profile` and `Contract` for the three
  certified allocations and refutes `Profile` for the short pitch and the singleton;
  `wholeBlocks` instantiates SW128 at base 128; the pin is reachable; the grade is H.
  `notContiguous` is the wrong-contract control.
- **Evidence:** `lake build` passed, with `stageContract` on standard axioms only.
  `test_formal_smem_stages.py` passed without skips.
- **Open, not blocking:** move the source pin above to `7ad1e547`. `Profile.depth` is still
  unnecessary: the singleton is rejected by `stage`, not by `depth`. The test's `Profile`
  instances sit at base zero, so only `wholeBlocks` exercises a nonzero `align ∣ base`.
