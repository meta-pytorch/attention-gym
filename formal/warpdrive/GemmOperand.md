# Which shared bytes does each MMA read?

In the default [`Gemm()` capture](fixtures/gemm-default.ptx) every one of the four K16
`tcgen05.mma` issues of a stage reads only bytes that stage's two TMA copies fill, the four
issues partition those bytes, and no issue touches another stage's slot. This holds for
each of the three stages at every shared root that is a multiple of 1024 and keeps the
kernel's 148,480 shared bytes below 2^18 (112 roots, including the capture's 0 and the
native trace's 1024). [`check_turn`](experiments/gemm_operand.py) checks it from the actual
descriptor operands, so a last issue that names another live stage is refused even when
the commit, the issue count and the first three operands are unchanged.

The [tests](../../test/warpdrive/test_formal_gemm_operand.py) run the check on the
capture's layout written as a formula of the root. [`gemm_handoff.py`](experiments/gemm_handoff.py)
passes it the operands the loop extractor reads from the PTX at one root, and an untracked
interpreter ([below](#validation-not-in-the-tracked-tests)) tied the formula to the emitted
dataflow at all 112.

This is an address claim. When the reads happen relative to the EMPTY commit is the
subject of [MmaHandoff.md](MmaHandoff.md) and the [ISA audit](MmaIsa.md).

## What the capture encodes

| Emitted | Decoded ([Table 49][smem], [Table 51][idesc]) |
| --- | --- |
| `and.b32 …, 16320` of `(root + 1024) >> 4` and `(root + 50176) >> 4` (L129, L133) | Start fields of A and B stage 0. The mask drops the low 10 address bits, so the root must be 1024-aligned. |
| `or.b64 …, 4611756662049538048` = `0x4000404000010000` (L2771, L2773) | Swizzling mode 2 (128-byte), fixed `0b001`, base offset 0, relative mode, SBO 1024, the unused K-major LBO as 1. |
| `stage << 10` and `stage << 11` added to the low word (L2812, L2814) | 16,384 bytes per A stage, 32,768 per B stage: the TMA destinations `root + 1024 + (stage << 14)` and `root + 50176 + (stage << 15)` (L2745, L2753). |
| `+2`, `+4`, `+6` on both start fields (L2833, L2836, L2847, L2849, L2858, L2859) | 32 bytes along K per issue: sixteen BF16 columns of each 128-byte row. |
| `138413200` = `0x08400490`, or `138421392`, each optionally `| 16384` (L2816, L2817) | Dense, D F32, A and B BF16, both K-major, N 256, M 128, K 16. Two launch flag bytes select only the negate bits 13 and 14, which do not move the footprint. |

## Footprint

Row `r` of an operand with start `s` is the 32 bytes at `s + (r // 8) * SBO + (r % 8) * 128`
([canonical K-major layout][canon]; PTX 9.5 writes this per-issue K-major shape as
`((8,m),(T,2))`, see [SpecVersions.md](SpecVersions.md)). Its two 16-byte chunks then move by the swizzle of
the absolute address, bits [4, 7) xor bits [7, 10), because base offset 0 places the
pattern on a 1024-byte boundary. The decoder refuses any descriptor outside this form:
another swizzling mode, absolute leading address, nonzero base offset, a stride offset
that is not a multiple of 1024, a K slice that leaves row 0 of its atom, or an address
past 2^18. A operands have 128 rows (4,096 bytes per issue), B operands 256 (8,192).

For one stage use `check_turn(fills, mmas, others)` requires:

1. one A and one B fill, armed on the same FULL word and disjoint;
2. every other FULL word's fills disjoint from them, and the same word only ever armed
   for the same slot;
3. each operand's chunks inside the fill of its own tensor map;
4. no chunk read twice, and the issues together reading the whole fill.

Addresses are absolute shared bytes. Add the root to root-relative TMA destinations and
barrier words before the call.

## Premises and limits

- **Tensor map boxes.** A copy's byte count is in the launch's tensor map, not in PTX. The
  check takes parameter 1 as a 128 x 64 and parameter 3 as a 256 x 64 BF16 box with 128-byte
  swizzle, so a fill is `rows * 128` contiguous bytes. The emitted `expect_tx` of 49,152
  and the host `Gemm()` tile agree with the sum; neither proves the split.
- **Semantics.** The footprint is the ISA's layout of the source matrix: a may-read set, not
  a record of bus transactions. The absolute-address swizzle for a start inside an atom
  follows Table 50 and the hardware-measured model in CUTracer `911dba6`
  (`python/cutracer/check/tmem.py`).
- **Scope.** One CTA, `cta_group::1`, `.kind::f16`, `collector::a::discard`, targets
  `sm_100a`/`sm_103a`. Other kinds, MN-major operands, 2-CTA groups and collector reuse
  are refused or not modeled.

## Validation not in the tracked tests

- An independent interpreter of the capture's register dataflow (reaching definitions over
  the control-flow graph, one loop cursor per role) evaluated the wait, arm, copy, MMA and
  commit operands of both role loops for all 112 roots. Its descriptors, fills and FULL
  and EMPTY words equal the layout used by the tests, and `check_turn` accepted every
  stage. Text mutants of the capture were refused: the last A or B operand moved to the next
  stage, a repeated or row-crossing K slice, the B stage shift, the swizzle constant, a moved
  TMA destination, the `expect_tx` count, the commit word and the consumer's FULL word.
- The footprints equal CUTracer `911dba6`'s `_operand_ranges` on all 2,688 operands.

[smem]: https://docs.nvidia.com/cuda/archive/13.4.1/parallel-thread-execution/index.html#tcgen05-shared-memory-descriptor
[idesc]: https://docs.nvidia.com/cuda/archive/13.4.1/parallel-thread-execution/index.html#tcgen05-instruction-descriptor
[canon]: https://docs.nvidia.com/cuda/archive/13.4.1/parallel-thread-execution/index.html#tcgen05-canonical-layouts
