# What the plain TMA launch supplies

[`TmaLaunch.lean`](Warpdrive/TmaLaunch.lean) checks the metadata for the
`single` case of [`test_tma_check_accepts_matching_atoms`](../../test/warpdrive/test_warpdrive_hardening.py).
`compile_tma_toy` uses a symbolic row count divisible by 64; `run_tma_toy` supplies
`n=7`, three source tiles, delay zero, a contiguous `192×64` BF16 source (24,576 B), and
14 contiguous FP32 output slots (56 B). One CTA in a `(1,1,1)` cluster runs 64 threads.
Its rank is zero: lane zero of warp one writes slots `0..6`, not the spare seven slots.
`fixtureValid` instantiates these dimensions with **illustrative** aligned addresses.

**Evidence for the schema.** Repeating the [witness compile](Witness.md#reproduce) with
`CUTE_DSL_KEEP=ir,ptx` reproduced the baseline PTX byte for byte. Clean MLIR gives
`BF16_RN`, `copy_bits = 65536`, tiled mode, one CTA, source element strides `(64,1)` and
shared strides `(64,1,4096)`. The host IR passes `cute.kernel_smem_size` as
`dynamicSmemBytes`; `compiled.export_to_c(..., function_name="launch")` and `objdump -dr`
show `0x4080` (16,512) stored at launch-config offset 24 on this aarch64 build.
The PTX declaration `.extern .shared ... []` alone does **not** give that size.

| CTA-relative byte range (end exclusive) | Contents |
|---|---|
| `[0,16)`, `[16,32)` | Two FULL, then two EMPTY, 8 B per mbarrier |
| `[32,128)` | Alignment padding |
| `[128,8320)`, `[8320,16512)` | Two unswizzled BF16 payload stages |

`sharedBounds`, `sharedAlignment` and `nonoverlap` cover all six objects. `fillCoverage`
proves that every byte of a stage belongs to a transferred cell. `physicalFootprint` is
an **iff** for each cell and each endpoint load: subtract the 128-byte prefix to obtain
exactly the two bytes in `TmaPayload.scalar`. The one-byte-short launch is rejected.

**Address arithmetic.** In [PTX tiled mode][tile] the box starts at signed coordinates
`(0,64*(i % tiles))` in **(column,row)** order. The schema fixes a `64×64` box, unit
traversal, 2-byte elements, a 128-byte row stride, no interleave and no swizzle.
`coordinate` proves the 32-bit signed remainder and left shift yield that row;
`sourceBounds` includes the complete last element, not just the origin. The sufficient
domain requires `tiles>0`, `rows=64*tiles<2^31` and `0≤n<2^31`. No OOB fill is needed.
`resultBounds` proves the widened multiply and pointer add do not wrap;
`sourceResultApart` excludes a result write aliasing any source cell.

**Not certified by metadata.** [PTX 9.4][map] defines a 128-byte **opaque** tensor map;
[the copy instruction][copy] reads it through the tensormap proxy. The entry has a
64-aligned, by-value 128-byte parameter; this is not a decoding of its contents.
`MapBound` expressly requires an external interpretation under which those bytes denote
the schema and actual source address. Device-compatible addresses, live readable source,
private writable result and CTA shared allocations of the stated sizes, correct argument
packing and descriptor visibility/lifetime remain launch obligations. Since PTX 9.5, a launch
that relies on out-of-bounds fill also owes a *small* descriptor allocation class, or an
accessible large-class range ([SpecVersions.md](SpecVersions.md)). Neither recompiling
the host nor proving `fixtureValid` proves them for an invocation. No GPU run, numeric
result, synchronization or progress follows from these spatial proofs.

[tile]: https://docs.nvidia.com/cuda/archive/13.4.1/parallel-thread-execution/index.html#tensor-tiled-mode
[map]: https://docs.nvidia.com/cuda/archive/13.4.1/parallel-thread-execution/index.html#tensor-tensormap
[copy]: https://docs.nvidia.com/cuda/archive/13.4.1/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cp-async-bulk-tensor
