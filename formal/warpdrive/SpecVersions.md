# Which PTX ISA the proofs are written against

**Write the semantics against PTX ISA 9.5. Keep the instructions to the `.version` the
toolchain emits, which is still 9.4.** The memory consistency model (chapter 8) is not
selected by a module's `.version` directive. It applies to all PTX on `sm_70` and later, so
the newest text is the one to cite. A 9.4 module may not use an instruction or qualifier
introduced in 9.5. Re-auditing against 9.5 **changes no Lean theorem and no
interpretation obligation**. X1a–X6 in [OrderAudit.md](OrderAudit.md) stand as written.
The 9.5 text still has no generic↔async clause in proxy-preserved base causality.

## The 9.5 re-audit

Sources: the archived [PTX ISA 9.4][ptx94] (CUDA 13.4.1, SHA-256
`e9e398f342f2882e816c76b62a93cfc1ce7321234e0bf9c74f298f318063517f`, the copy the audit used)
and the archived [PTX ISA 9.5][ptx95] (CUDA 13.5.0, SHA-256
`3a4fe2a0dff0320a46e140b52d913839c8cd3dc0227b9809a46e116ab5b0a0a3`). The live
`docs.nvidia.com/cuda/parallel-thread-execution/` page differs from the 13.5.0 archive only
outside its sections. The comparison takes each `<section id>`'s own text with whitespace
normalized; subsections are compared separately. A cited anchor that is not a section is
compared through its enclosing section. Of 743 sections, 177 changed and 7 were added. The version heading was renamed. All 52 anchors cited under `formal/warpdrive` still exist.

**Unchanged** (normalized text identical) are the sections our derivations rest on:

- **Memory model:** causality order, memory synchronization, conflict and data races,
  release/acquire patterns, mixed-size limitations, strong proxy accesses, async proxy,
  program order of async operations.
- **mbarrier:** init, primary phase, phase completion, test/try wait, arrive.
- **TMA:** the bulk tensor copy and its completion mechanisms.
- **Control and fences:** `elect.sync`, `bra`.
- **tcgen05:** every memory-consistency subsection, `commit`, `wait`, the thread-sync fences,
  dense `mma` and both descriptors. The changes to `mma.sp`, `mma.ws` and the MXF4 packing
  are spelling and syntax fixes.

The [bootstrap result](Bootstrap.md) therefore still holds: the documented wait window
does not name a first-use parity of 1, and the uniformity requirement of `bra.uni` is
unchanged.

The changed sections fall into two groups. Most are spelling fixes ("modelled" → "modeled",
"behaviour" → "behavior"), corrected examples and directive boilerplate. Four changes affect
statements here:

| 9.5 change | Effect on this tree |
| --- | --- |
| [`cp.async.bulk.wait_group`][wait-group] gains `.sync_restrict::proxy::async`, which "only orders async-proxy global and shared memory accesses before subsequent async-proxy accesses; not before subsequent generic-proxy accesses." | No change. [BulkStore](BulkStore.md) credits only `.read` waits, and only for older groups' source reads; a generic overwrite still needs a handback. Warpdrive does not emit the new form. If it ever does, that wait must not credit a generic reuse. |
| [`fence`][membar] gains `fence.alias.sync_restrict::read.release.sys`, a release of prior reads through the generic↔generic alias fence. | No change. X1a concerns `fence.proxy.async`. Alias fences appear only in clause 3 of proxy-preserved causality, which we do not use. |
| [tcgen05 canonical layouts][canon]: the K-major shapes change from `((8,m),(T,2k))` to `((8,m),(T,2))`. | Agrees with [GemmOperand](GemmOperand.md): each K16 BF16 issue reads two 16-byte chunks (`T = 8`), 32 bytes per row. The decoder already restricts each issue to K16. |
| [`tcgen05.alloc`][alloc]: increasing `nCols` between two allocations in one CTA, or an `nCols` outside Table 58, is now stated as undefined behavior (was "should not"). | No change. Warpdrive allocates once per CTA and relinquishes the permit. [TmemRetire](TmemRetire.md) models the next allocation as another CTA's. |

**Two new host-side premises**, outside the proofs:

- **TMA out-of-bounds with a large allocation class.** A TMA out-of-bounds access through a
  tensor map whose allocation class is *large* is undefined unless
  `[global_addr, global_addr + CU_DEVICE_ATTRIBUTE_TENSOR_MAP_LARGE_ALLOC_MIN_SIZE)` is
  accessible ([OOB access][oob]).
- **Who it affects.** Ragged-edge launches rely on out-of-bounds fill: the JointGemm
  13-K-tile case, and any `Gemm()` whose problem size is not a tile multiple. They now carry
  this premise on the driver-encoded descriptor, alongside the opaque tensor map already
  listed in [Launch.md](Launch.md).
- **Not covered by the spec.** `tensormap.replace` defaults a replaced global address to
  *small*. PTX does not state the class of a descriptor encoded on the host.

## Can the toolchain emit 9.5?

**Not with any CuTeDSL available to this repository.**

- **4.9.0 still emits 9.4.** The newest `nvidia-cutlass-dsl` resolvable from the configured
  indexes, 4.9.0, bundles the same NVVM as 4.8.1 (CUDA 13.4.59, NVVM 23.0.0).
- **Not a supported pin.** `pyproject.toml` here and on `main` pins `<4.9`.
- **Not needed for the semantics.** No proof relies on a 9.5 instruction.

Each kernel was compiled for `sm_100a` and never launched, under both versions, each in its
own `uv` environment:

| Kernel (fixture) | 4.8.1 | 4.9.0 PTX | Checker on 4.9.0 output |
| --- | --- | --- | --- |
| TMA toy ([tma-toy.ptx](fixtures/tma-toy.ptx)) | byte-identical | differs | `warpdrive-check`: UNSUPPORTED (exact recognizer, by design) |
| Reuse toy ([reuse-first.ptx](fixtures/reuse-first.ptx)) | byte-identical | differs | `reuse --abi toy`: refused, kernel parameter list changed (one fewer 16-byte parameter) |
| InteriorSample ([reuse-second.ptx](fixtures/reuse-second.ptx)) | byte-identical | differs | `reuse --abi interior`: **checked in model**, same BF16 read `1093` |
| InteriorSample read after release | byte-identical | differs | `reuse`: **refused**, now at PTX line 132 |
| Default `Gemm()` ([gemm-default.ptx](fixtures/gemm-default.ptx)) | byte-identical | differs (111,860 B) | `gemm_handoff`: refused, barrier initialization outside its reviewed envelope |
| JointGemm ([JoinedEvidence](JoinedEvidence.md), `826ca984…`) | byte-identical | differs | `joined_evidence`: refused at line 108; the same `mbarrier.init` moved to line 109 |

**Unchanged across the version change:** under 4.9.0 the default lowering still makes the
first EMPTY wait with parity 1 and retries it through `@P1 bra.uni`.

**What the table shows.**

- **Survived:** only the extractor that interprets emitted effects ([Reuse](Reuse.md))
  admitted a new compilation of the same kernel unchanged, and it still rejects the
  compiled use-after-release.
- **Refused:** the exact recognizer, the pinned ABI, the reviewed envelope and the
  line-numbered binding all refuse 4.9.0 output. Refusing is their documented behavior on
  unaudited code, but it means each CuTeDSL update needs a new audit.
- **Next step:** this is the gap that a proved extractor or a per-compile export of
  Warpdrive's protocol would close.

## Reproduce

```sh
mkdir -p agent_space/ptx95 && cd agent_space/ptx95
curl -sSLo ptx94.html https://docs.nvidia.com/cuda/archive/13.4.1/parallel-thread-execution/index.html
curl -sSLo ptx95.html https://docs.nvidia.com/cuda/archive/13.5.0/parallel-thread-execution/index.html
sha256sum ptx94.html ptx95.html
```

Then compare the two pages section by section as described above, and read every changed
section: a spelling fix and a new rule look the same to a diff.

For the toolchain comparison, build a side environment as in the `worktree-env-setup`
skill. Add `--override` with `nvidia-cutlass-dsl[cu13]==4.9.0` and the `linear` extra,
which brings `apache-tvm-ffi`. Then rerun each fixture's documented capture command with
that interpreter, `CUTE_DSL_ARCH=sm_100a` and `CUTE_DSL_NO_CACHE=1`.

[ptx94]: https://docs.nvidia.com/cuda/archive/13.4.1/parallel-thread-execution/index.html
[ptx95]: https://docs.nvidia.com/cuda/archive/13.5.0/parallel-thread-execution/index.html
[wait-group]: https://docs.nvidia.com/cuda/archive/13.5.0/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cp-async-bulk-wait-group
[membar]: https://docs.nvidia.com/cuda/archive/13.5.0/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-membar
[canon]: https://docs.nvidia.com/cuda/archive/13.5.0/parallel-thread-execution/index.html#tcgen05-canonical-layouts
[alloc]: https://docs.nvidia.com/cuda/archive/13.5.0/parallel-thread-execution/index.html#tcgen05-instructions-tcgen05-alloc-dealloc-relinquish-alloc-permit
[oob]: https://docs.nvidia.com/cuda/archive/13.5.0/parallel-thread-execution/index.html#tensor-tiled-mode-oob-access
