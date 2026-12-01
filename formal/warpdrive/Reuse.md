# Does one handoff proof pay for a second kernel?

**Yes for this handoff, with a boundary.** Two independent users share one ring
contract; neither supplies a barrier proof or a list of its read offsets. A trusted
Python checker extracts and checks their actual PTX uses for a specified launch;
Lean checks the model. This is not an end-to-end proof of the Python checker, a
kernel's output values, or the correspondence between PTX and hardware.

## Experiment contract

Keep the producer/consumer mechanism fixed: one CTA, two 8,192-byte BF16 stages,
TMA producer, generic lane-zero reader, all 32 consumer lanes return EMPTY. Change
what the reader computes and which physical halfwords it touches. Success requires:

1. The same opt-in primitive lowers first use without a wait on a fictitious previous
   phase; later waits retain their acquire and no timed wait assumes a uniform predicate.
2. Analyze the *emitted* code of both independently written users. Do not whitelist
   the second PTX listing or take either user's annotated read offsets on trust.
3. Instantiate the same Lean ordering result with extracted read offsets, with zero
   kernel-specific barrier proofs. Report the extraction trust and launch bounds.
4. Reject an actual misplaced or wrong-stage load and a missing synchronization site.
   A successful run or a clean diagnostic alone does not meet this criterion.

Failure to meet a criterion is a result. This is a feasibility test, not a throughput
benchmark or a race-freedom verdict for all Warpdrive kernels.

## The two users and a bug the existing checks missed

| sm_100a PTX 9.4 input | BF16 elements read (zero based) | What the checker learned |
| --- | --- | --- |
| [Existing TMA toy](fixtures/reuse-first.ptx) | 0, 4095 | Two endpoint loads during each FULL lease; a weighted difference is written to output. |
| [InteriorSample](fixtures/reuse-second.ptx) | 1093 | An independently written [SmemPlan/StageView kernel](experiments/second.py) reads tile coordinate (17,5) and widens it to FP32. No per-user synchronization proof. |
| Recompiled held-out sample at (9,31) | 607 | Same tool and theorem, no checker edit. Its PTX accesses byte 1342 from shared root: 128 + 2 × 607. |
| [InteriorSample retaining the view after release](fixtures/reuse-after-release.ptx) | **rejected** | PTX line 134 reads after the reader's fence (128) and EMPTY arrival (130). The next producer may already refill the same storage. The mutant was compiled, **not launched**. |

On the source mutant the original checks reported TMA bytes `verified` and liveness
`no deadlock found`, with no alias or fence finding. CUTracer static lint at `911dba6`
also returned zero findings on that PTX. These diagnostics don't promise the property
being tested. The new check distinguishes *taking a view* from *executing its load*.
It also rejects a wrong-stage pointer, absent proxy fence, misaddressed FULL barrier,
wrong EMPTY contribution, and a broken first-lap guard once the launch wraps. Kernel
numerics have separate oracles: a wrong load **within a valid lease** can still pass.

## What runs once, what runs per kernel

- **Once per primitive.** The reusable slot theorem handles publication, retirement and
  wrap; the [generic reader model](Warpdrive/SharedReader.lean) takes *data*: geometry,
  an ordered list of in-tile load occurrences and the handoff. The reader owns its
  successful FULL wait, its generic loads, its proxy fence, and its EMPTY arrival. A TMA
  issue is not completion. The [PTX interpretation obligations](OrderAudit.md) remain.
- **Once per supported use and launch signature.** [The extractor](experiments/reuse.py)
  parses the complete module; even unreachable instructions must be in the typed dialect.
  It interprets the entry warp shuffles together, then explores each of 64 lanes' paths
  using fixed-width integers and address provenance. Elections fork taken/not taken;
  unknown data or clock predicates fork both ways. The only summarized poll is an exact,
  side-effect-free retry of the same wait until true. All matched collective sites,
  barrier addresses/counts, 8,192-byte copies, per-lane wait/release order, fence and
  touched bytes are checked. A known state with no route to return is rejected; a
  possible return is **not** a liveness proof. Nothing reads source annotations to decide
  where the load happened.
- **Still trusted.** The caller supplies the actual launch (one CTA with two full warps),
  source tile count, disjoint live input/output allocations, 16,512 bytes of backed
  shared storage, and an initialized/visible unswizzled 64×64 BF16 tensor map. The
  checker pins the PTX parameter layout but cannot decode or authenticate the driver's
  opaque descriptor. It models the instruction semantics, not ptxas/SASS. This version
  supports one reading lane and a positive concrete iteration count up to 32. Choosing
  an ABI is not permission to certify a different invocation. Success for n=1 says
  nothing about a reuse wait first reached at n=3.

**Where the proof stops.** [SharedReaderRun.baseline](Warpdrive/SharedReaderRun.lean)
handles any finite run of the two-stage phase model, with an arbitrary ordered list
of reads (including duplicates). It derives same-cell ordering from actual matching
phase events and separate generic↔async endpoint rules. The generated Lean example
specializes that result and checks a non-vacuous wrap via `mutantAtWrap`
for the supplied profile. The Python program checks that the emitted per-lane PTX
uses the required protocol at the stated bound. It does **not** produce a machine-checked
proof that all concrete PTX executions map to those phase runs. In particular, the
old two-load fixture's full Device/Beats simulation is not an ISA semantics for an
arbitrary reader. This is proof reuse with a trusted checker, not a verified compiler.

## Run it

From the repo root with the worktree environment and the pinned Lean/Lake on PATH:

```sh
(cd formal/warpdrive && lake build)
.venv/bin/python -m formal.warpdrive.experiments.reuse formal/warpdrive/fixtures/reuse-second.ptx --abi interior --iterations 7 --source-tiles 7
```

To reproduce the negative control, run the same command with
`formal/warpdrive/fixtures/reuse-after-release.ptx`. For the first fixture use `--abi toy`
and e.g. `--source-tiles 3 --iterations 7`. The JSON identifies the PTX digest, ABI,
launch and BF16 indices. Lean checking is the default; `--extract-only` inspects the emitted footprint with no checked verdict. `--emit-lean File.lean` exports a named `handoff` theorem to a new file. See the [optional author contract](Extend.md) for separately checked output placement; neither the file nor its hash proves extraction sound.

## Does it cost anything?

GB300, native sm_103a, PyTorch 2.16.0.dev20261126+cu134, CUDA 13.4, CuTeDSL 4.8.1.
Identical fixed pointers and outputs verified against the oracle before timing. One
64-thread CTA, two stages, one GPU reservation; warm CUDA graphs of 128 launches, 48
warm replays per variant, 31 alternating paired rounds of four replays. Values below
are medians in µs/launch (negative paired delta means reuse was faster).

| Kernel | Iterations | Default | Reuse | Paired delta, ns/launch [p10,p90] |
| --- | ---: | ---: | ---: | ---: |
| Toy | 7 | 2.482 | 2.456 | −26.0 [−29.9,−24.1] |
| Toy | 31 | 6.916 | 6.888 | −27.9 [−31.9,−24.0] |
| InteriorSample | 7 | 2.034 | 2.008 | −26.1 [−30.2,−22.2] |
| InteriorSample | 31 | 4.978 | 4.966 | −11.9 [−13.9,−9.8] |

No measured kernel penalty in those four toy cases. This is not a throughput result
for attention. sm_100a PTX was compiled and inspected, **not** run on GB300: a forced
sm_100a preflight failed with no kernel image, so numerical, timing and CUTracer runs
used the native sm_103a build. The matched CUTracer `911dba6` runs of the safe kernels
were clean (toy 1/3/9 iterations; interior 0/1/7), with coverage of its races,
completion, counters and init rules. We also fed the *actual sm_103a PTX from the
CUTracer bundles* through the same extractor and Lean instance (toy n=9; interior
n=7). Both admitted the same BF16 lists. The paired cubins were byte-identical to
the respective traced cubins (SHA-256 prefixes `3195d53d` and `6320a18b`). This
narrows the artifact-identity gap; one trace still cannot prove all executions.

Offline CPU cost is different: five in-process repetitions after one warmup of
`analyze` on the checked-in sm_100a PTX (aarch64, Python 3.13, source tile counts
3 and 32; excludes I/O, compilation and Lean startup). Median milliseconds for
n=1/7/32: **17/84/431** for the toy and **15/73/373** for InteriorSample. Those
numbers explain why we would cache checks offline or prove loop induction rather
than run this Python explorer on a dispatch path.

**Verdict.** The useful check is against emitted memory effects, not the presence of
an annotation or wait opcode. The shared theorem pays off on the second instance of
the *same* mechanism; it does not make new mechanisms free. The checker is far larger
than either kernel and repeats work per concrete bound. Run it at build/test time,
not per launch. For production, export physical effects alongside the lowering and
validate their correspondence parametrically; reject raw escapes and unsupported
roles. A good next bar is admitting a real multi-reader kernel **without** adding
another kernel-specific state machine.
