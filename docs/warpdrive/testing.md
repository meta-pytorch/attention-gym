# Testing

[Back to warpdrive](index.md)

This page says what each warpdrive kernel needs and which suites to run. Setup and the
commands for another CuTeDSL version are under [Tests](index.md#tests).

## Every new or ported kernel

- **Checked build.** Run a separate `checked=True` build against the numerical oracle on
  representative inputs: zero inner-loop trips where legal, one trip, and enough trips to wrap
  the pipeline, including a ragged tail where supported. Bounds checks only cover executed
  accesses. Inspect `op.checks()` after compilation. Use strict alias and liveness checks when
  applicable.
- **Production PTX.** Capture fresh production PTX for each distinct memory or synchronization
  protocol. Run the applicable [PTX checks](dropping-down.md) and `cutracer lint` from the
  `drisspg/CUTracer` fork. For TMEM, pass `teardown_barrier=TMEM_TEARDOWN_BARRIER_ID` to
  `check_tcgen05_sync`, and run `check_tmem_handoffs`. For `cp.async`, run `check_cp_async_handoffs`. Inspect findings and coverage gaps: a clean lint is not a runtime
  verdict.
- **Race tracing.** For new or changed async handoffs or TMEM lifetimes, trace those boundary
  cases with `cutracer races-run`, using a matching fork CLI and native library. Then inspect
  `cutracer races-coverage`. Record the revision, inputs and uncovered rules. If the tool or
  hardware is unavailable, report a validation gap, not a pass.

## Suites

Pick the smallest suite that covers the change. Run bigger tiers only when asked or before
landing core synchronization or scheduling changes.

- **Every change** (about 45 s cold, 22 s with a warm compile cache on a GB300):

    ```bash
    pytest -n 12 test/warpdrive test/profiler test/warpdrive_fuzz
    ```

    Tests marked `fuzz` are skipped by default (`addopts` deselects the marker). The unmarked
    regressions in `test/warpdrive_fuzz/test_static.py` are compile-only and run here.

- **Quick fuzz** (about 2-3 min; on request or before landing layer changes):

    ```bash
    pytest -n 12 -m fuzz test/warpdrive test/warpdrive_fuzz
    ```

    It includes the mutant check: each synthetic layer bug in
    `test/warpdrive_fuzz/runtime_mutants.py` must fail or hang its listed test. Four hang by
    design, 90 s each.

- **Request-only.** Beyond the targeted checks above, long campaigns, sanitizer or CUTracer
  runs, and SASS or performance A/Bs run only on request.
    - Fuzz campaigns: `tools/warpdrive/fuzz_warpdrive.py {static,mutate}` (compile-only). See
      the [fuzz harness guide](https://github.com/meta-pytorch/attention-gym/blob/main/test/warpdrive_fuzz/README.md).
    - SASS: `CUTE_DSL_ARCH=sm_100a python tools/warpdrive/warpdrive_sass.py dump OUTDIR`
      records the seven standard configs. `compare BEFORE AFTER` gates on PTX and compiler
      identity and prints SASS diffs; `--strict-sass` also requires identical SASS. ptxas can
      assign registers differently from identical PTX, so a SASS-only diff with identical PTX
      is not a code change.

Fuzz report labels name cases in `test/warpdrive_fuzz/{static,mutate}.py`. They are not a
public error-code API.
