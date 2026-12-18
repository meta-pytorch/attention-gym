# Attention Gym

A collection of examples and tools for PyTorch's `flex_attention` API (`torch.nn.attention.flex_attention`).

## What This Repo Provides

- **Masks** (`attn_gym/masks/`) — `mask_mod` functions and `BlockMask` builders; see
  [`docs/masks.md`](docs/masks.md) for the full list.
- **Score mods** (`attn_gym/mods/`) — `score_mod` functions; see [`docs/mods.md`](docs/mods.md).
- **Linear attention** (`attn_gym/linear/`) — KDA and GDN chunked/recurrent operators and short
  convolution, with reference, Triton, CuTeDSL, and cuDNN-frontend-derived warpdrive backends; see
  [`docs/linear.md`](docs/linear.md).
- **Sparse attention** (`attn_gym/sparse/`) — `lightning_indexer` Top-K selection,
  `gather_attn`, and `paged_sparse_decode`; see [`docs/sparse.md`](docs/sparse.md).
- **Distributed** (`attn_gym/distributed/`) — copy-engine all-gather and point-to-point channels over
  symmetric memory, used by the context-parallel attention example.
- **Utilities** (`attn_gym/utils.py`) — helpers for visualizing and debugging
  `score_mod`/`mask_mod` functions.

**Examples** (`examples/`) — end-to-end usage and benchmarks, at most one directory level deep:
- `flex_attention/` — masks/score mods, notebooks, MLA, paged/ring attention, and runtime integration
- `linear/` — KDA/GDN training, context parallelism, and decoding
- `sparse/` — compressed sparse attention, VSA, and FastWan integration
- `profiler/` — intra-kernel profiler recordings on small CuTeDSL kernels

Keep variant-specific names in filenames rather than adding nested example directories.

## Quick Start

```bash
pip install -e ".[dev]"
```

Most files are runnable standalone to see visualizations:
```bash
python attn_gym/masks/document_mask.py
python attn_gym/masks/causal.py
```

## Development

Every worktree needs its own `.venv` with an editable install of *this* checkout (see the
`worktree-env-setup` skill; `uv` hard-links wheels, so it takes seconds). Never symlink or
reuse a sibling worktree's `.venv`: its editable install resolves `attn_gym` to the other
checkout, so scripts and pytest silently run the wrong sources. `test/conftest.py` refuses to
start when that happens.

```bash
pytest -n 6                     # run tests in parallel (strongly preferred)
pytest -n 6 test/test_kda.py    # one file, same parallelism
pytest test/test_kda.py::test_x # single test; -n adds only overhead here
ruff check && ruff format       # lint + format
prek                            # full pre-commit suite
```

Use `pytest -n 6` (pytest-xdist, already in `[tests]`) for anything wider than a single
test. Much of the suite is CuTeDSL and `torch.compile` work that is CPU-bound during
compilation, so a serial run leaves the machine idle and takes minutes where a parallel one
takes tens of seconds. The workers share one GPU, so raise the count only if the GPU has
headroom, and drop back to `-n 0` when a failure needs a clean serial repro or readable
output. On a 144-core host, use `-n 12` for full runs.

### Docs

```bash
pip install -e ".[docs]"
mkdocs serve                    # local preview at localhost:8000
mkdocs build                    # static site in site/
```

Line length: 120 chars. Python target: 3.10+. Formatter/linter: ruff.

### Stacked PRs

Do not use `ghstack` in this repository. For commit stacks, use `stack-pr` or GitHub's
native stacked-PR support through `gh stack`.

## Kernel Specialization for Dynamic Shapes

Training and serving here are varlen: total tokens, document count, batch, and chunk capacity
change nearly every step, and each new compile or autotune sweep stalls that step (measured from 0.1 s
to over 10 s per occurrence). Keep kernels as dynamic as possible without giving up measured steady-state
performance:

- Pass sizes that only feed bounds, masks, grids, offsets, or loop trip counts (`T`, `S`, batch,
  document count, capacity, strides that scale with them) as runtime values. In Triton also list
  them in `do_not_specialize`: a plain int still compiles separate variants for `== 1` and for
  multiples of 16. In CuTeDSL keep them `cute.sym_int` in fake signatures and out of `jit_cache`
  arguments.
- When reviewing Triton pointer arithmetic, group each strided operand's axes in a stride
  tuple. Use `offset_strides` to select the width before multiplication and `ptr_offset`
  for multidimensional addressing (both in `attn_gym/_backends/triton/utils.py`). Prefer a
  tuple argument when its members can specialize. Triton 3.9 does not apply `do_not_specialize`
  to tuple members: pass layout-dependent strides as separate runtime scalars at the launch
  boundary when needed for compile reuse, then group them inside the kernel. A TMA descriptor
  already carries its strides; a contiguous workspace allocated by the launcher needs no
  caller-supplied strides.
- Specialize what changes generated code and measurably pays: head/feature dims, tiles, dtypes,
  mode flags, int32 versus int64 offsets, and strides fixed by the model. Element-count bounds on
  vectorized masked loads may keep Triton's default divisibility hint (dropping it measured
  1.26-1.52x slower on paged replay).
- Never key a compile or tuning cache on a value the kernel does not read, or on a flag whose code
  is behind another disabled `const_expr` branch.
- Tuning keys bucket what moves the winner (for example a power of two of grid fill or work
  waves), not exact `T` or `N`. Clamp or bucket size-derived constexprs such as
  `next_power_of_2(N)` arange widths so the variant count stays small.
- Prove reuse with a test that varies shapes across the specialization classes (`1`, multiples
  of 16, other values, bucket edges) and asserts compile or tuning counts
  (`triton.knobs.runtime.jit_post_compile_hook`, `compile_fn.cache_info()`, the tunable winner
  cache). A/B warm performance before keeping or removing a specialization.

## Public Operation Options

- Keep math-changing options (`scale`, `fastmath`, gate transforms, masks) as keyword arguments;
  the reference implementation must honor or document them.
- Put kernel choices (`backend`, `schedule`, `autotune`, `bwd_recompute_p`, `batch_invariant`,
  short-convolution schedule configs) in the operation's typed `kernel_options` dict, not keyword
  arguments: `attn_gym/types.py`, `attn_gym/linear/types.py`,
  `attn_gym/linear/short_conv/types.py`. Every implementation must reject unknown keys and wrongly
  typed values through `validate_kernel_options` (`attn_gym/types.py`), with a `KernelOptionSpec`
  beside the options' `TypedDict`; `impl="reference"` then ignores the options, so one dict
  serves both.
- Use one spelling per option across operations. Breaking a public signature to restore this is
  acceptable; disclose it in the PR.

## Upgrade and Numerics Notes

Users pin a version and migrate with each release's notes, which the tag pipeline collects from
PR descriptions. Add `## Upgrading` when a caller must change code or options, and `## Numerics`
when a public operation's output or gradient bits change on purpose; leave out a section that does
not apply. [Releasing](docs/developers/releasing.md) defines what each must contain.

## Tuned Kernels and Reproducibility

Prefer numerics-preserving designs: when measurements show the cost is small, keep each output's
arithmetic fixed across configurations and call boundaries (reduction order, precision and
rounding), and tune only how independent outputs are partitioned. A fixed tile width alone is not
enough: `num_warps` can change a `tl.sum` tree (`fixed_tree_sum` in
`attn_gym/_backends/triton/utils.py` avoids it) and layout can change FMA fusion. Verify bit
identity separately for any claimed split-call or cross-backend guarantee, and record the
tradeoff when keeping a configuration-dependent order.

Default an operation's `autotune` option to `True` only if every eligible candidate, for the same
inputs and math options on the same hardware and software stack, produces identical output
(including auxiliary outputs such as LSE), state and gradient bits; otherwise default it to
`False`. Test candidate bit identity when the default is `True`, and give the reason for the
default in the option's docstring. Existing operations keep their defaults until revisited:
`True` for the chunk and recurrent linear operations, `l2norm` (backward only) and `gather_attn`,
`False` for `paged_mla_decode`. Some existing candidates change bits; see issue #777 and the
[design note](docs/developers/tuned-kernels.md) for rationale and measurements. Pin every tuned
kernel in forward and backward under `kernel_options={"autotune": False}` or
`torch.use_deterministic_algorithms(True)`.

- Use `TritonTuner` (`attn_gym/_backends/triton/tune.py`), never `triton.autotune`. List the
  heuristic default first: pinning selects the first candidate left by `prune` that the device
  can run. The tuning `key` must determine what `prune` keeps. Use `run_tunable`
  (`attn_gym/_backends/tune.py`) for CuTeDSL; pinning selects `default_config`.
- Launch `tuner[grid](..., autotune=autotune)`; the keyword is required, and `False` launches
  the pinned candidate, which may not benchmark or read the winner cache. A heuristic that
  depends on the shape belongs in `prune`, which lists its choice first (the recurrent scan).
- Keep deterministic-mode policy out of tuners. Resolve the `kernel_options["autotune"]` request
  with `should_autotune` (`attn_gym/_backends/autotune.py`) and pass the bool through every launch
  and custom-op schema as a required argument: a default would hide a launch that was never
  wired. Resolve the stored request again in autograd backward and staged handles' `run`: eager
  code can change the mode between phases. An autograd Function may store the bool its forward
  resolved instead of the raw request; deterministic mode at backward still pins.
  `gather_attn` resolves inside its CUDA ops.
- Never tune state-mutating recurrences: benchmarking is unsafe. Keep them pinned regardless of
  the option and document this in their docstrings.
- When migrating tuners or changing candidates, key, or prune, verify bit-identical pinned
  results against the base commit and provide a warm before/after tuned-latency table.
- Use `no_benchmarking` (`test/conftest.py`) to test forward and backward under both ways to pin:
  `{"autotune": False}`, and deterministic mode with `{"autotune": True}` (with a default-off
  option, default options would not exercise `should_autotune`). Check the operation's default
  separately. Compare bits where schedules match; `test/test_gather_attn_autotune.py` compares forward outputs and LSE because deterministic
  mode changes its backward schedules.

## Host Work in Capture-Safe Paths

Launch paths run on every step and under CUDA Graph capture:

- Read sizes from host-side shape metadata (tensor shapes and arguments). Never allocate a
  temporary or launch a kernel just to recover a size.
- Build only the metadata the selected backend consumes. The backend is host-known, so choose
  it first and skip another backend's schedules (the warpdrive path builds no fused
  chunk-offset schedule).
- Counts derived from device tensor contents (`cu_seqlens` values, work counts) stay on the
  device: size buffers from shape-derived capacities and pass the counts to kernels. Never read
  them back, allocate from them on the host, or synchronize.

## Triton Address Width

A Triton kernel addresses memory by element offsets, which wrap in int32 once a tensor spans more
than `2**31` elements; nothing reports it. Load the
[`widening-triton-offsets`](.agents/skills/widening-triton-offsets/SKILL.md) skill before writing
or changing a Triton kernel, its launcher, or a tensor it addresses (launcher-allocated workspaces
included).

- A kernel either takes `USE_INT64_OFFSETS` and is launched through `launch_addressed`
  (`attn_gym/_backends/triton/utils.py`), which decides the width from every tensor argument of
  the launch, or it has no flag and computes every address in int64. Never pass the flag or a
  tensor list by hand. A tensor reached only through a `TensorDescriptor` has no element
  offset; its limits are the descriptor's own (`descriptor_extents_fit`).
- Type strides once with `offset_strides` and widen an index before its first multiply; a cast
  on the finished offset is too late.
- Every test session checks the IR of the kernels it compiles from `attn_gym/`
  (`attn_gym/testing/triton_address_width.py`), and `pytest --force-int64-offsets` runs each
  kernel's int64 specialization on the tests' small inputs. Do not add tests that allocate past
  `2**31` elements; prove real sizes with a one-off probe recorded in the PR.

## Adding CuTeDSL Kernels

Write every new CuTeDSL kernel on warpdrive (a `WarpSpecialized` subclass), warp-specialized or
not: a kernel whose warps all run the same loop is one uniform role. warpdrive supplies the
standard kernel interface (constructor-keyed compiles, `describe()`, work streams, declared SMEM
via `smem_plan`, tracing); it does not require inventing producer and consumer roles, and
operations it does not manage (`cp.async`, `mma.sync`, raw barriers) stay raw inside the role.
See [kernels without warp specialization](docs/warpdrive/writing-kernels.md#kernels-without-warp-specialization)
and load the `authoring-warpdrive` skill.

Compile every CuTeDSL kernel through a module-level function decorated with `@jit_cache` from
`attn_gym.warpdrive.cache`; see [`docs/warpdrive/cache.md`](docs/warpdrive/cache.md) for the
full contract and the `cutedsl-tunable-kernel-template` skill for the tuning adapter. Entries
live under `WARPDRIVE_CACHE_DIR` (default `$XDG_CACHE_HOME/warpdrive`). A disk entry is reused
until the compile arguments, compile target, toolchain versions, codegen environment variables
(`attn_gym/warpdrive/cache/_key.py`), or the source of the compile module or its transitive
imports in its own top-level package or `attn_gym` changes. Imports are found statically, so:

- Reach traced code with ordinary `import`/`from` statements (or a string-literal
  `importlib.import_module("attn_gym.x.y")`); computed module names are invisible.
- `import pkg.sub.module` does not hash `pkg/sub/__init__.py`; keep `__init__` files to
  re-exports.
- Use `extra_sources=(...)` for files read while tracing or code the scan cannot reach (such
  as generated code or helpers in a third package), not for statically reached modules. For a
  class defined outside the compile module's imports, include
  `module_source_digest(cls.__module__)` in its `__cute_cache_key__()`.
- Host-only code tracing never runs may be imported at call time by relative name
  (`importlib.import_module(".mod", __package__)`) to stay out of the key; never traced code.

A kernel loaded from disk was never traced: arguments restore what tracing recorded through
`__cute_trace_record__`/`__cute_restore_trace__`, and `jit_cache(uncached=predicate)` compiles
selected calls without either cache when the trace itself is needed. To test specialization
reuse, assert on `compile_fn.cache_info()` (distinct keys in `currsize`, launches in
`hits + misses`) instead of setting `CUTE_DSL_NO_CACHE`, which forces cold compiles.

## warpdrive

`attn_gym/warpdrive/` helps write warp-specialized CuTeDSL kernels (roles, channels, work
streams) and is the CuTeDSL authoring base of the repository: `cache/` (compile cache),
`compat.py` (CuTeDSL version shims), `primitives/` (plain CuTeDSL building blocks such as TMA
tile copies and ragged TMA; reuse them rather than hand-rolling) and `profiler/` (intra-kernel
profiler). Nothing under it imports the rest of `attn_gym`
(`test/warpdrive/test_warpdrive_boundary.py`). Load the
[`authoring-warpdrive`](.agents/skills/authoring-warpdrive/SKILL.md) skill when authoring or
porting a kernel. Docs live under [`docs/warpdrive/`](docs/warpdrive/index.md) and must match
the checkout being used. Fuzz report labels name cases in `test/warpdrive_fuzz/{static,mutate}.py`;
they are not a public error-code API.

Keep the [Qwen3-0.6B megakernel](docs/warpdrive/examples.md#qwen3-decode-megakernel) a dense,
batch-one teaching example. Model families, chat and serving are outside its scope.

Warpdrive kernels compile through `jit_cache` with two extra rules:

- Pass a kernel's static choices to its constructor: the key is the constructor call, and a
  public attribute assigned afterwards (other than `cluster`, work streams, and the IKET,
  tracing and alias settings) raises.
- A cached kernel restores its trace results (`describe()`, TMA/alias reports, warnings) without
  tracing. Only a test that asserts on tracing itself (IKET ranges, monkeypatched trace hooks,
  the PTX of a compile) bypasses the cache: it takes the `traced_compiles` fixture
  (`test/conftest.py`) and calls `compile_fn.cache_clear()`, or calls
  `compile_fn.__wrapped__(...)`, which compiles that one call without either cache.

### warpdrive Testing Tiers

For every new or ported warpdrive kernel:

- Run a separate `checked=True` build against the numerical oracle on representative inputs:
  zero inner-loop trips where legal, one trip, and enough trips to wrap the pipeline,
  including a ragged tail where supported. Bounds checks only cover executed accesses.
  Inspect `op.checks()` after compilation; use strict alias and liveness checks when applicable.
- Capture fresh **production** PTX for each distinct memory/synchronization protocol. Run
  the applicable [repo PTX checks](docs/warpdrive/dropping-down.md) and `cutracer lint`
  from the `drisspg/CUTracer` fork. For TMEM, pass `teardown_barrier=TMEM_TEARDOWN_BARRIER_ID`
  to `check_tcgen05_sync`, and run `check_tmem_handoffs(ptx)`. Inspect findings and coverage
  gaps; a clean lint is not a runtime verdict.
- For new or changed async handoffs or TMEM lifetimes, trace those boundary cases with
  `cutracer races-run` using a matching fork CLI and native library, then inspect
  `cutracer races-coverage`. Record the revision, inputs and uncovered rules. If the tool
  or hardware is unavailable, report a validation gap rather than a pass.

Pick the smallest suite below that covers the change; run bigger tiers only when asked or
before landing core synchronization/scheduling changes.

- Every change (~45 s cold, ~22 s with a warm compile cache on a GB300):
  `pytest -n 12 test/warpdrive test/profiler test/warpdrive_fuzz`. Tests marked `fuzz` are
  skipped by default (`addopts` deselects the marker); the unmarked regressions in
  `test/warpdrive_fuzz/test_static.py` are compile-only and run here.
- Quick fuzz (~2-3 min, on request or before landing layer changes):
  `pytest -n 12 -m fuzz test/warpdrive test/warpdrive_fuzz`. It includes the mutant check:
  each synthetic layer bug in `test/warpdrive_fuzz/runtime_mutants.py` must fail or hang its
  listed test (four hang by design, 90 s each).
- Beyond the targeted checks above, long campaigns, sanitizer or CUTracer runs, and
  SASS/perf A/Bs are request-only.
  Use `tools/warpdrive/fuzz_warpdrive.py {static,mutate}` (compile-only).
  `CUTE_DSL_ARCH=sm_100a python tools/warpdrive/warpdrive_sass.py dump OUTDIR` records the
  seven standard configs; `compare BEFORE AFTER` gates on PTX and compiler identity and prints
  SASS diffs (`--strict-sass` also requires identical SASS). ptxas can assign registers
  differently from identical PTX, so a SASS-only diff with identical PTX is not a code change.

## Project-local Agent Skills

Repository-specific workflows live under `.agents/skills/`. Load the matching `SKILL.md`
before changing the covered subsystem:

- [`worktree-env-setup`](.agents/skills/worktree-env-setup/SKILL.md) —
  isolated per-worktree `.venv` with nightly PyTorch via the CI-mirroring uv flow.
- [`validating-pytorch-custom-ops`](.agents/skills/validating-pytorch-custom-ops/SKILL.md) —
  registration, fake implementations, autograd, `opcheck`, and `torch.compile` validation.
- [`cutedsl-tunable-kernel-template`](.agents/skills/cutedsl-tunable-kernel-template/SKILL.md) —
  typed config generation, cached TVM-FFI compilation, parallel compile, and sequential tuning.
- [`widening-triton-offsets`](.agents/skills/widening-triton-offsets/SKILL.md) —
  int64 address arithmetic for every Triton kernel, its launcher and workspaces, with the IR check.
- [`authoring-warpdrive`](.agents/skills/authoring-warpdrive/SKILL.md) —
  every new CuTeDSL kernel, warp-specialized or one uniform role, and ports to warpdrive.
- [`adding-linear-attention-variants`](.agents/skills/adding-linear-attention-variants/SKILL.md) —
  GDN/KDA parity checklist, landing order, numerical contract, and kernel pitfalls for a new
  `attn_gym.linear` variant or execution path.

## Agent Scratch Space

If you need scratch space for intermediate files, drafts, or temporary artifacts, use the `agent_space/` directory. This directory is gitignored and will not be checked in.
