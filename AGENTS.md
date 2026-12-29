# Attention Gym

Examples and tools for PyTorch's `flex_attention` API. Code lives in `attn_gym/`: `masks/`,
`mods/`, `linear/` (KDA, GDN, short convolution), `sparse/`, `distributed/` and `warpdrive/`
(the CuTeDSL authoring layer). Most mask and mod files run standalone to show
visualizations. See `README.md` and `docs/` for the map.

`examples/` is at most one directory deep (`flex_attention/`, `linear/`, `sparse/`, `profiler/`).
Put variant names in filenames, not nested directories.

## Development

Every worktree needs its own `.venv` with an editable install of this checkout (the
`worktree-env-setup` skill). Never symlink or reuse a sibling's `.venv`; `test/conftest.py`
refuses to start when `attn_gym` resolves to another checkout.

```bash
pytest -n 6                     # anything wider than one test
pytest test/test_kda.py::test_x # a single test, no -n
ruff check && ruff format       # lint + format (line length 120, Python 3.10+)
prek                            # full pre-commit suite
mkdocs build                    # docs; needs the [docs] extra
```

Compilation is CPU-bound, so run tests in parallel. Use `-n 12` for full runs on a 144-core
host. Workers share one GPU: raise the count only with GPU headroom, and use `-n 0` for a clean
serial repro.

Use `agent_space/` (gitignored) for scratch files.

Do not use `ghstack` here. Stack commits with `stack-pr` or `gh stack`.

## Public Operation Options

- Math-changing options (`scale`, `fastmath`, gate transforms, masks) are keyword arguments. The
  reference implementation honors or documents them.
- Kernel choices (`backend`, `schedule`, `autotune`, `bwd_recompute_p`, `batch_invariant`,
  short-convolution schedule configs) go in the operation's typed `kernel_options` dict, not
  keyword arguments, with a `KernelOptionSpec` beside its `TypedDict` (`attn_gym/types.py`,
  `attn_gym/linear/types.py`, `attn_gym/linear/short_conv/types.py`). Every implementation
  rejects unknown keys and wrong types through `validate_kernel_options`; `impl="reference"`
  then ignores the options, so one dict serves both.
- In built-in optimized paths an explicit choice takes effect or raises. Resolve the backend, then reject what it cannot
  honor and name that backend in the error. `"auto"` is not a pin; for `autotune` and `device_plan`, `True` permits and
  `False` forbids. A backward-only option binds when autograd records the call; an operation without a backward rejects
  it. Paged paths reject predictable errors before they change caller state. Two documented exceptions:
  short-convolution decode ignores `ShortConvConfig.times_per_block`, and `exact_recompute=True` changes nothing under
  `split_forward`.
- Save the forward's option policy with its saved state. Backward and staged calls read it, not the caller's dict. An
  omitted option inherits it and a contradicting one raises. Check deterministic mode live
  (`docs/developers/tuned-kernels.md`).
- Use bools and strings by default. A richer value must be the kernel's own frozen config, complete for one phase, with a
  use no literal covers (`ShortConvConfig`). Do not expose internal plans.
- State in each option's docstring whether it changes speed only, rounding, or the result. Speed only needs a
  bit-identity test.
- Use one spelling per option across operations. Breaking a public signature to restore this is
  acceptable; disclose it in the PR.
- Add `## Upgrading` to the PR description when a caller must change code or options, and
  `## Numerics` when a public operation's output or gradient bits change on purpose.
  Leave out a section that does not apply. [Releasing](docs/developers/releasing.md) says what
  each contains.

## Check Inputs Once

Host checks run on every eager call, so each requirement has one owner:

- **Registered forward operator:** operand shapes, dtypes, devices and option conflicts, in one
  metadata-only function that its CUDA implementation and its fake both call. Raw `torch.ops`
  callers and traced graphs then get the public errors.
- **Public function:** what the operator cannot see or what must hold before dispatch: Python
  types, `kernel_options` keys and types, and the shapes that backend selection reads. It runs the
  full operand check only when no operator will, as for `impl="reference"`.
- **Launchers, drivers and backward operators:** trust those checks. Add only what that function
  cannot decide: one backend's limits, real storage (alignment, aliasing), or a mode that can
  change after the forward. Repeat a check only before changing caller state that a later error
  would leave half-updated.

Copy a read-only operand only when the kernel cannot address its layout; reject a written one, since
a copy would drop the write. When a change moves or removes a check, test the error through both the
public call and the raw operator.

## Launch Paths

Launch paths run every step and under CUDA Graph capture:

- Spend host time only on what the kernel reads: `x.select(0, 0)` rather than `x[0]`, no view the
  caller drops, no device context or `detach` that changes nothing.
  [Write a launch path](docs/developers/host-overhead.md#write-a-launch-path) has the costs and helpers.
- Never cache on tensors to save host time: hold no tensor, and key nothing by its identity, pointer,
  strides or full shape. The exceptions are the bounded scratch-size memo and a plan the caller builds and
  owns (`PagedChunkPlan`), which holds only its own scratch.
- Read sizes from host shape metadata. Never allocate a temporary or launch a kernel to recover
  a size.
- Choose the backend first, then build only the metadata it consumes (the warpdrive path builds
  no fused chunk-offset schedule).
- Keep counts derived from device tensor contents (`cu_seqlens` values, work counts) on the
  device. Size buffers from shape-derived capacities and pass the counts to kernels. Never read
  counts back, allocate from them on the host, or synchronize.

## SM10x Kernel Dispatch

- When touching an SM100 path, check SM100 (10.0), SM103 (10.3), and SM107 (10.7). For shared
  capabilities, include all three in dispatch and test coverage by default; lack of a benchmark
  or access to a GPU is not evidence of incompatibility.
- Use the shared `runs_sm100_kernels` or device helper in `attn_gym/_backends/arch.py` for the
  common CuTeDSL/warpdrive path; it preserves SM107's CuTeDSL version check. Do not copy that
  toolchain check into Triton-only paths or use `major == 10` as a family-membership test.
- Split eligibility from tuning. Default to a compatible family launch, then specialize tile
  sizes, register caps, or crossover thresholds by SKU and shape when measurements justify it.
  An architecture-specific compiler target, cache key, or tuning table is not an eligibility gate.
- Keep narrower gates for a documented instruction, resource, toolchain, or dependency limit,
  or a reproduced failure. Name the constraint and affected target beside the gate. Cover each
  family member in selector tests where possible, run correctness tests on available targets, and
  report which targets were not run; simulated dispatch or compilation alone is not a GPU result.

## Required Reading Before Kernel Work

Before changing a covered subsystem, including ports and changes to existing kernels or
operations, load the matching project skill from `.agents/skills/` and read the linked docs.

- **Sizes and cache keys:** keep runtime shapes dynamic and tuning keys bounded. Before changing
  a kernel, launcher, compile key or tuning key, follow
  [kernel specialization](docs/developers/kernel-specialization.md).
- **Host time:** before changing a public function, operator, launcher, tuner or cache lookup, and
  before pushing a new operation, follow the [host overhead checklist](docs/developers/host-overhead.md).
- **Tuning:** before adding or changing tuning, follow the
  [tuned-kernel authoring rules](docs/developers/tuned-kernels.md#authoring-rules). Never tune
  state-mutating recurrences.
- **Triton:** before writing or changing a Triton kernel, its launcher or any tensor it addresses
  (workspaces included), or reviewing its pointer arithmetic, load `widening-triton-offsets`.
- **CuTeDSL:** every new CuTeDSL kernel, uniform-role kernels included, uses warpdrive; load
  `authoring-warpdrive`. Compile every CuTeDSL kernel through a module-level `@jit_cache`
  function and follow the [cache contract](docs/warpdrive/cache.md).
- **warpdrive validation:** follow the [testing tiers](docs/warpdrive/testing.md) for new
  kernels, layer changes and their tests.
- **Other skills:** `validating-pytorch-custom-ops` for any implementation or operator and its
  registration, fakes, autograd or compile validation; `cutedsl-tunable-kernel-template` for a
  CuTeDSL tuning adapter; `adding-linear-attention-variants` for a new linear variant or
  execution path.
