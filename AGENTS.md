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
- Use one spelling per option across operations. Breaking a public signature to restore this is
  acceptable; disclose it in the PR.
- Add `## Upgrading` to the PR description when a caller must change code or options, and
  `## Numerics` when a public operation's output or gradient bits change on purpose.
  Leave out a section that does not apply. [Releasing](docs/developers/releasing.md) says what
  each contains.

## Capture-Safe Launch Paths

Launch paths run every step and under CUDA Graph capture:

- Read sizes from host shape metadata. Never allocate a temporary or launch a kernel to recover
  a size.
- Choose the backend first, then build only the metadata it consumes (the warpdrive path builds
  no fused chunk-offset schedule).
- Keep counts derived from device tensor contents (`cu_seqlens` values, work counts) on the
  device. Size buffers from shape-derived capacities and pass the counts to kernels. Never read
  counts back, allocate from them on the host, or synchronize.

## Required Reading Before Kernel Work

Before changing a covered subsystem, including ports and changes to existing kernels or
operations, load the matching project skill from `.agents/skills/` and read the linked docs.

- **Sizes and cache keys:** keep runtime shapes dynamic and tuning keys bounded. Before changing
  a kernel, launcher, compile key or tuning key, follow
  [kernel specialization](docs/developers/kernel-specialization.md).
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
