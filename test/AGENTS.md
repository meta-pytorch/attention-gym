# Test Suite Conventions

## Shared test helpers live in `attn_gym/testing/`

Before writing input factories, offset builders, reference oracles, or tolerance
assertions in a test file, check `attn_gym/testing/` (e.g. `attn_gym/testing/kda.py`)
for an existing helper:

- `cumulative_sequence_offsets(lengths)` — packed `cu_seqlens` boundary tensors
- `make_kda_test_inputs(tokens, ...)` / `clone_kda_inputs(...)` — public KDA operands
  with production dtypes and independent autograd leaves; `make_gaussian_kda_inputs(...)`
  for normalized Gaussian precision inputs
- `kda_reference_vjp(...)` (`kda.py`) / `gdn_reference_vjp(...)` (`gdn.py`) — recurrent
  forward and gradient oracles evaluated on the caller's quantized values
- `assert_low_precision_accuracy(...)` — the pointwise and aggregate RMS budgets together;
  `assert_matches_low_precision_reference(...)` and
  `assert_rms_matches_low_precision_reference(...)` are its two halves
- `assert_relative_rms_within(...)` — aggregate error budgets measured in source-dtype epsilon
- fp64 backward oracles (`bwd_intra_reference`, `bwd_wy_dqkg_reference`, ...)
- `attn_gym/testing/compile_cache.py` — the fake compiler shared by cache and tuner tests

When a helper you are about to write would have a second caller — or duplicates the
shape/dtype/seed conventions of an existing one — add or extend it in
`attn_gym/testing/` instead of keeping a private copy in the test file. Local `_inputs`
style helpers are fine only for operand sets no shared factory covers. A shared helper used
only within one test directory, or one that builds test-only kernels or fixtures
(`test/warpdrive/kernel_ptx.py`, `test/gdn/gdn_kernel_inputs.py`), lives beside those tests
instead. Numerical kernel contracts should pair a pointwise maximum-error check with an
aggregate relative-RMS check (`assert_low_precision_accuracy` does both); either metric alone
can hide a different class of regression.

## Optional backends and hardware gates

The repo advertises portable fallbacks (Triton, reference) next to optional fast paths
(CuTeDSL warpdrive on sm100). A test must not assume the fast path is selected just because the
shape qualifies: gate fast-path-only tests with a module-level capability marker (see
`requires_warpdrive` in `test/test_delta_rule_stages.py`). Use `fused_chunk_default` when testing
Triton kernels, even on SM100-family GPUs. Test backend selection separately in
`test/test_linear_default_backend.py`, including the case where CuTeDSL is not installed.

Extreme-input tests must compare values, including every gradient, against the reference, not
only `isfinite`. Overflow-safe rewrites (`max(z, 0) + log1p(exp(-|z|))`) and cancellation-prone
forms (`1 - 1/(1+e)` for large negative logits) both pass a finiteness check while being wrong.
