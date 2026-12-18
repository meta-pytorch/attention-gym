# Test Suite Conventions

## Shared helpers

- Before writing input factories, offset builders, reference oracles, tolerance assertions or
  fake compilers, check `attn_gym/testing/` (for example `kda.py`, `gdn.py`, `compile_cache.py`).
- When a helper would have a second caller, or copies an existing helper's shape, dtype or seed
  conventions, add or extend it in `attn_gym/testing/`. Keep a local `_inputs` helper only for
  operand sets no shared factory covers.
- A helper used within one test directory, or one that builds test-only kernels or fixtures
  (`test/warpdrive/kernel_ptx.py`, `test/gdn/gdn_kernel_inputs.py`), lives beside those tests.

## Numerical checks

- Pair a pointwise maximum-error check with an aggregate relative-RMS check
  (`assert_low_precision_accuracy` does both). Either alone can hide a class of regression.
- Extreme-input tests compare values, including every gradient, against the reference, not only
  `isfinite`. Wrong overflow-safe or cancellation-prone forms still pass a finiteness check.

## Optional backends and hardware gates

- A shape that qualifies for a fast path (CuTeDSL warpdrive on sm100) does not prove it was
  selected. Gate fast-path-only tests with a module-level capability marker (`requires_warpdrive`
  in `test/test_delta_rule_stages.py`).
- Use `fused_chunk_default` when testing Triton kernels, even on SM100-family GPUs.
- Test backend selection separately in `test/test_linear_default_backend.py`, including the case
  where CuTeDSL is not installed.
