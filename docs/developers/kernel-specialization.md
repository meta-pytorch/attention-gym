# Kernel specialization

Follow these rules before changing a kernel, its launcher, a compile key or a tuning key.

## Why

Training and serving here are varlen. Total tokens, document count, batch and chunk capacity
change nearly every step. Each new compile or autotune sweep stalls that step: measured stalls
range from 0.1 s to over 10 s per occurrence. So keep kernels as dynamic as possible without
giving up measured steady-state performance.

## Rules

- **Keep runtime sizes runtime.** Pass sizes that only feed bounds, masks, grids, offsets or loop
  trip counts as runtime values: `T`, `S`, batch, document count, capacity, and strides that
  scale with them.
    - In Triton, also list them in `do_not_specialize`. A plain int still compiles separate
      variants for `== 1` and for multiples of 16.
    - For stride tuples, which `do_not_specialize` does not reach, see `widening-triton-offsets`.
    - In CuTeDSL, keep them `cute.sym_int` in fake signatures and out of `jit_cache` arguments.
- **Specialize what pays.** Specialize what changes generated code and measurably helps:
  head and feature dims, tiles, dtypes, mode flags, int32 versus int64 offsets, and strides fixed
  by the model.
- **Vectorized element counts may stay specialized.** Element-count bounds on vectorized masked
  loads may keep Triton's default divisibility hint. Dropping it measured 1.26-1.52x slower on
  paged replay, and `do_not_specialize` on `numel` cost 2.5x in a Mamba2 elementwise kernel.
- **Key only what the kernel reads.** Never key a compile or tuning cache on a value the kernel
  does not read, or on a flag whose code sits behind another disabled `const_expr` branch.
- **Bucket tuning keys.** Key on a bucket of what moves the winner, such as a power of two of
  grid fill or work waves, not on exact `T` or `N`. Keep a documented exception only when a
  measurement shows bucketing regresses: the recurrent scan keys on exact `N`
  (see [tuned kernels](tuned-kernels.md#things-that-were-tried-and-dropped)).
- **Bound constexprs.** Clamp or bucket size-derived constexprs, such as `next_power_of_2(N)`
  arange widths, so the variant count stays small.

## SM10x resource budgets

Default shared kernel paths to SM100, SM103, and SM107. A shared instruction set does not
imply the same resource budget or the same best tile. Check the exact instruction form and
target, then budget SMEM per CTA and TMEM columns per allocation before choosing a tile or
pipeline depth. Keep the common launch eligible; specialize only the configurations that need
different limits or measurably benefit.

- **SMEM:** The [CUDA compute capability tables](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html)
  list 228 KiB per SM and 227 KiB per CTA on SM100/103. SM107 supports up to 328 KiB per SM
  and 327 KiB per CTA with the oversized shared-memory mode explicitly enabled.
- **TMEM:** The [PTX allocation rules](https://docs.nvidia.com/cuda/parallel-thread-execution/)
  (Table 58) cap non-exclusive allocations at 512 columns. SM107 can reach 576 columns only with
  exclusive allocation; SM100/103 still cap at 512. An exclusive allocation cannot
  coexist with another live allocation.

## Prove it

- Add a test that varies shapes across the specialization classes: `1`, multiples of 16, other
  values, and bucket edges. Assert compile or tuning counts with the `triton_compiles` fixture
  (`test/conftest.py`, built on `triton.knobs.runtime.jit_post_compile_hook`),
  `compile_fn.cache_info()`, or the tunable winner cache.
- A/B warm performance before keeping or removing a specialization.
