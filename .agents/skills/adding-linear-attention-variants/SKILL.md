---
name: adding-linear-attention-variants
description: Adds a new attn_gym.linear attention variant, or a new public operation or backend for one (fused training, paged prefill, decode, warpdrive), at GDN/KDA parity with a pinned numerical contract. Use when starting a variant such as GDN, KDA, or Mamba2, or when extending one with a new execution path.
---

# Adding a Linear-Attention Variant

Use this for a new `attn_gym/linear/<variant>/` package or a new public operation or backend on
one. Do not use it for FlexAttention masks or score mods, or for tuning an existing CuTeDSL kernel
(`cutedsl-tunable-kernel-template`). Kernel internals follow `authoring-warpdrive` (CuTeDSL) or
`widening-triton-offsets` (Triton), and registering an operator always also follows
`validating-pytorch-custom-ops`.

Before writing code, read `DESIGN.md` ("Linear attention API shape" and "Testing requirements")
and the `docs/linear.md` section of the variant you mirror.

## Ground rules

Each rule encodes a correction from the repository history; the cited PRs hold the precedent.

- **One public function per execution form:** `chunk_<v>` (training, prefill), `recurrent_<v>`,
  `paged_chunk_<v>`, `recurrent_<v>_decode`. `impl` selects fused or reference and never falls back
  silently. Expose `kernel_options["backend"]` only on operations with a backend choice, not on
  Triton-only recurrent paths. The GDN and KDA chunk operations accept `"auto"`, `"fused"` and
  `"warpdrive"`, with `"auto"` preferring warpdrive on supported SM100-family GPUs. Unsupported
  options raise (#318, #379, #401, #907). Kernel choices, including `"autotune"`, live in `kernel_options`; options that change
  the math stay keyword arguments (#809).
- **Layouts:** token-major `[B, T, H, D]`; packed batch-one inputs with device `cu_seqlens`;
  persistent state value-major `[N, H, V, K]` (#402); paged pools `[num_slots, ...]` routed by
  `state_indices` (non-positive indices are null routes: zero output, untouched slot) and
  `has_initial_state` (`_delta_rule/paged_state.PagedState`, #440).
- **Reference first:** an eager chunked and a token-by-token recurrent reference that compute in
  `promote_types(x, float32)`, so FP64 inputs keep FP64 math and state (#348). Optimized kernels
  never import the reference.
- **Numerical contract before kernels:** read [numerics.md](numerics.md) before writing the
  reference, any fused kernel, or any tolerance.
- **Operators:** torch-only `ops.py`, `define`/`impl` plus fakes that match the real allocations
  (shape, dtype, and strides; #626, #627), an `autograd.Function` outside the raw ops, `opcheck`
  with dense-permuted inputs, and `torch.compile(fullgraph=True)` through the public function.
- **Share before copying:** `_delta_rule` (paged state, decode output and inference-only checks),
  `_delta_rule/warpdrive` (work tables, the piece chain, state checkpoints, UMMA and TMEM
  helpers, and the GDN kernel roles), `attn_gym/_backends` (`TritonTuner`/`run_tunable`),
  `attn_gym/warpdrive` (`jit_cache`; `primitives/` for TMA boxes and ragged TMA), and
  `attn_gym/testing` helpers.
  A variant whose recurrence is a special case of one already served (Mamba2 is GDN without the
  delta correction) subclasses or parameterizes those kernels instead of copying them.
  Optional backends load lazily.

## Landing order

Prefer one PR per step, in this order (use `stack-pr` or `gh stack`, not ghstack); GDN and KDA
landed each step on its own, which kept every PR reviewable.

1. Reference, public API, validation, CPU tests, and the `docs/linear.md` section.
2. Fused training path: forward, backward, custom ops, opcheck and compile, numerics contract.
3. Inference: fused recurrent scan, paged prefill, one-token decode.
4. Warpdrive backend for SM100-family GPUs, on `_delta_rule/warpdrive`: chunk forward and paged
   prefill, then backward, then staged execution. Flip `backend="auto"` to it only once every
   chunk path it serves is at parity (GDN #841, #843, #907; KDA #842, #843, #912).
5. Integration: `examples/linear/`, `benchmarks/chunk_delta.py`, CUDA Graph capture, context
   parallelism (stages and state summaries). Add the variant to the training example and run its
   overfit loop (`examples/linear/delta_rule_training.py` fits a fixed target): a loss that stalls,
   diverges between backends, or turns NaN is the cheapest end-to-end bug detector after the
   kernel tests. Put loss curves for the fused path, the eager reference, and any upstream
   implementation the variant claims parity with (same weights, data, and seeds) in the PR, with
   the commands to reproduce them.

Read [checklist.md](checklist.md) when planning a variant or reviewing a variant PR: it lists every
parity surface with its GDN/KDA precedent. A PR that must carry several steps lists the parity
gaps it leaves in its description.

## Host time

Build the launchers and drivers from the
[launch-path rules](../../../docs/developers/host-overhead.md#write-a-launch-path), and compare the variant's
eager host time with the GDN call of the same shape before calling it done.

## Performance claims

Several items here and in [numerics.md](numerics.md) come from the Mamba2 integration that lands
with this skill.

- Benchmark the model's real input path (raw step sizes plus bias with an in-kernel softplus) as
  well as pre-transformed inputs. The Mamba2 Triton path took 1.20-1.26x as long on the model
  path as on pre-transformed inputs until the transform was computed once per call instead of in
  every kernel; afterwards it took 0.87-0.96x as long.
- Use one harness for every baseline (`triton.testing.do_bench` medians, forward and
  forward+backward) and run it twice; upstream autotuned baselines can swing by 60% between runs.
- Report shapes `(B, T, H, G, ...)`, dtype, GPU, and commit, label ratio direction, and profile per
  kernel before optimizing. Check shapes with `B * H` below about twice the SM count: serial scans
  are latency-bound there.

## Kernel pitfalls hit in this repository

- CUDA grid axes 1 and 2 stop at 65535 programs: put `(sequence, head)` programs on axis 0.
- Widen slot and offset arithmetic to int64 before multiplying by strides; every Triton kernel
  follows `widening-triton-offsets` (#1068).
- Config prune rules must leave a candidate for small dimensions (a `BP` prune rejected every
  tile for `P < 32`).
- Autotuning a kernel that advances a paged pool in place advances it once per candidate. Never
  tune state-mutating recurrences: pin them regardless of `autotune`, as the paged launches in
  `_delta_rule/recurrent.py` do, and say so in their docstrings.
- Ops that write `out` or a state cache must reject aliasing with `overlaps_any`
  (`_delta_rule/paged_state.py`), as `validate_decode_aliases` does.
- Triton elementwise epilogues on `tl.dot` accumulators (an output gate, a skip term) can cost
  more than a separate elementwise kernel; reload a tensor for its accumulator-layout use rather
  than reusing the MMA operand copy. Keep `numel` specialized in vectorized elementwise kernels,
  the element-count exception in
  [kernel specialization](../../../docs/developers/kernel-specialization.md):
  `do_not_specialize` on it cost 2.5x through lost vectorization. Every other size that only feeds
  bounds, grids, or offsets stays runtime.
- Check `n_regs`/`n_spills` of every candidate config (compiled-kernel metadata) before
  restructuring a slow kernel; spills, not FLOPs, explained the slow Mamba2 chunk backward.
- After changing a fake's output dtype or layout, rename the operator (`_v2`): Inductor's on-disk
  cache does not key on fakes, so a warm cache replays the old graph and raises
  "expected dtype ... but got ..." or a stride mismatch.
- Warm tuning caches skip tuning and its reset hooks; test tuned paths with the
  `isolated_winners` fixture in `test/conftest.py`, and pinned paths (`{"autotune": False}` and
  deterministic mode) with `no_benchmarking`.

## Completion

A variant change is done when:

- `pytest -n 6` passes for the variant's CPU and GPU tests, including the numerics file;
- every new numerical regression has been shown to fail on the previous commit;
- `mkdocs build` succeeds, and `docs/linear.md` lists the new operations;
- a fresh-context review of the full diff has run, plus a numerics-focused review by a separate
  reviewer briefed with [numerics.md](numerics.md) for any kernel or tolerance change.
