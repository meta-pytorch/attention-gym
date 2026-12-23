# Host overhead

An eager GDN, KDA or sparse call spends 60-190 us of CPU time to start 2-15 us of GPU work at small
serving shapes (GB300, December 2026). The GPU waits for that time when kernels are short. CUDA Graph
replays skip it, about 5 us per call, so graph timings never show a host regression.

## Checklist

For a new operation, or a change to a public function, operator, launcher, tuner or cache lookup:

- **Launches:** each extra kernel costs 5-25 us of CPU. Fold index, mask and metadata preparation into
  the kernel that reads it.
- **Tensors:** each allocation or view costs 1-5 us. Allocate scratch once, and avoid `x[0]`,
  `unsqueeze` and `detach` calls the kernel does not need.
- **Scratch views:** when a CuTeDSL launch needs several scratch buffers, pass one byte tensor and make
  the typed views in its compiled host code (`cute_views` in `_delta_rule/warpdrive/scratch.py`). This
  took 11-37 us off small GDN and KDA forwards. Memoize the size arithmetic by shape.
- **Checks:** give each check one owner ("Check Inputs Once" in `AGENTS.md`).
- **Keys:** a tuning or compile key holds the values that decide the result. Do not add one that the
  others and the device already determine.
- **Lookups:** compile CuTeDSL kernels through a module-level `@jit_cache` function, whose warm lookup
  is a few us. Do not repeat environment, device or filesystem queries on a warm call.
- **Autograd:** call an `autograd.Function` through `apply_function` (`attn_gym/_backends/autograd.py`),
  which skips the 5-25 us of `apply` when nothing is recorded. Register operators with
  `define`/`impl` (the `validating-pytorch-custom-ops` skill has the cost of each form).

## Measure

- Compare against the base in separate processes, alternating which runs first, from equivalent
  copies of the source. Report the median CPU time per call under `torch.inference_mode()`.
- Time calls after `torch.cuda.synchronize()` and also back to back in short bursts. The first includes
  cold CPU caches; the second is closer to a decode loop.
- Include an operation the change does not touch. Its difference is the noise, often 1-4 us.
- To find the cost, sample a warm loop and drop the warm-up calls, which are full of imports and
  compiles. `python -m profiling.sampling` (Python 3.15) barely slows Triton calls; CuTeDSL has no
  3.15 build yet, so use `py-spy` there and trust its split, not its totals.
- Before fixing a line the profile blames, replace it with a no-op and time the call. Of four small
  costs that profiles blamed here, only one was worth fixing.
