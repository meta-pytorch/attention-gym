# Host overhead

An eager GDN, KDA or sparse call spends 60-190 us of CPU time to start 2-15 us of GPU work at small
serving shapes (GB300, December 2026). The GPU waits for that time when kernels are short. CUDA Graph
replays skip it, about 5 us per call, so graph timings never show a host regression.

## Checklist

For a new operation, or a change to a public function, operator, launcher, tuner or cache lookup:

- **Launches:** each extra kernel costs 5-25 us of CPU. Fold index, mask and metadata preparation into
  the kernel that reads it.
- **Tensors:** each allocation or view costs 1-5 us. Allocate scratch once, and spell the views a
  launch needs as in [Write a launch path](#write-a-launch-path).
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

## Write a launch path

A launch path is Python that runs on every call, so its small costs add up: spelling five views
`q[0]` instead of `q.select(0, 0)` costs about 5 us. Approximate cost per call on GB300 under
`torch.inference_mode()`; runs differ by up to 0.6 us:

| Instead of | us | write | us |
| --- | --- | --- | --- |
| `x[0]` | 2.2 | `x.select(0, 0)` | 1.3 |
| `x[..., 0]` | 3.0 | `x.select(-1, 0)` | 1.5 |
| `x[:, :n]`, with `n` in range | 3.4 | `x.narrow(1, 0, n)` | 2.1 |
| `x[None]` | 1.7 | `x.unsqueeze(0)` | 0.7 |
| `x.detach()` | 0.34 | `untracked(x)` (`_backends/cute/utils.py`) | 0.1 |
| `torch.cuda.device(x.device)` | 0.7 | `on_tensor_device(x)` (`_backends/device.py`) | 0.4 |

- **Keep the meaning.** `x.squeeze(0)` returns `x` unchanged when the axis is not size one, so do not use
  it for `x[0]`. `narrow` raises where a slice clamps. A 1-D slice `x[a:b]` is already as cheap as
  `narrow`.
- **CuTeDSL backward launchers use `initialized_cuda_device(x)`**, not `on_tensor_device`. An autograd
  worker thread reports the right current device but has no CUDA context until `set_device` runs, and
  a TVM-FFI launch needs one. Tests rarely catch the wrong guard, because earlier work on the thread
  often created the context.
- **Build only what is used.** A view or tuple that every caller ignores still costs time. Bind a view
  that a function uses twice.
- **Reshape inside the compiled launch.** A CuTeDSL launch can take the operator's `[1, T, H, D]` operands and
  drop the leading mode in its `@cute.jit` host (`token_rows` in `_delta_rule/warpdrive/bundles/tvm_ffi.py`).
  That costs nothing per call; the Python views it replaces cost about 1 us each.
- **Normalize each operand once,** in the operator, and let the driver rely on that layout. Two helpers
  that promise different alignments are not duplicates: `normalize_scalar_rows` gives 4 bytes and
  `align_tensor_base` 16.
- **Read metadata once.** Every `shape`, `stride()` and `data_ptr()` read crosses into C++. When several
  checks need the same tensor's metadata, read it into locals and pass those on.
- **Cache nothing about a tensor.** Do not hold a tensor, or key a lookup by its identity, pointer,
  strides or full shape, to save host time: the entries keep memory alive, go stale and grow without
  bound. Make the uncached path cheap. Compiled kernels stay cached under the static keys of
  [kernel specialization](kernel-specialization.md), and the scratch-size memo above is the one
  shape-keyed exception: it is bounded and holds only integers. A plan that the caller builds, passes
  and drops (`PagedChunkPlan`) is not a cache: it holds its own scratch and no operand, and a call
  that differs from it raises.

These spellings matter only on launch paths. Tests, examples, tuning and first-call compilation should
use whatever reads best.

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
