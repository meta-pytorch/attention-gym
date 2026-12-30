# Linear Attention

Attention Gym provides functional linear-attention operators with eager reference implementations.

This page is the API and implementation reference. Start with the operation you need:

- **Train or prefill:** [Gated Delta Rule](#gated-delta-rule),
  [Kimi Delta Attention](#kimi-delta-attention), or the [Mamba2 SSD scan](#mamba2-ssd), using
  the `chunk_*` operations.
- **Carry state between calls or decode:** the `recurrent_*` operations and the paged/decode
  variants in those sections.
- **Split a packed stream across ranks:** [Context Parallelism](#context-parallelism).
- **Understand changing sequence lengths under capture:** the
  [Ragged CUDA Graphs guide](guides/ragged-cuda-graphs.md).

## Chunk backend selection

`impl="fused"` selects optimized execution, not a particular backend. For chunk KDA and GDN,
including paged, staged and context-parallel calls, choose the kernels with
`kernel_options["backend"]`:

- `"auto"` (default) uses warpdrive with CuTeDSL and TVM-FFI installed on SM100, SM103,
  or SM107 with CuTeDSL 4.8 or newer. Otherwise it uses Triton.
- `"fused"` selects the Triton kernels (CUDA capability 8.0 or newer). They do not need CuTeDSL.
- `"warpdrive"` selects the CuTeDSL kernels. Install the `[linear]` extra; unsupported calls raise
  rather than switching to Triton.

FP16 KDA follows the same rule as BF16, including paged calls that write
[state checkpoints](#paged-state-checkpoints-gdn-and-kda).

Selection does not depend on batch size or sequence lengths. A staged backward uses the backend
saved by its forward. Select `"warpdrive"` explicitly to use `split_forward` or `split_backward`.
[`batch_invariant`](#batch-invariance) works with either backend.

For Mamba2, `"auto"` also checks shape and whether the call needs gradients. Training selects
warpdrive only for `P=64, N=128` within its [size limits](#mamba2-backend-selection).

Switching from Triton to warpdrive changes more than speed:

- **Numerics.** KDA uses 16-token chunks on warpdrive and 64-token chunks on Triton. GDN uses
  64-token chunks on both, but the kernels round differently. Do not expect bitwise equality
  across backends. For BF16 KDA precision choices, see [Operand precision](#operand-precision).
  Pass `{"backend": "fused"}` to keep using Triton.
- **KDA gate range.** The recommended training floor for both FP16 and BF16 is about `-5.25` on
  warpdrive and `-5.914` on Triton. The default
  `bound_gate` floor of `-5` fits both ([KDA gate contract](#kimi-delta-attention)).
- **Determinism.** warpdrive neither autotunes nor needs a tuning warm-up, and repeats its bits
  run to run, but its plan follows the packed shape and the SM count, so a sequence's bits can
  depend on the rest of the batch unless `batch_invariant` pins it
  ([Batch invariance](#batch-invariance), [Determinism](determinism.md#warpdrive-chunk-kernels)).
  Triton can change reduction order when it tunes for a different token count or switches
  between dense and packed kernels.
- **Speed.** On supported SM100-family GPUs, warpdrive is generally faster than Triton for prefill
  and training, with the smallest gains on small single-sequence workloads. For BF16 KDA
  accuracy-versus-speed trade-offs, see [Operand precision](#operand-precision). Benchmark both
  backends on your shapes with `python examples/linear/chunk_backend_benchmark.py`.

External packages can also provide fused `chunk_kda`, `chunk_gdn`, and `chunk_mamba2`
implementations for other PyTorch device types, with their own `kernel_options`. See
[External Backends](developers/external-backends.md) for registration and the dispatch contract.

### Batch invariance

Set `kernel_options={"batch_invariant": True}` if a sequence must give
the same results alone or packed with other sequences. Keep its tokens, entry state, incoming
gradients, math options, GPU model and software fixed. Its neighbors, their lengths and order,
and the sequence's offset in the pack may change. This covers:

- `chunk_kda` and `chunk_gdn`: output, final state and all gradients.
- Paged KDA and GDN (including replay): output and updated state slots.
- Staged handles: `run` and state summaries in both directions. In context parallelism this
  covers unchanged rank-local fragments, not a different split of a document across ranks.

This option does not change which backend runs. On Triton it disables chunk autotuning,
uses packed kernels even for a single sequence of whole chunks, and scans each summary range
without splitting it. This avoids changing reduction order when a neighbor changes the span
length. A staged backward inherits the forward's setting like every other option
([Local computation](#local-computation-prepare-summarize-run)): omitting the flag or passing
`False` keeps it, and passing `True` after an unpinned forward raises.

By default, warpdrive chooses its execution plan from the packed shape and SM count: it may
split long sequences into parallel pieces whose state transitions are composed, or share a KDA
inference preparation pass across two value tiles ([Operand precision](#operand-precision)). Both
choices can change floating-point rounding, and piece chaining requires every composed transition
to remain representable (an overflowing transition can produce nonfinite gradients even when an
uncut scan stays finite). With `batch_invariant`, forward and backward each scan sequences without
pieces, KDA skips shared prep, and staged summaries stay uncut. The forward may still split the
value dimension: the two tiles update independent state rows, so their width does not change
rounding.

Packs with many short sequences are largely unaffected because they already run uncut. Packs with
a few long sequences run slower because they give up parallelism across pieces.

Do not combine `batch_invariant` with `split_forward` or `split_backward`. The split schedules
use the shape of the pack. Changing the backend, switching to a recurrent kernel, or stopping
and restarting in the middle of a chunk can still change the bits. Use a
[replay buffer](#replay-backed-chunk-decode) to preserve chunk boundaries across calls.

## Gated Delta Rule

`chunk_gdn` and `recurrent_gdn` use the token-major layout
`[batch, sequence, heads, dimension]` and return an output/state tuple. For each token, the scalar
natural-log gate decays the previous state before the delta update, and the query reads the updated
state:

```text
decayed_state = exp(gate) * state
residual = beta * (value - decayed_state @ key)
state = decayed_state + outer(residual, key)
output = scale * state @ query
```

Public and persistent state uses axis order `[N, H, V, K]`; paged pools replace `N` with the
slot count. `chunk_gdn` uses a chunk-parallel decomposition for training and prefill.
`recurrent_gdn` consumes
tokens in order for decoding, inference prefill, and state-carrying correctness checks. Like
`chunk_kda`, `chunk_gdn` defaults to the optimized chunk kernels (`impl="fused"`): warpdrive on
SM100-family GPUs and the Triton fused pipeline elsewhere
([Chunk backend selection](#chunk-backend-selection)); `impl="reference"` selects eager PyTorch.
With `kernel_options={"backend": "warpdrive"}` the warpdrive CuTeDSL backend accepts the same
approximate `split_forward` and `split_backward` forgetting-horizon options as warpdrive KDA (see
[Kimi Delta Attention](#kimi-delta-attention)), with the same no-state restriction. They help only
when few sequences leave the GPU idle and every head forgets quickly; heads that never forget stay
uncut. `recurrent_gdn(..., impl="fused")` selects the inference-only Triton scan. Pass
`kernel_options={"batch_invariant": True}` to `recurrent_gdn` or `recurrent_kda` to make a
sequence's bits independent of the rest of the batch
(see [Determinism](determinism.md#kda-determinism)). The fused decode operations also accept
this option, including speculative GDN checkpoints. These kernel controls live in
`kernel_options`, including `{"autotune": False}`, which launches each tuned kernel's pinned
configuration (see [Autotuned kernels](determinism.md#autotuned-kernels)); options that change the
math, such as `fastmath`, are keyword arguments.

```python
from attn_gym.linear import chunk_gdn

output, final_state = chunk_gdn(query, key, value, gate, beta, output_final_state=True)
```

### Supported capabilities

- Fixed-length inputs in `[batch, sequence, heads, dimension]` layout and packed batch-one inputs
  with `cu_seqlens`.
- Separate recurrent and chunked operations with explicit initial and final state.
- CPU and CUDA execution through eager PyTorch operations.
- A Triton fused chunk pipeline on CUDA capability 8.0+ with dense and packed inputs, grouped
  Q/K heads, tails, empty sequences, initial/final state, strict `torch.compile`, and CUDA Graph
  support. On CUDA capability 8.0+, `paged_chunk_gdn` advances selected
  `[num_slots, H, V, K]` cache rows in place for inference prefill and
  [replay-backed decode](#replay-backed-chunk-decode) without caller-side
  gather/scatter copies.
- A warpdrive chunk implementation, the default on SM100-family GPUs, with the same public
  training/state contract. Paged GDN plans like `chunk_gdn` without autograd ([Paged GDN plans](#paged-gdn-plans)).
- An inference-only fused recurrent implementation on CUDA, including mutable paged state caches
  shaped `[num_slots, H, V, K]` selected by `state_indices`.
- Autograd for the reference and fused chunk implementations, including initial-state gradients.
- Q/K/V share one dtype. FP16 and BF16 inputs use FP32 recurrence math and state while returning
  output in the Q dtype.
- Gate and beta may use independent floating dtypes and are converted to the recurrence compute
  dtype. A provided initial state uses FP32 for low-precision QKV.
- FP64 reference inputs retain FP64 recurrence math and state.

!!! note "What the fused paths keep in FP32"

    Every optimized GDN and KDA path (Triton fused and warpdrive) carries the recurrent state
    from `initial_state` to `final_state`, and the state cotangent from `d_final_state` to
    `d_initial_state`, in FP32 accumulators with FP32 decay. Internal chunk-entry states and
    state-cotangent tapes are staged in the Q/K/V dtype because they are tensor-core operands.
    Caller-owned `StateCheckpoints` instead store post-update checkpoints directly from the FP32
    accumulator. For the internal tapes, BF16 shares the FP32
    exponent range, so this only costs mantissa precision. FP16 also limits the range: state
    values that round beyond the FP16 finite range (about 65504) become non-finite when a chunk
    reads them, and cotangent values in the FP16 subnormal range (below `2^-14`) lose precision
    or round to zero before they reach `dgate`, `dk`, and `dv`. Keep FP16 states and state
    cotangents within the FP16 normal range, for example through loss scaling, or use BF16 when
    state magnitudes can leave it. Use L2-normalized Q/K with FP16, as the training example does:
    unnormalized Q/K or unusually large V can likewise push attention, solve, and value
    intermediates outside the FP16 range between FP32-accumulating GEMMs. BF16 KDA on warpdrive
    does not have this FP16 range limit (see [Operand precision](#operand-precision)).

The Triton fused chunk backend requires CUDA capability 8.0+, matching FP16 or BF16 Q/K/V,
and equal `K = V` of 64 or 128, but has no cuDNN runtime dependency. Kernels contract raw QK/KK
before applying masked nonpositive causal decay differences; the scalar natural-log gate has the
numerical-range contract below. The public
chunk size is BT64; internal 16x16 blocks are only the hierarchical triangular-solve representation.
Triton selects 64-bit element offsets when an operand or workspace spans `2**31` elements or
more. Packed token boundaries (`cu_seqlens`) are still signed int32. The dense state recurrence
uses tensor descriptors: dimensions must be below `2**31` and outer byte strides below `2**40`.
These are per-axis limits, not limits on total elements. The output and backward launches put
chunks on CUDA's grid-y axis, which limits each call to 65,535 dense chunks or packed chunk slots.
Forward, backward, the context-parallel summaries and the gate transform run Triton kernels on
every supported architecture, so the fused backend needs no CuTeDSL.

The warpdrive chunk backend, the default on SM100-family GPUs, requires the optional `linear`
dependencies, an SM100-family GPU, FP16/BF16 Q/K/V, and `K = V` of 64 or 128.
Like the fused backend it runs gate, beta, and entry states in FP32 (returning their gradients in
the caller's dtypes), packs dense batches into one sequence per row, and copies operands whose
layout its kernels cannot address. Its output, final state, and gradients are compact regardless
of operand strides, so V unbound from a fused QKV projection costs no copy. It uses the same scalar
natural-log gate contract and exact execution by default.

#### Paged GDN plans

Without replay, warpdrive `paged_chunk_gdn` plans like `chunk_gdn` without autograd, with or without state
checkpoints. On packs where the chunk call splits long sequences into pieces
([Batch invariance](#batch-invariance)), the paged call gathers the routed FP32 entry states, runs the same piece chain and scatters the
final states back to the pool. Given the same pack, FP32 entry states and options, the active
routes' output rows match `chunk_gdn` bit for bit, and each updated slot holds the unpaged FP32
final state cast to the pool dtype. Null routes zero their rows; rows past `cu_seqlens[-1]` are
unspecified. Besides the chain workspace that `chunk_gdn` also allocates (per-piece FP32 states
and chunk-inverse tiles), the chain path needs one temporary FP32 state per sequence (2 MiB at
H32, D128). Other packs scan each sequence without pieces and update the cache directly.
Because the plan depends on the whole pack, a sequence's default bits depend on the sequences
packed with it; `kernel_options={"batch_invariant": True}` scans every sequence without pieces,
so its bits do not. With replay the pool stores the last complete 64-token boundary, not
necessarily the final state ([Replay-backed chunk decode](#replay-backed-chunk-decode)).

#### Device plan choice

Warpdrive plans GDN and KDA forwards from the packed shape (`T`, sequence count, heads and SM
count), not from the sequence lengths. At two SMs per sequence and head that shape cannot decide: a
skewed pack runs faster as a length-aware piece chain, a balanced pack of the same shape as the
uncut scan, and the default runs the uncut scan there (except for GDN training forwards long enough
to pair their chain with the backward's). CUDA-graph replays of a variable-length step keep one
shape while their `cu_seqlens` change, so the host cannot choose per replay.

`kernel_options={"backend": "warpdrive", "device_plan": True}` lets each replay choose. It is
opt-in and capture-only:

- `chunk_gdn`, `chunk_kda` and their paged variants accept it, including under `torch.compile`.
  Unpaged calls choose per replay with `mode="reduce-overhead"`. That mode skips CUDA graphs for a
  paged call that updates a state pool passed as an argument, which then runs the host plan;
  capture such calls with `torch.cuda.graph` instead. Unpaged calls support initial and final
  states; paged calls support checkpoints and `out=`. It requires the explicit warpdrive backend
  and rejects `batch_invariant` and `split_forward`. Staged calls and context parallelism reject
  it as an unknown option.
- `chunk_kda` with `exact_recompute=True` (the default when autograd records it) keeps the
  host plan. A chain backward can rely on the uncut forward's saved piece entry states, which
  a length-aware chain would not produce. Paged KDA has no backward and rejects that option.
- With `replay_state` and `cu_seqlens`, the device chooses from the packed lengths including
  each replayed suffix. Either plan commits the last complete chunk boundary, not the exit state.
- Under capture, on packs where the chain can win, the graph holds both plans. The work-table
  kernel decides from `cu_seqlens` on every replay and sets the condition of a CUDA-graph IF node
  around the chain; on a chain pick the uncut scan and any shared KDA prep find no work. Calls
  without `cu_seqlens` keep the default plan: dense rows have equal input lengths and active rows
  differ only by their replayed suffixes (at most 63 tokens). Other shapes and every eager call
  run the default plan: eager calls accept and ignore the option.
- An eager warmup therefore cannot compile the plans the graph selects on device, so the first
  capture compiles any that the on-disk compile cache does not hold yet. CUDA allows loading
  modules during capture; expect a slower first capture on a cold cache.
- Output, final-state, checkpoint and updated-slot bits equal those of the plan picked, run with
  that plan forced. An uncut pick is bit-identical to the call without the option; a chain pick
  rounds differently, within the usual reference bounds. The option leaves the backward and the
  saved-state policy alone, so gradients match for the same incoming cotangents.
- For GDN on a B300 (148 SMs, BF16 inputs, D=128, FP32 state, 8K–32K tokens; Modal run
  dpgdn-20261218-194202-33e3ac03b5 on 2026-12-18, an earlier revision of the commit that added
  the option, which still stored a plan flag), the median cost over the faster forced plan was
  2.05 us dense and 1.52 us paged on balanced, uncut picks, and 20.37 us dense and 16.96 us
  paged on chain picks. The latter still saved 39–522 us per call over the default uncut
  scan. A shared GB300 (152 SMs) gave similar medians: 2.01/2.21 us for uncut and
  20.29/16.74 us for chain (dense/paged).
- For KDA on the same B300 configuration (8, 16 and 32 heads, 8K and 32K tokens; Modal run
  kdadp-final-20261221-123304-187c2b918a on 2026-12-21), only 32K packs gained. One full sequence
  among empty ones ran 2.4–2.5x faster than the default at 8 heads and 1.6x at 16, and about
  even at 32. The margin, calibrated on these 148 SMs, avoids every slower chain measured but
  gives up every faster one at 8K. Where the graph holds both plans, an uncut pick costs about
  4 us (at most 6.2 us). That is 5–6% on a balanced 8K pack with 8 heads, a shape that never
  chained in these runs; 8K packs with 16 or 32 heads skip the device choice and its cost.
- The cost includes work-table construction, state setup and branch scheduling, not just the
  IF node. At D=128 the chain must clear a margin for dispatch cost and model error. For
  example, with 32 value heads and two sequences, the host leaves an 8192-token pack uncut
  even if one sequence is empty. The estimate can miss a faster chain on other splits.
- The graph allocates the chain's scratch (as the chain plan would) in addition to the uncut
  scan's. Conditional nodes need the `cuda-bindings` package (13 or newer) from the `linear`
  extra, and so a CUDA 13 driver, which the extra's CuTeDSL `cu13` build already requires.

#### Scalar gate numerical range

Chunk GDN gates must be finite and nonpositive. Both chunk backends accumulate the gates in FP32
(log2 units) within each 64-token chunk, then subtract prefix sums to obtain causal decay
exponents. The numerical contract requires finite prefix sums and enough FP32 precision to retain
these decay differences. Mixing extremely negative isolated gates with ordinary-sized gates can
lose subsequent small increments; it is not an unrestricted "no lower bound" contract.

Avoid isolated gates of magnitude `1e5` or larger among ordinary-sized gates (spikes around
`-1e4` remain well behaved, while `-1e6` and below degrade rapidly). Uniformly large negative
gates down to around `-1e30` do not suffer the same cancellation, though values near `-1e38`
can overflow the FP32 chunk prefix and produce NaNs. Neither backend clamps gates or validates
their values.

Under strongly negative uniform gates (for example, around `-20`), so little state carries
between tokens that `dgate` loses relative accuracy in FP16/BF16 warpdrive backward, while its
absolute error stays small compared to the other gradients (which retain their usual accuracy).

The fused recurrent implementation requires CUDA with Triton, Q/K/V in FP16, BF16, or FP32, and
`K <= 256`. Packed offsets must begin at zero, be nondecreasing, and end within the physical token
capacity. Output rows beyond the terminal offset are inactive capacity and unspecified. Unsupported
implementation choices fail rather than falling back to the reference.

### Migration from the prototype API

- `naive_recurrent_gated_delta_rule(...)` and `gated_delta_rule(..., mode="recurrent")` become
  `recurrent_gdn(...)`.
- `naive_chunk_gated_delta_rule(...)` and `gated_delta_rule(..., mode="chunked")` become
  `chunk_gdn(...)`.
- Inputs use `[batch, sequence, heads, dimension]`, matching the KDA operations; keyword callers
  use `q`, `k`, and `v`.
- The public chunk size is fixed at 64, matching KDA's fused decomposition.
- `initial_state` may be positional, and `output_final_state` controls the optional state output.
- Both operations return `(output, final_state)`, matching the KDA operations.

### Paged GDN and KDA decode and speculative verification

Both `recurrent_gdn_decode` and `recurrent_kda_decode` consume the packed post-convolution
QKV buffer plus raw gate and beta projections. One kernel computes the gate transform
(`-exp(A_log) * softplus(raw + dt_bias)` for GDN; bounded or softplus per-channel gates for
KDA), the beta sigmoid and the query/key L2 normalization, supports grouped q/k heads (GDN),
and advances the paged FP32 or BF16 state pool in place through `state_indices`. The indices
may be strided, for example a column of a serving engine's slot table. Non-positive read slots
produce zero output and leave the pool untouched.

For MTP/EAGLE verification, pass `spec_decode=SpecDecodeCheckpoints(cu_seqlens,
checkpoint_slots)`: `packed_qkv` then holds ragged rows of a token and its drafts, row `i`
starts from `state_indices[i]`, and the state after its token `t` lands in
`checkpoint_slots[i, t]`, all in one launch. A caller holding vLLM's
`(state_table, num_accepted_tokens)` buffers gathers the read slots once per step, before the
layer loop. Within one call, verification carries FP32 state across tokens and rounds only
when saving a checkpoint. A BF16 checkpoint does not feed that rounded state back into the
next token of the same call.

For both forms, `kernel_options={"backend": "auto"}` (the default) uses warpdrive with
CuTeDSL and TVM-FFI installed (`attn-gym[linear]`) on SM100, SM103 or SM107 (CuTeDSL 4.8+
for SM107) when `K >= 64` and `K % 8 == 0` (any `V >= 1`). Narrower or unaligned `K` and
other GPUs, including ROCm, use Triton under `"auto"`. Explicit `"warpdrive"` accepts any
`1 <= K <= 256`, `V >= 1` on NVIDIA SM80+ GPUs (with CuTeDSL 4.8+ on SM107); explicit
`"warpdrive"` and `"fused"` (Triton) requests never switch backends.

`kernel_options={"batch_invariant": True}` keeps output and checkpoint bits independent of
batch size and neighboring sequences. Triton fixes the reduction order. Warpdrive already
uses a fixed reduction tree per state row, even when the number of rows per CTA changes.
This guarantee is within one backend and execution form: switching
backends or replacing verification with separate one-token calls can change the bits.

For prefill from raw projections, `paged_gdn_prefill` takes `q, k, v, raw_gate, raw_beta, A_log, dt_bias`
(matching `recurrent_gdn_decode`), fusing the transforms in FP32 on SM100 warpdrive BF16 calls and
falling back to standalone transforms + `paged_chunk_gdn` on other backends, dtypes, and modes.

::: attn_gym.linear.chunk_gdn

::: attn_gym.linear.paged_chunk_gdn

::: attn_gym.linear.paged_gdn_prefill

::: attn_gym.linear.recurrent_gdn

::: attn_gym.linear.recurrent_gdn_decode

::: attn_gym.linear.DecodeKernelOptions

::: attn_gym.linear.SpecDecodeCheckpoints

### Paged state checkpoints (GDN and KDA)

`paged_chunk_gdn` and `paged_chunk_kda` (each with or without `replay_state`), and paged `recurrent_gdn`
(with `state_indices`, including `kernel_options={"batch_invariant": True}`) accept
`state_checkpoints=StateCheckpoints(...)`. While advancing the running state cache, they write
selected post-update states directly into caller-chosen slots of a state pool. These checkpoints
let a serving engine publish prefix-cache entries without a follow-up state copy. Checkpointing
is inference-only and leaves return types and chunk backend selection unchanged. On supported
SM100-family GPUs, `backend="auto"` uses warpdrive for both checkpointed and ordinary prefills.

For each sequence, pass the number of **new tokens in this call** before the selected prefix
and the pool slot that should receive its state. A non-positive destination skips the sequence.
The scheduler can choose a different prefix on the next call.

When warpdrive KDA or GDN chains pieces of a long sequence ([Batch invariance](#batch-invariance)), the
piece that reaches the selected prefix publishes it: the checkpoint is that piece's scan from its
chained entry state. A checkpoint at an aligned sequence end and the updated slot hold the same
FP32 state, each cast to its own pool's dtype, so an FP32 checkpoint pool beside a BF16 running
cache may store different values.

```python
from attn_gym.linear import StateCheckpoints, paged_chunk_gdn

# Packed sequence lengths are 600 and 300. Save sequence 0 after 512 new tokens
# into free slot 7 of the running cache; sequence 1 publishes nothing.
checkpoints = StateCheckpoints(
    state_pool=state_cache,
    checkpoint_positions=torch.tensor([512, 0], device="cuda", dtype=torch.int32),
    checkpoint_slots=torch.tensor([7, -1], device="cuda", dtype=torch.int32),
)
output = paged_chunk_gdn(
    q, k, v, gate, beta, state_cache, state_indices,
    cu_seqlens=cu_seqlens, state_checkpoints=checkpoints,
)
```

A positive destination requests a valid checkpoint. Without replay its position must be an
exact positive multiple of 64 within the sequence. With Triton debugging (`TRITON_DEBUG=1`),
an invalid request can trigger a device assert. In normal execution it leaves the destination
untouched: do **not** publish that slot as a cache hit. Use a non-positive destination to skip
intentionally. Both vectors are contiguous int32 `[N]` tensors on the input device; a captured
CUDA graph can read new positions and slots on each replay.

The pool has shape `[slots, H, V, K]`, contiguous within each slot, with optional padding
between slots. An FP32 pool preserves the recurrence accumulator; a BF16 pool rounds it.
The pool may be the running state cache but must not alias other inputs. The caller must
supply in-bounds destination slots, unique among writers and not routed by the call if sharing
the cache. Keep the position and slot vectors disjoint from storage the call mutates, including
replay counts. The kernel reads these vectors while updating the caches.

**Replay.** Positions still count only new tokens. The recurrent state, however, lives at
the last completed 64-token boundary, counting any tokens already buffered by a resumed slot.
For example, with 19 buffered tokens, position 45 is exactly a boundary. Position 50 selects
the same boundary state and needs five additional replay tokens to resume. A position before
the first completed boundary or outside the sequence publishes nothing.

Checkpointing writes the **boundary state only**. To make the selected slots resumable, call
`copy_replay_tails` **before** packed `paged_chunk_kda` or `paged_chunk_gdn` on the same CUDA stream. Pass both
operations the same routing and requested positions, with destination slots distinct from all
active sources. The helper reads each source's pre-call count (zero for a fresh slot), copies
the trailing Q, K, V, gate and beta inputs and sets the destination count. At an exact boundary
it only resets the count to zero. Publish the slots after both operations; neither operation
alone produces a complete replay checkpoint. Resume with `has_initial_state=True` (or omit it).
See the
[prefix-cache example](https://github.com/meta-pytorch/attention-gym/blob/main/examples/linear/kda_prefix_cache_checkpoints.py)
for a bitwise comparison against a full prefill. It uses `{"batch_invariant": True}` on every
call so that changing the batch when saving and resuming does not change the numerical plan.

::: attn_gym.linear.StateCheckpoints

::: attn_gym.linear.copy_replay_tails

### Caller-owned paged outputs (GDN and KDA)

`paged_chunk_gdn` and `paged_chunk_kda` accept `out=`, typically a slice of a serving engine's
preallocated output buffer, and return it. `out` is shaped like `v` in `q.dtype`. Each token's
`[H, V]` row must be contiguous; the base and token stride must be 16-byte aligned (padding
between token rows is allowed, overlapping rows are not), and a dense batch must pack its rows
into one token axis. `out` must not overlap the inputs, the state cache, checkpoints or replay
state. It may share their allocation when its token rows sit in the gaps between theirs (or theirs
in its gaps), such as the padding between token rows of a fused projection buffer, even next to a
`v` whose heads are spaced apart; other layouts sharing an allocation raise even when no element
overlaps. It must not require grad, and an `out` allocated under `torch.inference_mode()` must
be passed under it. Every call checks all of this before any state moves, under `torch.compile`
too. A layout the kernels cannot store into raises rather than being copied. Rows past
`cu_seqlens[-1]` are unspecified, and rows of null routes are zeroed. Each call advances `out`'s
autograd version, so a graph that saved it raises on backward (CUDA Graph replay advances none).

Warpdrive GDN and KDA without replay store into `out` directly (KDA when Q/K/V are FP16 or
BF16), and replay (both families and backends) scatters the new tokens' rows into `out` directly.
Without replay, the fused backend and FP32-input KDA copy their result into `out` once.

## Mamba2 SSD

`chunk_mamba2` and `recurrent_mamba2` implement the Mamba2 state-space-dual scan with
`mamba_ssm`'s layouts: `x` and `z` are `[batch, T, H, P]`, `dt` is `[batch, T, H]`, `A` is `[H]`,
`B` and `C` are `[batch, T, G, N]` with `H % G == 0`, and the state is `[N_seq, H, P, N]`. For
each head the step size `dt = clamp(softplus(dt + dt_bias), *dt_limit)` (each stage optional)
decays the state by `exp(dt * A)` before writing `dt * outer(x, B)`, and `C` reads it:

```text
state = exp(dt * A) * state + dt * outer(x, B)
y     = (state @ C + D * x) * silu(z)
```

This is the gated delta rule without its delta correction (`q = C`, `k = B`, `v = dt * x`,
`gate = dt * A`, `scale = 1`).

### Supported capabilities

- Dense `[batch, T, ...]` inputs and packed batch-one inputs with `cu_seqlens`, including empty
  sequences. The fused paths keep packed offsets on the device.
- Grouped `B`/`C` (`H % G == 0`), scalar or per-channel `D`, the optional `silu(z)` gate, and
  the `dt_bias`/softplus/`dt_limit` step-size transform.
- `chunk_mamba2` for training and prefill. The default `impl="fused"` selects an optimized
  [backend](#mamba2-backend-selection). The Triton backend supports CUDA with FP16/BF16
  activations and a power-of-two `N` in [16, 256]: a state scan that splits
  long sequences into parallel segments when few `(sequence, head)` pairs run, a chunk-parallel
  output kernel, and a chunk-parallel backward with gradients for every input, including
  `dt_bias`, `D`, `z`, and the initial state. With a gate, training keeps the FP32 pre-gate
  output (one extra `[batch, T, H, P]` FP32 activation) so the gate backward is elementwise. It
  supports strict `torch.compile`. Its forward and backward tune their Triton configurations by
  default; `kernel_options={"autotune": False}` or deterministic algorithms pin them (see
  [Autotuned kernels](determinism.md#autotuned-kernels)). `paged_chunk_mamba2` and the
  recurrent scans never tune.
- `paged_chunk_mamba2` advances selected `[num_slots, H, P, N]` cache rows in place for
  inference prefill, without caller-side gather/scatter copies, under the same `N` constraint.
- `recurrent_mamba2(impl="fused")` is an inference-only Triton token scan with returned or paged
  state (`state_indices` and `has_initial_state`), and the Triton-only `recurrent_mamba2_decode`
  advances a paged cache by one token per sequence, like `mamba_ssm`'s `selective_state_update`.
  Both accept FP16, BF16, or FP32 inputs and any `N <= 256`; decode inputs may be strided views
  of one projection buffer.
- Warpdrive (CuTeDSL) supports both chunk operations on SM100-family GPUs, including strict
  `torch.compile` with dynamic shapes and CUDA Graph capture. Training fuses the `z` gate into
  the output scan and saves its FP32 input for backward; inference needs no backward tape.
  Warpdrive training requires `P=64, N=128`. It can split long scans into pieces, saves the
  transformed step for scan gradients when needed, and recomputes the entry states for its
  128-token backward chunks. The backward is not bitwise Triton's.
- Paged pools store FP32 or BF16 state; recurrence math stays FP32. Non-positive slot indices
  produce zero output and leave the pool untouched.
- `impl="reference"` runs eager PyTorch with autograd on CPU or CUDA, in FP64 when given FP64
  inputs.

!!! note "Mamba2 precision"

    Like GDN and KDA (see "What the fused paths keep in FP32"), the fused Mamba2 paths carry the
    state from `initial_state` to `final_state`, and its cotangent back, in FP32 with FP32 log2
    decays, including across scan segments. Chunk-entry states and the per-chunk
    state-cotangent tape are staged in the activation dtype as tensor-core operands, so FP16
    shares GDN's range limit: states beyond about 65504 or cotangents below `2^-14` lose
    precision or range when a chunk reads them. The pre-gate output `state @ C + D * x` stays
    FP32, so `dz` reads it unrounded. The Triton gate kernels (including the gate backward
    used by warpdrive) and the Triton paged and token-by-token scans form `silu(z)` first, then the
    two-factor products `y = pre * silu(z)` and `dy * silu(z)` in FP32, and the three-factor
    ones (`dz = dy * pre * silu'(z)` and the `dD` terms `dy * silu(z) * x`) in FP64, each
    rounded once. Below `z = -64` the sigmoid carries a `2**64` scale that the other factor
    absorbs first, so neither `sigmoid(-90)` nor a partial product such as `dy * pre` underflows
    or overflows where the result does not, down to `z = -131`. `dD` is reduced from the
    FP32-rounded terms, but the scan kernels read `dy * silu(z)` in the activation dtype,
    including `dx`'s skip term (as `mamba_ssm` does): in FP16, values beyond about 65504 make
    `dx`, `dB`, `dC`, and the decay gradients non-finite. The softplus keeps small step sizes
    (`log1p`), its backward multiplies by the same scaled sigmoid in FP64, and the `dt_limit`
    clamp passes no gradient at its bounds, like `Tensor.clamp`.

    In FP16 the Triton chunk kernels scale an out-of-range weighted score tile (`C B^T E dt`)
    by a power of two before narrowing it for the output or `dx` matmul, and restore the scale
    on the FP32 result. The backward does the same for the `dy x^T E dt` tile used by `dB` and
    `dC`. The warpdrive forward scales 16 query rows of scores at a time, including the
    corresponding entry-state contribution to the output accumulator. These scales keep a score
    above 65504 from overflowing the matmul operand; smaller entries sharing its scale can still
    round to zero.

    With nonnegative step sizes, the chunked forward and the state and state-cotangent scans
    split decays applied to FP32 values (carries, entry-state reads, writes) into factors of at
    least `2^-126`, so a decay that underflows FP32 on its own still leaves any representable
    product whose undecayed factors fit FP32 (for writes, `x * dt`). Other decays are formed on
    their own, and a contribution through a factor below `2^-126` flushes to zero: the Triton
    pairwise in-chunk weights (BF16/FP16 tensor-core operands; the warpdrive paged prefill
    splits these too in chunks whose decay falls below `2^-126`), the Triton chunk backward's
    in-chunk gradient terms (splitting them costs 2.4-3.5% of forward+backward on B300), and a
    token-by-token or decode step with `dt * |A|` above about 87. The Triton chunk backward also
    contracts the entry state and the writes with the state cotangent before decaying the
    products, so a product beyond FP32 range overflows even when the decayed term would fit.

    The warpdrive backward scales narrow MMA operands, but a steep in-chunk decay can still
    flush a contribution before the other operand brings it back into range. For example,
    `B_0 = C_1 = 2^60` across a `2^-155` decay gives `dB_0 = 2^-95` in FP64 and zero on
    both backends. `test_mamba2_wd_ranges.py` checks these limits. See
    [128-token backward precision](#128-token-backward-precision) for the three precision options.

    Within each chunk (64 or 128 tokens) the decays are differences of a running FP32 sum of
    `dt * A`. A later step whose `|dt * A|` is below about half an FP32 ulp of that running sum
    is lost: for example one `dt * A = -1e8` hides the following `-1` steps in its chunk. Keep
    the in-chunk sum of `|dt * A|` small relative to the smallest decay step that matters; a
    finite upper `dt_limit` bounds it by `chunk_length * dt_max * |A|`, while a lower limit alone does not.
    The token-by-token recurrence has no such limit. A BF16 paged pool is rounded once per call,
    so decoding into it rounds the state every token; use an FP32 pool for long contexts.

### Mamba2 backend selection

`paged_chunk_mamba2` and `chunk_mamba2` choose their kernels with
`kernel_options["backend"]`. As with [GDN and KDA](#chunk-backend-selection), `"fused"`
selects Triton. `"auto"` uses warpdrive for the cases below and Triton otherwise.

Warpdrive requires CuTeDSL and an SM100-family GPU, FP16/BF16 activations, `P` and `N` each in
{64, 128}, at most 65,535 heads and at most 214,748,364 (sequence, head) pairs. Packed token
offsets are signed int32: even a dense batch must have `batch * T < 2**31` once flattened.
This token-count limit is distinct from the element offsets of wide tensors. Within these limits:

| Operation | `"auto"` | Explicit `"warpdrive"` |
| --- | --- | --- |
| `paged_chunk_mamba2` | warpdrive | warpdrive |
| `chunk_mamba2` without gradients | warpdrive with at least 64 (sequence, head) pairs; otherwise Triton | warpdrive |
| `chunk_mamba2` with gradients, `P=64, N=128` | warpdrive if the backward buffers fit int32; otherwise Triton | warpdrive if the backward buffers fit int32; otherwise raises |
| `chunk_mamba2` with gradients, other `(P, N)` | Triton | raises `ValueError` |

The pair count includes empty packed sequences. Triton splits each long sequence into parallel
segments, while warpdrive inference walks each (sequence, head) pair serially, in at most two
pieces. The 64-pair threshold avoids underfilling the GPU on long inference scans. Paged prefill
keeps whole sequences on both backends, so it needs no such threshold. To compare training
backends on your shapes, run `python examples/linear/mamba2_training_benchmark.py`.

Gradients of `D` or `z` alone use only the gate epilogue, but follow the same training dispatch
as scan gradients. No CUDA backend falls back to the eager reference; use `impl="reference"` to
select it.

The prefill limit counts packed sequences, empty ones included: the warpdrive work table holds
one int32-indexed row per (sequence, head) for the uncut scan. Warpdrive inference prepares
`dt` and `dt * A` in the scan. When `z` is present, eight warps read the FP32 `state @ C + D * x`
tile and vector-store the gated result directly in the activation dtype, without a backward tape.
At `P=64, N=128`, a long, underfilled scan with non-paged state, dense or packed, can run in
two pieces. The second piece's
FP32 entry is computed from the original seed with the same 64-token chunks as the output scan.
Paged prefill shares the step transform and epilogue but keeps one sequence per head tile so
null routes, fresh slots and in-place updates address the pool directly.

`"fused"` requires Triton and runs none of the warpdrive checks. An explicit `"warpdrive"`
raises for any call outside its limits rather than switching to Triton. The paged prefill op chooses a
backend at launch on real tensors, so crossing the work-table limit does not retrace a
`torch.compile` graph. `chunk_mamba2`'s forward and backward ops select the same way, and its
backward always runs its forward's backend. Neither paged prefill backend tunes, since both
advance the pool in place; they accept and ignore `"autotune"`, as warpdrive `chunk_mamba2` does.

The kernels round differently, so do not expect bitwise equality between backends. On GB200, the
tests measure relative RMS error from the FP64 recurrence in the epsilon of the dtype storing
each result. Warpdrive prefill measures at most 0.42 for FP16/BF16 activations (tested against
0.8). Through the public prefill op, warpdrive and Triton agree within 1.6 source-dtype epsilon
on packed BF16 and FP16 serving cases. A NaN step size stays NaN through the `dt_limit` clamp on
both backends, as in
`torch.clamp`. Pass `{"backend": "fused"}` to keep the Triton kernels.

```python
from attn_gym.linear import chunk_mamba2, paged_chunk_mamba2, recurrent_mamba2_decode

y, final_state = chunk_mamba2(
    x, dt, A, B, C, D, z, dt_bias=dt_bias, dt_softplus=True, output_final_state=True
)

with torch.no_grad():
    y = paged_chunk_mamba2(
        x, dt, A, B, C, state_cache, state_indices, D, z,
        cu_seqlens=cu_seqlens, dt_bias=dt_bias, dt_softplus=True,
    )
    y_step = recurrent_mamba2_decode(
        x_step, dt_step, A, B_step, C_step, state_cache, state_indices, D, z_step,
        dt_bias=dt_bias, dt_softplus=True,
    )
```

#### 128-token backward precision

At `P=64, N=128`, `chunk_mamba2` exposes three independent Boolean `kernel_options` for the
warpdrive scan backward. **Leave all three `True` (the defaults) unless you have checked the
relaxed gradients on your workload.** For example, `kernel_options={"backend": "warpdrive",
"bwd_fp32_partials": False}` relaxes only the storage of grouped gradients. The options do not
change the forward. Explicitly setting one raises `ValueError` when autograd records the call
and Triton runs (including shapes outside `P=64, N=128`); omit them unless selecting warpdrive
training at `P=64, N=128`. Inference calls and the reference implementation validate and
ignore them. Paged and recurrent operations do not accept them.

| Option | What `True` preserves | Risk of `False` |
| --- | --- | --- |
| `bwd_range_safe` | Splits extreme exponential products, scales narrow operand tiles, and uses wide carry dot products when needed. | A decay or intermediate may underflow or overflow before the other factors bring the final gradient back into range. |
| `bwd_fp32_partials` | Keeps each head's `dB`/`dC` in FP32 through storage, before summing shared heads in FP64 and casting once. | Rounding each head to the activation dtype before the sum can erase small terms. No effect for unshared `B`/`C` (`H=G`). |
| `bwd_direct_gate_grad` | Sums interactions that cross each decay step and computes the write derivative separately, even at a zero step. | Reconstructing gradients from row dot products can cancel small differences; a zero step loses the write contribution to its gradient. |

The defaults do not provide unlimited range: recomputed entry checkpoints and matrix operands
still round to the activation dtype, and exponent differences are computed from FP32 chunk
prefix sums. The [128-token backward pipeline](developers/mamba2-backward.md) describes the
corresponding kernels and gate derivatives. To compare these trade-offs locally, run
`python examples/linear/mamba2_training_benchmark.py --shapes 0 --dtypes bf16 --bwd-precision 111 001 000`.
The bits correspond to the options in table order; the benchmark checks ordinary-data gradients
against an FP64 recurrence, not adversarial range or training convergence.

**Training forward range.** When a long scan is split into pieces, training summarizes each
piece from a zero state in 128-token chunks, then combines the update with its decayed entry
state in FP32. There are two limitations that backward precision flags cannot fix:

- Even with nonnegative step sizes, a write may decay for 127 steps before it is narrowed to
  FP16/BF16 and multiplied by `B`. The 64-token output scan narrows after at most 63. A write
  whose contribution is representable after multiplication can therefore disappear from the
  piece summary. On GB200 with one
  8192-token sequence, `H=G=8`, `P=64`, `N=128` and 16 pieces, isolated writes gave zero
  instead of the FP64 outputs 5.91 (FP16 fixture) and `1.99e-25` (BF16 fixture).
- With signed steps that cause growth, the transported entry state and the zero-seed update can
  overflow before they cancel. A write that exactly cancels the seed, followed by growth of
  `exp(192)`, gave NaNs instead of zero in that BF16 shape.

Uncut training and inference returned the expected values in these cases: inference's split
scan computes piece entries from the actual seed using 64-token chunks. Triton training
(`kernel_options={"backend": "fused"}`) returned the FP64 output in the isolated-write case;
`"auto"` training at these shapes splits the scan and inherits both limitations. Do not use
inference agreement alone to validate a training workload with extreme values.

::: attn_gym.linear.chunk_mamba2

::: attn_gym.linear.paged_chunk_mamba2

::: attn_gym.linear.recurrent_mamba2

::: attn_gym.linear.recurrent_mamba2_decode

## Gate Transforms

`gate_transform` turns a raw gate projection into the FP32 natural-log decay consumed by the
chunked and recurrent operations. The transform kind and the gate shape are independent:

| `kind`       | formula                                              | range              |
| ------------ | ---------------------------------------------------- | ------------------ |
| `"bounded"`  | `lower_bound * sigmoid(exp(A_log) * (raw + dt_bias))` | `(lower_bound, 0)` |
| `"softplus"` | `-exp(A_log) * softplus(raw + dt_bias)`              | `(-inf, 0)`        |

Either kind applies to per-head gates (`raw [B, T, H]`, `dt_bias [H]`, the GDN convention) or
per-channel gates (`raw [B, T, H, D]`, `dt_bias [H, D]`, the KDA convention). `kind` is
required: a default could silently select the wrong recurrence convention. `bound_gate` is the
KDA-specific spelling of `kind="bounded"` for per-channel gates with `lower_bound=-5.0`.
Both producers default to `fastmath=True`; see [Fast math and precision](#fast-math-and-precision).

`impl="fused"` uses portable Triton kernels for both kinds and both gate shapes on every CUDA
architecture. The backward
reduces the `A_log` and `dt_bias` gradients in FP32 from per-block partials, so they are
deterministic. The Triton bounded backward evaluates `sigmoid'(x)` as `e / (1 + e)^2` with
`e = exp(-|x|)`, so saturated logits keep gradients that `s * (1 - s)` would cancel to zero. The
decode kernels (`recurrent_kda_decode`, `recurrent_gdn_decode`), `paged_kda_prefill`, and
`paged_gdn_prefill` (on SM100 warpdrive) evaluate the same transforms in-kernel from the raw projections and do not
call this operation. Unbounded softplus gates
exceed the finite range some fused chunk-KDA schedules assume; keep per-channel softplus
gates for backends that document support for it.

```python
from attn_gym.linear import chunk_gdn, gate_transform

gate = gate_transform(raw_gate, A_log, dt_bias, kind="softplus")
output, final_state = chunk_gdn(q, k, v, gate, beta)
```

::: attn_gym.linear.gate_transform

::: attn_gym.linear.GateTransform

## Stateful Short Convolution

`causal_conv1d` is the differentiable dense or packed operation. It accepts per-sequence history
and can return a newly allocated final history. Every operation needs `x` with contiguous
channels, which each backend reads with vectorized loads. The Triton and PyTorch implementations take
the weight and `causal_conv1d`'s history in any layout; the CuTeDSL kernels need them contiguous. Serving callers can keep
history in a shared `[num_slots, W - 1, C]` pool instead: `paged_causal_conv1d` reads selected
slots during multi-token prefill and advances them in place, while `causal_conv1d_decode` does
the same for one token per sequence. Both are inference-only. The pool may take any layout whose
elements do not overlap; the CuTeDSL kernels need contiguous slots, with optional padding between
them. The pool must not alias another operand: the Triton and CuTeDSL kernels raise `ValueError`
when it shares storage with one, even in disjoint bytes, while `impl="reference"` leaves nonaliasing
to the caller. Advancing slots is an in-place modification for autograd, so backward of a graph that
saved the pool raises. An eager call that passes validation bumps the pool's version once (under
`torch.inference_mode` too, unless the pool is an inference tensor); a compiled call bumps it
before running. CUDA Graph replay advances the pool without a bump: if a live training graph saved
the pool, call `torch.autograd.graph.increment_version(pool)` after each replay.
Positive `state_indices` must be unique and within the pool; non-positive routes return zero without
touching it. `has_initial_state=False` gives paged prefill a zero history before it overwrites a
fresh slot.

All three take `impl`. `impl="reference"` runs the PyTorch implementation on any device. It
accumulates in FP32, supports the activations `None` and `"silu"`, and validates `kernel_options`
without using them. With the default `impl="fused"`, each operation has two backends, chosen by
`kernel_options["backend"]`:

| `backend` | NVIDIA | ROCm |
|---|---|---|
| `"auto"` (default) | CuTeDSL; raises `ImportError` without `attn-gym[linear]` | Triton |
| `"fused"` | Triton | Triton |
| `"warpdrive"` | CuTeDSL | raises `ValueError` |

Other devices need `impl="reference"`. No backend falls back to another.

The portable Triton backend supports the activations `None` and `"silu"`; activations added with
`register_activation` run on warpdrive only. All three operations sum each output's taps in FP32
newest first, without FMA contraction, and apply the activation to the FP32 sum. Without an
activation, outputs equal the eager reference bitwise in every dtype; `torch.compile` can fuse the
reference's arithmetic differently, so a compiled reference need not match. SiLU outputs are not
bitwise: before rounding to the input dtype, their absolute error is at most
`2 * eps * max(1, |y|)`, with `eps` the FP32 machine epsilon. A sequence split across calls and
operations (a `causal_conv1d` prefix whose final history seeds a pool slot, a resumed
`paged_causal_conv1d` chunk, then `causal_conv1d_decode` steps) reproduces one `causal_conv1d` call
bitwise, final history included, and an all-zero history gives the bits of no history.

The `causal_conv1d` backward keeps every intermediate in FP32 and rounds once, when it stores a
gradient:

| Value | Computed | Rounded to the input dtype |
|---|---|---|
| output cotangent times the SiLU derivative | FP32, preactivation recomputed from the input | never stored |
| input and history gradients | FP32 sums over the later rows' cotangents | once, at the store |
| weight gradient | FP32 partials over fixed 64-row chunks, summed in order without atomics, then one FP32 sum over (batch, chunk) | once, after the sum |

So a BF16 or FP16 call gives its FP32 computation on the upcast inputs, rounded once. This covers
the gradient through the convolution output only: a `return_final_state=True` history is a
separate autograd branch, and autograd adds its cotangent to the already rounded input and history
gradients in the input dtype. The output, input and history gradients of a sequence do not depend
on what else is in the batch. The weight gradient's bits do: its chunks and their sum follow the
batch layout (dense or packed, `B`, `T`), so the same sequences batched differently round it
differently.

The Triton `causal_conv1d` tunes its launch configurations by default
(`kernel_options={"autotune": False}` or deterministic algorithms pin them). Every candidate
computes the same bits, so tuning only changes speed. `paged_causal_conv1d` and
`causal_conv1d_decode` advance their pools in place, so they never tune and have no `autotune`
option; their Triton tiles are fixed. The CuTeDSL schedules (`forward_config`, which decode also
takes, `input_grad_config`, `weight_grad_config`, `persistent_tma_input_gradient`) require
`backend="warpdrive"` and raise otherwise, with either `impl`, so that the default backend can
change without silently ignoring them. CuTeDSL never benchmarks: it launches fixed default
schedules unless these options name others. To tune `causal_conv1d` explicitly, call
`tune_causal_conv1d` and pass its result as `kernel_options=tuned.kernel_options()`, which names
the backend.

All three CuTeDSL operations accept `kernel_options={"batch_invariant": True}` with the built-in
activations (`None` and `"silu"`). This covers forward output and history. With the same upstream
gradients, `causal_conv1d` also preserves input and initial-history gradients. The weight gradient
sums contributions across the batch and is not covered. Invariant training packs dense rows
(the last tile and its gradient halo must fit in int32) and uses the direct input-gradient kernel.
It does not support `persistent_tma_input_gradient=True`. Registered activations and the Triton
backend (`backend="fused"`, or `"auto"` on ROCm) reject invariant mode; `impl="reference"`
validates and ignores it.

For speculative decoding, `causal_conv1d_decode(..., spec_decode=SpecDecodeCheckpoints(cu_seqlens,
checkpoint_slots))` verifies ragged rows of a token and its `k` drafts with the same arguments as
GDN's `recurrent_gdn_decode`: row `i` reads the `[W - 1, C]` slot `state_indices[i]` of the
ordinary pool and writes the history after its token `t` to `checkpoint_slots[i, t]`, so a
rejected draft needs no rollback. Output rows outside `cu_seqlens` (CUDA Graph padding) are
zero, as in GDN. Speculative decode runs on CuTeDSL (`backend="auto"` on NVIDIA, or
`"warpdrive"`) and `impl="reference"`; the Triton backend raises `ValueError`.
`batch_invariant=True` covers each row's output and checkpoints, as in ordinary decode.

The pool may also be a sliding view with overlapping slots, which keeps vLLM's
`[num_blocks, L, C]` conv buffer (`L = W - 1 + k`) in place, also when vLLM pads its blocks to a
page. A checkpoint one row after the previous token's writes only its newest row, so a row stores
`W - 1 + k` rows. Build both index tensors once per step, before the layer loop.
`SpecDecodeCheckpoints` shows the code and which slots a sequence may use together. With blocks
packed end to end, slot `b * L + t` is the history after token `t` of the row that owns block `b`:

```
block b (W = 4, k = 3)   [h1 h2 x0 x1 x2 x3]   last step verified x0..x3 and accepted 2
state_indices            b * L + 1             slot [h2 x0 x1]
checkpoint_slots         b * L + 0 .. 3        slots after y0, y1, y2, y3
block b after y0..y3     [x0 x1 y0 y1 y2 y3]
```

::: attn_gym.linear.causal_conv1d

::: attn_gym.linear.paged_causal_conv1d

::: attn_gym.linear.causal_conv1d_decode

::: attn_gym.linear.short_conv.ShortConvKernelOptions

::: attn_gym.linear.short_conv.ShortConvDecodeKernelOptions

::: attn_gym.linear.short_conv.ShortConvPagedKernelOptions

::: attn_gym.linear.short_conv.ShortConvConfig

::: attn_gym.linear.short_conv.tune_causal_conv1d

## Kimi Delta Attention

The KDA references use token-major tensors: query, key, and per-channel gate are
`[batch, sequence, heads, key_dimension]`; value is
`[batch, sequence, heads, value_dimension]`; beta is
`[batch, sequence, heads]`. Both recurrent and chunked forms support ordinary
PyTorch autograd and an optional recurrent state shaped `[N, H, V, K]`. Paged prefill and decode
use the same axis order with the leading dimension interpreted as cache slots.

`examples/linear/delta_rule_training.py` builds these operations into a small trainable
`[B, T, hidden_size] -> [B, T, hidden_size]` attention module (`--variant=kda`; the same module
runs the GDN recipe with `--variant=gdn`, swapping only the gate and the core). To mirror the
main Kimi block structure, projected Q/K/V pass through a causal depthwise SiLU
convolution, the forget and output gates use two-stage factorized projections,
and the per-head output uses learned RMS normalization before sigmoid gating.
`--backend=reference` uses the PyTorch reference throughout. The optimized `chunk_kda`
core used by `--backend=fused` supports Ampere or newer and owns the gate scan behind the same
public boundary, as does its separate `bound_gate` producer. Implementations may inline the
scan, but cumulative gates and chunk boundaries are not caller-visible representations.

The example explicitly runs projections in BF16 while retaining FP32 parameters and gate
math; no ambient autocast context is required. Distributed mixed-precision policies must
preserve `A_log` and `dt_bias` as FP32 when parameters are materialized, rather than only
casting activations inside `forward`. A module-wide BF16 FSDP policy violates that
contract. A correctness-first integration can keep the KDA unit under an FP32 policy while
its projections explicitly compute in BF16; isolating only the strict-FP32 decay state is
a future bandwidth optimization.

The optimized `chunk_kda` core requires Ampere or newer and `head_dim=128`. Homogeneous FP16 or
BF16 Q/K/V keep their dtype; FP32 or mixed inputs run in BF16. Warpdrive uses 16-token chunks
([Chunk backend selection](#chunk-backend-selection)). The Triton backend uses 64-token chunks
and takes its direct dense path when `B=1` and `T` is a multiple of 64. It converts other dense
inputs to equal-length packed sequences; pass `cu_seqlens` for explicitly packed `[1, T, H, D]`
inputs. Both forms preserve sequence boundaries, including empty sequences and partial final
chunks, through forward, backward and recurrent states. For fixed-capacity execution, the
terminal offset may be smaller than physical `T`; primitive forward
values outside `[0, cu_seqlens[-1])` are unspecified. `paged_chunk_kda` uses the same
Ampere-or-newer forward route while updating selected FP32 state-cache slots in place. Both chunk
backends return zero cotangents for inactive gate rows (the fused internal reverse scan writes
them; warpdrive zeroes them in its backward prologue). This does not sanitize arbitrary
parameterized gate producers: callers still need the masking rules below because ``0 * NaN`` can
poison their reductions.

!!! warning "FP16 intermediate range"

    Use L2-normalized Q/K with FP16, as the training example does, and keep states and state
    cotangents within the FP16 normal range. See "What the fused paths keep in FP32" in the
    Gated Delta Rule section for the boundary between the FP32 carry and the Q/K/V-dtype staging
    that this shares with GDN. BF16 on warpdrive keeps BF16 range under every
    `intra_chunk_dtypes` value ([Operand precision](#operand-precision)).

A captured graph with sequence capacity `N` keeps `cu_seqlens.shape == (N + 1,)`. If a
replay has `M <= N` nonempty sequences and `L <= T` active tokens, repeat the terminal
endpoint through the unused tail:

```text
[0, sequence_start_1, ..., L, L, ..., L]
```

The repeated ranges are ordinary empty sequences. Stateful APIs therefore retain `N`
state rows even when only `M` sequences are nonempty. Both `L` and `M` may change on
replay, but physical token capacity `T` and metadata capacity `N` may not.

Scheduling for this over-capture regime is automatic and selected independently for
each eligible chunk-parallel ragged kernel: a kernel switches to a bounded persistent
worker grid only when its capacity task count exceeds a few waves of that grid.
Persistent workers stride over the active chunk count built on device from
`cu_seqlens`, so chunk-compute launch overhead tracks active work rather than captured
capacity. Capacity-sized initialization and reduction work may remain. Exact or mildly
padded shapes keep capacity-sized STATIC grids whose padding CTAs return immediately. Two options
override that choice: `schedule` for Triton KDA and `persistent_tma_input_gradient` for warpdrive
short convolution.

Callers that use dynamic active lengths within fixed-capacity tensors must opt in to
masking. Ragged primitives read only `[0, cu_seqlens[-1])` from token-shaped inputs,
including output cotangents, and leave the suffix of token-shaped outputs and input
gradients unspecified. Four edge rules make those primitives safe to compose:

- **Caller buffer → ordinary operation:** value-mask the buffer. A zero cotangent does
  not neutralize a NaN activation in a weight reduction: `0 * NaN` is still NaN.
- **Parameterized producer → ragged primitive:** add a gradient barrier so the
  primitive's unspecified input-gradient suffix cannot enter the producer's reduction.
- **Ragged primitive → ordinary operation:** value-mask the primitive output before the
  ordinary operation saves it for backward.
- **Ragged primitive → ragged primitive:** do nothing; neither primitive reads the
  inactive suffix.

Construct one device-resident predicate inside the captured graph and reuse it at every
boundary. This keeps all masks consistent and lets replay recompute them when
`cu_seqlens[-1]` changes without a host read or recapture.

```python
from attn_gym.linear.kda import (
    active_token_mask,
    mask_inactive_token_gradients,
    mask_inactive_tokens,
)

active_mask = active_token_mask(hidden, cu_seqlens)
hidden = mask_inactive_tokens(hidden, active_mask)  # Caller → ordinary projection.
projected = input_projection(hidden)
projected = mask_inactive_token_gradients(projected, active_mask)
stage = ragged_primitive_one(projected, cu_seqlens=cu_seqlens)
output = ragged_primitive_two(stage, cu_seqlens=cu_seqlens)  # No mask between primitives.
output = mask_inactive_tokens(output, active_mask)
output = output_projection(output)
output = mask_inactive_token_gradients(output, active_mask)  # Model boundary.
```

`mask_inactive_token_gradients(x, active_mask)` preserves forward values while zeroing
inactive automatic-differentiation paths. For contiguous packed CUDA tensors in eager
mode its autograd path aliases `x` in the forward and row-masks cotangents. Compiled
graphs, `torch.func` transforms, forward-mode AD and unsupported layouts use the
`torch.where(mask, x, x.detach())` form, which materializes an elementwise result;
Inductor can fuse it. Automatic-differentiation paths are zero on inactive rows,
and subsequent derivatives inherit the same mask. Recurrent
and convolution states have one row per logical sequence rather than one row per physical
token, so token masks must not be applied to them.

::: attn_gym.linear.kda.active_token_mask

::: attn_gym.linear.kda.mask_inactive_tokens

::: attn_gym.linear.kda.mask_inactive_token_gradients

`DeltaRuleAttention.forward` passes explicit offsets to its short convolution and `chunk_kda`
(or `chunk_gdn`);
the selected implementation owns its sequence-local scan and scheduling. Set
`mask_inactive_capacity=True` only when the packed tensor reserves physical rows beyond
`cu_seqlens[-1]`; dense and exact-packed
callers leave it disabled and pay no masking cost. The optimized boundaries are
first-order and do not support higher-order autograd. Run
`python examples/linear/delta_rule_training.py --backend=fused --packed --batch-size=4 --tokens=256`
to sample token-level lengths from a truncated Zipf distribution, pack them exactly
into one physical batch, print their `cu_seqlens`, and pass those offsets through the
complete training step. The complete composed core forward and backward use private custom
operators with fake-tensor registrations and first-order autograd wrappers, so fused
`chunk_kda` supports strict `torch.compile(fullgraph=True)` and CUDA Graph capture for
fixed physical token capacity and sequence count. Packed reference execution is
eager-only: it reads `cu_seqlens` on the host to run each logical sequence
independently. Boundary values and the active token count may change on replay;
changing the physical token capacity or sequence count
requires recompilation or recapture. Pass `--compile` to compile the complete example as
one full graph. This keeps the custom KDA core behind its registered operator boundary
while allowing
Inductor to fuse the surrounding PyTorch normalization and remaining pointwise work.
The bounded gate itself uses private forward and backward operators. It can be
combined with `--profile`; compilation warmups run before the
trace starts. Profiling requires transformer-nuggets and writes a native Perfetto `.pftrace`
through the shared `attn_gym.testing.profile_trace` helper. Like FLA's default training path, its backward recomputes the W/U,
gated Q/K, recurrent-state, and
corrected-value intermediates instead of retaining them across the forward/backward
boundary.

Graph-safe active-token replay does not by itself make complete model time proportional
to `L`. The ragged short convolution, gate scan, and KDA core avoid reading inactive
token values, but the example's projections, output normalization, output gate, and
output projection still process physical capacity `T`. An end-to-end integration needs
active-prefix-aware surrounding operations to turn smaller `L` into a comparable step-time
reduction. Million-token training also requires model-level activation checkpointing and
context parallelism; this single-device example implements neither distributed policy.

The module can sit behind a transformer layer's attention slot while state is
threaded explicitly:

```python
from examples.linear.delta_rule_training import DeltaRuleAttention

attention = DeltaRuleAttention(hidden_size=512, num_heads=4, head_dim=128).cuda()
first = attention(hidden_states[:, :128], return_final_state=True)
second = attention(
    hidden_states[:, 128:],
    first.final_state,
    initial_conv_state=first.final_conv_state,
    return_final_state=True,
)
```

The example intentionally is not checkpoint-compatible with Kimi K3. A model
adapter must still provide exact checkpoint parameter names and initialization,
the model's packed-sequence metadata, cache layout, and distributed execution policy. The
short convolution, factorized gates, and learned gated RMS normalization match
the production structure but remain ordinary PyTorch teaching implementations.

The two public KDA cores share one gate contract: `gate` is the per-token
natural-log decay before any prefix sum. `chunk_kda` owns the natural-log-to-log2
conversion and the cumulative sum within each backend's chunk; `recurrent_kda` performs only the
conversion because recurrence consumes one token decay at a time. This keeps chunking out
of model code and lets callers switch execution modes without changing gate
representation. Custom producers should return finite, nonpositive values. The Triton fused
backend requires about `[-5.914, 0]` (`MAX_GATE_LOWER_BOUND_MAGNITUDE`). Warpdrive's recommended
training floor is about `-5.25` (`-WARPDRIVE_MAX_GATE_LOWER_BOUND_MAGNITUDE`). For finite
gate factors with
`fastmath=True`, each aligned 16-token sum in each channel must exceed `-126 * ln(2)` (about
`-5.45` per token for uniform gates). With `fastmath=False` the limit is about `-128 * ln(2)`.
Staying above that threshold does not guarantee accurate gradients. About `-5.25` is an empirical
training guideline for a uniform gate, not a safe cutoff for every input. Decayed Q/K operands
can round to zero. In backward, an inverse-decayed key times a score gradient can overflow before
the opposing decay cancels it. Large key components, large output gradients (including
loss scaling), or concentrating the decay on one token all reduce the margin. For example, at a
uniform `-5.25`, `2^-g` reaches about `2^114` after 15 tokens. With a unit key and a score
gradient of `2^15`, their product already exceeds the FP32 range.

FP16 cannot hold the inverse decay across 16 steep gates, so warpdrive FP16 uses TF32 decay
operands and shares the BF16 gate range above. However, recurrent-state interactions and backward
state-cotangent intermediates are still staged in FP16:

- Keep keys L2-normalized and keep states, state cotangents, and intermediate products
  (state-cotangent-by-decayed-key products before `beta` scaling, and `scale * d_output` when
  `scale > 1`) well within the FP16 finite range (`<= 65504`).
- Steep decays can flush FP16-staged decayed queries and keys below the smallest FP16 subnormal
  (`2^-24`) to zero even when the exact product with the state or cotangent would be normal.

These range limits are not checked at runtime; prefer BF16 if state magnitudes, loss scaling, or
decays can push intermediates outside FP16 range. The training example uses the Kimi-style FP32
transform `lower_bound * sigmoid(exp(A_log) * (raw_gate.float() + dt_bias))`, which is model
policy rather than part of the public KDA API.

Both cores select their implementation with `impl`: `"fused"` runs the optimized kernels
and enforces their constraints (the chunked core requires `head_dim=128` and Ampere or newer,
preserves homogeneous FP16/BF16 Q/K/V, normalizes FP32 or mixed inputs to BF16, and chunks at
64 tokens on the Triton fused kernels and 16 on warpdrive; the fused recurrent scan is
inference-only), while `"reference"`
runs the eager FP32 oracle behind the identical packed contract on any hardware and head
dimension, and stays differentiable. There is no automatic fallback between implementations, and
the chunk-versus-recurrent switch is caller policy (the recurrent scan typically wins for short
sequences of a few dozen tokens or fewer).

`recurrent_kda_decode` is the serving-specific ordinary and speculative decode path. It
consumes channel-major post-convolution QKV (`[Q for all heads | K for all heads | V for all
heads]`), raw gate and beta projections, and a paged state cache. Q/K normalization, gate
activation, beta sigmoid, recurrence, output, and state-cache/checkpoint updates run in one
fused kernel (`"backend": "auto"` selects warpdrive on SM100-family GPUs with CuTeDSL and
TVM-FFI when `K >= 64` and `K % 8 == 0` for any `V >= 1`, and Triton otherwise; explicit
`"warpdrive"` supports any `1 <= K <= 256` on NVIDIA SM80+). Callers may provide a stable output buffer
for allocation-free CUDA Graph replay. For prefill, `paged_kda_prefill` takes the same raw projections with `A_log`, `dt_bias`, and
`lower_bound`, fusing the transforms on SM100 warpdrive (bit-identical to preparing them first)
and falling back to standalone transforms + `paged_chunk_kda` on other backends and modes.

### Replay-backed chunk decode

To match chunked training during decode, use `paged_chunk_kda` or `paged_chunk_gdn` with
`replay_state` and pass `kernel_options={"batch_invariant": True}` to both it and `chunk_kda` /
`chunk_gdn`. An invariant recurrent step still groups additions differently than chunked
training. The
[`examples/linear/kda_zero_drift_decode.py`](https://github.com/meta-pytorch/attention-gym/blob/main/examples/linear/kda_zero_drift_decode.py)
example prefills part of a chunk, then decodes one token at a time. Pass the **same state pool
and replay buffer** on every call. The pool holds the last completed 64-token boundary and the
buffer holds the unfinished suffix. Replaying that suffix restores the training reduction order.
Requests can pause or change position in a packed batch. Keep each request's slot in both
caches, and reorder `state_indices` to match the new batch. Switching to state-only decode
would discard the unfinished suffix.

For replay-backed `paged_chunk_kda` or `paged_chunk_gdn`, a serving engine can plan its pool
before allocating device memory. `ReplayState.slot_layout(num_heads, head_dim)` returns the
per-slot shape and dtype of each cache in constructor order (for GDN, pass
`key_heads=local_key_heads, scalar_gate=True`). To initialize empty slots, only the counts need
to be zero:

```python
import torch
from attn_gym.linear import ReplayState

layout = ReplayState.slot_layout(local_num_heads, head_dim)  # GDN: add key_heads=..., scalar_gate=True
replay_state = ReplayState(
    *(torch.empty((num_slots, *shape), dtype=dtype, device=device) for shape, dtype in layout)
)
replay_state.count.zero_()
```

The current fused KDA kernel requires key and value dimensions of 128; GDN supports equal `K = V` of 64 or 128.
A pool may pad the stride between slots, and the count tensor may be shaped `[num_slots, 1]`
or `[num_slots]`.

Replay runs on either chunk backend. Triton kernels maintain the replay caches for both, and one
chunk pass over each request's suffix and new tokens runs on the backend that
`kernel_options["backend"]` selects. Dense decode, ragged decode and speculative verify rows all
take that path. The result reproduces that backend's `chunk_kda` or `chunk_gdn` over the whole
stream bit for bit when the inputs are equal and both calls run the same plan:

- **Math:** use the same backend and operand precision. For KDA, keep `chunk_kda` at its default
  `scale=1/sqrt(K)` and `fastmath=True`, since `paged_chunk_kda` fixes both. For GDN, pass the
  same `scale` to `chunk_gdn` and `paged_chunk_gdn`.
- **Inputs:** replay casts Q/K/V to BF16 and stores boundary states in the pool's dtype. The
  guarantee therefore holds for BF16 Q/K/V and an FP32 pool. FP16 inputs match a BF16-cast
  `chunk_kda` / `chunk_gdn` instead (with KDA `intra_chunk_dtypes` resolved as for BF16 inputs),
  and a BF16 pool rounds each completed boundary state before the next call resumes from it.
- **Kernel configurations:** the fused backend autotunes its kernels per shape/mode bucket
  (for example, the output kernel picks `BK` in `{32, 64}` for KDA and `{32, 64, 128}` for
  GDN), so a replay call and a full-stream call can reduce in a different order.
  Bitwise agreement needs `kernel_options={"batch_invariant": True}` on both calls, or
  matching configurations.
- **Plans:** apart from those configurations the fused backend has a single plan. warpdrive's plan
  depends on the packed shape and SM count: it may share KDA prep or pick a piece-chain plan
  ([Batch invariance](#batch-invariance)). Paged replay plans one pass over its pack. Training
  plans also depend on whether autograd records the call, so reentrant activation
  checkpointing differs at rounding level between its passes
  ([Operand precision](#operand-precision)). Each choice rounds differently, so a replay step can
  differ at rounding level from a `chunk_kda` or `chunk_gdn` call with a different batch
  composition or sequence length unless both calls set
  `batch_invariant=True`
  ([Determinism](determinism.md#warpdrive-chunk-kernels)).

### Warpdrive chunk KDA

To select warpdrive explicitly, pass `kernel_options={"backend": "warpdrive"}` to `chunk_kda`
([Chunk backend selection](#chunk-backend-selection)). As on Triton, homogeneous FP16 or BF16
Q/K/V keep their dtype; FP32 or mixed Q/K/V run in BF16. Gate, beta and the entry state run in
FP32. The output keeps `q.dtype`; gradients return in their inputs' dtypes. Warpdrive uses
warpdrive CuTeDSL kernels (CuTeDSL 4.6.2 or newer, the `[linear]` extra) and has no cuDNN Frontend
runtime dependency. Like the other
implementations, it returns `(output, final_state)`; request the latter with
`output_final_state=True`. Dense calls, including `B > 1`, run as one packed sequence per batch
row. Operands with TMA-compatible innermost modes and aligned outer strides (beta: an
element-aligned contiguous inner mode) are passed without copies; others are copied first, as in
the fused backend. By default the forward uses the unsplit recurrence:
one persistent work item per sequence and head, which leaves the GPU underused for a few
long sequences at low head counts. The backward, with or without states, runs warpdrive's own
BT16 kernels and is exact by default. Callers that guarantee normalized keys, post-sigmoid beta,
and nonpositive decay increments may set `split_backward` and/or `split_forward` to `True` in a
warpdrive `kernel_options` mapping to opt into approximate forgetting-horizon splitting: a sequence is cut
only where its cumulative decay has crossed the kernel's threshold, and each cut item rebuilds its
entry state from zero over a short warmup window. Gates that never forget produce no cuts and
reproduce the unsplit result exactly; when cuts are accepted the result stays within the
low-precision error budget while exposing several times the parallel work. The threshold is a
margin of bits past the output dtype's half-ulp, not an underflow.
`split_forward` affects only the forward recurrence: unless `split_backward` is also enabled,
backward computes the exact unsplit recurrence's gradient rather than the derivative of the split
forward. The
implementation chooses the split count from the input geometry; no public split-size knob is
exposed. Split schedules currently require a no-state call, so context parallelism never uses them.

For skewed packs, `kernel_options={"backend": "warpdrive", "device_plan": True}` lets each
CUDA-graph replay choose between the uncut scan and the length-aware chain from `cu_seqlens`
([Device plan choice](#device-plan-choice)). The option leaves eager calls and exact
recomputation on the host plan.

Without replay, warpdrive `paged_chunk_kda` plans like `chunk_kda`, with or without state
checkpoints. Given the same pack, FP32 entry states, math options and preparation plan, the
active routes' output rows match bit for bit, and each updated slot holds the unpaged FP32
final state cast to the pool dtype. Null routes zero their rows; rows past `cu_seqlens[-1]`
are unspecified. Paged KDA takes the inference plan, so setting `exact_recompute=True` on
`chunk_kda` can break equality ([Operand precision](#operand-precision)).
With replay the pool stores the last complete 64-token boundary, not necessarily the final state.
Paged KDA does not support forgetting-horizon splits.

`kernel_options={"schedule": "persistent"}` is for CUDA graphs whose replays can carry far fewer
tokens than the capacity they were captured for. The default static grid launches one CTA per
capacity chunk, so a replay at 1/16 of capacity still pays for the empty CTAs; the persistent grid
strides over only the active work. Persistent scheduling wins when only a small fraction of
capacity is active (roughly below a quarter) and is slower at full capacity. On packed inputs the
schedules are bitwise identical. It requires the TMA output path (Hopper or newer). A dense call that
asks for it runs the packed kernels, which are not guaranteed to round gradients like the dense ones
([Determinism](determinism.md)). `schedule` selects Triton grids, so the warpdrive backend rejects `"static"` and
`"persistent"`: its grids follow the SM count and always stride over the active work only, so
over-captured graphs need no option there. Under `"backend": "auto"` the GPU decides which backend
runs; to force the persistent grid everywhere, set `"backend": "fused"` too.

### Operand precision

`kernel_options["intra_chunk_dtypes"]` controls warpdrive chunk KDA, including paged and staged
calls and context parallelism. It is not a GDN option. Within each 16-token KDA chunk, the first
dtype is for products of decayed keys and queries; the second is for the triangular solve and
its contribution to the output. A single dtype sets both. All products accumulate in FP32.

The table describes the standard recurrence, not approximate forgetting-horizon splits.
**Operands** lists decay / solve / inter-chunk state matmuls in forward and backward; B = BF16,
T = TF32, F = FP16. **Match** asks whether backward reconstructs the forward's rounded operands,
not whether gradients are exact in real arithmetic. **Causal** means
that at fixed shape and plan, later tokens cannot change earlier output bits through rounding.
This assumes finite intermediates; even a masked product of zero and NaN can produce NaN.
**Accuracy vs Triton** and **Speed** summarize the relative BF16 training trade-offs against an
FP64 reference (native FP16 is outside the BF16 comparison).

| Choice | Operands | Match | Causal | Accuracy vs Triton | Speed | Use when |
| --- | --- | --- | --- | --- | --- | --- |
| `"bf16"` | B/B/B | Yes¹ | Yes | Lower | Fastest | Minimize BF16 training time |
| `"tf32+bf16"` (BF16 default) | T/B/B | Yes¹ | Yes | Higher | Second | Balance accuracy and speed |
| `"tf32"` | T/T/B | Yes¹ | Yes | Highest | Third | Minimize numerical error |
| FP16 inputs (fixed, no option) | T/F/F | Yes¹ | Yes | — | — | Native FP16 |
| Triton fused | Separate kernels | No² | Yes | Baseline | Fourth | Use the portable backend |

¹ On the per-tile path all four warpdrive choices reconstruct the forward's rounded operands,
including native FP16. The shared-prep forward is an exception: it folds the inverse and beta
into shared records, while backward recomputes the per-tile formula and can round differently.
`kernel_options["exact_recompute"]` controls this choice:

- **Omitted (default):** inferred from grad mode (`True` when autograd records the call,
  `False` under `torch.no_grad`, `torch.inference_mode`, or when no input requires grad).
- **`True`:** forces the per-tile path even without autograd, trading speed on small packs for
  matching forward/backward numerics. With two SMs per head it also keeps the piece chain, which
  only training gains from there.
- **`False`:** allows shared prep and the inference plan even under autograd, trading exact
  backward operand matching for a faster forward.

The option exists only where it can act: Triton rejects it, and `paged_chunk_kda`, which has no
backward, rejects it on every backend. Triton likewise rejects `intra_chunk_dtypes`. An approximate
`split_forward` already avoids shared prep, so `True` changes nothing there, and its gradient stays
that of the unsplit recurrence.

`chunk_kda_prepare` infers `exact_recompute` at `prepare`. Callers that differentiate `run`
inside a custom autograd function (where grad mode is off) should pass
`kernel_options={"backend": "warpdrive", "exact_recompute": True}`; `context_parallel_kda` sets it
automatically when warpdrive runs. When
autograd records an `exact_recompute` call whose backward uses a piece-chain plan (and for
`chunk_gdn`), forward saves intermediate FP32 piece states on the tape so backward recomputes from
the exact states forward produced (under `torch.compile`, that buffer is conservatively sized from
symbolic shapes to avoid token-count guards).

A GDN warpdrive forward that saves those states can chain where the same call without autograd
runs uncut (two SMs per sequence and head, mean length of at least 2048 tokens). So can packed KDA
under `exact_recompute`, with two SMs per head and a mean length of at least 3072 tokens. Warpdrive
training plans therefore depend on whether autograd records the call. Reentrant activation
checkpointing (`checkpoint(use_reentrant=True)`) runs its first pass without grad: that pass takes
the inference plan, while the recompute in backward takes the training plan. The two passes differ
at rounding level, and on skewed GDN packs the first pass loses the chained forward's speedup.
Non-reentrant checkpointing records both passes and takes the training plan in both.

² Triton uses 64-token chunks and its own factorization. It builds diagonal inverse blocks in
FP32 and stores the assembled inverse and attention scores in the Q/K/V kernel dtype. Its
backward can split decay factors around a different reference row than its forward. See
[Fast math and precision](#fast-math-and-precision).

Native FP16 has one fixed kernel set and rejects an explicit `intra_chunk_dtypes`. It uses TF32
decay products because inverse decay can overflow FP16; its solve operands are FP16 without
per-tile range scaling. Optimized `chunk_kda` and `paged_chunk_kda` cast mixed
or FP32 Q/K/V to BF16. Paged replay uses BF16 even for FP16 inputs. In both cases, use a BF16
choice. The staged `chunk_kda_prepare` requires matching FP16 or BF16 Q/K/V, and its backward
inherits the precision.
A precision choice incompatible with the kernel dtype raises
`ValueError` before dispatch. Triton rejects the option; `impl="reference"` validates and ignores it.
For bitwise comparisons across calls, see [Determinism](determinism.md#warpdrive-chunk-kernels).

### Fast math and precision

`fastmath` controls gating exponentials in KDA's forward, backward, recomputation, and CP summaries.

| Backend | `True` (default) | `False` |
|---|---|---|
| Triton fused KDA | Fast, approximate exponentials | Non-fast exponentials that preserve FP32 subnormal results |
| `impl="reference"` | Normal PyTorch math | Normal PyTorch math |
| warpdrive KDA | Flush-to-zero approximate exponentials and reciprocals | Non-flushing approximate exponentials and reciprocals that preserve FP32 subnormal results |

The fused forward intra-chunk diagonal kernel rebases each 16-row subchunk at its first row, so
every output depends only on earlier gates. At steep gates the last rows' factors then fall below
`2^-126`: `fastmath=True` flushes them, losing those rows' within-subchunk terms at constant
gates below about `-5.82` (inside the `-5.914` bound), while `fastmath=False` keeps them as
subnormals. The fused backward intra-chunk kernel splits its decays so that a factor flushes only
when the decay it belongs to is below `2^-126`, so `fastmath=True` gradients stay accurate up to
the gate bound; such a decay is still lost with `fastmath=True` even when a large K entry would
make its term normal. Its in-subchunk factors reach `2^68.3` there, so
at the gate bound the backward needs Q entries and `beta`-scaled K entries below `2^59.7`.

warpdrive's forward and backward (`chunk_kda`, and the staged handles' `run` when unsplit) and its
unsplit CP summaries give bitwise-identical results in both modes while every in-chunk decay stays
at or above `2^-126`, as the [KDA gate contract](#kimi-delta-attention) implies. Split CP
summaries, and the staged passes over their pieces, do not: they compose their pieces in 3xTF32
with `True` and in FP32 with `False`, which round differently at FP32 precision even when no
decay flushes. Below `2^-126`, `False` keeps
the gate exponentials and their reciprocals from flushing, so a decayed state or summary entry
stays an FP32 subnormal instead of zero. The exception is the tensor-core walk of the piece
chain (used on larger packs): its TF32 operands flush subnormal
carried states to zero. The reciprocal of the in-chunk decay stays finite while every
aligned 16-token per-channel sum exceeds about `-128 * ln(2)` (a uniform gate of at least `-5.54`)
instead of `-126 * ln(2)`. Results stay finite there only while each key entry times that
reciprocal fits FP32, so `|k|` must stay below 2 at the limit; L2-normalized keys satisfy this.
Preserving subnormals does not restore contributions already lost when staging matmul operands.
The training guideline of about `-5.25` therefore applies with either setting.

Use the same value for staged forward and backward preparation. Choose it before warmup and
CUDA Graph capture. FP16/BF16 rounding and the documented gate-range limits apply in both modes.

`bound_gate` and `gate_transform` have separate flags, also defaulting to `True`.
For non-fast math in both gate production and attention:

```python
from attn_gym.linear import chunk_kda
from attn_gym.linear.kda import bound_gate

gate = bound_gate(raw_gate, A_log, dt_bias, fastmath=False)
output, final_state = chunk_kda(q, k, v, gate, beta, fastmath=False, output_final_state=True)
```

The training and CP examples use `--fastmath` by default; `--no-fastmath` selects `False`.
Paged chunk and replay execution use `True`.

::: attn_gym.linear.chunk_kda

::: attn_gym.linear.paged_chunk_kda

::: attn_gym.linear.paged_kda_prefill

::: attn_gym.linear.recurrent_kda

::: attn_gym.linear.recurrent_kda_decode

::: attn_gym.linear.Impl

## Context Parallelism

Every delta-rule token step is affine in the V-major recurrent state, so any token range
collapses to one FP32 map `H_out = H_in @ A + B`, packed as `[HV, V + K, K] = [bias; transition]`
(one map per value head; GQA key heads are expanded by the factor kernels).
Context parallelism is therefore a prefix scan over these summaries, and the same machinery serves
KDA and GDN (the Triton summary kernels read a scalar decay per head for GDN or a vector for
KDA; warpdrive has native GDN summary kernels). The
public surface has three tiers so that new partitionings or communication topologies never add
options to an op.

### Terminology and index spaces

Anything a plan is built from is **global**; anything that touches a tensor on a rank is
**local**.

| term | meaning | space |
|---|---|---|
| global stream | the whole packed token stream, `cu_seqlens_global` | global |
| sequence | one document in the global stream | global |
| fragment | one contiguous global token range a rank owns; may cover several sequences. A rank owns a list of them: one for a contiguous shard, two for zig-zag | global |
| subsequence | the tokens of one fragment that belong to one sequence; a fragment covering several sequences has several subsequences, and each becomes one `cu_seqlens` segment of the owner's span | global |
| span | the concatenation of a rank's fragments, in the order it listed them: the packed `q`/`k`/`v`/`output` tensors on that rank, with `cu_seqlens` marking its subsequence boundaries | local |
| chunk | the `attn_gym.linear.kda.stages.CHUNK_SIZE` (64) token block the fused kernels work in (WY factors and one state step per block); every subsequence is chunked on its own, starting at its first token, so its last chunk may be partial and no fragment cut needs to be chunk-aligned | local |
| summary | the `[bias; transition]` map of a token range of the span | local range |
| slot | `gathered[cp_rank][f]`: one per fragment. Forward, the summary of fragment `f`'s last subsequence; backward, the reverse map of its first; the identity when nobody needs it | (cp_rank, fragment) |
| predecessors / successors | the slots holding a fragment's sequence's earlier / later pieces, in token order | (cp_rank, fragment) |
| terminal | subsequences that end their sequence; true final states live there | local index |

Fragment cut points are arbitrary global tokens: chunking restarts at every subsequence, so they
need no alignment to sequences or chunks. With `cu_seqlens_global = (0, 40, 232, 384)` and the
zig-zag table `fragments_global = [[(0, 96), (288, 384)], [(96, 192), (192, 288)]]`:

```text
global tokens   0     40             96       192   232      288      384
sequences       |- s0 -|------------ s1 --------------|-------- s2 --------|
rank 0           [====== frag A ======]                        [= frag B =]
rank 1                                 [ frag C ][= frag D ==]

rank 0 span:  A∩s0 | A∩s1 | B∩s2     local cu_seqlens (0, 40, 96, 192)
rank 1 span:  C∩s1 | D∩s1 | D∩s2     local cu_seqlens (0, 96, 136, 192)
slot order:   s1 = A∩s1 -> C∩s1 -> D∩s1        s2 = D∩s2 -> B∩s2
```

`state_summaries(bounds)` takes an `int32 [R, 2]` device tensor of **local** span ranges and is
exact over whole chunks of one subsequence: `start = sub_start + 64·i`, `stop = sub_start + 64·j`
or the subsequence end, never crossing a `cu_seqlens` boundary; `start == stop` is the identity.
The recipe always passes whole subsequences, `(cu_seqlens[i], cu_seqlens[i + 1])`.

### Local computation: prepare, summarize, run

**Primitives** (`attn_gym.linear.kda.chunk_kda_prepare` / `chunk_kda_prepare_backward`, and
`attn_gym.linear.gdn.chunk_gdn_prepare` / `chunk_gdn_prepare_backward`) split the fused core
around the communication point without exposing its WY factors:

```python
from attn_gym.linear.kda import chunk_kda_prepare, chunk_kda_prepare_backward

prepared = chunk_kda_prepare(q, k, v, gate, beta, cu_seqlens=cu_seqlens)
summaries = prepared.state_summaries(bounds)  # [bias; transition] per range
# ...exchange summaries and compose each subsequence's entry state...
output, final_state = prepared.run(initial_state, output_final_state=True)

grads = chunk_kda_prepare_backward(prepared.saved, d_output, initial_state, scale=prepared.scale)
grad_summaries = grads.state_grad_summaries(bounds)  # reverse maps [bias; transition]
# ...exchange and compose each subsequence's exit cotangent...
dq, dk, dv, dgate, dbeta, _ = grads.run(d_final_state)
```

Read `prepared.saved` after the `run` that the backward differentiates. Under
`exact_recompute`, a warpdrive `run` may rebind `prepared.saved` to a tape holding that run's
entry states for backward (see [Operand precision](#operand-precision)). An earlier tape keeps an
earlier run's states, and `chunk_kda_prepare_backward` rejects a tape read before any `run` when
piece entry states are required. To keep `prepared.saved` across an autograd boundary, save its
type along with its tensors rather than unpacking a fixed field list, and rebuild it with
`saved_type._make(tensors)`.

The type of `prepared.saved` carries the forward's `fastmath` and `kernel_options`, so the backward
inherits them when you omit them, whatever happened to the options dict since. Repeating an option is
allowed, but one that contradicts the forward raises. `"backend": "auto"`, `"schedule": "auto"`,
`"autotune": True` and `"batch_invariant": False` pin nothing, so they inherit too. Deterministic
mode is not saved: each launch checks it, so turning it on after the forward still pins the
backward's Triton configurations.

Each `bounds` row names one local `cu_seqlens` segment (or a whole-chunk run inside one), and
one call returns every row's map; the context-parallel routing supplies the rows. Both backends
split long ranges into pieces when the span's shape leaves SMs idle, scan the pieces in parallel
and compose their maps on the device (the Triton summaries through work items within a static
budget, warpdrive's as described under [warpdrive local execution](#warpdrive-local-execution)).
The split depends on the span length, sequence and head counts, selected tile size and SM count;
unsplit, whole ranges scan in one kernel without a planner or compose launch. Planning reads only
device values, preserving CUDA Graph replay across different `bounds` values of the same shape.
`attn_gym.linear.context_parallel` holds the pure-PyTorch algebra on summaries (`merge_state`,
`compose_summaries`, `neutral_summary`).

### Ownership: from global fragments to local routing

**Ownership plans** (`attn_gym.linear.context_parallel.ContextParallelPlan.from_fragments`) take
every rank's fragments. You choose them in plain Python; the plan cuts each fragment at sequence
boundaries into `Subsequence`s, one span `cu_seqlens` segment each, and derives the routing:
which fragments need a forward or reverse summary (one gather slot per fragment), which slots to
fold for each entry state or exit cotangent, and which subsequences end their sequence and
therefore hold true final states. Two pieces of one document on the same rank are simply two span
segments whose entry states the routing supplies, so contiguous shards, zig-zag load balancing, and
document-aligned partitions differ only in the fragment lists. The fragments must tile
`[0, total_tokens)` exactly once. `plan.routing(device)` materializes the same routing as
fixed-shape device tensors; `summary_slots` / `grad_summary_slots` fill a rank's `[slots, ...]`
buffer from a prepared handle and a routing, and `compose_entry_states` /
`compose_exit_cotangents` fold the gathered `[world, slots, ...]` buffers into each subsequence's
entry state or exit cotangent; the collective in between is the caller's.
[`examples/linear/delta_rule_context_parallel.py`](https://github.com/meta-pytorch/attention-gym/blob/main/examples/linear/delta_rule_context_parallel.py)
builds contiguous and zig-zag fragment lists in a dozen lines.

Routed folds use one **root-fold policy**, without a workload-dependent switch. Nonempty chains
for the same document on a rank share a root: its kernel program keeps the accumulator between
linked checkpoints rather than restarting each prefix from zero. Backward does the same in reverse
order. The `predecessor_links` and `successor_links` rows contain `(length, next_row, is_root)`;
empty and padded rows are singleton roots that produce zero. This preserves the sequential IEEE
FP32 arithmetic and requires no additional communication. It removes repeated prefix work but can
cost some parallelism for short chains.

### Communication: the all-gather recipe

**Reference recipe** (`attn_gym.linear.context_parallel.context_parallel_chunk`, bound as
`attn_gym.linear.kda.context_parallel_kda` and `attn_gym.linear.gdn.context_parallel_gdn`) moves
summaries with one padded all-gather per direction and owns the autograd function; it is generic
over the delta-rule variant through a `StagedOp` pair of the two `prepare` entry points, but not
over the communication topology. `context_parallel_conv_history` builds the short convolution's
`initial_state` from the same routing (`plan.routing(device, conv_history=W - 1)`). For a
point-to-point pipeline, a recursive-doubling scan over `compose_summaries`, DTensor, or
communication overlap, compose the staged primitives and the routing helpers (`summary_slots`,
`compose_entry_states`, ...) around your own collective; the primitives and plans are unchanged.
Sharding does not cost accuracy: against an FP32 reference, sharded gradients match the unsharded
fused op's error to within noise for both ops. When a rank's span is one whole subsequence (a
routing built with `max_subsequences=1`, the usual case for one long document over contiguous
shards), the recipe passes `cu_seqlens=None` to the stages, so a chunk-aligned span runs the same
dense kernels as an unpacked `chunk_kda` call; the choice follows the routing's shape, so it is
fixed per captured graph.

```python
from attn_gym.linear.context_parallel import ContextParallelPlan
from attn_gym.linear.kda import context_parallel_kda

# Two ranks, one fragment each: the global stream split down the middle.
total_tokens = cu_seqlens_global[-1]
half = total_tokens // 2
plan = ContextParallelPlan.from_fragments(
    cu_seqlens_global, [[(0, half)], [(half, total_tokens)]], cp_rank=dist.get_rank(group)
)
token_ids = plan.global_token_ids(device)  # gather global tensors into this rank's span
routing = plan.routing(device)  # the layout as fixed-shape device tensors
output, final_state = context_parallel_kda(q, k, v, gate, beta, routing=routing, group=group)
true_final_states = final_state[routing.terminal]  # boolean indexing syncs; see below
```

### CUDA Graph replay: fixed storage, changing layout

The recipe starts each sequence from zero, always returns every subsequence's exit state, and does
not accept `initial_state` or `output_final_state=False`. Every index it uses comes from the
routing tensors, so a CUDA Graph captured around it replays for any document layout and fragment
table within the routing caps: capture with `plan.routing(device, slots=S, max_subsequences=N)`
(at most `S` fragments per rank, `N` segments per span, the same span length), then copy each new
layout's routing tensors into the captured ones. Eager callers pass no caps.

The host plan is not rerun by graph replay. Before each replay, build the new plan outside
capture, arrange the new inputs in its span order, and copy its routing values into the existing
device tensors. Do not replace those tensors: the captured kernels use their original addresses.
The process group, per-rank span length, routing caps, and convolution history width remain fixed.

The recipe returns `N` exit-state rows; only those where `routing.terminal` is set are true final
states. Boolean indexing produces a variable-size result and synchronizes, so keep all `N` rows
inside capture and use a fixed-shape device mask or a per-row cotangent buffer. Update that
cotangent buffer before each replay, setting nonterminal rows to zero. Host-side `plan.terminal`
indices are useful outside capture, or when terminal rows never change; capturing
an index selection from them does **not** make it follow later layouts. Update routing only
between complete forward/backward steps, not while backward still needs the previous layout.

### Document-aligned fragments: CP-invariant bits

If every fragment boundary is a document boundary, no rank needs another rank's state: each
document runs from the zero state to its end on the rank that owns it, exactly as the unsharded
op runs it. The recipe above then composes nothing (every entry state is zero), and its output,
gradients, and final states are **bitwise identical for any CP degree and any document-aligned
fragment table, including CP=1**, with `kernel_options={"batch_invariant": True}` on all calls.
`document_aligned_fragments` in
`examples/linear/delta_rule_context_parallel.py` (`--partition documents`) assigns whole documents
to ranks, longest first onto the least-loaded rank, so ranks stay within one document's length of
each other. What it cannot do is split a document that does not fit on one rank; that is what
the summaries above are for.

For documents split across ranks, the [batch invariance](#batch-invariance) guarantee covers
unchanged rank-local fragments, not a different partition of a document.

### warpdrive local execution

On SM100-family GPUs the default backend (or an explicit
`kernel_options={"backend": "warpdrive"}`) runs each rank's local passes with warpdrive's
kernels, for KDA (`chunk_kda_prepare`, `context_parallel_kda`) and GDN (`chunk_gdn_prepare`,
`context_parallel_gdn`). The recipe is the same as for the fused backend: summarize every local
range as an affine map of its entry state, exchange and compose the maps, then run the local pass
from the composed state.

*Forward and backward.* `prepare` keeps WY factors on chip rather than materializing Triton
factors. `state_summaries` builds each subsequence's `[B; A]` map (`S_exit = S_entry @ A + B`)
on the device so calls remain CUDA Graph replayable, returning the identity for empty ranges.
Every nonempty range must be a whole local `cu_seqlens` subsequence (otherwise it is filled with
NaN). `state_grad_summaries` produces the reverse `[C; R]` map (`R = A^T`, and `C` is the
entry-state cotangent under a zero exit cotangent), and `run` executes warpdrive's stateful
forward or backward from the composed entry state or exit cotangent.

*Automatic piece splitting.* When a span has only a few long subsequences and would leave most SMs
idle, a device planner splits each subsequence into parallel pieces, summarizes every piece in
parallel, and composes them in piece order (in 3xTF32, or in FP32 when `fastmath=False`).
Backward uses the forward's piece plan so the reverse map is the exact adjoint of the composed
forward map, and `run` reuses those pieces rather than rescanning from scratch. Because piece
maps are built from the inputs at `prepare` and `prepare_backward`, do not mutate a split
handle's inputs before its last use, and capture `prepare`/`prepare_backward` inside any CUDA
Graph that replays new input values (as `context_parallel_kda` and `context_parallel_gdn` do).

*Numerics and compilation.* KDA's warpdrive kernels chunk at 16 tokens and GDN's at 64 tokens.
Split summaries and staged passes over pieces differ at rounding level from an unsplit scan or an
unsharded call, while maintaining the same accuracy against FP32/FP64 references. A split
summary's bits depend on the span shape and SM count; pass
`kernel_options={"backend": "warpdrive", "batch_invariant": True}` to scan every subsequence
uncut ([Batch invariance](#batch-invariance)). The staged handles and this recipe are eager-only;
`torch.compile` is not supported through them.

::: attn_gym.linear.context_parallel.context_parallel_chunk

::: attn_gym.linear.kda.context_parallel.context_parallel_kda

::: attn_gym.linear.gdn.context_parallel.context_parallel_gdn

::: attn_gym.linear.context_parallel.ContextParallelPlan

::: attn_gym.linear.context_parallel.Subsequence

::: attn_gym.linear.context_parallel.ContextParallelRouting

::: attn_gym.linear.kda.stages.chunk_kda_prepare

::: attn_gym.linear.kda.stages.chunk_kda_prepare_backward

::: attn_gym.linear.gdn.stages.chunk_gdn_prepare

::: attn_gym.linear.gdn.stages.chunk_gdn_prepare_backward
