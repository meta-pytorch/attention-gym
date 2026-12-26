# Design and optimize a kernel

[Write a kernel](writing-kernels.md) · [Scheduling](scheduling.md) · [Testing](testing.md)

Borrow an example's handoffs. Before borrowing its tile or schedule, sketch two ways to divide
up your output. For each, what does one CTA or cluster finish, what can it reuse, and what
must another unit reduce?

## Count waves before choosing a schedule

For equal-cost tiles, estimate the number of waves as `ceil(tiles / resident units)`. Count a
CTA pair as **one** unit. Recheck residency when the tile changes registers, SMEM or TMEM.
In [persistent GEMM](examples.md#choose-the-tile-width), 160 tiles on 76 pairs leave just
8 pairs busy in wave three. Narrowing the tile gives 224 tiles: still three waves, but the
busiest pair computes 480 columns instead of 672.

Try a few widths on both sides of a wave boundary. A short last wave costs time even with
persistence. For unequal tiles, compare the **sum of work per unit** instead: a few long
K reductions can dominate. For grouped GEMM, try issuing expensive groups first and include
any sorting cost in the timing.

- **Independent tiles, little to carry:** `OneShot()` lets hardware place each tile as a unit
  frees up. With less than a wave, look for more independent work before adding a scheduler.
- **Several waves, repeated setup or reusable data:** compare `StaticPersistent()`. Check that
  successive items actually share the operand you plan to keep. If the static stride piles
  expensive items onto one unit, compare a different order or [dynamic claims](scheduling.md#choose-a-schedule).

## Change what a unit owns

Before sweeping stage counts, try changing which work disappears:

- **Two outputs from one tile.** In bidirectional attention, a persistent pair can compute a
  weight tile once, accumulate its rows of `W @ V` and contribute to `W.T @ X`. Compare the
  workspace and reduction for the second output with computing the weights twice. Time the
  final reduction too.
- **A whole scan.** For a few rows of recurrent state `H`, try `A.T @ H.T` instead of `H @ A`.
  Now the feature dimension fills the MMA's M dimension and the short axis is N. Keep the
  rounded state local between steps. Check each step against the state actually returned;
  for training, check that backward starts from the forward's rounded states too.
- **A resident operand.** For a running sum down the rows of `A @ B.T`, own a stripe of columns
  and keep its B panel in SMEM across row tiles. Does it fit at the next K size? Count the
  stages lost to the panel and to output staging; compare direct stores.
- **Row statistics.** Feed a reduction warp from the epilogue instead of rereading the output.
  If several units own a row, account for merging partials. A slow atomic update only rules
  out that particular merge.

## Start with managed handoffs

Draw the [handoffs](writing-kernels.md#draw-the-handoffs), including the last read before
reuse. In
[`KdaPrep`](https://github.com/meta-pytorch/attention-gym/blob/main/attn_gym/linear/_delta_rule/warpdrive/kda_prep.py),
giving TMA its own warp lets a managed ring handle priming and refill. Keep unsupported
operations raw, but [drop down](dropping-down.md) for speed only after a profile points to
the handoff. Write down what completes it:

- [Sparse MLA](https://github.com/meta-pytorch/attention-gym/blob/main/attn_gym/sparse/gather_attn/impl/warpdrive_mla_fwd.py):
  `_publish` leaves one `cp.async` group in flight and signals the **previous** group after a proxy fence.
- [FA4 backward](https://github.com/meta-pytorch/attention-gym/blob/main/attn_gym/warpdrive/examples/fa4_bwd.py):
  `xchg` joins a peer copy and eight local arrivals before the relay signals the leader.

For a short clustered kernel, a GPU-wide memory barrier at exit can matter. If only the
channels access peer CTAs, check that every filled stage is released and nothing needs the
exit ordering. See [the three conditions for `exit_release = False`](clusters.md#relax-the-exit-barrier),
especially if you also have raw remote accesses.

## Check the design against the kernel

1. **Inspect the protocol.** [Print `op.describe()`](tracing.md#inspect-the-kernel) before
   compiling and again afterwards. Compare participants, bytes, tails and unverified sites
   with your sketch. If CuTeDSL segfaults compiling a TMEM load, check the register fragment:
   in `Gemm.epilogue`, `partition_S` describes the TMEM source. Size the registers from the
   **destination** subtile (`partition_D`). For a store the registers are the source.
2. **Check what ran.** Follow the [testing tiers](testing.md#every-new-or-ported-kernel):
   separate checked builds from fresh production PTX (see `test/warpdrive/kernel_ptx.py`).
   Run `cutracer lint` and the applicable `ptx_check` functions: `check_tcgen05_sync` and
   `check_tmem_handoffs` for TMEM, `check_bulk_copies` for bulk stores, `check_cluster_arrivals`
   for relaxed cluster arrivals. For changed async handoffs, inspect `cutracer races-coverage`
   after `cutracer races-run`:
   did the boundary case dispatch the variant you timed?
3. **Change inputs between back-to-back launches.** In an experimental two-kernel
   grouped GEMM with programmatic dependent launch (not the example in this repository),
   identical inputs hid wrong results. In the setup kernel, calling
   `cute.arch.griddepcontrol_wait()` before `cute.arch.griddepcontrol_launch_dependents()`
   fixed it. Test the whole chain without a host sync between calls.
4. **Explain a timing gap.** Inspect `nvdisasm -c kernel.cubin` for `BRA.U.ANY` back edges
   around TMA or MMA. These can be per-lane loops. Check [warp-uniform predicates](writing-kernels.md#implement-the-lifecycle-then-the-math)
   even in other roles: a [producer tail](https://github.com/meta-pytorch/attention-gym/pull/1361)
   once changed code generation in the MMA role.
5. **Locate the wait.** Capture [IKET](profiler.md#quick-start) with `trace_waits=True`. If the
   producer waits for an empty stage, follow the consumer to its release. If the consumer
   waits for data, check whether the next load could start sooner. Change one thing and
   retime **without** instrumentation. Interleave the alternatives on the same shapes and
   verify which one the wrapper selects.
