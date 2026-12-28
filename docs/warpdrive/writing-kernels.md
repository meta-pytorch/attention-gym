# Write a warpdrive kernel

[Back to warpdrive](index.md) · [Safety contract](guarantees.md)

Start from a working kernel and adapt one piece at a time. You write the math, layouts and
data movement; warpdrive connects the roles and manages their declared handoffs.

The basic steps are: define the work one CTA owns, draw the handoffs, write the roles, then
check the launch and output. Keep the [safety contract](guarantees.md) nearby: successful
compilation does not prove correctness.

## Run a complete example

[gemm.py](https://github.com/meta-pytorch/attention-gym/blob/main/attn_gym/warpdrive/examples/gemm.py)
is the smallest complete example. It computes BF16 `D = A @ B.T` with FP32 accumulation on
an SM100-family GPU (SM100, SM103, SM107), including storage, launch, caching and a PyTorch
wrapper. Use CuTeDSL 4.6.2 or newer (4.8 on SM107) and the repository's
[environment setup](index.md#tests).

From the checkout root, in that environment:

```bash
python -m attn_gym.warpdrive.examples.gemm
pytest -n 6 -q test/warpdrive/test_warpdrive.py -k test_gemm
```

On a shared GPU host, run each command through its GPU reservation tool with a process
timeout. The module prints numerical errors; the tests assert correctness and wrapper
boundaries. Keep kernel definitions in a source file: the CuTeDSL compiler re-reads the
Python source, so a REPL or notebook cell is not enough.

Read the example in this order:

| Part | What to learn or adapt |
|---|---|
| `Gemm.__init__` | Channels, stages, storage and work assignment |
| `load / mma / epilogue` | The math and handoffs for one item |
| `Gemm.kernel` and `GemmParams` | Initialization, layouts and role-specific partitions |
| `Gemm.__call__` | Atoms, TMA descriptors, bound work and launch |
| `compile_gemm / check_gemm_args / gemm` | Static choices, runtime ABI and input checks |

If your operation does not use MMA, keep the role/channel structure but omit TMEM and
MMA-specific layouts. Choose register budgets for your own roles.

## Define one work item

In the default GEMM, item `(m_tile, n_tile, 0)` owns one 128 × 256 output tile. All three
roles visit that item. Load and MMA exchange `ceil(K / 64)` input tiles; epilogue stores one
result.

Before choosing a schedule, answer the same questions for your operation:

- Which output does one CTA or cluster own?
- Which inputs and reduction steps produce it?
- Do all roles agree on those steps?

[Count waves and compare ownership](playbook.md) before settling on a tile. Use
`OneShot()` as a baseline for independent tiles. The
[persistent GEMM](https://github.com/meta-pytorch/attention-gym/blob/main/attn_gym/warpdrive/examples/persistent_gemm.py) shows roles reused across items, CTA pairs
and alternate schedules, with an ABI that supports changing the schedule.

For split reductions, give each partial a distinct item such as `(tile, split)` and reduce
partials separately. Claiming the last item does **not** mean earlier items have finished.

## Draw the handoffs

The default GEMM uses two channels:

```text
warp 4: load A/B -- ab: 3 SMEM stages --> warp 5: MMA
                                               |
                                      acc: 1 TMEM stage
                                               |
                                               v
                                       warps 0–3: store D
```

| Channel | Producer → consumer | Epochs per item | Storage can be reused after… |
|---|---|---|---|
| `ab` | TMA load → MMA | `ceil(K / 64)` | MMA completion releases the input stage |
| `acc` | MMA → epilogue threads | 1 | Every epilogue thread releases the accumulator stage |

The [channel vocabulary](channels.md#stages-and-phases) separates epochs from reusable stages:

```text
epoch:  0  1  2  3  4  5 ...
stage:  0  1  2  0  1  2 ...    (three-stage ring)
```

More stages let the producer get further ahead; they do not change how many values each side
exchanges. Producer and consumer epoch counts must match. With joined consumers, all readers
must release before reuse. See [channels](channels.md) for other sharing policies.

Include feedback in the diagram. What value or free stage lets the first role proceed?
Balanced counts are not enough if every role starts by waiting for another.

## Declare storage and connect the roles

The GEMM constructor contains these declarations (an excerpt, not a standalone kernel):

```python
self.ab = Ring(ab_stages, Tma(stage_bytes), Umma, buffer={"A": a, "B": b})
self.acc = Ring(acc_stages, Umma, Threads, release_fence="tmem_load")
self.tmem_plan = TmemPlan().region("acc", tile_n, acc_stages)
self.work = WorkStream(schedule=OneShot())
```

- `a` and `b` are buffers declared in `SmemPlan`. They hold the A/B tiles; the channel
  separately owns barrier state that controls publication and reuse.
- `stage_bytes` counts TMA's A and B writes for **one stage**. At the default tile size it is
  `(128 + 256) * 64 * 2` bytes for BF16. Do not multiply by ring depth. It is the most a stage
  holds; [stages that load less](#load-less-than-a-full-stage) say so when they take the stage.
- `self.acc` controls the accumulator lifetime; `TmemPlan` allocates its TMEM columns.
- Parameter names connect roles: `ab: Producer` and `ab: Consumer` both bind to `self.ab`.

`@role(warps=4)` names warp **index 4**, not four warps. Use `warps=range(4)` for warps 0–3.
TMA and UMMA ends require a single-warp role; `Threads` counts every bound thread. See
[roles](roles.md) for bindings and register-budget rules.

Use separate buffers for data needed at the same time. Allocate with `SmemPlan`, build
TMA/MMA partitions with CuTe, then wrap them in `StageView`. `h.view(...)` selects the current
handle's stage; you must still make sure the layout and backing buffer are correct. Read
[storage](storage.md) before adding aliases or accessing buffers outside handles.

## Implement the lifecycle, then the math

The load role follows this structure:

```python
@role(warps=4, regs=48)
@cute.jit
def load(self, params: GemmParams, *, ab: Producer, work: WorkCursor):
    ab = ab.views(A=params.tAsA, B=params.tBsB)
    while work.valid:
        m, n, _ = work.item
        for k in cutlass.range(params.num_k_tiles, unroll=1):
            with ab.produce() as h:
                cute.copy(
                    params.tma_a, params.tAgA[None, m, k], h.view("A"), tma_bar_ptr=h.barrier
                )
                cute.copy(
                    params.tma_b, params.tBgB[None, n, k], h.view("B"), tma_bar_ptr=h.barrier
                )
        work.advance()
    return ab, work
```

Follow one input stage through the consumer:

1. `with ab.consume() as h:` waits for the TMA writes to complete.
2. MMA reads that stage through `h.view(...)`.
3. Exiting the handle requests its declared UMMA completion signal. Reuse waits for that
   completion, not merely for the Python body to finish issuing asynchronous MMA.

The MMA role holds `acc.produce()` around the **whole K reduction**, publishing once.
Epilogue holds `acc.consume()` until it has finished reading that accumulator stage.

Take `me: Local`: `me.tid` and `me.warp` are role-local indices; `me.tmem_row` selects
hardware-compatible TMEM rows. See [role-local indices](roles.md#index-the-role-not-the-hardware)
before changing role placement.

Predicate the data access, not the handoff. For a ragged output, every epilogue thread enters
and releases its handle; only in-bounds lanes store. Otherwise the barrier may wait forever
for the lanes you excluded.

To run code on one warp, prefer `if me.warp == 0:` to `if me.tid < 32:`: `me.warp` is warp-uniform by
construction. Where ptxas takes a TMA or MMA operand as lane-varying, it wraps the instruction in a
loop over lanes. In the kernel's SASS (`nvdisasm -c`), such a loop ends in `BRA.U.ANY`.

### Load less than a full stage

Pass `bytes=` when a stage's copies vary. An operand that stays in shared memory for the whole kernel can
travel with the first stages, so it needs no barrier of its own:

```python
for step in cutlass.range(steps, unroll=1):
    for k in cutlass.range(num_k_tiles, unroll=1):
        with ab.produce(bytes=cutlass.select_(step == 0, bytes_a + bytes_b, bytes_b)) as h:
            if step == 0:  # tAsA is a separate buffer with a place for every k, loaded once
                cute.copy(tma_a, tAgA[None, k], tAsA[None, k], tma_bar_ptr=h.barrier)
            cute.copy(tma_b, tBgB[None, step, k], h.view("B"), tma_bar_ptr=h.barrier)
```

The reader may use A's tile `k` once it has waited for the stage that step 0 produced for `k`. The ring
protects only its own stages: nothing may write A's buffer later. At the edge of a ragged input, skip the
boxes that hold no data instead. The check reports such runtime counts as `unverified`, so
[variable bytes](channels.md#variable-bytes) lists what to keep true yourself.

Assign a conditional expression to a variable first, or use `cutlass.select_`: CuTeDSL cannot
trace `with ab.produce(bytes=a if c else b)`.

Follow the [lifetime rule](guarantees.md#lifetimes). Use explicit
[`acquire/wait/commit/release`](channels.md#overlapping-handles) for non-nested lifetimes,
or a [span](channels.md#spans) across a counted loop.

## Wire the prologue, launch and cache

The complete example separates setup into four parts:

| Boundary | Your responsibilities |
|---|---|
| **Entry point** | Build atoms/descriptors and bind runtime work. Name the inner kernel with `set_name_prefix(...)`; launch with `self.launch_config(bound)`. Persistent schedules pass `launch_args()` through the entry point ([Bind and launch](scheduling.md#bind-and-launch)). |
| **Kernel prologue** | Call `begin_roles(work=bound, layouts=...)` in converged code. Get buffers, build partitions and frozen params, then call `run_roles(params)`. Annotate every TMEM-using role with `tmem: Tmem` for teardown. |
| **Compile helper** | Use a [`jit_cache`](cache.md) function and follow the [compile-key contract](roles.md#compile-keys). Use fake compact tensors for a compact ABI. Key every static code choice; runtime dimensions may stay dynamic within their constraints. On a hot launch path, follow the [fast warm launch checklist](cache.md#checklist-fast-warm-launches). |
| **Python wrapper** | Validate dtype, device, rank, related shapes, compactness, alignment and output overlap before relying on that ABI. Define empty-output and empty-reduction behavior. |

Handle zero K explicitly: it must not publish an uninitialized sum. The wrapper checks the
inputs; the role bodies must implement the promised behavior.

## Check the kernel before tuning

Compare nonuniform inputs against a reference with an explicit tolerance. GEMM's tests
compare FP32-reference error against the BF16 PyTorch baseline; another reduction or
approximation needs its own criterion.

Test the cases that can expose lifetime or state errors:

- One item, then enough epochs to wrap every ring's stages **and phases**.
- Ragged tails and supported empty work/reductions.
- Persistent multi-item units and uneven work between units.
- Repeated launches and changed runtime shapes through one compiled entry point.
- Every advertised cluster/schedule path; separate workspaces for concurrent launches.

Use `op.describe()` before and after compilation, and read each result against the
[safety contract](guarantees.md). Test unverified handoffs and overlapping storage independently,
including appropriate sanitizer checks. Investigate a timeout as a failure; do not extend
the run until it passes.

Run the [testing tiers](testing.md) before tuning stages, warps, registers, layouts or
schedules. Hold workload and numerical checks fixed across measurements. More stages or fewer instructions alone do not establish speed.

## Kernels without warp specialization

A kernel whose warps all run the same loop still uses warpdrive: declare one role over every
warp and no channels. The layer then supplies the constructor-keyed compile, `describe()`, the
work stream and SMEM declared in `smem_plan`; it adds no producer or consumer you don't need.
[`StateChain`](https://github.com/meta-pytorch/attention-gym/blob/main/attn_gym/linear/_delta_rule/warpdrive/piece_chain.py)
is one example: four (or eight) warps walk a recurrence with `cp.async` staging and
`mma.sync` math, all raw. The skeleton:

```python
class Walk(WarpSpecialized):
    def __init__(self, k: int, stages: int):
        self.k, self.stages = k, stages
        self.smem_plan = SmemPlan()
        self.smem_plan.buffer("M", Float32, align=128)
        self.work = WorkStream(schedule=OneShot(grid="3d"), ready=PdlWait())

    @role(warps=range(4), raw=True)
    @cute.jit
    def walk(self, params: WalkParams, me: Local):
        _, (seq, head, block) = self.work.single_item()  # one item per CTA
        ...  # raw cp.async into params.sM, cute.arch.barrier(), mma.sync; me.tid indexes

    @cute.kernel
    def kernel(self, ..., bound):
        self.begin_roles(work=bound, layouts={"M": cute.make_layout((self.k * self.k, self.stages))})
        self.run_roles(WalkParams(..., sM=self.buffer("M")), entry_sync=False)
```

- **One role, all warps.** `@role(warps=range(n))`, or set `self.roles` in the constructor when
  the warp count depends on a constructor argument. Index threads with `me.tid`.
- **The work item.** A raw role reads its single item with `self.work.single_item()`; a managed
  role loops `while work.valid:` over a `WorkCursor`. `PdlWait()` readiness places the
  `griddepcontrol.wait` of a programmatic dependent launch before the first decode.
- **Declared SMEM.** Declare buffers in `smem_plan`, give their layouts (stage mode outermost) to
  `begin_roles`, and pass `self.buffer(name)` to the role. These buffers belong to no channel:
  `describe()` lists them, but no warpdrive check covers raw accesses to them. State the
  ordering that protects each one (which `cp.async` group, which barrier) in the kernel's
  docstring.
- **Raw operations stay raw.** Unsupported copies, math and synchronization run unchanged inside
  the role; wrapping them proves nothing about their lifetimes.
- **Launch.** `self.launch_config(bound)` gives grid and block; pass `use_pdl=True` to `.launch(...)`
  when the kernel is a dependent launch.
- **Opt out of the entry sync.** `run_roles` fences barrier initialization and syncs the CTA
  before dispatch. Pass `entry_sync=False` when the kernel body, before or after
  `begin_roles`, accesses no memory that another thread's role accesses with a conflicting
  write (an SMEM or global initialization the role reads would); the layer still syncs when
  it initializes mbarriers (channels, turnstiles, `Barriers`), allocates TMEM or runs a
  cluster. One role over every warp also dispatches without a warp test, so a kernel like
  this one runs only its role's code.

Check the port as any other: bitwise against the raw kernel where the math is unchanged, and
matched before/after timing.

## Where to go next

- [Persistent GEMM](https://github.com/meta-pytorch/attention-gym/blob/main/attn_gym/warpdrive/examples/persistent_gemm.py): multiple items, pairs and multicast.
- [FA4 forward](https://github.com/meta-pytorch/attention-gym/blob/main/attn_gym/warpdrive/examples/fa4_fwd.py): multiple consumers, slots and overlapping storage.
- [Swap-AB decode](https://github.com/meta-pytorch/attention-gym/blob/main/attn_gym/warpdrive/examples/fa4_decode_swapab.py): round-robin instances and named channels.
  `SharedKVDecode` (`shared_kv=True` in wrappers) adds exclusive consumers and FA4's
  rendezvous. It is currently OneShot-only, not a persistent template.
- [Packed work](https://github.com/meta-pytorch/attention-gym/blob/main/attn_gym/warpdrive/examples/packed_work.py): device-built lists and readiness before decoding.
- [Dropping down](dropping-down.md): raw barriers and targeted opt-outs. Explain the
  replacement ordering; do not suppress a check simply to make compilation pass.

When working with an agent, ask it to define the work item, draw the handoffs and count epochs
before writing the kernel. The [authoring skill](https://github.com/meta-pytorch/attention-gym/blob/main/.agents/skills/authoring-warpdrive/SKILL.md)
follows this guide. The result should include a runnable kernel, tests and a list of any
raw or unverified sites.
