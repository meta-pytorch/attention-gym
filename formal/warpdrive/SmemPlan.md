# Which SMEM bytes can two FA4 stages share?

**Different K/V stages share no modeled element byte. The same stage is deliberately
aliased; it needs a temporal handoff.** This is a spatial result for the default
single-CTA `FlashAttentionForward()`, not a proof about its instruction stream.
[`FA4.kv_different_stages`](Warpdrive/SmemPlan.lean) quantifies over all three slots,
every coordinate and byte of both BF16 layouts, and every 1024-byte-aligned K base.

## From declarations to bytes

[`storage.py`](../../attn_gym/warpdrive/storage.py) allocates an owned buffer or
recasts the **root allocation's** byte-zero pointer, adding only the view's own
composition offset. Size and declared
alignment are checked against the ultimate **root**, not the immediate parent. A
chain `A ← B ← C` may therefore have `B` smaller than `C`; `C` may use a different
dtype and a stricter alignment than `B` if it still fits and aligns at `A`.
`resolveOne_alias_root` proves preservation of that root on each accepted alias.

Lean's `resolve` takes declarations in order; owned buffers supply a base in a
common CTA byte-address space. It checks name freshness, earlier local parents,
power-of-two alignment, root fit, actual element alignment, and non-overlap of new
owned allocations. It does not predict placement by the allocator. The example
placement for the whole O/Q/K/V plan is **not** a measurement of offsets: other
allocations and padding precede these buffers. Two independently resolved plans
may reuse the same bases. A separation query compares intervals, never plan or
root names. Distinct CTAs, allocation lifetimes and aliasing an unrelated Python
object are outside this address model.

`View.touches` is defined independently of the checker: a bounded coordinate's
element offset is the sum of the per-leaf `index × stride` terms. Multiply by the
dtype width in bytes, add the root base, transform the pointer, then add a byte
lane within the element. The supported input is a zero-offset layout whose
nonnegative static shape/stride leaves are supplied in `cute.flatten` order,
grouped by top-level mode. A negative `stage_axis` is normalized before removing
unit stage leaves. `residual_width` proves the identity behind `stage_span` when
exactly one stage leaf survives:

```
stage stride (bytes) = stage leaf stride (elements) × element bytes
stage width (bytes)  = allocation bytes − (stages − 1) × stage stride
                     = (1 + max non-stage element offset) × element bytes
```

This is an enclosing interval and can contain holes. For CuTe's pointer swizzle
`S<3,4,3>`, `swizzleBytePtr(x) = x XOR ((x >> 3) AND 0x70)`: address bits 7–9
modify bits 4–6. This is a transform of the absolute **element pointer**, not a
transpose of the outer modes. `sw343_block` and `sw343_low` prove that the
128-byte block and low four bits stay fixed; `span_sound` uses both so the *last
byte of an element* stays inside the span too. The bit rule follows `Swizzle` in
CuTeDSL's `cutlass/cute/core.py` and CUTLASS `include/cute/{pointer_swizzle,swizzle}.hpp`.

| Interface | What a successful check proves |
| --- | --- |
| [`SmemStages.stageContract`](SmemStagesContract.md) | A whole family of aligned, in-bounds, ordered stage intervals exists under the static layout profile. |
| `View.span_sound` | Every declared element byte for the queried slot lies in the returned half-open interval and in the original root allocation. |
| `separate_sound` | A specified pair of stages cannot touch the same modeled byte, even for independently resolved views placed in the same address space. |
| `otherStagesSeparate_sound` | Across two multi-stage views of equal depth, *every* pair of distinct stages is byte-disjoint. The conclusion requires no caller-supplied bound on the stage numbers. |

No certificate (`none` or `false`) is not a hazard verdict. Missing/dynamic
metadata, unsupported swizzles, a non-outermost or ambiguous stage mode, an
out-of-range slot, and a swizzled interval cutting a 128-byte block all fail closed.
For example, even a static singleton stage represented only by unit leaves has
no `_stage_stride` in Python. Sub-byte/special packed dtypes, signed strides,
nonzero composition offsets, arbitrary registered views, vectorized instruction
widths and unannotated address arithmetic are **not** inferred from this input.

## Compare with the real resolver

Compile-only observation, checkout `18a33b9c`, CuTeDSL 4.8.1, `sm_100a`, default
`tile_n = head_dim = 128`. The observer called the unmodified `storage.allocate`;
all four returned layouts used `S<3,4,3> o 0`. Both K and V are bound to `kv`.

| Buffer | Root | Bytes | Stage spans relative to root |
| --- | --- | ---: | --- |
| O | O | 65,536 | [0, 32,768), [32,768, 65,536) |
| Q | Q | 65,536 | [0, 32,768), [32,768, 65,536) |
| K | K | 98,304 | [0, 32,768), [32,768, 65,536), [65,536, 98,304) |
| V | K | 98,304 | same intervals as K, **different** outer address map |

The production outer layouts (elements) were
`((128,16),1,(4,2),3):((64,1),0,(16,8192),16384)` for K and
`(((64,2),16),1,8,3):(((1,8192),64),0,1024,16384)` for V. Python's
[`_stage_alignment`](../../attn_gym/warpdrive/alias.py) returned `None` (no
stage-alignment finding). Lean agrees on the six distinct-stage pairs; unlike an
interval-only comparison it also proves coverage of the modeled coordinates.
The layout transcription and correspondence to actual emitted accesses are **not**
verified by Lean.

**Negative control.** Give a separate V view of K the plain outer layout
`(8192,3):(1,8192)` at the same BF16 dtype. It still fits the root and all stages
of V are disjoint *from one another*. The Python diagnostic reports
`potential hazard: channel kv: stage 1 of Vhalf overlaps stage 0 of K [stages]`.
Lean rejects the cross-stage certificate and `FA4.cross_stage_collision` exhibits
a common physical byte, 16,384 at K base zero. This shows spatial interference is
possible, **not** that unordered conflicting instructions executed. The hypothetical
view was never used by a launched kernel.

Run `lake build Warpdrive.SmemPlan` from this directory. To repeat the Python
comparison from the repo root, use the worktree `.venv` and the `PYTHONPATH`
setup for FA4 in [Integration.md](Integration.md#reproduce). This observer is
process-local; it doesn't edit the kernel or launch it.

```sh
CUTE_DSL_ARCH=sm_100a CUTE_DSL_NO_CACHE=1 .venv/bin/python - <<'PY'
from dataclasses import replace
from types import SimpleNamespace
from cutlass import cute
from attn_gym.warpdrive import alias, kernel
from attn_gym.warpdrive.examples.fa4_fwd import FlashAttentionForward, compile_fa4_fwd

allocate = kernel.allocate
def observe(smem, buf, layout, table):
    view = allocate(smem, buf, layout, table)
    print(buf.name, layout, buf.root.name, view.nbytes,
          [view.stage_span(i) for i in range(view.stages)])
    if buf.name == "V":
        half = allocate(smem, replace(buf, name="Vhalf"),
                        cute.make_layout((8192, 3), stride=(1, 8192)), table)
        probe = SimpleNamespace(_ws_chans=op._ws_chans, _ws_results=SimpleNamespace(smem={
            "Vhalf": replace(half, channels=["kv"]), "K": replace(table["K"], channels=["kv"]),
        }))
        print(alias._stage_alignment(probe, "Vhalf", "K").describe())
    return view

kernel.allocate = observe
op = FlashAttentionForward()
compile_fa4_fwd.__wrapped__(op)
print(alias._stage_alignment(op, "V", "K"))
PY
```
