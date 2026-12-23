---
name: widening-triton-offsets
description: Keeps Triton kernel address arithmetic correct past 2**31 elements with one launch helper, typed strides, and an IR check that needs no large tensors. Use when writing or changing a Triton kernel, its launcher, or a tensor it addresses, including launcher-allocated workspaces.
---

# Widening Triton Offsets

A Triton kernel computes addresses as element offsets. In int32 they wrap once a tensor spans
more than `2**31` elements, and nothing reports it: the kernel reads or writes the wrong rows, or
faults. Two mistakes cause this, and each has passed review and tests:

- **A tensor left out of the width decision.** The GDN backward kept one `[H, K, V]` state per
  chunk in a workspace allocated by its launcher. The guard listed the operands by hand, the
  workspace was twice their size, and gradients were wrong past 262,144 tokens.
- **A product formed in int32 and widened afterwards.** `(chunk * stride).to(tl.int64)` wraps
  first. The dense launch of the same kernel family did this while its packed launch was right.

Executing an overflow requires a large allocation: the padded KDA regression in
`test/test_kda_int64_offsets.py` peaks near 5.5 GiB. The rules below choose the width from the
launch's actual tensors, or from one tested bound for an operation of many launches, and check
address products in the compiled IR on small inputs.

Use this skill for Triton kernels. CuTeDSL kernels follow `requires_int64_abi` in
`cutedsl-tunable-kernel-template`; a kernel that only loads through TMA descriptors has no
element offsets to widen.

## Rules

1. **Choose one of two forms for every kernel.**
   - *Switched*: the kernel takes `USE_INT64_OFFSETS: tl.constexpr` and is launched through
     `launch_addressed(kernel[grid], ...)` or `launch_addressed(tuner[grid], ..., autotune=...)`
     (`attn_gym/_backends/triton/utils.py`). The helper decides the width from every tensor
     argument of that launch, including tensors inside a tuple argument and the base of a
     `TensorDescriptor`. Use this for hot kernels: int32 stays the default path.
   - *Always wide*: no flag; every address index is int64 from the start. Use this for setup and
     utility kernels, or where a warm A/B shows no cost.
2. **Never pass `USE_INT64_OFFSETS` at a launch site, and never give `requires_int64_offsets` a
   hand-picked tensor list.** If the kernel forms an offset from counts that no tensor's extent
   shows (rows times slots, pairs times heads), pass that condition as
   `launch_addressed(..., int64_offsets=<condition>)`.
   An operation of many launches may settle the width once with `bounded_launches(elements,
   *operands)`. `elements` bounds every tensor its launches receive besides the operands, so
   size it from the largest workspace (`chunk_workspace_elements` for fused GDN and KDA), and
   update it when a launcher gains a larger one. The tests compare every launch with the bound
   on small inputs too, but see an omission only where the workspace exceeds the bound: test a
   shape where the new workspace is the largest one.
3. **Type the strides once, at the top of the kernel.**
   `strides = offset_strides((H * K * V, K * V), USE_INT64_OFFSETS)`, then
   `ptr_offset((chunk, head), strides)`. A product with a typed stride has the address width
   whatever the index's type, so compile-time strides need this as much as runtime ones.
   Group each strided operand's axes in one stride tuple. Prefer a tuple argument when its
   members can specialize. Triton 3.9 does not apply `do_not_specialize` to tuple members: when
   compile reuse needs a layout-dependent stride at runtime, pass it as a separate scalar at the
   launch boundary and group it inside the kernel
   ([kernel specialization](../../../docs/developers/kernel-specialization.md)). A TMA descriptor
   already carries its strides, and a contiguous workspace allocated by the launcher needs no
   caller-supplied strides.
4. **Widen an index before any other multiply.** Program ids, loop counters, and values loaded
   from routing tensors (`cu_seqlens`, chunk offsets, selections) are int32. In the int64
   specialization, convert them with `.to(tl.int64)` before they are multiplied by a block size,
   a stride, or another index. Converting the finished offset is too late. Two int32 indices
   need no widening because the check proves their range: `tl.program_id(1)` and `(2)`, which
   CUDA caps at 65,535, and the counter of a loop with constant bounds, each times a
   compile-time tile size.
5. **A wide base plus an int32 lane offset is fine**: `h + base + ptr_offset((key, value), (V, 1))`
   with an int64 `base` and tile-local `key`/`value`.
6. **Do not reject large layouts instead of addressing them.** Two limits are not addressing and
   stay: counts with an int32 ABI (tokens, sequences and documents in `cu_seqlens` and routing
   tensors, CUDA grid dimensions), and TMA descriptors (`can_use_tma`: each size below
   `2**31`). Where host code builds such a count from shapes, raise a `ValueError` from the shape
   metadata, as `dense_cu_seqlens` in `attn_gym/linear/_delta_rule/span.py` does.
7. **Host code sizes its index tensors from counts, not from operand shapes**: pick `int32` or
   `int64` for offset and map tensors by the largest value they hold. `torch.cumsum` and
   `torch.cumprod` over more than `2**30` CUDA elements read past their input
   (pytorch/pytorch#208126); scan in slices (`_flat_cumsum` in
   `attn_gym/sparse/gather_attn/impl/triton/key_major_backward.py`).

## Checks

All of these run on small inputs.

Every test session checks the IR of each `attn_gym` kernel it compiles, except the int32
specialization of a switched kernel (`_checked_triton_addresses` in `test/conftest.py`). So an
always-wide kernel, and a kernel that forgot its flag, fail in an ordinary run. The int64
specialization of a switched kernel only compiles when something selects it:

```bash
# Every launch selects its int64 specialization; the same check then covers it.
pytest -n 12 <tests that reach the kernel> --force-int64-offsets
# Report only kernels defined under a path, while other packages are still being fixed.
pytest -n 12 <tests> --force-int64-offsets=attn_gym/<package>
```

Run the forced mode after changing a kernel, a launcher, or a workspace. It turns every test
into a comparison of the int64 specialization against that test's own oracle.
`test/test_triton_address_width.py` also fails when a launch site passes `USE_INT64_OFFSETS`
itself.

A finding names the multiply and its source line:

```text
chunk_gdn_bwd_delta_h_kernel multiplies address indices in int32; widen an operand to tl.int64
before the multiply:
  %offset = arith.muli %local_chunk, %c524288_i32 : i32 at .../chunk_gdn_bwd_delta_h.py:188
```

Fix it at the operand: widen the index, or type the stride. Do not restructure the expression
until the check passes by accident. The check walks numeric address dependencies back from
`tt.addptr`, including region yields and loop-carried values in the printed TTIR. Predicates
and counts of bits or histogram entries start a new numeric value: their inputs (such as the
score keys compared to form a rank) are not address arithmetic. The check reports
`i32` multiplies and left shifts on those paths unless a signed range proof establishes that
the product fits in `[-2**31, 2**31 - 1]`. The proof uses constants, `tl.arange`, loop
bounds, and CUDA's grid limit of 65,535 blocks on Y and Z. It does not prove the entire
address fits.

**Keep the int32 path unchanged.** Widening must not alter the default specialization. Compare
its PTX before and after:

```bash
TRITON_CACHE_DIR=$PWD/agent_space/ptx/before pytest -n 12 <tests>   # on the base commit
TRITON_CACHE_DIR=$PWD/agent_space/ptx/after  pytest -n 12 <tests>   # with the change
python .agents/skills/widening-triton-offsets/scripts/ptx_digest.py \
    agent_space/ptx/before agent_space/ptx/after
```

The script lists kernels whose earlier PTX no longer appears. An empty list means the int32
specializations are byte-identical apart from line tables. For a kernel it lists, run a warm
before/after timing (see `transformer-nuggets`) and keep the change only if it is within noise or
the kernel is not hot.

## What the check does not see

- A loop counter can wrap on its final increment: step over bounded block indices or use int64.
- Other int32 additions that overflow. Keep sums of two large quantities in int64. The width
  predicate already selects int64 from exactly `2**31` elements, where offsets still fit but a
  count or one-past-the-end index does not.
- Offsets formed on the host, and the dtype of host-built index tensors.
- Whether a count-derived condition was passed to `int64_offsets`.
- TMA descriptor loads, which have no element offset; each dimension must stay below `2**31`.

Do not add tests that allocate past `2**31` elements to cover these. When a change needs proof
at real size, run a one-off probe on a large-memory GPU and record the command and result in the
PR.
