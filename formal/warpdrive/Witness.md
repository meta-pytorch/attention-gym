# Compiled witness: CTA-local TMA fill, read and refill

This is the **production PTX** from one compile of `_TmaToyAll`, the concrete
`_TmaToy` returned by `make_tma_toy(SingleCta())` in
[`test_warpdrive_hardening.py`](../../test/warpdrive/test_warpdrive_hardening.py).
The channel has two stages; warp 0 loads and warp 1 consumes. This is the plain
`CtaGroup.ONE` path, not the checked, token-probe, bulk-copy or paired-CTA variants.
No kernel was launched. Static instruction order and matching addresses are evidence
for selecting events in [the PTX analysis](PTX.md), not a proof of memory ordering.

## Reproduce

From the repository root at `0e9735e9935d503aaf9f5620a1abdb2bd9ec4bc8`, with
this worktree's editable `.venv` (verified from `/tmp`), run:

```sh
mkdir -p agent_space/witness
out=$(mktemp -d "$PWD/agent_space/witness/capture.XXXXXX")
CUTE_DSL_ARCH=sm_100a CUTE_DSL_NO_CACHE=1 CUTE_DSL_KEEP=ptx CUTE_DSL_DUMP_DIR="$out" \
  .venv/bin/python -c 'from test.warpdrive.test_warpdrive_hardening import SingleCta, make_tma_toy, compile_tma_toy; op = make_tma_toy(SingleCta()); compiled = compile_tma_toy.__wrapped__(op); print(op.describe())'
sha256sum "$out"/*.ptx
```

`__wrapped__` bypasses warpdrive's compile cache; the test compiler uses fake tensors
and the returned callable is not invoked. The artifact in `agent_space/witness/capture.VIxZ3l/`
is the raw `*.sm_100a.ptx`: **6678 bytes**, SHA-256
`dd284ff74f74a4ea516dd4ffa6ba37b7b39e93059e95188fadc3ef04cc05dc0d` (no normalization).

- aarch64; Python 3.13.13; torch `2.16.0.dev20261126+cu134`; `nvidia-cutlass-dsl`
  `4.8.1`; `apache-tvm-ffi` `0.1.16`; `cuda-bindings` `13.5.0`.
- `_cutlass_ir.cu13.cpython-313-aarch64-linux-gnu.so` SHA-256:
  `e28e1d19f971fcd17da31fb29b31abc0a0b649a80273b074aeb2125ec3034417`.
- PTX header: `.version 9.4`, `.target sm_100a`, `.address_size 64`, NVVM 23.0.0,
  build `CL-38657139`, CUDA compilation tools `13.4, V13.4.59`.

## What the entry actually does

Let `B` be `__dynamic_shmem__0` (aligned to 1024), and `j ∈ {0,1}` the stage index.
Each barrier object is 8 bytes. The table gives **byte offsets from `B`**; the last
column refers to lines in the raw PTX.

| Object | Stage 0 / stage 1 offsets | PTX witness |
|---|---|---|
| FULL | 0 / 8 | Init with count 1 (51); `arrive.expect_tx` and TMA use `[%r4]` (86, 98), consumer waits on `[%r6]` (133). Both pointers are `B+8*j`. |
| EMPTY | 16 / 24 | Init with count 32 (53); producer waits on `[%r17]` (76); consumer arrives on `[%r6+16]` (155). Both are `B+16+8*j`. |
| Payload | 128 / 8320 | TMA destination `[%r25+128]` (98) is `B+128+8192*j`. The two `ld.shared.b16` operands (142, 144) are that same address and that address +8190, i.e. the first and last two bytes of the 64×64 bf16 tile. |

1. **Initialization.** Warp 0 lanes 0 and 1 each initialize the FULL and EMPTY for
   one stage. The join emits `fence.mbarrier_init.release.cluster; bar.sync 0;`
   (55–56). This is an initialization fence, not a per-tile proxy fence.
2. **Producer.** Before every fill, warp 0 spins on
   `mbarrier.try_wait.parity.shared.b64` on EMPTY until true. Its parity operand
   starts at **1**; the first use is not preceded by a consumer release. One
   `elect.sync` guards `mbarrier.arrive.expect_tx.shared.b64` with operand 8192 on
   FULL. A *separate* election guards `cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint`
   on the same FULL (82–98). No identity of elected lanes is assumed. The PTX
   contains the issue instruction with a completion mechanism, not a separate
   instruction recording when the async tile writes or completes.
3. **Consumer.** Warp 1 spins on FULL with `mbarrier.try_wait.parity.shared.b64`,
   parity initially **0**. There is no explicit `fence.proxy.async` between that
   successful wait and the two generic shared loads. Only lane 0 reads the tile
   endpoints and writes the derived global result. All 32 lanes then reach
   `fence.proxy.async.shared::cta;` followed by `mbarrier.arrive.shared.b64` with
   count 1 on EMPTY (150–155). This is the only static proxy-fence site.
4. **Reuse.** Each warp advances its own stage and XORs its parity with 1 only on
   wrapping from stage 1 to 0 (100–108, 151–161). Thus the producer waits with
   parity 0 before the *second* fill of stage 0; its wait addresses the same EMPTY
   used by consumers of the first fill. This identifies the candidate handoff; it
   does not show a particular dynamic phase transition, successful wait, visibility
   of either load, or freedom from races on hardware.

## Remove only the consumer proxy fence

For a compile-only negative control, repeat the capture above in a fresh dump
directory, replacing the Python payload with:

```python
from functools import partial
from unittest.mock import patch
from test.warpdrive import test_warpdrive_hardening as toy

with patch.object(toy, 'Ring', partial(toy.Ring, release_fence=())):
    op = toy.make_tma_toy(toy.SingleCta())
toy.compile_tma_toy.__wrapped__(op)
print(op.describe())
```

The resulting PTX (SHA-256
`29601c71b3d7562e649006662b424a478c4a083c9f75c476e72d1d156687e802`) differed
by **exactly one deleted line**: `fence.proxy.async.shared::cta;`. All FULL/EMPTY
operations and the generic loads were identical. The existing warpdrive report
still verified the TMA byte count but reported the release fence **unverified**:
`no recorded access by use while holding ld`. The instruction really reads the
payload; the annotation stream does not say so. This is a concrete reason that
an unknown access cannot count as an empty effect set in a certificate. The
mutant was not launched; this is not an observed GPU race.
