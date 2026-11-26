# JointGemm: binding a joined return to one compiled artifact

The default `JointGemm` in `test/warpdrive/test_warpdrive_per_role.py` puts a TMA producer, an MMA warp and four CUDA reader warps on a three-stage A/B ring. The [evidence check](experiments/joined_evidence.py) binds the AB-ring sites, **not** the neighboring single-stage accumulator ring (which has a legitimate EMPTY count of 128). It is a pinned, static operand slice and role-dispatch check, not an instruction-level validation of the whole kernel.

## Reproduce

From the repository root, use the checkout's editable `.venv` and an empty dump directory:

```sh
mkdir -p agent_space/portfolio
out=$(mktemp -d "$PWD/agent_space/portfolio/joint-evidence.XXXXXX")
CUTE_DSL_ARCH=sm_100a CUTE_DSL_NO_CACHE=1 .venv/bin/python - "$out" <<'PY'
import sys
from attn_gym.warpdrive.ptx_check import capture_ptx
from test.warpdrive.test_warpdrive_per_role import JointGemm, compile_joint_gemm

op = JointGemm()
with capture_ptx(sys.argv[1]):
    compile_joint_gemm.__wrapped__(op)  # fake-tensor compile; never call the kernel
print(op.describe())
PY
.venv/bin/python -m formal.warpdrive.experiments.joined_evidence "$out/0.sm_100a.ptx" --negative-controls
```

At `18a33b9c`, this reproduced the existing capture byte-for-byte (50,696 bytes, SHA-256 `826ca984347ecdc2ba06b8bd15fa77be564de96568839cb374657c4112f41734`; CUDA 13.4.59, NVVM 23.0.0, PTX 9.4). A new toolchain's output requires a fresh audit, not just updating the hash. Missing sites, unknown address definitions, mismatched counts and different digests are not evidence.

## What is bound

The checker follows register definitions to `__dynamic_shmem__0` or a kernel parameter. For each site, only that role's annotated stage register (or init lane) is assigned 0, 1 and 2. `ptx_check`'s branch analysis follows both paths when a branch is not fixed by thread ID; it finds the *possible* participating threads. Waits must have retry edges. For an elected effect, the branch on the negated election result must skip the effect and rejoin immediately after it. PTX line numbers are for the raw capture.

| Role | Checked observation |
| --- | --- |
| Init, threads 0–2 | FULL offsets `0,8,16` initialized with 1 (L108); EMPTY `24,32,40` with **129** (L110). |
| Load, warp 4 | Retrying EMPTY wait L859. One elected `expect_tx` arms FULL for 24,576 B at L869. Separate elections issue A (L878, descriptor parameter 1, destination `1024 + 16384*s`) and B (L887, parameter 3, `50176 + 8192*s`). Both name the armed FULL for byte completion. |
| MMA, warp 5 | Retrying FULL wait L939. Elected `tcgen05.commit...arrive::one` targets EMPTY at L1010, distinct from the accumulator commit at L1024. |
| CUDA, warps 8–11 | Retrying FULL wait L1058. A single-entry straight-line sequence from the first of 64 `ld.shared.b16` instructions includes the last load, then the CTA async-proxy fence L1468, then the unit EMPTY arrival L1470. |

`129 = 4 × 32 + 1` is the **declared count and the intended contributors**, not a proof each contributor arrives exactly once in every epoch. PTX has issue sites, not completion timestamps. The component sizes (A: `128×64×2`, B: `64×64×2` bytes) come from the host's BF16 tiled tensor maps; PTX independently reveals their stage strides, descriptor identities, explicit total expected bytes and barrier operands, not the contents of a descriptor at runtime.

`--negative-controls` edits **only the in-memory PTX text**. It requires operand-level rejection, before the digest gate: changing the AB count to 128 fails at L110; pointing only B completion at EMPTY fails at L887; deleting the proxy fence fails at L1468. No control is assembled or launched.

The present capture is **not** an implementation of the model’s first-use bypass: L851–859
actually polls freshly initialized AB EMPTY with parity 1 and uses a timed predicated
`bra.uni`. Neither the initial credit nor the predicate uniformity is proved by this binding
check; see [the bootstrap audit](Bootstrap.md). This is a concrete strict-admission gap,
not a report of a GPU race.

This does **not** connect all dynamic iterations to a Lean trace, validate phase progression, descriptor fidelity, CUDA/MMA read footprints, PTX memory-model edges, async completion or progress. It does not admit arbitrary compilations or kernels.

## Independent safe runtime spot check

```sh
gpu-run --no-wait auto -- timeout --signal=TERM --kill-after=5s 60s .venv/bin/pytest -n 2 -q test/warpdrive/test_warpdrive_per_role.py::test_joint_gemm_mma_and_cuda_threads_read_every_stage
```

Both default cases passed on a reserved GB300 with a fresh warpdrive cache: `(m,n,k)=(128,64,64)` (one K tile) and `(300,136,776)` (13 K tiles, wraparound and ragged edges). The test compares the output to matmul and the 128 reader sums **aggregated per tile** to the padded A-tile sum; it does not check each lane's sum individually or enumerate schedules. These launches are separate from the compile-only capture (the runtime uses the device's compile target).
