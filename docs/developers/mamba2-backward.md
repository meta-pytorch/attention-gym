# The 128-token Mamba2 backward pipeline

The warpdrive training backward for `chunk_mamba2` with state width N=128 and value width
P=64 regenerates chunk-entry checkpoints, walks the chunks in reverse, then finalizes the
gate and grouped B/C gradients. When the forward applies bias, softplus or clamping, the
backward reads the saved FP32 step instead of repeating the transform. Otherwise it uses the
raw step in FP32 without a separate tape.

## The reverse scan

A persistent CTA takes a (sequence, head) work item and walks its 128-token chunks from last
to first. The four service warps issue MMAs, load the TMA operands, scan the gate and store
the output tiles. Three groups of four compute warps share the intermediates:

| Compute group | Work |
|:--|:--|
| CG0 | Weight the two score matrices, normalize their 16-bit MMA operands when needed, form the entry-state gate dot and drain dC. |
| CG1 | Stage weighted dO, weight the inter-chunk dB term, combine the two dX terms and compute the write derivative. |
| CG2 | Prepare the next state adjoint, compute its carry dot and drain dB. |

The nine MMA contractions are listed at the top of `mamba2_bprop128.py`. The two MMAs
consuming an incoming adjoint are skipped on the first unseeded iteration. The 512-column
TMEM allocation holds dS, dV, dK, dQ and the scores. Packed M overlays half of the score
tile; the row-dot kernel also overlays preweighted X with dQ. Raw and weighted dO use
opposite slots of a two-stage shared ring. Each role's `@role(..., regs=...)` declares its
register budget. See the `RoleConfig` overrides in `Mamba2Bprop128.__init__`: range-safe
direct needs registers in CG2 for the unscaled state, and in BF16 CG1 for the dX row that
stays live across the write-dot fallback.

## Gate tapes and precision

`Mamba2Bprop128` contracts the raw X/dO operands before weighting the FP32 accumulators.
It emits `dbeta` (the write derivative), `beta` (the step), the inclusive chunk-local log2
prefix, and three decay terms: `dg` from the output's dependence on the entry state, `w`
from the write's contribution to the exit state, and one `carry` per chunk. The crossing
kernel uses `beta` and the prefix to sum the strictly crossing intra-chunk pairs. At token
`i`, the natural-log transition gradient is:

```
crossing[i] + sum(dg[i:]) + carry + sum(w[:i])
```

The sums stop at the chunk boundaries. The exclusive `w` prefix means a write never
differentiates its own decay. The independent `dbeta` remains defined even for a zero step.
The finalizer combines these terms with the derivative of the step transform. The gate
epilogue uses the saved FP32 pre-gate residual for dz and the unrounded post-gate cotangent
for dD; only the scan and skip paths of dX use the narrowed cotangent.

The three `chunk_mamba2` [backward precision options](../linear.md#128-token-backward-precision)
are independent:

- `bwd_direct_gate_grad=False` selects `Mamba2RowDotBprop128`. MMA2/6 consume narrowed,
  preweighted operands; row dots of C and B with their gradients reconstruct the gate
  derivative. These can cancel, and the write derivative is not recoverable at zero step.
- `bwd_fp32_partials=True` retains per-head dB/dC in FP32 for a shared group. Unshared heads
  have nothing to reduce and store the final activation-dtype gradients directly. Disabling
  the option also narrows the partials before a shared-group reduction.
- `bwd_range_safe=True` splits dangerous exponential products and normalizes narrow MMA tiles.
  Disabling it assumes intermediates fit in the activation dtype, not just the final result.

## Why keep the range fallbacks?

- In `unbalanced-steep_score`, the unstepped weight is 2⁻¹⁵⁵, but MMA9 multiplies it by
  2¹²⁰. Even FP32 cannot hold that weight; disabling BF16 M normalization produces zero
  instead of 2⁻³⁵ in the direct step gradient.
- In `balanced-undecayed_write` and `unbalanced-undecayed_write`, 2⁸⁰ × 2⁸⁰ overflows before
  a later decay of 2⁻¹⁰⁰. Turning off BF16 state normalization produces an infinite dB or dX.
- The direct write derivative contracts the scaled vector with X before restoring its exponent
  when the unscaled vector would overflow or underflow. An overflowing BF16 MMA6 entry read
  is recovered from its original operands, not from an already infinite accumulator. The
  carry dot likewise uses the *unscaled* operands when decay would erase a contributing
  adjoint; a zero dot stays zero even when the growth factor alone would overflow FP64.
- A sufficient test for skipping BF16 M normalization is a nonincreasing prefix and a bounded
  raw score row with a non-tiny diagonal. Since E[j,j]=1 and 0≤E[i,j]≤1, the peak of |M|
  lies between |R[j,j]| and the raw row maximum. If any live row fails this test, retain the
  exponent-aware normalization; the state test is independent. The fallback does not require
  monotone gates.

## Validation

`test/linear/test_mamba2_wd_bprop128.py` checks the production kernels against FP64 oracles,
including zero, one and wrapping ragged trips, and checks compile reuse and fresh production
PTX. In row-dot mode, CG1 holds a fixed TMEM slot to write U′. The MMA warp reads U′ in MMA2
before overwriting those columns with dQ in MMA6; CG1 cannot reuse them until both MMA and CG0's
final dQ load have released the slot. Checked builds verify this overlap without a waiver.
Other handoffs remain raw: the issuer reads weighted O′ from the stage opposite the raw O tile,
and the store warp retains `dq_out` until CG2's FP16 scale read and CG1's M row-scale read have
retired. The managed-channel checker does not prove those raw epochs.
