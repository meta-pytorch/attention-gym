# Why the captured PTX does not get an unconditional certificate

The [register-slice theorem](Warpdrive/Admission.lean) reaches the first EMPTY wait on
any positive admitted iteration count with operand **1**, at shared base + 16. Both
stages' EMPTY objects were initialized at phase **0**. The hardware is not being
accused of a race: what is missing is a documented basis for accepting that operand.

- [PTX 9.4 initialization][init] starts phases at zero. [Phase numbering][phases] is
  0, 1, 2, … . The [wait instruction][wait] specifies the current incomplete phase
  and immediately preceding completed phase. Before the first use, there is **no**
  immediately preceding phase. [`firstEmptyUncovered`](Warpdrive/Bootstrap.lean)
  proves neither documented case names operand 1. It does not prove a hang, a specific
  return value or that hardware uses an uninitialized value. NVIDIA [CUTLASS][pipe]
  deliberately starts the producer with the opposite parity; that explains the convention,
  but reference use is not another ISA rule. [`reuseOperandValid` and `fullOperandValid`](Warpdrive/Bootstrap.lean)
  distinguish this first-use issue from later reusable slots and ordinary consumer waits.
- A [uniform branch][branch] requires equal guard values and target for the co-executing
  active lanes. `try_wait` is described for the executing thread and may resume after
  a timeout. Equal barrier addresses and parity operands do not prove equal guard values
  on *every retry*. `mixedSamples` exhibits a reached phase transition with differing
  possible observations on its two sides, **not** a hardware execution in which the lanes
  actually branch differently. Neither the trace nor PTX 9.4 proved the required uniformity.
  The fixed target of `bra.uni DONE` is not the problem; its predicate is.

## A portable candidate

For the first visit to each physical slot, take the empty slot without issuing an EMPTY
wait. There is no prior reader to acquire from. For later visits keep the original wait
and acknowledgement. Use an ordinary predicated branch on each lane's wait result. Do
not elect one waiting lane and silently give all the others its acquire semantics.
[`ProducerPoll.Run.projected`](Warpdrive/ProducerPoll.lean) proves that after all 32 lanes'
individual successful polls, the modeled producer may join and elect its issuer. An
arriving ticket or asynchronous completion cannot steal that credit in between. This
also holds with software first-use credits. The combined bit-level and instruction
ordering assumptions in [OrderAudit.md](OrderAudit.md) are separate. The original exact
recognizer deliberately does not accept a changed binary. The [reuse experiment](Reuse.md)
now implements this option and checks the emitted effects of two new captures using
a separate bounded translation validator.

[init]: https://docs.nvidia.com/cuda/archive/13.4.1/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-mbarrier-init
[phases]: https://docs.nvidia.com/cuda/archive/13.4.1/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-mbarrier-primary-phase
[wait]: https://docs.nvidia.com/cuda/archive/13.4.1/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-mbarrier-test-wait-try-wait
[branch]: https://docs.nvidia.com/cuda/archive/13.4.1/parallel-thread-execution/index.html#control-flow-instructions-bra
[pipe]: https://github.com/NVIDIA/cutlass/blob/5c179ed/include/cutlass/pipeline/sm90_pipeline.hpp
