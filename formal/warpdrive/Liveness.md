# Straight-line managed protocol liveness

[`Warpdrive/Liveness.lean`](Warpdrive/Liveness.lean) models the finite graph behind
[`liveness.py`](../../attn_gym/warpdrive/liveness.py) for normalized ordinary
channel operations. Nodes are acquire, commit, wait, and release operations in
trace order. An edge connects adjacent operations of the same role, a commit
and wait of the same channel/slot/epoch, or a release and the next acquire of
that stage. The last edge advances by the ring depth (one epoch on a fixed
slot). Python uses hubs for all-participant joins; Lean uses direct edges from
every contributing operation to every dependent operation.

A step completes any pending node whose predecessors have all completed. A
topological certificate assigns a natural-number rank that increases on every
edge. A least-rank pending node has no pending predecessor, regardless of
which enabled nodes ran earlier. Every step removes
one node. For an `n`-node graph, a run can take at most `n` steps, and every
maximal run under a certificate completes in exactly `n`. A completed run
supplies a rank in return. `acyclic_iff`, `complete_iff`, and `deadlockFree_iff`
make absence of cycles, existence of a complete run, and absence of stuck
nonterminal prefixes equivalent to existence of a certificate in this model.

The Lean controls reproduce three
[Python graph tests](../../test/warpdrive/test_warpdrive_liveness.py):

- A balanced publication/consumption pair completes.
- Two roles each consume from the other before publishing. Both channels have
  their required participants, yet the initial state is stuck.
- A release delayed until after a second channel's handoff blocks a one-stage
  ring after a legal three-operation prefix. With two stages the same operations
  complete; the consumer can run before the next acquire even when its rank is
  higher.

The result assumes correctly normalized operations and complete dependencies.
For example, an otherwise balanced handoff labeled only epoch 1 has a topological
certificate, but `Managed.contiguous` rejects the missing epoch 0. Graph order alone
is not admission of the channel protocol.
It does not verify Python's extraction, validation, graph construction, or DFS
implementation. It does not cover runtime branches/loops, named rendezvous,
TMA, other operation kinds, raw synchronization, or cross-CTA ordering. An
enabled node need not finish in a real kernel: the model does not prove
user-code or hardware progress, scheduler fairness, or timing. Dependency
paths are not a proof of memory protection.

```sh
cd formal/warpdrive
lake build +Warpdrive.Liveness
```
