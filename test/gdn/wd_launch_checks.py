"""What the compiled warpdrive GDN backward assumes of the buffers its driver allocates.

``gdn_backward`` checks its caller's tensors and trusts its own buffers, so these checks run in tests:
over a grid of plans and shapes (``test_wd_backward_buffers.py``) and on every launch of this directory's
tests (``conftest.py``). They read tensor metadata only, never device contents."""

import inspect

import torch

from attn_gym.linear._delta_rule.paged_state import overlaps_any
from attn_gym.linear._delta_rule.warpdrive import work_tables
from attn_gym.linear._delta_rule.warpdrive.bundles import gdn_chain_backward, gdn_warmup_backward
from attn_gym.linear._delta_rule.warpdrive.common import WORK_ITEM_FIELDS
from attn_gym.linear._delta_rule.warpdrive.contract import dtype_name, validate_tensor
from attn_gym.warpdrive.primitives.ragged_tma import DESCRIPTOR_WORDS, tma_slot_rows

CHUNK = 64  # tokens per chunk of the scalar-gate kernels
RUN = {"warmup": gdn_warmup_backward.run_warmup_backward, "chain": gdn_chain_backward.run_chain_backward}
READ_ONLY = {"q", "k", "v", "do", "summary_q", "summary_do", "gate", "beta", "cu_seqlens"}
READ_ONLY |= {"state_in", "dstate_in", "seed", "dseed"}
# Cells and counter pairs that are views of another buffer by design.
VIEWS = {"main_count": "main_rows", "summary_count": "summary_rows"}
VIEWS |= dict.fromkeys(("scheduler_recompute", "scheduler_series", "scheduler_bwd"), "scheduler_all")


def launch_arguments(kind: str, *args, **kwargs) -> dict:
    """The arguments of a ``run_{kind}_backward`` call by name, with the chain's buffers inlined."""
    arguments = dict(inspect.signature(RUN[kind]).bind(*args, **kwargs).arguments)
    chain = arguments.pop("chain", {})
    return {**arguments, **chain}


def check_backward_launch(kind: str, arguments: dict) -> None:
    """Raise unless every buffer has the shape, dtype, alignment and rows its kernels address."""
    a = arguments
    _, tokens, _, dim_k = a["q"].shape
    _, _, heads, dim_v = a["v"].shape
    sequences = a["cu_seqlens"].numel() - 1
    io, fp32, int32 = (dtype_name(a["q"].dtype),), ("float32",), ("int32",)
    if kind == "chain":
        assert (a["heads_out"], a["num_seqs"]) == (heads, sequences)
        assert a["summary_q"] is a["q"] and a["summary_do"] is a["do"]
        series = a["piece_slots"]
        assert series >= max(sequences, 1) + a["span_budget"]
    else:
        series = sequences

    for name, value in a.items():
        if isinstance(value, torch.Tensor):
            assert value.device == a["q"].device, f"{name} is on {value.device}"
            # Compile signatures also promise the driver's own strides, not only aligned rows.
            assert name in READ_ONLY or value.is_contiguous(), f"{name} is not compact"

    def check(name, shape, dtypes, **kwargs):
        validate_tensor(name, a[name], shape, dtypes, **kwargs)

    # Chunk c of sequence (or piece) b, which starts at token s, uses row s // CHUNK + b + c.
    chunk_rows = max(tokens // CHUNK + series, 1)
    check("checkpoints", (None, heads, dim_v, dim_k), io, tma=True, min_rows=chunk_rows)
    check("tinv", (None, heads, CHUNK, CHUNK), io, align=128, tma=True, min_rows=chunk_rows)
    check("tinv_rows", (None, 4), int32, compact=True, min_rows=chunk_rows)
    check("tinv_row_count", (None,), int32, align=4, min_rows=1)
    slots = tma_slot_rows(7, CHUNK, heads)
    check("tma_slots", (None, DESCRIPTOR_WORDS), ("int64",), align=128, compact=True, min_rows=slots)

    for name, dim in (("dq", dim_k), ("dk", dim_k), ("dv", dim_v)):
        check(name, (1, tokens, heads, dim), io, tma=True)
    for name in ("dgate", "dbeta"):
        check(name, (1, tokens, heads), fp32)
    if a["dstate0"] is not None:
        check("dstate0", (None, heads, dim_v, dim_k), ("float32", "bfloat16"), tma=True, min_rows=sequences)

    item_rows = series * heads
    if kind == "chain":
        check("cu_pieces", (series + 1,), int32, align=4)
        for name in ("main_rows", "summary_rows"):
            check(name, (sequences + 1,), int32)
        for name in ("main_count", "summary_count"):
            check(name, (1,), int32, align=4)
            assert a[name].data_ptr() == a[VIEWS[name]][-1:].data_ptr(), "the prologue counts into the last row cell"
        check("work_items_summary", (None, WORK_ITEM_FIELDS), int32, compact=True, min_rows=item_rows)
        for name, dim in (("state_h", dim_v), ("state_m", dim_k), ("state_x", dim_v), ("state_g", dim_v)):
            if name != "state_h" or a[name] is not None:
                check(name, (None, heads, dim, dim_k), fp32, min_rows=series)
        check("state_dx_end", (None, heads, dim_v, dim_k), fp32, min_rows=series)
        assert a["state_h"] is not None or a["seed"] is None, "the forward's states already hold the seed"
        counters = ("scheduler_series", "scheduler_bwd")
    else:
        facts = a["facts"]
        assert (a["item_scratch"] is None) == (a["chunk_scratch"] is None) == (facts is None)
        if facts is not None:
            tiles = sequences * heads
            geometry = (facts.n_heads_out, facts.batch_size, facts.n_tiles, facts.n_walk_ctas, facts.static.b_t)
            assert geometry == (heads, sequences, tiles, tiles, CHUNK)
            sms = facts.static.num_sms
            ideal = facts.ideal_chunks
            item_rows = max(item_rows, work_tables.max_work_items(tokens, sequences, heads, ideal, CHUNK, sms))
            check("item_scratch", (None, WORK_ITEM_FIELDS), int32, compact=True, min_rows=item_rows)
            # The last row carries the plan.
            check("chunk_scratch", (None, heads), fp32, align=4, min_rows=chunk_rows + 1)
        check("work_count", (None,), int32, align=4, min_rows=1)
        counters = ("scheduler_recompute", "scheduler_bwd")
    check("work_items", (None, WORK_ITEM_FIELDS), int32, compact=True, min_rows=item_rows)
    # Each kernel claims work from the first word of its own pair; the prologue zeroes them all at once.
    check("scheduler_all", (4,), int32, compact=True)
    for name in counters:
        check(name, (2,), int32, align=4)
    pairs = {a["scheduler_all"][word:].data_ptr() for word in (0, 2)}
    assert {a[name].data_ptr() for name in counters} == pairs, "the counters are not the two halves of scheduler_all"
    assert_disjoint(a)


def assert_disjoint(arguments: dict) -> None:
    """A buffer the launch writes shares no byte with another operand, apart from its declared views."""
    tensors = {name: value for name, value in arguments.items() if isinstance(value, torch.Tensor)}
    for name in tensors.keys() - READ_ONLY:
        parent = VIEWS.get(name)
        others = {n: t for n, t in tensors.items() if n not in (name, parent) and VIEWS.get(n) != name}
        assert not overlaps_any(tensors[name], others.values()), f"{name} overlaps one of {sorted(others)}"
