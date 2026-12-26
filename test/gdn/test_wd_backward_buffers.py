"""The warpdrive GDN backward's launch buffers: every plan allocates what its kernels address, and the
driver rejects malformed caller tensors before it plans or allocates."""

from __future__ import annotations

import itertools
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("cutlass.cute", reason="the warpdrive backend requires CuTeDSL")

from wd_launch_checks import RUN, check_backward_launch, launch_arguments

from attn_gym.linear._delta_rule.warpdrive.bundles import gdn_chain_backward, gdn_warmup_backward
from attn_gym.linear._delta_rule.warpdrive.drivers import gdn
from attn_gym.linear._delta_rule.warpdrive.drivers import plan as plan_module
from attn_gym.testing import make_gdn_test_inputs
from attn_gym.testing.kda import cumulative_sequence_offsets

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA tensors")

# The launches each plan must reach over the grid.
EXPECTED_PATHS = {
    "natural": {"uncut", "chain", "chain_two_pieces"},
    "invariant": {"uncut"},
    "uncut": {"uncut"},
    "split": {"split"},
    "chain_saved": {"chain_saved", "chain_saved_length_aware"},
}
# Plans depend on the SM count: a small part, B200 and GB300, whichever GPU runs the test.
SM_COUNTS = (120, 148, 152)
PACKS = {
    "all_empty": [0, 0],
    "one_token": [1],
    "one_chunk": [64],
    "chunk_and_token": [65],
    "empty_middle": [63, 0, 65],
    "leading_empties": [0] * 40 + [5],
    "many_short": [1] * 200,
    "ragged": [17, 0, 300, 64, 1, 129],
    "long": [16384],
    "long_uneven": [20001, 3],
    "balanced": [2048] * 8,
    "two_pieces": [8192] * 4,
}


def tensor(*shape, dtype=torch.bfloat16):
    return torch.zeros(shape, dtype=dtype, device="cuda")


@pytest.fixture
def launches(monkeypatch):
    """Record each backward launch's arguments instead of compiling and running it."""
    recorded = []
    skip_compile = SimpleNamespace(by_args=lambda *args: None)
    monkeypatch.setattr(gdn_warmup_backward, "_compile_warmup_backward", skip_compile)
    monkeypatch.setattr(gdn_chain_backward, "_compile_chain_backward_head", skip_compile)
    monkeypatch.setattr(gdn_chain_backward, "_compile_chain_backward_tail", skip_compile)
    for kind in RUN:

        def record(*args, kind=kind, **kwargs):
            recorded.append((kind, launch_arguments(kind, *args, **kwargs)))

        monkeypatch.setattr(gdn, f"run_{kind}_backward", record)
    # Grouped heads would sum the gradients nothing wrote.
    monkeypatch.setattr(gdn, "group_sum", lambda x, groups, *, out_dtype: x)
    return recorded


def force_plan(monkeypatch, plan: str) -> None:
    """Make the shape rules pick ``plan``; "natural" and "invariant" keep the shipped rules,
    which chain every pack here that can chain."""
    if plan == "chain_saved":
        for costs, dim in itertools.product((gdn.CHAIN_COST_FWD, gdn.CHAIN_COST_BWD), (64, 128)):
            monkeypatch.setitem(costs, dim, costs[dim]._replace(overhead_tokens=0))
    elif plan == "uncut":
        build = gdn.BackwardPlan.build
        monkeypatch.setattr(gdn.BackwardPlan, "build", lambda *a, **kw: replace(build(*a, **kw), chain=None))


def launch_path(kind: str, arguments: dict) -> str:
    """Name a recorded launch as ``EXPECTED_PATHS`` does."""
    if kind == "warmup":
        return "uncut" if arguments["facts"] is None else "split"
    if arguments["state_h"] is None:  # X and M come from the forward, over either piece rule
        return "chain_saved_length_aware" if arguments["span_budget"] else "chain_saved"
    two_pieces = arguments["piece_slots"] == 2 * arguments["num_seqs"]
    return "chain_two_pieces" if two_pieces else "chain"


def backward(lengths, *, heads=(2, 2), dim=128, dtype=torch.bfloat16, states=(None, None), plan="natural"):
    """Run the driver on a pack; ``states`` are the spare rows of the initial state and exit
    cotangent (None: absent). Return whether the driver got the piece states of a paired forward."""
    tokens, sequences = sum(lengths), len(lengths)
    key_heads, value_heads = heads
    q, k, v, gate, beta, _, cu = make_gdn_test_inputs(
        lengths, key_heads=key_heads, value_heads=value_heads, key_dim=dim, dtype=dtype
    )
    do = torch.zeros_like(v)
    initial, final = (
        None if spare is None else tensor(sequences + spare, value_heads, dim, dim, dtype=torch.float32)
        for spare in states
    )
    saved, rows = None, 0
    if plan == "chain_saved":
        rows = gdn.saved_state_rows(tokens, sequences, value_heads, dim, q.device)
        saved = tensor(rows, value_heads, dim, dim, dtype=torch.float32)
    gdn.gdn_backward(
        q, k, v, gate, beta, do, cu, scale=1.0, initial_state=initial, d_final_state=final,
        split=plan == "split", batch_invariant=plan == "invariant", entry_states=saved,
    )  # fmt: skip
    return rows > 0


@pytest.mark.parametrize("dim", [64, 128])
@pytest.mark.parametrize("plan", EXPECTED_PATHS)
def test_every_plan_allocates_what_its_kernels_address(monkeypatch, launches, plan, dim) -> None:
    """Each launch passes ``check_backward_launch`` over packs, head layouts, dtypes and states."""
    force_plan(monkeypatch, plan)
    heads = ((1, 1), (2, 2), (2, 8), (16, 16))
    states = ((None, None),) if plan == "split" else ((None, None), (0, None), (None, 0), (0, 0), (3, 3))
    cases = [(pack, h, torch.bfloat16, s) for pack, h, s in itertools.product(PACKS, heads, states)]
    cases += [(pack, (2, 2), torch.float16, states[-1]) for pack in PACKS]
    reached = set()
    for num_sm, (pack, head_counts, dtype, spare_rows) in itertools.product(SM_COUNTS, cases):
        monkeypatch.setattr(plan_module, "_num_sm", lambda device, num_sm=num_sm: num_sm)
        launches.clear()
        saved = backward(PACKS[pack], heads=head_counts, dim=dim, dtype=dtype, states=spare_rows, plan=plan)
        ((kind, arguments),) = launches
        path = launch_path(kind, arguments)
        reached.add(path)
        entry, exit_cotangent = ("state_in", "dstate_in") if kind == "warmup" else ("seed", "dseed")
        # The forward's saved states already hold the seed.
        given = (spare_rows[0] is not None and not saved, spare_rows[1] is not None)
        try:
            check_backward_launch(kind, arguments)
            assert path.startswith("chain_saved") == saved
            assert (arguments[entry] is not None, arguments[exit_cotangent] is not None) == given
            assert (arguments["dstate0"] is not None) == (spare_rows[0] is not None)
        except Exception as error:
            case = f"{pack}, heads {head_counts}, {dtype}, states {spare_rows}, {num_sm} SMs"
            raise AssertionError(f"{path}: {case}") from error
    assert reached >= EXPECTED_PATHS[plan]
    if plan in ("invariant", "uncut", "split"):
        assert reached == EXPECTED_PATHS[plan]


def shrink(name, rows=1):
    return lambda a: a.update({name: a[name][:-rows]})


def misaligned_base(value):
    return tensor(value.numel() + 1, dtype=value.dtype)[1:].view_as(value)


def misaligned_rows(value):
    *outer, inner = value.shape
    return tensor(*outer, inner + 1, dtype=value.dtype)[..., :inner]


DEFECTS = {
    "warmup": {
        "checkpoints": shrink("checkpoints"),
        "tinv": shrink("tinv"),
        "tinv_rows": shrink("tinv_rows"),
        "tma_slots": shrink("tma_slots"),
        "work_items": shrink("work_items"),
        "dstate0": shrink("dstate0"),
        "work_fields": lambda a: a.update(work_items=a["work_items"][:, :8]),
        "slot_width": lambda a: a.update(tma_slots=a["tma_slots"].reshape(-1, a["tma_slots"].shape[1] // 2)),
        "gradient_shape": lambda a: a.update(dv=a["dv"][:, :-1]),
        "gradient_dtype": lambda a: a.update(dgate=a["dgate"].bfloat16()),
        "misaligned_gradient": lambda a: a.update(dq=misaligned_base(a["dq"])),
        "overlap": lambda a: a.update(tinv_row_count=a["work_items"][0, :1]),
        "counters": lambda a: a.update(scheduler_bwd=a["work_items"][0, :2]),
        "shifted_counters": lambda a: a.update(scheduler_bwd=a["scheduler_all"][1:3]),
        "shared_counters": lambda a: a.update(scheduler_bwd=a["scheduler_recompute"]),
        "expanded_gradient": lambda a: a.update(dq=a["dq"][:, :1].expand_as(a["dq"])),
        "device": lambda a: a.update(work_count=a["work_count"].cpu()),
    },
    "split": {
        **{name: shrink(name) for name in ("work_items", "item_scratch", "chunk_scratch", "checkpoints")},
        "tiles": lambda a: a.update(facts=a["facts"]._replace(n_tiles=a["facts"].n_tiles + 1)),
        "walk_ctas": lambda a: a.update(facts=a["facts"]._replace(n_walk_ctas=a["facts"].n_walk_ctas + 1)),
        "chunk": lambda a: a.update(facts=a["facts"]._replace(static=a["facts"].static._replace(b_t=16))),
    },
    "chain": {
        **{name: shrink(name) for name in ("checkpoints", "tinv", "tma_slots", "work_items", "work_items_summary")},
        **{name: shrink(name) for name in ("cu_pieces", "main_rows", "state_h", "state_m", "state_x", "state_g")},
        "state_dx_end": shrink("state_dx_end"),
        "overlap": lambda a: a.update(state_g=a["state_x"]),
        "state_strides": lambda a: a.update(state_m=misaligned_rows(a["state_m"])),
        "count_cell": lambda a: a.update(main_count=a["main_rows"][:1]),
    },
}


@pytest.mark.parametrize(
    "plan, defect", [(plan, defect) for plan, defects in DEFECTS.items() for defect in (None, *defects)]
)
def test_the_checks_catch_a_wrong_buffer(monkeypatch, launches, plan, defect) -> None:
    """A real launch passes; the same launch with one wrong buffer does not."""
    force_plan(monkeypatch, "uncut" if plan == "warmup" else plan)
    backward([16384], plan=plan, states=(None, None) if plan == "split" else (0, None))
    ((kind, arguments),) = launches
    if defect is None:
        check_backward_launch(kind, arguments)
        return
    DEFECTS[plan][defect](arguments)
    with pytest.raises((ValueError, AssertionError)):
        check_backward_launch(kind, arguments)


@pytest.mark.parametrize("dim", [64, 128])
@pytest.mark.parametrize("plan", ["uncut", "split", "natural", "chain_saved"])
def test_int64_decision_covers_every_buffer(monkeypatch, launches, plan, dim) -> None:
    """The decision reads each floating-point tensor of the launch, or one that is compact and no
    larger than the checkpoints it does read."""
    read = []

    def record_read(*tensors):
        read.extend(tensors)
        return False

    for bundle in (gdn_warmup_backward, gdn_chain_backward):
        monkeypatch.setattr(bundle, "requires_int64_abi", record_read)
    force_plan(monkeypatch, plan)
    for lengths in ([1], [1] * 200, [63, 0, 65], [16384], [8192] * 2):
        launches.clear()
        read.clear()
        # Spare state rows let the state gradient outsize the checkpoints.
        backward(lengths, dim=dim, plan=plan, states=(None, None) if plan == "split" else (1000, None))
        ((_, arguments),) = launches
        seen = {id(tensor) for tensor in read}
        assert id(arguments["checkpoints"]) in seen
        # Int32 tables and descriptor slots index in int64 or are bounded by construction.
        skipped = {
            name: value
            for name, value in arguments.items()
            if isinstance(value, torch.Tensor) and value.is_floating_point() and id(value) not in seen
        }
        assert {"dq", "dk", "dv", "dgate", "dbeta", "tinv"} <= skipped.keys()
        for name, value in skipped.items():
            assert value.is_contiguous() and value.numel() <= arguments["checkpoints"].numel(), name


MALFORMED = {
    "q_rank": ("q", lambda t: t[0], ValueError),
    "q_dtype": ("q", torch.Tensor.float, ValueError),
    "q_heads": ("q", lambda t: tensor(1, t.shape[1], 3, 128), ValueError),
    "k_tokens": ("k", lambda t: t[:, :-1], ValueError),
    "k_dtype": ("k", torch.Tensor.half, ValueError),
    "k_device": ("k", torch.Tensor.cpu, ValueError),
    "v_tokens": ("v", lambda t: t[:, :-1], ValueError),
    "v_heads": ("v", lambda t: t[:, :, :1], ValueError),
    "do_heads": ("do", lambda t: t[:, :, :1], ValueError),
    "do_tokens": ("do", lambda t: t[:, :-1], ValueError),
    "do_dim": ("do", lambda t: t[..., :64], ValueError),
    "gate_rank": ("gate", lambda t: t[0], ValueError),
    "gate_tokens": ("gate", lambda t: t[:, :-1], ValueError),
    "gate_dtype": ("gate", torch.Tensor.double, ValueError),
    "beta_tokens": ("beta", lambda t: t[:, :-1], ValueError),
    "beta_dtype": ("beta", torch.Tensor.bfloat16, TypeError),
    **{
        f"{state}_{name}": (state, change, ValueError)
        for state in ("initial_state", "d_final_state")
        for name, change in {
            "rows": lambda t: t[:-1],
            "heads": lambda t: t[:, :1],
            "dim": lambda t: t[..., :64],
            "rank": lambda t: t[0],
            "dtype": torch.Tensor.half,
            "device": torch.Tensor.cpu,
            "base": misaligned_base,
            "rows_alignment": misaligned_rows,
        }.items()
    },
}


@pytest.mark.parametrize("tokens", [128, 16384], ids=["uncut", "chain"])
@pytest.mark.parametrize("name", MALFORMED)
def test_malformed_caller_tensors_are_rejected_before_planning(monkeypatch, launches, name, tokens) -> None:
    """The error names the caller's argument, and nothing is planned, allocated or launched."""
    operand, change, error = MALFORMED[name]
    *tensors, state, cu = make_gdn_test_inputs([tokens // 2] * 2, key_heads=2)
    operands = dict(zip(("q", "k", "v", "gate", "beta"), tensors, strict=True))
    operands["do"] = torch.zeros_like(operands["v"])
    states = {"initial_state": state, "d_final_state": state.clone()}

    def run():
        gdn.gdn_backward(*operands.values(), cu, scale=1.0, **states)

    run()
    assert [kind for kind, _ in launches] == ["warmup" if tokens == 128 else "chain"]
    launches.clear()
    target = states if operand in states else operands
    target[operand] = change(target[operand])
    monkeypatch.setattr(gdn.BackwardPlan, "build", lambda *args, **kwargs: pytest.fail("planned a malformed call"))
    with pytest.raises(error, match=rf"\b{operand}\b"):
        run()
    assert not launches


@pytest.mark.parametrize("tokens", [128, 16384])
def test_zero_output_heads_are_rejected(launches, tokens) -> None:
    """Zero heads divide by any q/k head count, but the work tables divide by them."""
    from attn_gym.linear.gdn.impl.warpdrive_ops import chunk_gdn_warpdrive_packed_bwd_op

    q, v = tensor(1, tokens, 1, 128), tensor(1, tokens, 0, 128)
    gate = tensor(1, tokens, 0, dtype=torch.float32)
    cu = cumulative_sequence_offsets([tokens])
    with pytest.raises(ValueError, match="v heads"):
        gdn.gdn_backward(q, q, v, gate, gate, v, cu, scale=1.0)
    for split in (False, True):
        with pytest.raises(ValueError, match="v heads"):
            chunk_gdn_warpdrive_packed_bwd_op(q, q, v, gate, gate, v, cu, split, 1.0)
    assert not launches
