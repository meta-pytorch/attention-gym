"""warpdrive ``kernel_options={"device_plan": True}`` (NOTE [Device plan forward] in
``drivers.forward``). ``check_flips`` is the contract: each replay of one graph has the bits of the
plan the rule picks for that replay's lengths, and not those of the other plan."""

from __future__ import annotations

import pytest
import torch

pytest.importorskip("cutlass.cute", reason="the warpdrive backend requires CuTeDSL")

from attn_gym._backends.arch import cuda_runs_sm100_kernels
from attn_gym.linear import StateCheckpoints, paged_chunk_gdn_plan, paged_chunk_kda_plan
from attn_gym.linear._delta_rule.warpdrive import work_tables
from attn_gym.linear._delta_rule.warpdrive.bundles import (
    gdn_chain_forward,
    gdn_warmup_forward,
    kda_chain_forward,
    kda_warmup_forward,
)
from attn_gym.linear._delta_rule.warpdrive.drivers import forward as forward_driver
from attn_gym.linear._delta_rule.warpdrive.drivers import gdn, kda
from attn_gym.linear._delta_rule.warpdrive.drivers.plan import PieceTable, PlanRule, dead_zone
from attn_gym.linear._delta_rule.warpdrive.piece_chain import min_piece_slots
from attn_gym.testing import (
    assert_bitwise,
    cumulative_sequence_offsets,
    make_gdn_test_inputs,
    paged_operations,
    zero_replay_state,
)
from attn_gym.testing.gdn import device_plan_picks_chain
from attn_gym.testing.kda import make_gaussian_kda_inputs

pytestmark = pytest.mark.skipif(not cuda_runs_sm100_kernels(), reason="warpdrive requires an SM100-family GPU")

WARPDRIVE = {"backend": "warpdrive"}
DEVICE_PLAN = {"backend": "warpdrive", "device_plan": True}
FAMILIES = {"gdn": gdn, "kda": kda}
PLANNERS = {"gdn": paged_chunk_gdn_plan, "kda": paged_chunk_kda_plan}
HEADS, TOKENS = 8, 12288
# Eight sequences of eight heads: two SMs per sequence and head on 148- and 152-SM GPUs. The rule
# chains the skewed pack (with an empty sequence) and leaves the balanced one uncut.
SKEWED = (TOKENS - 6 * 64, 0, 64, 64, 64, 64, 64, 64)
BALANCED = (TOKENS // 8,) * 8


def num_sm() -> int:
    return torch.cuda.get_device_properties("cuda").multi_processor_count


def picks_chain(family, lengths, dim=128, heads=HEADS) -> bool:
    driver = FAMILIES[family]
    return device_plan_picks_chain(PlanRule(driver.CHAIN_COST_FWD[dim], num_sm(), driver.B_T), lengths, heads)


def require_flip(family, chained=SKEWED, uncut=BALANCED, dim=128, heads=HEADS) -> None:
    if not (dead_zone(len(chained), heads, num_sm()) and picks_chain(family, chained, dim, heads)):
        pytest.skip("the skewed pack does not chain on this GPU")
    assert not picks_chain(family, uncut, dim, heads)


def make_inputs(family, dim=128, tokens=TOKENS, heads=HEADS, key_heads=None):
    """Slow gates keep every piece's entry state in its outputs, so the two plans round apart."""
    if family == "kda":
        return make_gaussian_kda_inputs(tokens, heads, gate_scale=0.01)
    return make_gdn_test_inputs(
        tokens, key_heads=key_heads or heads // 2, value_heads=heads, key_dim=dim, gate_pattern="near_zero",
        value_scale=1.0, sigmoid_beta=True,
    )[:5]  # fmt: skip


def run_plan(family, chain: bool, call, num_seqs: int, heads=HEADS):
    """``call`` in eager on the length-aware chain, or on the host's plan, which is uncut here."""
    with pytest.MonkeyPatch.context() as patch:
        if chain:
            plan, budget = FAMILIES[family].ForwardPlan, num_sm() // heads
            table = PieceTable(min_piece_slots(num_seqs, budget), budget)
            patch.setattr(plan, "build", lambda *_, **__: plan(table, 1, num_sm()))
        return call(WARPDRIVE)


def capture(call):
    """Warm ``call`` in eager on a side stream, then capture it; returns the graph and its outputs."""
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        call()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outputs = call()
    return graph, outputs


def check_flips(
    family, cu, call, replay=None, *, dim=128, heads=HEADS, packs=(SKEWED, BALANCED, SKEWED), stateful=True
) -> None:
    """``call(options)`` returns its output rows and every other tensor it writes, and starts from the
    same state each time. ``replay`` runs its recorded device plan (default: capture it here).
    Without an entry state (``stateful=False``) GDN's two plans agree on a balanced pack, so only the
    chained packs tell which plan ran."""
    require_flip(family, *packs[:2], dim, heads)
    if replay is None:
        graph, outputs = capture(lambda: call(DEVICE_PLAN))

        def replay():
            graph.replay()
            return outputs

    for lengths in packs:
        cu.copy_(cumulative_sequence_offsets(lengths))
        plans = [run_plan(family, chain, call, len(lengths), heads) for chain in (False, True)]
        # Rows past the active tokens are unspecified.
        actual, uncut, chained = ((rows[:, : sum(lengths)], *rest) for rows, *rest in (replay(), *plans))
        picked = picks_chain(family, lengths, dim, heads)
        if picked or stateful:
            assert not torch.equal(uncut[0], chained[0]), "the plans must round apart to tell which one ran"
        assert_bitwise(actual, chained if picked else uncut, f"{lengths}")


def dense_call(family, dim=128, *, stateful=True, final=True, heads=HEADS, lengths=SKEWED, padding=0):
    _, chunk = paged_operations(family)
    inputs = make_inputs(family, dim, sum(lengths) + padding, heads)
    cu = cumulative_sequence_offsets(lengths)
    state = torch.randn(len(lengths), heads, dim, dim, device="cuda") * 0.05 if stateful else None

    def call(options):
        outputs = chunk(*inputs, state, cu_seqlens=cu, output_final_state=final, kernel_options=options)
        return outputs if final else outputs[:1]

    return cu, call


@pytest.mark.parametrize(("family", "dim", "stateful"), [("gdn", 128, False), ("gdn", 64, True), ("kda", 128, False)])
@torch.no_grad()
def test_dense_replays(family, dim, stateful) -> None:
    check_flips(family, *dense_call(family, dim, stateful=stateful), dim=dim, stateful=stateful)


@pytest.mark.parametrize("family", FAMILIES)
@torch.no_grad()
def test_deterministic_mode(family, deterministic_algorithms) -> None:
    """Deterministic algorithms fill every allocation; the work table still launches after them,
    so the IF node depends on the decision (GraphIf.fork)."""
    check_flips(family, *dense_call(family))


@pytest.mark.parametrize("family", FAMILIES)
@torch.no_grad()
def test_padded_pack_past_a_span_step(family) -> None:
    """The active chunks chain at a shorter span than the capacity's. The nearly balanced GDN pack has
    unequal chunk counts, so its forced uncut table sorts by length while the device plan keeps
    input order. The KDA pack fills the wave without the shared prep."""
    heads, chained, uncut = 32, (8448, 0), (4223, 4225)
    if family == "kda":
        heads, chained, uncut = num_sm() // 8, (12288, 0, 0, 0), (3071, 3073, 3072, 3072)
    cu, call = dense_call(family, heads=heads, lengths=chained, padding=64)
    check_flips(family, cu, call, heads=heads, packs=(chained, uncut, chained))


@pytest.mark.parametrize(
    ("family", "dim", "pool_dtype", "with_replay_state"),
    [
        ("gdn", 128, torch.float32, False),
        ("gdn", 64, torch.bfloat16, False),
        ("gdn", 128, torch.float32, True),
        ("kda", 128, torch.bfloat16, False),
        ("kda", 128, torch.float32, True),
    ],
)
@torch.no_grad()
def test_paged_replays(family, dim, pool_dtype, with_replay_state) -> None:
    """Without ``replay_state``: a fresh slot, a null route, a checkpoint per sequence and a
    caller-owned output slice. With it the device plans the combined pack and the
    implementation allocates the output."""
    paged, _ = paged_operations(family)
    inputs, cu, num_seqs = make_inputs(family, dim), cumulative_sequence_offsets(SKEWED), len(SKEWED)
    initial = (torch.randn(num_seqs + 2, HEADS, dim, dim, device="cuda") * 0.05).to(pool_dtype)
    routes = torch.arange(1, num_seqs + 1, dtype=torch.int32, device="cuda")
    resumed = torch.arange(num_seqs, device="cuda") > 0
    if not with_replay_state:
        routes[1] = -1

    def call(options):
        pool = initial.clone()
        if with_replay_state:
            key_heads = inputs[0].shape[2]
            replay_state = zero_replay_state(family, num_seqs + 2, HEADS, key_heads=key_heads)
            out = paged(*inputs, pool, routes, cu_seqlens=cu, kernel_options=options, replay_state=replay_state)
            return out, pool, *replay_state
        checkpoints = StateCheckpoints(
            torch.full((num_seqs + 1, HEADS, dim, dim), float("nan"), device="cuda"),
            torch.diff(cu).clamp(max=64),
            torch.arange(1, num_seqs + 1, dtype=torch.int32, device="cuda"),
        )
        out = torch.full((TOKENS + 8, HEADS, dim), float("nan"), device="cuda", dtype=torch.bfloat16)[8:][None]
        result = paged(
            *inputs, pool, routes, cu_seqlens=cu, has_initial_state=resumed, kernel_options=options,
            state_checkpoints=checkpoints, out=out,
        )  # fmt: skip
        assert result is out
        return out, pool, checkpoints.state_pool

    check_flips(family, cu, call, dim=dim)


@pytest.mark.parametrize("family", FAMILIES)
@torch.inference_mode()
def test_reusable_paged_plan(family) -> None:
    """One plan built outside capture runs the host choice eagerly, then chooses on every replay."""
    require_flip(family)
    paged, _ = paged_operations(family)
    inputs, cu = make_inputs(family), cumulative_sequence_offsets(SKEWED)
    n = len(SKEWED)
    routes = torch.arange(1, n + 1, dtype=torch.int32, device="cuda")
    initial = torch.randn(2 * n + 1, HEADS, 128, 128, device="cuda") * 0.05
    positions, slots = torch.diff(cu).clamp(max=64), routes + n
    slots[1] = 0  # no checkpoint for the row that can be empty

    def call(options=None, *, plan=None):
        pool = initial.clone()
        checkpoints = StateCheckpoints(pool, positions, slots)

        # Back-to-back layers share the plan scratch. The second must wait for both arms of the IF.
        def layer(values):
            q, k, _, gate, beta = inputs
            return paged(
                q,
                k,
                values,
                gate,
                beta,
                pool,
                routes,
                cu_seqlens=cu,
                state_checkpoints=checkpoints,
                kernel_options=options,
                plan=plan,
            )

        first = layer(inputs[2])
        return first, layer(first), pool

    options = DEVICE_PLAN.copy()
    plan = PLANNERS[family](
        *inputs,
        initial,
        routes,
        cu_seqlens=cu,
        state_checkpoints=StateCheckpoints(initial, positions, slots),
        kernel_options=options,
    )
    options.clear()  # The caller's mapping no longer controls this plan.
    assert_bitwise(call(plan=plan), call(WARPDRIVE), "eager")
    graph, outputs = capture(lambda: call(plan=plan))

    def replay():
        graph.replay()
        return outputs

    check_flips(family, cu, call, replay)
    assert_bitwise(call(plan=plan), call(WARPDRIVE), "eager after capture")


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("replay_tokens", [0, 17], ids=["raw", "public-replay"])
@torch.no_grad()
def test_boundary_commit_replays(family, replay_tokens) -> None:
    """Compare each graph commit with the selected plan's ordinary checkpoint. A short
    resumed row keeps its seed and a short fresh row clears, even on a chain pick."""
    from attn_gym.linear.gdn.impl.warpdrive_ops import chunk_gdn_warpdrive_packed_fwd_paged_op
    from attn_gym.linear.kda.impl.warpdrive_ops import chunk_warpdrive_packed_fwd_paged_op

    forward = chunk_gdn_warpdrive_packed_fwd_paged_op if family == "gdn" else chunk_warpdrive_packed_fwd_paged_op
    short = (31, 17, 0, 64, 65, 64, 64)
    skewed = (TOKENS - sum(short), *short)
    balanced = (1535, 1537) * 4
    inputs, cu = make_inputs(family), cumulative_sequence_offsets(skewed)
    initial = torch.randn(len(skewed) + 1, HEADS, 128, 128, device="cuda") * 0.05
    routes = torch.arange(1, len(initial), dtype=torch.int32, device="cuda")
    resumed = routes != 3
    paged, _ = paged_operations(family)

    def call(options):
        pool = initial.clone()
        if replay_tokens and options is DEVICE_PLAN:
            # The first request already has the first 17 tokens in its replay cache.
            # The plan must see the whole pack, but only return outputs for the new rows.
            replay = zero_replay_state(family, len(pool), HEADS, key_heads=inputs[0].shape[2])
            replay.count[1] = replay_tokens
            for cache, src in zip(replay[:-1], inputs, strict=True):
                cache[1, :replay_tokens].copy_(src[0, :replay_tokens])
            offsets = cu.clone()
            offsets[1:] -= replay_tokens
            out = paged(
                *(x[:, replay_tokens:] for x in inputs),
                pool,
                routes,
                has_initial_state=resumed,
                cu_seqlens=offsets,
                replay_state=replay,
                kernel_options=options,
            )
            return out, pool, replay.count[1:, 0]
        out = torch.empty_like(inputs[2])
        args = (*inputs, pool, routes, resumed, cu, 128**-0.5, out)
        if family == "kda" and replay_tokens:
            args += ("tf32+bf16",)  # match the public default
        if options is DEVICE_PLAN:
            forward(*args, device_plan=True, commit_boundary=True)
            return out, pool
        # Position zero requests no checkpoint. Seed those rows with their expected values.
        boundaries = initial.clone()
        boundaries[3].zero_()
        forward(
            *args, checkpoint_states=boundaries, checkpoint_positions=torch.diff(cu) // 64 * 64, checkpoint_slots=routes
        )
        if replay_tokens:
            return out[:, replay_tokens:], boundaries, torch.diff(cu) % 64
        return out, boundaries

    check_flips(family, cu, call, packs=(skewed, balanced, skewed))


@torch.no_grad()
def test_saving_forward_still_lets_the_device_plan() -> None:
    """A forward handed a piece-state buffer (as compiled training always is) still captures both
    plans where its host plan pairs nothing: the plan gates the device plan, not the buffer."""
    from attn_gym.linear.gdn.impl.warpdrive_ops import chunk_gdn_warpdrive_packed_fwd_op as forward

    inputs, cu = make_inputs("gdn"), cumulative_sequence_offsets(SKEWED)
    state = torch.randn(len(SKEWED), HEADS, 128, 128, device="cuda") * 0.05
    rows = gdn.saved_state_rows_bound(TOKENS, len(SKEWED), HEADS, "cuda")
    assert rows > 0

    def call(options):
        device_plan = options is DEVICE_PLAN
        return forward(*inputs, state, cu, 128**-0.5, False, False, False, rows, device_plan=device_plan)[:1]

    check_flips("gdn", cu, call)


@pytest.mark.parametrize("family", FAMILIES)
@torch.no_grad()
def test_reduce_overhead_compile(family) -> None:
    """Cudagraph trees run the first call in eager, on the host plan, then record both plans."""
    cu, forward = dense_call(family, final=False)

    def call(options):
        return (forward(options)[0] + 1,)

    compiled = torch.compile(call, mode="reduce-overhead", fullgraph=True)

    def replay():
        torch.compiler.cudagraph_mark_step_begin()
        return (compiled(DEVICE_PLAN)[0].clone(),)

    assert_bitwise(replay(), call(WARPDRIVE), "eager warmup")
    check_flips(family, cu, call, replay, packs=(SKEWED, BALANCED, SKEWED, BALANCED, BALANCED, SKEWED))


@torch.no_grad()
def test_two_calls_in_one_graph_decide_separately() -> None:
    """The second call reads the first one's output, and the replays swap their packs."""
    _, chunk = paged_operations("gdn")
    require_flip("gdn")
    q, k, v, gate, beta = make_inputs("gdn")
    cus = [cumulative_sequence_offsets(SKEWED), cumulative_sequence_offsets(BALANCED)]
    state = torch.randn(len(SKEWED), HEADS, 128, 128, device="cuda") * 0.05  # so both picks show in the bits

    def layer(value, cu, options):
        return chunk(q, k, value, gate, beta, state, cu_seqlens=cu, kernel_options=options)[0] * 0.5

    graph, output = capture(lambda: layer(layer(v, cus[0], DEVICE_PLAN), cus[1], DEVICE_PLAN))
    for packs in ((SKEWED, BALANCED), (BALANCED, SKEWED)):
        expected = v
        for cu, lengths in zip(cus, packs, strict=True):
            cu.copy_(cumulative_sequence_offsets(lengths))
            expected = run_plan(
                "gdn", picks_chain("gdn", lengths), lambda o, v=expected, cu=cu: layer(v, cu, o), len(lengths)
            )
        graph.replay()
        assert_bitwise(output, expected, f"{packs}")


@pytest.mark.parametrize("family", FAMILIES)
def test_captured_training_step_keeps_gradients(family) -> None:
    """The option changes only GDN's forward plan: gradients match the step without the option. KDA
    exact recomputation keeps the host forward too: its two-piece backward reads the uncut scan's
    entry states."""
    _, chunk = paged_operations(family)
    tokens = 16384 if family == "kda" else TOKENS
    skewed, balanced = (tokens - sum(SKEWED[1:]), *SKEWED[1:]), (tokens // 8,) * 8
    require_flip(family, skewed, balanced)
    if family == "kda":
        assert kda.saved_state_rows(tokens, len(skewed), HEADS, 128, "cuda") == 2 * len(skewed)
    inputs = tuple(t.requires_grad_() for t in make_inputs(family, tokens=tokens))
    cu, cotangent = cumulative_sequence_offsets(skewed), torch.randn_like(inputs[2])

    def forward(options):
        return chunk(*inputs, cu_seqlens=cu, kernel_options=options)[0]

    def step(options):
        output = forward(options)
        return output, *torch.autograd.grad(output, inputs, cotangent)

    graph, actual = capture(lambda: step(DEVICE_PLAN))
    for lengths in (skewed, balanced):
        cu.copy_(cumulative_sequence_offsets(lengths))
        graph.replay()
        output, *gradients = step(WARPDRIVE)
        if family == "gdn":
            output = run_plan(family, picks_chain(family, lengths), forward, len(lengths))
        assert_bitwise(actual, (output, *gradients), f"{lengths}")


@pytest.mark.parametrize("family", FAMILIES)
@torch.no_grad()
def test_calls_that_keep_the_host_plan(monkeypatch, family) -> None:
    """Eager calls, on any stream, and captured calls whose equal rows are fixed (no ``cu_seqlens``)
    never build the second plan, at a shape where a varying pack does."""

    def fail(*_args, **_kwargs):
        raise AssertionError("captured both plans")

    require_flip(family)
    monkeypatch.setattr(forward_driver, "capture_device_plan", fail)
    paged, chunk = paged_operations(family)
    _, call = dense_call(family)
    expected = call(WARPDRIVE)
    assert_bitwise(call(DEVICE_PLAN), expected, "eager")
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        side = call(DEVICE_PLAN)
    torch.cuda.current_stream().wait_stream(stream)
    assert_bitwise(side, expected, "eager on a side stream")

    rows = tuple(t[0].unflatten(0, (len(BALANCED), -1)) for t in make_inputs(family))
    pool = torch.zeros(len(BALANCED) + 1, HEADS, 128, 128, device="cuda")
    routes = torch.arange(1, len(BALANCED) + 1, dtype=torch.int32, device="cuda")
    capture(lambda: chunk(*rows, kernel_options=DEVICE_PLAN))
    capture(lambda: paged(*rows, pool, routes, kernel_options=DEVICE_PLAN))
    replay_state = zero_replay_state(family, len(pool), HEADS, key_heads=rows[0].shape[2])
    capture(lambda: paged(*rows, pool, routes, kernel_options=DEVICE_PLAN, replay_state=replay_state))
    # The control: the same shape with ``cu_seqlens`` reaches the capture.
    with pytest.raises(AssertionError, match="captured both plans"):
        capture(lambda: call(DEVICE_PLAN))


@torch.no_grad()
def test_capture_on_another_device_leaves_this_call_eager() -> None:
    if torch.cuda.device_count() < 2:
        pytest.skip("needs two GPUs")
    require_flip("gdn")
    _, call = dense_call("gdn")
    expected = call(WARPDRIVE)
    other = torch.device("cuda", 1)
    # Relaxed: the eager call's allocations on cuda:0 would otherwise invalidate the capture.
    recording = torch.cuda.graph(torch.cuda.CUDAGraph(), stream=torch.cuda.Stream(other), capture_error_mode="relaxed")
    with torch.cuda.device(other), recording:
        torch.ones(4, device=other).add_(1)
        actual = call(DEVICE_PLAN)
    torch.cuda.synchronize()
    assert_bitwise(actual, expected, "a call on cuda:0 during a cuda:1 capture")


@pytest.mark.parametrize("family", FAMILIES)
@torch.no_grad()
def test_dead_zone_shapes_add_no_compile_keys(family) -> None:
    """Token counts, lengths and sequence counts are runtime values: after one capture, captures
    of other dead-zone packs with the same heads compile nothing new."""
    require_flip(family)
    _, chunk = paged_operations(family)
    warmup, chain = gdn_warmup_forward, gdn_chain_forward
    if family == "kda":
        warmup, chain = kda_warmup_forward, kda_chain_forward
    caches = (work_tables.compile_work_table, warmup._compile_warmup_forward, chain._compile_chain_forward)
    inputs = make_inputs(family, tokens=TOKENS + 1024)

    def capture_pack(lengths):
        tokens = sum(lengths) + 17  # past the active tokens, off a chunk boundary
        cu = cumulative_sequence_offsets(lengths)
        capture(lambda: chunk(*(t[:, :tokens] for t in inputs), cu_seqlens=cu, kernel_options=DEVICE_PLAN))

    def shares_prep(lengths) -> bool:
        """KDA's shared prep is its own specialization, chosen by the sequence count."""
        return family == "kda" and len(lengths) * HEADS <= int(kda.PREP_TILE_FRACTION * num_sm())

    packs = (
        (TOKENS, 0, 1, 63, 64, 65, 100, 7), (1500,) * 8, (1600,) * 7, (TOKENS, 17, 0, 0, 0, 0, 0), (600,) * 9,
    )  # fmt: skip
    others = [p for p in packs if dead_zone(len(p), HEADS, num_sm()) and shares_prep(p) == shares_prep(SKEWED)]
    if len(others) < 2:
        pytest.skip("fewer than two other packs are in the dead zone on this GPU")
    capture_pack(SKEWED)
    counts = [cache.cache_info().currsize for cache in caches]
    for lengths in others:
        capture_pack(lengths)
    assert [cache.cache_info().currsize for cache in caches] == counts


def small_inputs(family):
    return make_inputs(family, tokens=128, heads=2, key_heads=1)


@pytest.mark.parametrize(
    ("options", "error", "match"),
    [
        ({"device_plan": True}, ValueError, "requires kernel_options\\['backend'\\]='warpdrive'"),
        ({**DEVICE_PLAN, "batch_invariant": True}, ValueError, "device_plan excludes batch_invariant"),
        ({**DEVICE_PLAN, "split_forward": True}, ValueError, "device_plan excludes split_forward"),
        ({"backend": "warpdrive", "device_plan": 1}, TypeError, "device_plan"),
    ],
)
@pytest.mark.parametrize("family", FAMILIES)
def test_rejects_invalid_device_plan(family, options, error, match) -> None:
    paged, chunk = paged_operations(family)
    inputs = small_inputs(family)
    pool, routes = torch.zeros(2, 2, 128, 128, device="cuda"), torch.ones(1, dtype=torch.int32, device="cuda")
    for call in (chunk, lambda *args, **kwargs: chunk(*args, impl="reference", **kwargs),
                 lambda *args, **kwargs: paged(*args, pool, routes, **kwargs),
                 lambda *args, **kwargs: PLANNERS[family](*args, pool, routes, **kwargs)):  # fmt: skip
        with pytest.raises(error, match=match):
            call(*inputs, kernel_options=options)


@pytest.mark.parametrize("family", FAMILIES)
def test_staged_operations_reject_device_plan(family) -> None:
    from attn_gym.linear.gdn import chunk_gdn_prepare
    from attn_gym.linear.kda import chunk_kda_prepare

    prepare = chunk_kda_prepare if family == "kda" else chunk_gdn_prepare
    inputs = make_inputs(family, tokens=128, heads=2, key_heads=2)
    with pytest.raises(ValueError, match=f"unsupported chunk_{family}_prepare.* kernel options: device_plan"):
        prepare(*inputs, kernel_options=DEVICE_PLAN)


@pytest.mark.parametrize("family", FAMILIES)
@torch.no_grad()
def test_split_backward_is_allowed(family) -> None:
    _, chunk = paged_operations(family)
    chunk(*small_inputs(family), kernel_options={**DEVICE_PLAN, "split_backward": True})


@pytest.mark.parametrize("permuted", [False, True])
@pytest.mark.parametrize("family", FAMILIES)
def test_raw_operators(family, permuted) -> None:
    """opcheck with the flag set, and the conflicts the operators themselves reject."""
    from attn_gym.linear.gdn.impl import warpdrive_ops as gdn_ops
    from attn_gym.linear.kda.impl import warpdrive_ops as kda_ops

    dense, paged, tail = (
        gdn_ops.chunk_gdn_warpdrive_packed_fwd_op,
        gdn_ops.chunk_gdn_warpdrive_packed_fwd_paged_op,
        (0,),
    )
    if family == "kda":
        dense, paged = kda_ops.chunk_warpdrive_packed_fwd_op, kda_ops.chunk_warpdrive_packed_fwd_paged_op
        tail = (True, False, "bf16", False, 0)
    inputs = small_inputs(family)
    if permuted:
        inputs = tuple(x.movedim(1, -1).contiguous().movedim(-1, 1) for x in inputs)
    cu, scale = cumulative_sequence_offsets([128]), 128**-0.5
    pool, routes = torch.zeros(2, 2, 128, 128, device="cuda"), torch.ones(1, dtype=torch.int32, device="cuda")
    out = torch.empty_like(inputs[2], memory_format=torch.contiguous_format)
    dense_args, paged_args = (*inputs, None, cu, scale), (*inputs, pool, routes, None, cu, scale, out)

    torch.library.opcheck(dense, (*dense_args, False, False, True, *tail), {"device_plan": True})
    torch.library.opcheck(paged, paged_args, {"device_plan": True})
    with pytest.raises(ValueError, match="device_plan excludes batch_invariant"):
        paged(*paged_args, batch_invariant=True, device_plan=True)
    for split, invariant in ((True, False), (False, True)):
        with pytest.raises(ValueError, match="device_plan excludes batch_invariant and the split forward"):
            dense(*dense_args, split, invariant, False, *tail, device_plan=True)
