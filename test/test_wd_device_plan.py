"""warpdrive GDN ``kernel_options={"device_plan": True}`` (NOTE [Device plan forward] in the GDN
driver): under CUDA-graph capture each replay of a dead-zone call runs the plan the work table picks
from its ``cu_seqlens``, with the bits of that plan forced; eager calls ignore the option."""

from __future__ import annotations

import functools

import pytest
import torch
import torch.nn.functional as F

pytest.importorskip("cutlass.cute", reason="the warpdrive backend requires CuTeDSL")

from attn_gym._backends.arch import cuda_runs_sm100_kernels
from attn_gym.linear import ReplayState, StateCheckpoints, chunk_gdn, chunk_kda, paged_chunk_gdn, paged_chunk_kda
from attn_gym.linear._delta_rule.warpdrive import work_tables
from attn_gym.linear._delta_rule.warpdrive.bundles import gdn_chain_forward, gdn_warmup_forward
from attn_gym.linear._delta_rule.warpdrive.drivers import gdn
from attn_gym.linear._delta_rule.warpdrive.drivers.plan import PieceTable, PlanRule, dead_zone
from attn_gym.linear._delta_rule.warpdrive.piece_chain import min_piece_slots
from attn_gym.testing import cumulative_sequence_offsets

pytestmark = pytest.mark.skipif(not cuda_runs_sm100_kernels(), reason="warpdrive requires an SM100-family GPU")

WARPDRIVE = {"backend": "warpdrive"}
DEVICE_PLAN = {"backend": "warpdrive", "device_plan": True}
HEADS, KEY_HEADS, TOKENS = 8, 4, 4096
# Eight sequences of eight heads: two SMs per sequence and head on 148- and 152-SM GPUs. The
# skewed pack (with an empty sequence) chains, the balanced one stays uncut (asserted per GPU).
SKEWED = (3712, 0, 64, 64, 64, 64, 64, 64)
BALANCED = (512,) * 8


def _num_sm() -> int:
    return gdn.ForwardPlan.build(TOKENS, len(SKEWED), HEADS, 128, "cuda").num_sm


def _picks_chain(lengths, dim: int, heads: int = HEADS) -> bool:
    return PlanRule.of(gdn.CHAIN_COST_FWD[dim], _num_sm(), gdn.B_T).picks_chain(lengths, heads)


def _require_discriminating(dim: int, chained=SKEWED, uncut=BALANCED, heads: int = HEADS) -> None:
    if not (dead_zone(len(chained), heads, _num_sm()) and _picks_chain(chained, dim, heads)):
        pytest.skip("the skewed pack does not chain on this GPU")
    assert not _picks_chain(uncut, dim, heads)


def _inputs(dim: int, tokens: int = TOKENS, heads: int = HEADS, key_heads: int = KEY_HEADS, seed: int = 0):
    """Slow gates keep every piece's entry state in its outputs, so the two plans round apart."""
    generator = torch.Generator(device="cuda").manual_seed(seed)

    def randn(*shape):
        return torch.randn(shape, device="cuda", generator=generator)

    q = F.normalize(randn(1, tokens, key_heads, dim), dim=-1).bfloat16()
    k = F.normalize(randn(1, tokens, key_heads, dim), dim=-1).bfloat16()
    v = randn(1, tokens, heads, dim).bfloat16()
    gate = F.logsigmoid(randn(1, tokens, heads) + 8)
    beta = randn(1, tokens, heads).sigmoid()
    return q, k, v, gate, beta


def _force_chain(monkeypatch, num_seqs: int, heads: int = HEADS) -> None:
    sm = _num_sm()
    table = PieceTable(min_piece_slots(num_seqs, sm // heads), sm // heads)
    monkeypatch.setattr(gdn.ForwardPlan, "build", lambda *_, **__: gdn.ForwardPlan(table, 1, sm))


def _forced(monkeypatch, lengths, dim, call):
    """``call()`` in eager under the plan the device rule picks for ``lengths``."""
    with monkeypatch.context() as patch:
        if _picks_chain(lengths, dim):
            _force_chain(patch, len(lengths))
        return call()


def _assert_bitwise(actual, expected, name: str) -> None:
    assert actual.shape == expected.shape and actual.dtype == expected.dtype, name
    assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8)), name


def _capture(call):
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


def _dense_case(dim, stateful, final):
    q, k, v, gate, beta = _inputs(dim)
    cu = cumulative_sequence_offsets(SKEWED)
    state = torch.randn(len(SKEWED), HEADS, dim, dim, device="cuda") * 0.05 if stateful else None

    def call(options):
        return chunk_gdn(q, k, v, gate, beta, state, cu_seqlens=cu, output_final_state=final, kernel_options=options)

    return cu, call


@pytest.mark.parametrize("first", [SKEWED, BALANCED], ids=["capture-chain", "capture-uncut"])
@pytest.mark.parametrize(("stateful", "final"), [(True, True), (False, True), (True, False)])
@pytest.mark.parametrize("dim", [128, 64])
@torch.no_grad()
def test_dense_replays_match_forced_pick_and_flip(monkeypatch, dim, stateful, final, first) -> None:
    _require_discriminating(dim)
    cu, call = _dense_case(dim, stateful, final)
    cu.copy_(cumulative_sequence_offsets(first))
    graph, (output, final_state) = _capture(lambda: call(DEVICE_PLAN))
    for lengths in (first, SKEWED, BALANCED, BALANCED, SKEWED, BALANCED):
        cu.copy_(cumulative_sequence_offsets(lengths))
        output.fill_(float("nan"))
        if final_state is not None:
            final_state.fill_(float("nan"))
        graph.replay()
        expected, expected_final = _forced(monkeypatch, lengths, dim, lambda: call(WARPDRIVE))
        with monkeypatch.context() as patch:
            if not _picks_chain(lengths, dim):
                _force_chain(patch, len(lengths))
            other, other_final = call(WARPDRIVE)
        # Without an entry state the two plans happen to agree in bits on these inputs.
        discriminates = not torch.equal(expected, other) or (final and not torch.equal(expected_final, other_final))
        assert discriminates or not stateful, "the two plans must round apart for the test to discriminate"
        _assert_bitwise(output, expected, f"output {lengths}")
        if final:
            _assert_bitwise(final_state, expected_final, f"final state {lengths}")


def _paged_case(dim, pool_dtype):
    """Paged inputs: sequence 1 has a null route, sequence 0 starts fresh, and every sequence asks for
    a checkpoint; the output is a caller-owned slice."""
    num_seqs = len(SKEWED)
    q, k, v, gate, beta = _inputs(dim)
    cu = cumulative_sequence_offsets(SKEWED)
    pool = (torch.randn(num_seqs + 2, HEADS, dim, dim, device="cuda") * 0.05).to(pool_dtype)
    routes = torch.arange(1, num_seqs + 1, dtype=torch.int32, device="cuda")
    routes[1] = -1
    resumed = torch.ones(num_seqs, dtype=torch.bool, device="cuda")
    resumed[0] = False
    checkpoints = StateCheckpoints(
        torch.full((2 * num_seqs + 1, HEADS, dim, dim), float("nan"), device="cuda"),
        torch.full((num_seqs,), 64, dtype=torch.int32, device="cuda"),
        torch.arange(num_seqs + 1, 2 * num_seqs + 1, dtype=torch.int32, device="cuda"),
    )
    storage = torch.full((TOKENS + 8, HEADS, dim), float("nan"), device="cuda", dtype=torch.bfloat16)
    out = storage[8:].unsqueeze(0)

    def call(options, pool=pool, checkpoints=checkpoints, out=out):
        return paged_chunk_gdn(
            q, k, v, gate, beta, pool, routes, cu_seqlens=cu, has_initial_state=resumed,
            kernel_options=options, state_checkpoints=checkpoints, out=out,
        )  # fmt: skip

    return cu, pool, checkpoints, out, call


def _checkpoint_positions(lengths) -> torch.Tensor:
    return torch.tensor([64 if length >= 64 else 0 for length in lengths], dtype=torch.int32, device="cuda")


@pytest.mark.parametrize("first", [SKEWED, BALANCED], ids=["capture-chain", "capture-uncut"])
@pytest.mark.parametrize("pool_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("dim", [128, 64])
@torch.no_grad()
def test_paged_replays_match_forced_pick_and_flip(monkeypatch, dim, pool_dtype, first) -> None:
    _require_discriminating(dim)
    cu, pool, checkpoints, out, call = _paged_case(dim, pool_dtype)
    initial = pool.clone()
    cu.copy_(cumulative_sequence_offsets(first))
    checkpoints.checkpoint_positions.copy_(_checkpoint_positions(first))
    graph, _ = _capture(lambda: call(DEVICE_PLAN))
    for lengths in (first, SKEWED, BALANCED, BALANCED, SKEWED):
        cu.copy_(cumulative_sequence_offsets(lengths))
        checkpoints.checkpoint_positions.copy_(_checkpoint_positions(lengths))
        pool.copy_(initial)
        out.fill_(float("nan"))
        checkpoints.state_pool.fill_(float("nan"))
        graph.replay()
        expected_pool, expected_out = initial.clone(), torch.full_like(out, float("nan"))
        expected_checkpoints = checkpoints._replace(state_pool=torch.full_like(checkpoints.state_pool, float("nan")))

        def forced(pool=expected_pool, checkpoints=expected_checkpoints, out=expected_out):
            return call(WARPDRIVE, pool, checkpoints, out)

        _forced(monkeypatch, lengths, dim, forced)
        _assert_bitwise(out, expected_out, f"output {lengths}")
        _assert_bitwise(pool, expected_pool, f"pool {lengths}")
        _assert_bitwise(checkpoints.state_pool, expected_checkpoints.state_pool, f"checkpoints {lengths}")
        start, end = cu[1].item(), cu[2].item()
        assert torch.equal(out[0, start:end], torch.zeros_like(out[0, start:end])), "the null route zeroes its rows"
        _assert_bitwise(pool[2], initial[2], "the null route's slot")


@torch.no_grad()
def test_paged_replays_without_out_match_forced_pick(monkeypatch) -> None:
    """Paged calls without ``out=`` (the output the implementation allocates) capture both plans as well."""
    _require_discriminating(128)
    cu, pool, checkpoints, _, call = _paged_case(128, torch.float32)
    initial = pool.clone()
    graph, output = _capture(lambda: call(DEVICE_PLAN, out=None))
    for lengths in (SKEWED, BALANCED, SKEWED):
        cu.copy_(cumulative_sequence_offsets(lengths))
        checkpoints.checkpoint_positions.copy_(_checkpoint_positions(lengths))
        pool.copy_(initial)
        output.fill_(float("nan"))
        checkpoints.state_pool.fill_(float("nan"))
        graph.replay()
        expected_pool = initial.clone()
        expected_checkpoints = checkpoints._replace(state_pool=torch.full_like(checkpoints.state_pool, float("nan")))
        forced = functools.partial(call, WARPDRIVE, expected_pool, expected_checkpoints, None)
        expected = _forced(monkeypatch, lengths, 128, forced)
        _assert_bitwise(output, expected, f"output {lengths}")
        _assert_bitwise(pool, expected_pool, f"pool {lengths}")
        _assert_bitwise(checkpoints.state_pool, expected_checkpoints.state_pool, f"checkpoints {lengths}")


@pytest.mark.parametrize("first", [SKEWED, BALANCED], ids=["capture-chain", "capture-uncut"])
@torch.no_grad()
def test_paged_replay_state_composes(monkeypatch, first) -> None:
    """With ``replay_state`` the device picks the plan of the completed-chunk prefix pack. Empty replay
    caches and chunk-aligned lengths make that pack the call's own lengths, with no tails."""
    _require_discriminating(128)
    num_seqs = len(SKEWED)
    q, k, v, gate, beta = _inputs(128)
    cu = cumulative_sequence_offsets(first)
    routes = torch.arange(1, num_seqs + 1, dtype=torch.int32, device="cuda")
    pool = torch.randn(num_seqs + 1, HEADS, 128, 128, device="cuda") * 0.05
    layout = ReplayState.slot_layout(HEADS, 128, key_heads=KEY_HEADS, scalar_gate=True)
    replay = ReplayState(*(torch.zeros((num_seqs + 1, *shape), device="cuda", dtype=dtype) for shape, dtype in layout))
    initial_pool, initial_replay = pool.clone(), [t.clone() for t in replay]
    out = torch.full_like(v, float("nan"))

    def call(options, pool, replay, out):
        return paged_chunk_gdn(
            q, k, v, gate, beta, pool, routes, cu_seqlens=cu, kernel_options=options, replay_state=replay, out=out
        )

    def fresh():
        return (
            initial_pool.clone(),
            ReplayState(*(t.clone() for t in initial_replay)),
            torch.full_like(out, float("nan")),
        )

    def reset():
        pool.copy_(initial_pool)
        for buffer, initial in zip(replay, initial_replay, strict=True):
            buffer.copy_(initial)
        out.fill_(float("nan"))

    graph, _ = _capture(lambda: call(DEVICE_PLAN, pool, replay, out))
    for lengths in (first, SKEWED, BALANCED, SKEWED):
        cu.copy_(cumulative_sequence_offsets(lengths))
        reset()
        graph.replay()
        expected_pool, expected_replay, expected_out = fresh()
        _forced(
            monkeypatch, lengths, 128, functools.partial(call, WARPDRIVE, expected_pool, expected_replay, expected_out)
        )
        other_pool, other_replay, other_out = fresh()
        with monkeypatch.context() as patch:
            if not _picks_chain(lengths, 128):
                _force_chain(patch, num_seqs)
            call(WARPDRIVE, other_pool, other_replay, other_out)
        assert not torch.equal(expected_pool, other_pool), "the two plans must round apart for the test to discriminate"
        _assert_bitwise(out, expected_out, f"output {lengths}")
        _assert_bitwise(pool, expected_pool, f"pool {lengths}")
        for name, got, want in zip(ReplayState._fields, replay, expected_replay, strict=True):
            _assert_bitwise(got, want, f"replay {name} {lengths}")


@torch.no_grad()
def test_padded_pack_past_a_span_step(monkeypatch) -> None:
    """The 132 active chunks chain in four 33-chunk slots, though the capacity would give
    spans of 34. The nearly balanced replay has unequal chunk counts, so the forced uncut
    table sorts by length while the device plan keeps input order."""
    heads, chained, uncut = 32, (8448, 0), (4223, 4225)
    _require_discriminating(128, chained, uncut, heads=heads)
    q, k, v, gate, beta = _inputs(128, tokens=8512, heads=heads, key_heads=16)
    cu = cumulative_sequence_offsets(chained)
    state = torch.randn(2, heads, 128, 128, device="cuda") * 0.05

    def call(options):
        return chunk_gdn(q, k, v, gate, beta, state, cu_seqlens=cu, output_final_state=True, kernel_options=options)

    graph, (output, final) = _capture(lambda: call(DEVICE_PLAN))
    for lengths in (chained, uncut, chained):
        cu.copy_(cumulative_sequence_offsets(lengths))
        output.fill_(float("nan"))
        graph.replay()
        with monkeypatch.context() as patch:
            if PlanRule.of(gdn.CHAIN_COST_FWD[128], _num_sm(), gdn.B_T).picks_chain(lengths, heads):
                _force_chain(patch, 2, heads)
            expected, expected_final = call(WARPDRIVE)
        active = sum(lengths)
        _assert_bitwise(output[:, :active], expected[:, :active], f"output {lengths}")
        _assert_bitwise(final, expected_final, f"final state {lengths}")


@torch.no_grad()
def test_eager_ignores_the_option(monkeypatch) -> None:
    """Eager calls run the host plan: the same bits as without the option, and no separate table."""
    _require_discriminating(128)
    _, call = _dense_case(128, stateful=True, final=True)
    expected = call(WARPDRIVE)

    def fail(*_args, **_kwargs):
        raise AssertionError("an eager call launched the device plan's work table")

    monkeypatch.setattr(work_tables, "build_work_table", fail)
    for actual, reference in zip(call(DEVICE_PLAN), expected, strict=True):
        _assert_bitwise(actual, reference, "eager output")
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        side = call(DEVICE_PLAN)
    torch.cuda.current_stream().wait_stream(stream)
    _assert_bitwise(side[0], expected[0], "eager output on a side stream")


@torch.no_grad()
def test_capture_on_another_device_leaves_this_call_eager(monkeypatch) -> None:
    """A capture on another GPU does not count as this call's capture."""
    if torch.cuda.device_count() < 2:
        pytest.skip("needs two GPUs")
    _require_discriminating(128)
    _, call = _dense_case(128, stateful=True, final=True)
    expected = call(WARPDRIVE)[0]
    other = torch.device("cuda", 1)
    graph = torch.cuda.CUDAGraph()
    # Relaxed: the eager call's allocations on cuda:0 would otherwise invalidate the capture.
    capture = torch.cuda.graph(graph, stream=torch.cuda.Stream(other), capture_error_mode="relaxed")
    with torch.cuda.device(other), capture:
        torch.ones(4, device=other).add_(1)
        actual = call(DEVICE_PLAN)[0]
    torch.cuda.synchronize()
    _assert_bitwise(actual, expected, "a call on cuda:0 during a cuda:1 capture")


@torch.no_grad()
def test_deterministic_mode_capture(monkeypatch, deterministic_algorithms) -> None:
    """Deterministic algorithms fill every allocation; the work table still launches after them,
    so the IF node depends on the decision (GraphIf.fork)."""
    _require_discriminating(128)
    for first in (SKEWED, BALANCED):
        cu, call = _dense_case(128, stateful=True, final=True)
        cu.copy_(cumulative_sequence_offsets(first))
        graph, (output, final_state) = _capture(functools.partial(call, DEVICE_PLAN))
        for replay in (first, SKEWED if first == BALANCED else BALANCED):
            cu.copy_(cumulative_sequence_offsets(replay))
            graph.replay()
            expected, expected_final = _forced(monkeypatch, replay, 128, functools.partial(call, WARPDRIVE))
            _assert_bitwise(output, expected, f"output {replay}")
            _assert_bitwise(final_state, expected_final, f"final state {replay}")


@torch.no_grad()
def test_many_calls_in_one_graph(monkeypatch) -> None:
    """Forty layers in one capture, alternating two packs, each feeding the next; replays swap
    the packs. Exceeds torch's 32-stream pool rotation."""
    _require_discriminating(128)
    layers = 40
    q, k, v, gate, beta = _inputs(128)
    # An entry state makes the two plans round apart (see the dense test).
    state = torch.randn(len(SKEWED), HEADS, 128, 128, device="cuda") * 0.05
    cus = [cumulative_sequence_offsets(SKEWED), cumulative_sequence_offsets(BALANCED)]

    def model(options):
        value = v
        for layer in range(layers):
            out, _ = chunk_gdn(q, k, value, gate, beta, state, cu_seqlens=cus[layer % 2], kernel_options=options)
            value = out * 0.5
        return value

    graph, output = _capture(lambda: model(DEVICE_PLAN))
    for lengths in ((SKEWED, BALANCED), (BALANCED, SKEWED)):
        for cu, pack in zip(cus, lengths, strict=True):
            cu.copy_(cumulative_sequence_offsets(pack))
        graph.replay()
        expected = v
        for layer in range(layers):

            def forward(value=expected, cu=cus[layer % 2]):
                return chunk_gdn(q, k, value, gate, beta, state, cu_seqlens=cu, kernel_options=WARPDRIVE)[0]

            expected = _forced(monkeypatch, lengths[layer % 2], 128, forward) * 0.5
        _assert_bitwise(output, expected, f"forty layers {lengths}")


@torch.no_grad()
def test_dead_zone_shapes_add_no_compile_keys() -> None:
    """Token counts, lengths and sequence counts are runtime values: after one capture, captures
    of other dead-zone packs with the same heads compile nothing new."""
    sm = _num_sm()
    caches = (work_tables.compile_work_table, gdn_warmup_forward._compile_warmup_forward,
              gdn_chain_forward._compile_chain_forward)  # fmt: skip
    q, k, v, gate, beta = _inputs(128, tokens=6000)

    def capture(lengths):
        tokens = sum(lengths) + 17  # past the active tokens, off a chunk boundary
        cu = cumulative_sequence_offsets(lengths)
        args = tuple(t[:, :tokens] for t in (q, k, v, gate, beta))
        _capture(lambda: chunk_gdn(*args, cu_seqlens=cu, kernel_options=DEVICE_PLAN))

    _require_discriminating(128)
    packs = ((5000, 0, 1, 63, 64, 65, 100, 7), (16,) * 7, (600,) * 9, (4000, 17, 0, 0, 0, 0, 0))
    others = [lengths for lengths in packs if dead_zone(len(lengths), HEADS, sm)]
    if len(others) < 2:
        pytest.skip("fewer than two other packs are in the dead zone on this GPU")
    capture(SKEWED)
    counts = [cache.cache_info().currsize for cache in caches]
    for lengths in others:
        capture(lengths)
    assert [cache.cache_info().currsize for cache in caches] == counts


def _training_step(options, inputs, cu, cotangent):
    q, k, v, gate, beta = inputs
    output, _ = chunk_gdn(q, k, v, gate, beta, cu_seqlens=cu, kernel_options=options)
    return (output, *torch.autograd.grad(output, inputs, cotangent))


def test_captured_training_step_keeps_gradients(monkeypatch) -> None:
    """The option changes the forward only: a captured training step's output matches the forced
    pick, and its gradients match the same step without the option."""
    _require_discriminating(128)
    inputs = tuple(t.requires_grad_() for t in _inputs(128))
    cu = cumulative_sequence_offsets(SKEWED)
    cotangent = torch.randn(1, TOKENS, HEADS, 128, device="cuda").bfloat16()
    graph, results = _capture(lambda: _training_step(DEVICE_PLAN, inputs, cu, cotangent))
    for lengths in (SKEWED, BALANCED):
        cu.copy_(cumulative_sequence_offsets(lengths))
        graph.replay()
        expected = _training_step(WARPDRIVE, inputs, cu, cotangent)
        forced = _forced(monkeypatch, lengths, 128, lambda: _training_step(WARPDRIVE, inputs, cu, cotangent))
        _assert_bitwise(results[0], forced[0], f"output {lengths}")
        for index, (actual, reference) in enumerate(zip(results[1:], expected[1:], strict=True)):
            _assert_bitwise(actual, reference, f"gradient {index} {lengths}")


def test_chain_reads_no_unwritten_table_word(monkeypatch) -> None:
    """Chain buffers leave the piece table and schedulers uninitialized: poisoning them changes no
    bit of a chained training step."""
    from attn_gym.linear._delta_rule.warpdrive.drivers import plan

    _require_discriminating(128)
    inputs = tuple(t.requires_grad_() for t in _inputs(128))
    cu = cumulative_sequence_offsets(SKEWED)
    cotangent = torch.randn(1, TOKENS, HEADS, 128, device="cuda").bfloat16()
    with monkeypatch.context() as patch:
        _force_chain(patch, len(SKEWED))
        expected = _training_step(WARPDRIVE, inputs, cu, cotangent)
        patch.setattr(plan, "int32", lambda n, device: torch.full((n,), -7, dtype=torch.int32, device=device))
        poisoned = _training_step(WARPDRIVE, inputs, cu, cotangent)
    for index, (actual, reference) in enumerate(zip(poisoned, expected, strict=True)):
        _assert_bitwise(actual, reference, f"result {index}")


@torch.no_grad()
def test_saving_forward_still_lets_the_device_plan(monkeypatch) -> None:
    """A forward handed a piece-state buffer (as compiled training always is) still captures both
    plans where its host plan pairs nothing: the plan gates the device plan, not the buffer."""
    from attn_gym.linear.gdn.impl.warpdrive_ops import chunk_gdn_warpdrive_packed_fwd_op as forward

    _require_discriminating(128)
    q, k, v, gate, beta = _inputs(128)
    cu = cumulative_sequence_offsets(SKEWED)
    rows = gdn.saved_state_rows_bound(TOKENS, len(SKEWED), HEADS, "cuda")
    assert rows > 0

    def call(device_plan):
        return forward(q, k, v, gate, beta, None, cu, 128**-0.5, False, False, False, rows, device_plan=device_plan)[0]

    graph, output = _capture(lambda: call(True))
    for lengths in (SKEWED, BALANCED):
        cu.copy_(cumulative_sequence_offsets(lengths))
        graph.replay()
        _assert_bitwise(output, _forced(monkeypatch, lengths, 128, lambda: call(False)), f"output {lengths}")


@torch.no_grad()
def test_reduce_overhead_compile_flips(monkeypatch) -> None:
    """Under cudagraph trees the recorded graph holds both plans; replays follow the lengths. The
    first call warms up in eager and runs the host plan."""
    _require_discriminating(128)
    q, k, v, gate, beta = _inputs(128)
    state = torch.randn(len(SKEWED), HEADS, 128, 128, device="cuda") * 0.05
    cu = cumulative_sequence_offsets(SKEWED)

    def step(options):
        return chunk_gdn(q, k, v, gate, beta, state, cu_seqlens=cu, kernel_options=options)[0] + 1

    compiled = torch.compile(step, mode="reduce-overhead", fullgraph=True)
    torch.compiler.cudagraph_mark_step_begin()
    _assert_bitwise(compiled(DEVICE_PLAN).clone(), step(WARPDRIVE), "eager warmup")
    for lengths in (SKEWED, BALANCED, SKEWED, BALANCED, BALANCED, SKEWED):
        cu.copy_(cumulative_sequence_offsets(lengths))
        torch.compiler.cudagraph_mark_step_begin()
        actual = compiled(DEVICE_PLAN).clone()
        _assert_bitwise(actual, _forced(monkeypatch, lengths, 128, lambda: step(WARPDRIVE)), f"output {lengths}")


@pytest.mark.parametrize(
    ("options", "error", "match"),
    [
        ({"device_plan": True}, ValueError, "requires kernel_options\\['backend'\\]='warpdrive'"),
        ({"backend": "fused", "device_plan": True}, ValueError, "requires kernel_options"),
        ({**DEVICE_PLAN, "batch_invariant": True}, ValueError, "device_plan excludes batch_invariant"),
        ({**DEVICE_PLAN, "split_forward": True}, ValueError, "device_plan excludes split_forward"),
        ({"backend": "warpdrive", "device_plan": 1}, TypeError, "device_plan"),
    ],
)
def test_rejects_invalid_device_plan(options, error, match) -> None:
    q, k, v, gate, beta = _inputs(64, tokens=128, heads=2, key_heads=1)
    with pytest.raises(error, match=match):
        chunk_gdn(q, k, v, gate, beta, kernel_options=options)
    with pytest.raises(error, match=match):
        chunk_gdn(q, k, v, gate, beta, impl="reference", kernel_options=options)


@torch.no_grad()
def test_paged_and_raw_ops_reject_conflicting_options() -> None:
    from attn_gym.linear.gdn.impl import warpdrive_ops as ops

    q, k, v, gate, beta = _inputs(64, tokens=128, heads=2, key_heads=1)
    cu = cumulative_sequence_offsets([128])
    pool = torch.zeros(2, 2, 64, 64, device="cuda")
    routes = torch.ones(1, dtype=torch.int32, device="cuda")
    scale = 64**-0.5
    options = {**DEVICE_PLAN, "batch_invariant": True}
    with pytest.raises(ValueError, match="device_plan excludes batch_invariant"):
        paged_chunk_gdn(q, k, v, gate, beta, pool, routes, cu_seqlens=cu, kernel_options=options)
    with pytest.raises(ValueError, match="device_plan excludes batch_invariant"):
        ops.chunk_gdn_warpdrive_packed_fwd_paged_op(q, k, v, gate, beta, pool, routes, None, cu, scale,
                                                    torch.empty_like(v), True, device_plan=True)  # fmt: skip
    for split, invariant in ((True, False), (False, True)):
        with pytest.raises(ValueError, match="device_plan excludes batch_invariant and the split forward"):
            ops.chunk_gdn_warpdrive_packed_fwd_op(q, k, v, gate, beta, None, cu, scale, split, invariant, False, 0,
                                                  device_plan=True)  # fmt: skip


def test_split_backward_is_allowed_and_reference_ignores_the_option() -> None:
    q, k, v, gate, beta = _inputs(64, tokens=128, heads=2, key_heads=1)
    with torch.no_grad():
        chunk_gdn(q, k, v, gate, beta, kernel_options={**DEVICE_PLAN, "split_backward": True})
    expected = chunk_gdn(q, k, v, gate, beta, impl="reference")[0]
    _assert_bitwise(chunk_gdn(q, k, v, gate, beta, impl="reference", kernel_options=DEVICE_PLAN)[0], expected, "ref")


def test_other_operations_reject_device_plan() -> None:
    """KDA and the staged GDN path (behind context_parallel_gdn) reject the key as unknown."""
    from attn_gym.linear.gdn import chunk_gdn_prepare

    q, k, v, gate, beta = _inputs(128, tokens=128, heads=2, key_heads=2)
    pool = torch.zeros(2, 2, 128, 128, device="cuda")
    routes = torch.ones(1, dtype=torch.int32, device="cuda")
    kda_gate = gate[..., None].expand(*gate.shape, 128).contiguous()
    calls = {
        "chunk_kda": lambda: chunk_kda(q, k, v, kda_gate, beta, kernel_options=DEVICE_PLAN),
        "paged_chunk_kda": lambda: paged_chunk_kda(q, k, v, kda_gate, beta, pool, routes, kernel_options=DEVICE_PLAN),
        "chunk_gdn_prepare": lambda: chunk_gdn_prepare(q, k, v, gate, beta, kernel_options=DEVICE_PLAN),
    }
    for name, call in calls.items():
        with pytest.raises(ValueError, match=f"unsupported {name}.* kernel options: device_plan"):
            call()


def test_opcheck_device_plan_operators() -> None:
    from attn_gym.linear.gdn.impl import warpdrive_ops as ops

    _require_discriminating(128)
    q, k, v, gate, beta = _inputs(128)
    cu = cumulative_sequence_offsets(SKEWED)
    scale = 128**-0.5
    device_plan = {"device_plan": True}
    torch.library.opcheck(ops.chunk_gdn_warpdrive_packed_fwd_op, (q, k, v, gate, beta, None, cu, scale, False, False,
                                                                  True, 0), device_plan)  # fmt: skip
    pool = torch.randn(9, HEADS, 128, 128, device="cuda") * 0.05
    routes = torch.arange(1, 9, dtype=torch.int32, device="cuda")
    paged = (q, k, v, gate, beta, pool, routes, None, cu, scale, torch.empty_like(v))
    torch.library.opcheck(ops.chunk_gdn_warpdrive_packed_fwd_paged_op, paged, device_plan)
