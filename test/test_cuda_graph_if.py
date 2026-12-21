"""GraphIf: a CUDA-graph IF node whose condition a kernel sets with set_graph_conditional."""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
from functools import partial

import pytest
import torch

pytest.importorskip("cutlass")

import cutlass
from cuda.bindings import driver as cuda
from cutlass import Float32, Int32, Uint32, Uint64, cute

from attn_gym._backends.cuda_graph_if import GraphIf
from attn_gym.warpdrive import Local, WarpSpecialized, role
from attn_gym.warpdrive.cache import compile_tvm_ffi, jit_cache, make_fake_compact_tensor
from attn_gym.warpdrive.primitives.graph_cond import set_graph_conditional

pytestmark = pytest.mark.usefixtures("requires_blackwell")

# About 1 ms: far longer than launching the next node, so a missing edge reads a stale value.
SLEEP_CYCLES = 2_000_000
FLAGS = (0, 1, 1, 0, 1)


@dataclass(frozen=True)
class DecideCtx:
    handle: Uint64
    flag: cute.Tensor
    out: cute.Tensor


class Decide(WarpSpecialized):
    """The producer: one thread adds 100 to ``out[0]`` and sets the condition to ``flag[0]``."""

    def get_name(self) -> str:
        return "graph_if_decide"

    @role(warps=range(1), raw=True)
    @cute.jit
    def decide(self, ctx: DecideCtx, me: Local):
        if me.tid == 0:
            ctx.out[0] = ctx.out[0] + Float32(100)
            set_graph_conditional(ctx.handle, Uint32(ctx.flag[0]))

    @cute.kernel
    def kernel(self, handle: Uint64, flag: cute.Tensor, out: cute.Tensor):
        self.begin_roles()
        self.run_roles(DecideCtx(handle, flag, out), entry_sync=False)

    @cute.jit
    def __call__(self, handle: Uint64, flag: cute.Tensor, out: cute.Tensor, stream: cuda.CUstream):
        self.kernel.set_name_prefix(self.get_name())
        config = self.launch_config(grid=(1, 1, 1))
        del config["cluster"]
        self.kernel(handle, flag, out).launch(**config, stream=stream)


@jit_cache
def compile_decide(op: Decide):
    flag = make_fake_compact_tensor(Int32, (1,), assumed_align=4)
    out = make_fake_compact_tensor(Float32, (4,), assumed_align=4)
    return compile_tvm_ffi(op, cutlass.Uint64(0), flag, out)


def guarded_op(flag: torch.Tensor, out: torch.Tensor, *, sleep: bool = False, prepare=None) -> None:
    """The producer adds 100 to ``out[0]``; beside the IF node ``out[1] += 1``; the body adds 10 to
    ``out[2]`` when ``flag[0]`` is set; then a consumer of both branches writes their sum to
    ``out[3]``. ``sleep`` delays the producer and both branches; ``prepare`` runs between
    ``open`` and the producer launch."""
    with torch.cuda.device(out.device):
        cond = GraphIf.open(out.device)
        if prepare is not None:
            prepare()
        if sleep:
            torch.cuda._sleep(SLEEP_CYCLES)
        compile_decide(Decide())(cond.handle if cond else 0, flag, out)
        if cond:
            cond.fork()
        if sleep:
            torch.cuda._sleep(SLEEP_CYCLES)
        out[1:2].add_(1)
        with cond.body() if cond else contextlib.nullcontext():
            if sleep:
                torch.cuda._sleep(SLEEP_CYCLES)
            # Outside capture the body runs inline: production kernels then gate themselves.
            out[2:3].add_(10 if cond else flag * 10)
        torch.add(out[1:2], out[2:3], out=out[3:4])


def expected(flag: int, calls: int = 1) -> list[float]:
    return [100.0 * calls, calls, 10.0 * flag * calls, calls + 10.0 * flag * calls]


def capture(device: torch.device | str, op, *, stream: torch.cuda.Stream | None = None, **graph_kwargs):
    """A graph of ``op()`` captured on ``stream`` (by default a new stream on ``device``)."""
    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream(device) if stream is None else stream
    with torch.cuda.device(device), torch.cuda.graph(graph, stream=stream, **graph_kwargs):
        op()
    return graph


def replays(graph: torch.cuda.CUDAGraph, flag: torch.Tensor, out: torch.Tensor, flags=FLAGS) -> list[list[float]]:
    results = []
    for value in flags:
        out.zero_()
        flag.fill_(value)
        graph.replay()
        results.append(out.tolist())
    return results


def operands(device: torch.device | str = "cuda") -> tuple[torch.Tensor, torch.Tensor]:
    return torch.zeros(1, dtype=torch.int32, device=device), torch.zeros(4, device=device)


def test_open_outside_capture_returns_none():
    assert GraphIf.open(torch.device("cuda", torch.cuda.current_device())) is None


@pytest.mark.parametrize("mode", ["global", "thread_local", "relaxed"])
def test_replays_follow_the_condition_and_order_the_consumer(mode):
    flag, out = operands()
    graph = capture(out.device, lambda: guarded_op(flag, out, sleep=True), capture_error_mode=mode)
    assert replays(graph, flag, out) == [expected(value) for value in FLAGS]


def test_capture_on_any_pooled_stream_orders_the_consumer():
    """torch.cuda.Stream() recycles 32 streams per device, so a capture stream can be any stream a
    helper took from the pool earlier; the consumer must still wait for both branches."""
    flag, out = operands()
    capture(out.device, lambda: guarded_op(flag, out, sleep=True))
    for stream in [torch.cuda.Stream() for _ in range(32)]:
        graph = capture(out.device, lambda: guarded_op(flag, out, sleep=True), stream=stream)
        assert replays(graph, flag, out, flags=(0, 1)) == [expected(0), expected(1)]


def test_forty_conditionals_in_one_graph():
    flag, out = operands()

    def forty():
        for _ in range(40):
            guarded_op(flag, out)

    graph = capture(out.device, forty)
    assert replays(graph, flag, out) == [expected(value, calls=40) for value in FLAGS]


def test_deterministic_fills_before_the_producer(deterministic_algorithms):
    """Deterministic mode fills every new allocation, so the producer's call captures fill kernels
    first; the IF node must still wait for the producer, not for the first node of the call."""
    assert torch.utils.deterministic.fill_uninitialized_memory
    flag, out = operands()

    def allocate():
        torch.empty(8, device=out.device)

    graph = capture(out.device, lambda: guarded_op(flag, out, sleep=True, prepare=allocate))
    assert replays(graph, flag, out) == [expected(value) for value in FLAGS]


def test_fork_without_a_new_producer_raises_its_own_error():
    """A producer launched elsewhere (or skipped) leaves an old node at the stream's tail."""
    out = torch.zeros(4, device="cuda")
    with pytest.raises(RuntimeError, match="GraphIf.fork"), torch.cuda.graph(torch.cuda.CUDAGraph()):
        out.add_(1)
        cond = GraphIf.open(out.device)
        cond.fork()


FAILURES = {
    "producer": (ValueError, "producer failed"),
    "allocation": (RuntimeError, "allocated"),
    "exception": (ValueError, "body failed"),
}


@pytest.mark.parametrize("failure", FAILURES)
def test_failure_propagates_and_leaves_capture_usable(failure):
    """An error before ``fork`` (the producer's) or inside the body surfaces as itself."""
    flag, out = operands()

    def failing():
        with GraphIf.open(out.device) as cond:
            if failure == "producer":
                raise ValueError("producer failed")
            compile_decide(Decide())(cond.handle, flag, out)
            cond.fork()
            with cond.body():
                if failure == "allocation":
                    torch.empty(1 << 20, device=out.device).fill_(1)
                else:
                    raise ValueError("body failed")

    error, message = FAILURES[failure]
    with pytest.raises(error, match=message):
        capture(out.device, failing)
    graph = capture(out.device, lambda: guarded_op(flag, out, sleep=True))
    assert replays(graph, flag, out) == [expected(value) for value in FLAGS]


@torch.library.custom_op("attn_gym_test::graph_if_guarded", mutates_args=())
def graph_if_guarded(flag: torch.Tensor) -> torch.Tensor:
    out = torch.zeros(4, device=flag.device)
    guarded_op(flag, out, sleep=True)
    return out


@graph_if_guarded.register_fake
def _(flag: torch.Tensor) -> torch.Tensor:
    return flag.new_empty(4, dtype=torch.float32)


def test_reduce_overhead_cudagraph_trees(monkeypatch):
    opened, open_node = [], GraphIf.open
    monkeypatch.setattr(GraphIf, "open", lambda device: opened.append(open_node(device)) or opened[-1])
    torch._dynamo.reset()
    torch._dynamo.utils.counters.clear()
    compiled = torch.compile(lambda flag: graph_if_guarded(flag) * 2, mode="reduce-overhead", fullgraph=True)
    flag = torch.zeros(1, dtype=torch.int32, device="cuda")
    for value in FLAGS * 2:  # warmup, recording, then replays
        flag.fill_(value)
        assert compiled(flag).tolist() == [2 * x for x in expected(value)]
    assert not torch._dynamo.utils.counters["inductor"]["cudagraph_skips"]
    # The uncaptured fallback gives the same values, so check that a graph got its IF node.
    assert any(opened)


def test_second_device():
    if torch.cuda.device_count() < 2:
        pytest.skip("needs two GPUs")
    for device in ("cuda:1", "cuda:0"):  # cuda:1 first, while cuda:0 is current
        flag, out = operands(device)
        graph = capture(device, partial(guarded_op, flag, out, sleep=True))
        assert replays(graph, flag, out) == [expected(value) for value in FLAGS]

    def other_device_current():
        with torch.cuda.device(1):
            cond = GraphIf.open(out.device)
            with torch.cuda.device(0):
                compile_decide(Decide())(cond.handle, flag, out)
            cond.fork()
            with cond.body():
                out[2:3].add_(10)

    graph = capture(out.device, other_device_current)
    assert replays(graph, flag, out) == [[100, 0, 10 * value, 0] for value in FLAGS]
    # A capture on cuda:0 leaves an op on cuda:1 on its eager path.
    flag, out = operands("cuda:1")
    with torch.cuda.graph(torch.cuda.CUDAGraph(), stream=torch.cuda.Stream("cuda:0")):
        torch.zeros(1, device="cuda:0").add_(1)
        assert GraphIf.open(out.device) is None
