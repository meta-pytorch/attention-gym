"""A CUDA-graph IF node whose condition a kernel sets on the device.

Under stream capture, a producer kernel decides on the device whether a guarded region runs, and
the graph skips the region's launches when it does not. Built on public CUDA runtime calls
(``cuda.bindings``) against whatever graph the device's current stream is capturing into::

    cond = GraphIf.open(device)  # None outside capture
    launch_producer(..., cond_handle=cond.handle if cond else 0)  # sets the condition on the device
    if cond:
        cond.fork()  # the IF node will depend on the producer, the stream's tail
    launch_more()  # runs beside the IF node
    with graph_if_body(cond):  # runs inline outside capture
        launch_guarded()  # kernels only: no allocation

Under capture, ``with cond:`` around the producer through the body keeps an error raised before
``fork`` from being hidden by the capture failing on the unused handle.

The producer must set the condition with ``attn_gym.warpdrive.primitives.graph_cond.set_graph_conditional``
on every launch; the handle has no per-launch default. The body depends only on
the producer, so it may read only what the producer and earlier work wrote. Work captured on the
stream after the body depends on both the body and everything captured between ``fork`` and the
body.
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterator
from typing import TYPE_CHECKING

import torch
from cuda.bindings import runtime as rt

if TYPE_CHECKING:
    from typing_extensions import Self

_ACTIVE = rt.cudaStreamCaptureStatus.cudaStreamCaptureStatusActive
_KERNEL = rt.cudaGraphNodeType.cudaGraphNodeTypeKernel
# Body streams not capturing a body, per device index. torch.cuda.Stream() hands out a pool of
# 32 streams per device round robin, so a pooled stream can be the very stream being captured;
# these come from the runtime instead and live for the process (one per device and nesting depth).
_IDLE_BODY_STREAMS: dict[int, list[torch.cuda.ExternalStream]] = {}


def _check(result: tuple):
    err, *values = result
    if err != rt.cudaError_t.cudaSuccess:
        raise RuntimeError(f"CUDA graph IF: {err!r}")
    return values[0] if len(values) == 1 else values


def _raw(stream: torch.cuda.Stream) -> rt.cudaStream_t:
    return rt.cudaStream_t(stream.cuda_stream)


def _capture(stream: torch.cuda.Stream) -> tuple[rt.cudaGraph_t, list[rt.cudaGraphNode_t]] | None:
    """The graph ``stream`` is capturing into and the nodes its next launch would depend on."""
    status, _, graph, tail, _, count = _check(rt.cudaStreamGetCaptureInfo(_raw(stream)))
    return (graph, list(tail[:count])) if status == _ACTIVE else None


def is_capturing(device: torch.device) -> bool:
    """Whether ``device``'s current stream is capturing, so ``GraphIf.open(device)`` returns a node."""
    return _capture(torch.cuda.current_stream(device)) is not None


@contextlib.contextmanager
def _body_stream(device: torch.device) -> Iterator[torch.cuda.ExternalStream]:
    idle = _IDLE_BODY_STREAMS.setdefault(device.index, [])
    if idle:
        stream = idle.pop()
    else:
        with torch.cuda.device(device):
            raw = _check(rt.cudaStreamCreateWithFlags(rt.cudaStreamNonBlocking))
        stream = torch.cuda.ExternalStream(int(raw), device=device)
    try:
        yield stream
    finally:
        idle.append(stream)


class GraphIf:
    """One IF node in the graph being captured. Call ``open``, launch the producer, then call
    ``fork`` and ``body`` once each. A handle that never gets its node fails the capture, so
    every ``open`` needs its ``fork``; as a context manager it adds the node itself when an error
    leaves the block before ``fork``."""

    def __init__(self, stream: torch.cuda.Stream, graph: rt.cudaGraph_t, tail: list[rt.cudaGraphNode_t]):
        self._stream, self._graph = stream, graph
        self._tail_at_open = {int(node) for node in tail}
        self._node: rt.cudaGraphNode_t | None = None
        self._body: rt.cudaGraph_t | None = None
        # The condition's handle, for the producer's set_graph_conditional.
        self.handle = int(_check(rt.cudaGraphConditionalHandleCreate(graph, 0, 0)))

    @classmethod
    def open(cls, device: torch.device) -> GraphIf | None:
        """An IF node in the graph ``device``'s current stream is capturing into, or None when that
        stream is not capturing (another device's capture does not count)."""
        stream = torch.cuda.current_stream(device)
        capture = _capture(stream)
        return None if capture is None else cls(stream, *capture)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        # The handle needs its node, or ending the capture fails with an error that hides this one.
        capture = None if exc_type is None or self._node is not None else _capture(self._stream)
        if capture is not None:
            with contextlib.suppress(RuntimeError):
                self._add_node(capture[1])

    def fork(self) -> None:
        """Add the IF node, depending on the producer: the kernel the stream captured last, so call
        this right after the producer's launch. Nothing may follow it, not even an allocation's
        fill. The check only rejects a tail that predates ``open`` or is not a kernel: it cannot
        tell another kernel from the producer."""
        if self._node is not None:
            raise RuntimeError("GraphIf.fork runs once")
        _, tail = _capture(self._stream)
        problem = None
        if len(tail) != 1 or int(tail[0]) in self._tail_at_open:
            problem = "needs the producer, launched since open, alone at the stream's tail"
        elif (kind := _check(rt.cudaGraphNodeGetType(tail[0]))) != _KERNEL:
            problem = f"found a {kind.name} at the stream's tail, not the producer kernel"
        # Even a rejected fork adds the node: an unused handle would fail the capture with an
        # error that hides this one.
        body = self._add_node(tail)
        if problem is not None:
            raise RuntimeError(f"GraphIf.fork {problem}")
        self._body = body

    def _add_node(self, tail: list[rt.cudaGraphNode_t]) -> rt.cudaGraph_t:
        """Add the IF node after ``tail``; returns its body graph."""
        params = rt.cudaGraphNodeParams()
        params.type = rt.cudaGraphNodeType.cudaGraphNodeTypeConditional
        params.conditional.handle = self.handle
        params.conditional.type = rt.cudaGraphConditionalNodeType.cudaGraphCondTypeIf
        params.conditional.size = 1
        self._node = _check(rt.cudaGraphAddNode(self._graph, tail, None, len(tail), params))
        return params.conditional.phGraph_out[0]

    @contextlib.contextmanager
    def body(self) -> Iterator[None]:
        """Capture the guarded launches. They must not allocate: memory allocated here comes from
        outside the graph's pool, which replays would race, so this raises if they do. The check
        compares the device-wide allocation count, so it assumes no other thread allocates on the
        device during the capture; one that does raises this error spuriously."""
        if self._body is None:
            raise RuntimeError("GraphIf.body runs once, after a successful fork")
        body, self._body = self._body, None
        device = self._stream.device
        allocations = torch.cuda.memory_stats(device)["allocation.all.allocated"]
        with _body_stream(device) as side:
            mode = rt.cudaStreamCaptureMode.cudaStreamCaptureModeThreadLocal
            _check(rt.cudaStreamBeginCaptureToGraph(_raw(side), body, None, None, 0, mode))
            try:
                with torch.cuda.stream(side):
                    yield
            finally:
                _check(rt.cudaStreamEndCapture(_raw(side)))
                # Later launches on the stream wait for the node as well as for its current tail.
                add = rt.cudaStreamUpdateCaptureDependenciesFlags.cudaStreamAddCaptureDependencies
                _check(rt.cudaStreamUpdateCaptureDependencies(_raw(self._stream), [self._node], None, 1, add))
        if torch.cuda.memory_stats(device)["allocation.all.allocated"] != allocations:
            raise RuntimeError("a graph IF body allocated: its memory is outside the graph's pool")


def graph_if_body(cond: GraphIf | None) -> contextlib.AbstractContextManager[None]:
    """``cond.body()``, or run the region inline when ``GraphIf.open`` returned None."""
    return contextlib.nullcontext() if cond is None else cond.body()
