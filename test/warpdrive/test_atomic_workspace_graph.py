import pytest
import torch

pytest.importorskip("cutlass.cute")

from attn_gym.warpdrive import AtomicPersistent, WorkStream


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_atomic_graph_has_its_own_zero_seed():
    work = WorkStream(schedule=AtomicPersistent())
    stream = torch.cuda.Stream()
    graph_a, graph_b = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
    observed = torch.empty(2, dtype=torch.int32, device="cuda")
    with torch.cuda.graph(graph_a, stream=stream):
        workspace_a, _ = work.launch_args("cuda")
    with torch.cuda.graph(graph_b, stream=stream):
        workspace_b, _ = work.launch_args("cuda")
        observed.copy_(workspace_b[:2])  # observe the counters without running the scheduler

    # A's captured zero-fill has never run. Poison both buffers so neither fresh allocator
    # contents nor accidentally sharing A's counters can satisfy B's zero-seed contract.
    workspace_b.fill_(-1)
    workspace_a.fill_(0x5EED)
    graph_b.replay()
    assert observed.tolist() == [0, 0]
    assert workspace_a[:2].tolist() == [0x5EED, 0x5EED]
