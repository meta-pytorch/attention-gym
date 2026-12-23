"""Check the copy-engine block exchange against an all-gather reference on up to four GPUs."""

import os
import random
import time
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm_mem
import torch.multiprocessing as mp
import torch.utils.checkpoint

from attn_gym.distributed.selective_gather import (
    BlockExchangePlan,
    BlockLocation,
    CopyEngineBlockExchange,
    build_sliding_window_plan,
)
from attn_gym.testing.selective_gather import local_ranges

WORLD = min(torch.cuda.device_count(), 4)


def _one_peer_domain() -> bool:
    return WORLD >= 2 and all(
        torch.cuda.can_device_access_peer(i, j)
        for i in range(WORLD)
        for j in range(WORLD)
        if i != j
    )


multi_gpu = pytest.mark.skipif(not _one_peer_domain(), reason="needs two GPUs with peer access")
pytestmark = pytest.mark.xdist_group("two-gpu")

BLOCK_TOKENS = 3
BLOCKS_PER_RANK = 4
HEADS, K_DIM, V_DIM = 2, 8, 5
DTYPE = torch.bfloat16
LAYERS = 3


def _init(rank: int, store_path: str, symm_mem_backend: str | None = None) -> torch.device:
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    # A file store avoids racing other tests for a free TCP port.
    dist.init_process_group(
        "nccl", init_method=f"file://{store_path}", rank=rank, world_size=WORLD, device_id=device
    )
    # None keeps the default backend. FSDP's symmetric-memory communication selects NCCL for
    # the whole process.
    if symm_mem_backend is not None:
        symm_mem.set_backend(symm_mem_backend)
    return device


def _plan(name: str, rank: int, world: int) -> tuple[BlockExchangePlan, list[list[BlockLocation]]]:
    """This rank's plan and all ranks' layouts, independent of the plan's routing slots."""
    if name == "random":
        # Dense random reads: blocks reach several consumers, so the owner adds several
        # contributions per block.
        rng = random.Random(0)
        assembled_blocks = [
            [
                BlockLocation(owner, block)
                for owner in range(world)
                for block in range(BLOCKS_PER_RANK)
                if owner == consumer or rng.random() < 0.6
            ]
            for consumer in range(world)
        ]
        plan = BlockExchangePlan.from_assembled_blocks(
            assembled_blocks, rank=rank, blocks_per_rank=BLOCKS_PER_RANK, block_tokens=BLOCK_TOKENS
        )
        return plan, assembled_blocks

    # A window of n * BLOCK_TOKENS + 1 tokens reaches n blocks before each fragment.
    window_blocks = {"local": 0, "sliding": 2, "zigzag": 1, "zigzag-full-fragment": 2}[name]
    fragments = local_ranges(
        world * BLOCKS_PER_RANK * BLOCK_TOKENS, world, head_tail=name != "sliding"
    )
    plan, layouts = build_sliding_window_plan(
        fragments,
        rank=rank,
        block_tokens=BLOCK_TOKENS,
        sliding_window_size=window_blocks * BLOCK_TOKENS + 1,
    )
    locations = {}
    for owner, spans in enumerate(fragments):
        starts = (t for start, end in spans for t in range(start, end, BLOCK_TOKENS))
        for block, token in enumerate(starts):
            locations[token // BLOCK_TOKENS] = BlockLocation(owner, block)
    return plan, [[locations[b] for b in layout] for layout in layouts]


def _gather(tensor: torch.Tensor) -> list[torch.Tensor]:
    out = tensor.new_empty((WORLD, *tensor.shape))
    dist.all_gather_into_tensor(out, tensor.detach().contiguous())
    return list(out)


def _blocks(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.view(-1, BLOCK_TOKENS, *tensor.shape[1:])


def _reference_forward(parts, assembled_blocks, rank):
    """Gather only the valid prefix of each assembled tensor; padding is uninitialized."""
    outs = []
    for part in parts:
        gathered = [_blocks(t) for t in _gather(part)]
        blocks = [gathered[owner][block] for owner, block in assembled_blocks[rank]]
        outs.append(torch.cat(blocks))
    return outs


def _reference_backward(grads, assembled_blocks, rank):
    """Owned gradient, then each consumer's gradient in send-slot (consumer) order."""
    # Sum in float32 in consumer order, starting with the owner's contribution.
    readers = [rank] + [r for r in range(WORLD) if r != rank]
    result = []
    for grad in grads:
        gathered = [_blocks(t) for t in _gather(grad)]
        local = torch.zeros_like(gathered[rank][:BLOCKS_PER_RANK], dtype=torch.float32)
        for reader in readers:
            for i, (owner, block) in enumerate(assembled_blocks[reader]):
                if owner == rank:
                    local[block] += gathered[reader][i]
        result.append(local.to(DTYPE).flatten(0, 1))
    return result


def _inputs(seed: int, device: torch.device):
    gen = torch.Generator(device=device).manual_seed(100 * seed + dist.get_rank())
    tokens = BLOCK_TOKENS * BLOCKS_PER_RANK
    k = torch.randn((tokens, HEADS, K_DIM), device=device, generator=gen).to(DTYPE)
    v = torch.randn((tokens, HEADS, V_DIM), device=device, generator=gen).to(DTYPE)
    return k.requires_grad_(True), v.requires_grad_(True)


def _exchange(name: str, rank: int, device: torch.device, **kwargs):
    plan, layouts = _plan(name, rank, dist.get_world_size())
    exchange = CopyEngineBlockExchange(
        dist.group.WORLD,
        plan,
        k_token_shape=(HEADS, K_DIM),
        v_token_shape=(HEADS, V_DIM),
        dtype=DTYPE,
        device=device,
        **kwargs,
    )
    return exchange, layouts


def _apply(exchange, k, v, mode: str):
    if mode == "split":
        return exchange.assemble(k, v, *exchange.exchange(k, v))
    return exchange.exchange_and_assemble(k, v)


def _check(out, want):
    for got, ref in zip(out, want, strict=True):
        torch.testing.assert_close(got[: len(ref)], ref, rtol=0, atol=0)


def _check_remat(exchange, assembled_blocks, rank: int, device: torch.device) -> None:
    k, v = _inputs(0, device)
    valid_tokens = len(assembled_blocks[rank]) * BLOCK_TOKENS

    def loss(k, v, remote_k, remote_v):
        # Square saves its inputs for backward. Exclude unused assembly slots.
        out_k, out_v = exchange.assemble(k, v, remote_k, remote_v)
        return out_k[:valid_tokens].square().sum() + out_v[:valid_tokens].square().sum()

    with (
        patch.object(exchange, "exchange", wraps=exchange.exchange) as communicate,
        patch.object(exchange, "assemble", wraps=exchange.assemble) as assemble,
    ):
        remote = exchange.exchange(k, v)
        result = torch.utils.checkpoint.checkpoint(loss, k, v, *remote, use_reentrant=False)
        assert assemble.call_count == 1
        result.backward()
        assert assemble.call_count == 2
        communicate.assert_called_once()

    # Each consumer contributes 2*x to every block it read.
    for tensor in (k, v):
        for block, grad in enumerate(_blocks(tensor.grad)):
            readers = sum(BlockLocation(rank, block) in layout for layout in assembled_blocks)
            expected = _blocks(tensor.detach())[block] * (2 * readers)
            torch.testing.assert_close(grad, expected, rtol=0, atol=0)


def _training_order_worker(
    rank: int, store_path: str, mode: str, symm_mem_backend: str | None
) -> None:
    device = _init(rank, store_path, symm_mem_backend)
    try:
        for name in ("local", "sliding", "zigzag", "zigzag-full-fragment", "random"):
            exchange, assembled_blocks = _exchange(name, rank, device)
            if mode == "split" and name == "sliding":
                _check_remat(exchange, assembled_blocks, rank, device)
            # Every layer's forward, then every backward in reverse. Layers share the landing
            # zones, so each write must wait until its reader freed them. Rank 1 reads slowly.
            # References first: no collective may resynchronize the ranks between calls.
            layers = [_inputs(seed, device) for seed in range(LAYERS)]
            gen = torch.Generator(device=device).manual_seed(rank)
            refs = [_reference_forward(pair, assembled_blocks, rank) for pair in layers]
            outs = []
            for k, v in layers:
                outs.append(_apply(exchange, k, v, mode))
                if rank == 1:
                    torch.cuda._sleep(20_000_000)
            grads = [
                [torch.randn(t.shape, device=device, generator=gen).to(DTYPE) for t in pair]
                for pair in outs
            ]
            for out, grad in zip(reversed(outs), reversed(grads), strict=True):
                torch.autograd.backward(out, grad)
                if rank == 2:
                    torch.cuda._sleep(20_000_000)
            for out, want in zip(outs, refs, strict=True):
                _check(out, want)
            for (k, v), grad in zip(layers, grads, strict=True):
                want = _reference_backward(grad, assembled_blocks, rank)
                torch.testing.assert_close((k.grad, v.grad), want, rtol=0, atol=0)
        dist.barrier()
    finally:
        dist.destroy_process_group()


def _graph_worker(rank: int, store_path: str, mode: str, symm_mem_backend: str | None) -> None:
    device = _init(rank, store_path, symm_mem_backend)
    try:
        exchange, assembled_blocks = _exchange("zigzag", rank, device)
        inputs = _inputs(0, device)
        with torch.no_grad():
            grads = [torch.zeros_like(t) for t in _apply(exchange, *inputs, mode)]

        def step():
            out = _apply(exchange, *inputs, mode)
            return out, torch.autograd.grad(out, inputs, grads)

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(2):
                step()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            out, actual_grads = step()
        gen = torch.Generator(device=device).manual_seed(rank)
        for seed in (1, 2, 3):
            with torch.no_grad():
                for dst, src in zip(inputs, _inputs(seed, device), strict=True):
                    dst.copy_(src)
                for grad in grads:
                    grad.copy_(torch.randn(grad.shape, device=device, generator=gen))
            graph.replay()
            _check(out, _reference_forward(inputs, assembled_blocks, rank))
            want = _reference_backward(grads, assembled_blocks, rank)
            torch.testing.assert_close(actual_grads, want, rtol=0, atol=0)
        graph.reset()
        dist.barrier()
    finally:
        dist.destroy_process_group()


@multi_gpu
@pytest.mark.parametrize("symm_mem_backend", [None, "NCCL"], ids=["default", "nccl"])
@pytest.mark.parametrize("mode", ["fused", "split"])
@pytest.mark.parametrize(
    "worker", [_training_order_worker, _graph_worker], ids=["training-order", "cuda-graph"]
)
def test_copy_engine_block_exchange_matches_reference(
    worker, mode: str, symm_mem_backend: str | None, tmp_path: Path
) -> None:
    _spawn(worker, str(tmp_path / "store"), mode, symm_mem_backend, seconds=300)


def _device_worker(rank: int, store_path: str) -> None:
    device = _init(rank, store_path)
    try:
        exchange, layouts = _exchange("sliding", rank, device)
        other = (rank + 1) % WORLD
        # Initialize the other device before delaying the producer.
        torch.cuda.current_stream(other)
        results = []
        with torch.cuda.stream(torch.cuda.Stream(device)):
            for seed, mode in enumerate(("fused", "split")):
                k, v = _inputs(seed, device)
                want = _reference_forward((k, v), layouts, rank)
                # Without a wait on this producer stream, peers read the zeros instead.
                inputs = [torch.zeros_like(t) for t in (k, v)]
                torch.cuda.synchronize(device)
                dist.barrier()
                torch.cuda._sleep(50_000_000)
                for dst, src in zip(inputs, (k, v), strict=True):
                    dst.copy_(src)
                with torch.cuda.device(other):
                    out = _apply(exchange, *inputs, mode)
                    grads = [torch.full_like(t, rank + 1) for t in out]
                    torch.autograd.backward(out, grads)
                    current = torch.cuda.current_device()
                expected_grads = _reference_backward(grads, layouts, rank)
                results.append((current, out, want, (k.grad, v.grad), expected_grads))
            # Finish all collectives before a rank-local failure can strand a peer.
            dist.barrier()
            for current, out, want, actual_grads, expected_grads in results:
                assert current == other
                _check(out, want)
                torch.testing.assert_close(actual_grads, expected_grads, rtol=0, atol=0)
    finally:
        dist.destroy_process_group()


@multi_gpu
def test_exchange_uses_configured_device(tmp_path: Path) -> None:
    _spawn(_device_worker, str(tmp_path / "store"), seconds=120)


def _desync_worker(rank: int, store_path: str, log_dir: str) -> None:
    """Rank 1 exchanges while the others never do: it must trap after the timeout, not hang."""
    device = _init(rank, store_path)
    exchange, _ = _exchange("sliding", rank, device, timeout_ms=1000)
    dist.barrier()
    done = Path(log_dir) / "rank1.done"
    if rank != 1:
        # Stay alive, and out of the exchange, until rank 1 has timed out or the test gives up.
        deadline = time.monotonic() + 120
        while not done.exists() and time.monotonic() < deadline:
            time.sleep(0.1)
        os._exit(0)
    # The kernel reports through device printf, which writes to this process's fd 1.
    os.dup2(os.open(Path(log_dir) / "rank1.log", os.O_WRONLY | os.O_CREAT), 1)
    k, v = _inputs(0, device)
    start = time.monotonic()
    try:
        exchange.exchange_and_assemble(k, v)
        torch.cuda.synchronize()
    except RuntimeError:
        code = 0 if 1 <= time.monotonic() - start < 60 else 2
    else:
        code = 3  # the barrier returned although the other ranks never joined
    done.touch()
    os._exit(code)


@multi_gpu
def test_desynced_ranks_trap_instead_of_hanging(tmp_path: Path) -> None:
    _spawn(_desync_worker, str(tmp_path / "store"), str(tmp_path), seconds=120)
    message = (tmp_path / "rank1.log").read_text()
    assert "SymmetricMemory::barrier: rank 1 failed" in message


def _spawn(worker, *args, seconds: int) -> None:
    """Run ``worker`` on every rank, and kill them all if they do not finish in time."""
    context = mp.spawn(worker, args=args, nprocs=WORLD, join=False)
    deadline = time.monotonic() + seconds
    try:
        while not context.join(timeout=max(0.0, deadline - time.monotonic())):
            assert time.monotonic() < deadline, f"spawned ranks did not finish within {seconds} s"
    finally:
        for process in context.processes:
            if process.is_alive():
                process.kill()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("mode", ["fused", "split"])
def test_fake_process_group_runs_local_work(mode: str) -> None:
    """Under a fake process group, local blocks still land and backward runs."""
    from torch.testing._internal.distributed.fake_pg import FakeStore

    rank, world_size = 1, 4
    dist.init_process_group("fake", rank=rank, world_size=world_size, store=FakeStore())
    try:
        exchange, _ = _exchange("zigzag", rank, torch.device("cuda"))
        k, v = _inputs(0, torch.device("cuda"))
        with pytest.raises(ValueError, match="device"):
            _apply(exchange, k.cpu(), v, mode)
        with pytest.raises(ValueError, match="device"):
            _apply(exchange, k, v.cpu(), mode)
        remote_k, remote_v = exchange.exchange(k, v)
        with pytest.raises(ValueError, match="device"):
            exchange.assemble(k, v, remote_k, remote_v.cpu())
        # A single received block could otherwise broadcast across a longer copy run.
        with pytest.raises(ValueError, match="Expected K"):
            exchange.assemble(k, v, remote_k[:BLOCK_TOKENS], remote_v[:BLOCK_TOKENS])
        out = _apply(exchange, k, v, mode)
        for got, local in zip(out, (k, v), strict=True):
            got_blocks = _blocks(got)
            for block, destination in enumerate(exchange.plan.local_destination_blocks):
                torch.testing.assert_close(
                    got_blocks[destination], _blocks(local)[block], rtol=0, atol=0
                )
        grads = [torch.ones_like(t, requires_grad=True) for t in out]
        dk, dv = torch.autograd.grad(out, (k, v), grads, create_graph=True)
        assert dk.isfinite().all() and dv.isfinite().all()
        with pytest.raises(RuntimeError, match="once_differentiable"):
            (dk.sum() + dv.sum()).backward()
    finally:
        dist.destroy_process_group()
