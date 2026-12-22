"""Offline PTX checks and a two-GPU exchange: warp 0 computes while warp 1 communicates."""

import shutil
import subprocess
import time
from collections.abc import Callable
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

pytest.importorskip("cutlass.cute")

import cutlass
from cuda.bindings import driver as cuda
from cutlass import cute
from kernel_ptx import compile_ptx

from attn_gym._backends.arch import cuda_runs_sm100_kernels, cutedsl_targets_rubin
from attn_gym.warpdrive import (
    Barriers,
    Consumer,
    Local,
    Producer,
    ProtocolError,
    Ring,
    SmemPlan,
    SysRing,
    Threads,
    WarpSpecialized,
    ptx_check,
    role,
)
from attn_gym.warpdrive.cache import compile_tvm_ffi, get_compile_target, jit_cache, make_fake_compact_tensor


class _Exchange(WarpSpecialized):
    """Send one tile per step and receive the peer's tile on a second directed link."""

    def __init__(self, link: SysRing, arch="sm_100a", misuse=None):
        self.arch = arch
        self.misuse = misuse
        self.link = link
        self.smem_plan = SmemPlan()
        fence = ("smem_async",) if link.payload == "bulk" else ()
        self.src = Ring(2, Threads, Threads, buffer=self.smem_plan.buffer("src", cutlass.Int32), commit_fence=fence)
        self.dst = Ring(2, Threads, Threads, buffer=self.smem_plan.buffer("dst", cutlass.Int32), release_fence=fence)
        self.done = Barriers(1, counts=1)

    @role(warps=0)
    @cute.jit
    def compute(self, ctx, me: Local, src: Producer, dst: Consumer):
        # Stage the next send while the comm warp exchanges the previous tile.
        for i in cutlass.range(ctx.n + 1, unroll=1):
            if i < ctx.n:
                with src.produce() as h:
                    h.data[me.tid] = ctx.data[i * 32 + me.tid] * 3 + 7
            if i > 0:
                with dst.consume() as r:
                    ctx.data[(i - 1) * 32 + me.tid] = r.data[me.tid] + 1
        return src, dst

    @role(warps=1)
    @cute.jit
    def comm(self, ctx, me: Local, src: Consumer, dst: Producer, done: Barriers):
        for _ in cutlass.range(ctx.n, unroll=1):
            with src.consume() as h:
                if me.tid == 0:
                    tx = self.link.producer(ctx.send, ctx.free, ctx.peer_ready)
                    send = tx.acquire()
                    if cutlass.const_expr(self.misuse == "wrong_side"):
                        send.release(h.data.iterator)
                    send.commit(h.data.iterator)
                    if cutlass.const_expr(self.misuse == "double_commit"):
                        send.commit(h.data.iterator)
            with dst.produce() as r:
                if me.tid == 0:
                    bar = None if cutlass.const_expr(self.misuse == "no_barrier") else done
                    rx = self.link.consumer(ctx.recv, ctx.ready, ctx.peer_free, barrier=bar)
                    rx.wait().release(r.data.iterator)
        return src, dst

    @cute.kernel
    def kernel(self, send, free, peer_ready, recv, ready, peer_free, data, n: cutlass.Int32):
        layout = cute.make_layout((32, 2))
        self.begin_roles(layouts={"src": layout, "dst": layout})
        self.run_roles(
            SimpleNamespace(
                send=send, free=free, peer_ready=peer_ready, recv=recv, ready=ready, peer_free=peer_free, data=data, n=n
            )
        )

    @cute.jit
    def __call__(self, send, free, peer_ready, recv, ready, peer_free, data, n: cutlass.Int32, stream: cuda.CUstream):
        self.kernel(send, free, peer_ready, recv, ready, peer_free, data, n).launch(
            **self.launch_config(grid=(1, 1, 1)), stream=stream
        )


@jit_cache
def _compile_exchange(op):
    def link():
        depth = op.link.depth
        return (
            make_fake_compact_tensor(
                cutlass.Float32 if op.misuse == "dtype" else cutlass.Int32,
                (32 * depth,),
                assumed_align=4 if op.misuse == "alignment" else 16,
            ),
            make_fake_compact_tensor(cutlass.Int64, (depth if op.misuse == "shape" else depth + 1,), assumed_align=8),
            make_fake_compact_tensor(cutlass.Int64, (depth,), assumed_align=8),
        )

    data = make_fake_compact_tensor(cutlass.Int32, (cute.sym_int(),), assumed_align=4)
    return compile_tvm_ffi(op, *link(), *link(), data, cutlass.Int32(1), gpu_arch=op.arch, name="sys_exchange")


@pytest.mark.parametrize("payload", ["bulk", "generic"])
@pytest.mark.parametrize("aliased", [True, False])
@pytest.mark.parametrize("arch", ["sm_100a", "sm_103a", "sm_107a"])
def test_exchange(tmp_path, payload, aliased, arch):
    if arch == "sm_107a" and not cutedsl_targets_rubin():
        pytest.skip("SM107 requires CuTeDSL 4.8+")
    # Raw tensor ABI only: PyTorch rendezvous cannot guarantee identical virtual addresses.
    link = SysRing(
        2 if aliased else 1, 128, payload=payload, aliased=aliased, timeout_ns=600_000_000_000 if aliased else 0
    )
    ptx = compile_ptx(tmp_path, _compile_exchange, _Exchange(link, arch))
    assert f".target {arch}" in ptx
    if ptxas := shutil.which("ptxas"):
        args = ["--gpu-name", arch, next(tmp_path.glob("*.ptx")), "-o", tmp_path / "toy.cubin"]
        result = subprocess.run([ptxas, *args], check=False, capture_output=True, text=True)
        if result.returncode and (
            "Unsupported .version" in result.stderr or "not defined for option 'gpu-name'" in result.stderr
        ):
            # CUDA 13.3 on PATH knows neither SM107 nor NVVM 13.4's PTX version. Keep both unchanged.
            from triton.backends.nvidia.compiler import get_ptxas

            subprocess.run([get_ptxas(int(arch[3:-1])).path, *args], check=True)
        else:
            assert result.returncode == 0, result.stderr
    assert ptx_check.check_bulk_copies(ptx) == []
    assert ptx_check.check_sys_comm(ptx, aliased=aliased) == []
    assert ptx.count("ld.acquire.sys.global.u64") == ptx.count("st.release.sys.global.u64") == 2
    assert ptx.count("fence.proxy.alias.acquire.sys;") == ptx.count("fence.proxy.alias.release.sys;") == 2 * aliased
    assert ("%globaltimer" in ptx) == ("trap;" in ptx) == aliased
    # The extra local word, not a by-value kernel argument, carries each end across replays.
    assert ptx.count("ld.global.b64") == ptx.count("st.global.b64") == 2
    if payload == "generic":
        assert "ld.global.u32" in ptx and "st.global.u32" in ptx
        assert "cp.async.bulk" not in ptx
    else:
        assert "cp.async.bulk.wait_group 0;" in ptx and "@!done bra retry;" in ptx
        assert ptx.count("fence.proxy.async.global;") == 2

    def detect(old: str, new: str, rule: str) -> None:
        mutant = ptx.replace(old, new, 1)
        assert mutant != ptx
        findings = ptx_check.check_sys_comm(mutant, aliased=aliased)
        assert rule in {f.rule for f in findings}, findings

    detect("st.release.sys", "st.release.gpu", "sys-scope")
    detect("ld.acquire.sys", "ld.relaxed.sys", "sys-pattern")
    if aliased:
        detect("fence.proxy.alias.release.sys;", "", "sys-alias")
        detect("fence.proxy.alias.acquire.sys;", "", "sys-alias")
    if payload == "bulk":
        detect("wait_group 0;", "wait_group.read 0;", "sys-drain")
        detect("@!done bra retry;", "", "sys-drain")
        detect("fence.proxy.async.global;", "", "sys-proxy")
        # A system fence completes the relaxed pattern but cannot retroactively bridge it.
        relaxed = ptx.replace("ld.acquire.sys", "ld.relaxed.sys")
        proxy = "fence.proxy.async.global;"
        early = relaxed.replace(proxy, proxy + "\nfence.acq_rel.sys;")
        late = relaxed.replace(proxy, "fence.acq_rel.sys;\n" + proxy)
        assert {f.rule for f in ptx_check.check_sys_comm(early, aliased=aliased)} == {"sys-proxy"}
        assert not ptx_check.check_sys_comm(late, aliased=aliased)


@pytest.mark.parametrize(
    "misuse, error, message",
    [
        ("shape", ValueError, "compact.*Int64"),
        ("dtype", ValueError, "compact.*Int32"),
        ("alignment", ValueError, "16-byte aligned global slots"),
        ("no_barrier", ValueError, "one-arrival SMEM barrier"),
        ("double_commit", ProtocolError, "exactly once"),
        ("wrong_side", ProtocolError, "exactly once"),
    ],
)
def test_rejects_invalid_exchange(misuse, error, message):
    with pytest.raises(error, match=message):
        _compile_exchange.__wrapped__(_Exchange(SysRing(2, 128, payload="bulk"), misuse=misuse))


@pytest.fixture
def handle():
    # CPU backing for the three rendezvous views; no distributed initialization.
    buffers = torch.zeros((2, 12), dtype=torch.int32)
    pads = torch.zeros((2, 4), dtype=torch.int64)
    return SimpleNamespace(
        rank=0,
        world_size=2,
        offset=0,
        buffer_size=48,
        signal_pad_size=32,
        get_buffer=lambda rank, shape, dtype: buffers[rank].view(dtype).view(shape),
        get_signal_pad=lambda rank, shape, dtype: pads[rank].view(dtype)[: shape[0]],
    )


def test_bind_requires_alias_fences(handle):
    with pytest.raises(ValueError, match="aliased=True"):
        SysRing(3, 16, aliased=False).bind(handle, 1, sender=True)


def test_bind_rejects_split_pool(handle):
    handle.offset = 16
    with pytest.raises(ValueError, match="offset"):
        SysRing(3, 16).bind(handle, 1, sender=True)


def test_private_pad_binding(handle):
    ring = SysRing(3, 16)
    send, free, peer_ready = ring.bind(handle, 1, sender=True)
    handle.rank = 1
    recv, ready, peer_free = ring.bind(handle, 0, sender=False)
    send[4] = 11
    peer_ready[1] = 5
    peer_free[2] = 6
    free[-1], ready[-1] = 8, 7
    assert recv[4] == 11
    assert free.tolist() == [0, 0, 6, 8] and ready.tolist() == [0, 5, 0, 7]
    assert len(peer_ready) == len(peer_free) == ring.depth
    # Rebinding preserves credit. Reusing the block for a new stream resets only this end.
    ring.bind(handle, 0, sender=False)
    assert ready.tolist() == [0, 5, 0, 7]
    ring.bind(handle, 0, sender=False, reset_pad=True)
    assert ready.tolist() == [0, 0, 0, 0] and free.tolist() == [0, 0, 6, 8]
    assert recv[4] == 11
    handle.signal_pad_size -= 8
    with pytest.raises(ValueError, match="signal pad"):
        ring.bind(handle, 0, sender=False)
    handle.signal_pad_size += 8
    handle.buffer_size -= 4
    with pytest.raises(ValueError, match="buffer"):
        ring.bind(handle, 0, sender=False)


def test_configuration(monkeypatch):
    monkeypatch.setenv("ATTN_GYM_SYMM_TIMEOUT_MS", "7")
    ring = SysRing(1, 4)
    assert ring.aliased and ring.timeout_ns == 7_000_000
    with pytest.raises(ValueError, match="depth"):
        SysRing(0, 16)
    with pytest.raises(ValueError, match="multiple of 16"):
        SysRing(1, 4, payload="bulk")
    with pytest.raises(ValueError, match="timeout_ns"):
        SysRing(1, 16, timeout_ns=-1)


_LinkViews = tuple[torch.Tensor, torch.Tensor, torch.Tensor]


def _watchdog(rank: int, store: "dist.Store", launch: Callable[[], None]) -> None:
    # Prove this exact kernel completes when both ranks participate, then skip the second READY.
    launch()
    torch.cuda.synchronize()
    dist.barrier()
    if rank == 0:
        store.wait(["done"], timedelta(seconds=10))  # keep the mapping alive
        return
    start = time.monotonic()
    try:
        launch()
        torch.cuda.synchronize()
    except torch.AcceleratorError as exc:
        elapsed = time.monotonic() - start
        # PTX trap reports cudaErrorLaunchFailure (719) on GB200.
        assert "cudaErrorLaunchFailure" in str(exc) or "cudaErrorIllegalInstruction" in str(exc)
        assert 0.09 <= elapsed < 5
        print(f"SysRing watchdog after {elapsed:.3f} s: {str(exc).splitlines()[0]}", flush=True)
        raise RuntimeError("SysRing watchdog trapped") from exc
    finally:
        store.set("done", "1")
    raise AssertionError("wait returned without a peer signal")


def _check_exchange(
    rank: int, link: SysRing, tx: _LinkViews, rx: _LinkViews, n: int, replays: int, gen: torch.Generator
) -> None:
    data = torch.empty(32 * n, dtype=torch.int32, device="cuda")
    kernel = _compile_exchange(_Exchange(link, get_compile_target().gpu_arch))
    graph = torch.cuda.CUDAGraph()
    for step in range(replays + 1):
        # Both ranks generate the same two rows on CPU even on unlike GPUs. Send one
        # and check the peer's transformed row without a reference collective.
        inputs = torch.randint(-(1 << 29), 1 << 29, (2, 32 * n), generator=gen, dtype=data.dtype).to(data.device)
        data.copy_(inputs[rank])
        if step == 0:
            kernel(*tx, *rx, data, n)
        else:
            if step == 1:
                with torch.cuda.graph(graph):
                    kernel(*tx, *rx, data, n)
            graph.replay()
        case = f"{link=} {n=} {step=} {rank=}"
        torch.testing.assert_close(
            data, inputs[1 - rank] * 3 + 8, rtol=0, atol=0, msg=lambda msg, case=case: f"{case}: {msg}"
        )
        assert tx[1][-1].item() == rx[1][-1].item() == (step + 1) * n, case
    graph.reset()
    dist.barrier()  # both kernels must finish before either rank resets its pad


def _exchange_worker(rank: int, store_path: str, watchdog: bool) -> None:
    import torch.distributed._symmetric_memory as symm_mem

    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    store = dist.FileStore(store_path, 2)
    # A trap poisons the CUDA context. Keep NCCL's watchdog and GPU teardown out of that subprocess.
    if watchdog:
        dist.init_process_group("gloo", store=store, rank=rank, world_size=2)
    else:
        dist.init_process_group("nccl", store=store, rank=rank, world_size=2, device_id=device)
    try:
        # Handle i is the private stream from rank i. Retain both allocations across rebindings.
        buffers = [symm_mem.empty(4 * 32, dtype=torch.int32, device=device) for _ in range(2)]
        handles = [symm_mem.rendezvous(buf, dist.group.WORLD.group_name) for buf in buffers]
        peer = 1 - rank

        def bind(link: SysRing) -> tuple[_LinkViews, _LinkViews]:
            tx = link.bind(handles[rank], peer, sender=True, reset_pad=True)
            rx = link.bind(handles[peer], peer, sender=False, reset_pad=True)
            for pad in (tx[1], rx[1]):
                assert pad.tolist() == [0] * (link.depth + 1)
            dist.barrier()
            return tx, rx

        if watchdog:
            link = SysRing(1, 128, timeout_ns=100_000_000)
            kernel = _compile_exchange(_Exchange(link, get_compile_target().gpu_arch))
            tx, rx = bind(link)
            data = torch.zeros(32, dtype=torch.int32, device=device)
            # Load the module on both devices before starting the short deadline.
            kernel(*tx, *rx, data, 0)
            torch.cuda.synchronize()
            dist.barrier()
            _watchdog(rank, store, lambda: kernel(*tx, *rx, data, 1))
            return

        gen = torch.Generator().manual_seed(123)
        for payload in ("generic", "bulk"):
            for depth in (1, 2, 4):
                link = SysRing(depth, 128, payload=payload, timeout_ns=5_000_000_000)
                # Odd trips move the starting slot between replays. Then reset the same
                # nonzero pads and stress every slot for 10,000 wraps in a single launch.
                _check_exchange(rank, link, *bind(link), 257, 3, gen)
                _check_exchange(rank, link, *bind(link), 10_000 * depth, 0, gen)
    finally:
        dist.destroy_process_group()


@pytest.mark.xdist_group("two-gpu")
@pytest.mark.parametrize("watchdog", [False, True], ids=["wraps-and-replay", "watchdog"])
def test_peer_exchange(tmp_path: Path, watchdog: bool) -> None:
    if torch.cuda.device_count() < 2 or not dist.is_available() or not dist.is_nccl_available():
        pytest.skip("requires two CUDA devices and NCCL")
    if watchdog and not dist.is_gloo_available():
        pytest.skip("requires Gloo to isolate the CUDA trap")
    symm_mem = pytest.importorskip("torch.distributed._symmetric_memory")
    for i in range(2):
        if not cuda_runs_sm100_kernels(i) or not torch.cuda.can_device_access_peer(i, 1 - i):
            pytest.skip("requires two SM100-family GPUs with bidirectional peer access")
        if symm_mem.get_backend(torch.device("cuda", i)) is None:
            pytest.skip("no CUDA symmetric memory backend")
    context = mp.spawn(_exchange_worker, args=(str(tmp_path / "store"), watchdog), nprocs=2, join=False)
    deadline = time.monotonic() + 60
    try:
        while not context.join(timeout=max(0, deadline - time.monotonic())):
            assert time.monotonic() < deadline, "SysRing workers did not finish"
    except mp.ProcessRaisedException as exc:
        if not watchdog:
            raise
        assert exc.error_index == 1 and context.processes[1].exitcode != 0
        assert "RuntimeError: SysRing watchdog trapped" in str(exc), str(exc)
    else:
        assert not watchdog, "expected the waiting rank to trap"
    finally:
        for process in context.processes:
            if process.is_alive():
                process.kill()
                process.join()
