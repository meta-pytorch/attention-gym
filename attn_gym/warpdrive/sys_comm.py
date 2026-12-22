"""One directed symmetric-memory stream, independent of the local Ring barrier arena.

One stable lane per end polls its local pad, transfers one tile and signals its peer.
Use the same lane for the whole handle: bulk groups are per thread. Other lanes must
fence their own generic SMEM accesses before handing stages to the async proxy.
See formal/warpdrive/SysCommDesign.md for the cross-GPU ordering and progress assumptions;
this raw protocol is not covered by Warpdrive's managed-channel liveness checks.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

from cutlass import Int32, Int64, cute
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import dsl_user_op

from attn_gym.warpdrive.protocol import ProtocolError

if TYPE_CHECKING:
    import torch
    from torch._C._distributed_c10d import _SymmetricMemory


def _check_timeout(timeout_ns: int) -> None:
    if type(timeout_ns) is not int or not 0 <= timeout_ns < 2**64:
        raise ValueError("timeout_ns must fit in an unsigned 64-bit word (0 disables); check ATTN_GYM_SYMM_TIMEOUT_MS")


def _asm(code: str, *args: Int32 | Int64, loc, ip) -> None:
    # The compiler cannot see the pointed-to memory, including the shared stage.
    llvm.inline_asm(
        None,
        [arg.ir_value(loc=loc, ip=ip) for arg in args],
        code,
        ",".join([*("l" if arg.width == 64 else "r" for arg in args), "~{memory}"]),
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


def _signal_address(ptr: cute.Pointer, aliased: bool) -> Int64:
    if type(aliased) is not bool:
        raise TypeError("aliased must be a boolean")
    if ptr.memspace != cute.AddressSpace.gmem or ptr.alignment % 8:
        raise ValueError("a system signal needs an 8-byte aligned global pointer")
    return ptr.toint()


@dsl_user_op
def sys_signal_release(
    ptr: cute.Pointer, epoch: int | Int64, *, aliased: bool = True, fenced: bool = False, loc=None, ip=None
) -> None:
    """Publish a naturally aligned peer signal. Directional alias fences require PTX 9.4+."""
    if type(fenced) is not bool:
        raise TypeError("fenced must be a boolean")
    alias = "fence.proxy.alias.release.sys;\n" if aliased else ""
    store = "fence.acq_rel.sys;\nst.relaxed.sys.global.u64" if fenced else "st.release.sys.global.u64"
    _asm(f"{alias}{store} [$0], $1; // sys_comm:release\n", _signal_address(ptr, aliased), Int64(epoch), loc=loc, ip=ip)


@dsl_user_op
def sys_signal_wait(
    ptr: cute.Pointer, epoch: int | Int64, *, aliased: bool = True, timeout_ns: int = 0, loc=None, ip=None
) -> None:
    """Acquire an exact epoch, including FREE zero. On timeout abort, never manufacture credit."""
    _check_timeout(timeout_ns)
    start = expired = ""
    if timeout_ns:
        start = ".reg .u64 start, elapsed;\nmov.u64 start, %globaltimer;"
        expired = f"""
        mov.u64 elapsed, %globaltimer;
        sub.u64 elapsed, elapsed, start;
        setp.ge.u64 done, elapsed, {timeout_ns};
        @done trap;"""
    alias = "fence.proxy.alias.acquire.sys;" if aliased else ""
    _asm(
        f"""{{
        .reg .u64 seen;
        .reg .pred done;
        {start}
    poll:
        ld.acquire.sys.global.u64 seen, [$0]; // sys_comm:wait
        setp.eq.u64 done, seen, $1;
        @done bra success;
        {expired}
        bra poll;
    success:
        {alias}
        }}""",
        _signal_address(ptr, aliased),
        Int64(epoch),
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def fence_proxy_async_global(*, loc=None, ip=None) -> None:
    """Bridge a completed generic acquire to subsequent global async accesses."""
    _asm("fence.proxy.async.global;", loc=loc, ip=ip)


@dsl_user_op
def _bulk_put(slot: cute.Pointer, stage: cute.Pointer, size: int, *, loc=None, ip=None) -> None:
    # A .read wait would retire the SMEM read but not publish the destination.
    _asm(
        f"""cp.async.bulk.global.shared::cta.bulk_group [$0], [$1], {size}; // sys_comm:put
        cp.async.bulk.commit_group;
        cp.async.bulk.wait_group 0;""",
        slot.toint(),
        stage.toint(),
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _bulk_get(slot: cute.Pointer, stage: cute.Pointer, size: int, bar: cute.Pointer, *, loc=None, ip=None) -> None:
    _asm(
        f"""{{
        .reg .b64 state;
        .reg .pred done;
        mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 state, [$2], {size};
        cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [$1], [$0], {size}, [$2]; // sys_comm:get
    retry:
        mbarrier.try_wait.acquire.cta.shared::cta.b64 done, [$2], state;
        @!done bra retry;
        }}""",
        slot.toint(),
        stage.toint(),
        bar.toint(),
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _generic_copy(slot: cute.Pointer, stage: cute.Pointer, size: int, *, put: bool, loc=None, ip=None) -> None:
    copy = (
        "ld.shared.u32 word, [s];\nst.global.u32 [g], word; // sys_comm:store"
        if put
        else "ld.global.u32 word, [g]; // sys_comm:load\nst.shared.u32 [s], word;"
    )
    _asm(
        f"""{{
        .reg .u64 g;
        .reg .u32 s, word, end;
        .reg .pred more;
        mov.u64 g, $0;
        mov.u32 s, $1;
        add.u32 end, s, {size};
    copy_word:
        {copy}
        add.u64 g, g, 4;
        add.u32 s, s, 4;
        setp.ne.u32 more, s, end;
        @more bra copy_word;
        }}""",
        slot.toint(),
        stage.toint(),
        loc=loc,
        ip=ip,
    )


def _timeout_ns() -> int:
    return int(os.environ.get("ATTN_GYM_SYMM_TIMEOUT_MS", "600000")) * 1_000_000


@dataclass(frozen=True)
class SysRing:
    """Static configuration for a single directed, receiver-resident stream.

    Bind one private rendezvous per stream. Zero both local pads collectively before
    first use; never reset them on graph replay. Keep the mappings alive and serialize
    launches per end. The last local int64 is the item cursor; stop before 2**63 items.
    Peer access, system-atomic words, a common PTX program and peer progress are required.
    Only disable alias fencing for proven identical addresses. Include this configuration
    (including the resolved timeout) in the kernel constructor's compile key.

    Inside one role-local lane, with the flat tensors returned by bind():
    ``ring.producer(slots, free, peer_ready).acquire().commit(src)`` or
    ``ring.consumer(slots, ready, peer_free, barrier=bar).wait().release(dst)``.
    Each stage pointer addresses slot_bytes of contiguous, unswizzled SMEM.
    """

    depth: int
    slot_bytes: int
    payload: Literal["generic", "bulk"] = "generic"
    aliased: bool = True
    timeout_ns: int = field(default_factory=_timeout_ns)

    def __post_init__(self) -> None:
        if type(self.depth) is not int or self.depth <= 0:
            raise ValueError("depth must be a positive integer")
        if self.payload not in ("generic", "bulk") or type(self.aliased) is not bool:
            raise ValueError("expected payload='generic' or 'bulk' and a boolean aliased")
        alignment = 16 if self.payload == "bulk" else 4
        if type(self.slot_bytes) is not int or not 0 < self.slot_bytes < 2**20 or self.slot_bytes % alignment:
            raise ValueError(f"slot_bytes must be a positive multiple of {alignment} below 2**20 (mbarrier tx-count)")
        _check_timeout(self.timeout_ns)

    def bind(
        self, handle: _SymmetricMemory, peer: int, *, sender: bool, reset_pad: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Map (slots, local pad with cursor, remote signals) on a dedicated PyTorch handle.

        Use reset_pad=True on each rank before first use, including pooled block reuse.
        It zeros local signals and the cursor on the current stream. Quiesce prior users
        first and synchronize out of band after zeroing, never reset on graph replay.
        Retain the handle and allocation; do not use PyTorch signals or barriers on them.
        """
        import torch

        if not self.aliased:
            raise ValueError("PyTorch symm_mem maps peers without an address hint; bind requires aliased=True")
        if getattr(handle, "offset", 0) != 0:
            raise ValueError("SysRing needs a dedicated allocation at offset zero, not a split pool block")
        if type(reset_pad) is not bool:
            raise TypeError("reset_pad must be a boolean")
        if type(sender) is not bool:
            raise TypeError("sender must be a boolean")
        if type(peer) is not int or not 0 <= peer < handle.world_size or peer == handle.rank:
            raise ValueError("peer must be another rank in the rendezvous")
        if handle.signal_pad_size < 8 * (self.depth + 1):
            raise ValueError("signal pad too small for signals and cursor")
        if handle.buffer_size < self.depth * self.slot_bytes:
            raise ValueError("symmetric buffer too small for all slots")
        slots = handle.get_buffer(peer if sender else handle.rank, (self.depth * self.slot_bytes // 4,), torch.int32)
        local = handle.get_signal_pad(handle.rank, (self.depth + 1,), torch.int64)
        remote = handle.get_signal_pad(peer, (self.depth,), torch.int64)
        if reset_pad:
            local.zero_()
        return slots, local, remote

    def producer(self, slots: cute.Tensor, local: cute.Tensor, remote: cute.Tensor) -> SysProducer:
        return SysProducer(self, slots, local, remote)

    def consumer(
        self, slots: cute.Tensor, local: cute.Tensor, remote: cute.Tensor, *, barrier: cute.Pointer | None = None
    ) -> SysConsumer:
        """Bulk gets need an exclusive local Barriers(1, counts=1) pointer."""
        return SysConsumer(self, slots, local, remote, barrier)


@dataclass
class _SysEnd:
    ring: SysRing
    slots: cute.Tensor
    local: cute.Tensor
    remote: cute.Tensor

    def __post_init__(self) -> None:
        for tensor, dtype, length in (
            (self.slots, Int32, self.ring.depth * self.ring.slot_bytes // 4),
            (self.local, Int64, self.ring.depth + 1),
            (self.remote, Int64, self.ring.depth),
        ):
            if tensor.element_type != dtype or tensor.shape != (length,) or tensor.stride != (1,):
                raise ValueError(f"SysRing needs a compact {dtype} tensor of shape ({length},), got {tensor}")
        alignment = 16 if self.ring.payload == "bulk" else 4
        if self.slots.iterator.memspace != cute.AddressSpace.gmem or self.slots.iterator.alignment % alignment:
            raise ValueError(f"SysRing needs {alignment}-byte aligned global slots")

    def _open(self, *, ready: bool) -> _SysHandle:
        cursor = self.local[self.ring.depth]
        index = cursor % self.ring.depth
        lap = cursor // self.ring.depth
        sys_signal_wait(
            self.local.iterator + index, lap + int(ready), aliased=self.ring.aliased, timeout_ns=self.ring.timeout_ns
        )
        return _SysHandle(self, cursor, index, lap + 1)


class SysProducer(_SysEnd):
    """Sender: acquire FREE, then handle.commit(src) copies a held SMEM stage and publishes READY."""

    def acquire(self) -> _SysHandle:
        return self._open(ready=False)


@dataclass
class SysConsumer(_SysEnd):
    """Receiver: wait for READY, then handle.release(dst) fills a reserved stage before FREE."""

    barrier: cute.Pointer | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.ring.payload == "bulk" and (
            self.barrier is None or self.barrier.memspace != cute.AddressSpace.smem or self.barrier.alignment % 8
        ):
            raise ValueError("bulk SysConsumer requires an aligned one-arrival SMEM barrier")

    def wait(self) -> _SysHandle:
        return self._open(ready=True)


@dataclass
class _SysHandle:
    end: _SysEnd
    cursor: Int64
    index: Int64
    epoch: Int64
    closed: bool = False

    def commit(self, src: cute.Pointer) -> None:
        self._transfer(src, put=True)

    def release(self, dst: cute.Pointer) -> None:
        self._transfer(dst, put=False)

    def _transfer(self, stage: cute.Pointer, *, put: bool) -> None:
        end = self.end
        if self.closed or put != isinstance(end, SysProducer):
            raise ProtocolError("commit an acquired SysRing handle or release a waited one exactly once")
        alignment = 16 if end.ring.payload == "bulk" else 4
        if stage.memspace != cute.AddressSpace.smem or stage.alignment % alignment:
            raise ValueError(f"SysRing needs a {alignment}-byte aligned SMEM stage")
        self.closed = True
        size = end.ring.slot_bytes
        slot = end.slots.iterator + self.index * (size // 4)
        if end.ring.payload == "generic":
            _generic_copy(slot, stage, size, put=put)
        else:
            fence_proxy_async_global()
            if isinstance(end, SysConsumer):
                _bulk_get(slot, stage, size, end.barrier)
            else:
                _bulk_put(slot, stage, size)
        sys_signal_release(end.remote.iterator + self.index, self.epoch, aliased=end.ring.aliased)
        end.local[end.ring.depth] = self.cursor + 1
