"""Import-time compatibility across the supported CuTeDSL versions (4.6.2 through 4.8).

Use version predicates when selecting implementations on the host, not inside a
kernel or launch hot path. Keep renamed APIs here so kernels use stable names.
"""

from importlib.metadata import version

import cutlass
from cutlass import Boolean, Float32, Int32, cute
from cutlass._mlir import ir
from cutlass._mlir.dialects import llvm, nvvm
from cutlass.cute.tensor import _Tensor as TENSOR_CLASS  # indexes every tensor (bounds.py)
from cutlass.cutlass_dsl import CuTeDSL, T, dsl_user_op
from packaging.specifiers import SpecifierSet
from packaging.version import Version

CUTEDSL_VERSION = Version(version("nvidia-cutlass-dsl"))
# 4.6.0 and 4.6.1 elect inside a bulk copy, so one issued in elect_one() (as 4.8 requires)
# runs a nested elect.sync and hangs.
MIN_CUTEDSL_VERSION = "4.6.2"


def cutedsl_version_matches(specifier: str) -> bool:
    """Match a PEP 440 range or exact version, including qualifying prereleases.

    For example, ``>=4.8`` excludes ``4.8.0rc1`` but includes ``4.9.0.dev1``.
    Invalid specifiers raise ``packaging.specifiers.InvalidSpecifier``.
    """
    return SpecifierSet(specifier).contains(CUTEDSL_VERSION, prereleases=True)


if not cutedsl_version_matches(f">={MIN_CUTEDSL_VERSION}"):
    raise ImportError(
        f"warpdrive requires nvidia-cutlass-dsl>={MIN_CUTEDSL_VERSION}, found "
        f"{CUTEDSL_VERSION}: "
        "earlier versions elect inside a cp.async.bulk copy, so a bulk copy issued in "
        "cute.arch.elect_one() runs a nested elect.sync and hangs"
    )


def target_arch() -> str:
    """The base architecture CuTeDSL compiles for, e.g. ``sm_107`` for an ``sm_107a`` target.

    That is the compile's ``GPUArch`` option, else ``CUTE_DSL_ARCH``, else the detected GPU, else
    ``sm_100``. CuTeDSL keys its SMEM and TMEM capacities by this name.
    """
    arch = CuTeDSL._get_dsl().get_arch_enum()
    return f"sm_{arch.major}{arch.minor}"


def _remote(ptr: cute.Pointer, rank: ir.Value, loc, ip) -> ir.Value:
    """``ptr``'s address in the SMEM of the cluster CTA ``rank`` (``mapa``)."""
    dsmem = llvm.PointerType.get(cute.AddressSpace.dsmem)
    return nvvm.mapa(dsmem, ptr.to_llvm_ptr(loc=loc, ip=ip), rank, loc=loc, ip=ip)


# CuTeDSL 4.9 warns (DivmodMigration) that signed-integer `%` will switch from C remainder (the
# sign of the dividend) to Python modulo (the sign of the divisor); `//` already floors. Every
# compile_tvm_ffi compile pins the C remainder, which the kernels were written against, so the
# flip cannot change generated code. Earlier versions have only that behavior and no option.
if cutedsl_version_matches(">=4.9.0.dev1"):
    COMPILE_OPTIONS = (cute.DivmodSemantics("legacy"),)
else:
    COMPILE_OPTIONS = ()

# CuTeDSL 4.8's PipelineState.advance(count) takes a count; older versions advance one epoch.
NATIVE_MULTI_ADVANCE = cutedsl_version_matches(">=4.8")

if cutedsl_version_matches(">=4.8"):
    from cutlass.memory import SmemAllocator, TmemAllocator, get_num_tmem_alloc_cols
    from cutlass.tensor_utils import LayoutEnum

    _mbarrier_arrive = cute.arch.mbarrier_arrive
    inline_ptx = cute.arch.inline_ptx
    store_async_dsmem = cute.arch.store_async_dsmem
else:
    from cutlass.utils import LayoutEnum, SmemAllocator, TmemAllocator, get_num_tmem_alloc_cols

    @dsl_user_op
    def inline_ptx(ptx_code: str, *, read_only_args=None, loc=None, ip=None, **kwargs):
        """Backport 4.8's register copy of every Float32 input: libNVVM in CuTeDSL 4.6/4.7 fails to
        compile inline PTX that reads a constant Float32."""

        def in_register(arg):
            if isinstance(arg, (float, Float32)):
                value = Float32(arg).ir_value(loc=loc, ip=ip)
            elif isinstance(arg, ir.Value) and arg.type == T.f32():  # cutlass.select_ returns one
                value = arg
            else:
                return arg
            return Float32(llvm.inline_asm(T.f32(), [value], "mov.f32 $0, $1;", "=f,f", loc=loc, ip=ip))

        args = [in_register(arg) for arg in read_only_args or ()]
        return cute.arch.inline_ptx(ptx_code, read_only_args=args, loc=loc, ip=ip, **kwargs)

    @dsl_user_op
    def store_async_dsmem(
        smem_ptr: cute.Pointer,
        value: int | Int32 | tuple[int | Int32, ...],
        mbar_ptr: cute.Pointer,
        peer_cta_rank: int | Int32,
        *,
        loc=None,
        ip=None,
    ) -> None:
        """Backport 4.8's scalar, 2-word and 4-word async DSMEM stores.

        CuTeDSL 4.6/4.7 libNVVM cannot lower vector ``st.async``, so use inline PTX.
        """
        words = value if isinstance(value, tuple) else (value,)
        n = len(words)
        if n not in (1, 2, 4):
            raise ValueError(f"store_async_dsmem stores 1, 2 or 4 words, got {n}")
        if smem_ptr.alignment % (4 * n):
            raise ValueError(
                f"store_async_dsmem: a {n}-word store needs a {4 * n}-byte aligned smem_ptr, got "
                f"alignment {smem_ptr.alignment}"
            )
        rank = Int32(peer_cta_rank).ir_value(loc=loc, ip=ip)
        addr, mbar = (
            llvm.ptrtoint(T.i32(), _remote(ptr, rank, loc, ip), loc=loc, ip=ip) for ptr in (smem_ptr, mbar_ptr)
        )
        words = [Int32(w).ir_value(loc=loc, ip=ip) for w in words]
        shape = "" if n == 1 else f".v{n}"
        data = ", ".join(f"${i + 1}" for i in range(n))
        data = data if n == 1 else f"{{{data}}}"
        llvm.inline_asm(
            None,
            [addr, *words, mbar],
            f"st.async.shared::cluster.mbarrier::complete_tx::bytes{shape}.b32 [$0], {data}, [${n + 1}];",
            ",".join(["r"] * (n + 2)),
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def _mbarrier_arrive(
        mbar_ptr: cute.Pointer,
        peer_cta_rank_in_cluster: int | Int32 | None = None,
        arrive_count: int | Int32 = 1,
        *,
        relaxed: bool = False,
        scope: nvvm.MemScopeKind | None = None,
        loc=None,
        ip=None,
    ) -> None:
        """CuTeDSL 4.7 exposes relaxed ordering, and 4.6 also scope, on the NVVM op only."""
        if peer_cta_rank_in_cluster is None:
            addr = mbar_ptr.to_llvm_ptr(loc=loc, ip=ip)
        else:
            rank = Int32(peer_cta_rank_in_cluster).ir_value(loc=loc, ip=ip)
            addr = _remote(mbar_ptr, rank, loc, ip)
        nvvm.mbarrier_arrive(
            None,
            addr,
            count=Int32(arrive_count).ir_value(loc=loc, ip=ip),
            scope=nvvm.MemScopeKind.CTA if scope is None else scope,
            relaxed=relaxed,
            loc=loc,
            ip=ip,
        )


if cutedsl_version_matches(">=4.7"):
    from cutlass.base_dsl import Arch

    # The legacy FastDivmodDivisor warns from 4.7; the divmod arithmetic is the same.
    FastDivmodDivisor = cute.FastDivmodDivisorV2
else:
    from cutlass.base_dsl.arch import Arch

    FastDivmodDivisor = cute.FastDivmodDivisor


def mbarrier_arrive(mbar_ptr: cute.Pointer, target: int | Int32 | None = None, *, scope: str = "cta") -> None:
    """Arrive with the requested release semantics, independent of the target address.
    ``"cluster_relaxed"`` orders no memory: the caller's own fences must."""
    if scope == "cta":
        _mbarrier_arrive(mbar_ptr, target)
        return
    # PTX 9.5 §9.7.15.4: release local SMEM via the generic proxy before the strong write.
    if scope == "cluster_smem":
        nvvm.fence_sync_restrict(order=nvvm.MemOrderKind.RELEASE)
    _mbarrier_arrive(
        mbar_ptr, target, scope=nvvm.MemScopeKind.CLUSTER, relaxed=scope in ("cluster_smem", "cluster_relaxed")
    )


@dsl_user_op
def mbarrier_try_wait(
    mbar_ptr: cute.Pointer,
    phase: int | Int32,
    *,
    scope: str = "cta",
    timeout_ns: int | None = None,
    loc=None,
    ip=None,
) -> Boolean:
    """Probe with the channel's acquire semantics. Only cluster waits use the suspend hint."""
    if scope == "cta":
        return cute.arch.mbarrier_try_wait(mbar_ptr, phase, loc=loc, ip=ip)
    addr = mbar_ptr.to_llvm_ptr(loc=loc, ip=ip)
    parity = Int32(phase).ir_value(loc=loc, ip=ip)
    order = nvvm.MemOrderKind.RELAXED if scope == "cluster_smem" else nvvm.MemOrderKind.ACQUIRE
    if timeout_ns is not None:
        if not hasattr(nvvm, "mbarrier_try_wait_parity_timelimit"):
            raise NotImplementedError("timeout_ns requires NVVM mbarrier_try_wait_parity_timelimit")
        ticks = Int32(timeout_ns).ir_value(loc=loc, ip=ip)
        ready = nvvm.mbarrier_try_wait_parity_timelimit(
            addr, parity, ticks, scope=nvvm.MemScopeKind.CLUSTER, order=order, loc=loc, ip=ip
        )
    else:
        ready = nvvm.mbarrier_wait_parity(
            addr, parity, nvvm.MBarrierWaitKind.TRY, scope=nvvm.MemScopeKind.CLUSTER, order=order, loc=loc, ip=ip
        )
    # Only a successful probe observes the release. A fence after a miss acquires nothing.
    if scope == "cluster_smem":
        nvvm.fence_sync_restrict(order=nvvm.MemOrderKind.ACQUIRE, loc=loc, ip=ip)
    return Boolean(ready)


@cute.jit
def mbarrier_wait(
    mbar_ptr: cute.Pointer,
    phase: int | Int32,
    *,
    scope: cutlass.Constexpr = "cta",
) -> None:
    """Blocking parity wait on ``mbar_ptr`` with an optional memory scope (default CTA)."""
    if cutlass.const_expr(scope == "cta"):
        cute.arch.mbarrier_wait(mbar_ptr, phase)
    else:
        # 10 ms suspend-time hint, matching cute.arch.mbarrier_wait.
        ready = mbarrier_try_wait(mbar_ptr, phase, scope=scope, timeout_ns=10_000_000)
        while not ready:
            ready = mbarrier_try_wait(mbar_ptr, phase, scope=scope, timeout_ns=10_000_000)


__all__ = [
    "COMPILE_OPTIONS",
    "CUTEDSL_VERSION",
    "MIN_CUTEDSL_VERSION",
    "NATIVE_MULTI_ADVANCE",
    "TENSOR_CLASS",
    "Arch",
    "FastDivmodDivisor",
    "LayoutEnum",
    "SmemAllocator",
    "TmemAllocator",
    "cutedsl_version_matches",
    "dsl_user_op",
    "get_num_tmem_alloc_cols",
    "inline_ptx",
    "mbarrier_arrive",
    "mbarrier_try_wait",
    "mbarrier_wait",
    "store_async_dsmem",
]
