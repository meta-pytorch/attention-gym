"""Small utilities shared by hand-written Triton kernels."""

import math
import threading

import torch
import triton
import triton.language as tl
from torch._subclasses.fake_tensor import is_fake
from triton.language.extra import libdevice
from triton.tools.tensor_descriptor import TensorDescriptor

from attn_gym._backends.arch import get_device_properties
from attn_gym._backends.layout import storage_cosize

# Kernels fold natural-log inputs into the faster exp2 with ``exp(x) == exp2(x * LOG2_E)``.
# Wrapped as a constexpr so ``@triton.jit`` functions can reference it as a module global.
LOG2_E = tl.constexpr(math.log2(math.e))
LN_2 = tl.constexpr(math.log(2.0))


def configure_triton_allocator() -> None:
    """Install a scratch allocator when Triton kernels may require one.

    On Blackwell (SM100 datacenter / SM120 consumer) the Triton compiler may emit
    global_scratch even without TMA descriptors; a default allocator prevents
    NullAllocator crashes. See triton-lang/triton#10002.
    """
    if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] in (10, 12):
        triton.set_allocator(
            lambda size, alignment, stream: torch.empty(
                size, device=torch.device("cuda", torch.cuda.current_device()), dtype=torch.int8
            )
        )


def reflect_ftz_option(fastmath: bool) -> dict[str, bool]:
    """Return the launch option that gives libdevice the ``FASTMATH`` flush-to-zero policy.

    The option is NVVM-only: Triton's HIP backend rejects it as an unrecognised keyword.
    """
    return {} if torch.version.hip else {"enable_reflect_ftz": fastmath}


@triton.jit
def exp2(x, FASTMATH: tl.constexpr = True):
    """Select approximate or libdevice exp2.

    Launch with ``enable_reflect_ftz=FASTMATH`` to give libdevice the same math policy.
    """
    if FASTMATH:
        return tl.math.exp2(x)
    return libdevice.exp2(x)


@triton.jit
def prefetch_l2(pointers):
    """Request the cache lines at ``pointers`` into L2 without holding registers.

    Pass one in-bounds pointer per 128-byte line.
    """
    tl.inline_asm_elementwise(
        "prefetch.global.L2 [$1]; mov.u32 $0, 0;",
        "=r,l",
        [pointers],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


@triton.jit
def offset_strides(strides, USE_INT64_OFFSETS: tl.constexpr):
    """Select address width before multiplying runtime strides and indices."""
    result = ()
    for axis in tl.static_range(len(strides)):
        result += (tl.cast(strides[axis], tl.int64 if USE_INT64_OFFSETS else tl.int32),)
    return result


@triton.jit
def ptr_offset(indices, strides):
    """Compute a broadcasted linear offset from index and stride tuples.

    Only the tuple arity must be static; stride values may be runtime scalars
    (e.g. a strided token dimension), and compile-time values still fold.

    Pass strides fixed by the model (head and feature strides) as ``tl.constexpr`` so the
    address math folds. A stride that scales with sequence length, such as a contiguous tensor's
    batch stride, compiles one JIT per new length: pass it at runtime with ``do_not_specialize``,
    or zero it when that axis has size one. Runtime inner strides measured 8-20% slower on the
    instruction-bound softplus gate kernel (GB200, 128M elements), so measure before making a hot
    inner stride dynamic.
    """
    tl.static_assert(len(indices) == len(strides), "indices and strides must have equal length")
    offset = 0
    for axis in tl.static_range(len(strides)):
        offset += indices[axis] * strides[axis]
    return offset


@triton.jit
def ceil_div(size, BLOCK: tl.constexpr):
    """``ceil(size / BLOCK)`` for a positive ``size``. ``tl.cdiv`` forms ``size + BLOCK - 1``, which
    wraps in int32 for sizes near ``2**31``."""
    return (size - 1) // BLOCK + 1


@triton.constexpr_function
def _tree_levels(width: int) -> int:
    return width.bit_length() - 1


@triton.jit
def fixed_tree_sum(x):
    """Sum FP32 values along the last axis in an order fixed by that axis's length alone.

    ``tl.sum``'s association order follows the thread layout, which changes with the tile shape
    and ``num_warps``. Each level here adds adjacent pairs; ``a + b == b + a`` makes every pair
    sum exact regardless of which thread holds which lane, so every launch config yields the same
    bits per slice.

    The last axis must have power-of-two length; callers zero-pad masked lanes. Leading axes are
    independent, and the result drops the last axis. Keep each level a ``tl.sum`` over a pair
    rather than ``tl.split`` plus ``+``: the latter let the compiler fuse a caller's ``x * x`` into
    the first add as an FMA under only some layouts, changing FP32 bits across launch configs.
    The pair ``tl.sum`` does not rule that out for every tile layout: on a transposed tile (the
    recurrent scan's sums over K) products still fused under some layouts, so the scan's
    ``batch_invariant`` mode also launches with ``enable_fp_fusion=False``.
    """
    tl.static_assert(len(x.shape) > 0)
    tl.static_assert(x.dtype == tl.float32)
    width: tl.constexpr = x.shape[-1]
    tl.static_assert(width > 0 and (width & (width - 1)) == 0)
    for _ in tl.static_range(_tree_levels(width)):
        x = tl.sum(tl.reshape(x, x.shape[:-1] + [x.shape[-1] // 2, 2]), axis=-1)
    return tl.sum(x, axis=-1)


@triton.jit
def _document_ids(CuQ, query, num_documents, USE_INT64_OFFSETS: tl.constexpr):
    # The document count can exceed int32 even when the packed token offsets fit.
    high = tl.full(query.shape, 0, tl.int32) + num_documents
    low = tl.zeros_like(high)
    remaining = num_documents
    # A runtime logarithmic loop works for both scalar queries and vectorized bounds.
    # Right-sided search skips empty documents and returns N for inactive capacity.
    while remaining > 0:
        middle = low + (high - low) // 2
        offset = middle.to(tl.int64) if USE_INT64_OFFSETS else middle
        boundary = tl.load(CuQ + offset + 1, middle < num_documents, 0)
        right = query >= boundary
        active = low < high
        low = tl.where(active & right, middle + 1, low)
        high = tl.where(active & ~right, middle, high)
        remaining = remaining // 2
    return low


# Tests set this to launch every kernel's int64 specialization on small inputs, where its
# address arithmetic can run and be checked without 2**31-element tensors
# (``pytest --force-int64-offsets``, ``attn_gym.testing.triton_address_width``).
force_int64_offsets = False


def _spans_past_int32(tensor: torch.Tensor) -> bool:
    # A contiguous tensor's extent is its element count: skip the stride walk.
    extent = tensor.numel() if tensor.is_contiguous() else storage_cosize(tensor.shape, tensor.stride())
    # At exactly 2**31 elements every offset still fits, but a count or one-past-the-end index
    # does not, and kernels form those too.
    return extent >= 2**31


_SCALARS = frozenset({int, float, bool, str, type(None)})


def requires_int64_offsets(*values: object) -> bool:
    """Return whether any tensor among ``values`` spans 2**31 elements or more.

    Pass every argument of the launch, as ``launch_addressed`` does, so no tensor the kernel
    addresses is left out of the decision. Tensors are found at the top level, as members of a
    tuple or list argument (a bundle such as checkpoint writes), and as the base of a
    ``TensorDescriptor``, which a kernel may also address by pointer, at any depth. Other
    values are ignored.
    """
    # Traced code takes the exact path: Dynamo does not trace the storage-size query.
    return _any_spans_past_int32(values, exact=torch.compiler.is_compiling())


def _any_spans_past_int32(values, exact: bool) -> bool:
    for value in values:
        kind = type(value)
        # Most launch arguments are scalars and constexprs; skip them with one type lookup.
        if kind in _SCALARS:
            continue
        if kind is not torch.Tensor:
            # Bundles (stride tuples, NamedTuples such as checkpoint writes): look past their
            # scalars without recursing.
            if kind is tuple or kind is list or isinstance(value, tuple | list):
                members = [member for member in value if type(member) not in _SCALARS]
                if members and _any_spans_past_int32(members, exact):
                    return True
                continue
            if isinstance(value, TensorDescriptor):
                value = value.base
            elif not isinstance(value, torch.Tensor):
                continue
        # A view never reaches past its storage, so storage below 2**31 bytes (hence elements)
        # settles almost every tensor with one call.
        if (exact or value.untyped_storage().nbytes() >= 2**31) and _spans_past_int32(value):
            return True
    return False


# CUDA's grid limits: 2**31 - 1 blocks on axis 0 and 65535 on axes 1 and 2. Triton's NVIDIA launcher
# also multiplies the three axes in signed 32-bit arithmetic and silently skips a launch whose
# product overflows, so the product must stay below 2**31 too.
_MAX_GRID = (2**31 - 1, 65535, 65535)
_MAX_PROGRAMS = 2**31 - 1
# HIP requires gridDim.x * blockDim.x < 2**32. Triton's blocks are warp_size * num_warps threads along
# x and one along y and z.
_MAX_HIP_THREADS_X = 2**32 - 1


def grid_limit_violation(grid: tuple[int, ...], device: torch.device, num_warps: int) -> str | None:
    """Describe the first launch limit a grid of ``num_warps``-warp programs passes, or return None.

    Triton launches nothing and reports no error for some grids past these limits, so callers
    check them from shape metadata before launching.
    """
    for axis, (blocks, limit) in enumerate(zip(grid, _MAX_GRID)):
        if blocks > limit:
            return f"{blocks} thread blocks on grid axis {axis}, more than the limit of {limit}"
    if (programs := math.prod(grid)) > _MAX_PROGRAMS:
        return f"{programs} thread blocks in total, more than the limit of {_MAX_PROGRAMS}"
    if torch.version.hip is not None:
        threads = grid[0] * torch.cuda.get_device_properties(device).warp_size * num_warps
        if threads > _MAX_HIP_THREADS_X:
            return f"{threads} threads on grid axis 0, more than HIP's limit of {_MAX_HIP_THREADS_X}"
    return None


def launch_addressed(launcher, *args, int64_offsets: bool = False, **kwargs) -> None:
    """Launch a kernel with ``USE_INT64_OFFSETS`` decided by every tensor it receives.

    ``launcher`` is ``kernel[grid]`` or ``tuner[grid]``. A hand-written tensor list is how a
    workspace allocated by the launcher gets left out, so the decision is made here from the
    launch's own arguments. ``int64_offsets`` adds what no argument's extent shows: an offset
    the kernel forms from counts, such as rows times slots, that can pass INT32_MAX. Inside a
    ``bounded_launches`` block that fits int32, the arguments are not read again.
    """
    launcher(
        *args,
        USE_INT64_OFFSETS=_launch_requires_int64(args, kwargs) or force_int64_offsets or int64_offsets,
        **kwargs,
    )


class _LaunchBounds(threading.local):
    def __init__(self) -> None:
        self.entered: list[bounded_launches] = []


_launch_bounds = _LaunchBounds()


class bounded_launches:
    """Settle the offset width of every ``launch_addressed`` in the block with one check.

    ``elements`` must bound the extent of every tensor those launches receive besides ``operands``:
    each workspace a launcher allocates, each intermediate and each result. If it and the operands
    fit int32, every launch would pick int32 by itself, so none reads its tensors again. Otherwise
    each launch decides alone. An explicit ``int64_offsets`` still widens its launch.

    The block covers every launch on its thread, so run no other operation inside it. The tests
    compare each launch with ``elements``
    (``attn_gym.testing.triton_address_width.checked_launch_bounds``).
    """

    __slots__ = ("elements", "fits_int32", "operands")

    def __init__(self, elements: int, *operands: torch.Tensor | None) -> None:
        self.elements = elements
        self.operands = operands
        self.fits_int32 = elements < 2**31 and not requires_int64_offsets(*operands)

    def __enter__(self) -> None:
        _launch_bounds.entered.append(self)

    def __exit__(self, *_exc) -> None:
        _launch_bounds.entered.pop()


def _launch_requires_int64(args: tuple, kwargs: dict) -> bool:
    entered = _launch_bounds.entered
    if entered and entered[-1].fits_int32:
        return False
    return requires_int64_offsets(*args, *kwargs.values())


def _descriptor_outer_strides(tensor: torch.Tensor) -> list[int] | None:
    """Return the outer byte strides of a layout a descriptor accepts, or None for any other layout."""
    shape = tensor.shape
    if not tensor.is_cuda or not 1 <= len(shape) <= 5:
        return None
    *outer_strides, inner_stride = tensor.stride()
    if shape[-1] > 256 or inner_stride != 1 or 0 in shape:
        return None
    element_size = tensor.element_size()
    outer_strides = [stride * element_size for stride in outer_strides]
    for stride in outer_strides:
        if stride % 16:
            return None
    return outer_strides


def can_use_tensor_descriptor(tensor: torch.Tensor, *, require_address: bool = False) -> bool:
    """Check descriptor layout, optionally requiring a verifiably aligned runtime address."""
    return _descriptor_outer_strides(tensor) is not None and _descriptor_address_aligned(tensor, require_address)


def _descriptor_address_aligned(tensor: torch.Tensor, require_address: bool) -> bool:
    # Dynamo preflights descriptor metadata; the address is only known at launch.
    if torch.compiler.is_compiling():
        return not require_address
    # A fake tensor is a subclass; an exact Tensor skips the probe.
    if type(tensor) is not torch.Tensor and is_fake(tensor):
        return not require_address and tensor.storage_offset() * tensor.element_size() % 16 == 0
    # A DLPack import may start at a misaligned address even with zero storage_offset.
    return tensor.data_ptr() % 16 == 0


def can_use_tma(tensor: torch.Tensor) -> bool:
    """Return whether a real tensor can be passed to Triton's hardware TMA path.

    Triton passes a descriptor's global extents to the kernel as signed i32, and cuTensorMapEncodeTiled
    needs outer byte strides below 2**40, even for singletons; zero broadcasts are legal. A descriptor
    has no element offset, so this bound replaces the int64 offset decision for tensors a kernel
    reaches only through one.
    """
    outer_strides = _descriptor_outer_strides(tensor)
    return (
        outer_strides is not None
        and _descriptor_address_aligned(tensor, require_address=True)
        and max(tensor.shape) < 2**31
        and max(outer_strides, default=0) < 2**40
        and get_device_properties(tensor.device).major >= 9
    )


def can_use_tensor_descriptors(*tensors: torch.Tensor) -> bool:
    """Return whether every tensor satisfies the host TMA requirements."""
    return all(can_use_tma(tensor) for tensor in tensors)
