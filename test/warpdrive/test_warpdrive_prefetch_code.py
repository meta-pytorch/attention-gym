"""Tests for warpdrive device-side code (.text) prefetch (prefetch_code.py)."""

from __future__ import annotations

import io
import shutil
import struct
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("cutlass.cute")

from cutlass import Float32, Int32, Int64, Uint32, cute
from cutlass._mlir import ir
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op
from elftools.elf.elffile import ELFFile
from kernel_ptx import dumped_ptx

from attn_gym.warpdrive import WarpSpecialized, role
from attn_gym.warpdrive._prefetch_cubin import _EM_CUDA, _SINK_SYM, _TAB_PREFIX
from attn_gym.warpdrive.cache import CacheInfo, jit_cache
from attn_gym.warpdrive.cache.tvm_ffi import compile_tvm_ffi, make_fake_compact_tensor
from attn_gym.warpdrive.code_prefetch import (
    _find_enclosing_kernel_and_module,
    _prefetch_code,
    _reader_lanes,
    patch_object_cubins,
)
from attn_gym.warpdrive.ptx_check import capture_ptx, check_tcgen05_sync


@pytest.fixture
def prefetch_capability() -> tuple[int, int]:
    if torch.version.cuda is None or not torch.cuda.is_available():
        pytest.skip("code prefetch requires CUDA")
    capability = torch.cuda.get_device_capability()
    if capability < (8, 0):
        pytest.skip("code prefetch requires SM80+")
    return capability


@pytest.fixture
def requires_setmaxnreg(prefetch_capability):
    if prefetch_capability < (9, 0):
        pytest.skip("setmaxnreg requires SM90a+")


@dsl_user_op
def _probe_table(loc=None, ip=None):
    kernel, _ = _find_enclosing_kernel_and_module(ip or ir.InsertionPoint.current)
    ptr = llvm.mlir_addressof(llvm.PointerType.get(1), _TAB_PREFIX + kernel, loc=loc)
    address = Int64(llvm.ptrtoint(T.i64(), ptr, loc=loc))
    return cute.make_tensor(cute.make_ptr(Int64, address, cute.AddressSpace.gmem), (3,))


@cute.kernel
def _probe_kernel(out: cute.Tensor):
    bidx, _, _ = cute.arch.block_idx()
    tidx, _, _ = cute.arch.thread_idx()
    if tidx == 0:
        table = _probe_table()
        begin = table[0]
        code = cute.make_tensor(cute.make_ptr(Uint32, begin, cute.AddressSpace.gmem), (1,))
        out[0], out[1], out[2], out[3] = begin, table[1], Int64(code[0]), table[2]
    # Sample the loader's scratch initializer before any reader can write to it.
    cute.arch.sync_threads()
    _prefetch_code(bidx, warps=1, stride=1)


@cute.jit
def _probe_entry(out: cute.Tensor, stream):
    _probe_kernel(out).launch(grid=[1, 1, 1], block=[32, 1, 1], stream=stream)


@cute.kernel
def _probe_lines(lines: cute.Tensor, result: cute.Tensor, first_z: Int32):
    # One CTA, four warps, one warp per z plane. Aim the real prefetch loop at test
    # data; its conditional scratch store observes whether a selected lane read the marker.
    x, y, z = cute.arch.thread_idx()
    tab = _probe_table()
    if x + y + z == 0:
        tab[0] = lines.iterator.toint()
        tab[1] = lines.iterator.toint() + cute.size(lines) * 4
        tab[2] = Int64(0)
    cute.arch.sync_threads()
    if z >= first_z:
        _prefetch_code(Int32(0), warps=2, stride=1)
    cute.arch.sync_threads()
    if x + y + z == 0:
        result[0] = tab[2]


@cute.jit
def _probe_lines_entry(lines: cute.Tensor, result: cute.Tensor, first_z: Int32, stream):
    _probe_lines(lines, result, first_z).launch(grid=[1, 1, 1], block=[8, 4, 4], stream=stream)


def test_prefetch_selects_linear_threads_in_multidimensional_block(prefetch_capability):
    words_per_line = 128 // 4
    lines = torch.zeros(64 * words_per_line, device="cuda", dtype=torch.int32)
    result = torch.empty(1, device="cuda", dtype=torch.int64)
    fn = compile_tvm_ffi(
        _probe_lines_entry,
        make_fake_compact_tensor(Int32, lines.shape),
        make_fake_compact_tensor(Int64, result.shape),
        Int32(0),
        name="test_prefetch_multidim",
    )
    marker = 0x9E3779B9  # the helper stores its XOR only for this value
    lines[47 * words_per_line] = marker - (1 << 32)
    fn(lines, result, 0)
    assert result.item() == marker, "the second participating warp must read line 47"
    lines.zero_()
    lines[0] = marker - (1 << 32)
    fn(lines, result, 2)
    assert result.item() == 0, "neither of the last two warps may prefetch"


def _embedded_cubin(obj_bytes: bytes) -> ELFFile:
    pos = obj_bytes.find(b"\x7fELF\x02\x01\x01")
    while pos != -1:
        if struct.unpack_from("<H", obj_bytes, pos + 18)[0] == _EM_CUDA:
            return ELFFile(io.BytesIO(obj_bytes[pos:]))
        pos = obj_bytes.find(b"\x7fELF\x02\x01\x01", pos + 4)
    raise AssertionError("no embedded CUDA ELF section found")


def _check_prefetch_images(cubin: ELFFile) -> None:
    """Check what each loader writes, using the symbol table linked from its relocations."""
    for prefix in ("", ".nv.merc"):
        init = cubin.get_section_by_name(prefix + ".nv.global.init")
        if prefix and init is None:
            continue
        rela = cubin.get_section_by_name(prefix + ".rela.nv.global.init")
        symtab = cubin.get_section(rela["sh_link"])
        strings = cubin.get_section(symtab["sh_link"])
        syms = [
            (strings.get_string(name), value)
            for name, _, _, _, value, _ in struct.iter_unpack("<IBBHQQ", symtab.data())
        ]
        [(table, offset)] = [sym for sym in syms if sym[0].startswith(_TAB_PREFIX)]
        kernel = table.removeprefix(_TAB_PREFIX)
        assert struct.unpack_from("<QQQ", init.data(), offset) == (0, 0, 0)
        relocs = {
            off - offset: (syms[info >> 32][0], info & 0xFFFFFFFF, addend)
            for off, info, addend in struct.iter_unpack("<QQq", rela.data())
            if offset <= off < offset + 24
        }
        if prefix:
            # No end relocation: even if the driver refinalizes this image the extent is zero.
            assert relocs == {0: (_SINK_SYM, 0x10001, 0), 16: (_SINK_SYM, 0x10001, 0)}
        else:
            size = cubin.get_section_by_name(".text." + kernel)["sh_size"]
            assert size > 0
            assert relocs == {0: (kernel, 2, 0), 8: (kernel, 2, size)}


def _assemble_cubin(
    tmp_path: Path, scratch: str | None, arch: str = "sm_100a", kernel: str = "k"
) -> bytes:
    """Assemble a standalone probe on the CPU; no CUDA driver or launch required."""
    if not (ptxas := shutil.which("ptxas")):
        pytest.skip("ptxas required for the cubin fixture")
    if arch not in subprocess.check_output([ptxas, "--help"], text=True):
        pytest.skip(f"ptxas with {arch} support required")
    ptx = tmp_path / "probe.ptx"
    version = "7.0" if arch == "sm_80" else "8.7"
    globals_ = ""
    if scratch is not None:
        globals_ = (
            f".visible .global .align 8 .u64 {_SINK_SYM};\n"
            f".visible .global .align 8 .u64 {_TAB_PREFIX}{kernel}[3] = {{{_SINK_SYM}, 0, {scratch}}};\n"
        )
    ptx.write_text(
        f".version {version}\n.target {arch}\n.address_size 64\n{globals_}"
        f".visible .entry {kernel}() {{ ret; }}\n"
    )
    obj = tmp_path / "probe.cubin"
    subprocess.run([ptxas, f"-arch={arch}", ptx, "-o", obj], check=True)
    data = obj.read_bytes()
    if (
        arch == "sm_100a"
        and _embedded_cubin(data).get_section_by_name(".nv.merc.nv.global.init") is None
    ):
        pytest.skip("this ptxas does not emit the alternate merc image")
    return data


def test_implicit_addend_image_requires_an_inactive_end(tmp_path):
    data = _assemble_cubin(tmp_path, scratch=_SINK_SYM, arch="sm_80")
    rel = _embedded_cubin(data).get_section_by_name(".rel.nv.global.init")
    if rel is None:
        pytest.skip("this ptxas does not use implicit addends for SM80")
    assert patch_object_cubins(data) == data
    [i] = [i for i, entry in enumerate(rel.iter_relocations()) if entry["r_offset"] == 16]
    active = bytearray(data)
    struct.pack_into("<Q", active, rel["sh_offset"] + i * rel["sh_entsize"], 8)
    with pytest.raises(ValueError):
        patch_object_cubins(bytes(active))


def test_cubin_patch_keeps_shared_initializer_safe_in_both_images(tmp_path):
    data = _assemble_cubin(tmp_path, scratch=_SINK_SYM)
    before = _embedded_cubin(data)
    assert (
        before.get_section_by_name(".nv.global.init")["sh_offset"]
        == before.get_section_by_name(".nv.merc.nv.global.init")["sh_offset"]
    )
    _check_prefetch_images(_embedded_cubin(patch_object_cubins(data)))


@pytest.mark.parametrize(
    "layout", ["partial-instruction", "nonallocated-text", "unaligned-text", "unaligned-table"]
)
def test_prefetch_requires_aligned_allocated_text_and_table(tmp_path, layout):
    data = bytearray(_assemble_cubin(tmp_path, scratch=_SINK_SYM))
    cubin = _embedded_cubin(data)
    section = ".nv.global.init" if layout == "unaligned-table" else ".text.k"
    header = cubin["e_shoff"] + cubin.get_section_index(section) * cubin["e_shentsize"]
    if layout == "partial-instruction":
        # A last cache line with one byte cannot supply the reader's u32.
        symtab = cubin.get_section_by_name(".symtab")
        kidx = next(i for i, sym in enumerate(symtab.iter_symbols()) if sym.name == "k")
        struct.pack_into("<Q", data, symtab["sh_offset"] + kidx * symtab["sh_entsize"] + 16, 129)
        struct.pack_into("<Q", data, header + 32, 129)
    elif layout == "nonallocated-text":
        struct.pack_into("<Q", data, header + 8, 4)  # SHF_EXECINSTR without SHF_ALLOC
    else:
        struct.pack_into("<Q", data, header + 48, 4)
    with pytest.raises(ValueError):
        patch_object_cubins(bytes(data))


def test_end_relocation_without_matching_base_is_rejected(tmp_path):
    original = _assemble_cubin(tmp_path, scratch=_SINK_SYM)
    partial = bytearray(patch_object_cubins(original))
    rela = _embedded_cubin(original).get_section_by_name(".rela.nv.global.init")
    # Restore *only* the original sink relocation at word 0. The orphaned end at
    # word 1 would still resolve to kernel+size if the patcher only cleared a literal.
    [i] = [i for i, r in enumerate(rela.iter_relocations()) if r["r_offset"] == 0]
    pos = rela["sh_offset"] + i * 24
    partial[pos : pos + 24] = original[pos : pos + 24]
    with pytest.raises(ValueError, match="unrecognized prefetch relocations"):
        patch_object_cubins(bytes(partial))


@pytest.mark.parametrize("shared", [False, True], ids=["unknown-format", "shared-section"])
def test_uncertain_ownership_of_active_end_relocation_rejects_cubin(tmp_path, shared):
    data = bytearray(patch_object_cubins(_assemble_cubin(tmp_path, scratch=_SINK_SYM)))
    cubin = _embedded_cubin(data)
    idx = cubin.get_section_index(".rela.nv.global.init")
    header = cubin["e_shoff"] + idx * cubin["e_shentsize"]
    if shared:
        # Alias the alternate relocation section to the active native entries.
        alt = cubin.get_section_index(".nv.merc.rela.nv.global.init")
        struct.pack_into(
            "<Q",
            data,
            cubin["e_shoff"] + alt * cubin["e_shentsize"] + 24,
            cubin.get_section(idx)["sh_offset"],
        )
    else:
        struct.pack_into("<Q", data, header + 56, 32)  # unknown relocation entry size
    with pytest.raises(ValueError):
        patch_object_cubins(bytes(data))


@pytest.mark.parametrize("prefix", ["", ".nv.merc"], ids=["native", "mercury"])
def test_initializer_rejects_separate_unknown_writer(tmp_path, prefix):
    data = bytearray(_assemble_cubin(tmp_path, scratch=_SINK_SYM))
    cubin = _embedded_cubin(data)
    # CUDA info only describes its SHF_INFO_LINK target. The same link from an
    # unknown processor-specific section is not proof that it leaves the table alone.
    info_idx = cubin.get_section_index(prefix + ".nv.info.k")
    header = cubin["e_shoff"] + info_idx * cubin["e_shentsize"]
    assert cubin.get_section(info_idx)["sh_flags"] & 0x40
    struct.pack_into("<I", data, header + 44, cubin.get_section_index(prefix + ".nv.global.init"))
    _check_prefetch_images(_embedded_cubin(patch_object_cubins(bytes(data))))
    struct.pack_into("<I", data, header + 4, 0x7000FFFF)
    with pytest.raises(ValueError):
        patch_object_cubins(bytes(data))


def _assemble_host(tmp_path: Path, *images: tuple[str, bytes]) -> bytes:
    """Host object with two data relocations immediately outside its fatbinary."""
    cc, fatbinary = shutil.which("cc"), shutil.which("fatbinary")
    if not cc or not fatbinary:
        pytest.skip("C assembler and CUDA fatbinary required")
    args = [fatbinary, "--64", "--create=probe.fatbin"]
    for sm, image in images:
        obj = tmp_path / f"probe_{sm}.cubin"
        obj.write_bytes(image)
        args.append(f"--image3=kind=elf,sm={sm},file={obj.name}")
    subprocess.run(args, cwd=tmp_path, check=True)
    asm = (
        ".section .rodata\n.quad external\n.type kernels_binary,%object\nkernels_binary:\n"
        '.incbin "probe.fatbin"\n.size kernels_binary, .-kernels_binary\n.quad external\n'
    )
    subprocess.run(
        [cc, "-x", "assembler", "-c", "-o", "probe.o", "-"],
        input=asm,
        text=True,
        cwd=tmp_path,
        check=True,
    )
    return (tmp_path / "probe.o").read_bytes()


@pytest.mark.parametrize("sibling", ["k", "other"])
def test_only_images_containing_the_traced_kernel_require_its_table(tmp_path, sibling):
    obj = _assemble_host(
        tmp_path,
        ("100a", _assemble_cubin(tmp_path, _SINK_SYM)),
        ("90a", _assemble_cubin(tmp_path, None, "sm_90a", sibling)),
    )
    expected = {_TAB_PREFIX + "k"}
    if sibling == "k":
        with pytest.raises(ValueError, match="missing traced prefetch table"):
            patch_object_cubins(obj, expected_tables=expected)
    else:
        assert patch_object_cubins(obj, expected_tables=expected) != obj


def test_host_relocations_must_be_disjoint_from_fatbinary(tmp_path):
    data = bytearray(_assemble_host(tmp_path, ("100a", _assemble_cubin(tmp_path, _SINK_SYM))))
    _check_prefetch_images(_embedded_cubin(patch_object_cubins(bytes(data))))
    host = ELFFile(io.BytesIO(data))
    rel = host.get_section_by_name(".rela.rodata")
    first = next(i for i, r in enumerate(rel.iter_relocations()) if r["r_offset"] == 0)
    # Move the 8-byte relocation by four bytes so it now straddles the image boundary.
    struct.pack_into("<Q", data, rel["sh_offset"] + first * rel["sh_entsize"], 4)
    with pytest.raises(ValueError):
        patch_object_cubins(bytes(data))


def test_embedded_cubin_may_not_use_host_bytes_as_text(prefetch_capability, tmp_path):
    fake = make_fake_compact_tensor(Int64, (4,))
    fn = compile_tvm_ffi(_probe_entry, fake, name="test_cubin_bounds")
    obj = tmp_path / "probe.o"
    fn.export_to_c(str(obj))
    data = bytearray(obj.read_bytes())
    cubin = _embedded_cubin(data)
    [text] = [s for s in cubin.iter_sections() if s.name.startswith(".text.")]
    idx = cubin.get_section_index(text.name)
    start = data.index(b"\x7fELF", 4)
    # Keep the text extent inside the host object but move it across the cubin boundary.
    header = start + cubin["e_shoff"] + idx * cubin["e_shentsize"]
    struct.pack_into("<Q", data, header + 24, len(data) - start - text["sh_size"])
    with pytest.raises(ValueError):
        patch_object_cubins(bytes(data))


def test_legacy_cubin_with_shared_nonzero_length_is_rejected(tmp_path):
    # Reproduce the old disk format: no spare relocation, native base patched to code,
    # alternate base still the sink, and one literal length shared by both images.
    data = bytearray(_assemble_cubin(tmp_path, scratch="0"))
    cubin = _embedded_cubin(data)
    rela = cubin.get_section_by_name(".rela.nv.global.init")
    symtab = cubin.get_section(rela["sh_link"])
    kidx = next(i for i, sym in enumerate(symtab.iter_symbols()) if sym.name == "k")
    size = cubin.get_section_by_name(".text.k")["sh_size"]
    struct.pack_into("<QQq", data, rela["sh_offset"], 0, kidx << 32 | 2, 0)
    struct.pack_into(
        "<Q", data, cubin.get_section_by_name(".nv.global.init")["sh_offset"] + 8, size
    )

    with pytest.raises(ValueError, match="unrecognized prefetch relocations"):
        patch_object_cubins(bytes(data))


class _UniformPrefetchKernel(WarpSpecialized):
    """Uniform-role kernel (no idle padding warps): uses entry-point code prefetch."""

    def __init__(self, n: int):
        self.n = n

    @role(warps=range(2))
    @cute.jit
    def work(self, p):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        idx = bidx * 64 + tidx
        if idx < self.n:
            p.out[idx] = p.x[idx] + Float32(1.0)

    @cute.kernel
    def kernel(self, x: cute.Tensor, out: cute.Tensor):
        self.begin_roles()
        self.run_roles(SimpleNamespace(x=x, out=out))

    @cute.jit
    def __call__(self, x: cute.Tensor, out: cute.Tensor, stream):
        self.kernel(x, out).launch(
            grid=[(self.n + 63) // 64, 1, 1], block=[64, 1, 1], stream=stream
        )


class _PaddedPrefetchKernel(WarpSpecialized):
    """Warp-specialized kernel with warpgroup padding (warps 5..7 idle): uses idle-warp prefetch."""

    def __init__(self, n: int):
        self.n = n

    @role(warps=range(4), regs=192)
    @cute.jit
    def compute(self, p):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        idx = bidx * 128 + tidx
        if idx < self.n:
            p.out[idx] = p.x[idx] * Float32(2.0)

    @role(warps=4, regs=40)
    @cute.jit
    def helper(self, p):
        pass

    @cute.kernel
    def kernel(self, x: cute.Tensor, out: cute.Tensor):
        self.begin_roles()
        self.run_roles(SimpleNamespace(x=x, out=out))

    @cute.jit
    def __call__(self, x: cute.Tensor, out: cute.Tensor, stream):
        self.kernel(x, out).launch(
            grid=[(self.n + 127) // 128, 1, 1],
            block=[self.num_threads, 1, 1],
            stream=stream,
        )


@jit_cache
def _compile_padded(op: _PaddedPrefetchKernel):
    fake = make_fake_compact_tensor(Float32, (op.n,))
    return compile_tvm_ffi(op, fake, fake, name="test_padded_prefetch")


def test_cubin_patch_resolves_real_text_address_and_sass(prefetch_capability, tmp_path):
    """Patched cubin resolves the device .text extent and reads the expected SASS there."""
    out_fake = make_fake_compact_tensor(Int64, (4,))
    compiled = compile_tvm_ffi(_probe_entry, out_fake, name="test_probe_prefetch")

    obj = tmp_path / "probe.o"
    compiled.export_to_c(str(obj))
    cubin = _embedded_cubin(obj.read_bytes())
    [text] = [s for s in cubin.iter_sections() if s.name.startswith(".text.")]
    expected_size, expected_word = text["sh_size"], struct.unpack_from("<I", text.data())[0]
    implicit_addend = cubin.get_section_by_name(".rel.nv.global.init") is not None

    if not implicit_addend:
        _check_prefetch_images(cubin)

    out = torch.empty(4, dtype=torch.int64, device="cuda")
    compiled(out)
    got_base, got_end, got_word, initial_scratch = out.tolist()

    assert got_base != 0
    if implicit_addend:
        assert got_end == 0
    elif initial_scratch:
        # Only Mercury relocates scratch to the sink. Its shared initializer has a null end.
        assert cubin.get_section_by_name(".nv.merc.rela.nv.global.init") is not None
        assert (got_base, got_end) == (initial_scratch, 0)
    else:
        assert got_end - got_base == expected_size
        assert (got_word & 0xFFFFFFFF) == expected_word


@pytest.mark.parametrize(
    ("kernel", "checked", "reader"),
    [
        (_PaddedPrefetchKernel, False, "2_8_2__"),  # idle warps 6..7
        (_UniformPrefetchKernel, False, "1_16_1__"),  # entry-point prefetch
        (_PaddedPrefetchKernel, True, None),  # no .text reads under memcheck
    ],
    ids=["idle", "entry", "checked"],
)
def test_warp_specialized_prefetch(
    requires_setmaxnreg, traced_compiles, tmp_path, kernel, checked, reader
):
    n = 1024
    op = kernel(n, prefetch_code=True, checked=checked)
    fake = make_fake_compact_tensor(Float32, (n,))
    with capture_ptx(tmp_path):
        fn = compile_tvm_ffi(op, fake, fake, name="test_warp_specialized_prefetch")
    ptx = dumped_ptx(tmp_path)
    if reader is None:
        assert "_warpdrive_prefetch_code_fn_" not in ptx
    else:
        assert "_warpdrive_prefetch_code_fn_" + reader in ptx
    assert check_tcgen05_sync(ptx) == []

    x = torch.randn(n, dtype=torch.float32, device="cuda")
    out = torch.empty_like(x)
    fn(x, out)
    torch.testing.assert_close(out, x * 2 if kernel is _PaddedPrefetchKernel else x + 1)


@pytest.mark.parametrize("prefetch", [False, True], ids=["no-table", "different-table"])
def test_compile_requires_the_prefetch_table_it_traced(
    prefetch_capability, traced_compiles, monkeypatch, prefetch
):
    fake = make_fake_compact_tensor(Float32, (64,))
    op = _UniformPrefetchKernel(64)
    plain = compile_tvm_ffi(op, fake, fake, name="test_other_plain_kernel")
    other = (
        compile_tvm_ffi(
            op.with_settings(prefetch_code=True), fake, fake, name="test_other_prefetch_kernel"
        )
        if prefetch
        else plain
    )
    # Model a provider returning a valid export, but not the one whose IR we traced.
    export_other = other.export_to_c
    monkeypatch.setattr(type(plain), "export_to_c", lambda self, **kwargs: export_other(**kwargs))
    with pytest.raises(ValueError, match="missing traced prefetch table"):
        compile_tvm_ffi(
            _probe_entry, make_fake_compact_tensor(Int64, (4,)), name="test_missing_table"
        )


@pytest.mark.parametrize("checked", [False, True])
def test_prefetch_changes_cache_keys_only_when_enabled(checked):
    off = _PaddedPrefetchKernel(256, checked=checked, prefetch_code=False)
    on = off.with_settings(prefetch_code=True)
    assert (off.__cute_cache_key__() == on.__cute_cache_key__()) == checked
    assert (off.__cute_runtime_key__() == on.__cute_runtime_key__()) == checked


def test_prefetch_survives_disk_reload(requires_setmaxnreg, tmp_path, monkeypatch):
    monkeypatch.setenv("WARPDRIVE_CACHE_DIR", str(tmp_path))
    op = _PaddedPrefetchKernel(256, prefetch_code=True)
    x = torch.randn(256, dtype=torch.float32, device="cuda")
    for hits in (0, 1):
        _compile_padded.cache_clear()  # the second call must load the patched .o from disk
        out = torch.empty_like(x)
        _compile_padded(op)(x, out)
        torch.testing.assert_close(out, x * 2)
        assert _compile_padded.cache_info() == CacheInfo(hits=hits, misses=1 - hits, currsize=1)

    [obj] = tmp_path.rglob("*.o")
    data = obj.read_bytes()
    _check_prefetch_images(_embedded_cubin(data))
    assert patch_object_cubins(data) == data


@pytest.mark.parametrize(
    ("grid", "warps", "stride", "replicas", "expected_advance"),
    [
        ((4096, 4096, 1), 1, 1, 1, 1 << 32),  # previously wrapped to zero
        ((7, 1, 1), 2, 1, 2, 3 * 64 * 8),  # two replicas, one leftover CTA
        ((1, 1, 1), 2, 8, 2, 64 * 8),  # only one reader
        (((1 << 31) - 1, 65535, 65535), 32, 1, 1, 1 << 60),  # maximum CUDA grid
    ],
)
def test_grid_stride_advances(grid, warps, stride, replicas, expected_advance):
    # CuTe scalar constants run the device's width arithmetic without launching this grid.
    width = _reader_lanes(tuple(map(Int32, grid)), warps, stride, replicas)
    assert int(8 * width) == expected_advance


def test_prefetch_code_validation():
    with pytest.raises(ValueError, match="warps"):
        _prefetch_code(Int32(0), warps=3)
    with pytest.raises(ValueError, match="stride"):
        _prefetch_code(Int32(0), stride=6)
    with pytest.raises(ValueError, match="replicas"):
        _prefetch_code(Int32(0), replicas=3)
    with pytest.raises(RuntimeError, match="requires compile_tvm_ffi"):
        _prefetch_code(Int32(0))
