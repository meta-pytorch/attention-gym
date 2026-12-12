"""Resolve prefetch table bounds in CuTeDSL's ELF64/fatbinary export before loading it.

The native and Mercury loaders can share initializer bytes but apply different relocations.
Verify both writers before enabling prefetch for the native image; keep Mercury's end null.
"""

from __future__ import annotations

import logging
import struct
from collections.abc import Iterator
from collections.abc import Set as AbstractSet
from typing import NamedTuple

log = logging.getLogger(__name__)

_SINK_SYM = "_warpdrive_prefetch_code_sink"
_TAB_PREFIX = "_warpdrive_prefetch_code_tab__"
PREFETCH_FN_PREFIX = "_warpdrive_prefetch_code_fn_"
_EM_CUDA = 190
_FATBIN_MAGIC = b"\x50\xed\x55\xba"
# ptxas uses different section, symbol and relocation types for the two loaders.
_NATIVE_INIT, _NATIVE_REL, _NATIVE_RELA, _NATIVE_SYMTAB = 1, 9, 4, 2
_MERC_INIT, _MERC_RELA, _MERC_SYMTAB = 0x70000008, 0x70000082, 0x70000085
_R_CUDA_64, _R_CUDA_G64, _R_MERC_G64 = 2, 4, 0x10001
_SHF_WRITE, _SHF_ALLOC, _SHF_EXECINSTR, _SHF_INFO_LINK = 1, 2, 4, 0x40
# Ordinary data relocations with known write extents. Do not guess the footprint of
# linker relaxations, instructions, or vendor-specific relocation types.
_HOST_DATA_WIDTHS = {
    62: {0: 0, 1: 8, 2: 4, 10: 4, 11: 4, 12: 2, 13: 2, 14: 1, 15: 1, 24: 8},  # x86-64
    183: {0: 0, 257: 8, 258: 4, 259: 2, 260: 8, 261: 4, 262: 2},  # AArch64 ABS/PREL
}


class _Section(NamedTuple):
    """An ELF64 section header (Elf64_Shdr)."""

    name: int
    type: int
    flags: int
    addr: int
    offset: int
    size: int
    link: int
    info: int
    align: int
    entsize: int

    def has_layout(self, *, flags: int, alignment: int) -> bool:
        return (
            self.flags & flags == flags
            and self.align >= alignment
            and self.align.bit_count() == 1
            and self.addr % self.align == 0
        )


class _Symbol(NamedTuple):
    name: str
    type: int
    section: int
    value: int
    size: int


class _Elf:
    """Offsets are relative to this image, never to its enclosing file."""

    def __init__(self, data: bytes):
        self.data = data
        if not data.startswith(b"\x7fELF\x02\x01\x01") or len(data) < 64:
            raise ValueError("expected a little-endian ELF64 image")
        hdr = struct.unpack_from("<HHIQQQIHHHHHH", data, 16)
        self.type, self.machine = hdr[:2]
        phoff, shoff = hdr[4:6]
        ehsize, phentsize, phnum, shentsize, shnum, shstrndx = hdr[7:]
        self.headers = [
            (0, ehsize),
            (phoff, phoff + phentsize * phnum),
            (shoff, shoff + shentsize * shnum),
        ]
        if (
            ehsize != 64
            or (phnum and phentsize != 56)
            or not shnum
            or shentsize != 64
            or shstrndx >= shnum
            or any(end > len(data) for _, end in self.headers)
        ):
            raise ValueError("unrecognized ELF header extents")
        self.sections = [
            _Section(*struct.unpack_from("<IIQQQQIIQQ", data, shoff + i * 64))
            for i in range(shnum)
        ]
        if any(s.type != 8 and s.offset + s.size > len(data) for s in self.sections):
            raise ValueError("ELF section outside its image")
        strings = self.sections[shstrndx]
        self.names = [self.string(strings, s.name) for s in self.sections]

    def string(self, strings: _Section, offset: int) -> str:
        if strings.type != 3 or offset >= strings.size:
            raise ValueError("invalid ELF string offset")
        start = strings.offset + offset
        return self.data[
            start : self.data.index(b"\0", start, strings.offset + strings.size)
        ].decode()

    def section(self, name: str) -> _Section:
        if self.names.count(name) != 1:
            raise ValueError(f"expected exactly one ELF section named {name}")
        return self.sections[self.names.index(name)]

    def symbols(self, symtab: _Section) -> list[_Symbol]:
        if (
            symtab.type not in (_NATIVE_SYMTAB, _MERC_SYMTAB)
            or symtab.entsize != 24
            or symtab.size % 24
        ):
            raise ValueError("unrecognized symbol table")
        strings = self.sections[symtab.link]
        return [
            _Symbol(self.string(strings, n), info & 15, section, value, size)
            for n, info, _, section, value, size in struct.iter_unpack(
                "<IBBHQQ", self.data[symtab.offset : symtab.offset + symtab.size]
            )
        ]

    def possible_writers(self, target: _Section) -> Iterator[_Section]:
        """Sections that may change target bytes at load time, not just alias them on disk."""
        idx = self.sections.index(target)
        for s in self.sections:
            if s.type in (_NATIVE_REL, _NATIVE_RELA, 19, _MERC_RELA):  # includes SHT_RELR
                if not 0 < s.info < len(self.sections):
                    raise ValueError("relocation without a target section")
            elif not s.flags & _SHF_INFO_LINK or s.type in (7, 0x70000000, 0x70000083):
                # SHT_NOTE and the native/Mercury CUDA info sections only describe their target.
                continue
            if s.info == idx:
                yield s

    def require_owner(self, start: int, end: int, *owners: _Section) -> None:
        """No other section or ELF header may share bytes we are about to rewrite."""
        others = (
            (s.offset, s.offset + s.size)
            for s in self.sections
            if s.type != 8 and all(s is not owner for owner in owners)
        )
        if any(max(start, lo) < min(end, hi) for lo, hi in (*self.headers, *others)):
            raise ValueError("overlapping ELF sections or headers")


def _check_host_writers(host: _Elf, section: _Section, fatbin: _Symbol) -> None:
    widths = _HOST_DATA_WIDTHS.get(host.machine, {})
    for rel in host.possible_writers(section):
        if (
            rel.type not in (_NATIVE_REL, _NATIVE_RELA)
            or rel.entsize != (16 if rel.type == _NATIVE_REL else 24)
            or rel.size % rel.entsize
            or host.sections[rel.link].type != _NATIVE_SYMTAB
        ):
            raise ValueError("unknown writer to the host fatbinary section")
        for pos in range(rel.offset, rel.offset + rel.size, rel.entsize):
            off, info = struct.unpack_from("<QQ", host.data, pos)
            width = widths.get(info & 0xFFFFFFFF)
            if (
                width is None
                or off + width > section.size
                or max(off, fatbin.value) < min(off + width, fatbin.value + fatbin.size)
            ):
                raise ValueError("host relocation may modify the fatbinary")


def _cubin_ranges(host: _Elf) -> Iterator[tuple[int, int]]:
    if host.machine == _EM_CUDA:
        yield 0, len(host.data)
        return
    if host.type != 1:  # ET_REL: object symbol values are section-relative
        raise ValueError("expected a relocatable host object")
    syms = host.symbols(host.section(".symtab"))
    for sym in syms:
        if sym.type != 1 or not sym.size or not 0 < sym.section < len(host.sections):
            continue
        section = host.sections[sym.section]
        start = section.offset + sym.value
        if section.type != 1 or not host.data.startswith(_FATBIN_MAGIC, start):
            continue
        end = start + sym.size
        if sym.value + sym.size > section.size or sym.size < 16:
            raise ValueError("fatbinary outside its host section")
        host.require_owner(start, end, section)
        _check_host_writers(host, section, sym)
        version, header, size = struct.unpack_from("<HHQ", host.data, start + 4)
        if version != 1 or header != 16 or header + size != sym.size:
            raise ValueError("unrecognized fatbinary extent")
        pos = start + header
        while pos < end:
            if end - pos < 16:
                raise ValueError("truncated fatbinary entry")
            kind, version, header, size = struct.unpack_from("<HHIQ", host.data, pos)
            if (
                kind != 2
                or version != 0x101
                or header < 16
                or not size
                or pos + header + size > end
            ):
                raise ValueError("expected an uncompressed cubin in the fatbinary")
            pos += header
            yield pos, pos + size
            pos += size


class _Initializers:
    """A loader's prefetch tables and the relocations that may overwrite them."""

    def __init__(self, elf: _Elf, prefix: str):
        init = self.init = elf.section(prefix + ".nv.global.init")
        if not init.has_layout(flags=_SHF_ALLOC | _SHF_WRITE, alignment=8):
            raise ValueError("expected an allocated, writable, 8-byte-aligned initializer section")
        self.implicit_addend = not prefix and ".rel.nv.global.init" in elf.names
        rel = elf.section(
            ".rel.nv.global.init" if self.implicit_addend else prefix + ".rela.nv.global.init"
        )
        entry_size = 16 if self.implicit_addend else 24
        symtab = elf.section(prefix + ".symtab")
        init_idx = elf.sections.index(init)
        section_types = (
            (_MERC_INIT, _MERC_RELA, _MERC_SYMTAB)
            if prefix
            else (
                _NATIVE_INIT,
                _NATIVE_REL if self.implicit_addend else _NATIVE_RELA,
                _NATIVE_SYMTAB,
            )
        )
        if (
            (init.type, rel.type, symtab.type) != section_types
            or elf.sections[rel.link] is not symtab
            or list(elf.possible_writers(init)) != [rel]
            or any(elf.possible_writers(rel))
            or rel.entsize != entry_size
            or rel.size % entry_size
        ):
            raise ValueError(f"unrecognized {prefix or 'native'} initializer relocations")
        elf.require_owner(rel.offset, rel.offset + rel.size, rel)
        syms = self.syms = elf.symbols(symtab)
        self.tables: dict[str, int] = {}
        for sym in syms:
            if not sym.name.startswith(_TAB_PREFIX):
                continue
            val = sym.value
            if (
                sym.name in self.tables
                or sym.section != init_idx
                or sym.type != (13 if prefix else 1)
                or sym.size != 24
                or val % 8
                or val + 24 > init.size
                or any(
                    s is not sym
                    and s.section == init_idx
                    and max(val, s.value) < min(val + 24, s.value + s.size)
                    for s in syms
                )
            ):
                raise ValueError(f"unrecognized or aliased prefetch table {sym.name}")
            self.tables[sym.name] = val
        if not self.tables:
            raise ValueError("unresolved prefetch table")
        sink_type = _R_MERC_G64 if prefix else _R_CUDA_G64
        self.entries: dict[int, tuple[int, int, int]] = {}
        for pos in range(rel.offset, rel.offset + rel.size, entry_size):
            off, info = struct.unpack_from("<QQ", elf.data, pos)
            if (
                off % 8
                or off + 8 > init.size
                or off in self.entries
                or info & 0xFFFFFFFF not in (sink_type, _R_CUDA_64)
            ):
                raise ValueError("unrecognized initializer relocation")
            addend_pos = init.offset + off if self.implicit_addend else pos + 16
            [addend] = struct.unpack_from("<q", elf.data, addend_pos)
            self.entries[off] = (pos, info, addend)
        [sink] = [i for i, s in enumerate(syms) if s.name == _SINK_SYM]
        self.sink = (sink << 32 | sink_type, 0)

    def slots(self, val: int) -> dict[int, tuple[int, int]]:
        return {
            off - val: self.entries[off][1:]
            for off in (val, val + 8, val + 16)
            if off in self.entries
        }

    def require_inactive_relocations(self) -> None:
        for val in self.tables.values():
            if self.slots(val) not in ({0: self.sink}, {0: self.sink, 16: self.sink}):
                raise ValueError("loader may relocate the prefetch end")


def _patch_cubin(elf: _Elf, native: _Initializers) -> bytes:
    owners = [native.init]
    if any(n.startswith(".nv.merc.") for n in elf.names):
        merc = _Initializers(elf, ".nv.merc")
        if (merc.init.offset, merc.init.size, merc.tables) != (
            native.init.offset,
            native.init.size,
            native.tables,
        ):
            raise ValueError("unrecognized alternate initializer")
        owners.append(merc.init)
        merc.require_inactive_relocations()
    if native.implicit_addend:
        native.require_inactive_relocations()
        log.warning("prefetch_code: leaving prefetch disabled for implicit-addend relocations")

    out = bytearray(elf.data)
    for name, val in native.tables.items():
        table = native.init.offset + val
        elf.require_owner(table, table + 24, *owners)
        struct.pack_into("<Q", out, table + 8, 0)
        if native.implicit_addend:
            continue
        kernel = name.removeprefix(_TAB_PREFIX)
        [(kidx, sym)] = [(i, s) for i, s in enumerate(native.syms) if s.name == kernel]
        text = elf.section(".text." + kernel)
        if (
            elf.sections[sym.section] is not text
            or sym.type != 2
            or text.type != 1
            or not text.has_layout(flags=_SHF_ALLOC | _SHF_EXECINSTR, alignment=128)
            or text.size % 16  # whole SASS instructions; even the final line has a readable u32
            or sym.value
            or not 0 < sym.size <= text.size
        ):
            raise ValueError(f"unrecognized text symbol for {kernel}")
        # R_CUDA_64 resolves a function symbol plus a byte addend.
        code = kidx << 32 | _R_CUDA_64
        begin, end = (code, 0), (code, text.size)
        slots = native.slots(val)
        if slots == {0: native.sink, 16: native.sink}:
            struct.pack_into("<QQq", out, native.entries[val][0], val, *begin)
            struct.pack_into("<QQq", out, native.entries[val + 16][0], val + 8, *end)
        elif slots != {0: begin, 8: end}:  # Only an already-patched pair may pass unchanged.
            raise ValueError(f"unrecognized prefetch relocations for {kernel}")
    return bytes(out)


def _require_tables(expected: AbstractSet[str], verified: AbstractSet[str]) -> None:
    if missing := expected - verified:
        raise ValueError(f"missing traced prefetch table(s): {', '.join(sorted(missing))}")


def patch_object_cubins(
    obj_bytes: bytes, *, expected_tables: AbstractSet[str] = frozenset()
) -> bytes:
    """Patch verified prefetch tables. Every table emitted by the trace must be accounted for."""
    needle = _TAB_PREFIX.encode()
    out = bytearray(obj_bytes)
    prev = 0
    verified: set[str] = set()
    for start, end in sorted(_cubin_ranges(_Elf(obj_bytes))):
        if start < prev or needle in obj_bytes[prev:start]:
            raise ValueError("prefetch image ownership is ambiguous")
        elf = _Elf(obj_bytes[start:end])
        if elf.machine != _EM_CUDA:
            raise ValueError("expected CUDA ELF")
        tables: set[str] = set()
        if needle in elf.data:
            native = _Initializers(elf, "")
            out[start:end] = _patch_cubin(elf, native)
            tables.update(native.tables)
        # A sibling need not contain this kernel; one that does may not omit its table.
        _require_tables(
            {t for t in expected_tables if ".text." + t.removeprefix(_TAB_PREFIX) in elf.names},
            tables,
        )
        verified.update(tables)
        prev = end
    if not prev or needle in obj_bytes[prev:]:
        raise ValueError("prefetch table outside recognized cubin")
    _require_tables(expected_tables, verified)
    return bytes(out)
