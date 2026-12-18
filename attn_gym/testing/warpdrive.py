"""Shared host-only helpers for warpdrive tests."""

import re
from collections.abc import Callable

import pytest

from attn_gym.warpdrive import ProtocolError, WarpSpecialized
from attn_gym.warpdrive._ptx_statements import LOC, UINT, location, strip_comments

# Match a rejected CUDA launch, such as an oversized grid, in pytest.raises.
# CuTeDSL may report the name or, on a fresh process's first launch, code 1
# (cudaErrorInvalidValue). The wording also varies by version and cache state.
INVALID_LAUNCH = r"cudaErrorInvalidValue|CUDA Error Code: 1\b"


def raises_protocol(match: str, fn: Callable[[], object]) -> None:
    with pytest.raises(Exception, match=match) as info:
        fn()
    assert isinstance(info.value, ProtocolError) or "ProtocolError" in repr(info.value)


def alias_section(op: WarpSpecialized) -> str:
    text = op.describe()
    return text[text.index("Alias diagnostic") :]


def status(op: WarpSpecialized, pair: str) -> str:
    """Alias status for ``pair``, written as ``"Y ~ X"`` in ``describe()``."""
    aliases = op.checks().aliases
    names = tuple(pair.split(" ~ "))
    assert names in aliases, alias_section(op)
    return aliases[names]


_FILE = re.compile(rf'(?<![\w$.])\.file\s+{UINT}U?\s+"(?:[^"\\\n]|\\.)*"(?:\s*,\s*{UINT}U?\s*,\s*{UINT}U?)?')
_LINE_INFO = re.compile(r"(?<![\w$.])\.(?:file|loc|loc_intermediate)(?![\w$])")  # not .local


def code_without_line_info(ptx: str) -> list[str]:
    """The statements of the PTX module ``ptx``, layout normalized, without comments and line
    information (``.loc`` and ``.file`` directives): every kernel's header, directives, labels,
    declarations and instructions, and the module's other statements. A line-info compile (which
    the copy-drain audit sites need) emits the code of the production one when these match. A
    ``.loc`` or ``.file`` that does not parse raises ``ValueError``."""
    text = _FILE.sub(" ", strip_comments(ptx, keep_strings=True))

    def line(index: int) -> int:
        return text.count("\n", 0, index) + 1

    for directive in LOC.finditer(text):
        location(directive, line(directive.start()))  # raises for one that does not parse
    text = LOC.sub(" ", text)
    if leftover := _LINE_INFO.search(text):
        raise ValueError(f"PTX line {line(leftover.start())}: unparsed line information")
    return re.split(r"(?<=[;{}]) ", " ".join(text.split()))
