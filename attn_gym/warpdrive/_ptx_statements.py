"""The PTX lexer of the standalone checks (``ptx_check``). Every check reads a kernel body through
``statements``, which raises for code it cannot classify rather than skipping it."""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass

UINT = r"(?:0[xX][0-9a-fA-F]+|0[bB][01]+|0[0-7]*|[1-9]\d*)"
_POSITION = rf"({UINT}U?)\s+({UINT}U?)\s+({UINT}U?)"
_INLINED_AT = rf"\s*,\s*function_name\s+[\w.$%]+(?:\s*\+\s*{UINT}U?)?\s*,\s*inlined_at\s+{_POSITION}"
# Also match a bare directive name so unsupported operands raise rather than hiding code.
LOC = re.compile(rf"(?<![\w$.])\.(loc(?:_intermediate)?)\b(?:\s+{_POSITION}(?:{_INLINED_AT})?(?![\w$]|\s*,))?")


# ---- statements ---------------------------------------------------------------------------

# A PTX identifier: a letter then [\w$]*, or one of _ $ % then [\w$]+.
_IDENT = r"[A-Za-z][\w$]*|[_$%][\w$]+"
_LABEL = re.compile(rf"({_IDENT})\s*:(?!:)")
_GUARD = re.compile(rf"@\s*(!?)\s*({_IDENT})")
# An opcode: lower case, then dotted qualifiers (shared::cta, sp::2:4), which may stand apart
# (``tcgen05.st .sync``). Its operands may follow without a space (``.b32[%r1]``).
_OPCODE = re.compile(r"[a-z]\w*(?:\s*\.[\w:]+)*")
# Operands are separated by commas or joined by operators: two terms apart only by spaces mean
# an unknown token (``.loc ... is_stmt 0``) read as an opcode that absorbed what follows it.
_JUXTAPOSED = re.compile(r"[\w$%.:)\]}]\s+[\w$%\[{(]")
_SPACE = re.compile(r"\s*")
_OPERANDS = re.compile(r"[^;{}]*")
# Declarations and pragmas, the directives a body holds besides .loc; strings are emptied. A
# declaration needs its type; a declarator is a name, a register range (``%r<16>``) or an array.
_DECLARATOR = rf"(?:{_IDENT})(?:\s*<\s*{UINT}\s*>)?(?:\s*\[\s*(?:{UINT})?\s*\])*"
_DECLARATION = re.compile(
    rf"\.(?:reg|local|shared|param|const|global)(?:\s*\.(?:align\s+{UINT}|[\w:]+))+\s+"
    rf"({_DECLARATOR}(?:\s*,\s*{_DECLARATOR})*)"
)
_DECLARED = re.compile(rf"({_IDENT})(?:\s*<\s*({UINT})\s*>)?")
_PRAGMA = re.compile(r'\.pragma\s*""(?:\s*,\s*"")*')


@dataclass(frozen=True)
class Statement:
    """A statement of PTX code (``statements``). ``line``: the PTX line it starts on (after its
    labels); ``labels``: the labels placed right before it; ``scopes``: the ids of the brace
    scopes around it, innermost last (0 is the outermost); ``loc``: the (file index, line,
    column) of the latest ``.loc``, None before the first. An instruction has an ``opcode``
    (qualifiers joined), ``text`` (the opcode and its operands, without the guard, whitespace
    normalized) and possibly a ``guard`` (the predicate and the value it runs on); a
    declaration or pragma has only ``text``, which starts with ``.``, and a declaration names
    what it ``declares``: (name, count) for each name, the count of a register range
    (``%r<16>`` declares %r0 to %r15), else None; labels right before a brace or the end of the
    code are a statement with neither."""

    line: int
    labels: tuple[str, ...]
    scopes: tuple[int, ...]
    loc: tuple[int, int, int] | None
    text: str = ""
    opcode: str = ""
    guard: tuple[str, bool] | None = None
    declares: tuple[tuple[str, int | None], ...] = ()


def statements(code: str, first: int = 1) -> Iterator[Statement]:
    """The statements of ``code``, a kernel body or an inline-assembly fragment with comments
    and string contents removed (``first``: the PTX line it starts on), whatever the layout:
    labels (any number, each before ``:`` with or without spaces) attach to the next statement
    or brace, a brace at the start of a statement opens or closes a scope, and ``.loc``, which
    has no terminator, is followed by the next statement on the same line or the next one.
    Raises ``ValueError`` for what it cannot classify: a statement that is no label, brace,
    ``.loc``, declaration, pragma or instruction (lower-case opcode then operands up to ``;``
    outside the operand vectors), a brace that closes no scope, or code that ends inside a
    statement or scope. Every check reads a kernel through this function, so it never skips
    code that it does not understand."""
    scopes, opened, labels, loc = [0], 0, [], None
    at, line, counted = 0, first, 0

    def line_at(index: int) -> int:
        nonlocal line, counted
        line, counted = line + code.count("\n", counted, index), index
        return line

    while (at := _SPACE.match(code, at).end()) < len(code):
        here, char = line_at(at), code[at]
        if char in "{}":
            if labels:  # they precede the scope, or end the scope that the brace closes
                yield Statement(here, tuple(labels), tuple(scopes), loc)
                labels = []
            if char == "{":
                opened += 1
                scopes.append(opened)
            elif len(scopes) == 1:
                raise ValueError(f"PTX line {here}: unbalanced closing brace")
            else:
                scopes.pop()
            at += 1
            continue
        if label := _LABEL.match(code, at):
            labels.append(label[1])
            at = label.end()
            continue
        if directive := LOC.match(code, at):
            loc = location(directive, here) or loc
            at = directive.end()
            continue
        guard = None
        if match := _GUARD.match(code, at):
            guard, at = (match[2], not match[1]), _SPACE.match(code, match.end()).end()
        end = _statement_end(code, at, here)
        if code[at] == "." and guard is None:
            text = " ".join(code[at:end].split())
            declaration = _DECLARATION.fullmatch(text)
            if not (declaration or _PRAGMA.fullmatch(text)):
                raise ValueError(f"PTX line {here}: unsupported directive {text[:80]!r}")
            names = [_DECLARED.match(item.strip()) for item in declaration[1].split(",")] if declaration else []
            declares = tuple((name[1], integer(name[2]) if name[2] else None) for name in names)
            yield Statement(here, tuple(labels), tuple(scopes), loc, text, declares=declares)
        else:
            opcode = _OPCODE.match(code, at, end)
            operands = " ".join(code[opcode.end() if opcode else at : end].split())
            if opcode is None or operands.startswith(".") or _JUXTAPOSED.search(operands):
                raise ValueError(f"PTX line {here}: unparsed statement {code[at:end][:80]!r}")
            name = "".join(opcode[0].split())
            yield Statement(here, tuple(labels), tuple(scopes), loc, f"{name} {operands}".rstrip(), name, guard)
        labels, at = [], end + 1
    if labels:
        yield Statement(line_at(len(code)), tuple(labels), tuple(scopes), loc)
    if len(scopes) > 1:
        raise ValueError(f"PTX line {line_at(len(code))}: unclosed brace")


def _statement_end(code: str, at: int, line: int) -> int:
    """The index of the ``;`` that ends the statement starting at ``code[at]``, past the braces
    of operand vectors."""
    depth = 0
    while (at := _OPERANDS.match(code, at).end()) < len(code):
        char = code[at]
        if char == ";" and depth == 0:
            return at
        depth += 1 if char == "{" else -1 if char == "}" else 0
        if depth < 0 or char == ";":
            raise ValueError(f"PTX line {line}: unfinished statement before {char!r}")
        at += 1
    raise ValueError(f"PTX line {line}: unfinished statement at the end of the code")


def location(match: re.Match[str], line: int) -> tuple[int, int, int] | None:
    """The (file index, line, column) of a ``.loc`` directive; None for a ``.loc_intermediate``
    (the secondary debug table does not change the primary location)."""
    intermediate = match[1] == "loc_intermediate"
    if match[2] is None or (intermediate and match[5]):
        raise ValueError(f"PTX line {line}: unparsed .{match[1]} directive {match.string[match.start() :][:80]!r}")
    return None if intermediate else tuple(map(integer, match.group(2, 3, 4)))


_COMMENTS_AND_STRINGS = re.compile(r'("(?:[^"\\\n]|\\.)*")|//[^\n]*|/\*.*?\*/', re.DOTALL)


def strip_comments(ptx: str, *, keep_strings: bool) -> str:
    def replace(match):
        if match[1] is not None:
            return match[1] if keep_strings else '""'
        return " " + "\n" * match[0].count("\n")

    return _COMMENTS_AND_STRINGS.sub(replace, ptx)


_INTEGER = re.compile(rf"(-?)({UINT})U?$")


def integer(text: str) -> int | None:
    """The value of a PTX integer literal (decimal, hexadecimal, octal or binary), else None."""
    literal = _INTEGER.match(text)
    if not literal:
        return None
    digits = literal.group(2)
    prefixed = {"0x": 16, "0b": 2}.get(digits[:2].lower())
    value = int(digits[2:], prefixed) if prefixed else int(digits, 8 if digits[0] == "0" else 10)
    return -value if literal.group(1) else value
