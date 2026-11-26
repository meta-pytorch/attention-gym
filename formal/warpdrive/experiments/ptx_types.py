"""Static operand dialect for the concrete launch explorer, including dead instructions.

This is an admission check, not a PTX assembler. Registers have exact widths; operand
forms outside the modeled subset are rejected even if ptxas would accept them. Dynamic
address provenance, definedness, collective participation and effects belong to the explorer.
"""

from __future__ import annotations

import re

from .ptx_program import Program

TMA = "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint"

# Arity is the signature length. D/R require declared destination/source registers;
# U accepts a register or an unsigned decimal bit pattern. Other forms are closed
# operand classes or literal control fields. Negative scalars need width-dependent
# normalization in the interpreter; only the all-lane mask currently admits -1.
_SIGNATURES = {
    "add.s32": "D32 U32 U32",
    "add.s64": "D64 U64 U64",
    "bar.sync": "0",
    "bra": "label",
    "cvt.f32.bf16": "D32 R16",
    "cvta.param.u64": "D64 R64",
    "elect.sync": "elected -1",
    "fence.mbarrier_init.release.cluster": "",
    "fence.proxy.async.shared::cta": "",
    "fma.rn.f32": "D32 F32 F32 F32",
    "ld.param.b32": "D32 param32",
    "ld.param.b64": "D64 param64",
    "ld.shared.b16": "D16 smem",
    "mbarrier.arrive.expect_tx.shared.b64": "D64 smem U32",
    "mbarrier.arrive.shared.b64": "D64 smem U32",
    "mbarrier.init.shared.b64": "smem U32",
    "mov.b32": "D32 movB32",
    "mov.b64": "D64 movB64",
    "mov.pred": "P movPred",
    "mov.u32": "D32 movU32",
    "mov.u64": "D64 movU64",
    "mul.wide.u32": "D64 U32 U32",
    "neg.s32": "D32 U32",
    "not.pred": "P P",
    "or.pred": "P P P",
    "rem.s32": "D32 U32 U32",
    "ret": "",
    "selp.b32": "D32 U32 U32 P",
    "setp.eq.b32": "P U32 U32",
    "setp.gt.u32": "P U32 U32",
    "setp.lt.s32": "P U32 U32",
    "setp.lt.s64": "P U64 U64",
    "setp.ne.b32": "P U32 U32",
    "shfl.sync.idx.b32": "D32 R32 0 31 -1",
    "shl.b32": "D32 U32 U32",
    "shr.u32": "D32 U32 U32",
    "st.global.b32": "gmem R32",
    "sub.rn.f32.bf16": "D32 R16 F32",
    "sub.s64": "D64 U64 U64",
    TMA: "smem tensor2d smem R64",
    "wait": "smem R32",
    "xor.b32": "D32 U32 U32",
}


def _uint(text: str, width: int) -> bool:
    return bool(re.fullmatch(r"(?:0|[1-9][0-9]{0,19})", text)) and int(text) < 1 << width


def check_types(program: Program) -> None:
    """Raise ValueError at the first instruction outside the typed launch dialect."""
    params = {p.name: p for p in program.params}
    regs = program.regs

    def accepts(form: str, arg: str) -> bool:
        kind = regs.get(arg)
        match form:
            case "D16" | "D32" | "D64" | "R16" | "R32" | "R64":
                return kind == "b" + form[1:]
            case "U32" | "U64":
                return kind == "b" + form[1:] or _uint(arg, int(form[1:]))
            case "F32":
                return kind == "b32" or bool(re.fullmatch(r"0f[0-9A-Fa-f]{8}", arg))
            case "P":
                return kind == "pred"
            case "movPred":
                return kind == "pred" or arg in ("0", "1")
            case "movB32":
                return accepts("U32", arg) or arg == program.shared
            case "movB64":
                return accepts("U64", arg) or arg == program.params[0].name
            case "movU32":
                return accepts("U32", arg) or arg in ("%tid.x", "%laneid")
            case "movU64":
                return accepts("U64", arg) or arg == "%clock64"
            case "elected":
                lane, sep, pred = arg.partition("|")
                return bool(sep) and regs.get(lane) == "b32" and regs.get(pred) == "pred"
            case "smem" | "gmem":
                # PTX instruction displacements are signed 32-bit byte offsets. Only
                # nonnegative offsets are modeled. Alignment uses the dynamic base.
                m = re.fullmatch(r"\[(%\w+)(?:\+([0-9]+))?\]", arg)
                return (
                    m is not None
                    and regs.get(m[1]) == ("b32" if form == "smem" else "b64")
                    and (m[2] is None or _uint(m[2], 31))
                )
            case "tensor2d":
                m = re.fullmatch(r"\[(%\w+),\{(%\w+),(%\w+)\}\]", arg)
                return m is not None and tuple(map(regs.get, m.groups())) == ("b64", "b32", "b32")
            case "param32" | "param64":
                # The binding loads only the first field, never bytes at a displacement.
                p = params.get(arg[1:-1]) if arg.startswith("[") and arg.endswith("]") else None
                width = int(form[5:]) // 8
                return (
                    p is not None
                    and p.align >= width
                    and p.size >= width
                    and (p.kind == "b8" or p.size == width)
                )
            case "hint":
                return _uint(arg, 32)
            case "label":
                return True  # Program.parse resolves the label to ins.target.
            case "0" | "31" | "-1":
                return arg == form
        raise AssertionError(f"unknown operand class: {form}")

    in_prefix = True
    for ins in program.code:
        where = f"PTX line {ins.line}, {ins.op}"
        if ins.op not in _SIGNATURES:
            raise ValueError(f"{where}: unsupported opcode")
        if ins.guard is not None and (ins.op != "bra" or regs.get(ins.guard[0]) != "pred"):
            raise ValueError(f"{where}: only branches may have a predicate guard")
        if ins.op == "bra" and (ins.target is None or not 0 <= ins.target < len(program.code)):
            raise ValueError(f"{where}: unresolved branch")
        if ins.op == "shfl.sync.idx.b32" and not in_prefix:
            raise ValueError(f"{where}: shuffle outside converged entry prefix")
        if ins.op in ("bra", "ret"):
            in_prefix = False
        forms = _SIGNATURES[ins.op].split()
        if ins.op == "wait" and len(ins.args) == 3:
            forms.append("hint")
        if len(ins.args) != len(forms):
            raise ValueError(f"{where}: expected {len(forms)} operands, got {len(ins.args)}")
        for form, arg in zip(forms, ins.args, strict=True):
            if not accepts(form, arg):
                raise ValueError(f"{where}: expected {form}, got {arg}")
