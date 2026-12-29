"""Certificates for ``wdcheck``, the compiled PTX translation validator (``formal/warpdrive/Tier2.md``).

``export(kernel)`` joins the channel views of ``certify`` with where the kernel put each channel in SMEM.
Nothing here is trusted: ``wdcheck`` re-checks the views and proves the layout against the PTX, so a
mistake can only make it refuse a kernel::

    with capture_ptx(tmp) as out:
        compile_gemm.__wrapped__(op)
    print(tier2_export.run(next(out.glob("*.ptx")), op).stdout)
"""

from __future__ import annotations

import json
import re
import subprocess
import tempfile
from dataclasses import replace
from pathlib import Path

from attn_gym.warpdrive import certify, tracing
from attn_gym.warpdrive.certify import Certificate, CertificateError, Op, View
from attn_gym.warpdrive.channels import SIDES, Tma

WDCHECK = certify.PACKAGE / ".lake" / "build" / "bin" / "wdcheck"
_FENCE_KIND = {text: kind for kind, text in certify.FENCES.items()} | {".bulkCommit": "bulk_commit"}


def export(kernel, *, steady_loads: bool = False) -> dict:
    """``kernel``'s certificate as JSON data. Raises ``CertificateError`` without a trace.

    ``steady_loads`` says that the lanes of a warp read the same values wherever their shared control flow depends on
    memory: nothing writes the kernel's work schedule while it runs, and a schedule handed over in SMEM arrives whole. ``wdcheck`` cannot check this and lists it when a verdict needs it."""
    cert: Certificate = certify.certify(kernel)
    uncovered = dict(cert.uncovered)
    prefix = _before_barriers(kernel)
    base = sum(buf[1] for buf in prefix)
    offsets, size = _smem_layout(kernel, base)
    channels = []
    for view in cert.views:
        # An access or completion this adds is checked against the PTX like any other.
        view, name = certify.assume_hand_fences(view), _name(view)
        if kernel._ws_chans[view.channel].buffers and _in_tmem(view):
            # What the channel hands over in SMEM can be judged alone; the verdict says that it is a part.
            uncovered[f"{name}.tmem"] = "TMEM is judged only for a channel that hands over nothing else"
            view, name = _smem_part(view), f"{name}.smem"
        if why := _unsupported(kernel, view):
            uncovered[name] = why
            continue
        chan = kernel._ws_chans[view.channel]
        if _per_stage(chan, view):
            parts = [_channel(kernel, view, name, offsets, base, i) for i in range(chan.n)]
            channels.append({"name": name, "parts": parts})
        else:
            channels.append(_channel(kernel, view, name, offsets, base))
    return {
        "kernel": cert.kernel,
        "threads": kernel.num_threads,
        "size": size,
        "buffers": prefix
        + [
            [offsets[name], nbytes, buf.stages]
            for name, buf in kernel._ws_results.smem.items()
            if (nbytes := _stage_bytes(buf)) is not None
        ],
        "channels": channels,
        "uncovered": [{"name": name, "why": why} for name, why in uncovered.items()],
        "steadyLoads": steady_loads,
    }


def _name(view: View) -> str:
    return view.channel if view.slot is None else f"{view.channel}[{view.slot}]"


def _in_tmem(view: View) -> bool:
    return any(op.kind == "use" and op.effect.storage == "tmem" for role in view.roles for op in role.ops)


def _smem_part(view: View) -> View:
    """``view`` without its accesses to TMEM."""
    keep = [[op for op in role.ops if op.kind != "use" or op.effect.storage != "tmem"] for role in view.roles]
    return replace(view, roles=[replace(role, ops=ops) for role, ops in zip(view.roles, keep, strict=True)])


def _bound(chan, side: str, view: View) -> list:
    """The roles on one side of the view's channel, or of its slot."""
    return [ri for ri, slot in chan.bound(side) if slot in (None, view.slot)]


def _unsupported(kernel, view: View) -> str | None:
    """Why ``wdcheck`` has no model for the channel, or None."""
    chan = kernel._ws_chans[view.channel]
    why = _unmodeled(kernel, chan, view)
    warps = [side for side in SIDES if any(_mech(chan, side, ri) == "Warps" for ri in _bound(chan, side, view))]
    if why is None and warps and _in_tmem(view):
        why = "wdcheck does not follow the TMEM accesses of the lanes that are not elected"
    return why and "".join(f"its {side} side signals through Warps, and " for side in warps) + why


def _mech(chan, side: str, ri) -> str:
    return certify.alias.mech_name(chan.mechanism(side, ri.role))


def _per_stage(chan, view: View) -> bool:
    """A simple SMEM handoff can be checked one physical stage at a time if the lanes
    rotate by stage, or one lane can hold two stages. Each stage must always have the
    same participants. The checker then proves all epochs of that stage, independently.
    """
    if view.slot is not None or not chan.buffers or _in_tmem(view):
        return False
    split = any(op.lease for role in view.roles for op in role.ops)
    for side in SIDES:
        for ri in _bound(chan, side, view):
            first, stride = chan.epoch_walk(side, ri)
            if chan.n % stride or _mech(chan, side, ri) not in ("Threads", "CpAsync"):
                return False
            split |= (first, stride) != (0, 1)
        if len(view.effects(side)) != 1:
            return False
    return split


def _unmodeled(kernel, chan, view: View) -> str | None:
    ops = [op for role in view.roles for op in role.ops]
    if kernel.cluster.size > 1:
        return "clusters are outside the single-CTA PTX semantics"
    split = _per_stage(chan, view)
    for side in SIDES:
        bound = _bound(chan, side, view)
        if not bound or (not split and any(chan.epoch_walk(side, ri) != (0, 1) for ri in bound)):
            return f"not every role on its {side} side joins every epoch"
        for ri in bound:
            mech = _mech(chan, side, ri)
            if mech in ("Tma", "Umma") and ri.num_warps != 1:
                return f"{ri.name} elects one lane in each of {ri.num_warps} warps"
    if any(op.kind == "retire" or (op.lease and not split) for op in ops):
        return "a lane holds two stages or drops one without a signal"
    if _in_tmem(view) and chan.n != 1:
        return f"the PTX semantics has one TMEM cell, which cannot tell its {chan.n} stages apart"
    if not chan.buffers and not isinstance(chan.producer, Tma) and not _in_tmem(view):
        return "the certificate names no storage for it"
    ours = {buf.name for buf in chan.buffers.values()}
    for name, buf in kernel._ws_smem_buffers.items():
        if name not in ours and any(kernel._ws_smem_buffers[b].root is buf.root for b in ours):
            return f"its stages share bytes with {name}, which the channel does not hand over"
    for buf in chan.buffers.values():
        if _stage_bytes(kernel._ws_results.smem[buf.name]) is None:
            return f"the stages of {buf.name} are not contiguous static byte ranges"
    return None


def _stage_bytes(buf) -> int | None:
    """Bytes of each of the buffer's contiguous stages, or None if they are not static byte ranges."""
    if buf.stages == 1:
        return buf.nbytes
    return buf.stage_bytes if buf.stage_stride == buf.stage_bytes else None


def _before_barriers(kernel) -> list[list[int]]:
    """Whole byte arrays allocated ahead of begin_roles in the same SMEM partition.
    Only propose a prefix when its end and the barrier array can both be identified.
    As for all of _smem_layout, the verdict names the actual PTX offsets it checked.
    """
    if kernel._ws_ir is None:
        return []
    _, barriers = kernel._barrier_plan()
    prefix, end = [], 0
    arrays = re.findall(
        r'"cute\.memref\.alloca".*?-> !cute\.memref<i8, smem, align<(\d+)>, "(\d+):1">', kernel._ws_ir.text
    )
    for align, nbytes in arrays:
        align, nbytes = int(align), int(nbytes)
        if (align, nbytes) == (8, 8 * max(1, barriers)):
            return prefix if end % 8 == 0 else []
        if end % align:
            return []
        prefix.append([end, nbytes, 1])
        end += nbytes
    return []


def _smem_layout(kernel, base: int) -> tuple[dict[str, int], int]:
    """Each buffer's offset and the bytes in use, replaying ``begin_roles``' allocations in order. The
    compiler places them; ``wdcheck`` sees the real addresses and refuses a layout that is not this one."""
    _, barriers = kernel._barrier_plan()
    end = base + 8 * max(barriers, 1)
    if kernel.trace_backend == "globaltimer":
        end += 8 * len(kernel._ws_roles) * tracing.MAX_DEPTH
    if any(ri.uses_tmem for ri in kernel._ws_roles):
        end += 4
    offsets = {}
    for name, buf in kernel._ws_smem_buffers.items():
        if buf.overlaps is not None:
            offsets[name] = offsets[buf.root.name]
            continue
        nbytes = kernel._ws_results.smem[name].nbytes
        if nbytes is None:
            raise CertificateError(f"SMEM buffer {name} has no static size")
        offsets[name] = -(-end // buf.align) * buf.align
        end = offsets[name] + nbytes
    return offsets, end


def _channel(kernel, view: View, name: str, offsets: dict[str, int], base: int, stage: int | None = None) -> dict:
    chan = kernel._ws_chans[view.channel]
    index = {role.name: i for i, role in enumerate(view.roles)}

    def joins(side, ri):
        first, stride = chan.epoch_walk(side, ri)
        return stage is None or stage % stride == first

    crews = {
        side: [
            {
                "role": index[ri.name],
                "first": 32 * ri.first_warp,
                "lanes": ri.num_threads,
                "mech": _mech(chan, side, ri).lower(),
            }
            for ri in _bound(chan, side, view)
            if joins(side, ri)
        ]
        for side in SIDES
    }
    tables = {name: json.loads(view.chan[name]) for name in ("depth", "fullTo", "emptyTo", "fill", "word", "pair")}
    # A slot is a ring of one stage.
    slot = view.slot or 0
    roles = [
        {"ranks": list(role.ranks), "lanes": role.lanes, "body": {"kind": "block", "body": _block(role.ops, 0)}}
        for role in view.roles
    ]
    if stage is not None:
        slot = stage
        tables["depth"] = 1
        # A one-stage role repeats one take/use/close. refine allows more uses of the
        # same effect. No role is trusted: wdcheck matches every access and signal.
        for role in roles:
            role["body"] = {"kind": "block", "body": []}
        for side, bound in crews.items():
            for seat in bound:
                roles[seat["role"]]["body"] = {
                    "kind": "loop",
                    "body": [
                        {"kind": "take", "side": side},
                        {"kind": "use", "side": side, "lease": 0, "effect": _effect(view.effects(side)[0])},
                        {"kind": "close", "side": side, "lease": 0},
                    ],
                }
    stages = [(offsets[buf.name], _stage_bytes(kernel._ws_results.smem[buf.name])) for buf in chan.buffers.values()]
    return {
        "name": name,
        "fresh": chan.wait != "reuse",
        "tx": chan.producer.tx_bytes if isinstance(chan.producer, Tma) and not chan.buffers else None,
        "full": base + kernel.barrier_offset(view.channel, "full") + 8 * slot,
        "empty": base + kernel.barrier_offset(view.channel, "empty") + 8 * slot,
        # Two buffers may be views of the same bytes.
        "bufs": [[start + slot * nbytes, nbytes] for start, nbytes in dict.fromkeys(stages)],
        "tmem": _in_tmem(view),
        **crews,
        "view": {
            "chan": {
                **tables,
                "scope": chan.remote_scope,
                **{
                    f"{side}s": [{"role": c["role"], "first": 0, "stride": 1, "mech": c["mech"]} for c in bound]
                    for side, bound in crews.items()
                },
                "writes": [_effect(e) for e in view.effects("producer")],
                "reads": [_effect(e) for e in view.effects("consumer")],
            },
            "roles": roles,
        },
    }


def _effect(effect) -> dict:
    return {"storage": effect.storage, "agent": effect.agent, "write": effect.write}


def _block(ops: list[Op], depth: int) -> list[dict]:
    """``certify._block`` as data."""
    out, k = [], 0
    while k < len(ops):
        if len(ops[k].where) == depth:
            out.append(_op(ops[k]))
            k += 1
            continue
        end = certify._region_end(ops, k, depth)
        kind = "maybe" if ops[k].where[depth][1] == "if" else "loop"
        out.append({"kind": kind, "body": _block(ops[k:end], depth + 1)})
        k = end
    return out


def _op(op: Op) -> dict:
    if op.kind == "fence":
        out = {"kind": "fence"}
        if op.fence in _FENCE_KIND:
            out["fence"] = _FENCE_KIND[op.fence]
        else:
            out |= {"fence": "bulk_wait", "groups": int(op.fence.removeprefix(".bulkWait "))}
    else:
        out = {"kind": op.kind, "side": op.side}
        if op.kind != "take":
            out["lease"] = op.lease
        if op.kind == "use":
            out["effect"] = _effect(op.effect)
    return {"kind": "maybe", "body": [out]} if op.optional else out


def run(ptx: Path | str, kernel, *, steady_loads: bool = False) -> subprocess.CompletedProcess:
    """``wdcheck`` on ``ptx`` with ``kernel``'s certificate. Exit status 0: no channel is refused."""
    if not WDCHECK.is_file():
        raise CertificateError("wdcheck is not built: run `lake build wdcheck` in formal/warpdrive")
    with tempfile.NamedTemporaryFile("w", suffix=".cert.json") as f:
        json.dump(export(kernel, steady_loads=steady_loads), f)
        f.flush()
        return subprocess.run([WDCHECK, ptx, f.name], text=True, capture_output=True, check=False)
