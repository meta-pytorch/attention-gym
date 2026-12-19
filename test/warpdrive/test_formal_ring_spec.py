"""Compare CPU observations of CUTLASS/Warpdrive to the actual Lean definitions, not a Python oracle."""

import inspect
import shutil
from itertools import pairwise

import pytest

pytest.importorskip("cutlass.cute")

from cutlass import pipeline
from cutlass._mlir import ir
from cutlass.pipeline import helpers

from attn_gym.warpdrive import channels
from attn_gym.warpdrive.protocol import RoleTrace
from formal.warpdrive.experiments.lean_certificate import PACKAGE, check_module

MODEL = "Warpdrive.RingFifo.Controls"
pytestmark = pytest.mark.skipif(
    not shutil.which("lake") or not (PACKAGE / ".lake/build/lib/lean/Warpdrive/RingFifo/Controls.olean").is_file(),
    reason="requires the pinned Lake on PATH and a built formal/warpdrive package",
)


@pytest.fixture
def host_branches(monkeypatch):
    """Execute the actual Python method body and its selected branch on constant DSL scalars."""

    def host_if(cond, then_body, else_body=None, inputs=(), *types, **kwargs):
        branch = then_body if cond.value else else_body
        if branch is not None:
            return branch(*inputs)

    monkeypatch.setattr(pipeline.PipelineState, "advance", inspect.unwrap(pipeline.PipelineState.advance))
    monkeypatch.setattr(helpers, "if_generate", host_if)
    monkeypatch.setattr(channels, "if_generate", host_if)


def cursor_check(depth: int, side: str, rows: list[tuple[int, int]]) -> str:
    """Lean computes the initial cursor and every successor; rows came from the source object."""
    initial = f"(({{}} : State).{side}Index, ({{}} : State).{side}Phase)"
    checks = [f"example : {initial} = {rows[0]} := rfl"]
    for (index, phase), successor in pairwise(rows):
        checks.append(f"example : advance {depth} {index} {phase} = {successor} := rfl")
    return "\n".join(checks)


def check_rows(claims: list[str]) -> None:
    check_module("\n".join([f"import {MODEL}", "open Warpdrive.RingFifo", *claims]), (MODEL,), None)


def test_cutlass_cursor_matches_spec(host_branches):
    claims = []
    for depth in (1, 2, 3):
        for side, role in (("p", pipeline.PipelineUserType.Producer), ("c", pipeline.PipelineUserType.Consumer)):
            state = pipeline.make_pipeline_state(role, depth)
            rows = []
            for _ in range(3 * depth + 1):
                rows.append((state.index.value, state.phase.value))
                channels.advance_state(state, 1)
            claims.append(cursor_check(depth, side, rows))
    check_rows(claims)


def test_reuse_take_matches_spec(host_branches, monkeypatch):
    # Use real initialization, trace bookkeeping, _next, barrier selection and _wrapped. Only
    # the device poll is recorded rather than executed; no claim about its return or lowering.
    polls = []
    monkeypatch.setattr(channels, "_reuse_wait", lambda bar, bit: polls.append((bar.value, bit.value)))
    depth = 2  # the only implemented reuse profile
    ring = channels.Ring(depth, channels.Tma(64), channels.Threads, wait="reuse", release_fence="smem_async")
    ring.name = "ring"
    state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, depth)
    claims, rows = [], []
    with ir.Context(), ir.Location.unknown():
        module = ir.Module.create()
        with ir.InsertionPoint(module.body):
            end = channels.ProducerEnd(ring, 0, {}, RoleTrace("producer", None), None, state)
            claims.append(f"example : ({{}} : State).wrapped = {str(bool(end._wrapped.value)).lower()} := rfl")
            for take in range(3 * depth + 1):
                old = str(bool(end._wrapped.value)).lower()
                polls.clear()
                index, bit, _ = end._take(None, None, "acquire", None)
                i, p = index.value, bit.value
                rows.append((i, p))
                new = str(bool(end._wrapped.value)).lower()
                # Arrange a passing EMPTY for this isolated transition. This checks whether the
                # call polled, where, and on which phase; it doesn't simulate the other end.
                s = f"take{take}"
                claims.append(f"""
                    def {s} : State := {{pIndex := {i}, pPhase := {p}, wrapped := {old}, empty := fun _ => {p + 1}}}
                    example : (if waitsOnEmpty .reuse {s} then [({depth} + {s}.pIndex, {s}.pPhase)] else []) =
                      {polls} := rfl
                    example : Step {depth} (Controls.barrier false) .reuse {s} {{{s} with holdP := true, wrapped := {new}}}
                      := .acquire rfl (fun _ => rfl)
                """)
    check_rows([cursor_check(depth, "p", rows), *claims])
