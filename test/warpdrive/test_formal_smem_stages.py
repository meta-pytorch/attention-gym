"""Check the SmemStages contract against CPU CuTe allocations and refused certificates."""

import shutil

import pytest

pytest.importorskip("cutlass.cute")

import cutlass
from cutlass import cute
from cutlass._mlir import ir

from attn_gym.warpdrive.compat import SmemAllocator
from attn_gym.warpdrive.storage import SmemPlan, allocate, stage_extent
from formal.warpdrive.experiments.lean_certificate import PACKAGE, check_module

MODEL = "Warpdrive.SmemStages.Controls"
pytestmark = pytest.mark.skipif(
    not shutil.which("lake") or not (PACKAGE / ".lake/build/lib/lean/Warpdrive/SmemStages/Controls.olean").is_file(),
    reason="requires the pinned Lake on PATH and a built formal/warpdrive package",
)


def test_stage_families_match_lean():
    plan = SmemPlan()
    root = plan.buffer("root", cutlass.Float32, align=128)
    small = plan.buffer("small", cutlass.Uint8, align=8, stage_axis=0, overlaps=root)
    plan.buffer("wide", cutlass.BFloat16, align=128, overlaps=small)
    plan.buffer("short", cutlass.Int32, overlaps=root)
    plan.buffer("single", cutlass.Int32, overlaps=root)
    claims = []
    with ir.Context(), ir.Location.unknown():
        module = ir.Module.create()
        with ir.InsertionPoint(module.body):
            layouts = {
                "root": cute.make_layout((32, 3), stride=(1, 64)),
                "small": cute.make_layout((2, 8), stride=(16, 1)),
                "wide": cute.make_composed_layout(
                    cute.make_swizzle(3, 4, 3), 0, cute.make_layout((64, (1, 3)), stride=(1, (0, 64)))
                ),
                "short": cute.make_layout((32, 3), stride=(1, 16)),
                "single": cute.make_layout((32, 1)),
            }
            smem, resolved = SmemAllocator(), {}
            for name, buf in plan.buffers.items():
                res = resolved[name] = allocate(smem, buf, layouts[name], resolved)
                assert stage_extent(res.tensor, buf.stage_axis, name) == res.stages
                claims.append(f'def {name}View := (resolve inputs >>= (·.lookup "{name}")).get (by decide)')
                if name in ("short", "single"):
                    assert res.stage_stride is None
                else:
                    assert res.stage_stride is not None
                    # Request the declared alignment at every stage, not only at the root.
                    pitch = res.stage_stride * 8 // buf.dtype.width
                    claims.append(f"""
                        example : Profile {name}View ⟨{res.stages},{pitch}⟩ {buf.align} ∧
                            Contract {name}View {res.stages} {buf.align} := by
                          have h : Profile {name}View ⟨{res.stages},{pitch}⟩ {buf.align} := by
                            constructor <;> first | trivial | decide | exact ⟨by decide, by decide, by decide⟩
                          exact ⟨h, stageContract _ _ _ h⟩
                    """)
                spans = []
                for i in range(res.stages + 1):  # include the first out-of-range stage
                    span = res.stage_span(i)
                    spans.append("none" if span is None else f"some ⟨{span[0]}, {span[1]}⟩")
                claims.append(f"""
                    example : let v := {name}View
                      (v.root.name, v.root.bytes, v.layout.bytes v.dtype,
                       (List.range (v.layout.stage.foldl (fun n m => n * m.extent) 1 + 1)).map v.span?) =
                      ("{buf.root.name}", {resolved[buf.root.name].nbytes}, {res.nbytes}, [{", ".join(spans)}]) := by
                      decide
                """)
    # Independent transcription of the input modes, not of the interval calculation.
    inputs = f"""
        import {MODEL}
        open Warpdrive.SmemPlan Warpdrive.SmemStages
        def inputs : List Decl := [
          ⟨"root", .b32, 128, .owned 0, some ⟨[[⟨32,1⟩],[⟨3,64⟩]], .plain⟩, -1⟩,
          ⟨"small", .b8, 8, .overlaps "root", some ⟨[[⟨2,16⟩],[⟨8,1⟩]], .plain⟩, 0⟩,
          ⟨"wide", .b16, 128, .overlaps "small", some ⟨[[⟨64,1⟩],[⟨1,0⟩,⟨3,64⟩]], .sw343⟩, -1⟩,
          ⟨"short", .b32, 16, .overlaps "root", some ⟨[[⟨32,1⟩],[⟨3,16⟩]], .plain⟩, -1⟩,
          ⟨"single", .b32, 16, .overlaps "root", some ⟨[[⟨32,1⟩],[⟨1,0⟩]], .plain⟩, -1⟩]
    """
    refused = """
        example : ¬ Profile shortView ⟨3,16⟩ 16 := fun h => absurd h.pitch (by decide)
        example : ∀ m, ¬ Profile singleView m 16 := by
          intro m h
          have stage := h.stage
          change [] = [m] at stage
          contradiction
    """
    check_module("\n".join([inputs, *claims, refused]), (MODEL,), None)
