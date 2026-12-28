"""Launch contracts of the warpdrive backend: exact dtype names, split-table geometry, op
geometry, all rejected before anything compiles.
Runs on the ``[linear]`` CuTeDSL floor."""

from __future__ import annotations

import pytest
import torch

pytest.importorskip("cutlass.cute", reason="the warpdrive backend requires CuTeDSL")

import cutlass

from attn_gym._backends.arch import cutedsl_targets_rubin
from attn_gym.linear._delta_rule.warpdrive import (
    common,
    contract,
    gdn_bprop,
    gdn_recompute,
    gdn_summary,
    gdn_tinv,
    umma,
    work_tables,
)
from attn_gym.warpdrive.compat import Arch

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA tensors")


def reached_compiler(*args, **kwargs):
    raise RuntimeError("reached the compiler")


@pytest.mark.parametrize(("minor", "compact"), [(0, False), (3, False), (7, True)])
def test_compact_bprop_targets_only_long_rubin_loops(monkeypatch, minor, compact):
    if minor == 7 and not cutedsl_targets_rubin():
        pytest.skip("SM107 requires CuTeDSL 4.8+")
    arch = getattr(Arch, f"sm_10{minor}a")
    monkeypatch.setattr(umma.CuTeDSL._get_dsl(), "get_arch_enum", lambda: arch)
    assert umma.compact_bprop(128, 128) is compact
    for rows, width in ((64, 64), (64, 128), (128, 64), (128, 16)):
        assert not umma.compact_bprop(rows, width)


def test_dtype_names_are_exact():
    """Dtype names match exactly; a supported name inside another is rejected."""
    assert contract.get_dtype(torch.float16) is cutlass.Float16
    assert contract.get_dtype(torch.bfloat16) is cutlass.BFloat16
    for name in ("torch.bfloat16_suffix", "float", "float32x"):
        with pytest.raises(ValueError, match="Unsupported dtype"):
            contract.get_dtype(name)
    assert contract.dtype_name(torch.int64) == "int64"
    assert contract.dtype_name(cutlass.Float32) == "float32"
    assert contract.op_dtype_name(cutlass.BFloat16) == "bf16"


@pytest.mark.parametrize(("chunk", "route_dstate"), [(common.GDN_B_T, False), (common.KDA_B_T, True)])
def test_standalone_work_oracle_routes_tiled_heads(chunk, route_dstate):
    offsets = torch.tensor([0, 1, 1, chunk + 2], dtype=torch.int32)
    items, count = common.uncut_work_items(offsets, 1, 2, b_t=chunk, dstate_dst=route_dstate)
    assert count.tolist() == [4]
    # Sequence 2 spans two chunks, sequence 1 is empty, and each sequence owns two tile heads.
    assert items.tolist() == [
        [seq, head, 0, chunks, 0, chunks, start, end, seq, seq if route_dstate else -1]
        for seq, chunks, start, end in [(2, 2, 1, chunk + 2), (0, 1, 0, 1)]
        for head in (0, 1)
    ]


@needs_cuda
@pytest.mark.parametrize("invalid", ["tiles", "ideal", "chunks", "staging", "gate"])
def test_split_table_rejects_invalid_launch_geometry(monkeypatch, invalid):
    """Each malformed split launch fails with a ValueError before compiling."""
    monkeypatch.setattr(work_tables, "compile_split_table", reached_compiler)
    heads = 2
    gate = torch.zeros(32, heads, device="cuda")
    if invalid == "gate":
        gate = torch.zeros(32, heads, device="cuda", dtype=torch.float64)
    cu = torch.tensor([0, 32], dtype=torch.int32, device="cuda")
    rows = 1 if invalid == "chunks" else work_tables.chunk_scratch_rows(32, 1, 16)
    staging_rows = 1 if invalid == "staging" else 64
    with pytest.raises(ValueError):
        work_tables.build_split_table(
            gate,
            cu,
            torch.empty(rows, heads, device="cuda"),
            torch.empty(staging_rows, work_tables.WORK_ITEM_FIELDS, dtype=torch.int32).cuda(),
            torch.empty(1, dtype=torch.int32, device="cuda"),
            n_tiles=3 if invalid == "tiles" else heads,
            ideal_chunks=0 if invalid == "ideal" else 32,
            num_sms=148,
            b_t=16,
        )


@pytest.mark.parametrize(
    "build",
    [
        lambda: gdn_recompute.bundle_hook(cutlass.BFloat16, 96, 96, False, 148),
        lambda: gdn_summary.bundle_hook(cutlass.BFloat16, cutlass.Float32, 96, 128),
        lambda: gdn_tinv.bundle_hook(cutlass.BFloat16, 96, 148),
        lambda: gdn_bprop.bundle_hook(cutlass.BFloat16, 64, 128, True, True, True, 148),
        lambda: gdn_bprop.bundle_hook(cutlass.BFloat16, 96, 96, True, True, True, 148),
    ],
    ids=[
        "recompute-d_k",
        "summary-d_k",
        "tinv-d_k",
        "bprop-unequal-dims",
        "bprop-d_k",
    ],
)
def test_gdn_ops_reject_unsupported_geometry(build):
    """The GDN ops serve 64/128 head dims (d_k == d_v for the bprop) of natural-log gates."""
    with pytest.raises(ValueError):
        build()
