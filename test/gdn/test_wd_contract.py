"""Launch contracts of the warpdrive backend: exact dtype names, split-table geometry, op
geometry and the GDN launch bundles' plan buffers, all rejected before anything compiles.
Runs on the ``[linear]`` CuTeDSL floor."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch

pytest.importorskip("cutlass.cute", reason="the warpdrive backend requires CuTeDSL")

import cutlass

from attn_gym.linear._delta_rule.warpdrive import (
    common,
    contract,
    gdn_bprop,
    gdn_recompute,
    gdn_summary,
    gdn_tinv,
    work_tables,
)
from attn_gym.linear._delta_rule.warpdrive.bundles import (
    gdn_chain_backward,
    gdn_warmup_backward,
)
from attn_gym.linear._delta_rule.warpdrive.drivers import gdn

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA tensors")
TOKENS, HEADS, DIM = 128, 2, 128


def reached_compiler(*args, **kwargs):
    raise RuntimeError("reached the compiler")


# The builders select warm launches through jit_cache.by_args before compiling.
reached_compiler.by_args = reached_compiler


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


def packed(*shape, dtype=torch.bfloat16):
    return torch.zeros(*shape, dtype=dtype, device="cuda")


def misaligned(tensor):
    storage = torch.empty(tensor.numel() + 8, dtype=tensor.dtype, device=tensor.device)
    return storage[1 : 1 + tensor.numel()].view_as(tensor)


def run_gdn_backward(tokens, beta_dtype=torch.float32):
    q, k, v, do = (packed(1, tokens, HEADS, DIM) for _ in range(4))
    gate = packed(1, tokens, HEADS, dtype=torch.float32)
    beta = packed(1, tokens, HEADS, dtype=beta_dtype)
    cu = torch.tensor([0, tokens], dtype=torch.int32, device="cuda")
    gdn.gdn_backward(q, k, v, gate, beta, do, cu, scale=DIM**-0.5)


@needs_cuda
@pytest.mark.parametrize(
    "invalid", [None, "n_tiles", "checkpoint_rows", "tinv_rows", "work_fields", "slot_width", "dq", "dstate_in"]
)
def test_gdn_warmup_backward_rejects_invalid_plan_buffers(monkeypatch, invalid):
    """The real uncut plan reaches the compiler; corrupting one of its buffers fails before
    compiling."""
    monkeypatch.setattr(gdn_warmup_backward, "_compile_warmup_backward", reached_compiler)
    build_plan = gdn.BackwardPlan.build
    monkeypatch.setattr(gdn.BackwardPlan, "build", lambda *a, **kw: replace(build_plan(*a, **kw), chain=None))
    build = gdn.build_warmup_backward

    def corrupt(**kwargs):
        if invalid == "n_tiles":
            kwargs["n_tiles"] += 1
        elif invalid == "checkpoint_rows":
            kwargs["checkpoints"] = kwargs["checkpoints"][:1]
        elif invalid == "tinv_rows":
            kwargs["tinv"] = kwargs["tinv"][:1]
        elif invalid == "dstate_in":
            kwargs["dstate_in"] = packed(1, HEADS, DIM, DIM // 2)
        elif invalid == "work_fields":
            kwargs["work_items"] = kwargs["work_items"][:, :8]
        elif invalid == "slot_width":
            slots = kwargs["tma_slots"]
            kwargs["tma_slots"] = slots.reshape(-1, slots.shape[1] // 2)
        elif invalid == "dq":
            kwargs["dq"] = misaligned(kwargs["dq"])
        return build(**kwargs)

    monkeypatch.setattr(gdn, "build_warmup_backward", corrupt)
    with pytest.raises(RuntimeError if invalid is None else ValueError):
        run_gdn_backward(TOKENS)


@needs_cuda
def test_gdn_warmup_backward_rejects_low_precision_beta_before_compiling(monkeypatch):
    monkeypatch.setattr(gdn_warmup_backward, "_compile_warmup_backward", reached_compiler)
    build_plan = gdn.BackwardPlan.build
    monkeypatch.setattr(gdn.BackwardPlan, "build", lambda *a, **kw: replace(build_plan(*a, **kw), chain=None))
    with pytest.raises(TypeError, match="beta, dgate and dbeta must be fp32"):
        run_gdn_backward(TOKENS, beta_dtype=torch.bfloat16)


@needs_cuda
@pytest.mark.parametrize("invalid", [None, "chain_rows", "summary_items"])
def test_gdn_chain_backward_rejects_invalid_plan_buffers(monkeypatch, invalid):
    """The real chain plan reaches the compiler; corrupting one of its buffers fails before
    compiling."""
    monkeypatch.setattr(gdn_chain_backward, "_compile_chain_backward_head", reached_compiler)
    cost = gdn.CHAIN_COST_BWD[128]
    monkeypatch.setitem(gdn.CHAIN_COST_BWD, 128, cost._replace(overhead_tokens=0))
    build = gdn.build_chain_backward

    def corrupt(**kwargs):
        assert kwargs["piece_slots"] > 1
        if invalid == "chain_rows":
            kwargs["chain_rows"] = 3
        elif invalid == "summary_items":
            kwargs["work_items_summary"] = kwargs["work_items_summary"][:1]
        return build(**kwargs)

    monkeypatch.setattr(gdn, "build_chain_backward", corrupt)
    with pytest.raises(RuntimeError if invalid is None else ValueError):
        run_gdn_backward(16384)


@needs_cuda
@pytest.mark.parametrize("dim", [64, 128])
@pytest.mark.parametrize(
    "lengths, chained",
    [([1], False), ([1] * 200, False), ([63, 0, 65], False), ([16384], False), ([16384], True), ([8192] * 2, True)],
)
def test_backward_int64_decision_covers_every_buffer(monkeypatch, lengths, chained, dim):
    """The decision reads each floating-point buffer, or one that is compact and no larger than the
    checkpoints it does read."""
    monkeypatch.setitem(gdn.CHAIN_COST_BWD, dim, gdn.CHAIN_COST_BWD[dim]._replace(overhead_tokens=0))
    if not chained:
        build_plan = gdn.BackwardPlan.build
        monkeypatch.setattr(gdn.BackwardPlan, "build", lambda *a, **kw: replace(build_plan(*a, **kw), chain=None))
    bundle = gdn_chain_backward if chained else gdn_warmup_backward
    builder = "build_chain_backward" if chained else "build_warmup_backward"
    build = getattr(gdn, builder)
    buffers, read = {}, []

    def record_buffers(**kwargs):
        buffers.update(kwargs)
        return build(**kwargs)

    def record_read(*tensors):
        read.extend(tensors)
        raise RuntimeError("recorded")

    monkeypatch.setattr(gdn, builder, record_buffers)
    monkeypatch.setattr(bundle, "requires_int64_abi", record_read)
    tokens, sequences = sum(lengths), len(lengths)
    q, k, v, do = (packed(1, tokens, HEADS, dim) for _ in range(4))
    gate = packed(1, tokens, HEADS, dtype=torch.float32)
    # The backward accepts spare state rows, so its state gradient can outsize the checkpoints.
    state = packed(1, HEADS, dim, dim, dtype=torch.float32).expand(sequences + 1000, -1, -1, -1)
    cu = torch.tensor([0, *lengths], device="cuda").cumsum(0, dtype=torch.int32)
    with pytest.raises(RuntimeError, match="recorded"):
        gdn.gdn_backward(q, k, v, gate, gate, do, cu, scale=1.0, initial_state=state)

    checkpoints = buffers["checkpoints"]
    seen = {id(tensor) for tensor in read}
    assert id(checkpoints) in seen
    # Int32 tables and descriptor slots index in int64 or are bounded by construction.
    skipped = {
        name: tensor
        for name, tensor in buffers.items()
        if isinstance(tensor, torch.Tensor) and tensor.is_floating_point() and id(tensor) not in seen
    }
    assert {"dq", "dk", "dv", "dgate", "dbeta", "tinv"} <= skipped.keys()
    for name, tensor in skipped.items():
        assert tensor.is_contiguous() and tensor.numel() <= checkpoints.numel(), name
