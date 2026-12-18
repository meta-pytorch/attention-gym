"""Every warpdrive GDN/KDA schedule rejects invalid packed cu_seqlens values on the device.

The first warpdrive kernel of each call checks the offsets (``work_tables.check_packed_offsets``):
the work table (uncut and d_v split), the split planner, the chain prologue, or the GDN T pass's
row table in the backward. The native KDA state summaries check in their Triton work selector.
Each case runs in a fresh subprocess because the device assert poisons
the CUDA context, so a case costs a process start plus its compiles: keep one case per launch
bundle and first checking kernel, and spread the invalid-offset classes (nonzero start,
decreasing, past the end, an end at int32 max) across them rather than crossing them.
``test_wd_paged_offsets.py`` covers the paged entries.
"""

from __future__ import annotations

import os
import subprocess
import sys

import pytest

from attn_gym._backends.arch import cuda_runs_sm100_kernels

pytest.importorskip("cutlass.cute", reason="the warpdrive backend requires CuTeDSL")

pytestmark = pytest.mark.skipif(
    not cuda_runs_sm100_kernels(),
    reason="the warpdrive GDN/KDA kernels require an SM100-family GPU",
)

# Runs the raw registered forward or backward op once with valid offsets, then with ``offsets``.
_OP_CODE = """
import torch
import torch.nn.functional as F
import attn_gym.linear.gdn.impl.warpdrive_ops
import attn_gym.linear.kda.impl.warpdrive_ops

family, direction, split, T, H = {family!r}, {direction!r}, {split!r}, {tokens!r}, {heads!r}
valid, offsets = {valid!r}, {offsets!r}
q = F.normalize(torch.randn(1, T, H, 128, device="cuda"), dim=-1).bfloat16()
k = F.normalize(torch.randn(1, T, H, 128, device="cuda"), dim=-1).bfloat16()
v = torch.randn(1, T, H, 128, device="cuda").bfloat16()
gate = -torch.rand((1, T, H, 128) if family == "kda" else (1, T, H), device="cuda") * 0.1
beta = torch.rand(1, T, H, device="cuda")
cu = torch.tensor(valid, dtype=torch.int32, device="cuda")
ops = torch.ops.attn_gym
if direction == "forward":
    op = getattr(ops, family + "_chunk_warpdrive_packed_fwd")
    # fastmath, nonempty, intra_chunk_dtypes, exact_recompute
    options = (True, False, "tf32", False) if family == "kda" else ()
    args = (q, k, v, gate, beta, None, cu, 128**-0.5, split, False, False, *options, 0)
else:
    backward = "local_bwd" if family == "kda" else "bwd"
    op = getattr(ops, family + "_chunk_warpdrive_packed_" + backward)
    args = (q, k, v, gate, beta, torch.randn_like(v), cu, split, 128**-0.5)
    if family == "kda":
        args += (True, "tf32")  # fastmath, intra_chunk_dtypes
op(*args)
torch.cuda.synchronize()
print("valid offsets completed", flush=True)
cu.copy_(torch.tensor(offsets, dtype=torch.int32, device="cuda"))
op(*args)
torch.cuda.synchronize()
"""

# The public chunk_gdn or chunk_kda entry with an initial state, optionally returning the final one.
_PUBLIC_CODE = """
import torch
import torch.nn.functional as F
from attn_gym.linear import chunk_gdn, chunk_kda

shape = (1, 8, 2, 128)
q = F.normalize(torch.randn(shape, device="cuda"), dim=-1).bfloat16()
k = F.normalize(torch.randn(shape, device="cuda"), dim=-1).bfloat16()
v = torch.randn(shape, device="cuda").bfloat16()
gate = -torch.rand(shape if {family!r} == "kda" else shape[:3], device="cuda")
beta = torch.rand(shape[:3], device="cuda")
cu = torch.tensor({valid!r}, dtype=torch.int32, device="cuda")
state = torch.zeros(({sequences}, 2, 128, 128), device="cuda")
entry = chunk_kda if {family!r} == "kda" else chunk_gdn
call = torch.compile(entry, fullgraph=True) if {compiled!r} else entry
kwargs = dict(
    initial_state=state,
    output_final_state={final_state!r},
    cu_seqlens=cu,
    kernel_options={{"backend": "warpdrive"}},
)
call(q, k, v, gate, beta, **kwargs)
torch.cuda.synchronize()
print("valid offsets completed", flush=True)
cu.copy_(torch.tensor({offsets!r}, dtype=torch.int32, device="cuda"))
call(q, k, v, gate, beta, **kwargs)
torch.cuda.synchronize()
"""

# A staged warpdrive KDA handle reused after its device offsets change (the forward summaries or
# the backward handle's reverse summaries), or the split summary builder called directly. Every
# summary builder checks the offsets in ``_Launch.prepare``, before anything else launches.
_SUMMARY_CODE = """
import torch
import torch.nn.functional as F
from attn_gym.linear._delta_rule.warpdrive.launchers.state_summary import build_warpdrive_state_summaries
from attn_gym.linear.kda.stages import chunk_kda_prepare, chunk_kda_prepare_backward

route, valid, offsets = {route!r}, {valid!r}, {offsets!r}
shape = (1, valid[-1], 2, 128)
q = F.normalize(torch.randn(shape, device="cuda"), dim=-1).bfloat16()
k = F.normalize(torch.randn(shape, device="cuda"), dim=-1).bfloat16()
v = torch.randn(shape, device="cuda").bfloat16()
gate = -torch.rand(shape, device="cuda") * 0.1
beta = torch.rand(shape[:3], device="cuda")
cu = torch.tensor(valid, dtype=torch.int32, device="cuda")
options = {{"backend": "warpdrive"}}
if route == "split_forward":
    # The builder itself, the split planner's caller, on the staged layout's operands.
    def run():
        return build_warpdrive_state_summaries(k, v, gate, beta, cu, bounds=bounds, intra_chunk_dtypes="tf32")
else:
    prepared = chunk_kda_prepare(q, k, v, gate, beta, cu_seqlens=cu, kernel_options=options)
    cu = prepared.saved.cu_seqlens
    if route == "forward":
        run = lambda: prepared.state_summaries(bounds)
    else:
        backward = chunk_kda_prepare_backward(
            prepared.saved, torch.randn_like(v), None, scale=prepared.scale, kernel_options=options
        )
        run = lambda: backward.state_grad_summaries(bounds)
bounds = torch.stack((cu[:-1], cu[1:]), dim=1).contiguous()

run()
torch.cuda.synchronize()
print("valid offsets completed", flush=True)
cu.copy_(torch.tensor(offsets, dtype=torch.int32, device="cuda"))
bounds.copy_(torch.stack((cu[:-1], cu[1:]), dim=1))
run()
torch.cuda.synchronize()
"""


def _assert_rejected(code: str) -> None:
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
        timeout=600,
        env={
            **{k: v for k, v in os.environ.items() if "COREDUMP" not in k},
            "CUDA_LAUNCH_BLOCKING": "1",
        },
    )
    assert "valid offsets completed" in result.stdout, result.stdout + result.stderr
    assert result.returncode != 0, "invalid packed offsets reached the warpdrive kernels"
    assert "invalid packed cu_seqlens" in result.stderr, result.stdout + result.stderr


def _chain_shape(family: str, direction: str) -> tuple[int, int]:
    """One sequence of ``(tokens, heads)`` that the driver's plan runs as a piece chain."""
    if family == "kda":
        from attn_gym.linear._delta_rule.warpdrive.drivers import kda as driver
    else:
        from attn_gym.linear._delta_rule.warpdrive.drivers import gdn as driver
    tokens, heads = 4096, 2
    if direction == "forward":
        assert driver.ForwardPlan.build(tokens, 1, heads, 128, "cuda").chain
    else:
        assert driver.BackwardPlan.build(tokens, 1, heads, 128, "cuda").chain
    return tokens, heads


# One case per launch bundle and first checking kernel. Each family has its own forward and
# backward bundles, warmup (uncut or split) and chain. The uncut forward warmup bundles are the
# public cases below and the paged cases. The GDN backward runs its T pass's row table before any
# split table, so its split case would repeat backward-uncut. The KDA forward split runs the same
# split planner as the KDA backward split. The KDA backward split rejects in that planner, so
# backward-uncut is the only case reaching the backward work table, which gets its own token bound.
@pytest.mark.parametrize(
    ("family", "direction", "schedule", "invalid"),
    [
        ("gdn", "forward", "split", "decreasing"),
        ("gdn", "forward", "chain", "nonzero-start"),
        ("kda", "forward", "chain", "nonzero-start"),
        ("gdn", "backward", "uncut", "past-end"),
        ("kda", "backward", "uncut", "past-end"),
        ("kda", "backward", "split", "nonzero-start"),
        ("gdn", "backward", "chain", "int32-max"),
        ("kda", "backward", "chain", "int32-max"),
    ],
)
def test_warpdrive_schedules_reject_invalid_packed_offsets(family, direction, schedule, invalid):
    """The split planner, chain prologue, GDN row table and KDA work table each check first."""
    tokens, heads = _chain_shape(family, direction) if schedule == "chain" else (256, 2)
    sequences = 1 if schedule == "chain" else 2
    valid = [tokens * i // sequences for i in range(sequences + 1)]
    offsets = list(valid)
    match invalid:
        case "nonzero-start":
            offsets[0] = 1
        case "decreasing":
            offsets[1] = offsets[2] + 1
        case "past-end":
            offsets[-1] = tokens + 1
        case "int32-max":
            offsets[-1] = 2**31 - 1
    code = _OP_CODE.format(
        family=family,
        direction=direction,
        split=schedule == "split",
        tokens=tokens,
        heads=heads,
        valid=valid,
        offsets=offsets,
    )
    _assert_rejected(code)


# Each family's warmup forward bundle launches the same work table first in every unpaged state
# mode, so one eager and one compiled call cover its public entry; past-end also checks the token
# bound the work table is given.
@pytest.mark.parametrize("family", ["gdn", "kda"])
@pytest.mark.parametrize(
    ("final_state", "compiled", "offsets"),
    [
        pytest.param(False, True, [0, 4, 3], id="initial_only-compiled-decreasing"),
        pytest.param(True, False, [0, 9], id="with_state-eager-past-end"),
    ],
)
def test_public_warpdrive_rejects_invalid_packed_offset_values(family, final_state, compiled, offsets):
    """The public entries build no Triton chunk table in their forward, so the warpdrive work
    table's check is the only one, and it fails before invalid TMA descriptors execute."""
    code = _PUBLIC_CODE.format(
        family=family,
        valid=[0] + [3] * (len(offsets) - 1),
        sequences=len(offsets) - 1,
        compiled=compiled,
        final_state=final_state,
        offsets=offsets,
    )
    _assert_rejected(code)


# Two 2048-token sequences at two heads split their summaries into pieces in both directions.
_SPLIT = [0, 2048, 4096]


# The uncut routes check in the Triton work selector, the split route in the piece planner. The
# Triton decreasing class is the paged replay case in test_wd_paged_offsets.py.
@pytest.mark.parametrize(
    ("route", "valid", "offsets"),
    [
        pytest.param("forward", [0, 16, 32], [1, 16, 32], id="forward-nonzero-start"),
        pytest.param("reverse", [0, 16, 32], [0, 16, 33], id="reverse-past-end"),
        # An interior offset past the end, rejected before the planner writes its pieces.
        pytest.param("split_forward", _SPLIT, [0, 2**31 - 1, 4096], id="split-forward-interior"),
    ],
)
def test_kda_warpdrive_summaries_reject_invalid_packed_offsets(route, valid, offsets):
    """A prepared handle's summaries recheck offsets changed on the device after preparation,
    uncut or split into pieces."""
    _assert_rejected(_SUMMARY_CODE.format(route=route, valid=valid, offsets=offsets))


def test_split_offset_cases_split() -> None:
    """The split cases above reach the piece planner."""
    from attn_gym.linear._delta_rule.warpdrive.drivers import summary
    from attn_gym.linear._delta_rule.warpdrive.drivers.plan import summary_span

    assert summary_span(_SPLIT[-1], 2, 2, "cuda", b_t=16, cost=summary.KDA_SUMMARY_COST)
