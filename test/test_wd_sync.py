"""Every warpdrive GDN/KDA kernel configuration carries the tcgen05 thread-sync fences.

Each case compiles one kernel class over a static configuration (state flags, head dims, the
d_v split, the gate dtype, the prefill variant) without either cache and runs
``ptx_check.check_tcgen05_sync`` on every path of its PTX: a tcgen05 operation after a wait
needs ``tcgen05.fence::after_thread_sync``, a signal after a tcgen05 operation needs
``::before_thread_sync`` (PTX ISA 9.7.18.6.3), and every path reaching the TMEM teardown
rendezvous completes its loads and stores. ``check_tmem_handoffs`` also requires a thread's TMEM
loads and stores to complete before every mbarrier arrive of that thread; the arrives that waive it
are pinned by ``TMEM_DRAIN_WAIVERS``. ``check_cp_async_handoffs`` requires the same of its ``cp.async`` copies. The layer emits the fences on managed
synchronization and the drain at teardown; the kernels' raw signals emit their own fences.
Calls that skip a fence another one already provides (``skip_fence=``, a raw helper's
``fence=False``) are proven only here, per configuration. The configurations are those the public ops and drivers
build (recorded over test/gdn, test/kda and test/linear). Each kernel case also traces with
strict alias and fence diagnostics and allows only the audited fence entries in
``FENCE_UNVERIFIED``. Launch bundles run the same kernel
classes; paged prefills and chain checkpoints need their bundles to exercise the production path. Compile-only: a few seconds each.
"""

from __future__ import annotations

import importlib
import importlib.util
import itertools
import re
import sys
import warnings
from pathlib import Path

import pytest

pytest.importorskip("cutlass.cute")

import cutlass

from attn_gym.linear._delta_rule.warpdrive.kda_bprop import DSTATE_RELEASE_HANDS_NO_STATE_IN
from attn_gym.linear._delta_rule.warpdrive.kda_bprop_summary import DSCALE_HANDS_NO_TMEM
from attn_gym.linear._delta_rule.warpdrive.kda_common import OperandDtypes
from attn_gym.linear._delta_rule.warpdrive.kda_summary import EXCHANGE_HANDS_NO_TMEM
from attn_gym.warpdrive.fences import FENCE_KINDS
from attn_gym.warpdrive.named import TMEM_TEARDOWN_BARRIER_ID
from attn_gym.warpdrive.protocol import OptOut
from attn_gym.warpdrive.ptx_check import (
    capture_ptx,
    check_bulk_copies,
    check_cp_async_handoffs,
    check_tcgen05_sync,
    check_tmem_handoffs,
    read_ptx,
)

PACKAGE = "attn_gym.linear._delta_rule.warpdrive"
COMPILE = {
    "gdn_bprop": "compile_gdn_bprop",
    "gdn_bprop_summary": "compile_gdn_bprop_summary",
    "gdn_prefill": "compile_gdn_prefill",
    "gdn_recompute": "compile_gdn_recompute",
    "gdn_summary": "compile_gdn_summary",
    "gdn_tinv": "compile_gdn_tinv",
    "kda_bprop": "compile_kda_bprop",
    "kda_bprop_summary": "compile_kda_bprop_summary",
    "kda_prefill": "compile_kda_prefill",
    "kda_prep": "compile_kda_prep",
    "kda_prep_prefill": "compile_kda_prep_prefill",
    "kda_recompute": "compile_kda_recompute",
    "kda_summary": "compile_kda_summary",
    "mamba2_bprop128": "compile_mamba2_bprop128",
    "mamba2_bprop_summary": "compile_mamba2_bprop_summary",
    "mamba2_gate_grad": "compile_mamba2_gate_grad",
    "mamba2_prefill": "compile_mamba2_prefill",
    "mamba2_recompute": "compile_mamba2_recompute",
}
# Audit forward and backward at each supported (decay, solve) operand precision.
TF32_FP16 = {"precision": OperandDtypes("tf32", "fp16")}
TF32 = {"precision": OperandDtypes("tf32", "tf32")}
TF32_BF16 = {"precision": OperandDtypes("tf32", "bf16")}
BF16_OPERANDS = {"precision": OperandDtypes("bf16", "bf16")}
# (module, kernel class, constructor arguments, compile-function arguments after the op)
KERNELS = [
    (
        "gdn_bprop",
        "GdnBprop",
        ("bf16", 128, False, False, False),
        {"gate_dtype_name": "fp32", "dstate_in_dtype": None, "dstate0_dtype": None},
    ),
    (
        "gdn_bprop",
        "GdnBprop",
        ("bf16", 128, True, False, True),
        {"gate_dtype_name": "fp32", "dstate_in_dtype": None, "dstate0_dtype": "fp32"},
    ),
    (
        "gdn_bprop",
        "GdnBprop",
        ("bf16", 128, True, True, False),
        {"gate_dtype_name": "fp32", "dstate_in_dtype": "fp32", "dstate0_dtype": None},
    ),
    (
        "gdn_bprop",
        "GdnBprop",
        ("bf16", 128, True, True, True),
        {"gate_dtype_name": "fp32", "dstate_in_dtype": "fp32", "dstate0_dtype": "fp32"},
    ),
    (
        "gdn_bprop",
        "GdnBprop",
        ("bf16", 64, True, True, True),
        {"gate_dtype_name": "fp32", "dstate_in_dtype": "fp32", "dstate0_dtype": "fp32"},
    ),
    (
        "gdn_bprop",
        "GdnBprop",
        ("fp16", 64, True, False, True),
        {"gate_dtype_name": "fp32", "dstate_in_dtype": None, "dstate0_dtype": "fp32"},
    ),
    ("gdn_bprop_summary", "GdnBpropSummary", ("bf16", 128, 128), {}),
    ("gdn_bprop_summary", "GdnBpropSummary", ("bf16", 128, 64), {}),
    ("gdn_bprop_summary", "GdnBpropSummary", ("fp16", 64, 128), {}),
    ("gdn_bprop_summary", "GdnBpropSummary", ("fp16", 64, 64), {}),
    ("gdn_prefill", "GdnPrefillCompute", ("bf16", "fp32", 128, 128, 1, False, False, False), {}),
    ("gdn_prefill", "GdnPrefillCompute", ("bf16", "fp32", 128, 128, 1, True, False, False), {}),
    ("gdn_prefill", "GdnPrefillCompute", ("bf16", "fp32", 128, 128, 1, True, True, False), {}),
    ("gdn_prefill", "GdnPrefillCompute", ("bf16", "fp32", 128, 64, 2, False, False, False), {}),
    ("gdn_prefill", "GdnPrefillCompute", ("bf16", "fp32", 128, 64, 2, False, True, False), {}),
    ("gdn_prefill", "GdnPrefillCompute", ("bf16", "fp32", 128, 64, 2, True, False, False), {}),
    ("gdn_prefill", "GdnPrefillCompute", ("bf16", "fp32", 128, 64, 2, True, True, False), {}),
    ("gdn_prefill", "GdnPrefillCompute", ("fp16", "fp32", 128, 128, 1, False, True, False), {}),
    ("gdn_prefill", "GdnPrefillGmem", ("bf16", "fp32", 128, 128, 1, False, False, False), {}),
    ("gdn_prefill", "GdnPrefillGmem", ("bf16", "fp32", 128, 128, 1, True, False, False), {}),
    ("gdn_prefill", "GdnPrefillGmem", ("bf16", "fp32", 128, 128, 1, True, True, False), {}),
    ("gdn_prefill", "GdnPrefillGmem", ("bf16", "fp32", 128, 64, 2, False, False, False), {}),
    ("gdn_prefill", "GdnPrefillGmem", ("bf16", "fp32", 128, 64, 2, False, True, False), {}),
    ("gdn_prefill", "GdnPrefillGmem", ("bf16", "fp32", 128, 64, 2, True, False, False), {}),
    ("gdn_prefill", "GdnPrefillGmem", ("bf16", "fp32", 128, 64, 2, True, True, False), {}),
    ("gdn_prefill", "GdnPrefillGmem", ("fp16", "fp32", 128, 128, 1, False, True, False), {}),
    ("gdn_recompute", "GdnRecompute", ("bf16", 128, 128, False), {"state_dtype": None}),
    ("gdn_recompute", "GdnRecompute", ("bf16", 128, 128, True), {"state_dtype": "fp32"}),
    ("gdn_recompute", "GdnRecompute", ("bf16", 128, 64, True), {"state_dtype": "bf16"}),
    ("gdn_recompute", "GdnRecompute", ("bf16", 64, 64, False), {"state_dtype": None}),
    ("gdn_recompute", "GdnRecompute", ("bf16", 64, 64, True), {"state_dtype": "fp32"}),
    ("gdn_summary", "GdnSummary", ("bf16", 128, 128), {}),
    ("gdn_summary", "GdnSummary", ("bf16", 128, 64), {}),
    ("gdn_summary", "GdnSummary", ("bf16", 64, 64), {}),
    ("gdn_summary", "GdnSummary", ("fp16", 64, 128), {}),
    ("gdn_tinv", "GdnTinv", ("bf16", 128), {"beta_dtype": "fp32"}),
    ("gdn_tinv", "GdnTinv", ("bf16", 64), {"beta_dtype": "fp32"}),
    ("gdn_tinv", "GdnTinv", ("bf16", 128), {"beta_dtype": "fp32", "limit_chunks": True}),
    (
        "kda_bprop",
        "KdaBprop",
        ("bf16", "bf16", 64, 64, False, True, False, 152),
        {"beta_dtype": "fp32"},
    ),
    (
        "kda_bprop",
        "KdaBprop",
        ("bf16", "fp32", 128, 128, False, False, False, 152),
        {"beta_dtype": "fp32"},
    ),
    (
        "kda_bprop",
        "KdaBprop",
        ("bf16", "fp32", 128, 128, False, True, False, 152),
        {"beta_dtype": "fp32"},
    ),
    (
        "kda_bprop",
        "KdaBprop",
        ("bf16", "fp32", 128, 128, True, False, True, 152),
        {"beta_dtype": "fp32"},
    ),
    (
        "kda_bprop",
        "KdaBprop",
        ("bf16", "fp32", 128, 128, True, True, False, 152),
        {"beta_dtype": "fp32"},
    ),
    (
        "kda_bprop",
        "KdaBprop",
        ("bf16", "fp32", 128, 128, True, True, True, 152),
        {"beta_dtype": "fp32"},
    ),
    (
        "kda_bprop",
        "KdaBprop",
        ("bf16", "fp32", 128, 64, True, False, True, 152),
        {"beta_dtype": "fp32"},
    ),
    (
        "kda_bprop",
        "KdaBprop",
        ("fp16", "fp32", 128, 128, False, False, False, 4),
        {"beta_dtype": "fp32"},
    ),
    (
        "kda_bprop",
        "KdaBprop",
        ("fp16", "fp32", 64, 128, True, False, True, 152),
        {"beta_dtype": "fp32"},
    ),
    (
        "kda_bprop",
        "KdaBprop",
        ("fp16", "fp32", 128, 128, True, True, True, 152),
        {"beta_dtype": "fp32"},
    ),
    (
        "kda_bprop",
        "KdaBprop",
        ("bf16", "fp32", 128, 128, True, True, True, 152),
        {"beta_dtype": "fp32", "fastmath": False},
    ),
    ("kda_bprop_summary", "KdaBpropSummary", ("bf16", 128, 128, False), {}),
    ("kda_bprop_summary", "KdaBpropSummary", ("bf16", 128, 128, True), {}),
    ("kda_bprop_summary", "KdaBpropSummary", ("bf16", 128, 64, False), {}),
    ("kda_bprop_summary", "KdaBpropSummary", ("bf16", 128, 64, True), {}),
    ("kda_bprop_summary", "KdaBpropSummary", ("bf16", 64, 64, False), {}),
    ("kda_bprop_summary", "KdaBpropSummary", ("fp16", 64, 128, False), {}),
    ("kda_bprop_summary", "KdaBpropSummary", ("fp16", 64, 128, True), {}),
    ("kda_bprop_summary", "KdaBpropSummary", ("fp16", 64, 64, True), {}),
    ("kda_bprop_summary", "KdaBpropSummary", ("fp16", 128, 128, True), {}),
    ("kda_bprop_summary", "KdaBpropSummary", ("bf16", 128, 128, True), {"fastmath": False}),
    *[
        (
            "kda_bprop",
            "KdaBprop",
            ("bf16", "fp32", 128, 128, seeded, seeded, seeded, 152),
            {"beta_dtype": "fp32", **precision},
        )
        for precision in (TF32_BF16, TF32)
        for seeded in (False, True)
    ],
    *[("kda_bprop_summary", "KdaBpropSummary", ("bf16", 128, 128, True), precision) for precision in (TF32_BF16, TF32)],
    (
        "kda_prefill",
        "KdaLoadPairPrefill",
        ("bf16", "bf16", 128, 64, 2, True, True, 0, 152),
        {"beta_dtype": "fp32", "state_dtype": "fp32", **TF32},
    ),
    (
        "kda_prefill",
        "KdaPrefill",
        ("bf16", "fp32", 128, 128, 1, False, False, 0, 152),
        {"beta_dtype": "fp32", "state_dtype": None, **TF32},
    ),
    (
        "kda_prefill",
        "KdaPrefill",
        ("bf16", "fp32", 128, 128, 1, False, True, 0, 152),
        {"beta_dtype": "fp32", "state_dtype": "fp32", **TF32},
    ),
    (
        "kda_prefill",
        "KdaPrefill",
        ("bf16", "fp32", 128, 128, 1, True, False, 0, 152),
        {"beta_dtype": "fp32", "state_dtype": "fp32", **TF32},
    ),
    (
        "kda_prefill",
        "KdaPrefill",
        ("bf16", "fp32", 128, 128, 1, True, True, 0, 152),
        {"beta_dtype": "fp32", "state_dtype": "fp32", **TF32},
    ),
    (
        "kda_prefill",
        "KdaPrefill",
        ("bf16", "fp32", 128, 128, 1, True, True, 2, 152),
        {"beta_dtype": "fp32", "state_dtype": "fp32", **TF32},
    ),
    (
        "kda_prefill",
        "KdaLoadPairPrefill",
        ("bf16", "fp32", 128, 64, 2, False, False, 0, 152),
        {"beta_dtype": "fp32", "state_dtype": None, **TF32},
    ),
    (
        "kda_prefill",
        "KdaLoadPairPrefill",
        ("bf16", "fp32", 128, 64, 2, True, False, 0, 152),
        {"beta_dtype": "fp32", "state_dtype": "fp32", **TF32},
    ),
    *[
        (
            "kda_prefill",
            "KdaLoadPairPrefill",
            ("bf16", "fp32", 128, 64, 2, True, True, 0, 152),
            {"beta_dtype": "fp32", "state_dtype": "fp32", **precision},
        )
        for precision in (BF16_OPERANDS, TF32_BF16, TF32)
    ],
    (
        "kda_prefill",
        "KdaPrefill",
        ("bf16", "fp32", 64, 64, 1, True, True, 0, 152),
        {"beta_dtype": "fp32", "state_dtype": "fp32", **TF32},
    ),
    (
        "kda_prefill",
        "KdaPrefill",
        ("fp16", "fp32", 128, 128, 1, False, False, 0, 4),
        {"beta_dtype": "fp32", "state_dtype": None, **TF32_FP16},
    ),
    (
        "kda_prefill",
        "KdaLoadPairPrefill",
        ("fp16", "fp32", 128, 64, 2, True, True, 0, 152),
        {"beta_dtype": "fp32", "state_dtype": "fp32", **TF32_FP16},
    ),
    (
        "kda_prefill",
        "KdaPrefill",
        ("bf16", "fp32", 128, 128, 1, True, True, 0, 152),
        {"beta_dtype": "fp32", "state_dtype": "fp32", "fastmath": False, **TF32},
    ),
    ("kda_prep", "KdaPrep", ("bf16", "bf16", 128, 152), {"beta_dtype": "bf16", **TF32}),
    ("kda_prep", "KdaPrep", ("bf16", "fp32", 128, 152), {"beta_dtype": "fp32", **TF32}),
    ("kda_prep", "KdaPrep", ("bf16", "fp32", 64, 152), {"beta_dtype": "fp32", **TF32}),
    ("kda_prep", "KdaPrep", ("fp16", "fp16", 128, 152), {"beta_dtype": "fp16", **TF32_FP16}),
    (
        "kda_prep",
        "KdaPrep",
        ("bf16", "fp32", 128, 152),
        {"beta_dtype": "fp32", "fastmath": False, **TF32},
    ),
    (
        "kda_prep_prefill",
        "KdaPrepPrefill",
        ("bf16", 128, 2, False, False, 0, 152),
        {"state_dtype": None, "solve_dtype": "tf32"},
    ),
    (
        "kda_prep_prefill",
        "KdaPrepPrefill",
        ("bf16", 128, 2, False, True, 0, 152),
        {"state_dtype": "fp32", "solve_dtype": "tf32"},
    ),
    (
        "kda_prep_prefill",
        "KdaPrepPrefill",
        ("bf16", 128, 2, True, False, 0, 152),
        {"state_dtype": "fp32", "solve_dtype": "tf32"},
    ),
    (
        "kda_prep_prefill",
        "KdaPrepPrefill",
        ("bf16", 128, 2, True, True, 0, 1),
        {"state_dtype": "fp32", "solve_dtype": "tf32"},
    ),
    (
        "kda_prep_prefill",
        "KdaPrepPrefill",
        ("bf16", 128, 2, True, True, 0, 152),
        {"state_dtype": "fp32", "solve_dtype": "tf32"},
    ),
    (
        "kda_prep_prefill",
        "KdaPrepPrefill",
        ("bf16", 128, 2, True, True, 1, 152),
        {"state_dtype": "fp32", "solve_dtype": "tf32"},
    ),
    (
        "kda_prep_prefill",
        "KdaPrepPrefill",
        ("bf16", 128, 2, True, True, 2, 152),
        {"state_dtype": "fp32", "solve_dtype": "tf32"},
    ),
    (
        "kda_prep_prefill",
        "KdaPrepPrefill",
        ("bf16", 64, 2, True, True, 0, 152),
        {"state_dtype": "bf16", "solve_dtype": "tf32"},
    ),
    (
        "kda_recompute",
        "KdaRecompute",
        ("bf16", "bf16", 128, 64, True, 152),
        {"beta_dtype": "fp32", "state_dtype": "fp32", **TF32},
    ),
    (
        "kda_recompute",
        "KdaRecompute",
        ("bf16", "bf16", 64, 64, True, 152),
        {"beta_dtype": "fp32", "state_dtype": "bf16", **TF32},
    ),
    (
        "kda_recompute",
        "KdaRecompute",
        ("bf16", "fp32", 128, 128, False, 152),
        {"beta_dtype": "fp32", "state_dtype": None, **TF32},
    ),
    (
        "kda_recompute",
        "KdaRecompute",
        ("bf16", "fp32", 128, 128, True, 152),
        {"beta_dtype": "fp32", "state_dtype": "fp32", **TF32},
    ),
    (
        "kda_recompute",
        "KdaRecompute",
        ("fp16", "fp32", 128, 128, False, 4),
        {"beta_dtype": "fp32", "state_dtype": None, **TF32_FP16},
    ),
    (
        "kda_recompute",
        "KdaRecompute",
        ("fp16", "fp32", 64, 128, False, 152),
        {"beta_dtype": "fp32", "state_dtype": None, **TF32_FP16},
    ),
    (
        "kda_recompute",
        "KdaRecompute",
        ("fp16", "fp32", 128, 128, True, 152),
        {"beta_dtype": "fp32", "state_dtype": "fp32", **TF32_FP16},
    ),
    (
        "kda_recompute",
        "KdaRecompute",
        ("bf16", "fp32", 128, 128, True, 152),
        {"beta_dtype": "fp32", "state_dtype": "fp32", "fastmath": False, **TF32},
    ),
    (
        "kda_summary",
        "KdaSummary",
        ("bf16", "bf16", 128, 64, 152),
        {"beta_dtype": "fp32", **TF32},
    ),
    (
        "kda_summary",
        "KdaSummary",
        ("bf16", "fp32", 128, 128, 152),
        {"beta_dtype": "fp32", **TF32},
    ),
    (
        "kda_summary",
        "KdaSummary",
        ("bf16", "fp32", 64, 64, 152),
        {"beta_dtype": "fp32", **TF32},
    ),
    (
        "kda_summary",
        "KdaSummary",
        ("fp16", "fp16", 128, 128, 152),
        {"beta_dtype": "fp32", **TF32_FP16},
    ),
    (
        "kda_summary",
        "KdaSummary",
        ("fp16", "fp32", 64, 128, 152),
        {"beta_dtype": "fp32", **TF32_FP16},
    ),
    (
        "kda_summary",
        "KdaSummary",
        ("bf16", "fp32", 128, 128, 152),
        {"beta_dtype": "fp32", "fastmath": False, **TF32},
    ),
    # The kernels under intra_chunk_dtypes="bf16".
    (
        "kda_recompute",
        "KdaRecompute",
        ("bf16", "fp32", 128, 128, True, 152),
        {"beta_dtype": "fp32", "state_dtype": "fp32", **BF16_OPERANDS},
    ),
    (
        "kda_prefill",
        "KdaPrefill",
        ("bf16", "fp32", 128, 128, 1, True, True, 0, 152),
        {"beta_dtype": "fp32", "state_dtype": "fp32", **BF16_OPERANDS},
    ),
    ("kda_prep", "KdaPrep", ("bf16", "fp32", 128, 152), {"beta_dtype": "fp32", **BF16_OPERANDS}),
    (
        "kda_prep_prefill",
        "KdaPrepPrefill",
        ("bf16", 128, 2, True, True, 0, 152),
        {"state_dtype": "fp32", "solve_dtype": "bf16"},
    ),
    (
        "kda_summary",
        "KdaSummary",
        ("bf16", "fp32", 128, 128, 152),
        {"beta_dtype": "fp32", **BF16_OPERANDS},
    ),
    # The kernels under "tf32+bf16" (the prep prefill's BF16 solve operands are covered above).
    (
        "kda_recompute",
        "KdaRecompute",
        ("bf16", "fp32", 128, 128, True, 152),
        {"beta_dtype": "fp32", "state_dtype": "fp32", **TF32_BF16},
    ),
    (
        "kda_prefill",
        "KdaPrefill",
        ("bf16", "fp32", 128, 128, 1, True, True, 0, 152),
        {"beta_dtype": "fp32", "state_dtype": "fp32", **TF32_BF16},
    ),
    ("kda_prep", "KdaPrep", ("bf16", "fp32", 128, 152), {"beta_dtype": "fp32", **TF32_BF16}),
    (
        "kda_summary",
        "KdaSummary",
        ("bf16", "fp32", 128, 128, 152),
        {"beta_dtype": "fp32", **TF32_BF16},
    ),
    # The backward's transition alone, on its own role layout.
    (
        "kda_summary",
        "KdaSummary",
        ("bf16", "fp32", 128, 128, 152),
        {"beta_dtype": "fp32", "transition_only": True, **TF32_BF16},
    ),
]
KERNELS += [
    ("mamba2_prefill", "Mamba2Prefill", ("bf16", "fp32", 128, 64, 1, False, True, False), {}),
    ("mamba2_prefill", "Mamba2Prefill", ("bf16", "fp32", 128, 64, 1, True, True, False), {}),
    ("mamba2_prefill", "Mamba2Prefill", ("fp16", "fp32", 64, 128, 1, True, False, False), {}),
    ("mamba2_prefill", "Mamba2Prefill", ("bf16", "fp32", 128, 64, 2, True, True, False), {}),
    # Paged, with the in-kernel D skip and silu(z) gate.
    (
        "mamba2_prefill",
        "Mamba2Prefill",
        ("bf16", "bf16", 128, 64, 1, True, True, True),
        {"has_skip": True, "has_out_gate": True},
    ),
    (
        "mamba2_recompute",
        "Mamba2Recompute",
        ("bf16",),
        {"checkpoints": True, "has_bias": True, "dt_softplus": True},
    ),
    (
        "mamba2_recompute",
        "Mamba2Recompute",
        ("fp16",),
        {"checkpoints": False, "final_state": True, "transition_out": True},
    ),
    (
        "mamba2_recompute",
        "Mamba2Recompute",
        ("bf16",),
        {"checkpoints": False, "chunk_size": 64, "final_state": True, "state_dtype": "fp32"},
    ),
    (
        "mamba2_bprop_summary",
        "Mamba2BpropSummary",
        ("bf16",),
        {"has_bias": True, "dt_softplus": True},
    ),
    ("mamba2_bprop_summary", "Mamba2BpropSummary", ("fp16",), {}),
    ("mamba2_gate_grad", "Mamba2GateGrad", ("bf16",), {}),
    ("mamba2_gate_grad", "Mamba2GateGrad", ("fp16",), {}),
    (
        "mamba2_bprop128",
        "Mamba2Bprop128",
        ("bf16",),
        {"has_d": True, "has_seed": True, "write_dstate": True, "final_bc": False, "range_safe": True},
    ),
    (
        "mamba2_bprop128",
        "Mamba2Bprop128",
        ("fp16",),
        {"has_d": True, "scalar_d": True, "final_bc": True, "range_safe": False},
    ),
    (
        "mamba2_bprop128",
        "Mamba2RowDotBprop128",
        ("bf16",),
        {"has_d": True, "has_seed": True, "write_dstate": True, "final_bc": False, "range_safe": True},
    ),
    (
        "mamba2_bprop128",
        "Mamba2RowDotBprop128",
        ("fp16",),
        {"final_bc": True, "range_safe": False},
    ),
    ("gdn_prefill", "GdnPrefillCompute", ("bf16", "bf16", 128, 128, 1, True, True, False), {}),
    ("gdn_prefill", "GdnPrefillCompute", ("bf16", "bf16", 128, 64, 2, True, True, False), {}),
    (
        "kda_prefill",
        "KdaPrefill",
        ("bf16", "fp32", 128, 128, 1, True, True, 2, 152),
        {"beta_dtype": "fp32", "state_dtype": "bf16", **TF32},
    ),
    (
        "kda_prefill",
        "KdaLoadPairPrefill",
        ("bf16", "fp32", 128, 64, 2, True, True, 2, 152),
        {"beta_dtype": "fp32", "state_dtype": "bf16", **TF32},
    ),
    (
        "kda_prep_prefill",
        "KdaPrepPrefill",
        ("bf16", 128, 2, True, True, 1, 152),
        {"state_dtype": "bf16", "solve_dtype": "tf32"},
    ),
    (
        "kda_prep_prefill",
        "KdaPrepPrefill",
        ("bf16", 128, 2, True, True, 2, 152),
        {"state_dtype": "bf16", "solve_dtype": "tf32"},
    ),
]
# The kernels that exponentiate KDA gates.
GATE_MODULES = {"kda_prefill", "kda_prep", "kda_summary", "kda_recompute", "kda_bprop", "kda_bprop_summary"}
BF16, FP32, I32 = cutlass.BFloat16, cutlass.Float32, cutlass.Int32


def _gdn_paged(has_initial_state: bool, tiles_per_head: int, state_dtype=FP32, io_dtype=BF16, gate_dtype=FP32) -> tuple:
    """Paged GDN warmup-forward arguments: seed indices, natural-log or raw gates, d 128."""
    states = (True, True, True, True, has_initial_state)
    return (io_dtype, state_dtype, gate_dtype, gate_dtype, None, 152, *states, 128, 128, tiles_per_head, False)


def _kda_paged(paged_state: int, tiles_per_head: int, state_dtype=FP32) -> tuple:
    """``kda_warmup_forward._compile_warmup_forward`` arguments: BF16 inputs,
    selectable input/output state dtype, d 128; the d_v split runs the prep prefill."""
    dtypes = (BF16, FP32, FP32, I32, state_dtype, state_dtype)
    return (
        None,
        152,
        *dtypes,
        128,
        128,
        tiles_per_head,
        tiles_per_head > 1,
        False,
        OperandDtypes("tf32", "tf32"),  # TF32 solve operands (NOTE [KDA operand precision])
        paged_state,
    )


# (bundle module, _compile_warmup_forward arguments[, keyword arguments])
BUNDLES = [
    # Piece entries are supplied by the training bundle, not by the standalone prefill.
    (
        "kda_warmup_forward",
        (None, 152, BF16, FP32, FP32, I32, None, None, 128, 128, 2, False, False),
        {"entry_states": True, **TF32_BF16},
    ),
    ("gdn_warmup_forward", _gdn_paged(True, 1)),
    ("gdn_warmup_forward", _gdn_paged(False, 2)),
    ("kda_warmup_forward", _kda_paged(2, 1)),
    ("kda_warmup_forward", _kda_paged(1, 2)),
    ("kda_warmup_forward", _kda_paged(2, 2)),
    ("gdn_warmup_forward", _gdn_paged(True, 2, FP32, cutlass.Float16)),
    ("gdn_warmup_forward", _gdn_paged(True, 2, BF16, cutlass.Float16)),
    ("gdn_warmup_forward", _gdn_paged(True, 1, BF16)),
    ("gdn_warmup_forward", _gdn_paged(False, 2, BF16)),
    ("kda_warmup_forward", _kda_paged(2, 1, BF16)),
    ("kda_warmup_forward", _kda_paged(1, 2, BF16)),
    ("kda_warmup_forward", _kda_paged(2, 2, BF16)),
    # Exercise the checkpoint TMEM read after each prefill variant's state handoff.
    ("gdn_warmup_forward", _gdn_paged(True, 1), {"checkpoint_dtype": BF16}),
    ("kda_warmup_forward", _kda_paged(2, 1), {"checkpoint_dtype": FP32}),
    ("kda_warmup_forward", _kda_paged(2, 2), {"checkpoint_dtype": BF16}),
    # Pools with unaligned rows (NOTE [Unaligned state rows]): realigned state row access.
    ("gdn_warmup_forward", _gdn_paged(True, 1), {"state_align": 4}),
    ("gdn_warmup_forward", _gdn_paged(False, 2, BF16), {"state_align": 2}),
    ("kda_warmup_forward", _kda_paged(2, 1), {"state_align": 4}),
    ("kda_warmup_forward", _kda_paged(2, 1, BF16), {"state_align": 2}),
    ("kda_warmup_forward", _kda_paged(2, 2), {"state_align": 4}),
    ("kda_warmup_forward", _kda_paged(1, 2, BF16), {"state_align": 2}),
    # Raw GDN projections, whose inverse norms add two channels. Raw KDA projections add none.
    ("gdn_warmup_forward", _gdn_paged(True, 1, gate_dtype=BF16), {"raw_inputs": True}),
]


# Fence-check entries that stay "unverified" on these kernels, each audited against the code and
# keyed by its report line (channel, side, effective fences): the fence is the one PTX requires,
# and the check cannot see why. Some inline PTX has no bound buffer or access annotation;
# annotated TMEM accesses count against every open handle, so another channel's TMEM traffic
# inside a hold can lack a counterpart. Proxy rule: generic SMEM accesses
# followed by async-proxy ones (TMA, tcgen05.mma operands) need fence.proxy.async in each
# accessing thread before its signal (PTX ISA 9.7.10.28.2, 9.7.18.6.5). TMEM: a tcgen05.st handed
# on needs tcgen05.wait::st, a tcgen05.ld handed to another warp's writer needs tcgen05.wait::ld
# (9.7.18.6.2, 9.7.18.6.4.4). Any other unverified entry (another fence at an audited site among
# them), a raw access inside a checked window, a requirement named by fence kind, any missing
# fence, or any alias finding fails.
_GENERIC_TO_UMMA = "generic stmatrix/st.shared writes read by tcgen05.mma need smem_async"
_GENERIC_TO_TMA = "generic stores read by a TMA store need smem_async"
_TILES = (
    "tinv/a use Inter; da/dm share Inter for 16-bit decay or use Inter32 for TF32 decay. The "
    "channels bind no buffer for these subtiles; generic stores read by tcgen05.mma need smem_async"
)
FENCE_UNVERIFIED = {
    ("gdn_bprop", "y commit_fence tmem_store"): (
        "cg1 reads KS while producing Y. MMA reads Y, not KS; the Y store drain also completes "
        "the pipelined KS loads, checked by releases=ks"
    ),
    ("gdn_bprop", "dstate_smem commit_fence tmem_load+smem_async"): (
        "cg2 drains the dS loads before cg1 rescales TMEM; cg0 and MMA read only the staged "
        "SMEM copy, which cg2 publishes with smem_async"
    ),
    ("gdn_bprop", "q release_fence none"): (
        "cg1's ldmatrix reads of sQ are followed by its explicit fence_async_shared before the "
        "release, so the TMA refill needs no further fence"
    ),
    ("gdn_bprop", "v release_fence none"): (
        "cg1 reads sV, writes U over it, and the u commit's smem_async runs in every thread "
        "before v's release: the TMA refill is ordered after a fence.proxy.async"
    ),
    ("gdn_bprop", "do release_fence none"): ("as v: the u commit's smem_async precedes do's release"),
    ("gdn_bprop", "dm commit_fence smem_async"): _GENERIC_TO_UMMA + " (dM, no buffer bound)",
    ("gdn_bprop", "u commit_fence smem_async"): _GENERIC_TO_UMMA + " (U over sV, no buffer bound)",
    ("gdn_bprop", "z commit_fence smem_async"): _GENERIC_TO_UMMA + " (Z in sdQ, no buffer bound)",
    ("gdn_bprop", "dq commit_fence smem_async"): _GENERIC_TO_TMA,
    ("gdn_bprop", "dk commit_fence smem_async"): (
        _GENERIC_TO_TMA + " (cg2); cg1 uses sdK as scratch and signals raw without a fence, "
        "but cg2 overwrites every scratch byte after dgate_cg1 and fences before its commit, so "
        "the TMA read cannot observe cg1's writes"
    ),
    ("gdn_bprop", "dv commit_fence smem_async"): _GENERIC_TO_UMMA + " and by a TMA store",
    ("gdn_bprop_summary", "a_acc release_fence tmem_load"): (
        "pairwise's load of a is covered. Its do_prime stores have no MMA counterpart under "
        "a_acc: do_prime's own commit orders those stores before the MMA read"
    ),
    ("gdn_bprop_summary", "dstate release_fence tmem_load+tmem_store"): (
        "state's dstate load/store is covered. Its dstate_in store has no MMA counterpart under "
        "dstate: dstate_in's own commit hands that operand to the MMA"
    ),
    ("gdn_bprop_summary", "dstate_in commit_fence tmem_store"): (
        "the dstate_in store is covered. The dstate load/store in the same loop has no MMA "
        "counterpart under dstate_in: dstate's release orders the accumulator reuse"
    ),
    ("gdn_tinv", "tile commit_fence smem_async"): (
        "the tile's generic writes are verified; the unmatched access is the TMEM acc load inside "
        "the hold, ordered by acc's own tmem_load release"
    ),
    ("gdn_prefill", "o commit_fence smem_async"): (
        _GENERIC_TO_TMA + "; sO is allocated ahead of the layer for the SMEM order, so o binds no buffer"
    ),
    ("kda_prefill", "decay_keys commit_fence smem_async"): (
        _GENERIC_TO_UMMA + " (Kdecay); score_and_store reads only Kinv, which the check "
        "reports as a missing Kdecay access"
    ),
    ("kda_prefill", "q_decay_k_restore commit_fence smem_async"): (
        _GENERIC_TO_UMMA + " (Krestore); score_and_store reads the decayed query, not Krestore"
    ),
    ("kda_recompute", "kk commit_fence smem_async"): (
        _GENERIC_TO_UMMA + " (Kdecay); with tf32 decay products the regmma consumer reads only the "
        "tf32 tiles (Kdecay32, Kinv), which the check reports as a missing Kdecay access"
    ),
    ("kda_summary", "kk commit_fence smem_async"): (
        _GENERIC_TO_UMMA + " (Kdecay); with tf32 decay products the regmma consumer reads only the "
        "tf32 tiles (Kdecay32, Kinv), which the check reports as a missing Kdecay access"
    ),
    ("kda_prep_prefill", "o_acc release_fence tmem_load"): (
        "cg1's tcgen05.ld of qs precedes the MMA's qs writes, with no pipelining st: wait::ld"
    ),
    ("kda_bprop", "decay commit_fence smem_async"): (
        "cg0's Q/K operand stores via params pointers are manual: K is proxy-fenced before KDI, "
        "Q by the decay commit. The epilogue does not consume Scale; cg2 reads qraw/kraw via qk_raw"
    ),
    ("kda_bprop", "qk_raw release_fence tmem_load"): (
        "cg2's Q/K loads before cg0's overwrite are covered. cg2 also loads state_in and "
        "dq/dkr/dki/dkd (and du for scaled dA); none are written by cg0 under qk_raw"
    ),
    ("kda_bprop", "tinv commit_fence smem_async"): _TILES,
    ("kda_bprop", "a commit_fence smem_async"): _TILES,
    ("kda_bprop", "da commit_fence smem_async"): _TILES,
    ("kda_bprop", "dm commit_fence smem_async"): _TILES,
    ("kda_bprop", "dstate commit_fence smem_async"): (
        "cg1's generic SMEM Dstate stores are fenced before the MMA descriptor read; cg2 also "
        "reads Dstate generically. The TMEM dstate/dstate_in accesses in the same cg1 hold have "
        "no peer under this SMEM channel: they use DSTATE_ACC / DSTATE_IN signals"
    ),
    ("kda_bprop", "dq commit_fence smem_async"): _GENERIC_TO_TMA,
    ("kda_bprop", "dk commit_fence none"): (
        "no fence of its own: the same threads' dq commit runs fence.proxy.async after these "
        "stores and before dk's arrival, which orders every prior generic access"
    ),
    ("kda_bprop", "dgate commit_fence smem_async"): _GENERIC_TO_TMA,
    ("kda_bprop", "dv commit_fence smem_async"): _GENERIC_TO_UMMA + " and by a TMA store",
    ("mamba2_gate_grad", "r release_fence tmem_load"): (
        "epilogue holds R across a chunk's heads while acquiring/releasing Z per head; R loads are "
        "covered and inner Z loads are ordered by z's own tmem_load release"
    ),
    ("mamba2_bprop128", "dx_out commit_fence smem_async"): (
        "cg1's generic DX writes for TMA store are verified; concurrent dv/dk TMEM accesses inside "
        "the hold are ordered by their own dv/dqk channels"
    ),
    ("mamba2_bprop128", "dq_out commit_fence smem_async"): (
        "cg0's generic DR writes for TMA store are verified; concurrent dq/score/m TMEM accesses "
        "inside the hold are ordered by dqk/scores/m_weight"
    ),
    ("mamba2_bprop128", "dk_out commit_fence smem_async"): (
        "cg2's generic DK writes for TMA store are verified; concurrent dk TMEM reads inside the "
        "hold are ordered by dqk"
    ),
    ("mamba2_bprop128", "dq_inter release_fence tmem_load+tmem_store"): (
        "covered when cg0 rescales inter-chunk dQ in place; row-dot configs without an inter-chunk "
        "rescale record no cg0 TMEM access on dq_inter"
    ),
}


# The unchecked("tmem-drain") waivers a module may hold, as (role, reason); each tags one arrive.
TMEM_DRAIN_WAIVERS = {
    "kda_bprop": {("cg2", DSTATE_RELEASE_HANDS_NO_STATE_IN)},
    "kda_bprop_summary": {("cg1", DSCALE_HANDS_NO_TMEM)},
    "kda_summary": {("cg1", EXCHANGE_HANDS_NO_TMEM)},
}


def _kernel_id(case) -> str:
    module, cls, args, kwargs = case
    precision = kwargs.get("precision") or [kwargs[k] for k in ("solve_dtype",) if k in kwargs]
    exact = [] if kwargs.get("fastmath", True) else ["exact"]
    return "-".join([module, cls, *map(str, args), *precision, *exact])


def _bundle_id(case) -> str:
    module, args, *kwargs = case
    keywords = [f"{name}={value}" for name, value in (kwargs[0] if kwargs else {}).items()]
    # Keep both dtype names in the test ID so a failed precision variant is easy to rerun.
    groups = (a if isinstance(a, OperandDtypes) else (getattr(a, "__name__", str(a)),) for a in args)
    return "-".join([module, *(name for group in groups for name in group), *keywords])


def _unaudited(module: str, op) -> list[str]:
    """The fence results of ``op``'s trace that ``FENCE_UNVERIFIED`` does not audit."""
    out = []
    report = op._ws_results.fences
    for r in report.results if report else []:
        site = f"{r.channel} {r.key} {'+'.join(r.fences) or 'none'}"
        # Fence kinds, raw accesses, span-loop TMEM uses and an Umma role's generic accesses are audited per
        # access, not per site.
        per_access = (*FENCE_KINDS, "raw access by ", "TMEM use by ")
        unaudited_reason = r.umma_generic or any(u.startswith(per_access) for u in r.unverified)
        if r.status != "covered" and ((module, site) not in FENCE_UNVERIFIED or unaudited_reason):
            out.append(r.describe())
    return out


def _findings(tmp_path, build, *args, **kwargs) -> tuple[str, list]:
    """The PTX of an uncached compile, and what the checks report in it."""
    with capture_ptx(tmp_path) as out:
        build.__wrapped__(*args, **kwargs)  # uncached: a cached kernel has no PTX
    (path,) = out.glob("*.ptx")
    ptx = read_ptx(path)
    findings = check_tcgen05_sync(ptx, teardown_barrier=TMEM_TEARDOWN_BARRIER_ID)
    return ptx, findings + check_bulk_copies(ptx) + check_tmem_handoffs(ptx) + check_cp_async_handoffs(ptx)


def _check(tmp_path, build, *args, **kwargs) -> str:
    """Compile, check the PTX fences, TMEM and cp.async handoffs and bulk copies, and return the PTX."""
    ptx, findings = _findings(tmp_path, build, *args, **kwargs)
    assert not findings, "\n".join(f.describe() for f in findings)
    return ptx


@pytest.mark.parametrize("solve_dtype", ["bf16", "tf32"])
def test_kda_prefill_graph_distinguishes_one_way_state_signals(solve_dtype):
    from attn_gym.linear._delta_rule.warpdrive.kda_prefill import KdaLoadPairPrefill

    op = KdaLoadPairPrefill(
        "bf16",
        "fp32",
        128,
        64,
        2,
        False,
        False,
        0,
        1,
        precision=OperandDtypes("tf32", solve_dtype),
    )
    graph = op.describe(format="mermaid")
    assert "state_update_inputs_ready · Ring(1)" in graph
    assert op.state_update_inputs_ready.scope.full_counts == {0: [8]}
    assert op.state_update_inputs_ready.external == "producer"
    for channel in ("left_state_updated", "right_state_updated"):
        assert f"{channel} · Ring(2)" in graph
        assert getattr(op, channel).scope.empty_counts == {0: []}
    # The TF32 operand shares an edge (and, in TF32 builds, the fence label) with the other operands.
    assert "tf32_output_operand_ready" in graph
    assert op.tf32_output_operand_ready.commit_fence == (("tmem_store",) if solve_dtype == "tf32" else ())


@pytest.mark.parametrize("case", KERNELS, ids=_kernel_id)
def test_kernel_ptx_and_reports(requires_blackwell, tmp_path, case):
    """Every PTX path is fenced and drained; with strict diagnostics (a missing fence or alias
    hazard raises) the trace leaves no alias finding and only allowlisted fence entries. Kernels
    that exponentiate gates flush subnormals (FTZ) only under fast math."""
    module, cls, args, dtypes = case
    mod = importlib.import_module(f"{PACKAGE}.{module}")
    op = getattr(mod, cls)(*args, **dtypes, alias_check="strict")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the reports are asserted below
        ptx = _check(tmp_path, getattr(mod, COMPILE[module]), op)
    unaudited = _unaudited(module, op)
    assert not unaudited, "\n".join(unaudited)
    assert op.checks().unbound_buffers == (), op.describe()
    drains = [o for o in op._ws_results.opt_outs if isinstance(o, OptOut) and o.check == "tmem-drain"]
    roles = {(o.role.partition("[")[0], o.reason) for o in drains}  # a shared body's instances share a waiver
    assert roles == TMEM_DRAIN_WAIVERS.get(module, set()), op.describe()
    assert [o.suppressed for o in drains] == [["1 mbarrier arrive(s)"]] * len(drains), op.describe()
    flagged = [r.describe() for r in op._ws_results.alias.results if r.status != "no hazard found"]
    assert not flagged, "\n".join(flagged)
    if module in GATE_MODULES:
        fastmath = dtypes.get("fastmath", True)
        ftz = r"\.ftz" if fastmath else ""
        assert re.search(rf"\bex2\.approx{ftz}\.f32\b", ptx), "gate exp2"
        assert re.search(rf"\brcp\.approx{ftz}\.f32\b", ptx), "gate reciprocal"
        assert fastmath or ".ftz" not in ptx


def test_kda_bprop_summary_tf32_state_term_handoffs(requires_blackwell):
    """The TF32 solve stages dO between the state and output terms; check their distinct trip handles."""
    from attn_gym.linear._delta_rule.warpdrive.kda_bprop_summary import KdaBpropSummary, compile_kda_bprop_summary
    from attn_gym.warpdrive.alias import AccessView

    op = KdaBpropSummary("bf16", 128, 64, True, **TF32, alias_check="strict")
    compile_kda_bprop_summary.__wrapped__(op)  # inspect the fresh trace, not a cached aggregate verdict
    view = AccessView(op, op._ws_role_events)
    widths = {"dstate": 128, "dstate_in": 64, "du": 16, "dy": 16, "du_in": 16}  # instruction footprints
    columns = {name: range(op.tmem_plan.col(name), op.tmem_plan.col(name) + w) for name, w in widths.items()}
    for producer, epoch, reads, writes, rows_per_partition in (
        (False, 0, set(), {"dstate", "dstate_in"}, 32),  # 32x32b seed stores
        (True, 1, {"dstate_in", "dy"}, {"dy"}, 16),  # state term into dy
        (False, 1, set(), {"du_in"}, 16),  # stage the TF32 dO input
        (True, 2, {"du_in", "du"}, {"du"}, 16),  # TF32 dO @ A into du
        (False, 2, {"dy", "du"}, {"du_in"}, 16),  # combine both terms for the solve
    ):
        accesses = [
            a
            for a in view.for_fence_side(op.trip, producer)
            if a.storage[0] == "tmem" and any(h.chan is op.trip and h.order == epoch for h in a.owning_handles)
        ]
        for mode, names in (("read", reads), ("write", writes)):
            actual = {
                (a.storage[1], a.agent, warp, lane, col)
                for a in accesses
                if getattr(a, mode)
                for warp, lanes, cols in a.parts
                for lane in lanes
                for col in cols
            }
            # MMA warp 9 issues for all four partitions; CG1 warps 4–7 each issue for their own.
            expected = {
                (name, "umma" if producer else "threads", 9 if producer else 4 + part, 32 * part + row, col)
                for name in names
                for part in range(4)
                for row in range(rows_per_partition)
                for col in columns[name]
            }
            assert actual == expected, (producer, epoch, mode)


WAIT_LD, WAIT_ST = "fence_view_async_tmem_load", "fence_view_async_tmem_store"
KDA = ("bf16", "fp32", 128, 128)
KDA_TF32 = {"state_dtype": "fp32", "beta_dtype": "fp32", **TF32}
SEEDED_KERNELS = {
    "gdn_bprop": ("GdnBprop", ("bf16", 128, True, False, True), {"gate_dtype_name": "fp32", "dstate0_dtype": "fp32"}),
    "gdn_bprop_summary": ("GdnBpropSummary", ("bf16", 128, 128), {}),
    "gdn_prefill": ("GdnPrefillCompute", (*KDA, 1, True, True, False), {}),
    "gdn_recompute": ("GdnRecompute", ("bf16", 128, 128, True), {"state_dtype": "fp32"}),
    "kda_bprop": ("KdaBprop", (*KDA, True, True, True, 152), {"beta_dtype": "fp32"}),
    "kda_bprop_summary": ("KdaBpropSummary", ("bf16", 128, 128, True), {}),
    # Exercise the chunk commit alone. With initial state, seed_kda also commits this ring
    # and would need a second by-hand wait inside the helper.
    "kda_prefill": ("KdaPrefill", (*KDA, 1, False, True, 0, 152), KDA_TF32),
    "kda_prep_prefill": (
        "KdaPrepPrefill",
        ("bf16", 128, 2, True, True, 0, 152),
        {"state_dtype": "fp32", "solve_dtype": "tf32"},
    ),
    "kda_recompute": ("KdaRecompute", (*KDA, False, 152), KDA_TF32),
    "kda_summary": ("KdaSummary", (*KDA, 152), {"beta_dtype": "fp32", **TF32}),
    "mamba2_prefill": ("Mamba2Prefill", ("bf16", "fp32", 128, 64, 1, True, True, False), {}),
    "attn_gym.warpdrive.examples.fa4_bwd": ("FlashAttentionBackward2Cta", (), {}),
}
# Waits that complete a handoff: (module, the wait, the line after it).
SEEDED = [
    ("kda_prep_prefill", WAIT_ST, "uh.commit()"),
    ("attn_gym.warpdrive.examples.fa4_bwd", WAIT_LD, "self.signal_ds()"),
]
# Ring fences that complete a handoff: (module, ring, side, the same wait by hand, the line after it).
SEEDED_RINGS = [
    ("gdn_bprop", "dq_total", "release_fence", WAIT_LD, "dq_h.release()"),
    ("gdn_bprop", "dyp", "commit_fence", WAIT_ST, "dyh.commit()"),
    ("gdn_bprop_summary", "do_prime", "commit_fence", WAIT_ST, "dph.commit()"),
    ("gdn_recompute", "y", "commit_fence", WAIT_ST, "yh.commit()"),
    ("gdn_prefill", "slot1", "commit_fence", WAIT_ST, "dh.commit()"),
    ("kda_bprop", "nbdy_in", "commit_fence", WAIT_ST, "nbdy_h.commit()"),
    ("kda_prefill", "right_state_operand_ready", "commit_fence", WAIT_ST, "rh.commit()"),
    ("kda_recompute", "sin_r", "commit_fence", WAIT_ST, "sh.commit()"),
    ("kda_summary", "sin_l", "commit_fence", WAIT_ST, "sh.commit()"),
    ("kda_summary", "sin_r", "commit_fence", WAIT_ST, "sh.commit()"),
    ("kda_prep_prefill", "o_acc", "release_fence", WAIT_LD, "oh.commit()"),
    ("mamba2_prefill", "slot1", "commit_fence", WAIT_ST, "dh.commit()"),
]


def _module(kernel: str) -> str:
    return kernel if "." in kernel else f"{PACKAGE}.{kernel}"


def _edited(monkeypatch, tmp_path, module: str, wait: str, after: str, waits: int):
    """Kernel ``module`` with ``waits`` copies of the call ``wait`` right before the line ``after``, imported from
    a copy (CuTeDSL reads a role's source from its file)."""
    module = _module(module)
    source = Path(importlib.util.find_spec(module).origin).read_text()
    call = f"cute.arch.{wait}()\n"
    site = rf"^( *){re.escape(call)}\1(?={re.escape(after)})"
    if not re.search(site, source, re.MULTILINE):  # the ring's fence is the only wait
        site = rf"^( *)(?={re.escape(after)})"
    edited, found = re.subn(site, lambda m: m[1] + (call + m[1]) * waits, source, flags=re.MULTILINE)
    assert found == 1, (module, after, found)
    return _import_edited(monkeypatch, tmp_path, module, edited)


def _import_edited(monkeypatch, tmp_path, module: str, edited: str):
    """Import the source ``edited`` as ``module`` from a file under ``tmp_path``."""
    path = tmp_path / f"{module.rpartition('.')[2]}.py"
    path.write_text(edited)
    spec = importlib.util.spec_from_file_location(module, path)
    mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, mod)
    spec.loader.exec_module(mod)
    return mod


def _seeded_findings(kernel: str, mod, tmp_path, **fences) -> list:
    name, args, dtypes = SEEDED_KERNELS[kernel]
    op = getattr(mod, name)(*args, **dtypes)
    for ring, (side, value) in fences.items():
        setattr(getattr(op, ring), side, value)  # in place, on the built channel
    (build,) = (f for n, f in vars(mod).items() if n.startswith("compile_") and n != "compile_tvm_ffi")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the alias report also names some of these edits
        return _findings(tmp_path / "ptx", build, op)[1]


@pytest.mark.parametrize("waits", [0, 2], ids=["missing", "repeated"])
@pytest.mark.parametrize("kernel, wait, after", SEEDED, ids=lambda v: re.findall(r"\w+", v)[-1])
def test_missing_completion_is_reported(requires_blackwell, monkeypatch, tmp_path, kernel, wait, after, waits):
    """Only the handoff check reports a signal whose completing wait is gone; repeating the wait,
    a harmless edit of the same line, reports nothing."""
    if "fa4" in kernel:
        pytest.importorskip("flash_attn.cute")
    found = _seeded_findings(kernel, _edited(monkeypatch, tmp_path, kernel, wait, after, waits), tmp_path)
    assert {f.rule for f in found} == (set() if waits else {"tmem-drain"}), [f.describe() for f in found]


COMMIT_GROUP, WAIT_GROUP = "cute.arch.cp_async_commit_group()", "cute.arch.cp_async_wait_group({})"
DRAIN = (COMMIT_GROUP, WAIT_GROUP.format(0))
# What a beta stage's copy and commit are replaced with, and the rules that breaks. ``bh.commit()`` signals
# at once, as on a ``Threads`` ring, so the thread must first complete its copies. ``{commit}`` keeps the ``CpAsync`` ring.
BETA_HANDOFFS = {
    "drained": (("{copy}", *DRAIN, "bh.commit()"), set()),
    "drained-twice": (("{copy}", *DRAIN, *DRAIN, "bh.commit()"), set()),
    "undrained": (("{copy}", "bh.commit()"), {"cp-async", "cp-async-exit"}),
    "one-lane-waits": (("{copy}", COMMIT_GROUP, "if lane == 0:", "    " + DRAIN[1], "bh.commit()"), {"cp-async"}),
    "wait-without-a-group": (("{copy}", DRAIN[1], "bh.commit()"), {"cp-async", "cp-async-exit"}),
    "wait-leaves-a-group": (("{copy}", COMMIT_GROUP, WAIT_GROUP.format(1), "bh.commit()"), {"cp-async"}),
    # The view outlives its handle, so the lifetime check cannot see the copy.
    "copy-after-commit": (("dst = bh.data", "{commit}", "{copy_to_dst}"), {"cp-async", "cp-async-exit"}),
    "ordinary-store": (("{copy}", "bh.data[lane + 32] = Float32(0.0)", "{commit}"), {"cp-async-store"}),
}


@pytest.mark.parametrize("handoff", BETA_HANDOFFS)
@pytest.mark.parametrize("kernel", ["gdn_bprop", "gdn_prefill"])
def test_beta_copies_land_before_the_stage_is_published(requires_blackwell, monkeypatch, tmp_path, kernel, handoff):
    """Only a commit that waits for every lane's copies may replace the hardware's, which covers nothing else."""
    lines, rules = BETA_HANDOFFS[handoff]
    source = Path(importlib.util.find_spec(_module(kernel)).origin).read_text()
    site = r"^( *)with beta\.produce\(\) as bh:\n *(copy_beta\(bh\.data, .*)$"

    def rewrite(m):
        named = {"copy": m[2], "commit": "bh.commit()", "copy_to_dst": m[2].replace("bh.data", "dst")}
        return "\n".join(m[1] + line.format(**named) for line in ("bh = beta.acquire()", *lines))

    edited, found = re.subn(site, rewrite, source, flags=re.MULTILINE)
    assert found == 1
    if "{commit}" not in lines:
        edited, found = re.subn(r"(self\.beta = Ring\(\w+, )CpAsync", r"\1Threads", edited)
        assert found == 1
    mod = _import_edited(monkeypatch, tmp_path, _module(kernel), edited)
    found = _seeded_findings(kernel, mod, tmp_path)
    assert {f.rule for f in found} == rules, [f.describe() for f in found]


@pytest.mark.parametrize("waits", [0, 1], ids=["missing", "by-hand"])
@pytest.mark.parametrize("kernel, ring, side, wait, after", SEEDED_RINGS, ids=[s[1] for s in SEEDED_RINGS])
def test_missing_ring_completion_is_reported(
    requires_blackwell, monkeypatch, tmp_path, kernel, ring, side, wait, after, waits
):
    """The same for a ring's fence; writing the wait by hand instead reports nothing."""
    mod = _edited(monkeypatch, tmp_path, kernel, wait, after, waits)
    found = _seeded_findings(kernel, mod, tmp_path, **{ring: (side, ())})
    assert {f.rule for f in found} == (set() if waits else {"tmem-drain"}), [f.describe() for f in found]


@pytest.mark.parametrize(
    "kernel, ring, fence", [("kda_bprop_summary", "trip", ("tmem_load",)), ("kda_bprop", "state_in", ())]
)
def test_waiver_does_not_cover_the_release_it_relies_on(requires_blackwell, tmp_path, kernel, ring, fence):
    """These waivers name a later release that completes the accesses. Without that release's
    fence the check reports it, though the waiver is still there."""
    mod = importlib.import_module(_module(kernel))
    found = _seeded_findings(kernel, mod, tmp_path, **{ring: ("release_fence", fence)})
    assert {f.rule for f in found} == {"tmem-drain"}, [f.describe() for f in found]


@pytest.mark.parametrize("ring", ["kk", "u_acc"])
def test_gdn_bprop_publishes_completed_reads(requires_blackwell, ring):
    """KK's early return and the U return from #1304 both need wait::ld before the commit."""
    from attn_gym.linear._delta_rule.warpdrive.gdn_bprop import GdnBprop, compile_gdn_bprop
    from attn_gym.testing.warpdrive import raises_protocol

    _, args, kwargs = SEEDED_KERNELS["gdn_bprop"]
    op = GdnBprop(*args, **kwargs)
    getattr(op, ring).release_fence = ()
    raises_protocol(rf"releases={ring}.*tmem_load", lambda: compile_gdn_bprop.__wrapped__(op))


def test_gdn_bprop_waits_before_reusing_accumulators(requires_blackwell):
    """Pin the receiving half of the backward schedule, including both paths out of KK.

    releases= checks the reader, not where the MMA warp waits. Dynamic guards and the
    loop backedge keep this kernel outside the straight-line phase and alias checks.
    """
    from attn_gym.linear._delta_rule.warpdrive.gdn_bprop import GdnBprop, compile_gdn_bprop

    _, args, kwargs = SEEDED_KERNELS["gdn_bprop"]
    op = GdnBprop(*args, **kwargs)
    compile_gdn_bprop.__wrapped__(op)
    roles = op._ws_role_events
    replies = {
        (source.name, ev.data["handle"].chan.name)
        for role in roles
        for ev in role.events
        for source in ev.data.get("releases", ())
    }
    mma = next(role for role in roles if role.name == "mma")
    # First A is the KK/QK reply, second A carries dA. A wait must follow the
    # original fill and precede the acquire for the next write to those columns.
    opened = {}
    for i, ev in enumerate(mma.events):
        if ev.kind == "open":
            h = ev.data["handle"]
            opened.setdefault((h.chan.name, h.producer), []).append(i)
    for product, reply, overwrite in (
        ("kk", "kk_free", "ks"),  # state chunk only
        ("kk", "a", "z_acc"),  # also when there is no state
        ("ks", "y", "z_acc"),
        ("z_acc", "z", "dm_acc"),
        ("dm_acc", "dm", None),  # before the next trip's KK
        ("a_acc", "a", "u_acc"),
        ("u_acc", "u", "da_acc"),
        ("du_total", "du_in", "z_acc"),  # the Z product reads the restaged dU
    ):
        assert (product, reply) in replies
        start = opened[product, True][0]
        wait = opened[reply, False][0]
        stop = opened[overwrite, True][0] if overwrite else len(mma.events)
        assert start < wait < stop, (product, reply, overwrite)
        # kk_free and KS are in the same conditional; dm must wait inside the chunk loop.
        assert mma.events[wait].where == mma.events[stop if overwrite else start].where


def test_dropped_audited_fence_fails(requires_blackwell, tmp_path):
    """Dropping the wait::ld must identify cg2's Q/K loads before cg0's next write, even
    though the release is already unverified for unrelated TMEM traffic."""
    from attn_gym.linear._delta_rule.warpdrive.kda_bprop import KdaBprop, compile_kda_bprop

    op = KdaBprop("bf16", "fp32", 128, 128, True, True, True, 152, beta_dtype="fp32", alias_check="strict")
    op.qk_raw.release_fence = ()  # in place, on the built channel: the audit must catch it
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, found = _findings(tmp_path, compile_kda_bprop, op)
    assert {f.rule for f in found} == {"tmem-drain"}, [f.describe() for f in found]
    unaudited = _unaudited("kda_bprop", op)
    (failure,) = unaudited
    assert "qk_raw release_fence none" in failure
    for operand in ("qraw", "kraw"):
        assert f"tmem_load: cg2 read {operand}" in failure


@pytest.mark.parametrize("raw_inputs", [False, True])
@pytest.mark.parametrize("cls", ["GdnPrefillCompute", "GdnPrefillGmem"])
def test_gdn_prefill_v_requires_proxy_fence(requires_blackwell, cls, raw_inputs):
    """compute1 reads V with ldmatrix and the next TMA fill overwrites the stage: the ring derives
    the proxy fence, and the strict check rejects opting out of it."""
    from attn_gym.linear._delta_rule.warpdrive import gdn_prefill
    from attn_gym.warpdrive.protocol import ProtocolError

    args = ("bf16", "fp32", 128, 128, 1, True, True, False)
    op = getattr(gdn_prefill, cls)(*args, raw_inputs=raw_inputs, alias_check="strict")
    assert op.v.release_fence == ("smem_async",)
    op.v.release_fence, op.v.release_fence_overridden = (), True
    with pytest.raises(ProtocolError, match="v release_fence none  missing fence"):
        gdn_prefill.compile_gdn_prefill.__wrapped__(op)


@pytest.mark.parametrize(
    "module,cls,args",
    [
        ("gdn_prefill", "GdnPrefillCompute", ("bf16", "fp32", 128, 128, 1, True, True, True)),
        ("gdn_prefill", "GdnPrefillGmem", ("bf16", "fp32", 128, 128, 1, True, True, False)),
        ("gdn_summary", "GdnSummary", ("bf16", 128, 128)),
    ],
)
def test_raw_gdn_norm_reads_are_proxy_fenced(requires_blackwell, tmp_path, module, cls, args):
    """Raw inputs read Q and K rows from stages that TMA refills. The strict check does not see these raw
    reads, so check the PTX: a proxy fence follows each row's loads, before any barrier arrival."""
    mod = importlib.import_module(f"{PACKAGE}.{module}")
    ptx = _check(tmp_path, getattr(mod, COMPILE[module]), getattr(mod, cls)(*args, raw_inputs=True))
    events = re.findall(r"ld\.shared\.v4\.b32|fence\.proxy\.async|mbarrier\.arrive", ptx)
    runs = [(event, len(list(run))) for event, run in itertools.groupby(events)]
    # One 128-column row is 16 loads; shorter runs are work items and gates.
    following = [after for (event, count), (after, _) in itertools.pairwise(runs) if event[:2] == "ld" and count >= 16]
    assert following and set(following) == {"fence.proxy.async"}


def test_kda_bprop_dstate_requires_proxy_fence(requires_blackwell):
    """Both the seed and capture stores must publish Dstate to the MMA's async proxy."""
    from attn_gym.linear._delta_rule.warpdrive.kda_bprop import KdaBprop, compile_kda_bprop
    from attn_gym.warpdrive.alias import AccessView
    from attn_gym.warpdrive.protocol import ProtocolError

    op = KdaBprop("bf16", "fp32", 128, 64, True, True, True, 152, beta_dtype="fp32", alias_check="strict")
    op.dstate.commit_fence = ()
    with pytest.raises(ProtocolError, match="dstate commit_fence none  missing fence"):
        compile_kda_bprop.__wrapped__(op)
    (failure,) = op._ws_results.fences.flagged
    missing = [m for m in failure.missing if m.startswith("smem_async: cg1 write Dstate by threads @ ")]
    cg1 = next(role for role in op._ws_role_events if role.name == "cg1")
    missing_epochs = {
        ev.data["handle"].order
        for ev in cg1.events
        if ev.kind == "close"
        and ev.data["handle"].chan is op.dstate
        and ev.data["handle"].producer
        and any(f"before consumer umma read; handoff @ {ev.site}:" in m for m in missing)
    }
    assert missing_epochs == {0, 1}, failure.describe()

    # The bound buffer can imply an MMA reader; the actual readers must also name their handle.
    view = AccessView(op, op._ws_role_events)
    readers = {
        (a.role.name, a.agent)
        for a in view.for_fence_side(op.dstate, False)
        if a.storage == ("smem", "Dstate") and a.read and a.handle is not None and a.handle.chan is op.dstate
    }
    assert readers == {("mma", "umma"), ("cg2", "threads")}


@pytest.mark.parametrize("case", BUNDLES, ids=_bundle_id)
def test_bundle_ptx_is_fenced(requires_blackwell, tmp_path, case):
    module, args, *kwargs = case
    mod = importlib.import_module(f"{PACKAGE}.bundles.{module}")
    _check(tmp_path, mod._compile_warmup_forward, *args, **(kwargs[0] if kwargs else {}))


@pytest.mark.parametrize("saved_entries,exit_cotangent", [(False, False), (True, False), (True, True)])
def test_chain_backward_bundle_reports(requires_blackwell, tmp_path, saved_entries, exit_cotangent):
    """Saved entries remove V from the summary stage; without an exit cotangent it skips the last piece."""
    from attn_gym.linear._delta_rule.warpdrive.bundles.kda_chain_backward import _compile_chain_backward

    _check(
        tmp_path,
        _compile_chain_backward,
        BF16,
        FP32,
        FP32,
        I32,
        seed_dtype=None,
        dseed_dtype=FP32 if exit_cotangent else None,
        has_dstate0=exit_cotangent,
        d_k=128,
        d_v=128,
        d_o=128,
        chain_rows=16,
        num_sm=152,
        use_int64_offsets=False,
        precision=OperandDtypes("tf32", "bf16" if saved_entries else "tf32"),
        saved_x_rank=5 if saved_entries else None,
    )


@pytest.mark.parametrize("has_state", [False, True], ids=["stateless", "state"])
def test_warmup_backward_bundle_ptx_is_fenced(requires_blackwell, tmp_path, has_state):
    """The uncut backward bundle also runs KdaBprop and KdaBpropSummary."""
    from attn_gym.linear._delta_rule.warpdrive.bundles.kda_warmup_backward import _compile_warmup_backward

    state = FP32 if has_state else None
    args = (None, 152, BF16, FP32, FP32, state, I32, 128, 128, has_state, has_state, False, TF32["precision"])
    _check(tmp_path, _compile_warmup_backward, *args)


@pytest.mark.parametrize("has_state", [False, True], ids=["stateless", "state"])
def test_gdn_warmup_backward_bundle_ptx_is_fenced(requires_blackwell, tmp_path, has_state):
    from attn_gym.linear._delta_rule.warpdrive.bundles.gdn_warmup_backward import _compile_warmup_backward

    states = (FP32 if has_state else None,) * 3
    _check(tmp_path, _compile_warmup_backward, None, BF16, FP32, FP32, I32, *states, 152, 128, 128, False)


@pytest.mark.parametrize("h_dtype", [None, FP32], ids=["forward-states", "summary"])
def test_gdn_chain_backward_head_ptx_is_fenced(requires_blackwell, tmp_path, h_dtype):
    from attn_gym.linear._delta_rule.warpdrive.bundles.gdn_chain_backward import _compile_chain_backward_head

    args = (BF16, FP32, FP32, I32, h_dtype, FP32, FP32, None, 152, 128, 128, 16, False)
    _check(tmp_path, _compile_chain_backward_head, *args)


def test_gdn_chain_backward_tail_ptx_is_fenced(requires_blackwell, tmp_path):
    from attn_gym.linear._delta_rule.warpdrive.bundles.gdn_chain_backward import _compile_chain_backward_tail

    args = (BF16, FP32, FP32, FP32, FP32, None, FP32, 152, 128, 128, 16, False)
    _check(tmp_path, _compile_chain_backward_tail, *args)


@pytest.mark.parametrize("restore", [False, True], ids=["trace", "restore"])
def test_dropped_tma_audit_fails(restore, audited_tma_channels, monkeypatch, request):
    from attn_gym.linear._delta_rule.warpdrive.gdn_tinv import GdnTinv, compile_gdn_tinv
    from attn_gym.warpdrive.kernel import TraceResults
    from attn_gym.warpdrive.tma import TmaReport

    if not restore:
        request.getfixturevalue("requires_blackwell")
    op = GdnTinv("bf16", 128, beta_dtype="fp32")
    kernel = f"{PACKAGE}.gdn_tinv.GdnTinv"
    monkeypatch.setitem(audited_tma_channels, kernel, audited_tma_channels[kernel] - {"k"})
    with pytest.raises(AssertionError, match=rf"{kernel}: unaudited TMA channels \['k'\]"):
        if restore:
            op.__cute_restore_trace__(TraceResults(ready=True, tma={"k": TmaReport(unverified=["unknown bytes"])}))
        else:
            compile_gdn_tinv.__wrapped__(op)


@pytest.mark.parametrize("checkpoint_dtype", [None, FP32, BF16])
def test_chain_checkpoint_ptx_is_fenced(requires_blackwell, tmp_path, checkpoint_dtype):
    from attn_gym.linear._delta_rule.warpdrive.bundles.kda_chain_forward import _compile_chain_forward

    args = (BF16, FP32, FP32, I32, FP32, FP32, 128, 128, 16, 152, False, OperandDtypes("tf32", "bf16"))
    _check(tmp_path, _compile_chain_forward, *args, checkpoint_dtype=checkpoint_dtype)


@pytest.mark.parametrize("checkpoint_dtype,raw_inputs", [(None, False), (FP32, False), (BF16, False), (None, True)])
def test_gdn_chain_checkpoint_ptx_is_fenced(requires_blackwell, tmp_path, checkpoint_dtype, raw_inputs):
    from attn_gym.linear._delta_rule.warpdrive.bundles.gdn_chain_forward import _compile_chain_forward

    gate = BF16 if raw_inputs else FP32
    args = (BF16, FP32, gate, gate, FP32, 152, 128, 128, 16, False)
    _check(tmp_path, _compile_chain_forward, *args, checkpoint_dtype=checkpoint_dtype, raw_inputs=raw_inputs)
