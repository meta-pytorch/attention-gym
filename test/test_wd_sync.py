"""Every warpdrive GDN/KDA kernel configuration carries the tcgen05 thread-sync fences.

Each case compiles one kernel class over a static configuration (state flags, head dims, the
d_v split, the gate dtype, the prefill variant) without either cache and runs
``ptx_check.check_tcgen05_sync`` on every path of its PTX: a tcgen05 operation after a wait
needs ``tcgen05.fence::after_thread_sync``, a signal after a tcgen05 operation needs
``::before_thread_sync`` (PTX ISA 9.7.18.6.3), and every path reaching the TMEM teardown
rendezvous completes its loads and stores. ``check_tmem_handoffs`` also requires every thread
mbarrier arrive to follow the completion of the thread's TMEM loads and stores; only
kda_bprop_summary's dscale releases and kda_bprop's dstate release waive it (``unchecked("tmem-drain")``,
pinned by ``TMEM_DRAIN_WAIVERS``).
The layer emits the fences on managed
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
import inspect
import re
import warnings
from collections.abc import Iterator
from contextlib import contextmanager

import pytest

pytest.importorskip("cutlass.cute")

import cutlass
from cutlass.cutlass_dsl.cutlass import CutlassBaseDSL

from attn_gym.linear._delta_rule.warpdrive.kda_bprop import DSTATE_RELEASE_HANDS_NO_STATE_IN
from attn_gym.linear._delta_rule.warpdrive.kda_bprop_summary import DSCALE_HANDS_NO_TMEM
from attn_gym.linear._delta_rule.warpdrive.kda_common import OperandDtypes
from attn_gym.warpdrive.fences import FENCE_KINDS
from attn_gym.warpdrive.named import TMEM_TEARDOWN_BARRIER_ID
from attn_gym.warpdrive.protocol import OptOut
from attn_gym.warpdrive.ptx_check import (
    TMEM_DRAIN_TAG,
    capture_ptx,
    check_bulk_copies,
    check_executes,
    check_tcgen05_sync,
    check_tmem_handoffs,
    global_async_access,
    global_async_read,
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
        ("bf16", "fp32", 128, 128, True, True, True, 148),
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
        ("bf16", "fp32", 128, 128, True, True, True, 152, False),
        {"beta_dtype": "fp32"},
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
    ("kda_bprop_summary", "KdaBpropSummary", ("bf16", 128, 128, True, False), {}),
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
        ("bf16", "fp32", 128, 128, 1, True, True, 0, 148),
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
        ("bf16", "fp32", 128, 128, 1, True, True, 0, 152, False),
        {"beta_dtype": "fp32", "state_dtype": "fp32", **TF32},
    ),
    ("kda_prep", "KdaPrep", ("bf16", "bf16", 128, 152), {"beta_dtype": "bf16", **TF32}),
    ("kda_prep", "KdaPrep", ("bf16", "fp32", 128, 148), {"beta_dtype": "fp32", **TF32}),
    ("kda_prep", "KdaPrep", ("bf16", "fp32", 128, 152), {"beta_dtype": "fp32", **TF32}),
    ("kda_prep", "KdaPrep", ("bf16", "fp32", 64, 152), {"beta_dtype": "fp32", **TF32}),
    ("kda_prep", "KdaPrep", ("fp16", "fp16", 128, 152), {"beta_dtype": "fp16", **TF32_FP16}),
    (
        "kda_prep",
        "KdaPrep",
        ("bf16", "fp32", 128, 152, False),
        {"beta_dtype": "fp32", **TF32},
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
        ("bf16", "fp32", 128, 128, True, 148),
        {"beta_dtype": "fp32", "state_dtype": "fp32", **TF32},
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
        ("bf16", "fp32", 128, 128, True, 152, False),
        {"beta_dtype": "fp32", "state_dtype": "fp32", **TF32},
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
        ("bf16", "fp32", 128, 128, 148),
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
        ("bf16", "fp32", 128, 128, 152, False),
        {"beta_dtype": "fp32", **TF32},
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
]
KERNELS += [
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
BF16, FP32, I32 = cutlass.BFloat16, cutlass.Float32, cutlass.Int32


def _gdn_paged(has_initial_state: bool, tiles_per_head: int, state_dtype=FP32, io_dtype=BF16) -> tuple:
    """Paged GDN warmup-forward arguments: seed indices, natural-log gates, d 128."""
    states = (True, True, True, True, has_initial_state)
    return (io_dtype, state_dtype, FP32, FP32, None, 152, *states, 128, 128, tiles_per_head, False)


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
    ("kda_prep", "raw release_fence smem_async"): (
        "warp 0 refills the stage by TMA after the empty wait (external producer); consumers "
        "read it, and with an fp32 gate write it, generically: smem_async"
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
}


# The unchecked("tmem-drain") waivers a module may hold, as (role, reason); each must tag
# exactly one arrive.
TMEM_DRAIN_WAIVERS = {
    "kda_bprop": {("cg2", DSTATE_RELEASE_HANDS_NO_STATE_IN)},
    "kda_bprop_summary": {("cg1", DSCALE_HANDS_NO_TMEM)},
}


def _kernel_id(case) -> str:
    module, cls, args, kwargs = case
    precision = kwargs.get("precision") or [kwargs[k] for k in ("solve_dtype",) if k in kwargs]
    return "-".join([module, cls, *map(str, args), *precision])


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
        unaudited_reason = any(u.startswith((*FENCE_KINDS, "raw access by ")) for u in r.unverified)
        if r.status != "covered" and ((module, site) not in FENCE_UNVERIFIED or unaudited_reason):
            out.append(r.describe())
    return out


PDL_WAIT, PROXY_FENCE = r"griddepcontrol\.wait", r"fence\.proxy\.async\.global"


def _pdl_unfenced(ptx: str, pdl: dict[str, bool]) -> list:
    """In each kernel launched with programmatic dependent launch (``pdl``: each kernel's
    ``use_pdl``), the async-proxy accesses of global memory, TMA loads and bulk prefetches and
    TMA stores (``global_async_access``), that a path from the kernel entry reaches without
    ``griddepcontrol.wait`` followed by ``fence.proxy.async.global``: the earlier grids' writes
    are visible only after the wait, griddepcontrol carries no proxy ordering (see
    ``wait_for_earlier_grids``), and a TMA store may overwrite bytes an earlier grid wrote
    generically. Each thread's own path counts; a fence in another warp (a scheduler) does not."""
    unwaited = check_executes(ptx, PDL_WAIT, end=global_async_access)
    return [
        f for f in unwaited + check_executes(ptx, PROXY_FENCE, start=PDL_WAIT, end=global_async_access) if pdl[f.kernel]
    ]


@contextmanager
def _pdl_launches() -> Iterator[dict[str, bool]]:
    """Whether each kernel launched by the compiles inside the block is launched with
    programmatic dependent launch, by its PTX entry name."""
    original = vars(CutlassBaseDSL)["cuda_launch_func"]
    pdl = {}

    def record(stream, kernel, *args, use_pdl=False, **kwargs):
        pdl[str(kernel).rpartition("@")[2]] = bool(use_pdl)  # @kernels::@<entry>
        return original.__func__(stream, kernel, *args, use_pdl=use_pdl, **kwargs)

    CutlassBaseDSL.cuda_launch_func = staticmethod(record)
    try:
        yield pdl
    finally:
        CutlassBaseDSL.cuda_launch_func = original


def _compile_ptx(directory, build, *args, lineinfo=False, **kwargs) -> tuple[str, dict[str, bool]]:
    """The PTX of a compile and its kernels' ``use_pdl`` (see ``_pdl_launches``)."""
    with capture_ptx(directory, lineinfo=lineinfo) as out, _pdl_launches() as pdl:
        build.__wrapped__(*args, **kwargs)  # uncached: a cached kernel has no PTX
    (path,) = out.glob("*.ptx")
    return read_ptx(path), pdl


def _findings(tmp_path, build, *args, lineinfo=False, **kwargs) -> list:
    """PTX checker findings of a compile, ``_pdl_unfenced`` included. ``lineinfo``: compile with
    line information, which names each finding's source."""
    ptx, pdl = _compile_ptx(tmp_path, build, *args, lineinfo=lineinfo, **kwargs)
    findings = check_tcgen05_sync(ptx, teardown_barrier=TMEM_TEARDOWN_BARRIER_ID)
    findings += check_bulk_copies(ptx) + _pdl_unfenced(ptx, pdl)
    return findings + check_tmem_handoffs(ptx)


def _check(tmp_path, build, *args, **kwargs):
    findings = _findings(tmp_path, build, *args, **kwargs)
    assert not findings, "\n".join(f.describe() for f in findings)


def _guarded(ptx: str, condition: str) -> str:
    """The PTX with every PDL wait and global proxy fence run only where ``condition`` (on
    ``%rm``, set to ``%tid.x`` or ``%ctaid.x`` by a ``mov`` prefix) holds."""
    for instruction in ("griddepcontrol.wait;", "fence.proxy.async.global;"):
        block = f"{{ .reg .pred %pm; .reg .b32 %rm; {condition}; @%pm {instruction} }}"
        ptx = ptx.replace(f"\t{instruction}\n", f"\t{block}\n")
    return ptx


@pytest.mark.parametrize("cls", ["KdaPrepPrefill", "GdnPrefillCompute", "KdaBpropSummary", "GdnRecompute"])
def test_pdl_wait_fences_tma_loads(sm100_target, tmp_path, cls):
    """In every thread, every TMA load follows a PDL wait and then the global proxy fence
    (``wait_for_earlier_grids``): KdaPrepPrefill TMA-loads what KdaPrep stores generically
    (``PdlWait``); GdnPrefillCompute and KdaBpropSummary wait in their load roles, GdnRecompute
    at entry. Removing the fence or every wait, running the wait and the fence only in CTA 0, or
    only in a warp that issues no TMA load, fails the check, also with the loads' qualifiers in
    another order, and so does a bulk prefetch, tensor or not, between the wait and the fence."""
    module, _, args, dtypes = next(case for case in KERNELS if case[1] == cls)
    mod = importlib.import_module(f"{PACKAGE}.{module}")
    op = getattr(mod, cls)(*args, **dtypes)
    ptx, pdl = _compile_ptx(tmp_path, getattr(mod, COMPILE[module]), op)
    assert all(pdl.values())
    assert not _pdl_unfenced(ptx, pdl), "\n".join(f.describe() for f in _pdl_unfenced(ptx, pdl))
    for instruction in ("fence.proxy.async.global;", "griddepcontrol.wait;"):
        assert _pdl_unfenced(ptx.replace(instruction, ""), pdl)
    # The loads spelled with their source space last, which ptxas also accepts.
    respelled = ptx.replace(".global.tile.mbarrier::complete_tx::bytes", ".tile.mbarrier::complete_tx::bytes.global")
    assert respelled != ptx and _pdl_unfenced(respelled.replace("fence.proxy.async.global;", ""), pdl)
    assert _pdl_unfenced(_guarded(ptx, "mov.u32 %rm, %ctaid.x; setp.eq.u32 %pm, %rm, 0"), pdl)
    for prefetch in ("prefetch.L2.global [%rp], 16", "prefetch.tensor.2d.L2.global.tile [%rp, {%rc, %rc}]"):
        block = f"{{ .reg .b64 %rp; .reg .b32 %rc; cp.async.bulk.{prefetch}; }}\n\tfence.proxy.async.global;"
        assert _pdl_unfenced(ptx.replace("fence.proxy.async.global;", block, 1), pdl), prefetch
    # A warp that issues no TMA load, as a scheduler warp would.
    idle = next(
        w
        for w in range(op.num_threads // 32)
        if not check_executes(ptx, "(?!)", end=global_async_read, threads=[32 * w])
    )
    only_idle = f"mov.u32 %rm, %tid.x; shr.u32 %rm, %rm, 5; setp.eq.u32 %pm, %rm, {idle}"
    assert _pdl_unfenced(_guarded(ptx, only_idle), pdl)


def test_pdl_wait_fences_tma_stores(sm100_target, tmp_path):
    """KdaRecompute TMA-stores its state checkpoints over bytes an earlier grid may have written
    generically (``test/kda/test_wd_kda_recompute.py`` fills them first): the storing warp's own
    wait and global proxy fence precede the stores (E4). Running the fence in every warp but that
    one fails the check, though every TMA load is still fenced."""
    module, _, args, dtypes = next(case for case in KERNELS if case[1] == "KdaRecompute")
    mod = importlib.import_module(f"{PACKAGE}.{module}")
    op = mod.KdaRecompute(*args, **dtypes)
    ptx, pdl = _compile_ptx(tmp_path, getattr(mod, COMPILE[module]), op)
    assert all(pdl.values())
    assert not _pdl_unfenced(ptx, pdl), "\n".join(f.describe() for f in _pdl_unfenced(ptx, pdl))

    def tma_store(text: str) -> bool:
        return global_async_access(text) and not global_async_read(text)

    (store_warp,) = (
        w for w in range(op.num_threads // 32) if check_executes(ptx, "(?!)", end=tma_store, threads=[32 * w])
    )
    others = f"mov.u32 %rm, %tid.x; shr.u32 %rm, %rm, 5; setp.ne.u32 %pm, %rm, {store_warp}"
    block = f"{{ .reg .pred %pm; .reg .b32 %rm; {others}; @%pm fence.proxy.async.global; }}"
    unfenced = ptx.replace("\tfence.proxy.async.global;\n", f"\t{block}\n")
    found = _pdl_unfenced(unfenced, pdl)
    assert found and all(tma_store(f.text) for f in found), "\n".join(f.describe() for f in found)


@pytest.mark.parametrize("solve_dtype", ["bf16", "tf32"])
def test_kda_prefill_graph_labels_raw_state_signals(solve_dtype):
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
    assert "user-driven (unchecked)" in graph
    assert "slot 5: state_update_inputs_ready (arrivals: 8)" in graph
    assert "slot 6: left_state_updated_even (arrivals: 1)" in graph
    assert "slot 7: left_state_updated_odd (arrivals: 1)" in graph
    assert ("slot 10: tf32_output_operand_ready (arrivals: 4)" in graph) == (solve_dtype == "tf32")


@pytest.mark.parametrize("case", KERNELS, ids=_kernel_id)
def test_kernel_ptx_and_reports(requires_blackwell, tmp_path, case):
    """Every PTX path is fenced and drained; with strict diagnostics (a missing fence or alias
    hazard raises) the trace leaves no alias finding and only allowlisted fence entries."""
    module, cls, args, dtypes = case
    mod = importlib.import_module(f"{PACKAGE}.{module}")
    op = getattr(mod, cls)(*args, **dtypes, alias_check="strict")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the reports are asserted below
        _check(tmp_path, getattr(mod, COMPILE[module]), op)
    unaudited = _unaudited(module, op)
    assert not unaudited, "\n".join(unaudited)
    drains = [o for o in op._ws_results.opt_outs if isinstance(o, OptOut) and o.check == "tmem-drain"]
    assert {(o.role, o.reason) for o in drains} == TMEM_DRAIN_WAIVERS.get(module, set()), op.describe()
    assert [o.suppressed for o in drains] == [["1 mbarrier arrive(s)"]] * len(drains), op.describe()
    flagged = [r.describe() for r in op._ws_results.alias.results if r.status != "no hazard found"]
    assert not flagged, "\n".join(flagged)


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


@pytest.mark.parametrize("seeded", [False, True], ids=["unseeded", "seeded"])
def test_kda_bprop_summary_trip_completes_the_dstate_stores(requires_blackwell, tmp_path, seeded):
    """CG1's dscale releases follow its D/D16 stores under unchecked("tmem-drain"), each waiver
    covering that one arrive: the handoff to the MMA warp is the trip release after the block.
    Without trip's tmem_store fence the check reports that release after each waived block (the
    seed's when seeded, the rescale's)."""
    from attn_gym.linear._delta_rule.warpdrive import kda_bprop_summary
    from attn_gym.linear._delta_rule.warpdrive.kda_bprop_summary import (
        KdaBpropSummary,
        compile_kda_bprop_summary,
    )

    op = KdaBpropSummary("bf16", 128, 128, seeded)
    op.trip.release_fence = ("tmem_load",)  # in place, on the built channel
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        found = _findings(tmp_path, compile_kda_bprop_summary, op, lineinfo=True)
    assert found and {f.rule for f in found} == {"tmem-drain"}, [f.describe() for f in found]
    assert all(f.source.startswith("kda_bprop_summary.py:") for f in found), [f.describe() for f in found]
    waivers = re.findall(r"unchecked tmem-drain @ kda_bprop_summary\.py:(\d+): .* -> (.*)", op.describe())
    assert [arrives for _, arrives in waivers] == ["1 mbarrier arrive(s)"] * (1 + seeded), waivers
    source = inspect.getsource(kda_bprop_summary).splitlines()
    # The first trip release after each waiver's block (source lines count from 1).
    releases = {
        next(n for n in range(int(site), len(source)) if source[n].strip() == "th.release()") + 1 for site, _ in waivers
    }
    reported = {int(f.source.rpartition(":")[2]) for f in found}
    assert releases <= reported, (releases, reported)


@pytest.mark.parametrize(
    "args",
    [("bf16", "fp32", 128, 128, True, True, True, 152), ("bf16", "bf16", 64, 64, False, True, False, 152)],
    ids=["dk128", "dk64-split"],
)
def test_kda_bprop_state_in_release_completes_the_state_loads(requires_blackwell, tmp_path, args):
    """cg2's dstate release follows its state_in loads under unchecked("tmem-drain"), covering
    that one arrive: the next write of those columns waits for the state_in release after it.
    Without state_in's tmem_load fence the check reports that release."""
    from attn_gym.linear._delta_rule.warpdrive import kda_bprop
    from attn_gym.linear._delta_rule.warpdrive.kda_bprop import KdaBprop, compile_kda_bprop

    op = KdaBprop(*args, beta_dtype="fp32")
    op.state_in.release_fence = ()  # in place, on the built channel
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        found = _findings(tmp_path, compile_kda_bprop, op, lineinfo=True)
    assert found and {f.rule for f in found} == {"tmem-drain"}, [f.describe() for f in found]
    waivers = re.findall(r"unchecked tmem-drain @ kda_bprop\.py:(\d+): .* -> (.*)", op.describe())
    assert [arrives for _, arrives in waivers] == ["1 mbarrier arrive(s)"], waivers
    source = inspect.getsource(kda_bprop).splitlines()
    ((site, _),) = waivers
    release = next(n for n in range(int(site), len(source)) if source[n].strip().startswith("sih.release(")) + 1
    assert release in {int(f.source.rpartition(":")[2]) for f in found}, [f.describe() for f in found]


def test_dropped_audited_fence_fails(requires_blackwell, tmp_path):
    """Dropping the wait::ld must identify cg2's Q/K loads before cg0's next write, even
    though the release is already unverified for unrelated TMEM traffic; the TMEM handoff
    check also reports that release."""
    from attn_gym.linear._delta_rule.warpdrive.kda_bprop import KdaBprop, compile_kda_bprop

    op = KdaBprop("bf16", "fp32", 128, 128, True, True, True, 152, beta_dtype="fp32", alias_check="strict")
    op.qk_raw.release_fence = ()  # in place, on the built channel: the audit must catch it
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        found = _findings(tmp_path, compile_kda_bprop, op, lineinfo=True)
    assert found and {f.rule for f in found} == {"tmem-drain"}, [f.describe() for f in found]
    lines, first = inspect.getsourcelines(KdaBprop.cg2_chunk)
    release = first + next(n for n, text in enumerate(lines) if text.strip() == "qh.release()")
    assert f"kda_bprop.py:{release}" in {f.source for f in found}, [f.describe() for f in found]
    unaudited = _unaudited("kda_bprop", op)
    (failure,) = unaudited
    assert "qk_raw release_fence none" in failure
    for operand in ("qraw", "kraw"):
        assert f"tmem_load: cg2 read {operand}" in failure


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


def _tags(tmp_path) -> int:
    """The arrives that ``unchecked("tmem-drain")`` tagged in the PTX ``_compile_ptx`` captured in
    ``tmp_path``."""
    (path,) = tmp_path.glob("*.ptx")
    return read_ptx(path).count(f"mbarrier.arrive.shared.b64 {TMEM_DRAIN_TAG},")


@pytest.mark.parametrize("saved_entries,exit_cotangent", [(False, False), (True, False), (True, True)])
def test_chain_backward_bundle_reports(requires_blackwell, tmp_path, saved_entries, exit_cotangent):
    """Saved entries remove V from the summary stage; without an exit cotangent it skips the last
    piece. The bundle's KdaBprop and KdaBpropSummary hold the waived releases, which the PTX checks
    read from their tags."""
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
    assert _tags(tmp_path) > 0


@pytest.mark.parametrize("has_state", [False, True], ids=["stateless", "state"])
def test_warmup_backward_bundle_ptx_is_fenced(requires_blackwell, tmp_path, has_state):
    """The uncut backward bundle also runs KdaBprop and KdaBpropSummary."""
    from attn_gym.linear._delta_rule.warpdrive.bundles.kda_warmup_backward import _compile_warmup_backward

    state = FP32 if has_state else None
    args = (None, 152, BF16, FP32, FP32, state, I32, 128, 128, has_state, has_state, False, TF32["precision"])
    _check(tmp_path, _compile_warmup_backward, *args)
    assert _tags(tmp_path) > 0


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


@pytest.mark.parametrize(
    "final_state_dtype, checkpoint_dtype",
    [(FP32, None), (FP32, FP32), (FP32, BF16), (None, FP32)],
    ids=["final", "final-fp32-checkpoints", "final-bf16-checkpoints", "checkpoints-only"],
)
def test_chain_checkpoint_ptx_is_fenced(requires_blackwell, tmp_path, final_state_dtype, checkpoint_dtype):
    """The item-end checkpoint loads are fenced and completed with or without a final state."""
    from attn_gym.linear._delta_rule.warpdrive.bundles.kda_chain_forward import _compile_chain_forward

    precision = OperandDtypes("tf32", "bf16")
    args = (BF16, FP32, FP32, I32, FP32, final_state_dtype, FP32, 128, 128, 16, 152, False, precision)
    _check(tmp_path, _compile_chain_forward, *args, checkpoint_dtype=checkpoint_dtype)
