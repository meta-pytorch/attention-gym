# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Adapted from cudnn-frontend a2e1aec9, frost/kernel/mamba2_chain_forward_f16.py.

"""Compute piece entry states from the actual seed with the 64-token prefill recurrence."""

from cutlass import Float32, Int32, cute

from attn_gym.warpdrive.cache import (
    compile_tvm_ffi,
    get_compile_target,
    jit_cache,
    make_fake_strided_tensor,
)
from attn_gym.warpdrive.primitives.ragged_tma import make_fake_tma_slots

from ..common import IO_CUTE_DTYPES
from ..mamba2_chunk128 import N, P
from ..mamba2_decay import SCAN_B_T, step_name_suffix
from ..mamba2_recompute import Mamba2Recompute
from ..piece_chain import launch_chain_tables
from .tvm_ffi import make_counter_signature, work_items_signature


def table_signatures():
    """cu_seqlens, cu_pieces, both row offsets/counts/item tables, and the scheduler ring."""
    return (
        *(make_counter_signature(cute.sym_int()) for _ in range(4)),
        make_counter_signature(),
        make_counter_signature(),
        work_items_signature(cute.sym_int()),
        work_items_signature(cute.sym_int()),
        make_counter_signature(cute.sym_int()),
    )


@jit_cache
def compile_mamba2_prefix_entries(
    dtype: str, has_bias: bool, dt_softplus: bool, dt_limit: tuple[float, float],
    has_seed: bool, num_sm: int,
):  # fmt: skip
    scan = Mamba2Recompute(
        dtype, checkpoints=False, chunk_size=SCAN_B_T, final_state=True,
        state_dtype="fp32" if has_seed else None, has_bias=has_bias,
        dt_softplus=dt_softplus, dt_limit=dt_limit,
    )  # fmt: skip

    @cute.jit
    def entry(span_budget, b, x, dt, a, bias, table, counter, slots, seed, states, units, stream):
        cu, cu_pieces, main_rows, summary_rows, count, summary_count, items, prefixes, sched = table
        launch_chain_tables(
            SCAN_B_T, Int32(cu_pieces.shape[0]) - 1, span_budget, Int32(x.shape[1]), Int32(x.shape[0]),
            cu, cu_pieces, main_rows, summary_rows, count, summary_count, items, prefixes, sched, stream,
            num_ctas=num_sm, prefixes=True,
        )  # fmt: skip
        scan(
            b, x, dt, a, bias, prefixes, count, counter, None, slots, seed, states, None,
            units, None, stream,
        )  # fmt: skip

    t, h, g = (cute.sym_int() for _ in range(3))
    io = IO_CUTE_DTYPES[dtype]
    fake = make_fake_strided_tensor

    def state():
        return fake(Float32, (cute.sym_int(), h, P, N), stride_divisibility=4)

    name = f"wd_mamba2_prefix_{dtype}" + "_seed" * has_seed
    name += step_name_suffix(has_bias, dt_softplus, dt_limit)
    return compile_tvm_ffi(
        entry, Int32(0), fake(io, (t, g, N), stride_divisibility=8),
        fake(io, (t, h, P), stride_divisibility=8), fake(Float32, (t, h), contiguous_dim=None),
        fake(Float32, (h,)), fake(Float32, (h,)) if has_bias else None, table_signatures(),
        make_counter_signature(cute.sym_int()), make_fake_tma_slots(cute.sym_int()),
        state() if has_seed else None, state(), Int32(1),
        name=name,
        gpu_arch=get_compile_target().gpu_arch, opt_level=2,
    )  # fmt: skip
