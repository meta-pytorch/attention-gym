# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Adapted from cudnn-frontend a2e1aec9, frost/kernel/mamba2_chain_{forward,backward}_f16.py.

"""Prepare Mamba2 piece entries for the prefill or both ends of a backward piece.

The training chain walks 128-token affine summaries. Its forward and adjoint use the same
FP32 transition, the sum of A * step / ln(2). A direct prefix instead scans from the original
seed in the output scan's 64-token chunks; it never constructs an unrepresentable affine map.
"""

from dataclasses import dataclass
from typing import Literal

import cutlass
import torch
from cutlass import Float32, Int32, cute

from attn_gym._backends.arch import get_device_properties
from attn_gym._backends.cute.utils import normalize_tma_tensor, requires_int64_abi
from attn_gym.linear._delta_rule.wd_support import IO_DTYPE_NAMES
from attn_gym.warpdrive.cache import (
    compile_tvm_ffi,
    get_compile_target,
    jit_cache,
    make_fake_compact_tensor,
    make_fake_strided_tensor,
)
from attn_gym.warpdrive.cache.target import compile_target_scope, detect_compile_target
from attn_gym.warpdrive.primitives.ragged_tma import make_fake_tma_slots

from ..common import IO_CUTE_DTYPES
from ..contract import (
    IO_DTYPES,
    dtype_name,
    validate_cuda_tensors,
    validate_dt_eff_out,
    validate_head_groups,
    validate_mamba2_steps,
    validate_pre_gate_out,
    validate_seqlens,
    validate_tensor,
)
from ..drivers.plan import PieceTable, chain_buffers, tma_slots
from ..mamba2_bprop_summary import Mamba2BpropSummary
from ..mamba2_chunk128 import TRAIN_B_T, N, P
from ..mamba2_decay import NO_DT_LIMIT, SCAN_B_T, step_name_suffix
from ..mamba2_prefill import Mamba2Prefill, compile_mamba2_prefill
from ..mamba2_recompute import Mamba2Recompute
from ..piece_chain import (
    CHAIN_MAX_PIECES,
    chain_rows_per_cta,
    launch_chain_tables,
    launch_state_chain,
    min_piece_slots,
)
from ..scratch import Spec
from .mamba2_prefix import compile_mamba2_prefix_entries, table_signatures
from .tvm_ffi import make_counter_signature


@jit_cache
def compile_mamba2_chain(
    dtype: str, has_bias: bool, dt_softplus: bool, dt_limit: tuple[float, float],
    has_seed: bool, paired: bool, chain_rows: int, num_sm: int, has_terminal: bool,
):  # fmt: skip
    """Prepare the forward entries, and (for backward) the outgoing cotangents, in one host."""
    fwd = Mamba2Recompute(
        dtype, checkpoints=False, final_state=True, transition_out=True,
        has_bias=has_bias, dt_softplus=dt_softplus, dt_limit=dt_limit,
    )  # fmt: skip
    adjoint = (
        Mamba2BpropSummary(dtype, has_bias=has_bias, dt_softplus=dt_softplus, dt_limit=dt_limit) if paired else None
    )

    @cute.jit
    def entry(
        span_budget, b, x, dt, a, bias, table, counter, slots, update, transition, entries, seed,
        c, dpre, state_g, dx_end, terminal, units, stream,
    ):  # fmt: skip
        cu, cu_pieces, main_rows, summary_rows, count, summary_count, items, work, sched = table
        heads = Int32(x.shape[1])
        launch_chain_tables(
            TRAIN_B_T, Int32(cu_pieces.shape[0]) - 1, span_budget, heads, Int32(x.shape[0]),
            cu, cu_pieces, main_rows, summary_rows, count, summary_count, items, work, sched, stream, num_ctas=num_sm,
            main_b_t=TRAIN_B_T if paired else SCAN_B_T,
        )  # fmt: skip
        fwd(
            b, x, dt, a, bias, work, summary_count, counter, None, slots, None, update,
            transition, units, None, stream,
        )  # fmt: skip
        if cutlass.const_expr(paired):
            adjoint(c, dpre, dt, a, bias, work, summary_count, slots, None, state_g, stream)
        launch_state_chain(
            P, N, chain_rows, False, heads, Int32(cu.shape[0]) - 1, update, transition, entries,
            seed, main_rows, None, stream, scalar=True,
            reverse=(state_g, dx_end, terminal) if cutlass.const_expr(paired) else None,
        )  # fmt: skip

    t, h, g, seqs, capacity = (cute.sym_int() for _ in range(5))
    io = IO_CUTE_DTYPES[dtype]
    fake = make_fake_strided_tensor

    def state(rows):
        return fake(Float32, (rows, h, P, N), stride_divisibility=4)

    name = f"wd_mamba2_chain_{'paired' if paired else 'forward'}_{dtype}"
    name += "_seed" * has_seed + "_term" * has_terminal
    name += step_name_suffix(has_bias, dt_softplus, dt_limit)
    return compile_tvm_ffi(
        entry, Int32(0), fake(io, (t, g, N), stride_divisibility=8),
        fake(io, (t, h, P), stride_divisibility=8), fake(Float32, (t, h), contiguous_dim=None),
        fake(Float32, (h,)), fake(Float32, (h,)) if has_bias else None, table_signatures(),
        make_counter_signature(cute.sym_int()), make_fake_tma_slots(cute.sym_int()),
        state(capacity), make_fake_compact_tensor(Float32, (capacity, h), assumed_align=4),
        state(capacity), state(seqs) if has_seed else None,
        fake(io, (t, g, N), stride_divisibility=8) if paired else None,
        fake(io, (t, h, P), stride_divisibility=8) if paired else None,
        state(capacity) if paired else None, state(capacity) if paired else None,
        state(seqs) if has_terminal else None, Int32(1),
        name=name,
        gpu_arch=get_compile_target().gpu_arch, opt_level=2,
    )  # fmt: skip


ChainMode = Literal["affine", "prefix", "paired"]


def normalize_dense_state(state: torch.Tensor | None) -> torch.Tensor | None:
    if state is None:
        return None
    if not state.is_floating_point():
        raise TypeError("the Mamba2 initial_state must be floating point")
    return normalize_tma_tensor(state.float())


@dataclass(frozen=True)
class Mamba2Chain:
    """Per-call workspace. Do not reuse it on concurrent streams.

    ``buffers['cu_pieces']`` and ``buffers['main_rows']`` delimit the populated flat slots for
    each sequence (divide main_rows by H). ``state_x`` holds each piece's forward entry;
    ``state_dx_end`` holds its outgoing cotangent. Unfilled slots are never consumed.
    """

    span_budget: int
    heads: int
    num_sm: int
    chain_rows: int
    mode: ChainMode
    buffers: dict[str, torch.Tensor]
    tma_slots: torch.Tensor

    @property
    def units(self) -> int:
        """CTAs of the persistent piece launches: one wave, capped at the work-table rows."""
        return min(self.num_sm, self.buffers["work_items"].shape[0])

    @classmethod
    def allocate(
        cls,
        cu_seqlens: torch.Tensor,
        heads: int,
        table: PieceTable,
        *,
        mode: ChainMode = "affine",
        tma_tensors: int = 2,
        scratch: dict[str, Spec | None] | None = None,
    ) -> "Mamba2Chain":
        """Reserve a shape-derived capacity, independent of the device's packed lengths, carved
        with ``tma_slots`` and any caller ``scratch`` from one allocation."""
        validate_cuda_tensors(cu_seqlens)
        seqs = validate_seqlens(cu_seqlens)
        if cu_seqlens.dtype != torch.int32:
            raise ValueError("the Mamba2 piece table requires int32 cu_seqlens")
        if not 1 <= heads <= 65535:
            raise ValueError("need 1..65535 heads")
        if table.span_budget < 0:
            raise ValueError("span_budget must be nonnegative")
        min_slots, max_slots = min_piece_slots(seqs, table.span_budget), seqs * CHAIN_MAX_PIECES
        if not min_slots <= table.slots <= max_slots:
            raise ValueError(f"need {min_slots}..{max_slots} piece slots for {seqs} sequences")
        if mode not in ("affine", "prefix", "paired"):
            raise ValueError(f"unknown Mamba2 chain mode {mode!r}")
        if table.slots * heads * P * N >= 2**31:
            raise ValueError("the Mamba2 chain's piece states must fit in int32")
        device = cu_seqlens.device
        sm = get_device_properties(device).multi_processor_count
        rows = 0 if mode == "prefix" else chain_rows_per_cta(P, N, seqs, heads, sm, scalar=True)
        buffers = chain_buffers(
            seqs,
            table.slots,
            heads,
            P,
            N,
            device,
            backward=mode == "paired",
            scalar_transition=True,
            prefixes=mode == "prefix",
            scratch={"tma_slots": tma_slots(tensors=tma_tensors, b_t=TRAIN_B_T, keys=heads), **(scratch or {})},
        )
        return cls(table.span_budget, heads, sm, rows, mode, buffers, buffers.pop("tma_slots"))

    def _prepare(
        self, c: torch.Tensor, b: torch.Tensor, x: torch.Tensor, dt: torch.Tensor, a: torch.Tensor,
        bias: torch.Tensor | None, cu: torch.Tensor, seed: torch.Tensor | None,
        dt_softplus: bool, dt_limit: tuple[float, float], *, dpre: torch.Tensor | None = None,
        terminal: torch.Tensor | None = None,
    ) -> None:  # fmt: skip
        buf = self.buffers
        paired = self.mode == "paired"
        validate_cuda_tensors(self.tma_slots, b=b, x=x, cu=cu, seed=seed, c=c, dpre=dpre, terminal=terminal)
        h, seqs = self.heads, buf["main_rows"].numel() - 1
        validate_tensor("cu_seqlens", cu, (seqs + 1,), ("int32",), align=4, compact=True)
        t = x.shape[0]
        if paired and (t >= 2**31 - TRAIN_B_T or requires_int64_abi(b, x, dt, a, bias, c, dpre, cu, seed, terminal)):
            raise ValueError("the Mamba2 piece table and its operands must fit in int32")
        validate_tensor("B", b, (t, None, N), IO_DTYPES, tma=True)
        io = (dtype_name(b.dtype),)
        validate_tensor("x", x, (t, h, P), io, tma=True)
        validate_tensor("C", c, b.shape, io, tma=True)
        if paired:
            validate_tensor("dpre", dpre, x.shape, io, tma=True)
        validate_head_groups(h, b.shape[1])
        validate_mamba2_steps(x, dt, a, bias, dt_limit)
        for name, state in (("seed", seed), ("terminal", terminal)):
            if state is not None:
                validate_tensor(name, state, (seqs, h, P, N), ("float32",), tma=True)
        table = (
            cu, buf["cu_pieces"], buf["main_rows"], buf["summary_rows"], buf["main_count"],
            buf["summary_count"], buf["work_items"], buf["work_items_summary"],
            buf["scheduler_all"],
        )  # fmt: skip
        args = (self.span_budget, b, x, dt, a, bias, table, buf["scheduler_summary"], self.tma_slots)
        config = IO_DTYPE_NAMES[x.dtype], bias is not None, dt_softplus, dt_limit, seed is not None
        with compile_target_scope(detect_compile_target(x.device.index)):
            if self.mode == "prefix":
                compile_mamba2_prefix_entries.by_args(*config, self.num_sm)(*args, seed, buf["state_x"], self.units)
            else:
                compile_mamba2_chain.by_args(
                    *config, paired, self.chain_rows, self.num_sm, terminal is not None
                )(
                    *args, buf["state_h"], buf["state_m"], buf["state_x"], seed,
                    c if paired else None, dpre, buf.get("state_g"), buf.get("state_dx_end"),
                    terminal, self.units,
                )  # fmt: skip

    @classmethod
    def prefill(
        cls,
        c: torch.Tensor,
        b: torch.Tensor,
        x: torch.Tensor,
        steps: torch.Tensor,
        a: torch.Tensor,
        cu: torch.Tensor,
        *,
        table: PieceTable,
        prefixes: bool,
        initial_state: torch.Tensor | None,
        output_final_state: bool,
        skip: torch.Tensor | None,
        out_gate: torch.Tensor | None,
        pre_gate_out: torch.Tensor | None = None,
        dt_bias: torch.Tensor | None = None,
        dt_softplus: bool = False,
        dt_limit: tuple[float, float] = NO_DT_LIMIT,
        dt_eff_out: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None] | None:
        """Run the piece prefill, or return None before allocating if it needs the uncut wide ABI.

        Only the last piece has a nonnegative FINAL_DST, the original sequence index. Even an
        empty sequence gets a main item and copies its seed there; final needs no initialization.
        """
        if x.numel() >= 2**31 or requires_int64_abi(
            c, b, x, steps, a, dt_bias, cu, initial_state, skip, out_gate, pre_gate_out, dt_eff_out
        ):
            return None
        if pre_gate_out is not None:
            validate_pre_gate_out(
                pre_gate_out, out_gate, x, c, b, steps, a, cu, initial_state, skip,
                dt_bias,
            )  # fmt: skip
        if dt_eff_out is not None:
            validate_dt_eff_out(
                dt_eff_out, steps, c, b, x, a, dt_bias, cu, initial_state, skip, out_gate,
                pre_gate_out,
            )  # fmt: skip
        chain = cls.allocate(cu, x.shape[1], table, mode="prefix" if prefixes else "affine")
        chain._prepare(
            c,
            b,
            x,
            steps,
            a,
            dt_bias,
            cu,
            normalize_dense_state(initial_state),
            dt_softplus,
            dt_limit,
        )
        y = torch.empty_like(x, memory_format=torch.contiguous_format)
        final = steps.new_empty(cu.numel() - 1, chain.heads, P, N) if output_final_state else None
        op = Mamba2Prefill.get_or_build(
            IO_DTYPE_NAMES[x.dtype], "fp32", N, P, 1, True, output_final_state, False,
            has_skip=skip is not None, has_out_gate=out_gate is not None,
            save_pre_gate=pre_gate_out is not None, raw_dt=True, has_dt_bias=dt_bias is not None,
            dt_softplus=dt_softplus, dt_limit=dt_limit, save_dt=dt_eff_out is not None,
            implicit_first_state=initial_state is None,
        )  # fmt: skip
        buf = chain.buffers
        # OptLevel(2) improves the BF16 direct-prefix scan at 8K and 32K on GB200, but
        # slows FP16 at 32K. Neither the optimization level nor the ABI depends on T.
        opt_level = 2 if prefixes and x.dtype == torch.bfloat16 else None
        # Descriptor workspace for 2 x 128 per head also fits the prefill's 4 x 64.
        compile_mamba2_prefill(op, opt_level=opt_level)(
            c, b, x, steps, a, y, buf["state_x"], final, buf["work_items"], buf["main_count"],
            buf["scheduler_prefill"], chain.tma_slots, skip, out_gate, pre_gate_out, dt_bias,
            dt_eff_out, chain.units,
        )  # fmt: skip
        return y, final

    def prepare_backward(
        self,
        b: torch.Tensor,
        x: torch.Tensor,
        c: torch.Tensor,
        dpre: torch.Tensor,
        dt: torch.Tensor,
        a: torch.Tensor,
        dt_bias: torch.Tensor | None,
        cu_seqlens: torch.Tensor,
        *,
        initial_state: torch.Tensor | None = None,
        final_cotangent: torch.Tensor | None = None,
        dt_softplus: bool = False,
        dt_limit: tuple[float, float] = NO_DT_LIMIT,
    ) -> None:
        """Seed both ends of each piece, sharing its FP32 transition sum across directions."""
        if self.mode != "paired":
            raise ValueError("preparing backward requires paired forward and reverse summaries")
        self._prepare(
            c, b, x, dt, a, dt_bias, cu_seqlens, initial_state, dt_softplus, dt_limit,
            dpre=dpre, terminal=final_cotangent,
        )  # fmt: skip
