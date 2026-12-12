# Copyright (c) 2025-2026 Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Low-precision (MXFP8) KV cache with contiguous/paged storage, rotations, and zero-leak V layouts."""

from __future__ import annotations

import math

import torch
from torch import Tensor

from attn_gym.lowp.impl.reference import (
    ref_dequantize_mxfp8,
    ref_hadamard_transform,
    ref_quantize_mxfp8,
)
from attn_gym.lowp.types import (
    SF_VEC_SIZE,
    KVVLayout,
    MXFP8Tensor,
    RotationSpec,
    ScaleRule,
)


class LowPrecisionKVCache:
    """MXFP8 KV cache supporting contiguous and paged storage, optional RHT rotation, and 3 V layouts.

    Keys are always quantized post-RoPE along ``head_dim`` in 32-element MXFP8 blocks (E4M3FN +
    UE8M0). Values support three layouts:

    - ``"per_token"`` (default): 1 UE8M0 scale per ``(token, kv_head)``. Zero causal leakage,
      O(1) single-token append, folds directly into softmax weights in SwapAB decode, and pairs
      cleanly with head-dim RHT rotation to flatten channel outliers (129 B/tok/head at D=128).
    - ``"head_dim"``: 32-channel MXFP8 blocks per token. Zero causal leakage, O(1) append,
      highest per-token fidelity (132 B/tok/head at D=128).
    - ``"key_block"``: 32-key MXFP8 blocks for committed full blocks plus an exact BF16 tail
      buffer for the ``< 32`` uncommitted trailing tokens (zero causal leakage during append,
      native MXFP8 PV compatible for committed blocks; note that truncating ``seqused_k``
      mid-block inside an already-committed 32-token block shares that block's scale — use
      ``"per_token"`` or ``"head_dim"`` for strict arbitrary-prefix truncation).
    """

    def __init__(
        self,
        *,
        batch_size: int,
        max_seqlen: int,
        num_kv_heads: int,
        head_dim: int,
        device: torch.device | str,
        v_layout: KVVLayout = "per_token",
        rotation: RotationSpec | None = None,
        scale_rule: ScaleRule = "ceil",
        page_size: int | None = None,
        num_pages: int | None = None,
    ) -> None:
        if head_dim % SF_VEC_SIZE != 0:
            raise ValueError(f"head_dim must be a multiple of {SF_VEC_SIZE}, got {head_dim}")
        if v_layout not in ("per_token", "head_dim", "key_block"):
            raise ValueError(f"unsupported v_layout: {v_layout!r}")
        if page_size is not None and v_layout == "key_block":
            raise ValueError(
                "paged LowPrecisionKVCache supports v_layout='per_token' or 'head_dim'"
            )
        self.batch_size = batch_size
        self.max_seqlen = max_seqlen
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.device = torch.empty(0, device=device).device
        self.v_layout: KVVLayout = v_layout
        self.rotation = rotation if rotation is not None else RotationSpec()
        self.scale_rule: ScaleRule = scale_rule
        self.page_size = page_size
        self.is_paged = page_size is not None
        self.seqlens = torch.zeros((batch_size,), dtype=torch.int32, device=self.device)

        ng = head_dim // SF_VEC_SIZE
        if self.is_paged:
            assert page_size is not None
            max_pages_per_seq = math.ceil(max_seqlen / page_size)
            min_pages = batch_size * max_pages_per_seq
            total_pages = min_pages if num_pages is None else num_pages
            if total_pages < min_pages:
                raise ValueError(
                    f"num_pages ({total_pages}) must be >= batch_size * ceil(max_seqlen/page_size) "
                    f"({min_pages}) for the default identity block_table"
                )
            self.num_pages = total_pages
            self.block_table: Tensor | None = torch.arange(
                min_pages, dtype=torch.int32, device=self.device
            ).reshape(batch_size, max_pages_per_seq)
            base = (total_pages, page_size, num_kv_heads)
        else:
            self.num_pages = 0
            self.block_table = None
            base = (batch_size, max_seqlen, num_kv_heads)

        # Zero-init E4M3 payloads (0x00 = +0.0) and neutral-init UE8M0 scales (0x7F = 1.0)
        # so unwritten slots in ragged TMA/MMA tiles never contain E4M3 NaN (0x7F/0xFF).
        self.k_data = torch.zeros((*base, head_dim), dtype=torch.uint8, device=self.device).view(
            torch.float8_e4m3fn
        )
        self.k_scale = torch.full((*base, ng), 0x7F, dtype=torch.uint8, device=self.device).view(
            torch.float8_e8m0fnu
        )
        self.v_data = torch.zeros((*base, head_dim), dtype=torch.uint8, device=self.device).view(
            torch.float8_e4m3fn
        )

        if v_layout == "per_token":
            self.v_scale = torch.full(base, 0x7F, dtype=torch.uint8, device=self.device).view(
                torch.float8_e8m0fnu
            )
            self.v_tail: Tensor | None = None
        elif v_layout == "head_dim":
            self.v_scale = torch.full(
                (*base, ng), 0x7F, dtype=torch.uint8, device=self.device
            ).view(torch.float8_e8m0fnu)
            self.v_tail = None
        else:
            # key_block: committed 32-key blocks + exact BF16 tail buffer for trailing < 32 keys.
            num_blocks = math.ceil(max_seqlen / SF_VEC_SIZE)
            self.v_scale = torch.full(
                (batch_size, num_blocks, num_kv_heads, head_dim),
                0x7F,
                dtype=torch.uint8,
                device=self.device,
            ).view(torch.float8_e8m0fnu)
            self.v_tail = torch.zeros(
                (batch_size, SF_VEC_SIZE, num_kv_heads, head_dim),
                dtype=torch.bfloat16,
                device=self.device,
            )
        self._v_committed: list[int] = [0] * batch_size

    def memory_bytes(self) -> int:
        """Total bytes allocated by the quantized cache tensors (payloads + scales + tail)."""
        total = (
            self.k_data.numel() * self.k_data.element_size()
            + self.k_scale.numel() * self.k_scale.element_size()
            + self.v_data.numel() * self.v_data.element_size()
            + self.v_scale.numel() * self.v_scale.element_size()
        )
        if self.v_tail is not None:
            total += self.v_tail.numel() * self.v_tail.element_size()
        return total

    def reset(self) -> None:
        """Reset sequence lengths to zero without reallocating storage."""
        self.seqlens.zero_()
        if self.v_tail is not None:
            self.v_tail.zero_()
        self._v_committed = [0] * self.batch_size

    def update(
        self,
        k_new: Tensor,
        v_new: Tensor,
        *,
        cache_seqlens: Tensor | None = None,
        advance_seqlens: bool = True,
    ) -> Tensor:
        """Quantize (with optional rotation) and append ``k_new, v_new`` ``(B, S_new, H_kv, D)``.

        For ``per_token`` and ``head_dim`` layouts on CUDA with power-of-two ``head_dim``
        (32, 64, 128, 256, 512, ...), this runs as a single capture-safe fused Triton kernel
        with zero host synchronization. Non-power-of-two multiples of 32 (e.g. 96) use the
        exact PyTorch fallback. Returns the updated ``seqlens`` tensor.
        """
        if k_new.ndim != 4 or v_new.ndim != 4 or k_new.shape != v_new.shape:
            raise ValueError(
                f"k_new and v_new must match 4-D (B, S, H_kv, D), got {tuple(k_new.shape)} and {tuple(v_new.shape)}"
            )
        b, s_new, h_kv, d = k_new.shape
        if b != self.batch_size or h_kv != self.num_kv_heads or d != self.head_dim:
            raise ValueError(
                f"expected (B={self.batch_size}, *, H_kv={self.num_kv_heads}, D={self.head_dim}), "
                f"got {tuple(k_new.shape)}"
            )
        if k_new.device != self.device or v_new.device != self.device:
            raise ValueError(
                f"k_new ({k_new.device}) and v_new ({v_new.device}) must be on cache device {self.device}"
            )
        if s_new > self.max_seqlen:
            raise ValueError(
                f"update length s_new={s_new} exceeds cache max_seqlen={self.max_seqlen}"
            )
        start_seqlens = self.seqlens if cache_seqlens is None else cache_seqlens
        if start_seqlens.dtype != torch.int32 or start_seqlens.shape != (b,):
            raise ValueError(
                f"cache_seqlens must be int32 ({b},), got {start_seqlens.dtype} {tuple(start_seqlens.shape)}"
            )
        if start_seqlens.device != self.device:
            raise ValueError(
                f"cache_seqlens device ({start_seqlens.device}) must match cache device {self.device}"
            )

        if self.v_layout in ("per_token", "head_dim") and k_new.is_cuda and (d & (d - 1)) == 0:
            from attn_gym.lowp.impl.triton_quant import triton_kv_cache_update_mxfp8

            triton_kv_cache_update_mxfp8(
                k_new,
                v_new,
                self.k_data,
                self.k_scale,
                self.v_data,
                self.v_scale,
                start_seqlens,
                v_per_token=(self.v_layout == "per_token"),
                block_table=self.block_table,
                max_seqlen=self.max_seqlen,
                rotation=self.rotation,
                scale_rule=self.scale_rule,
            )
        else:
            # Reference / CPU or key_block (with BF16 tail flush) path.
            k_rot_spec = (
                RotationSpec(
                    "qk", self.rotation.kind, self.rotation.block_size, self.rotation.seed
                )
                if self.rotation.rotates_qk
                else None
            )
            v_rot_spec = (
                RotationSpec("v", self.rotation.kind, self.rotation.block_size, self.rotation.seed)
                if self.rotation.rotates_v
                else None
            )
            k_mx = ref_quantize_mxfp8(
                k_new, axis=-1, layout="raw", scale_rule=self.scale_rule, rotation=k_rot_spec
            )
            starts = start_seqlens.tolist()
            if self.v_layout in ("per_token", "head_dim"):
                v_scale_layout = "per_token" if self.v_layout == "per_token" else "raw"
                v_mx = ref_quantize_mxfp8(
                    v_new,
                    axis=-1,
                    layout=v_scale_layout,
                    scale_rule=self.scale_rule,
                    rotation=v_rot_spec,
                )
                for s0 in starts:
                    if s0 < 0 or s0 + s_new > self.max_seqlen:
                        raise ValueError(
                            f"KV cache append [{s0}, {s0 + s_new}) exceeds capacity max_seqlen={self.max_seqlen}"
                        )
                for bi, s0 in enumerate(starts):
                    if self.is_paged:
                        assert self.page_size is not None and self.block_table is not None
                        num_phys_pages = self.k_data.shape[0]
                        max_tbl_pages = self.block_table.shape[1]
                        for t in range(s_new):
                            pos = s0 + t
                            pg_idx = pos // self.page_size
                            if pg_idx >= max_tbl_pages:
                                continue
                            pg = int(self.block_table[bi, pg_idx].item())
                            if pg < 0 or pg >= num_phys_pages:
                                continue
                            slot = pos % self.page_size
                            self.k_data[pg, slot] = k_mx.data[bi, t]
                            self.k_scale[pg, slot] = k_mx.scale[bi, t]
                            self.v_data[pg, slot] = v_mx.data[bi, t]
                            self.v_scale[pg, slot] = v_mx.scale[bi, t]
                    else:
                        self.k_data[bi, s0 : s0 + s_new] = k_mx.data[bi]
                        self.k_scale[bi, s0 : s0 + s_new] = k_mx.scale[bi]
                        self.v_data[bi, s0 : s0 + s_new] = v_mx.data[bi]
                        self.v_scale[bi, s0 : s0 + s_new] = v_mx.scale[bi]
            else:
                # key_block: append rotated V into BF16 tail; flush every full 32-key block.
                assert self.v_tail is not None
                if not advance_seqlens:
                    raise ValueError(
                        "key_block v_layout requires advance_seqlens=True (staging without "
                        "advancing seqlens would mutate or commit the active BF16 tail)"
                    )
                cur_lens = self.seqlens.tolist()
                for bi, s0 in enumerate(starts):
                    if s0 < 0 or s0 + s_new > self.max_seqlen:
                        raise ValueError(
                            f"KV cache append [{s0}, {s0 + s_new}) exceeds capacity max_seqlen={self.max_seqlen}"
                        )
                    cur_committed = self._v_committed[bi]
                    if s0 < cur_committed:
                        raise ValueError(
                            f"key_block append start {s0} rewinds past committed block boundary {cur_committed}"
                        )
                    if s0 > cur_lens[bi]:
                        raise ValueError(
                            f"key_block append start {s0} leaves a gap past active length {cur_lens[bi]}"
                        )
                v_work = (
                    ref_hadamard_transform(
                        v_new,
                        block_size=self.rotation.resolve_block_size(d),
                        kind=self.rotation.kind,
                        seed=self.rotation.seed,
                    ).to(torch.bfloat16)
                    if self.rotation.rotates_v
                    else v_new.to(torch.bfloat16)
                )
                for bi, s0 in enumerate(starts):
                    self.k_data[bi, s0 : s0 + s_new] = k_mx.data[bi]
                    self.k_scale[bi, s0 : s0 + s_new] = k_mx.scale[bi]
                    tail_len = s0 % SF_VEC_SIZE
                    committed = s0 - tail_len
                    stream = torch.cat([self.v_tail[bi, :tail_len], v_work[bi]], dim=0)
                    total_avail = stream.shape[0]
                    full_blocks = total_avail // SF_VEC_SIZE
                    if full_blocks > 0:
                        to_commit = stream[: full_blocks * SF_VEC_SIZE].unsqueeze(0)
                        v_blk = ref_quantize_mxfp8(
                            to_commit, axis=1, layout="raw", scale_rule=self.scale_rule
                        )
                        c_end = committed + full_blocks * SF_VEC_SIZE
                        b_start = committed // SF_VEC_SIZE
                        self.v_data[bi, committed:c_end] = v_blk.data[0]
                        self.v_scale[bi, b_start : b_start + full_blocks] = v_blk.scale[0]
                        self._v_committed[bi] = max(self._v_committed[bi], c_end)
                    rem = total_avail - full_blocks * SF_VEC_SIZE
                    if rem > 0:
                        self.v_tail[bi, :rem] = stream[full_blocks * SF_VEC_SIZE :]

        if advance_seqlens:
            if cache_seqlens is None:
                self.seqlens.add_(s_new).clamp_(0, self.max_seqlen)
            else:
                self.seqlens.copy_((start_seqlens + s_new).clamp(0, self.max_seqlen))
        return self.seqlens

    def dequantize(
        self,
        *,
        dtype: torch.dtype = torch.float32,
        unrotate: bool = False,
        seqlens: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Dequantize the active prefix ``[0, max(seqlens))`` into dense ``(B, Sk, H_kv, D)``."""
        eff_seqlens = self.seqlens if seqlens is None else seqlens.clamp(0, self.max_seqlen)
        max_len = int(eff_seqlens.max().item()) if self.batch_size > 0 else 0
        if max_len == 0:
            empty = torch.empty(
                (self.batch_size, 0, self.num_kv_heads, self.head_dim),
                dtype=dtype,
                device=self.device,
            )
            return empty, empty.clone()

        if self.is_paged:
            assert self.page_size is not None and self.block_table is not None
            num_phys_pages = self.k_data.shape[0]
            max_tbl_pages = self.block_table.shape[1]
            k_out = torch.zeros(
                (self.batch_size, max_len, self.num_kv_heads, self.head_dim),
                dtype=torch.float64,
                device=self.device,
            )
            v_out = torch.zeros_like(k_out)
            for bi in range(self.batch_size):
                slen = int(eff_seqlens[bi].item())
                if slen == 0:
                    continue
                pos = torch.arange(slen, device=self.device)
                pg_idx = (pos // self.page_size).long()
                in_tbl = pg_idx < max_tbl_pages
                safe_pg_idx = torch.where(in_tbl, pg_idx, torch.zeros_like(pg_idx))
                pages = self.block_table[bi, safe_pg_idx].long()
                valid_pg = in_tbl & (pages >= 0) & (pages < num_phys_pages)
                safe_pages = torch.where(valid_pg, pages, torch.zeros_like(pages))
                slots = (pos % self.page_size).long()
                kd = self.k_data[safe_pages, slots].unsqueeze(0)
                ks = self.k_scale[safe_pages, slots].unsqueeze(0)
                vd = self.v_data[safe_pages, slots].unsqueeze(0)
                vs = self.v_scale[safe_pages, slots].unsqueeze(0)
                k_mx = MXFP8Tensor(kd, ks, axis=3, layout="raw", scale_rule=self.scale_rule)
                v_mx = MXFP8Tensor(
                    vd,
                    vs,
                    axis=3,
                    layout="per_token" if self.v_layout == "per_token" else "raw",
                    scale_rule=self.scale_rule,
                )
                k_deq_bi = ref_dequantize_mxfp8(k_mx, dtype=torch.float64, unrotate=False)[0]
                v_deq_bi = ref_dequantize_mxfp8(v_mx, dtype=torch.float64, unrotate=False)[0]
                k_out[bi, :slen] = torch.where(valid_pg[:, None, None], k_deq_bi, 0.0)
                v_out[bi, :slen] = torch.where(valid_pg[:, None, None], v_deq_bi, 0.0)
        else:
            k_mx = MXFP8Tensor(
                self.k_data[:, :max_len],
                self.k_scale[:, :max_len],
                axis=3,
                layout="raw",
                scale_rule=self.scale_rule,
            )
            k_out = ref_dequantize_mxfp8(k_mx, dtype=torch.float64, unrotate=False)
            if self.v_layout in ("per_token", "head_dim"):
                v_mx = MXFP8Tensor(
                    self.v_data[:, :max_len],
                    self.v_scale[:, :max_len],
                    axis=3,
                    layout="per_token" if self.v_layout == "per_token" else "raw",
                    scale_rule=self.scale_rule,
                )
                v_out = ref_dequantize_mxfp8(v_mx, dtype=torch.float64, unrotate=False)
            else:
                assert self.v_tail is not None
                v_out = torch.zeros_like(k_out)
                for bi in range(self.batch_size):
                    slen = int(eff_seqlens[bi].item())
                    stored_committed = self._v_committed[bi]
                    quant_end = min(slen, stored_committed)
                    if quant_end > 0:
                        nblk = (quant_end + SF_VEC_SIZE - 1) // SF_VEC_SIZE
                        v_mx = MXFP8Tensor(
                            self.v_data[bi : bi + 1, : nblk * SF_VEC_SIZE],
                            self.v_scale[bi : bi + 1, :nblk],
                            axis=1,
                            layout="raw",
                            scale_rule=self.scale_rule,
                        )
                        v_out[bi, :quant_end] = ref_dequantize_mxfp8(
                            v_mx, dtype=torch.float64, unrotate=False
                        )[0, :quant_end]
                    if slen > stored_committed:
                        tail_end = min(slen, stored_committed + SF_VEC_SIZE)
                        rem = tail_end - stored_committed
                        v_out[bi, stored_committed:tail_end] = self.v_tail[bi, :rem].to(
                            torch.float64
                        )

        if unrotate:
            if self.rotation.rotates_qk:
                blk = self.rotation.resolve_block_size(self.head_dim)
                k_out = ref_hadamard_transform(
                    k_out,
                    block_size=blk,
                    kind=self.rotation.kind,
                    seed=self.rotation.seed,
                    inverse=True,
                )
            if self.rotation.rotates_v:
                blk = self.rotation.resolve_block_size(self.head_dim)
                v_out = ref_hadamard_transform(
                    v_out,
                    block_size=blk,
                    kind=self.rotation.kind,
                    seed=self.rotation.seed,
                    inverse=True,
                )
        return k_out.to(dtype), v_out.to(dtype)

    def valid_key_mask(self, seqlens: Tensor | None = None) -> Tensor | None:
        """Return ``(B, max_len)`` bool mask excluding unmapped/invalid pages for paged caches."""
        if not self.is_paged:
            return None
        assert self.page_size is not None and self.block_table is not None
        eff_seqlens = self.seqlens if seqlens is None else seqlens.clamp(0, self.max_seqlen)
        max_len = int(eff_seqlens.max().item()) if self.batch_size > 0 else 0
        mask = torch.zeros((self.batch_size, max_len), dtype=torch.bool, device=self.device)
        if max_len == 0:
            return mask
        num_phys_pages = self.k_data.shape[0]
        max_tbl_pages = self.block_table.shape[1]
        for bi in range(self.batch_size):
            slen = int(eff_seqlens[bi].item())
            if slen == 0:
                continue
            pos = torch.arange(slen, device=self.device)
            pg_idx = (pos // self.page_size).long()
            in_tbl = pg_idx < max_tbl_pages
            safe_pg_idx = torch.where(in_tbl, pg_idx, torch.zeros_like(pg_idx))
            pages = self.block_table[bi, safe_pg_idx].long()
            mask[bi, :slen] = in_tbl & (pages >= 0) & (pages < num_phys_pages)
        return mask
