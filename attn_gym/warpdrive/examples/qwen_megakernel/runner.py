"""One Qwen3-0.6B decode step: a persistent launch per layer, then one for the LM head.

The host packs the weights and deals each launch's instruction table to resident CTAs.
Programmatic dependent launches let the next layer start streaming weights as CTAs
finish the previous layer. Its compute warps wait for activations in tagged scratch;
every launch advances its own epoch word so the same buffers can be reused next step.
"""

import torch

from attn_gym.warpdrive.examples.qwen_megakernel.core import (
    BLOCK,
    HEAD_DIM,
    SMEM_BYTES,
    QwenDecodeMegakernel,
    compile_megakernel,
)
from attn_gym.warpdrive.examples.qwen_megakernel.ref import QwenWeights, rope_cos_sin
from attn_gym.warpdrive.examples.qwen_megakernel.schedule import build_tables


class QwenMegakernel:
    """Own the packed weights and reusable state for one sequence. Run steps in stream order."""

    def __init__(self, weights: QwenWeights, max_len: int):
        if max_len <= 0 or max_len % BLOCK:
            raise ValueError(f"max_len must be a positive multiple of {BLOCK}, got {max_len}")
        device = weights.embed.device
        smem_bytes = min(torch.cuda.get_device_properties(device).shared_memory_per_block_optin, SMEM_BYTES)
        self.op = op = QwenDecodeMegakernel.get_or_build(model=weights.config, smem_bytes=smem_bytes)
        self.workspace, self.max_ctas = op.work.launch_args(device)
        self.tables = [table.to(device) for table in build_tables(op, self.max_ctas)]
        self.weights = weights
        self.wqkv = torch.cat((weights.q_proj, weights.k_proj, weights.v_proj), dim=1).view(-1, op.hidden)
        self.wo = weights.o_proj.view(-1, op.q_heads * HEAD_DIM)
        # Each 32-row tile holds 16 interleaved (gate, up) pairs.
        self.wgu = torch.stack((weights.gate, weights.up), dim=-2).view(-1, op.hidden)
        self.wd = weights.down.view(-1, op.inter)
        self.cache_shape = (op.layers, op.kv_heads, max_len, HEAD_DIM)
        positions = torch.arange(max_len, device=device, dtype=torch.float32)
        self.rope = torch.stack(rope_cos_sin(weights.config, positions), dim=1).bfloat16()
        self.scratch = torch.zeros(op.scratch_layout.size, device=device, dtype=torch.int64)
        self.logits = torch.empty(op.vocab, device=device, dtype=torch.float32)
        self.state = torch.zeros(op.state_words, device=device, dtype=torch.int32)
        self.step_info = torch.zeros(2, device=device, dtype=torch.int32)  # [token, position]

    def launch(self, k_cache: torch.Tensor, v_cache: torch.Tensor) -> torch.Tensor:
        """Run the step already in ``step_info`` and return a view of the runner's logits.

        The device reads both values: the caller supplies ``0 <= token < vocab`` and ``0 < pos < max_len``.
        Cache rows before the position are the prefix; only the row at that position changes.
        """
        for cache in (k_cache, v_cache):
            if cache.shape != self.cache_shape or cache.dtype != torch.bfloat16 or not cache.is_contiguous():
                raise ValueError(f"caches must be contiguous bf16 {self.cache_shape}, got {cache.shape}")
            if cache.device != self.logits.device or cache.data_ptr() % 16:
                raise ValueError("caches must be 16-byte aligned on the kernel's device (TMA)")
        k_rows = k_cache.view(-1, HEAD_DIM)
        v_rows = v_cache.view(-1, HEAD_DIM)
        w = self.weights
        fn = compile_megakernel(self.op)
        for launch, table in enumerate(self.tables):
            fn(
                self.wqkv,
                self.wo,
                self.wgu,
                self.wd,
                w.embed,
                k_rows,
                v_rows,
                self.scratch,
                self.logits,
                self.state,
                self.step_info,
                w.input_ln,
                w.post_ln,
                w.q_norm,
                w.k_norm,
                w.final_norm,
                self.rope,
                table,
                self.workspace,
                self.max_ctas,
                launch,
            )
        return self.logits

    def decode(self, token: torch.Tensor, pos: int, k_cache: torch.Tensor, v_cache: torch.Tensor) -> torch.Tensor:
        """Decode a scalar token ID in ``[0, vocab)`` at ``pos``; return independent fp32 ``(vocab,)`` logits."""
        if not 0 < pos < self.cache_shape[2]:
            raise ValueError(f"need 0 < pos < {self.cache_shape[2]}, got {pos}")
        self.step_info[0].copy_(token.reshape(()), non_blocking=True)
        self.step_info[1].fill_(pos)
        return self.launch(k_cache, v_cache).clone()
