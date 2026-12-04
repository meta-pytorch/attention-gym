"""One-time operand checks for the SM100 Qwen4 batch-one decode stages.

The weight GEMVs use the shared column tile. The GDN recurrence, grouped index search and
256-dimensional attention have their own head layouts, not the shared dense KV stage's.
"""

import torch

from attn_gym.warpdrive.examples.megakernel.constants import TILE_K
from attn_gym.warpdrive.examples.qwen4_megakernel import ref


def check_config(c: ref.Qwen4Config) -> None:
    """Check the tile widths and the specialized head, routing and hash layouts."""
    for name in (
        "hidden_size",
        "hc_lowrank",
        "moe_intermediate_size",
        "shared_intermediate_size",
    ):
        width = getattr(c, name)
        if width <= 0 or width % TILE_K:
            raise ValueError(f"{name} must be a positive multiple of {TILE_K}, got {width}")
    if c.vocab_size <= 0:
        raise ValueError("vocab_size must be positive")
    if not c.layer_types or set(c.layer_types) - {ref.LINEAR, ref.INDEXED}:
        raise ValueError(f"unsupported layer_types {c.layer_types}")
    if c.ple_layers != tuple(sorted(set(c.ple_layers))) or any(
        not 0 <= i < c.num_layers for i in c.ple_layers
    ):
        raise ValueError(f"invalid ple_layers {c.ple_layers}")
    if (c.num_q_heads, c.num_kv_heads, c.head_dim, c.rotary_dim) != (16, 2, 256, 64):
        raise ValueError("indexed attention requires 16:2 Q:KV heads of dim 256 and rotary_dim 64")
    if (c.index_heads, c.index_head_dim, c.index_group) != (4, 128, 4):
        raise ValueError("indexer requires four 128-wide query heads and four-token groups")
    if c.attention_layers and (c.hidden_size, c.index_budget) != (2048, 2048):
        raise ValueError("indexed attention requires hidden size 2048 and a 512-group budget")
    if (c.linear_k_heads, c.linear_v_heads, c.linear_k_dim, c.linear_v_dim) != (16, 32, 128, 128):
        raise ValueError("GDN requires 16:32 K:V heads of dim 128")
    if c.linear_conv != 4 or c.output_gate != "sigmoid":
        raise ValueError("GDN requires a 4-tap convolution and sigmoid output gate")
    if not (
        1 <= c.experts_per_token <= min(c.num_experts, 32)
        and c.num_experts <= 256
        and c.norm_topk_prob
    ):
        raise ValueError("MoE requires renormalized top-k (k <= 32) over <= 256 experts")
    if 2 * c.num_experts * c.moe_intermediate_size * c.hidden_size >= 2**31:
        raise ValueError("per-layer expert weights must support int32 element offsets")
    if c.moe_intermediate_size != c.shared_intermediate_size:
        raise ValueError("routed and shared experts must have equal intermediate widths")
    if c.hc_count != 4:
        raise ValueError("hyper-connections require four streams")
    if c.ple_layers and (
        c.ple_conv,
        c.ngram_size,
        c.heads_per_ngram,
        c.ple_embed_dim,
        c.hidden_size,
    ) != (4, 3, 8, 2048, 2048):
        raise ValueError("PLE requires 16 heads of width 128, 2-/3-grams, and a 4-tap convolution")


def check_capacity(max_len: int, index_group: int) -> None:
    """Host check of a cache capacity, shared by the stages that size from it."""
    if type(max_len) is not int or not 0 < max_len <= 1_048_576 or max_len % index_group:
        raise ValueError(f"max_len must be in [1, 1048576] and a multiple of {index_group}")


def runs_on(device: torch.device) -> bool:
    """Whether the decode stages run on ``device``: they are validated on SM100 only."""
    return (
        device.type == "cuda"
        and torch.cuda.is_available()
        and torch.cuda.get_device_capability(device) == (10, 0)
    )


def check_device(device: torch.device) -> None:
    if not runs_on(device):
        raise ValueError(f"Qwen4 megakernel requires SM100, got {device}")


def check_geometry(weights: ref.Qwen4Weights, cache: ref.Qwen4Cache) -> None:
    """Check tensor metadata, including for a checkpoint represented by meta tensors.

    All operands must be contiguous and share a device. A meta tensor has no address; only
    its offset from an assumed aligned allocation can be checked. Hash metadata's contents
    (positive vocab sizes and offsets selecting ranges within the table) belong to the loader.
    No tensor values are read here.
    """
    c = weights.config
    check_config(c)
    device = weights.embed.device

    def tensor(
        name: str, t: torch.Tensor, shape: tuple[int, ...], dtype: torch.dtype = torch.bfloat16
    ) -> None:
        if t.shape != shape or t.dtype != dtype or t.device != device:
            raise ValueError(
                f"{name}: expected {shape} {dtype} on {device}, "
                f"got {tuple(t.shape)} {t.dtype} on {t.device}"
            )
        if not t.is_contiguous():
            raise ValueError(f"{name}: expected contiguous layout, got strides {t.stride()}")
        address = t.storage_offset() * t.element_size() if t.is_meta else t.data_ptr()
        if address % 16:
            raise ValueError(f"{name}: expected a 16-byte aligned operand")

    h, hc, rank = c.hidden_size, c.hc_size, c.hc_lowrank
    tensor("embed", weights.embed, (c.vocab_size, h))
    tensor("lm_head", weights.lm_head, (c.vocab_size, h))

    def hyper(name: str, w: ref.HyperConnection, *, inject: bool) -> None:
        tensor(name + ".norm", w.norm, (hc,))
        tensor(name + ".down", w.down, (rank, hc))
        tensor(name + ".up", w.up, (hc, rank))
        if inject != (w.inject is not None):
            raise ValueError(f"{name}: expected inject={inject}")
        if w.inject is not None:
            tensor(name + ".inject", w.inject, (c.hc_count, hc))

    hyper("final_mixer", weights.final_mixer, inject=False)
    if len(weights.layers) != c.num_layers:
        raise ValueError(f"expected {c.num_layers} layers, got {len(weights.layers)}")
    e, inter, shared = c.num_experts, c.moe_intermediate_size, c.shared_intermediate_size
    v_heads, vd, kd = c.linear_v_heads, c.linear_v_dim, c.linear_k_dim
    v_width, conv = v_heads * vd, c.linear_conv_dim
    q, kv, d, idx = c.num_q_heads, c.num_kv_heads, c.head_dim, c.index_head_dim
    for i, layer in enumerate(weights.layers):
        p = f"layers.{i}."
        hyper(p + "attn_hc", layer.attn_hc, inject=True)
        hyper(p + "mlp_hc", layer.mlp_hc, inject=True)
        w = layer.moe
        tensor(p + "moe.router", w.router, (e, h))
        tensor(p + "moe.gate_up", w.gate_up, (e, 2 * inter, h))
        tensor(p + "moe.down", w.down, (e, h, inter))
        tensor(p + "moe.shared_gate", w.shared_gate, (shared, h))
        tensor(p + "moe.shared_up", w.shared_up, (shared, h))
        tensor(p + "moe.shared_down", w.shared_down, (h, shared))
        tensor(p + "moe.shared_expert_gate", w.shared_expert_gate, (1, h))

        a = layer.mixer
        if c.layer_types[i] == ref.LINEAR:
            if not isinstance(a, ref.LinearAttention):
                raise ValueError(f"{p}mixer: expected linear attention")
            tensor(p + "qkv", a.qkv, (conv, h))
            tensor(p + "z", a.z, (v_width, h))
            tensor(p + "a", a.a, (v_heads, h))
            tensor(p + "b", a.b, (v_heads, h))
            tensor(p + "A_log", a.A_log, (v_heads,))
            tensor(p + "dt_bias", a.dt_bias, (v_heads,))
            tensor(p + "conv", a.conv, (conv, c.linear_conv))
            tensor(p + "norm", a.norm, (vd,))
            tensor(p + "out", a.out, (h, v_width))
        else:
            if not isinstance(a, ref.IndexedAttention):
                raise ValueError(f"{p}mixer: expected indexed attention")
            tensor(p + "q", a.q, (2 * q * d, h))
            tensor(p + "k", a.k, (kv * d, h))
            tensor(p + "v", a.v, (kv * d, h))
            tensor(p + "o", a.o, (h, q * d))
            tensor(p + "q_norm", a.q_norm, (d,))
            tensor(p + "k_norm", a.k_norm, (d,))
            tensor(p + "index_qk", a.index_qk, ((c.index_heads + 1) * idx, h))
            tensor(p + "index_q_norm", a.index_q_norm, (idx,))
            tensor(p + "index_k_norm", a.index_k_norm, (idx,))

        ple = layer.ple
        if (i in c.ple_layers) != (ple is not None):
            raise ValueError(f"{p}ple does not match ple_layers {c.ple_layers}")
        if ple is not None:
            heads = (c.ngram_size - 1) * c.heads_per_ngram
            width = c.ple_embed_dim
            if ple.table.ndim != 2 or ple.table.size(0) < heads:
                raise ValueError(f"{p}ple.table: expected at least one row per hash head")
            tensor(p + "ple.table", ple.table, (ple.table.size(0), width // heads))
            tensor(p + "ple.offsets", ple.offsets, (heads,), torch.long)
            tensor(p + "ple.vocab_sizes", ple.vocab_sizes, (heads,), torch.long)
            tensor(p + "ple.multipliers", ple.multipliers, (c.ngram_size,), torch.long)
            tensor(p + "ple.key", ple.key, (hc, width))
            tensor(p + "ple.value", ple.value, (h, width))
            tensor(p + "ple.norm_key", ple.norm_key, (hc,))
            tensor(p + "ple.norm_query", ple.norm_query, (hc,))
            tensor(p + "ple.norm_conv", ple.norm_conv, (hc,))
            tensor(p + "ple.conv", ple.conv, (hc, c.ple_conv))

    if cache.k.ndim != 4:
        raise ValueError("cache.k must have axes (layer, kv_head, position, head_dim)")
    length = cache.max_len
    check_capacity(length, c.index_group)
    lin, attn = len(c.linear_layers), len(c.attention_layers)
    tensor("cache.k", cache.k, (attn, kv, length, d))
    tensor("cache.v", cache.v, (attn, kv, length, d))
    tensor("cache.index_k", cache.index_k, (attn, length, idx))
    tensor("cache.index_groups", cache.index_groups, (attn, length // c.index_group, idx))
    tensor("cache.conv", cache.conv, (lin, ref.CONV_RING, conv))
    tensor("cache.state", cache.state, (lin, ref.STATE_RING, v_heads, kd, vd), torch.float32)
    tensor("cache.ple_conv", cache.ple_conv, (len(c.ple_layers), ref.CONV_RING, hc))
    tensor("cache.tokens", cache.tokens, (length,), torch.long)


def check_model(weights: ref.Qwen4Weights, cache: ref.Qwen4Cache) -> None:
    """Validate the runtime device and operands once, before allocating decode stages."""
    check_device(weights.embed.device)
    check_geometry(weights, cache)
