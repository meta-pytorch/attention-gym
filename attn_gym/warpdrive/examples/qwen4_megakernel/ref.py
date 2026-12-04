"""Qwen4-35B-A3B (``Qwen4MoeForConditionalGeneration``'s text decoder) oracle with HF's dtype
boundaries, for prefill and batch-one decode.

Torch only; no CuTeDSL. The model keeps ``hc_count`` = 4 residual streams (hyper-connections):
each layer's attention and MLP inputs are low-rank gated mixes of the streams, and their outputs
are injected back into every stream with per-stream weights. Layers alternate three Gated
DeltaNet linear-attention layers with one indexed-attention layer (full attention restricted to
the tokens a QSA indexer selects: the top ``index_budget / index_group`` mean-pooled key groups
plus the unfinished group). Every MLP is a 256-expert mixture with a gated shared expert. Layer
1 first adds a per-layer embedding (PLE) of hashed 2- and 3-grams of the input tokens.

Caches (``Qwen4Cache``) are indexed by absolute position: keys and values of each indexed layer,
the indexer's raw keys and pooled groups, the input tokens (for the n-gram hashes), and rings of
convolution inputs (``CONV_RING`` positions) and fp32 recurrent states (``STATE_RING``
positions). Rewinding to an earlier length L needs no cache surgery while the rings still hold
what positions before L left: the convolution inputs of positions L - 9 .. L - 1 and the state
after position L - 1. The chat's decode over-run past a stop token (at most 8 positions) stays
within that.

Parity: with the same weights, ``forward_tokens`` at host positions follows HF's torch paths
(eager attention, ``experts_implementation="eager"``, the torch GDN and convolution functions
rather than FLA's and causal-conv1d's kernels, which HF dispatches to when installed), op for op,
bit for bit on the tiny test model and on short real prompts (prefill and decode): chunked gated
delta rule for prompts, the recurrent one for one-token steps, HF's convolution call shapes and
HF's candidate counts for the indexer's top-k. At a device position it reads whole caches behind
masks instead (static shapes, CUDA-graph capturable), which changes the summation order of the
attention and indexer GEMMs, and always uses the recurrent rule.
"""

import functools
import itertools
import json
import math
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.nn.functional as F

CONV_RING = 32  # convolution inputs kept per layer, by position
STATE_RING = 16  # recurrent states kept per linear-attention layer, by position
LINEAR, INDEXED = "linear_attention", "indexed_attention"


@dataclass(frozen=True)
class Qwen4Config:
    """A Qwen4 text shape; the defaults are Qwen4-35B-A3B's."""

    hidden_size: int = 2048
    layer_types: tuple[str, ...] = (LINEAR, LINEAR, LINEAR, INDEXED) * 10
    vocab_size: int = 248320
    rms_eps: float = 1e-6
    eos_token_id: int = 248044
    hc_count: int = 4
    hc_lowrank: int = 256
    num_q_heads: int = 16
    num_kv_heads: int = 2
    head_dim: int = 256
    rotary_dim: int = 64
    rope_theta: float = 1e7
    index_heads: int = 4
    index_head_dim: int = 128
    index_budget: int = 2048
    index_group: int = 4
    linear_k_heads: int = 16
    linear_v_heads: int = 32
    linear_k_dim: int = 128
    linear_v_dim: int = 128
    linear_conv: int = 4
    output_gate: str = "sigmoid"  # the GDN norm's gate activation
    num_experts: int = 256
    experts_per_token: int = 8
    moe_intermediate_size: int = 512
    shared_intermediate_size: int = 512
    norm_topk_prob: bool = True
    ple_layers: tuple[int, ...] = (1,)  # 0-indexed
    ple_embed_dim: int = 2048
    ple_conv: int = 4
    ngram_size: int = 3
    heads_per_ngram: int = 8

    @property
    def num_layers(self) -> int:
        return len(self.layer_types)

    @property
    def attention_layers(self) -> tuple[int, ...]:
        return tuple(i for i, kind in enumerate(self.layer_types) if kind == INDEXED)

    @property
    def linear_layers(self) -> tuple[int, ...]:
        return tuple(i for i, kind in enumerate(self.layer_types) if kind == LINEAR)

    @property
    def hc_size(self) -> int:
        return self.hc_count * self.hidden_size

    @property
    def linear_conv_dim(self) -> int:
        return (
            2 * self.linear_k_heads * self.linear_k_dim + self.linear_v_heads * self.linear_v_dim
        )

    @property
    def ple_state(self) -> int:
        """Positions of history the PLE convolution reads (its dilation is the n-gram size)."""
        return (self.ple_conv - 1) * self.ngram_size

    def slot(self, layer: int) -> int:
        """The layer's index among the layers of its kind (its cache slot)."""
        kind = self.layer_types[layer]
        return sum(other == kind for other in self.layer_types[:layer])

    @classmethod
    def from_hf(cls, config: dict) -> "Qwen4Config":
        """The shape of an HF ``config.json``: the top-level ``qwen4_moe`` one (its
        ``text_config``) or a text config."""
        text = config.get("text_config", config)
        if text.get("hidden_act", "silu") != "silu":
            raise ValueError(f"unsupported hidden_act {text['hidden_act']!r}")
        rope = text.get("rope_parameters") or {}
        partial = rope.get("partial_rotary_factor", text.get("partial_rotary_factor", 1.0))
        eos = text["eos_token_id"]
        layer_types = tuple(INDEXED if t == "full_attention" else t for t in text["layer_types"])
        if set(layer_types) - {LINEAR, INDEXED}:
            raise ValueError(f"unsupported layer types {sorted(set(layer_types))}")
        if text.get("indexer_kv_heads", 1) != 1:
            raise ValueError("Qwen4's QSA indexer has one key head")
        if text.get("attention_bias"):
            raise ValueError("attention biases are not implemented")
        if rope.get("rope_type", "default") != "default":
            raise ValueError(f"unsupported RoPE type {rope['rope_type']!r}")
        if (text.get("output_gate_type") or "silu") not in ("sigmoid", "silu"):
            raise ValueError(f"unsupported GDN gate {text['output_gate_type']!r}")
        return cls(
            hidden_size=text["hidden_size"],
            layer_types=layer_types,
            vocab_size=text["vocab_size"],
            rms_eps=text["rms_norm_eps"],
            eos_token_id=eos[0] if isinstance(eos, list) else eos,
            hc_count=text["hc_count"],
            hc_lowrank=text["hc_lowrank"],
            num_q_heads=text["num_attention_heads"],
            num_kv_heads=text["num_key_value_heads"],
            head_dim=text["head_dim"],
            rotary_dim=int(text["head_dim"] * partial),
            rope_theta=rope.get("rope_theta", text.get("rope_theta", 1e7)),
            index_heads=text["indexer_n_heads"],
            index_head_dim=text["indexer_head_dim"],
            index_budget=text["indexer_budget"],
            index_group=text["indexer_compress_ratio"],
            linear_k_heads=text["linear_num_key_heads"],
            linear_v_heads=text["linear_num_value_heads"],
            linear_k_dim=text["linear_key_head_dim"],
            linear_v_dim=text["linear_value_head_dim"],
            linear_conv=text["linear_conv_kernel_dim"],
            output_gate=text.get("output_gate_type") or "silu",
            num_experts=text["num_experts"],
            experts_per_token=text["num_experts_per_tok"],
            moe_intermediate_size=text["moe_intermediate_size"],
            shared_intermediate_size=text["shared_expert_intermediate_size"],
            norm_topk_prob=text.get("norm_topk_prob", True),
            ple_layers=tuple(sorted({i - 1 for i in text.get("ple_layer_ids") or ()})),
            ple_embed_dim=text.get("ple_embed_dim") or text["hidden_size"],
            ple_conv=text.get("ple_conv_kernel_size", 4),
            ngram_size=text.get("ngram_size", 3),
            heads_per_ngram=text.get("heads_per_ngram", 8),
        )


# Weights ------------------------------------------------------------------------------------


@dataclass(frozen=True)
class HyperConnection:
    """A ``GatedResidual``: grouped RMS norm of the streams, a low-rank sigmoid gate per stream
    element, and (``inject``; None in the final mixer) the output's weight per stream."""

    norm: torch.Tensor  # (hc_size,)
    down: torch.Tensor  # (hc_lowrank, hc_size)
    up: torch.Tensor  # (hc_size, hc_lowrank)
    inject: torch.Tensor | None  # (hc_count, hc_size)


@dataclass(frozen=True)
class LinearAttention:
    qkv: torch.Tensor  # (conv_dim, hidden)
    z: torch.Tensor  # (v_heads * v_dim, hidden)
    b: torch.Tensor  # (v_heads, hidden)
    a: torch.Tensor  # (v_heads, hidden)
    conv: torch.Tensor  # (conv_dim, kernel)
    A_log: torch.Tensor  # (v_heads,)
    dt_bias: torch.Tensor  # (v_heads,)
    norm: torch.Tensor  # (v_dim,)
    out: torch.Tensor  # (hidden, v_heads * v_dim)


@dataclass(frozen=True)
class IndexedAttention:
    q: torch.Tensor  # (2 * heads * head_dim, hidden): per head, query rows then gate rows
    k: torch.Tensor
    v: torch.Tensor
    o: torch.Tensor
    q_norm: torch.Tensor
    k_norm: torch.Tensor
    index_qk: torch.Tensor  # ((index_heads + 1) * index_head_dim, hidden)
    index_q_norm: torch.Tensor
    index_k_norm: torch.Tensor


@dataclass(frozen=True)
class Moe:
    router: torch.Tensor  # (experts, hidden)
    gate_up: torch.Tensor  # (experts, 2 * intermediate, hidden): gate rows, then up rows
    down: torch.Tensor  # (experts, hidden, intermediate)
    shared_gate: torch.Tensor
    shared_up: torch.Tensor
    shared_down: torch.Tensor
    shared_expert_gate: torch.Tensor  # (1, hidden)


@dataclass(frozen=True)
class PLE:
    table: torch.Tensor  # (rows, ple_embed_dim / ngram heads): every head's hashed vocabulary
    multipliers: torch.Tensor  # (ngram_size,) int64
    vocab_sizes: torch.Tensor  # (ngram heads,) int64
    offsets: torch.Tensor  # (ngram heads,) int64: each head's first table row
    key: torch.Tensor  # (hc_size, ple_embed_dim)
    value: torch.Tensor  # (hidden, ple_embed_dim)
    norm_key: torch.Tensor
    norm_query: torch.Tensor
    norm_conv: torch.Tensor
    conv: torch.Tensor  # (hc_size, kernel)


@dataclass(frozen=True)
class LayerWeights:
    attn_hc: HyperConnection
    mlp_hc: HyperConnection
    mixer: LinearAttention | IndexedAttention
    moe: Moe
    ple: PLE | None


@dataclass(frozen=True)
class Qwen4Weights:
    embed: torch.Tensor
    lm_head: torch.Tensor
    layers: tuple[LayerWeights, ...]
    final_mixer: HyperConnection
    config: Qwen4Config = field(default_factory=Qwen4Config)


def weights_from_state_dict(config: Qwen4Config, state: dict[str, torch.Tensor]) -> Qwen4Weights:
    """``Qwen4Weights`` from tensors named relative to the text model (``embed_tokens.weight``,
    ``layers.<i>.<...>``, ``hyper_connection_mixer.<...>``) plus ``lm_head.weight``, the PLE
    table whole (``layers.<i>.ple.ple_embedding.ngram_embedding.weight``). Shares storage."""

    def hyper(prefix: str, inject: bool = True) -> HyperConnection:
        return HyperConnection(
            norm=state[f"{prefix}.hc_norm.weight"],
            down=state[f"{prefix}.input_mix_weight_down.weight"],
            up=state[f"{prefix}.input_mix_weight_up.weight"],
            inject=state[f"{prefix}.block_inject_weight.weight"] if inject else None,
        )

    def layer(i: int) -> LayerWeights:
        p = f"layers.{i}."
        if config.layer_types[i] == LINEAR:
            m = p + "linear_attn."
            mixer = LinearAttention(
                qkv=state[m + "in_proj_qkv.weight"],
                z=state[m + "in_proj_z.weight"],
                b=state[m + "in_proj_b.weight"],
                a=state[m + "in_proj_a.weight"],
                conv=state[m + "conv1d.weight"].squeeze(1),
                A_log=state[m + "A_log"],
                dt_bias=state[m + "dt_bias"],
                norm=state[m + "norm.weight"],
                out=state[m + "out_proj.weight"],
            )
        else:
            m = p + "self_attn."
            mixer = IndexedAttention(
                q=state[m + "q_proj.weight"],
                k=state[m + "k_proj.weight"],
                v=state[m + "v_proj.weight"],
                o=state[m + "o_proj.weight"],
                q_norm=state[m + "q_norm.weight"],
                k_norm=state[m + "k_norm.weight"],
                index_qk=state[m + "indexer.index_qk_proj.weight"],
                index_q_norm=state[m + "indexer.q_layernorm.weight"],
                index_k_norm=state[m + "indexer.k_layernorm.weight"],
            )
        e = p + "mlp."
        moe = Moe(
            router=state[e + "gate.weight"],
            gate_up=state[e + "experts.gate_up_proj"],
            down=state[e + "experts.down_proj"],
            shared_gate=state[e + "shared_expert.gate_proj.weight"],
            shared_up=state[e + "shared_expert.up_proj.weight"],
            shared_down=state[e + "shared_expert.down_proj.weight"],
            shared_expert_gate=state[e + "shared_expert_gate.weight"],
        )
        ple = None
        if i in config.ple_layers:
            q = p + "ple."
            ple = PLE(
                table=state[q + "ple_embedding.ngram_embedding.weight"],
                multipliers=state[q + "ple_embedding.layer_multipliers"],
                vocab_sizes=state[q + "ple_embedding.ngram_heads_vocab_sizes"],
                offsets=state[q + "ple_embedding.ngram_heads_offsets"],
                key=state[q + "key_proj.weight"],
                value=state[q + "value_proj.weight"],
                norm_key=state[q + "norm_key.weight"],
                norm_query=state[q + "norm_query.weight"],
                norm_conv=state[q + "norm_conv.weight"],
                conv=state[q + "conv1d.weight"].squeeze(1),
            )
        return LayerWeights(
            attn_hc=hyper(p + "attn_hyper_connection"),
            mlp_hc=hyper(p + "mlp_hyper_connection"),
            mixer=mixer,
            moe=moe,
            ple=ple,
        )

    return Qwen4Weights(
        embed=state["embed_tokens.weight"],
        lm_head=state["lm_head.weight"],
        layers=tuple(layer(i) for i in range(config.num_layers)),
        final_mixer=hyper("hyper_connection_mixer", inject=False),
        config=config,
    )


def weights_from_hf(model) -> Qwen4Weights:
    """The weights of an HF ``Qwen4MoeForCausalLM`` or ``Qwen4MoeForConditionalGeneration``,
    sharing its parameters."""
    config = Qwen4Config.from_hf(model.config.to_dict())
    state = {}
    for name, tensor in model.state_dict().items():
        for prefix in ("model.language_model.", "model."):
            if name.startswith(prefix):
                state[name.removeprefix(prefix)] = tensor
                break
        else:
            state[name] = tensor
    return weights_from_state_dict(config, state)


# Kernel-shaped test model: every per-layer dimension of Qwen4-35B-A3B, four layers (GDN with PLE,
# GDN, GDN, indexed attention), 16 experts, a small vocabulary and n-gram table.
KERNEL_TEST_CONFIG = Qwen4Config(
    layer_types=(LINEAR, LINEAR, LINEAR, INDEXED), vocab_size=4096, num_experts=16
)


def random_weights(config: Qwen4Config, seed: int = 0, device="cuda") -> Qwen4Weights:
    """bf16 weights of ``config``'s shapes: N(0, 1/fan_in) projections, norm weights near 0
    (Qwen4's norms scale by ``1 + weight``), decays and gates in HF's ranges, and an n-gram table
    of ``11 + head`` rows per head."""
    generator = torch.Generator(device=device).manual_seed(seed)
    h, hc = config.hidden_size, config.hc_size

    def matrix(rows: int, cols: int, *lead: int) -> torch.Tensor:
        x = torch.randn(*lead, rows, cols, device=device, generator=generator)
        return (x * cols**-0.5).bfloat16()

    def vector(n: int, scale: float = 0.1) -> torch.Tensor:
        return (torch.randn(n, device=device, generator=generator) * scale).bfloat16()

    def hyper(inject: bool = True) -> HyperConnection:
        return HyperConnection(
            norm=vector(hc),
            down=matrix(config.hc_lowrank, hc),
            up=matrix(hc, config.hc_lowrank),
            inject=matrix(config.hc_count, hc) if inject else None,
        )

    def linear() -> LinearAttention:
        v_heads, v_size = config.linear_v_heads, config.linear_v_heads * config.linear_v_dim
        decay = torch.empty(v_heads, device=device).uniform_(1, 16, generator=generator)
        return LinearAttention(
            qkv=matrix(config.linear_conv_dim, h),
            z=matrix(v_size, h),
            b=matrix(v_heads, h),
            a=matrix(v_heads, h),
            conv=vector(config.linear_conv_dim * config.linear_conv, 0.5).view(
                -1, config.linear_conv
            ),
            A_log=decay.log().bfloat16(),
            dt_bias=vector(v_heads, 1.0),
            norm=(1 + vector(config.linear_v_dim)),
            out=matrix(h, v_size),
        )

    def indexed() -> IndexedAttention:
        heads, kv, d = config.num_q_heads, config.num_kv_heads, config.head_dim
        index = config.index_head_dim
        return IndexedAttention(
            q=matrix(2 * heads * d, h),
            k=matrix(kv * d, h),
            v=matrix(kv * d, h),
            o=matrix(h, heads * d),
            q_norm=vector(d),
            k_norm=vector(d),
            index_qk=matrix((config.index_heads + 1) * index, h),
            index_q_norm=vector(index),
            index_k_norm=vector(index),
        )

    def moe() -> Moe:
        experts, inter = config.num_experts, config.moe_intermediate_size
        shared = config.shared_intermediate_size
        return Moe(
            router=matrix(experts, h),
            gate_up=matrix(2 * inter, h, experts),
            down=matrix(h, inter, experts),
            shared_gate=matrix(shared, h),
            shared_up=matrix(shared, h),
            shared_down=matrix(h, shared),
            shared_expert_gate=matrix(1, h),
        )

    def ple() -> PLE:
        heads = (config.ngram_size - 1) * config.heads_per_ngram
        sizes = torch.arange(heads, device=device) + 11
        offsets = torch.cumsum(sizes, 0) - sizes
        return PLE(
            table=vector(int(sizes.sum()) * (config.ple_embed_dim // heads), 1.0).view(
                -1, config.ple_embed_dim // heads
            ),
            multipliers=torch.tensor(
                [1000003, 2000029, 3000017][: config.ngram_size], device=device
            ),
            vocab_sizes=sizes,
            offsets=offsets,
            key=matrix(hc, config.ple_embed_dim),
            value=matrix(h, config.ple_embed_dim),
            norm_key=vector(hc),
            norm_query=vector(hc),
            norm_conv=vector(hc),
            conv=vector(hc * config.ple_conv, 0.5).view(-1, config.ple_conv),
        )

    layers = tuple(
        LayerWeights(
            attn_hc=hyper(),
            mlp_hc=hyper(),
            mixer=linear() if kind == LINEAR else indexed(),
            moe=moe(),
            ple=ple() if i in config.ple_layers else None,
        )
        for i, kind in enumerate(config.layer_types)
    )
    return Qwen4Weights(
        embed=vector(config.vocab_size * h, 1.0).view(-1, h),
        lm_head=matrix(config.vocab_size, h),
        layers=layers,
        final_mixer=hyper(inject=False),
        config=config,
    )


# Checkpoint loading -------------------------------------------------------------------------

TEXT_PREFIX = "model.language_model."
SHARD = re.compile(r"(.*\.ngram_embedding)\.shard_(\d+)\.weight$")


def checkpoint_dir(path_or_repo: str | Path, tqdm_class: type | None = None) -> Path:
    """The local directory of a checkpoint: a Hub repo (downloaded if needed, drawing progress
    with ``tqdm_class``), a checkpoint directory, or a file inside one. A download skips the
    vision tower's processor files but includes the tokenizer (``tokenizer-compat/``)."""
    checkpoint = Path(path_or_repo)
    if checkpoint.is_file():
        return checkpoint.parent
    if checkpoint.is_dir():
        return checkpoint
    from huggingface_hub import snapshot_download  # optional: the oracle needs only torch

    return Path(
        snapshot_download(
            str(path_or_repo),
            allow_patterns=["config.json", "generation_config.json", "*.safetensors*",
                            "tokenizer-compat/*"],
            tqdm_class=tqdm_class,
        )
    )  # fmt: skip


def tokenizer_dir(checkpoint: Path) -> Path:
    """The checkpoint's Hugging Face tokenizer (its root holds a tiktoken one)."""
    return checkpoint / "tokenizer-compat"


def stop_tokens(tokenizer) -> set[int]:
    """Token ids that end a reply: ``<|im_end|>`` and the end-of-text token."""
    ids = {tokenizer.eos_token_id}
    ids |= {tokenizer.convert_tokens_to_ids(t) for t in ("<|im_end|>", "<|endoftext|>")}
    return {i for i in ids if isinstance(i, int) and i >= 0}


def checkpoint_keys(source) -> list[str]:
    """A safetensors file's keys in file order (older releases lack ``offset_keys``)."""
    return getattr(source, "offset_keys", source.keys)()


def load_qwen4_weights(path_or_repo: str | Path, device: str | torch.device = "cuda"):
    """Load a Qwen4 safetensors checkpoint's text decoder (sharded, in the released naming:
    ``model.language_model.*``, the PLE table split into ``ngram_embedding.shard_<j>``) with its
    ``config.json``: a Hub repo, a checkpoint directory, or a file inside one. The vision tower
    and the MTP head are skipped."""
    from safetensors import safe_open  # optional: the oracle needs only torch

    checkpoint = checkpoint_dir(path_or_repo)
    config = Qwen4Config.from_hf(json.loads((checkpoint / "config.json").read_text()))
    shard_files = sorted(checkpoint.glob("*.safetensors"))

    def name_of(key: str) -> str | None:
        if key.startswith(TEXT_PREFIX):
            return key.removeprefix(TEXT_PREFIX)
        return key if key == "lm_head.weight" else None

    # The PLE table's shards stack along rows, in shard order: size it first.
    shards: dict[str, dict[int, list[int]]] = {}  # table -> shard index -> shard shape
    for path in shard_files:
        with safe_open(str(path), framework="pt") as source:
            for key in checkpoint_keys(source):
                if (name := name_of(key)) and (match := SHARD.match(name)):
                    view = source.get_slice(key)
                    if view.get_dtype() != "BF16":
                        raise ValueError(f"{key}: expected a bf16 table, got {view.get_dtype()}")
                    shards.setdefault(match[1], {})[int(match[2])] = view.get_shape()
    tables, row_starts = {}, {}
    for table, shapes in shards.items():
        rows = [shapes[j][0] for j in range(len(shapes))]  # shards 0 .. n - 1
        row_starts[table] = list(itertools.accumulate(rows, initial=0))
        tables[table] = torch.empty(
            row_starts[table][-1], shapes[0][1], device=device, dtype=torch.bfloat16
        )

    state = {f"{table}.weight": tensor for table, tensor in tables.items()}
    for path in shard_files:
        with safe_open(str(path), framework="pt", device="cpu") as source:
            for key in checkpoint_keys(source):
                if (name := name_of(key)) is None:
                    continue
                value = source.get_tensor(key)
                if match := SHARD.match(name):
                    start = row_starts[match[1]][int(match[2])]
                    tables[match[1]][start : start + value.shape[0]].copy_(value)
                else:
                    state[name] = value.to(device)
    return weights_from_state_dict(config, state)


# Caches -------------------------------------------------------------------------------------


@dataclass
class Qwen4Cache:
    """Decode state by absolute position (module docstring). Zero-initialized: masked cache
    rows meet zero probabilities, which must not meet NaN."""

    k: torch.Tensor  # (attention layers, kv_heads, max_len, head_dim) bf16, after norm + RoPE
    v: torch.Tensor
    index_k: torch.Tensor  # (attention layers, max_len, index_head_dim) bf16, raw indexer keys
    index_groups: torch.Tensor  # (attention layers, max_len / group, index_head_dim) bf16
    conv: torch.Tensor  # (linear layers, CONV_RING, conv_dim) bf16 GDN convolution inputs
    state: torch.Tensor  # (linear layers, STATE_RING, v_heads, k_dim, v_dim) fp32
    ple_conv: torch.Tensor  # (PLE layers, CONV_RING, hc_size) bf16 PLE convolution inputs
    tokens: torch.Tensor  # (max_len,) int64

    @classmethod
    def empty(cls, config: Qwen4Config, max_len: int, device="cuda") -> "Qwen4Cache":
        if max_len % config.index_group:
            raise ValueError(f"max_len {max_len} is not a multiple of {config.index_group}")
        attn, linear = len(config.attention_layers), len(config.linear_layers)
        state = (linear, STATE_RING, config.linear_v_heads, config.linear_k_dim)

        def zeros(*shape, dtype=torch.bfloat16):
            return torch.zeros(shape, device=device, dtype=dtype)

        return cls(
            k=zeros(attn, config.num_kv_heads, max_len, config.head_dim),
            v=zeros(attn, config.num_kv_heads, max_len, config.head_dim),
            index_k=zeros(attn, max_len, config.index_head_dim),
            index_groups=zeros(attn, max_len // config.index_group, config.index_head_dim),
            conv=zeros(linear, CONV_RING, config.linear_conv_dim),
            state=zeros(*state, config.linear_v_dim, dtype=torch.float32),
            ple_conv=zeros(len(config.ple_layers), CONV_RING, config.hc_size),
            tokens=zeros(max_len, dtype=torch.long),
        )

    @property
    def max_len(self) -> int:
        return self.k.shape[2]


# Building blocks ----------------------------------------------------------------------------


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float, group: int | None = None):
    """HF's ``Qwen4MoeTextRMSNorm``: fp32 normalization (over each ``group`` of the last
    dimension), times ``1 + weight``, rounded once to ``x.dtype``."""
    acc = x.float()
    if group is not None:
        acc = acc.reshape(*acc.shape[:-1], -1, group)
    out = acc * torch.rsqrt(acc.pow(2).mean(-1, keepdim=True) + eps)
    if group is not None:
        out = out.flatten(-2)
    return (out * (1.0 + weight.float())).type_as(x)


def gated_rms_norm(x: torch.Tensor, gate: torch.Tensor, weight: torch.Tensor, eps, activation):
    """HF's ``Qwen4MoeTextRMSNormGated``: the normalized bf16 value times ``weight`` (bf16),
    times the fp32 activation of ``gate``."""
    acc = x.float()
    normalized = acc * torch.rsqrt(acc.pow(2).mean(-1, keepdim=True) + eps)
    act = {"sigmoid": torch.sigmoid, "silu": F.silu}[activation]
    return ((weight * normalized.to(x.dtype)) * act(gate.float())).to(x.dtype)


@functools.cache
def inverse_frequencies(theta: float, dim: int, device: torch.device) -> torch.Tensor:
    """RoPE inverse frequencies computed on the CPU, as HF does, then kept on ``device``: a
    capturable step must not copy them from the host."""
    return (1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float) / dim))).to(device)


def rope_cos_sin(config: Qwen4Config, positions: torch.Tensor):
    """bf16 rotate-half RoPE cos and sin, each (len(positions), rotary_dim), as HF computes
    them (inverse frequencies on the CPU, angles on the device). Text tokens' three M-RoPE
    position axes are equal, so its sections change nothing."""
    inv_freq = inverse_frequencies(config.rope_theta, config.rotary_dim, positions.device)
    freqs = positions.float()[:, None] * inv_freq[None, :]
    angles = torch.cat((freqs, freqs), dim=-1)
    return angles.cos().to(torch.bfloat16), angles.sin().to(torch.bfloat16)


def rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """HF's partial ``apply_rotary_pos_emb``: rotate-half RoPE on the first ``cos.shape[-1]``
    dimensions of ``x``; ``cos`` and ``sin`` broadcast against them."""
    dim = cos.shape[-1]
    x_rope, x_pass = x[..., :dim], x[..., dim:]
    half = dim // 2
    rotated = torch.cat((-x_rope[..., half:], x_rope[..., :half]), dim=-1)
    return torch.cat([(x_rope * cos) + (rotated * sin), x_pass], dim=-1)


def ring_history(ring: torch.Tensor, positions: torch.Tensor, length: int) -> torch.Tensor:
    """(length, channels) ring rows of the ``length`` positions before ``positions[0]``, zero
    before position 0."""
    earlier = positions[0] - torch.arange(length, 0, -1, device=ring.device)
    rows = ring[earlier % ring.shape[0]]
    return torch.where(
        (earlier >= 0)[:, None], rows, torch.zeros((), dtype=ring.dtype, device=ring.device)
    )


def write_ring(ring: torch.Tensor, positions: torch.Tensor, x: torch.Tensor):
    size = ring.shape[0]
    ring[positions[-size:] % size] = x[-size:]


def causal_conv(
    ring: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    positions: torch.Tensor,
    start: int | None,
    *,
    state: int,
    dilation: int = 1,
    update: bool = False,
) -> torch.Tensor:
    """SiLU of a depthwise causal convolution of ``x`` (tokens, channels) over its history in
    ``ring`` (``state`` positions); writes ``x`` into the ring. Calls ``F.conv1d`` with HF's input
    layout and padding: its first prefill (``start`` 0) convolves the new tokens alone (padded
    to ``state``), later calls the cached state followed by them; ``update`` is HF's one-token
    ``causal_conv1d_update`` (no padding). A device position (``start`` None) takes the later
    calls' form."""
    count, channels = x.shape
    kernel = weight.shape[-1]
    new = x.T[None]  # (1, channels, tokens), the view HF convolves
    if start == 0:
        sequence = new if count >= state else F.pad(new, (state - count, 0))
    else:
        past = ring_history(ring, positions, state).T.contiguous()[None]
        sequence = torch.cat([past, new], dim=-1)
    write_ring(ring, positions, x)
    padding = 0 if update else (kernel - 1) * dilation
    out = F.conv1d(
        sequence, weight[:, None, :], padding=padding, groups=channels, dilation=dilation
    )
    return F.silu(out[..., : sequence.shape[-1]][..., -count:])[0].T


def l2norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt((x * x).sum(dim=-1, keepdim=True) + eps)


def chunk_gated_delta_rule(q, k, v, g, beta, state, chunk_size: int = 64):
    """HF's ``torch_chunk_gated_delta_rule`` (L2-normalized q and k) from the fp32 ``state``
    (batch, v_heads, k_dim, v_dim); returns (output in q's dtype, final state)."""
    dtype = q.dtype
    batch, length, k_heads, _ = k.shape
    v_heads, v_dim = v.shape[-2:]
    if k_heads != v_heads:
        q = q.repeat_interleave(v_heads // k_heads, dim=2)
        k = k.repeat_interleave(v_heads // k_heads, dim=2)
    q, k, v, beta, g = [
        t.transpose(1, 2).to(torch.float32, memory_format=torch.contiguous_format)
        for t in (q, k, v, beta, g)
    ]
    q, k = l2norm(q), l2norm(k)
    q = q * q.shape[-1] ** -0.5
    pad = (chunk_size - length % chunk_size) % chunk_size
    q, k, v = (F.pad(t, (0, 0, 0, pad)) for t in (q, k, v))
    beta, g = (F.pad(t, (0, pad)) for t in (beta, g))
    v_beta, k_beta = v * beta.unsqueeze(-1), k * beta.unsqueeze(-1)
    q, k, k_beta, v_beta = [
        t.reshape(t.shape[0], t.shape[1], -1, chunk_size, t.shape[-1])
        for t in (q, k, k_beta, v_beta)
    ]
    g = g.reshape(g.shape[0], g.shape[1], -1, chunk_size)
    upper = torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=q.device).triu(1)
    cum = g.cumsum(dim=3)
    pairwise = (cum.unsqueeze(4) - cum.unsqueeze(3)).masked_fill(upper, float("-inf")).exp()
    ut = (k_beta @ k.transpose(-1, -2)) * pairwise
    intra = (q @ k.transpose(-1, -2)) * pairwise
    decayed_k_beta = k_beta * cum.exp().unsqueeze(-1)
    new_values = torch.linalg.solve_triangular(ut, v_beta, upper=False, unitriangular=True)
    k_cumdecay = torch.linalg.solve_triangular(ut, decayed_k_beta, upper=False, unitriangular=True)
    state = state.to(new_values)
    out = torch.zeros_like(new_values)
    q = q * cum.exp().unsqueeze(-1)
    k = k * (cum[..., -1:] - cum).exp().unsqueeze(-1)
    chunk_decay = cum[..., -1].exp()[..., None, None]
    for i in range(q.shape[2]):
        v_new = new_values[:, :, i] - k_cumdecay[:, :, i] @ state
        out[:, :, i] = q[:, :, i] @ state + intra[:, :, i] @ v_new
        state = state * chunk_decay[:, :, i] + k[:, :, i].transpose(-1, -2) @ v_new
    out = out.reshape(batch, v_heads, -1, v_dim)[:, :, :length]
    return out.transpose(1, 2).to(dtype, memory_format=torch.contiguous_format), state


def recurrent_gated_delta_rule(q, k, v, g, beta, state):
    """HF's ``torch_recurrent_gated_delta_rule`` (L2-normalized q and k), token by token."""
    dtype = q.dtype
    length, k_heads = k.shape[1], k.shape[2]
    v_heads = v.shape[-2]
    if k_heads != v_heads:
        q = q.repeat_interleave(v_heads // k_heads, dim=2)
        k = k.repeat_interleave(v_heads // k_heads, dim=2)
    q, k, v, beta, g = [
        t.transpose(1, 2).to(torch.float32, memory_format=torch.contiguous_format)
        for t in (q, k, v, beta, g)
    ]
    q, k = l2norm(q), l2norm(k)
    q = q / (q.shape[-1] ** 0.5)
    state = state.to(v)
    out = torch.zeros_like(v)
    for i in range(length):
        state = state * g[:, :, i].exp()[..., None, None]
        kv_mem = (state * k[:, :, i].unsqueeze(-1)).sum(dim=-2)
        delta = (v[:, :, i] - kv_mem) * beta[:, :, i].unsqueeze(-1)
        state = state + k[:, :, i].unsqueeze(-1) * delta.unsqueeze(-2)
        out[:, :, i] = (state * q[:, :, i].unsqueeze(-1)).sum(dim=-2)
    return out.transpose(1, 2).contiguous().to(dtype), state


def hyper_connection(config: Qwen4Config, hc: HyperConnection, h: torch.Tensor):
    """HF's ``GatedResidual`` on the streams ``h`` (tokens, hc_size): the mixed input
    (tokens, hidden) and the per-stream output weights (tokens, hc_count), None without
    ``inject``."""
    n, size = config.hc_count, config.hidden_size
    normed = rms_norm(h, hc.norm, config.rms_eps, group=size)
    mix = F.silu(F.linear(normed, hc.down) / n)
    mix = torch.sigmoid(F.linear(mix, hc.up)).unflatten(-1, (n, size))
    mixed = (mix * normed.unflatten(-1, (n, size))).mean(dim=-2)
    if hc.inject is None:
        return mixed, None
    return mixed, 2 * torch.sigmoid(F.linear(normed, hc.inject) / n)


def inject(h: torch.Tensor, out: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    return h + (out.unsqueeze(-2) * weights.unsqueeze(-1)).flatten(-2)


def ngram_ids(config: Qwen4Config, w: PLE, tokens: torch.Tensor, positions: torch.Tensor):
    """(tokens, ngram heads) PLE table rows: HF's ``Qwen4MoeTextNGramEmbedding`` hashes. Token
    ``t - j`` enters position ``t``'s n-grams unless an end-of-text token lies between them
    (exclusive) or ``t - j < 0``; it reads as end-of-text otherwise."""
    eos = config.eos_token_id
    shifted, blocked = [tokens[positions]], torch.zeros_like(positions, dtype=torch.bool)
    for j in range(1, config.ngram_size):
        source = positions - j
        token = torch.where(source >= 0, tokens[source.clamp_min(0)], eos)
        shifted.append(torch.where(blocked, eos, token))
        blocked = blocked | (token == eos)
    mixed = shifted[0] * w.multipliers[0]
    blocks = []
    for n in range(2, config.ngram_size + 1):
        mixed = torch.bitwise_xor(mixed, shifted[n - 1] * w.multipliers[n - 1])
        heads = slice((n - 2) * config.heads_per_ngram, (n - 1) * config.heads_per_ngram)
        ids = torch.remainder(mixed[:, None], w.vocab_sizes[heads][None, :])
        blocks.append(ids + w.offsets[heads][None, :])
    return torch.cat(blocks, dim=-1)


def ple(config, w: PLE, cache: Qwen4Cache, slot: int, h, positions, start):
    """HF's ``Qwen4MoeTextPLELayer``: the streams' gated n-gram value plus its dilated
    convolution (tokens, hc_size), to add to ``h``."""
    n, size = config.hc_count, config.hidden_size
    embeddings = F.embedding(ngram_ids(config, w, cache.tokens, positions), w.table).flatten(-2)
    key = rms_norm(F.linear(embeddings, w.key), w.norm_key, config.rms_eps, group=size)
    value = F.linear(embeddings, w.value)
    query = rms_norm(h, w.norm_query, config.rms_eps, group=size)
    gate = (key.unflatten(-1, (n, size)) * query.unflatten(-1, (n, size))).sum(-1, keepdim=True)
    gate = gate / math.sqrt(size)
    gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
    gated = (torch.sigmoid(gate) * value.unsqueeze(-2)).flatten(-2)
    normed = rms_norm(gated, w.norm_conv, config.rms_eps, group=size)
    conv = causal_conv(
        cache.ple_conv[slot], normed, w.conv, positions, start,
        state=config.ple_state, dilation=config.ngram_size,
    )  # fmt: skip
    return gated + conv


def linear_attention(
    config, w: LinearAttention, cache: Qwen4Cache, slot: int, x, positions, start
):
    """HF's ``Qwen4MoeTextGatedDeltaNet``: updates the layer's convolution ring and writes its
    state after the last position."""
    count = x.shape[0]
    k_dim, v_dim = config.linear_k_dim, config.linear_v_dim
    key_size = config.linear_k_heads * k_dim
    z = F.linear(x, w.z).view(count, -1, v_dim)
    b, a = F.linear(x, w.b), F.linear(x, w.a)
    one_token_step = start is None or (count == 1 and start > 0)  # HF: a cached one-token step
    qkv = causal_conv(
        cache.conv[slot], F.linear(x, w.qkv), w.conv, positions, start,
        state=config.linear_conv, update=one_token_step,
    )  # fmt: skip
    q, k, v = torch.split(qkv, [key_size, key_size, config.linear_v_heads * v_dim], dim=-1)
    q, k = q.reshape(1, count, -1, k_dim), k.reshape(1, count, -1, k_dim)
    v = v.reshape(1, count, -1, v_dim)
    beta = b.sigmoid()[None]
    g = (-w.A_log.float().exp() * F.softplus(a.float() + w.dt_bias))[None]

    # One-element index tensors: a 0-d device index would be read on the host.
    state = cache.state[slot][(positions[:1] - 1) % STATE_RING]  # (1, heads, k_dim, v_dim)
    state = torch.where(positions[0] > 0, state, torch.zeros_like(state))
    rule = recurrent_gated_delta_rule if one_token_step else chunk_gated_delta_rule
    out, state = rule(q, k, v, g, beta, state)
    cache.state[slot][positions[-1:] % STATE_RING] = state
    out = gated_rms_norm(
        out.reshape(-1, v_dim), z.reshape(-1, v_dim), w.norm, config.rms_eps, config.output_gate
    )
    return F.linear(out.reshape(count, -1), w.out)


def indexer(config, w: IndexedAttention, cache, slot, x, positions, start, cos, sin):
    """HF's ``Qwen4MoeTextQSAIndexer`` as a selection mask (tokens, keys) over the attention
    span (``[0, start + tokens)`` at a host position, the whole cache otherwise): each query
    sees the tokens of its top ``index_budget / index_group`` scored complete groups and the
    tokens of its unfinished group. Writes the raw keys and the pooled groups the positions
    complete."""
    count, group, dim = x.shape[0], config.index_group, config.index_head_dim
    q, k = torch.split(F.linear(x, w.index_qk), [config.index_heads * dim, dim], dim=-1)
    q = rms_norm(q.reshape(1, count, -1, dim), w.index_q_norm, config.rms_eps)
    q = rope(q, cos[None, :, None], sin[None, :, None])
    cache.index_k[slot, positions] = k

    # Pool the groups ending in these positions (at a device position the current group,
    # complete or not: an unfinished group's row is never selected).
    ends = positions[(positions + 1) % group == 0] if start is not None else positions[-1:]
    groups = ends // group
    starts = groups * group
    raw = cache.index_k[slot][starts[:, None] + torch.arange(group, device=x.device)]
    pooled = rms_norm(raw.float().mean(dim=1).to(raw.dtype), w.index_k_norm, config.rms_eps)
    first_cos, first_sin = rope_cos_sin(config, starts)
    cache.index_groups[slot, groups] = rope(pooled, first_cos, first_sin)

    keys = cache.max_len if start is None else start + count
    candidates = math.ceil(keys / group)  # HF's compressed-state capacity
    pooled_keys = cache.index_groups[slot, :candidates][None]
    scores = torch.matmul(q.float(), pooled_keys.transpose(-1, -2).float().unsqueeze(1))
    scores = scores.relu().sum(dim=-2) / math.sqrt(dim)  # (1, tokens, candidates)
    counts = positions + 1
    complete = counts // group
    candidate = torch.arange(candidates, device=x.device)
    scores = scores.masked_fill(candidate >= complete[:, None], float("-inf"))
    top, chosen = scores.topk(min(config.index_budget // group, candidates), dim=-1)
    picked = torch.zeros_like(scores, dtype=torch.bool).scatter_(-1, chosen, top != float("-inf"))
    key_positions = torch.arange(keys, device=x.device)
    tail = (key_positions >= complete[:, None] * group) & (key_positions < counts[:, None])
    return picked[0][:, key_positions // group] | tail


def indexed_attention(config, w: IndexedAttention, cache, slot, x, positions, start, cos, sin):
    """HF's ``Qwen4MoeTextAttention``: gated GQA over the indexer's selection; writes the
    layer's K/V at ``positions``. A host ``start`` runs HF's eager attention over its key span
    (per-query-head GEMMs, an additive bf16 mask); a device position reads the whole cache with
    grouped GEMMs."""
    count, heads, kv, d = x.shape[0], config.num_q_heads, config.num_kv_heads, config.head_dim
    q, gate = torch.chunk(F.linear(x, w.q).view(count, heads, 2 * d), 2, dim=-1)
    gate = gate.reshape(count, -1)
    q = rms_norm(q, w.q_norm, config.rms_eps).transpose(0, 1)[None]  # (1, heads, tokens, d)
    k = rms_norm(F.linear(x, w.k).view(count, kv, d), w.k_norm, config.rms_eps).transpose(0, 1)
    v = F.linear(x, w.v).view(count, kv, d).transpose(0, 1)
    q, k = rope(q, cos, sin), rope(k, cos, sin)
    cache.k[slot][:, positions] = k
    cache.v[slot][:, positions] = v

    selected = indexer(config, w, cache, slot, x, positions, start, cos, sin)
    span = cache.max_len if start is None else start + count
    keys, values = cache.k[slot, :, :span], cache.v[slot, :, :span]
    return selected_attention(q, gate, keys, values, selected, w.o, grouped=start is None)


def selected_attention(q, gate, keys, values, selected, o_weight, *, grouped: bool):
    """Gated GQA of queries ``q`` (1, heads, tokens, d) over the ``selected`` (tokens, keys)
    of ``keys``/``values`` (kv_heads, keys, d), then the sigmoid ``gate`` (tokens, heads * d)
    and the output projection. Unselected keys get an additive bf16 minimum, as HF's eager
    attention: they must hold finite values. ``grouped`` runs one GEMM per KV head (static
    shapes); otherwise HF's ``repeat_kv`` GEMMs per query head (bitwise HF)."""
    heads, count, d = q.shape[1:]
    kv = keys.shape[0]
    group = heads // kv
    if grouped:
        scores = q[0].reshape(kv, group * count, d) @ keys.transpose(1, 2)
        scores = scores.view(1, heads, count, -1) * d**-0.5
    else:
        keys, values = keys.repeat_interleave(group, 0), values.repeat_interleave(group, 0)
        scores = torch.matmul(q, keys[None].transpose(2, 3)) * d**-0.5
    mask = torch.zeros((), device=q.device, dtype=scores.dtype)
    mask = torch.where(selected, mask, torch.finfo(scores.dtype).min)
    probs = F.softmax(scores + mask, dim=-1, dtype=torch.float32).to(q.dtype)
    if grouped:
        out = (probs[0].view(kv, group * count, -1) @ values).view(1, heads, count, d)
    else:
        out = torch.matmul(probs, values[None])
    out = out.transpose(1, 2).reshape(count, -1) * torch.sigmoid(gate)
    return F.linear(out, o_weight)


def route(config: Qwen4Config, w: Moe, x: torch.Tensor):
    """HF's router: softmax in fp32, top-k (renormalized), weights cast to ``x.dtype``.
    Returns ((tokens, k) weights, (tokens, k) experts)."""
    probs = F.softmax(F.linear(x, w.router), dim=-1, dtype=torch.float)
    weights, experts = torch.topk(probs, config.experts_per_token, dim=-1)
    if config.norm_topk_prob:
        weights /= weights.sum(dim=-1, keepdim=True)
    return weights.to(x.dtype), experts


def shared_expert(w: Moe, x: torch.Tensor) -> torch.Tensor:
    """The shared expert's SwiGLU scaled by its sigmoid gate."""
    shared = F.linear(F.silu(F.linear(x, w.shared_gate)) * F.linear(x, w.shared_up), w.shared_down)
    return torch.sigmoid(F.linear(x, w.shared_expert_gate)) * shared


def moe(config: Qwen4Config, w: Moe, x: torch.Tensor) -> torch.Tensor:
    """HF's ``Qwen4MoeTextSparseMoeBlock`` with eager experts: ``route``, routed experts added
    in ascending order in bf16, then the shared expert. Syncs with the host (the routed
    experts)."""
    weights, experts = route(config, w, x)
    out = torch.zeros_like(x)
    for e in experts.unique().tolist():  # ascending
        slot, token = torch.where(experts.T == e)
        gate, up = F.linear(x[token], w.gate_up[e]).chunk(2, dim=-1)
        y = F.linear(F.silu(gate) * up, w.down[e]) * weights[token, slot, None]
        out.index_add_(0, token, y.to(out.dtype))
    return out + shared_expert(w, x)


@dataclass(frozen=True)
class Kernels:
    """Swappable implementations with the signatures of this module's functions of the same
    names."""

    moe: Callable = moe


REFERENCE = Kernels()


def decoder_layer(weights, layer: int, cache, h, positions, start, cos, sin, kernels: Kernels):
    config, w = weights.config, weights.layers[layer]
    slot = config.slot(layer)
    if w.ple is not None:
        h = h + ple(config, w.ple, cache, config.ple_layers.index(layer), h, positions, start)
    x, weights_out = hyper_connection(config, w.attn_hc, h)
    if isinstance(w.mixer, LinearAttention):
        out = linear_attention(config, w.mixer, cache, slot, x, positions, start)
    else:
        out = indexed_attention(config, w.mixer, cache, slot, x, positions, start, cos, sin)
    h = inject(h, out, weights_out)
    x, weights_out = hyper_connection(config, w.mlp_hc, h)
    return inject(h, kernels.moe(config, w.moe, x), weights_out)


@torch.no_grad()
def forward_tokens(
    weights: Qwen4Weights,
    tokens: torch.Tensor,
    pos: int | torch.Tensor,
    cache: Qwen4Cache,
    *,
    all_logits: bool = False,
    kernels: Kernels | None = None,
) -> torch.Tensor:
    """Prefill or decode ``tokens`` at positions ``pos ..``; returns the last token's fp32
    logits (``all_logits``: every token's, (tokens, vocab)). A host ``pos`` follows HF's ops
    (module docstring); a one-element device ``pos`` reads whole caches behind masks: static
    shapes, no host sync if ``kernels`` sync nothing (``REFERENCE``'s experts do), and no check
    that the positions fit the cache."""
    config, kernels = weights.config, kernels or REFERENCE
    tokens = tokens.reshape(-1)
    offsets = torch.arange(tokens.numel(), device=tokens.device)
    if isinstance(pos, torch.Tensor):
        if tokens.numel() != 1:  # the indexer pools only the newest token's group
            raise ValueError("a device position feeds one token")
        start, positions = None, pos.reshape(1).long() + offsets
    elif pos + tokens.numel() > cache.max_len:
        raise ValueError(f"positions up to {pos + tokens.numel()} exceed max_len {cache.max_len}")
    else:
        start, positions = pos, pos + offsets
    cache.tokens[positions] = tokens
    cos, sin = rope_cos_sin(config, positions)
    h = F.embedding(tokens, weights.embed).repeat(1, config.hc_count)
    for layer in range(config.num_layers):
        h = decoder_layer(weights, layer, cache, h, positions, start, cos, sin, kernels)
    out, _ = hyper_connection(config, weights.final_mixer, h if all_logits else h[-1:])
    logits = F.linear(out, weights.lm_head).float()
    return logits if all_logits else logits[0]
