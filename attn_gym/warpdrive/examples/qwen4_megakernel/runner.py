"""One Qwen4 decode step over the oracle's cache: staged, fused halves or whole-layer visits."""

from collections.abc import Collection, Sequence
from functools import partial
from typing import Literal, get_args

import torch

from attn_gym.warpdrive.examples.qwen4_megakernel import (
    gdn_half,
    gdn_kernel,
    gdn_state_kernel,
    geometry,
    head_kernel,
    indexed_attn_kernel,
    indexed_half,
    indexer_kernel,
    mixer_kernel,
    mlp_half,
    moe_kernel,
    ple_kernel,
    ref,
    stages,
    visit_kernel,
)

LayerMode = Literal["staged", "attention", "mlp", "halves", "visit"]

# Validated warpdrive implementations; unselected stages retain the same torch ABI.
KERNEL_STAGES = {
    "AttnBack": indexed_attn_kernel.AttnBack,
    "AttnFront": indexer_kernel.AttnFront,
    "Embed": mixer_kernel.Embed,
    "GdnBack": gdn_kernel.GdnBack,
    "GdnFront": gdn_kernel.GdnFront,
    "GdnState": gdn_state_kernel.GdnState,
    "Head": head_kernel.Head,
    "Mixer": mixer_kernel.Mixer,
    "Moe": moe_kernel.Moe,
    "Ple": ple_kernel.Ple,
}


class Qwen4Megakernel:
    """One sequence's stage runners, layer cache views and scratch. Steps share those buffers
    and must run in order on one stream. ``kernel_stages`` selects warpdrive stages by name
    (e.g. ``GdnState``); an empty set uses only torch for the unfused stages. ``layer_mode``
    is one schedule for all layers or one per layer: ``staged``, fuse only ``attention`` or
    ``mlp``, fuse both ``halves`` separately, or run both in a single cooperative ``visit``.
    By default every layer uses two fused halves, including indexed attention: this
    schedule beat staging indexed attention at both 1K and 8K on the GB200 checkpoint.
    Explicit ``kernel_stages`` without a schedule keeps all layers staged, for testing stand-ins.
    """

    def __init__(
        self,
        weights: ref.Qwen4Weights,
        cache: ref.Qwen4Cache,
        *,
        kernel_stages: Collection[str] | None = None,
        layer_mode: LayerMode | Sequence[LayerMode] | None = None,
    ):
        c, device = weights.config, weights.embed.device
        self.weights, self.cache = weights, cache
        self.kernel_stages = frozenset(KERNEL_STAGES if kernel_stages is None else kernel_stages)
        if missing := self.kernel_stages - KERNEL_STAGES.keys():
            raise ValueError(f"unavailable Qwen4 kernel stages: {sorted(missing)}")
        geometry.check_model(weights, cache)
        if layer_mode is None:
            layer_mode = "halves" if kernel_stages is None else "staged"
        self.layer_modes = (
            (layer_mode,) * c.num_layers if isinstance(layer_mode, str) else tuple(layer_mode)
        )
        if len(self.layer_modes) != c.num_layers or set(self.layer_modes) - set(
            get_args(LayerMode)
        ):
            raise ValueError(
                f"expected one of {get_args(LayerMode)} for each of {c.num_layers} layers"
            )

        self.linear = {
            layer: (cache.conv[i], cache.state[i]) for i, layer in enumerate(c.linear_layers)
        }
        self.indexed = {
            layer: (cache.k[i], cache.v[i], cache.index_k[i], cache.index_groups[i])
            for i, layer in enumerate(c.attention_layers)
        }
        self.ple_rings = {layer: cache.ple_conv[i] for i, layer in enumerate(c.ple_layers)}
        self.stage_runners = []

        def build(torch_stage):
            name = torch_stage.__name__
            cls = KERNEL_STAGES[name] if name in self.kernel_stages else torch_stage
            kwargs = (
                {"max_len": cache.max_len}
                if torch_stage is stages.AttnFront or cls is stages.AttnBack
                else {}
            )
            stage = cls(c, device=device, **kwargs)
            self.stage_runners.append(stage)
            return stage

        def buffer(*shape, dtype=torch.bfloat16):
            return torch.empty(shape, device=device, dtype=dtype)

        self.embed, self.mixer, self.head = (
            build(stages.Embed),
            build(stages.Mixer),
            build(stages.Head),
        )
        staged_mlp = any(mode in ("staged", "attention") for mode in self.layer_modes)
        staged_attn = {i for i, mode in enumerate(self.layer_modes) if mode in ("staged", "mlp")}
        self.staged_mixer = bool(staged_mlp or staged_attn)
        if staged_mlp:
            self.moe = build(stages.Moe)
        self.mlp_halves, self.attention_halves, self.visits = {}, {}, {}
        fused = [i for i, mode in enumerate(self.layer_modes) if mode in ("halves", "mlp")]
        if fused:
            half = mlp_half.MlpHalf(c, device=device)
            self.stage_runners.append(half)
            self.mlp_halves.update(dict.fromkeys(fused, half))
        for linear, layer_ids, half_cls in (
            (True, self.linear, gdn_half.GdnHalf),
            (False, self.indexed, indexed_half.IndexedHalf),
        ):
            fused = [i for i in layer_ids if self.layer_modes[i] in ("halves", "attention")]
            if fused:
                kwargs = {} if linear else {"max_len": cache.max_len}
                half = half_cls(c, device=device, **kwargs)
                self.stage_runners.append(half)
                self.attention_halves.update(dict.fromkeys(fused, half))
            fused = [i for i in layer_ids if self.layer_modes[i] == "visit"]
            if fused:
                visit = visit_kernel.Visit(c, linear=linear, max_len=cache.max_len, device=device)
                self.stage_runners.append(visit)
                self.visits.update(dict.fromkeys(fused, visit))
        self.h, self.other = buffer(c.hc_size), buffer(c.hc_size)
        self.mixed, self.out = buffer(c.hidden_size), buffer(c.hidden_size)
        self.inject = buffer(c.hc_count)
        self.logits = buffer(c.vocab_size, dtype=torch.float32)
        if self.ple_rings:
            self.ple = build(stages.Ple)
        if staged_attn.intersection(self.linear):
            self.gdn_front, self.gdn_state, self.gdn_back = (
                build(stages.GdnFront),
                build(stages.GdnState),
                build(stages.GdnBack),
            )
            self.qkv = buffer(c.linear_conv_dim)
            value_size = c.linear_v_heads * c.linear_v_dim
            self.y, self.z = buffer(value_size), buffer(value_size)
            self.a, self.b = buffer(c.linear_v_heads), buffer(c.linear_v_heads)
        if staged_attn.intersection(self.indexed):
            self.attn_front, self.attn_back = build(stages.AttnFront), build(stages.AttnBack)
            self.q, self.gate = (
                buffer(c.num_q_heads, c.head_dim),
                buffer(c.num_q_heads * c.head_dim),
            )
            self.groups = buffer(c.index_budget // c.index_group, dtype=torch.int32)

        phases = 2 * c.num_layers
        if (
            all(mode == "halves" for mode in self.layer_modes)
            and "Embed" in self.kernel_stages
            and phases <= c.hidden_size
        ):
            # Bind slot views once, outside capture; stream-ordered halves share their
            # kind's table and scratch. Embed refreshes the slots at the start of every step.
            self.embed.epochs = torch.arange(phases, device=device, dtype=torch.int32)
            slots = self.embed.epochs.split(1)
            for i in range(c.num_layers):
                self.attention_halves[i] = partial(
                    self.attention_halves[i], generation_slot=slots[2 * i]
                )
                self.mlp_halves[i] = partial(self.mlp_halves[i], generation_slot=slots[2 * i + 1])

    def kernels(self) -> list[tuple]:
        """Distinct compile calls made by this runner, for the chat's parallel precompile."""
        calls = []
        for stage in self.stage_runners:
            if isinstance(stage, mixer_kernel.Mixer):
                calls.extend(stage.kernels(inject=self.staged_mixer))
            else:
                calls.extend(stage.kernels())
        return list(dict.fromkeys(calls))

    @torch.no_grad()
    def step(self, token: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        """Feed a device int64 token at a device int32 position (both ``(1,)``). The caller
        keeps ``0 <= pos < cache.max_len``. Returns fp32 logits overwritten by the next step.
        """
        w = self.weights
        h, other = self.h, self.other
        x, scale, out = self.mixed, self.inject, self.out
        self.embed.step(w.embed, token, h, self.cache.tokens, pos)
        for i, layer in enumerate(w.layers):
            if layer.ple is not None:
                self.ple(layer.ple, h, self.cache.tokens, self.ple_rings[i], pos, other)
                h, other = other, h
            caches = self.linear[i] if i in self.linear else self.indexed[i]
            if i in self.visits:
                self.visits[i](layer, caches, h, pos, other)
                h, other = other, h
                continue
            attn = layer.mixer
            if i in self.attention_halves:
                self.attention_halves[i](layer.attn_hc, attn, *caches, h, pos, other)
            else:
                self.mixer.pre(layer.attn_hc, h, x, scale)
                if i in self.linear:
                    conv, state = caches
                    self.gdn_front(attn, x, conv, pos, self.qkv, self.z, self.a, self.b)
                    self.gdn_state(attn, self.qkv, self.a, self.b, state, pos, self.y)
                    self.gdn_back(attn, self.y, self.z, out)
                else:
                    k, v, index_k, index_groups = caches
                    self.attn_front(
                        attn, x, k, v, index_k, index_groups, pos, self.q, self.gate, self.groups
                    )
                    self.attn_back(attn, self.q, self.gate, k, v, self.groups, pos, out)
                self.mixer.inject(h, out, scale, other)
            if i in self.mlp_halves:
                self.mlp_halves[i](layer.mlp_hc, layer.moe, other, h)
            else:
                self.mixer.pre(layer.mlp_hc, other, x, scale)
                self.moe(layer.moe, x, out)
                self.mixer.inject(other, out, scale, h)
        self.mixer.pre(w.final_mixer, h, x, None)
        self.head(w.lm_head, x, self.logits)
        return self.logits
