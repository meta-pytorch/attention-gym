"""Capturable torch implementations of the one-token stage ABI.

Every stage writes caller-owned outputs; torch operations inside a stage use temporaries
from the graph pool during capture. Mixing these stages with warpdrive stages lets one
compare a single launch family on the same inputs and position-indexed caches.
"""

from types import SimpleNamespace

import torch
import torch.nn.functional as F

from attn_gym.warpdrive.examples.qwen4_megakernel import fast, ref


class TorchStage:
    def __init__(self, config: ref.Qwen4Config, *, device: torch.device):
        self.config = config

    def kernels(self) -> list[tuple]:
        return []


class Embed(TorchStage):
    def __call__(self, embed, token, h):
        h.view(self.config.hc_count, -1).copy_(F.embedding(token, embed))

    def step(self, embed, token, h, tokens, pos):
        tokens[pos] = token
        self(embed, token, h)


class Mixer(TorchStage):
    def pre(self, hc, h, mixed, inject):
        x, scale = ref.hyper_connection(self.config, hc, h[None])
        mixed.copy_(x[0])
        if inject is not None:
            inject.copy_(scale[0])

    def inject(self, h_in, out, inject, h_out):
        h_out.copy_(ref.inject(h_in, out, inject))


class Head(TorchStage):
    def __call__(self, lm_head, mixed, logits):
        logits.copy_(F.linear(mixed[None], lm_head)[0])


class Ple(TorchStage):
    def __call__(self, w, h, tokens, ple_ring, pos, h_out):
        cache = SimpleNamespace(tokens=tokens, ple_conv=ple_ring[None])
        residual = ref.ple(self.config, w, cache, 0, h[None], pos.long(), None)
        torch.add(h, residual[0], out=h_out)


class GdnFront(TorchStage):
    def __call__(self, w, x, conv_ring, pos, qkv, z, a, b):
        for weight, out in ((w.qkv, qkv), (w.z, z), (w.a, a), (w.b, b)):
            torch.mm(x[None], weight.T, out=out[None])
        conv = ref.causal_conv(
            conv_ring,
            qkv[None],
            w.conv,
            pos.long(),
            None,
            state=self.config.linear_conv,
            update=True,
        )
        qkv.copy_(conv[0])


class GdnState(TorchStage):
    def __call__(self, w, qkv, a, b, state_ring, pos, y):
        c = self.config
        key = c.linear_k_heads * c.linear_k_dim
        q, k, v = qkv.split((key, key, c.linear_v_heads * c.linear_v_dim))
        q, k = (t.view(1, 1, -1, c.linear_k_dim) for t in (q, k))
        g = -w.A_log.float().exp() * F.softplus(a.float() + w.dt_bias)
        before = state_ring[(pos - 1) % ref.STATE_RING]
        out, state = ref.recurrent_gated_delta_rule(
            q,
            k,
            v.view(1, 1, -1, c.linear_v_dim),
            g.view(1, 1, -1),
            b.sigmoid().view(1, 1, -1),
            torch.where(pos > 0, before, 0.0),
        )
        state_ring[pos % ref.STATE_RING] = state
        y.copy_(out.flatten())


class GdnBack(TorchStage):
    def __call__(self, w, y, z, out):
        c = self.config
        normed = ref.gated_rms_norm(
            y.view(-1, c.linear_v_dim),
            z.view(-1, c.linear_v_dim),
            w.norm,
            c.rms_eps,
            c.output_gate,
        )
        torch.mm(normed.view(1, -1), w.out.T, out=out[None])


class Moe(TorchStage):
    def __call__(self, w, x, out):
        out.copy_(fast.grouped_moe(self.config, w, x[None])[0])


class AttnFront(TorchStage):
    def __init__(self, config, *, device, max_len):
        super().__init__(config, device=device)
        self.group_ids = torch.arange(max_len // config.index_group, device=device)

    def __call__(self, w, x, k_cache, v_cache, index_k, index_groups, pos, q, gate, groups):
        c = self.config
        pos = pos.long()
        cos, sin = ref.rope_cos_sin(c, pos)
        query, raw_gate = F.linear(x[None], w.q).view(c.num_q_heads, 2 * c.head_dim).chunk(2, -1)
        q.copy_(ref.rope(ref.rms_norm(query, w.q_norm, c.rms_eps), cos, sin))
        gate.copy_(raw_gate.flatten())
        key = F.linear(x[None], w.k).view(c.num_kv_heads, 1, c.head_dim)
        k_cache[:, pos] = ref.rope(ref.rms_norm(key, w.k_norm, c.rms_eps), cos, sin)
        v_cache[:, pos] = F.linear(x[None], w.v).view_as(key)

        cache = SimpleNamespace(
            index_k=index_k[None], index_groups=index_groups[None], max_len=index_k.shape[0]
        )
        # The reference also pools the current partial group. Only publish completed groups;
        # an old row at the same group ID can exist after a rewind.
        current = pos // c.index_group
        previous = index_groups[current]
        selected = ref.indexer(c, w, cache, 0, x[None], pos, None, cos, sin)
        index_groups[current] = torch.where(
            (pos + 1) % c.index_group == 0, index_groups[current], previous
        )
        whole = selected.view(-1, c.index_group).all(dim=1)
        capacity = self.group_ids.numel()
        chosen = torch.where(whole, self.group_ids, capacity).sort().values[: groups.numel()]
        groups.fill_(-1)
        groups[: chosen.numel()].copy_(torch.where(chosen == capacity, -1, chosen))


class AttnBack(TorchStage):
    def __init__(self, config, *, device, max_len):
        super().__init__(config, device=device)
        self.positions = torch.arange(max_len, device=device)
        self.group_ids = self.positions // config.index_group
        # A sentinel group receives every -1 entry without clearing a valid group.
        self.picked = torch.empty(
            max_len // config.index_group + 1, device=device, dtype=torch.bool
        )

    def __call__(self, w, q, gate, k_cache, v_cache, groups, pos, out):
        self.picked.zero_().scatter_(
            0, torch.where(groups < 0, self.picked.numel() - 1, groups).long(), True
        )
        tail = (self.group_ids == (pos + 1) // self.config.index_group) & (self.positions <= pos)
        selected = self.picked[self.group_ids] | tail
        # The dense oracle requires finite padding; unused rows of the stage ABI need not be.
        k, v = (torch.where(selected[:, None], t, 0) for t in (k_cache, v_cache))
        y = ref.selected_attention(
            q[None, :, None], gate[None], k, v, selected[None], w.o, grouped=True
        )
        out.copy_(y[0])
