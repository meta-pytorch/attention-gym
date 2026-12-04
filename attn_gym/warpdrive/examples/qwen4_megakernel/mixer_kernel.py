"""One-token Qwen4 embedding and four-stream gated residuals.

Each RMS or gate reduction is one CTA per stream; ``red`` holds the eight warp partials,
written once, then read across a named barrier. The down projection rounds its 256 row dots
before SiLU(dot/4); the up projection feeds a per-feature weighted mean. Stream order makes
those stages visible without tags. The final mixer omits only the four inject dots.
"""

from types import SimpleNamespace

import cutlass
import torch
from cuda.bindings import driver as cuda
from cutlass import BFloat16, Float32, Int32, Int64, cute

from attn_gym.warpdrive import Local, NamedBarrier, SmemPlan, WarpSpecialized, WorkStream, role
from attn_gym.warpdrive.cache import compile_tvm_ffi, jit_cache, make_fake_compact_tensor
from attn_gym.warpdrive.examples.megakernel.constants import COMPUTE_THREADS, COMPUTE_WARPS
from attn_gym.warpdrive.examples.megakernel.regmath import bf16_round, cta_sum, red_layout
from attn_gym.warpdrive.examples.qwen4_megakernel.head_kernel import (
    RowGemv,
    RowKernel,
    compile_rows,
    row_stages,
)

STREAMS = 4


def check_streams(config) -> None:
    if (
        config.hc_count != STREAMS
        or config.hidden_size <= 0
        or config.hidden_size % COMPUTE_THREADS
    ):
        raise ValueError(
            f"expected {STREAMS} streams of width a positive multiple of {COMPUTE_THREADS}"
        )


def bf16(*shape):
    return make_fake_compact_tensor(BFloat16, shape, assumed_align=2)


class EmbedKernel(WarpSpecialized):
    def __init__(self, hidden: int):
        self.hidden = hidden
        self.work = WorkStream()

    def get_name(self):
        return f"qwen4_embed_h{self.hidden}"

    @role(warps=range(COMPUTE_WARPS), raw=True)
    @cute.jit
    def gather(self, p, me: Local):
        weight, token, h, tokens, pos, epochs = p.tensors
        _, (tile, _, _) = self.work.single_item()
        col = tile * COMPUTE_THREADS + me.tid
        word = token[0]
        x = weight[word, col]
        for s in cutlass.range_constexpr(STREAMS):
            h[s * self.hidden + col] = x
        # Embed runs before this step's halves, after all users of the previous generations.
        # One hidden column advances one phase slot; the runner enables this only if they fit.
        if (epochs.shape[0] > 1) & (col < epochs.shape[0]):
            epochs[col] = epochs[col] + epochs.shape[0]
        if col == 0:
            t = pos[0]
            if t >= 0:
                tokens[t] = word

    @cute.kernel
    def kernel(self, tensors, bound):
        self.begin_roles(work=bound)
        self.run_roles(SimpleNamespace(tensors=tensors))

    @cute.jit
    def __call__(self, weight: cute.Tensor, token: cute.Tensor, h: cute.Tensor,
                 tokens: cute.Tensor, pos: cute.Tensor, epochs: cute.Tensor, stream: cuda.CUstream):  # fmt: skip
        bound = self.work.bind((self.hidden // COMPUTE_THREADS, 1, 1))
        self.kernel.set_name_prefix(self.get_name())
        self.kernel((weight, token, h, tokens, pos, epochs), bound).launch(
            **self.launch_config(bound), stream=stream
        )


@jit_cache
def compile_embed(op: EmbedKernel):
    return compile_tvm_ffi(
        op,
        bf16(cute.sym_int(), op.hidden),
        make_fake_compact_tensor(Int64, (1,), assumed_align=8),
        bf16(STREAMS * op.hidden),
        make_fake_compact_tensor(Int64, (cute.sym_int(),), assumed_align=8),
        make_fake_compact_tensor(Int32, (1,), assumed_align=4),
        make_fake_compact_tensor(Int32, (cute.sym_int(),), assumed_align=4),
    )


class Embed:
    """Gather one token; ``step`` also records the token for subsequent PLE layers."""

    def __init__(self, config, *, device="cuda", checked=False):
        check_streams(config)
        self.op = EmbedKernel.get_or_build(config.hidden_size, checked=checked)
        self.skip_history = torch.full((1,), -1, dtype=torch.int32, device=device)

        self.epochs = self.skip_history  # one word disables step-owned generations

    def kernels(self) -> list[tuple]:
        return [(compile_embed, self.op)]

    def __call__(self, embed, token, h) -> None:
        self.step(embed, token, h, token, self.skip_history)

    def step(self, embed, token, h, tokens, pos) -> None:
        compile_embed(self.op)(embed, token, h, tokens, pos, self.epochs)


class StreamReduction(WarpSpecialized):
    """One cooperative reduction per stream: group RMS (eps supplied) or an inject weight."""

    def __init__(self, width: int, eps: float | None):
        self.width, self.eps = width, eps
        self.work = WorkStream()
        self.csync = NamedBarrier(threads=COMPUTE_THREADS)
        self.smem_plan = SmemPlan()
        self.smem_plan.buffer("red", Float32)

    def get_name(self):
        kind = "gate" if self.eps is None else "rms"
        return f"qwen4_hc_{kind}_k{self.width}"

    @role(warps=range(COMPUTE_WARPS), raw=True)
    @cute.jit
    def reduce(self, p, me: Local):
        x, weight, out = p.tensors
        _, (s, _, _) = self.work.single_item()
        total = Float32(0.0)
        for r in cutlass.range_constexpr(self.width // COMPUTE_THREADS):
            k = r * COMPUTE_THREADS + me.tid
            if cutlass.const_expr(self.eps is None):
                total += Float32(x[k]) * Float32(weight[s, k])
            else:
                v = Float32(x[s * self.width + k])
                total += v * v
        total = cta_sum(p.red, self.csync, (total,), 0, me.warp, me.lane)[0]
        if cutlass.const_expr(self.eps is None):
            if me.tid == 0:
                z = bf16_round(total) / STREAMS
                out[s] = BFloat16(2.0 * bf16_round(1.0 / (1.0 + cute.math.exp(-z))))
        else:
            inv = cute.math.rsqrt(total / self.width + self.eps)
            for r in cutlass.range_constexpr(self.width // COMPUTE_THREADS):
                i = s * self.width + r * COMPUTE_THREADS + me.tid
                out[i] = BFloat16((Float32(x[i]) * inv) * (1.0 + Float32(weight[i])))

    @cute.kernel
    def kernel(self, tensors, bound):
        self.begin_roles(work=bound, layouts={"red": red_layout(1)})
        self.run_roles(SimpleNamespace(tensors=tensors, red=self.buffer("red")))

    @cute.jit
    def __call__(
        self, x: cute.Tensor, weight: cute.Tensor, out: cute.Tensor, stream: cuda.CUstream
    ):
        bound = self.work.bind((STREAMS, 1, 1))
        self.kernel.set_name_prefix(self.get_name())
        self.kernel((x, weight, out), bound).launch(**self.launch_config(bound), stream=stream)


@jit_cache
def compile_reduction(op: StreamReduction):
    if op.eps is None:
        args = bf16(op.width), bf16(STREAMS, op.width), bf16(STREAMS)
    else:
        args = tuple(bf16(STREAMS * op.width) for _ in range(3))
    return compile_tvm_ffi(op, *args)


class MixerDown(RowKernel):
    """The low-rank projection with HF's BF16 preactivation and SiLU boundaries."""

    def get_name(self):
        return f"qwen4_hc_down_k{self.cols}_s{self.w.n}"

    @cute.jit
    def finish(self, value):
        z = bf16_round(bf16_round(value) / STREAMS)
        return BFloat16(z / (1.0 + cute.math.exp(-z)))


class StreamMix(WarpSpecialized):
    """Collapse four normalized streams with sigmoid weights, or add one weighted block output."""

    def __init__(self, hidden: int, *, inject: bool):
        self.hidden, self.inject = hidden, inject
        self.work = WorkStream()

    def get_name(self):
        kind = "inject" if self.inject else "mean"
        return f"qwen4_hc_{kind}_h{self.hidden}"

    @role(warps=range(COMPUTE_WARPS), raw=True)
    @cute.jit
    def mix(self, p, me: Local):
        h, values, out, inject = p.tensors
        _, (tile, _, _) = self.work.single_item()
        col = tile * COMPUTE_THREADS + me.tid
        if cutlass.const_expr(self.inject):
            for s in cutlass.range_constexpr(STREAMS):
                i = s * self.hidden + col
                delta = bf16_round(Float32(values[col]) * Float32(inject[s]))
                out[i] = BFloat16(Float32(h[i]) + delta)
        else:
            total = Float32(0.0)
            for s in cutlass.range_constexpr(STREAMS):
                i = s * self.hidden + col
                gate = bf16_round(1.0 / (1.0 + cute.math.exp(-Float32(values[i]))))
                total += bf16_round(gate * Float32(h[i]))
            out[col] = BFloat16(total / STREAMS)

    @cute.kernel
    def kernel(self, h, values, out, inject, bound):
        self.begin_roles(work=bound)
        self.run_roles(SimpleNamespace(tensors=(h, values, out, inject)))

    @cute.jit
    def __call__(self, h: cute.Tensor, values: cute.Tensor, out: cute.Tensor,
                 inject: cute.Tensor | None, stream: cuda.CUstream):  # fmt: skip
        bound = self.work.bind((self.hidden // COMPUTE_THREADS, 1, 1))
        self.kernel.set_name_prefix(self.get_name())
        self.kernel(h, values, out, inject, bound).launch(
            **self.launch_config(bound), stream=stream
        )


@jit_cache
def compile_mix(op: StreamMix):
    h, hc = op.hidden, STREAMS * op.hidden
    args = (
        (bf16(hc), bf16(h), bf16(hc), bf16(STREAMS))
        if op.inject
        else (bf16(hc), bf16(hc), bf16(h), None)
    )
    return compile_tvm_ffi(op, *args)


class Mixer:
    """Scratch for a single decoder's stream-ordered HC stages, reused across all its layers."""

    def __init__(self, config, *, device="cuda", checked=False):
        check_streams(config)
        h, hc, rank = config.hidden_size, config.hc_size, config.hc_lowrank
        self.rms = StreamReduction.get_or_build(h, config.rms_eps, checked=checked)
        self.gates = StreamReduction.get_or_build(hc, None, checked=checked)
        self.down = MixerDown.get_or_build(
            hc, row_stages(hc, device), False, checked=checked, alias_check="strict"
        )
        self.up = RowGemv(rank, device=device, checked=checked)
        self.mean = StreamMix.get_or_build(h, inject=False, checked=checked)
        self.add = StreamMix.get_or_build(h, inject=True, checked=checked)
        self.normed = torch.empty(hc, device=device, dtype=torch.bfloat16)
        self.down_act = self.normed.new_empty(rank)
        self.up_logits = self.normed.new_empty(hc)

    def kernels(self, *, inject: bool = True) -> list[tuple]:
        calls = [
            (compile_reduction, self.rms),
            (compile_rows, self.down),
            *self.up.kernels(),
            (compile_mix, self.mean),
        ]
        if inject:
            calls.extend(((compile_reduction, self.gates), (compile_mix, self.add)))
        return calls

    def pre(self, hc, h, mixed, inject) -> None:
        compile_reduction(self.rms)(h, hc.norm, self.normed)
        compile_rows(self.down)(hc.down, self.normed, self.down_act)
        self.up(hc.up, self.down_act, self.up_logits)
        compile_mix(self.mean)(self.normed, self.up_logits, mixed, None)
        if inject is not None:
            compile_reduction(self.gates)(self.normed, hc.inject, inject)

    def inject(self, h_in, out, inject, h_out) -> None:
        compile_mix(self.add)(h_in, out, h_out, inject)
