"""Host-side contracts of the Inkling 2 Mini megakernel that need no GPU: the PyTorch paths
import without CuTeDSL, the kernels' compile keys hash no Inkling host module, and the runners
reject shapes the kernels cannot run before anything launches."""

import dataclasses
import json
import subprocess
import sys
from collections import Counter, deque
from pathlib import Path
from types import SimpleNamespace

import pytest

from attn_gym.warpdrive.cache._key import module_closure
from attn_gym.warpdrive.examples.inkling_megakernel import ref

CONFIG = ref.InklingConfig()


def test_declared_unembed_preserves_close_logits(tmp_path):
    """The FP32 target projection separates logits that round to the same BF16 value."""
    import torch

    from attn_gym.warpdrive.examples.inkling_megakernel.act_quant import declared_precision

    group = {"tensors": ["model.llm.unembed.weight"], "fwd_output_dtype": "float32"}
    metadata = tmp_path / "hf_quant_config.json"
    hidden = torch.ones(1, 2, dtype=torch.bfloat16)
    matrix = torch.tensor([[1, 0], [1, 2**-10]], dtype=torch.bfloat16)
    for explicit, winner in ((False, 0), (True, 1)):
        if explicit:
            metadata.write_text(json.dumps({"model": {"parameter_groups": [group]}}))
        _, fp32_lm_head = declared_precision(tmp_path, quantize_experts=False)
        config = dataclasses.replace(CONFIG, fp32_lm_head=fp32_lm_head)
        weights = SimpleNamespace(lm_head=matrix, config=config)
        assert ref.logits_of(weights, hidden).argmax().item() == winner


@pytest.mark.parametrize("ctas", [132, 152])
@pytest.mark.parametrize("tokens", [4, 8])
@pytest.mark.parametrize("messages", [False, True], ids=["plain", "gated"])
@pytest.mark.parametrize("full", [False, True], ids=["sliding", "full"])
def test_block_visit_attention_table_can_drain(ctas, tokens, messages, full):
    """Preserve every tile and never strand its producer behind a waiting consumer."""
    pytest.importorskip("cutlass.cute")
    from attn_gym.warpdrive.examples.inkling_megakernel.attn_half import ATTN, OPROJ, QKV
    from attn_gym.warpdrive.examples.inkling_megakernel.megakernel import (
        build_visit_table,
        visit_kernel_for,
    )

    op = visit_kernel_for(
        CONFIG, full, messages, "nvfp4", tokens=tokens, tcgen05=True, max_ctas=ctas
    )
    table = build_visit_table(op, ctas).tolist()
    packets = Counter()
    for c in range(ctas):
        work = [r[:3] for r in table[c::ctas] if r[0] in (QKV, ATTN, OPROJ)]
        packets.update(map(tuple, work))
        kinds = [r[0] for r in work]
        # A merge cannot wait for a GATE still queued locally, and ATTN/OPROJ reuse the
        # projection input buffer.
        assert kinds == sorted(kinds)
        if ctas >= op.kv_heads * op.splits:
            assert kinds.count(ATTN) <= 1  # Distributed merge polls other CTAs' splits.
        reducers = [s == op.o_splits - 1 for k, _, s in work if k == OPROJ]
        assert reducers == sorted(reducers)  # All O partial producers can run before reducers.
    assert packets == Counter(map(tuple, op.attention_rows()))
    if tokens == 8 and ctas == op.kv_heads * (op.splits + 1):
        # The measured T=8 placement is active: split-free CTAs hold each O tile 0 alone.
        free = [c for c in range(ctas) if not any(r[0] == ATTN for r in table[c::ctas])]
        assert len(free) == op.kv_heads
        for c in free[: op.o_splits]:
            assert [r[1] for r in table[c::ctas] if r[0] == OPROJ] == [0]


@pytest.mark.parametrize(
    "hidden,heads,kv_heads,intermediate,splits",
    [(2304, 24, 8, 9216, 3), (256, 2, 1, 1024, 1)],
    ids=["checkpoint", "fewer-gateup-items-than-ctas"],
)
def test_draft_prefetch_schedule_keeps_epoch_live(hidden, heads, kv_heads, intermediate, splits):
    pytest.importorskip("cutlass.cute")
    from attn_gym.warpdrive.examples.inkling_megakernel import draft_backbone_kernel as bb

    op = bb.DraftBackboneKernel(
        hidden=hidden, layers=3, q_heads=heads, kv_heads=kv_heads, intermediate=intermediate,
        rms_eps=1e-6, local=(0, 2), window=1024, qkv_splits=splits,
    )  # fmt: skip
    covered = [[] for _ in range(op.layers)]
    for rows in op.lists(152):
        for j, (kind, layer, span) in enumerate(rows):
            if kind != bb.PREFETCH:
                continue
            later = [item for item, which, _ in rows[j + 1 :] if which == layer]
            # The compute role cannot advance this CTA's epoch before the load warp polls it.
            assert bb.GATEUP in later
            assert not {bb.ATTN, bb.OPROJ} & {item for item, which, _ in rows if which == layer}
            lo, hi = span >> bb.UNIT_BITS, span & ((1 << bb.UNIT_BITS) - 1)
            covered[layer].extend(range(lo, hi))
    for layer, tiles in enumerate(covered):
        expected = intermediate // 16
        if layer + 1 < op.layers:
            expected += op.qkv_rows // bb.ROWS
        assert sorted(tiles) == list(range(expected))


def test_pytorch_paths_import_without_cutedsl():
    """The oracle, the quantized-expert loader, the torch drafter and speculative step, and the
    chat's PyTorch backends import no CuTeDSL: with ``cutlass`` blocked, importing them
    succeeds."""
    probe = (
        "import sys\n"
        "sys.modules['cutlass'] = None\n"
        "from attn_gym.warpdrive.examples.inkling_megakernel import (\n"
        "    dspark, fast, quant, ref, spec\n"
        ")\n"
        "from attn_gym.warpdrive.examples.megakernel import formats\n"
        "from attn_gym.warpdrive.examples.megakernel.spec import SpecStep\n"
        "from attn_gym.warpdrive.examples.inkling_megakernel.chat import reply_parts\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", probe], check=False, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr


def test_kernels_compile_from_kernel_modules_only():
    """The compile keys of the Inkling launches hash no Inkling host module: editing the
    oracle, the quantized-expert loader, the host runners, the drafters and speculative step,
    the benches or the chat recompiles nothing (``test_warpdrive_megakernel_package`` checks they
    hash no other model either)."""
    package = Path(ref.__file__).parent
    host = {"ref", "act_quant", "quant", "megakernel", "fast", "bench", "chat"}
    host |= {"dspark", "spec", "draft", "draft_bench"}
    host = {package / f"{name}.py" for name in host}
    kernels = (
        "visit_kernel",
        "msg_kernel",
        "head_kernel",
        "multi_kernel",
        "multi_tc_kernel",
        "dynamic_moe",
    )
    drafts = ("draft_common", "draft_ctx_kernel", "draft_backbone_kernel", "draft_head_kernel")
    for kernel in kernels + drafts:
        assert not host & set(module_closure(package / f"{kernel}.py")), kernel
    # Nor does the visit launch hash the multi-token GEMVs, which only its block form runs.
    multi_gemv = package.parent / "megakernel" / "multi_gemv.py"
    assert multi_gemv not in module_closure(package / "visit_kernel.py")


@pytest.mark.parametrize(
    "change,match",
    [
        # Routing reads 3 logits per lane: odd lanes would issue misaligned vector loads.
        ({"num_experts": 96}, "routing reads"),
        ({"num_experts": 2048}, "at most 1024 experts"),
        # An o_proj split merges 8 heads x 128 = 1024 elements into a 768-element input row.
        ({"hidden_size": 768, "num_q_heads": 32, "moe_intermediate_size": 512,
          "rel_extent": 512, "sliding_window": 512}, r"hidden-size \(768\) input row"),
    ],
)  # fmt: skip
def test_unsupported_geometry_is_rejected(change, match):
    """Shapes the kernels cannot run are rejected when a runner builds its kernels, for both
    layer kinds, before anything launches."""
    pytest.importorskip("cutlass.cute")
    from attn_gym.warpdrive.examples.inkling_megakernel.megakernel import visit_kernel_for

    config = dataclasses.replace(CONFIG, **change)
    for full in (False, True):
        with pytest.raises(ValueError, match=match):
            visit_kernel_for(config, full)


@pytest.mark.parametrize(
    "change,match",
    [
        # The union counts one expert per compute thread (256), and routing packs a lane's
        # chosen experts below its slot's bit 8.
        ({"num_experts": 512}, "at most 256 experts"),
        # Rows 0 and 7 of a block are 7 positions apart: outside a 4-key window and bias extent.
        ({"sliding_window": 4, "rel_extent": 4}, "window and relative-bias extent"),
    ],
)  # fmt: skip
def test_unsupported_block_geometry_is_rejected(change, match):
    """Shapes the one-token kernels run but an 8-token block cannot are rejected when a
    runner builds the multi-token kernels, for both layer kinds, before anything launches."""
    pytest.importorskip("cutlass.cute")
    from attn_gym.warpdrive.examples.inkling_megakernel.megakernel import visit_kernel_for

    config = dataclasses.replace(CONFIG, **change)
    for full in (False, True):
        visit_kernel_for(config, full)
        with pytest.raises(ValueError, match=match):
            visit_kernel_for(config, full, tokens=8)


def test_verify_block_fits_gb10_shared_memory():
    pytest.importorskip("cutlass.cute")
    from attn_gym.warpdrive.examples.inkling_megakernel.megakernel import visit_kernel_for
    from attn_gym.warpdrive.examples.megakernel.formats import NVFP4

    # A full, gated NVFP4 visit has three input streams and the largest scale tables.
    kwargs = {"full": True, "messages": True, "experts_format": NVFP4, "smem_bytes": 99 * 1024}
    visit_kernel_for(CONFIG, tokens=4, **kwargs)
    with pytest.raises(ValueError, match="shared memory"):
        visit_kernel_for(CONFIG, tokens=8, **kwargs)


@pytest.mark.parametrize("tokens", [1, 3])
def test_decoder_rejects_unsupported_block_sizes(tokens):
    """The block step runs the tested blocks of 2, 4 and 8 tokens; a one-token block would
    take the block path's shapes for a one-token launch. Rejected before any weight is read."""
    pytest.importorskip("cutlass.cute")
    from attn_gym.warpdrive.examples.inkling_megakernel.megakernel import InklingDecoder

    with pytest.raises(ValueError, match=r"block_tokens must be one of \(2, 4, 8\)"):
        InklingDecoder(SimpleNamespace(config=CONFIG), block_tokens=tokens)


@pytest.mark.parametrize(
    "change,match",
    [
        # The reduced decoder tests' eight layers: 16 visits.
        ({"num_layers": 8, "full_layers": (1, 3, 5, 7), "block_layers": 2, "loop_start": 2,
          "loop_end": 6}, "more than 16 visits"),
        # A core of layers 5-22 restarts its second and third passes at visits 23 and 41.
        ({"loop_start": 5, "loop_end": 23}, "must not restart a core pass"),
    ],
)  # fmt: skip
def test_block_features_need_the_drafter_visits(change, match):
    """``decode_block``'s features read the inputs of visits 5, 23 and 41 as the previous
    visits' outputs: model shapes without those visits, or restarting a pass at one, are
    rejected (the decoder itself takes them; ``decode_block`` checks before launching)."""
    pytest.importorskip("cutlass.cute")
    from attn_gym.warpdrive.examples.inkling_megakernel.megakernel import check_feature_visits

    check_feature_visits(CONFIG)
    with pytest.raises(ValueError, match=match):
        check_feature_visits(dataclasses.replace(CONFIG, **change))


@pytest.mark.parametrize(
    "geometry,launch",
    [
        ({"hidden_size": 3840, "moe_intermediate_size": 2048}, {"full": True}),
        ({"experts_per_token": 4, "moe_intermediate_size": 1024}, {"full": True}),
        ({}, {"full": False, "smem_bytes": 64 * 1024}),
    ],
    ids=["576-tmem-columns", "fewer-gateup-tiles-than-ctas", "insufficient-native-smem"],
)
def test_native_expert_resource_fallback(geometry, launch):
    pytest.importorskip("cutlass.cute")
    from attn_gym.warpdrive.examples.inkling_megakernel.megakernel import (
        mlp_lists_tokens,
        visit_kernel_for,
    )
    from attn_gym.warpdrive.examples.inkling_megakernel.multi_kernel import (
        InklingMultiQuantVisitKernel,
    )
    from attn_gym.warpdrive.examples.megakernel.formats import NVFP4

    op = visit_kernel_for(
        dataclasses.replace(CONFIG, **geometry), messages=True, experts_format=NVFP4, tokens=2,
        tcgen05=True, max_ctas=148, **launch,
    )  # fmt: skip
    assert isinstance(op, InklingMultiQuantVisitKernel)
    assert len(mlp_lists_tokens(op, 148)) == 148


def test_static_native_spans_cover_underfilled_grid():
    """Even a CTA with no GATEUP tiles needs its span marker to join the union barrier."""
    pytest.importorskip("cutlass.cute")
    from attn_gym.warpdrive.examples.inkling_megakernel.megakernel import (
        mlp_lists_tokens,
        visit_kernel_for,
    )
    from attn_gym.warpdrive.examples.inkling_megakernel.mlp_half import DOWN, GATEUP
    from attn_gym.warpdrive.examples.megakernel.formats import MXFP8

    config = dataclasses.replace(CONFIG, experts_per_token=1, moe_intermediate_size=128)
    ctas = 148
    op = visit_kernel_for(config, False, False, MXFP8, MXFP8, 8, tcgen05=True, max_ctas=ctas)
    table = mlp_lists_tokens(op, ctas)
    for kind, tiles in (
        (GATEUP, 2 * config.moe_intermediate_size // 128),
        (DOWN, config.hidden_size // 128),
    ):
        starts = []
        for rows in table:
            [(start, slot)] = [(a, b) for opcode, a, b in rows if opcode == kind]
            assert slot == 0
            starts.append(start)
        for live_slots in (1, 3, 8):
            stop = live_slots * tiles
            visits = [flat for start in starts for flat in range(start, stop, ctas)]
            assert sorted(visits) == list(range(stop))
            assert any(start >= stop for start in starts)


@pytest.mark.parametrize("tokens,ctas,error", [(4, 148, "gate/up"), (8, 31, "router tiles")])
def test_dispatch_rejects_unbuildable_grid(tokens, ctas, error):
    pytest.importorskip("cutlass.cute")
    from attn_gym.warpdrive.examples.inkling_megakernel.megakernel import visit_kernel_for
    from attn_gym.warpdrive.examples.megakernel.formats import NVFP4

    config = dataclasses.replace(CONFIG, experts_per_token=1, moe_intermediate_size=128)
    with pytest.raises(ValueError, match=error):
        visit_kernel_for(config, False, False, NVFP4, NVFP4, tokens, tcgen05=True, max_ctas=ctas)


@pytest.mark.parametrize("weight", ["forget", "gain"])
def test_message_gate_weights_must_be_bf16_exact(weight):
    pytest.importorskip("cutlass.cute")
    import torch

    from attn_gym.warpdrive.examples.inkling_megakernel.megakernel import MessageGates

    gate = SimpleNamespace(
        down=torch.zeros(64, 16, dtype=torch.bfloat16),
        forget=torch.zeros(8, 64),
        gain=torch.zeros(8, 64),
    )
    getattr(gate, weight)[0, 0] = 1.0001
    with pytest.raises(ValueError, match=r"message gate F/G.*not exactly representable in bf16"):
        MessageGates((SimpleNamespace(gates=[gate] * 4),), torch.zeros(1, 4, 8))


@pytest.mark.parametrize(
    ("arch", "cutedsl", "native"),
    [("sm_100a", "4.6.2", True), ("sm_103a", "4.7", True), ("sm_107a", "4.7", False),
     ("sm_107a", "4.8rc1", True), ("sm_101a", "4.8", False), ("sm_121a", "4.8", False)],
)  # fmt: skip
def test_native_target_support(monkeypatch, arch, cutedsl, native):
    pytest.importorskip("cutlass.cute")
    from packaging.version import Version

    from attn_gym.warpdrive import compat
    from attn_gym.warpdrive.examples.inkling_megakernel import megakernel

    monkeypatch.setattr(compat, "CUTEDSL_VERSION", Version(cutedsl))
    assert megakernel.supports_tcgen05(arch) is native


@pytest.fixture
def host_inkling_weights(monkeypatch):
    """Small verifier and drafter weights and CPU-backed storage for the serving runners."""
    pytest.importorskip("cutlass.cute")
    import torch
    from test_warpdrive_inkling_megakernel_visit import random_core_layer
    from torch.overrides import TorchFunctionMode

    from attn_gym.warpdrive.examples.inkling_megakernel import chat, dspark
    from attn_gym.warpdrive.scheduling import WorkStream

    config = ref.InklingConfig(
        hidden_size=768, num_q_heads=8, num_kv_heads=4, d_rel=16, rel_extent=64,
        sliding_window=64, num_experts=32, experts_per_token=1, moe_intermediate_size=192,
        vocab_size=32, num_layers=4, full_layers=(), block_layers=1, loop_start=2, loop_end=4,
        num_passes=23,  # 48 visits including the drafter's three taps, none at a pass restart
    )  # fmt: skip
    h = config.hidden_size

    def bf16(*shape):
        return torch.zeros(shape, dtype=torch.bfloat16)

    core_layer = random_core_layer(config, 1, seed=0, device="cpu")
    layer = dataclasses.replace(core_layer, attn_query=None)
    weights = ref.InklingWeights(
        embed=bf16(config.vocab_size, h), embed_norm=bf16(h), final_norm=bf16(h),
        final_query=torch.zeros(h), lm_head=bf16(config.vocab_size, h),
        message_queries=torch.zeros(config.loop_layers, 4, h),
        layers=(layer, core_layer, core_layer, core_layer), config=config,
    )  # fmt: skip
    cache = ref.InklingCache.empty(config, 64, device="cpu")

    class HostStorage(TorchFunctionMode):
        """Exercise the serving backend's default device='cuda' with real, CPU-backed buffers."""

        def __torch_function__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            if str(kwargs.get("device")).startswith("cuda"):
                kwargs = {**kwargs, "device": "cpu"}
            if func is torch.Tensor.cuda:
                return args[0]
            if (
                func is torch.Tensor.to
                and len(args) > 1
                and isinstance(args[1], torch.device)
                and args[1].type == "cuda"
            ):
                args = (args[0], torch.device("cpu"), *args[2:])
            return func(*args, **kwargs)

    with HostStorage():
        draft_weights = dspark.random_weights(
            dspark.DSparkConfig(
                hidden_size=h,
                num_layers=1,
                num_q_heads=6,
                num_kv_heads=2,
                intermediate_size=1024,
                local_layers=(),
            ),
            config.vocab_size,
            config.vocab_size,
        )
    monkeypatch.setattr(chat, "load_dspark_weights", lambda *args: draft_weights)
    monkeypatch.setattr(torch, "compile", lambda fn, **kwargs: fn)  # acceptance is host-side here
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda device: SimpleNamespace(
            multi_processor_count=24, shared_memory_per_block_optin=99 * 1024
        ),
    )
    monkeypatch.setattr(
        WorkStream,
        "launch_args",
        lambda self, device: (torch.zeros(4, dtype=torch.int32), 24),
    )
    with HostStorage():
        yield weights, cache, draft_weights


@pytest.mark.parametrize("speculative", [False, True], ids=["one-token", "speculative"])
def test_chat_backend_retires_all_launch_epochs(host_inkling_weights, monkeypatch, speculative):
    import torch

    from attn_gym.warpdrive.examples.inkling_megakernel import chat

    weights, cache, _ = host_inkling_weights
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (10, 0))
    if speculative:
        backend = chat.MegakernelSpec(weights, cache, Path(), tokens_per_step=2)
        visits = backend.target.decoder.block_runners.visit
        drafter = backend.drafter
        launches = [drafter.backbone, drafter.head, drafter.ctx]
    else:
        backend = chat.Megakernel(weights, cache, Path())
        visits = backend.decoder.token_runners.visit
        launches = []
    launches.extend(visits.launches.values())
    buffers = [buf for launch in set(launches) for buf in (launch.scratch, launch.state)]
    for buf in buffers:
        buf.fill_(-1)
    backend.reserve_steps((2**32 - 1) // weights.config.num_visits)
    backend.reserve_steps(1)
    assert all(not buf.any() for buf in buffers)


def test_speculative_decode_compiles_for_each_requested_device(
    host_inkling_weights, monkeypatch, traced_compiles
):
    """Precompile and launch the verifier and drafter on a host whose GPU 1 differs from GPU 0."""
    import torch

    from attn_gym.warpdrive.cache.target import CompileTarget, compile_target_scope
    from attn_gym.warpdrive.examples.inkling_megakernel import (
        chat,
        draft,
        draft_common,
        head_kernel,
        megakernel,
        msg_kernel,
        visit_kernel,
    )

    weights, cache, draft_weights = host_inkling_weights
    capabilities = [(10, 0), (12, 1)]
    current = 0

    def capability(device):
        index = torch.device(device).index
        return capabilities[current if index is None else index]

    monkeypatch.setattr(torch.cuda, "get_device_capability", capability)
    compiled, launched = [], set()

    def compile_tvm_ffi(op, *args, gpu_arch="sm_100a", **kwargs):
        binary = (op, gpu_arch)  # absent an override the compiler targets ordinal 0
        compiled.append(binary)
        return lambda *args: launched.add(binary)

    for module in (visit_kernel, head_kernel, msg_kernel, draft_common):
        monkeypatch.setattr(module, "compile_tvm_ffi", compile_tvm_ffi)
    compilers = set()
    try:
        with compile_target_scope(CompileTarget("sm_100a")):
            for current, arch in enumerate(("sm_100a", "sm_121a")):
                backend = chat.MegakernelSpec(weights, cache, Path(), tokens_per_step=2)
                decoder = backend.target.decoder
                calls = [*decoder.kernels(), *backend.kernels()]
                for fn, *args in calls:
                    if fn not in compilers:
                        fn.cache_clear()
                        compilers.add(fn)
                    fn(*args)
                expected = {(call[1], arch) for call in calls}
                assert set(compiled) == expected
                compiled.clear()
                token = torch.zeros(1, dtype=torch.long)
                pos = torch.zeros(1, dtype=torch.int32)
                decoder(token, pos, cache)
                backend.decode(token, pos, torch.zeros(3, dtype=torch.long))
                assert not compiled  # every launch found its precompiled binary
                assert launched == expected
                launched.clear()

            # Direct runners can also name the non-current device. They must use its cached
            # binaries, not ordinal 0's, even though the ambient target and device now agree.
            current = 0
            decoder = megakernel.InklingDecoder(weights, device="cuda:1")
            drafter = draft.DSparkMegakernel(draft_weights, 128, num_drafts=1, device="cuda:1")
            decoder(token, pos, cache)
            features = weights.embed.new_zeros(
                (1, len(draft_weights.config.target_visits), weights.config.hidden_size)
            )
            drafter.draft(token, pos, features, pos)
            assert not compiled
            assert launched == {(c[1], "sm_121a") for c in decoder.kernels() + drafter.kernels()}
    finally:
        for fn in compilers:
            fn.cache_clear()


def test_unknown_device_target_is_rejected(monkeypatch):
    """The register-dequantized kernel is also CuTeDSL: it needs a compilable device target."""
    pytest.importorskip("cutlass.cute")
    import torch

    from attn_gym.warpdrive.examples.megakernel.launch import device_gpu_arch

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (99, 9))
    with pytest.raises(ValueError, match=r"CuTeDSL .* cannot target sm_999a"):
        device_gpu_arch("cuda:1")


def test_tcgen05_selects_matching_quantized_block_formats():
    pytest.importorskip("cutlass.cute")
    from attn_gym.warpdrive.examples.inkling_megakernel.dynamic_moe import (
        InklingDynamicTcVisitKernel,
    )
    from attn_gym.warpdrive.examples.inkling_megakernel.megakernel import visit_kernel_for
    from attn_gym.warpdrive.examples.inkling_megakernel.multi_tc_kernel import (
        InklingMultiTcVisitKernel,
    )
    from attn_gym.warpdrive.examples.megakernel.formats import BF16, MXFP8, NVFP4

    for fmt, act, tokens, native_cls in (
        (NVFP4, NVFP4, 8, InklingDynamicTcVisitKernel),
        (NVFP4, NVFP4, 4, InklingMultiTcVisitKernel),
        (NVFP4, NVFP4, 2, InklingMultiTcVisitKernel),
        (MXFP8, MXFP8, 4, InklingMultiTcVisitKernel),
        (MXFP8, MXFP8, 8, InklingMultiTcVisitKernel),
        (NVFP4, NVFP4, 1, None),
        (BF16, NVFP4, 8, None),
        (NVFP4, MXFP8, 8, None),
    ):
        op = visit_kernel_for(CONFIG, False, False, fmt, act, tokens, tcgen05=True, max_ctas=148)
        if native_cls is None:
            assert not isinstance(op, InklingMultiTcVisitKernel)
        else:
            assert type(op) is native_cls


def test_dynamic_expert_queue_orders_phases_and_resets_between_visits(monkeypatch):
    """Emulate serially ordered atomics, not GPU timing. A visit must allocate every tile and
    real routed row exactly once and leave its successor's counter at zero."""
    cute = pytest.importorskip("cutlass.cute")
    from attn_gym.warpdrive.examples.inkling_megakernel.dynamic_moe import (
        ROW_QUANT,
        claim_ticket_offset,
    )
    from attn_gym.warpdrive.examples.inkling_megakernel.megakernel import (
        mlp_lists_tokens,
        visit_kernel_for,
    )
    from attn_gym.warpdrive.examples.inkling_megakernel.mlp_half import DOWN, GATEUP

    def add(ptr, value, **_):
        old = ptr[0]
        ptr[0] += int(value)
        return old

    def exchange(ptr, value, **_):
        ptr[0] = int(value)

    monkeypatch.setattr(cute.arch, "atomic_add", add)
    monkeypatch.setattr(cute.arch, "atomic_exch", exchange)
    # Unequal W13/W2 tile counts; an underfilled grid followed by several ticket waves.
    cfg = dataclasses.replace(CONFIG, experts_per_token=2, moe_intermediate_size=512)
    grid = 152
    op = visit_kernel_for(
        cfg, False, experts_format="nvfp4", tokens=8, tcgen05=True, max_ctas=grid
    )
    for rows in mlp_lists_tokens(op, grid):
        assert [row[0] for row in rows if row[0] in (GATEUP, DOWN)] == [GATEUP]
    counter = [0]
    for slots in (2, 11, 2):
        expected = [(GATEUP, s, t) for s in range(slots) for t in range(op.gate_tiles)]
        expected += [(ROW_QUANT, -1, q) for q in range(cfg.experts_per_token * 8)]
        expected += [(DOWN, s, t) for s in range(slots) for t in range(op.down_items_per_slot)]
        total = op.queue_size(slots)
        assert total == len(expected)
        # Execute the DSL functions' Python bodies with host integers and the two atomics above.
        decoded = [op.decode_ticket.__wrapped__(op, t, slots) for t in range(total)]
        assert [tuple(map(int, item)) for item in decoded] == expected
        # Interleave CTAs round-robin: only a CTA with a valid ticket makes another claim.
        pending = deque(range(grid))
        visited = set()
        while pending:
            flat = pending.popleft()
            if flat < total:
                assert flat not in visited
                visited.add(flat)
                offset = claim_ticket_offset.__wrapped__(counter, total)
                assert offset == len(visited) - 1  # One increment, even for terminal successors.
                assert grid + offset > flat
                pending.append(grid + offset)
        assert visited == set(range(total))
        assert counter == [0]


@pytest.mark.parametrize("fmt,block_columns,atoms", [("nvfp4", 16, 4), ("mxfp8", 32, 1)])
def test_native_scale_packing_preserves_checkpoint_bytes(fmt, block_columns, atoms):
    """Decode each CUTLASS 128x4 scale atom by logical expert, output row and K-block."""
    pytest.importorskip("cutlass.cute")
    import torch

    from attn_gym.warpdrive.examples.inkling_megakernel import quant
    from attn_gym.warpdrive.examples.inkling_megakernel.megakernel import repack_tc_scales

    experts, rows, columns = 2, 256, 384  # partial last NVFP4 stage; three whole MXFP8 stages
    source = quant.random_checkpoint_experts(fmt, experts, rows, columns, seed=1, device="cpu")
    packed = repack_tc_scales(quant.QuantExperts.from_checkpoint(*source))
    blocks = columns // block_columns
    stage = atoms * 4
    padding = -blocks % stage
    stages = (blocks + padding) // stage
    assert packed.shape == (experts * (rows // 128) * stages, atoms, 128)
    assert packed.dtype == torch.int32
    chunks = packed.view(torch.uint8).view(experts, rows // 128, stages, atoms, 128, 4)
    row = torch.arange(rows)[:, None]
    k = torch.arange(blocks + padding)
    # Within a 128x4 atom, rows (r, r+32, r+64, r+96) occupy adjacent words.
    word = 4 * (row % 32) + (row % 128) // 32
    decoded = chunks[:, row // 128, k // stage, k % stage // 4, word, k % 4]
    expected = torch.nn.functional.pad(source[1].view(torch.uint8), (0, padding))
    assert torch.equal(decoded, expected)


def test_negative_nvfp4_scale_disables_native_experts():
    pytest.importorskip("cutlass.cute")
    from attn_gym.warpdrive.examples.inkling_megakernel import quant
    from attn_gym.warpdrive.examples.inkling_megakernel.megakernel import native_expert_scales_fit
    from attn_gym.warpdrive.examples.megakernel.formats import NVFP4

    q = quant.QuantExperts.from_checkpoint(
        *quant.random_checkpoint_experts(NVFP4, 2, 256, 256, seed=1, device="cpu")
    )
    q.scale.bitwise_and_(0x7F)
    assert native_expert_scales_fit(q)
    q.scale.view(-1)[0] |= 0x80
    assert not native_expert_scales_fit(q)
