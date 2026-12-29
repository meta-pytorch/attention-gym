"""Pin liveness coverage of the shipped compile configurations across CuTeDSL versions."""

import importlib

import pytest
import torch

from attn_gym import warpdrive as wd
from attn_gym.sparse.indexer.impl import cute as indexer
from attn_gym.warpdrive import liveness

FOUND = "liveness: no deadlock found ("
CLUSTER = "liveness: unverified (cross-CTA placement)"
RAW = "liveness: unverified (raw barriers: "
COUNTS = "liveness: unverified (loop counts on "
EPOCHS = "liveness: unverified (unknown epoch correspondence on "
BRANCH = "liveness: unverified (runtime branch or unknown region: "
SCHEDULER = "liveness: unverified (scheduler channel "
BYTES = "liveness: unverified (TMA copies of "  # produce(bytes=) with a runtime count

# Import each example when its test runs: the FA4 group has optional dependencies.
PGEMM = ("persistent_gemm", "PersistentGemm", "compile_persistent_gemm")
FA4 = ("fa4_fwd", "FlashAttentionForward", "compile_fa4_fwd")
BWD = ("fa4_bwd", "FlashAttentionBackward", "compile_fa4_bwd")
BWD_2CTA = ("fa4_bwd", "FlashAttentionBackward2Cta", "compile_fa4_bwd")
DECODE = ("fa4_decode_swapab", "SwapABDecode", "compile_decode")
SHARED_DECODE = ("fa4_decode_swapab", "SharedKVDecode", "compile_decode")


def example(name: str, kernel: tuple[str, str, str], expected: str, **kwargs):
    return pytest.param(kernel, kwargs, expected, id=name)


@pytest.mark.parametrize(
    "kernel, kwargs, expected",
    [
        example("gemm_oneshot", ("gemm", "Gemm", "compile_gemm"), FOUND),
        example("pgemm_static_single", PGEMM, FOUND, schedule=wd.StaticPersistent(), tile_n=256),
        example(
            "pgemm_static_pair",
            PGEMM,
            CLUSTER,
            schedule=wd.StaticPersistent(),
            cluster=wd.CtaPair(),
            tile_n=256,
        ),
        example(
            "pgemm_clc_pair",
            PGEMM,
            CLUSTER,
            schedule=wd.ClusterLaunchControl(),
            cluster=wd.CtaPair(),
            tile_n=256,
        ),
        example("ex_pgemm_clc_single", PGEMM, SCHEDULER, schedule=wd.ClusterLaunchControl()),
        # Softmax fills n_blocks - 1 in its loop, correction takes n_blocks.
        example("fa4_single", FA4, COUNTS),
        example("fa4_clc_pair", FA4, CLUSTER, schedule=wd.ClusterLaunchControl(), cluster=wd.CtaPair()),
        example(
            "fa4_clc_pair_splitp",
            FA4,
            CLUSTER,
            schedule=wd.ClusterLaunchControl(),
            cluster=wd.CtaPair(),
            split_p=True,
        ),
        example("ex_fa4_static", FA4, COUNTS, schedule=wd.StaticPersistent()),
        example("ex_fa4_bwd", BWD, BRANCH),
        example("ex_fa4_bwd_causal", BWD, BRANCH, causal=True),
        example("ex_fa4_bwd_2cta", BWD_2CTA, CLUSTER, causal=False, roles=None),
        example("ex_fa4_decode", DECODE, EPOCHS, tile_hq=8),
        example("ex_decode_p2", DECODE, EPOCHS, tile_hq=8, p_stages=2),
        example("ex_decode_perseq", DECODE, EPOCHS, tile_hq=8, per_sequence=True),
        example("ex_decode_shared", SHARED_DECODE, EPOCHS, tile_hq=8),
        example("ex_decode_shared_tiny", SHARED_DECODE, EPOCHS, tile_hq=8, kv_stages=(1, 1)),
        example("ex_grouped_gemm", ("grouped_gemm", "GroupedGemm", "compile_grouped_gemm"), BYTES),
        example(
            "ex_qwen_megakernel",
            ("qwen_megakernel.core", "QwenDecodeMegakernel", "compile_megakernel"),
            BRANCH,
        ),
        example("ex_raw_interop", ("raw_interop", "RawInterop", "compile_raw_interop"), RAW),
    ],
)
def test_shipped_liveness_coverage(kernel, kwargs, expected):
    module, constructor, build = kernel
    if module.startswith("fa4"):
        pytest.importorskip("flash_attn.cute")
    mod = importlib.import_module(f"attn_gym.warpdrive.examples.{module}")
    op = getattr(mod, constructor)(**kwargs)
    getattr(mod, build).__wrapped__(op)
    liveness = [line.strip() for line in op.describe().splitlines() if "liveness:" in line]
    assert len(liveness) == 1 and liveness[0].startswith(expected), liveness


@pytest.mark.parametrize(
    "heads, head_dim", [(64, 128), (16, 64)], ids=["indexer_score_packed", "indexer_score_generic"]
)
def test_indexer_liveness_coverage(heads, head_dim, monkeypatch):
    # Unlike the examples, this compiler constructs its own kernel. Capture every verdict.
    reports = []
    report = liveness.report

    def capture(result, mode, kernel_name):
        report(result, mode, kernel_name)
        reports.append(result.line())

    monkeypatch.setattr(liveness, "report", capture)
    indexer._compile_scores.__wrapped__(torch.bfloat16, heads, head_dim, True, 1, False, True, False)
    assert reports and all(line.startswith(FOUND) for line in reports), reports
