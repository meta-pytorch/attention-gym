"""Shared pytest fixtures."""

import gc
import importlib
import importlib.util
import os
import sys
from collections import Counter
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

# Show measured values when shared test helpers' assertions fail.
pytest.register_assert_rewrite("attn_gym.testing")

# Both caches are read at import or CUDA-init time, so set them before any test module loads;
# subprocess tests inherit them. Explicit user settings win, except the TF32 override below.
# Cached CuTeDSL objects are finalized by the driver on load and memoized in its ComputeCache.
# One suite run writes ~1 GiB there; the smaller default limit evicts warm entries, and each
# xdist worker then re-finalizes them (up to ~30 s per GDN backward test).
os.environ.setdefault("CUDA_CACHE_MAXSIZE", str(4 << 30))
# FA4 otherwise recompiles every specialization in every process; its disk cache is keyed by
# the FA4 source fingerprint, so editing a flash-attention checkout still invalidates it.
os.environ.setdefault("FLASH_ATTENTION_CUTE_DSL_CACHE_ENABLED", "1")
# NGC PyTorch containers set TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1. Disable it so the FP32
# references used to check kernel results do not run in TF32.
os.environ["TORCH_ALLOW_TF32_CUBLAS_OVERRIDE"] = "0"

import torch

from attn_gym._backends.arch import SM100_KERNELS_REQUIREMENT, cuda_runs_sm100_kernels


def _configure_worker_parallelism(config: pytest.Config) -> None:
    if sys.platform != "linux" or not hasattr(config, "workerinput"):
        return
    workers = config.workerinput["workercount"]
    if workers <= 1:
        return
    cpu_budget = max(1, len(os.sched_getaffinity(0)) // workers)
    # Limit compiler parallelism per xdist worker unless explicitly overridden.
    os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", str(min(4, cpu_budget)))
    if "OMP_NUM_THREADS" in os.environ or "MKL_NUM_THREADS" in os.environ:
        return
    threads = min(torch.get_num_threads(), cpu_budget)
    # Propagate the budget to spawned ranks too, and handle plugins that imported torch early.
    os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = str(threads)
    torch.set_num_threads(threads)


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--force-int64-offsets",
        nargs="?",
        const="",
        default=None,
        metavar="SOURCE_PATH",
        help="Launch every Triton kernel's int64-offset specialization, so the address check "
        "that always runs also covers it; with SOURCE_PATH, check only kernels defined under "
        "it. See .agents/skills/widening-triton-offsets.",
    )


def pytest_configure(config: pytest.Config) -> None:
    """Configure worker budgets and reject imports from another checkout."""
    _configure_worker_parallelism(config)
    # Some tests drop CuTeDSL modules in reference cycles; freeing one during a CUDA-graph capture
    # invalidates the capture, so collect them before each capture starts.
    torch.compiler.config.force_cudagraph_gc = True
    forced = config.getoption("--force-int64-offsets")
    if forced and not (forced.startswith("attn_gym") and Path(forced).exists()):
        # `--force-int64-offsets test` would take the test path as SOURCE_PATH.
        raise pytest.UsageError(
            f"--force-int64-offsets got {forced!r}; SOURCE_PATH names an existing path under "
            "attn_gym/. Put test paths before the flag or write --force-int64-offsets=<path>."
        )
    import attn_gym

    package_root = Path(attn_gym.__file__).resolve().parent.parent
    repo_root = Path(__file__).resolve().parent.parent
    if package_root == repo_root or "site-packages" in package_root.parts:
        return
    raise pytest.UsageError(
        f"attn_gym imports from {package_root}, not this checkout {repo_root}. The active "
        "environment's editable install (or a `.venv` symlinked to another worktree) points at "
        "a sibling checkout; follow .agents/skills/worktree-env-setup/SKILL.md to create this "
        "worktree's own .venv."
    )


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Spread neighboring cases across the run, so workers don't wait on the same cold compile."""
    if hasattr(config, "workerinput"):
        stride = 4 * config.workerinput["workercount"]
        items[:] = [item for start in range(stride) for item in items[start::stride]]


@pytest.fixture(autouse=True)
def _seed_global_rng() -> None:
    """Make unseeded draws independent of which tests an xdist worker ran first.

    Otherwise adding, removing, or reparametrizing any test reshuffles other tests' data.
    """
    torch.manual_seed(0)


@pytest.fixture(autouse=True)
def _reset_shared_compile_wrapper() -> Iterator[None]:
    """Give each test its own recompile budget for compiled partials and op objects.

    `torch.compile` wraps callables without a Python frame in `wrap_inline`, whose `inner` code
    object is shared process-wide, so unrelated tests on one xdist worker otherwise exhaust its
    recompile limit together and fail depending on test distribution.
    """
    yield
    from torch._C._dynamo.eval_frame import reset_code
    from torch._dynamo.external_utils import wrap_inline

    reset_code(wrap_inline(len).__code__)


_DELTA = "attn_gym.linear._delta_rule.warpdrive"


@pytest.fixture(scope="session")
def audited_tma_channels() -> dict[str, set[str]]:
    """These loads fill fixed-size stages box by box; the checker cannot count all the bytes."""
    return {
        f"{_DELTA}.gdn_bprop.GdnBprop": {"k", "q", "v", "do", "state"},
        f"{_DELTA}.gdn_bprop_summary.GdnBpropSummary": {"k", "q", "dout", "tinv"},
        f"{_DELTA}.gdn_prefill.GdnPrefillCompute": {"kq", "v"},  # interleaved K/Q and V tiles
        f"{_DELTA}.gdn_prefill.GdnPrefillGmem": {"kq", "v", "tinv"},  # also loads inverse tiles
        f"{_DELTA}.gdn_recompute.GdnRecompute": {"k", "v", "tinv"},
        f"{_DELTA}.gdn_summary.GdnSummary": {"k", "tinv", "v"},  # one tiled load of each per chunk
        f"{_DELTA}.gdn_tinv.GdnTinv": {"k"},  # one interleaved K tile per member of the pair, including TMA zero fill
        f"{_DELTA}.kda_bprop.KdaBprop": {"raw", "do", "state"},
        f"{_DELTA}.kda_bprop_summary.KdaBpropSummary": {"raw", "dout"},  # Q/K/gate share raw; dO has its own stage
        f"{_DELTA}.kda_prefill.KdaPrefill": {"input_tiles"},
        f"{_DELTA}.kda_prefill.KdaLoadPairPrefill": {"input_tiles"},
        f"{_DELTA}.kda_prep.KdaPrep": {"raw"},  # Q, K and gate share one stage
        f"{_DELTA}.kda_prep_prefill.KdaPrepPrefill": {"raw", "rec"},
        f"{_DELTA}.kda_recompute.KdaRecompute": {"raw"},
        f"{_DELTA}.kda_summary.KdaSummary": {"raw"},  # K, gate, and optional V share one stage
        # Stages that load only what their item needs: ``produce(bytes=)`` with a runtime count.
        "attn_gym.sparse.indexer.impl.paged_score_warpdrive.PagedWarpdriveScore": {"k"},
        "attn_gym.sparse.indexer.impl.paged_score_mxfp8.PagedMXFP8Score": {"k"},
        "attn_gym.warpdrive.examples.grouped_gemm.GroupedGemm": {"ab"},
        "attn_gym.warpdrive.examples.persistent_gemm.PersistentGemm": {"ab"},
    }


@pytest.fixture(autouse=True)
def _check_real_kernel_reports(monkeypatch: pytest.MonkeyPatch, audited_tma_channels: dict[str, set[str]]) -> None:
    """Audit shipped kernels that trace or restore a report in this pytest process.

    The hook does not run in compiler workers or Python subprocesses launched by tests.
    Bundles that build kernels internally have no kernel argument to restore on a cache hit.
    test_wd_sync forces in-process traces of the GDN/KDA kernel and bundle matrix.
    """
    if importlib.util.find_spec("cutlass") is None:
        return
    # Import now: a backend loaded lazily inside the test would otherwise escape the patch.
    module = importlib.import_module("attn_gym.warpdrive.kernel")
    original = module.WarpSpecialized._report_trace

    def report(op):
        original(op)
        cls = type(op)
        if cls.__module__.startswith("attn_gym."):
            checks = op.checks()
            assert "missing fence" not in checks.fences.values(), op.describe()
            unverified = {name for name, channel in checks.channels.items() if channel.tma == "unverified"}
            kernel = f"{cls.__module__}.{cls.__qualname__}"
            unaudited = unverified.difference(audited_tma_channels.get(kernel, ()))
            assert not unaudited, f"{kernel}: unaudited TMA channels {sorted(unaudited)}\n{op.describe()}"

    monkeypatch.setattr(module.WarpSpecialized, "_report_trace", report)


@pytest.fixture(autouse=True)
def _checked_triton_addresses(request: pytest.FixtureRequest) -> Iterator[None]:
    """Fail a test that compiles an ``attn_gym`` Triton kernel with int32 address products,
    or launches one on a tensor larger than its ``bounded_launches`` block declares.

    ``--force-int64-offsets`` also makes every launch select its int64 specialization.
    """
    if importlib.util.find_spec("triton") is None:
        yield
        return
    import attn_gym
    from attn_gym.testing.triton_address_width import (
        checked_launch_bounds,
        forced_int64_offsets,
        linted_compiles,
    )

    forced = request.config.getoption("--force-int64-offsets")
    sources = forced or str(Path(attn_gym.__file__).parent)
    lint = forced_int64_offsets(sources) if forced is not None else linted_compiles(sources)
    with lint, checked_launch_bounds():
        yield


@pytest.fixture
def requires_blackwell() -> None:
    """Skip unless an SM100-family GPU (the warpdrive target) is present."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    if not cuda_runs_sm100_kernels():
        pytest.skip(f"warpdrive tests require {SM100_KERNELS_REQUIREMENT}")


@pytest.fixture
def native_paged_indexer_target(monkeypatch: pytest.MonkeyPatch) -> None:
    """Let paged scorer dispatch and compilation use the query device's native ISA."""
    monkeypatch.delenv("CUTE_DSL_ARCH", raising=False)


@pytest.fixture
def fp32_bf16_matmul_reductions() -> Iterator[None]:
    """Match bf16-input kernels that accumulate in fp32 before rounding their output."""
    matmul = torch.backends.cuda.matmul
    previous = matmul.allow_bf16_reduced_precision_reduction
    split_k = getattr(matmul, "allow_bf16_reduced_precision_reduction_split_k", None)
    if split_k is not None:
        previous = (previous, split_k)
    matmul.allow_bf16_reduced_precision_reduction = False if split_k is None else (False, split_k)
    try:
        yield
    finally:
        matmul.allow_bf16_reduced_precision_reduction = previous


@pytest.fixture
def requires_sm100_or_sm121() -> None:
    if not torch.cuda.is_available() or not (
        cuda_runs_sm100_kernels() or torch.cuda.get_device_capability() == (12, 1)
    ):
        pytest.skip("requires an SM100-family GPU or SM121")


@pytest.fixture
def release_cuda_memory() -> Iterator[None]:
    """Return the test's device memory (runners, checkpoints) to the device before the next
    test, which may load another checkpoint on this worker."""
    yield
    gc.collect()
    torch.cuda.empty_cache()


@pytest.fixture
def cuda() -> None:
    """Skip unless the paged chunk kernels can run (CUDA capability 8.0 or newer)."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("paged chunk kernels require CUDA capability 8.0 or newer")


@pytest.fixture(params=["fused", "warpdrive"])
def checkpoint_backend(request: pytest.FixtureRequest) -> str:
    """Run a paged chunk contract on both chunk backends where available."""
    if request.param == "warpdrive":
        request.getfixturevalue("requires_blackwell")
        pytest.importorskip("cutlass")
    return request.param


@pytest.fixture
def fused_chunk_default(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep chunk tests that omit the backend on Triton, even when auto would select warpdrive."""
    from attn_gym.linear import types

    for spec in (
        types.SPLIT_OPTION_SPEC,
        types.GDN_KERNEL_OPTION_SPEC,
        types.KDA_STAGED_OPTION_SPEC,
        types.KERNEL_OPTION_SPEC,
    ):
        accepted, _ = spec["backend"]
        monkeypatch.setitem(spec, "backend", (accepted, "fused"))


@pytest.fixture
def compile_for(monkeypatch: pytest.MonkeyPatch) -> Callable[[str], None]:
    """``compile_for(arch)``: CuTeDSL targets ``arch`` for the rest of the test, whatever the GPU.

    ``jit_cache`` does not see the change: compile through ``__wrapped__``, and do not launch.
    """
    from cutlass.cutlass_dsl import CuTeDSL

    from attn_gym._backends.arch import cutedsl_targets_rubin

    def select(arch: str) -> None:
        if arch.startswith("sm_107") and not cutedsl_targets_rubin():
            pytest.skip("CuTeDSL 4.8+ is needed to compile for SM107")
        monkeypatch.setattr(CuTeDSL._get_dsl().envar, "arch", arch)

    return select


@pytest.fixture
def traced_compiles(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep this test's compiles out of the jit_cache disk cache (``CUTE_DSL_NO_CACHE``).

    For tests that assert on tracing itself (IKET ranges emitted, monkeypatched trace hooks).
    A cached warpdrive kernel restores what its trace reported (describe(), alias findings, TMA
    reports, warnings), but nothing is traced. The in-memory cache still applies: clear the
    compile function (``cache_clear()``) when an earlier test in the process may have compiled
    the same key.
    """
    monkeypatch.setenv("CUTE_DSL_NO_CACHE", "1")


@pytest.fixture
def record_compiles(monkeypatch: pytest.MonkeyPatch) -> Callable[..., set[tuple]]:
    """``record(*modules)``: a set that, for the rest of the test, collects the calls each module
    makes to its ``jit_cache`` compile functions as ``(compile_fn, *args)``, the items of the
    chat backends' ``kernels()``. The modules then name recording wrappers: take a ``kernels()``
    list to compare with before recording."""

    def record(*modules) -> set[tuple]:
        calls = set()
        for module in modules:
            for name, fn in list(vars(module).items()):
                if callable(getattr(fn, "is_cached", None)):

                    def recorded(*args, fn=fn):
                        calls.add((fn, *args))
                        return fn(*args)

                    monkeypatch.setattr(module, name, recorded)
        return calls

    return record


@pytest.fixture
def reset_compile_target() -> Iterator[None]:
    """Clear the process-wide CuTeDSL compile target before and after the test."""
    from attn_gym.warpdrive.cache import target

    target.set_compile_target(None)
    yield
    target.set_compile_target(None)


@pytest.fixture
def isolated_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """An empty persistent jit_cache with fixed fingerprints and target and fake artifacts.

    For tests that compile through ``attn_gym.testing.compile_cache.compile_test_variant``.
    """
    from attn_gym.testing.compile_cache import load_fake_compiled
    from attn_gym.warpdrive.cache import jit, target

    cache_directory = tmp_path / "cache"
    monkeypatch.setenv("WARPDRIVE_CACHE_DIR", str(cache_directory))
    monkeypatch.delenv("CUTE_DSL_NO_CACHE", raising=False)
    monkeypatch.setattr(jit, "_source_fingerprint", lambda _fn, _extra_sources=(): "test-source")
    monkeypatch.setattr(jit, "get_compile_target", lambda: target.CompileTarget("test"))
    monkeypatch.setattr(jit, "_load_compiled", load_fake_compiled)
    return cache_directory


@pytest.fixture
def fresh_compile_cache() -> Iterator[None]:
    """Keep independent compile tests from sharing a function's recompilation budget."""
    torch.compiler.reset()
    try:
        yield
    finally:
        torch.compiler.reset()


@pytest.fixture
def isolated_winners(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Use empty ``run_tunable`` winner caches in memory and on disk."""
    from attn_gym._backends import tune as tune_module

    # Only winners move: compiled kernels stay in the shared cache.
    monkeypatch.setattr(tune_module, "get_cache_path", lambda: tmp_path)
    monkeypatch.setattr(tune_module, "_WINNERS", {})
    monkeypatch.setattr(tune_module, "_WINNERS_FAST", {})


@pytest.fixture
def no_benchmarking(isolated_winners: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Reject ``run_tunable`` tuning.

    Drop ``run_tunable`` winners so cached results cannot hide a tuned launch. Tests request
    this mid-test (``request.getfixturevalue``) after a tuned phase under ``isolated_winners``,
    so the drop must clear what that phase stored, in memory and on disk.
    """
    from attn_gym._backends import tune as tune_module

    monkeypatch.setattr(tune_module, "get_cache_path", lambda: tmp_path / "no_benchmarking")
    tune_module._WINNERS.clear()
    tune_module._WINNERS_FAST.clear()

    def fail(*_args, **_kwargs):
        raise AssertionError("a pinned launch must not benchmark")

    monkeypatch.setattr(tune_module, "tune", fail)


@pytest.fixture
def deterministic_algorithms() -> Iterator[None]:
    """Run the test under ``torch.use_deterministic_algorithms(True)``."""
    enabled = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(enabled, warn_only=warn_only)


@pytest.fixture
def triton_compiles() -> Iterator[Counter[str]]:
    """Count Triton binaries built for each kernel name while the test runs.

    The hook fires on every in-process kernel-cache miss, including binaries loaded from Triton's
    disk cache, so a count reflects specializations rather than cold compiles. Those in-process
    caches outlive a test, so the fixture first empties them for every loaded ``attn_gym`` kernel;
    otherwise a specialization an earlier test built in the same worker would go uncounted.
    """
    import triton
    from triton.runtime.autotuner import Heuristics
    from triton.runtime.jit import JITFunction

    for name, module in list(sys.modules.items()):
        if module is None or name.partition(".")[0] != "attn_gym":
            continue
        for kernel in list(vars(module).values()):
            while isinstance(kernel, Heuristics):
                kernel = kernel.fn
            if isinstance(kernel, JITFunction):
                kernel.device_caches.clear()

    compiles: Counter[str] = Counter()
    # Keep an active address-width check running underneath the count.
    previous = triton.knobs.runtime.jit_post_compile_hook

    def count(**kwargs) -> None:
        compiles[kwargs["fn"].name] += 1
        if previous is not None:
            previous(**kwargs)

    # Restore by hand rather than through monkeypatch, whose teardown can run after the
    # address check's and would reinstall this hook, stacking one per test.
    triton.knobs.runtime.jit_post_compile_hook = count
    try:
        yield compiles
    finally:
        triton.knobs.runtime.jit_post_compile_hook = previous


@pytest.fixture
def paged_short_conv_inputs() -> Callable[..., tuple[torch.Tensor, ...]]:
    """Build one-token inputs and a paged short-convolution history pool."""

    def make(
        sequences: int = 3,
        channels: int = 12,
        width: int = 4,
        slots: int = 7,
        dtype: torch.dtype = torch.bfloat16,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if slots <= sequences:
            raise ValueError("slots must exceed the sequence count")
        x = torch.randn(sequences, channels, device="cuda", dtype=dtype)
        weight = torch.randn(channels, width, device="cuda", dtype=dtype)
        state = torch.randn(slots, width - 1, channels, device="cuda", dtype=dtype)
        state_indices = torch.randperm(slots - 1, device="cuda")[:sequences].to(torch.int32) + 1
        return x, weight, state, state_indices

    return make


@pytest.fixture
def gather_attn_single_config(
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[None]:
    """Use one valid Triton schedule unless a test explicitly covers autotuning.

    The schedule is each tuner's first candidate, or, for a test marked
    ``tuner_config(index)``, the candidate at that index (modulo the tuner's valid candidates).
    """
    if not torch.cuda.is_available() or request.node.get_closest_marker("full_autotune") is not None:
        yield
        return
    marker = request.node.get_closest_marker("tuner_config")
    index = marker.args[0] if marker else 0

    from attn_gym._backends import tune as tune_module
    from attn_gym._backends.triton.tune import TritonTuner
    from attn_gym.sparse.gather_attn.impl.triton import backward, forward, shared_backward

    tuners = {
        id(value): value
        for module in (forward, backward, shared_backward)
        for value in vars(module).values()
        if isinstance(value, TritonTuner)
    }.values()
    for tuner in tuners:
        original_pruner = tuner._prune

        def pinned_config(configs, args, _pruner=original_pruner):
            valid = _pruner(configs, args) if _pruner else configs
            # An empty list still reaches the tuner's own "no configs" error.
            return valid[index % len(valid) :][:1] if valid else valid

        monkeypatch.setattr(tuner, "_prune", pinned_config)
    # The single-candidate winner would otherwise stay in the in-process memo, which is not
    # keyed by the candidate set, and skip tuning for later callers.
    monkeypatch.setattr(tune_module, "_WINNERS", dict(tune_module._WINNERS))
    monkeypatch.setattr(tune_module, "_WINNERS_FAST", dict(tune_module._WINNERS_FAST))
    yield


@pytest.fixture
def nan_filled_empty(monkeypatch):
    """Fill every fresh floating-point tensor with NaN, the worst case ``torch.empty`` allows.

    The caching allocator mostly recycles blocks, so a test cannot rely on real garbage: filling
    at the allocation entry points the kernels use makes every unwritten element a NaN.
    """

    def nan_filled(allocate):
        def allocate_nan_filled(*args, **kwargs):
            tensor = allocate(*args, **kwargs)
            return tensor.fill_(torch.nan) if tensor.is_floating_point() else tensor

        return allocate_nan_filled

    for owner, name in ((torch, "empty"), (torch, "empty_like"), (torch.Tensor, "new_empty")):
        monkeypatch.setattr(owner, name, nan_filled(getattr(owner, name)))
