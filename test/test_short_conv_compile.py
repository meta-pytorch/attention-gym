"""Specialization, persistent-cache and dispatch-metadata boundaries of short convolution."""

from pathlib import Path

import pytest
import torch

pytest.importorskip("cutlass")

from attn_gym.linear.short_conv import causal_conv1d, cute
from attn_gym.linear.short_conv.ops import short_conv_decode_op, short_conv_paged_forward_op


def test_mutable_history_ops_accept_metadata_only_inputs():
    """Raw Meta dispatch needs no GPU: it checks metadata and returns output shapes."""
    x = torch.empty(2, 6, device="meta", dtype=torch.bfloat16)
    weight = x.new_empty(6, 4)
    state = x.new_empty(3, 3, 6)
    slots = torch.empty(2, device=x.device, dtype=torch.int32)
    decode = short_conv_decode_op(x, weight, state, slots)
    prefill = short_conv_paged_forward_op(x[:, None], weight, state, slots, None, None)
    assert decode.shape == x.shape
    assert prefill.shape == x[:, None].shape


def test_mutable_history_ops_reject_invalid_metadata_during_fake_dispatch():
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode():
        x = torch.empty(2, 6, device="cuda", dtype=torch.bfloat16)
        weight = x.new_empty(6, 4)
        state = x.new_empty(3, 3, 6)
        slots = torch.empty(2, device=x.device, dtype=torch.int32)
        with pytest.raises(ValueError, match="C must be divisible"):
            short_conv_decode_op(x, weight, state, slots, (64, 4, 8))
        with pytest.raises(ValueError, match="state must have shape"):
            short_conv_paged_forward_op(x[:, None], weight, state[:, :2], slots, None, None)


@pytest.mark.parametrize("compiler", [cute._compile_forward, cute._compile_input_gradient])
def test_host_policy_does_not_invalidate_short_conv_compiles(compiler):
    from attn_gym.warpdrive.cache._key import module_closure

    root = Path(cute.__file__).parent
    module = root / (compiler.__module__.rsplit(".", 1)[1] + ".py")
    dependencies = set(module_closure(module))
    assert {module, root / "_common.py", root / "activations.py"} <= dependencies
    assert (
        not {root / "cute.py", root / "ops.py", root / "types.py", root.parents[1] / "_backends/tune.py"} & dependencies
    )
    other_family = "backward.py" if module.name == "forward.py" else "forward.py"
    assert root / other_family not in dependencies


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() < (9, 0),
    reason="programmatic launches need SM90",
)
def test_programmatic_decode_waits_without_a_proxy_fence(tmp_path):
    """The programmatic decode accesses global memory only with generic loads and stores, so
    every thread runs ``griddepcontrol.wait`` before its first global access and before it
    returns, no async-proxy access of global memory follows, and no proxy fence is spent on
    ordering one (``PdlWait(async_proxy=False)``). Compile only: nothing launches."""
    from attn_gym.linear.short_conv.forward import CausalConv1dSiluDecode, _compile_decode
    from attn_gym.warpdrive.ptx_check import capture_ptx, check_executes, global_async_access, read_ptx

    config = cute.ShortConvConfig(128, 8, 1)
    op = CausalConv1dSiluDecode(
        2048,
        4,
        config,
        cute.SHORT_CONV_DTYPES[torch.bfloat16],
        16,
        cute.resolve_activation("silu"),
        paged=True,
        grid=cute._sequence_grid(1),
        state_alignment=16,
        programmatic_launch=True,
    )
    with capture_ptx(tmp_path) as out:
        _compile_decode.__wrapped__(op)  # uncached: a cached kernel has no PTX
    (path,) = out.glob("*.ptx")
    ptx = read_ptx(path)
    assert not check_executes(ptx, r"griddepcontrol\.wait", end=r"(?:ld|st|atom|red)\.(?:[\w:]+\.)*?global|ret|exit")
    assert not check_executes(ptx, "(?!)", end=global_async_access)
    assert "fence.proxy.async" not in ptx


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 0),
    reason="requires SM80+",
)
def test_parallel_tuning_reuses_worker_compiles_for_training(tmp_path, monkeypatch):
    """Even with an oversized singleton dY stride, training reuses the workers' winners."""
    monkeypatch.setenv("WARPDRIVE_CACHE_DIR", str(tmp_path))
    monkeypatch.delenv("CUTE_DSL_NO_CACHE", raising=False)
    x = torch.randn(1, 17, 12, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    weight = torch.randn(12, 4, device=x.device, dtype=x.dtype, requires_grad=True)
    dy = torch.randn_like(x).as_strided(x.shape, (2**32, 12, 1))
    configs = (cute.ShortConvConfig(64, 2, 8), cute.ShortConvConfig(64, 2, 4))
    compilers = (
        cute._compile_forward,
        cute._compile_input_gradient,
        cute._compile_weight_gradient,
    )
    for fn in compilers:
        fn.cache_clear()
    tuned = cute.tune_causal_conv1d(
        x,
        weight,
        dy,
        forward_configs=configs,
        input_grad_configs=configs,
        weight_grad_configs=configs,
    )
    torch.autograd.grad(causal_conv1d(x, weight, kernel_options=tuned.kernel_options()), (x, weight), dy)
    for fn in compilers:
        info = fn.cache_info()
        assert info.currsize == len(configs), fn.__name__
        # Only workers compile: the parent loads both candidates, then launches the winner.
        assert info.misses == 0 and info.hits == len(configs) + 1, fn.__name__
