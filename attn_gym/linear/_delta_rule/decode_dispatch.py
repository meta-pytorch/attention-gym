"""Shared backend selection and dispatch for fused GDN and KDA decode."""

from __future__ import annotations

import functools

import torch

from attn_gym._backends.arch import (
    SM100_FAMILY,
    device_runs_sm100_kernels,
    get_device_properties,
    runs_sm100_kernels,
)
from attn_gym.linear._delta_rule.validation import validate_decode_op, warpdrive_installed
from attn_gym.linear.types import GateTransform

DECODE_WARPDRIVE_REQUIREMENT = "an NVIDIA SM80+ GPU (with CuTeDSL 4.8+ on SM107)"
AUTO_WARPDRIVE_MIN_KEY_DIM = 64
AUTO_WARPDRIVE_KEY_ALIGN = 8

_launch_warpdrive = None
_triton_decode_fns = None


def _get_warpdrive_launcher():
    """Import and cache the warpdrive decode launcher on first use."""
    global _launch_warpdrive
    if _launch_warpdrive is None:
        from attn_gym.linear._delta_rule.warpdrive.decode import launch_decode

        _launch_warpdrive = launch_decode
    return _launch_warpdrive


def _get_triton_launchers(op_name: str):
    """Import and cache the Triton decode launchers and GateKind enum on first use."""
    global _triton_decode_fns
    if _triton_decode_fns is None:
        try:
            from attn_gym.linear._delta_rule.decode import (
                launch_recurrent_delta_rule_decode,
                launch_recurrent_delta_rule_spec_decode,
            )
            from attn_gym.linear._delta_rule.recurrent import GateKind
        except ImportError as error:
            raise ImportError(f"{op_name}(backend='fused') requires Triton") from error
        _triton_decode_fns = (launch_recurrent_delta_rule_decode, launch_recurrent_delta_rule_spec_decode, GateKind)
    return _triton_decode_fns


def runs_decode_warpdrive(capability: tuple[int, int] | None) -> bool:
    """Return whether a CUDA capability runs the warpdrive decode kernel.

    ROCm builds always return False so AMD targets never collide with NVIDIA capabilities.
    SM107 requires CuTeDSL 4.8+; any other NVIDIA SM80+ GPU qualifies because
    DeltaRuleDecode uses no SM100-only TMA/TMEM/tcgen05 hardware.
    """
    if capability in SM100_FAMILY:
        return runs_sm100_kernels(capability)
    return torch.version.hip is None and capability is not None and capability >= (8, 0)


@functools.lru_cache(maxsize=8)
def device_runs_decode_warpdrive(device: torch.device | int) -> bool:
    """Check a CUDA device already known to be available on the launch path."""
    properties = get_device_properties(device)
    return runs_decode_warpdrive((properties.major, properties.minor))


def select_decode_backend(op_name: str, backend: str, state_cache: torch.Tensor) -> str:
    """Resolve backend on real tensors inside the registered decode operator.

    ``"auto"`` routes SM100/103/107 shapes with ``K >= 64`` and ``K % 8 == 0`` (any ``V >= 1``)
    to warpdrive when CuTeDSL and TVM-FFI are installed, keeping Triton for narrower/unaligned
    ``K`` and unbenchmarked architectures. Explicit ``backend="warpdrive"`` accepts any
    ``1 <= K <= 256``, ``V >= 1`` on NVIDIA SM80+ GPUs.
    """
    if backend == "fused":
        return backend
    if backend == "auto":
        key_dim = state_cache.shape[3]
        auto_supported = (
            key_dim >= AUTO_WARPDRIVE_MIN_KEY_DIM
            and key_dim % AUTO_WARPDRIVE_KEY_ALIGN == 0
            and device_runs_sm100_kernels(state_cache.device)
        )
        return "warpdrive" if auto_supported and warpdrive_installed() else "fused"
    if not device_runs_decode_warpdrive(state_cache.device):
        raise ValueError(f"{op_name}(backend='warpdrive') requires {DECODE_WARPDRIVE_REQUIREMENT}")
    if not warpdrive_installed():
        raise ImportError(f"{op_name}(backend='warpdrive') requires CuTeDSL and TVM-FFI: install attn-gym[linear]")
    return backend


def dispatch_decode_cuda(
    packed_qkv: torch.Tensor,
    raw_gate: torch.Tensor,
    raw_beta: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    state_cache: torch.Tensor,
    state_indices: torch.Tensor,
    has_initial_state: torch.Tensor | None,
    out: torch.Tensor,
    *,
    scalar_gate: bool,
    use_lower_bound: bool,
    lower_bound: float,
    scale: float,
    batch_invariant: bool,
    backend: str,
    cu_seqlens: torch.Tensor | None,
    checkpoint_slots: torch.Tensor | None,
    op_name: str,
) -> None:
    """Validate operands/options once and launch either warpdrive or Triton delta-rule decode."""
    key_heads = validate_decode_op(
        packed_qkv,
        raw_gate,
        raw_beta,
        A_log,
        dt_bias,
        state_cache,
        state_indices,
        has_initial_state,
        out,
        scalar_gate=scalar_gate,
        use_lower_bound=use_lower_bound,
        lower_bound=lower_bound,
        scale=scale,
        backend=backend,
        cu_seqlens=cu_seqlens,
        checkpoint_slots=checkpoint_slots,
        op_name=op_name,
    )
    if select_decode_backend(op_name, backend, state_cache) == "warpdrive":
        _get_warpdrive_launcher()(
            packed_qkv,
            raw_gate,
            raw_beta,
            A_log,
            dt_bias,
            state_cache,
            state_indices,
            has_initial_state,
            cu_seqlens,
            checkpoint_slots,
            out,
            scale,
            key_heads=key_heads,
            scalar_gate=scalar_gate,
            use_lower_bound=use_lower_bound,
            lower_bound=lower_bound,
            op_name=op_name,
        )
        return

    launch_decode_triton, launch_spec_triton, gate_kind_cls = _get_triton_launchers(op_name)
    gate_kind = gate_kind_cls.SCALAR if scalar_gate else gate_kind_cls.VECTOR
    gate_transform = GateTransform.BOUNDED if use_lower_bound else GateTransform.SOFTPLUS
    # The shared Triton launchers take token-major gates.
    raw_gate_2d = raw_gate.select(0, 0)
    raw_beta_2d = raw_beta.select(0, 0)
    if cu_seqlens is None:
        launch_decode_triton(
            packed_qkv,
            raw_gate_2d,
            raw_beta_2d,
            A_log,
            dt_bias,
            state_cache,
            state_indices,
            out,
            gate_kind=gate_kind,
            gate_transform=gate_transform,
            key_heads=key_heads,
            lower_bound=lower_bound,
            scale=scale,
            batch_invariant=batch_invariant,
            has_initial_state=has_initial_state,
            op_name=op_name,
        )
    else:
        launch_spec_triton(
            packed_qkv,
            raw_gate_2d,
            raw_beta_2d,
            A_log,
            dt_bias,
            state_cache,
            state_indices,
            cu_seqlens,
            checkpoint_slots,
            out,
            gate_kind=gate_kind,
            gate_transform=gate_transform,
            key_heads=key_heads,
            lower_bound=lower_bound,
            scale=scale,
            batch_invariant=batch_invariant,
            op_name=op_name,
        )
