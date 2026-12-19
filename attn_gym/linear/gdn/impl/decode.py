"""Dispatch GDN decode on real tensors inside the mutable operator boundary."""

import torch

from attn_gym._backends.arch import SM100_KERNELS_REQUIREMENT, device_runs_sm100_kernels
from attn_gym.linear._delta_rule.validation import warpdrive_installed
from attn_gym.linear.types import GateTransform


def _select_backend(backend: str, state_cache: torch.Tensor) -> str:
    if backend == "fused":
        return backend
    supported = (
        torch.version.hip is None
        and state_cache.shape[2:] == (128, 128)
        and device_runs_sm100_kernels(state_cache.device)
    )
    if backend == "auto":
        return "warpdrive" if supported and warpdrive_installed() else "fused"
    if not supported:
        raise ValueError(
            f"recurrent_gdn_decode(backend='warpdrive') requires K = V = 128 and {SM100_KERNELS_REQUIREMENT}"
        )
    if not warpdrive_installed():
        raise ImportError(
            "recurrent_gdn_decode(backend='warpdrive') requires CuTeDSL and TVM-FFI: install attn-gym[linear]"
        )
    return backend


def decode_cuda(
    packed_qkv: torch.Tensor,
    raw_gate: torch.Tensor,
    raw_beta: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    state_cache: torch.Tensor,
    state_indices: torch.Tensor,
    has_initial_state: torch.Tensor | None,
    out: torch.Tensor,
    scale: float,
    batch_invariant: bool = False,
    backend: str = "auto",
    cu_seqlens: torch.Tensor | None = None,
    checkpoint_slots: torch.Tensor | None = None,
) -> None:
    if (cu_seqlens is None) != (checkpoint_slots is None) or (cu_seqlens is not None and has_initial_state is not None):
        raise ValueError("speculative decode requires cu_seqlens and checkpoint_slots without has_initial_state")
    if _select_backend(backend, state_cache) == "warpdrive":
        from attn_gym.linear.gdn.impl.warpdrive_decode import launch_decode

        launch_decode(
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
        )
        return

    try:
        from attn_gym.linear._delta_rule.decode import (
            launch_recurrent_delta_rule_decode,
            launch_recurrent_delta_rule_spec_decode,
        )
        from attn_gym.linear._delta_rule.recurrent import GateKind
    except ImportError as error:
        raise ImportError("recurrent_gdn_decode(backend='fused') requires Triton") from error

    heads, value_dim, key_dim = state_cache.shape[1:]
    key_heads = (packed_qkv.shape[1] - heads * value_dim) // (2 * key_dim)
    # The shared Triton launchers take token-major gates.
    args = (packed_qkv, raw_gate[0], raw_beta[0], A_log, dt_bias, state_cache, state_indices)
    if cu_seqlens is None:
        launch_recurrent_delta_rule_decode(
            *args,
            out,
            gate_kind=GateKind.SCALAR,
            gate_transform=GateTransform.SOFTPLUS,
            key_heads=key_heads,
            lower_bound=0.0,
            scale=scale,
            batch_invariant=batch_invariant,
            has_initial_state=has_initial_state,
            op_name="recurrent_gdn_decode",
        )
    else:
        launch_recurrent_delta_rule_spec_decode(
            *args,
            cu_seqlens,
            checkpoint_slots,
            out,
            key_heads=key_heads,
            scale=scale,
            batch_invariant=batch_invariant,
            op_name="recurrent_gdn_decode",
        )
