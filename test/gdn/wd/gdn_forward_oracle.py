"""Reference comparisons for the private packed GDN launcher, including differential fuzzing."""

import torch

from attn_gym.linear import chunk_gdn
from attn_gym.linear._delta_rule.warpdrive.launchers.gdn_forward import run_forward
from attn_gym.testing.kda import assert_low_precision_accuracy


def check_forward(
    inputs: tuple[torch.Tensor, ...],
    initial_state: torch.Tensor | None,
    output_final_state: bool,
    *,
    tokens: slice = slice(None),
    states: slice = slice(None),
) -> torch.Tensor | None:
    """Compare the requested rows to source-precision and FP64 eager GDN."""

    def reference(precision: torch.dtype) -> tuple[torch.Tensor, torch.Tensor | None]:
        return chunk_gdn(
            *(t.to(precision) for t in inputs[:5]),
            None if initial_state is None else initial_state.to(precision),
            cu_seqlens=inputs[6],
            output_final_state=output_final_state,
            impl="reference",
        )

    source_output, source_state = reference(torch.float32)
    high_output, high_state = reference(torch.float64)
    output, state = run_forward(
        *inputs[:5], inputs[6], initial_state, scale=inputs[0].shape[-1] ** -0.5, output_final_state=output_final_state
    )
    assert_low_precision_accuracy(
        output[:, tokens],
        high_output[:, tokens],
        source_output[:, tokens],
        "output",
        source_dtype=inputs[0].dtype,
    )
    if output_final_state:
        assert state is not None and source_state is not None and high_state is not None
        assert_low_precision_accuracy(
            state[states],
            high_state[states],
            source_state[states],
            "final state",
            source_dtype=inputs[0].dtype,
        )
    else:
        assert state is None
    return state
