"""Speculative-decoding verify rows for the paged short convolution."""

import pytest
import torch
import torch.nn.functional as F

pytest.importorskip("cutlass")

from attn_gym.linear.short_conv.cute import causal_conv1d, causal_conv1d_decode
from attn_gym.linear.short_conv.ops import short_conv_spec_decode_op


def _spec_inputs(
    *,
    dtype: torch.dtype,
    width: int,
    num_drafts: int,
    sequences: int = 9,
    channels: int = 80,
    slots: int = 16,
    seed: int = 0,
):
    """Ragged verify rows with mixed accepted counts, a padding row, and an empty row."""
    generator = torch.Generator(device="cpu").manual_seed(seed)
    state_rows = width - 1 + num_drafts
    lengths = torch.randint(1, num_drafts + 2, (sequences,), generator=generator)
    lengths[0] = num_drafts + 1
    lengths[-1] = 0
    cu_seqlens = torch.zeros(sequences + 1, dtype=torch.int32)
    cu_seqlens[1:] = lengths.cumsum(0)
    accepted = torch.randint(1, num_drafts + 2, (sequences,), generator=generator)
    accepted[0] = num_drafts + 1
    accepted[1] = 1
    slot_table = torch.zeros(sequences, num_drafts + 1, dtype=torch.int32)
    slot_table[:, 0] = torch.randperm(slots - 1, generator=generator)[:sequences] + 1
    slot_table[2, 0] = 0
    tokens = int(cu_seqlens[-1])
    x = torch.randn(tokens, channels, generator=generator).to("cuda", dtype)
    weight = (torch.randn(channels, width, generator=generator) * 0.5).to("cuda", dtype)
    storage = torch.randn(slots, state_rows * channels + 8, generator=generator).to("cuda", dtype)
    state = storage[:, : state_rows * channels].view(slots, state_rows, channels)
    return (
        x,
        weight,
        state,
        storage,
        slot_table.cuda(),
        accepted.to("cuda", torch.int32),
        cu_seqlens.cuda(),
    )


def _spec_reference(x, weight, state, slots, accepted, cu_seqlens, activation):
    """Convolve each row over its accepted history and roll the window in float64."""
    width = weight.shape[1]
    output = torch.zeros(x.shape, dtype=torch.float64, device=x.device)
    expected_state = state.clone()
    w = weight.double()
    bounds = cu_seqlens.tolist()
    for sequence, slot in enumerate(slots.tolist()):
        start, end = bounds[sequence], bounds[sequence + 1]
        if slot <= 0 or start == end:
            continue
        offset = int(accepted[sequence]) - 1
        history = state[slot, offset : offset + width - 1]
        window = torch.cat([history, x[start:end]]).double()
        for position in range(end - start):
            output[start + position] = (window[position : position + width].T * w).sum(-1)
        kept = state[slot, offset + 1 : offset + width - 1]
        rolled = torch.cat([kept, x[start:end]])
        expected_state[slot, : rolled.shape[0]] = rolled
    if activation == "silu":
        output = F.silu(output)
    return output, expected_state


@pytest.mark.parametrize("activation", ["silu", None])
@pytest.mark.parametrize("num_drafts", [1, 3])
@pytest.mark.parametrize("width", [2, 3, 4])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_short_conv_spec_decode_matches_reference(dtype, width, num_drafts, activation):
    """Rows resume after any accepted prefix; padding and empty rows leave the pool intact."""
    x, weight, state, storage, slot_table, accepted, cu_seqlens = _spec_inputs(
        dtype=dtype, width=width, num_drafts=num_drafts
    )
    slots = slot_table[:, 0]
    expected, expected_state = _spec_reference(
        x, weight, state, slots, accepted, cu_seqlens, activation
    )
    initial_storage = storage.clone()

    actual = causal_conv1d_decode(
        x,
        weight,
        state,
        activation=activation,
        state_indices=slots,
        cu_seqlens=cu_seqlens,
        num_accepted_tokens=accepted,
    )

    tolerance = 2e-2 if dtype == torch.bfloat16 else 2e-3
    torch.testing.assert_close(actual.double(), expected, rtol=tolerance, atol=tolerance)
    torch.testing.assert_close(state, expected_state, rtol=0, atol=0)
    padding_row = slice(int(cu_seqlens[2]), int(cu_seqlens[3]))
    torch.testing.assert_close(
        actual[padding_row], torch.zeros_like(actual[padding_row]), rtol=0, atol=0
    )
    state_elements = state.shape[1] * state.shape[2]
    torch.testing.assert_close(
        storage[:, state_elements:], initial_storage[:, state_elements:], rtol=0, atol=0
    )


def test_short_conv_spec_decode_steps_equal_dense_conv_over_accepted_tokens():
    """Chained verify steps reproduce one dense convolution over the accepted stream."""
    torch.manual_seed(3)
    width, num_drafts, channels, steps = 4, 3, 64, 6
    weight = torch.randn(channels, width, device="cuda", dtype=torch.float32) * 0.5
    state = torch.zeros(2, width - 1 + num_drafts, channels, device="cuda")
    slots = torch.tensor([1], device="cuda", dtype=torch.int32)
    cu_seqlens = torch.tensor([0, num_drafts + 1], device="cuda", dtype=torch.int32)
    accepted = torch.tensor([width - 1], device="cuda", dtype=torch.int32)
    stream, outputs = [], []
    for step in range(steps):
        x = torch.randn(num_drafts + 1, channels, device="cuda")
        out = causal_conv1d_decode(
            x,
            weight,
            state,
            activation="silu",
            state_indices=slots,
            cu_seqlens=cu_seqlens,
            num_accepted_tokens=accepted,
        )
        keep = 1 + step % (num_drafts + 1)
        stream.append(x[:keep])
        outputs.append(out[:keep])
        accepted.fill_(keep)

    dense = causal_conv1d(torch.cat(stream).unsqueeze(0), weight, activation="silu")[0]
    torch.testing.assert_close(torch.cat(outputs), dense, rtol=2e-3, atol=2e-3)


def test_short_conv_spec_decode_cuda_graph_replays_new_routing():
    """Slots, accepted counts, and row offsets are read on device at replay."""
    x, weight, state, _, slot_table, accepted, cu_seqlens = _spec_inputs(
        dtype=torch.bfloat16, width=4, num_drafts=3
    )
    slots = slot_table[:, 0].clone()
    kwargs = {
        "activation": "silu",
        "state_indices": slots,
        "cu_seqlens": cu_seqlens,
        "num_accepted_tokens": accepted,
    }
    causal_conv1d_decode(x, weight, state.clone(), **kwargs)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = causal_conv1d_decode(x, weight, state, **kwargs)

    slots.copy_(slots.flip(0))
    accepted.copy_(torch.ones_like(accepted))
    initial_state = state.clone()
    graph.replay()

    expected, expected_state = _spec_reference(
        x, weight, initial_state, slots, accepted, cu_seqlens, "silu"
    )
    torch.testing.assert_close(captured.double(), expected, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(state, expected_state, rtol=0, atol=0)


def test_short_conv_spec_decode_custom_op_registration():
    x, weight, state, _, slot_table, accepted, cu_seqlens = _spec_inputs(
        dtype=torch.bfloat16, width=4, num_drafts=3
    )
    torch.library.opcheck(
        short_conv_spec_decode_op,
        (x, weight, state.clone(), slot_table[:, 0], accepted, cu_seqlens),
        {"activation": "silu"},
    )


def test_short_conv_spec_decode_validates_inputs():
    x, weight, state, _, slot_table, accepted, cu_seqlens = _spec_inputs(
        dtype=torch.bfloat16, width=4, num_drafts=3
    )
    slots = slot_table[:, 0]
    with pytest.raises(ValueError, match="supplied together"):
        causal_conv1d_decode(x, weight, state, state_indices=slots, cu_seqlens=cu_seqlens)
    with pytest.raises(ValueError, match="has_initial_state"):
        causal_conv1d_decode(
            x,
            weight,
            state,
            state_indices=slots,
            cu_seqlens=cu_seqlens,
            num_accepted_tokens=accepted,
            has_initial_state=torch.ones_like(slots, dtype=torch.bool),
        )
    with pytest.raises(ValueError, match="state_indices"):
        causal_conv1d_decode(x, weight, state, cu_seqlens=cu_seqlens, num_accepted_tokens=accepted)
    with pytest.raises(ValueError, match="state must have shape"):
        causal_conv1d_decode(
            x,
            weight,
            state[:, :2],
            state_indices=slots,
            cu_seqlens=cu_seqlens,
            num_accepted_tokens=accepted,
        )
    with pytest.raises(ValueError, match="activation"):
        causal_conv1d_decode(
            x,
            weight,
            state,
            activation="relu",
            state_indices=slots,
            cu_seqlens=cu_seqlens,
            num_accepted_tokens=accepted,
        )
