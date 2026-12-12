"""CPU state IDs check the decoder's routing between three folded-message passes."""

from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("cutlass.cute")

from attn_gym.warpdrive.examples.inkling_megakernel.common import GATE_RANK, GATES
from attn_gym.warpdrive.examples.inkling_megakernel.megakernel import (
    InklingDecoder,
    MessageGates,
    StepRunners,
)
from attn_gym.warpdrive.examples.inkling_megakernel.ref import InklingConfig


def test_three_pass_step_routes_previous_states_to_every_gated_visit() -> None:
    config = InklingConfig(
        hidden_size=2, num_layers=8, block_layers=2, loop_start=2, loop_end=6, num_passes=3
    )
    tokens = torch.zeros(4, dtype=torch.int64)
    gate = SimpleNamespace(
        down=torch.zeros(GATE_RANK, 2 * config.hidden_size, dtype=torch.bfloat16),
        forget=torch.zeros(config.hidden_size, GATE_RANK),
        gain=torch.zeros(config.hidden_size, GATE_RANK),
    )
    layers = tuple(SimpleNamespace(gates=[gate] * GATES) for _ in range(config.num_layers))
    queries = torch.zeros(config.loop_layers, GATES, config.hidden_size)
    gates = MessageGates(layers[2:6], queries, tokens=tokens.numel())
    states = torch.zeros(
        config.num_visits + 1, tokens.numel(), config.hidden_size, dtype=torch.bfloat16
    )
    decoder = InklingDecoder.__new__(InklingDecoder)
    decoder.config = config
    decoder.weights = SimpleNamespace(
        layers=layers, embed=torch.zeros(1, config.hidden_size), embed_norm=torch.ones(2)
    )

    # Each visit writes its one-based ID. The first core pass spans outputs 3..6:
    # its second block starts at state 4 and its partial ends at 6. Pass two uses 7..10.
    observed = {}

    def visit(w, layer, index, h, blocks, cache, positions, out, gate_args, embed) -> None:
        if gate_args is not None:
            observed[index] = (gate_args.msg_block[0].item(), gate_args.msg_partial[0].item())
        out.fill_(index + 1)

    runners = StepRunners(visit, None, lambda blocks, h: h, gates, states)
    decoder.step(runners, tokens, torch.tensor([0], dtype=torch.int32), cache=None)
    assert observed == {
        **dict.fromkeys(range(6, 10), (4, 6)),
        **dict.fromkeys(range(10, 14), (8, 10)),
    }
