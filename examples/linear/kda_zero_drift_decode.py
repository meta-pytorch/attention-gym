"""Match KDA training numerics during decode by replaying partial chunks.

Batch invariance fixes how each kernel rounds, not the difference between chunk and
recurrent arithmetic. Use the same chunk backend for training and serving. Keep both the
FP32 state at the last 64-token boundary and the unfinished tokens in ReplayState.
"""

from __future__ import annotations

import argparse

import torch

from attn_gym.linear.kda import ReplayState, bound_gate, chunk_kda, paged_chunk_kda, recurrent_kda

OPTIONS = {"batch_invariant": True}

CHUNK_SIZE = 64
TOKENS = 256
HEADS = 2
HEAD_DIM = 128  # Required by fused chunk_kda.


Operands = tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]


def make_inputs(impl: str) -> Operands:
    """Create the same projected inputs for the full pass and each serving path."""
    generator = torch.Generator(device="cuda").manual_seed(0)
    shape = (1, TOKENS, HEADS, HEAD_DIM)

    def randn() -> torch.Tensor:
        return torch.randn(shape, device="cuda", dtype=torch.bfloat16, generator=generator)

    q, k = (torch.nn.functional.normalize(randn().float(), dim=-1).bfloat16() for _ in range(2))
    v = randn()
    gate = bound_gate(
        randn(),
        torch.zeros(HEADS, device="cuda"),
        torch.zeros(HEADS, HEAD_DIM, device="cuda"),
        impl=impl,
        kernel_options=OPTIONS,
    )
    beta = torch.rand(shape[:3], device="cuda", dtype=torch.bfloat16, generator=generator)
    return q, k, v, gate, beta


def replay_decode(operands: Operands) -> torch.Tensor:
    """Prefill part of a chunk, then advance the same slot one token per call."""
    device = operands[0].device
    slots = torch.tensor([1], dtype=torch.int32, device=device)  # Slot zero is reserved.
    state = torch.zeros(2, HEADS, HEAD_DIM, HEAD_DIM, device=device, dtype=torch.float32)
    replay = ReplayState(
        *(
            torch.empty((2, *shape), dtype=dtype, device=device)
            for shape, dtype in ReplayState.slot_layout(HEADS, HEAD_DIM)
        )
    )
    replay.count.zero_()

    def advance(start: int, stop: int) -> torch.Tensor:
        return paged_chunk_kda(
            *(x[:, start:stop] for x in operands), state, slots, replay_state=replay, kernel_options=OPTIONS
        )

    prefill = CHUNK_SIZE - 3
    outputs = [advance(0, prefill)]
    outputs.extend(advance(t, t + 1) for t in range(prefill, TOKENS))
    return torch.cat(outputs, dim=1)


def reference_replay(operands: Operands) -> torch.Tensor:
    """The eager oracle has no paged API. Keep a fixed window so its scan shape never changes."""
    boundary_state = None
    outputs = []
    window = [torch.zeros_like(x[:, :CHUNK_SIZE]) for x in operands]
    for token in range(TOKENS):
        offset = token % CHUNK_SIZE
        for cache, x in zip(window, operands, strict=True):
            cache[:, offset] = x[:, token]
        output, final = chunk_kda(*window, boundary_state, output_final_state=True, impl="reference")
        outputs.append(output[:, offset])
        if offset == CHUNK_SIZE - 1:
            boundary_state = final
            for cache in window:
                cache.zero_()
    return torch.stack(outputs, dim=1)


def main() -> None:
    """Compare replay and recurrent decode with one chunked training pass."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--impl", choices=["auto", "fused", "reference"], default="auto")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required")

    impl = args.impl
    if impl == "auto":
        impl = "fused" if torch.cuda.get_device_capability()[0] >= 8 else "reference"

    operands = make_inputs(impl)
    training_output, _ = chunk_kda(*operands, impl=impl, kernel_options=OPTIONS)
    replay_output = replay_decode(operands) if impl == "fused" else reference_replay(operands)
    recurrent_output, _ = recurrent_kda(*operands, impl=impl, kernel_options=OPTIONS)

    replay_matches = torch.equal(replay_output.view(torch.uint8), training_output.view(torch.uint8))
    if impl == "fused" and not replay_matches:
        raise AssertionError("paged replay drifted from chunk_kda")
    recurrent_drifts = not torch.equal(recurrent_output.view(torch.uint8), training_output.view(torch.uint8))
    max_drift = (recurrent_output.float() - training_output.float()).abs().max().item()

    print(f"impl: {impl}")
    print(f"replay decode matches training bitwise: {replay_matches}")
    print(f"recurrent baseline drifts: {recurrent_drifts} (max |difference|: {max_drift:.3e})")


if __name__ == "__main__":
    main()
