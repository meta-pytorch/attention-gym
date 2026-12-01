"""The native exact-training prep shares factors without changing the differentiated forward."""

from __future__ import annotations

from typing import NamedTuple

import pytest
import torch

pytest.importorskip("cutlass.cute", reason="the warpdrive backend requires CuTeDSL")

from attn_gym._backends.arch import cuda_runs_sm100_kernels
from attn_gym.linear import chunk_kda
from attn_gym.linear._delta_rule.warpdrive import piece_chain
from attn_gym.linear._delta_rule.warpdrive.bundles.kda_warmup_forward import (
    _compile_warmup_forward,
)
from attn_gym.linear._delta_rule.warpdrive.drivers import kda, plan
from attn_gym.linear._delta_rule.warpdrive.launchers import forward as forward_launcher
from attn_gym.testing.kda import cumulative_sequence_offsets, make_kda_test_inputs

pytestmark = pytest.mark.skipif(
    not cuda_runs_sm100_kernels(),
    reason="the warpdrive KDA path requires an SM100-family GPU",
)

HEADS = 16
SKEWED = (193, 1023, 2501, 4475)
TrainingLaunches = tuple[list[tuple[bool, torch.Tensor | None]], list[tuple[int, torch.Tensor]]]


@pytest.fixture
def training_launches(monkeypatch: pytest.MonkeyPatch) -> TrainingLaunches:
    """See whether the actual native launch uses factors and which entry rows it produced."""
    # Exercise the same dispatch geometry across SM100 parts, without forcing either plan.
    monkeypatch.setattr(plan, "_num_sm", lambda device: 152)
    forwards, backwards = [], []
    run_forward = kda.run_warmup_forward
    run_backward = kda.run_chain_backward

    def record_forward(*args, **kwargs):
        forwards.append((kwargs.get("prep_a") is not None, kwargs.get("entry_states")))
        return run_forward(*args, **kwargs)

    def record_backward(*args, **kwargs):
        backwards.append((kwargs["num_seqs"], kwargs["cu_pieces"]))
        return run_backward(*args, **kwargs)

    monkeypatch.setattr(kda, "run_warmup_forward", record_forward)
    monkeypatch.setattr(kda, "run_chain_backward", record_backward)
    return forwards, backwards


def _training_step(
    inputs: tuple[torch.Tensor, ...],
    offsets: torch.Tensor,
    d_output: torch.Tensor,
    **options,
) -> tuple[torch.Tensor, ...]:
    output, _ = chunk_kda(
        *inputs, cu_seqlens=offsets, kernel_options={"backend": "warpdrive", **options}
    )
    return (output.detach(), *torch.autograd.grad(output, inputs, d_output))


class _EntryTape(NamedTuple):
    states: torch.Tensor
    cu_pieces: torch.Tensor
    num_seqs: int

    def populated(self) -> torch.Tensor:
        # Empty documents have a slot among the live pieces; trailing capacity is also unwritten.
        nonempty = self.cu_pieces.diff() > 0
        rows = self.states[: nonempty.numel()][nonempty]
        assert rows.shape[0] > self.num_seqs  # these packs exercise multi-piece documents
        return rows


def _take_entries(training_launches: TrainingLaunches, *, factors: bool) -> _EntryTape:
    forwards, backwards = training_launches
    ((used_factors, entries),) = forwards
    ((num_seqs, cu_pieces),) = backwards
    forwards.clear()
    backwards.clear()
    assert used_factors == factors
    assert entries is not None and entries.dtype == torch.float32
    return _EntryTape(entries, cu_pieces, num_seqs)


def _assert_same_training_bits(
    actual: tuple[torch.Tensor, ...], expected: tuple[torch.Tensor, ...]
) -> None:
    for name, got, want in zip(
        ("output", "dq", "dk", "dv", "dgate", "dbeta", "piece entries"),
        actual,
        expected,
        strict=True,
    ):
        assert torch.isfinite(got).all(), name
        assert got.dtype == want.dtype, name
        torch.testing.assert_close(
            got.contiguous().view(torch.uint8),
            want.contiguous().view(torch.uint8),
            atol=0,
            rtol=0,
            msg=name,
        )


def test_exact_factors_training_is_bitwise_unfactored_and_reuses_compile(
    training_launches: TrainingLaunches, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Change both sequence count and token count (aligned -> ragged), without changing the
    # compiled value-tile protocol. Weak gates keep the effect of early chunks visible.
    cases = ((SKEWED, 2.0), ((17, 1088, 5104), 0.003))
    _compile_warmup_forward.cache_clear()
    results = []
    for lengths, gate_scale in cases:
        inputs = make_kda_test_inputs(
            sum(lengths), heads=HEADS, normalize_qk=True, gate_scale=gate_scale, requires_grad=True
        )
        offsets = cumulative_sequence_offsets(lengths)
        generator = torch.Generator(device="cuda").manual_seed(4)
        d_output = torch.randn(
            inputs[2].shape, device="cuda", dtype=inputs[2].dtype, generator=generator
        )
        actual = _training_step(inputs, offsets, d_output)
        entries = _take_entries(training_launches, factors=True).populated()
        results.append((inputs, lengths, d_output, (*actual, entries)))

    info = _compile_warmup_forward.cache_info()
    assert info.currsize == 1 and info.hits + info.misses == len(cases), info

    # Replay both phases of the ragged case, first unchanged and then with new boundaries
    # at the same device address. Neither work tables nor entry states may stay frozen.
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = _training_step(inputs, offsets, d_output)
    tape = _take_entries(training_launches, factors=True)
    graph.replay()
    _assert_same_training_bits((*captured, tape.populated()), results[-1][-1])

    changed = (2048, 0, sum(lengths) - 2048)
    offsets.copy_(cumulative_sequence_offsets(changed))
    for tensor in (*captured, tape.states):
        tensor.fill_(torch.nan)
    graph.replay()
    assert not torch.equal(captured[0], actual[0])
    results.append((inputs, changed, d_output, (*captured, tape.populated())))

    monkeypatch.setattr(kda, "PREP_TILE_FRACTION", 0.0)
    for inputs, lengths, d_output, actual in results:
        unfactored = _training_step(inputs, cumulative_sequence_offsets(lengths), d_output)
        entries = _take_entries(training_launches, factors=False).populated()
        _assert_same_training_bits(actual, (*unfactored, entries))


def test_stateful_exact_factors_preserve_state_and_cotangents_without_fastmath(
    training_launches: TrainingLaunches, monkeypatch: pytest.MonkeyPatch
) -> None:
    inputs = make_kda_test_inputs(
        sum(SKEWED), heads=HEADS, gate_scale=0.003, normalize_qk=True, requires_grad=True
    )
    offsets = cumulative_sequence_offsets(SKEWED)
    seed = torch.full((len(SKEWED), HEADS, 128, 128), 0.125, device="cuda", requires_grad=True)

    def run(factors: bool) -> tuple[torch.Tensor, ...]:
        output, final = chunk_kda(
            *inputs,
            seed,
            cu_seqlens=offsets,
            output_final_state=True,
            fastmath=False,
            kernel_options={"backend": "warpdrive"},
        )
        assert final is not None
        grads = torch.autograd.grad(
            (output, final), (*inputs, seed), (torch.ones_like(output), torch.ones_like(final))
        )
        return output, final, *grads, _take_entries(training_launches, factors=factors).populated()

    factored = run(True)
    monkeypatch.setattr(kda, "PREP_TILE_FRACTION", 0.0)
    for got, want in zip(factored, run(False), strict=True):
        assert torch.isfinite(got).all()
        torch.testing.assert_close(
            got.contiguous().view(torch.uint8), want.contiguous().view(torch.uint8), atol=0, rtol=0
        )


@pytest.mark.parametrize(
    ("dtype", "options"), [(torch.bfloat16, {"intra_chunk_dtypes": "tf32"}), (torch.float16, {})]
)
def test_exact_factors_training_keeps_unsupported_precision_unfactored(
    training_launches: TrainingLaunches, dtype: torch.dtype, options: dict[str, str]
) -> None:
    inputs = make_kda_test_inputs(
        sum(SKEWED), heads=HEADS, dtype=dtype, normalize_qk=True, requires_grad=True
    )
    offsets = cumulative_sequence_offsets(SKEWED)
    results = _training_step(inputs, offsets, torch.ones_like(inputs[2]), **options)
    forwards, _ = training_launches
    ((factors, entries),) = forwards
    assert not factors and entries is not None
    assert all(torch.isfinite(t).all() for t in results)


def test_compiled_exact_forward_ignores_unused_entry_capacity(
    training_launches: TrainingLaunches, monkeypatch: pytest.MonkeyPatch
) -> None:
    lengths = (1, 0, 16, 33)
    inputs = make_kda_test_inputs(sum(lengths), heads=2, requires_grad=True)
    offsets = cumulative_sequence_offsets(lengths)
    capacities = []
    launch = forward_launcher.kda_forward

    def record_entry_capacity(*args, **kwargs):
        entries = kwargs.get("entry_states")
        capacities.append(0 if entries is None else entries.shape[0])
        return launch(*args, **kwargs)

    monkeypatch.setattr(forward_launcher, "kda_forward", record_entry_capacity)
    compiled = torch.compile(chunk_kda, fullgraph=True, backend="aot_eager")
    output, _ = compiled(*inputs, cu_seqlens=offsets, kernel_options={"backend": "warpdrive"})
    grads = torch.autograd.grad(output, inputs, torch.ones_like(output))

    # The graph allocates enough entry rows for longer packs, but this launch has no pieces.
    (capacity,) = capacities
    assert capacity > 0
    forwards, backwards = training_launches
    assert forwards == [(False, None)] and not backwards
    assert all(torch.isfinite(t).all() for t in (output, *grads))


def test_exact_factors_keep_grouped_key_driver_unfactored(
    training_launches: TrainingLaunches, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The raw driver (unlike the public op) accepts fewer K heads while Q/V/gate match.
    lengths = (257, 1025)
    heads = 2
    q, k, v, gate, beta = (t[0] for t in make_kda_test_inputs(sum(lengths), heads=heads))
    k = k[:, :1].contiguous()
    dim = q.shape[-1]
    pieces = kda.entry_state_pieces(sum(lengths), len(lengths), heads, dim, q.device)
    assert pieces > 0
    offsets = cumulative_sequence_offsets(lengths)
    table = plan.chain_buffers(len(lengths), pieces, heads, dim, dim, q.device, backward=False)
    piece_chain.build_chain_tables(
        offsets,
        dict(table, scheduler=table["scheduler_all"]),
        pieces=pieces,
        heads_out=heads,
        b_t=kda.B_T,
    )
    # No empty documents in this pack: each live piece writes all of its heads.
    live = table["main_count"].item() // heads
    assert len(lengths) < live <= len(lengths) * pieces

    def forward(keys: torch.Tensor) -> tuple[torch.Tensor, ...]:
        entries = torch.full(
            kda.entry_state_shape(len(lengths) * pieces, heads, dim, dim),
            torch.nan,
            device=q.device,
            dtype=torch.float32,
        )
        output, final = kda.kda_forward(
            q,
            keys,
            v,
            gate,
            beta,
            offsets,
            scale=dim**-0.5,
            exact_recompute=True,
            output_final_state=True,
            entry_states=entries,
            intra_chunk_dtypes="tf32+bf16",
        )
        assert final is not None
        return output, final, entries[:live]

    actual = forward(k)
    forwards, _ = training_launches
    ((used_factors, entries),) = forwards
    assert not used_factors and entries is not None
    monkeypatch.setattr(kda, "PREP_TILE_FRACTION", 0.0)
    expanded = k.repeat_interleave(heads, dim=1)
    torch.testing.assert_close(actual, forward(expanded), atol=0, rtol=0)
