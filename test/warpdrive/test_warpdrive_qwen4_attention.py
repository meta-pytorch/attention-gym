"""Device-selected GQA against eager attention on the same (unpoisoned) cache."""

from types import SimpleNamespace

import pytest
import torch

from attn_gym.warpdrive.examples.qwen4_megakernel.ref import KERNEL_TEST_CONFIG, selected_attention
from attn_gym.warpdrive.examples.qwen_megakernel.ref import compare_logits

pytest.importorskip("cutlass.cute")
from attn_gym.warpdrive.examples.qwen4_megakernel.indexed_attn_kernel import AttnBack

pytestmark = pytest.mark.usefixtures("requires_blackwell", "fp32_bf16_matmul_reductions")


def selected_case(stage, cap, position, ids, w, generator):
    def rand(*shape):
        return torch.randn(*shape, device="cuda", generator=generator).bfloat16()

    q, gate = rand(16, 256), rand(4096)
    keys, values = rand(2, cap, 256), rand(2, cap, 256)
    groups = torch.full((512,), -1, dtype=torch.int32, device="cuda")
    groups[: len(ids)] = torch.tensor(ids, device="cuda", dtype=groups.dtype)
    pos = torch.tensor([position], device="cuda", dtype=torch.int32)
    visible = torch.zeros(cap, dtype=torch.bool, device="cuda")
    visible.view(-1, 4)[groups[: len(ids)].long()] = True
    visible[(position + 1) // 4 * 4 : position + 1] = True
    args = q[None, :, None], gate[None], keys, values
    low = selected_attention(*args, visible[None], w.o, grouped=False)[0]
    high = selected_attention(
        *(x.float() for x in args), visible[None], w.o.float(), grouped=False
    )[0]
    keys[:, ~visible] = torch.nan
    values[:, ~visible] = torch.nan
    out = torch.empty(2048, device="cuda", dtype=torch.bfloat16)
    stage(w, q, gate, keys, values, groups, pos, out)
    metrics = compare_logits(out, low, high)
    assert metrics["passed"], metrics
    first = out.clone()
    stage(w, q, gate, keys, values, groups, pos, out)
    torch.testing.assert_close(out, first, atol=0, rtol=0)


@pytest.mark.parametrize("checked", [False, True], ids=["production", "checked"])
def test_selected_cache_matches_dense_eager_and_reuses_compiles(checked):
    stage = AttnBack(KERNEL_TEST_CONFIG, checked=checked)
    generator = torch.Generator(device="cuda").manual_seed(354)
    w = SimpleNamespace(
        o=(torch.randn(2048, 4096, device="cuda", generator=generator) / 64).bfloat16()
    )
    cases = [
        (4, 0, []),  # Only the new token; no complete group yet.
        (32, 31, [0, 3, 6]),  # Last physical row, empty tail; newest complete group excluded.
        (36, 34, [2, 5]),  # Three tail rows, last row of allocation is poisoned.
        (4096, 4095, list(range(0, 1024, 2))),  # No tail; the just-closed 1023rd ID lost.
        (4100, 4098, list(range(0, 1024, 2))),  # All 512 slots plus tail (65th PV split).
    ]
    compiles = {fn for fn, _ in stage.kernels()}
    for fn in compiles:
        fn.cache_clear()
    for i, case in enumerate(cases):
        selected_case(stage, *case, w, generator)
        if i == 0:
            initial = {fn: fn.cache_info() for fn in compiles}
        else:
            for fn in compiles:
                assert fn.cache_info().currsize == initial[fn].currsize
                assert fn.cache_info().hits > initial[fn].hits
    if checked:
        for fn, op in stage.kernels():
            checks = op.checks()
            assert checks.liveness not in (None, "error", "possible deadlock"), op.describe()
            assert "potential hazard" not in checks.aliases.values(), op.describe()


def test_probabilities_and_sigmoid_are_bf16_before_multiplication():
    """Three equiprobable rows expose probability rounding; odd columns expose gate rounding."""
    stage = AttnBack(KERNEL_TEST_CONFIG)
    kw = {"device": "cuda", "dtype": torch.bfloat16}
    q, gate = torch.zeros(16, 256, **kw), torch.zeros(4096, **kw)
    keys, values = torch.zeros(2, 4, 256, **kw), torch.zeros(2, 4, 256, **kw)
    values[:, 0] = 5
    gate[1::2] = -1
    groups = torch.full((512,), -1, device="cuda", dtype=torch.int32)
    pos = torch.tensor([2], device="cuda", dtype=torch.int32)
    w = SimpleNamespace(o=torch.eye(2048, 4096, **kw))
    out = torch.empty(2048, **kw)
    stage(w, q, gate, keys, values, groups, pos, out)
    pv = (torch.ones((), **kw) / 3) * 5
    expected = pv * gate[:2048].sigmoid()
    assert expected[0] != torch.full((), 5.0, **kw) / 3 * 0.5  # FP32 probabilities
    assert expected[1] != (pv.float() * gate[1].float().sigmoid()).bfloat16()  # FP32 sigmoid
    torch.testing.assert_close(out, expected, atol=0, rtol=0)
