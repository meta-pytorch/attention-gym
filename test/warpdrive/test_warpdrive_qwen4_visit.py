"""One whole layer visit must publish exactly the residual its standalone halves exchange."""

import pytest
import torch

from attn_gym.warpdrive.examples.qwen4_megakernel import (
    gdn_half,
    geometry,
    indexed_half,
    mlp_half,
    ref,
)
from attn_gym.warpdrive.examples.qwen4_megakernel.visit_kernel import Visit, compile_visit

pytestmark = pytest.mark.skipif(
    not geometry.runs_on(torch.device("cuda")), reason="Qwen4 cooperative visits require SM100"
)


@torch.no_grad()
@pytest.mark.parametrize("linear", [True, False], ids=["gdn", "indexed"])
@pytest.mark.parametrize("checked", [False, True], ids=["production", "checked"])
def test_visit_matches_both_halves_and_reuses_compile(linear, checked):
    c = ref.KERNEL_TEST_CONFIG
    layer = ref.random_weights(c).layers[0 if linear else 3]
    h = torch.empty(c.hc_size, dtype=torch.bfloat16, device="cuda")
    split, expected, actual = (torch.empty_like(h) for _ in range(3))
    pos = torch.zeros(1, device="cuda", dtype=torch.int32)
    mlp = mlp_half.MlpHalf(c, checked=checked)
    # The same binary serves a one-group cache and a later capacity that wraps both rings.
    for max_len in (4, 36):
        visit = Visit(c, linear=linear, max_len=max_len, checked=checked)
        half = (
            gdn_half.GdnHalf(c, checked=checked)
            if linear
            else indexed_half.IndexedHalf(c, max_len=max_len, checked=checked)
        )
        caches = []
        for _ in range(2):
            cache = ref.Qwen4Cache.empty(c, max_len)
            views = (
                (cache.conv[0], cache.state[0])
                if linear
                else (cache.k[0], cache.v[0], cache.index_k[0], cache.index_groups[0])
            )
            for t in views:
                t.fill_(float("nan"))
            caches.append(views)
        for t in range(max_len):
            pos.fill_(t)
            h.normal_()
            half(layer.attn_hc, layer.mixer, *caches[0], h, pos, split)
            mlp(layer.mlp_hc, layer.moe, split, expected)
            visit(layer, caches[1], h, pos, actual)
            torch.testing.assert_close(
                visit.launch.values("residual"), split.float(), rtol=0, atol=0
            )
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        for staged_cache, visit_cache in zip(*caches):
            torch.testing.assert_close(visit_cache, staged_cache, rtol=0, atol=0, equal_nan=True)
        if max_len == 4:
            first_size = compile_visit.cache_info().currsize
        else:
            assert compile_visit.cache_info().currsize == first_size
