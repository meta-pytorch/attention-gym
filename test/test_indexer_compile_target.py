"""CuTe indexer builds must run on the query GPU, not the DSL's default architecture."""

import pytest
import torch

from attn_gym.sparse import paged_lightning_indexer
from attn_gym.testing.indexer import assert_paged_indexer_selection, make_paged_indexer_test_inputs


@pytest.mark.parametrize("persist", [True, False])
def test_paged_cute_cross_compiles_for_query_device(
    requires_blackwell, monkeypatch, tmp_path, persist
):
    pytest.importorskip("cutlass")
    from cutlass.cutlass_dsl import CuTeDSL

    from attn_gym.sparse.indexer.impl.cute import _compile_topk_kernel
    from attn_gym.sparse.indexer.impl.paged_score_warpdrive import compile_paged_score

    compilers = (compile_paged_score, _compile_topk_kernel)

    # Model an SM80 ordinal 0 on an otherwise single-GPU test worker.
    envar = CuTeDSL._get_dsl().envar
    monkeypatch.setattr(envar, "arch", "sm_80")
    monkeypatch.setattr(envar, "keep_ptx", True)
    monkeypatch.setattr(envar, "dump_dir", str(tmp_path))
    monkeypatch.delenv("CUTE_DSL_ARCH", raising=False)
    monkeypatch.setenv("WARPDRIVE_CACHE_DIR", str(tmp_path))
    monkeypatch.setenv("CUTE_DSL_NO_CACHE", "0" if persist else "1")
    for compile_fn in compilers:
        compile_fn.cache_clear()
    try:
        args = make_paged_indexer_test_inputs((1,) * 16, (8192 * 4,) * 16)
        selected = paged_lightning_indexer(*args, topk=7, kernel_options={"backend": "cute"})
        assert_paged_indexer_selection(args, selected, 7)
        major, minor = torch.cuda.get_device_capability(args[0].device)
        for prefix in ("paged_warpdrive_score", "indexer_topk"):
            (ptx,) = tmp_path.glob(f"{prefix}*.ptx")
            assert f".target sm_{major}{minor}a" in ptx.read_text()
        if persist:
            for compile_fn in compilers:
                compile_fn.cache_clear()
            selected = paged_lightning_indexer(*args, topk=7, kernel_options={"backend": "cute"})
            assert_paged_indexer_selection(args, selected, 7)
            assert all(compile_fn.cache_info().misses == 0 for compile_fn in compilers)
    finally:
        for compile_fn in compilers:
            compile_fn.cache_clear()


@pytest.mark.parametrize("backend", [None, "cute"])
def test_paged_generic_target_keeps_scoring_across_capacity_threshold(
    requires_blackwell, monkeypatch, backend
):
    pytest.importorskip("cutlass.cute")
    monkeypatch.setenv("CUTE_DSL_ARCH", "sm_100")
    query, keys, weights, table, offsets, lengths = make_paged_indexer_test_inputs(
        (1,), (8,), compress_ratio=1
    )
    query.fill_(1)
    weights.fill_(1)
    keys.zero_()
    keys[table[0, 0], :8, 0] = torch.arange(8, dtype=keys.dtype, device=keys.device)
    # Only the reservation grows; the eight visible candidates and their physical page stay fixed.
    for pages in (512, 513):
        reserved = torch.nn.functional.pad(table, (0, pages - table.shape[1]), value=-1)
        ids = paged_lightning_indexer(
            query,
            keys,
            weights,
            reserved,
            offsets,
            lengths,
            topk=7,
            compress_ratio=1,
            kernel_options={"backend": backend} if backend else None,
        )
        assert ids.sort().values.tolist() == [[1, 2, 3, 4, 5, 6, 7]]
