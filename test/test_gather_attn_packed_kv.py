"""The FA4 adapter's KV permutation preserves values, gradients, and capacity isolation."""

import pytest
import torch

packing = pytest.importorskip("attn_gym.sparse.gather_attn.impl.packed_kv")
pack_kv = packing.launch_pack_kv
unpack_kv = packing.launch_unpack_kv
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _reference_pack(local, sparse, q_offsets, k_offsets):
    parts = []
    for qs, qe, ks, ke in zip(q_offsets, q_offsets[1:], k_offsets, k_offsets[1:]):
        parts.extend((local[0, 0, qs:qe], sparse[0, 0, ks:ke]))
    parts.extend((local[0, 0, q_offsets[-1] :], sparse[0, 0, k_offsets[-1] :]))
    return torch.cat(parts).unsqueeze(1)


@pytest.mark.parametrize(
    "tokens,candidates,q_offsets,k_offsets,dim,strided",
    [
        (7, 5, [0, 0, 2, 2, 5], [0, 0, 1, 1, 3], 16, True),
        (4, 2, [0, 1, 4], [0, 1, 2], 512, False),
        (0, 0, [0, 0, 0, 0], [0, 0, 0, 0], 8, False),
        (3, 0, [0, 0, 2], [0, 0, 0], 8, True),
        (3, 2, [0, 0, 0], [0, 0, 0], 8, False),
    ],
)
def test_packed_kv_permutation_and_inverse(tokens, candidates, q_offsets, k_offsets, dim, strided):
    torch.manual_seed(21)

    def make(length):
        if strided:
            tensor = torch.randn(1, 1, length * 2, dim * 2, device="cuda")[:, :, ::2, ::2]
        else:
            tensor = torch.randn(1, 1, length, dim, device="cuda")
        return tensor.requires_grad_()

    local, sparse = make(tokens), make(candidates)
    cu_q = torch.tensor(q_offsets, device="cuda", dtype=torch.int32)
    cu_k = torch.tensor(k_offsets, device="cuda", dtype=torch.int32)
    actual, extended_q, combined_k = pack_kv(local, sparse, cu_q, cu_k)
    expected = _reference_pack(local, sparse, q_offsets, k_offsets)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert actual.is_contiguous()
    assert extended_q.tolist() == [*q_offsets, tokens]
    assert combined_k.tolist() == [
        *(q + k for q, k in zip(q_offsets, k_offsets)),
        tokens + candidates,
    ]
    grad = torch.randn_like(actual)
    expected_grads = torch.autograd.grad(expected, (local, sparse), grad)
    actual_grads = unpack_kv(grad, local.shape, sparse.shape, cu_q, cu_k)
    for result, reference in zip(actual_grads, expected_grads):
        torch.testing.assert_close(result, reference, atol=0, rtol=0)

    packed_only, no_q, no_k = pack_kv(local, sparse, cu_q, cu_k, build_cu_seqlens=False)
    assert no_q is None and no_k is None
    torch.testing.assert_close(packed_only, expected, atol=0, rtol=0)

    cast_grads = unpack_kv(grad, local.shape, sparse.shape, cu_q, cu_k, dtype=torch.bfloat16)
    for result, reference in zip(cast_grads, expected_grads, strict=True):
        assert result.dtype == torch.bfloat16
        assert result.is_contiguous()
        torch.testing.assert_close(result, reference.to(torch.bfloat16), atol=0, rtol=0)


def test_packed_kv_reuses_kernel_across_lengths(triton_compiles):
    """New token, candidate and document counts reuse the single- or multi-document kernel."""
    # Triton specializes integers equal to 1 and multiples of 16; cover both and neither.
    for tokens, documents in ((1, 1), (1024, 16), (1031, 3), (1040, 1)):
        cu_q = torch.linspace(0, tokens, documents + 1, device="cuda").to(torch.int32)
        cu_k = cu_q // 3
        local = torch.randn(1, 1, tokens, 24, device="cuda", requires_grad=True)
        sparse = torch.randn(1, 1, tokens // 3, 24, device="cuda", requires_grad=True)
        packed, _, _ = pack_kv(local, sparse, cu_q, cu_k)
        pack_kv(local, sparse, cu_q, cu_k, build_cu_seqlens=False)
        unpack_kv(torch.ones_like(packed), local.shape, sparse.shape, cu_q, cu_k)
        unpack_kv(torch.ones_like(packed), local.shape, sparse.shape, cu_q, cu_k, dtype=torch.bfloat16)
    # Packing (with/without cu_seqlens) and unpacking (same/cast dtype) each build one
    # binary for one document and one for several.
    assert triton_compiles["_pack_kv_kernel"] == 8


def test_packed_kv_replay_changes_document_boundaries():
    torch.manual_seed(22)
    local = torch.randn(1, 1, 7, 16, device="cuda", requires_grad=True)
    sparse = torch.randn(1, 1, 5, 16, device="cuda", requires_grad=True)
    cu_q = torch.tensor([0, 0, 2, 5], dtype=torch.int32, device="cuda")
    cu_k = torch.tensor([0, 0, 1, 3], dtype=torch.int32, device="cuda")
    grad = torch.randn(12, 1, 16, device="cuda")

    def run():
        packed, q, k = pack_kv(local, sparse, cu_q, cu_k)
        return packed, q, k, *unpack_kv(grad, local.shape, sparse.shape, cu_q, cu_k)

    for _ in range(3):
        run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = run()
    for q_offsets, k_offsets in (([0, 1, 1, 6], [0, 1, 2, 4]), ([0, 0, 0, 0], [0, 0, 0, 0])):
        cu_q.copy_(torch.tensor(q_offsets, dtype=torch.int32, device="cuda"))
        cu_k.copy_(torch.tensor(k_offsets, dtype=torch.int32, device="cuda"))
        graph.replay()
        expected = _reference_pack(local, sparse, q_offsets, k_offsets)
        expected_grads = torch.autograd.grad(expected, (local, sparse), grad)
        torch.testing.assert_close(actual[0], expected, atol=0, rtol=0)
        assert actual[1].tolist() == [*q_offsets, 7]
        assert actual[2].tolist() == [*(q + k for q, k in zip(q_offsets, k_offsets)), 12]
        for result, reference in zip(actual[3:], expected_grads):
            torch.testing.assert_close(result, reference, atol=0, rtol=0)


def test_packed_kv_active_addresses_beyond_int32():
    if torch.cuda.mem_get_info()[0] < 8 * 2**30:
        pytest.skip("wide permutation test needs 4 GiB plus headroom")
    stride = 2**31 + 1
    local = torch.empty_strided((1, 1, 2, 8), (0, 0, stride, 1), dtype=torch.bfloat16, device="cuda")
    values = torch.arange(16, dtype=torch.bfloat16, device="cuda").reshape(1, 1, 2, 8)
    local.copy_(values)
    local.requires_grad_()
    sparse = torch.empty(1, 1, 0, 8, dtype=torch.bfloat16, device="cuda", requires_grad=True)
    cu_q = torch.tensor([0, 1, 2], device="cuda", dtype=torch.int32)
    cu_k = torch.zeros_like(cu_q)
    packed, _, _ = pack_kv(local, sparse, cu_q, cu_k)
    torch.testing.assert_close(packed, values.reshape(2, 1, 8), atol=0, rtol=0)
    # Reuse the same wide allocation as an independently strided incoming gradient.
    grad = local.detach().as_strided((2, 1, 8), (stride, 8, 1))
    grad_local, grad_sparse = unpack_kv(grad, local.shape, sparse.shape, cu_q, cu_k)
    torch.testing.assert_close(grad_local, values, atol=0, rtol=0)
    assert grad_sparse.shape == sparse.shape
