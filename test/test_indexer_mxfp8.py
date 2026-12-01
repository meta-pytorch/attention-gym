"""Explicit-scale MXFP8 public semantics and compiler/registration contracts."""

import pytest
import torch
from torch._dynamo.testing import CompileCounterWithBackend

from attn_gym.sparse.indexer import lightning_indexer
from attn_gym.sparse.indexer.ops import _indexer_op
from attn_gym.testing.indexer import (
    ScaledIndexerInputs,
    assert_indexer_selection,
    assert_mxfp8_score_row,
    make_indexer_mxfp8_test_inputs,
)


def require_mxfp8_cuda() -> None:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in (
        (10, 0),
        (10, 3),
    ):
        pytest.skip("MXFP8 indexer requires SM100 or SM103")
    pytest.importorskip("cutlass.cute")


def check_result(
    actual: torch.Tensor, inputs: ScaledIndexerInputs, topk: int, causal: bool, ratio: int
) -> None:
    assert_indexer_selection(
        actual, **inputs._asdict(), topk=topk, causal=causal, compress_ratio=ratio
    )


def test_fused_unscaled_e4m3_rejected_before_empty_output():
    require_mxfp8_cuda()
    q = torch.zeros(1, 2, 32, 128, device="cuda").to(torch.float8_e4m3fn)
    with pytest.raises(ValueError, match="requires both q_scale and k_scale"):
        lightning_indexer(q, q[:, :, 0], q[..., 0], topk=0, kernel_options={"backend": "cute"})


def test_mxfp8_reference_keeps_fp32_dots_under_autocast():
    q = torch.full((1, 2, 1, 32), 448.0).to(torch.float8_e4m3fn)
    k = torch.ones(1, 2, 32)
    k[:, 0] = 448
    k = k.to(q.dtype)
    weights = torch.ones(1, 2, 1)
    qs = torch.ones(1, 2, 1, 1).to(torch.float8_e8m0fnu)
    ks = torch.tensor([2.0**-16, 1.0]).view(1, 2, 1).to(qs.dtype)
    # Key 0's unscaled dot overflows FP16, but its scaled dot is 98, versus key 1's 14336.
    with torch.autocast("cpu", dtype=torch.float16):
        actual = lightning_indexer(q, k, weights, 1, impl="reference", scales=(qs, ks))
    assert (actual == 1).all()


@pytest.mark.parametrize("route", ["reference", "cute"])
def test_mxfp8_opposite_scale_exponents(route):
    device = "cpu" if route == "reference" else "cuda"
    if route != "reference":
        require_mxfp8_cuda()
    # 448 * 2**120 overflows FP32, but the block-scale product is one.
    q = torch.full((1, 2, 32, 128), 448.0, device=device).to(torch.float8_e4m3fn)
    k = torch.ones((1, 2, 128), device=device)
    k[:, 1] = 2
    inputs = ScaledIndexerInputs(
        q,
        k.to(q.dtype),
        torch.ones(q.shape[:-1], device=device),
        torch.full((1, 2, 32, 4), 2.0**120, device=device).to(torch.float8_e8m0fnu),
        torch.full((1, 2, 4), 2.0**-120, device=device).to(torch.float8_e8m0fnu),
    )
    kwargs = (
        {"impl": "reference"} if route == "reference" else {"kernel_options": {"backend": route}}
    )
    actual = lightning_indexer(**inputs.kwargs(), topk=1, **kwargs)
    # Candidate 1 has twice the score of candidate 0 for both queries.
    torch.testing.assert_close(actual, torch.ones_like(actual), rtol=0, atol=0)
    with pytest.raises(AssertionError, match="regret"):
        check_result(torch.zeros_like(actual), inputs, 1, False, 1)


@pytest.mark.parametrize("impl", ["reference", "fused"])
def test_mxfp8_fp32_weight_bits_decide_strict_winner(impl):
    if impl == "fused":
        require_mxfp8_cuda()
    device = "cpu" if impl == "reference" else "cuda"
    q = torch.zeros(1, 2, 32, 128, device=device)
    q[:, :, :2, 0] = q[:, :, 2, 1] = 1
    k = torch.zeros(1, 2, 128, device=device)
    k[0, 0, 0] = k[0, 1, 1] = 1
    w = torch.zeros(1, 2, 32, device=device)
    w[:, :, 0], w[:, :, 1], w[:, :, 2] = 1 + 2**-11, -1, 2**-12
    indices = lightning_indexer(
        q.to(torch.float8_e4m3fn),
        k.to(torch.float8_e4m3fn),
        w,
        1,
        impl=impl,
        scales=(
            torch.ones(1, 2, 32, 4, device=device).to(torch.float8_e8m0fnu),
            torch.ones(1, 2, 4, device=device).to(torch.float8_e8m0fnu),
        ),
    )
    # The head sum for key 0 is 2^-11 versus key 1's 2^-12; narrowing weights flips them.
    assert indices.flatten().tolist() == [0, 0]


@pytest.mark.parametrize("case", ["underflow", "cancellation"])
def test_mxfp8_score_oracle_allows_fp32_rounding(case):
    q, k, w = torch.zeros(32, 128), torch.zeros(1, 128), torch.zeros(32)
    qs, ks = torch.ones(32, 4), torch.ones(1, 4)
    if case == "underflow":
        # A 2^-150 block dot rounds to zero before the large weight applies.
        q[0, 0] = k[0, 0] = 2.0**-9
        qs[0, 0] = ks[0, 0] = 2.0**-66
        w[0] = 2.0**120
        actual, corrupt = 0.0, 2.0**-30
    else:
        # In one of the four FP32 head chains (2^24 + 1) - 1 rounds to 2^24 - 1.
        # Across chains the exact sum is zero; the four-chain normalized score is -2.
        q.fill_(1)
        k[0].fill_(1)
        w[[0, 1, 4, 8]] = torch.tensor([2.0**24, -(2.0**24), 1, -1])
        actual, corrupt = -2.0, 1024.0
    q, k = q.to(torch.float8_e4m3fn), k.to(torch.float8_e4m3fn)
    qs, ks = qs.to(torch.float8_e8m0fnu), ks.to(torch.float8_e8m0fnu)
    assert_mxfp8_score_row(torch.tensor([actual]), q, k, w, qs, ks)
    with pytest.raises(AssertionError):
        assert_mxfp8_score_row(torch.tensor([corrupt]), q, k, w, qs, ks)
    with pytest.raises(AssertionError):
        assert_mxfp8_score_row(torch.tensor([2.0**-149]), q, torch.zeros_like(k), w, qs, ks)


def test_mxfp8_oracle_requires_strict_winner_among_cutoff_ties():
    q = torch.ones(1, 3, 1, 32).to(torch.float8_e4m3fn)
    k = torch.ones(1, 3, 32).to(q.dtype)
    inputs = ScaledIndexerInputs(
        q,
        k,
        torch.ones(1, 3, 1),
        torch.ones(1, 3, 1, 1).to(torch.float8_e8m0fnu),
        torch.tensor([4, 1, 1]).view(1, 3, 1).to(torch.float8_e8m0fnu),
    )

    def check_ids(ids):
        actual = torch.tensor(ids, dtype=torch.int32).repeat(1, 3, 1)
        check_result(actual, inputs, 2, False, 1)

    for tied_id in (1, 2):
        check_ids([tied_id, 0])
    with pytest.raises(AssertionError, match="selection regret"):
        check_ids([1, 2])


def test_mxfp8_reference_query_and_key_group_scales_choose_different_keys():
    # Only K[0]'s first group and K[1]'s second group contribute. Their scaled
    # dots are proportional to (4, 2) for the first query and (4, 8) for the second.
    q = torch.ones(1, 2, 1, 64).to(torch.float8_e4m3fn)
    k = torch.eye(2).repeat_interleave(32, dim=-1)[None].to(q.dtype)
    qs = torch.tensor([[1.0, 2.0], [1.0, 8.0]]).view(1, 2, 1, 2).to(torch.float8_e8m0fnu)
    ks = torch.tensor([[[4.0, 0.25], [0.25, 1.0]]]).to(qs.dtype)
    indices = lightning_indexer(
        q,
        k,
        torch.ones(1, 2, 1),
        1,
        impl="reference",
        scales=(qs, ks),
        kernel_options={"backend": "triton", "batch_invariant": True},
    )
    assert indices.flatten().tolist() == [0, 1]


@pytest.mark.parametrize("weights_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("causal,ratio", [(False, 1), (True, 1), (True, 4)])
def test_mxfp8_reference_scales(weights_dtype, causal, ratio):
    inputs = make_indexer_mxfp8_test_inputs(
        17, 3, 64, weights_dtype, compress_ratio=ratio, device="cpu"
    )
    actual = lightning_indexer(
        **inputs.kwargs(), topk=3, causal=causal, compress_ratio=ratio, impl="reference"
    )
    check_result(actual, inputs, 3, causal, ratio)


@pytest.mark.parametrize(
    "fault,error,message",
    [
        ("missing_q", TypeError, "tuple of tensors"),
        ("missing_k", TypeError, "tuple of tensors"),
        ("q_shape", ValueError, "q_scale must have shape"),
        ("k_shape", ValueError, "k_scale must have shape"),
        ("q_dtype", TypeError, "q_scale must have dtype float8_e8m0fnu"),
        ("k_dtype", TypeError, "k_scale must have dtype float8_e8m0fnu"),
        ("q_device", ValueError, "q_scale must be on the same device"),
        ("k_device", ValueError, "k_scale must be on the same device"),
        ("not_tensor", TypeError, "tuple of tensors"),
        ("weights_dtype", TypeError, "BF16 or FP32 weights"),
        ("bf16_with_scales", ValueError, "only supported for MXFP8"),
    ],
)
def test_mxfp8_scale_metadata_rejected(fault, error, message):
    values = make_indexer_mxfp8_test_inputs(8, 2, 64, torch.bfloat16, device="cpu")._asdict()
    match fault:
        case "missing_q":
            values["q_scale"] = None
        case "missing_k":
            values["k_scale"] = None
        case "q_shape":
            values["q_scale"] = values["q_scale"][..., :1]
        case "k_shape":
            values["k_scale"] = values["k_scale"][..., None]
        case "q_dtype":
            values["q_scale"] = values["q_scale"].float()
        case "k_dtype":
            values["k_scale"] = values["k_scale"].float()
        case "q_device":
            values["q_scale"] = values["q_scale"].to("meta")
        case "k_device":
            values["k_scale"] = values["k_scale"].to("meta")
        case "not_tensor":
            values["q_scale"] = 1.0
        case "weights_dtype":
            values["weights"] = values["weights"].half()
        case "bf16_with_scales":
            values["q"] = values["q"].bfloat16()
            values["k"] = values["k"].bfloat16()
    scales = (values.pop("q_scale"), values.pop("k_scale"))
    with pytest.raises(error, match=message):
        lightning_indexer(**values, scales=scales, topk=2, impl="reference")


@pytest.mark.parametrize(
    "weights_dtype,heads,ratio", [(torch.bfloat16, 32, 1), (torch.float32, 64, 4)]
)
def test_mxfp8_public_matches_reference(weights_dtype, heads, ratio):
    require_mxfp8_cuda()
    inputs = make_indexer_mxfp8_test_inputs(129, heads, 128, weights_dtype, compress_ratio=ratio)
    actual = lightning_indexer(
        **inputs.kwargs(),
        topk=7,
        causal=True,
        compress_ratio=ratio,
        kernel_options={"backend": "cute"},
    )
    check_result(actual, inputs, 7, True, ratio)


def test_fused_mxfp8_rejects_batch_invariant():
    require_mxfp8_cuda()
    inputs = make_indexer_mxfp8_test_inputs(17, 32, 128, torch.float32)
    with pytest.raises(ValueError, match="MXFP8.*batch_invariant=False"):
        lightning_indexer(**inputs.kwargs(), topk=3, kernel_options={"batch_invariant": True})


@pytest.mark.parametrize("weights_dtype", [torch.bfloat16, torch.float32])
def test_mxfp8_registration(weights_dtype):
    require_mxfp8_cuda()
    inputs = make_indexer_mxfp8_test_inputs(65, 32, 128, weights_dtype, compress_ratio=4)
    inputs.weights.requires_grad_()
    # Selecting all candidates has stable order for AOT opcheck's exact comparison.
    # SchemaCheckMode uses allclose, whose FP8 mul_cuda path is unimplemented.
    # Check input mutation bytewise and retain the other registration utilities.
    before = [tensor.detach().view(torch.uint8).clone() for tensor in inputs]
    torch.library.opcheck(
        _indexer_op,
        (inputs.q, inputs.k, inputs.weights, 16, True, 4, "cute"),
        {"q_scale": inputs.q_scale, "k_scale": inputs.k_scale},
        test_utils=("test_autograd_registration", "test_faketensor", "test_aot_dispatch_dynamic"),
    )
    actual = lightning_indexer(
        **inputs.kwargs(),
        topk=16,
        causal=True,
        compress_ratio=4,
        kernel_options={"backend": "cute"},
    )
    for tensor, saved in zip(inputs, before):
        torch.testing.assert_close(tensor.detach().view(torch.uint8), saved, rtol=0, atol=0)
        assert actual.untyped_storage().data_ptr() != tensor.untyped_storage().data_ptr()
    assert not actual.requires_grad and actual.grad_fn is None
    check_result(actual, inputs, 16, True, 4)


def test_mxfp8_dynamic_fullgraph_and_scale_replay():
    require_mxfp8_cuda()
    counter = CompileCounterWithBackend("inductor")
    compiled = torch.compile(lightning_indexer, fullgraph=True, dynamic=True, backend=counter)
    for tokens in (65, 129):
        inputs = make_indexer_mxfp8_test_inputs(
            tokens, 32, 128, torch.float32, batch=3, compress_ratio=4
        )
        actual = compiled(**inputs.kwargs(), topk=7, causal=True, compress_ratio=4)
        check_result(actual, inputs, 7, True, 4)
    assert counter.frame_count == 1

    def run():
        return lightning_indexer(**inputs.kwargs(), topk=7, causal=True, compress_ratio=4)

    run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = run()
    for seed in (89, 90):
        updated = make_indexer_mxfp8_test_inputs(
            129, 32, 128, torch.float32, batch=3, compress_ratio=4, seed=seed
        )
        inputs.q_scale.copy_(updated.q_scale)
        inputs.k_scale.copy_(updated.k_scale)
        graph.replay()
        check_result(actual, inputs, 7, True, 4)


def test_only_native_mxfp8_cache_tracks_scale_copy():
    from pathlib import Path

    from attn_gym.sparse.indexer.impl import cute
    from attn_gym.warpdrive.cache._key import module_closure

    ordinary = Path(cute.__file__)
    mx = ordinary.with_name("cute_score_mxfp8.py")
    scale_copy = ordinary.with_name("mxfp8_scale_copy.py")
    assert not {mx, scale_copy}.intersection(module_closure(ordinary))
    assert scale_copy in module_closure(mx)


def test_mxfp8_reuses_score_compile_across_weight_strides():
    require_mxfp8_cuda()
    from attn_gym.sparse.indexer.impl.cute_score_mxfp8 import _compile_mxfp8_kernel

    inputs = make_indexer_mxfp8_test_inputs(65, 32, 128, torch.bfloat16, compress_ratio=4)
    _compile_mxfp8_kernel.cache_clear()
    for weights in (inputs.weights, inputs.weights.transpose(1, 2).contiguous().transpose(1, 2)):
        x = inputs._replace(weights=weights)
        actual = lightning_indexer(**x.kwargs(), topk=7, causal=True, compress_ratio=4)
        check_result(actual, x, 7, True, 4)
    info = _compile_mxfp8_kernel.cache_info()
    assert info.currsize == 1 and info.hits + info.misses == 2


@pytest.mark.parametrize("operand", ["q_scale", "k_scale"])
def test_mxfp8_scale_wide_singleton_stride(operand):
    require_mxfp8_cuda()
    inputs = make_indexer_mxfp8_test_inputs(65, 32, 128, torch.bfloat16, batch=1, compress_ratio=4)
    scale = getattr(inputs, operand)
    scale = scale.as_strided(scale.shape, (2**31 + 1, *scale.stride()[1:]))
    inputs = inputs._replace(**{operand: scale})
    actual = lightning_indexer(**inputs.kwargs(), topk=7, causal=True, compress_ratio=4)
    check_result(actual, inputs, 7, True, 4)


@pytest.mark.parametrize(
    "q_packed,k_packed,fallback_layout",
    [
        (True, True, "misaligned"),
        (True, False, "misaligned"),
        (False, True, "misaligned"),
        (False, False, "misaligned"),
        (True, False, "group_stride"),
        (False, True, "group_stride"),
        (False, False, "group_stride"),
    ],
)
def test_mxfp8_cute_scale_specialization(monkeypatch, q_packed, k_packed, fallback_layout):
    require_mxfp8_cuda()
    from attn_gym.sparse.indexer.impl import cute_score_mxfp8

    inputs = make_indexer_mxfp8_test_inputs(65, 32, 128, torch.float32, compress_ratio=4)
    for name, packed in (("q_scale", q_packed), ("k_scale", k_packed)):
        if packed:
            continue
        scale = getattr(inputs, name)
        if fallback_layout == "misaligned":
            storage = torch.empty(scale.numel() + 1, dtype=scale.dtype, device=scale.device)
            replacement = storage[1:].view(scale.shape)
        else:
            storage = torch.empty(
                (*scale.shape[:-1], scale.shape[-1] * 2), dtype=scale.dtype, device=scale.device
            )
            replacement = storage[..., ::2]
        replacement.copy_(scale)
        inputs = inputs._replace(**{name: replacement})

    compile_scores = cute_score_mxfp8._compile_mxfp8_scores
    flags = []

    def record_compile(*args):
        flags.append(args[-2:])
        return compile_scores(*args)

    monkeypatch.setattr(cute_score_mxfp8, "_compile_mxfp8_scores", record_compile)
    actual = lightning_indexer(
        **inputs.kwargs(),
        topk=7,
        causal=True,
        compress_ratio=4,
        kernel_options={"backend": "cute"},
    )
    assert flags == [(q_packed, k_packed)]
    check_result(actual, inputs, 7, True, 4)


@pytest.mark.parametrize("heads,dim", [(16, 128), (32, 64)])
def test_mxfp8_fused_domain_rejected(heads, dim):
    require_mxfp8_cuda()
    inputs = make_indexer_mxfp8_test_inputs(65, heads, dim, torch.bfloat16, compress_ratio=4)
    with pytest.raises(ValueError, match="MXFP8.*H.*D"):
        lightning_indexer(**inputs.kwargs(), topk=7, causal=True, compress_ratio=4)


def test_mxfp8_group_size_rejected():
    inputs = make_indexer_mxfp8_test_inputs(8, 2, 64, torch.bfloat16, device="cpu")
    inputs = inputs._replace(q=inputs.q[..., :48], k=inputs.k[..., :48])
    with pytest.raises(ValueError, match="divisible by 32"):
        lightning_indexer(**inputs.kwargs(), topk=3, impl="reference")


def test_mxfp8_default_route():
    require_mxfp8_cuda()
    inputs = make_indexer_mxfp8_test_inputs(65, 32, 128, torch.bfloat16, compress_ratio=4)
    actual = lightning_indexer(**inputs.kwargs(), topk=7, causal=True, compress_ratio=4)
    check_result(actual, inputs, 7, True, 4)


@pytest.mark.parametrize("wide", [False, True])
@pytest.mark.parametrize("weight_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize(
    "packed_q,packed_k", [(False, False), (False, True), (True, False), (True, True)]
)
def test_production_mxfp8_fake_signature(monkeypatch, wide, weight_dtype, packed_q, packed_k):
    """Inspect production fake promises, rather than a mirrored test compiler."""
    pytest.importorskip("cutlass.cute")
    from attn_gym.sparse.indexer.impl import cute_score_mxfp8 as impl

    monkeypatch.setattr(impl, "_compile_mxfp8_kernel", impl._compile_mxfp8_kernel.__wrapped__)
    monkeypatch.setattr(impl, "compile_tvm_ffi", lambda operation, *args, **kwargs: args)
    q, k, weights, qs, ks, scores, *_ = impl._compile_mxfp8_scores(
        weight_dtype, 32, 128, True, 4, wide, packed_q, packed_k
    )
    width = 64 if wide else 32
    for tensor in (q, k):
        assert tensor._assumed_align == 16
        assert tensor.stride[-1] == 1
        assert all(s.width == width and s.divisibility == 16 for s in tensor.stride[:-1])
    assert weights._assumed_align == torch.empty((), dtype=weight_dtype).element_size()
    assert all(s.width == width and s.divisibility == 1 for s in weights.stride)
    for tensor, packed in ((qs, packed_q), (ks, packed_k)):
        assert tensor.shape[-1] == 4
        assert tensor._assumed_align == (4 if packed else 1)
        if packed:
            assert tensor.stride[-1] == 1
        dynamic = tensor.stride[:-1] if packed else tensor.stride
        assert all(s.width == width and s.divisibility == (4 if packed else 1) for s in dynamic)
    assert scores.stride[-1] == 1
    assert scores.stride[0].width == width


@pytest.mark.parametrize("topk", [0, 3])
def test_mxfp8_packed_rejected(topk):
    require_mxfp8_cuda()
    inputs = make_indexer_mxfp8_test_inputs(17, 32, 128, torch.bfloat16, batch=1)
    offsets = torch.tensor([0, 8, 17], device="cuda", dtype=torch.int32)
    with pytest.raises(ValueError, match="MXFP8.*packed cu_seqlens"):
        lightning_indexer(
            **inputs.kwargs(),
            topk=topk,
            cu_seqlens=offsets,
            cu_seqlens_k=offsets,
        )
    with pytest.raises(ValueError, match="MXFP8.*packed cu_seqlens"):
        _indexer_op(
            inputs.q,
            inputs.k,
            inputs.weights,
            topk,
            False,
            1,
            "cute",
            cu_seqlens=offsets,
            cu_seqlens_k=offsets,
            q_scale=inputs.q_scale,
            k_scale=inputs.k_scale,
        )


@pytest.mark.usefixtures("fresh_compile_cache")
@pytest.mark.parametrize("ties", [False, True])
def test_mxfp8_deterministic_selection(ties, deterministic_algorithms):
    require_mxfp8_cuda()
    inputs = make_indexer_mxfp8_test_inputs(65, 32, 128, torch.float32, batch=1, compress_ratio=4)
    if ties:
        inputs.weights.zero_()
    compiled = torch.compile(lightning_indexer, fullgraph=True)
    expected = None
    for select in (lightning_indexer, compiled, lightning_indexer):
        actual = select(
            **inputs.kwargs(),
            topk=7,
            causal=True,
            compress_ratio=4,
        )
        check_result(actual, inputs, 7, True, 4)
        if expected is not None:
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        expected = actual.clone()
        padded = actual.masked_fill(actual < 0, inputs.k.shape[1])
        torch.testing.assert_close(padded, padded.sort(-1).values, rtol=0, atol=0)
        if ties:
            lowest = torch.arange(7, dtype=torch.int32, device="cuda").expand(1, 65, 7)
            visible = torch.arange(1, 66, device="cuda").view(1, 65, 1) // 4
            torch.testing.assert_close(
                actual, lowest.masked_fill(lowest >= visible, -1), rtol=0, atol=0
            )


def test_mxfp8_private_op_positional_tail():
    require_mxfp8_cuda()
    inputs = make_indexer_mxfp8_test_inputs(65, 32, 128, torch.bfloat16, compress_ratio=4)
    args = (
        inputs.q,
        inputs.k,
        inputs.weights,
        7,
        True,
        4,
        "cute",
        None,
        None,
        inputs.q_scale,
        inputs.k_scale,
    )
    actual = _indexer_op(*args)
    check_result(actual, inputs, 7, True, 4)


@pytest.mark.parametrize(
    "tokens,ratio,topk",
    [(3, 4, 1), (4, 1, 4), (4, 1, 0), (4, 1, 1)],
    ids=["empty-pool", "all-selected", "empty-output", "partial"],
)
def test_mxfp8_triton_rejected(tokens, ratio, topk):
    if not torch.cuda.is_available() or torch.version.hip:
        pytest.skip("NVIDIA CUDA required")
    inputs = make_indexer_mxfp8_test_inputs(tokens, 32, 128, torch.bfloat16, compress_ratio=ratio)
    with pytest.raises(
        ValueError, match=r"fused MXFP8 scoring requires the CuTe backend \(SM100 or SM103\)"
    ):
        lightning_indexer(
            **inputs.kwargs(),
            topk=topk,
            causal=True,
            compress_ratio=ratio,
            kernel_options={"backend": "triton"},
        )


def test_mxfp8_private_op_fake_signature():
    import inspect

    from attn_gym.sparse.indexer import ops

    arguments = _indexer_op._schema.arguments
    names = [argument.name for argument in arguments]
    positional = [argument.name for argument in arguments if not argument.kwarg_only]
    assert positional[-4:] == ["cu_seqlens", "cu_seqlens_k", "q_scale", "k_scale"]
    assert list(inspect.signature(ops._indexer_fake).parameters) == names
    assert list(inspect.signature(ops._indexer_cuda).parameters) == names
    q = torch.empty(1, 17, 32, 128, device="meta", dtype=torch.float8_e4m3fn)
    k = torch.empty(1, 17, 128, device="meta", dtype=q.dtype)
    weights = torch.empty(1, 17, 32, device="meta", dtype=torch.bfloat16)
    qs = torch.empty(1, 17, 32, 4, device="meta", dtype=torch.float8_e8m0fnu)
    ks = torch.empty(1, 17, 4, device="meta", dtype=qs.dtype)
    actual = _indexer_op(q, k, weights, 3, True, 1, "cute", None, None, qs, ks)
    assert actual.shape == (1, 17, 3)
    assert actual.dtype == torch.int32 and actual.is_contiguous()


@pytest.mark.parametrize("tokens", [3, 9])
def test_mxfp8_empty_or_all_selected_pool(tokens):
    require_mxfp8_cuda()
    inputs = make_indexer_mxfp8_test_inputs(
        tokens, 32, 128, torch.bfloat16, batch=1, compress_ratio=4
    )
    actual = lightning_indexer(
        **inputs.kwargs(),
        topk=4,
        causal=True,
        compress_ratio=4,
        kernel_options={"backend": "cute"},
    )
    expected = torch.arange(4, device="cuda", dtype=torch.int32).expand(1, tokens, 4)
    visible = torch.arange(1, tokens + 1, device="cuda").view(1, tokens, 1) // 4
    expected = expected.masked_fill(expected >= visible, -1)
    torch.testing.assert_close(actual.sort(-1).values, expected.sort(-1).values, rtol=0, atol=0)
    check_result(actual, inputs, 4, True, 4)
