"""Numerical and dynamic-shape contracts of the native SM100 general gather backward kernel."""

import math
from dataclasses import dataclass

import pytest
import torch
from torch import Tensor

from attn_gym.sparse import AuxRequest, gather_attn
from attn_gym.testing.gather_attn import (
    assert_matches_low_precision_eager,
    assert_numerics,
    assert_sink_gradient_fp32,
    make_gather_attn_test_inputs,
)

pytest.importorskip("cutlass")
from attn_gym.sparse.gather_attn.impl.warpdrive_general_bwd import (
    compile_sparse_bwd_preprocess,
    compile_sparse_general_bwd,
    sparse_general_bwd,
)

pytestmark = pytest.mark.usefixtures("requires_blackwell")

# The positional backward ABI includes None for absent operands.
GRAD_NAMES = (
    "query",
    "local_kv",
    "sparse_kv",
    "attention_sink",
    "query_rope",
    "sparse_rope",
    "local_rope",
    "local_v",
    "sparse_v",
)


@dataclass(frozen=True)
class Case:
    heads: int
    kv_heads: int
    dim: int
    topk: int
    separate: bool = False
    rope: int = 0
    window: int = 0
    packed: bool = False
    sink: torch.dtype | None = torch.float32
    batch: int = 1
    tokens: int = 7
    value_dim: int | None = None


CASES = [
    pytest.param(Case(24, 2, 128, 64, separate=True, batch=2), id="qsa-separate-one-tile"),
    pytest.param(Case(32, 4, 64, 128, sink=None), id="gqa-d64-no-sink"),
    pytest.param(Case(64, 8, 128, 256, rope=64, window=5, separate=True, packed=True), id="gqa-packed-rope-window"),
    pytest.param(Case(24, 2, 192, 129, window=3, separate=True, value_dim=160), id="qsa-padded-value-dim"),
    pytest.param(Case(24, 2, 256, 512, window=3, batch=2), id="qsa-shared-d256"),
    pytest.param(Case(128, 1, 128, 2048, separate=True, tokens=3), id="mqa-head-grid-wrap"),
    pytest.param(Case(128, 1, 256, 139, rope=64), id="mqa-shared-rope-ragged"),
    pytest.param(Case(32, 4, 64, 0, window=5, packed=True), id="gqa-window-only"),
    pytest.param(Case(32, 4, 64, 65, separate=True, window=7, sink=torch.bfloat16), id="gqa-separate-d64-window"),
]


def make_inputs(case: Case) -> dict[str, Tensor | float | int | None]:
    args = make_gather_attn_test_inputs(
        heads=case.heads,
        kv_heads=case.kv_heads,
        head_dim=case.dim,
        tokens=case.tokens,
        sparse_tokens=37,
        topk=case.topk,
        separate_values=case.separate,
        dtype=torch.bfloat16,
        batch=case.batch,
    )
    if case.value_dim is not None:
        for name in ("sparse_v", "local_v"):
            args[name] = args[name][..., : case.value_dim]
    if not case.window:
        args["local_kv"] = None
        args.pop("local_v", None)
    if case.rope:
        for name, rope in (("query", "query_rope"), ("sparse_kv", "sparse_rope"), ("local_kv", "local_rope")):
            tensor = args[name]
            if tensor is not None:
                args[rope] = torch.randn((*tensor.shape[:-1], case.rope), dtype=tensor.dtype, device=tensor.device)
    args["attention_sink"] = args["attention_sink"].to(case.sink) if case.sink is not None else None
    # Exercise arbitrary outer strides, with one unselected all-NaN sparse row.
    for name in GRAD_NAMES:
        tensor = args.get(name)
        if tensor is not None and tensor.ndim == 4:
            args[name] = tensor.transpose(1, 2).contiguous().transpose(1, 2)
            if name.startswith("sparse"):
                args[name][:, :, -1] = float("nan")
    indices = args["kv_indices"]
    indices.remainder_(36)  # Last physical row is never a valid selection.
    indices[:, 0] = -1
    indices[:, 1:, ::32] = 0  # Same row within and across scatter groups and tiles.
    if case.topk:
        indices[:, 1:, 1::32] = 0
        indices[:, 1:, -1] = (1 << 32) + 1 if case.packed else 37
    args["kv_indices"] = indices if case.packed else indices.int()
    if case.packed:
        # Asymmetric lengths, including an empty query doc and a nonempty doc without keys.
        args["cu_seqlens"] = torch.tensor([0, 0, 2, 4, case.tokens], dtype=torch.int32, device="cuda")
        args["cu_seqlens_k"] = torch.tensor([0, 4, 4, 17, 37], dtype=torch.int32, device="cuda")
        # Last document has key base 17: also exclude its local index 19 (the poisoned row).
        indices[:, 4:].masked_fill_(indices[:, 4:] == 19, -1)
        args["kv_indices"] = torch.stack((indices, indices), dim=-1)[..., 1]
    args.update(sliding_window_size=case.window, scale=0.8 / (case.dim + case.rope) ** 0.5)
    return args


def reference(args, dtype: torch.dtype, dout: Tensor | None = None):
    kwargs = dict(args)
    leaves = {}
    for name in GRAD_NAMES:
        if (value := kwargs.get(name)) is not None:
            # Preserve the actual sink dtype in the BF16 reference (it can be FP32).
            value = value.detach().to(dtype if dtype == torch.float64 else value.dtype)
            kwargs[name] = leaves[name] = value.requires_grad_(dout is not None)
    for name, rope in (("query", "query_rope"), ("sparse_kv", "sparse_rope"), ("local_kv", "local_rope")):
        if rope in kwargs:
            kwargs[name] = (kwargs[name], kwargs.pop(rope))
    out, aux = gather_attn(**kwargs, impl="reference", return_aux=AuxRequest(lse=True))
    grads = (
        {}
        if dout is None
        else dict(zip(leaves, torch.autograd.grad(out, tuple(leaves.values()), dout.to(dtype)), strict=True))
    )
    return out.detach(), aux.lse.detach(), grads


def saved_forward(args) -> tuple[Tensor, Tensor]:
    """Produce BF16 output and FP32 LSE inputs matching a fused FP32-accumulating forward."""
    out, lse, _ = reference(args, torch.float64)
    return out.to(torch.bfloat16), lse.float()


@pytest.mark.parametrize(
    "case",
    [
        pytest.param(Case(96, 1, 192, 129, rope=16, window=200), id="partial-second-head-tile-window-gt-t"),
        pytest.param(Case(2, 2, 128, 3, rope=32, window=200, tokens=205), id="mha-two-local-blocks"),
        pytest.param(Case(24, 2, 128, 65, rope=128), id="two-rope-slabs"),
    ],
)
def test_shared_kv_tile_boundaries(case):
    args = make_inputs(case)
    out, lse = saved_forward(args)
    assert_backward_matches_reference(args, case, out, lse, torch.randn_like(out), checked=True, deterministic=False)


def wide_batch_stride(tensor: Tensor) -> Tensor:
    return tensor.as_strided(tensor.shape, ((1 << 33) + 16, *tensor.stride()[1:]))


@pytest.mark.parametrize("layout", ["misaligned", "wide-singleton-strides"])
def test_padded_value_dimension_and_outer_strides(layout):
    case = Case(24, 2, 160, 65, separate=True, window=7, value_dim=96)
    args = make_inputs(case)
    for name in GRAD_NAMES:
        tensor = args.get(name)
        if tensor is None or tensor.ndim != 4:
            continue
        if layout == "misaligned":
            # contiguous() may return the very same view at storage offset one.
            args[name] = tensor.new_empty(tensor.numel() + 1)[1:].view(tensor.shape).copy_(tensor)
        else:
            args[name] = wide_batch_stride(tensor)
    out, lse = saved_forward(args)
    dout = torch.randn_like(out)
    if layout == "wide-singleton-strides":
        out, lse, dout = wide_batch_stride(out), wide_batch_stride(lse), wide_batch_stride(dout)
    assert_backward_matches_reference(args, case, out, lse, dout, checked=True, deterministic=False)


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("deterministic", [False, True], ids=["atomic", "det"])
@pytest.mark.parametrize("checked", [False, True], ids=["production", "checked"])
def test_backward_matches_reference(case, checked, deterministic):
    args = make_inputs(case)
    out, lse = saved_forward(args)
    assert_backward_matches_reference(
        args, case, out, lse, torch.randn_like(out), checked=checked, deterministic=deterministic
    )


@pytest.mark.parametrize("deterministic", [False, True], ids=["atomic", "det"])
def test_backward_persistent_items(deterministic):
    # Force repeated items in both the persistent grid and the per-KV-head deterministic partition.
    sms = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
    case = Case(32, 4, 64, 129, separate=True, window=7, tokens=sms + 17)
    args = make_inputs(case)
    out, lse = saved_forward(args)
    assert_backward_matches_reference(
        args, case, out, lse, torch.randn_like(out), checked=False, deterministic=deterministic
    )


@pytest.mark.parametrize("deterministic", [False, True], ids=["atomic", "det"])
def test_backward_persistent_packed_with_zero_key_doc(deterministic):
    # Sandwiches a nonempty query document with zero keys (blocks == 0) between nonempty docs
    # across persistent workers so one-way scores and two-way dq_ready stay balanced.
    sms = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
    tokens = sms + 17
    mid = sms // 2
    case = Case(32, 4, 64, 129, separate=True, window=0, packed=True, tokens=tokens)
    args = make_inputs(case)
    args["cu_seqlens"] = torch.tensor([0, mid, mid + 8, tokens], dtype=torch.int32, device="cuda")
    args["cu_seqlens_k"] = torch.tensor([0, 16, 16, 36], dtype=torch.int32, device="cuda")
    args["kv_indices"][:, :mid].remainder_(16)
    args["kv_indices"][:, mid + 8 :].remainder_(20)
    out, lse = saved_forward(args)
    assert_backward_matches_reference(
        args, case, out, lse, torch.randn_like(out), checked=False, deterministic=deterministic
    )


@pytest.mark.parametrize("shared", [False, True], ids=["separate", "shared"])
def test_general_bwd_ptx_check_all(tmp_path, shared):
    from attn_gym.sparse.gather_attn.impl.warpdrive_general_bwd import SparseGeneralBwdKernel
    from attn_gym.warpdrive.cache.target import CompileTarget, compile_target_scope
    from attn_gym.warpdrive.named import TMEM_TEARDOWN_BARRIER_ID
    from attn_gym.warpdrive.ptx_check import capture_ptx, check_all, read_ptx

    op = SparseGeneralBwdKernel.get_or_build(128, 128, 64 if shared else 0, 16, shared, deterministic=shared)
    with compile_target_scope(CompileTarget("cuda", configured_arch="sm_103a")), capture_ptx(tmp_path) as out:
        compile_sparse_general_bwd.__wrapped__(op)
    ptx = read_ptx(next(out.glob("*.ptx")))
    findings = check_all(ptx, teardown_barrier=TMEM_TEARDOWN_BARRIER_ID)
    assert not findings, "\n".join(f.describe() for f in findings)


def assert_backward_matches_reference(args, case, out, lse, dout, *, checked, deterministic, **stats):
    _, _, eager = reference(args, torch.bfloat16, dout)
    _, _, exact = reference(args, torch.float64, dout)
    grads = sparse_general_bwd(
        **args, output=out, lse=lse, grad_output=dout, deterministic=deterministic, checked=checked, **stats
    )
    # Backward uses rounded forward O in delta, plus BF16 P and dS for the GEMMs.
    reductions = (case.dim + case.rope, case.topk + case.window, case.heads * case.tokens)
    for name, grad in zip(GRAD_NAMES, grads, strict=True):
        if name not in exact:
            assert grad is None, name
            continue
        assert grad is not None and grad.dtype == args[name].dtype, name
        try:
            # Bound absolute and RMS errors against FP64 directly alongside the BF16 eager reference.
            assert_numerics(grad, exact[name], name)
            assert_matches_low_precision_eager(
                grad, eager[name], exact[name], reductions, quantized_intermediates=3, intermediate_dtype=torch.bfloat16
            )
        except AssertionError as error:
            raise AssertionError(f"gradient {name}: {error}") from error


@pytest.mark.parametrize("checked", [False, True], ids=["production", "checked"])
@pytest.mark.parametrize("topk", [0, 128], ids=["no-tiles", "sentinel-tile"])
def test_empty_rows_have_zero_gradients_with_special_sinks(checked, topk):
    args = make_inputs(Case(32, 4, 64, topk))
    args["kv_indices"].fill_(-1)
    sink = torch.tensor([-0.0, -torch.inf, torch.inf, 1.25], device="cuda").repeat(8)
    args["attention_sink"] = sink
    out = torch.zeros_like(args["query"])
    lse = sink[None, :, None].expand(*out.shape[:3]).contiguous()
    dout = torch.randn_like(out)
    for deterministic in (False, True):
        grads = sparse_general_bwd(
            **args, output=out, lse=lse, grad_output=dout, deterministic=deterministic, checked=checked
        )
        for name, grad in zip(GRAD_NAMES, grads, strict=True):
            if args.get(name) is not None:
                assert torch.count_nonzero(grad) == 0, name


@pytest.mark.parametrize("topk", [0, 65], ids=["no-work", "with-window"])
def test_explicit_shared_values_return_combined_key_gradients(topk):
    args = make_inputs(Case(32, 4, 64, topk, window=3 if topk else 0))
    aliases = {**args, "local_v": args["local_kv"], "sparse_v": args["sparse_kv"]}
    out, lse = saved_forward(args)
    dout = torch.randn_like(out)
    # Omitting V in the oracle differentiates each K through both the scores and the values.
    _, _, expected = reference(args, torch.float64, dout)
    grads = sparse_general_bwd(**aliases, output=out, lse=lse, grad_output=dout, deterministic=True)
    for name, grad in zip(GRAD_NAMES, grads, strict=True):
        if name in expected:
            assert_numerics(grad, expected[name], name)
        else:
            assert grad is None, name


@pytest.mark.parametrize("deterministic", [False, True], ids=["atomic", "det"])
def test_empty_query_has_zero_gradients(deterministic):
    args = make_inputs(Case(24, 2, 128, 64, separate=True, window=3, rope=64))
    for name in ("query", "query_rope", "local_kv", "local_rope", "local_v"):
        args[name] = args[name][:, :, :0]
    args["kv_indices"] = args["kv_indices"][:, :0]
    out = torch.empty_like(args["query"])
    lse = torch.empty(out.shape[:3], dtype=torch.float32, device=out.device)
    grads = sparse_general_bwd(**args, output=out, lse=lse, grad_output=out, deterministic=deterministic)
    for name, grad in zip(GRAD_NAMES, grads, strict=True):
        assert grad.shape == args[name].shape and grad.dtype == args[name].dtype, name
        assert torch.count_nonzero(grad) == 0, name


def test_empty_query_still_validates_shapes_and_dtypes():
    args = make_inputs(Case(32, 4, 64, 64))
    args["query"] = args["query"][:, :, :0]
    args["kv_indices"] = args["kv_indices"][:, :0]
    args.update(output=args["query"], grad_output=args["query"], lse=args["query"][..., 0].float())
    with pytest.raises((TypeError, ValueError), match="int32|int64"):
        sparse_general_bwd(**{**args, "kv_indices": args["kv_indices"].float()})
    with pytest.raises(ValueError, match="(?i)head"):
        sparse_general_bwd(**{**args, "sparse_kv": args["sparse_kv"][:, :3]})


@pytest.mark.parametrize("name", ["bwd_max", "bwd_inv_sum"])
def test_centered_stats_validated_before_empty_return(name):
    args = make_inputs(Case(32, 4, 64, 0))
    out = args["query"]
    lse = out[..., 0].float()
    args.update(output=out, grad_output=out, lse=lse, bwd_max=lse, bwd_inv_sum=lse)
    with pytest.raises(ValueError, match="bwd_max and bwd_inv_sum"):
        sparse_general_bwd(**{**args, name: None})
    for bad in (lse.half(), lse[:, :-1], lse.cpu()):
        with pytest.raises(ValueError, match=name):
            sparse_general_bwd(**{**args, name: bad})


def test_invalid_operand_dtypes_rejected():
    args = make_inputs(Case(32, 4, 64, 64, separate=True, rope=64, window=5))
    args.update(output=args["query"], grad_output=args["query"], lse=args["query"][..., 0].float())
    names = [*GRAD_NAMES, "output", "grad_output", "lse"]
    for name in names:
        with pytest.raises(ValueError, match=r"(?i)dtype|bf16|bfloat16|float32"):
            sparse_general_bwd(**{**args, name: args[name].half()})
    with pytest.raises((TypeError, ValueError), match=r"(?i)int32|int64"):
        sparse_general_bwd(**{**args, "kv_indices": args["kv_indices"].float()})


@pytest.mark.parametrize("deterministic", [False, True])
def test_packed_tail_does_not_contribute_to_sink_gradient(deterministic):
    args = make_inputs(Case(24, 2, 128, 64, window=3, packed=True, tokens=11))
    active = 7
    args["cu_seqlens"][-1] = active
    out, lse = saved_forward(args)
    dout = torch.randn_like(out)
    # Poison inactive rows: preprocessing must mask them independently.
    out[:, :, active:] = float("nan")
    dout[:, :, active:] = float("nan")
    lse[:, :, active:] = -1.0
    dsink = sparse_general_bwd(**args, output=out, lse=lse, grad_output=dout, deterministic=deterministic)[3]
    assert_sink_gradient_fp32(
        args["attention_sink"], lse[:, :, :active], out[:, :, :active], dout[:, :, :active], dsink
    )


def test_deterministic_duplicate_scatter_all_gradients_repeat(request):
    args = make_inputs(Case(24, 2, 128, 259, separate=True, rope=64, window=7, tokens=93))
    out, lse = saved_forward(args)
    dout = torch.randn_like(out)

    def run():
        return sparse_general_bwd(**args, output=out, lse=lse, grad_output=dout, deterministic=True)

    first = run()

    def assert_same(actual):
        for name, expected, grad in zip(GRAD_NAMES, first, actual, strict=True):
            # Compare storage bits, including the sign of zero, for every gradient.
            assert expected is not None and torch.equal(grad.view(torch.uint8), expected.view(torch.uint8)), name

    for _ in range(9):
        assert_same(run())
    request.getfixturevalue("deterministic_algorithms")
    assert_same(sparse_general_bwd(**args, output=out, lse=lse, grad_output=dout))


@pytest.mark.parametrize("deterministic", [False, True], ids=["atomic", "det"])
def test_compile_cache_reuses_batch_tokens_and_topk(deterministic):
    compilers = [compile_sparse_bwd_preprocess, compile_sparse_general_bwd]
    for compiler in compilers:
        compiler.cache_clear()
    for batch, tokens, topk in ((1, 16, 17), (16, 17, 1), (17, 1, 16)):
        args = make_inputs(Case(24, 2, 128, topk, separate=True, batch=batch, tokens=tokens))
        out, lse = saved_forward(args)
        sparse_general_bwd(**args, output=out, lse=lse, grad_output=torch.randn_like(out), deterministic=deterministic)
    torch.cuda.synchronize()
    for compiler in compilers:
        info = compiler.cache_info()
        assert info.currsize == 1 and info.hits + info.misses == 3, (compiler, info)


@pytest.mark.parametrize("deterministic", [False, True], ids=["atomic", "det"])
def test_cuda_graph_reads_new_selections_and_offsets(deterministic):
    case = Case(32, 4, 64, 64, rope=64, window=3, separate=True, packed=True)
    args = make_inputs(case)
    out, lse = saved_forward(args)
    dout = torch.randn_like(args["query"])

    def run():
        return sparse_general_bwd(**args, output=out, lse=lse, grad_output=dout, deterministic=deterministic)

    run()  # Populate the compile cache outside capture.
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        grads = run()
    args["kv_indices"].fill_(1)
    args["cu_seqlens_k"].copy_(args["cu_seqlens_k"].new_tensor([0, 0, 3, 20, 37]))
    graph.replay()
    eager_grads = run()
    for grad, eager in zip(grads, eager_grads, strict=True):
        if deterministic:
            assert torch.equal(grad, eager)
        else:
            torch.testing.assert_close(grad, eager)


@pytest.mark.parametrize("deterministic", [False, True])
def test_duplicate_only_gradient_uses_saved_output(deterministic):
    # All 64 slots select the same key. Its logit and the sink logit are zero, so
    # dP and delta almost cancel. Compute dS from the actual rounded O, not ideal O.
    q = torch.ones((1, 1, 1, 64), dtype=torch.bfloat16, device="cuda")
    k = torch.zeros_like(q)
    v = torch.randn_like(q)
    dout = torch.randn_like(q)
    idx = torch.zeros((1, 1, 64), dtype=torch.int32, device="cuda")
    sink = torch.zeros(1, device="cuda")
    args = {
        "query": q,
        "local_kv": None,
        "sparse_kv": k,
        "kv_indices": idx,
        "sparse_v": v,
        "attention_sink": sink,
        "sliding_window_size": 0,
        "scale": 0.125,
    }
    out, lse = saved_forward(args)
    dq, _, dk, dsink, _, _, _, _, dv = sparse_general_bwd(
        **args, output=out, lse=lse, grad_output=dout, deterministic=deterministic
    )
    p = (-lse.double()).exp().unsqueeze(-1)
    delta = (out.double() * dout.double()).sum(-1, keepdim=True)
    dp = (v.double() * dout.double()).sum(-1, keepdim=True)
    ds = (0.125 * p * (dp - delta)).bfloat16()
    torch.testing.assert_close(dk, (64 * ds * q), rtol=0, atol=0)
    torch.testing.assert_close(dv, (64 * p.bfloat16() * dout), rtol=0, atol=0)
    assert torch.count_nonzero(dq) == 0
    assert_sink_gradient_fp32(sink, lse, out, dout, dsink)


def test_local_window_with_empty_sparse_pool_and_zero_width_rope():
    case = Case(32, 4, 64, 64, separate=True, rope=64, window=1)
    args = make_inputs(case)
    for name in ("sparse_kv", "sparse_v", "sparse_rope"):
        args[name] = args[name][:, :, :0]
    for name in ("query_rope", "sparse_rope", "local_rope"):
        args[name] = args[name][..., :0]
    out, lse = saved_forward(args)
    dout = torch.randn_like(out)
    _, _, grads = reference(args, torch.float64, dout)
    for deterministic in (False, True):
        actual = sparse_general_bwd(
            **args, output=out, lse=lse, grad_output=dout, deterministic=deterministic, checked=True
        )
        for name, grad in zip(GRAD_NAMES, actual, strict=True):
            assert grad.shape == args[name].shape and grad.dtype == args[name].dtype, name
            assert_numerics(grad, grads[name], name)


def test_centered_backward_nonuniform_rows():
    case = Case(40, 1, 64, 3, separate=True, tokens=3)
    args = make_inputs(case)
    # Row zero is masked, the other rows count key 1 twice. Head zero has a dominating finite sink.
    args["kv_indices"][:, 1:] = args["kv_indices"].new_tensor([0, 1, 1])
    args["attention_sink"][0] = 128
    keys = args["sparse_kv"][:, :, [0, 1, 1]]
    scores = args["query"].double() @ keys.double().transpose(-1, -2)
    scores[:, :, 0] = -torch.inf
    sink = args["attention_sink"][None, :, None, None].expand(*scores.shape[:-1], 1)
    probs = torch.cat((scores * args["scale"], sink), dim=-1).softmax(-1)
    out, lse = saved_forward(args)
    assert_backward_matches_reference(
        args,
        case,
        out,
        lse,
        torch.randn_like(out),
        checked=True,
        deterministic=False,
        bwd_max=scores.amax(-1).float(),
        # The probability of a maximal key is the inverse centered denominator.
        bwd_inv_sum=probs[..., :-1].amax(-1).float(),
    )


@pytest.mark.parametrize("separate", [False, True], ids=["shared", "separate"])
@pytest.mark.parametrize("deterministic", [False, True], ids=["atomic", "det"])
@pytest.mark.parametrize("query_value, scale", [(8192, 1.0), (-8192, 1.0), (12288, 0.1)])
def test_centered_backward_exact_sink_ties(separate, deterministic, query_value, scale):
    # At +/-2**26, FP32 LSE loses log(4). At 12288 * 8192 * 0.1f, contracting
    # the sink gap into an FFMA spuriously moves the sink above the keys by 0.25.
    q = torch.zeros((1, 64, 1, 256), device="cuda", dtype=torch.bfloat16)
    k = q.new_zeros((1, 1, 3, 256))
    v = torch.zeros_like(k) if separate else k
    q[..., 0] = query_value
    k[..., 0] = 8192
    v[..., 1] = v.new_tensor([0, 1, 3])
    idx = torch.tensor([[[0, 1, 2, -1]]], device="cuda", dtype=torch.int32)
    raw_max = torch.full(q.shape[:3], query_value * 8192, device="cuda", dtype=torch.float32)
    sink = (raw_max * scale).flatten()
    lse = (sink.double() + math.log(4)).float().view_as(raw_max)
    out, dout = torch.zeros_like(q), torch.zeros_like(q)
    if not separate:
        out[..., 0] = 6144
    out[..., 1] = dout[..., 1] = 1
    dq, _, dk, dsink, dqr, dkr, _, _, dv = sparse_general_bwd(
        q,
        None,
        k,
        idx,
        out,
        lse,
        dout,
        sink,
        sparse_v=v if separate else None,
        query_rope=torch.zeros_like(q[..., :64]),
        sparse_rope=torch.zeros_like(k[..., :64]),
        scale=scale,
        deterministic=deterministic,
        bwd_max=wide_batch_stride(raw_max),
        bwd_inv_sum=wide_batch_stride(torch.full_like(raw_max, 0.25)),
    )
    # P = 1/4, delta = 1, and dS = [-1, 0, 2] * scale/4 rounded to BF16 before MMA.
    ds = q.new_tensor(scale / 4).float()
    expected_dq, expected_dk = torch.zeros_like(q), torch.zeros_like(k)
    expected_dq[..., 0] = 8192 * ds
    expected_dk[..., 0] = k.new_tensor([-64, 0, 128]) * (query_value * ds)
    if separate:
        expected_dv = torch.zeros_like(v)
        expected_dv[..., 1] = 16
        torch.testing.assert_close(dv, expected_dv, rtol=0, atol=0)
    else:
        assert dv is None
        expected_dq[..., 1] = 6 * ds
        expected_dk[..., 1] = 16
    torch.testing.assert_close(dq, expected_dq, rtol=0, atol=0)
    torch.testing.assert_close(dk, expected_dk, rtol=0, atol=0)
    torch.testing.assert_close(dsink, torch.full_like(sink, -0.25), rtol=0, atol=0)
    assert torch.count_nonzero(dqr) == torch.count_nonzero(dkr) == 0


def test_large_logit_backward_is_finite():
    # q = k = v = 16000, D = 64 -> raw dot = 16000^2 * 64 = 16_384_000_000.
    q = torch.full((1, 8, 1, 64), 16000.0, device="cuda", dtype=torch.bfloat16)
    k = torch.full((1, 1, 4, 64), 16000.0, device="cuda", dtype=torch.bfloat16)
    v = torch.full((1, 1, 4, 64), 16000.0, device="cuda", dtype=torch.bfloat16)
    idx = torch.tensor([[[0]]], device="cuda", dtype=torch.int32)
    out = v[:, :, :1].expand_as(q).contiguous()
    lse = torch.full((1, 8, 1), 16_384_000_000.0 * 1.75, device="cuda", dtype=torch.float32)
    dout = torch.ones_like(out)
    dq, _, dk, _, _, _, _, _, dv = sparse_general_bwd(q, None, k, idx, out, lse, dout, sparse_v=v, scale=1.75)
    for name, grad in (("dq", dq), ("dk", dk), ("dv", dv)):
        assert torch.isfinite(grad).all(), f"{name} non-finite at large logits"


def test_large_head_count_and_oversized_sliding_window():
    # H=65536 exceeds CUDA gridDim.y (65535); 1-D preprocess grid must launch cleanly.
    q = torch.randn((1, 65536, 1, 64), device="cuda", dtype=torch.bfloat16)
    k = torch.randn((1, 1, 1, 64), device="cuda", dtype=torch.bfloat16)
    idx = torch.zeros((1, 1, 1), device="cuda", dtype=torch.int32)
    out = k.expand_as(q).contiguous()
    lse = torch.zeros((1, 65536, 1), device="cuda", dtype=torch.float32)
    dout = torch.ones_like(out)
    dq, _, dk, *_ = sparse_general_bwd(q, None, k, idx, out, lse, dout, sliding_window_size=0, scale=0.125)
    assert dq.shape == q.shape and torch.isfinite(dq).all() and torch.isfinite(dk).all()

    # Oversized sliding_window_size (> INT32_MAX) is mathematically equivalent to sq and must not overflow ABI.
    args = make_inputs(Case(16, 2, 64, 1, window=2, tokens=2))
    args["sliding_window_size"] = 1 << 32
    clamped = {**args, "sliding_window_size": 2}
    out2, lse2 = saved_forward(clamped)
    dout2 = torch.randn_like(out2)
    g_big = sparse_general_bwd(**args, output=out2, lse=lse2, grad_output=dout2, deterministic=True)
    g_ref = sparse_general_bwd(**clamped, output=out2, lse=lse2, grad_output=dout2, deterministic=True)
    for a, b_g in zip(g_big, g_ref, strict=True):
        if b_g is not None:
            assert torch.equal(a, b_g)
