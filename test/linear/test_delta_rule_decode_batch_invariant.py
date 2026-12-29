"""Bitwise output and paged-state guarantees of fused KDA and GDN decode."""

import pytest
import torch

pytest.importorskip("triton")

from attn_gym.linear import recurrent_gdn_decode, recurrent_kda_decode

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="fused decode requires CUDA")


@pytest.mark.parametrize(
    "gate_transform,backend",
    [
        pytest.param("bounded", "fused", id="kda-bounded-fused"),
        pytest.param("bounded", "auto", id="kda-bounded-auto"),
        pytest.param("softplus", "fused", id="kda-softplus-fused"),
        pytest.param("softplus", "auto", id="kda-softplus-auto"),
        pytest.param(None, "fused", id="gdn-fused"),
        pytest.param(None, "auto", id="gdn-auto"),
    ],
)
@pytest.mark.parametrize(
    "dtype,heads,dim,batch",
    [
        (torch.float32, 4, 97, 5),  # Padded K/V, generic two-warp to one-warp crossover.
        (torch.bfloat16, 8, 96, 17),  # Padded multiple-of-32 K routed to warpdrive under auto.
        (torch.bfloat16, 8, 256, 17),  # Wide K = 256 routed to warpdrive under auto.
        (torch.bfloat16, 32, 128, 5),  # B200/GB200 BF16 GDN: BV16 with two warps.
        (torch.bfloat16, 32, 128, 33),  # Blackwell can change BV, warp count, value tiles, or register cap.
    ],
)
def test_decode_batch_invariant(
    gate_transform: str | None, backend: str | None, dtype: torch.dtype, heads: int, dim: int, batch: int
):
    """Move a live sequence from a singleton launch into the middle of a different batch."""
    torch.manual_seed(0)
    key_heads = heads if gate_transform else heads // 2
    gate_shape = (heads, dim) if gate_transform else (heads,)
    qkv = torch.randn(batch, (2 * key_heads + heads) * dim, device="cuda", dtype=dtype)
    gate = torch.randn(1, batch, *gate_shape, device="cuda", dtype=dtype)
    beta = torch.randn(1, batch, heads, device="cuda", dtype=dtype)
    a_log = 0.1 * torch.randn(heads, device="cuda")
    bias = 0.1 * torch.randn(*gate_shape, device="cuda")
    pool = torch.randn(batch + 1, heads, dim, dim, device="cuda", dtype=dtype)
    slots = torch.arange(1, batch + 1, device="cuda", dtype=torch.int32)
    slots[-1] = 0
    row = batch // 2
    slot = row + 1

    def run(rows: slice) -> torch.Tensor:
        args = qkv[rows], gate[:, rows], beta[:, rows], a_log, bias, pool, slots[rows]
        options = {"batch_invariant": True, "backend": backend}
        if gate_transform is None:
            return recurrent_gdn_decode(*args, kernel_options=options)
        return recurrent_kda_decode(*args, gate_transform=gate_transform, kernel_options=options)

    initial = pool[slot].clone()
    alone = run(slice(row, row + 1))
    state = pool[slot].clone()
    pool[slot].copy_(initial)
    batched = run(slice(None))
    assert torch.equal(batched[0, row].view(torch.uint8), alone[0, 0].view(torch.uint8))
    assert torch.equal(pool[slot].view(torch.uint8), state.view(torch.uint8))
