import subprocess
import sys

import pytest

import attn_gym
import attn_gym.linear
import attn_gym.sparse
from attn_gym.linear import (  # noqa: F401 -- eagerly bound exports must import
    GateTransform,
    Impl,
    ReplayState,
    causal_conv1d,
    causal_conv1d_decode,
    chunk_gdn,
    gate_transform,
    paged_causal_conv1d,
    paged_chunk_gdn,
    recurrent_gdn,
)
from attn_gym.linear.kda.api import Impl as KDAImpl
from attn_gym.linear.types import Impl as SharedImpl
from attn_gym.masks import (  # noqa: F401 -- documented exports must import
    batchify_mask_mod,
    generate_spatial_head_mask_mod,
    generate_temporal_head_mask_mod,
    generate_vision_cross_attention_mask_mod,
)
from attn_gym.mods import generate_mla_rope_score_mod  # noqa: F401

# Public names each namespace must export, and retired names it must no longer export.
EXPORTS = {
    "attn_gym": (attn_gym, {"linear", "sparse"}, {"paged_attention"}),
    "attn_gym.linear": (
        attn_gym.linear,
        {
            "ReplayState",
            "copy_replay_tails",
            "gate_transform",
            "GateTransform",
            "chunk_gdn",
            "PagedChunkPlan",
            "paged_chunk_gdn",
            "paged_chunk_gdn_plan",
            "paged_chunk_kda_plan",
            "recurrent_gdn",
            "causal_conv1d_decode",
            "paged_causal_conv1d",
        },
        {"gated_delta_rule", "causal_conv1d_update"},
    ),
}


@pytest.mark.parametrize("module,exported,retired", EXPORTS.values(), ids=EXPORTS)
def test_namespace_exports(module, exported, retired):
    assert exported <= set(module.__all__)
    assert not retired & set(module.__all__)


def test_linear_impl_uses_shared_owner():
    assert Impl is SharedImpl
    assert KDAImpl is SharedImpl


def test_replay_state_is_defined_with_the_shared_types():
    assert ReplayState.__module__ == "attn_gym.linear.types"


def test_gate_transform_enum_is_shared_with_decode():
    """The standalone op and the in-kernel decode transform use one public enum."""
    pytest.importorskip("triton")  # The decode module imports Triton eagerly.
    from attn_gym.linear._delta_rule.decode import GateTransform as DecodeGateTransform

    assert GateTransform is DecodeGateTransform


def test_import_keeps_dynamo_lazy():
    """torch._dynamo and torch._inductor are slow to import, so importing attn_gym must not load them."""
    script = (
        "import sys, attn_gym, attn_gym.warpdrive\n"
        "loaded = {'torch._dynamo', 'torch._inductor'} & set(sys.modules)\n"
        "assert not loaded, loaded"
    )
    subprocess.run([sys.executable, "-c", script], check=True)


def test_linear_base_import_keeps_cutedsl_lazy():
    """The optional CuTeDSL backend must never become an eager import, and the Triton short
    convolution loads on first execution while its fake implementation already exists for tracing."""
    script = (
        "import sys, torch, attn_gym.linear\n"
        "from torch._subclasses.fake_tensor import FakeTensorMode\n"
        "assert 'cutlass' not in sys.modules\n"
        "with FakeTensorMode():\n"
        "    x = torch.empty(1, 4, 8, device='cuda')\n"
        "    output = torch.ops.attn_gym._triton_short_conv_fwd(x, torch.empty(8, 2, device='cuda'), None, None, False)\n"
        "assert output.shape == x.shape\n"
        "assert not [name for name in sys.modules if name.startswith('attn_gym.linear.short_conv.fused')]\n"
    )
    subprocess.run([sys.executable, "-c", script], check=True)


def test_base_import_does_not_require_numpy():
    """The base package declares only torch and must not import NumPy directly."""
    script = (
        "import builtins\n"
        "original_import = builtins.__import__\n"
        "def without_numpy(name, globals=None, locals=None, fromlist=(), level=0):\n"
        "    if level == 0 and (name == 'numpy' or name.startswith('numpy.')):\n"
        "        raise ModuleNotFoundError('blocked NumPy import')\n"
        "    return original_import(name, globals, locals, fromlist, level)\n"
        "builtins.__import__ = without_numpy\n"
        "import attn_gym\n"
    )
    subprocess.run([sys.executable, "-c", script], check=True)
