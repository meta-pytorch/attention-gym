"""The import boundary of the shared megakernel package (``examples/megakernel``). A kernel's
compile key hashes every module it imports (``module_closure``), so a model's kernels import the
package and their own model's modules only: editing one model recompiles no other model's
kernels, and the package's device code imports no model."""

from pathlib import Path

import pytest

import attn_gym.warpdrive
from attn_gym.warpdrive.cache._key import _direct_imports, module_closure

EXAMPLES = Path(attn_gym.warpdrive.__file__).resolve().parent / "examples"
PACKAGE = EXAMPLES / "megakernel"
MODELS = sorted(EXAMPLES.glob("*_megakernel"))
MODULES = [path for model in MODELS for path in sorted(model.glob("*.py"))]
# Modules that define compiled kernels.
KERNELS = [path for path in MODULES if "@jit_cache" in path.read_text()]
DRIVER = PACKAGE / "chat.py"  # names every family's chat module (``FAMILIES``)
SERVER = PACKAGE / "serve.py"  # serves one family's Chat over HTTP
HOST = {DRIVER, SERVER, PACKAGE / "launch.py", PACKAGE / "spec.py"}
# Modules each kernel's key must hash: a computed import would drop them silently.
REQUIRED = {
    "qwen_megakernel/core.py": {
        "megakernel/attention.py",
        "megakernel/gemv.py",
        "megakernel/ring.py",
        "megakernel/table.py",
        "megakernel/tagged.py",
        "qwen_megakernel/ref.py",
    },
    "qwen_megakernel/tc.py": {"megakernel/attention.py", "qwen_megakernel/core.py"},
    "inkling_megakernel/visit_kernel.py": {
        "inkling_megakernel/attn_half.py",
        "inkling_megakernel/common.py",
        "inkling_megakernel/mlp_half.py",
        "megakernel/act_quant.py",
        "megakernel/attention.py",
        "megakernel/formats.py",
        "megakernel/quant_gemv.py",
        "megakernel/tagged.py",
    },
    "inkling_megakernel/msg_kernel.py": {"inkling_megakernel/common.py", "megakernel/gemv.py"},
    "inkling_megakernel/head_kernel.py": {"inkling_megakernel/common.py", "megakernel/gemv.py"},
    "inkling_megakernel/multi_kernel.py": {
        "inkling_megakernel/visit_kernel.py",
        "megakernel/multi_gemv.py",
    },
    "inkling_megakernel/draft_ctx_kernel.py": {
        "inkling_megakernel/draft_common.py",
        "megakernel/multi_gemv.py",
    },
    "inkling_megakernel/draft_backbone_kernel.py": {
        "inkling_megakernel/draft_common.py",
        "megakernel/multi_gemv.py",
    },
    "inkling_megakernel/draft_head_kernel.py": {
        "inkling_megakernel/draft_common.py",
        "megakernel/multi_gemv.py",
    },
    "qwen4_megakernel/head_kernel.py": {"megakernel/gemv.py", "megakernel/ring.py"},
    "qwen4_megakernel/mixer_kernel.py": {
        "qwen4_megakernel/head_kernel.py",
        "megakernel/regmath.py",
    },
    "qwen4_megakernel/gdn_kernel.py": {"megakernel/regmath.py", "megakernel/constants.py"},
    "qwen4_megakernel/gdn_state_kernel.py": {"megakernel/regmath.py"},
    "qwen4_megakernel/moe_kernel.py": {
        "qwen4_megakernel/head_kernel.py",
        "megakernel/gemv.py",
        "megakernel/ring.py",
        "megakernel/regmath.py",
    },
    "qwen4_megakernel/indexer_kernel.py": {"megakernel/regmath.py"},
    "qwen4_megakernel/select_kernel.py": {"megakernel/regmath.py"},
    "qwen4_megakernel/indexed_attn_kernel.py": {"megakernel/regmath.py"},
    "qwen4_megakernel/ple_kernel.py": {"megakernel/regmath.py", "megakernel/constants.py"},
    "qwen4_megakernel/gdn_half.py": {
        "qwen4_megakernel/common.py",
        "qwen4_megakernel/gdn_kernel.py",
        "qwen4_megakernel/gdn_state_kernel.py",
        "megakernel/tagged.py",
        "megakernel/table.py",
    },
    "qwen4_megakernel/mlp_half.py": {
        "qwen4_megakernel/common.py",
        "qwen4_megakernel/moe_kernel.py",
        "megakernel/tagged.py",
        "megakernel/table.py",
    },
    "qwen4_megakernel/indexed_half.py": {
        "qwen4_megakernel/common.py",
        "qwen4_megakernel/indexer_kernel.py",
        "qwen4_megakernel/select_kernel.py",
        "qwen4_megakernel/indexed_attn_kernel.py",
        "megakernel/tagged.py",
    },
    "qwen4_megakernel/visit_kernel.py": {
        "qwen4_megakernel/gdn_half.py",
        "qwen4_megakernel/indexed_half.py",
        "qwen4_megakernel/mlp_half.py",
    },
}
# Modules a kernel must not hash: the drafter's launches share none of the target's device code.
EXCLUDED = {
    f"inkling_megakernel/{kernel}.py": {"inkling_megakernel/common.py"}
    for kernel in ("draft_ctx_kernel", "draft_backbone_kernel", "draft_head_kernel")
}


def relative(paths) -> set[str]:
    return {str(path.relative_to(EXAMPLES)) for path in paths if path.is_relative_to(EXAMPLES)}


def closure_short_of_driver(module: Path) -> set[Path]:
    """``module_closure`` without the chat driver's imports (every family's chat module)."""
    seen, pending = set(), [module.resolve()]
    while pending:
        current = pending.pop()
        if current not in seen:
            seen.add(current)
            if current != DRIVER:
                pending.extend(_direct_imports(current) - seen)
    return seen


@pytest.mark.parametrize("module", MODULES, ids=lambda path: str(path.relative_to(EXAMPLES)))
def test_models_import_no_other_model(module):
    """A model's modules reach other models only through the chat driver."""
    others = {path for path in closure_short_of_driver(module) for model in MODELS
              if model != module.parent and path.is_relative_to(model)}  # fmt: skip
    assert not others, f"{module.name} hashes {sorted(relative(others))}"


@pytest.mark.parametrize("module", KERNELS, ids=lambda path: str(path.relative_to(EXAMPLES)))
def test_kernels_hash_no_host_module(module):
    assert not set(module_closure(module)) & HOST


@pytest.mark.parametrize("module", sorted(REQUIRED))
def test_kernels_hash_what_they_trace(module):
    closure = relative(module_closure(EXAMPLES / module))
    assert REQUIRED[module] <= closure, sorted(REQUIRED[module] - closure)
    assert not EXCLUDED.get(module, set()) & closure


# The chat driver names every family module (``FAMILIES``).
@pytest.mark.parametrize(
    "module", sorted(p.stem for p in PACKAGE.glob("*.py") if p.stem != "chat")
)
def test_package_imports_no_model(module):
    path = PACKAGE / f"{module}.py"
    # The server may use the chat driver, but must not import any family itself.
    closure = closure_short_of_driver(path) if path == SERVER else module_closure(path)
    assert all(p.is_relative_to(PACKAGE) or not p.is_relative_to(EXAMPLES) for p in closure)
