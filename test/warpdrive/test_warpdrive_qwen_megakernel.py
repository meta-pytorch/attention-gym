"""Dense Qwen3 decode on a small random model and the locally cached 0.6B checkpoint."""

import re
from functools import partial
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

pytest.importorskip("cutlass.cute")

from cutlass import Int32, cute
from cutlass.cute.arch import inline_ptx
from kernel_ptx import compile_ptx

from attn_gym._backends.arch import cuda_runs_sm100_kernels
from attn_gym.warpdrive import ptx_check
from attn_gym.warpdrive._ptx_statements import Statement, integer, statements
from attn_gym.warpdrive.cache.target import CompileTarget, compile_target_scope
from attn_gym.warpdrive.examples.qwen_megakernel import core
from attn_gym.warpdrive.examples.qwen_megakernel.core import SMEM_BYTES, QwenDecodeMegakernel, compile_megakernel
from attn_gym.warpdrive.examples.qwen_megakernel.ref import (
    CHECKPOINT,
    QwenConfig,
    QwenWeights,
    compare_logits,
    decode_step_ref,
    load_qwen3_weights,
    make_decode_state,
)
from attn_gym.warpdrive.examples.qwen_megakernel.runner import QwenMegakernel
from attn_gym.warpdrive.examples.qwen_megakernel.tiles import COMPUTE_THREADS
from attn_gym.warpdrive.ptx_check import check_executes, global_async_read

pytestmark = pytest.mark.usefixtures("release_cuda_memory")


@pytest.fixture(autouse=True)
def require_decode_gpu(request: pytest.FixtureRequest) -> None:
    if "sm100_target" in request.fixturenames:
        return
    if not cuda_runs_sm100_kernels() and not (
        torch.cuda.is_available() and torch.cuda.get_device_capability() == (12, 1)
    ):
        pytest.skip("requires an SM100-family GPU or SM121")


def tiny_weights() -> QwenWeights:
    config = QwenConfig(num_layers=3, vocab_size=4096)
    layers, h, d = config.num_layers, config.hidden_size, config.head_dim
    q, kv, inter = config.num_q_heads * d, config.num_kv_heads * d, config.intermediate_size
    generator = torch.Generator(device="cuda").manual_seed(0)

    def randn(*shape: int) -> torch.Tensor:
        return torch.randn(shape, device="cuda", generator=generator)

    def norm(*shape: int) -> torch.Tensor:
        return (1 + 0.1 * randn(*shape)).bfloat16()

    def proj(out_features: int, in_features: int) -> torch.Tensor:
        return (randn(layers, out_features, in_features) * in_features**-0.5).bfloat16()

    return QwenWeights(
        config=config,
        embed=randn(config.vocab_size, h).bfloat16(), final_norm=norm(h),
        input_ln=norm(layers, h), post_ln=norm(layers, h), q_norm=norm(layers, d), k_norm=norm(layers, d),
        q_proj=proj(q, h), k_proj=proj(kv, h), v_proj=proj(kv, h), o_proj=proj(h, q),
        gate=proj(inter, h), up=proj(inter, h), down=proj(h, inter),
    )  # fmt: skip


def test_decode_steps_random_weights() -> None:
    """Across the KV block boundary at position 128, check logits and new cache rows against
    bf16 and fp32 PyTorch. Extra cache capacity must reuse the compile and change no bit.
    """
    weights = tiny_weights()
    max_len = 256
    caches, token, start = make_decode_state(weights, 127, max_len, seed=127)
    for cache in caches:
        cache[:, :, start:] = float("nan")
    compile_megakernel.cache_clear()
    runner = QwenMegakernel(weights, max_len)
    larger = QwenMegakernel(weights, 2 * max_len)
    errors, ref_errors = [], []
    for pos in range(start, start + 3):
        # Teacher forcing: both oracles and both runners start with the same cache prefix.
        ours, eager, high = ([c.clone() for c in caches] for _ in range(3))
        padded = [F.pad(c, (0, 0, 0, max_len), value=float("nan")) for c in caches]
        logits = runner.decode(token, pos, *ours)
        assert logits.shape == (weights.config.vocab_size,) and logits.dtype == torch.float32
        assert torch.equal(logits, larger.decode(token, pos, *padded))
        bf16 = decode_step_ref(weights, token, pos, *eager)
        fp32 = decode_step_ref(weights, token, pos, *high, dtype=torch.float32)
        metrics = compare_logits(logits, bf16, fp32)
        # Bound max error per step, and RMS error accumulated over steps, relative to eager.
        assert metrics["test_fp32_max_err"] <= 3 * metrics["bf16_fp32_max_err"], metrics
        top2 = fp32.topk(2).values
        if top2[0] - top2[1] > 0.5:
            assert logits.argmax() == fp32.argmax(), metrics
        errors.append(metrics["test_fp32_rms_err"])
        ref_errors.append(metrics["bf16_fp32_rms_err"])
        for cache, old, low, exact in zip(ours, caches, eager, high):
            assert torch.equal(cache[:, :, :pos], old[:, :, :pos])
            assert cache[:, :, pos + 1 :].isnan().all()
            row, ref_row, exact_row = (c[:, :, pos].float() for c in (cache, low, exact))
            assert (row - exact_row).norm() <= 2 * (ref_row - exact_row).norm()
        caches, token = high, fp32.argmax()
    assert sum(errors) <= 2 * sum(ref_errors), (errors, ref_errors)
    info = compile_megakernel.cache_info()
    assert info.currsize == 1 and info.hits + info.misses == 6  # three positions, two capacities


def test_graph_replays_across_multiple_kv_blocks() -> None:
    """Two KV blocks per split, a partial tail, and empty splits. Replays advance both device inputs."""
    weights = tiny_weights()
    max_len = 1152
    caches, token, start = make_decode_state(weights, 1089, max_len)
    for cache in caches:
        cache[:, :, start:] = float("nan")
    replay_caches = [c.clone() for c in caches]
    eager = QwenMegakernel(weights, max_len)
    captured = QwenMegakernel(weights, max_len)
    captured.decode(token, start, *[c.clone() for c in caches])  # warm; sets step_info and completes epoch 1
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured.launch(*replay_caches)
        captured.step_info[0].copy_(captured.logits.argmax())
        captured.step_info[1].add_(1)

    for step in range(2):
        pos = start + step
        low = decode_step_ref(weights, token, pos, *[c.clone() for c in caches])
        high = decode_step_ref(weights, token, pos, *[c.clone() for c in caches], dtype=torch.float32)
        expected = eager.decode(token, pos, *caches)
        graph.replay()
        assert torch.equal(captured.logits, expected)
        metrics = compare_logits(captured.logits, low, high)
        assert metrics["passed"], metrics
        for replay, cache in zip(replay_caches, caches):
            assert torch.equal(replay[:, :, : pos + 1], cache[:, :, : pos + 1])
            assert replay[:, :, pos + 1 :].isnan().all()
        assert captured.state.tolist() == [2 + step, 0] * len(captured.tables)  # per launch: epoch, counter
        token = expected.argmax()
        assert captured.step_info.tolist() == [token.item(), pos + 1]


def test_decode_real_checkpoint() -> None:
    """All 28 layers and the full vocabulary; never download in the test suite."""
    hub = pytest.importorskip("huggingface_hub")
    pytest.importorskip("safetensors")
    checkpoint = hub.try_to_load_from_cache(CHECKPOINT, "model.safetensors")
    if not isinstance(checkpoint, str) or not Path(checkpoint).with_name("config.json").is_file():
        pytest.skip(f"{CHECKPOINT} weights and config are not in the local HF cache")
    weights = load_qwen3_weights(checkpoint)
    caches, token, pos = make_decode_state(weights, 1024, 1088)
    ref = decode_step_ref(weights, token, pos, *caches)
    high = decode_step_ref(weights, token, pos, *caches, dtype=torch.float32)
    for cache in caches:
        cache[:, :, pos:] = float("nan")
    logits = QwenMegakernel(weights, 1088).decode(token, pos, *caches)
    metrics = compare_logits(logits, ref, high)
    assert metrics["passed"], metrics


WAIT, RELEASE, TRIGGER = r"griddepcontrol\.wait", r"fence\.release\.gpu", r"griddepcontrol\.launch_dependents"
PROXY, EXIT = r"fence\.proxy\.async\.global", r"ret|exit"
CSYNC = rf"barrier\.sync\s+\d+,\s*{COMPUTE_THREADS}"  # the compute warps' named barrier
COUNT = r"atom\.global\.acq_rel\.add\.u32"  # thread 0's count of its CTA as finished
ATOMIC_ADD = re.compile(r"(?:atom|red)(?:\.[\w:]+)*\.add(?:\.[\w:]+)*")  # any atomic add's opcode, the count's included
# Allow-lists, which fail closed on any other instruction. Before launch 0's entry wait: parameter
# loads, register code and a global proxy fence, which accesses no memory. After the chosen lane's
# exit wait: register code and branches to the return, with no CTA or cluster synchronization.
BEFORE_ENTRY_WAIT = rf"(?!(?:ld\.param|mov|setp|shfl\.sync\.idx|bra|{PROXY}|{WAIT})\b)"
AFTER_EXIT_WAIT = r"(?!(?:mov|setp|bra|ret|exit)\b)"


def check_launch_chain(ptx: str, op: QwenDecodeMegakernel) -> None:
    """A regression guard for the shipped kernel's launch protocol (see the kernel's comment). It
    checks exactly the properties below, on every path of the threads named, in launches 0, 1 and
    the last and CTAs 0 and 1; a mutant that breaks any other property is out of its scope.

    1. Entry wait: launch 0 waits at entry in every thread, after only parameter loads, register
       code and global proxy fences (``BEFORE_ENTRY_WAIT``), and later launches never do.
    2. Release before trigger: CTA 0's chosen lane triggers before every return, and every trigger
       of CTA 0 follows the gpu release fence on every path from entry (and in launch 0 the entry
       wait): a later trigger does not make up for an earlier one. Every thread of CTA 1 triggers.
    3. One counter increment: compute thread 0 counts its CTA as finished on every path to its
       return, no other thread of the block reaches the count, and the count is the module's one
       atomic add (``ATOMIC_ADD``, read through the checks' lexer, so one that shares a line
       inside an inline-assembly scope counts too), on the counter, of the literal 1
       (``_check_counter_add``): a second atomic add fails, and so does one that adds 0 or 2. A
       loop around the count is not checked.
    4. Epoch store tied to the counter reset: besides the count, the one write through the
       counter's address register is its reset, and the one write through the epoch word's
       address register is a store that follows that reset in its basic block
       (``_check_epoch_store``), so it runs exactly when the reset does. Writes to either word
       through another register are not checked, so a mutant that also stores the epoch through
       ``state[0]`` when ``launch == 0`` is out of its scope. Nor is it checked that the reset
       runs only on the last count: the guard evaluates no branch condition, so a mutant that
       compares the old count, ``(finished + 1) == ctas - 1``, is out of its scope too.
    5. Epoch read width and order: every compute thread reads the epoch word on every path to its
       return with a scalar 32-bit global or generic ``ld`` that is not non-coherent
       (``_epoch_read``), and passes the compute barrier between that read and thread 0's count of
       the CTA, or its return, including on the path of a CTA with no work. The epoch word is the
       one 4 bytes before the counter that thread 0 counts on; which launch's pair that address
       selects is not checked here. test_graph_replays_across_multiple_kv_blocks checks at run
       time that every launch advances its own epoch and leaves its own counter at 0.
    6. Proxy fence before async reads: every async-proxy read of global memory, a bulk copy or a
       bulk prefetch (``global_async_read``), follows the global proxy fence (and in launch 0 the
       entry wait).
    7. Exit-wait path: a later launch's chosen lane (the last warp's lane 0) waits before every
       return, after its trigger, and then reaches the return through register code alone
       (``AFTER_EXIT_WAIT``), so no CTA or cluster synchronization holds the working warps until
       the earlier launches finish. No other thread of the block reaches a wait."""
    lane = op.num_threads - 32
    others = [tid for tid in range(op.num_threads) if tid != lane]
    not_first = range(1, op.num_threads)
    epoch = _epoch_read(ptx)
    compute = range(COMPUTE_THREADS)
    code = _instructions(ptx)
    _check_counter_add(ptx, code)
    _check_epoch_store(ptx, code)
    for launch in (0, 1, op.launches - 1):
        for cta in (0, 1):
            where = {"ctaid": cta, "params": {-1: launch}}
            first = WAIT if launch == 0 else None
            assert not _missing(ptx, PROXY, global_async_read, start=first, **where)
            assert not _missing(ptx, COUNT, EXIT, threads=[0], **where), "thread 0 skips its CTA's count"
            assert not _missing(ptx, "(?!)", COUNT, threads=not_first, **where), f"{where}: another thread counts"
            assert not _missing(ptx, epoch, EXIT, threads=compute, **where), "a compute thread skips its epoch read"
            assert not _missing(ptx, CSYNC, rf"atom\.global\.acq_rel|{EXIT}", start=epoch, threads=compute, **where)
            if cta == 0:
                assert not _missing(ptx, RELEASE, TRIGGER, **where)
            assert not _missing(ptx, TRIGGER, EXIT, threads=[lane] if cta == 0 else None, **where)
            if launch == 0:
                assert not _missing(ptx, WAIT, BEFORE_ENTRY_WAIT, **where)
            else:
                assert not _missing(ptx, WAIT, EXIT, start=TRIGGER, threads=[lane], **where)
                assert not _missing(ptx, "(?!)", AFTER_EXIT_WAIT, start=WAIT, threads=[lane], **where)
                # Every wait is the chosen lane's before exit, so the launches overlap.
                assert len(_missing(ptx, "(?!)", WAIT, threads=[lane], **where)) == 1, where
                assert not _missing(ptx, "(?!)", WAIT, threads=others, **where), f"{where}: another thread waits"


def _epoch_addresses(ptx: str) -> tuple[str, str]:
    """The registers holding the address of the counter that thread 0 counts on and that of the
    epoch word, 4 bytes before it."""
    counter = re.search(rf"{COUNT}\s+%r\d+, \[(%rd\d+)\]", ptx)[1]
    return counter, re.search(rf"add\.s64\s+{counter}, (%rd\d+), 4;", ptx)[1]


def _epoch_read(ptx: str) -> str:
    """The pattern of the read of the epoch word: a scalar 32-bit global or generic ``ld`` (one of
    no other named state space, and not non-coherent: the launch's last CTA rewrites the word) of
    its address."""
    word = _epoch_addresses(ptx)[1]
    other = r"(?![\w:.]*\.(?:shared|local|param|const|nc|v\d)\b)"
    return rf"ld{other}(?:\.[\w:]+)*?\.[bsu]32\s+%r\d+, \[{re.escape(word)}\]"


def _instructions(ptx: str) -> list[Statement]:
    """The statements of the module's one kernel body, read by the checks' lexer, which raises for
    code it cannot classify rather than skipping it; another function in the module raises too."""
    ((_, first, body, _),) = ptx_check._kernels(ptx)
    return list(statements(body, first))


def _operands(statement: Statement) -> list[str]:
    """The operands of an instruction without vector operands, such as an atomic or a store."""
    return [operand.strip() for operand in statement.text.partition(" ")[2].split(",")]


def _check_counter_add(ptx: str, code: list[Statement]) -> None:
    """The module's one atomic add (``ATOMIC_ADD``) is thread 0's count, and it adds the literal
    1. A register addend fails, even one holding 1: the guard evaluates no values."""
    counter = _epoch_addresses(ptx)[0]
    adds = [statement for statement in code if ATOMIC_ADD.fullmatch(statement.opcode)]
    found = f"counter increments: {[statement.text for statement in adds]}"
    assert len(adds) == 1, found
    *_, address, addend = _operands(adds[0])
    assert address == f"[{counter}]" and integer(addend) == 1, found


def _check_epoch_store(ptx: str, code: list[Statement]) -> None:
    """The epoch store is tied to the counter reset. A write through a register is a ``st``,
    ``atom`` or ``red`` of the address it holds. Besides the count, the one write through the
    counter's address register is an unguarded reset to 0, so a store that clears the counter
    before the count fails. The one write through the epoch word's address register is an
    unguarded store after that reset, with no label, branch, return or guarded statement between
    them, so the store runs exactly when the reset does. Writes to either word through another
    register are not seen, and whether the reset runs only on the last count is a branch
    condition, which this does not evaluate."""
    counter, word = _epoch_addresses(ptx)

    def writes(statement: Statement, address: str) -> bool:
        return bool(re.match(r"(?:st|atom|red)\.", statement.opcode)) and f"[{address}]" in _operands(statement)

    resets = [
        n
        for n, statement in enumerate(code)
        if writes(statement, counter) and not ATOMIC_ADD.fullmatch(statement.opcode)
    ]
    stores = [n for n, statement in enumerate(code) if writes(statement, word)]
    texts = [code[n].text for n in resets + stores]
    assert len(resets) == len(stores) == 1, f"counter writes besides the count, and epoch word writes: {texts}"
    (first,), (last,) = resets, stores
    exchange = re.fullmatch(r"atom\.global(?:\.\w+)*\.exch\.b32", code[first].opcode)
    assert exchange and _operands(code[first])[1:] == [f"[{counter}]", "0"], f"the counter reset: {texts}"
    assert not (code[first].guard or code[last].guard) and code[last].opcode.startswith("st."), texts
    leaves = [
        statement.text or statement.labels
        for statement in code[first + 1 : last + 1]
        if statement.labels or statement.guard or re.match(r"(?:bra|ret|exit)\b", statement.opcode)
    ]
    assert first < last and not leaves, f"the epoch store is not in the reset's block: {leaves}"


def _missing(ptx: str, required: str, end: str, **kwargs) -> list[str]:
    return [f.describe() for f in check_executes(ptx, required, end=end, **kwargs)]


@pytest.fixture(scope="module")
def launch_chain_ptx(tmp_path_factory) -> tuple[str, QwenDecodeMegakernel]:
    with compile_target_scope(CompileTarget("cuda", configured_arch="sm_100a")):
        op = QwenDecodeMegakernel.get_or_build(model=QwenConfig(), smem_bytes=SMEM_BYTES)
        return compile_ptx(tmp_path_factory.mktemp("qwen_ptx"), compile_megakernel, op), op


def test_launch_chain_fences_and_waits(launch_chain_ptx, sm100_target) -> None:
    check_launch_chain(*launch_chain_ptx)


def _nth(ptx: str, pattern: str, n: int) -> re.Match:
    """The ``n``-th instruction line matching ``pattern``."""
    return list(re.finditer(rf"^\t({pattern}[^\n]*)$", ptx, re.MULTILINE))[n]


def _predicated(ptx: str, pattern: str, n: int = 0) -> str:
    """The instruction under a guard no thread index decides."""
    m = _nth(ptx, pattern, n)
    return f"{ptx[: m.start()]}\t@%p_data {m[1]}{ptx[m.end() :]}"


def _bypassed(ptx: str, pattern: str, n: int = 0) -> str:
    """A branch on data around the instruction."""
    m = _nth(ptx, pattern, n)
    return f"{ptx[: m.start()]}\t@%p_data bra $L_mut;\n\t{m[1]}\n$L_mut:{ptx[m.end() :]}"


def _entry_wait_at_return(ptx: str) -> str:
    """Launch 0's entry wait, under its own launch test, moved to just before the return."""
    m = _nth(ptx, WAIT, 0)
    test = re.findall(r"@(%p\d+) bra", ptx[: m.start()])[-1]  # the branch around it: launch != 0
    ptx = ptx[: m.start()] + ptx[m.end() + 1 :]
    at = ptx.rindex("\tret;")
    return f"{ptx[:at]}\t@!{test} {m[1]}\n{ptx[at:]}"


def _trigger_before_entry_wait(ptx: str) -> str:
    """A trigger just before launch 0's entry wait, ahead of the release fence; PTX ignores the
    CTA's later fenced trigger."""
    m = _nth(ptx, WAIT, 0)
    return f"{ptx[: m.start()]}\tgriddepcontrol.launch_dependents;\n{ptx[m.start() :]}"


def _no_cta0_trigger(ptx: str) -> str:
    """CTA 0's only trigger, the one after the release fence, deleted."""
    m = re.search(rf"{RELEASE};\n(?:\t//[^\n]*\n)*(\t{TRIGGER};\n)", ptx)
    return ptx[: m.start(1)] + ptx[m.end(1) :]


def _epoch_respelled(ptx: str, spelling: str) -> str:
    """The epoch read spelled ``spelling`` (``ld.global.u32``, the generic ``ld.volatile.b32``)."""
    m = _nth(ptx, _epoch_read(ptx), 0)
    return ptx[: m.start(1)] + re.sub(r"^ld[\w:.]*", spelling, m[1]) + ptx[m.end(1) :]


def _epoch_respelled_without_barrier(ptx: str, spelling: str) -> str:
    """The epoch read respelled (``_epoch_respelled``), and the final compute barrier deleted."""
    ptx = _epoch_respelled(ptx, spelling)
    m = _nth(ptx, CSYNC, -1)
    return ptx[: m.start()] + ptx[m.end() + 1 :]


# Launch 0's entry wait under its launch test: the launch register, and the label after the wait.
ENTRY_WAIT = r"setp\.ne\.b32\s+%p\d+, (%r\d+), 0;\n\t@%p\d+ bra\s+(\$L__BB\d+_\d+);\n(?:\t//[^\n]*\n)*\t" + WAIT


def _access_before_entry_wait(ptx: str, access: str) -> str:
    """``access`` of a kernel parameter's pointer (``{pointer}``; %rg is a scratch register) just
    before launch 0's entry wait."""
    pointer = re.search(r"ld\.param\.b64\s+(%rd\d+),", ptx)[1]
    m = _nth(ptx, WAIT, 0)
    return f"{ptx[: m.start()]}\t{{ .reg .b32 %rg; {access.format(pointer=pointer)} }}\n{ptx[m.start() :]}"


def _after_entry_wait(ptx: str, code: str) -> str:
    """``code`` just after launch 0's entry wait, at the label every thread reaches: before the
    triggers and the CTA's ``bar.sync 0``."""
    label = re.search(ENTRY_WAIT, ptx)[2]
    at = ptx.index(f"{label}:\n") + len(f"{label}:\n")
    return ptx[:at] + code + ptx[at:]


def _bulk_load_after_entry_wait(ptx: str) -> str:
    """A non-tensor bulk copy of a kernel parameter's pointer into shared memory just after launch
    0's entry wait, ahead of the global proxy fence: the code CuTeDSL emits for a CopyBulkG2SOp
    copy of the embedding."""
    pointer = re.search(r"ld\.param\.b64\s+(%rd\d+),", ptx)[1]
    copy = (
        "{ .reg .b32 %rg; cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes "
        f"[__dynamic_shmem__0], [{pointer}], 16, [%rg]; }}"
    )
    return _after_entry_wait(ptx, f"\t{copy}\n")


def _prefetch_before_proxy_fence(ptx: str, prefetch: str) -> str:
    """A bulk prefetch of a kernel parameter's pointer (``{pointer}``; %rg is a scratch register)
    just before the load warp's global proxy fence: the code ``cute.prefetch`` of the previous
    token's K block emits there."""
    pointer = re.search(r"ld\.param\.b64\s+(%rd\d+),", ptx)[1]
    m = _nth(ptx, PROXY, 0)
    return f"{ptx[: m.start()]}\t{{ .reg .b32 %rg; {prefetch.format(pointer=pointer)} }}\n{ptx[m.start() :]}"


def _count_in_every_warp(ptx: str) -> str:
    """The CTA's count guarded by the lane instead of the thread index, so lane 0 of every compute
    warp counts: the code ``advance_epoch(..., lane, ...)`` emits."""
    m = re.search(
        rf"setp\.ne\.b32\s+(%p\d+), %r\d+, 0;(?=\n\t@\1 bra\s+\$L__BB\d+_\d+;\n\tadd\.s64[^\n]*\n\t{COUNT})", ptx
    )
    lane = f"{{ .reg .b32 %rl; mov.u32 %rl, %laneid; setp.ne.b32 {m[1]}, %rl, 0; }}"
    return ptx[: m.start()] + lane + ptx[m.end() :]


def _before_return(ptx: str, code: str) -> str:
    """``code`` just before the kernel's return, which every thread reaches, the chosen lane
    after its exit wait."""
    at = ptx.rindex("\tret;")
    return f"{ptx[:at]}\t{code}\n{ptx[at:]}"


def _epoch_read_narrowed(ptx: str, width: int, first_warp_only: bool) -> str:
    """The epoch read respelled as an ``ld.global`` of ``width`` bits, in the first compute warp only
    (the others keep the 32-bit read) or in every compute thread: the code ``cute.recast_tensor`` of
    the epoch word emits."""
    m = _nth(ptx, _epoch_read(ptx), 0)
    narrow = re.sub(r"^ld[\w:.]*", f"ld.global.b{width}", m[1])
    if first_warp_only:
        narrow = (
            f"{{ .reg .b32 %rw; .reg .pred %pw; mov.u32 %rw, %tid.x; setp.lt.u32 %pw, %rw, 32; "
            f"@%pw {narrow} @!%pw {m[1]} }}"
        )
    return ptx[: m.start(1)] + narrow + ptx[m.end(1) :]


def _epoch_read_in_first_warp(ptx: str) -> str:
    """The epoch word read only by the first compute warp; the other compute threads keep 0."""
    m = _nth(ptx, _epoch_read(ptx), 0)
    value = re.search(r"\s(%r\d+),", m[1])[1]
    read = (
        f"\t{{ .reg .b32 %rw; .reg .pred %pw; mov.u32 %rw, %tid.x; setp.lt.u32 %pw, %rw, 32; "
        f"mov.u32 {value}, 0; @%pw {m[1]} }}"
    )
    return ptx[: m.start()] + read + ptx[m.end() :]


def _wait_at_entry(ptx: str, tid: int | None = None) -> str:
    """A wait in launches past 0, in thread ``tid`` (the chosen lane by default), just after
    launch 0's entry wait (``_after_entry_wait``)."""
    launch = re.search(ENTRY_WAIT, ptx)[1]
    if tid is None:
        tid = re.search(
            r"setp\.ne\.b32\s+%p\d+, %r\d+, (\d+);\n\t@%p\d+ bra\s+\$L__BB\d+_\d+;\n\tfence\.release\.gpu", ptx
        )[1]
    wait = (
        f"\t{{ .reg .pred %pl, %pt; .reg .b32 %rt; setp.ne.b32 %pl, {launch}, 0; mov.u32 %rt, %tid.x; "
        f"setp.eq.b32 %pt, %rt, {tid}; and.pred %pl, %pl, %pt; @%pl griddepcontrol.wait; }}\n"
    )
    return _after_entry_wait(ptx, wait)


def _exit_wait_at_entry(ptx: str) -> str:
    """A later launch's exit wait, still in the chosen lane and launches past 0, moved to just
    after launch 0's entry wait (``_wait_at_entry``)."""
    m = _nth(ptx, WAIT, -1)
    return _wait_at_entry(ptx[: m.start()] + ptx[m.end() + 1 :])


@pytest.mark.parametrize(
    "mutate",
    [
        _entry_wait_at_return,
        _trigger_before_entry_wait,
        _no_cta0_trigger,
        _epoch_read_in_first_warp,
        _exit_wait_at_entry,
        partial(_wait_at_entry, tid=32),  # thread 32 also waits, before the CTA's bar.sync 0
        _bulk_load_after_entry_wait,
        partial(_prefetch_before_proxy_fence, prefetch="cp.async.bulk.prefetch.L2.global [{pointer}], 16;"),
        partial(
            _prefetch_before_proxy_fence,
            prefetch="cp.async.bulk.prefetch.tensor.2d.L2.global.tile [{pointer}, {{%rg, %rg}}];",
        ),
        _count_in_every_warp,
        partial(_epoch_respelled_without_barrier, spelling="ld.global.u32"),
        partial(_epoch_respelled_without_barrier, spelling="ld.volatile.b32"),
        partial(_epoch_respelled, spelling="ld.global.nc.u32"),  # the last CTA rewrites the word
        partial(_epoch_read_narrowed, width=8, first_warp_only=True),
        partial(_epoch_read_narrowed, width=16, first_warp_only=False),
    ]
    # Before launch 0's entry wait, a load, a store, an asynchronous copy and prefetches into
    # either cache, generic or global, each outside the allow-list.
    + [
        partial(_access_before_entry_wait, access=access)
        for access in (
            "ld.volatile.b32 %rg, [{pointer}];",
            "st.volatile.b32 [{pointer}], %rg;",
            "cp.async.cg.shared.global [__dynamic_shmem__0], [{pointer}], 16;",
            "prefetch.L2 [{pointer}];",
            "prefetchu.L1 [{pointer}];",
        )
    ]
    # CTA and cluster synchronization after the chosen lane's exit wait.
    + [
        partial(_before_return, code=code)
        for code in (
            "{ .reg .b32 %rr; .reg .pred %pr; setp.eq.u32 %pr, %rr, 0; barrier.red.popc.u32 %rr, 4, 384, %pr; }",
            "barrier.cluster.arrive; barrier.cluster.wait;",
            "bar.sync 0, 384;",
        )
    ],
)
def test_launch_chain_order_mutants_fail(launch_chain_ptx, sm100_target, mutate) -> None:
    ptx, op = launch_chain_ptx
    with pytest.raises(AssertionError):
        check_launch_chain(mutate(ptx), op)


@pytest.mark.parametrize("spelling", ["ld.global.u32", "ld.volatile.b32", "ld.relaxed.gpu.b32"])
def test_launch_chain_reads_the_epoch_in_any_global_or_generic_load(launch_chain_ptx, sm100_target, spelling) -> None:
    """The epoch read may be any scalar 32-bit global or generic ``ld`` of the epoch word that is not
    non-coherent, so the respelled reads among the mutants fail for what else they change."""
    ptx, op = launch_chain_ptx
    check_launch_chain(_epoch_respelled(ptx, spelling), op)


def test_launch_chain_allows_a_proxy_fence_before_the_entry_wait(launch_chain_ptx, sm100_target) -> None:
    """A global proxy fence before launch 0's entry wait accesses no memory, so it passes, while
    the one after the wait still orders the TMA loads."""
    ptx, op = launch_chain_ptx
    m = _nth(ptx, WAIT, 0)
    check_launch_chain(f"{ptx[: m.start()]}\tfence.proxy.async.global;\n{ptx[m.start() :]}", op)


@cute.jit
def _advance_epoch_counting_twice(state, epoch, tid, launch):
    """``advance_epoch`` with a second increment of the counter: the original count left in
    place beside the fetch-add whose result decides the last count."""
    if tid == 0:
        ctas = cute.arch.grid_dim()[0]
        counter = state.iterator + 2 * launch + 1
        cute.arch.atomic_add(counter, Int32(1), sem="acq_rel", scope="gpu")
        finished = cute.arch.atomic_add(counter, Int32(1), sem="acq_rel", scope="gpu")
        if finished == ctas - 1:
            cute.arch.atomic_exch(counter, Int32(0), scope="gpu")
            state[2 * launch] = epoch


@cute.jit
def _advance_epoch_counting_in_scoped_asm(state, epoch, tid, launch):
    """``advance_epoch`` with a second increment of the counter in inline assembly that declares
    its result register in a scope of its own, on the same line as the add."""
    if tid == 0:
        ctas = cute.arch.grid_dim()[0]
        counter = state.iterator + 2 * launch + 1
        inline_ptx("{ .reg .u32 old; atom.global.acq_rel.add.u32 old, [$0], 1; }", read_only_args=[counter.toint()])
        finished = cute.arch.atomic_add(counter, Int32(1), sem="acq_rel", scope="gpu")
        if finished == ctas - 1:
            cute.arch.atomic_exch(counter, Int32(0), scope="gpu")
            state[2 * launch] = epoch


def _advance_epoch_adding(step: int):
    """``advance_epoch`` counting its CTA with an atomic add of ``step`` instead of 1."""

    @cute.jit
    def advance_epoch(state, epoch, tid, launch):
        if tid == 0:
            ctas = cute.arch.grid_dim()[0]
            counter = state.iterator + 2 * launch + 1
            finished = cute.arch.atomic_add(counter, Int32(step), sem="acq_rel", scope="gpu")
            if finished == ctas - 1:
                cute.arch.atomic_exch(counter, Int32(0), scope="gpu")
                state[2 * launch] = epoch

    return advance_epoch


@cute.jit
def _advance_epoch_clearing_the_counter_first(state, epoch, tid, launch):
    """``advance_epoch`` with CTA 0 clearing the counter before its count: a CTA that counted
    first then loses its count, so no CTA sees the last count and the epoch never advances."""
    if tid == 0:
        ctas = cute.arch.grid_dim()[0]
        counter = state.iterator + 2 * launch + 1
        if cute.arch.block_idx()[0] == 0:
            cute.arch.store(counter, Int32(0), sem="relaxed", scope="gpu")
        finished = cute.arch.atomic_add(counter, Int32(1), sem="acq_rel", scope="gpu")
        if finished == ctas - 1:
            cute.arch.atomic_exch(counter, Int32(0), scope="gpu")
            state[2 * launch] = epoch


@cute.jit
def _advance_epoch_on_every_count(state, epoch, tid, launch):
    """``advance_epoch`` with its epoch store outdented by one level, out of the last count's
    branch: every CTA's thread 0 then rewrites the epoch word when it counts, before the other
    CTAs may have read it."""
    if tid == 0:
        ctas = cute.arch.grid_dim()[0]
        counter = state.iterator + 2 * launch + 1
        finished = cute.arch.atomic_add(counter, Int32(1), sem="acq_rel", scope="gpu")
        if finished == ctas - 1:
            cute.arch.atomic_exch(counter, Int32(0), scope="gpu")
        state[2 * launch] = epoch


@pytest.mark.parametrize(
    "advance_epoch, error",
    [
        (_advance_epoch_counting_twice, "counter increments"),
        (_advance_epoch_counting_in_scoped_asm, "counter increments"),
        (_advance_epoch_adding(0), "counter increments"),
        (_advance_epoch_adding(2), "counter increments"),
        (_advance_epoch_clearing_the_counter_first, "counter writes besides the count"),
        (_advance_epoch_on_every_count, "the epoch store is not in the reset's block"),
    ],
    ids=["count-twice", "count-twice-in-scoped-asm", "add-0", "add-2", "clear-before-count", "store-on-every-count"],
)
def test_launch_chain_rejects_compiled_epoch_mutants(sm100_target, tmp_path, monkeypatch, advance_epoch, error) -> None:
    """The kernel compiled with a second increment of the counter, in CuTeDSL or in scoped inline
    assembly, or with a count that adds 0 or 2 (property 3), or with a store clearing the counter
    before the count or the epoch store outside the last count's branch (property 4), fails the
    guard for that property alone."""
    monkeypatch.setattr(core, "advance_epoch", advance_epoch)
    op = QwenDecodeMegakernel.get_or_build(model=QwenConfig(), smem_bytes=SMEM_BYTES)
    ptx = compile_ptx(tmp_path, compile_megakernel, op)
    with pytest.raises(AssertionError, match=error):
        check_launch_chain(ptx, op)


@pytest.mark.parametrize("mutate", [_predicated, _bypassed])
@pytest.mark.parametrize(
    "pattern, n",
    [(WAIT, 0), (WAIT, 1), (RELEASE, 0), (PROXY, 0), (CSYNC, -1), (COUNT, 0)],
    ids=["entry-wait", "exit-wait", "release-fence", "proxy-fence", "final-csync", "count"],
)
def test_launch_chain_mutants_fail(launch_chain_ptx, sm100_target, mutate, pattern, n) -> None:
    ptx, op = launch_chain_ptx
    with pytest.raises(AssertionError):
        check_launch_chain(mutate(ptx, pattern, n), op)
