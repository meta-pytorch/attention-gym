"""SysRing PTX templates: vary one ordering edge without changing the others."""

import pytest

pytest.importorskip("cutlass.cute")

from attn_gym.warpdrive.ptx_check import check_sys_comm

POLL = """poll:
ld.acquire.sys.global.u64 seen, [pad]; // sys_comm:wait
setp.eq.u64 done, seen, epoch;
@!done bra poll;"""
RELAXED_POLL = POLL.replace("acquire", "relaxed")
RELEASE = "st.release.sys.global.u64 [peer], epoch; // sys_comm:release"
RELAXED_RELEASE = RELEASE.replace("release.sys", "relaxed.sys")
FENCE = "fence.acq_rel.sys;"
ACQUIRE_ALIAS = "fence.proxy.alias.acquire.sys;"
RELEASE_ALIAS = "fence.proxy.alias.release.sys;"
PROXY = "fence.proxy.async.global;"
STORE = "st.global.u32 [slot], word; // sys_comm:store"
LOAD = "ld.global.u32 word, [slot]; // sys_comm:load"
PUT = "cp.async.bulk.global.shared::cta.bulk_group [slot], [src], 64; // sys_comm:put"
COMMIT = "cp.async.bulk.commit_group;"
DRAIN = "cp.async.bulk.wait_group 0;"
ARM = "mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 state, [bar], 64;"
GET = "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [dst], [slot], 64, [bar]; // sys_comm:get"
WAIT = """retry:
mbarrier.try_wait.acquire.cta.shared::cta.b64 done, [bar], state;
@!done bra retry;"""


def _entry(*lines: str) -> str:
    return "\n".join((".entry stream() .reqntid 32", "{", *lines, "ret;", "}"))


def _rules(*lines: str, aliased: bool = False) -> set[str]:
    return {f.rule for f in check_sys_comm(_entry(*lines), aliased=aliased)}


@pytest.mark.parametrize("order", ["gpu", "cta", "cluster", "volatile", "", "width"])
@pytest.mark.parametrize("side", ["poll", "release"])
def test_signal_access_itself_must_be_strong_system_u64(order, side):
    def mutate(ins, sem):
        if order == "width":
            return ins.replace("global.u64", "global.u32")
        scope = f"{sem}.{order}." if order in ("gpu", "cta", "cluster") else "volatile." if order else ""
        return ins.replace(f"{sem}.sys.", scope)

    poll = mutate(POLL, "acquire") if side == "poll" else POLL
    release = mutate(RELEASE, "release") if side == "release" else RELEASE
    assert _rules(poll, FENCE, STORE, FENCE, release) == {"sys-scope"}


@pytest.mark.parametrize("payload", [STORE, LOAD])
def test_only_successful_patterns_cover_the_payload(payload):
    assert not _rules(RELAXED_POLL, FENCE, payload, FENCE, RELAXED_RELEASE)
    assert _rules(RELAXED_POLL, payload, FENCE, RELAXED_RELEASE) == {"sys-pattern"}
    assert _rules(RELAXED_POLL, FENCE, payload, RELAXED_RELEASE) == {"sys-pattern"}
    # A fence on failure cannot cover the next successful poll, even across a back edge.
    retry = RELAXED_POLL.replace("@!done bra poll;", "@done bra ok; fence.acq_rel.sys; bra poll; ok:")
    assert _rules(retry, payload, RELEASE) == {"sys-pattern"}
    assert _rules(POLL.replace("@!done", "@done"), FENCE, payload, RELEASE) == {"sys-pattern"}
    assert _rules(RELAXED_POLL, "@maybe " + FENCE, payload, RELEASE) == {"sys-pattern"}
    assert _rules(POLL, payload, "@maybe " + FENCE, RELAXED_RELEASE) == {"sys-pattern"}


@pytest.mark.parametrize("payload", [(PUT, COMMIT, DRAIN), (ARM, GET, WAIT)])
def test_global_proxy_fence_follows_end_of_acquire(payload):
    assert not _rules(RELAXED_POLL, FENCE, PROXY, *payload, RELEASE)
    assert not _rules(POLL, "fence.proxy.async;", *payload, RELEASE)
    assert _rules(RELAXED_POLL, PROXY, FENCE, *payload, RELEASE) == {"sys-proxy"}
    for proxy in ("", "fence.proxy.async.shared::cta;", "@maybe " + PROXY):
        assert _rules(POLL, proxy, *payload, RELEASE) == {"sys-proxy"}


def test_directional_alias_fences_cover_the_handoff():
    assert not check_sys_comm(_entry(POLL, ACQUIRE_ALIAS, STORE, RELEASE_ALIAS, RELEASE))
    assert not _rules(POLL, STORE, RELEASE)
    assert _rules(POLL, STORE, RELEASE_ALIAS, RELEASE, aliased=True) == {"sys-alias"}
    assert _rules(POLL, ACQUIRE_ALIAS, STORE, RELEASE, aliased=True) == {"sys-alias"}
    assert _rules(ACQUIRE_ALIAS, POLL, STORE, RELEASE_ALIAS, RELEASE, aliased=True) == {"sys-alias"}
    assert _rules(POLL, ACQUIRE_ALIAS, RELEASE_ALIAS, STORE, RELEASE, aliased=True) == {"sys-alias"}


@pytest.mark.parametrize(
    "drain",
    [
        (DRAIN,),
        (COMMIT,),
        (DRAIN, COMMIT),
        ("@maybe " + COMMIT, DRAIN),
        (COMMIT, "@maybe " + DRAIN),
        (COMMIT, "cp.async.bulk.wait_group 1;"),
        (COMMIT, "cp.async.bulk.wait_group.read 0;"),
        (COMMIT, "cp.async.bulk.wait_group.sync_restrict::proxy::async 0;"),
        (COMMIT, PUT, DRAIN),
    ],
)
def test_ready_and_return_need_full_put_completion(drain):
    findings = check_sys_comm(_entry(POLL, PROXY, PUT, *drain, RELEASE), aliased=False)
    assert [f.rule for f in findings] == ["sys-drain", "sys-drain"]
    assert findings[0].text.startswith("st.release") and findings[1].text == "ret"
    assert all("cp.async.bulk.global" in f.origin_text and f.describe() for f in findings)


def test_another_lane_cannot_drain_the_group():
    lane = "mov.u32 %r1, %laneid; setp.eq.u32 %p1, %r1, 0;"
    before = (lane, "@!%p1 bra skip;", POLL, PROXY, PUT, "skip:")
    assert not _rules(*before, "@%p1 " + COMMIT, "@%p1 " + DRAIN, "@%p1 " + RELEASE)
    assert _rules(*before, "@!%p1 " + COMMIT, DRAIN, "@%p1 " + RELEASE) == {"sys-drain"}


@pytest.mark.parametrize(
    "get",
    [
        (GET, WAIT),
        (ARM, GET, WAIT.replace("state", "old")),
        (ARM, GET, "mov.b64 state, old;", WAIT),
        (ARM, GET, WAIT.replace("[bar]", "[other]")),
        (ARM, GET.replace("[bar]", "[other]"), WAIT),
        (ARM, GET.replace("64", "32"), WAIT),
        (ARM, GET, WAIT.replace("acquire", "relaxed")),
        (ARM, GET, WAIT.replace("@!done bra retry;", "")),
        (ARM, GET, WAIT.replace("@!done", "@done")),
        (ARM, GET, "@skip bra publish;", WAIT, "publish:"),
        (ARM, WAIT, GET),
    ],
)
def test_free_needs_current_load_phase_and_successful_wait(get):
    assert _rules("outer:", POLL, PROXY, *get, RELEASE, "@more bra outer;") == {"sys-drain"}


@pytest.mark.parametrize("transfer, completion", [((PUT, COMMIT), DRAIN), ((ARM, GET), WAIT)])
def test_release_fences_must_follow_completion(transfer, completion):
    prefix = (POLL, ACQUIRE_ALIAS, PROXY, *transfer)
    assert not _rules(*prefix, completion, RELEASE_ALIAS, FENCE, RELAXED_RELEASE, aliased=True)
    assert _rules(*prefix, FENCE, completion, RELAXED_RELEASE) == {"sys-pattern"}
    assert _rules(*prefix, RELEASE_ALIAS, completion, RELEASE, aliased=True) == {"sys-alias"}


def test_metadata_excludes_local_words_and_rejects_ambiguous_sites():
    assert not _rules("ld.global.u64 n, [cursor];", POLL, LOAD, RELEASE, "st.global.u64 [cursor], n;")
    for line in ("", "// sys_comm:wait", "mov.u64 x, y; " + RELEASE, "st.global.u32 [x], y; // sys_comm:unknown"):
        with pytest.raises(ValueError, match="sys_comm"):
            check_sys_comm(_entry(line))


@pytest.mark.parametrize("site", ["put", "wait", "release"])
def test_missing_handoff_marker_does_not_hide_a_symmetric_access(site):
    ptx = _entry(POLL, PROXY, PUT, COMMIT, DRAIN, RELEASE)
    assert not check_sys_comm(ptx, aliased=False)
    findings = check_sys_comm(ptx.replace(f"// sys_comm:{site}", ""), aliased=False)
    assert "sys-pattern" in {f.rule for f in findings}


def test_identically_named_token_in_a_different_scope_is_not_the_current_phase():
    assert _rules(POLL, PROXY, "{", ARM, GET, "}", "{", WAIT, "}", RELEASE) == {"sys-drain"}


def test_success_must_compare_the_load_against_a_distinct_epoch():
    assert _rules(POLL.replace("seen, epoch", "seen, seen"), STORE, RELEASE) == {"sys-pattern"}


def test_an_overlapping_wait_cannot_change_the_handoff_being_checked():
    assert _rules(POLL, POLL.replace("poll", "other"), STORE, RELEASE) == {"sys-pattern"}
