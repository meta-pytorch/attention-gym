"""Exercise the Modal CI failure budget and reporting without allocating a GPU."""

import contextlib
import os
import shutil
import subprocess
import sys
import time
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest

pytest.importorskip("modal", reason="Modal runner tests require the optional Modal client")


@pytest.fixture
def runner(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """Load the CI runner without building images or depending on wheel-mode environment state."""
    import modal

    monkeypatch.delenv("ATTN_GYM_WHEEL", raising=False)
    monkeypatch.setattr(modal, "is_local", lambda: False)
    spec = spec_from_file_location(
        "_modal_test_runner", Path(__file__).resolve().parents[1] / "tools" / "modal_tests.py"
    )
    assert spec is not None and spec.loader is not None
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("extras", [["tests"], ["linear", "dev"]])
def test_image_ships_runner_with_requested_dependencies(runner: ModuleType, extras: list[str]):
    """Keep runner regression tests mounted and the two dependency environments separate."""
    image = Mock()
    image.pip_install_from_pyproject.return_value = image
    image.add_local_python_source.return_value = image
    image.add_local_dir.return_value = image
    image.add_local_file.return_value = image

    assert runner.configure_local_image(image, extras) is image

    # tools/ ships the runner itself.
    image.add_local_dir.assert_any_call(runner.ROOT_PATH / "tools", remote_path="/root/tools")
    image.add_local_dir.assert_any_call(runner.ROOT_PATH / "attn_gym", remote_path="/root/attn_gym")
    image.pip_install_from_pyproject.assert_called_once_with(
        str(runner.ROOT_PATH / "pyproject.toml"), optional_dependencies=extras, pre=True
    )


def test_remote_pytest_keeps_fuzz_opt_in(runner: ModuleType, tmp_path: Path):
    """The mounted configuration must exclude fuzz, while explicit selection still runs it."""
    image = Mock()
    image.pip_install_from_pyproject.return_value = image
    image.add_local_dir.return_value = image

    def mount_file(source: Path, remote_path: str):
        shutil.copyfile(source, tmp_path / Path(remote_path).name)
        return image

    image.add_local_file.side_effect = mount_file
    runner.configure_local_image(image, ["tests"])
    tests = tmp_path / "test"
    tests.mkdir()
    (tests / "test_selection.py").write_text(
        "import pytest\ndef test_default():\n    pass\n@pytest.mark.fuzz\ndef test_campaign():\n    pass\n"
    )
    for options, selected in (([], "test_default"), (["-m", "fuzz"], "test_campaign")):
        result = subprocess.run(
            [sys.executable, "-m", "pytest", "-n", "0", "-v", *options],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        assert "1 passed, 1 deselected" in result.stdout, result.stdout
        assert f"test_selection.py::{selected} PASSED" in result.stdout, result.stdout
        assert "PytestUnknownMarkWarning" not in result.stdout, result.stdout


def test_failure_report_includes_assertions_and_errors(runner: ModuleType, tmp_path: Path):
    """Preserve both assertion failures and setup errors in the GitHub summary."""
    report = tmp_path / "report.xml"
    report.write_text(
        '<testsuites><testsuite tests="4" failures="1" errors="1" skipped="1" time="2.5">'
        '<testcase name="passes"/>'
        '<testcase name="asserts"><failure>unsupported sink</failure></testcase>'
        '<testcase name="errors"><error message="setup failed"/></testcase>'
        '<testcase name="skips"><skipped/></testcase>'
        "</testsuite></testsuites>"
    )
    summary = runner.format_pytest_summary(report)
    assert "1 passed, 1 failed, 1 errors, 1 skipped" in summary
    assert "unsupported sink" in summary
    assert "setup failed" in summary


def test_pytest_failure_budget_and_missing_report(runner: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """Remove stale reports and expose signal termination without hiding the pytest command."""
    report = tmp_path / "report.xml"
    report.write_text("stale report")
    run = Mock(return_value=SimpleNamespace(returncode=-9))
    monkeypatch.setattr(runner.subprocess, "run", run)

    return_code, summary = runner.execute_pytest(["test"], report, "Suite")

    assert return_code == -9
    assert "exited with code -9 before writing a report" in summary
    assert not report.exists()
    command = run.call_args.args[0]
    assert "--maxfail=50" in command
    assert "--instafail" in command
    assert "-vra" in command
    assert not any(option.startswith("--dist") for option in command)
    assert command[command.index("-n") + 1] == str(runner.PYTEST_WORKERS)


@pytest.mark.parametrize("preflight_code", [0, 1, 5])
def test_dependency_preflight_gates_full_suite(
    runner: ModuleType, monkeypatch: pytest.MonkeyPatch, preflight_code: int
):
    """A failed or uncollected dependency smoke never launches the expensive matrix."""
    execute = Mock(side_effect=[(preflight_code, "preflight"), (0, "suite")])
    monkeypatch.setattr(runner, "execute_pytest", execute)
    monkeypatch.setattr(runner, "persistent_compile_cache", lambda suite: contextlib.nullcontext())

    return_code, summary = runner.run_pytest.local()

    assert return_code == preflight_code
    assert "preflight" in summary
    first_call = execute.call_args_list[0]
    assert first_call.args[0] == ["test/test_gather_attn_cute.py::test_cute_dependency_smoke[forced-sink]"]
    assert first_call.kwargs == {"workers": 0, "require_pass": True}
    assert execute.call_count == (1 if preflight_code else 2)
    if not preflight_code:
        assert "suite" in summary


def test_suites_split_the_tests_without_overlap(runner: ModuleType, monkeypatch: pytest.MonkeyPatch):
    """The main suite ignores exactly the paths that the warpdrive suite runs."""
    execute = Mock(return_value=(0, "suite"))
    monkeypatch.setattr(runner, "execute_pytest", execute)
    monkeypatch.setattr(runner, "persistent_compile_cache", lambda suite: contextlib.nullcontext())

    runner.run_warpdrive_pytest.local()
    runner.run_pytest.local()

    warpdrive, _, main = (call.args[0] for call in execute.call_args_list)
    assert main == ["test", *(f"--ignore={path}" for path in warpdrive)]
    assert {"test/gdn", "test/kda", "test/test_wd_sync.py"} <= set(warpdrive)
    assert all((runner.ROOT_PATH / path).exists() for path in warpdrive)


@pytest.mark.parametrize("testcase", ["<testcase/>", "<testcase><skipped/></testcase>", ""])
def test_dependency_preflight_requires_a_passed_testcase(
    runner: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, testcase: str
):
    """A successful pytest exit is not evidence that the required dependency ran."""
    report = tmp_path / "preflight.xml"

    def run(*args, **kwargs):
        report.write_text(f"<testsuites><testsuite>{testcase}</testsuite></testsuites>")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(runner.subprocess, "run", run)
    return_code, summary = runner.execute_pytest(["smoke"], report, "Preflight", workers=0, require_pass=True)
    assert return_code == (0 if testcase == "<testcase/>" else 1)
    if return_code:
        assert "no passed testcase" in summary


def test_compile_cache_round_trip_keeps_recent_entries(runner: ModuleType, tmp_path: Path):
    """A saved cache restores byte-for-byte with its compile times; stale entries are dropped."""
    archive = tmp_path / "volume" / "main.tar"
    runner.restore_compile_cache(archive, tmp_path / "cold")  # a missing archive is a cold start
    assert not (tmp_path / "cold").exists()

    cache = tmp_path / "cache"
    fresh = cache / "attn_gym_cute" / "v5" / "kernel.o"
    stale = cache / "triton" / "old" / "kernel.cubin"
    for path in (fresh, stale):
        path.parent.mkdir(parents=True)
        path.write_bytes(path.name.encode())
    week_ago = time.time() - 7 * 24 * 60 * 60
    os.utime(stale, (week_ago, week_ago))
    compiled_at = fresh.stat().st_mtime

    runner.save_compile_cache(cache, archive, max_age_seconds=24 * 60 * 60)
    restored = tmp_path / "restored"
    runner.restore_compile_cache(archive, restored)

    files = [path.relative_to(restored) for path in restored.rglob("*") if path.is_file()]
    assert files == [fresh.relative_to(cache)]
    assert (restored / files[0]).read_bytes() == b"kernel.o"
    assert (restored / files[0]).stat().st_mtime == pytest.approx(compiled_at, abs=1)
    assert [path.name for path in archive.parent.iterdir()] == ["main.tar"]


def test_failed_cache_upload_preserves_previous_archive(
    runner: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    """An interrupted upload must not destroy the last cache a later run can restore."""
    cache = tmp_path / "cache"
    cache.mkdir()
    entry = cache / "kernel.o"
    entry.write_bytes(b"previous compile")
    archive = tmp_path / "volume" / "main.tar"
    runner.save_compile_cache(cache, archive, max_age_seconds=60)
    entry.write_bytes(b"new compile")
    monkeypatch.setattr(runner.shutil, "copyfile", Mock(side_effect=OSError("upload failed")))
    with pytest.raises(OSError, match="upload failed"):
        runner.save_compile_cache(cache, archive, max_age_seconds=60)
    restored = tmp_path / "restored"
    runner.restore_compile_cache(archive, restored)
    assert (restored / "kernel.o").read_bytes() == b"previous compile"


def test_compile_cache_ages_entries_from_their_last_read(runner: ModuleType, tmp_path: Path):
    """An old compile that a run reads survives two saves; one nobody reads is dropped."""
    cache = tmp_path / "cache"
    read, unread = cache / "triton" / "read.cubin", cache / "triton" / "unread.cubin"
    week_ago = time.time() - 7 * 24 * 60 * 60
    for path in (read, unread):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(path.name.encode())
        os.utime(path, (week_ago, week_ago))
    # A read advances only atime; set it explicitly so noatime mounts still test this.
    read_at = time.time()
    os.utime(read, (read_at, week_ago))
    archive = tmp_path / "volume" / "main.tar"
    runner.save_compile_cache(cache, archive, max_age_seconds=24 * 60 * 60)

    # The next run restores atime and mtime to the archived last use and never reads the entry.
    restored = tmp_path / "restored"
    runner.restore_compile_cache(archive, restored)
    assert [path.name for path in restored.rglob("*") if path.is_file()] == ["read.cubin"]
    assert (restored / "triton" / "read.cubin").stat().st_mtime == pytest.approx(read_at, abs=1)
    runner.save_compile_cache(restored, archive, max_age_seconds=24 * 60 * 60)
    again = tmp_path / "again"
    runner.restore_compile_cache(archive, again)
    assert (again / "triton" / "read.cubin").read_bytes() == b"read.cubin"


@pytest.mark.parametrize(("main_code", "warpdrive_code"), [(0, 0), (1, 0), (0, -9)])
def test_main_runs_suites_together_and_fails_if_either_fails(
    runner: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    main_code: int,
    warpdrive_code: int,
):
    """Request both GPUs before waiting on either, then publish both summaries."""
    summary_file = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary_file))
    events = []

    def suite(name: str, code: int) -> SimpleNamespace:
        def get():
            events.append(f"get {name}")
            return code, name

        def spawn():
            events.append(f"spawn {name}")
            return SimpleNamespace(get=get)

        return SimpleNamespace(spawn=spawn)

    monkeypatch.setattr(runner, "run_pytest", suite("main", main_code))
    monkeypatch.setattr(runner, "run_warpdrive_pytest", suite("warpdrive", warpdrive_code))

    with pytest.raises(SystemExit) if main_code or warpdrive_code else contextlib.nullcontext():
        runner.main()

    assert events == ["spawn main", "spawn warpdrive", "get main", "get warpdrive"]
    assert summary_file.read_text() == "mainwarpdrive"


@pytest.mark.parametrize("timed_out_suite", ["run_pytest", "run_warpdrive_pytest"])
def test_main_publishes_finished_suite_when_the_other_times_out(
    runner: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, timed_out_suite: str
):
    """Wait for and publish the other suite even if either remote call times out."""
    summary_file = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary_file))

    def timed_out():
        raise TimeoutError("remote deadline")

    for name in ("run_pytest", "run_warpdrive_pytest"):
        get = timed_out if name == timed_out_suite else lambda: (0, "finished summary\n")
        monkeypatch.setattr(runner, name, SimpleNamespace(spawn=lambda get=get: SimpleNamespace(get=get)))

    with pytest.raises(TimeoutError):
        runner.main()

    assert summary_file.read_text() == "finished summary\n"
