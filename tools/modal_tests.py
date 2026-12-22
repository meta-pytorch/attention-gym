import contextlib
import importlib
import os
import platform
import shutil
import subprocess
import tarfile
import tempfile
import time
import xml.etree.ElementTree as ET
from collections.abc import Iterator
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import modal

ROOT_PATH = Path(__file__).parents[1]
PYTORCH_NIGHTLY_INDEX = "https://download.pytorch.org/whl/nightly/cu134"
WHEEL_PATH = Path(os.environ["ATTN_GYM_WHEEL"]).resolve() if os.getenv("ATTN_GYM_WHEEL") else None
REMOTE_WHEEL_PATH = f"/tmp/{WHEEL_PATH.name}" if WHEEL_PATH else None
# Rebuild once per UTC day without disabling Modal's cache for every commit.
NIGHTLY_CACHE_DATE = datetime.now(UTC).date().isoformat()

# Compile artifacts persist across runs as one tarball per suite on a Volume. Tests read and write
# a local copy: pytest workers must not share cache files over the Volume's network filesystem.
CACHE_VOLUME = modal.Volume.from_name("attention-gym-compile-cache", create_if_missing=True)
CACHE_VOLUME_PATH = Path("/compile-cache-volume")
COMPILE_CACHE_PATH = Path("/tmp/compile-cache")
# Pruning costs only recompiles. Keep entries last read or written within this window; older ones
# belong to earlier nightlies or source revisions. Inductor does not key its entries on a custom
# operator's output layouts, so a run that reuses them also catches a layout changed under the
# same operator name, which would break a user's warm cache on upgrade.
CACHE_MAX_AGE_SECONDS = 24 * 60 * 60
# The first run after the daily nightly rebuild recompiles every kernel; compilation is
# CPU-bound per pytest worker, so give each worker its own core. Keep the timeout well above a
# cold run: a timed-out container never saves its compile cache, so the next run is cold again.
PYTEST_WORKERS = 12
SUITE_TIMEOUT_SECONDS = 45 * 60
# The warpdrive suite runs these and the main suite the rest, about half of a cold run each.
WARPDRIVE_TESTS = [
    "test/gdn",
    "test/kda",
    *sorted(str(path.relative_to(ROOT_PATH)) for path in ROOT_PATH.glob("test/test_wd_*.py")),
]
CACHE_ENV = {
    "WARPDRIVE_CACHE_DIR": f"{COMPILE_CACHE_PATH}/attn_gym_cute",
    "FLASH_ATTENTION_CUTE_DSL_CACHE_DIR": f"{COMPILE_CACHE_PATH}/flash_attn_cute",
    "TRITON_CACHE_DIR": f"{COMPILE_CACHE_PATH}/triton",
    "TORCHINDUCTOR_CACHE_DIR": f"{COMPILE_CACHE_PATH}/inductor",
}

base_image = (
    modal.Image.debian_slim(python_version="3.12")
    .env({"PYTORCH_NIGHTLY_CACHE_DATE": NIGHTLY_CACHE_DATE, **CACHE_ENV})
    .pip_install("torch", pre=True, index_url=PYTORCH_NIGHTLY_INDEX)
    .pip_install("pytest-instafail")
)
image = base_image
warpdrive_image = base_image


def configure_local_image(source_image: modal.Image, optional_dependencies: list[str]) -> modal.Image:
    """Install one compatible dependency set and attach the local test sources."""
    configured = source_image.pip_install_from_pyproject(
        str(ROOT_PATH / "pyproject.toml"), optional_dependencies=optional_dependencies, pre=True
    )
    if WHEEL_PATH:
        if not WHEEL_PATH.is_file() or WHEEL_PATH.suffix != ".whl":
            raise ValueError(f"ATTN_GYM_WHEEL must name an existing wheel: {WHEEL_PATH}")
        configured = (
            configured.env({"ATTN_GYM_WHEEL": REMOTE_WHEEL_PATH})
            .add_local_file(WHEEL_PATH, REMOTE_WHEEL_PATH, copy=True)
            .run_commands(
                f"python -m pip install --no-deps {REMOTE_WHEEL_PATH}",
                "python -m pip check",
            )
        )
    else:
        # Without a wheel, tests import attn_gym from the mounted sources.
        configured = configured.add_local_dir(ROOT_PATH / "attn_gym", remote_path="/root/attn_gym")
    # tools/ also ships this runner, which Modal imports remotely as tools.modal_tests.
    # test_examples_layout checks README.md and docs/ against examples/, so ship them too.
    return (
        configured.add_local_dir(ROOT_PATH / "tools", remote_path="/root/tools")
        .add_local_dir(ROOT_PATH / "test", remote_path="/root/test")
        .add_local_dir(ROOT_PATH / "examples", remote_path="/root/examples")
        .add_local_dir(ROOT_PATH / "benchmarks", remote_path="/root/benchmarks")
        .add_local_dir(ROOT_PATH / "docs", remote_path="/root/docs")
        .add_local_file(ROOT_PATH / "README.md", remote_path="/root/README.md")
        # The default suite excludes fuzz campaigns and intentional mutant hangs.
        .add_local_file(ROOT_PATH / "pyproject.toml", remote_path="/root/pyproject.toml")
    )


if modal.is_local():
    image = configure_local_image(image, ["tests"])
    warpdrive_image = configure_local_image(warpdrive_image.pip_install("pytest-xdist"), ["linear", "dev"])

app = modal.App("attention-gym-modal-tests", image=image)


def format_pytest_summary(report_path: Path, title: str = "B200 pytest summary") -> str:
    """Format a pytest JUnit report as a concise Markdown summary."""
    root = ET.parse(report_path).getroot()
    suite = root if root.tag == "testsuite" else root.find("testsuite")
    if suite is None:
        return f"## {title}\n\nPytest did not produce a readable test suite."

    total = int(suite.attrib.get("tests", 0))
    failures = int(suite.attrib.get("failures", 0))
    errors = int(suite.attrib.get("errors", 0))
    skipped = int(suite.attrib.get("skipped", 0))
    passed = total - failures - errors - skipped
    duration = float(suite.attrib.get("time", 0))
    lines = [
        f"## {title}",
        "",
        (f"**{passed} passed, {failures} failed, {errors} errors, {skipped} skipped** in {duration:.2f}s."),
    ]

    failed_tests = []
    for test_case in suite.iter("testcase"):
        failure = test_case.find("failure")
        error = test_case.find("error")
        problem = failure if failure is not None else error
        if problem is None:
            continue
        test_name = test_case.attrib.get("name", "unknown test")
        details = (problem.text or problem.attrib.get("message", "No failure details."))[-4000:]
        failed_tests.append((test_name, details.strip()))

    if failed_tests:
        lines.extend(["", "### Failures"])
        for test_name, details in failed_tests:
            lines.extend(["", f"#### `{test_name}`", "", "```text", details, "```"])

    return "\n".join(lines) + "\n"


def verify_wheel_install() -> None:
    """Require wheel-mode imports to resolve outside the mounted test checkout."""
    if WHEEL_PATH is None:
        return

    package_path = Path(importlib.import_module("attn_gym").__file__).resolve()
    if "site-packages" not in package_path.parts:
        raise RuntimeError(f"attn_gym did not import from site-packages: {package_path}")
    if Path("/root/attn_gym").exists():
        raise RuntimeError("checkout source unexpectedly exists at /root/attn_gym")
    print(f"attn_gym imported from {package_path}", flush=True)


def execute_pytest(
    test_paths: list[str],
    report_path: Path,
    title: str,
    *,
    workers: int = PYTEST_WORKERS,
    require_pass: bool = False,
) -> tuple[int, str]:
    """Run one isolated dependency-compatible pytest suite."""
    verify_wheel_install()
    report_path.unlink(missing_ok=True)
    result = subprocess.run(
        [
            "python",
            "-m",
            "pytest",
            *test_paths,
            "-n",
            str(workers),
            "-vra",
            "--tb=short",
            "--instafail",
            "--maxfail=50",
            "--durations=60",
            f"--junitxml={report_path}",
        ],
        cwd="/root",
        check=False,
    )
    summary = (
        format_pytest_summary(report_path, title)
        if report_path.is_file()
        else f"## {title}\n\nPytest exited with code {result.returncode} before writing a report.\n"
    )
    if require_pass and result.returncode == 0:
        passed = report_path.is_file() and any(
            all(test_case.find(tag) is None for tag in ("failure", "error", "skipped"))
            for test_case in ET.parse(report_path).iter("testcase")
        )
        if not passed:
            return 1, f"{summary}\nDependency preflight produced no passed testcase.\n"
    return result.returncode, summary


def restore_compile_cache(archive: Path, cache_dir: Path) -> None:
    """Unpack a previous run's compile artifacts; a missing archive is a cold start."""
    start = time.perf_counter()
    print(f"restoring compile cache from {archive}", flush=True)
    if not archive.is_file():
        print(f"no compile cache at {archive}; compiling from scratch", flush=True)
        return
    cache_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive) as tar:
        tar.extractall(cache_dir, filter="data")
    size_mb = archive.stat().st_size / 2**20
    print(
        f"restored {size_mb:.0f} MiB compile cache in {time.perf_counter() - start:.1f}s",
        flush=True,
    )


def save_compile_cache(cache_dir: Path, archive: Path, max_age_seconds: float) -> None:
    """Archive artifacts read or written within ``max_age_seconds``, replacing ``archive``.

    Restoring sets each file's atime and mtime to its last archived mtime, and a read advances
    its atime, so an entry ages from its last use rather than from when it was compiled.
    """
    if not cache_dir.is_dir():
        return
    start = time.perf_counter()
    print(f"saving compile cache to {archive}", flush=True)
    cutoff = time.time() - max_age_seconds
    staging = archive.with_name(f"{archive.name}.partial")
    archive.parent.mkdir(parents=True, exist_ok=True)
    # Tar emits many small writes. Build it on local disk, then stream one file to the Volume.
    with tempfile.TemporaryDirectory(prefix="attention-gym-cache-") as temp_dir:
        local_archive = Path(temp_dir) / archive.name
        with tarfile.open(local_archive, "w") as tar:
            for path in sorted(cache_dir.rglob("*")):
                if path.is_file() and not path.is_symlink():
                    status = path.stat()
                    last_use = max(status.st_atime, status.st_mtime)
                    if last_use >= cutoff:
                        # Archive the last use as mtime so the next restore keeps aging from it.
                        info = tar.gettarinfo(path, arcname=path.relative_to(cache_dir))
                        info.mtime = last_use
                        with path.open("rb") as entry:
                            tar.addfile(info, entry)
        shutil.copyfile(local_archive, staging)
        staging.replace(archive)
    print(
        f"saved {archive.stat().st_size / 2**20:.0f} MiB compile cache to {archive} "
        f"in {time.perf_counter() - start:.1f}s",
        flush=True,
    )


@contextlib.contextmanager
def persistent_compile_cache(suite: str) -> Iterator[None]:
    """Restore ``suite``'s compile cache from the Volume and save it back, even after failures."""
    print(f"container started for {suite} at {datetime.now(UTC).isoformat()}", flush=True)
    packages = []
    for package in ("torch", "nvidia-cutlass-dsl", "flash-attn-4"):
        try:
            packages.append(f"{package}={version(package)}")
        except PackageNotFoundError:
            packages.append(f"{package}=not-installed")
    print(f"{platform.machine()}: {', '.join(packages)}", flush=True)
    archive = CACHE_VOLUME_PATH / f"{suite}.tar"
    restore_compile_cache(archive, COMPILE_CACHE_PATH)
    try:
        yield
    finally:
        save_compile_cache(COMPILE_CACHE_PATH, archive, CACHE_MAX_AGE_SECONDS)
        start = time.perf_counter()
        print("committing compile cache Volume", flush=True)
        CACHE_VOLUME.commit()
        print(f"committed compile cache Volume in {time.perf_counter() - start:.1f}s", flush=True)


@app.function(
    gpu="B200",
    cpu=float(PYTEST_WORKERS),
    timeout=SUITE_TIMEOUT_SECONDS,
    volumes={CACHE_VOLUME_PATH: CACHE_VOLUME},
)
def run_pytest() -> tuple[int, str]:
    """Check FA4 sink support, then run every test the warpdrive suite does not."""
    with persistent_compile_cache("main"):
        return_code, preflight_summary = execute_pytest(
            ["test/test_gather_attn_cute.py::test_cute_dependency_smoke[forced-sink]"],
            Path("/tmp/pytest-preflight.xml"),
            "B200 FA4 dependency preflight",
            workers=0,
            require_pass=True,
        )
        if return_code:
            return return_code, preflight_summary
        return_code, summary = execute_pytest(
            ["test", *(f"--ignore={path}" for path in WARPDRIVE_TESTS)],
            Path("/tmp/pytest-report.xml"),
            "B200 pytest summary",
        )
    return return_code, f"{preflight_summary}\n{summary}"


@app.function(
    image=warpdrive_image,
    gpu="B200",
    cpu=float(PYTEST_WORKERS),
    timeout=SUITE_TIMEOUT_SECONDS,
    volumes={CACHE_VOLUME_PATH: CACHE_VOLUME},
)
def run_warpdrive_pytest() -> tuple[int, str]:
    """Run the GDN/KDA warpdrive suites with the ``[linear]`` dependencies."""
    # The [linear] image resolves its own CuTeDSL, not FA4's, so it keeps a separate archive.
    with persistent_compile_cache("warpdrive"):
        return execute_pytest(
            WARPDRIVE_TESTS,
            Path("/tmp/warpdrive-pytest-report.xml"),
            "B200 warpdrive pytest summary",
        )


@app.local_entrypoint()
def main() -> None:
    """Run both suites at once on separate GPUs, publish each summary, and fail if either fails.

    Wait for every suite even after one raises, so the other can finish and save its cache.
    """
    start = time.perf_counter()
    print(f"requesting suites at {datetime.now(UTC).isoformat()}", flush=True)
    calls = {"main": run_pytest.spawn(), "warpdrive": run_warpdrive_pytest.spawn()}
    failed = False
    error = None
    for suite_name, call in calls.items():
        try:
            return_code, summary = call.get()
        except Exception as exception:  # noqa: BLE001 - re-raised once every suite finished
            error = error or exception
            continue
        print(f"{suite_name} returned after {time.perf_counter() - start:.1f}s", flush=True)
        print(f"\n{summary}", flush=True)
        if summary_path := os.environ.get("GITHUB_STEP_SUMMARY"):
            with Path(summary_path).open("a") as summary_file:
                summary_file.write(summary)
        failed |= return_code != 0
    if error is not None:
        raise error
    if failed:
        raise SystemExit(1)
