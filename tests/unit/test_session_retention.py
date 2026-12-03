"""What a finished test leaves is not kept until the session ends (#4355).

Each holder ``tests/shared/session_retention.py`` releases gets a child pytest
session: one test leaves an object reachable only through that holder, and a
later test of the same process reports whether the object was freed.
"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import textwrap

import pytest

from tests.shared.child_pytest import run_child_pytest
from tests.shared.session_retention import PLUGIN_NAME, SessionRetention

#: A liveness bound on the child, not a measurement: it runs a few small tests.
SUBPROCESS_TIMEOUT_SECONDS = 120

#: Installs the plugin as ``tests/conftest.py`` does, and gives the child's
#: tests somewhere to put weak references to what they leave.
CHILD_CONFTEST = textwrap.dedent(
    """
    from tests.shared.session_retention import register

    RETENTION_REFS = {}


    def pytest_configure(config):
        register(config)
        config.retention_refs = RETENTION_REFS
    """
)

#: Where a child's last test writes what it found.
FINDINGS = "findings.json"

#: The child's last test: which of the objects the earlier tests left are alive.
REPORT_FINDINGS = textwrap.dedent(
    f"""
    def test_reports_what_is_still_alive(request):
        gc.collect()
        found = {{name: ref() is not None for name, ref in request.config.retention_refs.items()}}
        with open({FINDINGS!r}, "w", encoding="utf-8") as stream:
            json.dump(found, stream)
    """
)

WARNING_SOURCE = textwrap.dedent(
    """
    import gc
    import json
    import weakref

    import pytest


    class Held:
        pass


    async def holds(value):
        return value


    def test_leaves_a_coroutine_unawaited(request):
        held = Held()
        request.config.retention_refs["coroutine argument"] = weakref.ref(held)
        # Never awaited: its RuntimeWarning's source is the coroutine, whose
        # frame holds ``held``.
        holds(held)


    def test_still_sees_the_warning_it_expects():
        with pytest.warns(RuntimeWarning, match="coroutine 'holds' was never awaited"):
            holds(Held())
    """
) + REPORT_FINDINGS


def _run(tmp_path: Path, source: str, args: list[str], *, conftest: str = "") -> subprocess.CompletedProcess:
    return run_child_pytest(
        tmp_path,
        conftest=CHILD_CONFTEST + conftest,
        test_file="test_probe.py",
        source=source,
        args=["test_probe.py", "-W", "always::RuntimeWarning", *args],
        timeout=SUBPROCESS_TIMEOUT_SECONDS,
    )


def _workers(workers: int) -> list[str]:
    # loadfile: every test of the file in one worker, in order.
    return ["-p", "xdist", "-n", str(workers), "--dist", "loadfile"] if workers else []


def _findings(tmp_path: Path, completed: subprocess.CompletedProcess) -> dict[str, bool]:
    assert completed.returncode == pytest.ExitCode.OK, completed.stdout
    return json.loads((tmp_path / FINDINGS).read_text(encoding="utf-8"))


def test_this_session_releases_what_finished_tests_leave(pytestconfig):
    assert isinstance(pytestconfig.pluginmanager.get_plugin(PLUGIN_NAME), SessionRetention)


@pytest.mark.timeout(SUBPROCESS_TIMEOUT_SECONDS + 15)
@pytest.mark.parametrize("workers", [0, 2], ids=["serial", "xdist"])
def test_a_recorded_warning_does_not_keep_its_source(tmp_path, workers):
    completed = _run(tmp_path, WARNING_SOURCE, _workers(workers))

    assert _findings(tmp_path, completed) == {"coroutine argument": False}
    # The warning is still reported, and a test that expects it still sees it.
    assert "coroutine 'holds' was never awaited" in completed.stdout, completed.stdout
    assert "3 passed" in completed.stdout, completed.stdout


UNCLOSED_FILE = textwrap.dedent(
    """
    def test_leaves_a_file_unclosed(tmp_path):
        path = tmp_path / "unclosed"
        path.write_text("x")
        open(path)
    """
)


@pytest.mark.timeout(SUBPROCESS_TIMEOUT_SECONDS + 15)
def test_the_report_still_reads_the_source_before_it_is_dropped(tmp_path, monkeypatch):
    """pytest names where a ResourceWarning's object was allocated from its source."""
    monkeypatch.setenv("PYTHONTRACEMALLOC", "5")
    completed = _run(tmp_path, UNCLOSED_FILE, ["-W", "always::ResourceWarning"])

    assert completed.returncode == pytest.ExitCode.OK, completed.stdout
    assert "ResourceWarning: unclosed file" in completed.stdout, completed.stdout
    assert "Object allocated at:" in completed.stdout, completed.stdout


FASTAPI_DEPENDENCY = textwrap.dedent(
    """
    import gc
    import json
    import weakref

    from fastapi import Depends, FastAPI
    from fastapi.testclient import TestClient


    class Held:
        pass


    def test_serves_a_dependency_that_closes_over_an_object(request):
        held = Held()
        request.config.retention_refs["dependency closure"] = weakref.ref(held)

        def dependency():
            return held

        app = FastAPI()

        @app.get("/")
        def read(value=Depends(dependency)):
            return {"held": value is held}

        with TestClient(app) as client:
            assert client.get("/").json() == {"held": True}
    """
) + REPORT_FINDINGS


@pytest.mark.timeout(SUBPROCESS_TIMEOUT_SECONDS + 15)
def test_fastapi_does_not_keep_a_finished_tests_dependencies(tmp_path):
    completed = _run(tmp_path, FASTAPI_DEPENDENCY, [])

    assert _findings(tmp_path, completed) == {"dependency closure": False}


#: Deselects one test, and keeps a weak reference to it and to one report.
STATISTICS_CONFTEST = textwrap.dedent(
    """

    import weakref


    def pytest_collection_modifyitems(config, items):
        deselected = [item for item in items if item.name == "test_is_deselected"]
        items[:] = [item for item in items if item not in deselected]
        config.hook.pytest_deselected(items=deselected)
        RETENTION_REFS["deselected item"] = weakref.ref(deselected[0])


    def pytest_runtest_logreport(report):
        if report.when == "call" and report.nodeid.endswith("::test_makes_a_report"):
            RETENTION_REFS["report"] = weakref.ref(report)
    """
)

STATISTICS = textwrap.dedent(
    """
    import gc
    import json


    def test_makes_a_report():
        pass


    def test_is_deselected():
        pass
    """
) + REPORT_FINDINGS


@pytest.mark.timeout(SUBPROCESS_TIMEOUT_SECONDS + 15)
@pytest.mark.parametrize(
    ("workers", "kept"),
    [(0, True), (2, False)],
    ids=["serial-keeps-them-for-its-summary", "xdist-worker-prints-no-summary"],
)
def test_only_a_worker_releases_its_reports_and_deselected_items(tmp_path, workers, kept):
    completed = _run(tmp_path, STATISTICS, _workers(workers), conftest=STATISTICS_CONFTEST)

    assert _findings(tmp_path, completed) == {"deselected item": kept, "report": kept}
    assert "2 passed" in completed.stdout, completed.stdout
    if not workers:
        assert "1 deselected" in completed.stdout, completed.stdout


#: Counts the parse-tree nodes still alive once the module's tests are done.
AST_PROBE = textwrap.dedent(
    """
    import ast
    import gc


    def test_counts_live_parse_tree_nodes():
        gc.collect()
        alive = sum(1 for o in gc.get_objects() if isinstance(o, ast.AST))
        with open("ast-nodes.txt", "w", encoding="utf-8") as stream:
            stream.write(str(alive))
    """
)

#: The package parse is over a million nodes; nothing else a test leaves comes close.
MAX_LIVE_AST_NODES = 50_000


@pytest.mark.timeout(SUBPROCESS_TIMEOUT_SECONDS + 15)
def test_the_import_time_census_does_not_keep_the_package_parse(tmp_path):
    """The census parses the whole package; that parse must end with its module's tests."""
    from tests.shared.child_pytest import PROJECT_ROOT, child_pytest_env

    probe = tmp_path / "test_ast_probe.py"
    probe.write_text(AST_PROBE, encoding="utf-8")
    module = PROJECT_ROOT / "tests/unit/test_import_time_home_paths.py"
    completed = subprocess.run(
        [
            sys.executable, "-m", "pytest",
            "-c", str(PROJECT_ROOT / "pyproject.toml"), "--rootdir", str(PROJECT_ROOT),
            "-p", "no:cacheprovider", "-p", "asyncio", "-o", "addopts=", "-q",
            f"{module}::test_no_package_module_looks_up_the_home_directory_at_import",
            f"{module}::test_the_guard_detects_every_import_time_form",
            str(probe),
        ],
        cwd=tmp_path,
        env=child_pytest_env(),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=SUBPROCESS_TIMEOUT_SECONDS,
    )

    assert completed.returncode == pytest.ExitCode.OK, completed.stdout
    alive = int((tmp_path / "ast-nodes.txt").read_text(encoding="utf-8"))
    assert alive < MAX_LIVE_AST_NODES, (alive, completed.stdout)


FREEZE = textwrap.dedent(
    """
    import gc
    import json

    #: Built while the module was imported, during collection.
    IMPORTED = [object()]

    FINALIZED = []


    class Cycle:
        def __init__(self):
            self.me = self

        def __del__(self):
            FINALIZED.append(True)


    def test_reports_what_the_freeze_covers():
        found = {
            "frozen": gc.get_freeze_count() > 0,
            "imported state frozen": not any(o is IMPORTED for o in gc.get_objects()),
        }
        Cycle()
        gc.collect()
        found["a test's cycle finalized"] = FINALIZED == [True]
        with open("freeze.json", "w", encoding="utf-8") as stream:
            json.dump(found, stream)
    """
)


@pytest.mark.timeout(SUBPROCESS_TIMEOUT_SECONDS + 15)
@pytest.mark.parametrize("workers", [0, 2], ids=["serial", "xdist"])
def test_session_setup_is_frozen_and_what_tests_build_is_not(tmp_path, workers):
    completed = _run(tmp_path, FREEZE, _workers(workers))

    assert completed.returncode == pytest.ExitCode.OK, completed.stdout
    assert json.loads((tmp_path / "freeze.json").read_text(encoding="utf-8")) == {
        "frozen": True,
        "imported state frozen": True,
        "a test's cycle finalized": True,
    }


#: Leaves a file unclosed while the conftest is imported, before any plugin
#: that reports warnings is registered.
CONFIG_TIME_UNCLOSED_FILE = textwrap.dedent(
    """

    open(__file__)
    """
)


@pytest.mark.timeout(SUBPROCESS_TIMEOUT_SECONDS + 15)
def test_a_warning_raised_while_configuring_keeps_its_source_for_the_report(tmp_path, monkeypatch):
    """pluggy replays it to each plugin as it registers; the reporter registers after this one."""
    monkeypatch.setenv("PYTHONTRACEMALLOC", "5")
    completed = _run(
        tmp_path,
        "def test_passes():\n    pass\n",
        ["-W", "always::ResourceWarning"],
        conftest=CONFIG_TIME_UNCLOSED_FILE,
    )

    assert completed.returncode == pytest.ExitCode.OK, completed.stdout
    assert "ResourceWarning: unclosed file" in completed.stdout, completed.stdout
    assert "Object allocated at:" in completed.stdout, completed.stdout
