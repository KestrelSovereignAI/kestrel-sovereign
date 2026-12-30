"""The test suite loads settings only from a test-only file (#4826)."""

from __future__ import annotations

import ast
import os
from pathlib import Path
import subprocess
import sys
import textwrap

import pytest

from dotenv import load_dotenv

from tests.shared.child_pytest import child_pytest_env, run_in_own_group
from tests.shared.environment_guard import unset_environment
from tests.shared.suite_settings import (
    DOTENV_DISABLED_ENV,
    SETTINGS_FILE_ENV,
    SETTINGS_FILE_NAME,
    load_suite_settings,
    suite_settings_file,
)

PROBE = "KESTREL_SUITE_SETTINGS_PROBE"
REPO_ROOT = Path(__file__).resolve().parents[2]
#: The switches CI's test jobs set to stop ``.env`` loads. A child run that
#: tests the suite's own switching must start without them.
CI_DOTENV_SWITCHES = (DOTENV_DISABLED_ENV, "KESTREL_SKIP_DOTENV")


def _git(*args: str, cwd: Path) -> None:
    subprocess.run(
        ["git", "-c", "init.defaultBranch=main", "-c", "user.name=t",
         "-c", "user.email=t@example.invalid", "-c", "commit.gpgsign=false", *args],
        cwd=cwd, check=True, capture_output=True,
        env={**os.environ, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"},
    )


@pytest.fixture
def checkout_and_worktree(tmp_path):
    """A checkout whose ``.env`` holds a dummy secret, and a linked worktree of it."""
    main = tmp_path / "main"
    main.mkdir()
    _git("init", "-q", cwd=main)
    (main / "README").write_text("x\n")
    _git("add", "README", cwd=main)
    _git("commit", "-q", "-m", "init", cwd=main)
    _git("worktree", "add", "-q", str(tmp_path / "worktree"), cwd=main)
    (main / ".env").write_text(f"{PROBE}=dummy-from-dotenv\n")
    return main, tmp_path / "worktree"


def test_a_checkouts_env_is_loaded_neither_there_nor_from_its_worktree(
    checkout_and_worktree, monkeypatch,
):
    unset_environment(monkeypatch, PROBE, SETTINGS_FILE_ENV)
    for checkout in checkout_and_worktree:
        assert load_suite_settings(checkout) is None
        assert os.environ.get(PROBE) is None


def test_a_worktree_reads_its_own_settings_file_not_the_main_checkouts(
    checkout_and_worktree, monkeypatch,
):
    main, worktree = checkout_and_worktree
    unset_environment(monkeypatch, PROBE, SETTINGS_FILE_ENV)
    (main / SETTINGS_FILE_NAME).write_text(f"{PROBE}=main-test-settings\n")

    assert load_suite_settings(worktree) is None
    assert os.environ.get(PROBE) is None

    (worktree / SETTINGS_FILE_NAME).write_text(f"{PROBE}=worktree-test-settings\n")
    assert load_suite_settings(worktree) == worktree / SETTINGS_FILE_NAME
    assert os.environ.get(PROBE) == "worktree-test-settings"


def test_a_value_already_in_the_environment_wins(tmp_path, monkeypatch):
    unset_environment(monkeypatch, SETTINGS_FILE_ENV)
    monkeypatch.setenv(PROBE, "from-the-job")
    (tmp_path / SETTINGS_FILE_NAME).write_text(f"{PROBE}=from-the-file\n")

    load_suite_settings(tmp_path)

    assert os.environ.get(PROBE) == "from-the-job"


def test_the_named_file_replaces_the_checkouts_and_must_exist(tmp_path):
    named = tmp_path / "elsewhere.env"
    named.write_text(f"{PROBE}=named\n")
    (tmp_path / SETTINGS_FILE_NAME).write_text(f"{PROBE}=default\n")

    assert suite_settings_file(tmp_path, {SETTINGS_FILE_ENV: str(named)}) == named
    with pytest.raises(pytest.UsageError, match=SETTINGS_FILE_ENV):
        suite_settings_file(tmp_path, {SETTINGS_FILE_ENV: str(tmp_path / "absent")})


def test_a_relative_named_file_is_passed_on_as_an_absolute_path(tmp_path, monkeypatch):
    unset_environment(monkeypatch, PROBE, SETTINGS_FILE_ENV)
    (tmp_path / "caller").mkdir()
    (tmp_path / "caller" / "settings.env").write_text(f"{PROBE}=named-relatively\n")
    monkeypatch.chdir(tmp_path / "caller")
    monkeypatch.setenv(SETTINGS_FILE_ENV, "settings.env")

    load_suite_settings(tmp_path)

    assert os.environ[SETTINGS_FILE_ENV] == str((tmp_path / "caller" / "settings.env").resolve())
    assert os.environ.get(PROBE) == "named-relatively"


def test_loading_turns_every_other_dotenv_load_off(tmp_path, monkeypatch):
    unset_environment(monkeypatch, PROBE, SETTINGS_FILE_ENV, DOTENV_DISABLED_ENV)
    (tmp_path / ".env").write_text(f"{PROBE}=dummy-from-dotenv\n")

    load_suite_settings(tmp_path)
    load_dotenv(tmp_path / ".env")

    assert os.environ.get(DOTENV_DISABLED_ENV) == "1"
    assert os.environ.get(PROBE) is None


def test_the_settings_file_loads_when_dotenv_loads_are_already_off(tmp_path, monkeypatch):
    unset_environment(monkeypatch, PROBE, SETTINGS_FILE_ENV)
    monkeypatch.setenv(DOTENV_DISABLED_ENV, "1")
    (tmp_path / SETTINGS_FILE_NAME).write_text(f"{PROBE}=from-the-settings-file\n")

    load_suite_settings(tmp_path)

    assert os.environ.get(PROBE) == "from-the-settings-file"


def test_conftest_loads_no_dotenv_of_its_own():
    """The settings file is the conftest's only route into ``os.environ``."""
    source = (REPO_ROOT / "tests" / "conftest.py").read_text()
    called = {
        node.func.id if isinstance(node.func, ast.Name) else node.func.attr
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Call)
        and isinstance(node.func, (ast.Name, ast.Attribute))
    }

    assert "load_suite_settings" in called
    assert not called & {"load_dotenv", "dotenv_values", "find_dotenv"}
    assert "--git-common-dir" not in source


def test_the_test_runner_loads_the_settings_before_it_reads_them():
    """``run_tests.py`` checks DATABASE_URL and REDIS_URL, which the settings
    file may supply, so it loads the file before it parses its arguments.
    """
    tree = ast.parse((REPO_ROOT / "run_tests.py").read_text())
    main = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "main")
    lines = {
        node.func.id if isinstance(node.func, ast.Name) else node.func.attr: node.lineno
        for node in ast.walk(main)
        if isinstance(node, ast.Call) and isinstance(node.func, (ast.Name, ast.Attribute))
    }

    assert "load_suite_settings" in lines
    assert lines["load_suite_settings"] < lines["parse_args"]


def _run_suite_on(test_file: Path, *, cwd: Path, **settings: str):
    """Run ``test_file`` under the suite's conftest in a clean child pytest.

    The child takes nothing from this run: not its probe value, not a
    settings file it names, and not the ``.env`` switches CI sets, which would
    hide whether the conftest sets them itself.
    """
    env = {
        name: value for name, value in child_pytest_env().items()
        if name not in (PROBE, SETTINGS_FILE_ENV, *CI_DOTENV_SWITCHES)
    }
    env.update(settings)
    return run_in_own_group(
        [sys.executable, "-m", "pytest", "-p", "pytest_asyncio.plugin",
         "-p", "anyio.pytest_plugin", "-p", "tests.conftest", str(test_file),
         "-q", "-p", "no:cacheprovider", "--rootdir", str(test_file.parent),
         "-o", "addopts="],
        cwd=cwd, env=env, timeout=300,
    )


def test_the_suite_loads_the_named_settings_file_at_configure(tmp_path):
    """The conftest's ``pytest_configure`` really loads the settings file."""
    settings = tmp_path / "settings.env"
    settings.write_text(f"{PROBE}=loaded-at-configure\n")
    probe = tmp_path / "test_probe.py"
    probe.write_text(textwrap.dedent(f"""
        import os

        def test_probe():
            assert os.environ.get({PROBE!r}) == "loaded-at-configure"
    """))

    result = _run_suite_on(probe, cwd=REPO_ROOT, **{SETTINGS_FILE_ENV: str(settings)})

    assert result.returncode == 0, result.stdout[-3000:] + result.stderr[-2000:]
    assert "1 passed" in result.stdout


def test_a_dotenv_in_the_run_directory_stays_out_when_a_test_imports_the_server(tmp_path):
    """Importing ``kestrel_sovereign.server`` loads ``./.env``; under the suite
    it must load nothing, even with a ``.env`` in the directory the run starts in.
    """
    (tmp_path / ".env").write_text(f"{PROBE}=dummy-from-dotenv\n")
    probe = tmp_path / "test_server_import.py"
    probe.write_text(textwrap.dedent(f"""
        import os

        import kestrel_sovereign.server  # noqa: F401  (loads .env files as it is imported)

        def test_probe():
            assert os.environ.get({PROBE!r}) is None
    """))

    result = _run_suite_on(probe, cwd=tmp_path)

    assert result.returncode == 0, result.stdout[-3000:] + result.stderr[-2000:]
    assert "1 passed" in result.stdout
