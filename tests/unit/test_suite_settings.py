"""The test suite loads settings only from a test-only file (#4826)."""

from __future__ import annotations

import ast
import os
from pathlib import Path
import subprocess
import sys
import textwrap

import pytest

from tests.shared.environment_guard import unset_environment
from tests.shared.suite_settings import (
    SETTINGS_FILE_ENV,
    SETTINGS_FILE_NAME,
    load_suite_settings,
    suite_settings_file,
)

PROBE = "KESTREL_SUITE_SETTINGS_PROBE"
REPO_ROOT = Path(__file__).resolve().parents[2]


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
    env = {k: v for k, v in os.environ.items() if k != PROBE}
    env[SETTINGS_FILE_ENV] = str(settings)

    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-p", "tests.conftest", str(probe),
         "-q", "-p", "no:cacheprovider", "-p", "no:randomly",
         "--rootdir", str(tmp_path), "-o", "addopts="],
        cwd=REPO_ROOT, env=env, capture_output=True, text=True, timeout=300,
    )

    assert result.returncode == 0, result.stdout[-3000:] + result.stderr[-2000:]
    assert "1 passed" in result.stdout
