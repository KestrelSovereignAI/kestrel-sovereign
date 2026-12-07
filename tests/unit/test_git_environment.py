"""Tests never act on the repository the session's ``GIT_DIR`` names (#4376)."""

import os
from pathlib import Path
import subprocess
import sys

from tests.shared.child_pytest import PROJECT_ROOT, child_pytest_env
from tests.shared.git_environment import (
    CONFIG_FILE_SELECTORS,
    REPOSITORY_VARIABLES,
    is_scrubbed,
    scrub_git_environment,
)

#: A liveness bound on the child, not a measurement: it runs three small tests.
SUBPROCESS_TIMEOUT_SECONDS = 300

#: The tests that run ``git init`` in ``tmp_path``, as the 2026-12-04 release
#: check ran them.
GIT_INIT_TESTS = (
    "tests/unit/test_docs_verify.py::"
    "test_worktree_inventory_ignores_scratch_and_requires_new_source_to_be_staged",
    "tests/unit/test_docs_verify.py::"
    "test_worktree_inventory_filters_deletions_and_refreshes_between_verifications",
    "tests/unit/test_docs_verify.py::"
    "test_tracked_symlink_is_inventory_evidence_but_broken_link_is_missing",
)


def _tree_bytes(root: Path) -> dict[str, bytes]:
    """Every file under ``root`` with its content, keyed by relative path."""
    return {
        str(path.relative_to(root)): path.read_bytes()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def test_a_session_git_dir_does_not_redirect_a_tests_git_init(tmp_path):
    """The affected tests leave the repository the session names untouched."""
    bystander = tmp_path / "bystander"
    bystander.mkdir()
    subprocess.run(["git", "init", "--quiet"], cwd=bystander, check=True)
    git_dir = bystander / ".git"
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    config_before = (git_dir / "config").read_bytes()
    repository_before = _tree_bytes(git_dir)
    assert b"worktree" not in config_before

    env = child_pytest_env()
    env["GIT_DIR"] = str(git_dir)
    env["GIT_WORK_TREE"] = str(elsewhere)
    child = subprocess.run(
        [
            sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
            "-p", "asyncio", "-p", "anyio", "-o", "addopts=", "--basetemp", str(tmp_path / "child-basetemp"),
            *GIT_INIT_TESTS,
        ],
        cwd=PROJECT_ROOT,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=SUBPROCESS_TIMEOUT_SECONDS,
    )

    assert (git_dir / "config").read_bytes() == config_before, child.stdout
    assert _tree_bytes(git_dir) == repository_before, child.stdout
    assert list(elsewhere.iterdir()) == []
    assert child.returncode == 0, child.stdout
    assert "3 passed" in child.stdout, child.stdout


def test_this_process_has_no_git_location_variable():
    """``tests/conftest.py`` ran the scrub before this module was collected."""
    assert [name for name in os.environ if is_scrubbed(name)] == []


def test_the_scrub_removes_location_and_config_variables_only():
    environment = {name: "x" for name in REPOSITORY_VARIABLES}
    environment.update({
        "GIT_CONFIG_KEY_0": "core.worktree",
        "GIT_CONFIG_VALUE_0": "/elsewhere",
        "GIT_CONFIG_KEY_12": "safe.directory",
        "GIT_CONFIG_VALUE_12": "*",
    })
    kept = {
        "GIT_CONFIG_GLOBAL": "/dev/null",
        "GIT_CONFIG_SYSTEM": "/dev/null",
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_TERMINAL_PROMPT": "0",
        "GIT_ASKPASS": "/bin/true",
        "GIT_AUTHOR_NAME": "A Tester",
        "GIT_SSH_COMMAND": "ssh -o BatchMode=yes",
        "GITHUB_TOKEN": "synthetic",
        "PATH": "/usr/bin",
    }
    environment.update(kept)
    expected = sorted(set(environment) - set(kept))

    assert scrub_git_environment(environment) == expected
    assert environment == kept
    assert scrub_git_environment(environment) == []


def test_the_scrub_keeps_the_sessions_config_file_isolation():
    """``GIT_CONFIG_GLOBAL=/dev/null`` keeps git off the operator's config.

    ``HOME`` is not redirected for tests, so without the variable a test's git
    reads ``~/.gitconfig`` and a ``git config --global`` writes it.
    """
    environment = {
        "GIT_CONFIG_GLOBAL": "/dev/null",
        "GIT_CONFIG_SYSTEM": "/dev/null",
        "GIT_CONFIG_NOSYSTEM": "1",
    }
    isolation = dict(environment)

    assert CONFIG_FILE_SELECTORS == set(isolation)
    assert [name for name in isolation if is_scrubbed(name)] == []
    assert scrub_git_environment(environment) == []
    assert environment == isolation


def test_the_scrubbed_names_cover_gits_own_repository_variables():
    """git names the variables that bind a command to one repository."""
    listed = subprocess.run(
        ["git", "rev-parse", "--local-env-vars"],
        cwd=PROJECT_ROOT, check=True, capture_output=True, text=True,
    ).stdout.split()

    assert listed
    assert [name for name in listed if not is_scrubbed(name)] == []
