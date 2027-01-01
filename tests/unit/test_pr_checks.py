"""``run_tests.py --pr-checks`` runs the checks CI runs on a pull request (#4838).

Contributors, and security reporters sending a fix privately where our CI never
runs, check a change with this one command. It is only worth anything while it
runs what CI runs, so these tests hold every command to the step in
``.github/workflows/ci.yml`` that runs it, in CI's order. A step added to,
changed in or reordered in either place fails here.
"""

from __future__ import annotations

import re
import shlex
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

import run_tests

CI_WORKFLOW = Path(run_tests.__file__).resolve().parent / ".github" / "workflows" / "ci.yml"

#: Options the CI unit-test job adds for sharding and reporting. They have no
#: meaning on a contributor's machine; everything else must match.
CI_ONLY_UNIT_OPTIONS = ("-p", "tests.utils.unit_sharding", "-v")
CI_ONLY_UNIT_OPTION_PREFIXES = ("--unit-shard", "--session-timeout=", "--durations=")


#: CI steps that prepare CI's own runner rather than check the change.
NOT_CHECKS = {
    "Decide whether the expensive tiers are a duplicate run",
    "Configure git for private deps",
    "Set up Python",
}
JOBS = ("lint-and-imports", "unit-tests")
_EXPRESSION = re.compile(r"\$\{\{[^}]*\}\}")


def _tokens(command: str) -> tuple[str, ...]:
    """Split a run line; an Actions expression stays one token."""
    return tuple(shlex.split(_EXPRESSION.sub("ACTIONS_EXPRESSION", command)))


def _ci_checks(job: str) -> list[tuple[str, tuple[str, ...]]]:
    steps = yaml.safe_load(CI_WORKFLOW.read_text())["jobs"][job]["steps"]
    return [
        (step.get("name", step.get("id")), _tokens(str(step["run"])))
        for step in steps
        if "run" in step and step.get("name") not in NOT_CHECKS
    ]


def _without_ci_only_options(tokens: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(
        token for token in tokens
        if token not in CI_ONLY_UNIT_OPTIONS and not token.startswith(CI_ONLY_UNIT_OPTION_PREFIXES)
    )


def _local(job: str) -> list[tuple[str, ...]]:
    return [command for name, _, command in run_tests.PR_CHECKS if name == job]


@pytest.mark.parametrize("job", JOBS)
def test_the_local_checks_are_cis_checks_in_cis_order(job):
    """Same commands, same order. Only the unit run drops CI's shard and report options."""
    ci = [_without_ci_only_options(tokens) for _, tokens in _ci_checks(job)]
    assert _local(job) == ci, (
        f"--pr-checks and CI job {job} differ.\nCI runs:\n"
        + "\n".join(" ".join(c) for c in ci)
    )


def test_every_pr_check_belongs_to_one_of_the_two_jobs():
    assert {job for job, _, _ in run_tests.PR_CHECKS} == set(JOBS)
    assert [job for job, _, _ in run_tests.PR_CHECKS] == sorted(
        (job for job, _, _ in run_tests.PR_CHECKS), key=JOBS.index
    )


def test_only_sharding_and_reporting_options_are_dropped_from_the_unit_run():
    """The options left out have no meaning on a contributor's machine."""
    (unit,) = [tokens for name, tokens in _ci_checks("unit-tests") if name == "Run unit tests"]
    dropped = [token for token in unit if token not in _without_ci_only_options(unit)]
    assert all(
        token in CI_ONLY_UNIT_OPTIONS or token.startswith(CI_ONLY_UNIT_OPTION_PREFIXES)
        for token in dropped
    )
    assert "-p" in dropped and "tests.utils.unit_sharding" in dropped


def _recording_runner(fail_at: int | None = None):
    calls = []

    def run(command, *, cwd, env):
        calls.append(SimpleNamespace(command=tuple(command), cwd=cwd, env=env))
        failed = fail_at is not None and len(calls) == fail_at
        return SimpleNamespace(returncode=7 if failed else 0)

    return calls, run


def test_runs_every_check_in_order_and_passes(tmp_path):
    calls, run = _recording_runner()
    assert run_tests.run_pr_checks("a" * 40, tmp_path, run=run) == 0
    assert [call.command for call in calls] == [command for _, _, command in run_tests.PR_CHECKS]


def test_stops_at_the_first_failure_and_returns_its_status(tmp_path):
    calls, run = _recording_runner(fail_at=2)
    assert run_tests.run_pr_checks("a" * 40, tmp_path, run=run) == 7
    assert len(calls) == 2


def test_the_f811_gate_runs_as_a_pull_request_onto_the_base(tmp_path):
    calls, run = _recording_runner()
    run_tests.run_pr_checks("b" * 40, tmp_path, run=run)
    (gate,) = [call for call in calls if call.command == run_tests.F811_GATE_COMMAND]
    assert gate.env["EVENT_NAME"] == "pull_request"
    assert gate.env["PR_BASE_SHA"] == "b" * 40
    assert gate.env["CALLED_REF"] == ""
    assert gate.env["RUNNER_TEMP"] == str(tmp_path)
    others = [call for call in calls if call.command != run_tests.F811_GATE_COMMAND]
    assert all(call.env is None for call in others)


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=repo, capture_output=True, text=True, check=True,
        env={
            "PATH": "/usr/bin:/bin:/usr/local/bin", "HOME": str(repo),
            "GIT_CONFIG_GLOBAL": "/dev/null", "GIT_CONFIG_SYSTEM": "/dev/null",
            "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.invalid",
            "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@example.invalid",
        },
    ).stdout.strip()


@pytest.fixture
def branch_repo(tmp_path):
    """A clone whose branch changed one Python file since its base."""
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main")
    (repo / "kept.py").write_text("def a():\n    return 1\n")
    (repo / "changed.py").write_text("def b():\n    return 1\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "base")
    base = _git(repo, "rev-parse", "HEAD")
    _git(repo, "checkout", "-q", "-b", "fix")
    (repo / "changed.py").write_text("def b():\n    return 2\n")
    _git(repo, "commit", "-q", "-am", "fix")
    return repo, base


def test_the_local_gate_environment_lints_what_the_branch_changed(branch_repo, tmp_path):
    """The real gate script, with the environment --pr-checks builds for it."""
    repo, base = branch_repo
    argv_file = tmp_path / "ruff-argv"
    runner_temp = tmp_path / "runner-temp"
    runner_temp.mkdir()
    gate = (Path(run_tests.__file__).resolve().parent / "scripts" / "ci" / "f811_gate.sh").read_text()
    stub = f'uvx() {{ printf "%s\\0" "$@" > "{argv_file}"; return 0; }}\n'
    env = run_tests.f811_gate_environment(base, runner_temp)
    env.update({"PATH": "/usr/bin:/bin:/usr/local/bin", "HOME": str(repo),
                "GIT_CONFIG_GLOBAL": "/dev/null", "GIT_CONFIG_SYSTEM": "/dev/null"})
    proc = subprocess.run(["bash", "-e", "-c", stub + gate], cwd=repo, env=env,
                          capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    argv = [part for part in argv_file.read_bytes().decode().split("\0") if part]
    assert argv[argv.index("--") + 1:] == ["changed.py"]


def test_a_base_this_clone_lacks_is_refused_by_name(branch_repo):
    repo, _ = branch_repo
    with pytest.raises(run_tests.PullRequestCheckError, match="origin/main"):
        run_tests.resolve_pr_checks_base("origin/main", cwd=repo)


def test_the_base_resolves_to_a_commit(branch_repo):
    repo, base = branch_repo
    assert run_tests.resolve_pr_checks_base("main", cwd=repo) == base


def test_uncommitted_changes_to_tracked_files_are_refused(branch_repo):
    """CI checks a commit; the gate reads only committed files."""
    repo, _ = branch_repo
    (repo / "changed.py").write_text("def b():\n    return 3\n")
    with pytest.raises(run_tests.PullRequestCheckError, match="changed.py"):
        run_tests.require_committed_change(cwd=repo)


def test_a_committed_change_with_untracked_files_may_run(branch_repo):
    repo, _ = branch_repo
    (repo / "scratch.txt").write_text("not part of the change\n")
    run_tests.require_committed_change(cwd=repo)


def test_the_command_refuses_an_uncommitted_change_before_any_check_runs(
    branch_repo, monkeypatch, capsys
):
    repo, _ = branch_repo
    (repo / "changed.py").write_text("def b():\n    return 3\n")
    ran = []
    monkeypatch.setattr(run_tests, "run_pr_checks", lambda *a, **k: ran.append(a) or 0)
    assert run_tests.pr_checks_main(["--pr-checks", "--base", "main"], cwd=repo) == 2
    assert ran == []
    assert "uncommitted changes" in capsys.readouterr().err


def test_the_command_runs_the_checks_against_the_resolved_base(branch_repo, monkeypatch):
    repo, base = branch_repo
    ran = []
    monkeypatch.setattr(
        run_tests, "run_pr_checks",
        lambda base_sha, runner_temp, *, cwd: ran.append((base_sha, cwd)) or 0,
    )
    assert run_tests.pr_checks_main(["--pr-checks", "--base", "main"], cwd=repo) == 0
    assert ran == [(base, repo)]


def test_contributing_tells_contributors_to_run_the_command():
    contributing = (Path(run_tests.__file__).resolve().parent / "CONTRIBUTING.md").read_text()
    assert "./run_tests.py --pr-checks" in contributing


def test_the_script_dispatches_the_flag_to_the_pr_checks_command():
    """Through the real entry point: the flag reaches pr_checks_main."""
    root = Path(run_tests.__file__).resolve().parent
    proc = subprocess.run(
        [sys.executable, str(root / "run_tests.py"), "--pr-checks", "--base", "no-such-ref-4838"],
        cwd=root, capture_output=True, text=True, timeout=120,
    )
    assert proc.returncode == 2
    assert "run_tests.py --pr-checks:" in proc.stderr, proc.stdout + proc.stderr
