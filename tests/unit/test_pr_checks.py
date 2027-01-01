"""``run_tests.py --pr-checks`` runs CI's lint and unit-test jobs locally (#4838).

Contributors, and security reporters sending a fix privately where our CI never
runs, check a change with this one command. It is only worth anything while a
local pass means those jobs pass in CI, so these tests hold everything that
shapes the jobs to ``.github/workflows/ci.yml``: each step's command and
``env:``, the workflow ``env:``, the Python version, the PostgreSQL service,
and the absence of anything else (a new ``uses:`` step, ``shell:``,
``working-directory:``, ``services:`` or ``defaults:``). A change to either
side fails here.
"""

from __future__ import annotations

import contextlib
import re
import shlex
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

import run_tests

ROOT = Path(run_tests.__file__).resolve().parent
CI_WORKFLOW = ROOT / ".github" / "workflows" / "ci.yml"

#: Options the CI unit-test job adds for sharding and reporting. They have no
#: meaning on a contributor's machine; everything else must match.
CI_ONLY_UNIT_OPTIONS = ("-p", "tests.utils.unit_sharding", "-v")
CI_ONLY_UNIT_OPTION_PREFIXES = ("--unit-shard", "--session-timeout=", "--durations=")

#: CI steps that prepare CI's own runner rather than check the change. "Set up
#: Python" is replaced by UV_PYTHON (held below); the git step configures CI's
#: access to private dependencies; the dedupe gate decides whether CI skips
#: its own expensive jobs.
NOT_CHECKS = {
    "Decide whether the expensive tiers are a duplicate run",
    "Configure git for private deps",
    "Set up Python",
}
#: The ``uses:`` steps each job may have: runner setup and artifact upload.
#: A new action in either job fails here until someone decides whether the
#: local command needs it.
EXPECTED_ACTIONS = {
    "lint-and-imports": ["actions/checkout", "astral-sh/setup-uv"],
    "unit-tests": ["actions/checkout", "astral-sh/setup-uv", "actions/setup-node",
                   "actions/upload-artifact", "actions/upload-artifact"],
}
#: Keys that would change how a step runs without changing its command.
SHAPING_KEYS = {"shell", "working-directory", "container", "defaults"}
JOBS = ("lint-and-imports", "unit-tests")
_EXPRESSION = re.compile(r"\$\{\{[^}]*\}\}")


def _workflow() -> dict:
    return yaml.safe_load(CI_WORKFLOW.read_text())


def _tokens(command: str) -> tuple[str, ...]:
    """Split a run line; an Actions expression stays one token."""
    return tuple(shlex.split(_EXPRESSION.sub("ACTIONS_EXPRESSION", command)))


def _ci_steps(job: str) -> list[dict]:
    return [
        step for step in _workflow()["jobs"][job]["steps"]
        if "run" in step and step.get("name") not in NOT_CHECKS
    ]


def _without_ci_only_options(tokens: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(
        token for token in tokens
        if token not in CI_ONLY_UNIT_OPTIONS and not token.startswith(CI_ONLY_UNIT_OPTION_PREFIXES)
    )


def _local(job: str) -> list[run_tests.PullRequestCheck]:
    return [check for check in run_tests.PR_CHECKS if check.job == job]


@pytest.mark.parametrize("job", JOBS)
def test_the_local_checks_are_cis_checks_in_cis_order(job):
    """Same commands, same order. Only the unit run drops CI's shard and report options."""
    ci = [_without_ci_only_options(_tokens(str(step["run"]))) for step in _ci_steps(job)]
    assert [check.command for check in _local(job)] == ci, (
        f"--pr-checks and CI job {job} differ.\nCI runs:\n"
        + "\n".join(" ".join(c) for c in ci)
    )


@pytest.mark.parametrize("job", JOBS)
def test_each_check_gets_its_steps_env(job):
    """Same keys; a literal value is copied exactly; an expression is filled locally."""
    for step, check in zip(_ci_steps(job), _local(job), strict=True):
        ci_env = {key: str(value) for key, value in (step.get("env") or {}).items()}
        assert set(check.env) == set(ci_env), f"{step.get('name')}: env keys differ"
        for key, value in ci_env.items():
            if key == "TEST_POSTGRES_URL":
                # The throwaway service's port differs; held by the service test.
                assert check.env[key] == run_tests.POSTGRES_URL
            elif _EXPRESSION.fullmatch(value) is None:
                assert check.env[key] == value, f"{step.get('name')}: {key}"


def test_the_gate_compares_against_the_base_commit():
    (gate,) = [check for check in run_tests.PR_CHECKS if check.command == run_tests.F811_GATE_COMMAND]
    (step,) = [step for step in _ci_steps("lint-and-imports") if step.get("id") == "f811-gate"]
    assert step["env"]["PR_BASE_SHA"] == "${{ github.event.pull_request.base.sha }}"
    assert gate.env["PR_BASE_SHA"] == run_tests.BASE_COMMIT
    assert gate.env["EVENT_NAME"] == "pull_request"
    assert gate.env["CALLED_REF"] == ""


def test_the_workflow_env_is_cis():
    assert run_tests.CI_WORKFLOW_ENV == _workflow()["env"]


#: Each job's "Set up Python" line. CI's uv then picks PYTHON_VERSION for the
#: project environment (its logs: "Using CPython 3.13"); 3.11 is there only for
#: the syntax step, which names it with --python.
SET_UP_PYTHON = {
    "lint-and-imports": "uv python install ${{ env.PYTHON_VERSION }} 3.11",
    "unit-tests": "uv python install ${{ env.PYTHON_VERSION }}",
}


@pytest.mark.parametrize("job", JOBS)
def test_python_is_chosen_the_way_ci_chooses_it(job):
    """CI installs PYTHON_VERSION with uv; locally UV_PYTHON names the same version."""
    (setup,) = [step for step in _workflow()["jobs"][job]["steps"] if step.get("name") == "Set up Python"]
    assert setup["run"].strip() == SET_UP_PYTHON[job]


def test_the_postgres_service_is_cis():
    services = _workflow()["jobs"]["unit-tests"]["services"]
    assert set(services) == {"postgres"}
    postgres = services["postgres"]
    assert postgres["image"] == run_tests.CI_POSTGRES_IMAGE
    assert postgres["env"] == run_tests.CI_POSTGRES_ENV
    assert postgres["ports"] == ["5433:5432"]
    (unit,) = [step for step in _ci_steps("unit-tests") if step.get("name") == "Run unit tests"]
    assert unit["env"]["TEST_POSTGRES_URL"] == run_tests.postgres_url(5433)


@pytest.mark.parametrize("job", JOBS)
def test_nothing_else_shapes_the_job(job):
    workflow = _workflow()
    spec = workflow["jobs"][job]
    assert "defaults" not in workflow
    assert not SHAPING_KEYS & set(spec), f"{job} gained {SHAPING_KEYS & set(spec)}"
    if job != "unit-tests":
        assert "services" not in spec
    for step in spec["steps"]:
        assert not SHAPING_KEYS & set(step), f"{step.get('name')} gained {SHAPING_KEYS & set(step)}"
    actions = [step["uses"].split("@")[0] for step in spec["steps"] if "uses" in step]
    assert actions == EXPECTED_ACTIONS[job]


def test_every_pr_check_belongs_to_one_of_the_two_jobs():
    jobs = [check.job for check in run_tests.PR_CHECKS]
    assert set(jobs) == set(JOBS)
    assert jobs == sorted(jobs, key=JOBS.index)


def test_only_sharding_and_reporting_options_are_dropped_from_the_unit_run():
    """The options left out have no meaning on a contributor's machine."""
    (unit,) = [_tokens(step["run"]) for step in _ci_steps("unit-tests") if step.get("name") == "Run unit tests"]
    dropped = [token for token in unit if token not in _without_ci_only_options(unit)]
    assert all(
        token in CI_ONLY_UNIT_OPTIONS or token.startswith(CI_ONLY_UNIT_OPTION_PREFIXES)
        for token in dropped
    )
    assert "-p" in dropped and "tests.utils.unit_sharding" in dropped


# --- running the checks ------------------------------------------------------

POSTGRES = "postgresql://kestrel_user:kestrel_password@localhost:54999/kestrel"


def _recording_runner(fail_at: int | None = None):
    calls = []

    def run(command, *, cwd, env):
        calls.append(SimpleNamespace(command=tuple(command), cwd=cwd, env=env))
        failed = fail_at is not None and len(calls) == fail_at
        return SimpleNamespace(returncode=7 if failed else 0)

    return calls, run


def _unchanged(cwd):
    return ""


def test_runs_every_check_in_order_and_passes(tmp_path):
    calls, run = _recording_runner()
    assert run_tests.run_pr_checks("a" * 40, tmp_path, POSTGRES, run=run, changed=_unchanged) == 0
    assert [call.command for call in calls] == [check.command for check in run_tests.PR_CHECKS]


def test_stops_at_the_first_failure_and_returns_its_status(tmp_path):
    calls, run = _recording_runner(fail_at=2)
    assert run_tests.run_pr_checks("a" * 40, tmp_path, POSTGRES, run=run, changed=_unchanged) == 7
    assert len(calls) == 2


def test_a_check_that_changes_tracked_files_fails(tmp_path, capsys):
    """e.g. ``uv sync`` rewriting a stale uv.lock: CI would check the stale one."""
    calls, run = _recording_runner()

    def changed(cwd):
        return " M uv.lock" if len(calls) == 3 else ""

    assert run_tests.run_pr_checks("a" * 40, tmp_path, POSTGRES, run=run, changed=changed) == 1
    assert len(calls) == 3
    assert "uv.lock" in capsys.readouterr().out


def test_every_check_runs_with_cis_environment_in_a_fresh_uv_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("VIRTUAL_ENV", "/some/other/venv")
    monkeypatch.setenv("PYTHONHASHSEED", "random")
    calls, run = _recording_runner()
    run_tests.run_pr_checks("b" * 40, tmp_path, POSTGRES, run=run, changed=_unchanged)
    for call in calls:
        assert "VIRTUAL_ENV" not in call.env
        for key, value in run_tests.CI_WORKFLOW_ENV.items():
            assert call.env[key] == value
        assert call.env["UV_PYTHON"] == run_tests.CI_WORKFLOW_ENV["PYTHON_VERSION"]
        assert call.env["UV_PROJECT_ENVIRONMENT"] == str(tmp_path / "venv")
        assert call.env["RUNNER_TEMP"] == str(tmp_path)
    by_command = {call.command: call.env for call in calls}
    gate = by_command[run_tests.F811_GATE_COMMAND]
    assert gate["PR_BASE_SHA"] == "b" * 40
    assert gate["EVENT_NAME"] == "pull_request"
    unit = by_command[("uv", "run", "--no-sync", "pytest", *run_tests.UNIT_TEST_OPTIONS)]
    assert unit["TEST_POSTGRES_URL"] == POSTGRES
    assert unit["KESTREL_REQUIRE_POSTGRES_TESTS"] == "1"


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
    (repo / ".gitignore").write_text("ignored/\n")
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
    gate_script = (ROOT / "scripts" / "ci" / "f811_gate.sh").read_text()
    stub = f'uvx() {{ printf "%s\\0" "$@" > "{argv_file}"; return 0; }}\n'
    (gate,) = [check for check in run_tests.PR_CHECKS if check.command == run_tests.F811_GATE_COMMAND]
    env = run_tests.check_environment(gate, base_sha=base, postgres=POSTGRES, runner_temp=runner_temp)
    env.update({"PATH": "/usr/bin:/bin:/usr/local/bin", "HOME": str(repo),
                "GIT_CONFIG_GLOBAL": "/dev/null", "GIT_CONFIG_SYSTEM": "/dev/null"})
    proc = subprocess.run(["bash", "-e", "-c", stub + gate_script], cwd=repo, env=env,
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


def test_a_file_left_out_of_the_commit_is_refused(branch_repo):
    """``git commit -a`` skips new files: checked here, missing in CI."""
    repo, _ = branch_repo
    (repo / "newmod.py").write_text("VALUE = 1\n")
    with pytest.raises(run_tests.PullRequestCheckError, match="newmod.py"):
        run_tests.require_committed_change(cwd=repo)


def test_ignored_files_are_not_part_of_the_change(branch_repo):
    repo, _ = branch_repo
    (repo / "ignored").mkdir()
    (repo / "ignored" / "cache.bin").write_text("x")
    run_tests.require_committed_change(cwd=repo)


@contextlib.contextmanager
def _fake_postgres():
    yield POSTGRES


def test_the_command_refuses_an_uncommitted_change_before_any_check_runs(
    branch_repo, monkeypatch, capsys
):
    repo, _ = branch_repo
    (repo / "changed.py").write_text("def b():\n    return 3\n")
    ran = []
    monkeypatch.setattr(run_tests, "throwaway_postgres", lambda: pytest.fail("started postgres"))
    monkeypatch.setattr(run_tests, "run_pr_checks", lambda *a, **k: ran.append(a) or 0)
    assert run_tests.pr_checks_main(["--pr-checks", "--base", "main"], cwd=repo) == 2
    assert ran == []
    assert "differs from your commit" in capsys.readouterr().err


def test_the_command_runs_the_checks_against_the_base_and_the_service(branch_repo, monkeypatch):
    repo, base = branch_repo
    ran = []
    monkeypatch.setattr(run_tests, "throwaway_postgres", _fake_postgres)
    monkeypatch.setattr(
        run_tests, "run_pr_checks",
        lambda base_sha, runner_temp, postgres, *, cwd: ran.append((base_sha, postgres, cwd)) or 0,
    )
    assert run_tests.pr_checks_main(["--pr-checks", "--base", "main"], cwd=repo) == 0
    assert ran == [(base, POSTGRES, repo)]


def test_the_script_dispatches_the_flag_to_the_pr_checks_command():
    """Through the real entry point: the flag reaches pr_checks_main.

    A base that doesn't exist (or a tree that isn't a commit) is refused before
    any check or container starts.
    """
    proc = subprocess.run(
        [sys.executable, str(ROOT / "run_tests.py"), "--pr-checks", "--base", "no-such-ref-4838"],
        cwd=ROOT, capture_output=True, text=True, timeout=120,
    )
    assert proc.returncode == 2
    assert "run_tests.py --pr-checks:" in proc.stderr, proc.stdout + proc.stderr


def test_contributing_tells_contributors_to_run_the_command():
    contributing = (ROOT / "CONTRIBUTING.md").read_text()
    assert "./run_tests.py --pr-checks" in contributing


# --- the PostgreSQL service --------------------------------------------------

def _docker(ready_after: int = 1, start_fails: bool = False):
    calls = []

    def run(command, **kwargs):
        calls.append(tuple(command))
        if command[1] == "run":
            return SimpleNamespace(returncode=125 if start_fails else 0, stderr="no daemon")
        if command[1] == "exec":
            probes = sum(1 for call in calls if call[1] == "exec")
            return SimpleNamespace(returncode=0 if probes >= ready_after else 2, stderr="")
        return SimpleNamespace(returncode=0, stderr="")

    return calls, run


@pytest.fixture
def docker_on_path(monkeypatch):
    monkeypatch.setattr(run_tests.shutil, "which", lambda name: "/usr/bin/docker")


def test_the_service_is_cis_image_on_a_loopback_port_and_is_removed(docker_on_path):
    calls, run = _docker(ready_after=3)
    with run_tests.throwaway_postgres(run=run, sleep=lambda s: None) as url:
        start = calls[0]
        assert start[:2] == ("docker", "run") and start[-1] == run_tests.CI_POSTGRES_IMAGE
        publish = start[start.index("--publish") + 1]
        assert publish.startswith("127.0.0.1:") and publish.endswith(":5432")
        for key, value in run_tests.CI_POSTGRES_ENV.items():
            assert f"{key}={value}" in start
        assert url == run_tests.postgres_url(int(publish.split(":")[1]))
        probes = [call for call in calls if call[1] == "exec"]
        assert len(probes) == 3 and "127.0.0.1" in probes[0]
    assert calls[-1][:3] == ("docker", "rm", "--force")


def test_the_service_is_removed_when_the_checks_fail(docker_on_path):
    calls, run = _docker()
    with pytest.raises(RuntimeError):
        with run_tests.throwaway_postgres(run=run, sleep=lambda s: None):
            raise RuntimeError("a check crashed")
    assert calls[-1][:3] == ("docker", "rm", "--force")


def test_a_service_that_never_gets_ready_is_refused_and_removed(docker_on_path):
    calls, run = _docker(ready_after=10**9)
    with pytest.raises(run_tests.PullRequestCheckError, match="not ready"):
        with run_tests.throwaway_postgres(run=run, sleep=lambda s: None, timeout_seconds=0):
            pass
    assert calls[-1][:3] == ("docker", "rm", "--force")


def test_a_service_that_cannot_start_is_refused(docker_on_path):
    _, run = _docker(start_fails=True)
    with pytest.raises(run_tests.PullRequestCheckError, match="no daemon"):
        with run_tests.throwaway_postgres(run=run, sleep=lambda s: None):
            pass


def test_no_docker_is_refused_by_name(monkeypatch):
    monkeypatch.setattr(run_tests.shutil, "which", lambda name: None)
    with pytest.raises(run_tests.PullRequestCheckError, match="Docker"):
        with run_tests.throwaway_postgres(run=lambda *a, **k: pytest.fail("ran docker")):
            pass
