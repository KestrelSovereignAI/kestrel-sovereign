"""``run_tests.py --pr-checks`` runs CI's lint and unit-test jobs locally (#4838).

Contributors, and security reporters sending a fix privately where our CI never
runs, check a change with this one command. It is only worth anything while a
local pass means those jobs pass in CI, so these tests hold everything that
shapes the jobs to ``.github/workflows/ci.yml``: commands, environments,
runner setup inputs, and the PostgreSQL service. A change to either side
fails here.
"""

from __future__ import annotations

import contextlib
import re
import shlex
import signal
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

import run_tests

ROOT = Path(run_tests.__file__).resolve().parent
CI_WORKFLOW = ROOT / ".github" / "workflows" / "ci.yml"

UNIT_COMMAND = ("uv", "run", "--no-sync", "pytest")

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
_RUNNER_ENV_FILES = re.compile(r"\bGITHUB_(ENV|PATH)\b")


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


def _local(job: str) -> list[run_tests.PullRequestCheck]:
    return [check for check in run_tests.PR_CHECKS if check.job == job]


@pytest.mark.parametrize("job", JOBS)
def test_the_local_checks_are_cis_checks_in_cis_order(job):
    """The pytest argument differences are checked separately against the workflow."""
    ci = [
        _tokens(step["run"])[:len(UNIT_COMMAND)] if step.get("name") == "Run unit tests"
        else _tokens(step["run"])
        for step in _ci_steps(job)
    ]
    local = [
        UNIT_COMMAND if check.command[:len(UNIT_COMMAND)] == UNIT_COMMAND else check.command
        for check in _local(job)
    ]
    assert local == ci, (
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


@pytest.mark.parametrize("job", JOBS)
def test_no_job_level_environment(job):
    assert "env" not in _workflow()["jobs"][job], f"{job} gained a job-level env"


@pytest.mark.parametrize("job", JOBS)
def test_checkout_inputs_are_pinned(job):
    inputs = {"ref": "${{ inputs.ref }}"}
    if job == "lint-and-imports":
        inputs["fetch-depth"] = 0
    _assert_action_inputs(job, "actions/checkout", inputs)


@pytest.mark.parametrize("job", JOBS)
def test_setup_uv_inputs_are_pinned(job):
    _assert_action_inputs(job, "astral-sh/setup-uv", {"enable-cache": True})


def test_setup_node_inputs_are_pinned():
    _assert_action_inputs("unit-tests", "actions/setup-node", {
        "node-version": run_tests.CI_NODE_MAJOR,
        "cache": "npm",
        "cache-dependency-path": "package-lock.json",
    })


def _assert_action_inputs(job: str, action: str, inputs: dict) -> None:
    (step,) = [
        step for step in _workflow()["jobs"][job]["steps"]
        if step.get("uses", "").split("@")[0] == action
    ]
    assert step.get("with") == inputs, f"{job}: {action} inputs changed"


@pytest.mark.parametrize("job", JOBS)
def test_no_step_uses_actions_runner_environment_files(job):
    # Reject references regardless of how the run block writes to the file.
    # Include runner setup and the dedupe gate, which _ci_steps excludes.
    for step in _workflow()["jobs"][job]["steps"]:
        assert not _RUNNER_ENV_FILES.search(step.get("run", "")), (
            f"{job}: {step.get('name')} can change later steps through GITHUB_ENV or GITHUB_PATH"
        )


def test_every_pr_check_belongs_to_one_of_the_two_jobs():
    jobs = [check.job for check in run_tests.PR_CHECKS]
    assert set(jobs) == set(JOBS)
    assert jobs == sorted(jobs, key=JOBS.index)


def test_only_reporting_and_time_budget_options_are_dropped_from_the_unit_run():
    (ci,) = [_tokens(step["run"]) for step in _ci_steps("unit-tests") if step.get("name") == "Run unit tests"]
    (local,) = [
        check.command for check in _local("unit-tests")
        if check.command[:len(UNIT_COMMAND)] == UNIT_COMMAND
    ]
    single_shard = {
        "--unit-shard=ACTIONS_EXPRESSION": "--unit-shard=1",
        "--unit-shard-count=2": "--unit-shard-count=1",
    }
    assert single_shard.keys() <= set(ci)
    assert local == tuple(
        single_shard.get(token, token) for token in ci
        if token != "-v" and not token.startswith(("--session-timeout=", "--durations="))
    )
    plugin = local.index("tests.utils.unit_sharding")
    assert local[plugin - 1] == "-p"
    assert "--unit-shard-manifests=unit-shard-manifests" in local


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
    assert run_tests.run_pr_checks(
        "a" * 40, tmp_path, POSTGRES, cwd=tmp_path, run=run, changed=_unchanged,
    ) == 0
    assert [call.command for call in calls] == [check.command for check in run_tests.PR_CHECKS]


def test_stops_at_the_first_failure_and_returns_its_status(tmp_path):
    calls, run = _recording_runner(fail_at=2)
    assert run_tests.run_pr_checks(
        "a" * 40, tmp_path, POSTGRES, cwd=tmp_path, run=run, changed=_unchanged,
    ) == 7
    assert len(calls) == 2


def test_a_check_that_changes_tracked_files_fails(tmp_path, capsys):
    """e.g. ``uv sync`` rewriting a stale uv.lock: CI would check the stale one."""
    calls, run = _recording_runner()

    def changed(cwd):
        return " M uv.lock" if len(calls) == 3 else ""

    assert run_tests.run_pr_checks(
        "a" * 40, tmp_path, POSTGRES, cwd=tmp_path, run=run, changed=changed,
    ) == 1
    assert len(calls) == 3
    assert "uv.lock" in capsys.readouterr().out


def test_every_check_runs_with_cis_environment_in_a_fresh_uv_environment(tmp_path, monkeypatch):
    excluded = (
        "PYTEST_ADDOPTS", "PYTHONPATH", "KESTREL_TEST_ENV_FILE", "DATABASE_URL", "VIRTUAL_ENV",
    )
    allowed = (
        "PATH", "HOME", "USER", "LOGNAME", "SHELL", "LANG", "LC_ALL", "LC_CTYPE", "TERM",
        "TMPDIR", "TMP", "TEMP", "SYSTEMROOT", "COMSPEC", "PATHEXT", "WINDIR", "UV_CACHE_DIR",
        "XDG_CACHE_HOME", "XDG_DATA_HOME", "SSL_CERT_FILE", "SSL_CERT_DIR", "REQUESTS_CA_BUNDLE",
        "NODE_EXTRA_CA_CERTS", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY",
        "http_proxy", "https_proxy", "all_proxy", "no_proxy",
    )
    for key in (*excluded, *allowed, "TEST_POSTGRES_URL", "CI", "PYTHONHASHSEED", "UV_PYTHON",
                "UV_PROJECT_ENVIRONMENT", "RUNNER_TEMP"):
        monkeypatch.setenv(key, f"caller-{key}")
    calls, run = _recording_runner()
    assert run_tests.run_pr_checks(
        "b" * 40, tmp_path, POSTGRES, cwd=tmp_path, run=run, changed=_unchanged,
    ) == 0
    for check, call in zip(run_tests.PR_CHECKS, calls, strict=True):
        assert set(excluded).isdisjoint(call.env)
        assert set(call.env) == (
            set(allowed) | set(run_tests.CI_WORKFLOW_ENV) | set(check.env)
            | {"CI", "UV_PYTHON", "UV_PROJECT_ENVIRONMENT", "RUNNER_TEMP"}
        )
        assert call.env["CI"] == "true"
        for key in allowed:
            assert call.env[key] == f"caller-{key}"
        if call.command[:len(UNIT_COMMAND)] == UNIT_COMMAND:
            assert call.env["TEST_POSTGRES_URL"] == POSTGRES
        else:
            assert "TEST_POSTGRES_URL" not in call.env
        for key, value in run_tests.CI_WORKFLOW_ENV.items():
            assert call.env[key] == value
        assert call.env["UV_PYTHON"] == run_tests.CI_WORKFLOW_ENV["PYTHON_VERSION"]
        assert call.env["UV_PROJECT_ENVIRONMENT"] == str(tmp_path / "venv")
        assert call.env["RUNNER_TEMP"] == str(tmp_path)
    by_command = {call.command: call.env for call in calls}
    gate = by_command[run_tests.F811_GATE_COMMAND]
    assert gate["PR_BASE_SHA"] == "b" * 40
    assert gate["EVENT_NAME"] == "pull_request"
    (unit,) = [call.env for call in calls if call.command[:len(UNIT_COMMAND)] == UNIT_COMMAND]
    assert unit["KESTREL_REQUIRE_POSTGRES_TESTS"] == "1"


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=repo, capture_output=True, text=True, check=True,
        env={
            "PATH": "/usr/bin:/bin:/usr/local/bin", "HOME": str(repo),
            "GIT_CONFIG_GLOBAL": "/dev/null", "GIT_CONFIG_SYSTEM": "/dev/null",
            "GIT_AUTHOR_NAME": "UncleSaurus", "GIT_AUTHOR_EMAIL": "unclesaurus@proton.me",
            "GIT_COMMITTER_NAME": "UncleSaurus", "GIT_COMMITTER_EMAIL": "unclesaurus@proton.me",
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
    (repo / ".gitignore").write_text("ignored/\n.env.test\nnode_modules/\n")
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


def test_a_file_left_out_of_the_commit_is_refused_even_when_git_hides_untracked_files(branch_repo):
    repo, _ = branch_repo
    _git(repo, "config", "status.showUntrackedFiles", "no")
    (repo / "newpkg").mkdir()
    (repo / "newpkg" / "newmod.py").write_text("VALUE = 1\n")
    assert _git(repo, "status", "--porcelain") == ""
    with pytest.raises(run_tests.PullRequestCheckError, match="newpkg/newmod.py"):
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


def test_the_command_refuses_a_branch_missing_the_base(branch_repo, monkeypatch, capsys):
    repo, _ = branch_repo
    _git(repo, "checkout", "main")
    (repo / "kept.py").write_text("def a():\n    return 3\n")
    _git(repo, "commit", "-qam", "advance main")
    _git(repo, "checkout", "fix")
    monkeypatch.setattr(run_tests, "throwaway_postgres", lambda: pytest.fail("started postgres"))
    assert run_tests.pr_checks_main(["--pr-checks", "--base", "main"], cwd=repo) == 2
    assert "rebase onto main" in capsys.readouterr().err


@pytest.mark.parametrize("git_action", ["rev-parse", "merge-base"])
def test_git_errors_prevent_a_checkout(branch_repo, monkeypatch, capsys, git_action):
    repo, _ = branch_repo

    def run(command, **kwargs):
        if command[1] == git_action and command[-1] != "main^{commit}":
            return SimpleNamespace(returncode=128, stdout="", stderr="git failed")
        assert command[-5:-3] != ["worktree", "add"]
        return subprocess.run(command, **kwargs)

    monkeypatch.setattr(run_tests, "_run", run)
    assert run_tests.pr_checks_main(["--pr-checks", "--base", "main"], cwd=repo) == 2
    assert "git failed" in capsys.readouterr().err


@pytest.mark.parametrize("edit_tracked_file", [False, True], ids=["passes", "tracked-edit"])
def test_checks_and_tracked_status_use_a_detached_checkout(
    branch_repo, monkeypatch, edit_tracked_file, capsys,
):
    repo, base = branch_repo
    head = _git(repo, "rev-parse", "HEAD")
    original = _git(repo, "worktree", "list", "--porcelain")
    for flag, name in (("--assume-unchanged", "kept.py"), ("--skip-worktree", "changed.py")):
        _git(repo, "update-index", flag, name)
        (repo / name).write_text("hidden caller edit\n")
    for path in (".env.test", "node_modules/local", "ignored/local"):
        target = repo / path
        target.parent.mkdir(exist_ok=True)
        target.write_text("caller only\n")
    hooks = repo / ".git" / "hooks"
    _git(repo, "config", "core.hooksPath", str(hooks))
    hook = hooks / "post-checkout"
    hook.write_text("#!/bin/sh\ntouch .env.test\n")
    hook.chmod(0o755)
    monkeypatch.setenv("GIT_WORK_TREE", str(repo))
    monkeypatch.setenv("GIT_DIR", str(repo / ".git"))

    ran = []
    run_pr_checks = run_tests.run_pr_checks

    def run_checks(base_sha, runner_temp, postgres, *, cwd):
        assert (base_sha, postgres) == (base, POSTGRES)
        assert cwd == runner_temp / "tree"
        assert _git(cwd, "rev-parse", "HEAD") == head
        assert _git(cwd, "rev-parse", "--abbrev-ref", "HEAD") == "HEAD"

        def run(command, *, cwd, env):
            assert cwd == runner_temp / "tree"
            assert "hidden caller edit" not in (cwd / "kept.py").read_text()
            assert "hidden caller edit" not in (cwd / "changed.py").read_text()
            assert not any((cwd / path).exists() for path in (".env.test", "node_modules", "ignored"))
            (cwd / "untracked-output").touch()
            if edit_tracked_file:
                (cwd / "changed.py").write_text("changed during the check\n")
            ran.append(tuple(command))
            return SimpleNamespace(returncode=0)

        return run_pr_checks(base_sha, runner_temp, postgres, cwd=cwd, run=run)

    monkeypatch.setattr(run_tests, "throwaway_postgres", _fake_postgres)
    monkeypatch.setattr(run_tests, "run_pr_checks", run_checks)
    result = run_tests.pr_checks_main(["--pr-checks", "--base", "main"], cwd=repo)
    assert _git(repo, "worktree", "list", "--porcelain") == original
    assert (repo / "changed.py").read_text() == "hidden caller edit\n"
    assert (repo / ".env.test").read_text() == "caller only\n"
    if edit_tracked_file:
        assert result == 1
        assert ran == [run_tests.PR_CHECKS[0].command]
        assert "it changed tracked files" in capsys.readouterr().out
    else:
        assert result == 0
        assert ran == [check.command for check in run_tests.PR_CHECKS]


def test_a_sparse_caller_gets_a_full_checkout(branch_repo, monkeypatch):
    repo, _ = branch_repo
    (repo / "included").mkdir()
    (repo / "included" / "file.py").write_text("VALUE = 1\n")
    (repo / "omitted").mkdir()
    (repo / "omitted" / "file.py").write_text("VALUE = 2\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "add paths for sparse checkout")
    _git(repo, "sparse-checkout", "set", "included")
    assert not (repo / "omitted").exists()

    def check(base_sha, runner_temp, postgres, *, cwd):
        assert (cwd / "included" / "file.py").read_text() == "VALUE = 1\n"
        assert (cwd / "omitted" / "file.py").read_text() == "VALUE = 2\n"
        return 0

    monkeypatch.setattr(run_tests, "throwaway_postgres", _fake_postgres)
    monkeypatch.setattr(run_tests, "run_pr_checks", check)
    assert run_tests.pr_checks_main(["--pr-checks", "--base", "main"], cwd=repo) == 0
    assert not (repo / "omitted").exists()
    assert _git(repo, "sparse-checkout", "list") == "included"


def test_a_failed_checkout_leaves_no_registered_worktree(branch_repo, monkeypatch, capsys):
    repo, _ = branch_repo
    original = _git(repo, "worktree", "list", "--porcelain")

    def run(command, **kwargs):
        result = subprocess.run(command, **kwargs)
        if command[-5:-3] == ["worktree", "add"]:
            assert result.returncode == 0, result.stderr
            return SimpleNamespace(returncode=1, stderr="checkout failed")
        return result

    monkeypatch.setattr(run_tests, "_run", run)
    monkeypatch.setattr(run_tests, "throwaway_postgres", lambda: pytest.fail("started postgres"))
    assert run_tests.pr_checks_main(["--pr-checks", "--base", "main"], cwd=repo) == 2
    assert _git(repo, "worktree", "list", "--porcelain") == original
    assert "checkout failed" in capsys.readouterr().err


@pytest.mark.parametrize("missing_executable", [False, True], ids=["exit-status", "spawn-error"])
def test_worktree_removal_failure_reports_how_to_prune(
    branch_repo, monkeypatch, capsys, missing_executable,
):
    repo, _ = branch_repo

    def run(command, **kwargs):
        if command[:4] == ["git", "worktree", "remove", "--force"]:
            if missing_executable:
                raise OSError("git disappeared")
            return SimpleNamespace(returncode=1, stderr="worktree is locked")
        return subprocess.run(command, **kwargs)

    monkeypatch.setattr(run_tests, "_run", run)
    monkeypatch.setattr(run_tests, "throwaway_postgres", _fake_postgres)
    monkeypatch.setattr(run_tests, "run_pr_checks", lambda *a, **k: 7)
    assert run_tests.pr_checks_main(["--pr-checks", "--base", "main"], cwd=repo) == 7
    error = capsys.readouterr().err
    assert ("git disappeared" if missing_executable else "worktree is locked") in error
    assert "git worktree prune" in error


@pytest.mark.parametrize(("version_output", "exit_status"), [
    ("v22.1.2\n", 0),
    ("v23.1.2\n", 0),
    ("v23.1.2\n", 1),
    ("unexpected output", 0),
    (None, 0),
], ids=["matches", "differs", "query-failed", "unrecognized", "missing"])
def test_node_major_mismatch_is_a_notice(branch_repo, monkeypatch, capsys, version_output, exit_status):
    repo, _ = branch_repo

    def run(command, **kwargs):
        if command == ["node", "--version"]:
            assert kwargs["cwd"] != repo
            assert kwargs["env"]["CI"] == "true"
            if version_output is None:
                raise FileNotFoundError("node")
            return SimpleNamespace(returncode=exit_status, stdout=version_output)
        return subprocess.run(command, **kwargs)

    monkeypatch.setattr(run_tests, "_run", run)
    monkeypatch.setattr(run_tests, "throwaway_postgres", _fake_postgres)
    monkeypatch.setattr(run_tests, "run_pr_checks", lambda *a, **k: 0)
    assert run_tests.pr_checks_main(["--pr-checks", "--base", "main"], cwd=repo) == 0
    output = capsys.readouterr().out
    if version_output == "v23.1.2\n" and exit_status == 0:
        assert output.splitlines() == ["Notice: local Node.js is major 23. CI uses major 22."]
    else:
        assert output == ""


def test_the_script_dispatches_the_flag_to_the_pr_checks_command(monkeypatch):
    argv = ["--pr-checks", "--base", "no-such-ref-4838"]
    monkeypatch.setattr(sys, "argv", ["run_tests.py", *argv])
    captured = []
    monkeypatch.setattr(run_tests, "pr_checks_main", lambda args: captured.append(args) or 2)
    with pytest.raises(SystemExit) as caught:
        run_tests.main()
    assert caught.value.code == 2
    assert captured == [argv]


def test_contributing_tells_contributors_to_run_the_command():
    contributing = (ROOT / "CONTRIBUTING.md").read_text()
    assert "./run_tests.py --pr-checks" in contributing


# --- the PostgreSQL service --------------------------------------------------

def _docker(ready_after: int = 1, start_fails: bool = False, removal_fails: bool = False):
    calls = []

    def run(command, **kwargs):
        calls.append(tuple(command))
        if command[1] == "run":
            return SimpleNamespace(returncode=125 if start_fails else 0, stderr="no daemon")
        if command[1] == "exec":
            probes = sum(1 for call in calls if call[1] == "exec")
            return SimpleNamespace(returncode=0 if probes >= ready_after else 2, stderr="")
        assert command[1:3] == ["rm", "--force"]
        return SimpleNamespace(
            returncode=1 if removal_fails else 0,
            stderr="could not remove container" if removal_fails else "",
        )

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


def test_container_removal_failure_is_reported(docker_on_path, capsys):
    calls, run = _docker(removal_fails=True)
    with run_tests.throwaway_postgres(run=run):
        pass
    error = capsys.readouterr().err
    assert "could not remove container" in error
    assert calls[0][calls[0].index("--name") + 1] in error


@pytest.mark.parametrize("signame", ("SIGTERM", "SIGHUP"))
@pytest.mark.parametrize("stage", ("checkout", "docker-startup", "check"))
def test_termination_cleans_up_and_restores_handlers(
    branch_repo, docker_on_path, monkeypatch, signame, stage,
):
    signum = getattr(signal, signame, None)
    if signum is None:
        pytest.skip(f"{signame} is unavailable")
    repo, _ = branch_repo
    original = _git(repo, "worktree", "list", "--porcelain")
    calls, docker_run = _docker()
    postgres = run_tests.throwaway_postgres

    def git_and_node(command, **kwargs):
        if stage == "checkout" and command[-5:-3] == ["worktree", "add"]:
            # git can still hold the initialization lock when interrupted.
            locked_checkout = [*command[:-2], "--lock", "--reason", "initializing", *command[-2:]]
            result = subprocess.run(locked_checkout, **kwargs)
            assert result.returncode == 0, result.stderr
            signal.raise_signal(signum)
            return result
        return subprocess.run(command, **kwargs)

    def docker(command, **kwargs):
        result = docker_run(command, **kwargs)
        if stage == "docker-startup" and command[1] == "run":
            signal.raise_signal(signum)
        return result

    def check(*args, **kwargs):
        if stage == "check":
            signal.raise_signal(signum)
        return 0

    monkeypatch.setattr(run_tests, "_run", git_and_node)
    monkeypatch.setattr(run_tests, "throwaway_postgres", lambda: postgres(run=docker))
    monkeypatch.setattr(run_tests, "run_pr_checks", check)
    # Mutation tests can remove either handler without terminating pytest.
    previous = signal.signal(signum, signal.SIG_IGN)
    try:
        with pytest.raises(SystemExit) as caught:
            run_tests.pr_checks_main(["--pr-checks", "--base", "main"], cwd=repo)
        assert caught.value.code == 128 + signum
        assert signal.getsignal(signum) == signal.SIG_IGN
    finally:
        signal.signal(signum, previous)
    assert _git(repo, "worktree", "list", "--porcelain") == original
    if stage == "checkout":
        assert not calls
    else:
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
