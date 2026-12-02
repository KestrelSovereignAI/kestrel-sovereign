"""Tests for feature-owned CLI adapter support.

The core ``cli`` feature exposes only local, read-only ``git`` inspection plus
the substrate that gates non-read-only commands. GitHub access is *not* a core
CLI workflow: it lives in the optional ``kestrel-feature-github`` package
(httpx against ``api.github.com``), so there is intentionally no ``gh`` adapter
here. The git adapter is covered both as argv/validation unit tests *and* as
real end-to-end runs against a real git repository, so a runtime regression
(executable missing, argv wrong, output mishandled) cannot pass green.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest
from kestrel_sdk.tools.result import ToolResultStatus

from kestrel_sovereign.features import discover_feature_modules
from kestrel_sovereign.features.cli import adapters as cli_adapters
from kestrel_sovereign.features.cli.adapters import (
    CliAdapterError,
    GitCliAdapter,
    _GIT_HARDENING_ARGS,
    _validate_origin_url,
)
from kestrel_sovereign.features.cli.feature import CliFeature, _approval_argv_summary
from tests.shared.environment_guard import unset_environment


def _git_prefix(tmp_path) -> list[str]:
    """The fixed git argv prefix: hardening ``-c`` overrides + ``-C <repo>``."""
    return ["git", *_GIT_HARDENING_ARGS, "-C", str(tmp_path.resolve())]


# #4269: a read of the working tree first lists the repository's effective
# config, and is refused if it defines a filter driver program.
_CONFIG_LIST_ARGV = [
    "config", "--list", "--null", "--name-only", "--show-scope", "--includes",
]
_REFUSAL = "working_tree_filter_configured: "


def _config_without_filters():
    """A config listing (scope, key pairs) that defines no filter driver program."""
    return _result(
        stdout="local\0core.bare\0local\0filter.x.required\0command\0core.fsmonitor\0"
    )


from kestrel_sovereign.features.cli.terminal import (
    CliRisk,
    TerminalCommandRequest,
    TerminalCommandResult,
    TerminalExecutionService,
    redact_secrets,
)


class FakeTerminal:
    def __init__(self, results: list[TerminalCommandResult] | None = None):
        self.results = list(results or [])
        self.requests: list[TerminalCommandRequest] = []

    def platform_metadata(self):
        return {"system": "TestOS", "machine": "test64", "platform": "TestOS-test64"}

    async def which(self, command: str):
        from kestrel_sovereign.features.cli.terminal import ToolAvailability

        return ToolAvailability(
            name=command,
            path=f"/usr/bin/{command}",
            available=True,
            version=f"{command} 1.0",
        )

    async def run(self, request: TerminalCommandRequest):
        self.requests.append(request)
        if not self.results:
            raise AssertionError("FakeTerminal has no queued result")
        return self.results.pop(0)


class FakeApprovalQueue:
    def __init__(self, approved: bool = True):
        self.approved = approved
        self.requests: list[dict] = []

    async def request_approval(self, **kwargs):
        self.requests.append(kwargs)
        return self.approved, "once"


def _result(stdout: str = "", stderr: str = "", returncode: int = 0) -> TerminalCommandResult:
    return TerminalCommandResult(
        argv=["git"],
        returncode=returncode,
        stdout=stdout,
        stderr=stderr,
        duration_ms=5,
    )


def _allow_repo_root(monkeypatch: pytest.MonkeyPatch, path) -> None:
    monkeypatch.setenv("KESTREL_CLI_ALLOWED_REPO_ROOTS", str(path))


# --- git fixture for real end-to-end runs ------------------------------------

_GIT_FIXTURE_ENV = {
    "GIT_AUTHOR_NAME": "Test",
    "GIT_AUTHOR_EMAIL": "test@example.com",
    "GIT_COMMITTER_NAME": "Test",
    "GIT_COMMITTER_EMAIL": "test@example.com",
    "GIT_CONFIG_GLOBAL": "/dev/null",
    "GIT_CONFIG_SYSTEM": "/dev/null",
}


def _git(repo, *args: str) -> str:
    """Run a real git command for *test scaffolding* (not the code under test)."""
    env = {**os.environ, **_GIT_FIXTURE_ENV}
    proc = subprocess.run(
        ["git", "-C", str(repo), *args],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout


@pytest.fixture
def git_repo(tmp_path):
    """A real git repository with two branches and a small history."""
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-b", "main")
    (repo / "app.py").write_text("print('one')\n")
    _git(repo, "add", "app.py")
    _git(repo, "commit", "-m", "first commit")
    (repo / "app.py").write_text("print('one')\nprint('two')\n")
    (repo / "README.md").write_text("# Demo\n")
    _git(repo, "add", "app.py", "README.md")
    _git(repo, "commit", "-m", "second commit")
    _git(repo, "branch", "feature/test")
    return repo


@pytest.fixture
def isolated_git_config(tmp_path, monkeypatch):
    """The adapter's git loads none of the host's global or system config; the
    isolated HOME, whose ``.gitconfig`` is the global config, is returned.

    A host with git-lfs set up defines ``filter.lfs`` in global or system
    config (git-lfs's Debian package runs ``git lfs install --system``), and a
    read of the working tree is refused there (#4269). A test of what such a
    read returns must not depend on the host. The adapter passes a local read
    no ``GIT_CONFIG_NOSYSTEM``, so the test adds it to the variables passed."""
    home = tmp_path / "isolated-git-home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setattr(
        cli_adapters,
        "_GIT_ENV_KEYS",
        (*cli_adapters._GIT_ENV_KEYS, "GIT_CONFIG_NOSYSTEM"),
    )
    return home


# --- substrate: approval gating ----------------------------------------------


@pytest.mark.asyncio
async def test_terminal_execution_blocks_non_read_only_without_approval_callback():
    terminal = TerminalExecutionService()

    result = await terminal.run(
        TerminalCommandRequest(
            argv=[sys.executable, "-c", "print('should not run')"],
            risk=CliRisk.LOCAL_MUTATION,
            command_id="test.local_mutation",
        )
    )

    assert result.returncode == 126
    assert "requires approval" in result.stderr
    assert result.stdout == ""


@pytest.mark.asyncio
async def test_terminal_execution_blocks_non_read_only_when_approval_denies():
    seen: list[TerminalCommandRequest] = []

    async def deny(request: TerminalCommandRequest) -> bool:
        seen.append(request)
        return False

    terminal = TerminalExecutionService(approval_callback=deny)

    result = await terminal.run(
        TerminalCommandRequest(
            argv=[sys.executable, "-c", "print('should not run')"],
            risk=CliRisk.REMOTE_MUTATION,
            command_id="test.remote_mutation",
        )
    )

    assert seen[0].command_id == "test.remote_mutation"
    assert result.returncode == 126
    assert "denied by approval gate" in result.stderr
    assert result.stdout == ""


@pytest.mark.asyncio
async def test_terminal_execution_runs_non_read_only_after_approval():
    seen: list[TerminalCommandRequest] = []

    async def approve(request: TerminalCommandRequest) -> bool:
        seen.append(request)
        return True

    terminal = TerminalExecutionService(approval_callback=approve)

    result = await terminal.run(
        TerminalCommandRequest(
            argv=[sys.executable, "-c", "print('approved')"],
            risk=CliRisk.LOCAL_MUTATION,
            command_id="test.local_mutation",
        )
    )

    assert seen[0].risk is CliRisk.LOCAL_MUTATION
    assert result.ok is True
    assert result.stdout.strip() == "approved"


@pytest.mark.asyncio
async def test_cli_feature_approval_callback_uses_security_queue():
    queue = FakeApprovalQueue(approved=True)
    security = Mock(approval_queue=queue)
    agent = Mock()
    agent.get_feature.return_value = security
    feature = CliFeature(agent)

    approved = await feature._approve_cli_command(
        TerminalCommandRequest(
            argv=["deployctl", "deploy", "--token", "secret", "--env", "prod"],
            risk=CliRisk.REMOTE_MUTATION,
            command_id="deploy.push",
            env={"API_TOKEN": "secret", "PATH": "/usr/bin"},
        )
    )

    assert approved is True
    request = queue.requests[0]
    assert request["feature_name"] == "cli"
    assert request["tool_name"] == "deploy.push"
    assert request["timeout"] == 300
    assert request["tool_args"]["risk"] == "remote_mutation"
    assert request["tool_args"]["env_keys"] == ["API_TOKEN", "PATH"]
    assert request["tool_args"]["argc"] == 6


@pytest.mark.asyncio
async def test_cli_feature_approval_callback_fails_closed_without_security_queue():
    agent = Mock()
    agent.get_feature.return_value = None
    agent.features = {}
    feature = CliFeature(agent)

    approved = await feature._approve_cli_command(
        TerminalCommandRequest(
            argv=["deployctl", "deploy"],
            risk=CliRisk.REMOTE_MUTATION,
            command_id="deploy.push",
        )
    )

    assert approved is False


def test_cli_approval_argv_summary_redacts_values_and_sensitive_flags():
    summary = _approval_argv_summary(
        [
            "deployctl",
            "--repo",
            "owner/repo",
            "--password",
            "hunter2",
            "--token=abc123",
            "--message=ship it",
            "positional-secret",
            "-p",
            "short-secret",
            "-phunter2",
            "-p=hunter2",
            "--api_key",
            "sk-proj-secretsecretsecretsecret",
        ]
    )

    assert summary == [
        "deployctl",
        "--repo",
        "[ARG]",
        "--password",
        "[REDACTED]",
        "--token=[REDACTED]",
        "--message=[ARG]",
        "[ARG]",
        "-p",
        "[ARG]",
        "-p[ARG]",
        "-p=[ARG]",
        "--api_key",
        "[REDACTED]",
    ]
    assert "hunter2" not in summary
    assert "hunter2" not in "".join(summary)
    assert "abc123" not in "".join(summary)
    assert "positional-secret" not in summary


# --- git adapter: argv construction and input validation ---------------------


@pytest.mark.asyncio
async def test_git_status_uses_registered_read_only_git_command(tmp_path, monkeypatch):
    _allow_repo_root(monkeypatch, tmp_path)
    terminal = FakeTerminal(
        [_config_without_filters(), _result(stdout="## main...origin/main\n M app.py\n")]
    )
    adapter = GitCliAdapter(terminal)  # type: ignore[arg-type]

    parsed = await adapter.status(repo_path=str(tmp_path))

    assert parsed["status"].startswith("## main")
    config, request = terminal.requests
    assert config.argv == _git_prefix(tmp_path) + _CONFIG_LIST_ARGV
    assert request.risk is CliRisk.READ_ONLY
    assert request.command_id == "git.status"
    assert request.argv == _git_prefix(tmp_path) + [
        "status",
        "--ignore-submodules=dirty",
        "--short",
        "--branch",
    ]
    assert request.env["GIT_OPTIONAL_LOCKS"] == "0"
    assert request.env["GIT_EXTERNAL_DIFF"] == ""


@pytest.mark.asyncio
async def test_git_argv_neutralizes_hostile_repo_config(tmp_path, monkeypatch):
    """F120, #4269: every read-only git tool prepends the ``-c`` overrides of
    the shared hardening prefix, ahead of ``-C``, so they outrank the
    checkout's own config."""
    _allow_repo_root(monkeypatch, tmp_path)
    terminal = FakeTerminal([_config_without_filters(), _result(stdout="")])
    adapter = GitCliAdapter(terminal)  # type: ignore[arg-type]

    await adapter.status(repo_path=str(tmp_path))
    argv = terminal.requests[-1].argv

    # The overrides must come before ``-C``/the subcommand so they win over
    # repo-local config.
    assert argv[0] == "git"
    assert "-C" in argv
    prefix = argv[: argv.index("-C")]
    overrides = {value for flag, value in zip(prefix, prefix[1:]) if flag == "-c"}
    assert overrides >= {
        "color.diff=never",
        "color.status=never",
        "color.ui=never",
        "core.fsmonitor=",
        "core.hooksPath=/dev/null",
        "core.sshCommand=",
        "diff.external=",
        "diff.submodule=short",
        "gpg.program=",
        "gpg.openpgp.program=",
        "gpg.x509.program=",
        "gpg.ssh.program=",
        "log.showSignature=false",
        "protocol.ext.allow=never",
    }
    assert "--no-pager" in prefix
    assert "--no-optional-locks" in prefix


@pytest.mark.asyncio
async def test_git_diff_validates_ref_and_path_before_argv(tmp_path, monkeypatch):
    _allow_repo_root(monkeypatch, tmp_path)
    terminal = FakeTerminal(
        [_config_without_filters(), _result(stdout="diff --git a/app.py b/app.py\n")]
    )
    adapter = GitCliAdapter(terminal)  # type: ignore[arg-type]

    parsed = await adapter.diff(
        repo_path=str(tmp_path),
        ref="HEAD~1",
        path="src/app.py",
    )

    assert parsed["diff"].startswith("diff --git")
    assert terminal.requests[0].argv == _git_prefix(tmp_path) + _CONFIG_LIST_ARGV
    assert terminal.requests[1].argv == _git_prefix(tmp_path) + [
        "diff",
        "--ignore-submodules=dirty",
        "--no-ext-diff",
        "--no-textconv",
        "HEAD~1",
        "--",
        "src/app.py",
    ]


@pytest.mark.asyncio
async def test_git_log_caps_max_count(tmp_path, monkeypatch):
    _allow_repo_root(monkeypatch, tmp_path)
    terminal = FakeTerminal([_result(stdout="abc1234 subject\n")])
    adapter = GitCliAdapter(terminal)  # type: ignore[arg-type]

    parsed = await adapter.log(repo_path=str(tmp_path), max_count="500")

    assert parsed["max_count"] == 100
    assert terminal.requests[0].argv[-2:] == ["--max-count", "100"]


@pytest.mark.asyncio
async def test_git_show_file_and_merge_base_build_safe_argv(tmp_path, monkeypatch):
    _allow_repo_root(monkeypatch, tmp_path)
    terminal = FakeTerminal(
        [_result(stdout="file content\n"), _result(stdout="abc123\n")]
    )
    adapter = GitCliAdapter(terminal)  # type: ignore[arg-type]

    file_payload = await adapter.show_file(
        repo_path=str(tmp_path),
        ref="HEAD",
        path="docs/readme.md",
    )
    merge_payload = await adapter.merge_base(
        repo_path=str(tmp_path),
        left_ref="main",
        right_ref="feature/test",
    )

    assert file_payload["content"] == "file content\n"
    assert merge_payload["merge_base"] == "abc123"
    assert terminal.requests[0].argv == _git_prefix(tmp_path) + [
        "show",
        "HEAD:docs/readme.md",
    ]
    assert terminal.requests[1].argv == _git_prefix(tmp_path) + [
        "merge-base",
        "main",
        "feature/test",
    ]


@pytest.mark.asyncio
async def test_git_adapter_rejects_unsafe_refs_paths_and_missing_repo(tmp_path, monkeypatch):
    _allow_repo_root(monkeypatch, tmp_path)
    adapter = GitCliAdapter(FakeTerminal())  # type: ignore[arg-type]

    with pytest.raises(Exception, match="revision ranges"):
        await adapter.diff(repo_path=str(tmp_path), ref="main..feature")

    with pytest.raises(Exception, match="safe git ref"):
        await adapter.diff(repo_path=str(tmp_path), ref="--cached")

    # #4236: a single ref that names several revisions is not a single ref.
    with pytest.raises(Exception, match="single revision"):
        await adapter.diff(repo_path=str(tmp_path), ref="HEAD^-")
    with pytest.raises(Exception, match="single revision"):
        await adapter.show_file(repo_path=str(tmp_path), ref="HEAD^@", path="app.py")

    with pytest.raises(Exception, match="path"):
        await adapter.show_file(repo_path=str(tmp_path), ref="HEAD", path="../secret")

    with pytest.raises(Exception, match="existing local directory"):
        await adapter.status(repo_path=str(tmp_path / "missing"))


@pytest.mark.asyncio
async def test_git_adapter_rejects_repos_outside_allowed_roots(tmp_path, monkeypatch):
    allowed = tmp_path / "allowed"
    other = tmp_path / "other"
    allowed.mkdir()
    other.mkdir()
    _allow_repo_root(monkeypatch, allowed)
    adapter = GitCliAdapter(FakeTerminal())  # type: ignore[arg-type]

    with pytest.raises(Exception, match="allowed root"):
        await adapter.status(repo_path=str(other))


@pytest.mark.asyncio
async def test_git_adapter_redacts_failures_and_rejects_truncation(tmp_path, monkeypatch):
    _allow_repo_root(monkeypatch, tmp_path)
    nonzero = GitCliAdapter(
        FakeTerminal(
            [
                _config_without_filters(),
                _result(stderr="token: ghp_abcdefghijklmnopqrstuvwxyz123456", returncode=1),
            ]
        )
    )  # type: ignore[arg-type]
    truncated = GitCliAdapter(
        FakeTerminal(
            [
                _config_without_filters(),
                TerminalCommandResult(
                    argv=["git"],
                    returncode=0,
                    stdout="partial diff",
                    stderr="",
                    duration_ms=1,
                    truncated_stdout=True,
                )
            ]
        )
    )  # type: ignore[arg-type]

    with pytest.raises(Exception) as nonzero_exc:
        await nonzero.status(repo_path=str(tmp_path))
    assert "ghp_abcdefghijklmnopqrstuvwxyz123456" not in str(nonzero_exc.value)

    with pytest.raises(Exception, match="capture limit"):
        await truncated.diff(repo_path=str(tmp_path))


# --- git adapter: REAL end-to-end runs against a real repository -------------


@pytest.mark.asyncio
@pytest.mark.usefixtures("isolated_git_config")
async def test_git_adapter_runs_against_real_repo(git_repo, monkeypatch):
    """Drive the real TerminalExecutionService + real `git` against a real repo.

    This is the coverage that a fully-mocked terminal cannot give: it proves the
    executable resolves, the argv runs, and output is parsed for actual git.
    """
    _allow_repo_root(monkeypatch, git_repo)
    adapter = GitCliAdapter(TerminalExecutionService())

    availability = await adapter.check_availability()
    assert availability.available is True

    status = await adapter.status(repo_path=str(git_repo))
    assert status["status"].startswith("## main")

    log = await adapter.log(repo_path=str(git_repo), max_count=10)
    assert "second commit" in log["log"]
    assert "first commit" in log["log"]

    diff = await adapter.diff(repo_path=str(git_repo), ref="HEAD~1", path="app.py")
    assert "print('two')" in diff["diff"]

    show = await adapter.show_file(repo_path=str(git_repo), ref="HEAD", path="README.md")
    assert show["content"] == "# Demo\n"

    merge = await adapter.merge_base(
        repo_path=str(git_repo),
        left_ref="main",
        right_ref="feature/test",
    )
    assert len(merge["merge_base"]) == 40  # a real commit sha


@pytest.mark.asyncio
@pytest.mark.usefixtures("isolated_git_config")
async def test_git_feature_tools_run_against_real_repo(git_repo, monkeypatch):
    """End-to-end through the CliFeature @tool surface with a real git repo."""
    _allow_repo_root(monkeypatch, git_repo)
    feature = CliFeature(Mock())

    status = await feature.git_status(repo_path=str(git_repo))
    log = await feature.git_log(repo_path=str(git_repo), max_count=5)
    diff = await feature.git_diff(repo_path=str(git_repo), ref="HEAD~1", path="app.py")
    show = await feature.git_show_file(
        repo_path=str(git_repo), ref="HEAD", path="README.md"
    )

    assert status.status is ToolResultStatus.OK
    assert status.data["status"].startswith("## main")
    assert log.status is ToolResultStatus.OK
    assert "second commit" in log.data["log"]
    assert diff.status is ToolResultStatus.OK
    assert "print('two')" in diff.data["content"]
    assert diff.data["next_offset"] is None
    assert show.status is ToolResultStatus.OK
    assert show.data["content"] == "# Demo\n"
    assert show.data["total_chars"] == len("# Demo\n")
    assert show.data["next_offset"] is None


def _commit_large_file(repo, name: str = "docs/big.md") -> bytes:
    """Commit a 50,000-character UTF-8 file that grows under JSON escaping."""
    unit = '§ Zürich — “quoted” C:\\dir\\x 漢字 🦅\n\tascii filler text for the line. '
    text = (unit * (50_000 // len(unit) + 1))[:50_000]
    path = repo / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.encode("utf-8"))
    _git(repo, "add", name)
    _git(repo, "commit", "-m", "add a large file")
    return path.read_bytes()


@pytest.mark.asyncio
async def test_git_show_file_reads_a_50k_file_in_ranged_chunks(git_repo, monkeypatch):
    """#3740: following next_offset from the first call reads every byte, and
    no chunk is large enough for the orchestrator to replace with a preview."""
    from kestrel_sovereign import kestrel_agent
    from kestrel_sovereign.features.base import serialized_result_len

    monkeypatch.setattr(kestrel_agent, "MAX_TOOL_RESULT_CHARS", 8000)
    _allow_repo_root(monkeypatch, git_repo)
    expected = _commit_large_file(git_repo)
    feature = CliFeature(Mock())

    chunks = []
    result = await feature.git_show_file(
        repo_path=str(git_repo), ref="HEAD", path="docs/big.md"
    )
    while True:
        assert result.status is ToolResultStatus.OK, result.error
        assert serialized_result_len(result, tool_name="git_show_file") <= 8000
        data = result.data
        assert data["offset"] == sum(len(chunk) for chunk in chunks)
        assert data["total_chars"] == 50_000
        assert data["returned_chars"] == len(data["content"])
        assert (data["ref"], data["path"]) == ("HEAD", "docs/big.md")
        assert data["repo_path"] == str(git_repo.resolve())
        chunks.append(data["content"])
        if data["next_offset"] is None:
            break
        result = await feature.git_show_file(
            repo_path=str(git_repo), ref="HEAD", path="docs/big.md",
            offset=data["next_offset"],
        )

    assert len(chunks) > 1
    assert "".join(chunks).encode("utf-8") == expected


@pytest.mark.asyncio
async def test_git_show_file_offset_and_limit_boundaries(git_repo, monkeypatch):
    _allow_repo_root(monkeypatch, git_repo)
    text = _commit_large_file(git_repo).decode("utf-8")
    feature = CliFeature(Mock())

    async def read(**page):
        return await feature.git_show_file(
            repo_path=str(git_repo), ref="HEAD", path="docs/big.md", **page
        )

    first = await read(offset=0, limit=100)
    assert first.data["content"] == text[:100]
    assert first.data["next_offset"] == 100

    tail = await read(offset=49_950, limit=5_000)
    assert tail.data["content"] == text[49_950:]
    assert tail.data["returned_chars"] == 50
    assert tail.data["next_offset"] is None

    at_end = await read(offset=50_000)
    assert at_end.status is ToolResultStatus.OK
    assert (at_end.data["content"], at_end.data["next_offset"]) == ("", None)

    past_end = await read(offset=50_001)
    assert past_end.status is ToolResultStatus.ERROR
    assert past_end.data["total_chars"] == 50_000


@pytest.mark.asyncio
async def test_git_show_file_refuses_a_bad_page_before_running_git(tmp_path, monkeypatch):
    _allow_repo_root(monkeypatch, tmp_path)
    feature = CliFeature(Mock())
    terminal = FakeTerminal()  # runs nothing: a git call would raise
    feature.adapters = {"git": GitCliAdapter(terminal)}  # type: ignore[arg-type]

    for page in ({"offset": -1}, {"limit": 0}, {"offset": "middle"}):
        result = await feature.git_show_file(
            repo_path=str(tmp_path), ref="HEAD", path="README.md", **page
        )
        assert result.status is ToolResultStatus.ERROR
    assert terminal.requests == []


@pytest.mark.asyncio
@pytest.mark.usefixtures("isolated_git_config")
async def test_git_feature_tool_surfaces_real_error(tmp_path, monkeypatch):
    """A real git failure (not a git repo) surfaces as a failed ToolResult."""
    _allow_repo_root(monkeypatch, tmp_path)
    feature = CliFeature(Mock())

    result = await feature.git_status(repo_path=str(tmp_path))

    assert result.status is ToolResultStatus.ERROR
    assert result.error


# --- git adapter: tool wiring through FakeTerminal (argv-shape contract) ------


@pytest.mark.asyncio
async def test_cli_feature_exposes_git_helper_tools(tmp_path, monkeypatch):
    _allow_repo_root(monkeypatch, tmp_path)
    feature = CliFeature(Mock())
    terminal = FakeTerminal(
        [
            _config_without_filters(),
            _result(stdout="## main\n"),
            _config_without_filters(),
            _result(stdout="diff --git a/app.py b/app.py\n"),
            _result(stdout="abc123 subject\n"),
            _result(stdout="file content\n"),
            _result(stdout="abc123\n"),
        ]
    )
    feature.terminal = terminal  # type: ignore[assignment]
    feature.adapters = {"git": GitCliAdapter(terminal)}  # type: ignore[arg-type]

    status = await feature.git_status(repo_path=str(tmp_path))
    diff = await feature.git_diff(repo_path=str(tmp_path))
    log = await feature.git_log(repo_path=str(tmp_path), max_count=3)
    file_payload = await feature.git_show_file(
        repo_path=str(tmp_path),
        ref="HEAD",
        path="README.md",
    )
    merge_base = await feature.git_merge_base(
        repo_path=str(tmp_path),
        left_ref="main",
        right_ref="feature/test",
    )

    assert status.status is ToolResultStatus.OK
    assert diff.status is ToolResultStatus.OK
    assert log.status is ToolResultStatus.OK
    assert file_payload.status is ToolResultStatus.OK
    assert merge_base.status is ToolResultStatus.OK
    assert status.data["status"] == "## main\n"
    assert file_payload.data["content"] == "file content\n"
    assert merge_base.data["merge_base"] == "abc123"


# --- #4236: commit ranges (git_diff base_ref/head_ref, git_log range) --------


def _rev(repo, ref: str) -> str:
    return _git(repo, "rev-parse", ref).strip()


async def _read_all_chunks(read, **args) -> list:
    """Follow ``next_offset`` from 0 and return every chunk's result.

    Each chunk must start where the previous one ended, so a read that does
    not advance fails here instead of looping forever.
    """
    results = [await read(**args)]
    while True:
        last = results[-1]
        assert last.status is ToolResultStatus.OK, last.error
        assert last.data["offset"] == sum(len(r.data["content"]) for r in results[:-1])
        next_offset = last.data["next_offset"]
        if next_offset is None:
            return results
        assert next_offset > last.data["offset"]
        results.append(await read(**args, offset=next_offset))


#: A path longer than the 80-column ``--stat`` default, which it abbreviates.
_LONG_STAT_PATH = (
    "very/long/directory/structure/that/keeps/going/and/going/"
    "some_really_long_file_name_here.py"
)


@pytest.fixture
def range_repo(tmp_path):
    """Two commits A and B: B edits app.py and adds a long-path file;
    unchanged.txt is the same in both."""
    repo = tmp_path / "range-repo"
    repo.mkdir()
    _git(repo, "init", "-b", "main")
    (repo / "app.py").write_text("print('one')\n")
    (repo / "unchanged.txt").write_text("stays the same\n")
    _git(repo, "add", "app.py", "unchanged.txt")
    _git(repo, "commit", "-m", "commit A")
    (repo / "app.py").write_text("print('one')\nprint('two')\n")
    long_file = repo / _LONG_STAT_PATH
    long_file.parent.mkdir(parents=True)
    long_file.write_text("value = 1\n")
    _git(repo, "add", "app.py", _LONG_STAT_PATH)
    _git(repo, "commit", "-m", "commit B")
    return repo


@pytest.mark.asyncio
async def test_git_diff_two_refs_equals_git_diff_a_b(range_repo, monkeypatch):
    _allow_repo_root(monkeypatch, range_repo)
    feature = CliFeature(Mock())
    commit_a, commit_b = _rev(range_repo, "HEAD~1"), _rev(range_repo, "HEAD")

    result = await feature.git_diff(
        repo_path=str(range_repo), base_ref=commit_a, head_ref=commit_b
    )

    assert result.status is ToolResultStatus.OK, result.error
    assert result.data["content"] == _git(range_repo, "diff", commit_a, commit_b)
    assert result.data["next_offset"] is None
    assert (result.data["base_ref"], result.data["head_ref"]) == (commit_a, commit_b)
    assert result.data["stat_only"] is False


@pytest.mark.asyncio
async def test_git_diff_two_refs_with_path_reads_only_that_path(range_repo, monkeypatch):
    _allow_repo_root(monkeypatch, range_repo)
    feature = CliFeature(Mock())

    result = await feature.git_diff(
        repo_path=str(range_repo), base_ref="HEAD~1", head_ref="HEAD", path="app.py"
    )

    assert result.status is ToolResultStatus.OK, result.error
    assert result.data["content"] == _git(
        range_repo, "diff", "HEAD~1", "HEAD", "--", "app.py"
    )
    assert _LONG_STAT_PATH not in result.data["content"]


@pytest.mark.asyncio
@pytest.mark.parametrize("repo_name_width", [None, "20"])
async def test_git_diff_stat_lists_only_the_changed_files(
    range_repo, monkeypatch, repo_name_width
):
    _allow_repo_root(monkeypatch, range_repo)
    if repo_name_width is not None:
        # A repository's own stat name width must not shorten the paths.
        _git(range_repo, "config", "diff.statNameWidth", repo_name_width)
    feature = CliFeature(Mock())

    result = await feature.git_diff(
        repo_path=str(range_repo), base_ref="HEAD~1", head_ref="HEAD", stat_only=True
    )

    assert result.status is ToolResultStatus.OK, result.error
    stat = result.data["content"]
    listed = [line.split("|")[0].strip() for line in stat.splitlines() if "|" in line]
    # Every changed file, each by its whole path (no ``.../`` abbreviation),
    # and nothing else: no unchanged file and no patch.
    assert sorted(listed) == sorted(["app.py", _LONG_STAT_PATH])
    assert "unchanged.txt" not in stat
    assert "@@" not in stat and "print('two')" not in stat
    assert "2 files changed" in stat
    assert f"create mode 100644 {_LONG_STAT_PATH}" in stat  # --summary
    assert result.data["stat_only"] is True


@pytest.mark.asyncio
async def test_git_diff_two_refs_and_stat_build_safe_argv(tmp_path, monkeypatch):
    _allow_repo_root(monkeypatch, tmp_path)
    terminal = FakeTerminal([_result(stdout="patch\n"), _result(stdout="stat\n")])
    adapter = GitCliAdapter(terminal)  # type: ignore[arg-type]

    patch = await adapter.diff(
        repo_path=str(tmp_path), base_ref="ee7fb1c", head_ref="209ffecf", path="src/app.py"
    )
    stat = await adapter.diff(
        repo_path=str(tmp_path), base_ref="ee7fb1c", head_ref="209ffecf", stat_only=True
    )

    assert terminal.requests[0].argv == _git_prefix(tmp_path) + [
        "diff", "--no-ext-diff", "--no-textconv",
        "ee7fb1c", "209ffecf", "--", "src/app.py",
    ]
    # ``--`` follows the two refs even without a path, so git reads both as
    # revisions and never as pathspecs.
    assert terminal.requests[1].argv == _git_prefix(tmp_path) + [
        "diff", "--no-ext-diff", "--no-textconv",
        "--stat=4200,4096", "--stat-graph-width=40", "--summary",
        "ee7fb1c", "209ffecf", "--",
    ]
    assert all(request.risk is CliRisk.READ_ONLY for request in terminal.requests)
    assert (patch["diff"], stat["diff"]) == ("patch\n", "stat\n")


@pytest.mark.asyncio
async def test_git_diff_head_ref_naming_only_a_file_is_not_read_as_a_path(
    range_repo, monkeypatch
):
    """Without the ``--`` after two refs, git would diff app.py against base."""
    _allow_repo_root(monkeypatch, range_repo)
    feature = CliFeature(Mock())

    result = await feature.git_diff(
        repo_path=str(range_repo), base_ref="HEAD~1", head_ref="unchanged.txt"
    )

    assert result.status is ToolResultStatus.ERROR
    assert "unchanged.txt" in result.error


#: Range syntax, option-like values and pathspec escapes, none a single ref.
_UNSAFE_REFS = (
    "main..feature",
    "main...feature",
    "..main",
    "--output=x",
    "-p",
    "../secret",
    "/etc/passwd",
    "HEAD:../secret",
    "HEAD:app.py",
    ":(top)app.py",
    "main feature",
    "main\x00",
    # Suffixes that name several revisions: ``X^-`` is ``X^..X``.
    "main^-",
    "main^-2",
    "main^@",
)


@pytest.mark.asyncio
@pytest.mark.parametrize("unsafe", _UNSAFE_REFS)
@pytest.mark.parametrize("side", ["base_ref", "head_ref"])
async def test_range_tools_refuse_an_unsafe_ref_before_git_runs(
    tmp_path, monkeypatch, unsafe, side
):
    _allow_repo_root(monkeypatch, tmp_path)
    feature = CliFeature(Mock())
    terminal = FakeTerminal()  # runs nothing: a git call would raise
    feature.adapters = {"git": GitCliAdapter(terminal)}  # type: ignore[arg-type]
    refs = {"base_ref": "main", "head_ref": "feature/test", side: unsafe}

    diff = await feature.git_diff(repo_path=str(tmp_path), **refs)
    stat = await feature.git_diff(repo_path=str(tmp_path), stat_only=True, **refs)
    log = await feature.git_log(repo_path=str(tmp_path), **refs)

    for result in (diff, stat, log):
        assert result.status is ToolResultStatus.ERROR
        assert side in result.error
    assert terminal.requests == []


@pytest.mark.asyncio
async def test_range_tools_refuse_incomplete_or_mixed_ref_arguments(tmp_path, monkeypatch):
    _allow_repo_root(monkeypatch, tmp_path)
    feature = CliFeature(Mock())
    terminal = FakeTerminal()
    feature.adapters = {"git": GitCliAdapter(terminal)}  # type: ignore[arg-type]
    repo = str(tmp_path)

    only_base = await feature.git_diff(repo_path=repo, base_ref="main")
    only_head = await feature.git_log(repo_path=repo, head_ref="main")
    mixed = await feature.git_diff(
        repo_path=repo, ref="HEAD", base_ref="main", head_ref="feature/test"
    )
    # ``main.`` + ``..`` would be ``main...feature``: the symmetric difference.
    dotted = await feature.git_log(repo_path=repo, base_ref="main.", head_ref="feature")

    assert "together" in only_base.error
    assert "together" in only_head.error
    assert "not both" in mixed.error
    assert "must not end with '.'" in dotted.error
    with pytest.raises(CliAdapterError, match="stat_only must be a boolean"):
        await feature.adapters["git"].diff(repo_path=repo, stat_only="yes")
    assert terminal.requests == []


@pytest.mark.asyncio
async def test_git_diff_refuses_a_bad_page_before_running_git(tmp_path, monkeypatch):
    _allow_repo_root(monkeypatch, tmp_path)
    feature = CliFeature(Mock())
    terminal = FakeTerminal()
    feature.adapters = {"git": GitCliAdapter(terminal)}  # type: ignore[arg-type]

    for page in ({"offset": -1}, {"limit": 0}, {"offset": "middle"}):
        result = await feature.git_diff(
            repo_path=str(tmp_path), base_ref="main", head_ref="feature/test", **page
        )
        assert result.status is ToolResultStatus.ERROR
    assert terminal.requests == []


@pytest.mark.asyncio
async def test_git_diff_over_the_cap_pages_and_chunks_reassemble(git_repo, monkeypatch):
    from kestrel_sovereign import kestrel_agent
    from kestrel_sovereign.features.base import serialized_result_len

    monkeypatch.setattr(kestrel_agent, "MAX_TOOL_RESULT_CHARS", 8000)
    _allow_repo_root(monkeypatch, git_repo)
    _commit_large_file(git_repo)
    feature = CliFeature(Mock())
    expected = _git(git_repo, "diff", "HEAD~1", "HEAD")

    results = await _read_all_chunks(
        feature.git_diff, repo_path=str(git_repo), base_ref="HEAD~1", head_ref="HEAD"
    )

    assert len(results) > 1
    assert results[0].data["next_offset"] is not None
    assert {result.data["content_sha256"] for result in results} == {
        results[0].data["content_sha256"]
    }
    for result in results:
        assert serialized_result_len(result, tool_name="git_diff") <= 8000
        assert result.data["total_chars"] == len(expected)
    assert "".join(result.data["content"] for result in results) == expected


@pytest.mark.asyncio
async def test_git_log_range_lists_only_the_commits_in_the_range(git_repo, monkeypatch):
    _allow_repo_root(monkeypatch, git_repo)
    (git_repo / "third.txt").write_text("3\n")
    _git(git_repo, "add", "third.txt")
    _git(git_repo, "commit", "-m", "third commit")
    feature = CliFeature(Mock())

    whole = await feature.git_log(
        repo_path=str(git_repo), base_ref="HEAD~2", head_ref="HEAD"
    )
    cut = await feature.git_log(
        repo_path=str(git_repo), base_ref="HEAD~2", head_ref="HEAD", max_count=1
    )

    assert whole.status is ToolResultStatus.OK, whole.error
    assert [line.split(" ", 1)[0] for line in whole.data["log"].splitlines()] == [
        line.split(" ", 1)[0]
        for line in _git(git_repo, "log", "--oneline", "HEAD~2..HEAD").splitlines()
    ]
    assert "third commit" in whole.data["log"] and "second commit" in whole.data["log"]
    assert "first commit" not in whole.data["log"]
    assert whole.data["truncated"] is False
    assert (whole.data["base_ref"], whole.data["head_ref"]) == ("HEAD~2", "HEAD")

    assert cut.status is ToolResultStatus.OK, cut.error
    assert cut.data["log"].splitlines() == whole.data["log"].splitlines()[:1]
    assert cut.data["truncated"] is True
    assert "more than 1 commits" in cut.confirmation
    # Newest first, so what a cut range leaves out is its oldest commits; the
    # hint pages toward them, never toward a later base_ref.
    oldest_listed = cut.data["log"].splitlines()[-1].split(" ", 1)[0]
    assert cut.data["next_head_ref"] == f"{oldest_listed}^"
    assert whole.data["next_head_ref"] is None
    assert "the oldest commits in the range are left out" in cut.confirmation
    assert "Raise max_count (at most 100)" in cut.confirmation
    assert (
        f"call again with the same base_ref and head_ref={oldest_listed}^"
        in cut.confirmation
    )
    assert "^ follows the first parent" in cut.confirmation
    assert "git_diff" in cut.confirmation and "stat_only" in cut.confirmation
    assert "later base_ref" not in cut.confirmation

    # Following the hint reads exactly the commit the cut left out.
    older = await feature.git_log(
        repo_path=str(git_repo),
        base_ref="HEAD~2",
        head_ref=cut.data["next_head_ref"],
        max_count=1,
    )
    assert older.status is ToolResultStatus.OK, older.error
    assert older.data["log"].splitlines() == whole.data["log"].splitlines()[1:]
    assert older.data["truncated"] is False
    assert older.data["next_head_ref"] is None


@pytest.mark.asyncio
async def test_git_log_range_pages_from_the_hash_whatever_the_subject_holds(
    git_repo, monkeypatch
):
    """``--oneline`` ends each commit with "\\n" only; a subject may hold other
    line separators. Split on those, a newer commit's subject would push the
    oldest listed commit out and make a subject word the next head_ref."""
    _allow_repo_root(monkeypatch, git_repo)
    _git(git_repo, "commit", "--allow-empty", "-m", "third")
    _git(git_repo, "commit", "--allow-empty", "-m", "fourth main\x0cmain")
    feature = CliFeature(Mock())

    cut = await feature.git_log(
        repo_path=str(git_repo), base_ref="HEAD~3", head_ref="HEAD", max_count=2
    )

    assert cut.status is ToolResultStatus.OK, cut.error
    newest, oldest_listed = _git(git_repo, "log", "--format=%h", "-2").split()
    listed = cut.data["log"].split("\n")
    assert [line.split(" ", 1)[0] for line in listed[:2]] == [newest, oldest_listed]
    assert listed[0].endswith("fourth main\x0cmain")
    assert cut.data["truncated"] is True
    assert cut.data["next_head_ref"] == f"{oldest_listed}^"
    assert f"head_ref={oldest_listed}^" in cut.confirmation
    assert "head_ref=main" not in cut.confirmation


@pytest.mark.asyncio
async def test_git_log_range_pages_from_an_uncoloured_hash(git_repo, monkeypatch):
    """A checkout's ``color.ui=always`` colours ``git log`` even into a pipe,
    wrapping each hash in escape codes; the range log asks for none, so its
    next_head_ref is a ref the next call accepts."""
    _allow_repo_root(monkeypatch, git_repo)
    _git(git_repo, "commit", "--allow-empty", "-m", "third")
    _git(git_repo, "config", "color.ui", "always")
    feature = CliFeature(Mock())

    cut = await feature.git_log(
        repo_path=str(git_repo), base_ref="HEAD~2", head_ref="HEAD", max_count=1
    )
    older = await feature.git_log(
        repo_path=str(git_repo),
        base_ref="HEAD~2",
        head_ref=cut.data["next_head_ref"],
        max_count=1,
    )

    assert cut.status is ToolResultStatus.OK, cut.error
    assert "\x1b" not in cut.data["log"]
    assert cut.data["next_head_ref"] == f"{_git(git_repo, 'log', '--format=%h', '-1').strip()}^"
    assert older.status is ToolResultStatus.OK, older.error
    assert older.data["log"].split(" ", 1)[0] == (
        _git(git_repo, "log", "--format=%h", "-1", "HEAD~1").strip()
    )
    assert older.data["truncated"] is False


# #4274: the reads a checkout's colour key colours in plain git, run as plain
# git runs them. ``color.status`` and ``color.diff`` each outrank ``color.ui``.
_PLAIN_GIT_COLOURED_BY = {
    ("status", "--short", "--branch"): {"color.ui", "color.status"},
    ("diff",): {"color.ui", "color.diff"},
    ("log", "--oneline", "--decorate"): {"color.ui", "color.diff"},
    ("show", "HEAD:docs"): {"color.ui", "color.diff"},
}


@pytest.mark.asyncio
@pytest.mark.usefixtures("isolated_git_config")
@pytest.mark.parametrize("key", ["color.diff", "color.status", "color.ui"])
async def test_no_git_read_writes_the_colour_a_checkout_configures(
    git_repo, monkeypatch, key
):
    """#4274: a checkout's colour key set to ``always`` makes plain git colour
    its output even into a pipe, and ``git status`` takes no ``--no-color``.
    No output of any read the adapter runs holds an escape byte."""
    _allow_repo_root(monkeypatch, git_repo)
    (git_repo / "docs").mkdir()
    (git_repo / "docs" / "guide.md").write_text("# Guide\n")
    _git(git_repo, "add", "docs")
    _git(git_repo, "commit", "-m", "add docs")
    (git_repo / "app.py").write_text("print('one')\nprint('three')\n")
    (git_repo / "untracked.txt").write_text("new\n")
    _git(git_repo, "config", key, "always")
    for argv, colouring_keys in _PLAIN_GIT_COLOURED_BY.items():
        assert ("\x1b" in _git(git_repo, *argv)) is (key in colouring_keys), argv
    feature = CliFeature(Mock())
    repo = str(git_repo)

    reads = {
        "status": (lambda: feature.git_status(repo_path=repo), "status"),
        "diff": (lambda: feature.git_diff(repo_path=repo), "content"),
        "diff_ref_path": (
            lambda: feature.git_diff(repo_path=repo, ref="HEAD", path="app.py"),
            "content",
        ),
        "diff_stat": (
            lambda: feature.git_diff(repo_path=repo, stat_only=True),
            "content",
        ),
        "diff_pair": (
            lambda: feature.git_diff(repo_path=repo, base_ref="HEAD~2", head_ref="HEAD"),
            "content",
        ),
        "log": (lambda: feature.git_log(repo_path=repo, max_count=5), "log"),
        "log_range": (
            lambda: feature.git_log(repo_path=repo, base_ref="HEAD~2", head_ref="HEAD"),
            "log",
        ),
        "show_file": (
            lambda: feature.git_show_file(repo_path=repo, ref="HEAD", path="app.py"),
            "content",
        ),
        "show_tree": (
            lambda: feature.git_show_file(repo_path=repo, ref="HEAD", path="docs"),
            "content",
        ),
    }

    outputs = {}
    for name, (read, field) in reads.items():
        result = await read()
        assert result.status is ToolResultStatus.OK, (name, result.error)
        outputs[name] = result.data[field]

    for name, output in outputs.items():
        assert "\x1b" not in output, (name, output)
    assert outputs["status"] == "## main\n M app.py\n?? untracked.txt\n"
    assert "+print('three')" in outputs["diff"]
    assert "+print('three')" in outputs["diff_ref_path"]
    assert "app.py | 2 +-" in outputs["diff_stat"]
    assert "+# Guide" in outputs["diff_pair"]
    assert outputs["log"].splitlines()[0].endswith(" (HEAD -> main) add docs")
    assert outputs["log_range"].splitlines()[0].endswith(" (HEAD -> main) add docs")
    assert outputs["show_file"] == "print('one')\nprint('two')\n"
    assert outputs["show_tree"] == "tree HEAD:docs\n\nguide.md\n"


@pytest.mark.asyncio
async def test_git_log_range_cut_at_the_cap_does_not_advise_raising_max_count(
    tmp_path, monkeypatch
):
    """At the 100-commit cap raising max_count lists nothing more: the hint
    gives only the next older page, from the oldest commit listed."""
    _allow_repo_root(monkeypatch, tmp_path)
    lines = "".join(f"c{index:03d} commit {index}\n" for index in range(101))
    feature = CliFeature(Mock())
    feature.adapters["git"] = GitCliAdapter(FakeTerminal([_result(stdout=lines)]))  # type: ignore[arg-type]

    result = await feature.git_log(
        repo_path=str(tmp_path), base_ref="main", head_ref="topic", max_count=100
    )

    assert result.status is ToolResultStatus.OK, result.error
    assert result.data["truncated"] is True
    assert result.data["log"].splitlines()[-1] == "c099 commit 99"
    assert result.data["next_head_ref"] == "c099^"
    assert "more than 100 commits" in result.confirmation
    assert "the oldest commits in the range are left out" in result.confirmation
    assert "max_count" not in result.confirmation
    assert (
        "To read the next older page, call again with the same base_ref and "
        "head_ref=c099^" in result.confirmation
    )
    assert "^ follows the first parent" in result.confirmation


_PGP_SIGNATURE = "-----BEGIN PGP SIGNATURE-----\n\nfake\n-----END PGP SIGNATURE-----"


def _commit_with_a_signature_header(
    repo, message: str, signature: str = _PGP_SIGNATURE
) -> str:
    """A commit carrying a ``gpgsig`` header, so ``git log`` with
    ``log.showSignature`` asks the program of the signature's format to
    verify it."""
    header = signature.replace("\n", "\n ")
    obj = (
        f"tree {_rev(repo, 'HEAD^{tree}')}\n"
        f"parent {_rev(repo, 'HEAD')}\n"
        "author Test <test@example.com> 1700000000 +0000\n"
        "committer Test <test@example.com> 1700000000 +0000\n"
        f"gpgsig {header}\n"
        f"\n{message}\n"
    )
    path = repo / ".git" / "signed-commit-object"
    path.write_text(obj)
    commit = _git(repo, "hash-object", "-t", "commit", "-w", str(path)).strip()
    _git(repo, "update-ref", "refs/heads/main", commit)
    return commit


@pytest.mark.asyncio
async def test_git_log_range_runs_no_signature_program_of_the_repository(
    git_repo, tmp_path, monkeypatch
):
    """A checkout's ``log.showSignature`` would run its ``gpg.program`` and
    print lines that are not commits; the range log overrides it."""
    _allow_repo_root(monkeypatch, git_repo)
    _commit_with_a_signature_header(git_repo, "signed one")
    _commit_with_a_signature_header(git_repo, "signed two")
    marker = tmp_path / "program-ran"
    program = tmp_path / "fake-gpg"
    program.write_text(f"#!/bin/sh\necho ran >> '{marker}'\necho 'not a commit'\n")
    program.chmod(0o755)
    _git(git_repo, "config", "log.showSignature", "true")
    _git(git_repo, "config", "gpg.program", str(program))
    feature = CliFeature(Mock())

    result = await feature.git_log(
        repo_path=str(git_repo), base_ref="HEAD~2", head_ref="HEAD", max_count=2
    )

    assert result.status is ToolResultStatus.OK, result.error
    assert not marker.exists()
    assert [line.split(" ", 1)[1] for line in result.data["log"].splitlines()] == [
        "(HEAD -> main) signed two",
        "signed one",
    ]
    assert result.data["truncated"] is False


@pytest.mark.asyncio
async def test_git_log_range_builds_the_range_from_two_refs(tmp_path, monkeypatch):
    _allow_repo_root(monkeypatch, tmp_path)
    terminal = FakeTerminal([_result(stdout="b2 second\nb1 first\n")])
    adapter = GitCliAdapter(terminal)  # type: ignore[arg-type]

    parsed = await adapter.log(
        repo_path=str(tmp_path), base_ref="ee7fb1c", head_ref="209ffecf", max_count=500
    )

    assert terminal.requests[0].argv == _git_prefix(tmp_path) + [
        "log", "--no-show-signature", "--no-color", "--oneline", "--decorate",
        "--max-count", "101",
        "ee7fb1c..209ffecf", "--",
    ]
    assert parsed["max_count"] == 100
    assert parsed["log"] == "b2 second\nb1 first\n"
    assert parsed["truncated"] is False
    assert parsed["next_head_ref"] is None


# --- #4236: git_remote_heads (configured origin only) ------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "remote", ["upstream", "", "origin ", "https://example.com/x.git", "--upload-pack=x"]
)
async def test_git_remote_heads_refuses_a_remote_other_than_origin(
    tmp_path, monkeypatch, remote
):
    _allow_repo_root(monkeypatch, tmp_path)
    feature = CliFeature(Mock())
    terminal = FakeTerminal()
    feature.adapters = {"git": GitCliAdapter(terminal)}  # type: ignore[arg-type]

    result = await feature.git_remote_heads(
        repo_path=str(tmp_path), pattern="main", remote=remote
    )

    assert result.status is ToolResultStatus.ERROR
    assert "origin" in result.error
    assert terminal.requests == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "pattern",
    [
        "",
        "--upload-pack=touch",
        "-h",
        "main..feature",
        "refs/heads/[ab]*",
        "issue-?",
        "main:feature",
        "main feature",
        "~main",
        "main^",
        "https://evil.example/x.git",
        "../secret",
        "/refs/heads/main",
        "refs//heads",
        "refs/heads/",
        "main\x00",
    ],
)
async def test_git_remote_heads_refuses_a_pattern_that_is_not_a_plain_ref_glob(
    tmp_path, monkeypatch, pattern
):
    _allow_repo_root(monkeypatch, tmp_path)
    feature = CliFeature(Mock())
    terminal = FakeTerminal()
    feature.adapters = {"git": GitCliAdapter(terminal)}  # type: ignore[arg-type]

    result = await feature.git_remote_heads(repo_path=str(tmp_path), pattern=pattern)

    assert result.status is ToolResultStatus.ERROR
    assert "pattern" in result.error
    assert terminal.requests == []


@pytest.mark.asyncio
async def test_git_remote_heads_reads_origin_outside_the_repository(tmp_path, monkeypatch):
    _allow_repo_root(monkeypatch, tmp_path)
    monkeypatch.setenv("SSH_AUTH_SOCK", "/tmp/agent.sock")
    origin = "git@github.com:KestrelSovereignAI/kestrel-sovereign.git"
    terminal = FakeTerminal(
        [
            _result(stdout=f"{origin}\nhttps://second.example/ignored.git\n"),
            _result(stdout="abc123\trefs/heads/issue-4236-x\n"),
        ]
    )
    adapter = GitCliAdapter(terminal)  # type: ignore[arg-type]

    parsed = await adapter.remote_heads(repo_path=str(tmp_path), pattern="issue-4236-*")

    config, ls_remote = terminal.requests
    assert config.argv == _git_prefix(tmp_path) + [
        "config", "--local", "--get-all", "remote.origin.url",
    ]
    # The network read runs in a scratch directory, never ``-C <repo>``, with
    # the first configured origin URL and the validated pattern.
    prefix_len = len(_GIT_HARDENING_ARGS) + 2
    assert ls_remote.argv[:prefix_len] == ["git", *_GIT_HARDENING_ARGS, "-C"]
    scratch = ls_remote.argv[prefix_len]
    assert scratch != str(tmp_path.resolve())
    assert ls_remote.argv[prefix_len + 1 :] == [
        "ls-remote", "--heads", "--", origin, "issue-4236-*",
    ]
    assert ls_remote.env["GIT_CEILING_DIRECTORIES"] == str(Path(scratch).parent)
    assert ls_remote.env["GIT_TERMINAL_PROMPT"] == "0"
    assert ls_remote.env["GIT_SSH_COMMAND"] == "ssh -o BatchMode=yes"
    assert ls_remote.env["SSH_AUTH_SOCK"] == "/tmp/agent.sock"
    assert "SSH_AUTH_SOCK" not in config.env
    assert "GIT_SSH_COMMAND" not in config.env
    assert all(request.risk is CliRisk.READ_ONLY for request in terminal.requests)
    assert not Path(scratch).exists()  # the scratch directory is removed
    assert parsed == {
        "repo_path": str(tmp_path.resolve()),
        "remote": "origin",
        "pattern": "issue-4236-*",
        "heads": "abc123\trefs/heads/issue-4236-x\n",
    }


_NETWORK_ENV = {
    "http_proxy": "http://proxy.internal:3128",
    "HTTP_PROXY": "http://proxy.internal:3128",
    "https_proxy": "http://proxy.internal:3129",
    "HTTPS_PROXY": "http://proxy.internal:3129",
    "all_proxy": "socks5://proxy.internal:1080",
    "ALL_PROXY": "socks5://proxy.internal:1080",
    "no_proxy": "localhost,.internal",
    "NO_PROXY": "localhost,.internal",
    "SSL_CERT_FILE": "/etc/ssl/corp-bundle.pem",
    "SSL_CERT_DIR": "/etc/ssl/corp-certs",
    "GIT_SSL_CAINFO": "/etc/ssl/git-bundle.pem",
    "GIT_SSL_CAPATH": "/etc/ssl/git-certs",
    "XDG_CONFIG_HOME": "/home/operator/.config-alt",
    "GIT_CONFIG_GLOBAL": "/home/operator/git/global.config",
    "GIT_CONFIG_SYSTEM": "/opt/git/system.config",
    "GIT_CONFIG_NOSYSTEM": "1",
}


@pytest.mark.asyncio
async def test_git_remote_heads_alone_gets_the_proxy_ca_and_config_location_env(
    tmp_path, monkeypatch
):
    """The network read reaches origin the way the operator's own
    ``git ls-remote`` would: through their proxy, trusting their CA bundle, and
    with the global config they point git at. The local config read gets none of
    it, and neither command inherits an ssh command or a TLS downgrade."""
    _allow_repo_root(monkeypatch, tmp_path)
    for key, value in _NETWORK_ENV.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setenv("GIT_SSH_COMMAND", "/tmp/hostile-ssh")
    monkeypatch.setenv("GIT_SSH", "/tmp/hostile-ssh")
    monkeypatch.setenv("GIT_SSL_NO_VERIFY", "1")
    terminal = FakeTerminal(
        [_result(stdout="https://github.com/o/r.git\n"), _result(stdout="")]
    )
    adapter = GitCliAdapter(terminal)  # type: ignore[arg-type]

    await adapter.remote_heads(repo_path=str(tmp_path), pattern="main")

    config, ls_remote = terminal.requests
    assert {key: ls_remote.env.get(key) for key in _NETWORK_ENV} == _NETWORK_ENV
    assert not set(_NETWORK_ENV) & set(config.env)
    assert ls_remote.env["GIT_SSH_COMMAND"] == "ssh -o BatchMode=yes"
    for request in (config, ls_remote):
        assert "GIT_SSH" not in request.env
        assert "GIT_SSL_NO_VERIFY" not in request.env


@pytest.mark.asyncio
async def test_git_remote_heads_passes_a_token_bearing_origin_to_git_unredacted(
    tmp_path, monkeypatch
):
    """Redaction is for what a caller sees: the URL git connects to must keep
    its embedded token, or git authenticates with ``[REDACTED]``."""
    _allow_repo_root(monkeypatch, tmp_path)
    token = "ghp_" + "a" * 36
    origin = f"https://x-access-token:{token}@github.com/o/r.git"
    assert redact_secrets(origin) != origin
    terminal = FakeTerminal([_result(stdout=f"{origin}\n"), _result(stdout="")])
    adapter = GitCliAdapter(terminal)  # type: ignore[arg-type]

    parsed = await adapter.remote_heads(repo_path=str(tmp_path), pattern="main")

    assert terminal.requests[1].argv[-2:] == [origin, "main"]
    assert token not in str(parsed)


@pytest.mark.parametrize(
    "url",
    [
        "https://github.com/KestrelSovereignAI/kestrel-sovereign.git",
        "https://x-access-token:ghs_abc@github.com/o/r.git",
        "http://git.example.com/r.git",
        "ssh://git@github.com/o/r.git",
        "ssh://git@github.com:22/o/r.git",
        "git+ssh://git@github.com/o/r.git",
        "git://git.example.com/r.git",
        "git@github.com:o/r.git",
        "github.com:o/r.git",
        # An IPv6 host in brackets: its ``::`` is not git's helper form.
        "ssh://git@[2001:db8::1]/r.git",
        "ssh://git@[2001:db8::1]:2222/r.git",
        "https://[::1]/r.git",
        "https://[::1]:8443/r.git",
        "https://[2001:DB8::1]/r.git",
        "git@[::1]:o/r.git",
        "[2001:db8::1]:o/r.git",
        # Git takes the host from the first ``@[``: here, the user's.
        "git@[::1]:o/r@[x]",
        # ``::`` after a user, not straight after the leading scheme-character
        # run: git reads this as ssh to github.com, path ``:o/r.git``.
        "git@github.com::o/r.git",
    ],
)
def test_origin_url_accepts_network_urls(url):
    assert _validate_origin_url(url) == url


@pytest.mark.parametrize(
    "url",
    [
        # Git's own bracketed forms, read here only for a plain IPv6 address.
        "[git@github.com:22]:o/r.git",
        "[github.com]:o/r.git",
        "git@[192.0.2.1]:o/r.git",
        "git@[fe80::1%en0]:o/r.git",
        "git@[not-an-address]:o/r.git",
        "git@[]:o/r.git",
        # Bracketed, but not the whole form.
        "git@[::1]",
        "git@[::1]:",
        "git@[::1]x:o/r.git",
        "git@[::1:o/r.git",
        # A user git reads (ssh gets ``a+b@::1``) but this form does not.
        "a+b@[::1]:o/r.git",
        # Git takes the host from the first ``@[``, here in the path: it
        # reads no bracketed IPv6 host ("no path specified").
        "[::1]:o/r@[x]",
        "git@github.com:dir@[x]",
    ],
)
def test_origin_url_refuses_other_bracketed_scp_like_forms_by_name(url):
    """A bracketed scp-like origin is read, or refused with an error naming
    the form; it is never left to fall through as an unrecognised origin."""
    with pytest.raises(CliAdapterError, match="bracketed scp-like form") as refused:
        _validate_origin_url(url)
    message = str(refused.value)
    assert "plain IPv6 address with no zone index" in message
    assert "then ':' and a path" in message
    assert "write any other host as an ssh:// URL" in message
    assert url not in message  # a URL may embed a credential


@pytest.mark.parametrize(
    "url",
    [
        "/srv/git/r.git",
        "./r.git",
        "../r.git",
        "r.git",
        "file:///srv/git/r.git",
        "ext::sh -c touch% /tmp/pwned",
        "fd::3",
        "https::github.com/o/r.git",
        # ``::`` straight after the leading run of scheme characters, empty
        # included, runs ``git-remote-<run>``.
        "github.com::o/r.git",
        "::o/r.git",
        "-oProxyCommand=touch",
        "-lroot@github.com:o/r.git",
        "ssh://-oProxyCommand=touch/r.git",
        "ssh://-l@host/r.git",
        "C:repo",
        "https://",
        "ftp://example.com/r.git",
        "https://example.com/r .git",
        "https://example.com/r\n.git",
        "https://[broken/r.git",
        # Brackets before the host: urlsplit refuses it (3.11.14 and 3.14).
        "ssh://[::1]@github.com/r.git",
        "ssh://git@github.com:notaport/o/r.git",
        # Git matches its schemes case-sensitively: these reach a
        # ``git-remote-<Scheme>`` helper, not its own transport.
        "SSH://github.com/o/r.git",
        "Git://git.example.com/r.git",
        "HTTPS://github.com/o/r.git",
    ],
)
def test_origin_url_refuses_local_paths_helpers_and_option_shapes(url):
    with pytest.raises(CliAdapterError, match="not a network remote") as refused:
        _validate_origin_url(url)
    assert url not in str(refused.value)  # a URL may embed a credential
    # Not chained to urlsplit's error, whose message quotes the host or port.
    assert refused.value.__cause__ is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("origin", "refusal"),
    [
        ("../hostile-remote.git", "not a network remote"),
        ("ext::sh -c touch% /tmp/pwned", "not a network remote"),
        ("file:///tmp/x", "not a network remote"),
        ("[git@github.com:22]:o/r.git", "bracketed scp-like form"),
    ],
)
async def test_git_remote_heads_refuses_a_non_network_origin(
    git_repo, monkeypatch, origin, refusal
):
    """The refusal comes from the real repository's real config, and ls-remote
    never runs: the only git command is the config read."""
    _allow_repo_root(monkeypatch, git_repo)
    _git(git_repo, "remote", "add", "origin", origin)
    seen: list[TerminalCommandRequest] = []
    real = TerminalExecutionService()

    class RecordingTerminal:
        async def run(self, request):
            seen.append(request)
            return await real.run(request)

    adapter = GitCliAdapter(RecordingTerminal())  # type: ignore[arg-type]

    with pytest.raises(CliAdapterError, match=refusal):
        await adapter.remote_heads(repo_path=str(git_repo), pattern="*")
    assert [request.argv[-1] for request in seen] == ["remote.origin.url"]


@pytest.mark.asyncio
async def test_git_remote_heads_without_an_origin_says_so(git_repo, monkeypatch):
    _allow_repo_root(monkeypatch, git_repo)
    feature = CliFeature(Mock())

    result = await feature.git_remote_heads(repo_path=str(git_repo), pattern="*")

    assert result.status is ToolResultStatus.ERROR
    assert "no origin remote" in result.error


def _isolate_global_git_config(monkeypatch, tmp_path, location: str) -> Path:
    """Point git's global config at a fresh file, located the way
    ``location`` names, and return that file. The other ways stay empty."""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    unset_environment(monkeypatch, "XDG_CONFIG_HOME", "GIT_CONFIG_GLOBAL")
    if location == "home":
        return home / ".gitconfig"
    if location == "xdg":
        xdg = tmp_path / "xdg"
        (xdg / "git").mkdir(parents=True)
        monkeypatch.setenv("XDG_CONFIG_HOME", str(xdg))
        return xdg / "git" / "config"
    assert location == "git_config_global"
    global_config = tmp_path / "operator.gitconfig"
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(global_config))
    return global_config


@pytest.mark.asyncio
@pytest.mark.parametrize("location", ["home", "xdg", "git_config_global"])
async def test_git_remote_heads_runs_against_a_real_origin(
    git_repo, tmp_path, monkeypatch, location
):
    """A real ``git ls-remote`` of a configured https origin. The user's global
    config, wherever the operator's environment locates it, rewrites that URL
    to a local bare repository; the checkout's own config also rewrites it, by
    a longer and so winning prefix, to a decoy. Only the global rewrite
    applies: the network read loads no repository's config."""
    _allow_repo_root(monkeypatch, git_repo)
    global_config = _isolate_global_git_config(monkeypatch, tmp_path, location)
    remotes = tmp_path / "remotes"
    decoy = tmp_path / "decoy.git"
    _git(tmp_path, "init", "--bare", "-b", "main", str(remotes / "demo.git"))
    _git(tmp_path, "init", "--bare", "-b", "main", str(decoy))
    _git(git_repo, "push", str(remotes / "demo.git"), "main", "feature/test")
    _git(git_repo, "branch", "decoy-only")
    _git(git_repo, "push", str(decoy), "decoy-only")
    global_config.write_text(
        f'[url "{remotes}/"]\n\tinsteadOf = https://example.invalid/\n'
    )
    _git(git_repo, "remote", "add", "origin", "https://example.invalid/demo.git")
    _git(
        git_repo, "config", f"url.{decoy}.insteadOf", "https://example.invalid/demo.git"
    )
    feature = CliFeature(Mock())

    everything = await feature.git_remote_heads(repo_path=str(git_repo), pattern="*")
    feature_heads = await feature.git_remote_heads(
        repo_path=str(git_repo), pattern="feature/*"
    )

    assert everything.status is ToolResultStatus.OK, everything.error
    sha = _rev(git_repo, "main")
    assert everything.data["content"] == (
        f"{sha}\trefs/heads/feature/test\n{sha}\trefs/heads/main\n"
    )
    assert "decoy-only" not in everything.data["content"]
    assert (everything.data["remote"], everything.data["pattern"]) == ("origin", "*")
    assert everything.data["next_offset"] is None
    assert feature_heads.status is ToolResultStatus.OK, feature_heads.error
    assert feature_heads.data["content"] == f"{sha}\trefs/heads/feature/test\n"


def _recording_script(path: Path, body: str) -> Path:
    path.write_text(f"#!/bin/sh\n{body}\n")
    path.chmod(0o755)
    return path


@pytest.mark.asyncio
@pytest.mark.skipif(sys.platform == "win32", reason="the fake ssh is a POSIX shell script")
@pytest.mark.parametrize(
    ("origin", "host_args", "remote_command"),
    [
        # The scp-like form, a developer's usual origin.
        ("git@github.com:o/r.git", ["git@github.com"], "git-upload-pack 'o/r.git'"),
        (
            "ssh://git@example.invalid:2222/o/r.git",
            ["-p", "2222", "git@example.invalid"],
            "git-upload-pack '/o/r.git'",
        ),
        # An IPv6 host: git takes it out of the brackets, in either form.
        ("git@[2001:db8::1]:o/r.git", ["git@2001:db8::1"], "git-upload-pack 'o/r.git'"),
        (
            "ssh://git@[2001:db8::1]:2222/o/r.git",
            ["-p", "2222", "git@2001:db8::1"],
            "git-upload-pack '/o/r.git'",
        ),
    ],
)
async def test_git_remote_heads_reads_a_real_ssh_origin(
    git_repo, tmp_path, monkeypatch, origin, host_args, remote_command
):
    """A real ``git ls-remote`` of an ssh origin runs ``ssh -o BatchMode=yes``
    against origin's host. The fake ``ssh`` first on ``PATH`` records its argv
    and serves a local bare repository. No ``core.sshCommand`` runs: not the
    checkout's, and not the user's global one either."""
    _allow_repo_root(monkeypatch, git_repo)
    global_config = _isolate_global_git_config(monkeypatch, tmp_path, "home")
    bare = tmp_path / "served.git"
    _git(tmp_path, "init", "--bare", "-b", "main", str(bare))
    _git(git_repo, "push", str(bare), "main", "feature/test")
    git_executable = shutil.which("git")
    assert git_executable is not None
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    ssh_argv = tmp_path / "ssh-argv.txt"
    _recording_script(
        bin_dir / "ssh",
        f"printf '%s\\n' \"$@\" > '{ssh_argv}'\n"
        f"exec '{git_executable}' upload-pack '{bare}'",
    )
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    checkout_marker = tmp_path / "checkout-ssh-ran"
    global_marker = tmp_path / "global-ssh-ran"
    checkout_ssh = _recording_script(tmp_path / "checkout-ssh", f"touch '{checkout_marker}'")
    global_ssh = _recording_script(tmp_path / "global-ssh", f"touch '{global_marker}'")
    global_config.write_text(f"[core]\n\tsshCommand = {global_ssh}\n")
    _git(git_repo, "config", "core.sshCommand", str(checkout_ssh))
    _git(git_repo, "remote", "add", "origin", origin)
    feature = CliFeature(Mock())

    result = await feature.git_remote_heads(repo_path=str(git_repo), pattern="*")

    assert result.status is ToolResultStatus.OK, result.error
    sha = _rev(git_repo, "main")
    assert result.data["content"] == (
        f"{sha}\trefs/heads/feature/test\n{sha}\trefs/heads/main\n"
    )
    argv = ssh_argv.read_text().splitlines()
    assert argv[:2] == ["-o", "BatchMode=yes"]
    assert argv[-1] == remote_command
    host_at = argv.index(host_args[-1])
    assert argv[host_at - len(host_args) + 1 : host_at + 1] == host_args
    assert not checkout_marker.exists()
    assert not global_marker.exists()


# --- #4269: programs a checkout's config names ---------------------------------


def _subcommand_argv(argv: list[str]) -> list[str]:
    """What follows ``-C <directory>``: the subcommand and its arguments."""
    return argv[argv.index("-C") + 2 :]


class _RoutingTerminal(FakeTerminal):
    """Answers each git command by what it is, so every adapter command runs."""

    async def run(self, request: TerminalCommandRequest):
        self.requests.append(request)
        command = _subcommand_argv(request.argv)
        if command == _CONFIG_LIST_ARGV:
            return _config_without_filters()
        if command[:1] == ["config"]:
            return _result(stdout="https://example.invalid/demo.git\n")
        return _result(stdout="")


class _RecordingTerminal(TerminalExecutionService):
    """The real terminal, recording each command it is asked to run."""

    def __init__(self):
        super().__init__()
        self.requests: list[TerminalCommandRequest] = []

    async def run(self, request: TerminalCommandRequest):
        self.requests.append(request)
        return await super().run(request)


def _recording_feature() -> tuple[CliFeature, _RecordingTerminal]:
    """A ``CliFeature`` on real git whose commands are recorded."""
    feature = CliFeature(Mock())
    terminal = _RecordingTerminal()
    feature.adapters = {"git": GitCliAdapter(terminal)}  # type: ignore[arg-type]
    return feature, terminal


def _commands_run(terminal) -> list[list[str]]:
    return [_subcommand_argv(request.argv) for request in terminal.requests]


@pytest.mark.asyncio
async def test_every_git_argv_starts_with_the_shared_hardening_prefix(
    tmp_path, monkeypatch
):
    """Every command of every adapter tool starts ``git <_GIT_HARDENING_ARGS>
    -C``, with nothing in between. Every ``log`` form verifies no signature and
    writes no colour. Each read of the working tree follows the config check
    and reads no submodule's work tree; the commit-to-commit diff runs alone."""
    _allow_repo_root(monkeypatch, tmp_path)
    terminal = _RoutingTerminal()
    adapter = GitCliAdapter(terminal)  # type: ignore[arg-type]
    repo = str(tmp_path)

    await adapter.status(repo_path=repo)
    await adapter.diff(repo_path=repo)
    await adapter.diff(repo_path=repo, ref="HEAD", path="app.py")
    await adapter.diff(repo_path=repo, stat_only=True)
    await adapter.diff(repo_path=repo, base_ref="main", head_ref="feature")
    await adapter.diff(repo_path=repo, base_ref="main", head_ref="feature", stat_only=True)
    await adapter.log(repo_path=repo)
    await adapter.log(repo_path=repo, base_ref="main", head_ref="feature")
    await adapter.show_file(repo_path=repo, ref="HEAD", path="README.md")
    await adapter.merge_base(repo_path=repo, left_ref="main", right_ref="feature")
    await adapter.remote_heads(repo_path=repo, pattern="*")

    # Every registered command ran, so a new one cannot skip this test.
    assert {request.command_id for request in terminal.requests} == {
        command.command_id for command in GitCliAdapter.commands
    }
    prefix = ["git", *_GIT_HARDENING_ARGS, "-C"]
    for request in terminal.requests:
        assert request.argv[: len(prefix)] == prefix, request.argv
    commands = _commands_run(terminal)
    logs = [command for command in commands if command[0] == "log"]
    assert len(logs) == 2
    for command in logs:
        assert command[:3] == ["log", "--no-show-signature", "--no-color"], command
    worktree_reads = [
        index
        for index, command in enumerate(commands)
        if command[0] == "status" or (command[0] == "diff" and "main" not in command)
    ]
    assert len(worktree_reads) == 4
    for index in worktree_reads:
        assert commands[index][1] == "--ignore-submodules=dirty", commands[index]
        assert commands[index - 1] == _CONFIG_LIST_ARGV
    assert commands.count(_CONFIG_LIST_ARGV) == len(worktree_reads)


def _modify_tracked_file_keeping_its_size(path: Path) -> None:
    """Change a tracked file's content but not its size, and move its mtime,
    so ``status`` too must convert it to compare it with the index."""
    original = path.read_text()
    changed = original.replace("one", "uno", 1)
    assert changed != original and len(changed) == len(original)
    path.write_text(changed)
    os.utime(path, (1_700_000_000, 1_700_000_000))


async def _read_worktree(feature: CliFeature, repo: Path, read: str):
    if read == "status":
        return await feature.git_status(repo_path=str(repo))
    if read == "diff_ref":
        return await feature.git_diff(repo_path=str(repo), ref="HEAD")
    if read == "diff_ref_path":
        return await feature.git_diff(repo_path=str(repo), ref="HEAD", path="app.py")
    if read == "diff_stat":
        return await feature.git_diff(repo_path=str(repo), stat_only=True)
    assert read == "diff"
    return await feature.git_diff(repo_path=str(repo))


_WORKTREE_READS = ["diff", "diff_ref", "diff_ref_path", "diff_stat", "status"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "key",
    [
        "filter.x.clean",
        "filter.x.smudge",
        "filter.x.process",
        "filter..clean",
        "filter.my.dotted-driver.process",
        "filter.X.SMUDGE",
        "filter.a=b.clean",
        "filter.�x.clean",
    ],
)
async def test_a_filter_driver_program_key_refuses_every_working_tree_read(
    tmp_path, monkeypatch, key
):
    """Any key ``filter.<driver>.clean``, ``smudge`` or ``process`` refuses
    the read, whatever the driver's name (empty, dotted, holding ``=``, or
    not UTF-8, which decodes to U+FFFD), before git reads the working tree."""
    _allow_repo_root(monkeypatch, tmp_path)
    feature = CliFeature(Mock())

    for read in _WORKTREE_READS:
        terminal = FakeTerminal(
            [_result(stdout=f"global\0core.bare\0local\0{key}\0command\0core.fsmonitor\0")]
        )
        feature.adapters = {"git": GitCliAdapter(terminal)}  # type: ignore[arg-type]

        result = await _read_worktree(feature, tmp_path, read)

        assert result.status is ToolResultStatus.ERROR, read
        assert result.error.startswith(_REFUSAL), result.error
        assert "defines filter driver programs" in result.error
        assert "(local)" in result.error
        assert _commands_run(terminal) == [_CONFIG_LIST_ARGV], read


@pytest.mark.asyncio
async def test_filter_keys_that_name_no_program_do_not_refuse_the_read(
    tmp_path, monkeypatch
):
    _allow_repo_root(monkeypatch, tmp_path)
    listing = (
        "local\0filter.x.required\0local\0filter.clean\0local\0filter.x.cleaner\0"
        "local\0diff.x.textconv\0local\0core.bare\0command\0core.fsmonitor\0"
    )
    terminal = FakeTerminal([_result(stdout=listing), _result(stdout="## main\n")])
    adapter = GitCliAdapter(terminal)  # type: ignore[arg-type]

    parsed = await adapter.status(repo_path=str(tmp_path))

    assert parsed["status"] == "## main\n"
    assert [command[0] for command in _commands_run(terminal)] == ["config", "status"]


def _timed_out() -> TerminalCommandResult:
    return TerminalCommandResult(
        argv=["git"], returncode=-9, stdout="", stderr="", duration_ms=1, timed_out=True
    )


def _truncated(stream: str) -> TerminalCommandResult:
    return TerminalCommandResult(
        argv=["git"],
        returncode=-9,
        stdout="local\0core.bare\0",
        stderr="",
        duration_ms=1,
        truncated_stdout=stream == "stdout",
        truncated_stderr=stream == "stderr",
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("listing", "problem"),
    [
        # ``git config --list`` dies with 128; it has no "nothing found" exit
        # code, so any non-zero exit is a failure.
        (_result(returncode=1), "exited 1"),
        (
            _result(stderr="fatal: bad config line 3 in file .git/config\n", returncode=128),
            "exited 128 (fatal: bad config line 3 in file .git/config)",
        ),
        (_timed_out(), "timed out"),
        (_truncated("stdout"), "exceeded the capture limit"),
        (_truncated("stderr"), "exceeded the capture limit"),
        (_result(stdout="command\0core.fsmonitor\0local\0core.bare"), "could not be parsed"),
        (_result(stdout="command\0core.fsmonitor\0local\0"), "could not be parsed"),
        (_result(stdout="command\0core.fsmonitor\0local\0\0"), "could not be parsed"),
        # git lists the prefix's own ``-c`` keys in every listing it writes.
        (_result(stdout=""), "could not be parsed"),
        (_result(stdout="local\0core.bare\0"), "could not be parsed"),
    ],
    ids=[
        "exit-1",
        "exit-128",
        "timed-out",
        "stdout-truncated",
        "stderr-truncated",
        "no-final-nul",
        "unpaired",
        "empty-key",
        "empty",
        "no-command-line-keys",
    ],
)
async def test_a_config_check_that_fails_refuses_every_working_tree_read(
    tmp_path, monkeypatch, listing, problem
):
    """The check fails closed: when the config cannot be read whole and
    parsed, it is not known that git would run no filter driver."""
    _allow_repo_root(monkeypatch, tmp_path)
    feature = CliFeature(Mock())

    for read in _WORKTREE_READS:
        terminal = FakeTerminal([listing])
        feature.adapters = {"git": GitCliAdapter(terminal)}  # type: ignore[arg-type]

        result = await _read_worktree(feature, tmp_path, read)

        assert result.status is ToolResultStatus.ERROR, read
        assert result.error.startswith(_REFUSAL), result.error
        assert "could not be read to check for filter driver programs" in result.error
        assert problem in result.error
        assert _commands_run(terminal) == [_CONFIG_LIST_ARGV], read


@pytest.mark.asyncio
async def test_a_refusal_quotes_the_checkout_controlled_listing_boundedly(
    tmp_path, monkeypatch
):
    _allow_repo_root(monkeypatch, tmp_path)
    long_driver = "d" * 5_000
    keys = [f"filter.{long_driver}.clean", "filter.tab\there.smudge"] + [
        f"filter.d{n}.clean" for n in range(8)
    ]
    listing = "".join(f"local\0{key}\0" for key in keys) + "command\0core.fsmonitor\0"
    terminal = FakeTerminal([_result(stdout=listing)])
    feature = CliFeature(Mock())
    feature.adapters = {"git": GitCliAdapter(terminal)}  # type: ignore[arg-type]

    result = await feature.git_status(repo_path=str(tmp_path))

    assert result.status is ToolResultStatus.ERROR
    assert result.error.startswith(_REFUSAL)
    assert "and 7 more" in result.error
    assert "filter.tab\\there.smudge" in result.error  # the tab, escaped
    assert long_driver not in result.error
    assert len(result.error) < 1_000


def _configure_canary_filter(repo: Path, tmp_path: Path, program_key: str) -> Path:
    """``*.py filter=x`` in ``.git/info/attributes`` and ``filter.x.<key>``
    naming a program that records that it ran; the record's path."""
    canary = tmp_path / "canary-ran"
    program = _recording_script(tmp_path / "filter-program", f"touch '{canary}'")
    (repo / ".git" / "info").mkdir(exist_ok=True)
    (repo / ".git" / "info" / "attributes").write_text("*.py filter=x\n")
    _git(repo, "config", f"filter.x.{program_key}", str(program))
    return canary


@pytest.mark.asyncio
@pytest.mark.usefixtures("isolated_git_config")
@pytest.mark.skipif(sys.platform == "win32", reason="the canary is a POSIX shell script")
@pytest.mark.parametrize("read", _WORKTREE_READS)
@pytest.mark.parametrize("program_key", ["clean", "smudge", "process"])
async def test_a_configured_filter_driver_refuses_every_working_tree_read(
    git_repo, tmp_path, monkeypatch, read, program_key
):
    """#4269: with ``*.py filter=x`` and ``filter.x.<clean|smudge|process>``
    naming a program, git converts a modified tracked file through it to
    compare it. Each working-tree read is refused by name, git runs nothing
    after the config check, and the program never runs."""
    _allow_repo_root(monkeypatch, git_repo)
    canary = _configure_canary_filter(git_repo, tmp_path, program_key)
    _modify_tracked_file_keeping_its_size(git_repo / "app.py")
    feature, terminal = _recording_feature()

    result = await _read_worktree(feature, git_repo, read)

    assert not canary.exists()
    assert result.status is ToolResultStatus.ERROR
    assert result.error.startswith(_REFUSAL), result.error
    assert f"filter.x.{program_key} (local)" in result.error
    assert _commands_run(terminal) == [_CONFIG_LIST_ARGV]


@pytest.mark.asyncio
@pytest.mark.usefixtures("isolated_git_config")
@pytest.mark.skipif(sys.platform == "win32", reason="the canary is a POSIX shell script")
@pytest.mark.parametrize("program_key", ["clean", "smudge", "process"])
@pytest.mark.parametrize("stat_only", [False, True])
async def test_the_commit_to_commit_diff_is_not_refused_and_runs_no_filter_driver(
    git_repo, tmp_path, monkeypatch, program_key, stat_only
):
    """In the same repository the diff of two commits reads no working tree:
    it runs alone, unchecked, and returns the commits' diff."""
    _allow_repo_root(monkeypatch, git_repo)
    canary = _configure_canary_filter(git_repo, tmp_path, program_key)
    _modify_tracked_file_keeping_its_size(git_repo / "app.py")
    feature, terminal = _recording_feature()

    result = await feature.git_diff(
        repo_path=str(git_repo), base_ref="HEAD~1", head_ref="HEAD", stat_only=stat_only
    )

    assert not canary.exists()
    assert result.status is ToolResultStatus.OK, result.error
    assert "+print('two')" in result.data["content"] or stat_only
    assert "app.py" in result.data["content"]
    assert [command[0] for command in _commands_run(terminal)] == ["diff"]


@pytest.mark.asyncio
@pytest.mark.skipif(sys.platform == "win32", reason="the canary is a POSIX shell script")
@pytest.mark.parametrize(
    "source", ["include", "includeIf", "worktree", "linked-worktree", "global"]
)
async def test_a_filter_driver_from_any_config_source_refuses_the_read(
    git_repo, tmp_path, monkeypatch, isolated_git_config, source
):
    """The check reads the effective config the read itself loads: an
    included file, a conditional include, a worktree's ``config.worktree`` and
    the user's global config each define the driver here, never
    ``.git/config`` itself."""
    _allow_repo_root(monkeypatch, tmp_path)
    canary = tmp_path / "canary-ran"
    program = _recording_script(tmp_path / "filter-program", f"touch '{canary}'")
    driver = f'[filter "x"]\n\tclean = {program}\n'
    included = tmp_path / "included.gitconfig"
    included.write_text(driver)
    repo = git_repo
    if source == "include":
        _git(repo, "config", "include.path", str(included))
        scope = "local"
    elif source == "includeIf":
        _git(repo, "config", "includeIf.onbranch:main.path", str(included))
        scope = "local"
    elif source == "worktree":
        _git(repo, "config", "extensions.worktreeConfig", "true")
        _git(repo, "config", "--worktree", "filter.x.clean", str(program))
        scope = "worktree"
    elif source == "linked-worktree":
        _git(git_repo, "worktree", "add", "-b", "linked", str(tmp_path / "linked"))
        repo = tmp_path / "linked"
        _git(repo, "config", "extensions.worktreeConfig", "true")
        _git(repo, "config", "--worktree", "filter.x.clean", str(program))
        scope = "worktree"
    else:
        assert source == "global"
        (isolated_git_config / ".gitconfig").write_text(driver)
        scope = "global"
    info = Path(_git(repo, "rev-parse", "--git-common-dir").strip())
    if not info.is_absolute():
        info = repo / info
    (info / "info").mkdir(exist_ok=True)
    (info / "info" / "attributes").write_text("*.py filter=x\n")
    _modify_tracked_file_keeping_its_size(repo / "app.py")
    feature, terminal = _recording_feature()

    for read in _WORKTREE_READS:
        result = await _read_worktree(feature, repo, read)

        assert not canary.exists(), read
        assert result.status is ToolResultStatus.ERROR, read
        assert result.error.startswith(_REFUSAL), result.error
        assert f"filter.x.clean ({scope})" in result.error
    assert {command[0] for command in _commands_run(terminal)} == {"config"}


@pytest.mark.asyncio
@pytest.mark.usefixtures("isolated_git_config")
@pytest.mark.skipif(sys.platform == "win32", reason="the canary is a POSIX shell script")
@pytest.mark.parametrize("driver", [b"\xffx", b"a=b", b""], ids=["not-utf8", "equals", "empty"])
async def test_a_filter_driver_of_any_name_refuses_the_read(
    git_repo, tmp_path, monkeypatch, driver
):
    """``git config --get-regexp`` finds no key whose driver name is not
    UTF-8 under a UTF-8 locale, yet git runs that driver; the check lists
    every key, so it refuses that name, and one holding ``=`` or none."""
    _allow_repo_root(monkeypatch, git_repo)
    canary = tmp_path / "canary-ran"
    program = _recording_script(tmp_path / "filter-program", f"touch '{canary}'")
    (git_repo / ".git" / "info").mkdir(exist_ok=True)
    (git_repo / ".git" / "info" / "attributes").write_bytes(b"*.py filter=" + driver + b"\n")
    with (git_repo / ".git" / "config").open("ab") as config:
        config.write(b'[filter "' + driver + b'"]\n\tclean = ' + os.fsencode(program) + b"\n")
    _modify_tracked_file_keeping_its_size(git_repo / "app.py")
    feature, terminal = _recording_feature()

    for read in _WORKTREE_READS:
        result = await _read_worktree(feature, git_repo, read)

        assert not canary.exists(), read
        assert result.status is ToolResultStatus.ERROR, read
        assert result.error.startswith(_REFUSAL), result.error
    assert {command[0] for command in _commands_run(terminal)} == {"config"}


@pytest.mark.asyncio
@pytest.mark.usefixtures("isolated_git_config")
@pytest.mark.parametrize("line", ["clean =", "clean"], ids=["empty-value", "no-value"])
async def test_a_filter_driver_key_is_refused_whatever_its_value(
    git_repo, monkeypatch, line
):
    """The check reads key names only: a key with an empty value, or with no
    value at all, refuses the read like any other."""
    _allow_repo_root(monkeypatch, git_repo)
    with (git_repo / ".git" / "config").open("a") as config:
        config.write(f'[filter "x"]\n\t{line}\n')
    feature, terminal = _recording_feature()

    result = await feature.git_status(repo_path=str(git_repo))

    assert result.status is ToolResultStatus.ERROR
    assert result.error.startswith(_REFUSAL), result.error
    assert "filter.x.clean (local)" in result.error
    assert _commands_run(terminal) == [_CONFIG_LIST_ARGV]


@pytest.mark.asyncio
@pytest.mark.usefixtures("isolated_git_config")
async def test_a_config_git_cannot_read_refuses_the_working_tree_read(
    git_repo, monkeypatch
):
    """A config git dies reading (here an include of itself, past git's
    include depth) refuses the read by name: whether it defines a filter
    driver is unknown."""
    _allow_repo_root(monkeypatch, git_repo)
    _git(git_repo, "config", "include.path", "config")
    feature, terminal = _recording_feature()

    for read in _WORKTREE_READS:
        terminal.requests.clear()
        result = await _read_worktree(feature, git_repo, read)

        assert result.status is ToolResultStatus.ERROR, read
        assert result.error.startswith(_REFUSAL), result.error
        assert "could not be read" in result.error
        assert "exited 128 (fatal: exceeded maximum include depth" in result.error
        assert _commands_run(terminal) == [_CONFIG_LIST_ARGV]


@pytest.mark.asyncio
@pytest.mark.usefixtures("isolated_git_config")
@pytest.mark.parametrize(
    ("drivers", "problem"),
    [(20_000, "and 19997 more"), (60_000, "exceeded the capture limit")],
)
async def test_a_config_with_many_filter_drivers_is_refused_by_name(
    git_repo, monkeypatch, drivers, problem
):
    """Only key names are read, so the size of a checkout's config never
    sizes an argv: thousands of drivers are refused by name, and a listing
    past the capture limit is too, not raised as an ``OSError``."""
    _allow_repo_root(monkeypatch, git_repo)
    with (git_repo / ".git" / "config").open("a") as config:
        config.write(
            "".join(f'[filter "driver-{n:012d}"]\n\tclean = true\n' for n in range(drivers))
        )
    feature, terminal = _recording_feature()

    status = await feature.git_status(repo_path=str(git_repo))
    diff = await feature.git_diff(repo_path=str(git_repo))

    for result in (status, diff):
        assert result.status is ToolResultStatus.ERROR
        assert result.error.startswith(_REFUSAL), result.error
        assert problem in result.error
    assert _commands_run(terminal) == [_CONFIG_LIST_ARGV, _CONFIG_LIST_ARGV]


@pytest.mark.asyncio
@pytest.mark.usefixtures("isolated_git_config")
async def test_working_tree_reads_without_a_filter_driver_program_run_normally(
    git_repo, monkeypatch
):
    """A repository whose config defines no filter driver program, here one
    with a ``filter.x.required`` key and ``*.py filter=x``, is read as git
    reads it: the check, then the read."""
    _allow_repo_root(monkeypatch, git_repo)
    (git_repo / ".git" / "info").mkdir(exist_ok=True)
    (git_repo / ".git" / "info" / "attributes").write_text("*.py filter=x\n")
    _git(git_repo, "config", "filter.x.required", "false")
    _modify_tracked_file_keeping_its_size(git_repo / "app.py")
    feature, terminal = _recording_feature()
    expected = {
        "status": " M app.py",
        "diff": "+print('uno')",
        "diff_ref": "+print('uno')",
        "diff_ref_path": "+print('uno')",
        "diff_stat": "app.py | 2 +-",
    }

    for read in _WORKTREE_READS:
        terminal.requests.clear()
        result = await _read_worktree(feature, git_repo, read)

        assert result.status is ToolResultStatus.OK, (read, result.error)
        output = result.data["status"] if read == "status" else result.data["content"]
        assert expected[read] in output, (read, output)
        commands = _commands_run(terminal)
        assert len(commands) == 2 and commands[0] == _CONFIG_LIST_ARGV, commands


_SIGNATURE_PROGRAMS = {
    "openpgp": ("gpg.program", _PGP_SIGNATURE),
    "x509": (
        "gpg.x509.program",
        "-----BEGIN SIGNED MESSAGE-----\nfake\n-----END SIGNED MESSAGE-----",
    ),
    "ssh": (
        "gpg.ssh.program",
        "-----BEGIN SSH SIGNATURE-----\nfake\n-----END SSH SIGNATURE-----",
    ),
}


@pytest.mark.asyncio
@pytest.mark.skipif(sys.platform == "win32", reason="the canary is a POSIX shell script")
@pytest.mark.parametrize("signature_format", sorted(_SIGNATURE_PROGRAMS))
async def test_git_log_runs_no_signature_program_of_the_repository(
    git_repo, tmp_path, monkeypatch, signature_format
):
    """#4269: a checkout's ``log.showSignature`` makes ``git log`` verify a
    signed commit with the program the checkout names for the signature's
    format. The plain (recent history) ``git_log`` runs none of them."""
    _allow_repo_root(monkeypatch, git_repo)
    program_key, signature = _SIGNATURE_PROGRAMS[signature_format]
    _commit_with_a_signature_header(git_repo, "signed", signature)
    canary = tmp_path / "canary-ran"
    program = _recording_script(
        tmp_path / "signature-program", f"touch '{canary}'\necho 'not a commit'"
    )
    allowed_signers = tmp_path / "allowed-signers"
    allowed_signers.write_text("")
    _git(git_repo, "config", "log.showSignature", "true")
    _git(git_repo, "config", program_key, str(program))
    _git(git_repo, "config", "gpg.ssh.allowedSignersFile", str(allowed_signers))
    feature = CliFeature(Mock())

    result = await feature.git_log(repo_path=str(git_repo), max_count=5)

    assert not canary.exists()
    assert result.status is ToolResultStatus.OK, result.error
    assert [line.split(" ", 1)[1] for line in result.data["log"].splitlines()] == [
        "(HEAD -> main) signed",
        "(feature/test) second commit",
        "first commit",
    ]


def _add_submodule(repo: Path, tmp_path: Path) -> Path:
    """Record ``sub``, a clone of a one-commit repository, in ``repo``."""
    upstream = tmp_path / "sub-upstream"
    upstream.mkdir()
    _git(upstream, "init", "-b", "main")
    (upstream / "notes.py").write_text("print('one')\n")
    _git(upstream, "add", "notes.py")
    _git(upstream, "commit", "-m", "sub one")
    _git(repo, "-c", "protocol.file.allow=always", "submodule", "add", str(upstream), "sub")
    _git(repo, "commit", "-m", "add sub")
    return repo / "sub"


def _submodule_info_dir(submodule: Path) -> Path:
    info = Path(_git(submodule, "rev-parse", "--absolute-git-dir").strip()) / "info"
    info.mkdir(exist_ok=True)
    return info


@pytest.mark.asyncio
@pytest.mark.usefixtures("isolated_git_config")
@pytest.mark.skipif(sys.platform == "win32", reason="the canary is a POSIX shell script")
@pytest.mark.parametrize("read", _WORKTREE_READS)
async def test_working_tree_reads_run_no_filter_driver_of_a_submodule(
    git_repo, tmp_path, monkeypatch, read
):
    """Git asks each submodule whether its work tree is dirty by running
    ``git status`` in it, under the submodule's own config, which the
    superproject's config check does not read. No read does that, so a
    filter driver only the submodule configures neither refuses the read nor
    runs."""
    _allow_repo_root(monkeypatch, git_repo)
    submodule = _add_submodule(git_repo, tmp_path)
    canary = tmp_path / "canary-ran"
    program = _recording_script(tmp_path / "filter-program", f"touch '{canary}'")
    (_submodule_info_dir(submodule) / "attributes").write_text("*.py filter=subfilter\n")
    _git(submodule, "config", "filter.subfilter.clean", str(program))
    _modify_tracked_file_keeping_its_size(submodule / "notes.py")
    feature = CliFeature(Mock())

    result = await _read_worktree(feature, git_repo, read)

    assert not canary.exists()
    assert result.status is ToolResultStatus.OK, result.error


@pytest.mark.asyncio
@pytest.mark.usefixtures("isolated_git_config")
async def test_working_tree_reads_still_show_a_submodule_at_another_commit(
    git_repo, tmp_path, monkeypatch
):
    _allow_repo_root(monkeypatch, git_repo)
    submodule = _add_submodule(git_repo, tmp_path)
    (submodule / "notes.py").write_text("print('two')\n")
    _git(submodule, "commit", "-am", "sub two")
    feature = CliFeature(Mock())

    status = await feature.git_status(repo_path=str(git_repo))
    diff = await feature.git_diff(repo_path=str(git_repo))

    assert status.status is ToolResultStatus.OK, status.error
    assert " M sub" in status.data["status"]
    assert diff.status is ToolResultStatus.OK, diff.error
    assert f"+Subproject commit {_rev(submodule, 'HEAD')}" in diff.data["content"]


@pytest.mark.asyncio
@pytest.mark.skipif(sys.platform == "win32", reason="the canary is a POSIX shell script")
async def test_git_diff_runs_no_diff_driver_of_a_changed_submodule(
    git_repo, tmp_path, monkeypatch
):
    """A checkout's ``diff.submodule=diff`` makes ``git diff`` run ``git diff``
    in each changed submodule, under its own config and without
    ``--no-ext-diff``, so the submodule's ``diff.<driver>.command`` runs. The
    commit-to-commit ``git_diff`` names the submodule's commits instead."""
    _allow_repo_root(monkeypatch, git_repo)
    submodule = _add_submodule(git_repo, tmp_path)
    old = _rev(submodule, "HEAD")
    (submodule / "notes.py").write_text("print('two')\n")
    _git(submodule, "commit", "-am", "sub two")
    _git(git_repo, "commit", "-am", "bump sub")
    canary = tmp_path / "canary-ran"
    program = _recording_script(tmp_path / "diff-driver", f"touch '{canary}'")
    (_submodule_info_dir(submodule) / "attributes").write_text("* diff=evil\n")
    _git(submodule, "config", "diff.evil.command", str(program))
    _git(git_repo, "config", "diff.submodule", "diff")
    feature = CliFeature(Mock())

    result = await feature.git_diff(
        repo_path=str(git_repo), base_ref="HEAD~1", head_ref="HEAD"
    )

    assert not canary.exists()
    assert result.status is ToolResultStatus.OK, result.error
    assert f"-Subproject commit {old}" in result.data["content"]
    assert f"+Subproject commit {_rev(submodule, 'HEAD')}" in result.data["content"]


@pytest.mark.asyncio
@pytest.mark.skipif(sys.platform == "win32", reason="the canary is a POSIX shell script")
async def test_git_remote_heads_runs_no_ext_command_a_url_rewrite_names(
    git_repo, tmp_path, monkeypatch
):
    """A rewrite in the user's config that turns origin into an ``ext::`` URL,
    which runs the command it names, is refused even where the user's config
    allows every protocol."""
    _allow_repo_root(monkeypatch, git_repo)
    global_config = _isolate_global_git_config(monkeypatch, tmp_path, "home")
    canary = tmp_path / "canary-ran"
    origin = "https://example.invalid/demo.git"
    global_config.write_text(
        "[protocol]\n\tallow = always\n"
        f'[url "ext::sh -c touch% {canary}"]\n\tinsteadOf = {origin}\n'
    )
    _git(git_repo, "remote", "add", "origin", origin)
    feature = CliFeature(Mock())

    result = await feature.git_remote_heads(repo_path=str(git_repo), pattern="*")

    assert not canary.exists()
    assert result.status is ToolResultStatus.ERROR
    assert "transport 'ext' not allowed" in result.error


# --- regression guard: core carries no GitHub / gh tooling -------------------


def test_cli_feature_carries_no_github_or_gh_tooling():
    """Core must not ship GitHub access via `gh`. It lives in kestrel-feature-github."""
    feature = CliFeature(Mock())

    assert set(feature.adapters) == {"git"}
    for adapter in feature.adapters.values():
        for declaration in adapter.tools:
            assert declaration.name != "gh"
        for command in adapter.commands:
            assert not command.command_id.startswith("github")

    tool_names = {tool.schema.name for tool in feature.get_tools()}
    assert not any("github" in name or name.startswith("gh_") for name in tool_names)
    assert "git_status" in tool_names


def test_cli_command_prefixes_parse_positional_args():
    feature = CliFeature(Mock())
    tools = {tool.schema.name: tool for tool in feature.get_tools()}

    assert tools["git_status"].parse_command_args("!git-status") == {
        "repo_path": ".",
    }
    assert tools["git_diff"].parse_command_args("!git-diff HEAD src/app.py") == {
        "ref": "HEAD",
        "path": "src/app.py",
        "repo_path": ".",
        "base_ref": "",
        "head_ref": "",
        "stat_only": False,
        "offset": 0,
    }
    assert tools["git_diff"].parse_command_args(
        "!git-diff base_ref=main head_ref=feature/test stat_only=true"
    ) == {
        "ref": "",
        "path": "",
        "repo_path": ".",
        "base_ref": "main",
        "head_ref": "feature/test",
        "stat_only": True,
        "offset": 0,
    }
    # max_count coerces to int now that the @tool schema advertises it as
    # `integer` (SDK 0.29 annotation resolution — previously the PEP 563 string
    # annotation degraded it to `string`, so this parsed to "5").
    assert tools["git_log"].parse_command_args("!git-log 5") == {
        "max_count": 5,
        "repo_path": ".",
        "base_ref": "",
        "head_ref": "",
    }
    assert tools["git_log"].parse_command_args("!git-log 50 . ee7fb1c 209ffecf") == {
        "max_count": 50,
        "repo_path": ".",
        "base_ref": "ee7fb1c",
        "head_ref": "209ffecf",
    }
    assert tools["git_show_file"].parse_command_args(
        "!git-show-file HEAD README.md"
    ) == {
        "ref": "HEAD",
        "path": "README.md",
        "repo_path": ".",
        "offset": 0,
    }
    assert tools["git_show_file"].parse_command_args(
        "!git-show-file HEAD README.md . 7000 500"
    ) == {
        "ref": "HEAD",
        "path": "README.md",
        "repo_path": ".",
        "offset": 7000,
        "limit": 500,
    }
    assert tools["git_merge_base"].parse_command_args(
        "!git-merge-base main feature/test"
    ) == {
        "left_ref": "main",
        "right_ref": "feature/test",
        "repo_path": ".",
    }
    assert tools["git_remote_heads"].parse_command_args(
        "!git-remote-heads issue-4236-*"
    ) == {
        "pattern": "issue-4236-*",
        "repo_path": ".",
        "remote": "origin",
        "offset": 0,
    }


def test_cli_status_lists_git_helper_commands():
    feature = CliFeature(Mock())
    git_commands = {command.command_id for command in feature.adapters["git"].commands}

    assert "git.status" in git_commands
    assert "git.diff" in git_commands
    assert "git.log" in git_commands
    assert "git.show_file" in git_commands
    assert "git.merge_base" in git_commands
    assert "git.remote_heads" in git_commands
    assert all(
        command.risk is CliRisk.READ_ONLY for command in feature.adapters["git"].commands
    )


def test_cli_feature_is_discoverable():
    assert "kestrel_sovereign.features.cli.feature" in discover_feature_modules()


def test_redact_secrets_masks_common_token_forms():
    redacted = redact_secrets(
        "Token: gho_abcdefghijklmnopqrstuvwxyz123456\n"
        "api_key = sk_test_abcdefghijklmnopqrstuvwxyz123456\n"
        "sk-proj-abcdefghijklmnopqrstuvwxyz123456\n"
        "sk-ant-api03-abcdefghijklmnopqrstuvwxyz123456"
    )

    assert "gho_abcdefghijklmnopqrstuvwxyz123456" not in redacted
    assert "sk_test_abcdefghijklmnopqrstuvwxyz123456" not in redacted
    assert "sk-proj-abcdefghijklmnopqrstuvwxyz123456" not in redacted
    assert "sk-ant-api03-abcdefghijklmnopqrstuvwxyz123456" not in redacted
    assert "[REDACTED]" in redacted


@pytest.mark.asyncio
async def test_terminal_execution_enforces_output_capture_limit():
    terminal = TerminalExecutionService(max_output_bytes=16)

    result = await terminal.run(
        TerminalCommandRequest(
            argv=[sys.executable, "-c", "print('x' * 100000)"],
            timeout=10,
            risk=CliRisk.READ_ONLY,
            command_id="test.large_output",
        )
    )

    assert result.truncated_stdout is True
    assert len(result.stdout.encode("utf-8")) <= 16
