"""Real integration tests for ComputerUseFeature.

These tests boot a real ``SecurityFeature`` (with its real ``ApprovalQueue``
and ``PermissionStore``), wire it into a minimal agent, run
``ComputerUseFeature.initialize()`` end to end, and exercise every tool
against the real filesystem with a real ``LocalSandboxBackend``.

Approval requests are answered by a background task that watches
``approval_queue.pending_requests`` and calls ``submit_decision`` —
exactly what the SSE/UI path does in production. Nothing in the
ComputerUseFeature path is mocked.

Docker-backed cases are gated on ``KESTREL_TEST_DOCKER=1`` because CI
runners don't always have Docker, but the test exists and runs locally
when you set the env var.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import AsyncIterator

import pytest
from kestrel_sdk.tools.result import ToolResultStatus
import pytest_asyncio

from kestrel_sovereign.features.computer_use import ComputerUseFeature
from kestrel_sovereign.features.computer_use.backends.local import LocalSandboxBackend
from kestrel_sovereign.features.computer_use.path_safety import PathSafetyError
from kestrel_sovereign.features.security import SecurityFeature
from kestrel_sovereign.hooks import HooksManager
from kestrel_sovereign.privacy import PrivacyConfig
from tests.shared.approval_deciders import SOVEREIGN_DECIDER


# =============================================================================
# Test harness
# =============================================================================


class _IntegrationAgent:
    """Minimal agent shell that satisfies the surfaces the feature expects.

    Uses real SecurityFeature with real ApprovalQueue & PermissionStore.
    """

    def __init__(self, *, storage_path: str, privacy_config: PrivacyConfig, grants: set[str]):
        self.storage_path = storage_path
        self.did = "did:test:computer-use-integration"
        self.hooks_manager = HooksManager()
        self.features: dict = {}
        self.privacy_config = privacy_config
        self.granted_capabilities = frozenset(grants)
        self._event_listeners: list = []

    def get_feature(self, name: str):
        if name == "security":
            return self.features.get("SecurityFeature")
        return self.features.get(name)

    async def emit_event(self, event_type: str, data: dict):
        for listener in self._event_listeners:
            await listener(event_type, data)


class _ApprovalResponder:
    """Watches the approval queue and submits decisions in the background.

    This mirrors what the API/UI does when the user clicks
    Approve/Deny — it calls ``ApprovalQueue.submit_decision``. No mocks.

    A real user clicks once per request. The poll loop ticks every
    50 ms regardless, so without idempotency tracking the same
    request would be ``submit_decision``-ed N times — once per tick
    between ``resume_event.set()`` and the awaiter's ``finally``-block
    popping ``_pending``. The ``_seen`` set keeps this representation
    honest and decoupled from event-loop scheduling. (The queue itself
    also rejects duplicate decisions per #1041's CAS guard, so this is
    defense in depth.)
    """

    def __init__(self, security_feature: SecurityFeature, *, decision: bool, scope: str = "once"):
        self._security = security_feature
        self._decision = decision
        self._scope = scope
        self._task: asyncio.Task | None = None
        self._stop = asyncio.Event()
        self._seen: set[str] = set()
        self.responded_count = 0

    async def __aenter__(self) -> "_ApprovalResponder":
        self._task = asyncio.create_task(self._run())
        return self

    async def __aexit__(self, *exc) -> None:
        self._stop.set()
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except (asyncio.CancelledError, BaseException):
                pass

    async def _run(self) -> None:
        while not self._stop.is_set():
            for req in list(self._security.approval_queue.pending_requests):
                if req.id in self._seen:
                    continue
                self._seen.add(req.id)
                await self._security.approval_queue.submit_decision(
                    req.id, self._decision, self._scope, operator_caller=SOVEREIGN_DECIDER
                )
                self.responded_count += 1
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=0.05)
            except asyncio.TimeoutError:
                continue


@pytest_asyncio.fixture
async def workspace(tmp_path: Path) -> AsyncIterator[Path]:
    """A real on-disk workspace with allow-listed and deny-listed contents."""
    (tmp_path / "ok.txt").write_text("hello world")
    (tmp_path / "secret").mkdir()
    (tmp_path / "secret" / "leak.txt").write_text("ssh-keys-here")
    yield tmp_path


@pytest_asyncio.fixture
async def security_feature() -> AsyncIterator[SecurityFeature]:
    """Real SecurityFeature with a real on-disk PermissionStore."""
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    agent = _IntegrationAgent(
        storage_path=path,
        privacy_config=PrivacyConfig(),
        grants=set(),
    )
    sf = SecurityFeature(agent)
    await sf.initialize()
    agent.features["SecurityFeature"] = sf
    yield sf
    await sf.shutdown()
    try:
        os.unlink(path)
    except FileNotFoundError:
        pass


def _config_for(workspace: Path, *, backend: str = "local") -> dict:
    return {
        "enabled": True,
        "backend": backend,
        "allowed_paths": [str(workspace)],
        "deny_paths": [str(workspace / "secret")],
        "allowed_binaries": ["echo", "true", "false"],
        "denied_binaries": ["rm", "sudo"],
        "auto_approve_read": True,
        "audit_log_path": str(workspace / "audit.jsonl"),
        "capture_dir": str(workspace / "captures"),
    }


async def _make_feature(
    *,
    workspace: Path,
    privacy: PrivacyConfig,
    grants: set[str],
    security_feature: SecurityFeature,
    backend: str = "local",
) -> tuple[ComputerUseFeature, _IntegrationAgent]:
    agent = _IntegrationAgent(
        storage_path=security_feature.permission_store.db_path
        if hasattr(security_feature.permission_store, "db_path")
        else "",
        privacy_config=privacy,
        grants=grants,
    )
    agent.features["SecurityFeature"] = security_feature
    # Re-point the security feature at this agent so its emit_event works.
    security_feature.agent = agent

    feature = ComputerUseFeature(agent)
    feature._cfg = _config_for(workspace, backend=backend)
    await feature.initialize()
    agent.features["ComputerUseFeature"] = feature
    return feature, agent


def _read_audit(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


# =============================================================================
# Privacy gate
# =============================================================================


@pytest.mark.asyncio
async def test_privacy_gate_refuses_when_flag_off(workspace: Path, security_feature: SecurityFeature):
    feature, _ = await _make_feature(
        workspace=workspace,
        privacy=PrivacyConfig(computer_access=False),  # <-- gate closed
        grants={"filesystem_read", "shell_execution_sandboxed", "shell_execution_host"},
        security_feature=security_feature,
    )
    envelope = await feature.fs_read(path=str(workspace / "ok.txt"))
    assert envelope.status is not ToolResultStatus.OK
    assert envelope.error.startswith("privacy")

    audit = _read_audit(workspace / "audit.jsonl")
    assert audit and audit[-1]["outcome"] == "denied"
    assert audit[-1]["allowed_by"] == ["denied:privacy"]


# =============================================================================
# Constitution gate
# =============================================================================


@pytest.mark.asyncio
async def test_constitution_gate_refuses_without_grant(workspace: Path, security_feature: SecurityFeature):
    feature, _ = await _make_feature(
        workspace=workspace,
        privacy=PrivacyConfig(computer_access=True),
        # local backend needs both shell grants to construct, but no fs grants
        grants={"shell_execution_sandboxed", "shell_execution_host"},
        security_feature=security_feature,
    )
    envelope = await feature.fs_read(path=str(workspace / "ok.txt"))
    assert envelope.status is not ToolResultStatus.OK
    assert envelope.error.startswith("constitution")
    audit = _read_audit(workspace / "audit.jsonl")
    assert audit[-1]["allowed_by"] == ["privacy", "denied:constitution"]
    assert audit[-1]["outcome"] == "denied"


@pytest.mark.asyncio
async def test_local_backend_refuses_without_host_grant(workspace: Path, security_feature: SecurityFeature):
    """Two-grant model: sandboxed alone is not enough for the local backend."""
    feature, _ = await _make_feature(
        workspace=workspace,
        privacy=PrivacyConfig(computer_access=True),
        grants={"shell_execution_sandboxed"},  # missing host grant
        security_feature=security_feature,
        backend="local",
    )
    # The backend refuses to construct → feature lands with backend=None
    assert feature._backend is None
    envelope = await feature.fs_read(path=str(workspace / "ok.txt"))
    assert envelope.status is not ToolResultStatus.OK
    assert envelope.error.startswith("readiness:")


# =============================================================================
# Approval gate via real queue + real responder
# =============================================================================


@pytest.mark.asyncio
async def test_fs_write_requires_real_approval(workspace: Path, security_feature: SecurityFeature):
    feature, _ = await _make_feature(
        workspace=workspace,
        privacy=PrivacyConfig(computer_access=True),
        grants={
            "filesystem_read",
            "filesystem_write",
            "shell_execution_sandboxed",
            "shell_execution_host",
        },
        security_feature=security_feature,
    )
    target = workspace / "new.txt"

    async with _ApprovalResponder(security_feature, decision=True, scope="once") as responder:
        envelope = await feature.fs_write(path=str(target), content="payload")

    assert envelope.status is ToolResultStatus.OK, result
    assert target.read_text() == "payload"
    assert responder.responded_count == 1

    audit = _read_audit(workspace / "audit.jsonl")
    last = audit[-1]
    assert last["tool"] == "fs-write"
    assert last["outcome"] == "ok"
    assert "privacy" in last["allowed_by"]
    assert "constitution" in last["allowed_by"]
    assert any(s.startswith("approval:") for s in last["allowed_by"])


@pytest.mark.asyncio
async def test_fs_write_denied_when_user_refuses(workspace: Path, security_feature: SecurityFeature):
    feature, _ = await _make_feature(
        workspace=workspace,
        privacy=PrivacyConfig(computer_access=True),
        grants={
            "filesystem_read",
            "filesystem_write",
            "shell_execution_sandboxed",
            "shell_execution_host",
        },
        security_feature=security_feature,
    )
    target = workspace / "rejected.txt"

    async with _ApprovalResponder(security_feature, decision=False, scope="once"):
        envelope = await feature.fs_write(path=str(target), content="should not land")

    assert envelope.status is not ToolResultStatus.OK
    assert envelope.error.startswith("approval")
    assert not target.exists()


# =============================================================================
# Reads inside / outside the allow-list
# =============================================================================


@pytest.mark.asyncio
async def test_fs_read_inside_allow_list_auto_approves(
    workspace: Path, security_feature: SecurityFeature
):
    feature, _ = await _make_feature(
        workspace=workspace,
        privacy=PrivacyConfig(computer_access=True),
        grants={
            "filesystem_read",
            "shell_execution_sandboxed",
            "shell_execution_host",
        },
        security_feature=security_feature,
    )
    # No approval responder running — auto-approve must be enough.
    envelope = await feature.fs_read(path=str(workspace / "ok.txt"))
    assert envelope.status is ToolResultStatus.OK
    assert envelope.data["content"] == "hello world"
    assert security_feature.approval_queue.pending_count == 0


@pytest.mark.asyncio
async def test_deny_path_short_circuits_before_approval(
    workspace: Path, security_feature: SecurityFeature
):
    feature, _ = await _make_feature(
        workspace=workspace,
        privacy=PrivacyConfig(computer_access=True),
        grants={
            "filesystem_read",
            "shell_execution_sandboxed",
            "shell_execution_host",
        },
        security_feature=security_feature,
    )
    # Even with an "approve everything" responder running, a deny-list
    # match must hard-reject before reaching the queue.
    async with _ApprovalResponder(security_feature, decision=True) as responder:
        envelope = await feature.fs_read(path=str(workspace / "secret" / "leak.txt"))

    assert envelope.status is not ToolResultStatus.OK
    assert envelope.error.startswith("policy:deny")
    assert responder.responded_count == 0


# =============================================================================
# Shell exec
# =============================================================================


@pytest.mark.asyncio
async def test_local_shell_does_not_inherit_host_credentials(monkeypatch):
    monkeypatch.setenv("KESTREL_API_KEY", "sovereign-secret-must-not-leak")
    monkeypatch.setenv("KESTREL_PEER_API_KEY", "peer-secret-must-not-leak")
    backend = LocalSandboxBackend(
        {"shell_execution_sandboxed", "shell_execution_host"}
    )

    result = await backend.exec(
        [
            sys.executable,
            "-c",
            (
                "import os; "
                "print('sovereign=' + str('KESTREL_API_KEY' in os.environ)); "
                "print('peer=' + str('KESTREL_PEER_API_KEY' in os.environ)); "
                "print('path=' + str('PATH' in os.environ))"
            ),
        ],
        cwd=None,
        env=None,
        timeout=5,
    )

    assert result.returncode == 0
    assert result.stdout.splitlines() == [
        "sovereign=False",
        "peer=False",
        "path=True",
    ]


@pytest.mark.asyncio
async def test_shell_allowed_binary_runs_with_approval(
    workspace: Path, security_feature: SecurityFeature
):
    feature, _ = await _make_feature(
        workspace=workspace,
        privacy=PrivacyConfig(computer_access=True),
        grants={"shell_execution_sandboxed", "shell_execution_host"},
        security_feature=security_feature,
    )
    async with _ApprovalResponder(security_feature, decision=True):
        envelope = await feature.shell(command="echo integration-ok", timeout=5)

    assert envelope.status is ToolResultStatus.OK
    assert envelope.data["returncode"] == 0
    assert "integration-ok" in envelope.data["stdout"]


@pytest.mark.asyncio
async def test_shell_denied_binary_hard_rejects(
    workspace: Path, security_feature: SecurityFeature
):
    feature, _ = await _make_feature(
        workspace=workspace,
        privacy=PrivacyConfig(computer_access=True),
        grants={"shell_execution_sandboxed", "shell_execution_host"},
        security_feature=security_feature,
    )
    async with _ApprovalResponder(security_feature, decision=True) as responder:
        envelope = await feature.shell(command="rm -rf /tmp/whatever", timeout=5)

    assert envelope.status is not ToolResultStatus.OK
    assert envelope.error.startswith("policy:deny")
    assert responder.responded_count == 0


# =============================================================================
# Path safety against the real filesystem
# =============================================================================


@pytest.mark.asyncio
async def test_symlink_resolves_to_realpath_for_human_approver(
    workspace: Path, security_feature: SecurityFeature
):
    """A symlink resolves to the realpath BEFORE the human sees it.

    The real defense against symlink-escape attacks is that the human
    approver is shown the resolved realpath, not the symlink path. If
    the realpath is outside the allow-list (and not on the deny-list),
    policy returns REQUIRE_APPROVAL and the human can refuse — and the
    approval payload contains the *real* target.
    """
    target_outside = workspace.parent / "outside_target_for_symlink_test"
    target_outside.mkdir(exist_ok=True)
    secret = target_outside / "secret_in_outside.txt"
    secret.write_text("escaped")
    link = workspace / "trap_link"
    if not link.exists():
        os.symlink(target_outside, link)

    feature, _ = await _make_feature(
        workspace=workspace,
        privacy=PrivacyConfig(computer_access=True),
        grants={
            "filesystem_read",
            "shell_execution_sandboxed",
            "shell_execution_host",
        },
        security_feature=security_feature,
    )

    # Capture what the approval queue sees, then deny.
    captured_args: dict[str, object] = {}

    class _CapturingResponder(_ApprovalResponder):
        async def _run(self) -> None:
            while not self._stop.is_set():
                for req in list(self._security.approval_queue.pending_requests):
                    if req.id in self._seen:
                        continue
                    self._seen.add(req.id)
                    captured_args.update(req.tool_args)
                    await self._security.approval_queue.submit_decision(
                        req.id, self._decision, self._scope, operator_caller=SOVEREIGN_DECIDER
                    )
                    self.responded_count += 1
                try:
                    await asyncio.wait_for(self._stop.wait(), timeout=0.05)
                except asyncio.TimeoutError:
                    continue

    async with _CapturingResponder(security_feature, decision=False):
        envelope = await feature.fs_read(
            path=str(workspace / "trap_link" / "secret_in_outside.txt")
        )

    assert envelope.status is not ToolResultStatus.OK
    assert envelope.error.startswith("approval")
    # The human approver was shown the resolved realpath, not the symlink path.
    real_target = os.path.realpath(secret)
    assert captured_args.get("path") == real_target

    # Audit row reflects the same: privacy/constitution/path_safety/policy passed,
    # approval denied. Both the resolved path and the original raw path are recorded.
    audit = _read_audit(workspace / "audit.jsonl")
    last = audit[-1]
    assert last["outcome"] == "denied"
    assert any(s.startswith("denied:approval") for s in last["allowed_by"])
    assert "privacy" in last["allowed_by"]
    assert "constitution" in last["allowed_by"]
    assert "path_safety" in last["allowed_by"]
    assert last["args"]["path"] == real_target


# =============================================================================
# Audit log durability
# =============================================================================


@pytest.mark.asyncio
async def test_audit_log_records_full_chain(workspace: Path, security_feature: SecurityFeature):
    feature, _ = await _make_feature(
        workspace=workspace,
        privacy=PrivacyConfig(computer_access=True),
        grants={
            "filesystem_read",
            "filesystem_write",
            "shell_execution_sandboxed",
            "shell_execution_host",
        },
        security_feature=security_feature,
    )
    async with _ApprovalResponder(security_feature, decision=True):
        await feature.fs_read(path=str(workspace / "ok.txt"))  # auto-approved
        await feature.fs_write(path=str(workspace / "n1.txt"), content="a")  # human approval
        # #1694: ``echo``, ``true``, ``false`` are all on the
        # fixture's allow-list, so they auto-approve and bypass the
        # queue (same contract as auto_approve_read for paths). Use
        # ``whoami`` which is on neither list so it actually exercises
        # the REQUIRE_APPROVAL → queue path.
        await feature.shell(command="whoami", timeout=5)  # queue routed

    audit = _read_audit(workspace / "audit.jsonl")
    assert len(audit) == 3
    assert [r["tool"] for r in audit] == ["fs-read", "fs-write", "shell"]
    # Read auto-approves -> chain has privacy/constitution/path_safety/policy
    assert audit[0]["allowed_by"] == ["privacy", "constitution", "path_safety", "policy"]
    # Write still goes all the way through the queue (PathPolicy
    # writes are always REQUIRE_APPROVAL).
    assert any(s.startswith("approval:") for s in audit[1]["allowed_by"])
    # Shell with unlisted ``true`` routes through the queue too.
    assert any(s.startswith("approval:") for s in audit[2]["allowed_by"])


# =============================================================================
# Constitution parser end-to-end (reads the real on-disk markdown)
# =============================================================================


@pytest.mark.asyncio
async def test_constitution_parser_picks_up_grants_from_disk(
    workspace: Path, security_feature: SecurityFeature, monkeypatch: pytest.MonkeyPatch
):
    """Write a tmp constitution with [x] grants, point the feature at it, verify."""
    tmp_const = workspace / "TEST_CONSTITUTION.md"
    tmp_const.write_text(
        "# Test\n\n"
        "### Amendment IX: Capability Boundaries\n\n"
        "- [x] filesystem_read\n"
        "- [ ] filesystem_write\n"
        "- [x] shell_execution_sandboxed\n"
        "- [x] shell_execution_host\n"
    )
    # Force the feature's disk-loader to read our test constitution.
    monkeypatch.setattr(
        "kestrel_sovereign.config.CONSTITUTION_PATH", str(tmp_const)
    )

    agent = _IntegrationAgent(
        storage_path="",
        privacy_config=PrivacyConfig(computer_access=True),
        grants=set(),  # NOT pre-populated — the feature must parse them off disk
    )
    # Strip the agent attribute so the feature falls through to disk parse.
    delattr(agent, "granted_capabilities")
    agent.features["SecurityFeature"] = security_feature
    security_feature.agent = agent

    feature = ComputerUseFeature(agent)
    feature._cfg = _config_for(workspace, backend="local")
    await feature.initialize()

    # Read should succeed (filesystem_read granted on disk)
    result_read = await feature.fs_read(path=str(workspace / "ok.txt"))
    assert result_read.status is ToolResultStatus.OK

    # Write should fail at constitution gate (filesystem_write NOT granted)
    async with _ApprovalResponder(security_feature, decision=True):
        result_write = await feature.fs_write(path=str(workspace / "blocked.txt"), content="x")
    assert result_write.status is ToolResultStatus.ERROR
    assert result_write.error.startswith("constitution")
    assert not (workspace / "blocked.txt").exists()


# =============================================================================
# Reads outside the allow-list go through human approval (the case that was
# impossible under the v0 contract because path_safety rejected first)
# =============================================================================


@pytest.mark.asyncio
async def test_read_outside_allow_list_goes_through_approval_and_succeeds(
    workspace: Path, security_feature: SecurityFeature
):
    """Path outside the allow-list reaches the approval queue, not path_safety."""
    elsewhere = tempfile.mkdtemp(prefix="kestrel_outside_allowlist_")
    target = Path(elsewhere) / "interesting.txt"
    target.write_text("worth a look")

    feature, _ = await _make_feature(
        workspace=workspace,
        privacy=PrivacyConfig(computer_access=True),
        grants={
            "filesystem_read",
            "shell_execution_sandboxed",
            "shell_execution_host",
        },
        security_feature=security_feature,
    )

    async with _ApprovalResponder(security_feature, decision=True) as responder:
        envelope = await feature.fs_read(path=str(target))

    assert envelope.status is ToolResultStatus.OK, result
    assert envelope.data["content"] == "worth a look"
    assert responder.responded_count == 1, "must reach the approval queue"

    audit = _read_audit(workspace / "audit.jsonl")
    last = audit[-1]
    assert last["outcome"] == "ok"
    assert "policy" in last["allowed_by"]
    assert any(s.startswith("approval:") for s in last["allowed_by"])


@pytest.mark.asyncio
async def test_read_outside_allow_list_denied_when_user_refuses(
    workspace: Path, security_feature: SecurityFeature
):
    elsewhere = tempfile.mkdtemp(prefix="kestrel_outside_allowlist_deny_")
    target = Path(elsewhere) / "x.txt"
    target.write_text("nope")

    feature, _ = await _make_feature(
        workspace=workspace,
        privacy=PrivacyConfig(computer_access=True),
        grants={
            "filesystem_read",
            "shell_execution_sandboxed",
            "shell_execution_host",
        },
        security_feature=security_feature,
    )

    async with _ApprovalResponder(security_feature, decision=False):
        envelope = await feature.fs_read(path=str(target))

    assert envelope.status is not ToolResultStatus.OK
    assert envelope.error.startswith("approval")


# =============================================================================
# Gate ordering: constitution refuses BEFORE path-safety/policy can leak info
# =============================================================================


@pytest.mark.asyncio
async def test_constitution_denial_does_not_leak_path_or_policy_info(
    workspace: Path, security_feature: SecurityFeature
):
    """A path that would have failed path_safety should still surface as a
    constitution refusal — the agent must not learn anything about path
    structure or policy contents until the call is constitutionally eligible.
    """
    feature, _ = await _make_feature(
        workspace=workspace,
        privacy=PrivacyConfig(computer_access=True),
        # NO filesystem_read grant; shell grants present so backend constructs.
        grants={"shell_execution_sandboxed", "shell_execution_host"},
        security_feature=security_feature,
    )
    # Pass a path with `..` traversal — under the wrong gate order, this would
    # surface as path_safety:traversal. Under the correct order, the agent
    # only learns it has no constitutional grant.
    envelope = await feature.fs_read(path="../../../etc/passwd")
    assert envelope.status is not ToolResultStatus.OK
    assert envelope.error.startswith("constitution"), envelope.error

    audit = _read_audit(workspace / "audit.jsonl")
    last = audit[-1]
    assert last["allowed_by"] == ["privacy", "denied:constitution"]


# =============================================================================
# Audit on every refusal path (the v0 implementation skipped these)
# =============================================================================


@pytest.mark.asyncio
async def test_audit_records_path_safety_traversal_refusal(
    workspace: Path, security_feature: SecurityFeature
):
    feature, _ = await _make_feature(
        workspace=workspace,
        privacy=PrivacyConfig(computer_access=True),
        grants={
            "filesystem_read",
            "shell_execution_sandboxed",
            "shell_execution_host",
        },
        security_feature=security_feature,
    )
    envelope = await feature.fs_read(path="../../etc/passwd")
    assert envelope.status is not ToolResultStatus.OK
    assert envelope.error.startswith("path_safety")

    audit = _read_audit(workspace / "audit.jsonl")
    last = audit[-1]
    assert last["outcome"] == "denied"
    assert last["allowed_by"] == ["privacy", "constitution", "denied:path_safety"]
    assert last["error"] is not None
    assert "traversal" in last["error"]


@pytest.mark.asyncio
async def test_audit_records_policy_deny_refusal(
    workspace: Path, security_feature: SecurityFeature
):
    """Deny-list match must produce an audit row with denied:policy."""
    feature, _ = await _make_feature(
        workspace=workspace,
        privacy=PrivacyConfig(computer_access=True),
        grants={
            "filesystem_read",
            "shell_execution_sandboxed",
            "shell_execution_host",
        },
        security_feature=security_feature,
    )
    # Even with a permissive responder, the deny-list must short-circuit.
    async with _ApprovalResponder(security_feature, decision=True) as responder:
        envelope = await feature.fs_read(path=str(workspace / "secret" / "leak.txt"))

    assert envelope.status is not ToolResultStatus.OK
    assert envelope.error.startswith("policy:deny")
    assert responder.responded_count == 0

    audit = _read_audit(workspace / "audit.jsonl")
    last = audit[-1]
    assert last["outcome"] == "denied"
    assert last["allowed_by"] == [
        "privacy",
        "constitution",
        "path_safety",
        "denied:policy",
    ]


@pytest.mark.asyncio
async def test_audit_records_disabled_feature_call(
    workspace: Path, security_feature: SecurityFeature
):
    """Calling a tool while disabled in toml still produces an audit row."""
    agent = _IntegrationAgent(
        storage_path=security_feature.permission_store.db_path
        if hasattr(security_feature.permission_store, "db_path")
        else "",
        privacy_config=PrivacyConfig(computer_access=True),
        grants={"filesystem_read"},
    )
    agent.features["SecurityFeature"] = security_feature
    security_feature.agent = agent

    feature = ComputerUseFeature(agent)
    cfg = _config_for(workspace)
    cfg["enabled"] = False
    feature._cfg = cfg
    await feature.initialize()

    envelope = await feature.fs_read(path=str(workspace / "ok.txt"))
    assert envelope.status is not ToolResultStatus.OK
    assert envelope.error.startswith("readiness:")

    audit = _read_audit(workspace / "audit.jsonl")
    assert audit
    last = audit[-1]
    assert last["outcome"] == "denied"
    assert any("readiness" in s for s in last["allowed_by"])


# =============================================================================
# fs-edit
# =============================================================================


@pytest.mark.asyncio
async def test_fs_edit_replaces_single_occurrence(
    workspace: Path, security_feature: SecurityFeature
):
    target = workspace / "edit.txt"
    target.write_text("alpha beta gamma beta")

    feature, _ = await _make_feature(
        workspace=workspace,
        privacy=PrivacyConfig(computer_access=True),
        grants={
            "filesystem_read",
            "filesystem_write",
            "shell_execution_sandboxed",
            "shell_execution_host",
        },
        security_feature=security_feature,
    )

    async with _ApprovalResponder(security_feature, decision=True):
        envelope = await feature.fs_edit(
            path=str(target), old_text="beta", new_text="BETA", occurrence=1
        )

    assert envelope.status is ToolResultStatus.OK, result
    # Only the FIRST occurrence is replaced.
    assert target.read_text() == "alpha BETA gamma beta"


@pytest.mark.asyncio
async def test_fs_edit_can_target_nth_occurrence(
    workspace: Path, security_feature: SecurityFeature
):
    target = workspace / "edit2.txt"
    target.write_text("x x x")

    feature, _ = await _make_feature(
        workspace=workspace,
        privacy=PrivacyConfig(computer_access=True),
        grants={
            "filesystem_read",
            "filesystem_write",
            "shell_execution_sandboxed",
            "shell_execution_host",
        },
        security_feature=security_feature,
    )

    async with _ApprovalResponder(security_feature, decision=True):
        envelope = await feature.fs_edit(
            path=str(target), old_text="x", new_text="Y", occurrence=2
        )

    assert envelope.status is ToolResultStatus.OK
    assert target.read_text() == "x Y x"


@pytest.mark.asyncio
async def test_fs_edit_rejects_when_old_text_missing(
    workspace: Path, security_feature: SecurityFeature
):
    target = workspace / "edit3.txt"
    target.write_text("hello world")

    feature, _ = await _make_feature(
        workspace=workspace,
        privacy=PrivacyConfig(computer_access=True),
        grants={
            "filesystem_read",
            "filesystem_write",
            "shell_execution_sandboxed",
            "shell_execution_host",
        },
        security_feature=security_feature,
    )

    envelope = await feature.fs_edit(
        path=str(target), old_text="not present", new_text="X"
    )
    assert envelope.status is not ToolResultStatus.OK
    assert "not found" in envelope.error
    assert target.read_text() == "hello world"  # unchanged


@pytest.mark.asyncio
async def test_fs_edit_denied_when_user_refuses(
    workspace: Path, security_feature: SecurityFeature
):
    target = workspace / "edit4.txt"
    target.write_text("original")

    feature, _ = await _make_feature(
        workspace=workspace,
        privacy=PrivacyConfig(computer_access=True),
        grants={
            "filesystem_read",
            "filesystem_write",
            "shell_execution_sandboxed",
            "shell_execution_host",
        },
        security_feature=security_feature,
    )

    async with _ApprovalResponder(security_feature, decision=False):
        envelope = await feature.fs_edit(
            path=str(target), old_text="original", new_text="HIJACKED"
        )

    assert envelope.status is not ToolResultStatus.OK
    assert envelope.error.startswith("approval")
    assert target.read_text() == "original"


# =============================================================================
# kestrel.toml is actually loaded from disk
# =============================================================================


@pytest.mark.asyncio
async def test_kestrel_toml_loader_is_consulted(
    workspace: Path, security_feature: SecurityFeature, tmp_path: Path
):
    """Drop a kestrel.toml in the agent's storage_path and verify the
    feature reads its [features.computer_use] section."""
    storage_dir = tmp_path / "agent_data" / "test-agent"
    storage_dir.mkdir(parents=True)
    audit_path = storage_dir / "audit.jsonl"
    toml_path = storage_dir / "kestrel.toml"
    toml_path.write_text(
        f"""
[features.computer_use]
enabled = true
backend = "local"
allowed_paths = ["{workspace}"]
deny_paths = ["{workspace}/secret"]
allowed_binaries = ["echo"]
denied_binaries = ["rm"]
auto_approve_read = true
audit_log_path = "{audit_path}"
"""
    )

    agent = _IntegrationAgent(
        storage_path=str(storage_dir),
        privacy_config=PrivacyConfig(computer_access=True),
        grants={
            "filesystem_read",
            "shell_execution_sandboxed",
            "shell_execution_host",
        },
    )
    agent.features["SecurityFeature"] = security_feature
    security_feature.agent = agent

    feature = ComputerUseFeature(agent)
    # Don't pre-populate _cfg — force the loader to find the toml.
    await feature.initialize()

    assert feature._backend is not None, "loader must have found enabled toml"
    envelope = await feature.fs_read(path=str(workspace / "ok.txt"))
    assert envelope.status is ToolResultStatus.OK
    assert envelope.data["content"] == "hello world"

    # Audit landed at the configured path
    assert audit_path.exists()
    rows = [json.loads(line) for line in audit_path.read_text().splitlines()]
    assert rows and rows[-1]["tool"] == "fs-read"
    assert audit_path.exists()
    rows = [json.loads(line) for line in audit_path.read_text().splitlines()]
    assert rows and rows[-1]["tool"] == "fs-read"


# =============================================================================
# Pre-input-validation leak class: fs_edit / fs_write must NOT touch the file
# until privacy/constitution/path_safety/policy have authorized the path.
# =============================================================================


class _ReadCountingPath(type(Path())):  # type: ignore[misc]
    """Path subclass that counts reads — only used to fail loud if a tool
    reads the file before the gates authorize it."""

    _read_count: int = 0

    def read_bytes(self):  # type: ignore[override]
        type(self)._read_count += 1
        return super().read_bytes()


class _SentinelTracker:
    """Module-level tracker for sentinel reads via monkeypatched I/O."""

    reads: int = 0


@pytest.mark.asyncio
async def test_fs_edit_does_not_read_file_when_privacy_blocks(
    workspace: Path, security_feature: SecurityFeature, monkeypatch: pytest.MonkeyPatch
):
    """An unauthorized fs_edit caller must not trigger ANY file I/O on the
    target. This guards against the file-existence / readability / encoding
    / substring-match oracles that would otherwise leak information before
    the gates refuse the call.
    """
    target = workspace / "must_not_be_read.txt"
    target.write_text("alpha beta gamma")

    feature, _ = await _make_feature(
        workspace=workspace,
        privacy=PrivacyConfig(computer_access=False),  # privacy gate closed
        grants={
            "filesystem_read",
            "filesystem_write",
            "shell_execution_sandboxed",
            "shell_execution_host",
        },
        security_feature=security_feature,
    )

    # Track every read against the target's realpath. If ANY read happens,
    # the test fails — that is the whole point of this case.
    real_target = os.path.realpath(target)
    _SentinelTracker.reads = 0
    real_read_bytes = Path.read_bytes

    def _tracking_read_bytes(self, *a, **kw):
        if os.path.realpath(self) == real_target:
            _SentinelTracker.reads += 1
        return real_read_bytes(self, *a, **kw)

    monkeypatch.setattr(Path, "read_bytes", _tracking_read_bytes)

    envelope = await feature.fs_edit(
        path=str(target), old_text="beta", new_text="BETA"
    )

    assert envelope.status is not ToolResultStatus.OK
    assert envelope.error.startswith("privacy")
    assert _SentinelTracker.reads == 0, (
        "fs_edit must not read the target file when privacy refuses; "
        f"saw {_SentinelTracker.reads} reads"
    )

    # File contents unchanged
    assert target.read_text() == "alpha beta gamma"

    # Audit row records privacy refusal — chain has only the failing gate
    audit = _read_audit(workspace / "audit.jsonl")
    assert audit[-1]["allowed_by"] == ["denied:privacy"]


@pytest.mark.asyncio
async def test_fs_edit_does_not_read_file_when_constitution_blocks(
    workspace: Path, security_feature: SecurityFeature, monkeypatch: pytest.MonkeyPatch
):
    """Same guarantee against the constitution gate: no file I/O before
    Amendment IX has granted ``filesystem_write``."""
    target = workspace / "must_not_be_read_2.txt"
    target.write_text("password=hunter2")

    feature, _ = await _make_feature(
        workspace=workspace,
        privacy=PrivacyConfig(computer_access=True),
        # No filesystem_write grant; shell grants present so backend builds.
        grants={"shell_execution_sandboxed", "shell_execution_host"},
        security_feature=security_feature,
    )

    real_target = os.path.realpath(target)
    _SentinelTracker.reads = 0
    real_read_bytes = Path.read_bytes

    def _tracking_read_bytes(self, *a, **kw):
        if os.path.realpath(self) == real_target:
            _SentinelTracker.reads += 1
        return real_read_bytes(self, *a, **kw)

    monkeypatch.setattr(Path, "read_bytes", _tracking_read_bytes)

    # Try a substring-search probe: under the leaky implementation, the
    # error would tell us whether old_text exists in the file. Under the
    # fixed implementation, we get a constitution error and learn nothing.
    envelope = await feature.fs_edit(
        path=str(target), old_text="hunter2", new_text="REDACTED"
    )

    assert envelope.status is not ToolResultStatus.OK
    assert envelope.error.startswith("constitution")
    assert _SentinelTracker.reads == 0


@pytest.mark.asyncio
async def test_fs_edit_substring_oracle_is_closed(
    workspace: Path, security_feature: SecurityFeature
):
    """Cannot distinguish "old_text present" from "old_text missing" without
    a constitutional grant: both surface the same constitution error."""
    target = workspace / "secret.txt"
    target.write_text("the answer is 42")

    feature, _ = await _make_feature(
        workspace=workspace,
        privacy=PrivacyConfig(computer_access=True),
        grants={"shell_execution_sandboxed", "shell_execution_host"},
        security_feature=security_feature,
    )

    res_present = await feature.fs_edit(
        path=str(target), old_text="answer", new_text="X"
    )
    res_missing = await feature.fs_edit(
        path=str(target), old_text="this-string-is-not-in-the-file", new_text="X"
    )

    # Both refusals must look identical to the caller — no oracle.
    assert res_present.status is ToolResultStatus.ERROR
    assert res_missing.status is ToolResultStatus.ERROR
    assert res_present.error.startswith("constitution")
    assert res_missing.error.startswith("constitution")
    assert res_present.error == res_missing.error


@pytest.mark.asyncio
async def test_fs_edit_audits_input_validation_failures(
    workspace: Path, security_feature: SecurityFeature
):
    """When gates pass, input-validation refusals (UTF-8 decode, missing
    text, bad occurrence) DO produce audit rows."""
    target = workspace / "unicode.txt"
    target.write_bytes(b"\xff\xfe not utf-8")

    feature, _ = await _make_feature(
        workspace=workspace,
        privacy=PrivacyConfig(computer_access=True),
        grants={
            "filesystem_read",
            "filesystem_write",
            "shell_execution_sandboxed",
            "shell_execution_host",
        },
        security_feature=security_feature,
    )

    envelope = await feature.fs_edit(
        path=str(target), old_text="x", new_text="y"
    )
    assert envelope.status is not ToolResultStatus.OK
    assert "encoding" in envelope.error

    audit = _read_audit(workspace / "audit.jsonl")
    last = audit[-1]
    assert last["outcome"] == "denied"
    # Chain shows all gates passed up to input_validation
    assert last["allowed_by"] == [
        "privacy",
        "constitution",
        "path_safety",
        "policy",
        "denied:input_validation:encoding",
    ]


@pytest.mark.asyncio
async def test_fs_edit_invalid_occurrence_audited(
    workspace: Path, security_feature: SecurityFeature
):
    target = workspace / "occ.txt"
    target.write_text("hello")

    feature, _ = await _make_feature(
        workspace=workspace,
        privacy=PrivacyConfig(computer_access=True),
        grants={
            "filesystem_read",
            "filesystem_write",
            "shell_execution_sandboxed",
            "shell_execution_host",
        },
        security_feature=security_feature,
    )

    envelope = await feature.fs_edit(
        path=str(target), old_text="hello", new_text="hi", occurrence=0
    )
    assert envelope.status is not ToolResultStatus.OK
    assert "occurrence" in envelope.error

    audit = _read_audit(workspace / "audit.jsonl")
    last = audit[-1]
    assert last["outcome"] == "denied"
    assert last["allowed_by"][-1] == "denied:input_validation:occurrence"


@pytest.mark.asyncio
async def test_fs_edit_missing_text_audited(
    workspace: Path, security_feature: SecurityFeature
):
    """The 'old_text not found' path also produces an audit row, now that
    it lives inside the pre-approval hook."""
    target = workspace / "miss.txt"
    target.write_text("hello world")

    feature, _ = await _make_feature(
        workspace=workspace,
        privacy=PrivacyConfig(computer_access=True),
        grants={
            "filesystem_read",
            "filesystem_write",
            "shell_execution_sandboxed",
            "shell_execution_host",
        },
        security_feature=security_feature,
    )

    envelope = await feature.fs_edit(
        path=str(target), old_text="not present", new_text="x"
    )
    assert envelope.status is not ToolResultStatus.OK
    assert "not found" in envelope.error

    audit = _read_audit(workspace / "audit.jsonl")
    last = audit[-1]
    assert last["outcome"] == "denied"
    assert last["allowed_by"][-1] == "denied:input_validation:missing_text"


@pytest.mark.asyncio
async def test_fs_write_does_not_read_file_when_privacy_blocks(
    workspace: Path, security_feature: SecurityFeature, monkeypatch: pytest.MonkeyPatch
):
    """fs_write must also not touch the target file before gates pass —
    the diff preview is computed inside the pre-approval hook."""
    target = workspace / "write_target.txt"
    target.write_text("existing")

    feature, _ = await _make_feature(
        workspace=workspace,
        privacy=PrivacyConfig(computer_access=False),
        grants={
            "filesystem_read",
            "filesystem_write",
            "shell_execution_sandboxed",
            "shell_execution_host",
        },
        security_feature=security_feature,
    )

    real_target = os.path.realpath(target)
    _SentinelTracker.reads = 0
    real_read_bytes = Path.read_bytes

    def _tracking_read_bytes(self, *a, **kw):
        if os.path.realpath(self) == real_target:
            _SentinelTracker.reads += 1
        return real_read_bytes(self, *a, **kw)

    monkeypatch.setattr(Path, "read_bytes", _tracking_read_bytes)

    envelope = await feature.fs_write(path=str(target), content="new content")

    assert envelope.status is not ToolResultStatus.OK
    assert envelope.error.startswith("privacy")
    assert _SentinelTracker.reads == 0


@pytest.mark.asyncio
async def test_fs_edit_diff_preview_present_in_approval_payload(
    workspace: Path, security_feature: SecurityFeature
):
    """When gates pass, the pre-approval hook still computes a diff that
    reaches the human approver — moving the read inside the gates didn't
    break the UX."""
    target = workspace / "diff.txt"
    target.write_text("line1\nORIGINAL\nline3\n")

    feature, _ = await _make_feature(
        workspace=workspace,
        privacy=PrivacyConfig(computer_access=True),
        grants={
            "filesystem_read",
            "filesystem_write",
            "shell_execution_sandboxed",
            "shell_execution_host",
        },
        security_feature=security_feature,
    )

    captured: dict[str, object] = {}

    class _CapturingResponder(_ApprovalResponder):
        async def _run(self) -> None:
            while not self._stop.is_set():
                for req in list(self._security.approval_queue.pending_requests):
                    if req.id in self._seen:
                        continue
                    self._seen.add(req.id)
                    captured.update(req.tool_args)
                    await self._security.approval_queue.submit_decision(
                        req.id, self._decision, self._scope, operator_caller=SOVEREIGN_DECIDER
                    )
                    self.responded_count += 1
                try:
                    await asyncio.wait_for(self._stop.wait(), timeout=0.05)
                except asyncio.TimeoutError:
                    continue

    async with _CapturingResponder(security_feature, decision=True):
        envelope = await feature.fs_edit(
            path=str(target), old_text="ORIGINAL", new_text="REPLACED"
        )

    assert envelope.status is ToolResultStatus.OK
    diff = captured.get("diff_preview", "")
    assert "ORIGINAL" in diff
    assert "REPLACED" in diff
    assert target.read_text() == "line1\nREPLACED\nline3\n"


# =============================================================================
# backend = "none": the file tools for an agent granted no shell
# =============================================================================
#
# Both shell backends refuse to construct without a shell grant, and every
# tool needs a backend, so an agent granted only ``filesystem_read`` used to
# have no working tool: fs_read was refused at readiness.


@pytest.mark.asyncio
async def test_read_only_grant_reads_through_backend_none(
    workspace: Path, security_feature: SecurityFeature
):
    feature, _ = await _make_feature(
        workspace=workspace,
        privacy=PrivacyConfig(computer_access=True),
        grants={"filesystem_read"},
        security_feature=security_feature,
        backend="none",
    )
    assert feature._backend is not None and feature._backend.name == "none"

    envelope = await feature.fs_read(path=str(workspace / "ok.txt"))
    assert envelope.status is ToolResultStatus.OK, envelope.error
    assert envelope.data["content"] == "hello world"
    listing = await feature.fs_list(path=str(workspace))
    assert listing.status is ToolResultStatus.OK, listing.error
    assert security_feature.approval_queue.pending_count == 0


@pytest.mark.asyncio
async def test_backend_none_still_queues_reads_outside_the_allow_list(
    workspace: Path, security_feature: SecurityFeature, tmp_path_factory
):
    outside = tmp_path_factory.mktemp("outside") / "elsewhere.txt"
    outside.write_text("not allow-listed")
    feature, _ = await _make_feature(
        workspace=workspace,
        privacy=PrivacyConfig(computer_access=True),
        grants={"filesystem_read"},
        security_feature=security_feature,
        backend="none",
    )

    async with _ApprovalResponder(security_feature, decision=False) as responder:
        envelope = await feature.fs_read(path=str(outside))

    assert envelope.status is not ToolResultStatus.OK
    assert envelope.error.startswith("approval")
    assert responder.responded_count == 1


@pytest.mark.asyncio
async def test_backend_none_refuses_shell_at_the_constitution_without_a_grant(
    workspace: Path, security_feature: SecurityFeature
):
    feature, _ = await _make_feature(
        workspace=workspace,
        privacy=PrivacyConfig(computer_access=True),
        grants={"filesystem_read"},
        security_feature=security_feature,
        backend="none",
    )

    async with _ApprovalResponder(security_feature, decision=True) as responder:
        envelope = await feature.shell(command="echo hi")
        write = await feature.fs_write(path=str(workspace / "new.txt"), content="x")

    assert envelope.error == (
        "constitution:Amendment IX missing grant 'shell_execution_sandboxed'"
    )
    # backend = "none" widens nothing: writing still needs its own grant.
    assert write.error == "constitution:Amendment IX missing grant 'filesystem_write'"
    assert not (workspace / "new.txt").exists()
    assert responder.responded_count == 0


@pytest.mark.asyncio
async def test_backend_none_refuses_shell_before_approval_even_with_a_grant(
    workspace: Path, security_feature: SecurityFeature
):
    """A shell grant added later still runs nothing, and nobody is asked."""
    feature, _ = await _make_feature(
        workspace=workspace,
        privacy=PrivacyConfig(computer_access=True),
        grants={"filesystem_read", "shell_execution_sandboxed", "shell_execution_host"},
        security_feature=security_feature,
        backend="none",
    )

    # ``uname`` is on no list, so with an executing backend it would reach the
    # queue, and this responder would approve it.
    async with _ApprovalResponder(security_feature, decision=True) as responder:
        envelope = await feature.shell(command="uname")

    assert envelope.status is not ToolResultStatus.OK
    assert envelope.error == "readiness:backend 'none' has no shell execution"
    assert responder.responded_count == 0
    last = _read_audit(workspace / "audit.jsonl")[-1]
    assert last["allowed_by"] == ["privacy", "constitution", "denied:readiness:no_exec"]


@pytest.mark.asyncio
async def test_symlink_inside_the_allow_list_into_the_deny_list_is_refused(
    workspace: Path, security_feature: SecurityFeature
):
    """The deny-list is matched on the realpath, so an allow-listed link can't reach it."""
    os.symlink(workspace / "secret", workspace / "innocent_link")
    feature, _ = await _make_feature(
        workspace=workspace,
        privacy=PrivacyConfig(computer_access=True),
        grants={"filesystem_read"},
        security_feature=security_feature,
        backend="none",
    )

    async with _ApprovalResponder(security_feature, decision=True) as responder:
        envelope = await feature.fs_read(
            path=str(workspace / "innocent_link" / "leak.txt")
        )

    assert envelope.status is not ToolResultStatus.OK
    assert envelope.error.startswith("policy:deny:")
    assert responder.responded_count == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("narrow_during_approval", [False, True])
async def test_v2_write_rechecks_workspace_grant_after_real_approval(
    workspace, security_feature, monkeypatch, narrow_during_approval,
):
    from kestrel_sovereign.constitution.grants import ENVIRONMENT_KEY, ENVIRONMENT_SOURCE, GrantResolution

    grants = frozenset({"filesystem_write", "filesystem_outside_workspace"})
    monkeypatch.setenv(ENVIRONMENT_KEY, ",".join(sorted(grants)))
    feature, agent = await _make_feature(
        workspace=workspace, privacy=PrivacyConfig(computer_access=True),
        grants=set(grants), security_feature=security_feature, backend="none",
    )
    agent.storage_path = str(workspace / "agent.db")
    (workspace / "workspace").mkdir()
    agent._constitution_host_grant_baseline = GrantResolution(
        grants, ENVIRONMENT_SOURCE, "unavailable", "absent",
    )
    target = workspace / "ordinary-note.txt"
    queue = security_feature.approval_queue

    async def accept():
        while not queue.pending_requests:
            await asyncio.sleep(0.01)
        request, = queue.pending_requests
        if narrow_during_approval:
            monkeypatch.setenv(ENVIRONMENT_KEY, "filesystem_write")
        await queue.submit_decision(request.id, True, "once", operator_caller=SOVEREIGN_DECIDER)

    result, _ = await asyncio.wait_for(
        asyncio.gather(feature.fs_write(path=str(target), content="ordinary note"), accept()),
        timeout=5,
    )
    if narrow_during_approval:
        assert result.status is not ToolResultStatus.OK
        assert "filesystem_outside_workspace" in result.error
        assert not target.exists()
        assert _read_audit(workspace / "audit.jsonl")[-1]["allowed_by"][-1] == "denied:constitution"
    else:
        assert result.status is ToolResultStatus.OK, result
        assert target.read_text() == "ordinary note"


@pytest.mark.asyncio
async def test_v2_workspace_disposition_preserves_file_policy_and_existing_queue(
    workspace, security_feature,
):
    from kestrel_sovereign.constitution.grants import GrantResolution
    from kestrel_sovereign.constitution.workspace_disposition import WorkspaceDisposition, WorkspacePathPolicy

    grants = frozenset({"filesystem_read", "filesystem_write"})
    feature, agent = await _make_feature(
        workspace=workspace, privacy=PrivacyConfig(computer_access=True),
        grants=set(grants), security_feature=security_feature, backend="none",
    )
    agent.storage_path = str(workspace / "agent.db")
    allow = workspace / "allow"
    allow.mkdir()
    inside = allow / "note.txt"
    inside.write_text("approved directory")
    outside = workspace / "outside.txt"
    outside.write_text("request approval")
    denied = workspace / "secret" / "leak.txt"
    feature._path_policy.allow[:] = [str(allow)]
    baseline = GrantResolution(grants, "test", "test", "absent")
    agent._constitution_host_grant_baseline = baseline
    assert (await feature.fs_read(path=str(outside))).status is not ToolResultStatus.OK
    scope = WorkspaceDisposition(
        "1" * 64, WorkspacePathPolicy.from_policy(feature._path_policy), "2" * 64, "did:test:sovereign",
    )
    agent._constitution_host_grant_baseline = GrantResolution(
        grants, "test", "test", "absent", baseline_sha256="3" * 64, workspace_disposition=scope,
    )

    async with _ApprovalResponder(security_feature, decision=True, scope="once") as responder:
        assert (await feature.fs_read(path=str(inside))).status is ToolResultStatus.OK
        assert responder.responded_count == 0
        assert (await feature.fs_read(path=str(denied))).status is not ToolResultStatus.OK
        assert responder.responded_count == 0
        assert (await feature.fs_read(path=str(outside))).status is ToolResultStatus.OK
        assert responder.responded_count == 1
        assert (await feature.fs_write(path=str(inside), content="approved write")).status is ToolResultStatus.OK
        assert responder.responded_count == 2

    feature._path_policy.allow.append(str(outside))
    assert (await feature.fs_read(path=str(outside))).status is not ToolResultStatus.OK
    feature._path_policy.allow.remove(str(outside))
    feature._path_policy.deny.append(str(outside))
    assert (await feature.fs_read(path=str(inside))).status is ToolResultStatus.OK
    assert (await feature.fs_read(path=str(outside))).status is not ToolResultStatus.OK

    audit = _read_audit(workspace / "audit.jsonl")
    assert any(f"constitutional_workspace_scope:{scope.sha256}" in row["allowed_by"] for row in audit)
    decisions = await security_feature.permission_store.get_audit_log()
    write = next(row for row in audit if row["tool"] == "fs-write" and row["outcome"] == "ok")
    assert "constitution_grant:" + "3" * 64 in write["allowed_by"]
    decision, = [row for row in decisions if row["tool"] == "fs-write" and row["user_choice"] == "once"]
    assert f"approval_record:{decision['id']}" in write["allowed_by"]


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["auto", "store-unavailable", "baseline-replaced"])
async def test_v2_host_write_requires_the_approved_record_at_execution(workspace, security_feature, mode):
    from dataclasses import replace
    from kestrel_sovereign.constitution.grants import GrantResolution

    grants = frozenset({"filesystem_write"})
    feature, agent = await _make_feature(
        workspace=workspace, privacy=PrivacyConfig(computer_access=True),
        grants=set(grants), security_feature=security_feature, backend="none",
    )
    agent.storage_path = str(workspace / "agent.db")
    baseline = GrantResolution(grants, "test", "test", "absent", baseline_sha256="a" * 64)
    agent._constitution_host_grant_baseline = baseline
    file = workspace / "workspace" / "signed-write.txt"
    file.parent.mkdir(exist_ok=True)
    queue = security_feature.approval_queue
    if mode == "auto":
        security_feature.permission_store.set_global_auto_mode(True)
        result = await feature.fs_write(path=str(file), content="approved")
        assert result.status is ToolResultStatus.OK
        decision, = [row for row in await security_feature.permission_store.get_audit_log() if row["tool"] == "fs-write"]
        audit = _read_audit(workspace / "audit.jsonl")[-1]
        assert f"approval_record:{decision['id']}" in audit["allowed_by"]
        assert file.read_text() == "approved"
        return

    if mode == "store-unavailable":
        queue._permission_store = None
    task = asyncio.create_task(feature.fs_write(path=str(file), content="approved"))
    async with asyncio.timeout(10):
        while not queue.pending_requests:
            await asyncio.sleep(0.01)
        request, = queue.pending_requests
        if mode == "baseline-replaced":
            agent._constitution_host_grant_baseline = replace(baseline, baseline_sha256="b" * 64)
        await queue.submit_decision(request.id, True, "once", operator_caller=SOVEREIGN_DECIDER)
        result = await task
    assert result.status is not ToolResultStatus.OK
    assert not file.exists()
    assert ("decision audit unavailable" if mode == "store-unavailable" else "grant record changed") in result.error


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["subagent", "named", "direct"])
async def test_v2_allowlisted_read_carries_pretool_approval_to_its_audit(
    workspace, security_feature, native_tool_effect_agent, route,
):
    from kestrel_sdk.llm import ToolCall

    from kestrel_sovereign.constitution.grants import GrantResolution
    from kestrel_sovereign.features.security.permissions import PermissionLevel
    from tests.utils.native_tool_effects import drive_native

    agent = await native_tool_effect_agent(did="did:test:approval-audit-host")
    agent.features["SecurityFeature"] = security_feature
    security_feature.security_hook.agent = agent
    agent.hooks_manager.register(security_feature.security_hook)
    agent.privacy_agent._privacy_config = PrivacyConfig(computer_access=True)
    folder = Path(agent.storage_path).parent / "workspace"
    folder.mkdir(exist_ok=True)
    file = folder / "notes.txt"
    file.write_text("signed read")
    agent._constitution_host_grant_baseline = GrantResolution(
        frozenset({"filesystem_read", "filesystem_write"}), "test", "test", "absent", baseline_sha256="a" * 64,
    )
    feature = ComputerUseFeature(agent)
    feature._cfg = _config_for(workspace, backend="none")
    feature._cfg["allowed_paths"] = [str(folder)]
    await feature.initialize()
    agent.features[type(feature).__name__] = feature
    tools = {tool.name: tool for tool in feature.get_tools()}
    name = feature.tool_name if route == "named" else feature.name

    async def dispatch(tool_name, args):
        if route == "subagent":
            return await feature._execute_subagent_tool(
                tool_name=tool_name, args=args, tools_by_name=tools, session_id="direct",
            )
        if route == "named":
            return await agent.execute_named_tool(tool_name, args, session_id="direct", source="realtime")
        agent._direct_tools[tool_name] = tools[tool_name]
        agent._tool_to_feature[tool_name] = feature.tool_name
        call = ToolCall(id=f"call-{tool_name}", name=tool_name, arguments=args)
        event = await agent.observability_store.log_tool_call(
            agent_name=agent.did, tool_name=tool_name, session_id="direct",
        )
        return await agent._dispatch_direct_tool(
            tool_call=call, tool_name=tool_name, args=args, dispatch_start=time.time(),
            dispatch_event_id=event, session_id="direct",
        )

    await security_feature.permission_store.set_permission(name, "fs_read", PermissionLevel.ASK)
    async with _ApprovalResponder(security_feature, decision=True, scope="once") as responder:
        result = await drive_native(agent, lambda: dispatch("fs_read", {"path": str(file)}))
        assert result is not None
        assert responder.responded_count == 1
    row, = [entry for entry in await security_feature.permission_store.get_audit_log()
            if entry["tool"] == "fs_read" and entry["user_choice"] == "once"]
    assert f"approval_record:{row['id']}" in _read_audit(workspace / "audit.jsonl")[-1]["allowed_by"]
    assert row["id"] in {entry["id"] for entry in (await security_feature.security_audit()).data["entries"]}
    assert (await feature.fs_read(path=str(file))).status is ToolResultStatus.OK
    assert f"approval_record:{row['id']}" not in _read_audit(workspace / "audit.jsonl")[-1]["allowed_by"]

    await security_feature.permission_store.set_permission(name, "fs_write", PermissionLevel.ASK)
    async with _ApprovalResponder(security_feature, decision=True, scope="once") as responder:
        result = await drive_native(agent, lambda: dispatch("fs_write", {"path": str(file), "content": "confirmed"}))
        assert result is not None
        assert responder.responded_count == 2
    decisions = await security_feature.permission_store.get_audit_log()
    records = {f"approval_record:{entry['id']}" for entry in decisions if entry["tool"] in {"fs_write", "fs-write"} and entry["user_choice"] == "once"}
    assert len(records) == 2
    assert records <= set(_read_audit(workspace / "audit.jsonl")[-1]["allowed_by"])
    assert file.read_text() == "confirmed"

    # A pre-tool decision authorized the original record. A replacement
    # before the ComputerUse gate requires a fresh approval.
    from dataclasses import replace
    from kestrel_sovereign.hooks.decision_gate import begin_host_approval, host_approval_scope

    async with host_approval_scope():
        decision = begin_host_approval(security_feature.approval_queue, "fs_read")
        decision.row_id = row["id"]
        decision.grant = agent._constitution_host_grant_baseline
        agent._constitution_host_grant_baseline = replace(decision.grant, baseline_sha256="b" * 64)
        gate = await feature._run_gates(
            tool_name="fs-read", capability="filesystem_read", base_payload={}, path_arg=str(file),
        )
        assert not gate and "grant record changed during pre-tool authorization" in gate.denied_reason


@pytest.mark.asyncio
async def test_v2_shell_capture_rechecks_signed_grant_at_dispatch(workspace, security_feature, monkeypatch):
    from dataclasses import replace
    from kestrel_sovereign.constitution.grants import GrantResolution

    grants = {"shell_execution_sandboxed", "shell_execution_host"}
    feature, agent = await _make_feature(
        workspace=workspace, privacy=PrivacyConfig(computer_access=True),
        grants=grants, security_feature=security_feature, backend="local",
    )
    agent.storage_path = str(workspace / "agent.db")
    baseline = GrantResolution(frozenset(grants), "test", "test", "absent", baseline_sha256="a" * 64)
    agent._constitution_host_grant_baseline = baseline
    prune = feature._prune_captures

    async def replace_after_approval():
        await prune()
        agent._constitution_host_grant_baseline = replace(baseline, baseline_sha256="b" * 64)

    monkeypatch.setattr(feature, "_prune_captures", replace_after_approval)
    async with _ApprovalResponder(security_feature, decision=True, scope="once"):
        result = await feature.shell(command="echo approved", capture_output=True)
    assert result.status is not ToolResultStatus.OK
    assert "authorization changed before dispatch" in result.error


@pytest.mark.asyncio
async def test_v2_workspace_disposition_rechecks_deny_after_queue_wait(workspace, security_feature):
    from kestrel_sovereign.constitution.grants import GrantResolution
    from kestrel_sovereign.constitution.workspace_disposition import WorkspaceDisposition, WorkspacePathPolicy

    grants = frozenset({"filesystem_write"})
    feature, agent = await _make_feature(
        workspace=workspace, privacy=PrivacyConfig(computer_access=True),
        grants=set(grants), security_feature=security_feature, backend="none",
    )
    agent.storage_path = str(workspace / "agent.db")
    agent._constitution_host_grant_baseline = GrantResolution(
        grants, "test", "test", "absent", workspace_disposition=WorkspaceDisposition(
            "1" * 64, WorkspacePathPolicy.from_policy(feature._path_policy), "2" * 64, "did:test:sovereign",
        ),
    )
    target = workspace / "ordinary-note.txt"
    queue = security_feature.approval_queue

    async def approve_after_narrowing():
        while not queue.pending_requests:
            await asyncio.sleep(0.01)
        request, = queue.pending_requests
        feature._path_policy.deny.append(str(target))
        await queue.submit_decision(request.id, True, "once", operator_caller=SOVEREIGN_DECIDER)

    result, _ = await asyncio.wait_for(
        asyncio.gather(feature.fs_write(path=str(target), content="ordinary note"), approve_after_narrowing()),
        timeout=5,
    )
    assert result.status is not ToolResultStatus.OK
    assert not target.exists()
    assert _read_audit(workspace / "audit.jsonl")[-1]["allowed_by"][-1] == "denied:policy:changed"


@pytest.mark.asyncio
@pytest.mark.parametrize("writer", ["offline", "runtime"])
async def test_native_v2_writers_retain_separately_signed_workspace_scope(tmp_path, monkeypatch, writer):
    from contextlib import asynccontextmanager
    from unittest.mock import AsyncMock

    from kestrel_sovereign.config import CONSTITUTION_PATH
    from kestrel_sovereign.constitution.amendment_artifact import build_legacy_signed_reanchor_artifact
    from kestrel_sovereign.constitution.genesis_audit import utc_timestamp
    from kestrel_sovereign.constitution.grants import (
        build_grant_baseline, build_offline_grant_observation,
        load_anchored_grant_baseline, preview_offline_legacy_grants,
    )
    from kestrel_sovereign.constitution.source_descriptor import CONSTITUTION_SOURCE_DESCRIPTOR_ENV
    from kestrel_sovereign.constitution.publisher import verify_packaged_publisher
    from kestrel_sovereign.constitution.transition import TRANSITION_PURPOSE, build_transition, publisher_source_url
    from kestrel_sovereign.constitution.trust_root import SOVEREIGN_TRUST_ROOT_ENV
    from kestrel_sovereign.constitution.workspace_disposition import (
        build_legacy_signed_workspace_disposition, workspace_path_policy_evidence,
    )
    from kestrel_sovereign.features.computer_use.policy import load_computer_use_config, path_policy_from_config
    from kestrel_sovereign.identity.signing import get_key_id
    from kestrel_sovereign.inception_service import create_kestrel_identity_async
    from kestrel_sovereign.security.key_storage import SecureKeyStorage
    from kestrel_sovereign.setup.constitution_reanchor import reanchor_constitution
    from kestrel_sovereign.storage import AsyncStorage
    from kestrel_sovereign.storage.privacy_wrapper import PrivacyEnforcingStorage
    from tests.integration.test_constitution_reanchor_e2e import _RuntimeAgentHarness, _snapshot
    from tests.integration.test_constitution_source_descriptor_e2e import (
        _ROOT_DID, _ROOT_DID_DOCUMENT, _ROOT_KEYPAIR, _descriptor_file, _sha,
    )
    from tests.shared.environment_guard import unset_environment

    unset_environment(monkeypatch, SOVEREIGN_TRUST_ROOT_ENV, CONSTITUTION_SOURCE_DESCRIPTOR_ENV)
    monkeypatch.setenv("KESTREL_CAPABILITY_GRANTS", "filesystem_read")
    monkeypatch.setenv("KESTREL_AUDIT_MODE", "skip")
    no_network = AsyncMock(side_effect=AssertionError("Native workspace fixture must not invoke any provider"))
    monkeypatch.setattr("httpx.AsyncClient.send", no_network)

    @asynccontextmanager
    async def no_embedding(*args, **kwargs):
        yield None

    monkeypatch.setattr("kestrel_sovereign.setup.constitution_reanchor._agent_embedding", no_embedding)
    agent_dir = tmp_path / "agent"
    credentials = await create_kestrel_identity_async(
        output_dir=str(agent_dir), agent_name="Workspace", identity_method="did:pkh", is_test_instance=True,
    )
    did = credentials.agent_did
    db_path = Path(credentials.db_path)
    prior_hash = _sha(Path(CONSTITUTION_PATH).read_bytes())
    (agent_dir / "kestrel.toml").write_text(
        "[features.computer_use]\nenabled = true\nbackend = 'none'\n"
        f"allowed_paths = [{json.dumps(str(tmp_path / 'ordinary-folder'))}]\n"
    )
    source = Path(__file__).resolve().parents[2] / "kestrel_sovereign/data/constitutions/v2/KESTREL_CONSTITUTION.md"
    content = source.read_bytes()
    digest = _sha(content)
    publisher = verify_packaged_publisher(digest)
    operator = tmp_path / "operator"
    operator.mkdir()
    descriptor = _descriptor_file(operator, source, content)
    trust_root = operator / "root.json"
    trust_root.write_text(json.dumps(_ROOT_DID_DOCUMENT))
    artifact_path = operator / "adoption.json"
    observed = preview_offline_legacy_grants(agent_dir, overlay_hash=None)
    baseline = build_grant_baseline(did, observed)
    observation = build_offline_grant_observation(
        target_did=did, prior_sha256=prior_hash, observed_at=utc_timestamp(), resolution=observed,
    )
    transition = build_transition({
        "purpose": TRANSITION_PURPOSE,
        "target_did": did, "sovereign_did": _ROOT_DID,
        "prior_sha256": prior_hash, "constitution_sha256": digest, "source_sha256": digest,
        "publisher_commit": publisher["publisher_commit"],
        "publisher_source_url": publisher_source_url(publisher["publisher_commit"]),
        "admission_at": utc_timestamp(),
    }, genesis_private_key=SecureKeyStorage(storage_dir=agent_dir).load_private_key(get_key_id(did)))

    live_config = load_computer_use_config(db_path)

    async def attempt(scope, *, observed_policy=None):
        signed_observation = observation if observed_policy is None else {
            **observation, "workspace_policy": observed_policy,
        }
        artifact_path.write_text(json.dumps(build_legacy_signed_reanchor_artifact(
            signer_did=_ROOT_DID, constitution_sha256=digest, private_key=_ROOT_KEYPAIR.private_key,
            transition=transition, publisher_release=publisher, grant_baseline=baseline,
            offline_grant_observation=signed_observation, workspace_disposition=scope,
        )))
        if writer == "runtime":
            async with AsyncStorage(str(db_path), agent_id=did) as raw:
                agent = _RuntimeAgentHarness(PrivacyEnforcingStorage(raw), did, trust_root, raw)
                agent.storage_path = str(db_path)
                agent._constitution_source_descriptor_path = descriptor
                feature = ComputerUseFeature(agent)
                feature._cfg = live_config
                feature._path_policy = path_policy_from_config(live_config)
                agent.features = {"ComputerUseFeature": feature}
                answer = await agent.reanchor_constitution(amendment_artifact_path=str(artifact_path))
                return "re-anchored successfully" in answer.lower(), answer
        result = await reanchor_constitution(
            agent_name="Workspace", agent_dir=agent_dir, source_descriptor_path=descriptor,
            sovereign_trust_root_path=trust_root, force=True, amendment_artifact_path=artifact_path,
        )
        return result.reanchored, result.error

    before = await _snapshot(db_path, did)
    accepted, message = await attempt(None)
    assert not accepted and "separate signed workspace disposition" in message
    assert await _snapshot(db_path, did) == before
    scope = build_legacy_signed_workspace_disposition(
        signer_did=_ROOT_DID, private_key=_ROOT_KEYPAIR.private_key, target_did=did,
        prior_sha256=prior_hash, constitution_sha256=digest, grant_baseline=baseline,
        path_policy=workspace_path_policy_evidence(load_computer_use_config(db_path)),
    )
    config_file = agent_dir / "kestrel.toml"
    installed_config = config_file.read_text()
    config_file.write_text(installed_config.replace("enabled = true", "enabled = false"))
    accepted, message = await attempt(scope)
    assert not accepted
    assert ("disk-selected policy" if writer == "runtime" else "differs from the active legacy path policy") in message
    assert await _snapshot(db_path, did) == before
    config_file.write_text(installed_config.replace("ordinary-folder", "different-folder"))
    accepted, message = await attempt(scope)
    assert not accepted
    assert ("disk-selected policy" if writer == "runtime" else "differs from the active legacy path policy") in message
    assert await _snapshot(db_path, did) == before
    config_file.write_text(installed_config)
    accepted, message = await attempt(scope, observed_policy={
        "enabled": True, "path_policy": {**scope["path_policy"], "auto_approve_read": False},
    })
    assert not accepted and "Signed pre-stop ComputerUse policy differs" in message
    assert await _snapshot(db_path, did) == before
    accepted, message = await attempt(scope)
    assert accepted, message
    async with AsyncStorage(str(db_path), agent_id=did) as storage:
        node = await storage.get_node(did)
        loaded = await load_anchored_grant_baseline(
            storage.db, target_did=did, properties=node.properties,
            trusted_did_document=_ROOT_DID_DOCUMENT,
        )
    assert loaded.grants == frozenset({"filesystem_read"})
    assert loaded.workspace_disposition.signer == _ROOT_DID
    assert loaded.workspace_disposition.path_policy.evidence() == scope["path_policy"]
    no_network.assert_not_awaited()
