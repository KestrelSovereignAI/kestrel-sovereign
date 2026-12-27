"""ComputerUse as the first effect-boundary adopter (#4096, ruling R11).

Each ComputerUse tool marks its boundary after ``_run_gates`` returns allowed
and before its first backend call. These tests drive ``shell`` through the
direct-tool door with the real effect journal, the door the 2026-11-14 turn
was lost on:

* test 5: a raise before the mark is a known failure. The model sees the
  exception's type, the claim is ``RETURNED_ERROR``, and the turn goes on.
* #4495: a refusal ``shell`` makes before its gates (an unterminated quote,
  an empty command, an invalid ``timeout`` or ``capture_output``) leaves
  exactly one denied audit row and a failure, and the turn goes on.
* test 6: a raise in the backend call, after the mark, is uncertain and
  fences the turn.
* test 7: the same tool without its declaration keeps the original rule.
* test 9: an approval whose waiting call ended with an exception, approved
  late with any scope, runs nothing.

That an escaping gate exception is what fenced the 2026-11-14 turn is
reproduced, not observed: no stored record keeps that exception.
"""

import asyncio
import errno
from pathlib import Path
from types import SimpleNamespace

import pytest

from kestrel_sdk.llm.response import ToolCall
from kestrel_sovereign.features.computer_use.feature import ComputerUseFeature
from kestrel_sovereign.features.security.approval_queue import ApprovalQueue, ApprovalStatus
from kestrel_sovereign.features.security.permissions import PermissionLevel, PermissionStore
from kestrel_sovereign.tools import effect_journal
from kestrel_sovereign.tools.effect_journal import (
    ToolEffectOutcomeUnconfirmed, current_tool_effect_turn,
)
from tests.unit.test_computer_use_feature import _audit_rows, _f137_config
from tests.utils.native_tool_effects import drive_native
from tests.shared.approval_deciders import SOVEREIGN_DECIDER


pytestmark = pytest.mark.timeout(60)

_SESSION = "sess-4096"


async def _computer_use_agent(native_tool_effect_agent, tmp_path: Path, monkeypatch, *, did: str):
    """A real Agent and journal with ComputerUse mounted as direct tools.

    Returns the agent, the feature and the argv of every backend execution.
    """
    (tmp_path / "proj").mkdir()
    agent = await native_tool_effect_agent(did=did)
    agent.privacy_agent._privacy_config.computer_access = True
    agent.granted_capabilities = frozenset({"shell_execution_sandboxed", "shell_execution_host"})
    feature = ComputerUseFeature(agent)
    feature._cfg = _f137_config(tmp_path)
    await feature.initialize()
    agent.features[type(feature).__name__] = feature
    agent._register_explored_feature_tools(feature)

    executed: list[list[str]] = []
    real_exec = feature._backend.exec

    async def recording_exec(argv, **kwargs):
        executed.append(list(argv))
        return await real_exec(argv, **kwargs)

    monkeypatch.setattr(feature._backend, "exec", recording_exec)
    return agent, feature, executed


async def _shell(agent, call_id: str, command: str, **arguments):
    return await agent._dispatch_tool_call(
        ToolCall(id=call_id, name="shell", arguments={"command": command, **arguments}),
        features_by_tool_name={}, known_tools={"shell"}, messages=[], iteration=0,
        user_message="", session_id=_SESSION,
    )


async def _claims(agent):
    return await agent.tool_effect_store.database.fetchall(
        "SELECT state FROM tool_effect_claims ORDER BY rowid")


async def _dispatch_rows(agent):
    return await agent.tool_effect_store.database.fetchall(
        "SELECT tool_name, result_status, error_class FROM a2a_tool_dispatches ORDER BY id")


def _name_too_long():
    """What ``evaluate_argv_paths`` raised on 2026-11-14 for a 372-byte token."""
    return OSError(errno.ENAMETOOLONG, "File name too long", "x" * 372)


def test_every_computer_use_tool_declares_its_boundary():
    """The declaration reaches the AgentTool the direct door selects."""
    tools = ComputerUseFeature(SimpleNamespace(did="did:test:declarations")).get_tools()
    assert {tool.name: tool.declares_effect_boundary for tool in tools} == {
        "fs_read": True, "fs_list": True, "fs_write": True, "fs_edit": True, "shell": True,
    }


@pytest.mark.asyncio
async def test_a_raise_before_the_mark_is_a_known_failure_on_the_direct_door(
    tmp_path, monkeypatch, native_tool_effect_agent,
):
    """Test 5, in the 2026-11-14 shape: a gate exception that escapes
    ``_run_gates``, as one did before #4104 caught it. The claim is
    ``RETURNED_ERROR``, the turn is not fenced, the next call runs, and the
    model and the dispatch row name the exception's type."""
    agent, feature, executed = await _computer_use_agent(
        native_tool_effect_agent, tmp_path, monkeypatch, did="did:test:boundary-5")
    command, expected = "echo hi", "OSError"
    real_run_gates = feature._run_gates
    gate_calls = []

    async def raising_once(**kwargs):
        gate_calls.append(kwargs["tool_name"])
        if len(gate_calls) == 1:
            raise _name_too_long()
        return await real_run_gates(**kwargs)

    monkeypatch.setattr(feature, "_run_gates", raising_once)
    seen = {}

    async def turn():
        seen["first"] = await _shell(agent, "tc-first", command)
        seen["unconfirmed"] = list(current_tool_effect_turn(agent).unconfirmed)
        seen["next"] = await _shell(agent, "tc-next", "echo next")

    await drive_native(agent, turn)

    assert seen["first"]["success"] is False
    assert seen["first"]["error"].startswith(f"{expected}: "), seen["first"]
    assert seen["unconfirmed"] == []
    assert seen["next"]["status"] == "ok", seen["next"]
    assert seen["next"]["data"]["stdout"] == "next\n"
    assert executed == [["echo", "next"]]
    assert await _claims(agent) == [("RETURNED_ERROR",), ("RETURNED_OK",)]
    assert await _dispatch_rows(agent) == [
        ("shell", "error", expected), ("shell", "success", None),
    ]


_ARGS_ECHO_HI = {"argv": ["echo", "hi"], "binary": "echo", "backend": "local"}


@pytest.mark.parametrize(
    "arguments, label, error, reason, audit_args",
    [
        pytest.param(
            {"command": "echo 'unterminated"},
            "parse_error",
            "ValueError: No closing quotation",
            "parse_error:ValueError: No closing quotation",
            {"command": "echo 'unterminated", "backend": "local", "timeout": 60, "capture_output": False},
            id="unterminated_quote",
        ),
        pytest.param(
            {"command": "   "},
            "empty_command",
            "empty command",
            "empty command",
            {"argv": [], "backend": "local", "timeout": 60, "capture_output": False},
            id="empty_command",
        ),
        pytest.param(
            {"command": "echo hi", "timeout": "soon"},
            "invalid_argument",
            "timeout must be an integer number of seconds, got 'soon'",
            "timeout must be an integer number of seconds, got 'soon'",
            {**_ARGS_ECHO_HI, "timeout": "soon", "capture_output": False},
            id="non_integer_timeout",
        ),
        pytest.param(
            {"command": "echo hi", "timeout": 0},
            "invalid_argument",
            "timeout must be a positive number of seconds, got 0",
            "timeout must be a positive number of seconds, got 0",
            {**_ARGS_ECHO_HI, "timeout": 0, "capture_output": False},
            id="non_positive_timeout",
        ),
        pytest.param(
            {"command": "echo hi", "capture_output": "maybe"},
            "invalid_argument",
            "capture_output must be a boolean, got 'maybe'",
            "capture_output must be a boolean, got 'maybe'",
            {**_ARGS_ECHO_HI, "timeout": 60, "capture_output": "maybe"},
            id="unrecognised_capture_output",
        ),
    ],
)
@pytest.mark.asyncio
async def test_a_refusal_before_the_gates_leaves_one_denied_row_on_the_direct_door(
    tmp_path, monkeypatch, native_tool_effect_agent, arguments, label, error, reason, audit_args,
):
    """#4495. ``shell`` refuses these before ``_run_gates`` runs. Each leaves
    exactly one audit row, ``denied:<label>`` with the arguments as far as
    they were parsed (no ``binary`` when there is no first word), and the
    model gets a failure. The turn is not fenced: the next call runs."""
    agent, feature, executed = await _computer_use_agent(
        native_tool_effect_agent, tmp_path, monkeypatch, did=f"did:test:pre-gate-{label}")
    seen = {}

    async def turn():
        seen["refused"] = await _shell(agent, "tc-refused", **arguments)
        seen["rows"] = _audit_rows(tmp_path) if (tmp_path / "audit.jsonl").exists() else []
        seen["unconfirmed"] = list(current_tool_effect_turn(agent).unconfirmed)
        seen["next"] = await _shell(agent, "tc-next", "echo next")

    await drive_native(agent, turn)

    assert len(seen["rows"]) == 1, seen["rows"]
    [row] = seen["rows"]
    assert seen["refused"]["success"] is False
    assert seen["refused"]["error"] == reason, seen["refused"]
    assert row["tool"] == "shell"
    assert row["outcome"] == "denied"
    assert row["allowed_by"] == [f"denied:{label}"]
    assert row["error"] == error
    assert row["args"] == audit_args
    assert seen["unconfirmed"] == []
    assert seen["next"]["status"] == "ok", seen["next"]
    assert executed == [["echo", "next"]]
    assert await _claims(agent) == [("RETURNED_ERROR",), ("RETURNED_OK",)]


async def _fail_audit_writes(_record):
    raise OSError(errno.ENOSPC, "No space left on device")


@pytest.mark.asyncio
async def test_a_raise_in_the_backend_call_after_the_mark_fences_the_turn(
    tmp_path, monkeypatch, native_tool_effect_agent,
):
    """Test 6. The raise is injected in the backend call itself. ``shell``
    audits a backend error and returns it, so the audit write fails too and
    the exception leaves the tool after the mark: ``UNCONFIRMED``, and the
    turn refuses its next call."""
    agent, feature, executed = await _computer_use_agent(
        native_tool_effect_agent, tmp_path, monkeypatch, did="did:test:boundary-6")

    async def failing_exec(argv, **_kwargs):
        executed.append(list(argv))
        raise OSError(errno.EIO, "Input/output error")

    monkeypatch.setattr(feature._backend, "exec", failing_exec)
    monkeypatch.setattr(feature._audit, "write", _fail_audit_writes)
    seen = {}

    async def turn():
        with pytest.raises(ToolEffectOutcomeUnconfirmed):
            await _shell(agent, "tc-first", "echo hi")
        seen["unconfirmed"] = len(current_tool_effect_turn(agent).unconfirmed)
        with pytest.raises(ToolEffectOutcomeUnconfirmed):
            await _shell(agent, "tc-next", "echo next")

    with pytest.raises(ToolEffectOutcomeUnconfirmed):
        await drive_native(agent, turn)

    assert seen["unconfirmed"] == 1
    assert executed == [["echo", "hi"]]
    assert await _claims(agent) == [("UNCONFIRMED",)]


@pytest.mark.asyncio
async def test_without_its_declaration_the_same_raise_is_uncertain(
    tmp_path, monkeypatch, native_tool_effect_agent,
):
    """Test 7. The test 5 gate exception, from ``shell`` with its declaration
    removed: ``UNCONFIRMED`` and fenced, as before R11. Only the declaration
    differs, so the exemption does not come from the exception's type."""
    assert effect_journal.method_declares_effect_boundary(ComputerUseFeature.shell)
    monkeypatch.delattr(ComputerUseFeature.shell, effect_journal._EFFECT_BOUNDARY_DECLARATION)
    agent, feature, executed = await _computer_use_agent(
        native_tool_effect_agent, tmp_path, monkeypatch, did="did:test:boundary-7")

    async def raising_gates(**_kwargs):
        raise _name_too_long()

    monkeypatch.setattr(feature, "_run_gates", raising_gates)
    seen = {}

    async def turn():
        with pytest.raises(ToolEffectOutcomeUnconfirmed):
            await _shell(agent, "tc-first", "echo hi")
        seen["unconfirmed"] = len(current_tool_effect_turn(agent).unconfirmed)

    with pytest.raises(ToolEffectOutcomeUnconfirmed):
        await drive_native(agent, turn)

    assert seen["unconfirmed"] == 1
    assert executed == []
    assert await _claims(agent) == [("UNCONFIRMED",)]


@pytest.mark.parametrize("scope", ["once", "session", "always"])
@pytest.mark.parametrize("escapes", [False, True])
@pytest.mark.asyncio
async def test_approving_an_orphaned_request_runs_nothing(
    tmp_path, monkeypatch, native_tool_effect_agent, scope, escapes,
):
    """Test 9. The call queues a real approval and its waiting call ends with
    an exception. ``_request_approval`` turns that into a refusal; with
    ``escapes`` the exception instead leaves the tool before the mark. The
    request stays pending, orphaned. Approving it later, with any scope,
    records the decision and runs nothing, and the call's claim stays
    ``RETURNED_ERROR``."""
    agent, feature, executed = await _computer_use_agent(
        native_tool_effect_agent, tmp_path, monkeypatch,
        did=f"did:test:boundary-9-{scope}-{escapes}")
    store = PermissionStore(str(tmp_path / "permissions.db"))
    await store.initialize()
    queue = ApprovalQueue(permission_store=store)
    monkeypatch.setattr(feature, "_get_security_feature",
        lambda: SimpleNamespace(approval_queue=queue, permission_store=store))
    queued = []

    async def lose_the_waiter(request):
        queued.append(request)
        raise RuntimeError("approval channel lost")

    monkeypatch.setattr(queue, "_notify_request_added", lose_the_waiter)
    if escapes:
        real_run_gates = feature._run_gates

        async def gates_letting_the_error_escape(**kwargs):
            outcome = await real_run_gates(**kwargs)
            assert not outcome and outcome.denied_reason == "approval:error"
            raise RuntimeError("approval wait failed")

        monkeypatch.setattr(feature, "_run_gates", gates_letting_the_error_escape)
    seen = {}

    async def turn():
        # ``printf`` is not auto-approved, so the call is sent to the queue.
        seen["result"] = await _shell(agent, "tc-approval", "printf hi")
        seen["unconfirmed"] = list(current_tool_effect_turn(agent).unconfirmed)

    await drive_native(agent, turn)

    [request] = queued
    assert request.status is ApprovalStatus.AWAITER_GONE
    assert queue.get_request(request.id) is request
    assert seen["unconfirmed"] == []
    assert seen["result"]["success"] is False
    expected = "RuntimeError: approval wait failed" if escapes else "approval:error"
    assert seen["result"]["error"] == expected, seen["result"]

    decision = await queue.submit_decision(request.id, True, scope, operator_caller=SOVEREIGN_DECIDER)
    for _ in range(5):
        await asyncio.sleep(0)

    assert decision.in_memory is True and decision.awaiter_gone is True, decision
    level = await store.get_permission("computer_use", "shell")
    assert (level is PermissionLevel.ASK) is (scope == "once"), level
    assert executed == []
    assert await _claims(agent) == [("RETURNED_ERROR",)]
