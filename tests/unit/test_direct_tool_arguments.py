"""Direct tools take only the arguments they declare (#3396).

On 2026-09-29 a ``shell`` call that also passed ``context`` died before
anything ran: ``ComputerUseFeature.shell() got an unexpected keyword argument
'context'``. A feature's subagent dispatcher takes ``task`` and ``context``,
so callers pass them to direct tools by habit. The call's
``capture_output=true`` died with it, and truncated inline output was the
only visible fallback.

The ruling: in the direct-tool dispatcher, drop ``task``/``context`` when the
tool's schema does not accept them, and refuse any other argument it does not
accept with an error that lists the tool's parameters and suggests a close
match. A misspelt argument is never dropped, because that would run the tool
with a default. Nor is a call ``task``/``context`` would leave incomplete
when dropped (#3571, at the end of this file). "Accepts" is the schema's own
answer, not membership of ``properties``: an MCP schema that leaves
``additionalProperties`` open, or whose ``patternProperties`` match the name,
accepts ``task``/``context`` as tool data, and they reach the tool unchanged.
An isolated feature's tool is judged by the schema its service advertised, not
by the parameter list derived from it, which keeps only ``properties``.

Both direct-tool paths are driven: the chat loop's ``_dispatch_direct_tool``
and ``execute_named_tool``, which the codex inline executor uses. The shell
cases run the real ``ComputerUseFeature`` tool and a real subprocess, because
the claim is that a capture artifact exists.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest
from uuid import uuid4
from kestrel_sovereign.a2a.stores.unified.observability_store import ObservabilityStore
from tests.unit.test_tool_effect_invocation import governed
from kestrel_sdk.features.base import Feature as SdkFeature, tool as sdk_tool
from kestrel_sdk.hooks.base import HookEvent, HookInput, HookOutput
from kestrel_sdk.isolated_feature import ToolMetadata
from kestrel_sdk.tools.base import ToolCategory, ToolParameter, ToolSchema

from kestrel_sovereign.agent.direct_tool_arguments import (
    GENERIC_ORCHESTRATION_ARGUMENTS,
    normalize_direct_tool_arguments,
)
from kestrel_sovereign.features.computer_use.feature import ComputerUseFeature
from kestrel_sovereign.features.isolated_runtime import IsolatedFeatureTool
from kestrel_sovereign.kestrel_agent import KestrelAgent
from kestrel_sovereign.security.tool_audit import (
    ACTION_TOOL_VALIDATION,
    REJECTION_FEATURE_NAME,
)


# --- tools -----------------------------------------------------------------


class _SchemaTool:
    """An AgentTool whose schema lists its parameters (the SDK shape)."""

    def __init__(self, name: str, *parameter_names: str):
        self.name = name
        self.schema = ToolSchema(
            name=name,
            description="test tool",
            category=ToolCategory.SYSTEM,
            parameters=[
                ToolParameter(name=p, type="string", description=p)
                for p in parameter_names
            ],
        )
        self.calls: list[dict] = []

    async def execute(self, **kwargs):
        self.calls.append(kwargs)
        return {"success": True}


class _JsonSchemaTool:
    """An MCP-style tool: ``schema.parameters`` is a JSON-Schema object."""

    def __init__(self, name: str, parameters: dict):
        self.name = name
        self.schema = SimpleNamespace(parameters=parameters)
        self.calls: list[dict] = []

    async def execute(self, **kwargs):
        self.calls.append(kwargs)
        return {"success": True}


def _object_schema(**keywords) -> dict:
    return {"type": "object", "properties": {"url": {"type": "string"}}, **keywords}


#: JSON-Schema shapes that accept ``context`` without listing it in
#: ``properties``. The review of #3396 found the first fix dropping it here.
SCHEMAS_THAT_ACCEPT_CONTEXT = {
    "additionalProperties absent": _object_schema(),
    "additionalProperties true": _object_schema(additionalProperties=True),
    "additionalProperties a schema": _object_schema(
        additionalProperties={"type": "string"}
    ),
    "patternProperties matches": _object_schema(
        additionalProperties=False,
        patternProperties={"^context$": {"type": "string"}},
    ),
}


# --- the rules ---------------------------------------------------------------


def test_the_generic_arguments_are_exactly_task_and_context():
    assert GENERIC_ORCHESTRATION_ARGUMENTS == {"task", "context"}


@pytest.mark.parametrize("metadata", ["native-schema", "json-schema"])
def test_argument_normalization_owns_nested_values_without_type_coercion(metadata):
    tool = (_SchemaTool("owned", "payload") if metadata == "native-schema" else
        _JsonSchemaTool("owned", {"type": "object", "properties": {"payload": {"type": "object"}}}))
    supplied = {"payload": {"marker": "original"}}
    approved, error = normalize_direct_tool_arguments(tool.name, tool, supplied)
    supplied["payload"]["marker"] = "late mutation"
    assert error is None and approved == {"payload": {"marker": "original"}}


def test_undeclared_task_and_context_are_dropped():
    tool = _SchemaTool("get_github_issue", "owner", "repo", "number")

    args, error = normalize_direct_tool_arguments(
        tool.name,
        tool,
        {"owner": "o", "repo": "r", "number": 7, "task": "t", "context": "c"},
    )

    assert error is None
    assert args == {"owner": "o", "repo": "r", "number": 7}


def test_a_tool_that_declares_context_receives_it():
    tool = _SchemaTool("summarize", "text", "context")

    args, error = normalize_direct_tool_arguments(
        tool.name, tool, {"text": "x", "context": "keep me", "task": "drop me"}
    )

    assert error is None
    assert args == {"text": "x", "context": "keep me"}


def test_declared_arguments_pass_through_as_the_same_mapping():
    tool = _SchemaTool("shell", "command", "timeout")
    supplied = {"command": "ls"}

    args, error = normalize_direct_tool_arguments(tool.name, tool, supplied)

    assert error is None
    assert args == supplied and args is not supplied


def test_an_unknown_argument_lists_the_parameters_and_suggests_the_match():
    tool = _SchemaTool("get_pull_request", "owner", "repo", "pull_number")
    supplied = {"owner": "o", "repo": "r", "pr_number": 12}

    args, error = normalize_direct_tool_arguments(tool.name, tool, supplied)

    assert error == (
        "get_pull_request does not accept argument 'pr_number' "
        "(did you mean 'pull_number'?). "
        "Valid parameters: owner, repo, pull_number."
    )
    # Refused, not dropped: the caller gets back exactly what it sent.
    assert args == supplied


def test_an_abbreviation_is_suggested_over_a_lookalike():
    """By spelling similarity alone ``cmd`` is nearer ``cwd``."""
    tool = _SchemaTool("shell", "command", "timeout", "cwd", "capture_output")

    _, error = normalize_direct_tool_arguments(tool.name, tool, {"cmd": "ls"})

    assert "'cmd' (did you mean 'command'?)" in error


def test_a_parameter_already_supplied_is_not_suggested():
    tool = _SchemaTool("get_pull_request", "owner", "repo", "pull_number")

    _, error = normalize_direct_tool_arguments(
        tool.name, tool, {"pull_number": 1, "pr_number": 1}
    )

    assert "did you mean" not in error
    assert "Valid parameters: owner, repo, pull_number." in error


def test_an_unknown_argument_is_refused_even_beside_a_generic_one():
    tool = _SchemaTool("shell", "command", "capture_output")

    _, error = normalize_direct_tool_arguments(
        tool.name, tool, {"command": "ls", "capture": True, "context": "c"}
    )

    assert error == (
        "shell does not accept argument 'capture' "
        "(did you mean 'capture_output'?). "
        "Valid parameters: command, capture_output."
    )


def test_several_unknown_arguments_are_all_named():
    tool = _SchemaTool("shell", "command", "timeout")

    _, error = normalize_direct_tool_arguments(
        tool.name, tool, {"command": "ls", "timout": 5, "zzz": 1}
    )

    assert error.startswith(
        "shell does not accept arguments 'timout' (did you mean 'timeout'?), 'zzz'."
    )


def test_a_tool_with_no_parameters_says_so():
    tool = _SchemaTool("health_check")

    args, error = normalize_direct_tool_arguments(
        tool.name, tool, {"verbose": True, "task": "t"}
    )

    assert error == (
        "health_check does not accept argument 'verbose'. "
        "Valid parameters: none (call it with no arguments)."
    )
    assert normalize_direct_tool_arguments(tool.name, tool, {"task": "t"}) == ({}, None)


def test_a_pathological_argument_name_is_bounded():
    tool = _SchemaTool("shell", "command")

    _, error = normalize_direct_tool_arguments(tool.name, tool, {"x" * 5000: 1})

    assert len(error) < 300


def test_a_non_string_argument_name_is_refused_not_raised():
    """JSON keys are strings, but an in-process caller's need not be; it must
    get the refusal rather than a ``TypeError`` from the suggestion search."""
    tool = _SchemaTool("shell", "command")

    _, error = normalize_direct_tool_arguments(tool.name, tool, {1: "x"})

    assert error == "shell does not accept argument 1. Valid parameters: command."


@pytest.mark.parametrize(
    "schema",
    [
        _object_schema(),
        _object_schema(additionalProperties=True),
        _object_schema(additionalProperties={"type": "string"}),
    ],
    ids=["absent", "true", "schema"],
)
def test_an_open_json_schema_passes_every_argument_unchanged(schema):
    """Unless ``additionalProperties`` is ``false``, JSON Schema accepts every
    name, ``task`` and ``context`` included. The MCP server validates them."""
    tool = _JsonSchemaTool("mcp__fetch__fetch", schema)
    supplied = {"url": "u", "max_length": 5, "context": "c", "task": "t"}

    args, error = normalize_direct_tool_arguments(tool.name, tool, supplied)

    assert error is None
    assert args == supplied and args is not supplied


def test_a_closed_json_schema_refuses_unknown_arguments():
    tool = _JsonSchemaTool(
        "mcp__fetch__fetch",
        {
            "type": "object",
            "properties": {"url": {"type": "string"}},
            "additionalProperties": False,
        },
    )

    args, error = normalize_direct_tool_arguments(
        tool.name, tool, {"uri": "u", "task": "t"}
    )

    assert error == (
        "mcp__fetch__fetch does not accept argument 'uri' (did you mean 'url'?). "
        "Valid parameters: url."
    )


def _patterned_schema(*patterns: str) -> dict:
    return {
        "type": "object",
        "properties": {"path": {"type": "string"}},
        "patternProperties": {pattern: {"type": "string"} for pattern in patterns},
        "additionalProperties": False,
    }


def test_a_closed_schema_accepts_names_its_patterns_match():
    """``patternProperties`` admit names beyond ``properties`` even when
    ``additionalProperties`` is false. ``context`` matches no pattern here, so
    the schema does not accept it, and it is dropped."""
    tool = _JsonSchemaTool("mcp__api__call", _patterned_schema("^x-"))

    args, error = normalize_direct_tool_arguments(
        tool.name, tool, {"path": "/", "x-trace": "1", "context": "c"}
    )

    assert error is None
    assert args == {"path": "/", "x-trace": "1"}


def test_a_pattern_that_matches_a_generic_name_passes_it_through():
    tool = _JsonSchemaTool("mcp__api__call", _patterned_schema("^context$"))

    args, error = normalize_direct_tool_arguments(
        tool.name, tool, {"path": "/", "context": "c", "task": "t"}
    )

    assert error is None
    assert args == {"path": "/", "context": "c"}


@pytest.mark.parametrize(
    ("pattern", "kept"),
    [
        ("^context$", {"context"}),
        ("^cont", {"context"}),
        ("text$", {"context"}),
        # JSON Schema patterns are unanchored.
        ("ontex", {"context"}),
        ("as", {"task"}),
        ("t", {"context", "task"}),
        ("^con$", set()),
        ("^$", set()),
        ("", {"context", "task"}),
    ],
)
def test_a_literal_pattern_is_matched_as_json_schema_defines(pattern, kept):
    tool = _JsonSchemaTool("mcp__api__call", _patterned_schema(pattern))

    args, error = normalize_direct_tool_arguments(
        tool.name, tool, {"path": "/", "context": "c", "task": "t"}
    )

    assert error is None
    assert set(args) == {"path"} | kept


def test_a_pattern_schema_leaves_other_names_to_the_tool():
    """Only ``task``/``context`` are compared with patterns, so any other
    name outside ``properties`` reaches the tool, which validates it."""
    tool = _JsonSchemaTool("mcp__api__call", _patterned_schema("^x-"))

    args, error = normalize_direct_tool_arguments(
        tool.name, tool, {"pth": "/", "x-trace": "1", "context": "c"}
    )

    assert error is None
    assert args == {"pth": "/", "x-trace": "1"}


def test_a_pattern_is_never_run_as_a_regular_expression():
    """``^[0-9]+$`` matches neither name, but finding that out means running
    the server's pattern, and ``(?:x?){4000000000}`` exhausts memory on
    ``task``. A pattern that is not a literal may match, so both names pass
    through for the server to validate."""
    tool = _JsonSchemaTool("mcp__api__call", _patterned_schema("^x-", "^[0-9]+$"))
    supplied = {"path": "/", "context": "c", "task": "t"}

    assert normalize_direct_tool_arguments(tool.name, tool, supplied) == (
        supplied,
        None,
    )


@pytest.mark.parametrize(
    "pattern_properties",
    [
        {r"^\p{L}+$": {}},
        {"(?:x?){4000000000}": {}},
        {"^(a+)+$": {}},
        {"^context\\$": {}},
        {7: {}},
        ["^x-"],
    ],
    ids=[
        "unicode-property",
        "repeat-bomb",
        "backtracking",
        "escaped-anchor",
        "non-string-pattern",
        "not-a-mapping",
    ],
)
def test_patterns_this_check_does_not_evaluate_leave_every_argument_alone(
    pattern_properties,
):
    """A pattern that is not a literal, or patterns that cannot be read, may
    match any name, so nothing is dropped or refused on their account."""
    tool = _JsonSchemaTool(
        "mcp__api__call",
        {
            "properties": {"path": {}},
            "patternProperties": pattern_properties,
            "additionalProperties": False,
        },
    )
    supplied = {"path": "/", "context": "c", "zzz": 1}

    assert normalize_direct_tool_arguments(tool.name, tool, supplied) == (
        supplied,
        None,
    )


class _ImpersonatesTask:
    """An in-process key that hashes and compares like ``"task"``."""

    def __hash__(self):
        return hash("task")

    def __eq__(self, other):
        return other == "task"


class _UncomparableKey:
    def __eq__(self, other):
        raise TypeError("not comparable")

    __hash__ = object.__hash__


def test_a_key_that_merely_equals_task_is_not_pattern_matched():
    tool = _JsonSchemaTool("mcp__api__call", _patterned_schema("^x-"))
    supplied = {_ImpersonatesTask(): 1}

    assert normalize_direct_tool_arguments(tool.name, tool, supplied) == (
        supplied,
        None,
    )


def test_an_uncomparable_key_is_refused_not_raised():
    tool = _SchemaTool("shell", "command")
    key = _UncomparableKey()

    _, error = normalize_direct_tool_arguments(tool.name, tool, {key: 1})

    assert error.startswith("shell does not accept argument ")
    assert error.endswith("Valid parameters: command.")


def test_a_flood_of_unknown_arguments_is_summarized():
    tool = _SchemaTool("shell", "command")
    supplied = {f"zz{i}": i for i in range(5000)}

    _, error = normalize_direct_tool_arguments(tool.name, tool, supplied)

    assert "and 4990 more." in error
    assert "'zz9'" in error and "'zz10'" not in error
    assert len(error) < 500


@pytest.mark.parametrize(
    "tool",
    [
        object(),
        SimpleNamespace(schema=None),
        SimpleNamespace(schema=SimpleNamespace(parameters="nonsense")),
        SimpleNamespace(schema=SimpleNamespace(parameters=[{"name": "dict-shaped"}])),
        SimpleNamespace(
            schema=SimpleNamespace(
                parameters={"properties": {1: {}}, "additionalProperties": False}
            )
        ),
    ],
)
def test_a_tool_whose_parameters_are_unknowable_is_left_alone(tool):
    supplied = {"anything": 1, "context": "c"}

    assert normalize_direct_tool_arguments("t", tool, supplied) == (supplied, None)


# --- isolated feature tools ---------------------------------------------------


class _IsolatedService:
    """The ``ProxyFeature`` surface an ``IsolatedFeatureTool`` forwards to.

    ``calls`` is what the isolated service receives.
    """

    def __init__(self):
        self.calls: list[tuple[str, dict]] = []

    async def call_isolated_tool(self, name: str, args: dict, *, selected_tool=None) -> dict:
        self.calls.append((name, dict(args)))
        return {"success": True}


ISOLATED_TOOL_NAME = "fetch_page"


def _isolated_tool(
    input_schema: dict, service: _IsolatedService | None = None
) -> IsolatedFeatureTool:
    """A real ``IsolatedFeatureTool`` over the SDK wire metadata."""
    metadata = ToolMetadata(
        name=ISOLATED_TOOL_NAME,
        description="isolated test tool",
        input_schema=input_schema,
    )
    return IsolatedFeatureTool(service or _IsolatedService(), metadata)


#: Isolated-service schemas whose ``additionalProperties`` accept every name.
OPEN_ISOLATED_SCHEMAS = {
    "additionalProperties absent": _object_schema(),
    "additionalProperties true": _object_schema(additionalProperties=True),
    "additionalProperties a schema": _object_schema(
        additionalProperties={"type": "string"}
    ),
}

CLOSED_ISOLATED_SCHEMA = _object_schema(additionalProperties=False)

#: An unknown argument beside the habitual ones.
ISOLATED_CALL = {"url": "u", "task": "t", "context": "c", "extra": 1}


@pytest.mark.parametrize(
    "schema", list(OPEN_ISOLATED_SCHEMAS.values()), ids=list(OPEN_ISOLATED_SCHEMAS)
)
def test_an_isolated_tool_is_judged_by_its_advertised_schema(schema):
    """The review of the second #3396 fix: an isolated tool's parameter list
    is derived from its schema and keeps only ``properties``, so judging the
    list dropped ``context`` and refused ``extra``, though the service
    accepts both."""
    tool = _isolated_tool(schema)
    assert [parameter.name for parameter in tool.schema.parameters] == ["url"]

    args, error = normalize_direct_tool_arguments(tool.name, tool, ISOLATED_CALL)

    assert error is None
    assert args == ISOLATED_CALL and args is not ISOLATED_CALL


def test_an_isolated_tool_whose_patterns_admit_context_receives_it():
    tool = _isolated_tool(SCHEMAS_THAT_ACCEPT_CONTEXT["patternProperties matches"])

    args, error = normalize_direct_tool_arguments(
        tool.name, tool, {"url": "u", "context": "c", "task": "t"}
    )

    assert error is None
    assert args == {"url": "u", "context": "c"}


def test_an_isolated_tool_with_a_closed_schema_drops_and_refuses():
    tool = _isolated_tool(CLOSED_ISOLATED_SCHEMA)

    args, error = normalize_direct_tool_arguments(
        tool.name, tool, {"url": "u", "task": "t", "context": "c"}
    )
    assert (args, error) == ({"url": "u"}, None)

    _, error = normalize_direct_tool_arguments(tool.name, tool, ISOLATED_CALL)
    assert error == (
        "fetch_page does not accept argument 'extra'. Valid parameters: url."
    )


@pytest.mark.parametrize(
    "schema, expected_error",
    [
        (_object_schema(), None),
        (
            CLOSED_ISOLATED_SCHEMA,
            "fetch_page does not accept argument 'extra'. Valid parameters: url.",
        ),
    ],
    ids=["open", "closed"],
)
def test_an_isolated_tool_reads_the_camel_case_schema_spelling(schema, expected_error):
    """The wire protocol accepts ``inputSchema`` as well as ``input_schema``."""
    tool = IsolatedFeatureTool(
        _IsolatedService(),
        {
            "name": ISOLATED_TOOL_NAME,
            "description": "isolated test tool",
            "inputSchema": schema,
        },
    )

    assert tool.input_schema == schema
    _, error = normalize_direct_tool_arguments(tool.name, tool, ISOLATED_CALL)
    assert error == expected_error


@pytest.mark.parametrize("schema", [None, "not a schema"], ids=["absent", "not-an-object"])
def test_an_isolated_tool_without_a_schema_object_is_left_alone(schema):
    """Its derived parameter list is empty, and says nothing."""
    metadata = {"name": ISOLATED_TOOL_NAME, "description": "isolated test tool"}
    if schema is not None:
        metadata["input_schema"] = schema
    tool = IsolatedFeatureTool(_IsolatedService(), metadata)
    assert tool.input_schema is None

    args, error = normalize_direct_tool_arguments(tool.name, tool, ISOLATED_CALL)

    assert error is None
    assert args == ISOLATED_CALL and args is not ISOLATED_CALL


def test_any_proxy_carrying_its_original_schema_is_judged_by_it():
    proxy = _SchemaTool("proxied", "url")
    proxy.inputSchema = _object_schema()

    args, error = normalize_direct_tool_arguments(proxy.name, proxy, ISOLATED_CALL)

    assert error is None
    assert args == ISOLATED_CALL and args is not ISOLATED_CALL


def test_a_test_double_does_not_carry_an_original_schema():
    """A ``MagicMock`` answers ``input_schema`` with another mock. That is not
    a schema, so its ``ToolSchema`` list still decides."""
    tool = MagicMock()
    tool.schema = _SchemaTool("get_pull_request", "pull_number").schema

    _, error = normalize_direct_tool_arguments(
        "get_pull_request", tool, {"pr_number": 12}
    )

    assert error == (
        "get_pull_request does not accept argument 'pr_number' "
        "(did you mean 'pull_number'?). Valid parameters: pull_number."
    )


# --- the dispatch paths -------------------------------------------------------


class _AllowAllHooks:
    def __init__(self):
        self.pre_calls: list[dict] = []
        self.post_calls: list[dict] = []

    async def execute_hooks(self, event: HookEvent, hook_input: HookInput) -> HookOutput:
        self.pre_calls.append(dict(hook_input.tool_input or {}))
        return HookOutput()

    async def execute_hooks_parallel(self, event: HookEvent, hook_input: HookInput):
        self.post_calls.append(dict(hook_input.tool_input or {}))


class _AuditStore:
    def __init__(self):
        self.rows: list[dict] = []

    async def log_decision(self, **row):
        self.rows.append(row)


class _ObservabilityStore(ObservabilityStore):
    """Observe the actual native SQL response writer without replacing it."""

    def __init__(self, backend):
        super().__init__(backend, owns_backend=False)
        self.responses = []

    async def log_tool_response(self, **kwargs):
        await super().log_tool_response(**kwargs)
        self.responses.append(kwargs)


class _ExposedToolsFeature(SdkFeature):
    tool_description = "Original argument-test feature tools"

    def __init__(self, name, tools):
        super().__init__(None)
        self.name = name
        self._tools = tools

    async def initialize(self):
        pass

    def get_tools(self):
        return self._tools


@pytest.fixture()
async def orchestrator(native_tool_effect_agent):
    """Real partial Agent, SQLite, journal and lifecycle; no model or READY claim."""
    stores = []

    async def create(*, direct_tools=None, features=None, agent=None):
        if agent is None:
            agent = await native_tool_effect_agent(did='did:test:argument-' + uuid4().hex)
        for feature in (features or {}).values():
            feature.agent = agent
        agent._direct_tools = dict(direct_tools or {})
        agent._tool_to_feature = {}
        agent.audit = _AuditStore()
        agent.features.update({'SecurityFeature': SimpleNamespace(permission_store=agent.audit),
                               **(features or {})})
        agent.hooks_manager = _AllowAllHooks()
        store = _ObservabilityStore(agent.tool_effect_store.backend)
        await store.initialize()
        stores.append(store)
        agent.observability_store = store
        return agent

    try:
        yield create
    finally:
        for store in stores:
            await store.close()


async def _dispatch_direct(agent, tool_name, args, **kwargs):
    @governed
    async def invoke(agent, user_input, *, invocation_id=None):
        event_id = await agent.observability_store.log_tool_call(agent.did, tool_name)
        return await agent._dispatch_direct_tool(
            SimpleNamespace(id="call-1", name=tool_name), tool_name, args,
            0.0, event_id, session_id="s-3396", **kwargs,
        )
    return await invoke(agent, {'tool': tool_name, 'arguments': args})


async def _inline_dispatch(agent, tool_name, args, **kwargs):
    return await agent.execute_named_tool(tool_name, args,
        operation_id=uuid4().hex, **kwargs)


class _ApprovalQueue:
    async def request_approval(self, feature_name, tool_name, tool_args, timeout):
        return True, "once"


@pytest.fixture()
async def computer_use(orchestrator, tmp_path: Path) -> ComputerUseFeature:
    (tmp_path / "captures").mkdir()
    agent = await orchestrator()
    agent.privacy_agent._privacy_config.computer_access = True
    agent.granted_capabilities = frozenset({'shell_execution_sandboxed', 'shell_execution_host'})
    agent.features['security'] = SimpleNamespace(approval_queue=_ApprovalQueue())
    feature = ComputerUseFeature(agent)
    feature._cfg = {
        "enabled": True,
        "backend": "local",
        "allowed_paths": [str(tmp_path)],
        "auto_approved_binaries": ["echo"],
        "audit_log_path": str(tmp_path / "audit.jsonl"),
        "capture_dir": str(tmp_path / "captures"),
    }
    await feature.initialize()
    return feature


def _shell_tool(feature: ComputerUseFeature):
    return next(t for t in feature.get_tools() if t.name == "shell")


def _assert_captured(result: dict, captures: Path, text: str) -> None:
    assert result.get("status") == "ok", result
    stdout_path = Path(result["data"]["stdout_path"])
    assert stdout_path.parent == captures
    assert stdout_path.read_text().strip() == text
    assert Path(result["data"]["manifest_path"]).is_file()


SHELL_WITH_HABITUAL_KWARGS = {
    "command": "echo captured-3396",
    "capture_output": True,
    "context": "verify the CI log",
    "task": "fetch the failing run",
}


@pytest.mark.asyncio
async def test_chat_path_shell_with_context_still_writes_the_capture(orchestrator,
    computer_use, tmp_path: Path
):
    agent = await orchestrator(direct_tools={"shell": _shell_tool(computer_use)}, agent=computer_use.agent)

    result = await _dispatch_direct(agent, "shell", dict(SHELL_WITH_HABITUAL_KWARGS))

    _assert_captured(result, tmp_path / "captures", "captured-3396")
    # Hooks and the audit see what ran, not the habitual extras.
    assert agent.hooks_manager.pre_calls == [
        {"command": "echo captured-3396", "capture_output": True}
    ]
    assert agent.audit.rows == []


@pytest.mark.asyncio
async def test_inline_executor_path_shell_with_context_still_writes_the_capture(orchestrator,
    computer_use, tmp_path: Path
):
    """``execute_named_tool`` is the codex inline executor's door."""
    agent = await orchestrator(features={"ComputerUseFeature": computer_use}, agent=computer_use.agent)

    result = await _inline_dispatch(agent,
        "shell", dict(SHELL_WITH_HABITUAL_KWARGS), session_id="s-3396",
        source="codex_app_server",
    )

    _assert_captured(result, tmp_path / "captures", "captured-3396")
    assert agent.hooks_manager.pre_calls == [
        {"command": "echo captured-3396", "capture_output": True}
    ]


@pytest.mark.asyncio
async def test_chat_path_refuses_an_unknown_argument_before_anything_runs(orchestrator, ):
    tool = _SchemaTool("get_pull_request", "owner", "repo", "pull_number")
    agent = await orchestrator(direct_tools={tool.name: tool})
    dispatch_meta: dict = {}
    tool_events: list = []

    result = await _dispatch_direct(
        agent,
        tool.name,
        {"owner": "o", "repo": "r", "pr_number": 12, "context": "c"},
        dispatch_meta=dispatch_meta,
        tool_events=tool_events,
        streaming=True,
    )

    expected = (
        "get_pull_request does not accept argument 'pr_number' "
        "(did you mean 'pull_number'?). Valid parameters: owner, repo, pull_number."
    )
    assert result == {"success": False, "error": expected}
    assert tool.calls == []
    assert agent.hooks_manager.pre_calls == []
    assert dispatch_meta == {
        "status": "error",
        "error_class": "ToolArgumentError",
        "error_message": expected,
    }
    assert tool_events == [{"type": "error", "tool": tool.name, "error": expected}]
    assert agent.observability_store.responses[0]["success"] is False
    # Refused before PRE_TOOL_USE, so the guardrail writes the audit row (#2929).
    [row] = agent.audit.rows
    assert row["feature_name"] == REJECTION_FEATURE_NAME
    assert row["action"] == ACTION_TOOL_VALIDATION
    assert row["tool_name"] == tool.name
    assert expected in row["args_summary"]


@pytest.mark.asyncio
async def test_chat_path_still_reports_a_tool_that_raises(orchestrator, ):
    """A tool-local timeout cannot establish that execution had no effects."""

    class _Raises(_SchemaTool):
        async def execute(self, **kwargs):
            raise TimeoutError("took too long")

    tool = _Raises("slow", "n")
    agent = await orchestrator(direct_tools={tool.name: tool})
    dispatch_meta: dict = {}

    from kestrel_sdk.resources import ResourceOutcomeUnknown
    with pytest.raises(ResourceOutcomeUnknown) as raised:
        await _dispatch_direct(agent, tool.name, {"n": "1"}, dispatch_meta=dispatch_meta)

    from kestrel_sovereign.execution_custody import execution_evidence_carriers
    from kestrel_sovereign.api_errors import tool_effect_api_error
    originals = [error for error in execution_evidence_carriers(raised.value)
                 if isinstance(error, TimeoutError)]
    assert len(originals) == 1 and str(originals[0]) == "took too long"
    assert dispatch_meta["arguments"] == {"n": "1"}
    public_error = tool_effect_api_error(raised.value)
    assert public_error.status_code == 502 and public_error.code == "tool_effect_outcome_unconfirmed"
    assert await agent.tool_effect_store.database.fetchall(
        'SELECT state FROM tool_effect_claims') == [('UNCONFIRMED',)]
    assert agent.audit.rows == []


@pytest.mark.asyncio
async def test_inline_executor_path_refuses_an_unknown_argument(orchestrator, ):
    tool = _SchemaTool("get_pull_request", "owner", "repo", "pull_number")
    feature = _ExposedToolsFeature("GitHubFeature", [tool])
    agent = await orchestrator(features={"GitHubFeature": feature})

    result = await _inline_dispatch(agent,
        tool.name, {"owner": "o", "repo": "r", "pr_number": 12},
        session_id="s-3396", source="codex_app_server",
    )

    assert result == {
        "success": False,
        "error": (
            "Invalid tool arguments: get_pull_request does not accept argument "
            "'pr_number' (did you mean 'pull_number'?). "
            "Valid parameters: owner, repo, pull_number."
        ),
    }
    assert tool.calls == []
    assert agent.hooks_manager.pre_calls == []
    assert [row["action"] for row in agent.audit.rows] == [ACTION_TOOL_VALIDATION]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "schema",
    list(SCHEMAS_THAT_ACCEPT_CONTEXT.values()),
    ids=list(SCHEMAS_THAT_ACCEPT_CONTEXT),
)
@pytest.mark.parametrize("path", ["chat", "inline_executor"])
async def test_context_a_json_schema_accepts_reaches_the_tool_unchanged(orchestrator, path, schema):
    """The review of the first #3396 fix: dropping ``context`` whenever
    ``properties`` omits it silently stripped tool data from an MCP server
    whose schema accepts the name some other way."""
    tool = _JsonSchemaTool("mcp__api__call", schema)
    agent = await orchestrator(direct_tools={tool.name: tool})
    supplied = {"url": "u", "context": "the server's own context field"}

    if path == "chat":
        result = await _dispatch_direct(agent, tool.name, dict(supplied))
    else:
        result = await _inline_dispatch(agent,
            tool.name, dict(supplied), session_id="s-3396", source="mcp",
        )

    assert result == {"success": True}
    assert tool.calls == [supplied]
    assert agent.hooks_manager.pre_calls == [supplied]
    assert agent.audit.rows == []


async def _dispatch_isolated(orchestrator, path: str, tool: IsolatedFeatureTool, args: dict):
    """Dispatch ``tool`` the way each door finds an isolated feature's tool."""
    if path == "chat":
        agent = await orchestrator(direct_tools={tool.name: tool})
        return agent, await _dispatch_direct(agent, tool.name, dict(args))
    feature = _ExposedToolsFeature("IsolatedFetchFeature", [tool])
    agent = await orchestrator(features={"IsolatedFetchFeature": feature})
    return agent, await _inline_dispatch(agent,
        tool.name, dict(args), session_id="s-3396", source="codex_app_server",
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "schema", list(OPEN_ISOLATED_SCHEMAS.values()), ids=list(OPEN_ISOLATED_SCHEMAS)
)
@pytest.mark.parametrize("path", ["chat", "inline_executor"])
async def test_an_open_isolated_service_receives_every_argument(orchestrator, path, schema):
    service = _IsolatedService()
    tool = _isolated_tool(schema, service)

    agent, result = await _dispatch_isolated(orchestrator, path, tool, ISOLATED_CALL)

    assert result == {"success": True}
    assert service.calls == [(ISOLATED_TOOL_NAME, ISOLATED_CALL)]
    assert agent.hooks_manager.pre_calls == [ISOLATED_CALL]
    assert agent.audit.rows == []


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["chat", "inline_executor"])
async def test_a_closed_isolated_service_gets_neither_extras_nor_typos(orchestrator, path):
    service = _IsolatedService()
    tool = _isolated_tool(CLOSED_ISOLATED_SCHEMA, service)

    agent, result = await _dispatch_isolated(orchestrator,
        path, tool, {"url": "u", "task": "t", "context": "c"}
    )
    assert result == {"success": True}
    assert service.calls == [(ISOLATED_TOOL_NAME, {"url": "u"})]

    agent, result = await _dispatch_isolated(orchestrator, path, tool, ISOLATED_CALL)
    assert result["success"] is False
    assert "fetch_page does not accept argument 'extra'." in result["error"]
    assert service.calls == [(ISOLATED_TOOL_NAME, {"url": "u"})]
    assert agent.hooks_manager.pre_calls == []
    assert [row["action"] for row in agent.audit.rows] == [ACTION_TOOL_VALIDATION]


# --- the whole chat loop --------------------------------------------------------


@pytest.fixture()
async def chat_agent(orchestrator):
    return await orchestrator()


async def _chat_dispatch(agent, tool_name: str, arguments: dict) -> tuple[Any, list]:
    @governed
    async def invoke(agent, user_input, *, invocation_id=None):
        messages = []
        result = await agent._dispatch_tool_call(
            SimpleNamespace(id="tc-3396", name=tool_name, arguments=arguments),
            {}, {tool_name}, messages, 0, None,
        )
        return result, messages
    return await invoke(agent, {'tool': tool_name, 'arguments': arguments})


class _GitHubToolsFeature(_ExposedToolsFeature):
    tool_name = "github"


def _github_feature(agent, *tools):
    feature = _GitHubToolsFeature("GitHubFeature", list(tools))
    feature.agent = agent
    return feature


@pytest.mark.asyncio
async def test_a_promoted_tool_called_with_task_runs_without_it(chat_agent):
    """The ``get_github_issue(task=...)`` case from the report."""
    tool = _SchemaTool("get_github_issue", "owner", "repo", "number")
    chat_agent.features["GitHubFeature"] = _github_feature(chat_agent, tool)
    chat_agent.register_dynamic_tools("github", [tool])

    result, _ = await _chat_dispatch(
        chat_agent,
        tool.name,
        {"owner": "o", "repo": "r", "number": "7", "task": "read the issue"},
    )

    assert result == {"success": True}
    assert tool.calls == [{"owner": "o", "repo": "r", "number": "7"}]


@pytest.mark.asyncio
async def test_an_unpromoted_tool_refuses_an_unknown_argument(chat_agent):
    """The registered-but-unpromoted branch reaches the same check."""
    tool = _SchemaTool("get_pull_request", "owner", "repo", "pull_number")
    chat_agent.features["GitHubFeature"] = _github_feature(chat_agent, tool)

    result, messages = await _chat_dispatch(
        chat_agent, tool.name, {"owner": "o", "repo": "r", "pr_number": "12"}
    )

    assert result["success"] is False
    assert "(did you mean 'pull_number'?)" in result["error"]
    assert tool.calls == []
    assert "Valid parameters: owner, repo, pull_number." in messages[-1]["content"]
    assert [row["action"] for row in chat_agent.audit.rows] == [ACTION_TOOL_VALIDATION]


# --- a call whose request rode in task/context (#3571) --------------------------
#
# Emma's audit log showed GitHub tools running with no arguments and failing
# ``GitHubFeature.get_github_issue_comments() missing 1 required positional
# argument: 'issue_number'``. Her own records place the loss: the model's tool
# call (``a2a_llm_calls``) and the dispatch row (``a2a_tool_dispatches``)
# both carry the arguments below, so neither the provider nor the adapter
# lost them. The promoted tool takes neither name, the #3396 rule dropped
# both, and the tool ran with ``{}``. All 14 empty rows since 10-08 were
# such calls. The tool's error then named a parameter the call had named
# too, so the model was told it was missing without being told why.

#: ``a2a_tool_dispatches`` row 9233, 2026-10-10T21:29:30Z, verbatim.
EMMA_GET_COMMENTS_CALL = {
    "task": (
        "Get comments on issue #3552 in KestrelSovereignAI/kestrel-sovereign "
        "(issue_number=3552), latest comments."
    ),
    "context": "repo=KestrelSovereignAI/kestrel-sovereign issue_number=3552",
}

EMMA_GET_COMMENTS_ERROR = (
    "get_github_issue_comments is missing required argument 'issue_number'. "
    "It does not accept 'task' or 'context', so what they described was not "
    "passed: send each value as its own parameter. "
    "Valid parameters: issue_number, repo, max_results."
)


class _GitHubIssueFeature(SdkFeature):
    """Built on the SDK base with kestrel-feature-github 0.2.0's signature,
    so the schema and the wrapper the dispatcher calls are the real ones."""

    tool_name = "github"
    tool_description = "GitHub issues"

    def __init__(self, agent=None):
        super().__init__(agent)
        self.enabled = True
        self.calls: list[dict] = []

    async def initialize(self) -> None:
        return None

    @sdk_tool(
        name="get_github_issue_comments",
        description="Get comments on an issue.",
        category=ToolCategory.DATA_ACCESS,
    )
    async def get_github_issue_comments(
        self, issue_number: int, repo: str = "self", max_results: int = 30
    ) -> dict:
        self.calls.append(
            {"issue_number": issue_number, "repo": repo, "max_results": max_results}
        )
        return {"comments": []}


def _comments_tool(feature: _GitHubIssueFeature):
    [tool] = feature.get_tools()
    return tool


def test_a_call_carried_in_task_and_context_names_the_missing_parameter():
    tool = _comments_tool(_GitHubIssueFeature())

    args, error = normalize_direct_tool_arguments(
        tool.name, tool, EMMA_GET_COMMENTS_CALL
    )

    assert error == EMMA_GET_COMMENTS_ERROR
    # Refused, not dropped: the caller gets back exactly what it sent.
    assert args is EMMA_GET_COMMENTS_CALL


def test_a_required_parameter_the_drop_leaves_missing_is_refused():
    tool = _comments_tool(_GitHubIssueFeature())

    _, error = normalize_direct_tool_arguments(
        tool.name, tool, {"repo": "o/r", "task": "comments on issue 3552"}
    )

    assert error == (
        "get_github_issue_comments is missing required argument 'issue_number'. "
        "It does not accept 'task', so what it described was not passed: send "
        "each value as its own parameter. "
        "Valid parameters: issue_number, repo, max_results."
    )


def test_task_beside_every_required_parameter_is_still_dropped():
    tool = _comments_tool(_GitHubIssueFeature())

    args, error = normalize_direct_tool_arguments(
        tool.name, tool, {"issue_number": 3552, **EMMA_GET_COMMENTS_CALL}
    )

    assert (args, error) == ({"issue_number": 3552}, None)


def test_task_alone_does_not_run_a_tool_on_its_defaults():
    """``a2a_tool_dispatches`` row 8925: ``git_log`` called with only
    ``task="git log max_count=3 in repo_path <worktree>"`` reported success,
    with the log of the default repository. Nothing it takes is required, so
    only "nothing else was supplied" can tell that call from a real one."""
    tool = _SchemaTool("git_log", "max_count", "repo_path")

    supplied = {"task": "git log max_count=3 in repo_path /tmp/issue-50"}
    args, error = normalize_direct_tool_arguments(tool.name, tool, supplied)

    assert error == (
        "git_log does not accept 'task', so what it described was not passed: "
        "send each value as its own parameter, or call git_log with no "
        "arguments for its defaults. Valid parameters: max_count, repo_path."
    )
    assert args is supplied
    assert normalize_direct_tool_arguments(tool.name, tool, {}) == ({}, None)


def test_a_closed_json_schema_names_what_it_requires():
    tool = _JsonSchemaTool(
        "mcp__api__call",
        {
            "properties": {"path": {"type": "string"}},
            "patternProperties": {"^x-": {"type": "string"}},
            # A name a server lists twice is still named once.
            "required": ["path", "x-id", "x-id"],
            "additionalProperties": False,
        },
    )

    _, error = normalize_direct_tool_arguments(
        tool.name, tool, {"path": "/", "context": "x-id is 7"}
    )

    assert error == (
        "mcp__api__call is missing required argument 'x-id'. It does not accept "
        "'context', so what it described was not passed: send each value as its "
        "own parameter. Valid parameters: path, x-id."
    )


@pytest.mark.parametrize("required", ["url", [1], {"url": True}, None])
def test_an_unreadable_required_list_refuses_nothing(required):
    tool = _JsonSchemaTool(
        "mcp__fetch__fetch",
        _object_schema(additionalProperties=False, required=required),
    )

    assert normalize_direct_tool_arguments(
        tool.name, tool, {"url": "u", "context": "c"}
    ) == ({"url": "u"}, None)


def test_an_isolated_tool_is_held_to_its_advertised_required_list():
    tool = _isolated_tool(
        _object_schema(additionalProperties=False, required=["url"])
    )

    _, error = normalize_direct_tool_arguments(
        tool.name, tool, {"task": "fetch https://example.com"}
    )

    assert error.startswith("fetch_page is missing required argument 'url'.")


@pytest.mark.asyncio
async def test_emmas_call_reaches_the_model_as_a_correctable_refusal(chat_agent):
    """The whole chat loop with a real SDK feature tool, promoted the way an
    explored feature's tools are."""
    feature = _GitHubIssueFeature(chat_agent)
    chat_agent.features["GitHubFeature"] = feature
    chat_agent.register_dynamic_tools("github", feature.get_tools())

    result, messages = await _chat_dispatch(
        chat_agent, "get_github_issue_comments", dict(EMMA_GET_COMMENTS_CALL)
    )

    assert result == {"success": False, "error": EMMA_GET_COMMENTS_ERROR}
    assert feature.calls == []
    assert chat_agent.hooks_manager.pre_calls == []
    assert EMMA_GET_COMMENTS_ERROR in messages[-1]["content"]
    # The audit row records what the model sent, where it used to record an
    # empty argument summary.
    [row] = chat_agent.audit.rows
    assert row["action"] == ACTION_TOOL_VALIDATION
    assert row["tool_name"] == "get_github_issue_comments"
    assert EMMA_GET_COMMENTS_ERROR in row["args_summary"]
    assert "issue_number=3552" in row["args_summary"]

    # The retry the refusal asks for runs.
    result, _ = await _chat_dispatch(
        chat_agent,
        "get_github_issue_comments",
        {"repo": "KestrelSovereignAI/kestrel-sovereign", "issue_number": 3552},
    )

    assert result["success"] is True
    assert feature.calls == [
        {
            "issue_number": 3552,
            "repo": "KestrelSovereignAI/kestrel-sovereign",
            "max_results": 30,
        }
    ]


@pytest.mark.asyncio
async def test_emmas_call_is_refused_on_the_inline_executor_path(orchestrator, ):
    feature = _GitHubIssueFeature()
    agent = await orchestrator(features={"GitHubFeature": feature})

    result = await _inline_dispatch(agent,
        "get_github_issue_comments",
        dict(EMMA_GET_COMMENTS_CALL),
        session_id="s-3571",
        source="codex_app_server",
    )

    assert result == {
        "success": False,
        "error": f"Invalid tool arguments: {EMMA_GET_COMMENTS_ERROR}",
    }
    assert feature.calls == []
    assert agent.hooks_manager.pre_calls == []
    assert [row["action"] for row in agent.audit.rows] == [ACTION_TOOL_VALIDATION]


@pytest.mark.parametrize('schema_kind', ['sdk', 'json'])
def test_required_schema_arguments_are_refused_before_native_execution(schema_kind):
    if schema_kind == 'sdk':
        tool = _SchemaTool('required', 'marker')
        tool.schema = ToolSchema('required', 'Required input', ToolCategory.UTILITY,
            parameters=[ToolParameter('marker', 'string', 'Marker', required=True)])
    else:
        tool = _JsonSchemaTool('required', {
            'type': 'object', 'properties': {'marker': {'type': 'string'}},
            'required': ['marker'], 'additionalProperties': False,
        })
    arguments, error = normalize_direct_tool_arguments('required', tool, {})
    assert arguments == {}
    assert error is not None and "'marker'" in error, 'required native schema input was admitted without its binding'
    assert 'does not accept ,' not in error
    assert tool.calls == []
