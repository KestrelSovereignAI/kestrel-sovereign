"""A ``!command`` line that cannot be bound to its tool's parameters is that
command's failure, answered with the parse error's own message (#4624).

Every chat surface (invoke, stream, A2A text) reaches a feature tool through
``CommandHandler.handle`` -> ``TaskManager.execute_command``. Before #4624 the
``CommandParseError`` raised while binding escaped both, and the invoke
endpoint's generic handler answered 500 "An internal error occurred.". The
tests drive the real ``execute_command`` and the real ``CommandHandler``,
with a real ``AgentTool`` doing the binding, so a catch anywhere else (or a
catch that is never wired in) does not satisfy them.
"""

from unittest.mock import MagicMock

import pytest
from kestrel_sdk.tools import CommandParseError
from kestrel_sdk.tools.base import AgentTool, ToolCategory, ToolParameter, ToolSchema

from kestrel_sovereign.a2a.task_manager import TaskManager
from kestrel_sovereign.command_handler import CommandHandler

#: Three values for a tool that takes two: positional binding cannot place
#: the third, which is the multi-word query shape that failed on prod.
OVERFLOWING_LINE = "!probe-docs SIGBUS walFindFrame 4459"


class _ProbeDocs(AgentTool):
    """A tool shaped like ``!memory docs``: a query, then an optional limit."""

    @property
    def name(self) -> str:
        return "probe_docs"

    @property
    def schema(self) -> ToolSchema:
        return ToolSchema(
            name="probe_docs",
            description="Probe tool for command binding",
            category=ToolCategory.SYSTEM,
            parameters=[
                ToolParameter(name="query", type="string", description="Query", required=True),
                ToolParameter(
                    name="limit", type="integer", description="Max", required=False, default=5
                ),
            ],
            command_prefix="!probe-docs",
        )

    async def execute(self, **kwargs):  # pragma: no cover - never reached
        raise AssertionError("a line that failed to parse must not run the tool")


class _Provider:
    def __init__(self, tool: AgentTool) -> None:
        self._tool = tool

    def _get_tool_by_name(self, name: str):
        return self._tool if name == self._tool.name else None


def _manager(monkeypatch) -> TaskManager:
    """A manager that routes ``!probe-docs`` to a real tool's binder.
    ``execute_skill`` raises: nothing past binding may run."""
    tool = _ProbeDocs()
    manager = TaskManager.__new__(TaskManager)
    manager._providers = {"probe": (None, _Provider(tool))}
    manager.hooks_manager = None
    monkeypatch.setattr(
        TaskManager,
        "get_agent_for_command",
        lambda self, user_input: ("probe", tool.name),
        raising=False,
    )

    async def _reached(*_args, **_kwargs):
        raise AssertionError("execute_skill ran for a line that failed to parse")

    monkeypatch.setattr(TaskManager, "execute_skill", _reached, raising=False)
    return manager


def _expected_message() -> str:
    with pytest.raises(CommandParseError) as raised:
        _ProbeDocs().parse_command_args(OVERFLOWING_LINE)
    return str(raised.value)


@pytest.mark.asyncio
async def test_execute_command_answers_a_parse_error_as_the_commands_failure(monkeypatch):
    result = await _manager(monkeypatch).execute_command(OVERFLOWING_LINE)

    assert result == {"success": False, "error": _expected_message()}
    assert "too many arguments" in result["error"]


@pytest.mark.asyncio
async def test_the_chat_command_surface_shows_the_parse_message(monkeypatch):
    """What invoke, stream and A2A text return for the line: the command's
    own failure text, not an exception for the endpoint to turn into a 500."""
    handler = CommandHandler(MagicMock(), task_manager=_manager(monkeypatch))

    text = await handler.handle(OVERFLOWING_LINE)

    assert text == f"❌ Error: {_expected_message()}"


@pytest.mark.asyncio
async def test_a_line_that_binds_still_reaches_the_tool(monkeypatch):
    """The catch covers binding only: a line that binds is executed."""
    manager = _manager(monkeypatch)
    reached: list[dict] = []

    async def _record(self, agent_id, skill_id, args, sync=True, session_id=None):
        reached.append(args)
        raise RuntimeError("stop after binding")

    monkeypatch.setattr(TaskManager, "execute_skill", _record, raising=False)

    result = await manager.execute_command("!probe-docs SIGBUS 3")

    assert reached == [{"query": "SIGBUS", "limit": 3}]
    assert result == {"success": False, "error": "stop after binding"}
