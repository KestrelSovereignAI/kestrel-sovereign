"""Command routing in ``TaskManager.get_agent_for_command`` (#4253).

A registered command prefix may be several words. The longest registered
prefix whose whole words open the command wins, so a subcommand is never
shadowed by its parent command's single word. A line no registered prefix
opens falls through to each provider's own ``get_skill_for_command``.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from kestrel_sdk.native_a2a.types import AgentSkill

from kestrel_sovereign.a2a.task_manager import TaskManager
from kestrel_sovereign.features.base import Feature


class _Handler:
    """A task provider that recognises only the commands it is given."""

    def __init__(self, commands: dict[str, str] | None = None) -> None:
        self.commands = commands or {}
        self.asked: list[str] = []

    def get_skill_for_command(self, command: str) -> str | None:
        self.asked.append(command)
        return self.commands.get(command)


class _FeatureFallback:
    """A provider whose fallback is the real ``Feature.get_skill_for_command``.

    Every feature registers itself as its provider's handler and none
    overrides that method, so this answers exactly as production does.
    """

    def __init__(self, prefixes: dict[str, str]) -> None:
        self._tools = [
            SimpleNamespace(name=skill, schema=SimpleNamespace(command_prefix=prefix))
            for prefix, skill in prefixes.items()
        ]
        self.asked: list[str] = []

    def get_tools(self) -> list[SimpleNamespace]:
        return self._tools

    def get_skill_for_command(self, command: str) -> str | None:
        self.asked.append(command)
        return Feature.get_skill_for_command(self, command)


def _manager() -> TaskManager:
    manager = TaskManager.__new__(TaskManager)
    manager._providers = {}
    manager._skill_to_agent = {}
    manager._command_to_skill = {}
    return manager


def _register(manager, provider_id, prefixes, handler=None):
    skills = [
        AgentSkill(id=skill_id, name=skill_id, description=skill_id, tags=["test"])
        for skill_id in dict.fromkeys(prefixes.values())
    ]
    manager.register_provider(provider_id, skills, handler or _Handler(), prefixes)


RECALL = {"!recall": "recall", "!recall types": "recall_types", "!recall get": "recall_get"}


@pytest.mark.parametrize("ordered", [list(RECALL.items()), list(reversed(RECALL.items()))])
@pytest.mark.parametrize(
    ("command", "skill"),
    [
        ("!recall types", "recall_types"),
        ("!recall types now", "recall_types"),
        ("!recall get X", "recall_get"),
        ("!recall foo", "recall"),
        ("!recall", "recall"),
        ("  !Recall\tTYPES  ", "recall_types"),
    ],
)
def test_the_longest_registered_prefix_wins(ordered, command, skill):
    manager = _manager()
    _register(manager, "save", dict(ordered))

    assert manager.get_agent_for_command(command) == ("save", skill)


def test_a_longer_prefix_wins_across_providers():
    manager = _manager()
    _register(manager, "parent", {"!context stash": "context_stash"})
    _register(manager, "child", {"!context stash apply": "context_stash_apply"})

    assert manager.get_agent_for_command("!context stash apply 3") == (
        "child",
        "context_stash_apply",
    )
    assert manager.get_agent_for_command("!context stash 3") == ("parent", "context_stash")


@pytest.mark.parametrize("command", ["!recalls", "!recall-types", "!recalltypes x"])
def test_the_prefix_table_matches_whole_words_only(command):
    """The table never lets ``!recall`` claim another word that starts with it.

    Such a line reaches the provider's fallback unclaimed, and the route is
    whatever that fallback answers. Whole words are the table's property
    only: ``Feature.get_skill_for_command`` matches a raw ``startswith``,
    so today it sends each of these lines to ``recall``.
    """
    manager = _manager()
    handler = _FeatureFallback(RECALL)
    _register(manager, "save", dict(RECALL), handler)

    routed = manager.get_agent_for_command(command)

    assert handler.asked == [command]
    answer = Feature.get_skill_for_command(handler, command)
    assert routed == (("save", answer) if answer else None)


def test_unregistering_the_longer_prefix_returns_the_line_to_its_parent():
    manager = _manager()
    _register(manager, "save", {"!recall": "recall"})
    _register(manager, "types", {"!recall types": "recall_types"})
    assert manager.get_agent_for_command("!recall types") == ("types", "recall_types")

    manager.unregister_provider("types")

    assert manager.get_agent_for_command("!recall types") == ("save", "recall")


def test_a_registered_prefix_is_found_before_any_handler_is_asked():
    manager = _manager()
    eager = _Handler({"!recall types": "recall"})
    _register(manager, "eager", {"!other": "other"}, eager)
    _register(manager, "types", {"!recall types": "recall_types"})

    assert manager.get_agent_for_command("!recall types") == ("types", "recall_types")
    assert eager.asked == []


def test_an_unregistered_command_still_asks_each_handler():
    manager = _manager()
    handler = _Handler({"!dynamic go": "dynamic"})
    _register(manager, "dyn", {"!static": "dynamic"}, handler)

    assert manager.get_agent_for_command("!dynamic go") == ("dyn", "dynamic")
    assert manager.get_agent_for_command("") is None
