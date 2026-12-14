"""Command routing in ``TaskManager.get_agent_for_command`` (#4253).

A registered command prefix may be several words. The longest registered
prefix whose whole words open the command wins, so a subcommand is never
shadowed by its parent command's single word. A line no registered prefix
opens falls through to each provider's own ``get_skill_for_command``, which
every feature inherits from the SDK's ``Feature`` and which resolves with the
same function (#4308).
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from kestrel_sdk.features.base import Feature as SdkFeature
from kestrel_sdk.native_a2a.types import AgentSkill

from kestrel_sovereign.a2a.task_manager import TaskManager
from kestrel_sovereign.a2a.scope import NativeRecipientScope
from kestrel_sovereign.features.base import Feature as CoreFeature
from kestrel_sovereign.storage.db.sqlite import SQLiteBackend

# A feature subclasses one base or the other: core's ``Feature`` (e.g.
# kestrel-feature-features, which owns ``!feature-add``) or the SDK's (most
# sibling features). Both must route a line by the same rule.
FEATURE_BASES = pytest.mark.parametrize(
    "base", [CoreFeature, SdkFeature], ids=["core_feature", "sdk_feature"]
)


class _Handler:
    """A task provider that recognises only the commands it is given."""

    def __init__(self, commands: dict[str, str] | None = None) -> None:
        self.commands = commands or {}
        self.asked: list[str] = []

    def get_skill_for_command(self, command: str) -> str | None:
        self.asked.append(command)
        return self.commands.get(command)


class _FeatureFallback:
    """A provider whose fallback is a real feature base's ``get_skill_for_command``.

    Every feature registers itself as its provider's handler and none
    overrides that method, so this answers exactly as production does for a
    feature built on ``base``.
    """

    def __init__(self, prefixes: dict[str, str], base: type = SdkFeature) -> None:
        self._tools = [
            SimpleNamespace(name=skill, schema=SimpleNamespace(command_prefix=prefix))
            for prefix, skill in prefixes.items()
        ]
        self._base = base
        self.asked: list[str] = []

    def get_tools(self) -> list[SimpleNamespace]:
        return self._tools

    def get_skill_for_command(self, command: str) -> str | None:
        self.asked.append(command)
        return self._base.get_skill_for_command(self, command)


def _manager() -> TaskManager:
    return TaskManager.from_backend(
        SQLiteBackend(":memory:"),
        scope=NativeRecipientScope("did:kestrel:command-routing-test"),
        owns_backend=False,
        include_memory=False,
        include_feedback=False,
    )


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


@FEATURE_BASES
@pytest.mark.parametrize("command", ["!recalls", "!recall-types", "!recalltypes x"])
def test_no_route_lets_a_prefix_claim_another_word_that_starts_with_it(base, command):
    """``!recall`` claims ``!recalls`` neither in the table nor in the fallback.

    The line reaches the provider's fallback unclaimed. A feature on either
    base answers with the SDK's ``Feature.get_skill_for_command``, which
    resolves with the same whole-word function the table uses (#4308), so
    nothing routes it.
    """
    manager = _manager()
    handler = _FeatureFallback(RECALL, base)
    _register(manager, "save", dict(RECALL), handler)

    assert manager.get_agent_for_command(command) is None
    assert handler.asked == [command]


@FEATURE_BASES
def test_the_table_and_the_feature_fallback_share_one_resolver(monkeypatch, base):
    """Both routes call ``resolve_command_prefix``; neither keeps its own loop."""
    import kestrel_sdk.features.base as sdk_feature_module

    import kestrel_sovereign.a2a.task_manager as task_manager_module

    calls: list[str] = []

    def spy(command, prefixes):
        calls.append(command)
        return None

    manager = _manager()
    _register(manager, "save", dict(RECALL), _FeatureFallback(RECALL, base))
    monkeypatch.setattr(task_manager_module, "resolve_command_prefix", spy)
    monkeypatch.setattr(sdk_feature_module, "resolve_command_prefix", spy)

    assert manager.get_agent_for_command("!recall types") is None
    assert calls == ["!recall types", "!recall types"]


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
