"""``Feature.get_skill_for_command`` resolves whole words, longest first (#4308)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from kestrel_sovereign.command_prefix import resolve_command_prefix
from kestrel_sovereign.features.base import Feature


CONTEXT = {
    "!context": "context",
    "!context stash": "context_stash",
    "!recall": "recall",
    "!recall types": "recall_types",
}


class _Tools:
    """Stands in for a feature: ``get_tools()`` in a chosen declaration order."""

    def __init__(self, prefixes):
        self._tools = [
            SimpleNamespace(name=skill, schema=SimpleNamespace(command_prefix=prefix))
            for prefix, skill in prefixes
        ]

    def get_tools(self):
        return self._tools


ORDERS = [list(CONTEXT.items()), list(reversed(CONTEXT.items()))]


@pytest.mark.parametrize("ordered", ORDERS)
@pytest.mark.parametrize(
    ("command", "skill"),
    [
        # longest registered prefix, whatever the declaration order
        ("!context stash pop", "context_stash"),
        ("!context stash", "context_stash"),
        ("!recall types now", "recall_types"),
        # exact match and trailing arguments
        ("!context", "context"),
        ("!context show 3", "context"),
        ("!recall some words", "recall"),
        ("  !Context\tSTASH  pop ", "context_stash"),
        # a prefix never claims another word that merely starts with it
        ("!recall-types", None),
        ("!recalls", None),
        ("!contexts stash", None),
        ("!unknown", None),
        ("", None),
    ],
)
def test_get_skill_for_command(ordered, command, skill):
    assert Feature.get_skill_for_command(_Tools(ordered), command) == skill


def test_tools_without_a_prefix_are_skipped_and_the_first_duplicate_wins():
    feature = _Tools([(None, "silent"), ("", "blank"), ("!go", "first"), ("!go", "second")])

    assert Feature.get_skill_for_command(feature, "!go now") == "first"


@pytest.mark.parametrize("ordered", ORDERS)
def test_resolve_command_prefix_returns_the_target_of_the_longest_prefix(ordered):
    assert resolve_command_prefix("!context stash pop", ordered) == "context_stash"
    assert resolve_command_prefix("!recall-types", ordered) is None
    assert resolve_command_prefix("!context", []) is None
