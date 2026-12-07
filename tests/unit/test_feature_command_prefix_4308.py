"""``Feature.get_skill_for_command`` resolves whole words, longest first (#4308).

The resolver lives in the SDK (``kestrel_sdk.tools.resolve_command_prefix``,
0.56.0). Core keeps no copy of it, and core's ``Feature`` inherits the SDK's
``get_skill_for_command`` rather than overriding it, so a feature routes the
same way whichever base it subclasses.
"""

from __future__ import annotations

import importlib.util
from types import SimpleNamespace

import kestrel_sdk.tools
import pytest
from kestrel_sdk.features.base import Feature as SdkFeature
from kestrel_sdk.tools import resolve_command_prefix

import kestrel_sovereign.a2a.task_manager as task_manager_module
from kestrel_sovereign.features.base import Feature as CoreFeature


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
FEATURE_BASES = pytest.mark.parametrize(
    "Feature", [CoreFeature, SdkFeature], ids=["core_feature", "sdk_feature"]
)


def test_core_keeps_one_resolver_and_it_is_the_sdks():
    """No second copy: every core caller reaches the SDK's function."""
    assert CoreFeature.get_skill_for_command is SdkFeature.get_skill_for_command
    assert task_manager_module.resolve_command_prefix is kestrel_sdk.tools.resolve_command_prefix
    assert importlib.util.find_spec("kestrel_sovereign.command_prefix") is None


@FEATURE_BASES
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
def test_get_skill_for_command(Feature, ordered, command, skill):
    assert Feature.get_skill_for_command(_Tools(ordered), command) == skill


@FEATURE_BASES
def test_tools_without_a_prefix_are_skipped_and_the_first_duplicate_wins(Feature):
    feature = _Tools([(None, "silent"), ("", "blank"), ("!go", "first"), ("!go", "second")])

    assert Feature.get_skill_for_command(feature, "!go now") == "first"


@pytest.mark.parametrize("ordered", ORDERS)
def test_resolve_command_prefix_returns_the_target_of_the_longest_prefix(ordered):
    assert resolve_command_prefix("!context stash pop", ordered) == "context_stash"
    assert resolve_command_prefix("!recall-types", ordered) is None
    assert resolve_command_prefix("!context", []) is None
