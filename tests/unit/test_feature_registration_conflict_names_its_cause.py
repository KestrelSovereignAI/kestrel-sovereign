"""A feature-registration refusal names the feature and the check that failed (#4629).

A scheduled task that hits ``Original feature ownership or registration
changed`` on every tick recorded nothing else, so which of the five checks
failed could not be told from the log. Each check now has its own reason.
"""

from types import SimpleNamespace

import pytest
from kestrel_sdk.resources import ResourceConflict

from kestrel_sovereign.agent.tool_registry import _require_original_feature_registration


class _ProbeFeature:
    def __init__(self, agent, *, enabled=True, token=None, pending=False):
        self.agent = agent
        self.enabled = enabled
        self._kestrel_activation_token = token
        self._kestrel_activation_pending = pending


def _host(did="did:example:owner"):
    return SimpleNamespace(did=did, features={})


def _refusal(host, feature, *, registered=True, token=None) -> str:
    with pytest.raises(ResourceConflict) as raised:
        _require_original_feature_registration(
            host, feature, registered=registered, activation_token=token,
        )
    return str(raised.value)


def test_a_current_registration_passes():
    host = _host()
    feature = _ProbeFeature(host)
    host.features["probe"] = feature
    _require_original_feature_registration(
        host, feature, registered=True, activation_token=None,
    )


def test_a_feature_bound_to_a_reloaded_agent_names_the_same_did():
    host = _host()
    feature = _ProbeFeature(_host())
    host.features["probe"] = feature
    assert _refusal(host, feature) == (
        "Original feature ownership or registration changed: _ProbeFeature "
        "is bound to a different agent object with the same DID"
    )


def test_a_feature_bound_to_another_tenant_says_another_did_without_naming_it():
    host = _host()
    feature = _ProbeFeature(_host("did:example:someone-else"))
    host.features["probe"] = feature
    message = _refusal(host, feature)
    assert message.endswith("_ProbeFeature is bound to an agent with another DID")
    assert "did:example" not in message


def test_a_feature_bound_to_no_agent():
    host = _host()
    feature = _ProbeFeature(None)
    host.features["probe"] = feature
    assert _refusal(host, feature).endswith("is bound to no agent")


@pytest.mark.parametrize(
    ("enabled", "described"),
    [(False, "enabled=False"), (1, "enabled is a int, not True"),
     ("true", "enabled is a str, not True")],
)
def test_a_feature_not_enabled_exactly(enabled, described):
    host = _host()
    feature = _ProbeFeature(host, enabled=enabled)
    host.features["probe"] = feature
    assert _refusal(host, feature).endswith(f"is not enabled ({described})")


class _Revealing:
    """A value whose repr and comparison are hostile: describing a refusal
    must neither print it nor run it."""

    def __repr__(self):
        raise RuntimeError("repr ran")

    def __str__(self):
        return "sk-secret-value"

    def __eq__(self, other):
        raise ValueError("eq ran")

    __hash__ = None


def test_a_non_bool_enabled_is_described_by_type_only():
    host = _host()
    feature = _ProbeFeature(host, enabled=_Revealing())
    host.features["probe"] = feature
    message = _refusal(host, feature)
    assert message.endswith("is not enabled (enabled is a _Revealing, not True)")
    assert "sk-secret" not in message


class _AgentWithDidProperty:
    @property
    def did(self):
        raise RuntimeError("did property ran")


@pytest.mark.parametrize(
    "bound",
    [SimpleNamespace(), _AgentWithDidProperty(), SimpleNamespace(did=_Revealing())],
    ids=["no-did", "did-property", "did-not-a-string"],
)
def test_an_agent_without_a_plain_did_is_still_refused_as_a_conflict(bound):
    host = _host()
    feature = _ProbeFeature(bound)
    host.features["probe"] = feature
    assert _refusal(host, feature).endswith(
        "is bound to a different agent object (no DID to compare)"
    )


def test_a_feature_marked_activation_pending():
    host = _host()
    feature = _ProbeFeature(host, pending=True)
    host.features["probe"] = feature
    assert _refusal(host, feature).endswith(
        "is marked activation-pending (an activation or disable in progress, "
        "or one that failed)"
    )


def test_a_feature_activated_again_after_selection():
    host = _host()
    feature = _ProbeFeature(host, token=object())
    host.features["probe"] = feature
    assert _refusal(host, feature, token=object()).endswith(
        "was activated again after the tool was selected"
    )


def test_a_feature_removed_from_the_feature_map():
    host = _host()
    feature = _ProbeFeature(host)
    assert _refusal(host, feature, registered=True).endswith(
        "is no longer in the agent's feature map"
    )
