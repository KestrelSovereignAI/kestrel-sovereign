"""Reading a profile's ``[probes]`` table (#4412 L3b).

The table is provider-neutral: this module only reads keys and types. Each
backend checks the ranges it accepts (``test_deploy_azure_template.py``), and
Cloud Run refuses any declared probe (``test_deploy_cloudrun.py``).
"""

from __future__ import annotations

import dataclasses
from typing import Any

import pytest

from kestrel_sovereign.features.deploy.manager import DeployManager
from kestrel_sovereign.features.deploy.models import (
    DeployManagerError,
    DeploymentProfile,
    DeployProviderType,
)
from kestrel_sovereign.features.deploy.probes import (
    HttpProbe,
    ProbeDeclarationError,
    ProbeKind,
    declared_probes,
)

#: Frinz's probes: a startup probe with up to 10 minutes to pass, then liveness.
FRINZ_PROBES = {
    "startup": {"path": "/live", "period_seconds": 10, "timeout_seconds": 5, "failure_threshold": 60},
    "liveness": {
        "path": "/live",
        "initial_delay_seconds": 45,
        "period_seconds": 30,
        "timeout_seconds": 5,
        "failure_threshold": 3,
    },
}


def _profile(probes: Any, **fields: Any) -> DeploymentProfile:
    return DeploymentProfile(
        provider=DeployProviderType.AZURE_CONTAINER_APPS,
        service_name="frinz-api",
        region="westus3",
        probes=probes,
        **fields,
    )


def test_a_profile_without_probes_declares_none():
    assert declared_probes(_profile({})) == ()
    assert DeploymentProfile(
        provider=DeployProviderType.AZURE_CONTAINER_APPS, service_name="x", region="r"
    ).probes == {}


def test_the_frinz_probes_are_read_with_the_profile_port_and_only_the_declared_timings():
    startup, liveness = declared_probes(_profile(FRINZ_PROBES))

    assert startup == HttpProbe(
        kind=ProbeKind.STARTUP, path="/live", port=8080,
        period_seconds=10, timeout_seconds=5, failure_threshold=60,
    )
    # No initial delay was declared, so none is sent and the platform's applies.
    assert startup.timings() == {"period_seconds": 10, "timeout_seconds": 5, "failure_threshold": 60}
    assert liveness.kind is ProbeKind.LIVENESS
    assert liveness.timings() == {
        "initial_delay_seconds": 45, "period_seconds": 30, "timeout_seconds": 5, "failure_threshold": 3,
    }


def test_probes_come_out_in_kind_order_whatever_the_table_order():
    probes = declared_probes(_profile({"readiness": {"path": "/ready"}, "startup": {"path": "/live"}}))
    assert [probe.kind for probe in probes] == [ProbeKind.STARTUP, ProbeKind.READINESS]


def test_port_defaults_to_the_profile_port_and_can_be_set():
    [probe] = declared_probes(_profile({"readiness": {"path": "/ready"}}, port=9000))
    assert probe.port == 9000
    [probe] = declared_probes(_profile({"readiness": {"path": "/ready", "port": 9100}}, port=9000))
    assert probe.port == 9100


def test_an_unknown_probe_kind_is_refused_by_name():
    with pytest.raises(ProbeDeclarationError, match=r"\[probes\] has unknown keys health; it takes startup, liveness, readiness"):
        declared_probes(_profile({"health": {"path": "/live"}}))


def test_an_unknown_probe_key_is_refused_by_name():
    with pytest.raises(
        ProbeDeclarationError,
        match=r"\[probes.startup\] has unknown keys failureThreshold, success_threshold; it takes path, port",
    ):
        declared_probes(_profile({"startup": {"path": "/live", "failureThreshold": 60, "success_threshold": 1}}))


@pytest.mark.parametrize("raw", ["startup", ["startup"], 1])
def test_a_probes_value_that_is_not_a_table_is_refused(raw):
    with pytest.raises(ProbeDeclarationError, match=r"\[probes\] must be a table"):
        declared_probes(_profile(raw))


def test_a_probe_that_is_not_a_table_is_refused():
    with pytest.raises(ProbeDeclarationError, match=r"\[probes.liveness\] must be a table, not str"):
        declared_probes(_profile({"liveness": "/live"}))


def test_a_probe_without_a_path_is_refused():
    with pytest.raises(ProbeDeclarationError, match=r"\[probes.liveness\] sets no path"):
        declared_probes(_profile({"liveness": {"port": 8080}}))


@pytest.mark.parametrize("path", ["live", "", "/live check", "/live\n", 7, None])
def test_a_path_that_is_not_a_request_path_is_refused(path):
    with pytest.raises(ProbeDeclarationError, match=r"\[probes.startup\] path = .* is not a request path"):
        declared_probes(_profile({"startup": {"path": path}}))


@pytest.mark.parametrize("port", [0, 65536, -1, "8080", 8080.0, True])
def test_a_port_that_is_not_a_port_number_is_refused(port):
    with pytest.raises(ProbeDeclarationError, match=r"\[probes.startup\] port = .* is not a port number"):
        declared_probes(_profile({"startup": {"path": "/live", "port": port}}))


def test_a_profile_port_that_is_not_a_port_number_is_refused_when_a_probe_uses_it():
    with pytest.raises(ProbeDeclarationError, match="port = 0 is not a port number"):
        declared_probes(_profile({"startup": {"path": "/live"}}, port=0))


@pytest.mark.parametrize("timing", ["initial_delay_seconds", "period_seconds", "timeout_seconds", "failure_threshold"])
@pytest.mark.parametrize("value", ["10", 10.0, True, None])
def test_a_timing_that_is_not_a_whole_number_is_refused(timing, value):
    with pytest.raises(ProbeDeclarationError, match=rf"\[probes.startup\] {timing} = .* must be a whole number"):
        declared_probes(_profile({"startup": {"path": "/live", timing: value}}))


def test_a_probe_declaration_error_is_a_deploy_error():
    assert issubclass(ProbeDeclarationError, DeployManagerError)


def test_the_manager_loads_the_probes_table_and_reads_it_only_when_used():
    config = {
        "profiles": {
            "frinz": {
                "provider": "azure",
                "service_name": "frinz-api",
                "region": "westus3",
                "probes": FRINZ_PROBES,
            },
            # A malformed table refuses only this profile's operations.
            "broken": {
                "provider": "azure",
                "service_name": "frinz-broken",
                "region": "westus3",
                "probes": {"startup": {"path": "/live", "periodSeconds": 10}},
            },
        }
    }
    manager = DeployManager(config=config)

    assert [probe.kind for probe in declared_probes(manager.get_profile("frinz"))] == [
        ProbeKind.STARTUP, ProbeKind.LIVENESS,
    ]
    with pytest.raises(ProbeDeclarationError, match="unknown keys periodSeconds"):
        declared_probes(manager.get_profile("broken"))


def test_http_probe_is_frozen():
    [probe] = declared_probes(_profile({"startup": {"path": "/live"}}))
    with pytest.raises(dataclasses.FrozenInstanceError):
        probe.path = "/other"  # type: ignore[misc]
