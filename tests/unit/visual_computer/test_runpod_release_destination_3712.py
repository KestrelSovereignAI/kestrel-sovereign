"""Releasing a live RunPod Pod depends on no location check (#3712, rv-3712-5, rv-3712-6).

Stop, takeover and release never check the destination: each only reduces
what the remote machine receives, and refusing a release would leave a paid
Pod running. That holds whether processing no longer permits a remote
environment or the operator has withdrawn ``remote`` from
``permitted_locations``: a grant governs admission and new data going out,
not teardown. A RunPod release goes through its own activation class, not the
generic release the other tests reach, so it is pinned here on that class.

The RunPod lifecycle integration suite needs the canonical acquisition
producer from kestrel-cloud-runpod, which no released version provides yet, so
it skips everywhere. These tests call the real release activation's
currentness check directly, with only its collaborators stood in.

"""
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest
from kestrel_sdk.operator import OperatorAuthorizationError

from kestrel_sovereign.execution_custody import ExecutionAuthorityError
from kestrel_sovereign.visual_computer.runpod_lifecycle import _OriginalRunpodRelease

PROCESSING_REFUSED = "privacy processing policy does not permit a remote visual environment"


def release_activation(runtime):
    """A live, current release activation for a remote Pod."""
    call = object.__new__(_OriginalRunpodRelease)
    lease = SimpleNamespace(lease_id="lease", provider_resource_id="pod",
                            expires_at=datetime.now(UTC)+timedelta(minutes=10))
    request = SimpleNamespace(location="remote", provider_id="runpod-cpu")
    provider = object()
    runtime.providers["runpod-cpu"] = provider
    call._host = SimpleNamespace(_runtime=runtime, _provider=provider, _require_configuration=lambda: None)
    call._record = SimpleNamespace(request=request, lease=lease)
    call._original_request, call._original_lease, call._pod_id = request, lease, "pod"
    call._active, call._check, call._key = True, lambda: None, ("environment-release",)
    runtime.egress._calls[call._key] = call
    return call


def permit(runtime, monkeypatch, locations):
    monkeypatch.setattr(runtime, "policy", replace(runtime.policy, permitted_locations=frozenset(locations)))


@pytest.fixture
def remote_permitted(harness, monkeypatch):
    permit(harness.runtime, monkeypatch, {"local", "remote"})
    return harness.runtime


def processing_refuses(location):
    raise OperatorAuthorizationError(PROCESSING_REFUSED)


@pytest.mark.asyncio
@pytest.mark.parametrize("grant_withdrawn,processing_local", [
    pytest.param(False, True, id="processing-local-only"),
    pytest.param(True, False, id="grant-withdrawn"),
    pytest.param(True, True, id="both"),
])
async def test_a_pod_release_checks_no_location(remote_permitted, monkeypatch, grant_withdrawn, processing_local):
    if grant_withdrawn:
        permit(remote_permitted, monkeypatch, {"local"})
    monkeypatch.setattr(remote_permitted, "check_destination", processing_refuses if processing_local else lambda location: None)
    release_activation(remote_permitted)._check_original()


@pytest.mark.asyncio
async def test_the_release_activation_still_checks_that_it_is_current(remote_permitted, monkeypatch):
    """The stand-ins are not vacuous: the same activation, once retired, is refused."""
    monkeypatch.setattr(remote_permitted, "check_destination", lambda location: None)
    call = release_activation(remote_permitted)
    call._check_original()
    call._active = False
    with pytest.raises(ExecutionAuthorityError, match="Original lifecycle activation retired"):
        call._check_original()
