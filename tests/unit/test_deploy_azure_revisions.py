"""Azure Container Apps revisions and quiesce, as the provider writes them (#4412 L3).

The conformance suite (``test_deploy_release_conformance.py``) shows what a
backend does through the contract. These tests pin what only Azure has to
get right: each write is a JSON merge patch that keeps multiple-revision
mode, the ingress and the traffic split as explicit revision weights; an
app, environment or secret the release cannot use is refused by name and
never created, switched or rewritten; a write whose outcome is unknown is
read back and never re-issued; and quiesce holds traffic on a revision of
the profile's ``maintenance_image`` while it drains the rest.

Every Azure call goes to ``tests.shared.fake_container_apps``.
"""

from __future__ import annotations

import copy
import dataclasses
from datetime import timedelta
from typing import Any, Dict, List, Optional

import pytest

pytest.importorskip("azure.mgmt.appcontainers", reason="cloud extra not installed")

from azure.core.exceptions import (  # noqa: E402
    DeserializationError,
    HttpResponseError,
    ServiceResponseError,
)
from azure.mgmt.appcontainers.models import (  # noqa: E402
    Container,
    Scale,
    Secret,
    Template,
    TrafficWeight,
)

from kestrel_sovereign.features.deploy.contract import (  # noqa: E402
    ImageDigestRef,
    InexactIdentityError,
    QuiesceError,
    RevisionId,
    drain_shortfalls,
)
from kestrel_sovereign.features.deploy.models import DeployManagerError  # noqa: E402
from kestrel_sovereign.features.deploy.providers.azure_container import (  # noqa: E402
    require_maintenance_image,
    require_managed_environment,
)
from tests.shared.fake_container_apps import SeededRelease  # noqa: E402

WAIT = dict(drain_timeout=timedelta(seconds=5), poll_interval=timedelta(0))
ACTIVATE = dict(activation_timeout=timedelta(seconds=5), poll_interval=timedelta(0))
HOLDING = "frinz-api--hold-999999999999"


@pytest.fixture
def seeded() -> SeededRelease:
    return SeededRelease()


async def _create(seeded: SeededRelease, suffix: str = "rel-1", **kwargs: Any) -> RevisionId:
    return await seeded.provider.create_revision(
        seeded.new_image, seeded.profile, seeded.refs, revision_suffix=suffix, **kwargs
    )


def _updates(seeded: SeededRelease) -> List[Dict[str, Any]]:
    """The body of every container app update the provider sent, in order."""
    return [kwargs["body"] for call, kwargs in seeded.fake.calls
            if call == "container_apps.begin_update"]


def _writes(seeded: SeededRelease) -> List[str]:
    """Every call that changes Azure state."""
    reads = {"get", "list_revisions", "get_revision", "list"}
    return [call for call, _ in seeded.fake.calls
            if call.rsplit(".", 1)[-1] not in reads and call != "job_execution"]


def _traffic(seeded: SeededRelease) -> Dict[str, int]:
    """Where requests go: each revision's effective weight, not the configured split."""
    return {
        revision.name: revision.traffic_weight
        for revision in seeded.fake._revisions_of("frinz-api")
        if revision.traffic_weight
    }


def _configured(seeded: SeededRelease) -> Dict[str, int]:
    return {
        entry.revision_name: entry.weight
        for entry in seeded.app().configuration.ingress.traffic
        if entry.weight
    }


# ---------------------------------------------------------------------------
# create_revision: the merge patch it sends
# ---------------------------------------------------------------------------


async def test_create_keeps_the_mode_the_ingress_and_the_split_as_explicit_weights(seeded):
    created = await _create(seeded)

    assert created == RevisionId("frinz-api", "frinz-api--rel-1")
    [body] = _updates(seeded)
    configuration = body["properties"]["configuration"]
    # Configuration() alone would say Single; Ingress() alone, internal.
    assert configuration["activeRevisionsMode"] == "Multiple"
    ingress = configuration["ingress"]
    assert (ingress["external"], ingress["targetPort"]) == (True, 8080)
    assert ingress["traffic"] == [
        {"revisionName": seeded.live.name, "weight": 100, "latestRevision": False}
    ]
    assert "registries" not in configuration
    template = body["properties"]["template"]
    assert template["revisionSuffix"] == "rel-1"
    assert template["initContainers"] == []
    [container] = template["containers"]
    assert container["image"] == str(seeded.new_image)
    assert {"name": "DATABASE_URL", "secretRef": f"database-url-{seeded.version}"} in container["env"]
    assert _traffic(seeded) == {seeded.live.name: 100}


async def test_each_pinned_version_is_its_own_app_secret_and_earlier_ones_are_kept(seeded):
    earlier = Secret(
        name="database-url-" + "b" * 32,
        key_vault_url=f"{seeded.vault}/secrets/db-url/{'b' * 32}",
        identity=seeded.identity,
    )
    seeded.app().configuration.secrets = [earlier]

    await _create(seeded)

    [body] = _updates(seeded)
    assert body["properties"]["configuration"]["secrets"] == [
        {"name": earlier.name, "keyVaultUrl": earlier.key_vault_url, "identity": seeded.identity},
        {
            "name": f"database-url-{seeded.version}",
            "keyVaultUrl": f"{seeded.vault}/secrets/db-url/{seeded.version}",
            "identity": seeded.identity,
        },
    ]


async def test_a_revision_without_secrets_sends_no_secrets(seeded):
    seeded.profile = dataclasses.replace(seeded.profile, secrets={})
    seeded.refs = {}
    await _create(seeded)
    [body] = _updates(seeded)
    assert "secrets" not in body["properties"]["configuration"]


async def test_an_app_secret_holding_a_value_is_refused(seeded):
    seeded.app().configuration.secrets = [Secret(name="legacy", value="not-a-reference")]
    with pytest.raises(DeployManagerError, match="secret legacy holds a value") as refused:
        await _create(seeded)
    assert "not-a-reference" not in str(refused.value)
    assert _writes(seeded) == []


async def test_an_app_secret_of_the_same_name_with_another_reference_is_refused(seeded):
    seeded.app().configuration.secrets = [
        Secret(
            name=f"database-url-{seeded.version}",
            key_vault_url=f"{seeded.vault}/secrets/other/{seeded.version}",
            identity=seeded.identity,
        )
    ]
    with pytest.raises(DeployManagerError, match="already references"):
        await _create(seeded)
    assert _writes(seeded) == []


async def test_a_name_set_as_value_and_secret_is_refused(seeded):
    with pytest.raises(DeployManagerError, match="DATABASE_URL is set both"):
        await _create(seeded, env_vars={"DATABASE_URL": "postgres://inline"})
    assert _writes(seeded) == []


# ---------------------------------------------------------------------------
# create_revision: what it refuses, and never changes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["Single", "Labels", None])
async def test_an_app_not_in_multiple_revision_mode_is_refused_never_switched(seeded, mode):
    seeded.app().configuration.active_revisions_mode = mode
    with pytest.raises(DeployManagerError, match="multiple-revision mode") as refused:
        await _create(seeded)
    assert "never switched" in str(refused.value)
    assert _writes(seeded) == []
    with pytest.raises(DeployManagerError, match="^list_revisions failed: .*multiple-revision"):
        await seeded.provider.list_revisions(seeded.profile)


async def test_an_app_that_does_not_exist_is_refused_never_created(seeded):
    del seeded.fake.apps["frinz-api"]
    with pytest.raises(DeployManagerError, match="does not exist .* never created"):
        await _create(seeded)
    assert _writes(seeded) == []


async def test_an_app_without_ingress_is_refused(seeded):
    seeded.app().configuration.ingress = None
    with pytest.raises(DeployManagerError, match="has no ingress"):
        await _create(seeded)
    assert _writes(seeded) == []


async def test_an_app_in_another_environment_is_refused(seeded):
    seeded.app().managed_environment_id = seeded.environment.replace("frinz-env", "other-env")
    with pytest.raises(DeployManagerError, match="is not in managed_environment"):
        await _create(seeded)
    assert _writes(seeded) == []


async def test_an_app_that_does_not_pull_as_the_identity_is_refused(seeded):
    seeded.app().configuration.registries[0].identity = "system"
    with pytest.raises(DeployManagerError, match="does not pull from frinzacr.azurecr.io"):
        await _create(seeded)
    assert _writes(seeded) == []


async def test_the_holding_suffix_is_reserved(seeded):
    with pytest.raises(InexactIdentityError, match="is reserved"):
        await _create(seeded, suffix="hold-123")
    assert seeded.fake.calls == []


async def test_a_split_that_does_not_total_100_creates_nothing(seeded):
    seeded.fake._revision("frinz-api", seeded.live.name).traffic_weight = 60
    with pytest.raises(DeployManagerError, match="totals 60%, not 100%"):
        await _create(seeded)
    assert _writes(seeded) == []


# ---------------------------------------------------------------------------
# A write whose outcome is unknown is read back, never re-issued (X3)
# ---------------------------------------------------------------------------


async def test_a_write_that_failed_after_it_applied_reads_back_as_created(seeded):
    seeded.fake.fail("container_apps.begin_update:after", ServiceResponseError("reset"))
    created = await _create(seeded)
    assert created.name == "frinz-api--rel-1"
    assert len(_updates(seeded)) == 1


async def test_a_write_that_was_rejected_reads_back_as_not_created(seeded):
    seeded.fake.fail("container_apps.begin_update", HttpResponseError("409 conflict"))
    with pytest.raises(DeployManagerError, match="was not created: 409 conflict"):
        await _create(seeded)
    assert len(_updates(seeded)) == 1


async def test_a_write_that_outlasts_its_wait_is_named_as_one_that_may_apply(seeded):
    seeded.fake.updates_outlast_the_wait = True
    with pytest.raises(DeployManagerError, match="still running after 600 s and may yet apply"):
        await _create(seeded)
    assert len(_updates(seeded)) == 1

    # It applies later, at 0%: the suffix is spent, and nothing is routed to it.
    seeded.fake.updates_outlast_the_wait = False
    seeded.fake.finish_pending_updates()
    assert _traffic(seeded) == {seeded.live.name: 100}
    with pytest.raises(DeployManagerError, match="already exists"):
        await _create(seeded)


async def test_a_new_revision_that_reads_back_with_traffic_is_refused(seeded):
    """The write landed, but traffic reached the new revision: not a 0% create."""
    apps = seeded.fake.container_apps
    update = apps.begin_update

    def routed_to_the_new_revision(**kwargs: Any) -> Any:
        poller = update(**kwargs)
        app = seeded.app()
        app.configuration.ingress.traffic = [
            TrafficWeight(revision_name=seeded.live.name, weight=50),
            TrafficWeight(revision_name="frinz-api--rel-1", weight=50),
        ]
        seeded.fake._route(app)
        return poller

    apps.begin_update = routed_to_the_new_revision
    with pytest.raises(DeployManagerError, match="a new revision must start at 0%"):
        await _create(seeded)


async def test_a_revision_of_that_name_running_other_bytes_is_not_taken_as_created(seeded):
    """Another writer took the suffix between the listing and the write."""
    apps = seeded.fake.container_apps
    update = apps.begin_update

    def raced(**kwargs: Any) -> Any:
        theirs = copy.deepcopy(kwargs["container_app_envelope"])
        theirs.template.containers[0].image = str(seeded.live_image)
        return update(**{**kwargs, "container_app_envelope": theirs})

    apps.begin_update = raced
    with pytest.raises(DeployManagerError, match="does not run .* not created by this release"):
        await _create(seeded)


async def test_a_revision_listing_that_cannot_be_read_raises(seeded):
    seeded.fake.fail("container_apps_revisions.list_revisions", DeserializationError("bad json"))
    with pytest.raises(DeployManagerError, match="^list_revisions failed: could not list"):
        await seeded.provider.list_revisions(seeded.profile)


# ---------------------------------------------------------------------------
# promote, deactivate, revision_url, rollback
# ---------------------------------------------------------------------------


async def test_promote_sends_one_explicit_weight_and_nothing_else(seeded):
    created = await _create(seeded)
    await seeded.provider.promote(created)

    body = _updates(seeded)[-1]
    configuration = body["properties"]["configuration"]
    assert configuration["ingress"]["traffic"] == [
        {"revisionName": created.name, "weight": 100, "latestRevision": False}
    ]
    assert configuration["activeRevisionsMode"] == "Multiple"
    assert set(configuration) == {"activeRevisionsMode", "ingress"}
    assert "template" not in body["properties"]
    assert _traffic(seeded) == {created.name: 100}


async def test_a_promote_still_running_is_not_success_though_it_shows_requested(seeded):
    """ARM shows the requested split while the update runs; that is not applied."""
    created = await _create(seeded)
    seeded.fake.updates_outlast_the_wait = True
    with pytest.raises(
        DeployManagerError,
        match="provisioningState=InProgress after routing it all to .* may yet apply",
    ):
        await seeded.provider.promote(created)
    assert _configured(seeded) == {created.name: 100}
    assert _traffic(seeded) == {seeded.live.name: 100}


async def test_a_promote_that_failed_after_acceptance_is_not_success(seeded):
    """After a failed update ARM still shows the split it was asked for."""
    created = await _create(seeded)
    seeded.fake.updates_fail_after_accepting = True
    with pytest.raises(DeployManagerError, match="provisioningState=Failed after routing"):
        await seeded.provider.promote(created)
    assert _configured(seeded) == {created.name: 100}
    assert _traffic(seeded) == {seeded.live.name: 100}


async def test_a_split_that_took_effect_while_the_update_still_runs_is_not_done(seeded):
    """Effective weights alone are not enough: the update may still fail or revert."""
    created = await _create(seeded)
    apps = seeded.fake.container_apps
    update = apps.begin_update

    def applied_but_running(**kwargs: Any) -> Any:
        poller = update(**kwargs)
        seeded.app().provisioning_state = "InProgress"
        return poller

    apps.begin_update = applied_but_running
    with pytest.raises(DeployManagerError, match="provisioningState=InProgress after routing"):
        await seeded.provider.promote(created)
    assert _traffic(seeded) == {created.name: 100}


async def test_a_split_that_applied_but_differs_from_the_request_is_refused(seeded):
    """Configured and effective both confirm: here the effective split differs."""
    created = await _create(seeded)
    apps = seeded.fake.container_apps
    update = apps.begin_update

    def applied_elsewhere(**kwargs: Any) -> Any:
        poller = update(**kwargs)
        seeded.fake._revision("frinz-api", created.name).traffic_weight = 0
        seeded.fake._revision("frinz-api", seeded.live.name).traffic_weight = 100
        return poller

    apps.begin_update = applied_elsewhere
    with pytest.raises(DeployManagerError, match="reads \\{'frinz-api--live': 100\\}"):
        await seeded.provider.promote(created)


async def test_a_split_following_latest_revision_is_refused_on_read_back(seeded):
    created = await _create(seeded)
    apps = seeded.fake.container_apps
    update = apps.begin_update

    def follows_latest(**kwargs: Any) -> Any:
        poller = update(**kwargs)
        app = seeded.app()
        app.configuration.ingress.traffic = [TrafficWeight(latest_revision=True, weight=100)]
        seeded.fake._route(app)
        return poller

    apps.begin_update = follows_latest
    with pytest.raises(DeployManagerError, match="routes traffic by latestRevision"):
        await seeded.provider.promote(created)


@pytest.mark.parametrize("operation", ["create", "promote", "deactivate", "rollback", "quiesce"])
async def test_nothing_is_written_while_an_earlier_update_runs(seeded, operation):
    created = await _create(seeded)
    seeded.fake.updates_outlast_the_wait = True
    with pytest.raises(DeployManagerError):
        await seeded.provider.promote(created)
    seeded.fake.updates_outlast_the_wait = False
    seeded.fake.calls.clear()

    act = {
        "create": lambda: _create(seeded, suffix="rel-2"),
        "promote": lambda: seeded.provider.promote(created),
        "deactivate": lambda: seeded.provider.deactivate(created),
        "rollback": lambda: seeded.provider.rollback(seeded.live, seeded.live_image, **ACTIVATE),
        "quiesce": lambda: seeded.provider.quiesce(seeded.profile, **WAIT),
    }[operation]
    with pytest.raises(DeployManagerError, match="provisioningState=InProgress: an earlier"):
        await act()
    assert _writes(seeded) == []


async def test_a_rollback_to_an_inactive_revision_activates_nothing_while_an_update_runs(
    seeded,
):
    await seeded.provider.quiesce(seeded.profile, **WAIT)
    seeded.fake.updates_outlast_the_wait = True
    with pytest.raises(DeployManagerError, match="may yet apply"):
        await _create(seeded)
    seeded.fake.updates_outlast_the_wait = False
    seeded.fake.calls.clear()

    with pytest.raises(DeployManagerError, match="provisioningState=InProgress: an earlier"):
        await seeded.provider.rollback(seeded.live, seeded.live_image, **ACTIVATE)
    assert _writes(seeded) == []
    assert seeded.fake._revision("frinz-api", seeded.live.name).active is False


async def test_a_create_whose_update_still_runs_is_not_done(seeded):
    """The revision is there at 0%, but the update creating it has not finished."""
    apps = seeded.fake.container_apps
    update = apps.begin_update

    def created_but_running(**kwargs: Any) -> Any:
        poller = update(**kwargs)
        seeded.app().provisioning_state = "InProgress"
        return poller

    apps.begin_update = created_but_running
    with pytest.raises(DeployManagerError, match="provisioningState=InProgress after creating"):
        await _create(seeded)


async def test_a_rollback_during_a_quiesce_write_that_may_apply_is_refused(seeded):
    """The review's regime (a) case: the rollback must not report success.

    The quiesce's route to the holding revision outlasts its wait. A
    rollback then refuses while that write runs, rather than reading the
    old split back as restored; once the write lands, the rollback works.
    """
    apps = seeded.fake.container_apps
    update = apps.begin_update
    writes = {"n": 0}

    def the_route_outlasts_its_wait(**kwargs: Any) -> Any:
        writes["n"] += 1
        seeded.fake.updates_outlast_the_wait = writes["n"] == 2
        try:
            return update(**kwargs)
        finally:
            seeded.fake.updates_outlast_the_wait = False

    apps.begin_update = the_route_outlasts_its_wait
    with pytest.raises(QuiesceError, match="may yet apply") as failed:
        await seeded.provider.quiesce(seeded.profile, **WAIT)
    apps.begin_update = update
    assert failed.value.prior_traffic == ((seeded.live, 100),)

    with pytest.raises(DeployManagerError, match="has not finished and may yet apply"):
        await seeded.provider.rollback(seeded.live, seeded.live_image, **ACTIVATE)

    seeded.fake.finish_pending_updates()
    assert _traffic(seeded) == {HOLDING: 100}
    await seeded.provider.rollback(seeded.live, seeded.live_image, **ACTIVATE)
    assert _traffic(seeded) == {seeded.live.name: 100}


async def test_the_holding_revision_is_never_promoted(seeded):
    record = await seeded.provider.quiesce(seeded.profile, **WAIT)
    with pytest.raises(DeployManagerError, match="a holding revision is never promoted"):
        await seeded.provider.promote(record.holding)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("active", False),
        ("provisioning_state", "Provisioning"),
        ("running_state", "Failed"),
        ("health_state", "Unhealthy"),
    ],
)
async def test_a_revision_that_is_not_ready_is_not_promoted(seeded, field, value):
    created = await _create(seeded)
    setattr(seeded.fake._revision("frinz-api", created.name), field, value)
    with pytest.raises(DeployManagerError, match="is not ready"):
        await seeded.provider.promote(created)
    assert _traffic(seeded) == {seeded.live.name: 100}


async def test_a_revision_that_does_not_exist_is_not_promoted(seeded):
    with pytest.raises(DeployManagerError, match="does not exist"):
        await seeded.provider.promote(RevisionId("frinz-api", "frinz-api--absent"))


async def test_the_revision_url_is_its_own_fqdn(seeded):
    created = await _create(seeded)
    url = await seeded.provider.revision_url(created)
    assert url == f"https://{seeded.fake._revision('frinz-api', created.name).fqdn}"
    assert url != f"https://{seeded.fake._revision('frinz-api', seeded.live.name).fqdn}"


async def test_an_inactive_revision_has_no_url_to_gate(seeded):
    created = await _create(seeded)
    await seeded.provider.deactivate(created)
    with pytest.raises(DeployManagerError, match="is not active"):
        await seeded.provider.revision_url(created)


async def test_deactivating_an_inactive_revision_changes_nothing(seeded):
    created = await _create(seeded)
    await seeded.provider.deactivate(created)
    before = len(_writes(seeded))
    await seeded.provider.deactivate(created)
    assert len(_writes(seeded)) == before


async def test_a_rollback_whose_revision_never_activates_moves_no_traffic(seeded):
    record = await seeded.provider.quiesce(seeded.profile, **WAIT)
    revisions = seeded.fake.container_apps_revisions
    activate = revisions.activate_revision

    def activate_without_provisioning(**kwargs: Any) -> None:
        activate(**kwargs)
        seeded.fake._revision("frinz-api", kwargs["revision_name"]).provisioning_state = (
            "Provisioning"
        )

    revisions.activate_revision = activate_without_provisioning
    with pytest.raises(DeployManagerError, match="did not read back active and provisioned"):
        await seeded.provider.rollback(
            seeded.live, seeded.live_image,
            activation_timeout=timedelta(milliseconds=50), poll_interval=timedelta(0),
        )
    assert _traffic(seeded) == {record.holding.name: 100}


@pytest.mark.parametrize(
    "wait",
    [
        dict(activation_timeout=timedelta(0), poll_interval=timedelta(0)),
        dict(activation_timeout=60, poll_interval=timedelta(0)),
        dict(activation_timeout=timedelta(seconds=5), poll_interval=timedelta(seconds=-1)),
    ],
)
async def test_a_rollback_wait_that_cannot_end_is_refused_before_any_change(seeded, wait):
    with pytest.raises(TypeError):
        await seeded.provider.rollback(seeded.live, seeded.live_image, **wait)
    assert seeded.fake.calls == []


# ---------------------------------------------------------------------------
# quiesce: hold traffic on the maintenance image, drain the rest
# ---------------------------------------------------------------------------


async def test_quiesce_creates_the_holding_revision_from_the_maintenance_image(seeded):
    record = await seeded.provider.quiesce(seeded.profile, **WAIT)

    assert record.holding == RevisionId("frinz-api", HOLDING)
    create, route = _updates(seeded)
    template = create["properties"]["template"]
    assert template["revisionSuffix"] == "hold-999999999999"
    assert template["scale"] == {"minReplicas": 0, "maxReplicas": 1}
    [container] = template["containers"]
    assert container["image"] == str(seeded.maintenance_image)
    assert "env" not in container
    assert "secrets" not in create["properties"]["configuration"]
    # Created at 0%, and only then given the traffic.
    assert create["properties"]["configuration"]["ingress"]["traffic"] == [
        {"revisionName": seeded.live.name, "weight": 100, "latestRevision": False}
    ]
    assert route["properties"]["configuration"]["ingress"]["traffic"] == [
        {"revisionName": HOLDING, "weight": 100, "latestRevision": False}
    ]
    assert record.quiesced == (seeded.live,)
    assert record.prior_traffic == ((seeded.live, 100),)


async def test_quiesce_deactivates_only_after_the_traffic_moved(seeded):
    await seeded.provider.quiesce(seeded.profile, **WAIT)
    writes = _writes(seeded)
    assert writes == [
        "container_apps.begin_update",
        "container_apps.begin_update",
        "container_apps_revisions.deactivate_revision",
    ]


async def test_quiesce_again_reuses_the_holding_revision(seeded):
    await seeded.provider.quiesce(seeded.profile, **WAIT)
    seeded.fake.calls.clear()
    record = await seeded.provider.quiesce(seeded.profile, **WAIT)
    assert record.quiesced == ()
    [route] = _updates(seeded)
    assert "template" not in route["properties"]


async def test_quiesce_reactivates_an_inactive_holding_revision(seeded):
    record = await seeded.provider.quiesce(seeded.profile, **WAIT)
    await seeded.provider.rollback(seeded.live, seeded.live_image, **ACTIVATE)
    await seeded.provider.deactivate(record.holding)
    seeded.fake.calls.clear()

    await seeded.provider.quiesce(seeded.profile, **WAIT)
    assert "container_apps_revisions.activate_revision" in _writes(seeded)
    assert _traffic(seeded) == {HOLDING: 100}


async def test_a_holding_revision_running_other_bytes_is_refused(seeded):
    await seeded.provider.quiesce(seeded.profile, **WAIT)
    await seeded.provider.rollback(seeded.live, seeded.live_image, **ACTIVATE)
    seeded.fake._revision("frinz-api", HOLDING).template.containers[0].image = str(
        seeded.new_image
    )
    seeded.fake.calls.clear()
    with pytest.raises(DeployManagerError, match="not maintenance_image"):
        await seeded.provider.quiesce(seeded.profile, **WAIT)
    assert _writes(seeded) == []


async def test_quiesce_moves_no_traffic_to_a_holding_revision_that_is_not_ready(seeded):
    seeded.fake.new_revision_state = ("Failed", "Failed", "Unhealthy")
    with pytest.raises(
        QuiesceError, match="did not read back ready .* no traffic was moved"
    ) as failed:
        await seeded.provider.quiesce(
            seeded.profile,
            drain_timeout=timedelta(milliseconds=50),
            poll_interval=timedelta(milliseconds=5),
        )
    assert failed.value.prior_traffic == ((seeded.live, 100),)
    assert _traffic(seeded) == {seeded.live.name: 100}
    assert seeded.fake._revision("frinz-api", seeded.live.name).active is True


async def test_a_holding_revision_that_fails_after_taking_traffic_is_not_drained(seeded):
    apps = seeded.fake.container_apps
    update = apps.begin_update

    def holding_fails_once_routed(**kwargs: Any) -> Any:
        poller = update(**kwargs)
        if _traffic(seeded) == {HOLDING: 100}:
            seeded.fake._revision("frinz-api", HOLDING).health_state = "Unhealthy"
        return poller

    apps.begin_update = holding_fails_once_routed
    with pytest.raises(QuiesceError, match=f"{HOLDING} carries 100% .* ready=False"):
        await seeded.provider.quiesce(
            seeded.profile,
            drain_timeout=timedelta(milliseconds=50),
            poll_interval=timedelta(milliseconds=5),
        )


async def test_quiesce_waits_for_the_holding_revision_to_be_ready(seeded):
    seeded.fake.new_revision_state = ("Provisioning", "Processing", "None")
    revisions = seeded.fake.container_apps_revisions
    get = revisions.get_revision
    reads = {"n": 0}

    def ready_on_the_third_read(**kwargs: Any) -> Any:
        if kwargs["revision_name"] == HOLDING:
            reads["n"] += 1
            if reads["n"] == 3:
                holding = seeded.fake._revision("frinz-api", HOLDING)
                holding.provisioning_state = "Provisioned"
                holding.running_state = "Running"
                holding.health_state = "Healthy"
        return get(**kwargs)

    revisions.get_revision = ready_on_the_third_read
    await seeded.provider.quiesce(seeded.profile, **WAIT)
    assert reads["n"] >= 3
    assert _traffic(seeded) == {HOLDING: 100}


async def test_a_quiesce_that_fails_after_moving_traffic_carries_the_prior_split():
    seeded = SeededRelease(drain_reads=2)
    with pytest.raises(QuiesceError, match="did not read back drained") as failed:
        await seeded.provider.quiesce(
            seeded.profile, drain_timeout=timedelta(microseconds=1), poll_interval=timedelta(0)
        )
    assert failed.value.holding == RevisionId("frinz-api", HOLDING)
    assert failed.value.prior_traffic == ((seeded.live, 100),)
    assert _traffic(seeded) == {HOLDING: 100}

    # Resumed: the traffic is held already, so there is no application split
    # left to record; the first attempt's error carries it.
    record = await seeded.provider.quiesce(seeded.profile, **WAIT)
    assert (record.prior_traffic, record.quiesced) == ((), ())
    (prior, _), = failed.value.prior_traffic
    await seeded.provider.rollback(prior, seeded.live_image, **ACTIVATE)
    assert _traffic(seeded) == {seeded.live.name: 100}


def test_a_quiesce_error_survives_pickling():
    import pickle

    error = QuiesceError(
        "quiesce failed: x",
        holding=RevisionId("frinz-api", HOLDING),
        prior_traffic=((RevisionId("frinz-api", "frinz-api--live"), 100),),
    )
    copied = pickle.loads(pickle.dumps(error))
    assert (str(copied), copied.holding, copied.prior_traffic) == (
        str(error), error.holding, error.prior_traffic
    )


async def test_quiesce_waits_until_the_replicas_have_drained():
    seeded = SeededRelease(drain_reads=3)
    await seeded.provider.quiesce(seeded.profile, **WAIT)
    live = seeded.fake._revision("frinz-api", seeded.live.name)
    assert (live.active, live.replicas, live.traffic_weight) == (False, 0, 0)


async def test_quiesce_that_does_not_drain_in_time_names_what_still_runs():
    seeded = SeededRelease(drain_reads=10_000)
    with pytest.raises(DeployManagerError, match="did not read back drained") as refused:
        await seeded.provider.quiesce(
            seeded.profile,
            drain_timeout=timedelta(milliseconds=50),
            poll_interval=timedelta(milliseconds=5),
        )
    assert f"{seeded.live} active=False replicas=1" in str(refused.value)


async def test_replicas_azure_does_not_report_are_not_read_as_drained(seeded):
    seeded.fake.drain_reads = 0
    original = seeded.fake._settle

    def settle_without_replica_counts(app: str) -> None:
        original(app)
        for revision in seeded.fake._revisions_of(app):
            revision.replicas = None

    seeded.fake._settle = settle_without_replica_counts
    with pytest.raises(DeployManagerError, match="replicas=None"):
        await seeded.provider.quiesce(
            seeded.profile,
            drain_timeout=timedelta(milliseconds=30),
            poll_interval=timedelta(milliseconds=5),
        )


@pytest.mark.parametrize(
    "wait",
    [
        dict(drain_timeout=timedelta(0), poll_interval=timedelta(0)),
        dict(drain_timeout=30, poll_interval=timedelta(0)),
        dict(drain_timeout=timedelta(seconds=5), poll_interval=None),
    ],
)
async def test_a_quiesce_wait_that_cannot_end_is_refused_before_any_change(seeded, wait):
    with pytest.raises(TypeError):
        await seeded.provider.quiesce(seeded.profile, **wait)
    assert seeded.fake.calls == []


async def test_quiesce_without_a_maintenance_image_is_refused_before_azure(seeded):
    seeded.profile = dataclasses.replace(seeded.profile, maintenance_image=None)
    with pytest.raises(DeployManagerError, match="sets no maintenance_image"):
        await seeded.provider.quiesce(seeded.profile, **WAIT)
    assert seeded.fake.calls == []


# ---------------------------------------------------------------------------
# The environment is read, never created (C2)
# ---------------------------------------------------------------------------


async def test_a_missing_environment_is_refused_never_created(seeded):
    seeded.fake.environments.clear()
    with pytest.raises(DeployManagerError, match="does not exist; provision it"):
        await _create(seeded)
    assert _writes(seeded) == []


async def test_an_environment_in_another_subscription_is_refused(seeded):
    seeded.profile = dataclasses.replace(
        seeded.profile,
        managed_environment=seeded.environment.replace("/sub-1/", "/sub-2/"),
    )
    with pytest.raises(DeployManagerError, match="is not in subscription sub-1"):
        await _create(seeded)
    assert seeded.fake.calls == []


async def test_an_unreadable_environment_is_refused(seeded):
    seeded.fake.fail("managed_environments.get", HttpResponseError("403 forbidden"))
    with pytest.raises(DeployManagerError, match="could not read Container Apps environment"):
        await _create(seeded)
    assert _writes(seeded) == []


@pytest.mark.parametrize(
    ("value", "message"),
    [
        (None, "sets no managed_environment"),
        ("  ", "sets no managed_environment"),
        ("kestrel-env", "is not a Container Apps environment resource id"),
        (
            "/subscriptions/s/resourceGroups/g/providers/Microsoft.Web/serverFarms/x",
            "is not a Container Apps environment resource id",
        ),
    ],
)
def test_managed_environment_must_name_an_environment(seeded, value, message):
    with pytest.raises(DeployManagerError, match=message):
        require_managed_environment(
            dataclasses.replace(seeded.profile, managed_environment=value)
        )


def test_managed_environment_is_returned(seeded):
    assert require_managed_environment(seeded.profile) == seeded.environment


@pytest.mark.parametrize(
    ("value", "error", "message"),
    [
        (None, DeployManagerError, "sets no maintenance_image"),
        ("frinzacr.azurecr.io/maintenance:latest", InexactIdentityError, None),
        ("frinzacr.azurecr.io/maintenance", InexactIdentityError, None),
    ],
)
def test_maintenance_image_must_be_digest_pinned(seeded, value, error, message):
    with pytest.raises(error, match=message):
        require_maintenance_image(dataclasses.replace(seeded.profile, maintenance_image=value))


def test_maintenance_image_is_returned(seeded):
    assert require_maintenance_image(seeded.profile) == ImageDigestRef(
        "frinzacr.azurecr.io/maintenance", "sha256:" + "9" * 64
    )


# ---------------------------------------------------------------------------
# a revision that may scale to zero reads ScaledToZero while it has no requests
# ---------------------------------------------------------------------------


def _hold_only(seeded: SeededRelease, image: Optional[str] = None) -> None:
    """The app as the infrastructure creates it for a first install: only its
    holding revision, on the maintenance image, which may scale to zero and so,
    with no requests, reads ``ScaledToZero`` at no replicas while it carries
    all of the traffic (Frinz prod, 2026-12-18). ``image`` puts another image
    under the holding revision's name."""
    seeded.fake.apps.pop(seeded.service)
    seeded.fake.revisions.pop(seeded.service)
    seeded.fake.add_app(
        seeded.service,
        environment=seeded.environment,
        identity=seeded.identity,
        registry=seeded.registry,
        live_image=image or str(seeded.maintenance_image),
        live_suffix=HOLDING.split("--", 1)[1],
        min_replicas=0,
    )


async def test_a_holding_revision_scaled_to_zero_reads_ready_and_drained(seeded):
    _hold_only(seeded)
    holding = seeded.fake._revision(seeded.service, HOLDING)
    assert (holding.running_state, holding.replicas, holding.traffic_weight) == (
        "ScaledToZero", 0, 100,
    )
    (listed,) = await seeded.provider.list_revisions(seeded.profile)
    assert listed.id == RevisionId(seeded.service, HOLDING)
    assert (listed.holding, listed.ready, listed.traffic) == (True, True, 100)
    assert drain_shortfalls(listed.id, [listed]) == []


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("health_state", "Unhealthy"),
        ("active", False),
        ("provisioning_state", "Provisioning"),
    ],
)
async def test_a_revision_scaled_to_zero_is_not_ready_when_otherwise_unready(
    seeded, field, value
):
    _hold_only(seeded)
    setattr(seeded.fake._revision(seeded.service, HOLDING), field, value)
    (listed,) = await seeded.provider.list_revisions(seeded.profile)
    assert listed.ready is False
    assert drain_shortfalls(listed.id, [listed]) == [
        f"{listed.id} carries 100% of the traffic (needs 100%), ready=False"
    ]


@pytest.mark.parametrize("min_replicas", [1, None])
async def test_a_revision_scaled_to_zero_that_does_not_declare_it_is_not_ready(
    seeded, min_replicas
):
    """At zero, only a ``minReplicas`` of 0 read back is idle by design. A
    minimum of 1 should be running; a minimum not read back proves nothing,
    so it fails closed (Azure does echo an explicit 0: frinz-prod, 2026-12-18)."""
    created = await _create(seeded)
    revision = seeded.fake._revision(seeded.service, created.name)
    revision.template.scale.min_replicas = min_replicas
    revision.running_state = "ScaledToZero"
    revision.replicas = 0
    with pytest.raises(DeployManagerError, match="is not ready .*running=ScaledToZero"):
        await seeded.provider.promote(created)
    assert _traffic(seeded) == {seeded.live.name: 100}


async def test_a_revision_that_may_scale_to_zero_is_promoted_from_zero(seeded):
    """The health gate wakes a scale-to-zero revision through its own URL;
    by promote it may read ``ScaledToZero`` again, and is still ready."""
    created = await _create(seeded)
    revision = seeded.fake._revision(seeded.service, created.name)
    revision.template.scale.min_replicas = 0
    revision.running_state = "ScaledToZero"
    revision.replicas = 0
    await seeded.provider.promote(created)
    assert _traffic(seeded) == {created.name: 100}


async def test_a_revision_running_at_its_maximum_is_ready_and_promoted(seeded):
    """``minReplicas == maxReplicas`` (Frinz prod runs 1/1) reads
    ``RunningAtMaxScale``, which is running: a release that refused it stopped
    at promote after a passing health gate (rel-20261219-004433-1408bc)."""
    profile = dataclasses.replace(seeded.profile, min_instances=1, max_instances=1)
    created = await seeded.provider.create_revision(
        seeded.new_image, profile, seeded.refs, revision_suffix="rel-1"
    )
    revision = seeded.fake._revision(seeded.service, created.name)
    assert (revision.running_state, revision.replicas) == ("RunningAtMaxScale", 1)
    listed = {r.id: r for r in await seeded.provider.list_revisions(profile)}
    assert listed[created].ready is True
    await seeded.provider.promote(created)
    assert _traffic(seeded) == {created.name: 100}


async def test_a_holding_revision_woken_to_its_maximum_reads_ready_and_drained(seeded):
    """A request scales the 0-1 holding revision to one replica, its maximum:
    Container Apps then reports ``RunningAtMaxScale``, still drained onto it."""
    _hold_only(seeded)
    holding = seeded.fake._revision(seeded.service, HOLDING)
    holding.running_state = "RunningAtMaxScale"
    holding.replicas = 1
    (listed,) = await seeded.provider.list_revisions(seeded.profile)
    assert (listed.holding, listed.ready, listed.replicas) == (True, True, 1)
    assert drain_shortfalls(listed.id, [listed]) == []


# ---------------------------------------------------------------------------
# which revision is holding: the configured one, and no other
# (rv-4412-L5 condition 2, #4557)
# ---------------------------------------------------------------------------

#: The maintenance image a profile named before its current one.
EARLIER_MAINTENANCE = "frinzacr.azurecr.io/maintenance@sha256:" + "8" * 64


def _hand_made(
    seeded: SeededRelease, suffix: str, image: str, *, serving: bool = False
) -> RevisionId:
    """A revision made outside ``create_revision`` (in the portal, say), which
    may take a ``hold-*`` name. It is inactive at no replicas unless it is
    ``serving``, when it carries all of the app's traffic."""
    app = seeded.app()
    revision = seeded.fake._new_revision(
        app,
        Template(
            revision_suffix=suffix,
            containers=[Container(name=seeded.service, image=image)],
            scale=Scale(min_replicas=1, max_replicas=1),
        ),
    )
    if serving:
        app.configuration.ingress.traffic = [TrafficWeight(revision_name=revision.name, weight=100)]
        seeded.fake._route(app)
    else:
        revision.active = False
        revision.replicas = 0
    return RevisionId(seeded.service, revision.name)


#: ``hold-*`` revisions that are not the profile's holding revision: each
#: fails the name test, the image test, or both.
NOT_THE_HOLDING_REVISION = [
    pytest.param("hold-x", "live", id="hand-made-running-the-application"),
    pytest.param("hold-x", "maintenance", id="hand-made-running-maintenance"),
    pytest.param("hold-888888888888", EARLIER_MAINTENANCE, id="an-earlier-maintenance-image"),
    pytest.param("hold-9999999999990", "maintenance", id="the-holding-name-extended"),
]


def _image(seeded: SeededRelease, image: str) -> str:
    return {
        "live": str(seeded.live_image),
        "maintenance": str(seeded.maintenance_image),
    }.get(image, image)


@pytest.mark.parametrize(("suffix", "image"), NOT_THE_HOLDING_REVISION)
async def test_a_hold_revision_that_is_not_the_configured_one_is_not_holding(
    seeded, suffix, image
):
    """So an app that has run anything else never reads as a first install,
    where every revision is holding."""
    _hold_only(seeded)
    other = _hand_made(seeded, suffix, _image(seeded, image))
    listed = {r.id: r for r in await seeded.provider.list_revisions(seeded.profile)}
    assert listed[RevisionId(seeded.service, HOLDING)].holding is True
    assert listed[other].holding is False
    assert not all(revision.holding for revision in listed.values())


@pytest.mark.parametrize(("suffix", "image"), NOT_THE_HOLDING_REVISION)
async def test_a_hold_revision_that_is_not_the_configured_one_is_refused_while_serving(
    seeded, suffix, image
):
    other = _hand_made(seeded, suffix, _image(seeded, image), serving=True)
    seeded.fake.calls.clear()
    refused = (
        rf"{other} carries 100% of the traffic under a reserved hold-\* name, but the "
        rf"holding revision of maintenance_image \S+ is {HOLDING}\."
    )
    with pytest.raises(DeployManagerError, match=refused):
        await seeded.provider.list_revisions(seeded.profile)
    with pytest.raises(DeployManagerError, match=refused):
        await seeded.provider.quiesce(seeded.profile, **WAIT)
    assert _writes(seeded) == []
    assert _traffic(seeded) == {other.name: 100}


@pytest.mark.parametrize(
    ("image", "runs"),
    [
        pytest.param("live", "frinzacr.azurecr.io/frinz@sha256:1{64}", id="the-application"),
        pytest.param(EARLIER_MAINTENANCE, "frinzacr.azurecr.io/maintenance@sha256:8{64}",
                     id="an-earlier-maintenance-image"),
        pytest.param("frinzacr.azurecr.io/maintenance:latest", "no digest-pinned image",
                     id="a-tag"),
    ],
)
async def test_the_holding_revisions_name_on_another_image_is_refused(seeded, image, runs):
    """Refused as inconsistent wherever the app is listed, not classified."""
    _hold_only(seeded, _image(seeded, image))
    seeded.fake.calls.clear()
    refused = (
        rf"revision {HOLDING} runs {runs}, not maintenance_image "
        rf"{seeded.maintenance_image}; it is not used as the holding revision"
    )
    with pytest.raises(DeployManagerError, match=refused):
        await seeded.provider.list_revisions(seeded.profile)
    with pytest.raises(DeployManagerError, match=refused):
        await seeded.provider.quiesce(seeded.profile, **WAIT)
    assert _writes(seeded) == []


async def test_quiesce_drains_past_the_holding_revision_of_an_earlier_maintenance_image(seeded):
    earlier = _hand_made(seeded, "hold-888888888888", EARLIER_MAINTENANCE)
    record = await seeded.provider.quiesce(seeded.profile, **WAIT)
    assert record.holding == RevisionId(seeded.service, HOLDING)
    assert record.prior_traffic == ((seeded.live, 100),)
    listed = {r.id: r for r in await seeded.provider.list_revisions(seeded.profile)}
    assert (listed[earlier].holding, listed[earlier].active) == (False, False)
    assert drain_shortfalls(record.holding, list(listed.values())) == []


async def test_without_a_maintenance_image_no_revision_is_holding(seeded):
    held = _hand_made(seeded, HOLDING.split("--", 1)[1], str(seeded.maintenance_image))
    profile = dataclasses.replace(seeded.profile, maintenance_image=None)
    listed = {r.id: r for r in await seeded.provider.list_revisions(profile)}
    assert listed[held].holding is False
    assert not any(revision.holding for revision in listed.values())


async def test_without_a_maintenance_image_a_serving_hold_revision_is_refused(seeded):
    _hold_only(seeded)
    profile = dataclasses.replace(seeded.profile, maintenance_image=None)
    with pytest.raises(
        DeployManagerError,
        match=rf"{HOLDING} carries 100% .* but the profile sets no maintenance_image",
    ):
        await seeded.provider.list_revisions(profile)


async def test_a_maintenance_image_that_is_not_digest_pinned_refuses_the_listing(seeded):
    profile = dataclasses.replace(
        seeded.profile, maintenance_image="frinzacr.azurecr.io/maintenance:latest"
    )
    seeded.fake.calls.clear()
    with pytest.raises(DeployManagerError, match="^list_revisions failed: .* names the tag 'latest'"):
        await seeded.provider.list_revisions(profile)
    assert seeded.fake.calls == []


async def test_a_hand_made_hold_revision_is_never_promoted_or_rolled_back_to(seeded):
    hand_made = _hand_made(seeded, "hold-x", str(seeded.live_image))
    seeded.fake.calls.clear()
    with pytest.raises(DeployManagerError, match=r"reserved hold-\* name; a holding revision is never promoted"):
        await seeded.provider.promote(hand_made)
    with pytest.raises(DeployManagerError, match="a holding revision is never rolled back to"):
        await seeded.provider.rollback(hand_made, seeded.live_image, **ACTIVATE)
    assert _writes(seeded) == []
