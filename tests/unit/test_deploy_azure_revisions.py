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
from typing import Any, Dict, List

import pytest

pytest.importorskip("azure.mgmt.appcontainers", reason="cloud extra not installed")

from azure.core.exceptions import (  # noqa: E402
    DeserializationError,
    HttpResponseError,
    ServiceResponseError,
)
from azure.mgmt.appcontainers.models import Secret, TrafficWeight  # noqa: E402

from kestrel_sovereign.features.deploy.contract import (  # noqa: E402
    ImageDigestRef,
    InexactIdentityError,
    RevisionId,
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


async def test_promote_refuses_a_split_that_reads_back_otherwise(seeded):
    created = await _create(seeded)
    seeded.fake.updates_outlast_the_wait = True
    with pytest.raises(DeployManagerError, match="after routing it all to .* may yet apply"):
        await seeded.provider.promote(created)
    assert _traffic(seeded) == {seeded.live.name: 100}


async def test_a_split_following_latest_revision_is_refused_on_read_back(seeded):
    created = await _create(seeded)
    seeded.fake.updates_outlast_the_wait = True
    seeded.app().configuration.ingress.traffic = [TrafficWeight(latest_revision=True, weight=100)]
    with pytest.raises(DeployManagerError, match="routes traffic by latestRevision"):
        await seeded.provider.promote(created)


async def test_the_holding_revision_is_never_promoted(seeded):
    record = await seeded.provider.quiesce(seeded.profile, **WAIT)
    with pytest.raises(DeployManagerError, match="is the holding revision"):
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
