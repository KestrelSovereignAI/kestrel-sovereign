"""A stateful stand-in for the Container Apps management client (#4412 L3).

``AzureContainerProvider``'s revision and job operations are tested against
this fake instead of Azure. It keeps one resource group of apps, revisions,
environments, jobs and job executions, and models the Container Apps rules
the provider has to live with, as Microsoft documents them:

* an update is a JSON merge patch: an object field the request leaves out
  is kept, a list is replaced whole, and every field the SDK serializes is
  applied (a ``Configuration()`` built from scratch says ``Single``);
* a template in an update is merged into the app's template the same way
  (so a template that leaves ``volumes`` out keeps the previous ones) and
  creates the revision ``<app>--<revisionSuffix>``; a suffix already used
  is rejected, and so is a volume mount that names no volume of the
  template, or a Secret volume naming a secret the app does not have;
* the explicit traffic weights of an app with ingress must total 100 and
  name active revisions; ``latestRevision`` follows the newest revision;
* a revision that carries traffic cannot be deactivated, and a deactivated
  revision's replicas drain over the next ``drain_reads`` listings;
* a job start answers the execution name (HTTP 200), or nothing (HTTP 202,
  ``answer_start_without_name``).

Failures are injected per call with :meth:`FakeContainerApps.fail`. Every
call is recorded in ``calls``. Nothing here reaches Azure.
"""

from __future__ import annotations

import copy
import itertools
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

from azure.core.exceptions import HttpResponseError, ResourceNotFoundError
from azure.mgmt.appcontainers.models import (
    AppLogsConfiguration,
    Configuration,
    Container,
    ContainerApp,
    ContainerResources,
    EnvironmentVar,
    Ingress,
    Job,
    JobConfiguration,
    JobConfigurationManualTriggerConfig,
    JobExecution,
    JobExecutionBase,
    JobExecutionContainer,
    JobExecutionTemplate,
    JobTemplate,
    LogAnalyticsConfiguration,
    ManagedEnvironment,
    ManagedServiceIdentity,
    RegistryCredentials,
    Revision,
    Scale,
    Secret,
    Template,
    TrafficWeight,
    UserAssignedIdentity,
)

ENVIRONMENT_DOMAIN = "wonderfulsky-1234.westus3.azurecontainerapps.io"
#: The Log Analytics workspace (``customerId``) every seeded environment
#: sends its logs to unless a test says otherwise, and the shared key its
#: configuration holds, which a locator must never carry.
LOG_WORKSPACE = "11111111-2222-3333-4444-555555555555"
LOG_SHARED_KEY = "fake-shared-key-never-copied"
#: The volume type that projects app secrets into files.
SECRET_VOLUME = "Secret"


def _merge_patch(target: Any, patch: Any) -> Any:
    """RFC 7386: ``patch`` applied to ``target``, both as the SDK serializes them."""
    if not isinstance(patch, dict):
        return copy.deepcopy(patch)
    merged = dict(target) if isinstance(target, dict) else {}
    for key, value in patch.items():
        if value is None:
            merged.pop(key, None)
        else:
            merged[key] = _merge_patch(merged.get(key), value)
    return merged


class _Poller:
    """What ``begin_*`` returns: the result, or an error raised from ``result``."""

    def __init__(self, result: Any, error: Optional[BaseException] = None,
                 *, running: bool = False) -> None:
        self._result = result
        self._error = error
        self._running = running
        self.waited_with: List[Optional[float]] = []

    def result(self, timeout: Optional[float] = None) -> Any:
        self.waited_with.append(timeout)
        if self._error is not None:
            raise self._error
        # Like LROPoller: a timeout that passes first returns, without raising.
        return None if self._running else self._result

    def done(self) -> bool:
        return not self._running


class _Operations:
    """One SDK operations group, recording calls and raising injected failures."""

    def __init__(self, owner: "FakeContainerApps", group: str) -> None:
        self._owner = owner
        self._group = group

    def _enter(self, name: str, **kwargs: Any) -> None:
        self._owner.calls.append((f"{self._group}.{name}", kwargs))
        error = self._owner._take_failure(f"{self._group}.{name}")
        if error is not None:
            raise error


class _ContainerApps(_Operations):
    def get(self, resource_group_name: str, container_app_name: str) -> ContainerApp:
        self._enter("get", container_app_name=container_app_name)
        return copy.deepcopy(self._owner._app(container_app_name))

    def begin_update(
        self, resource_group_name: str, container_app_name: str, container_app_envelope: Any
    ) -> _Poller:
        self._enter("begin_update", container_app_name=container_app_name,
                    body=container_app_envelope.serialize())
        owner = self._owner
        app = owner._app(container_app_name)
        if (app.provisioning_state or "").casefold() == "inprogress":
            raise HttpResponseError(
                f"(409) another operation is in progress on container app {container_app_name}"
            )
        if owner.updates_outlast_the_wait:
            owner._show_requested(app, container_app_envelope)
            app.provisioning_state = "InProgress"
            owner.pending_updates.append((container_app_name, container_app_envelope))
            return _Poller(None, running=True)
        if owner.updates_fail_after_accepting:
            owner._show_requested(app, container_app_envelope)
            app.provisioning_state = "Failed"
            return _Poller(None, HttpResponseError("the update operation failed"))
        self._owner._apply_update(container_app_name, container_app_envelope)
        after = self._owner._take_failure("container_apps.begin_update:after")
        return _Poller(copy.deepcopy(self._owner._app(container_app_name)), after)


class _Revisions(_Operations):
    def list_revisions(self, resource_group_name: str, container_app_name: str,
                       filter: Optional[str] = None) -> Iterator[Revision]:
        self._enter("list_revisions", container_app_name=container_app_name)
        self._owner._settle(container_app_name)
        revisions = [copy.deepcopy(r) for r in self._owner._revisions_of(container_app_name)]
        broken = self._owner._take_failure("container_apps_revisions.list_revisions:page")

        def pages() -> Iterator[Revision]:
            for index, revision in enumerate(revisions):
                if broken is not None and index == 1:
                    raise broken
                yield revision
            if broken is not None and len(revisions) <= 1:
                raise broken

        return pages()

    def get_revision(self, resource_group_name: str, container_app_name: str,
                     revision_name: str) -> Revision:
        self._enter("get_revision", revision_name=revision_name)
        return copy.deepcopy(self._owner._revision(container_app_name, revision_name))

    def activate_revision(self, resource_group_name: str, container_app_name: str,
                          revision_name: str) -> None:
        self._enter("activate_revision", revision_name=revision_name)
        revision = self._owner._revision(container_app_name, revision_name)
        revision.active = True
        revision.provisioning_state = "Provisioned"
        revision.running_state = "Running"
        revision.replicas = max(revision.template.scale.min_replicas or 0, 1)
        self._owner._idle(revision)

    def deactivate_revision(self, resource_group_name: str, container_app_name: str,
                            revision_name: str) -> None:
        self._enter("deactivate_revision", revision_name=revision_name)
        revision = self._owner._revision(container_app_name, revision_name)
        if revision.traffic_weight:
            raise HttpResponseError(
                f"Cannot deactivate revision {revision_name}: it receives "
                f"{revision.traffic_weight}% of the traffic"
            )
        revision.active = False
        revision.running_state = "Stopped"
        revision.provisioning_state = "Deprovisioning"
        self._owner._draining[revision_name] = self._owner.drain_reads


class _Environments(_Operations):
    def get(self, resource_group_name: str, environment_name: str) -> Any:
        self._enter("get", resource_group_name=resource_group_name,
                    environment_name=environment_name)
        if (resource_group_name, environment_name) not in self._owner.environments:
            raise ResourceNotFoundError(f"environment {environment_name} not found")
        return copy.deepcopy(self._owner.environments[(resource_group_name, environment_name)])

    def begin_create_or_update(self, *args: Any, **kwargs: Any) -> None:
        raise AssertionError("a Container Apps environment is never created (C2)")


class _Jobs(_Operations):
    def get(self, resource_group_name: str, job_name: str) -> Job:
        self._enter("get", job_name=job_name)
        if job_name not in self._owner.jobs:
            raise ResourceNotFoundError(f"job {job_name} not found")
        return copy.deepcopy(self._owner.jobs[job_name])

    def begin_start(self, resource_group_name: str, job_name: str,
                    template: Optional[JobExecutionTemplate] = None, **kwargs: Any) -> _Poller:
        self._owner.starts.append((job_name, copy.deepcopy(template), kwargs))
        self._enter("begin_start", job_name=job_name, polling=kwargs.get("polling"))
        name = f"{job_name}-{next(self._owner._execution_suffixes)}"
        execution = JobExecution(name=name, template=copy.deepcopy(template))
        # ``status`` is read-only in the SDK model: the constructor drops it.
        execution.status = "Running"
        self._owner.executions.setdefault(job_name, []).append(execution)
        after = self._owner._take_failure("jobs.begin_start:after")
        answer = None if self._owner.answer_start_without_name else JobExecutionBase(name=name)
        return _Poller(answer, after)

    def create_or_update(self, *args: Any, **kwargs: Any) -> None:
        raise AssertionError("a Container Apps job is never created or changed")

    begin_create_or_update = create_or_update
    begin_update = create_or_update


class _Executions(_Operations):
    def list(self, resource_group_name: str, job_name: str,
             filter: Optional[str] = None) -> Iterator[JobExecution]:
        self._enter("list", job_name=job_name)
        if job_name not in self._owner.jobs:
            raise ResourceNotFoundError(f"job {job_name} not found")
        listed = []
        for execution in self._owner.executions.get(job_name, []):
            shown = copy.deepcopy(execution)
            if self._owner.list_executions_without_template:
                shown.template = None
            listed.append(shown)
        return iter(listed)


class FakeContainerApps:
    """The state and failure controls behind one fake ``ContainerAppsAPIClient``.

    :func:`install` gives a provider the client view of it; the SDK names
    its jobs operations ``jobs``, which here is the dict of job resources.
    """

    def __init__(self, *, drain_reads: int = 1) -> None:
        self.calls: List[Tuple[str, Dict[str, Any]]] = []
        self.starts: List[Tuple[str, Any, Dict[str, Any]]] = []
        self.apps: Dict[str, ContainerApp] = {}
        self.revisions: Dict[str, List[Revision]] = {}
        self.environments: Dict[Tuple[str, str], ManagedEnvironment] = {}
        self.jobs: Dict[str, Job] = {}
        self.executions: Dict[str, List[JobExecution]] = {}
        #: Listings a deactivated revision keeps reporting replicas for.
        self.drain_reads = drain_reads
        self.answer_start_without_name = False
        #: An update still running when its wait ends: the app reads
        #: ``InProgress`` and shows the requested configuration (not its
        #: effect) until :meth:`finish_pending_updates` applies it.
        self.updates_outlast_the_wait = False
        #: An update accepted and then failed: the app reads ``Failed`` and
        #: shows the requested configuration, which never took effect.
        self.updates_fail_after_accepting = False
        self.pending_updates: List[Tuple[str, Any]] = []
        self.list_executions_without_template = False
        #: Provisioning state a new revision starts in.
        self.new_revision_state = ("Provisioned", "Running", "Healthy")
        #: Report the running state Container Apps reports when no request
        #: arrives (:meth:`_idle`): ``ScaledToZero`` at no replicas for a
        #: revision that may scale to zero, ``RunningAtMaxScale`` for one at its
        #: maximum. Off: every started revision reads ``Running``.
        self.report_idle_running_states = True
        self._failures: Dict[str, List[BaseException]] = {}
        self._draining: Dict[str, int] = {}
        self._execution_suffixes = (f"{n:05d}" for n in itertools.count(1))
        self.container_apps = _ContainerApps(self, "container_apps")
        self.container_apps_revisions = _Revisions(self, "container_apps_revisions")
        self.managed_environments = _Environments(self, "managed_environments")
        self.jobs_operations = _Jobs(self, "jobs")
        self.jobs_executions = _Executions(self, "jobs_executions")

    # -- failure injection -------------------------------------------------

    def fail(self, call: str, error: BaseException, *, times: int = 1) -> None:
        """Raise ``error`` from the next ``times`` calls named ``call``.

        ``call`` is ``"<group>.<method>"``. Two more points: ``"<group>.
        <method>:after"`` raises from the poller once the write was applied
        (an outcome the caller cannot see), and ``"container_apps_revisions.
        list_revisions:page"`` fails the listing part-way through paging.
        """
        self._failures.setdefault(call, []).extend([error] * times)

    def _take_failure(self, call: str) -> Optional[BaseException]:
        queued = self._failures.get(call)
        return queued.pop(0) if queued else None

    def names_called(self) -> List[str]:
        return [name for name, _ in self.calls]

    # -- state -------------------------------------------------------------

    def _app(self, name: str) -> ContainerApp:
        if name not in self.apps:
            raise ResourceNotFoundError(f"container app {name} not found")
        return self.apps[name]

    def _revisions_of(self, app: str) -> List[Revision]:
        self._app(app)
        return self.revisions.setdefault(app, [])

    def _revision(self, app: str, name: str) -> Revision:
        for revision in self._revisions_of(app):
            if revision.name == name:
                return revision
        raise ResourceNotFoundError(f"revision {name} not found")

    def _settle(self, app: str) -> None:
        """One listing passes: draining revisions lose their replicas in time."""
        for revision in self._revisions_of(app):
            left = self._draining.get(revision.name)
            if left is None:
                continue
            if left <= 0:
                revision.replicas = 0
                revision.provisioning_state = "Deprovisioned"
                del self._draining[revision.name]
            else:
                self._draining[revision.name] = left - 1

    def _new_revision(self, app: ContainerApp, template: Template) -> Revision:
        suffix = template.revision_suffix
        if not suffix:
            raise HttpResponseError("this fake requires a revision suffix")
        name = f"{app.name}--{suffix}"
        if any(r.name == name for r in self._revisions_of(app.name)):
            raise HttpResponseError(f"revision with suffix {suffix} already exists")
        provisioning, running, health = self.new_revision_state
        revision = Revision()
        revision.name = name
        revision.template = copy.deepcopy(template)
        revision.active = True
        revision.provisioning_state = provisioning
        revision.running_state = running
        revision.health_state = health
        revision.replicas = max(template.scale.min_replicas or 0, 1) if template.scale else 1
        revision.traffic_weight = 0
        revision.fqdn = f"{name}.{ENVIRONMENT_DOMAIN}"
        self._idle(revision)
        self._revisions_of(app.name).append(revision)
        return revision

    def _idle(self, revision: Revision) -> None:
        """The running state Container Apps reports with no requests.

        A running revision whose template sets ``minReplicas`` to 0 reads
        ``ScaledToZero`` at no replicas, even while it holds traffic (this fake
        sends it none). One already at its ``maxReplicas`` reads
        ``RunningAtMaxScale``, as every revision with ``minReplicas ==
        maxReplicas`` does.
        """
        if not self.report_idle_running_states or revision.running_state != "Running":
            return
        scale = revision.template.scale
        if scale is not None and scale.min_replicas == 0:
            revision.running_state = "ScaledToZero"
            revision.replicas = 0
        elif scale is not None and scale.max_replicas is not None and (
            revision.replicas >= scale.max_replicas
        ):
            revision.running_state = "RunningAtMaxScale"

    @staticmethod
    def _show_requested(app: ContainerApp, envelope: ContainerApp) -> None:
        """Show an update's configuration on the app, as ARM does while it runs."""
        sent = envelope.configuration
        if sent is not None:
            for field in ("active_revisions_mode", "ingress", "secrets", "registries"):
                value = getattr(sent, field)
                if value is not None:
                    setattr(app.configuration, field, copy.deepcopy(value))

    def _apply_update(self, name: str, envelope: ContainerApp) -> None:
        """A JSON merge patch of what the SDK serializes, then the template.

        A rejected update changes nothing, as ARM rejects it whole.
        """
        app = self._app(name)
        before = copy.deepcopy(app)
        self._show_requested(app, envelope)
        app.provisioning_state = "Succeeded"
        created = None
        try:
            if envelope.template is not None:
                template = Template.deserialize(
                    _merge_patch(
                        app.template.serialize() if app.template is not None else {},
                        envelope.template.serialize(),
                    )
                )
                self._check_template(app, template)
                created = self._new_revision(app, template)
                app.template = template
                app.latest_revision_name = created.name
            self._route(app)
        except HttpResponseError:
            if created is not None:
                self._revisions_of(name).remove(created)
            self.apps[name] = before
            raise

    @staticmethod
    def _check_template(app: ContainerApp, template: Template) -> None:
        """Reject what Container Apps rejects: a mount or secret volume naming nothing."""
        volumes = {volume.name: volume for volume in template.volumes or []}
        secrets = {secret.name for secret in app.configuration.secrets or []}
        for container in template.containers or []:
            for mount in container.volume_mounts or []:
                if mount.volume_name not in volumes:
                    raise HttpResponseError(
                        f"volume mount {mount.volume_name} names no volume of the template"
                    )
        for volume in volumes.values():
            if volume.storage_type != SECRET_VOLUME:
                continue
            for item in volume.secrets or []:
                if item.secret_ref not in secrets:
                    raise HttpResponseError(
                        f"volume {volume.name} names secret {item.secret_ref}, which the "
                        "app does not have"
                    )

    def _route(self, app: ContainerApp) -> None:
        """Apply the app's traffic to its revisions, as Container Apps validates it."""
        revisions = self._revisions_of(app.name)
        ingress = app.configuration.ingress
        weights: Dict[str, int] = {}
        if ingress is not None:
            for entry in ingress.traffic or []:
                if entry.latest_revision:
                    target = app.latest_revision_name
                else:
                    target = entry.revision_name
                if not any(r.name == target and r.active for r in revisions):
                    raise HttpResponseError(f"traffic names {target}, which is not an active revision")
                weights[target] = weights.get(target, 0) + (entry.weight or 0)
            if not ingress.traffic and app.latest_revision_name:
                # No rule: everything goes to the latest revision.
                weights = {app.latest_revision_name: 100}
            if any(r.active for r in revisions) and sum(weights.values()) != 100:
                raise HttpResponseError(f"traffic weights total {sum(weights.values())}, not 100")
        for revision in revisions:
            revision.traffic_weight = weights.get(revision.name, 0)

    # -- seeding -----------------------------------------------------------

    def finish_pending_updates(self) -> None:
        """Apply the updates that outlasted their wait, in order."""
        pending, self.pending_updates = self.pending_updates, []
        for name, envelope in pending:
            self._app(name).provisioning_state = "Succeeded"
            self._apply_update(name, envelope)

    def add_environment(
        self,
        resource_group: str,
        name: str,
        *,
        logs: Optional[AppLogsConfiguration] = None,
    ) -> ManagedEnvironment:
        """An environment sending its logs to ``LOG_WORKSPACE`` unless ``logs`` says otherwise."""
        if logs is None:
            logs = AppLogsConfiguration(
                destination="log-analytics",
                log_analytics_configuration=LogAnalyticsConfiguration(
                    customer_id=LOG_WORKSPACE, shared_key=LOG_SHARED_KEY
                ),
            )
        environment = ManagedEnvironment(location="westus3", app_logs_configuration=logs)
        self.environments[(resource_group, name)] = environment
        return environment

    def add_app(
        self,
        name: str,
        *,
        environment: str,
        identity: str,
        registry: str,
        live_image: str,
        live_suffix: str = "live",
        mode: str = "Multiple",
        ingress: bool = True,
        secrets: Optional[List[Secret]] = None,
        min_replicas: int = 1,
    ) -> str:
        """An app with one live revision carrying 100% by explicit weight."""
        template = Template(
            revision_suffix=live_suffix,
            containers=[Container(name=name, image=live_image)],
            scale=Scale(min_replicas=min_replicas, max_replicas=3),
        )
        app = ContainerApp(
            location="westus3",
            identity=ManagedServiceIdentity(
                type="UserAssigned", user_assigned_identities={identity: UserAssignedIdentity()}
            ),
            managed_environment_id=environment,
            configuration=Configuration(
                active_revisions_mode=mode,
                ingress=(
                    Ingress(
                        external=True,
                        target_port=8080,
                        transport="auto",
                        traffic=[TrafficWeight(revision_name=f"{name}--{live_suffix}", weight=100)],
                    )
                    if ingress
                    else None
                ),
                secrets=secrets or [],
                registries=[RegistryCredentials(server=registry, identity=identity)],
            ),
            template=template,
        )
        app.name = name
        # Read-only in the SDK model: the constructor drops it.
        app.provisioning_state = "Succeeded"
        self.apps[name] = app
        self.revisions[name] = []
        live = self._new_revision(app, template)
        app.latest_revision_name = live.name
        self._route(app)
        return live.name

    def add_job(
        self,
        name: str,
        *,
        environment: str,
        identity: str,
        registry: str,
        secrets: Optional[List[Secret]] = None,
        replica_timeout: int = 1800,
        parallelism: int = 1,
        completions: int = 1,
        retries: int = 0,
        trigger: str = "Manual",
        containers: int = 1,
        init_containers: int = 0,
    ) -> None:
        def container(index: int) -> Container:
            return Container(
                name=f"{name}-{index}" if index else name,
                image=f"{registry}/placeholder@sha256:{'0' * 64}",
                resources=ContainerResources(cpu=0.5, memory="1Gi"),
            )

        job = Job(
            location="westus3",
            identity=ManagedServiceIdentity(
                type="UserAssigned", user_assigned_identities={identity: UserAssignedIdentity()}
            ),
            environment_id=environment,
            configuration=JobConfiguration(
                trigger_type=trigger,
                replica_timeout=replica_timeout,
                replica_retry_limit=retries,
                manual_trigger_config=JobConfigurationManualTriggerConfig(
                    replica_completion_count=completions, parallelism=parallelism
                ),
                secrets=secrets or [],
                registries=[RegistryCredentials(server=registry, identity=identity)],
            ),
            template=JobTemplate(
                containers=[container(i) for i in range(containers)],
                init_containers=[container(10 + i) for i in range(init_containers)] or None,
            ),
        )
        job.name = name
        self.jobs[name] = job

    def set_execution_status(self, job: str, name: str, status: Optional[str]) -> None:
        for execution in self.executions.get(job, []):
            if execution.name == name:
                execution.status = status
                return
        raise KeyError(name)

    def forget_execution(self, job: str, name: str) -> None:
        self.executions[job] = [e for e in self.executions.get(job, []) if e.name != name]

    def add_execution(self, job: str, name: str, *, release_id: Optional[str]) -> None:
        env = [EnvironmentVar(name="KESTREL_RELEASE_ID", value=release_id)] if release_id else []
        execution = JobExecution(
            name=name,
            template=JobExecutionTemplate(
                containers=[JobExecutionContainer(name=job, image="x", env=env)]
            ),
        )
        # ``status`` is read-only in the SDK model: the constructor drops it.
        execution.status = "Succeeded"
        self.executions.setdefault(job, []).append(execution)

    # -- the SDK surface the provider calls --------------------------------

    def job_execution(self, resource_group_name: str, job_name: str,
                      job_execution_name: str) -> JobExecution:
        self.calls.append(("job_execution", {"job_execution_name": job_execution_name}))
        error = self._take_failure("job_execution")
        if error is not None:
            raise error
        for execution in self.executions.get(job_name, []):
            if execution.name == job_execution_name:
                return copy.deepcopy(execution)
        raise ResourceNotFoundError(f"execution {job_execution_name} not found")


def install(provider: Any, fake: FakeContainerApps) -> None:
    """Make ``provider`` talk to ``fake``; the SDK's ``jobs`` group included."""
    provider._client = _ClientView(fake)


class _ClientView:
    """``ContainerAppsAPIClient``'s attribute names over a :class:`FakeContainerApps`."""

    def __init__(self, fake: FakeContainerApps) -> None:
        self._fake = fake
        self.container_apps = fake.container_apps
        self.container_apps_revisions = fake.container_apps_revisions
        self.managed_environments = fake.managed_environments
        self.jobs = fake.jobs_operations
        self.jobs_executions = fake.jobs_executions
        self.job_execution: Callable[..., JobExecution] = fake.job_execution


class SeededRelease:
    """An ``AzureContainerProvider`` over a fake holding one releasable app.

    The app ``frinz-api`` runs one live revision at 100% by explicit weight,
    in multiple-revision mode with ingress, as the profile's identity, in
    its environment, pulling from its registry. The job ``frinz-migrate``
    is shaped as a release job (manual, one task, no retry, a 30-minute
    replica timeout) and references the pinned ``db-url`` version. The
    profile's managed identity reads as present.
    """

    service = "frinz-api"
    job = "frinz-migrate"
    release = "rel-20261218-01"
    registry = "frinzacr.azurecr.io"
    vault = "https://frinz-kv.vault.azure.net"
    identity = (
        "/subscriptions/sub-1/resourceGroups/identity-rg/providers/"
        "Microsoft.ManagedIdentity/userAssignedIdentities/frinz-runtime"
    )
    environment = (
        "/subscriptions/sub-1/resourceGroups/env-rg/providers/"
        "Microsoft.App/managedEnvironments/frinz-env"
    )
    version = "a" * 32

    def __init__(self, *, drain_reads: int = 1) -> None:
        from unittest.mock import MagicMock

        from kestrel_sovereign.features.deploy.contract import (
            ImageDigestRef,
            RevisionId,
            SecretStoreKind,
            VersionedSecretRef,
        )
        from kestrel_sovereign.features.deploy.models import (
            DeploymentProfile,
            DeployProviderType,
        )
        from kestrel_sovereign.features.deploy.providers.azure_container import (
            AzureContainerProvider,
        )

        self.fake = FakeContainerApps(drain_reads=drain_reads)
        self.fake.add_environment("env-rg", "frinz-env")
        self.live_image = ImageDigestRef(f"{self.registry}/frinz", "sha256:" + "1" * 64)
        self.new_image = ImageDigestRef(f"{self.registry}/frinz", "sha256:" + "2" * 64)
        self.maintenance_image = ImageDigestRef(
            f"{self.registry}/maintenance", "sha256:" + "9" * 64
        )
        live_name = self.fake.add_app(
            self.service,
            environment=self.environment,
            identity=self.identity,
            registry=self.registry,
            live_image=str(self.live_image),
        )
        self.fake.add_job(
            self.job,
            environment=self.environment,
            identity=self.identity,
            registry=self.registry,
            secrets=[self.job_secret()],
            replica_timeout=1800,
        )
        self.provider = AzureContainerProvider(subscription_id="sub-1", resource_group="app-rg")
        install(self.provider, self.fake)
        self.provider._get_identity_client = MagicMock()
        self.provider._credential = MagicMock()
        self.profile = DeploymentProfile(
            provider=DeployProviderType.AZURE_CONTAINER_APPS,
            service_name=self.service,
            region="westus3",
            registry=self.registry,
            managed_identity=self.identity,
            managed_environment=self.environment,
            key_vault_url=self.vault,
            maintenance_image=str(self.maintenance_image),
            secrets={"DATABASE_URL": "db-url"},
        )
        self.refs = {
            "DATABASE_URL": VersionedSecretRef(SecretStoreKind.KEY_VAULT, "db-url", self.version)
        }
        self.live = RevisionId(self.service, live_name)

    def job_secret(self, *, version: Optional[str] = None,
                   identity: Optional[str] = None) -> Secret:
        """The job's reference to a ``db-url`` version, as the operator sets it."""
        version = version or self.version
        return Secret(
            name=f"db-url-{version}",
            key_vault_url=f"{self.vault}/secrets/db-url/{version}",
            identity=identity or self.identity,
        )

    def app(self) -> ContainerApp:
        return self.fake.apps[self.service]

    def job_resource(self) -> Job:
        return self.fake.jobs[self.job]
