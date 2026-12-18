"""The shared deploy-provider result and exception policy (#2540, #4476).

Each shared policy is tested once here, and each backend's delegation to it
once per backend. What each backend returns and raises, byte for byte, is
pinned in ``test_deploy_cloudrun_golden.py`` and ``test_deploy_azure.py``.

rv-4412-1 X4 carves one thing out of #2540: a read that a release strategy
decides on never degrades to an empty result. Its failure raises, so an
empty result means confirmed empty. The X4 tests below cover each such read
the release contract defines, and a tripwire makes every backend that
declares one carry its own X4 test.
"""

import importlib.util
import inspect
import logging
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Mapping, Optional
from unittest.mock import MagicMock

import pytest

import kestrel_sovereign.features.deploy.providers as providers_package
from kestrel_sovereign.features.deploy.contract import (
    SERVICE_OPERATIONS,
    ContractOperation,
    ImageDigestRef,
    VersionedSecretRef,
    declared_capabilities,
)
from kestrel_sovereign.features.deploy.models import (
    DeploymentProfile,
    DeployManagerError,
    DeployProviderType,
    DeployStatus,
)
from kestrel_sovereign.features.deploy.providers import (
    AzureContainerProvider,
    CloudRunProvider,
    DeployProvider,
)
from kestrel_sovereign.features.deploy.providers import azure_container, cloudrun, policy
from kestrel_sovereign.features.deploy.providers.policy import (
    DECISION_READS,
    DEGRADABLE_LISTINGS,
    failed_listing,
    failed_log_fetch,
    missing_sdk,
    offline_status,
    operation_error,
)
from tests.shared.environment_guard import unset_environment

LOGGER_NAME = "tests.deploy.provider"
log = logging.getLogger(LOGGER_NAME)

#: How each original operation's failure reads; public results, also pinned
#: per backend by the golden and Azure tests.
ORIGINAL_FAILURE_PREFIXES = {
    ContractOperation.DEPLOY: "Deployment failed",
    ContractOperation.GET_STATUS: "Failed to get status",
    ContractOperation.TEARDOWN: "Teardown failed",
    ContractOperation.GET_LOGS: "Failed to get logs",
    ContractOperation.LIST_DEPLOYMENTS: "Failed to list deployments",
}


class SdkError(Exception):
    """Stands in for any SDK exception: the policy depends on no SDK type."""


def _records(caplog: pytest.LogCaptureFixture) -> List[logging.LogRecord]:
    return [record for record in caplog.records if record.name == LOGGER_NAME]


def _raise_and_translate(operation: ContractOperation, error: Exception) -> DeployManagerError:
    """Handle ``error`` the way a provider method does, and return what it raised."""
    try:
        try:
            raise error
        except Exception as e:
            raise operation_error(operation, e, log) from e
    except DeployManagerError as raised:
        return raised


# ---------------------------------------------------------------------------
# offline_status
# ---------------------------------------------------------------------------


class TestOfflineStatus:
    def test_value(self):
        assert offline_status() == {
            "status": "offline",
            "service_url": None,
            "revision": None,
            "health": "unknown",
        }
        assert offline_status()["status"] == DeployStatus.OFFLINE.value

    def test_each_call_is_a_new_dict(self):
        first = offline_status()
        first["status"] = "mutated"

        assert offline_status()["status"] == "offline"
        assert offline_status() is not offline_status()


# ---------------------------------------------------------------------------
# operation_error
# ---------------------------------------------------------------------------


class TestOperationError:
    @pytest.mark.parametrize(
        ("operation", "prefix"), list(ORIGINAL_FAILURE_PREFIXES.items()), ids=lambda v: str(v)
    )
    def test_sdk_failure_is_logged_and_named_by_operation(self, caplog, operation, prefix):
        error = SdkError("503 API unavailable")

        with caplog.at_level(logging.DEBUG, logger=LOGGER_NAME):
            raised = _raise_and_translate(operation, error)

        assert type(raised) is DeployManagerError
        assert str(raised) == f"{prefix}: 503 API unavailable"
        assert raised.__cause__ is error
        [record] = _records(caplog)
        assert record.levelno == logging.ERROR
        assert record.getMessage() == f"{prefix}: 503 API unavailable"
        assert record.exc_info is not None and record.exc_info[1] is error
        # The record names the provider method that handled the failure.
        assert record.funcName == "_raise_and_translate"

    def test_provider_check_failure_is_named_by_operation(self, caplog):
        # A DeployManagerError from the provider's own check inside the try
        # (a profile refusal, a client that cannot be built) is still
        # reported as the operation's failure, as it always was.
        with caplog.at_level(logging.DEBUG, logger=LOGGER_NAME):
            raised = _raise_and_translate(
                ContractOperation.DEPLOY, DeployManagerError("profile refused")
            )

        assert type(raised) is DeployManagerError
        assert str(raised) == "Deployment failed: profile refused"
        assert len(_records(caplog)) == 1

    @pytest.mark.parametrize("operation", sorted(ContractOperation, key=lambda op: op.value))
    @pytest.mark.parametrize("error_type", [ImportError, ModuleNotFoundError])
    def test_import_failure_is_a_missing_dependency_and_not_logged(
        self, caplog, operation, error_type
    ):
        error = error_type("No module named 'grpc'")

        with caplog.at_level(logging.DEBUG, logger=LOGGER_NAME):
            raised = _raise_and_translate(operation, error)

        assert type(raised) is DeployManagerError
        assert str(raised) == "Missing dependency: No module named 'grpc'"
        assert raised.__cause__ is error
        assert _records(caplog) == []

    @pytest.mark.parametrize(
        "operation",
        sorted(set(ContractOperation) - set(ORIGINAL_FAILURE_PREFIXES), key=lambda op: op.value),
    )
    def test_release_contract_operations_are_named_by_their_operation(self, caplog, operation):
        with caplog.at_level(logging.DEBUG, logger=LOGGER_NAME):
            raised = _raise_and_translate(operation, SdkError("boom"))

        assert str(raised) == f"{operation.value} failed: boom"
        assert [r.getMessage() for r in _records(caplog)] == [f"{operation.value} failed: boom"]

    @pytest.mark.parametrize("operation", ["deploy", None, "Deployment failed"])
    def test_operation_must_be_a_contract_operation(self, operation):
        with pytest.raises(TypeError, match="operation must be a ContractOperation"):
            operation_error(operation, SdkError("boom"), log)


# ---------------------------------------------------------------------------
# failed_listing: list failure -> empty list, for list_deployments only
# ---------------------------------------------------------------------------


def _list_deployments_failing_with(error: Exception) -> List[Dict[str, Any]]:
    try:
        raise error
    except Exception as e:
        return failed_listing(ContractOperation.LIST_DEPLOYMENTS, e, log)


class TestFailedListing:
    def test_degradable_listings_are_list_deployments_only(self):
        assert DEGRADABLE_LISTINGS == frozenset({ContractOperation.LIST_DEPLOYMENTS})

    def test_sdk_failure_is_logged_and_read_as_nothing_listed(self, caplog):
        error = SdkError("403 caller lacks run.services.list")

        with caplog.at_level(logging.DEBUG, logger=LOGGER_NAME):
            assert _list_deployments_failing_with(error) == []

        [record] = _records(caplog)
        assert record.levelno == logging.ERROR
        assert record.getMessage() == "Failed to list deployments: 403 caller lacks run.services.list"
        assert record.exc_info is not None and record.exc_info[1] is error
        assert record.funcName == "_list_deployments_failing_with"

    def test_each_failure_is_a_new_list(self):
        first = _list_deployments_failing_with(SdkError("boom"))
        first.append("mutated")

        assert _list_deployments_failing_with(SdkError("boom")) == []

    def test_import_failure_raises_a_missing_dependency(self, caplog):
        error = ImportError("No module named 'grpc'")

        with caplog.at_level(logging.DEBUG, logger=LOGGER_NAME):
            with pytest.raises(DeployManagerError) as raised:
                _list_deployments_failing_with(error)

        assert type(raised.value) is DeployManagerError
        assert str(raised.value) == "Missing dependency: No module named 'grpc'"
        assert raised.value.__cause__ is error
        assert _records(caplog) == []

    @pytest.mark.parametrize(
        "operation",
        sorted(SERVICE_OPERATIONS - DEGRADABLE_LISTINGS, key=lambda op: op.value),
    )
    def test_any_other_operation_raises(self, operation):
        with pytest.raises(DeployManagerError):
            failed_listing(operation, SdkError("boom"), log)

    def test_operation_must_be_a_contract_operation(self):
        with pytest.raises(TypeError, match="operation must be a ContractOperation"):
            failed_listing("list_deployments", SdkError("boom"), log)


# ---------------------------------------------------------------------------
# X4: a read a release strategy decides on never degrades to empty
# ---------------------------------------------------------------------------

DECISION_READ_PARAMS = sorted(DECISION_READS, key=lambda op: op.value)


def _decision_read_failing_with(operation: ContractOperation, error: Exception) -> list:
    """A decision read written with the list_deployments failure pattern."""
    try:
        raise error
    except Exception as e:
        return failed_listing(operation, e, log)


class TestX4DecisionReads:
    def test_the_decision_reads_are_revisions_and_job_status(self):
        # rv-4412-1 X4 names list_revisions and job status; C4's recovery
        # read-back (executions by release id) decides on resubmission.
        assert DECISION_READS == frozenset(
            {
                ContractOperation.LIST_REVISIONS,
                ContractOperation.JOB_OUTCOME,
                ContractOperation.FIND_JOB_EXECUTIONS,
            }
        )
        assert not DECISION_READS & DEGRADABLE_LISTINGS

    @pytest.mark.parametrize("operation", DECISION_READ_PARAMS, ids=lambda op: op.value)
    def test_sdk_failure_raises_and_never_reads_as_empty(self, caplog, operation):
        error = SdkError("503 API unavailable")

        with caplog.at_level(logging.DEBUG, logger=LOGGER_NAME):
            with pytest.raises(DeployManagerError) as raised:
                _decision_read_failing_with(operation, error)

        assert type(raised.value) is DeployManagerError
        assert str(raised.value) == f"{operation.value} failed: 503 API unavailable"
        assert raised.value.__cause__ is error
        [record] = _records(caplog)
        assert record.levelno == logging.ERROR
        assert record.getMessage() == f"{operation.value} failed: 503 API unavailable"
        assert record.exc_info is not None and record.exc_info[1] is error
        assert record.funcName == "_decision_read_failing_with"

    @pytest.mark.parametrize("operation", DECISION_READ_PARAMS, ids=lambda op: op.value)
    def test_import_failure_raises(self, caplog, operation):
        error = ImportError("No module named 'grpc'")

        with caplog.at_level(logging.DEBUG, logger=LOGGER_NAME):
            with pytest.raises(DeployManagerError) as raised:
                _decision_read_failing_with(operation, error)

        assert str(raised.value) == "Missing dependency: No module named 'grpc'"
        assert raised.value.__cause__ is error
        assert _records(caplog) == []

    async def test_empty_means_confirmed_empty(self):
        """A backend's list_revisions: [] only when the provider listed nothing.

        Written with the list_deployments pattern on purpose: copying that
        pattern to a decision read still raises on failure.
        """

        class RevisionBackend(_OriginalInterfaceProvider):
            contract_operations = SERVICE_OPERATIONS | {ContractOperation.LIST_REVISIONS}

            def __init__(self, sdk: MagicMock) -> None:
                self._sdk = sdk

            async def list_revisions(self, service_name: str) -> List[Dict[str, Any]]:
                try:
                    return [{"id": name} for name in self._sdk.list_revisions(service_name)]
                except Exception as e:
                    return failed_listing(ContractOperation.LIST_REVISIONS, e, log)

        sdk = MagicMock()
        backend = RevisionBackend(sdk)
        assert ContractOperation.LIST_REVISIONS in declared_capabilities(backend)

        sdk.list_revisions.return_value = []
        assert await backend.list_revisions("kestrel-dev") == []

        sdk.list_revisions.side_effect = SdkError("403 caller lacks run.revisions.list")
        with pytest.raises(
            DeployManagerError,
            match="^list_revisions failed: 403 caller lacks run.revisions.list$",
        ):
            await backend.list_revisions("kestrel-dev")


def _in_tree_backends() -> List[type]:
    return [
        candidate
        for candidate in (getattr(providers_package, name) for name in providers_package.__all__)
        if isinstance(candidate, type)
        and issubclass(candidate, DeployProvider)
        and candidate is not DeployProvider
    ]


def test_every_backend_decision_read_has_an_x4_test():
    """Tripwire: a backend that declares a decision read needs its own X4 test.

    At #4476 no backend declares one. The backend that first does must add
    ``test_x4_<Backend>_<operation>`` to this module, showing that its SDK
    failure raises and that it returns empty only when the provider listed
    nothing.
    """
    backends = _in_tree_backends()
    assert {backend.__name__ for backend in backends} == {
        "CloudRunProvider",
        "AzureContainerProvider",
    }
    missing = [
        f"test_x4_{backend.__name__}_{operation.value}"
        for backend in backends
        for operation in sorted(declared_capabilities(backend) & DECISION_READS, key=str)
        if not callable(globals().get(f"test_x4_{backend.__name__}_{operation.value}"))
    ]
    assert missing == [], (
        "these backends declare a read stop_the_world decides on (rv-4412-1 X4) "
        f"without its X4 test: {missing}"
    )


# ---------------------------------------------------------------------------
# failed_log_fetch and missing_sdk
# ---------------------------------------------------------------------------


def _get_logs_failing_with(error: Exception) -> str:
    try:
        raise error
    except Exception as e:
        return failed_log_fetch(e, log, sdk="example-logging-sdk")


class TestFailedLogFetch:
    def test_sdk_failure_is_logged_and_returned_as_text(self, caplog):
        error = SdkError("403 caller lacks logging.logEntries.list")

        with caplog.at_level(logging.DEBUG, logger=LOGGER_NAME):
            assert _get_logs_failing_with(error) == (
                "Error fetching logs: 403 caller lacks logging.logEntries.list"
            )

        [record] = _records(caplog)
        assert record.levelno == logging.ERROR
        assert record.getMessage() == "Failed to get logs: 403 caller lacks logging.logEntries.list"
        assert record.exc_info is not None and record.exc_info[1] is error
        assert record.funcName == "_get_logs_failing_with"

    def test_client_construction_failure_is_returned_as_text(self):
        assert _get_logs_failing_with(missing_sdk("example-logging-sdk")) == (
            "Error fetching logs: example-logging-sdk not installed. "
            "Run: pip install example-logging-sdk"
        )

    def test_import_failure_raises_the_missing_sdk(self, caplog):
        error = ImportError("No module named 'grpc'")

        with caplog.at_level(logging.DEBUG, logger=LOGGER_NAME):
            with pytest.raises(DeployManagerError) as raised:
                _get_logs_failing_with(error)

        assert type(raised.value) is DeployManagerError
        assert str(raised.value) == (
            "example-logging-sdk not installed. Run: pip install example-logging-sdk"
        )
        assert raised.value.__cause__ is error
        assert _records(caplog) == []


def test_missing_sdk():
    error = missing_sdk("google-cloud-run")

    assert type(error) is DeployManagerError
    assert str(error) == "google-cloud-run not installed. Run: pip install google-cloud-run"


def test_policy_texts_live_only_in_the_policy_module():
    """One source of truth: no backend carries its own copy of a policy text."""
    texts = (
        "Missing dependency",
        "Error fetching logs",
        "not installed. Run: pip install",
        '"status": "offline"',
        *ORIGINAL_FAILURE_PREFIXES.values(),
    )
    providers_dir = Path(policy.__file__).parent
    copies = {
        f"{path.name}: {text}"
        for path in providers_dir.glob("*.py")
        if path.name != "policy.py"
        for text in texts
        if text in path.read_text(encoding="utf-8")
    }
    assert copies == set()


# ---------------------------------------------------------------------------
# Third-party DeployProvider subclasses
# ---------------------------------------------------------------------------


class _OriginalInterfaceProvider(DeployProvider):
    """A third-party backend written against DeployProvider before #2540.

    It implements only the five abstract methods, with its own exception
    handling, plain dict results and no capability declaration.
    """

    async def deploy(self, image, service_name, profile, env_vars=None, secrets=None):
        return {"service_url": "https://example.test", "revision": "r1", "status": "active"}

    async def get_status(self, service_name):
        return {"status": "offline", "service_url": None, "revision": None, "health": "unknown"}

    async def teardown(self, service_name):
        try:
            raise RuntimeError("platform refused")
        except RuntimeError as e:
            raise DeployManagerError(f"Teardown failed: {e}") from e

    async def get_logs(self, service_name, lines=100):
        return "no logs"

    async def list_deployments(self):
        return []


# The DeployProvider signatures third-party backends were written against.
# A narrower return annotation (a TypedDict, say) would make a type checker
# reject their ``-> Dict[str, Any]`` overrides, so the annotations are pinned
# too. ``deploy``'s inputs changed on purpose in #4412 L2: the image is a
# digest ref and secrets are pinned refs, never a tag or a value (X2,
# rv-4412-1 item 2). No core path calls an entry-point backend's deploy.
def deploy(
    self,
    image: ImageDigestRef,
    service_name: str,
    profile: "DeploymentProfile",
    env_vars: Optional[Dict[str, str]] = None,
    secrets: Optional[Mapping[str, VersionedSecretRef]] = None,
) -> Dict[str, Any]: ...
def get_status(self, service_name: str) -> Dict[str, Any]: ...
def teardown(self, service_name: str) -> Dict[str, Any]: ...
def get_logs(self, service_name: str, lines: int = 100) -> str: ...
def list_deployments(self) -> List[Dict[str, Any]]: ...
def health_check(self, url: str) -> Dict[str, Any]: ...
def cleanup(self) -> None: ...


_ORIGINAL_INTERFACE = (
    (deploy, True),
    (get_status, True),
    (teardown, True),
    (get_logs, True),
    (list_deployments, True),
    (health_check, True),
    (cleanup, False),
)


class TestThirdPartyProviders:
    def test_the_abstract_interface_is_unchanged(self):
        assert DeployProvider.__abstractmethods__ == frozenset(
            {"deploy", "get_status", "teardown", "get_logs", "list_deployments"}
        )
        for reference, is_async in _ORIGINAL_INTERFACE:
            method = getattr(DeployProvider, reference.__name__)
            assert inspect.signature(method) == inspect.signature(reference), reference.__name__
            assert inspect.iscoroutinefunction(method) is is_async, reference.__name__

    async def test_an_original_interface_provider_still_works(self):
        provider = _OriginalInterfaceProvider()
        profile = DeploymentProfile(
            provider=DeployProviderType.CLOUD_RUN, service_name="kestrel-x", region="r"
        )

        assert await provider.deploy("image@sha256:x", "kestrel-x", profile) == {
            "service_url": "https://example.test",
            "revision": "r1",
            "status": "active",
        }
        assert await provider.get_status("kestrel-x") == offline_status()
        assert await provider.get_logs("kestrel-x") == "no logs"
        assert await provider.list_deployments() == []
        with pytest.raises(DeployManagerError, match="^Teardown failed: platform refused$"):
            await provider.teardown("kestrel-x")
        assert provider.cleanup() is None
        assert declared_capabilities(provider) == frozenset()


# ---------------------------------------------------------------------------
# Delegation: each backend takes its results from the shared policy
# ---------------------------------------------------------------------------


@pytest.fixture
def cloud_run(monkeypatch, tmp_path) -> CloudRunProvider:
    unset_environment(
        monkeypatch, "GOOGLE_APPLICATION_CREDENTIALS", "GCP_SERVICE_ACCOUNT_KEY", "GCP_PROJECT_ID"
    )
    monkeypatch.setattr(
        "kestrel_sovereign.features.deploy._gcp_auth._project_local_creds_path",
        lambda: tmp_path / "absent-service-account.json",
    )
    provider = CloudRunProvider(project_id="test-project")
    provider._services_client = MagicMock()
    provider._logging_client = MagicMock()
    return provider


@pytest.fixture
def azure() -> AzureContainerProvider:
    provider = AzureContainerProvider(
        subscription_id="test-subscription", resource_group="test-resource-group"
    )
    provider._client = MagicMock()
    # The profile's managed identity exists (deploy's preflight reads it).
    provider._get_identity_client = MagicMock()
    return provider


class _Recorder:
    """Stands in for one policy primitive and records how it was called."""

    def __init__(self, result: Any) -> None:
        self.result = result
        self.calls: List[tuple] = []

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        self.calls.append((args, kwargs))
        return self.result


def _record(monkeypatch, module, name: str, result: Any) -> _Recorder:
    recorder = _Recorder(result)
    monkeypatch.setattr(module, name, recorder)
    return recorder


@pytest.fixture
def sdk_error() -> SdkError:
    return SdkError("503 API unavailable")


def _installed(module: str) -> bool:
    try:
        return importlib.util.find_spec(module) is not None
    except ModuleNotFoundError:
        return False


needs_azure_sdk = pytest.mark.skipif(
    not _installed("azure.mgmt.appcontainers"),
    reason="azure-mgmt-appcontainers not installed (cloud extras)",
)


def _not_importable(monkeypatch, module: str) -> None:
    """Make ``module`` fail to import, however the provider imports it.

    ``from parent import child`` reads the parent's attribute before
    ``sys.modules``, so a child imported earlier is removed from both.
    """
    monkeypatch.setitem(sys.modules, module, None)
    parent, _, child = module.rpartition(".")
    if parent in sys.modules and sys.modules[parent] is not None:
        monkeypatch.delattr(sys.modules[parent], child, raising=False)


def _fail_cloud_run(provider: CloudRunProvider, call: str, error: Exception) -> None:
    if call == "list_entries":
        provider._logging_client.list_entries.side_effect = error
    else:
        getattr(provider._services_client, call).side_effect = error


def _fail_azure(provider: AzureContainerProvider, call: str, error: Exception) -> None:
    client = provider._client
    if call == "deploy":
        client.container_apps.get.return_value = SimpleNamespace()
        client.container_apps.begin_create_or_update.side_effect = error
    elif call == "teardown":
        client.container_apps.get.return_value = SimpleNamespace()
        client.container_apps.begin_delete.side_effect = error
    elif call == "get_logs":
        client.container_apps_revisions.list_revisions.side_effect = error
    elif call == "list_deployments":
        client.container_apps.list_by_resource_group.side_effect = error
    else:
        client.container_apps.get.side_effect = error


_REGISTRY = "kestrelacr.azurecr.io"
_IMAGE = ImageDigestRef(f"{_REGISTRY}/kestrel", "sha256:" + "d" * 64)


def _azure_profile() -> DeploymentProfile:
    return DeploymentProfile(
        provider=DeployProviderType.AZURE_CONTAINER_APPS,
        service_name="kestrel-dev",
        region="westus3",
        registry=_REGISTRY,
        managed_identity=(
            "/subscriptions/s/resourceGroups/g/providers/"
            "Microsoft.ManagedIdentity/userAssignedIdentities/kestrel-runtime"
        ),
        managed_environment=(
            "/subscriptions/test-subscription/resourceGroups/g/providers/"
            "Microsoft.App/managedEnvironments/kestrel-env"
        ),
    )


async def _invoke(provider: DeployProvider, method: str, profile: Optional[DeploymentProfile]):
    if method == "deploy":
        return await provider.deploy(_IMAGE, "kestrel-dev", profile)
    if method == "list_deployments":
        return await provider.list_deployments()
    return await getattr(provider, method)("kestrel-dev")


RAISING = [
    pytest.param("cloud_run", "get_status", "list_services", ContractOperation.GET_STATUS, id="cloud-run-get_status"),
    pytest.param("cloud_run", "teardown", "list_services", ContractOperation.TEARDOWN, id="cloud-run-teardown"),
    pytest.param("azure", "deploy", "deploy", ContractOperation.DEPLOY, id="azure-deploy", marks=needs_azure_sdk),
    pytest.param("azure", "get_status", "get", ContractOperation.GET_STATUS, id="azure-get_status"),
    pytest.param("azure", "teardown", "teardown", ContractOperation.TEARDOWN, id="azure-teardown"),
]


class TestBackendDelegation:
    @pytest.mark.parametrize(("backend", "method", "call", "operation"), RAISING)
    async def test_failure_raises_the_operation_error(
        self, request, monkeypatch, sdk_error, backend, method, call, operation
    ):
        provider = request.getfixturevalue(backend)
        module = cloudrun if backend == "cloud_run" else azure_container
        sentinel = DeployManagerError("from the shared policy")
        recorder = _record(monkeypatch, module, "operation_error", sentinel)
        (_fail_cloud_run if backend == "cloud_run" else _fail_azure)(provider, call, sdk_error)

        with pytest.raises(DeployManagerError) as raised:
            await _invoke(provider, method, _azure_profile())

        assert raised.value is sentinel
        assert raised.value.__cause__ is sdk_error
        assert recorder.calls == [((operation, sdk_error, module.logger), {})]

    async def test_cloud_run_deploy_raises_the_operation_error(self, cloud_run, monkeypatch):
        # A profile refusal fails inside the try before any SDK import.
        sentinel = DeployManagerError("from the shared policy")
        recorder = _record(monkeypatch, cloudrun, "operation_error", sentinel)

        with pytest.raises(DeployManagerError) as raised:
            await cloud_run.deploy(
                ImageDigestRef("gcr.io/test-project/kestrel", "sha256:" + "d" * 64),
                "kestrel-dev",
                DeploymentProfile(
                    provider=DeployProviderType.CLOUD_RUN,
                    service_name="kestrel-dev",
                    region="us-central1",
                    persistence_mode="unspecified",
                ),
            )

        assert raised.value is sentinel
        [((operation, error, logger), kwargs)] = recorder.calls
        assert (operation, logger, kwargs) == (ContractOperation.DEPLOY, cloudrun.logger, {})
        assert raised.value.__cause__ is error
        assert str(error).startswith("Cloud Run profile must explicitly set persistence_mode")

    async def test_azure_status_import_failure_is_not_read_as_offline(self, azure, monkeypatch):
        sentinel = DeployManagerError("from the shared policy")
        recorder = _record(monkeypatch, azure_container, "operation_error", sentinel)
        offline = _record(monkeypatch, azure_container, "offline_status", {"sentinel": True})
        error = ImportError("module not found")
        azure._client.container_apps.get.side_effect = error

        with pytest.raises(DeployManagerError) as raised:
            await azure.get_status("kestrel-dev")

        assert raised.value is sentinel
        assert recorder.calls == [((ContractOperation.GET_STATUS, error, azure_container.logger), {})]
        assert offline.calls == []

    @pytest.mark.parametrize(
        ("backend", "absent"),
        [
            pytest.param("cloud_run", "listing", id="cloud-run"),
            pytest.param("azure", "resource-not-found", id="azure"),
        ],
    )
    async def test_confirmed_absence_is_the_offline_status(self, request, monkeypatch, backend, absent):
        provider = request.getfixturevalue(backend)
        module = cloudrun if backend == "cloud_run" else azure_container
        sentinel = {"from": "the shared policy"}
        recorder = _record(monkeypatch, module, "offline_status", sentinel)
        if backend == "cloud_run":
            provider._services_client.list_services.return_value = []
        else:
            provider._client.container_apps.get.side_effect = type(
                "ResourceNotFoundError", (Exception,), {}
            )("app absent")

        assert await provider.get_status("kestrel-dev") is sentinel
        assert recorder.calls == [((), {})]

    @pytest.mark.parametrize(
        ("backend", "call", "sdk"),
        [
            pytest.param("cloud_run", "list_entries", "google-cloud-logging", id="cloud-run"),
            pytest.param("azure", "get_logs", "azure-mgmt-appcontainers", id="azure"),
        ],
    )
    async def test_log_fetch_failure_is_the_failed_log_fetch(
        self, request, monkeypatch, sdk_error, backend, call, sdk
    ):
        provider = request.getfixturevalue(backend)
        module = cloudrun if backend == "cloud_run" else azure_container
        recorder = _record(monkeypatch, module, "failed_log_fetch", "from the shared policy")
        (_fail_cloud_run if backend == "cloud_run" else _fail_azure)(provider, call, sdk_error)

        assert await provider.get_logs("kestrel-dev") == "from the shared policy"
        assert recorder.calls == [((sdk_error, module.logger), {"sdk": sdk})]

    @pytest.mark.parametrize(
        ("backend", "call"),
        [
            pytest.param("cloud_run", "list_services", id="cloud-run"),
            pytest.param("azure", "list_deployments", id="azure"),
        ],
    )
    async def test_listing_failure_is_the_failed_listing(
        self, request, monkeypatch, sdk_error, backend, call
    ):
        provider = request.getfixturevalue(backend)
        module = cloudrun if backend == "cloud_run" else azure_container
        sentinel: List[Dict[str, Any]] = []
        recorder = _record(monkeypatch, module, "failed_listing", sentinel)
        (_fail_cloud_run if backend == "cloud_run" else _fail_azure)(provider, call, sdk_error)

        assert await provider.list_deployments() is sentinel
        assert recorder.calls == [
            ((ContractOperation.LIST_DEPLOYMENTS, sdk_error, module.logger), {})
        ]

    @pytest.mark.parametrize(
        ("backend", "client_getter", "module_name", "sdk"),
        [
            pytest.param("cloud_run", "_get_services_client", "google.cloud.run_v2", "google-cloud-run", id="cloud-run-services"),
            pytest.param("cloud_run", "_get_logging_client", "google.cloud.logging", "google-cloud-logging", id="cloud-run-logging"),
            pytest.param("azure", "_get_client", "azure.mgmt.appcontainers", "azure-mgmt-appcontainers", id="azure-client"),
            pytest.param("azure", "_get_credential", "azure.identity", "azure-identity", id="azure-credential"),
        ],
    )
    def test_client_import_failure_is_the_missing_sdk(
        self, request, monkeypatch, backend, client_getter, module_name, sdk
    ):
        provider = request.getfixturevalue(backend)
        module = cloudrun if backend == "cloud_run" else azure_container
        for attribute in ("_services_client", "_logging_client", "_client", "_credential"):
            if hasattr(provider, attribute):
                setattr(provider, attribute, None)
        _not_importable(monkeypatch, module_name)
        sentinel = DeployManagerError("from the shared policy")
        recorder = _record(monkeypatch, module, "missing_sdk", sentinel)

        with pytest.raises(DeployManagerError) as raised:
            getattr(provider, client_getter)()

        assert raised.value is sentinel
        assert isinstance(raised.value.__cause__, ImportError)
        assert recorder.calls == [((sdk,), {})]


# ---------------------------------------------------------------------------
# X4 per backend: AzureContainerProvider (#4412 L3)
# ---------------------------------------------------------------------------

_X4_APP = "kestrel-dev"
_X4_JOB = "kestrel-migrate"
_X4_RELEASE = "rel-20261218-01"
_X4_ENVIRONMENT = (
    "/subscriptions/test-subscription/resourceGroups/env-rg/providers/"
    "Microsoft.App/managedEnvironments/kestrel-env"
)
_X4_IDENTITY = (
    "/subscriptions/test-subscription/resourceGroups/g/providers/"
    "Microsoft.ManagedIdentity/userAssignedIdentities/kestrel-runtime"
)


def _azure_on_fake():
    """An Azure provider over the stateful Container Apps fake: one app, one job."""
    from tests.shared.fake_container_apps import FakeContainerApps, install

    fake = FakeContainerApps()
    fake.add_environment("env-rg", "kestrel-env")
    fake.add_app(
        _X4_APP,
        environment=_X4_ENVIRONMENT,
        identity=_X4_IDENTITY,
        registry=_REGISTRY,
        live_image=str(_IMAGE),
    )
    fake.add_job(_X4_JOB, environment=_X4_ENVIRONMENT, identity=_X4_IDENTITY, registry=_REGISTRY)
    provider = AzureContainerProvider(
        subscription_id="test-subscription", resource_group="test-resource-group"
    )
    install(provider, fake)
    profile = DeploymentProfile(
        provider=DeployProviderType.AZURE_CONTAINER_APPS,
        service_name=_X4_APP,
        region="westus3",
        registry=_REGISTRY,
        managed_identity=_X4_IDENTITY,
        managed_environment=_X4_ENVIRONMENT,
    )
    return provider, fake, profile


def _provider_errors(caplog) -> List[logging.LogRecord]:
    return [
        record
        for record in caplog.records
        if record.name == azure_container.logger.name and record.levelno == logging.ERROR
    ]


@needs_azure_sdk
@pytest.mark.parametrize("where", ["list_revisions", "list_revisions:page"])
async def test_x4_AzureContainerProvider_list_revisions(caplog, where):
    from azure.core.exceptions import HttpResponseError

    provider, fake, profile = _azure_on_fake()
    [live] = await provider.list_revisions(profile)
    assert live.traffic == 100

    # Confirmed empty: the provider listed no revision.
    fake.revisions[_X4_APP] = []
    assert await provider.list_revisions(profile) == ()

    # A failed listing, whole or part-way through its pages, raises.
    fake.add_app(
        _X4_APP, environment=_X4_ENVIRONMENT, identity=_X4_IDENTITY,
        registry=_REGISTRY, live_image=str(_IMAGE), live_suffix="second",
    )
    fake.add_app(
        _X4_APP, environment=_X4_ENVIRONMENT, identity=_X4_IDENTITY,
        registry=_REGISTRY, live_image=str(_IMAGE), live_suffix="first",
    )
    fake.revisions[_X4_APP] *= 2
    error = HttpResponseError("503 API unavailable")
    fake.fail(f"container_apps_revisions.{where}", error)
    with caplog.at_level(logging.ERROR, logger=azure_container.logger.name):
        with pytest.raises(DeployManagerError) as raised:
            await provider.list_revisions(profile)
    assert str(raised.value).startswith(
        f"list_revisions failed: could not list the revisions of {_X4_APP}: "
    )
    assert raised.value.__cause__.__cause__ is error
    assert [r.getMessage() for r in _provider_errors(caplog)] == [str(raised.value)]


@needs_azure_sdk
async def test_x4_AzureContainerProvider_list_revisions_unreadable_answer_raises():
    from azure.core.exceptions import DeserializationError

    provider, fake, profile = _azure_on_fake()
    fake.fail("container_apps_revisions.list_revisions", DeserializationError("bad json"))
    with pytest.raises(DeployManagerError, match="^list_revisions failed: could not list"):
        await provider.list_revisions(profile)


@needs_azure_sdk
async def test_x4_AzureContainerProvider_find_job_executions(caplog):
    from azure.core.exceptions import HttpResponseError

    provider, fake, _ = _azure_on_fake()
    # Confirmed empty: the job exists and no listed execution is labelled.
    assert await provider.find_job_executions(_X4_JOB, _X4_RELEASE) == ()
    fake.add_execution(_X4_JOB, "kestrel-migrate-other", release_id="rel-20261217-09")
    fake.add_execution(_X4_JOB, "kestrel-migrate-unlabelled", release_id=None)
    assert await provider.find_job_executions(_X4_JOB, _X4_RELEASE) == ()

    error = HttpResponseError("503 API unavailable")
    fake.fail("jobs_executions.list", error)
    with caplog.at_level(logging.ERROR, logger=azure_container.logger.name):
        with pytest.raises(DeployManagerError) as raised:
            await provider.find_job_executions(_X4_JOB, _X4_RELEASE)
    assert str(raised.value).startswith(
        f"find_job_executions failed: could not list the executions of job {_X4_JOB}: "
    )
    assert raised.value.__cause__.__cause__ is error
    assert [r.getMessage() for r in _provider_errors(caplog)] == [str(raised.value)]

    # A job Azure does not find is a failure, never an empty history.
    with pytest.raises(DeployManagerError, match="^find_job_executions failed: could not list"):
        await provider.find_job_executions("kestrel-absent", _X4_RELEASE)


@needs_azure_sdk
async def test_x4_AzureContainerProvider_job_outcome(caplog):
    from azure.core.exceptions import HttpResponseError

    from kestrel_sovereign.features.deploy.contract import JobExecutionId, JobOutcome

    provider, fake, _ = _azure_on_fake()
    fake.add_execution(_X4_JOB, "kestrel-migrate-00001", release_id=_X4_RELEASE)
    execution = JobExecutionId(_X4_JOB, "kestrel-migrate-00001")
    assert await provider.job_outcome(execution) is JobOutcome.SUCCEEDED

    # Not found is UNKNOWN, which is not success; it never reads as done.
    absent = JobExecutionId(_X4_JOB, "kestrel-migrate-00002")
    outcome = await provider.job_outcome(absent)
    assert outcome is JobOutcome.UNKNOWN and not outcome.succeeded and not outcome.is_terminal

    error = HttpResponseError("503 API unavailable")
    fake.fail("job_execution", error)
    with caplog.at_level(logging.ERROR, logger=azure_container.logger.name):
        with pytest.raises(DeployManagerError) as raised:
            await provider.job_outcome(execution)
    assert str(raised.value).startswith(
        f"job_outcome failed: could not read job execution {execution}: "
    )
    assert raised.value.__cause__.__cause__ is error
    assert [r.getMessage() for r in _provider_errors(caplog)] == [str(raised.value)]
