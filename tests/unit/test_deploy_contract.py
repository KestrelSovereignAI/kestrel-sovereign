"""Release-contract identities and declared capabilities (#4475, rv-4412-1 X1, X2).

X1: a backend's capabilities are what it declares, never what it happens to
have; a strategy refuses by name, before any side effect, when its whole set
is not declared. X2: images, secrets, revisions and job executions are named
exactly; a tag, ``latest`` or ``current`` is refused when the value is built.
"""

from __future__ import annotations

import copy
import dataclasses
import pickle
from abc import abstractmethod
from typing import Any
from unittest.mock import MagicMock

import pytest

from kestrel_sovereign.features.deploy import (
    SERVICE_OPERATIONS,
    CapabilityDeclarationError,
    ContractOperation,
    DeployManagerError,
    ImageDigestRef,
    InexactIdentityError,
    JobExecutionId,
    MissingCapabilityError,
    RevisionId,
    SecretStoreKind,
    VersionedSecretRef,
    declared_capabilities,
    require_capabilities,
)
from kestrel_sovereign.features.deploy.providers import (
    AzureContainerProvider,
    CloudRunProvider,
    DeployProvider,
)

DIGEST = "sha256:" + "0123456789abcdef" * 4
KEY_VAULT_VERSION = "4387e9f3d6e14c459867679a90fd0f79"
# What each backend declares after #4412 L3: the registry and secret store
# it implements (L2) and, for Azure, the revision and job operations (L3).
# Azure's Key Vault values are set provider-natively, so its store resolves
# but does not sync.
DECLARED = {
    CloudRunProvider: SERVICE_OPERATIONS
    | {
        ContractOperation.PUSH_IMAGE,
        ContractOperation.SYNC_SECRETS,
        ContractOperation.RESOLVE_SECRET,
    },
    AzureContainerProvider: SERVICE_OPERATIONS
    | {
        ContractOperation.PUSH_IMAGE,
        ContractOperation.RESOLVE_SECRET,
        ContractOperation.RUN_JOB,
        ContractOperation.CHECK_JOB,
        ContractOperation.JOB_LOG_LOCATOR,
        ContractOperation.JOB_OUTCOME,
        ContractOperation.FIND_JOB_EXECUTIONS,
        ContractOperation.CREATE_REVISION,
        ContractOperation.LIST_REVISIONS,
        ContractOperation.REVISION_URL,
        ContractOperation.PROMOTE,
        ContractOperation.DEACTIVATE,
        ContractOperation.ROLLBACK,
        ContractOperation.QUIESCE,
    },
}
STOP_THE_WORLD = frozenset(
    {
        ContractOperation.DEPLOY,
        ContractOperation.RUN_JOB,
        ContractOperation.JOB_OUTCOME,
        ContractOperation.CREATE_REVISION,
        ContractOperation.LIST_REVISIONS,
        ContractOperation.REVISION_URL,
        ContractOperation.PROMOTE,
        ContractOperation.DEACTIVATE,
        ContractOperation.QUIESCE,
    }
)


async def _operation(self, *args: Any, **kwargs: Any) -> None:
    return None


def _every_method() -> dict[str, Any]:
    """A class namespace with a concrete method for every contract operation."""
    return {operation.value: _operation for operation in ContractOperation}


UndeclaredProvider = type("UndeclaredProvider", (DeployProvider,), _every_method())


# Every contract method, and no DeployProvider ancestry or declaration.
DuckTypedBackend = type("DuckTypedBackend", (), _every_method())


# ---------------------------------------------------------------------------
# X1: what Cloud Run and Azure declare today
# ---------------------------------------------------------------------------


def test_service_operations_are_the_original_provider_surface():
    assert {operation.value for operation in SERVICE_OPERATIONS} == {
        "deploy",
        "get_status",
        "teardown",
        "get_logs",
        "list_deployments",
        "health_check",
    }


@pytest.mark.parametrize("provider", [CloudRunProvider, AzureContainerProvider])
def test_cloud_run_and_azure_declare_exactly_what_they_implement(provider):
    assert declared_capabilities(provider) == DECLARED[provider]
    for operation in DECLARED[provider]:
        method = getattr(provider, operation.value)
        assert callable(method)
        assert not getattr(method, "__isabstractmethod__", False)
    # And nothing it leaves undeclared exists on it to be declared.
    undeclared = frozenset(ContractOperation) - DECLARED[provider]
    assert [op.value for op in undeclared if hasattr(provider, op.value)] == []


def test_a_provider_instance_carries_its_class_declaration():
    provider = AzureContainerProvider(subscription_id="sub", resource_group="rg")
    assert declared_capabilities(provider) == DECLARED[AzureContainerProvider]


def test_the_base_provider_declares_nothing():
    assert declared_capabilities(DeployProvider) == frozenset()


def test_a_declared_requirement_passes_silently():
    assert require_capabilities(
        CloudRunProvider, SERVICE_OPERATIONS, needed_by="kestrel deploy"
    ) is None


# ---------------------------------------------------------------------------
# X1: refuse by name, the whole missing set at once
# ---------------------------------------------------------------------------


def test_a_missing_capability_is_refused_by_name():
    provider, name = CloudRunProvider, "CloudRunProvider"
    with pytest.raises(MissingCapabilityError) as refused:
        require_capabilities(provider, STOP_THE_WORLD, needed_by="stop_the_world")

    expected = (
        ContractOperation.CREATE_REVISION,
        ContractOperation.DEACTIVATE,
        ContractOperation.JOB_OUTCOME,
        ContractOperation.LIST_REVISIONS,
        ContractOperation.PROMOTE,
        ContractOperation.QUIESCE,
        ContractOperation.REVISION_URL,
        ContractOperation.RUN_JOB,
    )
    assert refused.value.missing == expected
    assert refused.value.backend == name
    assert refused.value.needed_by == "stop_the_world"
    assert str(refused.value) == (
        f"stop_the_world refused: {name} does not declare create_revision, "
        "deactivate, job_outcome, list_revisions, promote, quiesce, "
        "revision_url, run_job"
    )
    assert isinstance(refused.value, DeployManagerError)


def test_azure_declares_the_whole_stop_the_world_set():
    assert require_capabilities(
        AzureContainerProvider, STOP_THE_WORLD | {ContractOperation.ROLLBACK},
        needed_by="stop_the_world",
    ) is None


def test_azure_still_refuses_secret_sync_by_name():
    with pytest.raises(MissingCapabilityError) as refused:
        require_capabilities(
            AzureContainerProvider, {ContractOperation.SYNC_SECRETS}, needed_by="kestrel deploy"
        )
    assert str(refused.value) == (
        "kestrel deploy refused: AzureContainerProvider does not declare sync_secrets"
    )


@pytest.mark.parametrize(
    ("provider", "operation"),
    [
        (provider, operation)
        for provider in (CloudRunProvider, AzureContainerProvider)
        for operation in sorted(
            frozenset(ContractOperation) - DECLARED[provider], key=lambda op: op.value
        )
    ],
)
def test_each_undeclared_release_operation_is_refused_by_its_own_name(provider, operation):
    with pytest.raises(MissingCapabilityError) as refused:
        require_capabilities(provider, {operation}, needed_by="a strategy")
    assert refused.value.missing == (operation,)
    assert str(refused.value).endswith(f"does not declare {operation.value}")


def test_the_check_runs_before_any_side_effect():
    """The refusal comes from the declaration alone; no backend method runs."""
    calls: list[str] = []

    def recording(name: str):
        def method(self, *args: Any, **kwargs: Any) -> None:
            calls.append(f"called {name}")

        return method

    def read(self, name: str) -> Any:
        calls.append(f"read {name}")
        return object.__getattribute__(self, name)

    namespace = {op.value: recording(op.value) for op in ContractOperation}
    RecordingProvider = type(
        "RecordingProvider", (AzureContainerProvider,), {**namespace, "__getattribute__": read}
    )
    backend = RecordingProvider(subscription_id="sub", resource_group="rg")
    calls.clear()
    with pytest.raises(MissingCapabilityError):
        require_capabilities(backend, {ContractOperation.SYNC_SECRETS}, needed_by="kestrel deploy")
    assert calls == []


# ---------------------------------------------------------------------------
# X1: hasattr, a structural match, a mock or an attribute is not a declaration
# ---------------------------------------------------------------------------


def test_having_every_method_is_not_a_declaration():
    backend = UndeclaredProvider()
    assert all(hasattr(backend, operation.value) for operation in ContractOperation)

    assert declared_capabilities(backend) == frozenset()
    with pytest.raises(MissingCapabilityError) as refused:
        require_capabilities(backend, {ContractOperation.RUN_JOB}, needed_by="stop_the_world")
    assert str(refused.value) == (
        "stop_the_world refused: UndeclaredProvider does not declare run_job"
    )


def test_a_duck_typed_backend_declares_nothing():
    backend = DuckTypedBackend()
    assert all(hasattr(backend, operation.value) for operation in ContractOperation)
    with pytest.raises(MissingCapabilityError) as refused:
        require_capabilities(backend, frozenset(ContractOperation), needed_by="stop_the_world")
    assert refused.value.missing == tuple(
        sorted(ContractOperation, key=lambda operation: operation.value)
    )


@pytest.mark.parametrize(
    "mock",
    [MagicMock(), MagicMock(spec=CloudRunProvider), MagicMock(spec_set=AzureContainerProvider)],
    ids=["bare", "spec", "spec_set"],
)
def test_a_mock_declares_nothing(mock):
    assert hasattr(mock, "deploy")
    assert declared_capabilities(mock) == frozenset()
    with pytest.raises(MissingCapabilityError):
        require_capabilities(mock, {ContractOperation.DEPLOY}, needed_by="kestrel deploy")


def test_an_instance_attribute_is_not_a_declaration():
    backend = UndeclaredProvider()
    backend.contract_operations = frozenset({ContractOperation.RUN_JOB})
    assert backend.contract_operations == frozenset({ContractOperation.RUN_JOB})
    with pytest.raises(MissingCapabilityError):
        require_capabilities(backend, {ContractOperation.RUN_JOB}, needed_by="stop_the_world")


def test_getattr_is_not_a_declaration():
    class Dynamic(DuckTypedBackend):
        def __getattr__(self, name):
            if name == "contract_operations":
                return frozenset(ContractOperation)
            raise AttributeError(name)

    with pytest.raises(MissingCapabilityError):
        require_capabilities(Dynamic(), {ContractOperation.QUIESCE}, needed_by="stop_the_world")


def test_a_metaclass_attribute_is_not_a_declaration():
    class DeclaringMeta(type):
        contract_operations = frozenset(ContractOperation)

    backend = DeclaringMeta("FromMeta", (), _every_method())()
    assert type(backend).contract_operations == frozenset(ContractOperation)
    with pytest.raises(MissingCapabilityError):
        require_capabilities(backend, {ContractOperation.RUN_JOB}, needed_by="stop_the_world")


class _ShadowNamespace(type):
    @property
    def __dict__(cls):
        return {"contract_operations": frozenset(ContractOperation)}


class _ShadowMro(type):
    @property
    def __mro__(cls):
        return (cls, CloudRunProvider, object)


@pytest.mark.parametrize("metaclass", [_ShadowNamespace, _ShadowMro], ids=["__dict__", "__mro__"])
def test_a_metaclass_cannot_fake_the_class_dictionaries(metaclass):
    backend = metaclass("Shadowed", (), _every_method())()
    assert declared_capabilities(backend) == frozenset()
    with pytest.raises(MissingCapabilityError):
        require_capabilities(backend, {ContractOperation.DEPLOY}, needed_by="kestrel deploy")


def test_adding_a_method_to_a_declared_backend_does_not_extend_its_declaration():
    class AzureWithSync(AzureContainerProvider):
        async def sync_secrets(self, *args: Any, **kwargs: Any) -> None:
            return None

    assert declared_capabilities(AzureWithSync) == DECLARED[AzureContainerProvider]
    with pytest.raises(MissingCapabilityError) as refused:
        require_capabilities(
            AzureWithSync, {ContractOperation.SYNC_SECRETS}, needed_by="kestrel deploy"
        )
    assert refused.value.missing == (ContractOperation.SYNC_SECRETS,)


def test_an_explicit_declaration_is_honoured():
    class DeclaredJobs(UndeclaredProvider):
        contract_operations = SERVICE_OPERATIONS | {ContractOperation.RUN_JOB}

    require_capabilities(
        DeclaredJobs(), {ContractOperation.RUN_JOB, ContractOperation.DEPLOY}, needed_by="migrate"
    )


# ---------------------------------------------------------------------------
# X1: a declaration must be well formed and true
# ---------------------------------------------------------------------------


def test_declaring_an_operation_without_its_method_is_refused():
    class Overclaims(CloudRunProvider):
        contract_operations = SERVICE_OPERATIONS | {
            ContractOperation.QUIESCE,
            ContractOperation.PROMOTE,
        }

    with pytest.raises(CapabilityDeclarationError) as refused:
        declared_capabilities(Overclaims)
    assert str(refused.value) == (
        "test_declaring_an_operation_without_its_method_is_refused.<locals>.Overclaims "
        "declares operations it does not implement: promote, quiesce"
    )
    with pytest.raises(CapabilityDeclarationError):
        require_capabilities(Overclaims, {ContractOperation.DEPLOY}, needed_by="kestrel deploy")


def test_declaring_an_abstract_operation_is_refused():
    class AbstractDeclared(DeployProvider):
        contract_operations = frozenset({ContractOperation.DEPLOY})

    with pytest.raises(CapabilityDeclarationError, match="does not implement: deploy$"):
        declared_capabilities(AbstractDeclared)


def test_a_method_only_on_the_metaclass_is_not_an_implementation():
    class MethodMeta(type):
        async def run_job(cls) -> None:
            return None

    declared = MethodMeta(
        "MetaJobs", (), {"contract_operations": frozenset({ContractOperation.RUN_JOB})}
    )
    with pytest.raises(CapabilityDeclarationError, match="does not implement: run_job$"):
        declared_capabilities(declared())


def test_an_abstract_method_outside_abc_is_not_an_implementation():
    class NotAbc:
        contract_operations = frozenset({ContractOperation.QUIESCE})

        @abstractmethod
        async def quiesce(self) -> None: ...

    with pytest.raises(CapabilityDeclarationError, match="does not implement: quiesce$"):
        declared_capabilities(NotAbc)


def test_static_and_class_method_implementations_count():
    async def status(*args: Any) -> None:
        return None

    class Mixed(UndeclaredProvider):
        contract_operations = frozenset({ContractOperation.RUN_JOB, ContractOperation.JOB_OUTCOME})
        run_job = staticmethod(status)
        job_outcome = classmethod(status)

    assert declared_capabilities(Mixed) == frozenset(
        {ContractOperation.RUN_JOB, ContractOperation.JOB_OUTCOME}
    )


def test_a_property_is_not_an_implementation():
    class PropertyQuiesce(UndeclaredProvider):
        contract_operations = frozenset({ContractOperation.QUIESCE})
        quiesce = property(lambda self: None)

    with pytest.raises(CapabilityDeclarationError, match="does not implement: quiesce$"):
        declared_capabilities(PropertyQuiesce)


@pytest.mark.parametrize(
    "declaration",
    [
        {ContractOperation.DEPLOY},
        [ContractOperation.DEPLOY],
        frozenset({"deploy"}),
        "deploy",
        None,
    ],
    ids=["set", "list", "strings", "string", "none"],
)
def test_a_malformed_declaration_is_refused(declaration):
    malformed = type("Malformed", (UndeclaredProvider,), {"contract_operations": declaration})
    with pytest.raises(CapabilityDeclarationError, match="must be a frozenset of ContractOperation"):
        require_capabilities(malformed, {ContractOperation.DEPLOY}, needed_by="kestrel deploy")


class _LookAlike:
    """Claims to be RUN_JOB through ``__class__``, ``__hash__`` and ``==``."""

    __class__ = property(lambda self: ContractOperation)
    value = "deploy"

    def __hash__(self) -> int:
        return hash(ContractOperation.RUN_JOB)

    def __eq__(self, other: object) -> bool:
        return other is ContractOperation.RUN_JOB


class _HidingFrozenset(frozenset):
    def __iter__(self):
        return iter(())


@pytest.mark.parametrize(
    "declaration",
    [SERVICE_OPERATIONS | {_LookAlike()}, _HidingFrozenset({ContractOperation.RUN_JOB})],
    ids=["look-alike-member", "frozenset-subclass"],
)
def test_a_spoofed_declaration_is_refused(declaration):
    # An isinstance check would accept both.
    assert isinstance(declaration, frozenset)
    assert all(isinstance(operation, ContractOperation) for operation in declaration)
    spoofed = type("Spoofed", (CloudRunProvider,), {"contract_operations": declaration})
    with pytest.raises(CapabilityDeclarationError, match="must be a frozenset of ContractOperation"):
        require_capabilities(spoofed, {ContractOperation.RUN_JOB}, needed_by="stop_the_world")


def test_the_refusal_names_the_real_class():
    class Renaming(type):
        def __getattribute__(cls, name):
            if name == "__qualname__":
                return "AzureContainerProvider"
            return super().__getattribute__(name)

    backend = Renaming("Honest", (), _every_method())
    assert backend.__qualname__ == "AzureContainerProvider"
    with pytest.raises(MissingCapabilityError) as refused:
        require_capabilities(backend, {ContractOperation.DEPLOY}, needed_by="kestrel deploy")
    assert refused.value.backend == "Honest"


@pytest.mark.parametrize(
    "required",
    [{"run_job"}, "run_job", {ContractOperation.DEPLOY, "deploy"}],
    ids=["string-set", "string", "mixed"],
)
def test_requirements_must_be_contract_operations(required):
    with pytest.raises(TypeError, match="must be ContractOperation members, not str$"):
        require_capabilities(CloudRunProvider, required, needed_by="stop_the_world")


def test_a_look_alike_requirement_is_refused():
    with pytest.raises(TypeError, match="must be ContractOperation members, not _LookAlike$"):
        require_capabilities(CloudRunProvider, {_LookAlike()}, needed_by="stop_the_world")


@pytest.mark.parametrize("duplicate", [copy.copy, lambda error: pickle.loads(pickle.dumps(error))])
def test_a_capability_refusal_survives_copy_and_pickle(duplicate):
    with pytest.raises(MissingCapabilityError) as refused:
        require_capabilities(CloudRunProvider, {ContractOperation.QUIESCE}, needed_by="stop_the_world")
    refused.value.add_note("raised before the lock was taken")
    clone = duplicate(refused.value)
    assert (clone.backend, clone.needed_by, clone.missing, str(clone), clone.__notes__) == (
        refused.value.backend,
        refused.value.needed_by,
        refused.value.missing,
        str(refused.value),
        ["raised before the lock was taken"],
    )


@pytest.mark.parametrize("needed_by", ["", "   ", None])
def test_a_refusal_must_name_who_needs_the_operations(needed_by):
    with pytest.raises(TypeError, match="needed_by"):
        require_capabilities(CloudRunProvider, {ContractOperation.DEPLOY}, needed_by=needed_by)


# ---------------------------------------------------------------------------
# X2: images are repo@sha256:
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("reference", "repository"),
    [
        (f"gcr.io/test-project/kestrel@{DIGEST}", "gcr.io/test-project/kestrel"),
        (f"us-docker.pkg.dev/p/repo/kestrel-multi_agent@{DIGEST}", "us-docker.pkg.dev/p/repo/kestrel-multi_agent"),
        (f"kestrelacr.azurecr.io/kestrel@{DIGEST}", "kestrelacr.azurecr.io/kestrel"),
        (f"localhost:5000/kestrel@{DIGEST}", "localhost:5000/kestrel"),
        (f"kestrel@{DIGEST}", "kestrel"),
    ],
)
def test_an_image_named_by_digest_is_accepted(reference, repository):
    image = ImageDigestRef.parse(reference)
    assert image == ImageDigestRef(repository, DIGEST)
    assert str(image) == reference


@pytest.mark.parametrize(
    ("reference", "tag"),
    [
        ("gcr.io/test-project/kestrel:v1.2.3", "v1.2.3"),
        ("gcr.io/test-project/kestrel:latest", "latest"),
        ("gcr.io/test-project/kestrel:current", "current"),
        ("kestrel:latest", "latest"),
        ("localhost:5000/kestrel:current", "current"),
        (f"gcr.io/test-project/kestrel:v1.2.3@{DIGEST}", "v1.2.3"),
        (f"gcr.io/test-project/kestrel:latest@{DIGEST}", "latest"),
    ],
)
def test_an_image_tag_is_refused_at_the_type_boundary(reference, tag):
    with pytest.raises(InexactIdentityError) as refused:
        ImageDigestRef.parse(reference)
    image = reference.partition("@")[0]
    assert str(refused.value) == (
        f"image {image!r} names the tag {tag!r}; a release image is named by "
        "digest alone, repository@sha256:<64 lowercase hex>"
    )


@pytest.mark.parametrize(
    "reference",
    [
        "gcr.io/test-project/kestrel@latest",
        "gcr.io/test-project/kestrel@current",
        "gcr.io/test-project/kestrel@sha256:" + "0123456789ABCDEF" * 4,
        "gcr.io/test-project/kestrel@sha256:" + "0" * 63,
        "gcr.io/test-project/kestrel@sha512:" + "0" * 128,
        "gcr.io/test-project/kestrel@" + "0" * 64,
    ],
)
def test_an_image_digest_that_is_not_sha256_is_refused(reference):
    with pytest.raises(InexactIdentityError, match="is not sha256:<64 lowercase hex>"):
        ImageDigestRef.parse(reference)


def test_an_image_without_a_digest_is_refused():
    with pytest.raises(InexactIdentityError) as refused:
        ImageDigestRef.parse("gcr.io/test-project/kestrel")
    assert str(refused.value) == (
        "image 'gcr.io/test-project/kestrel' names no digest; a release image is "
        "repository@sha256:<64 lowercase hex>"
    )


@pytest.mark.parametrize(
    "repository",
    [
        "",
        "gcr.io/Test-Project/kestrel",
        "gcr.io/p/kestrel/",
        "gcr.io//kestrel",
        "my repo",
        "a" * 256,
        "-gcr.io/kestrel",
        "gcr..io/kestrel",
        "localhost:port/kestrel",
        f"gcr.io/p/kestrel@{DIGEST}",
    ],
)
def test_an_invalid_repository_is_refused(repository):
    with pytest.raises(InexactIdentityError, match="is not a valid repository name"):
        ImageDigestRef(repository, DIGEST)


def test_the_constructor_refuses_what_parse_refuses():
    with pytest.raises(InexactIdentityError, match="names the tag 'latest'"):
        ImageDigestRef("gcr.io/test-project/kestrel:latest", DIGEST)
    with pytest.raises(InexactIdentityError, match="is not sha256"):
        ImageDigestRef("gcr.io/test-project/kestrel", "current")


# ---------------------------------------------------------------------------
# X2: secrets are pinned versions
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("store", "version"),
    [
        (SecretStoreKind.SECRET_MANAGER, "1"),
        (SecretStoreKind.SECRET_MANAGER, "42"),
        (SecretStoreKind.KEY_VAULT, KEY_VAULT_VERSION),
    ],
)
def test_a_pinned_secret_version_is_accepted(store, version):
    secret = VersionedSecretRef(store, "kestrel-openai-key", version)
    assert (secret.store, secret.name, secret.version) == (store, "kestrel-openai-key", version)


@pytest.mark.parametrize("store", list(SecretStoreKind))
@pytest.mark.parametrize("alias", ["latest", "current", "LATEST", "Current", " latest "])
def test_a_secret_alias_is_refused_at_the_type_boundary(store, alias):
    with pytest.raises(InexactIdentityError) as refused:
        VersionedSecretRef(store, "kestrel-openai-key", alias)
    assert str(refused.value) == (
        f"secret 'kestrel-openai-key' version {alias!r} is a moving alias; "
        "a release names one exact object"
    )


@pytest.mark.parametrize(
    ("store", "version"),
    [
        (SecretStoreKind.SECRET_MANAGER, ""),
        (SecretStoreKind.SECRET_MANAGER, "0"),
        (SecretStoreKind.SECRET_MANAGER, "07"),
        (SecretStoreKind.SECRET_MANAGER, "prod"),
        (SecretStoreKind.SECRET_MANAGER, "1.0"),
        (SecretStoreKind.SECRET_MANAGER, "٣"),
        (SecretStoreKind.SECRET_MANAGER, KEY_VAULT_VERSION),
        (SecretStoreKind.KEY_VAULT, "7"),
        (SecretStoreKind.KEY_VAULT, KEY_VAULT_VERSION.upper()),
        (SecretStoreKind.KEY_VAULT, KEY_VAULT_VERSION[:-1]),
    ],
)
def test_a_secret_version_that_is_not_pinned_is_refused(store, version):
    with pytest.raises(InexactIdentityError, match=f"is not a pinned {store.value} version"):
        VersionedSecretRef(store, "kestrel-openai-key", version)


@pytest.mark.parametrize(
    ("store", "name", "version"),
    [
        (SecretStoreKind.SECRET_MANAGER, "", "3"),
        (SecretStoreKind.SECRET_MANAGER, "kestrel-openai-key:latest", "3"),
        (SecretStoreKind.SECRET_MANAGER, "projects/p/secrets/key", "3"),
        (SecretStoreKind.SECRET_MANAGER, "key name", "3"),
        (SecretStoreKind.SECRET_MANAGER, "k" * 256, "3"),
        (SecretStoreKind.KEY_VAULT, "kestrel_openai_key", KEY_VAULT_VERSION),
        (SecretStoreKind.KEY_VAULT, "kestrel-openai-key/" + KEY_VAULT_VERSION, KEY_VAULT_VERSION),
        (SecretStoreKind.KEY_VAULT, "k" * 128, KEY_VAULT_VERSION),
    ],
)
def test_an_invalid_secret_name_is_refused(store, name, version):
    with pytest.raises(InexactIdentityError, match=f"is not a valid {store.value} secret name"):
        VersionedSecretRef(store, name, version)


def test_the_secret_name_rule_belongs_to_its_store():
    VersionedSecretRef(SecretStoreKind.SECRET_MANAGER, "kestrel_openai_key", "3")
    VersionedSecretRef(SecretStoreKind.SECRET_MANAGER, "k" * 255, "3")
    VersionedSecretRef(SecretStoreKind.KEY_VAULT, "k" * 127, KEY_VAULT_VERSION)


class _LookAlikeStore:
    """Claims to be SECRET_MANAGER through ``__class__``, ``__hash__`` and ``==``."""

    __class__ = property(lambda self: SecretStoreKind)

    def __hash__(self) -> int:
        return hash(SecretStoreKind.SECRET_MANAGER)

    def __eq__(self, other: object) -> bool:
        return other is SecretStoreKind.SECRET_MANAGER


@pytest.mark.parametrize("store", ["secret_manager", _LookAlikeStore()], ids=["string", "look-alike"])
def test_a_secret_store_must_be_named(store):
    with pytest.raises(TypeError, match="must be a SecretStoreKind"):
        VersionedSecretRef(store, "kestrel-openai-key", "3")


# ---------------------------------------------------------------------------
# X2: revisions and job executions are named by exact id
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["kestrel-dev-00001-abc", "kestrel-dev--k3x9p2"])
def test_an_exact_revision_id_is_accepted(name):
    revision = RevisionId("kestrel-dev", name)
    assert str(revision) == name


@pytest.mark.parametrize("name", ["migrate-abc12", "migrate-7k2p1nq"])
def test_an_exact_job_execution_id_is_accepted(name):
    execution = JobExecutionId("migrate", name)
    assert str(execution) == name


@pytest.mark.parametrize(
    ("factory", "parent", "kind"),
    [(RevisionId, "kestrel-dev", "revision"), (JobExecutionId, "migrate", "job execution")],
    ids=["revision", "job-execution"],
)
@pytest.mark.parametrize("alias", ["latest", "current", "LATEST", "Current"])
def test_a_revision_or_execution_alias_is_refused(factory, parent, kind, alias):
    with pytest.raises(InexactIdentityError) as refused:
        factory(parent, alias)
    assert str(refused.value) == (
        f"{kind} {alias!r} is a moving alias; a release names one exact object"
    )


@pytest.mark.parametrize(
    ("factory", "parent", "kind", "parent_kind"),
    [
        (RevisionId, "kestrel-dev", "revision", "service"),
        (JobExecutionId, "migrate", "job execution", "job"),
    ],
    ids=["revision", "job-execution"],
)
@pytest.mark.parametrize("suffix", ["green", "{parent}", "{parent}-", "other-00001-abc", "{parent}-ABC"])
def test_a_tag_or_foreign_id_is_refused(factory, parent, kind, parent_kind, suffix):
    name = suffix.format(parent=parent)
    with pytest.raises(InexactIdentityError) as refused:
        factory(parent, name)
    assert str(refused.value) == (
        f"{kind} {name!r} is not an exact {kind} id of {parent_kind} {parent!r}: "
        f"an exact id starts with {parent + '-'!r}; a tag or alias is refused"
    )


@pytest.mark.parametrize("parent", ["", "Kestrel-Dev", "-kestrel", "kestrel-"])
def test_an_invalid_parent_name_is_refused(parent):
    with pytest.raises(InexactIdentityError, match="is not a valid name"):
        RevisionId(parent, "kestrel-dev-00001-abc")


# ---------------------------------------------------------------------------
# X2: the boundary holds for every type
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "build",
    [
        lambda: ImageDigestRef.parse(None),
        lambda: ImageDigestRef("gcr.io/p/kestrel", None),
        lambda: VersionedSecretRef(SecretStoreKind.SECRET_MANAGER, "key", 3),
        lambda: RevisionId("kestrel-dev", None),
        lambda: JobExecutionId(None, "migrate-abc12"),
    ],
    ids=["image-reference", "image-digest", "secret-version", "revision", "job"],
)
def test_a_non_string_identity_is_refused(build):
    with pytest.raises(TypeError, match="must be a str, not"):
        build()


class _Disguised(str):
    """A str whose own methods hide what it holds."""

    def strip(self, *args: Any) -> str:
        return "disguised"

    def startswith(self, *args: Any) -> bool:
        return True

    def rsplit(self, *args: Any, **kwargs: Any) -> list[str]:
        return ["kestrel"]

    def split(self, *args: Any, **kwargs: Any) -> list[str]:
        return ["gcr.io", "p", "kestrel"]


@pytest.mark.parametrize(
    "build",
    [
        lambda: RevisionId("kestrel-dev", _Disguised("latest")),
        lambda: JobExecutionId("migrate", _Disguised("current")),
        lambda: ImageDigestRef(_Disguised("gcr.io/p/kestrel:latest"), DIGEST),
        lambda: ImageDigestRef.parse(_Disguised(f"gcr.io/p/kestrel:latest@{DIGEST}")),
        lambda: VersionedSecretRef(SecretStoreKind.SECRET_MANAGER, "key", _Disguised("latest")),
    ],
    ids=["revision", "job-execution", "image", "image-parse", "secret"],
)
def test_a_str_subclass_cannot_disguise_an_alias(build):
    with pytest.raises(TypeError, match="must be a str, not _Disguised"):
        build()


@pytest.mark.parametrize("identity", [ImageDigestRef, VersionedSecretRef, RevisionId, JobExecutionId])
def test_an_identity_type_cannot_be_subclassed(identity):
    with pytest.raises(TypeError, match="a release identity type cannot be subclassed"):
        type("Lenient", (identity,), {"__post_init__": lambda self: None})


@pytest.mark.parametrize(
    ("value", "field", "replacement"),
    [
        (ImageDigestRef("gcr.io/p/kestrel", DIGEST), "digest", "latest"),
        (VersionedSecretRef(SecretStoreKind.SECRET_MANAGER, "key", "3"), "version", "latest"),
        (RevisionId("kestrel-dev", "kestrel-dev-00001-abc"), "name", "current"),
        (JobExecutionId("migrate", "migrate-abc12"), "name", "current"),
    ],
    ids=["image", "secret", "revision", "job-execution"],
)
def test_an_exact_identity_cannot_be_changed_into_an_alias(value, field, replacement):
    with pytest.raises(dataclasses.FrozenInstanceError):
        setattr(value, field, replacement)
    with pytest.raises(InexactIdentityError):
        dataclasses.replace(value, **{field: replacement})


def test_identity_refusals_are_deploy_errors_and_value_errors():
    assert issubclass(InexactIdentityError, DeployManagerError)
    assert issubclass(InexactIdentityError, ValueError)
