"""Release-contract identities and declared capabilities (#4412, rv-4412-1).

Two rules of the provider-neutral release contract hold underneath every
strategy and every backend, so they live here rather than in either:

* **X1: capabilities are declared, never inferred.** Each backend class
  declares the release-contract operations it implements in
  ``contract_operations``. A strategy calls :func:`require_capabilities`
  before it takes any lock or causes any side effect: the whole set it needs
  is compared with that declaration, and anything missing is refused by name.
  Having a method, an attribute or a matching structure is not a
  declaration. The declaration is read from the class dictionaries along the
  backend's MRO, never through attribute lookup, so a mock, a duck-typed
  object, an instance attribute, a metaclass or ``__getattr__`` declares
  nothing.

* **X2: exact identities only.** An image is ``repository@sha256:<digest>``,
  a secret is one pinned version, and a revision or a job execution is named
  by its exact id. These value types refuse a tag, ``latest`` or ``current``
  when they are constructed, so a provider call that takes them cannot be
  handed one.

The value types the revision and job operations exchange live here too
(#4412 L3): :class:`Revision`, :class:`QuiesceRecord`, :class:`JobOutcome`,
and the submit-intent port :class:`SubmitIntentRecorder` with its
:class:`SubmitIntent` and :class:`JobSubmitError` (au-4412-1 C4).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum
from typing import Any, FrozenSet, Iterable, List, Mapping, Optional, Protocol, Sequence, Tuple

from .models import DeployManagerError

#: The class attribute a backend declares its operations in.
DECLARATION_ATTRIBUTE = "contract_operations"


class ContractOperation(Enum):
    """One release-contract operation a backend can declare.

    The value is the name of the method a declaring backend implements the
    operation with.
    """

    # The original DeployProvider surface.
    DEPLOY = "deploy"
    GET_STATUS = "get_status"
    TEARDOWN = "teardown"
    GET_LOGS = "get_logs"
    LIST_DEPLOYMENTS = "list_deployments"
    HEALTH_CHECK = "health_check"
    # Image registry and secret store. A backend that declares PUSH_IMAGE
    # implements :class:`~.registry.ImageRegistry`: its push, and the read
    # of the digest the registry reports, which every release image is
    # pinned through. RESOLVE_SECRET and SYNC_SECRETS are the two halves of
    # :class:`~.secrets.SecretStore`; a store may resolve without syncing.
    PUSH_IMAGE = "push_image"
    SYNC_SECRETS = "sync_secrets"
    RESOLVE_SECRET = "resolve_secret"
    # One-shot jobs. FIND_JOB_EXECUTIONS is the recovery read: the
    # executions a release submitted, found by the release id they carry
    # (au-4412-1 C4).
    RUN_JOB = "run_job"
    JOB_OUTCOME = "job_outcome"
    FIND_JOB_EXECUTIONS = "find_job_executions"
    # The read-only half of RUN_JOB: every check run_job makes before it
    # records an intent, with nothing recorded or submitted. A release
    # calls it before it quiesces, so a misconfigured job refuses while
    # the app still serves (#4412 L5).
    CHECK_JOB = "check_job"
    # Where a job's execution logs are (#4549, rv-4549-1). Optional: a
    # release records the locator when its backend declares this, and says
    # it has none when it does not; it never guesses.
    JOB_LOG_LOCATOR = "job_log_locator"
    # Revision operations.
    CREATE_REVISION = "create_revision"
    LIST_REVISIONS = "list_revisions"
    REVISION_URL = "revision_url"
    PROMOTE = "promote"
    DEACTIVATE = "deactivate"
    ROLLBACK = "rollback"
    QUIESCE = "quiesce"


#: The six operations of the original ``DeployProvider`` surface.
SERVICE_OPERATIONS: FrozenSet[ContractOperation] = frozenset(
    {
        ContractOperation.DEPLOY,
        ContractOperation.GET_STATUS,
        ContractOperation.TEARDOWN,
        ContractOperation.GET_LOGS,
        ContractOperation.LIST_DEPLOYMENTS,
        ContractOperation.HEALTH_CHECK,
    }
)


class CapabilityDeclarationError(DeployManagerError):
    """A backend's declaration is malformed, or claims a method it lacks."""


class MissingCapabilityError(DeployManagerError):
    """A strategy needs operations that a backend does not declare."""

    def __init__(
        self, backend: str, needed_by: str, missing: Tuple[ContractOperation, ...]
    ) -> None:
        self.backend = backend
        self.needed_by = needed_by
        self.missing = missing
        names = ", ".join(operation.value for operation in missing)
        super().__init__(f"{needed_by} refused: {backend} does not declare {names}")

    def __reduce__(self) -> Tuple[Any, ...]:
        return (type(self), (self.backend, self.needed_by, self.missing), self.__dict__)


# The real MRO and namespace of a class, read through ``type``'s own slots.
# A metaclass can shadow ``__mro__`` or ``__dict__`` with a descriptor of its
# own, so neither ``cls.__mro__`` nor ``vars(cls)`` is trusted here.
_TYPE_MRO = type.__dict__["__mro__"]
_TYPE_NAMESPACE = type.__dict__["__dict__"]
_TYPE_QUALNAME = type.__dict__["__qualname__"]
_TYPE_BASES = type.__dict__["__bases__"]


def _backend_class(backend: Any) -> type:
    # ``isinstance(backend, type)`` would read ``backend.__class__``, which an
    # instance (or a mock) can answer however it likes; ``type()`` cannot lie.
    return backend if issubclass(type(backend), type) else type(backend)


def _class_name(cls: type) -> str:
    return _TYPE_QUALNAME.__get__(cls)


def _class_lookup(cls: type, name: str) -> Tuple[bool, Any]:
    """Find ``name`` in the class dictionaries along ``cls``'s real MRO.

    Only the classes themselves are searched: never an instance, a metaclass
    or ``__getattr__``.
    """
    for klass in _TYPE_MRO.__get__(cls):
        namespace: Mapping[str, Any] = _TYPE_NAMESPACE.__get__(klass)
        if name in namespace:
            return True, namespace[name]
    return False, None


def _foreign_types(items: Iterable[Any]) -> list[str]:
    """Name the types of ``items`` that are not exactly :class:`ContractOperation`."""
    return sorted(
        {_class_name(type(item)) for item in items if type(item) is not ContractOperation}
    )


def _implements(cls: type, method: str) -> bool:
    found, attribute = _class_lookup(cls, method)
    if not found:
        return False
    if isinstance(attribute, (staticmethod, classmethod)):
        attribute = attribute.__func__
    return callable(attribute) and not getattr(attribute, "__isabstractmethod__", False)


def declared_capabilities(backend: Any) -> FrozenSet[ContractOperation]:
    """Return the release-contract operations ``backend`` declares.

    ``backend`` is a backend class or an instance of one. The declaration is
    the nearest ``contract_operations`` entry in the class dictionaries of
    its MRO; a class that has none declares nothing. Which methods the class
    defines never adds to it.

    Raises:
        CapabilityDeclarationError: the declaration is not exactly a
            ``frozenset`` of :class:`ContractOperation` members (a subclass or
            a look-alike is refused), or names an operation whose method the
            class does not implement concretely. An invalid declaration
            refuses every requirement, not only the operations it misstates.
    """
    cls = _backend_class(backend)
    found, declared = _class_lookup(cls, DECLARATION_ATTRIBUTE)
    if not found:
        return frozenset()
    # Exact types, not isinstance: a frozenset subclass can override its
    # iteration and a look-alike element can answer ``__class__`` and ``==``
    # however it likes.
    where = f"{_class_name(cls)}.{DECLARATION_ATTRIBUTE}"
    if type(declared) is not frozenset:
        raise CapabilityDeclarationError(
            f"{where} must be a frozenset of ContractOperation, "
            f"not a {_class_name(type(declared))}"
        )
    strays = _foreign_types(declared)
    if strays:
        raise CapabilityDeclarationError(
            f"{where} must be a frozenset of ContractOperation, "
            f"but holds {', '.join(strays)}"
        )
    unimplemented = sorted(
        operation.value for operation in declared if not _implements(cls, operation.value)
    )
    if unimplemented:
        raise CapabilityDeclarationError(
            f"{_class_name(cls)} declares operations it does not implement: "
            f"{', '.join(unimplemented)}"
        )
    return declared


def require_capabilities(
    backend: Any, required: Iterable[ContractOperation], *, needed_by: str
) -> None:
    """Refuse by name unless ``backend`` declares every operation in ``required``.

    A strategy calls this with the whole set it needs before it takes any
    lock or causes any side effect. ``needed_by`` names the strategy or
    operation asking, and leads the refusal message.

    Raises:
        MissingCapabilityError: one or more operations are not declared; its
            ``missing`` lists all of them, sorted by name.
        CapabilityDeclarationError: the backend's declaration is invalid.
        TypeError: ``required`` holds something other than a
            :class:`ContractOperation`, or ``needed_by`` is empty.
    """
    if not isinstance(needed_by, str) or not needed_by.strip():
        raise TypeError("needed_by must name the strategy that needs the operations")
    needed = frozenset(required)
    stray = _foreign_types(needed)
    if stray:
        raise TypeError(
            f"required operations must be ContractOperation members, not {', '.join(stray)}"
        )
    missing = tuple(
        sorted(needed - declared_capabilities(backend), key=lambda operation: operation.value)
    )
    if missing:
        raise MissingCapabilityError(_class_name(_backend_class(backend)), needed_by, missing)


# ---------------------------------------------------------------------------
# Exact identities (X2)
# ---------------------------------------------------------------------------


_MOVING_ALIASES = frozenset({"latest", "current"})


class InexactIdentityError(DeployManagerError, ValueError):
    """A value that does not name exactly one object.

    A tag, a moving alias such as ``latest`` or ``current``, or a malformed
    id. Raised when an identity type is constructed, before it can reach a
    provider.
    """


class _ExactIdentity:
    """Base of the identity types below; their validation is final.

    A subclass could override ``__post_init__`` (or any check it relies on)
    and so hold a tag, which is why subclassing an identity type is refused.
    This stops a lenient subclass written by mistake. Like the frozen
    dataclass itself, it cannot stop code set on defeating it (a mixin whose
    ``__init_subclass__`` skips ``super()``, or ``object.__setattr__``); a
    consumer that must be certain checks ``type(value) is <IdentityType>``.
    """

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        if _TYPE_BASES.__get__(cls) != (_ExactIdentity,):
            raise TypeError(f"{_class_name(cls)}: a release identity type cannot be subclassed")


def _text(kind: str, value: object) -> str:
    # Exactly ``str``: a subclass could override ``strip`` or ``startswith``
    # and slip an alias past the checks below.
    if type(value) is not str:
        raise TypeError(f"{kind} must be a str, not {_class_name(type(value))}")
    return value


def _refuse_alias(kind: str, value: str) -> None:
    if value.strip().lower() in _MOVING_ALIASES:
        raise InexactIdentityError(
            f"{kind} {value!r} is a moving alias; a release names one exact object"
        )


_SHA256_DIGEST = re.compile(r"sha256:[0-9a-f]{64}")
_REGISTRY_HOST = re.compile(
    r"[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?"
    r"(?:\.[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?)*"
    r"(?::[0-9]+)?"
)
_REPOSITORY_COMPONENT = re.compile(r"[a-z0-9]+(?:(?:[._]|__|-+)[a-z0-9]+)*")
_MAX_REPOSITORY_LENGTH = 255
_DIGEST_FORM = "repository@sha256:<64 lowercase hex>"


def _image_tag(repository: str) -> Optional[str]:
    """Return the tag a repository string carries, if it carries one.

    A tag follows the last ``:`` of the last path component; a ``:`` in an
    earlier component is a registry port.
    """
    last = repository.rsplit("/", 1)[-1]
    if ":" in last:
        return last.split(":", 1)[1]
    return None


def _invalid_repository(repository: str) -> InexactIdentityError:
    return InexactIdentityError(f"image repository {repository!r} is not a valid repository name")


def _check_repository(repository: str) -> None:
    if "@" in repository:
        raise _invalid_repository(repository)
    tag = _image_tag(repository)
    if tag is not None:
        raise InexactIdentityError(
            f"image {repository!r} names the tag {tag!r}; a release image is "
            f"named by digest alone, {_DIGEST_FORM}"
        )
    components = repository.split("/")
    first = components[0]
    if len(components) > 1 and ("." in first or ":" in first or first == "localhost"):
        valid = _REGISTRY_HOST.fullmatch(first) is not None
        components = components[1:]
    else:
        valid = True
    if (
        not valid
        or not 0 < len(repository) <= _MAX_REPOSITORY_LENGTH
        or not all(_REPOSITORY_COMPONENT.fullmatch(component) for component in components)
    ):
        raise _invalid_repository(repository)


@dataclass(frozen=True)
class ImageDigestRef(_ExactIdentity):
    """An image named by its content digest: ``repository@sha256:<64 hex>``.

    A tag is refused, ``latest`` and ``current`` included: a tag can be moved
    to other content between a release and its rollback; a digest cannot.
    """

    repository: str
    digest: str

    def __post_init__(self) -> None:
        _check_repository(_text("image repository", self.repository))
        digest = _text("image digest", self.digest)
        if _SHA256_DIGEST.fullmatch(digest) is None:
            raise InexactIdentityError(
                f"image digest {digest!r} is not sha256:<64 lowercase hex>; "
                f"a release image is {_DIGEST_FORM}"
            )

    @classmethod
    def parse(cls, reference: str) -> "ImageDigestRef":
        """Build from ``repository@sha256:<digest>``, refusing any other form."""
        repository, at, digest = _text("image reference", reference).partition("@")
        if not at:
            _check_repository(repository)
            raise InexactIdentityError(
                f"image {reference!r} names no digest; a release image is {_DIGEST_FORM}"
            )
        return cls(repository, digest)

    @property
    def registry(self) -> str:
        """The registry host the image lives in (``gcr.io``, ``x.azurecr.io``)."""
        return self.repository.split("/", 1)[0]

    def __str__(self) -> str:
        return f"{self.repository}@{self.digest}"


def require_image_repository(repository: object) -> str:
    """Return ``repository`` if it is a pushable registry repository.

    It must be a valid repository name with no tag or digest, and its first
    component must be a registry host: a push needs to know which registry
    it goes to, and a bare ``kestrel`` would mean Docker Hub.

    Raises:
        InexactIdentityError: ``repository`` carries a tag or digest, is not
            a valid repository name, or names no registry host.
        TypeError: ``repository`` is not a ``str``.
    """
    text = _text("image repository", repository)
    _check_repository(text)
    first, slash, _ = text.partition("/")
    if not slash or not ("." in first or ":" in first or first == "localhost"):
        raise InexactIdentityError(
            f"image repository {text!r} names no registry host; a release image is "
            "pushed to <registry-host>/<path>"
        )
    return text


# A Docker tag: 1-128 characters, word characters, dots and dashes, not
# starting with a dot or a dash.
_RELEASE_TAG = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}")


def require_release_tag(tag: object) -> str:
    """Return ``tag`` if it can name one release build (au-4412-1 C1).

    A release pushes its image under a concrete tag and then pins the digest
    the registry reports for it, so the tag is only how that one push is
    found. ``latest``, ``current`` and an empty tag are refused for every
    provider: they name whatever was pushed last, not this release.

    Raises:
        InexactIdentityError: the tag is empty, a moving alias, or not a
            valid Docker tag.
        TypeError: ``tag`` is not a ``str``.
    """
    text = _text("image tag", tag)
    _refuse_alias("image tag", text)
    if _RELEASE_TAG.fullmatch(text) is None:
        raise InexactIdentityError(
            f"image tag {text!r} is not a concrete release tag; pass one such as "
            "v1.2.3 or dev-abc1234 (latest and current are refused)"
        )
    return text


def require_image_digest(image: object) -> ImageDigestRef:
    """Return ``image`` if it is exactly an :class:`ImageDigestRef`.

    The provider boundary takes a digest-pinned image only; a string, even
    one that reads ``repo@sha256:...``, is refused, so a tag cannot reach a
    provider call through it (X2).
    """
    if type(image) is not ImageDigestRef:
        raise TypeError(
            f"image must be an ImageDigestRef ({_DIGEST_FORM}), "
            f"not {_class_name(type(image))}"
        )
    return image


class SecretStoreKind(Enum):
    """The secret store a reference belongs to; each pins versions its own way."""

    #: Google Secret Manager: a version is a positive integer.
    SECRET_MANAGER = "secret_manager"
    #: Azure Key Vault: a version is a 32-character lowercase hex id.
    KEY_VAULT = "key_vault"


_SECRET_RULES: dict[SecretStoreKind, Tuple[re.Pattern[str], re.Pattern[str], str]] = {
    SecretStoreKind.SECRET_MANAGER: (
        re.compile(r"[A-Za-z0-9_-]{1,255}"),
        re.compile(r"[1-9][0-9]*"),
        "a positive integer without leading zeros",
    ),
    SecretStoreKind.KEY_VAULT: (
        re.compile(r"[0-9A-Za-z-]{1,127}"),
        re.compile(r"[0-9a-f]{32}"),
        "32 lowercase hex characters",
    ),
}


@dataclass(frozen=True)
class VersionedSecretRef(_ExactIdentity):
    """One pinned version of one secret in one kind of store.

    The version must be the store's exact version id. ``latest``, ``current``
    and any other alias are refused: an alias can resolve to different values
    for two instances of the same revision.
    """

    store: SecretStoreKind
    name: str
    version: str

    def __post_init__(self) -> None:
        if type(self.store) is not SecretStoreKind:
            raise TypeError(
                f"secret store must be a SecretStoreKind, not {_class_name(type(self.store))}"
            )
        name = _text("secret name", self.name)
        version = _text("secret version", self.version)
        name_rule, version_rule, version_form = _SECRET_RULES[self.store]
        if name_rule.fullmatch(name) is None:
            raise InexactIdentityError(
                f"secret name {name!r} is not a valid {self.store.value} secret name"
            )
        _refuse_alias(f"secret {name!r} version", version)
        if version_rule.fullmatch(version) is None:
            raise InexactIdentityError(
                f"secret {name!r} version {version!r} is not a pinned "
                f"{self.store.value} version ({version_form})"
            )


def require_secret_refs(
    refs: object, store: SecretStoreKind
) -> Mapping[str, VersionedSecretRef]:
    """Return ``refs`` if it maps names to pinned refs in ``store`` only.

    A provider's deploy call takes secret references, never values
    (rv-4412-1 item 2). Anything else in the mapping, a value or a
    reference string included, is refused before the provider is called.

    Raises:
        TypeError: ``refs`` is not a mapping of ``str`` to exactly
            :class:`VersionedSecretRef`.
        InexactIdentityError: a reference belongs to another kind of store.
    """
    if not isinstance(refs, Mapping):
        raise TypeError(f"secret refs must be a mapping, not {_class_name(type(refs))}")
    checked: dict[str, VersionedSecretRef] = {}
    for key, ref in refs.items():
        _text("secret ref key", key)
        if type(ref) is not VersionedSecretRef:
            # The type alone is named: the value may be the secret itself.
            raise TypeError(
                f"secret {key!r} must be a VersionedSecretRef, not "
                f"{_class_name(type(ref))}; a deploy takes references, never values"
            )
        if ref.store is not store:
            raise InexactIdentityError(
                f"secret {key!r} is a {ref.store.value} reference; this backend "
                f"resolves {store.value} references only"
            )
        checked[key] = ref
    return checked


_PARENT_NAME = re.compile(r"[a-z](?:[a-z0-9-]{0,61}[a-z0-9])?")
_CHILD_NAME = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,251}[a-z0-9])?")


def _check_child_id(kind: str, parent_kind: str, parent: object, name: object) -> None:
    """Refuse a value that cannot be the exact id of a child of ``parent``.

    Both declared backends name a revision under its service and a job
    execution under its job (Cloud Run ``<service>-00001-abc`` and
    ``<job>-abc12``; Container Apps ``<app>--suffix`` and ``<job>-suffix``),
    so an id without that prefix is a tag or an alias, never an exact id.
    The prefix is necessary, not sufficient: it does not prove which parent
    a backend will resolve the id under.
    """
    parent = _text(f"{parent_kind} name", parent)
    name = _text(f"{kind} id", name)
    if _PARENT_NAME.fullmatch(parent) is None:
        raise InexactIdentityError(f"{parent_kind} name {parent!r} is not a valid name")
    _refuse_alias(kind, name)
    prefix = f"{parent}-"
    if not name.startswith(prefix) or _CHILD_NAME.fullmatch(name) is None:
        raise InexactIdentityError(
            f"{kind} {name!r} is not an exact {kind} id of {parent_kind} {parent!r}: "
            f"an exact id starts with {prefix!r}; a tag or alias is refused"
        )


@dataclass(frozen=True)
class RevisionId(_ExactIdentity):
    """The exact id of one revision of one service."""

    service: str
    name: str

    def __post_init__(self) -> None:
        _check_child_id("revision", "service", self.service, self.name)

    def __str__(self) -> str:
        return self.name


@dataclass(frozen=True)
class JobExecutionId(_ExactIdentity):
    """The exact id of one execution of one job."""

    job: str
    name: str

    def __post_init__(self) -> None:
        _check_child_id("job execution", "job", self.job, self.name)

    def __str__(self) -> str:
        return self.name


# ---------------------------------------------------------------------------
# Revision and job operations (#4412 L3, rv-4412-1 items 3 and 4)
# ---------------------------------------------------------------------------


# A revision suffix: the part of a revision name a release chooses, so the
# revision it creates is named before it exists and can be read back by that
# exact id when the outcome of the create is unknown (X3). The grammar is the
# intersection of what Cloud Run and Container Apps accept.
_REVISION_SUFFIX = re.compile(r"[a-z](?:[a-z0-9-]{0,62}[a-z0-9])?")


def require_revision_suffix(suffix: object) -> str:
    """Return ``suffix`` if it can name one revision of a release.

    Lowercase letters, digits and single hyphens, starting with a letter,
    ending with a letter or digit, at most 64 characters. ``latest`` and
    ``current`` are refused.

    Raises:
        InexactIdentityError: the suffix is an alias or outside the grammar.
        TypeError: ``suffix`` is not a ``str``.
    """
    text = _text("revision suffix", suffix)
    _refuse_alias("revision suffix", text)
    if _REVISION_SUFFIX.fullmatch(text) is None or "--" in text:
        raise InexactIdentityError(
            f"revision suffix {text!r} is not a valid suffix: lowercase letters, digits "
            "and single hyphens, starting with a letter, at most 64 characters"
        )
    return text


@dataclass(frozen=True)
class Revision:
    """One revision of a service, as the backend reports it now.

    ``image`` is the digest-pinned image the revision runs, or ``None`` when
    it does not run exactly one digest-pinned image (a revision deployed by
    tag before #4412 L2, for example). Such a revision can be listed and
    quiesced, but never rolled back to: a rollback re-promotes recorded
    bytes (X2).

    ``traffic`` is the percentage of the service's traffic the revision
    serves. ``active`` is ``True`` unless the backend reported the revision
    inactive: an unreported state is never read as inactive. ``replicas``
    is ``None`` when the backend did not report a count, which is never read
    as zero. ``ready`` means the backend reports the revision active,
    provisioned and running without failure. ``holding`` marks the
    backend's own holding revision, which answers requests while the
    service is quiesced and never runs the application.
    """

    id: RevisionId
    image: Optional[ImageDigestRef]
    traffic: int
    active: bool
    replicas: Optional[int]
    ready: bool
    holding: bool


@dataclass(frozen=True)
class QuiesceRecord:
    """What ``quiesce`` did, returned only once drained was read back.

    ``holding`` serves the service's traffic while it is quiesced.
    ``quiesced`` lists the revisions it deactivated. ``prior_traffic`` is
    the application revisions' traffic split before it ran, by exact
    revision id: reversing a quiesce is a ``rollback`` to one of those
    revisions. A holding revision is never in it, so it is empty when the
    traffic was already held, as when a quiesce that failed part-way is run
    again: the split to restore is then the ``QuiesceError.prior_traffic``
    of the attempt that moved it, or the caller's own snapshot.
    """

    holding: RevisionId
    quiesced: Tuple[RevisionId, ...]
    prior_traffic: Tuple[Tuple[RevisionId, int], ...]


class QuiesceError(DeployManagerError):
    """``quiesce`` failed after it read the traffic split it was to move.

    Traffic may have moved to ``holding`` and revisions may have been
    deactivated before the failure. ``prior_traffic`` is the application
    revisions' split as it read before changing anything, which is what a
    ``rollback`` restores.
    """

    def __init__(
        self,
        message: str,
        *,
        holding: RevisionId,
        prior_traffic: Tuple[Tuple[RevisionId, int], ...],
    ) -> None:
        self.holding = holding
        self.prior_traffic = prior_traffic
        super().__init__(message)

    def __reduce__(self) -> Tuple[Any, ...]:
        return (_rebuild_quiesce_error, (str(self), self.holding, self.prior_traffic), self.__dict__)


def _rebuild_quiesce_error(
    message: str, holding: RevisionId, prior_traffic: Tuple[Tuple[RevisionId, int], ...]
) -> QuiesceError:
    return QuiesceError(message, holding=holding, prior_traffic=prior_traffic)


def drain_shortfalls(holding: RevisionId, revisions: Sequence[Revision]) -> List[str]:
    """Why a service is not drained onto ``holding``; empty when it is.

    Drained is the outcome ``quiesce`` is defined by (rv-4412-1 item 4):
    ``holding`` is listed, ready and carries 100% of the traffic, and every
    other revision is inactive, reports zero replicas and carries none. A
    replica count the backend did not report (``None``) is not zero.
    """
    reasons = []
    for revision in revisions:
        if revision.id == holding:
            if revision.traffic != 100 or not revision.ready:
                reasons.append(
                    f"{revision.id} carries {revision.traffic}% of the traffic "
                    f"(needs 100%), ready={revision.ready}"
                )
            continue
        if revision.active or revision.replicas != 0 or revision.traffic:
            reasons.append(
                f"{revision.id} active={revision.active} replicas={revision.replicas} "
                f"traffic={revision.traffic}%"
            )
    if not any(revision.id == holding for revision in revisions):
        reasons.append(f"{holding} is not listed")
    return reasons


class JobOutcome(Enum):
    """The outcome of one job execution, read back by its exact id.

    Only ``SUCCEEDED`` is success. ``UNKNOWN`` covers a state the backend
    did not report, reported ambiguously, or an execution it cannot find
    (yet): it is never success, and it is not terminal, so a waiting caller
    keeps reading until its own deadline and then treats it as failure (X3).
    """

    SUCCEEDED = "succeeded"
    FAILED = "failed"
    TIMED_OUT = "timed_out"
    CANCELLED = "cancelled"
    RUNNING = "running"
    UNKNOWN = "unknown"

    @property
    def is_terminal(self) -> bool:
        """Whether the execution has finished, one way or another."""
        return self in _TERMINAL_OUTCOMES

    @property
    def succeeded(self) -> bool:
        """Whether this outcome passes a gate: ``SUCCEEDED`` and nothing else."""
        return self is JobOutcome.SUCCEEDED


_TERMINAL_OUTCOMES = frozenset(
    {JobOutcome.SUCCEEDED, JobOutcome.FAILED, JobOutcome.TIMED_OUT, JobOutcome.CANCELLED}
)


class LogSystem(Enum):
    """Where a job's logs go, as its backend reads it (#4549)."""

    #: An Azure Log Analytics workspace, read with a KQL query.
    AZURE_LOG_ANALYTICS = "azure_log_analytics"
    #: The platform keeps no logs; only a live stream shows them.
    NOT_STORED = "not_stored"
    #: The logs go somewhere the backend cannot name (``note`` says why).
    UNKNOWN = "unknown"


#: The text a locator's query names the execution by; ``for_execution``
#: replaces it with the execution's exact id.
LOG_QUERY_EXECUTION = "{execution}"

_LOCATOR_FIELDS = frozenset({"job", "system", "note", "workspace", "query"})


@dataclass(frozen=True)
class JobLogLocator:
    """Where one job's execution logs are, as its backend declares it (#4549).

    A release reads it before it quiesces and records it before the submit
    intent, so a release that ends in ``failed_hold`` still says where to
    look (rv-4549-1). It names a place and never holds a credential or a
    log line.

    ``note`` says in plain words where the logs are, or why no place can be
    named. ``workspace`` and ``query`` are set for ``AZURE_LOG_ANALYTICS``
    only. ``query`` names the execution as :data:`LOG_QUERY_EXECUTION`:
    :meth:`for_execution` fills it, for the id ``run_job`` returned or one
    ``find_job_executions`` found.
    """

    job: str
    system: LogSystem
    note: str
    workspace: Optional[str] = None
    query: Optional[str] = None

    def __post_init__(self) -> None:
        job = _text("job name", self.job)
        if _PARENT_NAME.fullmatch(job) is None:
            raise InexactIdentityError(f"job name {job!r} is not a valid name")
        if type(self.system) is not LogSystem:
            raise TypeError("JobLogLocator.system must be a LogSystem")
        if type(self.note) is not str or not self.note.strip():
            raise TypeError("JobLogLocator.note must be a non-empty str")
        queried = self.system is LogSystem.AZURE_LOG_ANALYTICS
        for name in ("workspace", "query"):
            value = getattr(self, name)
            if queried and (type(value) is not str or not value.strip()):
                raise TypeError(f"a {self.system.value} locator needs a {name}")
            if not queried and value is not None:
                raise TypeError(f"a {self.system.value} locator has no {name}")
        if queried and self.query.count(LOG_QUERY_EXECUTION) == 0:
            raise TypeError(f"the query must name the execution as {LOG_QUERY_EXECUTION}")

    def for_execution(self, execution: JobExecutionId) -> dict[str, Optional[str]]:
        """This locator for one execution of its job: the query names it exactly."""
        if type(execution) is not JobExecutionId:
            raise TypeError("execution must be a JobExecutionId")
        if execution.job != self.job:
            raise DeployManagerError(
                f"execution {execution} is of job {execution.job}, not {self.job}"
            )
        filled = self.to_dict()
        filled["execution"] = execution.name
        if self.query is not None:
            filled["query"] = self.query.replace(LOG_QUERY_EXECUTION, execution.name)
        return filled

    def to_dict(self) -> dict[str, Optional[str]]:
        return {
            "job": self.job,
            "system": self.system.value,
            "note": self.note,
            "workspace": self.workspace,
            "query": self.query,
        }

    @classmethod
    def from_dict(cls, value: Any) -> "JobLogLocator":
        """A locator as ``to_dict`` wrote it; anything else is refused."""
        if not isinstance(value, Mapping) or set(value) != _LOCATOR_FIELDS:
            raise TypeError(f"a job log locator has exactly the fields {sorted(_LOCATOR_FIELDS)}")
        try:
            system = LogSystem(value["system"])
        except ValueError as error:
            raise TypeError(f"unknown log system {value['system']!r}") from error
        return cls(
            job=value["job"],
            system=system,
            note=value["note"],
            workspace=value["workspace"],
            query=value["query"],
        )

# A release id travels with a job execution as its label, so it must be a
# plain token every backend can carry in an environment value or a label.
_RELEASE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")


def require_release_id(release_id: object) -> str:
    """Return ``release_id`` if it can label a job execution.

    1-128 characters: letters, digits, ``.``, ``_`` and ``-``, starting with
    a letter or digit.

    Raises:
        InexactIdentityError: the id is outside that grammar.
        TypeError: ``release_id`` is not a ``str``.
    """
    text = _text("release id", release_id)
    if _RELEASE_ID.fullmatch(text) is None:
        raise InexactIdentityError(
            f"release id {text!r} is not a release id: 1-128 letters, digits, '.', '_' "
            "or '-', starting with a letter or digit"
        )
    return text


@dataclass(frozen=True)
class SubmitIntent:
    """A release's intent to submit one job, recorded before the submit (C4).

    A crash can fall between a submit and the recording of the execution id
    the backend assigns. The intent, recorded first, is what tells recovery
    that the job may have run: an intent with no execution id is treated as
    *at or after* submission, so the release goes to ``failed_hold`` and the
    job is never submitted a second time.
    """

    release_id: str
    job: str

    def __post_init__(self) -> None:
        require_release_id(self.release_id)
        require_job_name(self.job)


def require_job_name(job: object) -> str:
    """Return ``job`` if it can name a job: lowercase, starting with a letter.

    Raises:
        InexactIdentityError: the name is outside that grammar.
        TypeError: ``job`` is not a ``str``.
    """
    text = _text("job name", job)
    if _PARENT_NAME.fullmatch(text) is None:
        raise InexactIdentityError(f"job name {text!r} is not a valid name")
    return text


class SubmitIntentRecorder(Protocol):
    """Where a release durably records a submit intent (au-4412-1 C4).

    ``run_job`` awaits :meth:`record_submit_intent` before it submits, and
    submits nothing when it raises. The implementation must return only once
    the intent is durable. Whether a write that raised landed is the
    recorder's to say; a release that cannot tell treats the intent as
    recorded, which is the safe reading.
    """

    async def record_submit_intent(self, intent: SubmitIntent) -> None: ...


class JobSubmissionPhase(Enum):
    """How far a refused or failed ``run_job`` got."""

    #: Refused before any intent was recorded or submit was sent; nothing ran.
    NOT_SUBMITTED = "not_submitted"
    #: The intent was recorded and the submit was sent, or may have been;
    #: its outcome is unknown. The job may run, and is never resubmitted.
    AT_OR_AFTER_SUBMIT = "at_or_after_submit"


class JobSubmitError(DeployManagerError):
    """``run_job`` did not return an execution id.

    Only ``phase is NOT_SUBMITTED`` proves nothing was submitted. Every
    other way ``run_job`` can end without an id (this error at
    ``AT_OR_AFTER_SUBMIT``, any other exception, cancellation) is at or
    after submission for a release, which then goes to ``failed_hold``.
    """

    def __init__(
        self,
        phase: JobSubmissionPhase,
        message: str,
        intent: Optional[SubmitIntent] = None,
    ) -> None:
        if type(phase) is not JobSubmissionPhase:
            raise TypeError(
                f"phase must be a JobSubmissionPhase, not {_class_name(type(phase))}"
            )
        self.phase = phase
        self.intent = intent
        super().__init__(message)

    def __reduce__(self) -> Tuple[Any, ...]:
        return (type(self), (self.phase, str(self), self.intent), self.__dict__)
