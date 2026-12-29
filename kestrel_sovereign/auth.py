"""Caller context for threading authentication identity into agent operations."""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from enum import Enum
import hashlib
import json
from typing import MutableMapping, Optional

from kestrel_sovereign.security.sovereign_key import (
    normalize_sovereign_api_key,
    sovereign_key_fingerprint,
)
from kestrel_sovereign.turn_scope import turn_scoped


def normalize_api_key(value: Optional[str]) -> Optional[str]:
    """Normalize a configured API credential exactly once for every auth lane."""

    if value is None:
        return None
    value = normalize_sovereign_api_key(value)
    # Callers use ``None`` as the canonical "no credential" state. Returning
    # an empty string here would let a literal Docker env-file value of ``""``
    # compare equal to an empty bearer token after normalization.
    return value or None


class AuthMethod(str, Enum):
    """How the caller authenticated."""
    API_KEY = "api_key"
    JWT = "jwt"
    OAUTH_SESSION = "oauth_session"
    A2A_TRANSPORT = "a2a_transport"
    MCP_TRANSPORT = "mcp_transport"
    MCP_OAUTH = "mcp_oauth"
    BRIDGE_RELAY = "bridge_relay"  # A message a gateway relays for someone else
    INTERNAL = "internal"  # Agent-to-agent or system calls


class CallerRole(str, Enum):
    """Authority level of the caller."""
    SOVEREIGN = "sovereign"      # API key holder — full control
    AUTHENTICATED = "authenticated"  # OAuth/JWT user — may be restricted
    ANONYMOUS = "anonymous"      # No identity resolved


#: Namespace of a delegated operator caller's identity (#4613).
DELEGATED_IDENTITY_PREFIX = "delegated:"

#: The environment variable ``kestrel ask`` reads a delegated operator key from.
#: Only that client reads it; no agent server needs it.
ASK_API_KEY_ENV = "KESTREL_ASK_API_KEY"


def withhold_ask_api_key(environ: MutableMapping[str, str]) -> None:
    """Keep a delegated operator key out of every process ``environ`` starts.

    The key is a ``kestrel ask`` client credential with operator standing
    (#4613). The variable is blanked rather than removed: a server imports
    ``.env`` with ``override=False``, and an absent variable would let that
    import restore it.
    """

    environ[ASK_API_KEY_ENV] = ""


@dataclass(frozen=True)
class CallerContext:
    """Identity and authority of the caller making a request.

    Threaded from auth middleware → endpoint → process_input → command handler.
    """
    role: CallerRole = CallerRole.ANONYMOUS
    auth_method: AuthMethod = AuthMethod.INTERNAL
    identity: Optional[str] = None  # email, "api_key", "delegated:<principal>", or None
    # Present only when the endpoint authenticated an actual sovereign API-key
    # credential. It binds later mutation authority to that entry credential
    # without retaining the secret itself.
    credential_fingerprint: Optional[str] = None
    delegated_api_key: bool = False

    @staticmethod
    def sovereign(
        auth_method: AuthMethod = AuthMethod.API_KEY,
        identity: str = None,
        *,
        credential: str | None = None,
    ) -> "CallerContext":
        return CallerContext(
            role=CallerRole.SOVEREIGN,
            auth_method=auth_method,
            identity=identity or "api_key",
            credential_fingerprint=(
                sovereign_key_fingerprint(credential)
                if credential is not None
                else None
            ),
        )

    @staticmethod
    def authenticated(identity: str, auth_method: AuthMethod = AuthMethod.OAUTH_SESSION) -> "CallerContext":
        return CallerContext(role=CallerRole.AUTHENTICATED, auth_method=auth_method, identity=identity)

    @staticmethod
    def delegated_operator(principal: str, fingerprint: str) -> "CallerContext":
        """Keep operator standing and bind authority to the credential presented.

        The identity carries the ``delegated:`` namespace, which no principal
        name can spell (names are ``[a-z][a-z0-9_-]*``), so a delegated caller
        never shares an identity, or an identity digest, with the Sovereign
        (``"api_key"``) or a transport caller, whatever its principal is named.
        """
        return CallerContext(
            role=CallerRole.SOVEREIGN,
            auth_method=AuthMethod.API_KEY,
            identity=DELEGATED_IDENTITY_PREFIX + principal,
            credential_fingerprint=fingerprint,
            delegated_api_key=True,
        )

    @staticmethod
    def a2a_transport() -> "CallerContext":
        """Transport admission only; never sovereign or task authority."""

        return CallerContext(
            role=CallerRole.AUTHENTICATED,
            auth_method=AuthMethod.A2A_TRANSPORT,
            identity="a2a_transport",
        )

    @staticmethod
    def bridge_relay() -> "CallerContext":
        """The caller of a turn a gateway relays through the bridge.

        The gateway's key proves who carried the message, never who wrote it,
        so the turn gets transport admission only, whatever key the gateway
        presented, the host key included (rv-bridge-authority-1).
        """

        return CallerContext(
            role=CallerRole.AUTHENTICATED,
            auth_method=AuthMethod.BRIDGE_RELAY,
            identity="bridge_relay",
        )

    @staticmethod
    def mcp_transport() -> "CallerContext":
        """Native SDK authentication lane; no operator or OAuth grant authority."""
        return CallerContext(role=CallerRole.AUTHENTICATED,
            auth_method=AuthMethod.MCP_TRANSPORT, identity="mcp_transport")

    @staticmethod
    def anonymous() -> "CallerContext":
        return CallerContext(role=CallerRole.ANONYMOUS, auth_method=AuthMethod.INTERNAL)

    @property
    def is_sovereign(self) -> bool:
        return self.role == CallerRole.SOVEREIGN

    @property
    def has_host_authority(self) -> bool:
        """Whether this caller holds the Sovereign's own authority.

        A delegated operator key acts with the Sovereign's standing in the
        turns it opens on the one agent it is in force on (#4613). Authority
        that reaches past that agent, over the host or other agents, stays
        with the Sovereign's own credentials.
        """
        return self.is_sovereign and not self.delegated_api_key

    @property
    def delegated_principal(self) -> Optional[str]:
        """The record principal a delegated operator key resolved to, else ``None``."""
        if not self.delegated_api_key or self.identity is None:
            return None
        return self.identity.removeprefix(DELEGATED_IDENTITY_PREFIX)


def caller_identity_digest(caller: CallerContext) -> str:
    """Stable attribution across restart, never an authentication credential.

    Equal-looking subjects in different roles or authentication lanes remain
    distinct. Raw operator identities need not become database selectors.
    """
    if type(caller) is not CallerContext:
        raise TypeError('Caller identity requires a native CallerContext')
    value = [caller.role.value, caller.auth_method.value, caller.identity]
    return hashlib.sha256(json.dumps(value, separators=(',', ':')).encode()).hexdigest()


@dataclass
class _CallerContextBinding:
    """Revocable authority shared by every copied task context."""

    caller: Optional[CallerContext]
    active: bool = True


_current_caller_context: ContextVar[Optional[_CallerContextBinding]] = ContextVar(
    "kestrel_current_caller_context",
    default=None,
)


def current_caller_context() -> Optional[CallerContext]:
    """Return the caller while its endpoint-owned scope remains active."""

    binding = _current_caller_context.get()
    if binding is None or not binding.active:
        return None
    return binding.caller


def capture_caller_context_binding() -> Optional[_CallerContextBinding]:
    """Capture the current revocable endpoint binding for a callback task.

    The returned object is deliberately the binding, not merely its immutable
    :class:`CallerContext`.  A persistent transport may execute a turn-owned
    callback on a task whose ContextVar snapshot predates that turn.  Rebinding
    this same object carries the exact caller while it remains owned by the
    endpoint, and observes revocation as soon as the endpoint scope exits.
    """

    binding = _current_caller_context.get()
    if binding is None or not binding.active:
        return None
    return binding


@contextmanager
def caller_context_lifetime(caller: Optional[CallerContext]):
    """Own one revocable caller binding without implicitly publishing it.

    Async-generator endpoints need a binding whose lifetime spans every
    ``anext`` call, while publishing it only while their own generator body is
    running.  Callback closures can capture the yielded binding and explicitly
    re-present it on foreign transport tasks.  Exiting this lifetime revokes all
    copied/re-presented views at once.
    """

    if caller is not None and not isinstance(caller, CallerContext):
        raise TypeError("caller context must be endpoint-owned CallerContext")
    binding = _CallerContextBinding(caller=caller)
    try:
        yield binding
    finally:
        binding.active = False


@contextmanager
def caller_context_binding_scope(
    binding: Optional[_CallerContextBinding],
):
    """Re-present an existing revocable binding in the current task.

    ``None`` explicitly clears any ambient caller.  This scope never extends a
    binding's lifetime and never reactivates an expired binding; the owner from
    :func:`caller_context_lifetime` remains the sole revocation authority.
    """

    if binding is not None and not isinstance(binding, _CallerContextBinding):
        raise TypeError("caller binding must come from caller_context_lifetime")
    token = _current_caller_context.set(binding)
    try:
        yield current_caller_context()
    finally:
        _current_caller_context.reset(token)


# A turn's caller authority follows its tools onto foreign tasks as the
# revocable binding object, never as a copied CallerContext value: the endpoint
# that owns the lifetime can still revoke it mid-turn, and an executor built
# without a caller explicitly clears whatever the foreign task inherited.
turn_scoped(
    "caller_context",
    variables=(_current_caller_context,),
    capture=lambda _agent: capture_caller_context_binding(),
    bind=caller_context_binding_scope,
)


@dataclass(frozen=True)
class _TypedCommand:
    caller: Optional[CallerContext]


_typed_command: ContextVar[Optional[_TypedCommand]] = ContextVar(
    "kestrel_typed_command_caller", default=None,
)


@contextmanager
def typed_command_scope(caller: Optional[CallerContext]):
    """Bind the caller who typed the ``!`` command now being executed.

    Only ``CommandHandler.handle`` binds this, around the one command it is
    executing. It is not the turn's caller: a model tool call inherits the
    turn's caller, so a decision only a person may make (approving or denying
    a pending request) reads this instead, together with
    :func:`~kestrel_sovereign.llm.provider_policy.is_command_authored` for the
    tool itself (rv-security-routes-3). It is deliberately not turn-scoped, so
    a task re-presenting a turn's context does not carry it.
    """
    if caller is not None and not isinstance(caller, CallerContext):
        raise TypeError("typed command caller must be a CallerContext")
    token = _typed_command.set(_TypedCommand(caller))
    try:
        yield
    finally:
        _typed_command.reset(token)


def typed_command_caller() -> Optional[CallerContext]:
    """The caller :func:`typed_command_scope` bound, or ``None``."""
    bound = _typed_command.get()
    return bound.caller if bound is not None else None


@contextmanager
def caller_context_scope(caller: Optional[CallerContext]):
    """Bind one endpoint-owned caller, explicitly clearing absent authority.

    Signal-dispatch tasks may be created during an authenticated turn and thus
    inherit its Python context. Setting ``None`` is intentional: an unattended
    wake must not inherit sovereign authority from the task that enqueued it.
    """

    with caller_context_lifetime(caller) as binding:
        with caller_context_binding_scope(binding):
            yield caller
