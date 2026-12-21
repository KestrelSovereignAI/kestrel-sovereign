"""Canonical command policy for readiness and authority gates."""

from dataclasses import dataclass
from types import MappingProxyType
from typing import Final, Mapping


@dataclass(frozen=True, slots=True)
class RecoveryCommandRule:
    """Readiness and authority policy for one non-cognitive command."""

    requires_sovereign: bool = False
    allowed_in_safe_mode: bool = False
    # A pure read of agent state, answered without queueing behind an
    # in-flight turn (#2658): an operator needs it most while a turn is stuck.
    # Its handler must not touch turn, conversation or governance state, and
    # the turn entry points skip every pre-turn step that does for it.
    bypasses_turn_queue: bool = False


# Keeping routing and authority in one immutable mapping prevents a one-shot
# iterable from producing different answers when separate gates inspect it.
RECOVERY_COMMAND_POLICY: Final[Mapping[str, RecoveryCommandRule]] = MappingProxyType(
    {
        "!verify-constitution": RecoveryCommandRule(allowed_in_safe_mode=True),
        "!status": RecoveryCommandRule(
            allowed_in_safe_mode=True,
            bypasses_turn_queue=True,
        ),
        "!help": RecoveryCommandRule(
            allowed_in_safe_mode=True,
            bypasses_turn_queue=True,
        ),
        "!safe-mode": RecoveryCommandRule(
            requires_sovereign=True,
            allowed_in_safe_mode=True,
        ),
        "!reanchor-constitution": RecoveryCommandRule(
            requires_sovereign=True,
            allowed_in_safe_mode=True,
        ),
        "!reanchor-doctrine": RecoveryCommandRule(
            requires_sovereign=True,
            allowed_in_safe_mode=True,
        ),
        "!get-privacy-mode": RecoveryCommandRule(),
        "!privacy-status": RecoveryCommandRule(),
        "!bootstrap-status": RecoveryCommandRule(),
    }
)

RECOVERY_COMMANDS: Final[frozenset[str]] = frozenset(RECOVERY_COMMAND_POLICY)
SAFE_MODE_COMMANDS: Final[frozenset[str]] = frozenset(
    command
    for command, rule in RECOVERY_COMMAND_POLICY.items()
    if rule.allowed_in_safe_mode
)
RECOVERY_SOVEREIGN_COMMANDS: Final[frozenset[str]] = frozenset(
    command
    for command, rule in RECOVERY_COMMAND_POLICY.items()
    if rule.requires_sovereign
)

# Host-wide provisioning commands are sovereign control surfaces even though
# they are intentionally unavailable during bootstrap/recovery.  Keeping them
# outside ``RECOVERY_COMMAND_POLICY`` prevents authority classification from
# accidentally granting an early-boot execution path.
HOST_ADMIN_COMMANDS: Final[frozenset[str]] = frozenset({"!create-agent"})
# Feature-package management commands (contributed by the external
# ``kestrel-feature-features`` package) mutate the routed agent's loaded
# runtime: ``!feature-add`` constructs and registers an already-discoverable
# class (it installs nothing), ``!feature-remove`` tears one down and persists
# a durable ``disabled`` delta, ``!feature-configure`` mirrors ``PATCH
# /config``. Typed by an external caller into
# ``/api/agents/{name}/api/agent/invoke`` they are the same per-agent mutation
# the HTTP routes gate on sovereign authority (kestrel-sovereign#3234),
# reached through a different door; interpreter installs are the #3214
# routes and the CLI, gated separately. The
# agent's own tool calls are not commands and are not gated here: an agent
# acting on its own runtime is self-scope; host-scope features are refused
# at the runtime door regardless of who asks.
AGENT_RUNTIME_MUTATION_COMMANDS: Final[frozenset[str]] = frozenset(
    {"!feature-add", "!feature-remove", "!feature-configure"}
)
# Revising an agent's canonical SOUL changes the identity every later boot
# serves (#3779). It is the Sovereign's action, not an agent self-edit: it is a
# command, which the agent's own tool calls cannot reach, and only a sovereign
# caller may run it.
AGENT_IDENTITY_REVISION_COMMANDS: Final[frozenset[str]] = frozenset(
    {"!revise-soul"}
)
SOVEREIGN_COMMANDS: Final[frozenset[str]] = (
    RECOVERY_SOVEREIGN_COMMANDS
    | HOST_ADMIN_COMMANDS
    | AGENT_RUNTIME_MUTATION_COMMANDS
    | AGENT_IDENTITY_REVISION_COMMANDS
)

BOOTSTRAP_CONTROL_COMMANDS: Final[frozenset[str]] = frozenset(
    {
        "!skip-discovery",
        "!restart-discovery",
    }
)
BOOTSTRAP_ALLOWED_COMMANDS: Final[frozenset[str]] = (
    BOOTSTRAP_CONTROL_COMMANDS | RECOVERY_COMMANDS
)

GENESIS_AUDIT_BYPASS_COMMANDS: Final[frozenset[str]] = RECOVERY_COMMANDS
TURN_QUEUE_BYPASS_COMMANDS: Final[frozenset[str]] = frozenset(
    command
    for command, rule in RECOVERY_COMMAND_POLICY.items()
    if rule.bypasses_turn_queue
)


def prefixed_command_token(user_input: str) -> str | None:
    """Return a normalized command token only for exclamation-prefixed input."""
    if not user_input.startswith("!"):
        return None
    return user_input.split(maxsplit=1)[0].lower()


def bypasses_turn_queue(user_input: str) -> bool:
    """Return whether ``user_input`` is a pure read answered beside any
    in-flight turn rather than queued behind it (#2658)."""

    return prefixed_command_token(user_input) in TURN_QUEUE_BYPASS_COMMANDS


def requires_sovereign_authority(command: str) -> bool:
    """Return whether a canonical command requires sovereign authority."""

    return command in SOVEREIGN_COMMANDS


def requires_host_authority(command: str) -> bool:
    """Return whether a canonical command reaches past the routed agent.

    Such a command needs the Sovereign's own authority
    (:attr:`~kestrel_sovereign.auth.CallerContext.has_host_authority`), which a
    delegated operator key does not hold (#4613).
    """

    return command in HOST_ADMIN_COMMANDS
