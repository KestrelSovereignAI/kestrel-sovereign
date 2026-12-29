"""Exact authorization checks for the disabled-by-default mobile lane (#4639).

This is a policy primitive, not a credential issuer or a request entry point.
The caller must load authenticated grant and current policy/session records from
the host. A positive check is not a lease: effect and delivery admission must
run it against authoritative records under their own generation fence.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from uuid import UUID


class MobileConversationOperation(str, Enum):
    READ = "read"
    CONTINUE = "continue"


@dataclass(frozen=True, slots=True)
class MobileConversationPermission:
    """One exact permitted agent, operation and canonical session combination."""

    agent_id: str
    operation: MobileConversationOperation
    session_id: UUID


@dataclass(frozen=True, slots=True)
class MobileSubject:
    installation_id: str
    issuer: str
    subject: str


@dataclass(frozen=True, slots=True)
class MobileGrantAuthority:
    grant_id: str
    generation: int
    subject: MobileSubject
    permissions: frozenset[MobileConversationPermission]
    expires_at: int
    revoked: bool = False


@dataclass(frozen=True, slots=True)
class MobileSessionAuthority:
    generation: int
    subject: MobileSubject
    agent_id: str
    session_id: UUID


@dataclass(frozen=True, slots=True)
class MobileContinuationScope:
    """Verified request binding carried from admission to later fences."""

    grant_id: str
    grant_generation: int
    access_generation: int
    subject: MobileSubject
    permission: MobileConversationPermission
    credential_expires_at: int | None = None
    account_generation: int | None = None


def permits_mobile_conversation(
    scope: MobileContinuationScope,
    *,
    enabled: bool = False,
    grant: MobileGrantAuthority | None,
    access: MobileSessionAuthority | None,
    current_permissions: frozenset[MobileConversationPermission],
    now: int,
) -> bool:
    """Require a current exact authorization; never resolve or create sessions."""

    if enabled is not True or grant is None or access is None:
        return False
    target = scope.permission
    return (
        type(now) is int
        and type(grant.expires_at) is int
        and 0 <= now < grant.expires_at
        and (scope.credential_expires_at is None or (
            type(scope.credential_expires_at) is int and now < scope.credential_expires_at
        ))
        and grant.revoked is False
        and bool(scope.grant_id)
        and scope.grant_id == grant.grant_id
        and type(scope.grant_generation) is int
        and type(grant.generation) is int
        and 0 < scope.grant_generation == grant.generation
        and type(scope.access_generation) is int
        and type(access.generation) is int
        and 0 < scope.access_generation == access.generation
        and bool(scope.subject.installation_id and scope.subject.issuer and scope.subject.subject)
        and scope.subject == grant.subject == access.subject
        and bool(target.agent_id)
        and type(target.operation) is MobileConversationOperation
        and type(target.session_id) is UUID
        and target.agent_id == access.agent_id
        and target.session_id == access.session_id
        and target in grant.permissions
        and target in current_permissions
    )
