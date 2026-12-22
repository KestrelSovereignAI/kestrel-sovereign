"""Isolated permission invariants for standalone mobile auth (#4639)."""

from dataclasses import replace
from uuid import UUID

import pytest

from kestrel_sovereign.security.mobile_scope import (
    MobileContinuationScope,
    MobileConversationOperation,
    MobileConversationPermission,
    MobileGrantAuthority,
    MobileSessionAuthority,
    MobileSubject,
    permits_mobile_conversation,
)


ACCOUNT = MobileSubject("test-host", "https://test-issuer.example", "subject-a")
SESSION_A = UUID("10000000-0000-4000-8000-000000000001")
SESSION_B = UUID("10000000-0000-4000-8000-000000000002")
READ_A = MobileConversationPermission("agent-a", MobileConversationOperation.READ, SESSION_A)
CONTINUE_A = replace(READ_A, operation=MobileConversationOperation.CONTINUE)
CONTINUE_B = replace(CONTINUE_A, agent_id="agent-b", session_id=SESSION_B)
SCOPE = MobileContinuationScope("grant-a", 5, 8, ACCOUNT, READ_A)
GRANT = MobileGrantAuthority("grant-a", 5, ACCOUNT, frozenset({READ_A, CONTINUE_B}), 100)
ACCESS = MobileSessionAuthority(8, ACCOUNT, "agent-a", SESSION_A)


def _check(scope=SCOPE, *, enabled=True, grant=GRANT, access=ACCESS, permissions=GRANT.permissions, now=95):
    return permits_mobile_conversation(
        scope, enabled=enabled, grant=grant, access=access, current_permissions=permissions, now=now,
    )


def test_mobile_lane_requires_explicit_enablement():
    assert not permits_mobile_conversation(
        SCOPE, grant=GRANT, access=ACCESS, current_permissions=GRANT.permissions, now=95,
    )
    assert _check()
    assert not _check(enabled=1)


def test_agent_and_operation_permissions_do_not_form_a_cross_product():
    assert not _check(replace(SCOPE, permission=CONTINUE_A), permissions=frozenset({CONTINUE_A, READ_A}))
    access_b = replace(ACCESS, agent_id="agent-b", session_id=SESSION_B)
    assert _check(replace(SCOPE, permission=CONTINUE_B), access=access_b)
    read_b = replace(CONTINUE_B, operation=MobileConversationOperation.READ)
    assert not _check(replace(SCOPE, permission=read_b), access=access_b)


def test_current_policy_can_narrow_an_issued_grant():
    assert not _check(permissions=frozenset({CONTINUE_B}))


@pytest.mark.parametrize("subject", [
    replace(ACCOUNT, installation_id="other-host"),
    replace(ACCOUNT, issuer="https://other-issuer.example"),
    replace(ACCOUNT, subject="subject-b"),
])
def test_different_hosts_issuers_or_accounts_do_not_inherit_authority(subject):
    assert not _check(replace(SCOPE, subject=subject))
    assert not _check(access=replace(ACCESS, subject=subject))


def test_grant_and_session_generations_are_independent_fences():
    assert not _check(grant=replace(GRANT, generation=6))
    assert not _check(access=replace(ACCESS, generation=9))
    assert not _check(grant=replace(GRANT, grant_id="grant-b"))


def test_expiry_and_revocation_refuse_further_admission():
    assert not _check(now=100)
    assert not _check(grant=replace(GRANT, revoked=True))
    access_ends_first = replace(SCOPE, credential_expires_at=95)
    assert _check(access_ends_first, now=94)
    assert not _check(access_ends_first, now=95)


def test_absence_of_authoritative_records_is_denied():
    assert not _check(grant=None)
    assert not _check(access=None)


def test_another_session_or_noncanonical_value_is_not_authorized():
    assert not _check(access=replace(ACCESS, session_id=SESSION_B))
    malformed = replace(READ_A, session_id="42")
    assert not _check(
        replace(SCOPE, permission=malformed), access=replace(ACCESS, session_id="42"),
        grant=replace(GRANT, permissions=frozenset({malformed})),
        permissions=frozenset({malformed}),
    )
