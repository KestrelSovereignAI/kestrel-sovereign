"""Exercise the mobile effect fence on native SQL, without an HTTP bypass."""

import asyncio
from dataclasses import replace
from uuid import UUID

import pytest
from kestrel_sdk.security.aead import AEADCipher

from kestrel_sovereign.security.mobile_scope import (
    MobileConversationOperation,
    MobileConversationPermission,
    MobileGrantAuthority,
    MobileSubject,
)
from kestrel_sovereign.security.mobile_session_store import (
    MobileAuthorityUnavailable,
    MobileSessionStore,
    MobileSessionUnavailable,
)
from kestrel_sovereign.storage.db.sqlite import SQLiteBackend
from tests.integration.test_execution_authority_postgres import native_pg as _native_pg

native_pg = _native_pg
pytestmark = [pytest.mark.asyncio, pytest.mark.integration]

HOST = "synthetic-mobile-a"
ORIGIN = "https://mobile-a.invalid"
ISSUER = "https://unrelated-issuer.invalid"
ALICE = MobileSubject(HOST, ISSUER, "alice-subject")
BOB = MobileSubject(HOST, ISSUER, "bob-subject")
SESSION = UUID("591dee4e-1234-4af8-a3de-d8e78fe14347")
OTHER = UUID("c6c1db73-1a31-4566-a67a-a982efa9965a")
READ = MobileConversationPermission("agent-a", MobileConversationOperation.READ, SESSION)
CONTINUE = replace(READ, operation=MobileConversationOperation.CONTINUE)
READ_OTHER = replace(READ, agent_id="agent-b", session_id=OTHER)
CONTINUE_OTHER = replace(READ_OTHER, operation=MobileConversationOperation.CONTINUE)


@pytest.fixture
async def mobile_sqlite(tmp_path):
    db = SQLiteBackend(str(tmp_path / "authority.db"))
    await db.connect()
    try:
        yield db
    finally:
        await db.close()


@pytest.fixture
def mobile_postgres(native_pg):
    return native_pg[0]


@pytest.fixture(params=(pytest.param("mobile_sqlite", id="sqlite"),
                        pytest.param("mobile_postgres", id="postgres")))
def mobile_db(request):
    return request.getfixturevalue(request.param)


@pytest.fixture
async def authority(mobile_db):
    db = mobile_db
    cipher = AEADCipher(bytes(range(32)))  # disposable synthetic fixture only
    clock = [100]
    store = MobileSessionStore(db, HOST, ORIGIN, cipher=cipher, clock=lambda: clock[0])
    await store.initialize()
    await store.provision(ALICE, READ.agent_id, READ.session_id, read=True, continue_=True)
    await store.provision(ALICE, READ_OTHER.agent_id, READ_OTHER.session_id, read=True, continue_=True)
    await store.provision(BOB, READ.agent_id, OTHER, read=True, continue_=True)
    return store, db, cipher, clock


def approved(*permissions, grant_id="device-a", subject=ALICE, expires_at=200):
    return MobileGrantAuthority(grant_id, 1, subject, frozenset(permissions), expires_at)


async def test_original_session_commit_is_private_and_survives_store_reopen(authority):
    store, db, cipher, clock = authority
    grant = approved(READ, CONTINUE)
    await store.record_approved_grant(grant)
    send = await store.admit(grant.grant_id, 1, ALICE, CONTINUE)
    assert await store.append(send, "user", "synthetic-question") == 1
    assert await store.append(send, "assistant", "synthetic-reply") == 2
    rows = await db.fetch_all("SELECT ciphertext FROM mobile_transcript")
    assert len(rows) == 2
    assert all("synthetic-" not in row[0] for row in rows)
    fresh = MobileSessionStore(db, HOST, ORIGIN, cipher=cipher, clock=lambda: clock[0])
    await fresh.initialize()
    read = await fresh.admit(grant.grant_id, 1, ALICE, READ)
    assert [(m.sequence, m.role, m.text) for m in await fresh.read(read, max_messages=10)] == [
        (1, "user", "synthetic-question"), (2, "assistant", "synthetic-reply"),
    ]
    assert [m.sequence for m in await fresh.read(read, max_messages=1)] == [2]
    assert len(await db.fetch_all("SELECT session_id FROM mobile_sessions")) == 3
    with pytest.raises(MobileSessionUnavailable):
        await fresh.append(read, "assistant", "wrong-operation")
    with pytest.raises(MobileSessionUnavailable):
        await fresh.read(send, max_messages=1)


async def test_scope_is_neither_cross_product_nor_cross_owner(authority):
    store, db, _, _ = authority
    grant = approved(READ, CONTINUE_OTHER)
    await store.record_approved_grant(grant)
    assert await store.admit(grant.grant_id, 1, ALICE, READ)
    assert await store.admit(grant.grant_id, 1, ALICE, CONTINUE_OTHER)
    cases = ((ALICE, CONTINUE), (ALICE, READ_OTHER), (BOB, READ),
             (replace(ALICE, issuer="https://another.invalid"), READ),
             (replace(ALICE, installation_id="different-host"), READ),
             (ALICE, replace(READ, session_id=OTHER)), (ALICE, replace(READ, session_id="42")))
    for subject, target in cases:
        with pytest.raises(MobileSessionUnavailable, match="^Mobile session unavailable$"):
            await store.admit(grant.grant_id, 1, subject, target)
    with pytest.raises(MobileSessionUnavailable):
        await store.record_approved_grant(approved(READ, subject=BOB, grant_id="no-consent-for-target"))
    with pytest.raises(MobileSessionUnavailable):
        await store.provision(BOB, READ.agent_id, READ.session_id, read=True, continue_=True)
    assert not await db.fetch_all("SELECT ciphertext FROM mobile_transcript")
    assert len(await db.fetch_all("SELECT grant_id FROM mobile_grants")) == 1


async def test_committed_withdrawal_beats_late_assistant_effect(authority):
    store, db, cipher, clock = authority
    grant = approved(READ, CONTINUE)
    await store.record_approved_grant(grant)
    await store.record_approved_grant(approved(READ, grant_id="unrelated-reader"))
    admitted = asyncio.Event()
    finished = asyncio.Event()

    async def turn():
        send = await store.admit(grant.grant_id, 1, ALICE, CONTINUE)
        await store.append(send, "user", "committed-request")
        admitted.set()
        await finished.wait()
        with pytest.raises(MobileSessionUnavailable):
            await store.append(send, "assistant", "must-not-commit")

    async with asyncio.TaskGroup() as group:
        group.create_task(turn())
        await admitted.wait()
        await store.revoke(grant.grant_id)
        finished.set()

    reopened = MobileSessionStore(db, HOST, ORIGIN, cipher=cipher, clock=lambda: clock[0])
    await reopened.initialize()
    with pytest.raises(MobileSessionUnavailable):
        await reopened.admit(grant.grant_id, 1, ALICE, READ)
    read = await reopened.admit("unrelated-reader", 1, ALICE, READ)
    assert [m.text for m in await reopened.read(read, max_messages=4)] == ["committed-request"]


async def test_policy_restore_requires_fresh_consent_and_unrelated_scope_survives(authority):
    store, _, _, _ = authority
    grant = approved(READ, CONTINUE, CONTINUE_OTHER)
    await store.record_approved_grant(grant)
    stalled = await store.admit(grant.grant_id, 1, ALICE, CONTINUE)
    old_read = await store.admit(grant.grant_id, 1, ALICE, READ)
    await store.set_access(ALICE, READ.agent_id, READ.session_id, read=True, continue_=False)
    with pytest.raises(MobileSessionUnavailable):
        await store.admit(grant.grant_id, 1, ALICE, CONTINUE)
    with pytest.raises(MobileSessionUnavailable):
        await store.read(old_read, max_messages=1)
    assert await store.admit(grant.grant_id, 1, ALICE, READ)
    assert await store.admit(grant.grant_id, 1, ALICE, CONTINUE_OTHER)
    await store.set_access(ALICE, READ.agent_id, READ.session_id, read=True, continue_=True)
    with pytest.raises(MobileSessionUnavailable):
        await store.append(stalled, "assistant", "must-not-commit")
    with pytest.raises(MobileSessionUnavailable):
        await store.admit(grant.grant_id, 1, ALICE, CONTINUE)
    await store.record_approved_grant(approved(CONTINUE, grant_id="fresh-consent"))
    send = await store.admit("fresh-consent", 1, ALICE, CONTINUE)
    assert await store.append(send, "user", "fresh-consent-request") == 1


async def test_expiry_is_checked_at_effect_commit_and_not_only_admission(authority):
    store, db, _, clock = authority
    grant = approved(CONTINUE, expires_at=101)
    await store.record_approved_grant(grant)
    send = await store.admit(grant.grant_id, 1, ALICE, CONTINUE)
    clock[0] = 101
    with pytest.raises(MobileSessionUnavailable):
        await store.append(send, "user", "must-not-commit")
    with pytest.raises(MobileSessionUnavailable):
        await store.record_approved_grant(approved(READ, expires_at=101, grant_id="expired"))
    assert not await db.fetch_all("SELECT ciphertext FROM mobile_transcript")


async def test_rebound_backend_and_enclosing_transaction_are_refused(authority):
    store, db, cipher, _ = authority
    await store.record_approved_grant(approved(READ))
    for installation, origin in (("different-host", ORIGIN), (HOST, "https://mobile-b.invalid")):
        rebound = MobileSessionStore(db, installation, origin, cipher=cipher)
        with pytest.raises(MobileAuthorityUnavailable):
            await rebound.initialize()
        with pytest.raises(MobileAuthorityUnavailable):
            await rebound.revoke("device-a")
    async with db.transaction():
        with pytest.raises(MobileAuthorityUnavailable):
            await store.revoke("device-a")
    assert await store.admit("device-a", 1, ALICE, READ)
