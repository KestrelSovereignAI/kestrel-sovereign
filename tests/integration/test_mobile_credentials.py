"""Durable credential lifecycle tests. The fixture supplies trusted consent, not browser auth."""

import asyncio
from contextlib import asynccontextmanager
from dataclasses import replace
from pathlib import Path

import pytest
from authlib.oauth2.rfc7636.challenge import create_s256_code_challenge

from kestrel_sovereign.security.mobile_credentials import (
    MobileApprovedConsent,
    MobileCredentialLimit,
    MobileCredentialPolicy,
    MobileCredentialStore,
)
from kestrel_sovereign.security.mobile_session_store import MobileSessionStore, MobileSessionUnavailable
from kestrel_sovereign.security.opaque_credentials import new_opaque_credential
from kestrel_sovereign.storage.db.sqlite import SQLiteBackend
from tests.integration.test_mobile_session_store import (
    ALICE, BOB, CONTINUE, CONTINUE_OTHER, HOST, ISSUER, ORIGIN, READ, READ_OTHER,
    authority as _authority,
    mobile_db as _mobile_db,
    mobile_postgres as _mobile_postgres,
    mobile_sqlite as _mobile_sqlite,
    native_pg as _native_pg,
)

authority = _authority
mobile_db = _mobile_db
mobile_postgres = _mobile_postgres
mobile_sqlite = _mobile_sqlite
native_pg = _native_pg
pytestmark = [pytest.mark.asyncio, pytest.mark.integration]

VERIFIER = "fixture-verifier-for-scoped-mobile-only-" + "a" * 43
POLICY = MobileCredentialPolicy("kestrel-mobile", "https://app.invalid/callback", ISSUER,
    code_seconds=10, access_seconds=3, refresh_idle_seconds=20, grant_seconds=30, max_grants=3, max_rotations=2)


def consent(grants, *permissions, subject=ALICE):
    return MobileApprovedConsent(grants.issuer, grants.resource, POLICY.client_id, POLICY.redirect_uri,
        subject, frozenset(permissions), create_s256_code_challenge(VERIFIER))


def endpoint(grants):
    return {"client_id": POLICY.client_id, "resource": grants.resource}


async def exchange(grants, code, **changes):
    request = {**endpoint(grants), "redirect_uri": POLICY.redirect_uri, "verifier": VERIFIER}
    return await grants.exchange_code(code, **(request | changes))


@pytest.fixture
async def credentials(authority):
    store, _, _, _ = authority
    grants = MobileCredentialStore(store, POLICY)
    await grants.initialize()
    return grants


async def test_original_registration_pkce_and_one_use_exchange(credentials, authority):
    grants = credentials
    _, db, _, _ = authority
    original = consent(grants, READ, CONTINUE_OTHER)
    for malformed in (replace(original, issuer="https://wrong.invalid"),
            replace(original, redirect_uri=original.redirect_uri + "/other"),
            replace(original, subject=replace(ALICE, issuer="https://wrong.invalid")),
            replace(original, subject=BOB), replace(original, s256_challenge="plain")):
        with pytest.raises(MobileSessionUnavailable):
            await grants.issue_code(malformed)
    code = await grants.issue_code(original)
    for change in ({"verifier": "z" * 43}, {"redirect_uri": POLICY.redirect_uri + "/other"},
                   {"resource": "https://wrong.invalid/api/mobile"}, {"client_id": "other-client"}):
        assert await exchange(grants, code, **change) is None
    assert await grants.authorize_access(code, READ) is None
    result = await exchange(grants, code)
    assert result is not None and result.expires_in == 3
    assert await exchange(grants, code) is None
    assert await grants.authorize_access(result.access_token, READ)
    assert await grants.authorize_access(result.access_token, CONTINUE_OTHER)
    for denied in (CONTINUE, READ_OTHER):
        with pytest.raises(MobileSessionUnavailable):
            await grants.authorize_access(result.access_token, denied)
    for unrelated in (result.refresh_token, new_opaque_credential(), "not-a-mobile-bearer"):
        assert await grants.authorize_access(unrelated, READ) is None
    persisted = repr(await db.fetch_all("SELECT * FROM mobile_oauth_credentials"))
    assert all(secret not in persisted for secret in (code, result.access_token, result.refresh_token, VERIFIER))


async def test_code_does_not_publish_after_policy_narrows_or_expires(credentials, authority):
    store, _, _, clock = authority
    code = await credentials.issue_code(consent(credentials, READ, CONTINUE))
    await store.set_access(ALICE, READ.agent_id, READ.session_id, read=True, continue_=False)
    assert await exchange(credentials, code) is None
    await store.set_access(ALICE, READ.agent_id, READ.session_id, read=True, continue_=True)
    assert await exchange(credentials, code) is None
    fresh = await credentials.issue_code(consent(credentials, READ))
    clock[0] += POLICY.code_seconds
    assert await exchange(credentials, fresh) is None
    fresh = await credentials.issue_code(consent(credentials, READ))
    assert await exchange(credentials, fresh) is not None


async def test_access_expires_at_session_write_and_refresh_does_not_change_owner(credentials, authority):
    store, _, _, clock = authority
    code = await credentials.issue_code(consent(credentials, READ, CONTINUE))
    first = await exchange(credentials, code)
    send = await credentials.authorize_access(first.access_token, CONTINUE)
    await store.append(send, "user", "synthetic-original-message")
    clock[0] += POLICY.access_seconds
    assert await credentials.authorize_access(first.access_token, READ) is None
    with pytest.raises(MobileSessionUnavailable):
        await store.append(send, "assistant", "late-after-credential-expiry")
    second = await credentials.rotate(first.refresh_token, **endpoint(credentials))
    assert second is not None and second.refresh_token != first.refresh_token
    read = await credentials.authorize_access(second.access_token, READ)
    assert read.grant_id == send.grant_id and read.subject == ALICE
    assert [m.text for m in await store.read(read, max_messages=4)] == ["synthetic-original-message"]
    assert await credentials.rotate(first.refresh_token, **endpoint(credentials)) is None
    assert await credentials.authorize_access(second.access_token, READ) is None


async def test_concurrent_refresh_cannot_fork_even_with_both_requests_in_flight(credentials, authority):
    _, db, _, _ = authority
    first = await exchange(credentials, await credentials.issue_code(consent(credentials, READ)))
    rotated = await asyncio.gather(*(credentials.rotate(first.refresh_token, **endpoint(credentials)) for _ in range(2)))
    assert sum(pair is not None for pair in rotated) == 1
    winner = next(pair for pair in rotated if pair is not None)
    assert await credentials.authorize_access(winner.access_token, READ) is None
    assert await credentials.rotate(winner.refresh_token, **endpoint(credentials)) is None
    assert len(await db.fetch_all("SELECT grant_id FROM mobile_grants WHERE revoked")) == 1


async def test_device_revocation_is_durable_and_independent(credentials, authority):
    store, db, cipher, clock = authority
    first = await exchange(credentials, await credentials.issue_code(consent(credentials, READ)))
    other = await exchange(credentials, await credentials.issue_code(consent(credentials, READ)))
    await credentials.revoke(first.access_token, client_id=POLICY.client_id, resource="https://wrong.invalid/api/mobile")
    assert await credentials.authorize_access(first.access_token, READ)
    await credentials.revoke(first.refresh_token, **endpoint(credentials))
    reopened = MobileCredentialStore(MobileSessionStore(db, HOST, ORIGIN, cipher=cipher, clock=lambda: clock[0]), POLICY)
    await reopened.initialize()
    assert await reopened.authorize_access(first.access_token, READ) is None
    assert await reopened.rotate(first.refresh_token, **endpoint(reopened)) is None
    scope = await reopened.authorize_access(other.access_token, READ)
    assert scope is not None
    await store.revoke(scope.grant_id)
    assert await reopened.authorize_access(other.access_token, READ) is None


async def test_withdrawal_wakes_work_only_after_commit_including_replay(authority):
    _, db, cipher, clock = authority
    completed = []
    store = MobileSessionStore(db, HOST, ORIGIN, cipher=cipher, clock=lambda: clock[0],
        on_revoked=lambda grant: completed.append((grant, db.owns_open_transaction)))
    grants = MobileCredentialStore(store, POLICY)
    await grants.initialize()
    first = await exchange(grants, await grants.issue_code(consent(grants, READ)))
    scope = await grants.authorize_access(first.access_token, READ)
    with pytest.raises(MobileSessionUnavailable):
        async with store._transaction():
            await store._revoke(scope.grant_id)
            assert completed == []
            raise MobileSessionUnavailable
    assert completed == []
    assert await grants.authorize_access(first.access_token, READ) == scope
    assert await grants.rotate(first.refresh_token, **endpoint(grants))
    assert await grants.rotate(first.refresh_token, **endpoint(grants)) is None
    assert completed == [(scope.grant_id, False)]
    await grants.revoke(first.access_token, **endpoint(grants))
    assert completed == [(scope.grant_id, False)]


async def test_another_installation_cannot_redeem_even_with_same_app_and_subject(credentials, tmp_path, authority):
    _, _, cipher, clock = authority
    db = SQLiteBackend(str(tmp_path / "independent.db"))
    await db.connect()
    try:
        other_host = MobileSessionStore(db, "synthetic-mobile-b", "https://mobile-b.invalid",
                                        cipher=cipher, clock=lambda: clock[0])
        other = MobileCredentialStore(other_host, POLICY)
        await other.initialize()
        other_alice = replace(ALICE, installation_id=other_host.installation_id)
        await other_host.provision(other_alice, READ.agent_id, READ.session_id, read=True, continue_=True)
        code = await credentials.issue_code(consent(credentials, READ))
        assert await exchange(other, code) is None
        first = await exchange(credentials, code)
        assert await other.authorize_access(first.access_token, READ) is None
        assert await other.rotate(first.refresh_token, **endpoint(other)) is None
        code_b = await other.issue_code(consent(other, READ, subject=other_alice))
        second = await exchange(other, code_b)
        scope_b = await other.authorize_access(second.access_token, READ)
        assert scope_b is not None and scope_b.subject == other_alice
        assert await credentials.authorize_access(second.access_token, READ) is None
    finally:
        await db.close()


async def test_expired_code_slots_reclaim_quota_and_refresh_cannot_outlive_family(credentials, authority):
    _, _, _, clock = authority
    for _ in range(POLICY.max_grants):
        await credentials.issue_code(consent(credentials, READ))
    with pytest.raises(MobileCredentialLimit):
        await credentials.issue_code(consent(credentials, READ))
    clock[0] += POLICY.code_seconds
    code = await credentials.issue_code(consent(credentials, READ))
    first = await exchange(credentials, code)
    clock[0] += POLICY.refresh_idle_seconds - 1
    rotated = await credentials.rotate(first.refresh_token, **endpoint(credentials))
    assert rotated is not None
    clock[0] += POLICY.grant_seconds - POLICY.refresh_idle_seconds + 1
    assert await credentials.rotate(rotated.refresh_token, **endpoint(credentials)) is None
    assert await credentials.issue_code(consent(credentials, READ))


async def test_rotation_budget_revokes_without_publishing_more_authority(credentials):
    current = await exchange(credentials, await credentials.issue_code(consent(credentials, READ)))
    for _ in range(POLICY.max_rotations):
        current = await credentials.rotate(current.refresh_token, **endpoint(credentials))
        assert current is not None
    assert await credentials.authorize_access(current.access_token, READ)
    assert await credentials.rotate(current.refresh_token, **endpoint(credentials)) is None
    assert await credentials.authorize_access(current.access_token, READ) is None


@asynccontextmanager
async def open_local_store(path: Path, cipher, clock):
    db = SQLiteBackend(str(path))
    await db.connect()
    try:
        store = MobileSessionStore(db, HOST, ORIGIN, cipher=cipher, clock=lambda: clock[0])
        credentials = MobileCredentialStore(store, POLICY)
        await credentials.initialize()
        yield store, credentials
    finally:
        await db.close()


async def test_cold_sqlite_reopen_preserves_transcript_and_revocation(tmp_path):
    from kestrel_sdk.security.aead import AEADCipher

    cipher, clock = AEADCipher(bytes(range(32))), [100]
    path = tmp_path / "original-mobile.db"
    async with open_local_store(path, cipher, clock) as (store, first):
        await store.provision(ALICE, READ.agent_id, READ.session_id, read=True, continue_=True)
        consent_one = await first.issue_code(consent(first, READ, CONTINUE))
        consent_two = await first.issue_code(consent(first, READ))
        writer, reader = await exchange(first, consent_one), await exchange(first, consent_two)
        send = await first.authorize_access(writer.access_token, CONTINUE)
        await store.append(send, "user", "original-synthetic-message")
        await store.append(send, "assistant", "original-synthetic-reply")
        await first.revoke(writer.refresh_token, **endpoint(first))
    async with open_local_store(path, cipher, clock) as (reopened, second):
        assert await second.authorize_access(writer.access_token, READ) is None
        assert await second.rotate(writer.refresh_token, **endpoint(second)) is None
        read = await second.authorize_access(reader.access_token, READ)
        assert read.permission.session_id == READ.session_id
        committed = await reopened.read(read, max_messages=4)
        assert [m.text for m in committed] == ["original-synthetic-message", "original-synthetic-reply"]
