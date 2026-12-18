"""Release records beside the deploy lock (#4412 L5, C4).

The records are the durable submit-intent store: each is written by a
conditional write and confirmed before the release goes on, an outcome that
cannot be confirmed is uncertain (never success), and a record whose intent
has no confirmed terminal outcome holds every later release back.
"""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timedelta, timezone

import pytest

from kestrel_sovereign.features.deploy.lock import DeployLockTarget, LockTiming
from kestrel_sovereign.features.deploy.release_ledger import (
    LAST_RELEASE_SUFFIX,
    RELEASE_RECORDS_SUFFIX,
    ReleaseKind,
    ReleaseLedger,
    ReleaseOutcome,
    ReleasePhase,
    ReleaseRecord,
    ReleaseRecordConflictError,
    ReleaseRecordCorruptError,
    ReleaseRecordUncertainError,
    ReleaseRecordWriter,
    describe_record,
    operator_clear_value,
)
from tests.shared.fake_object_store import (
    KEY,
    START,
    ContentVersionStore,
    FakeObjectStore,
    FakeTransportError,
    UniqueVersionStore,
)

TIMING = LockTiming(
    ttl=timedelta(seconds=10),
    skew_margin=timedelta(seconds=1),
    max_clock_skew=timedelta(milliseconds=500),
    max_mutating_call=timedelta(seconds=1),
    renewal_interval=timedelta(milliseconds=20),
    store_call_timeout=timedelta(seconds=1),
)
RELEASE = "rel-20261218-120000-abcdef"
RECORD_KEY = f"{KEY}{RELEASE_RECORDS_SUFFIX}{RELEASE}"
POINTER_KEY = f"{KEY}{LAST_RELEASE_SUFFIX}"


@pytest.fixture(params=[UniqueVersionStore, ContentVersionStore], ids=["unique", "content"])
def store(request) -> FakeObjectStore:
    return request.param()


def _ledger(store: FakeObjectStore) -> ReleaseLedger:
    return ReleaseLedger(
        DeployLockTarget(store, KEY, f"fake://{KEY}", (FakeTransportError,)), timing=TIMING
    )


def _record(release_id: str = RELEASE, **changes) -> ReleaseRecord:
    record = ReleaseRecord(
        release_id=release_id,
        profile="prod",
        service="frinz-api",
        holder="op@host",
        token=3,
        image="gcr.io/p/app@sha256:" + "2" * 64,
        secret_refs={"DATABASE_URL": "secret"},
        secret_file_refs={"/run/secrets/cert.pem": "cert"},
        migrate_job="frinz-migrate",
        revision_suffix=release_id,
        started_at=START,
        updated_at=START,
        phase=ReleasePhase.RECORD,
    )
    return replace(record, **changes)


async def test_a_record_lives_beside_the_lock_and_round_trips(store):
    ledger = _ledger(store)
    record = _record(
        kind=ReleaseKind.UPGRADE,
        snapshot=({"revision": "a", "traffic": 100},),
        migrate_command=("python", "-m", "migrate"),
        submit_intent_at=START + timedelta(seconds=1),
        notes=("one",),
    )
    entry = await ledger.create(record)

    assert store.raw(RECORD_KEY) is not None
    assert ledger.where(RELEASE) == f"fake://{RECORD_KEY}"
    found = await ledger.read(RELEASE)
    assert found.record == record and found.version == entry.version
    assert ReleaseRecord.from_bytes(record.to_bytes(), where="x") == record


async def test_a_release_id_is_recorded_once(store):
    ledger = _ledger(store)
    await ledger.create(_record())
    with pytest.raises(ReleaseRecordConflictError):
        await ledger.create(_record(holder="someone@else"))


async def test_an_update_from_a_stale_entry_is_a_conflict(store):
    ledger = _ledger(store)
    entry = await ledger.create(_record())
    await ledger.update(entry, _record(phase=ReleasePhase.SNAPSHOT))
    with pytest.raises(ReleaseRecordConflictError):
        await ledger.update(entry, _record(phase=ReleasePhase.QUIESCE))


async def test_an_update_whose_outcome_is_unknown_is_uncertain_never_success(store):
    ledger = _ledger(store)
    entry = await ledger.create(_record())
    store.inject("write_if_version_matches", FakeTransportError("reset"), key=RECORD_KEY)
    with pytest.raises(ReleaseRecordUncertainError):
        await ledger.update(entry, _record(phase=ReleasePhase.SNAPSHOT))
    assert (await ledger.read(RELEASE)).record.phase is ReleasePhase.RECORD


async def test_an_update_that_landed_with_its_answer_lost_is_confirmed_by_reading_back(store):
    ledger = _ledger(store)
    entry = await ledger.create(_record())
    store.inject("write_if_version_matches", FakeTransportError("reset"), land=True, key=RECORD_KEY)
    updated = await ledger.update(entry, _record(phase=ReleasePhase.SNAPSHOT))
    assert (await ledger.read(RELEASE)).version == updated.version


async def test_an_update_keeps_the_release_id(store):
    ledger = _ledger(store)
    entry = await ledger.create(_record())
    with pytest.raises(ValueError):
        await ledger.update(entry, _record("rel-20261218-120000-ffffff"))


async def test_the_pointer_names_the_latest_release_only_if_unchanged(store):
    ledger = _ledger(store)
    assert await ledger.latest() == (None, None)
    await ledger.create(_record())
    first = await ledger.point_to(RELEASE, replacing=None)
    last, entry = await ledger.latest()
    assert last == first and entry.record.release_id == RELEASE
    with pytest.raises(ReleaseRecordConflictError):
        await ledger.point_to("rel-20261218-130000-000000", replacing=None)
    later = await ledger.point_to("rel-20261218-130000-000000", replacing=first)
    assert (await ledger.last_release()) == later


async def test_a_pointer_naming_no_record_is_corrupt(store):
    ledger = _ledger(store)
    await ledger.point_to(RELEASE, replacing=None)
    with pytest.raises(ReleaseRecordCorruptError):
        await ledger.latest()


@pytest.mark.parametrize(
    "raw",
    [b"not json", b"[]", b'{"schema": 1}', b'{"schema": 2, "release_id": "rel-1"}',
     b'{"schema": 1, "release_id": "bad id"}'],
    ids=["text", "array", "no-id", "schema", "bad-id"],
)
async def test_a_pointer_that_is_not_one_is_corrupt(store, raw):
    store.put_raw(raw, key=POINTER_KEY)
    with pytest.raises(ReleaseRecordCorruptError):
        await _ledger(store).last_release()


@pytest.mark.parametrize(
    "mutate",
    [
        lambda d: d.pop("holder"),
        lambda d: d.update(surprise=1),
        lambda d: d.update(schema=99),
        lambda d: d.update(outcome="maybe"),
        lambda d: d.update(started_at="yesterday"),
    ],
    ids=["missing", "unknown", "schema", "outcome", "time"],
)
def test_a_record_that_is_not_exactly_one_is_corrupt(mutate):
    import json

    document = json.loads(_record().to_bytes())
    mutate(document)
    with pytest.raises(ReleaseRecordCorruptError):
        ReleaseRecord.from_bytes(json.dumps(document).encode(), where="x")


@pytest.mark.parametrize(
    "changes, required",
    [
        ({}, False),
        ({"submit_intent_at": START}, True),
        ({"submit_intent_at": START, "execution": "job-1"}, True),
        ({"submit_intent_at": START, "outcome": ReleaseOutcome.FAILED_HOLD}, True),
        ({"submit_intent_at": START, "outcome": ReleaseOutcome.LOCK_LOST}, True),
        ({"submit_intent_at": START, "outcome": ReleaseOutcome.SUCCEEDED}, False),
        (
            {
                "submit_intent_at": START,
                "outcome": ReleaseOutcome.FAILED_HOLD,
                "operator_clear": operator_clear_value(operator="op", note="ok", token=3, at=START),
            },
            False,
        ),
        ({"outcome": ReleaseOutcome.ABORTED}, False),
    ],
    ids=["no-intent", "intent", "intent-and-id", "held", "lost", "succeeded", "cleared", "aborted"],
)
def test_only_an_intent_without_success_or_a_clear_needs_an_operator(changes, required):
    assert _record(**changes).requires_operator is required


def test_a_record_description_names_the_intent_and_its_execution():
    text = describe_record(_record(submit_intent_at=START))
    assert RELEASE in text and "submit intent for job frinz-migrate" in text
    assert "no execution id" in text


async def test_the_writer_advances_from_the_last_confirmed_record(store):
    ledger = _ledger(store)
    entry = await ledger.create(_record())
    clock = iter([START + timedelta(seconds=n) for n in range(1, 5)])
    writer = ReleaseRecordWriter(ledger, entry, clock=lambda: next(clock))
    await writer.advance(phase=ReleasePhase.SNAPSHOT)
    store.inject("write_if_version_matches", FakeTransportError("reset"), key=RECORD_KEY)
    with pytest.raises(ReleaseRecordUncertainError):
        await writer.advance(phase=ReleasePhase.QUIESCE)
    assert writer.record.phase is ReleasePhase.SNAPSHOT
    stored = (await ledger.read(RELEASE)).record
    assert stored.phase is ReleasePhase.SNAPSHOT
    assert stored.updated_at == datetime(2026, 12, 18, 12, 0, 1, tzinfo=timezone.utc)
