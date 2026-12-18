"""The deploy release lock (#4412 L4, rv-4412-1 item 5, X3, X4, Q6).

Every test runs the one lock implementation against an in-memory
``ObjectStore`` that keeps the SDK's contract, under both version rules:
unique per write (GCS, Azure) and derived from content (S3), where storing
earlier bytes again brings back their version.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from typing import ClassVar, Optional

import pytest
from kestrel_sdk.objectstore import (
    ObjectAlreadyExistsError,
    ObjectNotFoundError,
    ObjectStat,
    ObjectStore,
    ObjectStoreError,
    VersionMismatchError,
)

from kestrel_sovereign.features.deploy.lock import (
    DEFAULT_LOCK_TIMING,
    LOCK_RENEWAL_INTERVAL,
    LOCK_SKEW_MARGIN,
    LOCK_STORE_CALL_TIMEOUT,
    LOCK_TTL,
    MAX_CLOCK_SKEW,
    MAX_MUTATING_CALL,
    DeployLock,
    DeployLockContendedError,
    DeployLockCorruptError,
    DeployLockError,
    DeployLockFailedHoldError,
    DeployLockHeldError,
    DeployLockLocationError,
    DeployLockLostError,
    DeployLockNotHeldError,
    DeployLockTarget,
    DeployLockUncertainError,
    LockRecord,
    LockState,
    LockTiming,
    clear_failed_hold,
    read_deploy_lock,
)
from kestrel_sovereign.features.deploy.models import DeployManagerError

KEY = "locks/prod"
START = datetime(2026, 12, 18, 12, 0, tzinfo=timezone.utc)


# ---------------------------------------------------------------------------
# An ObjectStore that keeps the contract, with fault injection
# ---------------------------------------------------------------------------


@dataclass
class _Fault:
    operation: str
    error: BaseException
    land: bool
    deferred: bool = False


@dataclass
class _Object:
    data: bytes
    version: str


class FakeObjectStore:
    """In-memory ObjectStore. Subclasses declare the version rule."""

    versions_unique_per_write: ClassVar[bool]

    def __init__(self) -> None:
        self._objects: dict[str, _Object] = {}
        self._generation = 0
        self._mutex = threading.Lock()
        self._faults: list[_Fault] = []
        self.before: dict[str, Callable[[], None]] = {}
        self.calls: list[str] = []
        self.stored: list[bytes] = []
        self._deferred: list[tuple[str, bytes, Callable[[Optional[_Object]], bool]]] = []

    # Test controls ---------------------------------------------------------

    def inject(self, operation: str, error: BaseException, *, land: bool = False, deferred: bool = False) -> None:
        """Make the next ``operation`` call raise ``error``.

        For a write, ``land=True`` stores its bytes first (when its
        precondition holds) and then raises: the response was lost.
        ``deferred=True`` raises at once and keeps the request, which
        :meth:`land_deferred` applies later, precondition and all: a client
        thread the caller gave up on, still sending.
        """
        self._faults.append(_Fault(operation, error, land, deferred))

    def land_deferred(self) -> bool:
        """Apply the oldest deferred write if its precondition still holds."""
        key, data, allowed = self._deferred.pop(0)
        with self._mutex:
            if not allowed(self._objects.get(key)):
                return False
            self._put(key, data)
            return True

    def raw(self, key: str = KEY) -> Optional[bytes]:
        found = self._objects.get(key)
        return None if found is None else found.data

    def record(self, key: str = KEY) -> LockRecord:
        return LockRecord.from_bytes(self._objects[key].data, where="fake")

    def put_raw(self, data: bytes, key: str = KEY) -> None:
        with self._mutex:
            self._put(key, data)

    def writes(self) -> int:
        return sum(call in ("save_if_absent", "write_if_version_matches", "save") for call in self.calls)

    # Internals -------------------------------------------------------------

    def _version(self, data: bytes) -> str:
        if self.versions_unique_per_write:
            self._generation += 1
            return str(self._generation)
        return '"' + hashlib.md5(data).hexdigest() + '"'

    def _put(self, key: str, data: bytes) -> ObjectStat:
        version = self._version(data)
        self._objects[key] = _Object(data, version)
        self.stored.append(data)
        return ObjectStat(version=version, size=len(data), metadata={})

    def _enter(self, operation: str) -> Optional[_Fault]:
        self.calls.append(operation)
        hook = self.before.get(operation)
        if hook is not None:
            hook()
        for index, fault in enumerate(self._faults):
            if fault.operation == operation:
                return self._faults.pop(index)
        return None

    def _write(self, operation: str, key: str, data: bytes, allowed: Callable[[Optional[_Object]], bool], refusal: BaseException) -> ObjectStat:
        assert isinstance(data, bytes)
        fault = self._enter(operation)
        with self._mutex:
            if fault is not None and fault.deferred:
                self._deferred.append((key, data, allowed))
                raise fault.error
            if fault is not None and not fault.land:
                raise fault.error
            if not allowed(self._objects.get(key)):
                raise refusal
            stat = self._put(key, data)
        if fault is not None:
            raise fault.error
        return stat

    # The ObjectStore protocol ----------------------------------------------

    def load(self, key: str) -> bytes:
        fault = self._enter("load")
        if fault is not None:
            raise fault.error
        with self._mutex:
            found = self._objects.get(key)
            if found is None:
                raise ObjectNotFoundError(key)
            return found.data

    def load_if_exists(self, key: str) -> Optional[bytes]:
        try:
            return self.load(key)
        except ObjectNotFoundError:
            return None

    def save(self, key: str, data: bytes, *, content_type: Optional[str] = None, metadata: Optional[Mapping[str, str]] = None) -> ObjectStat:
        return self._write("save", key, data, lambda current: True, AssertionError())

    def save_if_absent(self, key: str, data: bytes, *, content_type: Optional[str] = None, metadata: Optional[Mapping[str, str]] = None) -> ObjectStat:
        return self._write(
            "save_if_absent", key, data, lambda current: current is None, ObjectAlreadyExistsError(key)
        )

    def write_if_version_matches(self, key: str, data: bytes, *, expected_version: str, content_type: Optional[str] = None, metadata: Optional[Mapping[str, str]] = None) -> ObjectStat:
        return self._write(
            "write_if_version_matches",
            key,
            data,
            lambda current: current is not None and current.version == expected_version,
            VersionMismatchError(key, expected_version),
        )

    def delete(self, key: str) -> None:
        self.calls.append("delete")
        with self._mutex:
            self._objects.pop(key, None)

    def delete_prefix(self, prefix: str) -> int:
        keys = [key for key in self._objects if key.startswith(prefix)]
        for key in keys:
            self.delete(key)
        return len(keys)

    def presigned_url(self, key: str, *, expires_in: timedelta) -> str:
        return f"fake://{key}?signed"

    def durable_url(self, key: str) -> str:
        return f"fake://{key}"

    def head(self, key: str) -> Optional[ObjectStat]:
        fault = self._enter("head")
        if fault is not None:
            raise fault.error
        with self._mutex:
            found = self._objects.get(key)
            if found is None:
                return None
            return ObjectStat(version=found.version, size=len(found.data), metadata={})

    def stat(self, key: str) -> ObjectStat:
        found = self.head(key)
        if found is None:
            raise ObjectNotFoundError(key)
        return found


class UniqueVersionStore(FakeObjectStore):
    """GCS and Azure: every write makes a new version."""

    versions_unique_per_write: ClassVar[bool] = True


class ContentVersionStore(FakeObjectStore):
    """S3: the version is derived from the bytes (an MD5 ETag)."""

    versions_unique_per_write: ClassVar[bool] = False


class FakeTransportError(Exception):
    """Stands in for a provider client's own failure (azure.core, google.api_core)."""


class FakeClock:
    """A wall clock and a monotonic clock that tests move by hand."""

    def __init__(self, start: datetime = START) -> None:
        self.now = start
        self.ticks = 1000.0

    def wall(self) -> datetime:
        return self.now

    def mono(self) -> float:
        return self.ticks

    def advance(self, delta: timedelta) -> None:
        self.now += delta
        self.ticks += delta.total_seconds()

    def host_sleep(self, delta: timedelta) -> None:
        """A host that sleeps: the wall clock moves and the monotonic clock does not."""
        self.now += delta


@pytest.fixture(params=[UniqueVersionStore, ContentVersionStore], ids=["unique-versions", "content-versions"])
def store(request: pytest.FixtureRequest) -> FakeObjectStore:
    return request.param()


def target_for(store: FakeObjectStore) -> DeployLockTarget:
    return DeployLockTarget(store, KEY, f"fake://{KEY}", (FakeTransportError,))


def lock_for(store: FakeObjectStore, holder: str, clock: FakeClock, timing: LockTiming = DEFAULT_LOCK_TIMING) -> DeployLock:
    return DeployLock(
        target_for(store), holder=holder, timing=timing, wall_clock=clock.wall, monotonic=clock.mono
    )


# ---------------------------------------------------------------------------
# Q6: the numbers, and the inequalities they must keep
# ---------------------------------------------------------------------------


def test_q6_numbers_are_pinned():
    assert MAX_CLOCK_SKEW == timedelta(seconds=30)
    assert LOCK_SKEW_MARGIN == timedelta(seconds=60)
    assert MAX_MUTATING_CALL == timedelta(minutes=10)
    assert LOCK_TTL == timedelta(minutes=15)
    assert LOCK_RENEWAL_INTERVAL == timedelta(seconds=30)
    assert LOCK_STORE_CALL_TIMEOUT == timedelta(seconds=20)
    assert DEFAULT_LOCK_TIMING == LockTiming()
    assert DEFAULT_LOCK_TIMING.hold_window == timedelta(minutes=4)


def test_q6_numbers_keep_the_inequalities_the_ruling_requires():
    timing = DEFAULT_LOCK_TIMING
    # The skew margin covers the stated clock-skew bound.
    assert timing.skew_margin >= timing.max_clock_skew
    # The TTL is longer than the longest mutating call plus the skew margin.
    assert timing.ttl > timing.max_mutating_call + timing.skew_margin
    # The TTL is much longer than the renewal interval.
    assert timing.ttl >= 30 * timing.renewal_interval
    # A healthy holder renews long before its hold window closes.
    assert timing.hold_window > timing.renewal_interval + timing.store_call_timeout


def test_a_mutation_started_in_the_window_ends_before_anyone_can_take_over():
    timing = DEFAULT_LOCK_TIMING
    issued = START
    last_mutation_ends = issued + timing.hold_window + timing.max_mutating_call
    # A contender whose clock runs MAX_CLOCK_SKEW ahead takes over at the
    # earliest when its clock passes expires_at + skew margin.
    earliest_takeover = issued + timing.ttl + timing.skew_margin - timing.max_clock_skew
    assert last_mutation_ends < earliest_takeover


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"skew_margin": timedelta(seconds=10)}, "clock-skew bound"),
        ({"ttl": timedelta(minutes=11)}, "hold window"),
        ({"renewal_interval": timedelta(minutes=4)}, "hold window"),
        ({"ttl": timedelta(0)}, "positive"),
    ],
)
def test_lock_timing_refuses_numbers_that_break_the_inequalities(overrides, message):
    with pytest.raises(ValueError, match=message):
        LockTiming(**overrides)


# ---------------------------------------------------------------------------
# Acquire, contention, expiry takeover
# ---------------------------------------------------------------------------


async def test_first_acquisition_creates_the_record_with_token_one(store):
    clock = FakeClock()
    lock = lock_for(store, "runner-a", clock)

    record = await lock.acquire("rel-1")

    assert store.calls.count("save_if_absent") == 1
    assert store.record() == record
    assert record.state is LockState.HELD
    assert (record.holder, record.release_id, record.token, record.seq) == ("runner-a", "rel-1", 1, 0)
    assert record.expires_at == START + LOCK_TTL
    assert lock.assert_held() == 1
    document = json.loads(store.raw())
    assert document["schema"] == 1 and len(document["nonce"]) == 32


async def test_a_held_lock_refuses_another_holder_by_name(store):
    clock = FakeClock()
    await lock_for(store, "runner-a", clock).acquire("rel-1")

    with pytest.raises(DeployLockHeldError, match="runner-a") as refused:
        await lock_for(store, "runner-b", clock).acquire("rel-2")

    assert refused.value.record.release_id == "rel-1"
    assert isinstance(refused.value, DeployManagerError)
    assert store.record().holder == "runner-a"


async def test_two_holders_racing_for_an_absent_lock_get_exactly_one_lease(store):
    clock = FakeClock()
    both_read = threading.Barrier(2, timeout=5)
    store.before["save_if_absent"] = both_read.wait
    a, b = lock_for(store, "runner-a", clock), lock_for(store, "runner-b", clock)

    results = await asyncio.gather(a.acquire("rel-a"), b.acquire("rel-b"), return_exceptions=True)

    held = [result for result in results if isinstance(result, LockRecord)]
    refused = [result for result in results if isinstance(result, DeployLockHeldError)]
    assert len(held) == 1 and len(refused) == 1
    assert store.record() == held[0]
    assert store.calls.count("save_if_absent") == 2


async def test_two_holders_racing_for_a_released_lock_get_exactly_one_lease(store):
    clock = FakeClock()
    first = lock_for(store, "runner-a", clock)
    await first.acquire("rel-1")
    await first.release()
    both_read = threading.Barrier(2, timeout=5)
    store.before["write_if_version_matches"] = both_read.wait
    a, b = lock_for(store, "runner-b", clock), lock_for(store, "runner-c", clock)

    results = await asyncio.gather(a.acquire("rel-2"), b.acquire("rel-3"), return_exceptions=True)

    held = [result for result in results if isinstance(result, LockRecord)]
    refused = [result for result in results if isinstance(result, DeployLockHeldError)]
    assert len(held) == 1 and len(refused) == 1
    assert held[0].token == 2
    assert store.record() == held[0]


async def test_an_unreleased_lease_is_taken_over_only_after_expiry_plus_the_skew_margin(store):
    holder_clock, contender_clock = FakeClock(), FakeClock()
    holder = lock_for(store, "runner-a", holder_clock)
    await holder.acquire("rel-1")
    contender = lock_for(store, "runner-b", contender_clock)

    contender_clock.advance(LOCK_TTL + LOCK_SKEW_MARGIN)
    with pytest.raises(DeployLockHeldError):
        await contender.acquire("rel-2")

    contender_clock.advance(timedelta(microseconds=1))
    record = await contender.acquire("rel-2")

    assert record.token == 2
    assert store.record().holder == "runner-b"


async def test_a_stalled_holder_cannot_renew_or_release_over_a_takeover(store):
    holder_clock, contender_clock = FakeClock(), FakeClock()
    holder = lock_for(store, "runner-a", holder_clock)
    await holder.acquire("rel-1")
    contender_clock.advance(LOCK_TTL + LOCK_SKEW_MARGIN + timedelta(seconds=1))
    taken = await lock_for(store, "runner-b", contender_clock).acquire("rel-2")

    # The stalled holder's clocks never moved: only the store can stop it.
    with pytest.raises(DeployLockLostError):
        await holder.renew()
    with pytest.raises(DeployLockLostError):
        holder.assert_held()
    with pytest.raises(DeployLockLostError):
        await holder.release()
    assert store.record() == taken


async def test_the_holders_own_window_closes_before_a_contender_may_take_over(store):
    clock = FakeClock()
    lock = lock_for(store, "runner-a", clock)
    await lock.acquire("rel-1")

    clock.advance(DEFAULT_LOCK_TIMING.hold_window)
    assert lock.assert_held() == 1
    clock.advance(timedelta(microseconds=1))
    with pytest.raises(DeployLockLostError, match="hold window"):
        lock.assert_held()
    # Lost for good: a later renewal does not bring it back.
    with pytest.raises(DeployLockLostError):
        await lock.renew()


async def test_a_host_sleep_closes_the_window_although_the_monotonic_clock_stopped(store):
    clock = FakeClock()
    lock = lock_for(store, "runner-a", clock)
    await lock.acquire("rel-1")

    clock.host_sleep(DEFAULT_LOCK_TIMING.hold_window + timedelta(seconds=1))

    with pytest.raises(DeployLockLostError):
        lock.assert_held()


async def test_a_renewal_extends_the_window_and_the_expiry(store):
    clock = FakeClock()
    lock = lock_for(store, "runner-a", clock)
    await lock.acquire("rel-1")
    clock.advance(timedelta(minutes=3))

    record = await lock.renew()

    assert record.seq == 1 and record.expires_at == START + timedelta(minutes=3) + LOCK_TTL
    assert store.record() == record
    clock.advance(timedelta(minutes=3))
    assert lock.assert_held() == 1


# ---------------------------------------------------------------------------
# Lost renewals stop mutation
# ---------------------------------------------------------------------------


async def test_a_refused_renewal_loses_the_lease_and_blocks_mutation(store):
    clock = FakeClock()
    lock = lock_for(store, "runner-a", clock)
    await lock.acquire("rel-1")
    interloper = replace(store.record(), holder="someone-else", nonce="f" * 32)
    store.put_raw(interloper.to_bytes())

    with pytest.raises(DeployLockLostError, match="someone-else"):
        await lock.renew()
    with pytest.raises(DeployLockLostError):
        lock.assert_held()
    assert store.record() == interloper


@pytest.mark.parametrize("error", [TimeoutError("lost"), FakeTransportError("503"), ObjectStoreError("odd")])
async def test_an_unconfirmed_renewal_loses_the_lease_and_is_not_reissued(store, error):
    clock = FakeClock()
    lock = lock_for(store, "runner-a", clock)
    acquired = await lock.acquire("rel-1")
    store.inject("write_if_version_matches", error)

    with pytest.raises(DeployLockLostError):
        await lock.renew()

    with pytest.raises(DeployLockLostError):
        lock.assert_held()
    assert store.calls.count("write_if_version_matches") == 1
    assert store.record() == acquired


async def test_a_renewal_whose_read_back_also_fails_loses_the_lease(store):
    clock = FakeClock()
    lock = lock_for(store, "runner-a", clock)
    await lock.acquire("rel-1")
    store.inject("write_if_version_matches", TimeoutError(), land=True)
    store.inject("head", OSError("network down"))

    with pytest.raises(DeployLockLostError) as lost:
        await lock.renew()

    assert isinstance(lost.value.__cause__, DeployLockUncertainError)
    with pytest.raises(DeployLockLostError):
        lock.assert_held()


async def test_a_renewal_that_fails_unclassified_still_loses_the_lease(store):
    clock = FakeClock()
    lock = lock_for(store, "runner-a", clock)
    await lock.acquire("rel-1")
    store.inject("write_if_version_matches", RuntimeError("a defect"))

    with pytest.raises(RuntimeError, match="a defect"):
        await lock.renew()

    with pytest.raises(DeployLockLostError, match="did not complete"):
        lock.assert_held()


# ---------------------------------------------------------------------------
# X3: uncertain writes are read back, never re-issued
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("error", [TimeoutError("lost"), FakeTransportError("reset")])
async def test_an_acquisition_that_landed_despite_an_error_is_held(store, error):
    clock = FakeClock()
    store.inject("save_if_absent", error, land=True)
    lock = lock_for(store, "runner-a", clock)

    record = await lock.acquire("rel-1")

    assert store.record() == record
    assert lock.assert_held() == 1
    assert store.writes() == 1


@pytest.mark.parametrize("error", [TimeoutError("lost"), FakeTransportError("reset")])
async def test_an_acquisition_that_did_not_land_is_not_held_and_not_reissued(store, error):
    clock = FakeClock()
    store.inject("save_if_absent", error)
    lock = lock_for(store, "runner-a", clock)

    with pytest.raises(DeployLockUncertainError, match="may still land") as uncertain:
        await lock.acquire("rel-1")

    assert uncertain.value.__cause__ is not None
    assert store.raw() is None
    assert store.writes() == 1
    with pytest.raises(DeployLockNotHeldError):
        lock.assert_held()


async def test_an_acquisition_whose_read_back_fails_is_reported_not_held(store):
    clock = FakeClock()
    store.inject("save_if_absent", TimeoutError(), land=True)
    # Fail the read-back, not the read the acquisition starts with.
    store.before["save_if_absent"] = lambda: store.inject("head", OSError("network down"))
    lock = lock_for(store, "runner-a", clock)

    with pytest.raises(DeployLockUncertainError, match="not held"):
        await lock.acquire("rel-1")

    with pytest.raises(DeployLockNotHeldError):
        lock.assert_held()
    assert store.writes() == 1


async def test_a_refusal_of_our_own_retried_write_is_resolved_by_read_back(store):
    """A client that retried after losing a response reports a refusal of its own write."""
    clock = FakeClock()
    lock = lock_for(store, "runner-a", clock)
    await lock.acquire("rel-1")
    store.inject("write_if_version_matches", VersionMismatchError(KEY, "earlier"), land=True)

    record = await lock.renew()

    assert store.record() == record
    assert lock.assert_held() == 1


async def test_an_acquisition_refused_by_a_writer_that_left_no_holder_is_contended(store):
    clock = FakeClock()
    first = lock_for(store, "runner-a", clock)
    await first.acquire("rel-1")
    await first.release()
    released = store.raw()

    def another_writer_changes_it() -> None:
        store.before.pop("write_if_version_matches")
        rewritten = replace(LockRecord.from_bytes(released, where="fake"), nonce="e" * 32)
        store.put_raw(rewritten.to_bytes())

    store.before["write_if_version_matches"] = another_writer_changes_it

    with pytest.raises(DeployLockContendedError):
        await lock_for(store, "runner-b", clock).acquire("rel-2")


async def test_an_acquisition_that_fails_unclassified_propagates_and_holds_nothing(store):
    clock = FakeClock()
    store.inject("save_if_absent", RuntimeError("a defect"))
    lock = lock_for(store, "runner-a", clock)

    with pytest.raises(RuntimeError, match="a defect"):
        await lock.acquire("rel-1")

    with pytest.raises(DeployLockNotHeldError):
        lock.assert_held()


# ---------------------------------------------------------------------------
# ABA on content-derived versions, and token monotonicity
# ---------------------------------------------------------------------------


async def test_a_stale_holder_cannot_revalidate_after_the_lock_is_recreated_with_identical_fields(store):
    """Delete and recreate restarts the token; the nonce keeps the bytes, and the version, new.

    Both acquisitions use the same holder, release id and frozen clock, so
    every field but the nonce matches. On a content-versioned store the old
    holder's version would come back if the bytes did.
    """
    clock = FakeClock()
    stale = lock_for(store, "runner-a", clock)
    first = await stale.acquire("rel-1")
    store.delete(KEY)
    fresh = await lock_for(store, "runner-a", clock).acquire("rel-1")

    assert fresh.token == first.token == 1
    with pytest.raises(DeployLockLostError):
        await stale.renew()
    assert store.record() == fresh


async def test_every_write_stores_bytes_the_key_never_held_before(store):
    clock = FakeClock()
    a = lock_for(store, "runner-a", clock)
    await a.acquire("rel-1")
    for _ in range(3):
        await a.renew()
    await a.release()
    b = lock_for(store, "runner-a", clock)
    await b.acquire("rel-1")
    await b.renew()
    await b.fail_hold("migration outcome unknown")
    held = store.record()
    await clear_failed_hold(target_for(store), token=held.token, operator="ops", note="checked", wall_clock=clock.wall)
    await lock_for(store, "runner-a", clock).acquire("rel-1")

    assert len(store.stored) == len(set(store.stored)) == 10


async def test_release_keeps_the_record_and_its_token_so_tokens_only_grow(store):
    clock = FakeClock()
    tokens = []
    for holder in ("runner-a", "runner-b", "runner-a"):
        lock = lock_for(store, holder, clock)
        tokens.append((await lock.acquire(f"rel-{holder}")).token)
        released = await lock.release()
        assert released.state is LockState.RELEASED and released.token == tokens[-1]
        assert store.record() == released

    assert tokens == [1, 2, 3]
    assert "delete" not in store.calls
    assert store.calls.count("save_if_absent") == 1


async def test_a_takeover_continues_the_token(store):
    clock = FakeClock()
    await lock_for(store, "runner-a", clock).acquire("rel-1")
    clock.advance(LOCK_TTL + LOCK_SKEW_MARGIN + timedelta(seconds=1))

    record = await lock_for(store, "runner-b", clock).acquire("rel-2")

    assert record.token == 2


async def test_a_lock_instance_acquires_once(store):
    clock = FakeClock()
    lock = lock_for(store, "runner-a", clock)
    await lock.acquire("rel-1")
    await lock.release()

    with pytest.raises(DeployLockError, match="acquires once"):
        await lock.acquire("rel-2")
    with pytest.raises(DeployLockNotHeldError):
        lock.assert_held()


# ---------------------------------------------------------------------------
# failed_hold and the operator's clear
# ---------------------------------------------------------------------------


async def test_failed_hold_never_expires_and_only_a_named_clear_releases_it(store):
    clock = FakeClock()
    lock = lock_for(store, "runner-a", clock)
    await lock.acquire("rel-1")
    held = await lock.fail_hold("migration submitted, outcome unknown")
    clock.advance(timedelta(days=30))

    with pytest.raises(DeployLockFailedHoldError, match="operator") as refused:
        await lock_for(store, "runner-b", clock).acquire("rel-2")
    assert refused.value.record == held
    with pytest.raises(DeployLockNotHeldError):
        lock.assert_held()

    with pytest.raises(DeployLockError, match="not 7"):
        await clear_failed_hold(target_for(store), token=7, operator="ops", note="x", wall_clock=clock.wall)
    cleared = await clear_failed_hold(
        target_for(store), token=held.token, operator="ops", note="schema checked", wall_clock=clock.wall
    )

    assert cleared.state is LockState.RELEASED and cleared.token == held.token
    assert (await lock_for(store, "runner-b", clock).acquire("rel-2")).token == held.token + 1


async def test_clear_refuses_a_lock_that_is_not_in_failed_hold(store):
    clock = FakeClock()
    with pytest.raises(DeployLockError, match="absent"):
        await clear_failed_hold(target_for(store), token=1, operator="ops", note="x", wall_clock=clock.wall)
    await lock_for(store, "runner-a", clock).acquire("rel-1")
    with pytest.raises(DeployLockError, match="not in failed_hold"):
        await clear_failed_hold(target_for(store), token=1, operator="ops", note="x", wall_clock=clock.wall)


async def test_read_deploy_lock_reports_the_record_or_confirmed_absence(store):
    clock = FakeClock()
    assert await read_deploy_lock(target_for(store)) is None
    record = await lock_for(store, "runner-a", clock).acquire("rel-1")
    assert await read_deploy_lock(target_for(store)) == record


async def test_release_after_a_lost_lease_lands_when_no_one_wrote_since(store):
    clock = FakeClock()
    lock = lock_for(store, "runner-a", clock)
    await lock.acquire("rel-1")
    clock.advance(DEFAULT_LOCK_TIMING.hold_window + timedelta(seconds=1))
    with pytest.raises(DeployLockLostError):
        lock.assert_held()

    released = await lock.release()

    assert store.record() == released and released.state is LockState.RELEASED


async def _lose_to_a_renewal_that_lands_late(store: FakeObjectStore, lock: DeployLock) -> LockRecord:
    """A renewal times out, is read back as not landed, and then lands."""
    store.inject("write_if_version_matches", TimeoutError("abandoned"), deferred=True)
    with pytest.raises(DeployLockLostError):
        await lock.renew()
    assert store.land_deferred()
    late = store.record()
    assert late.state is LockState.HELD and late.seq == 1
    return late


async def test_fail_hold_is_recorded_over_this_acquisitions_own_late_renewal(store):
    """Review P1: a fail_hold refused by our own late write must still be recorded."""
    clock = FakeClock()
    lock = lock_for(store, "runner-a", clock)
    await lock.acquire("rel-1")
    late = await _lose_to_a_renewal_that_lands_late(store, lock)

    held = await lock.fail_hold("migration submitted, outcome unknown")

    assert store.record() == held
    assert held.state is LockState.FAILED_HOLD and held.seq == late.seq + 1
    clock.advance(LOCK_TTL + LOCK_SKEW_MARGIN + timedelta(minutes=1))
    with pytest.raises(DeployLockFailedHoldError):
        await lock_for(store, "runner-b", clock).acquire("rel-2")


async def test_release_is_recorded_over_this_acquisitions_own_late_renewal(store):
    clock = FakeClock()
    lock = lock_for(store, "runner-a", clock)
    await lock.acquire("rel-1")
    await _lose_to_a_renewal_that_lands_late(store, lock)

    released = await lock.release()

    assert store.record() == released and released.state is LockState.RELEASED
    assert (await lock_for(store, "runner-b", clock).acquire("rel-2")).token == 2


async def test_fail_hold_does_not_write_over_another_acquisition(store):
    clock = FakeClock()
    lock = lock_for(store, "runner-a", clock)
    await lock.acquire("rel-1")
    clock.advance(LOCK_TTL + LOCK_SKEW_MARGIN + timedelta(seconds=1))
    taken = await lock_for(store, "runner-b", clock).acquire("rel-2")

    with pytest.raises(DeployLockLostError, match="runner-b"):
        await lock.fail_hold("too late")

    assert store.record() == taken


def _stored_states(store: FakeObjectStore, state: LockState) -> int:
    return sum(json.loads(data)["state"] == state.value for data in store.stored)


async def test_fail_hold_is_tried_again_while_its_write_has_not_landed(store):
    """Review P2: a fail_hold that has not landed must not be left to the TTL."""
    clock = FakeClock()
    lock = lock_for(store, "runner-a", clock, FAST)
    await lock.acquire("rel-1")
    store.inject("write_if_version_matches", TimeoutError("abandoned"), deferred=True)

    held = await lock.fail_hold("migration submitted, outcome unknown")

    assert store.record() == held and held.state is LockState.FAILED_HOLD
    assert store.calls.count("write_if_version_matches") == 2
    # The first attempt, arriving now, finds the record already moved on.
    assert not store.land_deferred()
    assert store.record() == held
    clock.advance(FAST.ttl + FAST.skew_margin + timedelta(seconds=1))
    with pytest.raises(DeployLockFailedHoldError):
        await lock_for(store, "runner-b", clock, FAST).acquire("rel-2")


@pytest.mark.parametrize("landed", [False, True], ids=["not-landed", "landed"])
async def test_fail_hold_is_tried_again_while_its_outcome_cannot_be_read(store, landed):
    clock = FakeClock()
    lock = lock_for(store, "runner-a", clock, FAST)
    await lock.acquire("rel-1")
    store.inject("write_if_version_matches", FakeTransportError("503"), land=landed)
    store.inject("head", OSError("network down"))

    held = await lock.fail_hold("migration failed")

    assert store.record() == held and held.state is LockState.FAILED_HOLD
    # Two attempts, and exactly one of them stored a failed_hold.
    assert store.calls.count("write_if_version_matches") == 2
    assert _stored_states(store, LockState.FAILED_HOLD) == 1


async def test_fail_hold_that_cannot_be_confirmed_by_the_takeover_point_raises(store):
    clock = FakeClock()
    lock = lock_for(store, "runner-a", clock, FAST)
    acquired = await lock.acquire("rel-1")

    def store_down() -> None:
        clock.advance(timedelta(seconds=4))
        store.inject("write_if_version_matches", FakeTransportError("503"))
        store.inject("head", OSError("network down"))

    store.before["write_if_version_matches"] = store_down

    with pytest.raises(DeployLockUncertainError, match="before its lease may be taken over"):
        await lock.fail_hold("migration failed")

    # Attempts at +4 s and +8 s are retried; at +12 s the takeover point
    # (+10 s TTL, +1 s margin) has passed.
    assert store.calls.count("write_if_version_matches") == 3
    assert store.record() == acquired


async def test_release_does_not_write_over_a_failed_hold_that_landed_late(store):
    clock = FakeClock()
    lock = lock_for(store, "runner-a", clock, FAST)
    await lock.acquire("rel-1")
    clock.advance(FAST.ttl + FAST.skew_margin + timedelta(seconds=1))
    store.inject("write_if_version_matches", TimeoutError("abandoned"), deferred=True)
    with pytest.raises(DeployLockUncertainError, match="before its lease may be taken over"):
        await lock.fail_hold("migration failed")
    assert store.land_deferred()
    failed = store.record()
    assert failed.state is LockState.FAILED_HOLD

    with pytest.raises(DeployLockLostError, match="failed_hold"):
        await lock.release()

    assert store.record() == failed


async def test_a_release_that_has_not_landed_is_not_reissued(store):
    clock = FakeClock()
    lock = lock_for(store, "runner-a", clock)
    acquired = await lock.acquire("rel-1")
    store.inject("write_if_version_matches", FakeTransportError("503"))

    with pytest.raises(DeployLockUncertainError, match="has not landed"):
        await lock.release()

    assert store.calls.count("write_if_version_matches") == 1
    assert store.record() == acquired
    with pytest.raises(DeployLockLostError):
        lock.assert_held()


async def test_a_restored_older_record_of_this_acquisition_is_not_written_over(store):
    """Our own record at a lower seq is not a late renewal: something rolled it back."""
    clock = FakeClock()
    lock = lock_for(store, "runner-a", clock)
    acquired = await lock.acquire("rel-1")
    await lock.renew()
    store.put_raw(acquired.to_bytes())

    with pytest.raises(DeployLockLostError):
        await lock.release()

    assert store.record() == acquired


async def test_release_writes_over_its_own_late_renewal_only_once(store):
    clock = FakeClock()
    lock = lock_for(store, "runner-a", clock)
    await lock.acquire("rel-1")
    late_writes = 0

    def another_late_renewal() -> None:
        nonlocal late_writes
        late_writes += 1
        if late_writes > 3:
            raise AssertionError("release kept writing over late renewals")
        current = store.record()
        store.put_raw(replace(current, seq=current.seq + 1).to_bytes())

    store.before["write_if_version_matches"] = another_late_renewal

    with pytest.raises(DeployLockLostError):
        await lock.release()

    assert late_writes == 2
    assert store.record().state is LockState.HELD


async def test_a_release_whose_outcome_was_unknown_can_be_retried(store):
    clock = FakeClock()
    lock = lock_for(store, "runner-a", clock)
    await lock.acquire("rel-1")
    store.inject("write_if_version_matches", TimeoutError(), land=True)
    store.inject("head", OSError("network down"))
    with pytest.raises(DeployLockUncertainError):
        await lock.release()

    clock.advance(timedelta(seconds=5))
    released = await lock.release()

    assert released == store.record() and released.state is LockState.RELEASED


# ---------------------------------------------------------------------------
# X4: reads raise; absent only when the store says so
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("operation", ["head", "load"])
@pytest.mark.parametrize("error", [OSError("unreachable"), FakeTransportError("403")])
async def test_a_failed_read_raises_and_writes_nothing(store, operation, error):
    clock = FakeClock()
    await lock_for(store, "runner-a", clock).acquire("rel-1")
    writes = store.writes()

    store.inject(operation, error)
    with pytest.raises(DeployLockUncertainError):
        await lock_for(store, "runner-b", clock).acquire("rel-2")
    store.inject(operation, error)
    with pytest.raises(DeployLockUncertainError):
        await read_deploy_lock(target_for(store))

    assert store.writes() == writes


async def test_a_record_changing_during_a_read_is_read_again(store):
    clock = FakeClock()
    first = lock_for(store, "runner-a", clock)
    await first.acquire("rel-1")
    await first.release()
    later = replace(store.record(), nonce="d" * 32)

    def write_between_reads() -> None:
        store.before.pop("load")
        store.put_raw(later.to_bytes())

    store.before["load"] = write_between_reads

    assert await read_deploy_lock(target_for(store)) == later


async def test_a_record_that_never_settles_is_uncertain(store):
    clock = FakeClock()
    await lock_for(store, "runner-a", clock).acquire("rel-1")
    record = store.record()
    counter = iter(range(1, 100))

    def keep_writing() -> None:
        store.put_raw(replace(record, seq=next(counter)).to_bytes())

    store.before["load"] = keep_writing

    with pytest.raises(DeployLockUncertainError, match="changed during"):
        await read_deploy_lock(target_for(store))


@pytest.mark.parametrize(
    "raw",
    [
        b"not json",
        b"[]",
        b'{"schema": 2}',
        json.dumps({"schema": 1}).encode(),
    ],
)
async def test_a_corrupt_record_is_refused_and_never_overwritten(store, raw):
    clock = FakeClock()
    store.put_raw(raw)

    with pytest.raises(DeployLockCorruptError):
        await lock_for(store, "runner-a", clock).acquire("rel-1")

    assert store.raw() == raw


async def test_a_record_of_another_schema_is_refused():
    record = LockRecord(
        state=LockState.HELD,
        holder="a",
        release_id="r",
        token=1,
        nonce="a" * 32,
        seq=0,
        acquired_at=START,
        renewed_at=START,
        expires_at=START,
    )
    document = json.loads(record.to_bytes())
    for schema in (2, True, "1"):
        document["schema"] = schema
        with pytest.raises(DeployLockCorruptError):
            LockRecord.from_bytes(json.dumps(document).encode(), where="x")
    document["schema"] = 1
    assert LockRecord.from_bytes(json.dumps(document).encode(), where="x") == record


# ---------------------------------------------------------------------------
# The target: a declared store, narrow transport errors
# ---------------------------------------------------------------------------


class UndeclaredStore(FakeObjectStore):
    """A store from before SDK 0.59.0: it does not say whether versions repeat."""


def test_a_store_that_does_not_declare_its_version_rule_is_refused():
    with pytest.raises(DeployLockLocationError, match="versions_unique_per_write"):
        DeployLockTarget(UndeclaredStore(), KEY, "fake")


@pytest.mark.parametrize("broad", [Exception, BaseException, ValueError, ObjectStoreError, asyncio.CancelledError])
def test_a_transport_error_class_that_would_catch_refusals_or_defects_is_refused(broad):
    with pytest.raises(ValueError, match="too broad"):
        DeployLockTarget(UniqueVersionStore(), KEY, "fake", (broad,))


def test_a_narrow_transport_error_class_is_accepted():
    target = DeployLockTarget(UniqueVersionStore(), KEY, "fake", (FakeTransportError, ConnectionError))
    assert target.transport_errors == (FakeTransportError, ConnectionError)


def test_the_fakes_keep_the_sdk_protocol():
    assert isinstance(UniqueVersionStore(), ObjectStore)
    assert isinstance(ContentVersionStore(), ObjectStore)
    assert target_for(UniqueVersionStore()).versions_unique_per_write is True
    assert target_for(ContentVersionStore()).versions_unique_per_write is False


@pytest.mark.parametrize("holder", ["", " a", "a\n", "x" * 257, 3])
def test_a_holder_must_be_a_printable_label(holder):
    with pytest.raises((TypeError, ValueError)):
        DeployLock(target_for(UniqueVersionStore()), holder=holder)


# ---------------------------------------------------------------------------
# hold(): renewal in the background, settled on exit
# ---------------------------------------------------------------------------

FAST = LockTiming(
    ttl=timedelta(seconds=10),
    skew_margin=timedelta(seconds=1),
    max_clock_skew=timedelta(milliseconds=500),
    max_mutating_call=timedelta(seconds=5),
    renewal_interval=timedelta(milliseconds=20),
    store_call_timeout=timedelta(seconds=1),
)


def fast_lock(store: FakeObjectStore, holder: str = "runner-a") -> DeployLock:
    return DeployLock(target_for(store), holder=holder, timing=FAST)


def _is_lost(lock: DeployLock) -> bool:
    try:
        lock.assert_held()
    except DeployLockLostError:
        return True
    return False


async def _until(condition: Callable[[], bool]) -> None:
    for _ in range(250):
        if condition():
            return
        await asyncio.sleep(0.01)
    raise AssertionError("condition not reached")


async def test_hold_renews_in_the_background_and_releases_on_exit(store):
    lock = fast_lock(store)

    async with lock.hold("rel-1") as held:
        await _until(lambda: store.record().seq >= 3)
        assert held.assert_held() == 1

    assert store.record().state is LockState.RELEASED
    with pytest.raises(DeployLockNotHeldError):
        lock.assert_held()


async def test_hold_stops_mutation_once_a_background_renewal_is_lost(store):
    lock = fast_lock(store)

    with pytest.raises(DeployLockLostError):
        async with lock.hold("rel-1"):
            store.inject("write_if_version_matches", FakeTransportError("503"))
            while True:
                lock.assert_held()
                await asyncio.sleep(0.01)

    # The renewal never landed, so the record is still this lease's at its
    # last confirmed version, and the unhandled exit leaves it failed.
    assert store.record().state is LockState.FAILED_HOLD


async def test_hold_leaves_failed_hold_when_the_body_raises(store):
    lock = fast_lock(store)

    with pytest.raises(RuntimeError, match="migration"):
        async with lock.hold("rel-1"):
            raise RuntimeError("migration failed")

    assert store.record().state is LockState.FAILED_HOLD


async def test_hold_tries_failed_hold_again_until_it_is_confirmed(store):
    lock = fast_lock(store)

    with pytest.raises(RuntimeError, match="migration"):
        async with lock.hold("rel-1"):
            store.inject("write_if_version_matches", FakeTransportError("503"))
            store.inject("head", OSError("network down"))
            raise RuntimeError("migration failed")

    assert store.record().state is LockState.FAILED_HOLD
    assert _stored_states(store, LockState.FAILED_HOLD) == 1


async def test_hold_surfaces_a_failed_hold_it_could_not_record(store):
    """Review P2: an unrecorded failed_hold reaches the caller, never just a log."""
    clock = FakeClock()
    lock = lock_for(store, "runner-a", clock, FAST)

    def store_down() -> None:
        clock.advance(timedelta(seconds=4))
        store.inject("write_if_version_matches", FakeTransportError("503"))
        store.inject("head", OSError("network down"))

    with pytest.raises(DeployLockUncertainError, match="failed_hold") as raised:
        async with lock.hold("rel-1"):
            store.before["write_if_version_matches"] = store_down
            raise RuntimeError("migration failed")

    chain, pending = [], [raised.value]
    while pending:
        link = pending.pop()
        if link is not None and all(link is not seen for seen in chain):
            chain.append(link)
            pending += [link.__cause__, link.__context__]
    assert any(isinstance(link, RuntimeError) and "migration" in str(link) for link in chain)
    assert store.record().state is LockState.HELD


async def test_hold_finishes_failed_hold_when_cancelled_while_recording_it(store):
    """Review P2: a cancellation during cleanup waits for failed_hold, then propagates."""
    lock = fast_lock(store)
    loop = asyncio.get_running_loop()
    task: asyncio.Task[None]

    def cancel_once() -> None:
        store.before.pop("write_if_version_matches")
        loop.call_soon_threadsafe(task.cancel)

    async def release() -> None:
        async with lock.hold("rel-1"):
            store.inject("write_if_version_matches", FakeTransportError("503"))
            store.inject("head", OSError("network down"))
            store.before["write_if_version_matches"] = cancel_once
            raise RuntimeError("migration failed")

    task = asyncio.create_task(release())
    with pytest.raises(asyncio.CancelledError):
        await task

    assert store.record().state is LockState.FAILED_HOLD


async def test_hold_attempts_failed_hold_when_cancelled_while_a_renewal_is_in_flight(store):
    """Review P2: a cancellation while the renewer finishes must not skip failed_hold."""
    lock = fast_lock(store)
    renewing, finish_renewal, fail_now = threading.Event(), threading.Event(), asyncio.Event()

    def slow_renewal() -> None:
        store.before.pop("write_if_version_matches")
        renewing.set()
        assert finish_renewal.wait(FAST.store_call_timeout.total_seconds() / 2)

    store.before["write_if_version_matches"] = slow_renewal

    async def release() -> None:
        async with lock.hold("rel-1"):
            await fail_now.wait()
            raise RuntimeError("migration failed")

    task = asyncio.create_task(release())
    await _until(renewing.is_set)
    fail_now.set()
    await asyncio.sleep(0.05)
    task.cancel()
    await asyncio.sleep(0.05)
    finish_renewal.set()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert store.record().state is LockState.FAILED_HOLD


async def test_hold_raises_an_unrecorded_failed_hold_over_a_cancellation(store):
    clock = FakeClock()
    lock = lock_for(store, "runner-a", clock, FAST)
    loop = asyncio.get_running_loop()
    task: asyncio.Task[None]

    def store_down() -> None:
        if clock.now == START:
            loop.call_soon_threadsafe(task.cancel)
        clock.advance(timedelta(seconds=4))
        store.inject("write_if_version_matches", FakeTransportError("503"))
        store.inject("head", OSError("network down"))

    async def release() -> None:
        async with lock.hold("rel-1"):
            store.before["write_if_version_matches"] = store_down
            raise RuntimeError("migration failed")

    task = asyncio.create_task(release())
    with pytest.raises(DeployLockUncertainError, match="failed_hold") as raised:
        await task

    assert any("cancel" in note for note in getattr(raised.value, "__notes__", []))
    assert store.record().state is LockState.HELD


async def test_hold_raises_a_lock_error_when_ending_the_lease_is_itself_cancelled(store):
    """Review P2: loop teardown cancelling the cleanup must not read as a plain cancel."""
    lock = fast_lock(store)
    loop = asyncio.get_running_loop()

    def tear_down() -> None:
        store.before.pop("write_if_version_matches")
        for task in asyncio.all_tasks(loop):
            if task.get_name().startswith("deploy-lock-end:"):
                loop.call_soon_threadsafe(task.cancel)

    with pytest.raises(DeployLockUncertainError, match="cancelled before failed_hold"):
        async with lock.hold("rel-1"):
            store.inject("write_if_version_matches", FakeTransportError("503"))
            store.before["write_if_version_matches"] = tear_down
            raise RuntimeError("migration failed")

    assert store.record().state is LockState.HELD


async def test_hold_keeps_a_release_the_body_made_before_raising(store):
    lock = fast_lock(store)

    with pytest.raises(RuntimeError, match="health gate"):
        async with lock.hold("rel-1") as held:
            await held.release()
            raise RuntimeError("health gate failed before the migration")

    assert store.record().state is LockState.RELEASED


async def test_hold_surfaces_a_renewer_defect_after_releasing(store):
    lock = fast_lock(store)

    with pytest.raises(RuntimeError, match="renewer defect"):
        async with lock.hold("rel-1"):
            store.inject("write_if_version_matches", RuntimeError("renewer defect"))
            await _until(lambda: _is_lost(lock))

    assert store.record().state is LockState.RELEASED


async def test_hold_does_not_start_when_the_lock_is_held(store):
    await fast_lock(store, "runner-a").acquire("rel-1")

    with pytest.raises(DeployLockHeldError):
        async with fast_lock(store, "runner-b").hold("rel-2"):
            raise AssertionError("the body must not run")
