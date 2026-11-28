"""The database clock's text renderings (#4081)."""

from datetime import datetime, timedelta, timezone

import pytest

from kestrel_sovereign.storage.async_database import AsyncDatabase
from kestrel_sovereign.storage.database_clock import (
    database_clock,
    database_lease_cutoff_text,
    database_timestamp_bound_text,
    database_timestamp_text,
)


class _Backend:
    def __init__(self, backend_type: str):
        self.backend_type = backend_type


_NOW = datetime(2026, 11, 28, 8, 27, 55, 123000, tzinfo=timezone.utc)


def test_a_sqlite_cutoff_is_truncated_to_the_millisecond():
    """``x > b`` holds exactly when ``x > floor(b)`` on a millisecond grid."""

    assert (
        database_lease_cutoff_text(_Backend("sqlite"), _NOW, 2.0005)
        == "2026-11-28T08:27:53.122+00:00"
    )
    assert (
        database_lease_cutoff_text(_Backend("sqlite"), _NOW, 2.0)
        == "2026-11-28T08:27:53.123+00:00"
    )


def test_a_postgres_cutoff_keeps_microseconds():
    assert (
        database_lease_cutoff_text(_Backend("postgres"), _NOW, 2.0005)
        == "2026-11-28T08:27:53.122500+00:00"
    )


def test_a_naive_reading_is_taken_as_utc():
    naive = _NOW.replace(tzinfo=None)
    assert database_lease_cutoff_text(
        _Backend("sqlite"), naive, 2.0
    ) == database_lease_cutoff_text(_Backend("sqlite"), _NOW, 2.0)


def test_a_cutoff_needs_a_known_backend_and_a_positive_lease():
    with pytest.raises(RuntimeError, match="database lease clock is unavailable"):
        database_lease_cutoff_text(_Backend("mysql"), _NOW, 2.0)
    with pytest.raises(ValueError, match="positive lease"):
        database_lease_cutoff_text(_Backend("sqlite"), _NOW, 0.0)


def test_a_clock_reading_is_rendered_exactly_or_refused():
    """A reading falls on the backend's tick; anything else was not read."""

    assert (
        database_timestamp_text(_Backend("sqlite"), _NOW)
        == "2026-11-28T08:27:55.123+00:00"
    )
    assert (
        database_timestamp_text(_Backend("postgres"), _NOW + timedelta(microseconds=4))
        == "2026-11-28T08:27:55.123004+00:00"
    )
    with pytest.raises(ValueError, match="between SQLite's millisecond ticks"):
        database_timestamp_text(_Backend("sqlite"), _NOW + timedelta(microseconds=4))
    with pytest.raises(RuntimeError, match="statement clock is unavailable"):
        database_timestamp_text(_Backend("mysql"), _NOW)


@pytest.mark.asyncio
@pytest.mark.dual_backend
async def test_a_rendered_reading_is_the_text_the_statement_clock_writes(
    db_backend,
):
    """Written in place of the statement clock, a reading has the same shape."""

    from kestrel_sovereign.storage.database_clock import database_now_sql

    db = AsyncDatabase(db_backend)
    statement = await db.fetchval(f"SELECT {database_now_sql(db)}")
    reading = await database_clock(db)
    rendered = database_timestamp_text(db, reading)
    assert len(rendered) == len(statement)
    assert rendered[:4] == statement[:4] and rendered.endswith("+00:00")
    assert rendered >= statement


def test_a_filter_bound_still_rounds_up():
    """The shared renderer did not change what a filter bound means."""

    value = _NOW + timedelta(microseconds=400)
    assert (
        database_timestamp_bound_text(_Backend("sqlite"), value)
        == "2026-11-28T08:27:55.124+00:00"
    )
    assert (
        database_timestamp_bound_text(_Backend("postgres"), value)
        == "2026-11-28T08:27:55.123400+00:00"
    )


@pytest.mark.asyncio
@pytest.mark.dual_backend
@pytest.mark.parametrize("lease_seconds", [2.0, 2.0005])
async def test_the_cutoff_text_agrees_with_the_strict_liveness_test(
    db_backend, lease_seconds
):
    """The database orders stored heartbeats against the cutoff as time does.

    Heartbeats a few ticks either side of the exact cutoff are rendered in
    the shape the backend's clock writes and compared by the database itself.
    """

    db = AsyncDatabase(db_backend)
    now = await database_clock(db)
    cutoff = database_lease_cutoff_text(db, now, lease_seconds)
    exact = now - timedelta(seconds=lease_seconds)
    tick = timedelta(
        microseconds=1000 if db_backend.backend_type == "sqlite" else 1
    )
    floor = exact - timedelta(microseconds=exact.microsecond % tick.microseconds)
    for offset in range(-2, 3):
        heartbeat = floor + offset * tick
        stored = database_timestamp_bound_text(db, heartbeat)
        live = await db.fetchval(
            "SELECT CASE WHEN CAST(? AS TEXT) > CAST(? AS TEXT) "
            "THEN 1 ELSE 0 END",
            (stored, cutoff),
        )
        assert bool(live) is (heartbeat > exact), (stored, cutoff)
