"""PostgresBackend._strip_tz converts aware datetimes to UTC (#4533).

Naive stored timestamps mean UTC wherever they are read
(``parse_stored_timestamp``). Dropping a non-UTC offset without converting
first stored the instant that many hours off.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone, tzinfo
from uuid import uuid4

import pytest

from kestrel_sovereign.storage.db.postgres import PostgresBackend
from kestrel_sovereign.storage.db.timestamp import TimestamptzParameter
from tests.utils.postgres_schema import postgres_test_url

PLUS_TWO = timezone(timedelta(hours=2))
MINUS_SEVEN = timezone(timedelta(hours=-7))


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (datetime(2026, 12, 18, 14, 30, tzinfo=PLUS_TWO), datetime(2026, 12, 18, 12, 30)),
        (datetime(2026, 12, 18, 20, 15, tzinfo=MINUS_SEVEN), datetime(2026, 12, 19, 3, 15)),
        (datetime(2026, 12, 18, 12, 30, tzinfo=timezone.utc), datetime(2026, 12, 18, 12, 30)),
    ],
    ids=["plus-two", "minus-seven-crosses-midnight", "utc"],
)
def test_an_aware_datetime_binds_as_its_utc_wall_time(value, expected):
    (bound,) = PostgresBackend._strip_tz((value,))
    assert bound == expected
    assert bound.tzinfo is None


def test_naive_values_and_other_parameters_are_unchanged():
    naive = datetime(2026, 12, 18, 12, 30)
    assert PostgresBackend._strip_tz((naive, "text", 3, None)) == (naive, "text", 3, None)


def test_a_tzinfo_without_an_offset_is_dropped_as_before():
    class _NoOffset(tzinfo):
        def utcoffset(self, dt):
            return None

        def dst(self, dt):
            return None

    value = datetime(2026, 12, 18, 12, 30, tzinfo=_NoOffset())
    assert PostgresBackend._strip_tz((value,)) == (datetime(2026, 12, 18, 12, 30),)


def test_timestamptz_parameters_keep_their_aware_utc_instant():
    value = datetime(2026, 12, 18, 14, 30, tzinfo=PLUS_TWO)
    (bound,) = PostgresBackend._strip_tz((TimestamptzParameter(value),))
    assert bound == value
    assert bound.tzinfo == timezone.utc


@pytest.mark.asyncio
async def test_a_plus_two_value_is_stored_at_its_utc_wall_time_on_postgres():
    url = postgres_test_url()
    if not url:
        pytest.skip("TEST_POSTGRES_URL, KESTREL_DATABASE_URL, or DATABASE_URL required")
    backend = PostgresBackend(url)
    try:
        await backend.connect()
    except Exception as exc:  # pragma: no cover - environment dependent
        pytest.skip(f"PostgreSQL not available: {exc}")
    table = f"strip_tz_{uuid4().hex[:12]}"
    try:
        await backend.execute(f"CREATE TABLE {table} (id INTEGER PRIMARY KEY, at TIMESTAMP)")
        await backend.execute(
            f"INSERT INTO {table} (id, at) VALUES (?, ?)",
            (1, datetime(2026, 12, 18, 14, 30, tzinfo=PLUS_TWO)),
        )
        stored = await backend.fetch_val(f"SELECT at FROM {table} WHERE id = ?", (1,))
        assert stored == datetime(2026, 12, 18, 12, 30)
    finally:
        await backend.execute(f"DROP TABLE IF EXISTS {table}")
        await backend.close()
