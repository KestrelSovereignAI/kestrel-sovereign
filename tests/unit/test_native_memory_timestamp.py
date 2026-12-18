"""One stored UTC instant decays equally as SQLite text or PostgreSQL datetime."""

from datetime import datetime, timedelta, timezone

import pytest

from kestrel_sovereign.storage.memory_retriever import calculate_decay


@pytest.mark.parametrize(
    "form", ["native-naive", "native-aware", "sqlite-naive", "sqlite-aware"]
)
def test_native_memory_timestamp_does_not_become_neutral_fallback(form):
    old = datetime.now(timezone.utc) - timedelta(days=2000)
    values = {
        "native-naive": old.replace(tzinfo=None),
        "native-aware": old,
        "sqlite-naive": old.replace(tzinfo=None).isoformat(),
        "sqlite-aware": old.isoformat(),
    }
    expected = 0.5 ** (2000 / (30 * 1.02))
    assert calculate_decay(values[form], importance=0.01) == pytest.approx(
        expected, rel=1e-6, abs=0
    )


@pytest.mark.parametrize(
    "form", ["native-naive", "native-aware", "sqlite-naive", "sqlite-aware", "sqlite-z"]
)
def test_recency_score_reads_a_native_datetime_as_the_same_instant(form):
    """#4522: ``_score_recency`` used a PostgreSQL ``datetime`` unchanged, so
    ``now - created`` raised on the naive value and every memory scored the
    neutral 0.5. Each spelling of one instant must score the same."""
    from kestrel_sovereign.storage.memory_retriever import MemoryRetriever

    retriever = MemoryRetriever(None, None)
    old = datetime.now(timezone.utc) - timedelta(days=30)
    values = {
        "native-naive": old.replace(tzinfo=None),
        "native-aware": old,
        "sqlite-naive": old.replace(tzinfo=None).isoformat(sep=" "),
        "sqlite-aware": old.isoformat(),
        "sqlite-z": old.replace(tzinfo=None).isoformat() + "Z",
    }
    reference = retriever._score_recency(old.isoformat(), 0.5)

    score = retriever._score_recency(values[form], 0.5)

    assert score != 0.5
    assert score == pytest.approx(reference, rel=1e-4, abs=0)
    # Importance 0.5 doubles the half-life (1.0 + 0.5 * 2.0).
    expected = 0.5 ** (30 / (retriever.DECAY_HALF_LIFE_DAYS * 2.0))
    assert score == pytest.approx(expected, rel=1e-4, abs=0)
