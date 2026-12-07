"""Cold start: a snapshot that could not be fetched is not "no snapshot" (#4368)."""

from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import httpx
import pytest

from kestrel_sovereign import kestrel_agent
from kestrel_sovereign.kestrel_agent import (
    COLD_START_ATTEMPT_TIMEOUT_SECONDS,
    COLD_START_RESTORE_BUDGET_SECONDS,
    COLD_START_RETRY_DELAYS_SECONDS,
    ColdStartRestoreError,
    KestrelAgent,
    _cold_start_restore,
)
from kestrel_sovereign.multi_agent.process_manager import (
    DEFAULT_STARTUP_HEALTH_TIMEOUT_SECONDS,
)
from kestrel_sovereign.storage.sync.snapshot_crypto import (
    SnapshotCorruptError,
    SnapshotCryptoError,
    SnapshotKeyError,
    SnapshotUnauthenticatedError,
)
from kestrel_sovereign.storage.sync.targets import GCSTarget, LighthouseTarget, SyncResult

AGENT = "did:test:cold-start"
ATTEMPTS = len(COLD_START_RETRY_DELAYS_SECONDS) + 1


def _result(success, error=None):
    return SyncResult(
        success=success,
        target_name="fake",
        bytes_synced=7 if success else 0,
        frames_synced=0,
        timestamp=datetime.now(timezone.utc),
        error=error,
    )


FAILED = _result(False, "HTTPStatusError: 502 Bad Gateway")
RESTORED = _result(True)


@pytest.fixture
def agent(tmp_path, monkeypatch):
    monkeypatch.setenv("LIGHTHOUSE_API_KEY", "unit-test-key")
    monkeypatch.delenv("GCS_BACKUP_BUCKET", raising=False)
    monkeypatch.delenv("LIGHTHOUSE_STATE_CID", raising=False)
    return SimpleNamespace(
        _record_serving=lambda: None,
        llm_service=None,
        _db_backend="sqlite",
        storage_path=str(tmp_path / "absent" / "kestrel_prime.db"),
        did=AGENT,
    )


@pytest.fixture
def tiers(monkeypatch):
    """Each tier's ``restore_snapshot``, and the delays slept between attempts."""
    lighthouse, gcs, slept = AsyncMock(), AsyncMock(), []
    monkeypatch.setattr(LighthouseTarget, "restore_snapshot", lighthouse)
    monkeypatch.setattr(GCSTarget, "restore_snapshot", gcs)

    async def sleep(seconds):
        slept.append(seconds)

    return SimpleNamespace(lighthouse=lighthouse, gcs=gcs, slept=slept, sleep=sleep)


@pytest.mark.asyncio
async def test_no_snapshot_starts_fresh_without_retrying(agent, tiers, monkeypatch):
    monkeypatch.setenv("GCS_BACKUP_BUCKET", "bucket")
    tiers.lighthouse.return_value = None

    await _cold_start_restore(agent, sleep=tiers.sleep)

    assert tiers.lighthouse.await_count == 1
    assert tiers.gcs.await_count == 0
    assert tiers.slept == []


@pytest.mark.asyncio
async def test_a_failed_download_is_retried_until_it_succeeds(agent, tiers):
    tiers.lighthouse.side_effect = [FAILED, RESTORED]

    await _cold_start_restore(agent, sleep=tiers.sleep)

    assert tiers.lighthouse.await_count == 2
    assert tiers.slept == [COLD_START_RETRY_DELAYS_SECONDS[0]]


@pytest.mark.asyncio
async def test_a_failure_on_every_tier_fails_the_boot_by_name(agent, tiers, monkeypatch):
    monkeypatch.setenv("GCS_BACKUP_BUCKET", "bucket")
    tiers.lighthouse.return_value = FAILED
    tiers.gcs.return_value = _result(False, "bucket unreachable")

    with pytest.raises(ColdStartRestoreError) as raised:
        await _cold_start_restore(agent, sleep=tiers.sleep)

    message = str(raised.value)
    assert AGENT in message
    assert "Lighthouse: HTTPStatusError: 502 Bad Gateway" in message
    assert "GCS: bucket unreachable" in message
    # The budget is bounded: a fixed number of attempts per tier.
    assert tiers.lighthouse.await_count == ATTEMPTS
    assert tiers.gcs.await_count == ATTEMPTS
    assert tiers.slept == list(COLD_START_RETRY_DELAYS_SECONDS) * 2


@pytest.mark.asyncio
async def test_lighthouse_failing_restores_from_gcs(agent, tiers, monkeypatch):
    monkeypatch.setenv("GCS_BACKUP_BUCKET", "bucket")
    tiers.lighthouse.return_value = FAILED
    tiers.gcs.return_value = RESTORED

    await _cold_start_restore(agent, sleep=tiers.sleep)

    assert tiers.lighthouse.await_count == ATTEMPTS
    assert tiers.gcs.await_count == 1


@pytest.mark.asyncio
async def test_an_empty_second_tier_does_not_make_a_failed_restore_a_new_agent(
    agent, tiers, monkeypatch
):
    monkeypatch.setenv("GCS_BACKUP_BUCKET", "bucket")
    tiers.lighthouse.return_value = FAILED
    tiers.gcs.return_value = None

    with pytest.raises(ColdStartRestoreError, match="GCS: holds no snapshot"):
        await _cold_start_restore(agent, sleep=tiers.sleep)
    assert tiers.gcs.await_count == 1


@pytest.mark.asyncio
async def test_no_snapshot_after_a_failed_download_fails_the_boot(agent, tiers):
    """Attempt 1 found the snapshot and failed to fetch it; attempt 2's
    listing names none. The snapshot exists all the same: the agent is not new."""
    tiers.lighthouse.side_effect = [FAILED, None]

    with pytest.raises(ColdStartRestoreError) as raised:
        await _cold_start_restore(agent, sleep=tiers.sleep)

    assert (
        "Lighthouse: HTTPStatusError: 502 Bad Gateway, then answered no snapshot"
        in str(raised.value)
    )
    assert tiers.lighthouse.await_count == 2


class _Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


@pytest.mark.asyncio
async def test_hanging_tiers_fail_the_boot_inside_the_startup_budget(agent, tiers, monkeypatch):
    """Both tiers hang, so every attempt runs to its timeout. The whole cold
    start, retry sleeps included, ends inside its budget, which is below the
    launcher's health timeout, and the second tier still gets its turn."""
    monkeypatch.setenv("GCS_BACKUP_BUCKET", "bucket")
    clock, timeouts, gcs_started = _Clock(), [], []

    async def sleep(seconds):
        clock.now += seconds

    async def hang_until_timeout(attempt, timeout):
        attempt.close()
        if tiers.gcs.call_count and not gcs_started:
            gcs_started.append(clock.now)
        timeouts.append(timeout)
        clock.now += timeout
        raise TimeoutError

    start = clock.now
    with pytest.raises(ColdStartRestoreError) as raised:
        await _cold_start_restore(
            agent, sleep=sleep, clock=clock, wait_for=hang_until_timeout
        )

    elapsed = clock.now - start
    assert COLD_START_RESTORE_BUDGET_SECONDS < DEFAULT_STARTUP_HEALTH_TIMEOUT_SECONDS
    assert elapsed <= COLD_START_RESTORE_BUDGET_SECONDS
    assert timeouts and all(0 < t <= COLD_START_ATTEMPT_TIMEOUT_SECONDS for t in timeouts)
    # A hanging first tier holds the second back no more than its equal share.
    assert gcs_started and gcs_started[0] - start <= COLD_START_RESTORE_BUDGET_SECONDS / 2
    message = str(raised.value)
    assert "Lighthouse: no answer within" in message
    assert "GCS: no answer within" in message


@pytest.mark.asyncio
async def test_an_unrecognised_uploads_listing_fails_the_boot(agent, monkeypatch):
    """A 200 whose body is not a listing is not an empty account."""
    from kestrel_sovereign.storage.providers.lighthouse_rest import LighthouseRestClient

    async def get_client(self):
        if self._client is None:
            self._client = httpx.AsyncClient(
                transport=httpx.MockTransport(
                    lambda request: httpx.Response(200, json={"status": "maintenance"})
                )
            )
        return self._client

    async def sleep(seconds):
        pass

    monkeypatch.setattr(LighthouseRestClient, "_get_client", get_client)
    with pytest.raises(ColdStartRestoreError, match="returned no fileList"):
        await _cold_start_restore(agent, sleep=sleep)


@pytest.mark.asyncio
async def test_an_exception_is_a_failure_not_a_missing_snapshot(agent, tiers):
    tiers.lighthouse.side_effect = TypeError("unexpected")

    with pytest.raises(ColdStartRestoreError, match="Lighthouse: TypeError: unexpected"):
        await _cold_start_restore(agent, sleep=tiers.sleep)
    assert tiers.lighthouse.await_count == ATTEMPTS


@pytest.mark.asyncio
async def test_a_failed_uploads_listing_fails_the_boot(agent, monkeypatch):
    """No manifest, no pointer: the uploads listing is the only answer, and
    not getting one is not "no snapshot"."""
    client = AsyncMock()
    client.get_uploads = AsyncMock(side_effect=ConnectionError("listing timed out"))
    slept = []

    async def sleep(seconds):
        slept.append(seconds)

    with patch(
        "kestrel_sovereign.storage.providers.lighthouse_rest.LighthouseRestClient",
        return_value=client,
    ):
        with pytest.raises(ColdStartRestoreError, match="listing timed out"):
            await _cold_start_restore(agent, sleep=sleep)
    assert client.get_uploads.await_count == ATTEMPTS


@pytest.mark.asyncio
async def test_boot_does_not_start_empty_after_a_failed_restore(agent, tiers, monkeypatch):
    """The boot phase itself: it stops before any storage is opened."""
    monkeypatch.setattr(kestrel_agent, "COLD_START_RETRY_DELAYS_SECONDS", ())
    tiers.lighthouse.return_value = FAILED

    with pytest.raises(ColdStartRestoreError):
        await KestrelAgent._boot_phase_storage_privacy(agent, SimpleNamespace())
    assert not hasattr(agent, "_raw_storage")


#: Every way a fetched snapshot cannot be opened, the #4392 refusal included.
UNOPENABLE = [
    SnapshotCorruptError("authentication tag mismatch"),
    SnapshotKeyError("KESTREL_DATA_KEY did not seal this snapshot"),
    SnapshotUnauthenticatedError("a plaintext file where a sealed one was recorded"),
]


@pytest.mark.asyncio
@pytest.mark.parametrize("error", UNOPENABLE, ids=lambda e: type(e).__name__)
async def test_lighthouse_snapshot_that_cannot_be_opened_stops_the_boot_at_once(
    agent, tiers, monkeypatch, error
):
    """Retrying cannot open it, and another tier's copy must not replace it."""
    monkeypatch.setenv("GCS_BACKUP_BUCKET", "bucket")
    tiers.lighthouse.side_effect = error
    tiers.gcs.return_value = RESTORED

    with pytest.raises(SnapshotCryptoError) as raised:
        await _cold_start_restore(agent, sleep=tiers.sleep)

    assert raised.value is error
    assert tiers.lighthouse.await_count == 1
    assert tiers.gcs.await_count == 0
    assert tiers.slept == []


@pytest.mark.asyncio
@pytest.mark.parametrize("error", UNOPENABLE, ids=lambda e: type(e).__name__)
async def test_gcs_snapshot_that_cannot_be_opened_stops_the_boot_at_once(
    agent, tiers, monkeypatch, error
):
    """The second tier is held to the same rule as the first."""
    monkeypatch.setenv("GCS_BACKUP_BUCKET", "bucket")
    tiers.lighthouse.return_value = FAILED
    tiers.gcs.side_effect = error

    with pytest.raises(SnapshotCryptoError) as raised:
        await _cold_start_restore(agent, sleep=tiers.sleep)

    assert raised.value is error
    assert tiers.lighthouse.await_count == ATTEMPTS
    assert tiers.gcs.await_count == 1
    # Only Lighthouse's retries slept; GCS was not retried.
    assert tiers.slept == list(COLD_START_RETRY_DELAYS_SECONDS)
