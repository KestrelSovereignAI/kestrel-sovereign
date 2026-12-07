"""Cold start: a snapshot that could not be fetched is not "no snapshot" (#4368)."""

import asyncio
import time
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import httpx
import pytest

from kestrel_sovereign import kestrel_agent
from kestrel_sovereign.kestrel_agent import (
    COLD_START_RETRY_DELAYS_SECONDS,
    ColdStartRestoreError,
    KestrelAgent,
    _add_lighthouse_snapshot_target,
    _cold_start_restore,
)
from kestrel_sovereign.multi_agent.agent_manager import AgentManager
from kestrel_sovereign.multi_agent.config import LocalAgentConfig
from kestrel_sovereign.storage.sync.snapshot_crypto import (
    SnapshotCorruptError,
    SnapshotCryptoError,
    SnapshotKeyError,
    SnapshotUnauthenticatedError,
)
from kestrel_sovereign.storage.sync import gcs_target
from kestrel_sovereign.storage.sync.targets import GCSTarget, LighthouseTarget, SyncResult
from kestrel_sovereign.storage.transfer_budget import (
    MAX_SNAPSHOT_BYTES,
    SNAPSHOT_DOWNLOAD_STALL_SECONDS,
    TRANSFER_FLOOR_BYTES_PER_SECOND,
)
from tests.shared.virtual_loop_clock import virtual_loop_time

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
async def test_no_snapshot_on_every_tier_starts_fresh_without_retrying(
    agent, tiers, monkeypatch
):
    monkeypatch.setenv("GCS_BACKUP_BUCKET", "bucket")
    tiers.lighthouse.return_value = None
    tiers.gcs.return_value = None

    await _cold_start_restore(agent, sleep=tiers.sleep)

    assert tiers.lighthouse.await_count == 1
    assert tiers.gcs.await_count == 1
    assert tiers.slept == []


@pytest.mark.asyncio
async def test_no_lighthouse_snapshot_still_asks_gcs(agent, tiers, monkeypatch):
    """Lighthouse's "no snapshot" speaks for Lighthouse alone: GCS may hold
    the agent's snapshot, and starting fresh would upload an empty database
    over it as ``latest.db``."""
    monkeypatch.setenv("GCS_BACKUP_BUCKET", "bucket")
    tiers.lighthouse.return_value = None
    tiers.gcs.return_value = RESTORED

    await _cold_start_restore(agent, sleep=tiers.sleep)

    assert tiers.lighthouse.await_count == 1
    assert tiers.gcs.await_count == 1


@pytest.mark.asyncio
async def test_no_lighthouse_snapshot_and_gcs_unreachable_fails_the_boot(
    agent, tiers, monkeypatch
):
    """A tier that has not answered keeps the agent from starting empty,
    whatever the other tier said."""
    monkeypatch.setenv("GCS_BACKUP_BUCKET", "bucket")
    tiers.lighthouse.return_value = None
    tiers.gcs.return_value = _result(False, "bucket unreachable")

    with pytest.raises(ColdStartRestoreError) as raised:
        await _cold_start_restore(agent, sleep=tiers.sleep)

    message = str(raised.value)
    assert "Lighthouse: holds no snapshot" in message
    assert "GCS: bucket unreachable" in message
    assert tiers.lighthouse.await_count == 1
    assert tiers.gcs.await_count == ATTEMPTS


@pytest.mark.asyncio
@pytest.mark.parametrize("gcs_answer", ["restored", "unreachable"])
async def test_a_lighthouse_account_payer_policy_keeps_snapshots_off_is_not_the_answer(
    agent, tiers, monkeypatch, gcs_answer
):
    """PayerPolicy denies the agent Lighthouse storage, with the host's key
    still set. Snapshots then go to GCS alone (there is no Lighthouse
    target), so Lighthouse's "no snapshot" says nothing about the agent:
    GCS's snapshot is restored, and GCS unreachable fails the boot."""
    monkeypatch.setenv("GCS_BACKUP_BUCKET", "bucket")
    sync_service = Mock()
    assert not _add_lighthouse_snapshot_target(
        sync_service, storage_permitted=False, agent_id=AGENT, state_dir=None
    )
    sync_service.add_remote_target.assert_not_called()
    tiers.lighthouse.return_value = None
    tiers.gcs.return_value = RESTORED if gcs_answer == "restored" else FAILED

    if gcs_answer == "restored":
        await _cold_start_restore(agent, sleep=tiers.sleep)
        assert tiers.gcs.await_count == 1
    else:
        with pytest.raises(ColdStartRestoreError, match="Lighthouse: holds no snapshot"):
            await _cold_start_restore(agent, sleep=tiers.sleep)
        assert tiers.gcs.await_count == ATTEMPTS


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "gcs_answer, outcome",
    [("restored", "restored"), ("none", "fresh"), ("unreachable", "fails")],
)
async def test_gcs_alone_is_a_restore_tier(agent, tiers, monkeypatch, gcs_answer, outcome):
    """No Lighthouse key, a GCS bucket: the cold start still runs, on GCS.
    Skipping it would boot the agent empty and upload that database to GCS
    as ``latest.db``, over the real one."""
    monkeypatch.delenv("LIGHTHOUSE_API_KEY")
    monkeypatch.setenv("GCS_BACKUP_BUCKET", "bucket")
    tiers.gcs.return_value = {"restored": RESTORED, "none": None, "unreachable": FAILED}[
        gcs_answer
    ]

    if outcome == "fails":
        with pytest.raises(ColdStartRestoreError, match="GCS: HTTPStatusError"):
            await _cold_start_restore(agent, sleep=tiers.sleep)
        assert tiers.gcs.await_count == ATTEMPTS
    else:
        await _cold_start_restore(agent, sleep=tiers.sleep)
        assert tiers.gcs.await_count == 1
    tiers.lighthouse.assert_not_awaited()


@pytest.mark.asyncio
async def test_no_configured_tier_has_nothing_to_restore(agent, tiers, monkeypatch):
    monkeypatch.delenv("LIGHTHOUSE_API_KEY")

    await _cold_start_restore(agent, sleep=tiers.sleep)

    tiers.lighthouse.assert_not_awaited()
    tiers.gcs.assert_not_awaited()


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


#: Emma's 2.42 GB snapshot, which took 281 s from GCS, and the 1.98 GB one
#: that took 735 s from Lighthouse, on 2026-12-03 (#4368).
TWELVE_MINUTES = 735.0


@pytest.mark.asyncio
async def test_a_restore_that_takes_twelve_minutes_is_not_cut_short(agent, tiers):
    """The cold start sets no clock of its own: each download is held to the
    budget its snapshot's size buys (tests/unit/test_lighthouse_rest.py), so
    the measured restore of a 2 GB snapshot completes. A fixed bound on the
    attempt or the whole cold start would fail every such boot."""
    with virtual_loop_time() as advance:

        async def slow_restore(dest):
            advance(TWELVE_MINUTES)
            for _ in range(3):
                await asyncio.sleep(0)  # A passed deadline fires here.
            return RESTORED

        tiers.lighthouse.side_effect = slow_restore
        await _cold_start_restore(agent, sleep=tiers.sleep)

    assert tiers.lighthouse.await_count == 1
    assert tiers.slept == []


def _slow_gcs(tmp_path, monkeypatch, advance, *, size, transfer_seconds):
    """A GCS target whose ``latest.db`` is ``size`` bytes and whose download
    takes ``transfer_seconds`` on the loop's clock. ``timeouts`` records the
    ``timeout`` each download was given."""
    loop = asyncio.get_running_loop()
    timeouts = []

    class Blob:
        def download_as_bytes(self, **kwargs):
            timeouts.append(kwargs.get("timeout"))
            advance(transfer_seconds)
            loop.call_soon_threadsafe(lambda: None)  # Wake the loop: a passed deadline fires.
            time.sleep(0.05)
            return b"sealed snapshot"

    Blob.size = size
    bucket = SimpleNamespace(get_blob=lambda name, **kwargs: Blob())
    target = GCSTarget("bucket", agent_id=AGENT, state_dir=tmp_path)
    monkeypatch.setattr(target, "_get_bucket", lambda: bucket)
    monkeypatch.setattr(gcs_target, "restore_downloaded_snapshot", AsyncMock(return_value=15))
    return target, timeouts


@pytest.mark.asyncio
async def test_a_gcs_restore_gets_the_time_its_size_buys(tmp_path, monkeypatch):
    """Twelve minutes for a 2.42 GB blob is inside what its size buys, and the
    download is abandoned once it stops sending for the stall interval
    (requests applies ``timeout`` to every wait for bytes)."""
    with virtual_loop_time() as advance:
        target, timeouts = _slow_gcs(
            tmp_path, monkeypatch, advance, size=2_420_000_000, transfer_seconds=TWELVE_MINUTES
        )
        result = await target.restore_snapshot(tmp_path / "kestrel_prime.db")

    assert result.success, result.error
    assert timeouts == [SNAPSHOT_DOWNLOAD_STALL_SECONDS]


@pytest.mark.asyncio
async def test_a_gcs_restore_past_its_size_budget_fails_by_name(tmp_path, monkeypatch):
    """The same twelve minutes is far past what a 10 MB blob buys (the 300 s
    request floor): a failed result that says why, not "no snapshot"."""
    with virtual_loop_time() as advance:
        target, _ = _slow_gcs(
            tmp_path, monkeypatch, advance, size=10_000_000, transfer_seconds=TWELVE_MINUTES
        )
        result = await target.restore_snapshot(tmp_path / "kestrel_prime.db")

    assert result is not None and not result.success
    assert "did not finish within 300s, the budget for 10000000 bytes" in result.error


@pytest.mark.asyncio
async def test_a_gcs_snapshot_that_downloads_empty_is_a_failure_not_none(tmp_path, monkeypatch):
    """``latest.db`` exists: an empty body is a failed fetch. ``None`` would
    tell the cold start the agent has no snapshot, and it would boot empty."""

    class Blob:
        size = 2_420_000_000

        def download_as_bytes(self, **kwargs):
            return b""

    target = GCSTarget("bucket", agent_id=AGENT, state_dir=tmp_path)
    bucket = SimpleNamespace(get_blob=lambda name, **kwargs: Blob())
    monkeypatch.setattr(target, "_get_bucket", lambda: bucket)

    result = await target.restore_snapshot(tmp_path / "kestrel_prime.db")

    assert result is not None and not result.success
    assert "GCS returned no bytes" in result.error


@pytest.mark.asyncio
async def test_a_hosted_agent_without_a_database_never_reaches_the_cold_start(
    tmp_path, monkeypatch
):
    """Why the restore can stay ahead of the batch stage barrier.

    The barrier (``_stage_candidate``, joined from the host authority
    preflight in boot phase 2) waits on every candidate's phase 1, where the
    restore runs. AgentManager refuses to build an agent whose data
    directory has no database, so no batch candidate restores and no sibling
    waits on a download. If hosted agents may ever cold start, this fails,
    and the restore has to move behind the barrier (rv-4368-1)."""
    monkeypatch.setenv("LIGHTHOUSE_API_KEY", "unit-test-key")
    restore = AsyncMock()
    monkeypatch.setattr(kestrel_agent, "_cold_start_restore", restore)
    (tmp_path / "cold").mkdir()
    manager = AgentManager(base_data_dir=tmp_path)

    with patch("kestrel_sovereign.multi_agent.agent_manager.KestrelAgent") as built:
        with pytest.raises(ValueError, match="missing kestrel_prime.db"):
            await manager._initialize_agent(
                "cold", LocalAgentConfig(data_dir=tmp_path / "cold", port=8801)
            )

    built.assert_not_called()
    restore.assert_not_awaited()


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


@pytest.mark.asyncio
async def test_a_trickling_snapshot_of_unknown_size_fails_the_boot_by_name(
    agent, monkeypatch
):
    """``LIGHTHOUSE_STATE_CID`` names the snapshot and nothing names its size;
    the gateway sends it chunked, one byte every 100 s, never quiet for the
    stall interval. Each attempt is held to the budget of the largest
    snapshot a restore takes, so the boot fails, naming that bound, instead
    of waiting in phase 1 for as long as the gateway trickles."""
    from kestrel_sovereign.storage.providers.lighthouse_rest import LighthouseRestClient

    budget = MAX_SNAPSHOT_BYTES / TRANSFER_FLOOR_BYTES_PER_SECOND
    monkeypatch.setenv("LIGHTHOUSE_STATE_CID", "QmTrickle")
    with virtual_loop_time() as advance:

        async def trickle(request):
            async def body():
                # A little past the budget, then the end: an unbounded
                # download restores this instead of failing.
                for _ in range(int(budget / 100.0) + 5):
                    advance(100.0)
                    for _ in range(3):
                        await asyncio.sleep(0)  # A passed deadline fires here.
                    yield b"x"

            return httpx.Response(200, content=body())

        async def get_client(self):
            if self._client is None:
                self._client = httpx.AsyncClient(transport=httpx.MockTransport(trickle))
            return self._client

        async def sleep(seconds):
            pass

        monkeypatch.setattr(LighthouseRestClient, "_get_client", get_client)
        with pytest.raises(ColdStartRestoreError) as raised:
            await _cold_start_restore(agent, sleep=sleep)

    message = str(raised.value)
    assert "Lighthouse: LighthouseDownloadTimeoutError: download of QmTrickle" in message
    assert (
        f"the budget for a body of unknown size, at most {MAX_SNAPSHOT_BYTES} bytes"
        in message
    )
