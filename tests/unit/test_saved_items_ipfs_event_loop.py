"""Pinning a saved item to IPFS never blocks the event loop (#4525).

``SavedItemsStore._pin_to_ipfs`` is async, but the work under it is blocking
HTTP: constructing the ``FilecoinAdapter`` probes ``/api/v0/version`` with a
2 s timeout, and ``store_content`` posts to ``/api/v0/add`` with a 30 s
timeout. Called directly, a hung IPFS node stalled the agent's loop for up to
~32 s per save. These tests measure loop lag while a pin is in flight.
"""
from __future__ import annotations

import asyncio
import socket
import threading
import time
from types import SimpleNamespace

import pytest

from kestrel_sovereign import filecoin_adapter as filecoin_module
from kestrel_sovereign.storage import saved_items_store as store_module
from kestrel_sovereign.storage.async_database import AsyncDatabase
from kestrel_sovereign.storage.saved_items_store import (
    DuplicateSavedItemError,
    SavedItemsStore,
)

AGENT = "did:test:ipfs-event-loop"

#: The issue's bound: the loop is never blocked for more than about 100 ms.
MAX_LOOP_LAG_SECONDS = 0.1

#: Long enough that a blocking call on the loop cannot hide under the bound.
BLOCKING_CALL_SECONDS = 0.5


class _LoopLag:
    """Track the longest gap between ticks of a 10 ms heartbeat."""

    def __init__(self) -> None:
        self.worst = 0.0
        self._task: asyncio.Task | None = None

    async def _beat(self) -> None:
        last = time.perf_counter()
        while True:
            await asyncio.sleep(0.01)
            now = time.perf_counter()
            self.worst = max(self.worst, now - last - 0.01)
            last = now

    async def __aenter__(self) -> "_LoopLag":
        self._task = asyncio.create_task(self._beat())
        await asyncio.sleep(0.02)  # let the heartbeat start
        return self

    async def __aexit__(self, *exc) -> None:
        assert self._task is not None
        self._task.cancel()
        try:
            await self._task
        except asyncio.CancelledError:
            pass


@pytest.fixture
async def db(tmp_path):
    database = await AsyncDatabase.sqlite(str(tmp_path / "saved-items.db"))
    try:
        yield database
    finally:
        await database.close()


@pytest.fixture
def hung_ipfs_node(monkeypatch, tmp_path):
    """An IPFS API URL that accepts connections and never answers."""
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind(("127.0.0.1", 0))
    listener.listen(16)
    accepted: list[socket.socket] = []
    stop = threading.Event()

    def accept() -> None:
        listener.settimeout(0.1)
        while not stop.is_set():
            try:
                connection, _ = listener.accept()
            except OSError:
                continue
            accepted.append(connection)  # hold it open; never reply

    thread = threading.Thread(target=accept, daemon=True)
    thread.start()
    port = listener.getsockname()[1]
    monkeypatch.setenv("IPFS_API_URL", f"http://127.0.0.1:{port}")
    # FilecoinAdapter's default cache_dir is relative to the working directory.
    monkeypatch.chdir(tmp_path)
    try:
        yield
    finally:
        stop.set()
        thread.join(timeout=2)
        for connection in accepted:
            connection.close()
        listener.close()


async def _save_pinned(store: SavedItemsStore):
    return await store.save_item(
        item_type="stash",
        name="pinned",
        content="pin me",
        compute_embedding=False,
        deduplicate=False,
        pin_to_ipfs=True,
    )


@pytest.mark.asyncio
async def test_probe_of_a_hung_ipfs_node_does_not_block_the_loop(db, hung_ipfs_node):
    """The real adapter's first-use probe waits out its timeout off the loop."""
    store = SavedItemsStore(db, agent_id=AGENT)

    async with _LoopLag() as lag:
        item = await _save_pinned(store)

    assert item.ipfs_cid is None
    assert lag.worst < MAX_LOOP_LAG_SECONDS, f"event loop blocked for {lag.worst:.3f}s"


class _SlowAdapter:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def store_content(self, **kwargs):
        self.calls.append(kwargs)
        time.sleep(BLOCKING_CALL_SECONDS)  # a slow /api/v0/add
        return SimpleNamespace(cid="bafyslowpin")


@pytest.mark.asyncio
async def test_slow_ipfs_add_does_not_block_the_loop(db):
    adapter = _SlowAdapter()
    store = SavedItemsStore(db, agent_id=AGENT, filecoin_adapter=adapter)

    async with _LoopLag() as lag:
        item = await _save_pinned(store)

    assert item.ipfs_cid == "bafyslowpin"
    assert len(adapter.calls) == 1
    assert adapter.calls[0]["content"] == b"pin me"
    assert lag.worst < MAX_LOOP_LAG_SECONDS, f"event loop blocked for {lag.worst:.3f}s"


@pytest.mark.asyncio
async def test_pin_item_to_ipfs_does_not_block_the_loop(db):
    adapter = _SlowAdapter()
    store = SavedItemsStore(db, agent_id=AGENT, filecoin_adapter=adapter)
    item = await store.save_item(
        item_type="stash",
        name="later",
        content="pin me later",
        compute_embedding=False,
        deduplicate=False,
    )

    async with _LoopLag() as lag:
        cid = await store.pin_item_to_ipfs(item.id)

    assert cid == "bafyslowpin"
    assert (await store.get_by_id(item.id)).ipfs_cid == "bafyslowpin"
    assert lag.worst < MAX_LOOP_LAG_SECONDS, f"event loop blocked for {lag.worst:.3f}s"


class _UnavailableAdapter:
    constructed = 0

    def __init__(self) -> None:
        type(self).constructed += 1

    def ipfs_is_available(self) -> bool:
        return False


@pytest.mark.asyncio
async def test_failed_probe_is_remembered_then_retried(db, monkeypatch):
    _UnavailableAdapter.constructed = 0
    monkeypatch.setattr(filecoin_module, "FilecoinAdapter", _UnavailableAdapter)
    clock = [1000.0]
    # Only the store's clock moves; asyncio keeps the real ``time.monotonic``.
    monkeypatch.setattr(
        store_module, "time", SimpleNamespace(monotonic=lambda: clock[0]), raising=False
    )
    store = SavedItemsStore(db, agent_id=AGENT)

    first = await _save_pinned(store)
    # The same item saved again with deduplicate=False is refused (#4532),
    # after its pin was attempted: the probe's memory is what is measured.
    with pytest.raises(DuplicateSavedItemError):
        await _save_pinned(store)

    assert first.ipfs_cid is None
    assert _UnavailableAdapter.constructed == 1

    clock[0] += SavedItemsStore.IPFS_UNAVAILABLE_RETRY_SECONDS + 1
    with pytest.raises(DuplicateSavedItemError):
        await _save_pinned(store)

    assert _UnavailableAdapter.constructed == 2


class _GatedAdapter:
    """``store_content`` that blocks until the test releases it."""

    def __init__(self) -> None:
        self.started = threading.Event()
        self.release = threading.Event()
        self.finished = threading.Event()

    def store_content(self, **kwargs):
        self.started.set()
        self.release.wait(timeout=5)
        self.finished.set()
        return SimpleNamespace(cid="bafygated")


@pytest.mark.asyncio
async def test_cancelled_pin_finishes_its_ipfs_add_before_cancelling(db):
    """Cancellation does not leave the add running behind a retired caller."""
    adapter = _GatedAdapter()
    store = SavedItemsStore(db, agent_id=AGENT, filecoin_adapter=adapter)
    save = asyncio.create_task(_save_pinned(store))
    assert await asyncio.to_thread(adapter.started.wait, 5)

    save.cancel()
    await asyncio.sleep(0.05)
    assert not save.done()  # still joined to the in-flight add

    adapter.release.set()
    with pytest.raises(asyncio.CancelledError):
        await save
    assert adapter.finished.is_set()
    assert await db.fetchone("SELECT COUNT(*) FROM saved_items", ()) == (0,)
