"""No snapshot leaves this host unencrypted.

These tests read what each target actually hands its transport.

Every transport here is a local fake: no test reaches a network.
"""

from __future__ import annotations

import hashlib
import importlib
import inspect
import io
import json
import logging
import pkgutil
import sqlite3
from contextlib import closing
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

import kestrel_sovereign.storage.sync as sync_package
from kestrel_sovereign.storage.providers import lighthouse_rest
from kestrel_sovereign.storage.sync import snapshot_crypto as crypto
from kestrel_sovereign.storage.sync import targets
from kestrel_sovereign.storage.sync.gcs_target import GCSTarget
from kestrel_sovereign.storage.sync.lighthouse_target import LighthouseTarget
from kestrel_sovereign.storage.sync.s3_target import S3Target
from kestrel_sovereign.storage.sync.service import SyncService
from kestrel_sovereign.storage.sync.sovereign_ipfs_target import SovereignIPFSTarget

AGENT = "did:web:agents.example:one"
SECRET = "the-memory-that-must-not-be-public"

pytestmark = pytest.mark.usefixtures("env_with_master_key")


# ---------------------------------------------------------------------------
# The sealed format
# ---------------------------------------------------------------------------


def _open(sealed: bytes, agent: str = AGENT) -> bytes:
    dest = io.BytesIO()
    written = crypto.open_sealed(agent, io.BytesIO(sealed), dest)
    assert written == len(dest.getvalue())
    return dest.getvalue()


def _frames(sealed: bytes) -> tuple[bytes, list[bytes]]:
    length_at = len(crypto.MAGIC)
    start = length_at + 2 + int.from_bytes(sealed[length_at:length_at + 2], "big")
    size = crypto.FRAME_BYTES + 16
    body = sealed[start:]
    return sealed[:start], [body[i:i + size] for i in range(0, len(body), size)]


@pytest.fixture
def small_frames(monkeypatch):
    monkeypatch.setattr(crypto, "FRAME_BYTES", 64)


@pytest.mark.parametrize("size", [0, 1, 63, 64, 65, 128, 1000])
def test_a_sealed_snapshot_opens_to_the_same_bytes(small_frames, size):
    content = bytes(i % 251 for i in range(size))
    assert _open(crypto.seal_bytes(AGENT, content)) == content


def test_sealing_twice_gives_unrelated_bytes():
    assert crypto.seal_bytes(AGENT, b"x" * 100) != crypto.seal_bytes(AGENT, b"x" * 100)


def test_a_source_that_returns_short_reads_is_sealed_whole(small_frames):
    class Dribble(io.BytesIO):
        def read(self, size=-1):
            return super().read(min(size, 7) if size > 0 else size)

    dest = io.BytesIO()
    crypto.seal(AGENT, Dribble(b"a" * 500), dest)
    out = io.BytesIO()
    crypto.open_sealed(AGENT, Dribble(dest.getvalue()), out)
    assert out.getvalue() == b"a" * 500


def test_no_frame_reuses_a_nonce(small_frames, monkeypatch):
    nonces = []

    real = crypto.AESGCM

    class Recording:
        def __init__(self, key):
            self.cipher = real(key)

        def encrypt(self, nonce, data, aad):
            nonces.append(nonce)
            return self.cipher.encrypt(nonce, data, aad)

    monkeypatch.setattr(crypto, "AESGCM", Recording)
    crypto.seal_bytes(AGENT, b"x" * 1000)
    assert len(nonces) > 10 and len(set(nonces)) == len(nonces)


@pytest.mark.parametrize(
    "tamper",
    [
        pytest.param(lambda f: f[:-1], id="last frame dropped"),
        pytest.param(lambda f: f[:1], id="cut at a frame boundary"),
        pytest.param(lambda f: [f[1], f[0], *f[2:]], id="frames swapped"),
        pytest.param(lambda f: [f[0], f[0], *f[1:]], id="frame repeated"),
        pytest.param(lambda f: f[1:], id="first frame dropped"),
        pytest.param(lambda f: [*f[:-1], f[-1][:-1]], id="cut mid frame"),
        pytest.param(lambda f: [*f, b"more"], id="appended to"),
        pytest.param(lambda f: [bytes([f[0][0] ^ 1]) + f[0][1:], *f[1:]], id="bit flipped"),
        pytest.param(lambda f: [], id="header only"),
    ],
)
def test_a_modified_snapshot_is_refused(small_frames, tamper):
    header, frames = _frames(crypto.seal_bytes(AGENT, bytes(300)))
    assert len(frames) > 3
    with pytest.raises(crypto.SnapshotCorruptError):
        _open(header + b"".join(tamper(frames)))


def test_another_agent_cannot_open_it():
    with pytest.raises(crypto.SnapshotKeyError):
        _open(crypto.seal_bytes(AGENT, b"x"), agent="did:web:agents.example:two")


def test_another_data_key_is_named_as_the_problem(monkeypatch):
    sealed = crypto.seal_bytes(AGENT, b"x")
    monkeypatch.setenv("KESTREL_DATA_KEY", "a-different-key-that-is-long-enough!")
    with pytest.raises(crypto.SnapshotKeyError, match="KESTREL_DATA_KEY"):
        _open(sealed)


@pytest.mark.parametrize("error", [ValueError("bad salt"), OSError("unreadable key file")])
@pytest.mark.parametrize("direction", ["encrypt", "decrypt"])
def test_every_way_the_key_can_fail_is_a_key_error(monkeypatch, error, direction):
    """Cold start reads any other error as "no snapshot" and starts empty."""
    sealed = crypto.seal_bytes(AGENT, b"x")
    monkeypatch.setattr(crypto, direction, _raise(error))
    with pytest.raises(crypto.SnapshotKeyError):
        crypto.seal_bytes(AGENT, b"x") if direction == "encrypt" else _open(sealed)


def test_a_malformed_salt_is_a_key_error(monkeypatch):
    sealed = crypto.seal_bytes(AGENT, b"x")
    monkeypatch.setenv("KESTREL_DATA_KEY_SALT", "not base64 of 32 bytes")
    with pytest.raises(crypto.SnapshotKeyError):
        _open(sealed)


def test_a_wrapped_key_of_the_wrong_length_is_a_key_error(monkeypatch):
    sealed = crypto.seal_bytes(AGENT, b"x")
    monkeypatch.setattr(crypto, "decrypt", lambda *args: b"short")
    with pytest.raises(crypto.SnapshotKeyError):
        _open(sealed)


@pytest.mark.parametrize("content", ["sealed", "garbage"])
def test_the_restored_file_is_closed_before_it_is_moved_or_removed(
    content, tmp_path, monkeypatch
):
    """Windows refuses both while it is open, and the restore would fail."""
    opened = []
    make = crypto.tempfile.NamedTemporaryFile

    def recording(*args, **kwargs):
        opened.append(make(*args, **kwargs))
        return opened[-1]

    def when_closed(real):
        def call(*args, **kwargs):
            assert opened[0].file.closed
            return real(*args, **kwargs)

        return call

    monkeypatch.setattr(crypto.tempfile, "NamedTemporaryFile", recording)
    monkeypatch.setattr(crypto.os, "replace", when_closed(crypto.os.replace))
    monkeypatch.setattr(crypto.Path, "unlink", when_closed(crypto.Path.unlink))
    sealed = crypto.seal_bytes(AGENT, b"database")
    dest = tmp_path / "restored.db"
    if content == "sealed":
        crypto.write_restored_snapshot(AGENT, sealed, dest, recorded_sealed=True)
        assert dest.read_bytes() == b"database"
    else:
        with pytest.raises(crypto.SnapshotCorruptError):
            crypto.write_restored_snapshot(AGENT, sealed[:-1], dest, recorded_sealed=True)
    assert opened


@pytest.mark.parametrize("cut", [5, len(crypto.MAGIC), len(crypto.MAGIC) + 1, len(crypto.MAGIC) + 9])
def test_a_snapshot_cut_inside_its_header_is_refused(cut):
    with pytest.raises(crypto.SnapshotCorruptError):
        _open(crypto.seal_bytes(AGENT, b"x")[:cut])


# ---------------------------------------------------------------------------
# What each target hands its transport
# ---------------------------------------------------------------------------


@pytest.fixture
def agent_db(tmp_path):
    path = tmp_path / "agent.db"
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("CREATE TABLE a2a_memory (id INTEGER PRIMARY KEY, content TEXT)")
        conn.execute("INSERT INTO a2a_memory (content) VALUES (?)", (SECRET,))
        conn.commit()
    return path


def _lighthouse(tmp_path, monkeypatch, sent):
    class Client:
        def __init__(self, *args, **kwargs):
            pass

        async def get_balance(self):
            return {"data": {"dataUsed": "0", "dataLimit": str(10**12)}}

        async def upload_car(self, *, body, tag, filename):
            car = b"".join(iter(lambda: body.read(lighthouse_rest.UPLOAD_CHUNK_BYTES), b""))
            sent.append(car)
            return {"Hash": "QmSnapshot", "Size": str(len(car))}

        async def upload(self, *, content, filename, tag):
            sent.append(content)
            return {"Hash": "QmManifest"}

        async def download(
            self, cid, timeout=None, *, expected_bytes=None, max_bytes=None, stall_seconds=None
        ):
            return sent[0]

        async def close(self):
            pass

    monkeypatch.setattr(lighthouse_rest, "LighthouseRestClient", Client)
    return LighthouseTarget(api_key="unit-test-key", agent_id=AGENT, state_dir=tmp_path)


def _gcs(tmp_path, monkeypatch, sent):
    class Blob:
        def __init__(self, name, chunk_size=None):
            self.name = name

        def upload_from_string(self, content, **kwargs):
            sent.append(content)

        def rewrite(self, source, **kwargs):
            return None, 0, 0

        @property
        def size(self):
            return len(sent[0])

        def download_as_bytes(self, **kwargs):
            return sent[0]

    def get_blob(name, **kwargs):
        return Blob(name) if sent else None

    target = GCSTarget("unit-test-bucket", agent_id=AGENT, state_dir=tmp_path)
    monkeypatch.setattr(
        target, "_get_bucket", lambda: SimpleNamespace(blob=Blob, get_blob=get_blob)
    )
    return target


def _ipfs(tmp_path, monkeypatch, sent):
    class Client:
        async def post(self, url, *, params=None, files=None, timeout=None):
            if files:
                sent.append(files["file"][1])
            return SimpleNamespace(
                raise_for_status=lambda: None,
                json=lambda: {"Hash": "QmIpfs"},
                content=sent[0] if sent else b"",
            )

    target = SovereignIPFSTarget("http://ipfs.invalid", AGENT, state_dir=tmp_path)
    target._client = Client()
    return target


def _s3(tmp_path, monkeypatch, sent):
    class Client:
        async def put_object(self, *, Bucket, Key, Body, Metadata=None):
            sent.append(Body)
            sent.append(json.dumps(Metadata or {}).encode())

    target = S3Target("unit-test-bucket", agent_id=AGENT)
    target._client = Client()
    return target


BUILDERS = {
    LighthouseTarget: _lighthouse,
    GCSTarget: _gcs,
    SovereignIPFSTarget: _ipfs,
    S3Target: _s3,
}
EVERY_TARGET = pytest.mark.parametrize(
    "build", BUILDERS.values(), ids=[cls.kind for cls in BUILDERS]
)
RESTORING_TARGETS = pytest.mark.parametrize(
    "build", [_lighthouse, _gcs, _ipfs], ids=["lighthouse", "gcs", "sovereign_ipfs"]
)


def test_every_shipped_target_is_covered_here():
    """A new target must be added above, so it cannot ship sending plaintext."""
    shipped = set()
    for module in pkgutil.walk_packages(sync_package.__path__, sync_package.__name__ + "."):
        for _, cls in inspect.getmembers(importlib.import_module(module.name), inspect.isclass):
            if issubclass(cls, targets.SyncTarget) and cls is not targets.SyncTarget:
                shipped.add(cls)
    assert shipped == set(BUILDERS)


def _assert_nothing_readable(sent, agent_db):
    assert sent, "the target sent nothing, so this proves nothing"
    raw = agent_db.read_bytes()
    assert SECRET.encode() in raw  # the probe works on plaintext
    for body in sent:
        assert SECRET.encode() not in body
        assert b"SQLite format 3" not in body
        assert b"a2a_memory" not in body


@pytest.mark.asyncio
@EVERY_TARGET
async def test_an_uploaded_snapshot_reveals_nothing(build, agent_db, tmp_path, monkeypatch):
    sent: list[bytes] = []
    target = build(tmp_path, monkeypatch, sent)

    result = await target.sync_snapshot(agent_db)

    assert result.success is True, result.error
    _assert_nothing_readable(sent, agent_db)
    assert any(crypto.MAGIC in body for body in sent)


@pytest.mark.asyncio
async def test_an_uploaded_wal_segment_reveals_nothing(agent_db, tmp_path, monkeypatch):
    sent: list[bytes] = []
    target = _s3(tmp_path, monkeypatch, sent)

    result = await target.sync_wal(agent_db, 0)

    assert result.success is True, result.error
    _assert_nothing_readable(sent, agent_db)
    assert _open(sent[0]) == agent_db.read_bytes()


@pytest.mark.asyncio
@EVERY_TARGET
async def test_without_a_data_key_nothing_is_sent(build, agent_db, tmp_path, monkeypatch):
    monkeypatch.delenv("KESTREL_DATA_KEY")
    monkeypatch.setattr(
        crypto, "encrypt", _raise(crypto.MasterKeyNotConfiguredError("KESTREL_DATA_KEY not set"))
    )
    sent: list[bytes] = []
    target = build(tmp_path, monkeypatch, sent)

    result = await target.sync_snapshot(agent_db)

    assert result.success is False
    assert "SnapshotKeyError" in result.error and "KESTREL_DATA_KEY" in result.error
    assert sent == []


def _raise(error):
    def call(*args, **kwargs):
        raise error

    return call


@pytest.mark.asyncio
async def test_the_public_manifest_omits_the_database_hash(agent_db, tmp_path, monkeypatch):
    sent: list[bytes] = []
    target = _lighthouse(tmp_path, monkeypatch, sent)

    await target.sync_snapshot(agent_db)

    public, local = json.loads(sent[1]), target._load_local_manifest()
    assert "content_hash" not in public
    assert public["snapshot_encryption"] == crypto.SNAPSHOT_ENCRYPTION
    assert local["content_hash"] and local["snapshot_cid"] == public["snapshot_cid"]


@pytest.mark.asyncio
@RESTORING_TARGETS
async def test_a_plaintext_latest_is_replaced_even_if_nothing_changed(
    build, agent_db, tmp_path, monkeypatch
):
    """The manifest of an upload made before snapshots were sealed."""
    sent: list[bytes] = []
    target = build(tmp_path, monkeypatch, sent)
    await target.sync_snapshot(agent_db)
    manifest = target._load_local_manifest()
    del manifest["snapshot_encryption"]
    target._save_local_manifest(manifest)
    sent.clear()

    result = await target.sync_snapshot(agent_db)

    assert not result.metadata.get("skipped")
    assert sent


def test_an_idle_database_is_not_unchanged_across_the_change(agent_db):
    """The service's own unchanged check would otherwise skip the pass that
    replaces the plaintext."""
    service = SyncService(str(agent_db))
    assert crypto.SNAPSHOT_ENCRYPTION in service._compute_db_fingerprint()


# ---------------------------------------------------------------------------
# Restoring
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@RESTORING_TARGETS
async def test_an_uploaded_snapshot_restores(build, agent_db, tmp_path, monkeypatch):
    target = build(tmp_path, monkeypatch, [])
    await target.sync_snapshot(agent_db)
    restored = tmp_path / "nested" / "restored.db"

    result = await target.restore_snapshot(restored)

    assert result.success is True, result.error
    assert result.bytes_synced == restored.stat().st_size
    with closing(sqlite3.connect(restored)) as conn:
        assert conn.execute("SELECT content FROM a2a_memory").fetchall() == [(SECRET,)]


@pytest.mark.asyncio
@RESTORING_TARGETS
@pytest.mark.parametrize("damage", ["key", "tampered", "garbage"])
async def test_a_snapshot_that_cannot_be_opened_raises_and_writes_nothing(
    build, damage, agent_db, tmp_path, monkeypatch
):
    sent: list[bytes] = []
    target = build(tmp_path, monkeypatch, sent)
    await target.sync_snapshot(agent_db)
    if damage == "key":
        monkeypatch.setenv("KESTREL_DATA_KEY", "a-different-key-that-is-long-enough!")
    elif damage == "garbage":
        sent[0] = b"<html>gateway error</html>"
    else:
        sealed = target._extract_snapshot_content(sent[0]) if build is _lighthouse else sent[0]
        flipped = sealed[:-1] + bytes([sealed[-1] ^ 1])
        sent[0] = target._build_snapshot_car(flipped)[0] if build is _lighthouse else flipped
    target_dir = tmp_path / "restore"
    target_dir.mkdir()
    existing = target_dir / "kestrel_prime.db"
    existing.write_bytes(b"what was here before")

    with pytest.raises(crypto.SnapshotCryptoError):
        await target.restore_snapshot(existing)

    assert existing.read_bytes() == b"what was here before"
    assert list(target_dir.iterdir()) == [existing]


def _forget_it_was_sealed(target) -> None:
    """Leave this host as one that last uploaded before snapshots were
    sealed: a manifest with no ``snapshot_encryption``, and no upload made by
    this process."""
    manifest = json.loads(target._manifest_path.read_text())
    del manifest["snapshot_encryption"]
    manifest.pop("snapshot_format", None)
    target._manifest_path.write_text(json.dumps(manifest))
    if hasattr(target, "_latest_cid"):
        target._latest_cid = None


async def _refused(target, dest: Path) -> None:
    dest.parent.mkdir(exist_ok=True)
    dest.write_bytes(b"what was here before")
    with pytest.raises(crypto.SnapshotUnauthenticatedError) as refusal:
        await target.restore_snapshot(dest)
    assert isinstance(refusal.value, crypto.SnapshotCryptoError)
    assert dest.read_bytes() == b"what was here before"
    assert list(dest.parent.iterdir()) == [dest]


def test_every_target_that_restores_is_held_to_the_plaintext_rule():
    """A restore added to a target (S3 has none) must be added to
    RESTORING_TARGETS, so it cannot ship accepting plaintext."""
    restoring = {cls for cls in BUILDERS if hasattr(cls, "restore_snapshot")}
    assert restoring == {LighthouseTarget, GCSTarget, SovereignIPFSTarget}
    assert not hasattr(S3Target, "restore_snapshot")


@pytest.mark.asyncio
@RESTORING_TARGETS
@pytest.mark.parametrize("opted_in", [False, True])
async def test_a_plaintext_download_of_a_snapshot_recorded_as_sealed_is_refused(
    build, opted_in, agent_db, tmp_path, monkeypatch
):
    """Whoever can write the bucket or the pinning account, or shape what the
    gateway returns, can put a plaintext database there. The manifest on this
    host says the snapshot was sealed, so it is not restored, opt-in or not."""
    if opted_in:
        _name_for_restore(monkeypatch, agent_db.read_bytes())
    sent: list[bytes] = []
    target = build(tmp_path, monkeypatch, sent)
    await target.sync_snapshot(agent_db)
    assert targets.manifest_records_sealed(target._load_local_manifest())
    sent[0] = agent_db.read_bytes()
    # A second process on this host: only the manifest file remembers.
    target = build(tmp_path, monkeypatch, sent)

    await _refused(target, tmp_path / "restore" / "kestrel_prime.db")


@pytest.mark.asyncio
async def test_lighthouse_refuses_plaintext_for_a_snapshot_it_uploaded_or_a_remote_manifest_names(
    agent_db, tmp_path, monkeypatch
):
    sent: list[bytes] = []
    target = _lighthouse(tmp_path, monkeypatch, sent)
    await target.sync_snapshot(agent_db)
    sealed_manifest = json.loads(target._manifest_path.read_text())
    sent[0] = agent_db.read_bytes()
    target._manifest_path.unlink()
    # Opted in throughout, so only the record can be what refuses.
    _name_for_restore(monkeypatch, agent_db.read_bytes())

    # This process uploaded it, and every upload is sealed.
    await _refused(target, tmp_path / "restore" / "kestrel_prime.db")

    # No local record at all: the remote manifest that named the CID says so.
    target._latest_cid = None
    target._last_remote_manifest = sealed_manifest

    async def from_uploads_api():
        return sealed_manifest["snapshot_cid"]

    monkeypatch.setattr(target, "_query_uploads_api", from_uploads_api)
    await _refused(target, tmp_path / "restore" / "kestrel_prime.db")


@pytest.mark.asyncio
@RESTORING_TARGETS
async def test_a_plaintext_snapshot_nothing_records_as_sealed_needs_the_opt_in(
    build, agent_db, tmp_path, monkeypatch, caplog
):
    sent: list[bytes] = []
    target = build(tmp_path, monkeypatch, sent)
    await target.sync_snapshot(agent_db)
    _forget_it_was_sealed(target)
    sent[0] = agent_db.read_bytes()
    monkeypatch.delenv(crypto.PLAINTEXT_RESTORE_ENV, raising=False)

    await _refused(target, tmp_path / "restore" / "kestrel_prime.db")

    _name_for_restore(monkeypatch, agent_db.read_bytes())
    restored = tmp_path / "restored.db"
    with caplog.at_level(logging.WARNING):
        result = await target.restore_snapshot(restored)

    assert result.success is True
    assert restored.read_bytes() == agent_db.read_bytes()
    assert "unencrypted snapshot" in caplog.text
    assert crypto.PLAINTEXT_RESTORE_ENV in caplog.text


def _name_for_restore(monkeypatch, content):
    monkeypatch.setenv(crypto.PLAINTEXT_RESTORE_ENV, hashlib.sha256(content).hexdigest())


@pytest.mark.parametrize("value", ["", "0", "1", "true", "yes", "sha256 of another file"])
def test_the_opt_in_names_one_file(value, agent_db, tmp_path, monkeypatch):
    """A value left set in a deploy must not accept whatever is uploaded next."""
    if value == "sha256 of another file":
        value = hashlib.sha256(b"SQLite format 3\x00another").hexdigest()
    monkeypatch.setenv(crypto.PLAINTEXT_RESTORE_ENV, value)
    content = agent_db.read_bytes()
    with pytest.raises(crypto.SnapshotUnauthenticatedError) as refusal:
        crypto.write_restored_snapshot(AGENT, content, tmp_path / "out.db", recorded_sealed=False)
    assert not (tmp_path / "out.db").exists()
    # The refusal names the value that would restore this file.
    assert f"{crypto.PLAINTEXT_RESTORE_ENV}={hashlib.sha256(content).hexdigest()}" in str(refusal.value)


def test_the_named_file_restores_in_either_case(agent_db, tmp_path, monkeypatch):
    content = agent_db.read_bytes()
    monkeypatch.setenv(crypto.PLAINTEXT_RESTORE_ENV, hashlib.sha256(content).hexdigest().upper())
    crypto.write_restored_snapshot(AGENT, content, tmp_path / "out.db", recorded_sealed=False)
    assert (tmp_path / "out.db").read_bytes() == content


@pytest.mark.asyncio
async def test_a_cold_start_does_not_boot_on_a_plaintext_file_swapped_for_a_sealed_snapshot(
    agent_db, tmp_path, monkeypatch
):
    """The real restore path, from boot: sealed manifest in the state dir,
    plaintext from the gateway. The agent neither boots on it nor starts
    empty."""
    from kestrel_sovereign.kestrel_agent import KestrelAgent

    sent: list[bytes] = []
    await _lighthouse(tmp_path, monkeypatch, sent).sync_snapshot(agent_db)
    sent[0] = agent_db.read_bytes()
    monkeypatch.setenv("LIGHTHOUSE_API_KEY", "unit-test-key")
    _name_for_restore(monkeypatch, sent[0])
    storage_path = tmp_path / "kestrel_prime.db"
    agent = SimpleNamespace(
        _record_serving=lambda: None,
        llm_service=None,
        _db_backend="sqlite",
        storage_path=str(storage_path),
        did=AGENT,
    )

    with pytest.raises(crypto.SnapshotUnauthenticatedError):
        await KestrelAgent._boot_phase_storage_privacy(agent, SimpleNamespace())

    assert not storage_path.exists()


def _tier(trust, outcome):
    target = AsyncMock(spec=targets.SyncTarget)
    target.name, target.trust_tier = f"fake://{trust.name}", trust
    target.health_check = AsyncMock(return_value=True)
    target.restore_snapshot = AsyncMock(side_effect=outcome)
    return target


@pytest.mark.asyncio
async def test_restore_by_trust_tries_the_next_tier_then_reports_the_key(agent_db, tmp_path):
    service = SyncService(str(agent_db))
    cannot = crypto.SnapshotKeyError("wrong key")
    service._targets = [
        _tier(targets.TrustTier.DELEGATED, [cannot, cannot]),
        _tier(targets.TrustTier.EXPEDIENT, [None, SimpleNamespace(success=True, bytes_synced=1)]),
    ]
    with pytest.raises(crypto.SnapshotKeyError):
        await service.restore_by_trust(tmp_path / "a.db")
    assert (await service.restore_by_trust(tmp_path / "b.db")).success is True


@pytest.mark.asyncio
async def test_a_cold_start_that_cannot_open_its_snapshot_does_not_start_empty(
    tmp_path, monkeypatch
):
    """Starting fresh here would upload an empty database as the latest."""
    from kestrel_sovereign.kestrel_agent import KestrelAgent

    monkeypatch.setenv("LIGHTHOUSE_API_KEY", "unit-test-key")
    monkeypatch.setattr(
        LighthouseTarget, "restore_snapshot", AsyncMock(side_effect=crypto.SnapshotKeyError("wrong"))
    )
    agent = SimpleNamespace(
        _record_serving=lambda: None,
        llm_service=None,
        _db_backend="sqlite",
        storage_path=str(tmp_path / "absent" / "kestrel_prime.db"),
        did=AGENT,
    )
    with pytest.raises(crypto.SnapshotKeyError):
        await KestrelAgent._boot_phase_storage_privacy(agent, SimpleNamespace())


class _UploadsApi:
    """Lighthouse as a cold start sees it: an uploads listing and the gateway."""

    def __init__(self, uploads, by_cid):
        self.uploads, self.by_cid = uploads, by_cid

    def __call__(self, *args, **kwargs):
        return self

    async def get_uploads(self, last_key=None):
        return {"fileList": self.uploads, "totalFiles": len(self.uploads)}

    async def download(
        self, cid, timeout=None, *, expected_bytes=None, max_bytes=None, stall_seconds=None
    ):
        return self.by_cid[cid]

    async def close(self):
        pass


@pytest.mark.asyncio
async def test_a_remote_manifest_read_at_cold_start_is_a_record(agent_db, tmp_path, monkeypatch):
    """No local record, no snapshot in the listing: the manifest the uploads
    API names is downloaded, and its word that the snapshot was sealed holds."""
    manifest = {"agent_id": AGENT, "snapshot_cid": "QmSnap", "snapshot_encryption": crypto.SNAPSHOT_ENCRYPTION}
    api = _UploadsApi(
        [{"cid": "QmManifest", "fileName": f"kestrel_manifest__{AGENT}__20261207_120000.json",
          "createdAt": "2026-12-07T12:00:00Z"}],
        {"QmManifest": json.dumps(manifest).encode(), "QmSnap": agent_db.read_bytes()},
    )
    monkeypatch.setattr(lighthouse_rest, "LighthouseRestClient", api)
    monkeypatch.delenv("LIGHTHOUSE_STATE_CID", raising=False)
    _name_for_restore(monkeypatch, agent_db.read_bytes())
    target = LighthouseTarget(api_key="unit-test-key", agent_id=AGENT, state_dir=tmp_path / "state")

    await _refused(target, tmp_path / "restore" / "kestrel_prime.db")


@pytest.mark.asyncio
@pytest.mark.parametrize("where", ["lighthouse", "sovereign_ipfs"])
async def test_a_record_speaks_only_for_the_snapshot_it_names(where, agent_db, tmp_path, monkeypatch):
    """An operator pointing restore at an older, unsealed snapshot by CID can
    still restore it by naming it: the sealed record is about another CID."""
    sent: list[bytes] = []
    target = (_lighthouse if where == "lighthouse" else _ipfs)(tmp_path, monkeypatch, sent)
    await target.sync_snapshot(agent_db)
    assert targets.manifest_records_sealed(target._load_local_manifest())
    legacy = agent_db.read_bytes()
    sent[0] = target._build_snapshot_car(legacy)[0] if where == "lighthouse" else legacy
    monkeypatch.setenv("LIGHTHOUSE_STATE_CID" if where == "lighthouse" else "SOVEREIGN_IPFS_CID", "QmOlder")
    _name_for_restore(monkeypatch, legacy)
    target = (_lighthouse if where == "lighthouse" else _ipfs)(tmp_path, monkeypatch, sent)

    result = await target.restore_snapshot(tmp_path / "restored.db")

    assert result.success is True
    assert (tmp_path / "restored.db").read_bytes() == legacy
