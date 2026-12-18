"""Doctor reads agent SQLite databases without changing them (#4518).

``kestrel doctor`` documents itself as making no changes, and is run before an
upgrade against a stopped host. Its governance probes used to open
``kestrel_prime.db`` read-write: that creates a missing database, and closing
the last connection to a WAL database checkpoints the WAL into the main file
and deletes both sidecars, so a diagnosis rewrote the database it reported on.
"""
from __future__ import annotations

import hashlib
import os
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path

import pytest

from kestrel_sovereign import doctor
from kestrel_sovereign.doctor import diagnose
from tests.unit.test_doctor import _patch_canonical, _seed_with_anchored_constitution

_DID = "did:test:Test"
_SIDECARS = ("", "-wal", "-shm")


def _leave_uncheckpointed_wal(database: Path, *statements: str) -> None:
    """Switch ``database`` to WAL, commit ``statements`` and die uncleanly.

    What a stopped host leaves behind when it did not shut down cleanly: the
    committed frames are only in ``-wal``, with its ``-shm`` beside it. The
    writer runs in a child process that exits without closing the connection,
    so nothing checkpoints the WAL on the way out.
    """
    script = (
        "import os, sqlite3, sys\n"
        "conn = sqlite3.connect(sys.argv[1])\n"
        "conn.execute('PRAGMA journal_mode=WAL')\n"
        "conn.execute('PRAGMA wal_autocheckpoint=0')\n"
        "for statement in sys.argv[2:]:\n"
        "    conn.execute(statement)\n"
        "conn.commit()\n"
        "os._exit(0)\n"
    )
    subprocess.run(
        [sys.executable, "-I", "-c", script, str(database), *statements],
        check=True,
    )
    assert Path(f"{database}-wal").stat().st_size > 0
    assert Path(f"{database}-shm").exists()


def _state(database: Path) -> dict:
    """Existence, size and mtime of the database and both sidecars, plus the
    bytes of the database and the WAL."""
    state: dict[str, object] = {}
    for suffix in _SIDECARS:
        member = Path(f"{database}{suffix}")
        if not member.exists():
            state[suffix] = None
            continue
        info = member.stat()
        state[suffix] = (info.st_size, info.st_mtime_ns)
        if suffix != "-shm":
            state[f"{suffix} bytes"] = member.read_bytes()
    return state


def _without_shm_mtime(state: dict) -> dict:
    """``state`` with the ``-shm`` mtime dropped and its size kept.

    A ``mode=ro`` reader of a WAL database records its read mark in the
    shared-memory index, which moves that file's mtime on Linux. That is not
    database content, the file is not created or resized, and it is the same
    read-only open ``validate_sqlite_core_schema_readiness`` and the Hold
    readiness check make. Nothing else may move.
    """
    trimmed: dict[str, object] = dict(state)
    shm = trimmed["-shm"]
    if isinstance(shm, tuple):
        trimmed["-shm"] = shm[0]
    return trimmed


def _wal_seeded_project(tmp_path: Path, monkeypatch) -> Path:
    text = b"# Kestrel Constitution\nv1\n"
    canonical = _patch_canonical(tmp_path, text)
    monkeypatch.setattr("kestrel_sovereign.config.CONSTITUTION_PATH", str(canonical))
    _seed_with_anchored_constitution(
        tmp_path,
        constitution_text=text,
        stored_hash=hashlib.sha256(text).hexdigest(),
    )
    database = tmp_path / "agent_data" / "test" / "kestrel_prime.db"
    _leave_uncheckpointed_wal(
        database,
        "CREATE TABLE doctor_probe_marker (value TEXT)",
        "INSERT INTO doctor_probe_marker VALUES ('only in the WAL')",
    )
    return database


def test_diagnose_leaves_a_wal_mode_agent_database_unchanged(tmp_path, monkeypatch):
    database = _wal_seeded_project(tmp_path, monkeypatch)
    before = _state(database)

    report = diagnose(tmp_path)

    # The probes still read the governance they exist to read.
    assert any("constitution anchored to current file" in m for m in report.ok), (
        report.ok,
        report.warn,
        report.fail,
    )
    after = _state(database)
    assert after["-wal"] is not None and after["-shm"] is not None, (
        "doctor checkpointed the WAL and deleted its sidecars"
    )
    assert _without_shm_mtime(after) == _without_shm_mtime(before)


def _source(database: Path) -> doctor._GovernanceSource:
    return doctor._GovernanceSource(
        anchor_path=database, agent_did=_DID, ownership_settled=False
    )


_READERS = {
    "discovery": lambda database: doctor._discover_agent_did(database),
    "ownership": lambda database: doctor._has_ownership_ledger(_source(database)),
    "rows": lambda database: doctor._fetch_rows(
        _source(database), "SELECT node_id FROM graph_nodes", "SELECT 1"
    ),
}


def _wal_only_agent(tmp_path: Path) -> Path:
    """A database whose agent row exists only in an uncheckpointed WAL."""
    database = tmp_path / "kestrel_prime.db"
    with closing(sqlite3.connect(database)) as seed, seed:
        seed.execute(
            "CREATE TABLE graph_nodes (node_id TEXT, node_type TEXT, label TEXT, "
            "properties TEXT)"
        )
    _leave_uncheckpointed_wal(
        database,
        f"INSERT INTO graph_nodes VALUES ('{_DID}', 'agent', 'Test', NULL)",
    )
    return database


@pytest.mark.parametrize("reader", sorted(_READERS))
def test_each_probe_reads_a_wal_database_without_checkpointing_it(tmp_path, reader):
    database = _wal_only_agent(tmp_path)
    before = _state(database)

    result = _READERS[reader](database)

    # The row is visible although it is only in the WAL: the read is not
    # blind to committed frames, as ``immutable=1`` would be.
    if reader == "discovery":
        assert result == _DID
    elif reader == "ownership":
        assert result == doctor._LedgerState(present=False, settled=False)
    else:
        assert result == [(_DID,)]
    after = _state(database)
    assert after["-wal"] is not None and after["-shm"] is not None
    assert _without_shm_mtime(after) == _without_shm_mtime(before)


@pytest.mark.parametrize("reader", sorted(_READERS))
def test_each_probe_reports_a_missing_database_instead_of_creating_it(
    tmp_path, reader
):
    database = tmp_path / "kestrel_prime.db"

    if reader == "rows":
        with pytest.raises(sqlite3.Error, match="does not exist"):
            _READERS[reader](database)
    else:
        result = _READERS[reader](database)
        assert isinstance(result, doctor._UnreadableDB)
        assert "does not exist" in result.reason

    assert sorted(p.name for p in tmp_path.iterdir()) == []


@pytest.mark.parametrize("reader", sorted(_READERS))
@pytest.mark.parametrize("sidecar", ["-journal", "-wal", "-shm"])
def test_each_probe_refuses_a_database_a_read_only_open_would_change(
    tmp_path, reader, sidecar
):
    """A rollback journal would be rolled back, and a lone ``-wal`` would get
    a new ``-shm``; doctor reports the database instead of opening it."""
    database = tmp_path / "kestrel_prime.db"
    with closing(sqlite3.connect(database)) as seed, seed:
        seed.execute("CREATE TABLE graph_nodes (node_id TEXT, node_type TEXT)")
    Path(f"{database}{sidecar}").write_bytes(b"left behind")
    if os.name != "nt":
        os.utime(database, ns=(1_000_000_000, 1_000_000_000))
    before = _state(database)

    if reader == "rows":
        with pytest.raises(sqlite3.Error, match="incomplete WAL sidecar pair"):
            _READERS[reader](database)
    else:
        result = _READERS[reader](database)
        assert isinstance(result, doctor._UnreadableDB)
        assert "incomplete WAL sidecar pair" in result.reason

    assert _state(database) == before
