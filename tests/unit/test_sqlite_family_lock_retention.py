"""Host-storage preparation keeps the locks SQLite holds on its files (#4459).

SQLite's POSIX locks belong to the process and the inode, and closing ANY
descriptor the process has on that inode releases every one of them. Host
storage preparation used to open and close descriptors on the database and its
``-shm`` WAL index to check and restrict them, so preparing a family this
process already had open (as server startup does: Stop receipts open the host
database, then the host control context prepares it again) silently released
the locks SQLite still believed it held. A ``mode=ro`` reader in another
process then found the WAL index unowned, truncated it, and the owner's next
WAL read faulted on the mapping with SIGBUS.

Every lock assertion here is made by an independent child process with
``F_GETLK``: the kernel's own record of who holds what, not SQLite's.
"""

from __future__ import annotations

import builtins
import io
import os
import sqlite3
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from kestrel_sovereign.host_features.storage import (
    DERIVED_HOST_DB_PATH_ENV,
    HOST_DB_PATH_ENV,
    HOST_FEATURE_DB_FILENAME,
    HostStorageError,
    prepare_host_database,
    prepare_stop_owner_lease_database,
    sqlite_family,
    stop_owner_lease_database_path,
)

pytestmark = pytest.mark.skipif(
    sys.platform not in ("darwin", "linux"),
    reason="POSIX record-lock custody; the probe knows these struct flock layouts",
)

FAMILIES = ("host", "lease")

# SQLite's unix VFS lock layout. A connection in WAL mode holds a read lock on
# the database's shared range for as long as it is open (the lock that tells a
# closing connection it is not the last), and a read lock on the WAL index's
# dead-man-switch byte for as long as it has the index mapped (the lock that
# tells a new connection the index is in use and must not be reset).
_PENDING_BYTE = 0x40000000
_SHARED_FIRST = _PENDING_BYTE + 2
_SHARED_SIZE = 510
_SHM_DMS_BYTE = (22 + 8) * 4 + 8

_LOCK_PROBE = r"""
import fcntl, os, struct, sys
path, start, length = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
fd = os.open(path, os.O_RDONLY)
try:
    if sys.platform == "darwin":
        layout = "@qqihh"  # l_start, l_len, l_pid, l_type, l_whence
        request = struct.pack(layout, start, length, 0, fcntl.F_WRLCK, os.SEEK_SET)
        reply = fcntl.fcntl(fd, fcntl.F_GETLK, request)
        _start, _length, pid, kind, _whence = struct.unpack(layout, reply)
    else:
        layout = "@hhqqi"  # l_type, l_whence, l_start, l_len, l_pid
        size = struct.calcsize(layout)
        request = struct.pack(layout, fcntl.F_WRLCK, os.SEEK_SET, start, length, 0)
        reply = fcntl.fcntl(fd, fcntl.F_GETLK, request + bytes(64))
        kind, _whence, _start, _length, pid = struct.unpack(layout, reply[:size])
finally:
    os.close(fd)
names = {fcntl.F_UNLCK: "unlocked", fcntl.F_RDLCK: "read", fcntl.F_WRLCK: "write"}
print(names[kind], pid if kind != fcntl.F_UNLCK else 0)
"""

# A plain SQLite owner in its own process, so a regression that faults the
# owner fails this test instead of killing the test runner.
_OWNER = r"""
import sqlite3, sys
from pathlib import Path
from kestrel_sovereign.host_features.storage import (
    prepare_host_database, prepare_stop_owner_lease_database,
)
kind, host, rounds = sys.argv[1], Path(sys.argv[2]), int(sys.argv[3])

def prepare():
    if kind == "host":
        return prepare_host_database(str(host))
    return prepare_stop_owner_lease_database(host)

database = prepare()
connection = sqlite3.connect(database, timeout=10)
connection.execute("PRAGMA journal_mode=WAL")
connection.execute("CREATE TABLE probe (n INTEGER PRIMARY KEY, payload BLOB NOT NULL)")
connection.execute("INSERT INTO probe (payload) VALUES (randomblob(2048))")
connection.commit()
if prepare() != database:
    raise SystemExit("the repeated preparation chose another database")
print("ready", flush=True)
sys.stdin.readline()
for _ in range(rounds):
    connection.execute("INSERT INTO probe (payload) VALUES (randomblob(2048))")
    connection.commit()
    connection.execute("SELECT count(*), sum(length(payload)) FROM probe").fetchone()
print("wrote", connection.execute("SELECT count(*) FROM probe").fetchone()[0], flush=True)
sys.stdin.readline()
connection.close()
print("closed", flush=True)
"""

# An ordinary read-only reader, like a diagnostic opening the database with
# mode=ro: it reads until the stop file appears.
_OBSERVER = r"""
import os, sqlite3, sys
uri, stop_file = sys.argv[1], sys.argv[2]
reads, errors = 0, []
while True:
    try:
        connection = sqlite3.connect(uri, uri=True, timeout=1)
        try:
            connection.execute("PRAGMA query_only = ON")
            connection.execute("SELECT count(*) FROM probe").fetchone()
        finally:
            connection.close()
        reads += 1
        if reads == 1:
            print("reading", flush=True)
    except sqlite3.Error as error:
        errors.append(str(error))
    if os.path.exists(stop_file):
        break
print("reads", reads, "errors", len(errors), errors[:3], flush=True)
"""


def _lock_holder(path: Path, start: int, length: int) -> tuple[str, int]:
    result = subprocess.run(
        [sys.executable, "-I", "-c", _LOCK_PROBE, os.fspath(path), str(start), str(length)],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    kind, pid = result.stdout.split()
    return kind, int(pid)


def _assert_sqlite_locks_held(database: Path, pid: int, moment: str) -> None:
    locks = {
        "database": _lock_holder(database, _SHARED_FIRST, _SHARED_SIZE),
        "wal-index": _lock_holder(Path(f"{database}-shm"), _SHM_DMS_BYTE, 1),
    }
    assert locks == {"database": ("read", pid), "wal-index": ("read", pid)}, (
        f"{moment}: the kernel no longer records the locks SQLite in pid {pid} "
        f"holds on {database.name}: {locks}"
    )


@pytest.fixture
def private_dir(tmp_path: Path) -> Path:
    directory = tmp_path / "host-data"
    directory.mkdir()
    directory.chmod(0o700)
    return directory


def _prepare(family: str, private_dir: Path) -> Path:
    host = private_dir / HOST_FEATURE_DB_FILENAME
    if family == "host":
        return prepare_host_database(str(host))
    return prepare_stop_owner_lease_database(host)


def _family_path(family: str, private_dir: Path) -> Path:
    host = private_dir / HOST_FEATURE_DB_FILENAME
    return host if family == "host" else stop_owner_lease_database_path(host)


def _commit_wal_write(connection: sqlite3.Connection) -> None:
    assert connection.execute("PRAGMA journal_mode=WAL").fetchone() == ("wal",)
    connection.execute("CREATE TABLE IF NOT EXISTS probe (value TEXT NOT NULL)")
    connection.execute("INSERT INTO probe VALUES ('committed')")
    connection.commit()


def _mode(path: Path) -> int:
    return stat.S_IMODE(path.lstat().st_mode)


@pytest.mark.timeout(120)
@pytest.mark.parametrize("family", FAMILIES)
def test_repeated_preparation_keeps_the_locks_of_an_open_connection(
    private_dir, family
):
    database = _prepare(family, private_dir)
    connection = sqlite3.connect(database)
    try:
        _commit_wal_write(connection)
        _assert_sqlite_locks_held(database, os.getpid(), "after the first preparation")

        for attempt in range(2):
            assert _prepare(family, private_dir) == database
            _assert_sqlite_locks_held(
                database, os.getpid(), f"after repeated preparation {attempt + 1}"
            )

        connection.execute("INSERT INTO probe VALUES ('after repeated preparation')")
        connection.commit()
        _assert_sqlite_locks_held(database, os.getpid(), "after a later write")
    finally:
        connection.close()


@pytest.mark.timeout(120)
@pytest.mark.parametrize("family", FAMILIES)
def test_restricting_a_loosened_member_of_an_open_family_keeps_its_locks(
    private_dir, family
):
    """The chmod branch itself, run against a family this process has open."""

    database = _prepare(family, private_dir)
    connection = sqlite3.connect(database)
    try:
        _commit_wal_write(connection)
        members = [database, Path(f"{database}-wal"), Path(f"{database}-shm")]
        for member in members:
            os.chmod(member, 0o644)
        _assert_sqlite_locks_held(database, os.getpid(), "after loosening by path")

        assert _prepare(family, private_dir) == database

        assert {member: _mode(member) for member in members} == {
            member: 0o600 for member in members
        }
        _assert_sqlite_locks_held(
            database, os.getpid(), "after restricting the open family by path"
        )
    finally:
        connection.close()


@pytest.mark.owns_host_paths
@pytest.mark.timeout(120)
@pytest.mark.parametrize("selection", ["default", "agent-data-root"])
def test_repeated_preparation_through_the_migration_check_keeps_the_locks(
    tmp_path, monkeypatch, selection
):
    """A store chosen without an explicit path is re-checked for prior stores.

    That is the selection a launched host uses, and every preparation runs the
    migration block over the open destination family, here loosened so its
    restricting branch runs too.
    """

    from kestrel_sovereign.paths import AGENT_DB_PATH_ENV, HOME_ENV

    project_home = tmp_path / "kestrel-home"
    project_home.mkdir()
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv(HOME_ENV, str(project_home))
    root = project_home
    if selection == "agent-data-root":
        root = tmp_path / "agent-data"
        monkeypatch.setenv(AGENT_DB_PATH_ENV, str(root))

    host = prepare_host_database()
    assert host == root / "host-data" / HOST_FEATURE_DB_FILENAME
    lease = prepare_stop_owner_lease_database(host)
    connections = [sqlite3.connect(host), sqlite3.connect(lease)]
    try:
        for connection in connections:
            _commit_wal_write(connection)
        members = [
            Path(f"{database}{suffix}")
            for database in (host, lease)
            for suffix in ("", "-wal", "-shm")
        ]
        for member in members:
            os.chmod(member, 0o644)

        assert prepare_host_database() == host
        assert prepare_stop_owner_lease_database(host) == lease

        for database in (host, lease):
            _assert_sqlite_locks_held(
                database, os.getpid(), "after preparing through the migration check"
            )
        assert {member: _mode(member) for member in members} == {
            member: 0o600 for member in members
        }
    finally:
        for connection in connections:
            connection.close()


@pytest.mark.asyncio
@pytest.mark.timeout(120)
async def test_server_startup_phases_keep_the_host_and_lease_locks(
    private_dir, monkeypatch
):
    """Stop receipts open both families, then the host context prepares again."""

    from fastapi import FastAPI

    from kestrel_sovereign import server
    from kestrel_sovereign.host_features.context import close_host_context_resources

    host = private_dir / HOST_FEATURE_DB_FILENAME
    lease = stop_owner_lease_database_path(host)
    monkeypatch.setenv(HOST_DB_PATH_ENV, str(host))
    monkeypatch.delenv(DERIVED_HOST_DB_PATH_ENV, raising=False)
    monkeypatch.delenv("KESTREL_DB_BACKEND", raising=False)
    monkeypatch.delenv("KESTREL_HOLD_BACKEND", raising=False)
    app = FastAPI()
    context = None

    await server._initialize_stop_receipts(app)
    try:
        assert app.state.stop_receipt_store_error == ""
        await app.state.stop_receipt_db.execute(
            "CREATE TABLE startup_probe (value TEXT NOT NULL)"
        )
        await app.state.stop_receipt_db.execute(
            "INSERT INTO startup_probe VALUES ('committed')"
        )
        for database in (host, lease):
            _assert_sqlite_locks_held(
                database, os.getpid(), "after Stop receipts opened it"
            )

        context = await server._build_host_control_context(app, None)

        assert context.db.backend.db_path == str(host)
        for database in (host, lease):
            _assert_sqlite_locks_held(
                database,
                os.getpid(),
                "after the host control context prepared the host database again",
            )
        await app.state.stop_receipt_db.execute(
            "INSERT INTO startup_probe VALUES ('after the host context')"
        )
        assert (
            await app.state.stop_receipt_db.fetchval(
                "SELECT count(*) FROM startup_probe"
            )
            == 2
        )
    finally:
        if context is not None:
            await close_host_context_resources(context)
        await server._shutdown_stop_receipts(app)


@pytest.mark.timeout(120)
@pytest.mark.parametrize("family", FAMILIES)
def test_read_only_observer_cannot_take_over_after_repeated_preparation(
    private_dir, tmp_path, family
):
    """The production shape: an owner keeps writing while ``mode=ro`` reads."""

    database = _family_path(family, private_dir)
    stop_file = tmp_path / "stop-observer"
    rounds = 200
    owner = subprocess.Popen(
        [
            sys.executable,
            "-c",
            _OWNER,
            family,
            str(private_dir / HOST_FEATURE_DB_FILENAME),
            str(rounds),
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    observer = None
    try:
        assert owner.stdout.readline() == "ready\n", owner.stderr.read()
        _assert_sqlite_locks_held(
            database, owner.pid, "after the owner prepared its open database again"
        )
        shm_size = Path(f"{database}-shm").stat().st_size

        observer = subprocess.Popen(
            [
                sys.executable,
                "-I",
                "-c",
                _OBSERVER,
                f"{database.as_uri()}?mode=ro",
                str(stop_file),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        assert observer.stdout.readline() == "reading\n", observer.stderr.read()
        owner.stdin.write("go\n")
        owner.stdin.flush()
        wrote = owner.stdout.readline()
        stop_file.touch()
        observer_report = observer.stdout.read()
        assert observer.wait(timeout=30) == 0, observer.stderr.read()

        assert owner.poll() is None, (
            f"the owner died with {owner.returncode} while a read-only observer "
            f"read ({observer_report.strip()}): {owner.stderr.read()}"
        )
        assert wrote == f"wrote {rounds + 1}\n", owner.stderr.read()
        _assert_sqlite_locks_held(
            database, owner.pid, "after the owner wrote beside a read-only observer"
        )
        assert Path(f"{database}-shm").stat().st_size >= shm_size

        owner.stdin.write("close\n")
        owner.stdin.flush()
        assert owner.stdout.readline() == "closed\n", owner.stderr.read()
        assert owner.wait(timeout=30) == 0, owner.stderr.read()
    finally:
        for process in (owner, observer):
            if process is not None and process.poll() is None:
                process.kill()
                process.wait(timeout=30)
        for process in (owner, observer):
            if process is not None:
                for stream in (process.stdin, process.stdout, process.stderr):
                    if stream is not None:
                        stream.close()

    # The owner's close was the last: it checkpointed and removed the WAL, and
    # every write it reported is in the main file.
    assert not Path(f"{database}-wal").exists()
    with sqlite3.connect(f"{database.as_uri()}?mode=ro&immutable=1", uri=True) as check:
        assert check.execute("SELECT count(*) FROM probe").fetchone() == (rounds + 1,)
    check.close()
    assert all(_mode(member) == 0o600 for member in sqlite_family(database) if member.exists())


@pytest.mark.parametrize("family", FAMILIES)
def test_repeated_preparation_opens_no_family_member(private_dir, monkeypatch, family):
    """No descriptor, from any opener, is taken on an existing family member."""

    database = _prepare(family, private_dir)
    connection = sqlite3.connect(database)
    try:
        _commit_wal_write(connection)
        members = {os.fspath(member) for member in sqlite_family(database)}
        opened: list[str] = []
        real_os_open, real_io_open = os.open, io.open

        def note(path) -> None:
            if not isinstance(path, int) and os.fspath(path) in members:
                opened.append(os.fspath(path))

        def spy_os_open(path, *args, **kwargs):
            note(path)
            return real_os_open(path, *args, **kwargs)

        def spy_io_open(path, *args, **kwargs):
            note(path)
            return real_io_open(path, *args, **kwargs)

        with monkeypatch.context() as watching:
            watching.setattr(os, "open", spy_os_open)
            watching.setattr(io, "open", spy_io_open)
            watching.setattr(builtins, "open", spy_io_open)
            assert _prepare(family, private_dir) == database

        assert opened == []
    finally:
        connection.close()


@pytest.mark.timeout(120)
def test_losing_the_creation_race_to_a_live_database_leaves_it_untouched(
    private_dir, monkeypatch
):
    """A database opened between the absence check and the create keeps its locks."""

    database = private_dir / HOST_FEATURE_DB_FILENAME
    connections: list[sqlite3.Connection] = []
    real_open = os.open

    def a_live_database_wins_the_race(path, flags, *args, **kwargs):
        if (
            not connections
            and not isinstance(path, int)
            and Path(os.fspath(path)) == database
            and flags & os.O_CREAT
        ):
            # Private from creation, as a racing preparer would have made it.
            previous = os.umask(0o077)
            try:
                connection = sqlite3.connect(database)
                connections.append(connection)
                _commit_wal_write(connection)
            finally:
                os.umask(previous)
        return real_open(path, flags, *args, **kwargs)

    try:
        with monkeypatch.context() as racing:
            racing.setattr(os, "open", a_live_database_wins_the_race)
            assert prepare_host_database(str(database)) == database
        assert connections, "the race was not exercised"
        _assert_sqlite_locks_held(database, os.getpid(), "after losing the creation race")
        assert _mode(database) == 0o600
    finally:
        for connection in connections:
            connection.close()


@pytest.mark.parametrize("family", FAMILIES)
def test_loose_stopped_family_is_restricted_in_place(private_dir, family):
    database = _family_path(family, private_dir)
    with sqlite3.connect(database) as connection:
        connection.execute("CREATE TABLE legacy (value TEXT)")
    connection.close()
    members = [database, Path(f"{database}-wal"), Path(f"{database}-shm")]
    for member in members[1:]:
        member.write_bytes(b"")
    inodes = {}
    for member in members:
        member.chmod(0o644)
        inodes[member] = member.lstat().st_ino

    assert _prepare(family, private_dir) == database

    assert {member: _mode(member) for member in members} == {
        member: 0o600 for member in members
    }
    assert {member: member.lstat().st_ino for member in members} == inodes


@pytest.mark.parametrize("family", FAMILIES)
def test_new_database_is_private_under_a_restrictive_umask(private_dir, family):
    previous = os.umask(0o277)
    try:
        database = _prepare(family, private_dir)
    finally:
        os.umask(previous)

    assert _mode(database) == 0o600
    assert database.lstat().st_size == 0


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("member_suffix", ["", "-wal", "-shm"])
def test_symbolic_link_member_is_refused_and_its_target_untouched(
    private_dir, tmp_path, family, member_suffix
):
    database = _family_path(family, private_dir)
    outside = tmp_path / "outside"
    outside.write_text("sensitive")
    outside.chmod(0o644)
    if member_suffix:
        database.write_bytes(b"")
        database.chmod(0o600)
    Path(f"{database}{member_suffix}").symlink_to(outside)

    with pytest.raises(HostStorageError, match="not regular"):
        _prepare(family, private_dir)

    assert _mode(outside) == 0o644
    assert outside.read_text() == "sensitive"


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("member_suffix", ["", "-wal", "-shm"])
def test_hard_linked_member_is_refused_before_it_is_restricted(
    private_dir, tmp_path, family, member_suffix
):
    database = _family_path(family, private_dir)
    database.write_bytes(b"")
    database.chmod(0o600)
    member = Path(f"{database}{member_suffix}")
    member.write_bytes(b"")
    member.chmod(0o644)
    os.link(member, tmp_path / "second-name")

    with pytest.raises(HostStorageError, match="2 hard links"):
        _prepare(family, private_dir)

    assert _mode(member) == 0o644


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("member_mode", [0o600, 0o644], ids=["0600", "0644"])
def test_member_owned_by_another_user_is_refused(
    private_dir, monkeypatch, family, member_mode
):
    database = _family_path(family, private_dir)
    database.write_bytes(b"")
    database.chmod(member_mode)
    this_runtime = os.geteuid()
    another_runtime = this_runtime + 1 if this_runtime else 1
    monkeypatch.setattr(os, "geteuid", lambda: another_runtime)

    with pytest.raises(HostStorageError, match="owned by uid"):
        _prepare(family, private_dir)

    assert _mode(database) == member_mode


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("replacement", ["symlink", "regular", "hardlink"])
def test_member_replaced_while_it_is_restricted_is_refused(
    private_dir, tmp_path, monkeypatch, family, replacement
):
    """A name swapped or linked between inspection and chmod is not taken as hardened."""

    database = _family_path(family, private_dir)
    database.write_bytes(b"original")
    database.chmod(0o644)
    outside = tmp_path / "outside"
    outside.write_text("sensitive")
    outside.chmod(0o644)
    real_chmod = os.chmod
    swaps: list[Path] = []

    def swap_then_chmod(path, mode, *args, **kwargs):
        if not swaps and Path(os.fspath(path)) == database:
            swaps.append(database)
            if replacement == "hardlink":
                os.link(database, tmp_path / "second-name")
            else:
                database.rename(tmp_path / "moved-aside")
            if replacement == "symlink":
                database.symlink_to(outside)
            elif replacement == "regular":
                database.write_bytes(b"replacement")
                database.chmod(0o644)
        return real_chmod(path, mode, *args, **kwargs)

    monkeypatch.setattr(os, "chmod", swap_then_chmod)

    with pytest.raises(HostStorageError, match="replaced|not regular|hard links"):
        _prepare(family, private_dir)

    assert swaps == [database]
    assert _mode(outside) == 0o644


@pytest.mark.parametrize("family", FAMILIES)
def test_platform_that_cannot_chmod_without_following_is_refused(
    private_dir, monkeypatch, family
):
    database = _family_path(family, private_dir)
    database.write_bytes(b"")
    database.chmod(0o644)

    def no_nofollow_chmod(path, mode, *, follow_symlinks=True, **kwargs):
        if not follow_symlinks:
            raise NotImplementedError("chmod: follow_symlinks unavailable on this platform")
        raise AssertionError("a link-following chmod is never the answer")

    monkeypatch.setattr(os, "chmod", no_nofollow_chmod)

    with pytest.raises(HostStorageError, match="without following a symbolic link"):
        _prepare(family, private_dir)

    assert _mode(database) == 0o644


@pytest.mark.parametrize("family", FAMILIES)
def test_private_family_needs_no_chmod_on_any_platform(
    private_dir, monkeypatch, family
):
    """Repeated preparation of an already-private family only inspects it."""

    database = _prepare(family, private_dir)
    connection = sqlite3.connect(database)
    try:
        _commit_wal_write(connection)

        def no_chmod(path, mode, **kwargs):
            raise NotImplementedError("chmod: follow_symlinks unavailable on this platform")

        with monkeypatch.context() as patched:
            patched.setattr(os, "chmod", no_chmod)
            assert _prepare(family, private_dir) == database
    finally:
        connection.close()


@pytest.mark.parametrize("family", FAMILIES)
def test_chmod_that_does_not_take_is_refused(private_dir, monkeypatch, family):
    """A filesystem that accepts chmod but keeps the mode is not private."""

    database = _family_path(family, private_dir)
    database.write_bytes(b"")
    database.chmod(0o644)
    monkeypatch.setattr(os, "chmod", lambda path, mode, **kwargs: None)

    with pytest.raises(HostStorageError, match="must have mode 0600; found 0644"):
        _prepare(family, private_dir)


# The primitive itself, without the family validation the preparers run after
# it: ``ensure_private_file`` must not report a file private on its own word.


def test_ensure_private_file_refuses_a_chmod_that_does_not_take(
    tmp_path, monkeypatch
):
    from kestrel_sovereign.private_storage import (
        PrivateStorageError,
        ensure_private_file,
    )

    path = tmp_path / "custody-file"
    path.write_bytes(b"")
    path.chmod(0o644)
    monkeypatch.setattr(os, "chmod", lambda path, mode, **kwargs: None)

    with pytest.raises(PrivateStorageError, match="must have mode 0600; found 0644"):
        ensure_private_file(path, label="probe")


def test_ensure_private_file_refuses_a_link_made_while_it_restricts(
    tmp_path, monkeypatch
):
    from kestrel_sovereign.private_storage import (
        PrivateStorageError,
        ensure_private_file,
    )

    path = tmp_path / "custody-file"
    path.write_bytes(b"")
    path.chmod(0o644)
    real_chmod = os.chmod

    def link_then_chmod(target, mode, *args, **kwargs):
        os.link(path, tmp_path / "second-name")
        return real_chmod(target, mode, *args, **kwargs)

    monkeypatch.setattr(os, "chmod", link_then_chmod)

    with pytest.raises(PrivateStorageError, match="2 hard links"):
        ensure_private_file(path, label="probe")
