import os
import shutil
import stat
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from errno import EBADF
from hashlib import sha256
from threading import Barrier
from uuid import uuid4

import pytest

from kestrel_sovereign.private_storage import PrivateStorageError
from kestrel_sovereign.storage import immutable_objects
from kestrel_sovereign.storage.immutable_objects import (
    ImmutableObjectCommitUncertainError,
    ImmutableObjectIntegrityError,
    ImmutableObjectVersion,
    LocalImmutableObjectStore,
)

pytestmark = pytest.mark.skipif(os.name != "posix", reason="requires POSIX custody")
_KEY = "companion/original/weights"
_DATA = b"already encrypted fixture bytes"
_LIMIT = 1024


@pytest.fixture
def root(tmp_path):
    path = tmp_path.resolve() / "objects"
    path.mkdir(mode=0o700)
    LocalImmutableObjectStore.initialize(path)
    return path


def _slot(root, key=_KEY):
    return root / sha256(key.encode()).hexdigest()


def _entries(root):
    return {path.name for path in root.iterdir()}


def test_create_only_and_independent_read_after_reopen(root):
    with LocalImmutableObjectStore(root) as store:
        receipt = store.create(_KEY, _DATA, maximum_bytes=_LIMIT)
        assert receipt.version.provider == "kestrel-local"
        assert type(receipt.version.value) is str
        assert receipt.sha256 == sha256(_DATA).hexdigest()
        assert receipt.size_bytes == len(_DATA)
        with pytest.raises(FileExistsError):
            store.create(_KEY, b"different bytes", maximum_bytes=_LIMIT)
    assert _entries(root) == {".store-id", _slot(root).name}
    with LocalImmutableObjectStore(root) as verifier:
        assert verifier.read_exact(receipt, maximum_bytes=len(_DATA)) == _DATA
        other = verifier.create("companion/other/weights", _DATA, maximum_bytes=_LIMIT)
        assert other.version != receipt.version


def test_same_key_concurrent_creators_cannot_replace_one_another(root):
    entered = Barrier(2, timeout=5)

    def put(data):
        with LocalImmutableObjectStore(root) as store:
            entered.wait()
            try:
                return store.create(_KEY, data, maximum_bytes=_LIMIT), data
            except FileExistsError:
                return None

    with ThreadPoolExecutor(max_workers=2) as workers:
        results = list(workers.map(put, (_DATA, b"another candidate")))
    (winner,) = [result for result in results if result is not None]
    receipt, data = winner
    assert _entries(root) == {".store-id", _slot(root).name}
    with LocalImmutableObjectStore(root) as verifier:
        assert verifier.read_exact(receipt, maximum_bytes=_LIMIT) == data


@pytest.mark.parametrize(
    "change", ["version", "provider", "legacy-generation", "hash", "size", "budget"]
)
def test_readback_requires_independent_exact_receipt(root, change):
    with LocalImmutableObjectStore(root) as store:
        receipt = store.create(_KEY, _DATA, maximum_bytes=_LIMIT)
        budget = _LIMIT
        error = ImmutableObjectIntegrityError
        if change == "version":
            receipt = replace(
                receipt, version=replace(receipt.version, value=uuid4().hex)
            )
        elif change == "provider":
            receipt = replace(receipt, version=ImmutableObjectVersion("gcs", "42"))
            error = ValueError
        elif change == "legacy-generation":
            receipt = replace(receipt, version=replace(receipt.version, value="42"))
            error = ValueError
        elif change == "hash":
            receipt = replace(receipt, sha256="f" * 64)
        elif change == "size":
            receipt = replace(receipt, size_bytes=receipt.size_bytes - 1)
        elif change == "budget":
            budget = receipt.size_bytes - 1
            error = ValueError
        with pytest.raises(error):
            store.read_exact(receipt, maximum_bytes=budget)


def test_no_readback_fallback_to_recreated_key_with_the_same_bytes(root):
    with LocalImmutableObjectStore(root) as store:
        original = store.create(_KEY, _DATA, maximum_bytes=_LIMIT)
        _slot(root).unlink()  # Operator action outside the backend API.
        with pytest.raises(FileNotFoundError):
            store.read_exact(original, maximum_bytes=_LIMIT)
        successor = store.create(_KEY, _DATA, maximum_bytes=_LIMIT)
        assert successor.version != original.version
        with pytest.raises(ImmutableObjectIntegrityError, match="version or key"):
            store.read_exact(original, maximum_bytes=_LIMIT)
        assert store.read_exact(successor, maximum_bytes=_LIMIT) == _DATA


@pytest.mark.parametrize("change", ["mutate", "hardlink", "symlink", "fifo", "mode"])
def test_readback_rejects_unowned_or_changed_bytes(root, change):
    with LocalImmutableObjectStore(root) as store:
        receipt = store.create(_KEY, _DATA, maximum_bytes=_LIMIT)
        path = _slot(root)
        error = ImmutableObjectIntegrityError
        if change == "mutate":
            with path.open("r+b") as opened:
                opened.seek(-1, os.SEEK_END)
                opened.write(b"x")
        elif change == "hardlink":
            os.link(path, root / "other-name")
        elif change == "symlink":
            path.rename(root / "original")
            path.symlink_to(root / "original")
            error = OSError
        elif change == "fifo":
            path.unlink()
            os.mkfifo(path, 0o600)
        elif change == "mode":
            path.chmod(0o644)
        with pytest.raises(error):
            store.read_exact(receipt, maximum_bytes=_LIMIT)


def test_same_bytes_cannot_move_an_object_to_another_key_or_root(root):
    key = "elsewhere"
    new_root = root.parent / "other"
    new_root.mkdir(mode=0o700)
    LocalImmutableObjectStore.initialize(new_root)
    with LocalImmutableObjectStore(root) as store:
        receipt = store.create(_KEY, _DATA, maximum_bytes=_LIMIT)
        shutil.copyfile(_slot(root), _slot(root, key))
        _slot(root, key).chmod(0o600)
        with pytest.raises(ImmutableObjectIntegrityError, match="version or key"):
            store.read_exact(replace(receipt, storage_key=key), maximum_bytes=_LIMIT)
        shutil.copyfile(_slot(root), _slot(new_root))
        _slot(new_root).chmod(0o600)
    with (
        LocalImmutableObjectStore(new_root) as store,
        pytest.raises(ImmutableObjectIntegrityError, match="version or key"),
    ):
        store.read_exact(receipt, maximum_bytes=_LIMIT)


def test_store_does_not_follow_a_replaced_root(root):
    with LocalImmutableObjectStore(root) as store:
        receipt = store.create(_KEY, _DATA, maximum_bytes=_LIMIT)
        original = root.with_name("original-objects")
        root.rename(original)
        root.mkdir(mode=0o700)
        with pytest.raises(ImmutableObjectIntegrityError, match="root changed"):
            store.read_exact(receipt, maximum_bytes=_LIMIT)
        with pytest.raises(ImmutableObjectIntegrityError, match="root changed"):
            store.create("replacement", _DATA, maximum_bytes=_LIMIT)
        assert not list(root.iterdir())
        assert _slot(original).exists()


def test_root_must_be_private_and_existing(root):
    alias = root.parent / "alias"
    alias.symlink_to(root, target_is_directory=True)
    with pytest.raises(ValueError, match="canonical path"):
        LocalImmutableObjectStore(alias)
    with pytest.raises(PrivateStorageError):
        LocalImmutableObjectStore(root.parent / "not-created")
    root.chmod(0o755)
    with pytest.raises(PrivateStorageError):
        LocalImmutableObjectStore(root)


def test_store_id_survives_device_renumbering_and_cannot_be_reinitialized(
    root, monkeypatch
):
    with LocalImmutableObjectStore(root) as store:
        receipt = store.create(_KEY, _DATA, maximum_bytes=_LIMIT)
    with pytest.raises(FileExistsError):
        LocalImmutableObjectStore.initialize(root)
    monkeypatch.setattr(
        immutable_objects, "_inode", lambda info: (info.st_dev + 1, info.st_ino)
    )
    with LocalImmutableObjectStore(root) as verifier:
        assert verifier.read_exact(receipt, maximum_bytes=_LIMIT) == _DATA


def test_initialization_requires_a_durable_parent_acknowledgement(
    tmp_path, monkeypatch
):
    parent = tmp_path.resolve()
    path = parent / "store"
    path.mkdir(mode=0o700)
    with pytest.raises(ImmutableObjectIntegrityError, match="not initialized"):
        LocalImmutableObjectStore(path)

    def fail_parent(fd):
        assert os.fstat(fd).st_ino == parent.stat().st_ino
        assert not _entries(path)
        raise OSError("test: parent acknowledgement failed")

    with monkeypatch.context() as faults:
        faults.setattr(os, "fsync", fail_parent)
        with pytest.raises(OSError, match="parent acknowledgement failed"):
            LocalImmutableObjectStore.initialize(path)
    assert not _entries(path)


def test_rejected_directory_object_closes_its_raw_descriptor(root, monkeypatch):
    with LocalImmutableObjectStore(root) as store:
        receipt = store.create(_KEY, _DATA, maximum_bytes=_LIMIT)
        slot = _slot(root)
        slot.unlink()
        slot.mkdir(mode=0o700)
        real_open = os.open
        seen = []

        def track_object(*args, **kwargs):
            fd = real_open(*args, **kwargs)
            if args[0] == slot.name:
                seen.append(fd)
            return fd

        with monkeypatch.context() as faults:
            faults.setattr(os, "open", track_object)
            with pytest.raises(ImmutableObjectIntegrityError, match="size or custody"):
                store.read_exact(receipt, maximum_bytes=_LIMIT)
        (descriptor,) = seen
        with pytest.raises(OSError) as error:
            os.fstat(descriptor)
        assert error.value.errno == EBADF


def test_failed_directory_fsync_is_uncertain_and_never_replaces(root, monkeypatch):
    real_fsync = os.fsync

    def fail_directory(fd):
        if stat.S_ISDIR(os.fstat(fd).st_mode):
            assert _entries(root) == {".store-id", _slot(root).name}
            assert _slot(root).stat().st_nlink == 1
            raise OSError("test: directory acknowledgement failed")
        real_fsync(fd)

    with LocalImmutableObjectStore(root) as store:
        with monkeypatch.context() as faults:
            faults.setattr(os, "fsync", fail_directory)
            with pytest.raises(ImmutableObjectCommitUncertainError):
                store.create(_KEY, _DATA, maximum_bytes=_LIMIT)
        before = _slot(root).read_bytes()
        with pytest.raises(FileExistsError):
            store.create(_KEY, b"overwrite refused", maximum_bytes=_LIMIT)
        assert _slot(root).read_bytes() == before
        assert _entries(root) == {".store-id", _slot(root).name}


def test_failed_file_fsync_never_publishes_partial_bytes(root, monkeypatch):
    def fail_file(fd):
        assert stat.S_ISREG(os.fstat(fd).st_mode)
        raise OSError("test: file flush failed")

    with (
        LocalImmutableObjectStore(root) as store,
        monkeypatch.context() as faults,
        pytest.raises(OSError, match="file flush failed"),
    ):
        faults.setattr(os, "fsync", fail_file)
        store.create(_KEY, _DATA, maximum_bytes=_LIMIT)
    assert _entries(root) == {".store-id"}


def test_close_and_preflight_budget_leave_no_objects(root):
    with (
        LocalImmutableObjectStore(root) as store,
        pytest.raises(ValueError, match="byte budget"),
    ):
        store.create(_KEY, _DATA, maximum_bytes=len(_DATA) - 1)
    with pytest.raises(RuntimeError, match="closed"):
        store.create(_KEY, _DATA, maximum_bytes=_LIMIT)
    assert _entries(root) == {".store-id"}
