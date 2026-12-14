"""Create-only storage of already protected bytes, with exact version readback.

The receipt describes storage, not authority. A caller owns authorization,
encryption, and the durable decision to adopt an object. This synchronous
primitive does not start or detach work on a caller's behalf.
"""

from __future__ import annotations

import hashlib
import os
import re
import stat
import struct
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Protocol, Self
from uuid import uuid4

from kestrel_sovereign.private_storage import (
    PRIVATE_DIRECTORY_MODE,
    PRIVATE_FILE_MODE,
    require_private_directory,
)


class ImmutableObjectIntegrityError(RuntimeError):
    """The available object or local directory is not the original one."""


class ImmutableObjectCommitUncertainError(RuntimeError):
    """Publication occurred, but durable acknowledgement was not established."""


@dataclass(frozen=True, slots=True)
class ImmutableObjectVersion:
    provider: str
    value: str

    def __post_init__(self) -> None:
        if (
            type(self.provider) is not str
            or not re.fullmatch(r"[a-z][a-z0-9-]{0,63}", self.provider)
            or type(self.value) is not str
            or not 1 <= len(self.value) <= 255
            or not self.value.isascii()
            or not self.value.isprintable()
            or self.value != self.value.strip()
        ):
            raise ValueError("invalid immutable object version")


def _key_bytes(storage_key: str) -> bytes:
    if type(storage_key) is not str or not storage_key.isprintable():
        raise ValueError("invalid immutable object key")
    key = storage_key.encode("utf-8")
    if not 1 <= len(key) <= 1024 or storage_key.strip() != storage_key:
        raise ValueError("invalid immutable object key")
    return key


@dataclass(frozen=True, slots=True)
class ImmutableObjectReceipt:
    storage_key: str
    version: ImmutableObjectVersion
    sha256: str
    size_bytes: int

    def __post_init__(self) -> None:
        _key_bytes(self.storage_key)
        if (
            type(self.version) is not ImmutableObjectVersion
            or type(self.sha256) is not str
            or not re.fullmatch(r"[0-9a-f]{64}", self.sha256)
            or type(self.size_bytes) is not int
            or not 0 < self.size_bytes < 2**63
        ):
            raise ValueError("invalid immutable object receipt")


class ImmutableObjectStore(Protocol):
    def create(
        self, storage_key: str, data: bytes, *, maximum_bytes: int
    ) -> ImmutableObjectReceipt:
        """Create a new key, never overwrite or recover a current object."""

    def read_exact(
        self, receipt: ImmutableObjectReceipt, *, maximum_bytes: int
    ) -> bytes:
        """Return verified bytes from precisely the independently pinned version."""


def _check_budget(size: int, maximum_bytes: int) -> None:
    if type(maximum_bytes) is not int or not 0 < size <= maximum_bytes < 2**63:
        raise ValueError("immutable object exceeds its positive byte budget")


def _inode(info: os.stat_result) -> tuple[int, int]:
    return info.st_dev, info.st_ino


def _owned(info: os.stat_result, mode: int) -> bool:
    return info.st_uid == os.geteuid() and stat.S_IMODE(info.st_mode) == mode


def _check_root(path: Path, fd: int) -> None:
    opened = os.fstat(fd)
    try:
        named = path.lstat()
    except OSError as error:
        raise ImmutableObjectIntegrityError("local object root was lost") from error
    if (
        not stat.S_ISDIR(opened.st_mode)
        or not stat.S_ISDIR(named.st_mode)
        or _inode(opened) != _inode(named)
        or not _owned(opened, PRIVATE_DIRECTORY_MODE)
    ):
        raise ImmutableObjectIntegrityError("local object root changed")


def _open_root(path: Path) -> int:
    if (
        not hasattr(os, "geteuid")
        or not hasattr(os, "O_NOFOLLOW")
        or not hasattr(os, "O_DIRECTORY")
    ):
        raise NotImplementedError("local immutable objects require POSIX custody")
    if not path.is_absolute() or path.resolve() != path:
        raise ValueError("local immutable storage root must be a canonical path")
    require_private_directory(path, label="immutable object")
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        _check_root(path, fd)
    except BaseException:
        os.close(fd)
        raise
    return fd


def _publish(
    directory: int,
    name: str,
    parts: tuple[bytes, ...],
    *,
    check_scope: Callable[[], None],
) -> None:
    stage = f".stage-{uuid4().hex}"
    fd = os.open(
        stage,
        os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
        PRIVATE_FILE_MODE,
        dir_fd=directory,
    )
    staged = True
    linked = False
    try:
        try:
            with os.fdopen(fd, "wb", closefd=False) as output:
                os.fchmod(fd, PRIVATE_FILE_MODE)
                for part in parts:
                    output.write(part)
                output.flush()
                os.fsync(fd)
        finally:
            os.close(fd)
        check_scope()
        os.link(
            stage,
            name,
            src_dir_fd=directory,
            dst_dir_fd=directory,
            follow_symlinks=False,
        )
        linked = True
        os.unlink(stage, dir_fd=directory)
        staged = False
        os.fsync(directory)
        check_scope()
    except BaseException as error:
        if staged:
            try:
                os.unlink(stage, dir_fd=directory)
            except FileNotFoundError:
                pass
            except OSError as cleanup_error:
                error.add_note(f"local staging cleanup failed: {cleanup_error}")
        if linked and isinstance(error, (OSError, ImmutableObjectIntegrityError)):
            raise ImmutableObjectCommitUncertainError(
                "local object publication could not be acknowledged"
            ) from error
        raise


def _regular_file(info: os.stat_result, size: int) -> bool:
    return (
        stat.S_ISREG(info.st_mode)
        and _owned(info, PRIVATE_FILE_MODE)
        and info.st_nlink == 1
        and info.st_size == size
    )


@contextmanager
def _open_exact_file(directory: int, name: str, size: int) -> Iterator[BinaryIO]:
    fd = os.open(
        name,
        os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK,
        dir_fd=directory,
    )
    try:
        before = os.fstat(fd)
        if not _regular_file(before, size):
            raise ImmutableObjectIntegrityError("local object size or custody changed")
        with os.fdopen(fd, "rb", closefd=False) as source:
            yield source
            after = os.fstat(fd)
            named = os.stat(name, dir_fd=directory, follow_symlinks=False)
            if (
                not _regular_file(after, size)
                or _inode(before) != _inode(named)
                or before.st_mtime_ns != after.st_mtime_ns
                or before.st_ctime_ns != after.st_ctime_ns
            ):
                raise ImmutableObjectIntegrityError("local object identity changed")
    finally:
        os.close(fd)


class LocalImmutableObjectStore:
    """POSIX backend on a dedicated, caller-owned 0700 directory.

    A version is randomly assigned and persisted alongside the stored bytes.
    The private on-disk header is not part of the caller's bytes or any wire
    format. Explicit initialization seals a durable root ID. The caller
    supplies a private root under an already durable parent. This class cannot
    stop another process running as the same OS user from deleting local files.
    Readback never substitutes a recreated or current value for a receipt.
    """

    PROVIDER = "kestrel-local"
    _HEADER = struct.Struct("!8s16s32s16s")
    _MAGIC = b"KOBJ-v1\0"
    _ROOT_ID = ".store-id"
    _ROOT_ID_BYTES = 16

    def __init__(self, root: Path) -> None:
        self._root = Path(root)
        self._lock = threading.Lock()
        self._fd: int | None = _open_root(self._root)
        try:
            self._root_id = self._read_root_id(self._fd)
            self._check_scope(self._fd)
        except BaseException:
            self.close()
            raise

    @classmethod
    def initialize(cls, root: Path) -> None:
        """Seal an existing empty 0700 root below an already durable parent."""
        path = Path(root)
        directory = _open_root(path)
        try:
            with os.scandir(directory) as entries:
                if next(entries, None) is not None:
                    raise FileExistsError(
                        "local object initialization requires an empty root"
                    )
            parent = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
            try:
                named = os.stat(path.name, dir_fd=parent, follow_symlinks=False)
                if _inode(named) != _inode(os.fstat(directory)):
                    raise ImmutableObjectIntegrityError("local object root changed")
                # A durable child cannot make its own directory entry durable.
                os.fsync(parent)
            finally:
                os.close(parent)
            _publish(
                directory,
                cls._ROOT_ID,
                (uuid4().bytes,),
                check_scope=lambda: _check_root(path, directory),
            )
        finally:
            os.close(directory)

    @classmethod
    def _read_root_id(cls, directory: int) -> bytes:
        try:
            with _open_exact_file(
                directory, cls._ROOT_ID, cls._ROOT_ID_BYTES
            ) as source:
                root_id = source.read(cls._ROOT_ID_BYTES + 1)
        except FileNotFoundError as error:
            raise ImmutableObjectIntegrityError(
                "local object root is not initialized"
            ) from error
        if len(root_id) != cls._ROOT_ID_BYTES:
            raise ImmutableObjectIntegrityError("local object root ID changed")
        return root_id

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        with self._lock:
            if self._fd is not None:
                fd, self._fd = self._fd, None
                os.close(fd)

    def _check_scope(self, fd: int) -> None:
        _check_root(self._root, fd)
        if self._read_root_id(fd) != self._root_id:
            raise ImmutableObjectIntegrityError("local object root ID changed")

    @contextmanager
    def _directory(self) -> Iterator[int]:
        with self._lock:
            if self._fd is None:
                raise RuntimeError("local immutable object store is closed")
            self._check_scope(self._fd)
            yield self._fd

    @staticmethod
    def _key_digest(storage_key: str) -> bytes:
        return hashlib.sha256(_key_bytes(storage_key)).digest()

    def _header(self, version: bytes, key: bytes) -> bytes:
        return self._HEADER.pack(self._MAGIC, version, key, self._root_id)

    def create(
        self, storage_key: str, data: bytes, *, maximum_bytes: int
    ) -> ImmutableObjectReceipt:
        if type(data) is not bytes:
            raise TypeError("immutable object data must be bytes")
        _check_budget(len(data), maximum_bytes)
        key = self._key_digest(storage_key)
        version = uuid4()
        receipt = ImmutableObjectReceipt(
            storage_key,
            ImmutableObjectVersion(self.PROVIDER, version.hex),
            hashlib.sha256(data).hexdigest(),
            len(data),
        )
        with self._directory() as directory:
            _publish(
                directory,
                key.hex(),
                (self._header(version.bytes, key), data),
                check_scope=lambda: self._check_scope(directory),
            )
        return receipt

    def read_exact(
        self, receipt: ImmutableObjectReceipt, *, maximum_bytes: int
    ) -> bytes:
        if (
            type(receipt) is not ImmutableObjectReceipt
            or receipt.version.provider != self.PROVIDER
            or not re.fullmatch(r"[0-9a-f]{32}", receipt.version.value)
        ):
            raise ValueError("receipt does not name a local immutable version")
        _check_budget(receipt.size_bytes, maximum_bytes)
        key = self._key_digest(receipt.storage_key)
        with self._directory() as directory:
            with _open_exact_file(
                directory, key.hex(), self._HEADER.size + receipt.size_bytes
            ) as source:
                if source.read(self._HEADER.size) != self._header(
                    bytes.fromhex(receipt.version.value), key
                ):
                    raise ImmutableObjectIntegrityError(
                        "local object version or key changed"
                    )
                data = source.read(receipt.size_bytes + 1)
                if (
                    len(data) != receipt.size_bytes
                    or hashlib.sha256(data).hexdigest() != receipt.sha256
                ):
                    raise ImmutableObjectIntegrityError("local object bytes changed")
            self._check_scope(directory)
        return data
