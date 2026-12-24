"""POSIX-oriented custody primitives for sensitive host-runtime files.

The helpers in this module establish a narrow, reusable contract shared by
host-owned stores: real directories, regular single-link files, no leaf
symlink traversal, and owner-only modes.  They intentionally do not decide
*where* a feature stores data or how a feature migrates it.
"""

from __future__ import annotations

import os
import stat
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

PRIVATE_DIRECTORY_MODE = 0o700
PRIVATE_FILE_MODE = 0o600


class PrivateStorageError(RuntimeError):
    """Sensitive local storage cannot be opened with exclusive custody."""


def lock_file_descriptor(descriptor: int, *, blocking: bool = True) -> Any:
    """Take one cross-process exclusive lock, optionally refusing contention.

    Returns the token :func:`unlock_file_descriptor` needs. A refused
    non-blocking attempt raises ``OSError``. The lock belongs to the open file
    description, so two descriptors opened separately contend even inside one
    process.
    """

    if os.name == "nt":  # pragma: no cover - exercised on Windows CI
        import ctypes
        import msvcrt
        from ctypes import wintypes

        class _Overlapped(ctypes.Structure):
            _fields_ = [
                ("Internal", ctypes.c_size_t),
                ("InternalHigh", ctypes.c_size_t),
                ("Offset", wintypes.DWORD),
                ("OffsetHigh", wintypes.DWORD),
                ("hEvent", wintypes.HANDLE),
            ]

        overlapped = _Overlapped()
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        if not kernel32.LockFileEx(
            wintypes.HANDLE(msvcrt.get_osfhandle(descriptor)),
            0x00000002 | (0 if blocking else 0x00000001),
            0,
            1,
            0,
            ctypes.byref(overlapped),
        ):
            raise ctypes.WinError(ctypes.get_last_error())
        return overlapped

    import fcntl

    fcntl.flock(descriptor, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
    return None


def unlock_file_descriptor(descriptor: int, token: Any) -> None:
    """Release a lock obtained by :func:`lock_file_descriptor`."""

    if os.name == "nt":  # pragma: no cover - exercised on Windows CI
        import ctypes
        import msvcrt
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        if not kernel32.UnlockFileEx(
            wintypes.HANDLE(msvcrt.get_osfhandle(descriptor)),
            0,
            1,
            0,
            ctypes.byref(token),
        ):
            raise ctypes.WinError(ctypes.get_last_error())
        return

    import fcntl

    fcntl.flock(descriptor, fcntl.LOCK_UN)


def absolute_without_following_leaf(path: Path) -> Path:
    """Return an absolute normalized path without resolving a leaf symlink."""
    return Path(os.path.abspath(path.expanduser()))


def path_exists(path: Path) -> bool:
    """Return whether ``path`` exists as a directory entry, including links."""
    try:
        path.lstat()
        return True
    except FileNotFoundError:
        return False


def _create_missing_private_directories(path: Path, *, label: str) -> None:
    """Create every missing path component as ``0700``.

    ``Path.mkdir(parents=True, mode=...)`` applies ``mode`` only to the leaf;
    under a permissive umask it can briefly create intermediate custody
    directories as ``0777``. Build the missing suffix one component at a time
    so every object is private at creation, and validate a concurrent creator.
    """
    missing: list[Path] = []
    cursor = path
    while True:
        try:
            cursor.lstat()
            break
        except FileNotFoundError:
            missing.append(cursor)
            parent = cursor.parent
            if parent == cursor:
                break
            cursor = parent
        except OSError as exc:
            raise PrivateStorageError(
                f"cannot inspect {label} directory {cursor}: {exc}"
            ) from exc

    for directory in reversed(missing):
        try:
            directory.mkdir(mode=PRIVATE_DIRECTORY_MODE, exist_ok=False)
            st = directory.lstat()
        except FileExistsError:
            # Validate an object created after the missing-path walk.
            st = directory.lstat()
        except OSError as exc:
            raise PrivateStorageError(
                f"cannot create private {label} directory {directory}: {exc}"
            ) from exc
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
            raise PrivateStorageError(
                f"{label} custody path must be a real directory, not a link or "
                f"special file: {directory}"
            )
        try:
            directory.chmod(PRIVATE_DIRECTORY_MODE)
        except OSError as exc:
            raise PrivateStorageError(
                f"cannot restrict {label} directory {directory} to mode 0700: "
                f"{exc}"
            ) from exc


def ensure_private_directory(path: Path, *, label: str = "storage") -> None:
    """Create or validate one real directory, then enforce mode ``0700``."""
    try:
        st = path.lstat()
    except FileNotFoundError:
        _create_missing_private_directories(path, label=label)
        st = path.lstat()
    except OSError as exc:
        raise PrivateStorageError(
            f"cannot inspect {label} directory {path}: {exc}"
        ) from exc

    if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
        raise PrivateStorageError(
            f"{label} custody path must be a real directory, not a link or "
            f"special file: {path}"
        )
    try:
        path.chmod(PRIVATE_DIRECTORY_MODE)
    except OSError as exc:
        raise PrivateStorageError(
            f"cannot restrict {label} directory {path} to mode 0700: {exc}"
        ) from exc


def require_private_directory(path: Path, *, label: str = "storage") -> None:
    """Validate an operator-owned directory without changing its permissions.

    Explicit file overrides may point beneath directories Kestrel does not own.
    Mutating such a parent (for example ``/data`` or ``/tmp``) would be unsafe,
    so overrides must provide a dedicated directory that is already ``0700``.
    """
    try:
        st = path.lstat()
    except OSError as exc:
        raise PrivateStorageError(
            f"cannot inspect {label} directory {path}: {exc}"
        ) from exc
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
        raise PrivateStorageError(
            f"{label} custody path must be a real directory, not a link or "
            f"special file: {path}"
        )
    if os.name != "nt" and stat.S_IMODE(st.st_mode) != PRIVATE_DIRECTORY_MODE:
        raise PrivateStorageError(
            f"{label} directory {path} must have mode 0700; found "
            f"{stat.S_IMODE(st.st_mode):04o}"
        )


def _require_exclusive_regular_file(
    st: os.stat_result, path: Path, *, label: str
) -> None:
    """Refuse anything but a regular file with exactly one name.

    Given an ``lstat`` result, a symbolic link is refused here too: its own
    mode is ``S_IFLNK``, never ``S_IFREG``.
    """

    if not stat.S_ISREG(st.st_mode):
        raise PrivateStorageError(f"{label} custody file is not regular: {path}")
    if st.st_nlink != 1:
        raise PrivateStorageError(
            f"{label} custody file has {st.st_nlink} hard links; exclusive "
            f"custody cannot be established: {path}"
        )


def _open_private_file(
    path: Path,
    flags: int,
    *,
    label: str,
    harden: bool,
) -> int:
    """Open one private file and either harden or validate its custody mode."""

    nofollow = getattr(os, "O_NOFOLLOW", 0)
    if not nofollow and path_exists(path):  # pragma: no cover - Windows fallback
        try:
            if stat.S_ISLNK(path.lstat().st_mode):
                raise PrivateStorageError(
                    f"{label} custody file must not be a symbolic link: {path}"
                )
        except OSError as exc:
            raise PrivateStorageError(
                f"cannot inspect private {label} file {path}: {exc}"
            ) from exc
    try:
        fd = os.open(path, flags | nofollow, PRIVATE_FILE_MODE)
    except OSError as exc:
        raise PrivateStorageError(
            f"cannot open private {label} file {path}: {exc}"
        ) from exc
    try:
        st = os.fstat(fd)
        _require_exclusive_regular_file(st, path, label=label)
        if harden and os.name != "nt":
            # Windows' CRT exposes fchmod on some Python versions, but it
            # cannot establish POSIX owner-only custody. In particular it
            # rejects a read-only descriptor when an immutable Hold witness
            # is verified after publication. Windows custody is checked by
            # file type/link count here, not by a misleading chmod call.
            if hasattr(os, "fchmod"):
                os.fchmod(fd, PRIVATE_FILE_MODE)
            else:  # pragma: no cover - POSIX Python normally has fchmod
                path.chmod(PRIVATE_FILE_MODE)
        elif os.name != "nt" and stat.S_IMODE(st.st_mode) != PRIVATE_FILE_MODE:
            raise PrivateStorageError(
                f"{label} custody file {path} must have mode 0600; found "
                f"{stat.S_IMODE(st.st_mode):04o}"
            )
        return fd
    except (OSError, PrivateStorageError):
        os.close(fd)
        raise


def open_private_file(
    path: Path,
    flags: int,
    *,
    label: str = "storage",
) -> int:
    """Open a non-link, single-link regular file and enforce mode ``0600``."""

    return _open_private_file(path, flags, label=label, harden=True)


def open_private_file_for_validation(
    path: Path,
    flags: int = os.O_RDONLY,
    *,
    label: str = "storage",
) -> int:
    """Open an existing private file without changing its custody metadata."""

    mutating_flags = os.O_CREAT | os.O_TRUNC | os.O_APPEND | os.O_WRONLY
    if flags & mutating_flags:
        raise ValueError("validation-only private file open cannot mutate the file")
    return _open_private_file(path, flags, label=label, harden=False)


def _lstat_private_file(path: Path, *, label: str) -> os.stat_result:
    try:
        return path.lstat()
    except OSError as exc:
        raise PrivateStorageError(
            f"cannot inspect private {label} file {path}: {exc}"
        ) from exc


def _create_private_file(path: Path, *, label: str) -> None:
    """Create ``path`` empty with mode ``0600`` unless something is already there.

    ``O_EXCL`` makes the descriptor closed here one on a new inode that this
    call created, never one on a file SQLite already has open: a database
    another opener created first makes the open fail and is left alone. The
    descriptor is closed at once, so only a second thread of this process
    opening the same path with SQLite between those two calls could lose a
    lock to it. A name that appears first (a concurrent creator, or a link)
    is left for the caller to inspect.
    """

    flags = (
        os.O_WRONLY
        | os.O_CREAT
        | os.O_EXCL
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_CLOEXEC", 0)
    )
    try:
        fd = os.open(path, flags, PRIVATE_FILE_MODE)
    except FileExistsError:
        return
    except OSError as exc:
        raise PrivateStorageError(
            f"cannot create private {label} file {path}: {exc}"
        ) from exc
    os.close(fd)


def _require_owned_by_this_runtime(
    st: os.stat_result, path: Path, *, label: str
) -> None:
    """Refuse a file another user owns, unless this runtime is root.

    Opening a file read-write and ``fchmod``-ing it enforced this implicitly;
    a path-only check has to say it.
    """

    effective_uid = os.geteuid()
    if effective_uid != 0 and st.st_uid != effective_uid:
        raise PrivateStorageError(
            f"{label} custody file {path} is owned by uid {st.st_uid}, not "
            f"by this runtime (uid {effective_uid}); exclusive custody "
            "cannot be established"
        )


def ensure_private_file(path: Path, *, label: str = "storage") -> None:
    """Securely create or harden a regular file without opening it.

    An existing file is checked and restricted by path, never through a
    descriptor (#4459). The files this hardens include live SQLite databases
    and their ``-shm`` WAL index, on which SQLite holds POSIX record locks.
    Those locks belong to the process, and closing ANY descriptor the process
    has on the same inode releases every one of them, SQLite's included.
    SQLite then believes it still holds locks the kernel no longer records,
    and another process that opens the database (even ``mode=ro``) can take
    the WAL index for its own and truncate it under the mapped pages of this
    one: a later WAL read here faults with SIGBUS.

    The custody contract is that of :func:`open_private_file`: a regular file
    with one name (a symbolic link is refused, not followed), owned by this
    runtime, left at mode ``0600``. A missing file is created ``0600``
    exclusively.
    Restricting a looser mode uses ``chmod`` without following links and then
    confirms the same inode is now private; a platform that can only follow
    a link to change a mode is refused rather than risk restricting a link's
    target. A file that is already private is only inspected.

    Known limit: unlike a descriptor, a name can be renamed between the check
    and the ``chmod``. A name replaced or hard-linked in that window is
    refused afterwards, but the file it then named may already have been
    restricted to ``0600``. Only whoever can rename entries in the file's
    directory can do that, and they could equally put a link in place of a
    database before SQLite opens it by name, so custody already trusts them.
    """

    try:
        before = path.lstat()
    except FileNotFoundError:
        _create_private_file(path, label=label)
        before = _lstat_private_file(path, label=label)
    except OSError as exc:
        raise PrivateStorageError(
            f"cannot inspect private {label} file {path}: {exc}"
        ) from exc
    _require_exclusive_regular_file(before, path, label=label)
    if os.name == "nt":
        # Windows custody is file type and link count; see _open_private_file.
        return
    _require_owned_by_this_runtime(before, path, label=label)
    if stat.S_IMODE(before.st_mode) == PRIVATE_FILE_MODE:
        return
    try:
        os.chmod(path, PRIVATE_FILE_MODE, follow_symlinks=False)
    except NotImplementedError as exc:
        # Linux reports a link swapped in since the lstat this way too, so
        # name the link when that is what is there now.
        _require_exclusive_regular_file(
            _lstat_private_file(path, label=label), path, label=label
        )
        raise PrivateStorageError(
            f"cannot restrict private {label} file {path} to mode 0600 on "
            "this platform without following a symbolic link; restrict it "
            f"with chmod 600 and retry: {exc}"
        ) from exc
    except OSError as exc:
        raise PrivateStorageError(
            f"cannot restrict private {label} file {path} to mode 0600: {exc}"
        ) from exc
    after = _lstat_private_file(path, label=label)
    if (after.st_dev, after.st_ino) != (before.st_dev, before.st_ino):
        raise PrivateStorageError(
            f"{label} custody file {path} was replaced while it was being "
            "restricted to mode 0600"
        )
    _require_exclusive_regular_file(after, path, label=label)
    if stat.S_IMODE(after.st_mode) != PRIVATE_FILE_MODE:
        raise PrivateStorageError(
            f"{label} custody file {path} must have mode 0600; found "
            f"{stat.S_IMODE(after.st_mode):04o}"
        )


@contextmanager
def exclusive_private_file_lock(
    path: Path,
    *,
    label: str = "storage",
    blocking: bool = True,
) -> Iterator[int]:
    """Serialize one private-file protocol across processes.

    The lock file is durable protocol structure rather than authoritative
    payload. Keeping it after release lets every process contend on the same
    inode and makes process death release ownership without a stale sentinel.
    It yields the borrowed descriptor for callers that also need to validate
    pathname continuity. The context alone closes and unlocks the descriptor.
    """

    ensure_private_directory(path.parent, label=label)
    descriptor = open_private_file(
        path,
        os.O_RDWR | os.O_CREAT,
        label=f"{label} lock",
    )
    try:
        token = lock_file_descriptor(descriptor, blocking=blocking)
    except OSError as exc:
        os.close(descriptor)
        raise PrivateStorageError(
            f"cannot lock private {label} file {path}: {exc}"
        ) from exc

    try:
        yield descriptor
    finally:
        try:
            unlock_file_descriptor(descriptor, token)
        except OSError:
            # Closing the descriptor releases the ownership even when an
            # explicit unlock reports a teardown-only failure.
            pass
        os.close(descriptor)


__all__ = [
    "PRIVATE_DIRECTORY_MODE",
    "PRIVATE_FILE_MODE",
    "PrivateStorageError",
    "absolute_without_following_leaf",
    "ensure_private_directory",
    "ensure_private_file",
    "exclusive_private_file_lock",
    "lock_file_descriptor",
    "open_private_file",
    "open_private_file_for_validation",
    "path_exists",
    "require_private_directory",
    "unlock_file_descriptor",
]
