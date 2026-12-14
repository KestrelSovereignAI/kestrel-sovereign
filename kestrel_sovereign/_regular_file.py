"""Bounded reads of a file that must be a regular file.

A configuration file an agent can replace (the Sovereign trust root, the
corpus exclusion manifest) can be replaced by a FIFO. ``open()`` on a FIFO
blocks until something opens it for writing, so a reader that opened it
plainly would hang, and on the event loop would stop the whole host (#3893).

The file is opened with ``O_NONBLOCK`` and checked on the open descriptor:
a FIFO, device, socket or directory is refused at once, and what is read is
what was checked. On a regular file the flag is inert.
"""

from __future__ import annotations

import os
import stat
from collections.abc import Iterator
from contextlib import contextmanager

_READ_CHUNK_BYTES = 64 * 1024


class NotARegularFileError(OSError):
    """The path names a FIFO, device, socket or directory, not a regular file."""


class RegularFileLengthChangedError(OSError):
    """The file did not hold the length its descriptor reported when opened."""


@contextmanager
def open_regular_file(path: str | os.PathLike[str]) -> Iterator[tuple[int, os.stat_result]]:
    """Yield a read-only regular file descriptor and its validated metadata."""
    flags = (
        os.O_RDONLY
        | getattr(os, "O_NONBLOCK", 0)
        | getattr(os, "O_CLOEXEC", 0)
        | getattr(os, "O_BINARY", 0)
    )
    descriptor = os.open(path, flags)
    try:
        info = os.fstat(descriptor)
        if not stat.S_ISREG(info.st_mode):
            raise NotARegularFileError(f"{os.fspath(path)} is not a regular file")
        yield descriptor, info
    finally:
        os.close(descriptor)


def _read_at_most(descriptor: int, limit: int) -> bytes:
    chunks: list[bytes] = []
    remaining = limit
    while remaining > 0:
        chunk = os.read(descriptor, min(remaining, _READ_CHUNK_BYTES))
        if not chunk:
            break
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def read_regular_file(path: str | os.PathLike[str], *, max_bytes: int) -> bytes:
    """Read at most ``max_bytes + 1`` bytes of the regular file at ``path``.

    One byte past the limit is read so the caller can tell a file over it
    from one at it. Raises ``FileNotFoundError`` when nothing is at ``path``,
    :class:`NotARegularFileError` when something other than a regular file
    is, and ``OSError`` when it cannot be read.
    """
    if type(max_bytes) is not int or max_bytes < 0:
        raise ValueError("max_bytes must be a non-negative integer")
    with open_regular_file(path) as (descriptor, _):
        return _read_at_most(descriptor, max_bytes + 1)


def read_measured_regular_file(
    path: str | os.PathLike[str],
) -> tuple[bytes, os.stat_result]:
    """Read exactly the length the opened regular file reports.

    The descriptor's length is measured before reading, and one byte past it
    is probed. A file that is shorter or longer than measured was changed
    while it was read, and raises :class:`RegularFileLengthChangedError`.
    Returns the bytes and the descriptor's metadata.
    """
    with open_regular_file(path) as (descriptor, info):
        content = _read_at_most(descriptor, info.st_size + 1)
    if len(content) != info.st_size:
        relation = "longer" if len(content) > info.st_size else "shorter"
        raise RegularFileLengthChangedError(
            f"{os.fspath(path)} is {relation} than the {info.st_size} bytes "
            "measured when it was opened; it changed while it was read"
        )
    return content, info
