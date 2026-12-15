"""Read file bytes and verify the path still identifies their source."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional, Tuple

from kestrel_sovereign._regular_file import read_measured_regular_file


FileIdentity = Tuple[int, int]


def read_file_identity(path: Path) -> tuple[bytes, Optional[FileIdentity]]:
    """Read bytes and identity from the same opened file descriptor."""
    with path.open("rb") as handle:
        content = handle.read()
        try:
            info = os.fstat(handle.fileno())
        except (OSError, ValueError):
            return content, None
        device = getattr(info, "st_dev", None)
        inode = getattr(info, "st_ino", None)
        return content, (device, inode) if device and inode else None


def read_regular_file_identity(path: Path) -> tuple[bytes, Optional[FileIdentity]]:
    """Read a regular file without blocking, with its descriptor identity.

    For checks that must refuse rather than wait or guess: a FIFO, device,
    socket or directory, a descriptor whose metadata cannot be read, and a
    file whose length changes while it is read all raise ``OSError``.
    """
    content, info = read_measured_regular_file(path)
    return content, (info.st_dev, info.st_ino) if info.st_dev and info.st_ino else None


def verified_source_target(
    path: Path, opened_identity: Optional[FileIdentity],
) -> Optional[str]:
    """Return the resolved target only while it names the opened file."""
    if opened_identity is None:
        return None
    target = os.path.realpath(path)
    try:
        info = os.stat(path)
    except OSError:
        return None
    if opened_identity != (info.st_dev, info.st_ino):
        return None
    return target if os.path.realpath(path) == target else None
