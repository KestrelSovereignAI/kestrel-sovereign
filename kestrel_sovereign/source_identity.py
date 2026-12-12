"""Read file bytes and verify the path still identifies their source."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional, Tuple

from kestrel_sovereign._regular_file import open_regular_file


FileIdentity = Tuple[int, int]


def read_file_identity(path: Path) -> tuple[bytes, Optional[FileIdentity]]:
    """Read bytes and identity from the same validated regular file."""
    with open_regular_file(path) as (descriptor, info):
        with os.fdopen(descriptor, "rb", closefd=False) as handle:
            content = handle.read()
        device, inode = info.st_dev, info.st_ino
        return content, (device, inode) if device and inode else None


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
