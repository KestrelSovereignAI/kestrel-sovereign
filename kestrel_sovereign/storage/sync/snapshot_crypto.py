"""
Snapshot encryption

The sync targets and ``kestrel ipfs pin`` seal every database snapshot here
before it leaves this host: content-addressed storage serves whatever it holds
to anyone who has the address.

A sealed snapshot is::

    MAGIC | token length (2 bytes) | token | frame | frame | ... | last frame

``token`` is a random 32-byte data key, wrapped by the SDK under the agent's
``backup`` purpose key (derived from ``KESTREL_DATA_KEY``). Each frame is up to
``FRAME_BYTES`` of plaintext under AES-256-GCM with the data key. A frame's
nonce is its index and whether it is the last one, so frames cannot be
reordered, dropped, repeated or cut short without failing authentication. The
header and the agent id are authenticated with every frame. The data key is
used for one snapshot only, so no nonce repeats.
"""

import io
import os
import struct
import tempfile
from pathlib import Path
from typing import BinaryIO, Iterator

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from kestrel_sovereign.security.encryption import (
    DecryptionError,
    EncryptionError,
    MasterKeyNotConfiguredError,
    decrypt,
    encrypt,
)

#: Recorded in manifests. A manifest without it describes a plaintext upload.
SNAPSHOT_ENCRYPTION = "kestrel-snapshot-v1"

MAGIC = b"KESTREL-SNAPSHOT-V1\n"
FRAME_BYTES = 1024 * 1024
_TAG_BYTES = 16
_KEY_BYTES = 32
_PURPOSE = "backup"
_TOKEN_LENGTH = struct.Struct(">H")
_NONCE = struct.Struct(">Q3x?")  # frame index, zeros, whether it is the last
_SQLITE_HEADER = b"SQLite format 3\x00"


class SnapshotCryptoError(Exception):
    """A snapshot cannot be sealed, or what was downloaded cannot be opened."""


class SnapshotKeyError(SnapshotCryptoError):
    """``KESTREL_DATA_KEY`` is missing, or is not the one that sealed this."""


#: Every way the SDK reports that a key cannot be had or does not fit,
#: including the ``ValueError`` of a malformed salt and the ``OSError`` of an
#: unreadable key file. All of them mean "cannot open", never "no snapshot".
KEY_ERRORS = (MasterKeyNotConfiguredError, EncryptionError, DecryptionError, ValueError, OSError)


class SnapshotCorruptError(SnapshotCryptoError):
    """The bytes are not a whole, unmodified snapshot of this agent."""


def is_sealed(prefix: bytes) -> bool:
    return prefix.startswith(MAGIC)


def is_plaintext_sqlite(prefix: bytes) -> bool:
    """Whether these bytes open a SQLite file, as every snapshot did before
    snapshots were sealed."""
    return prefix.startswith(_SQLITE_HEADER)


def seal(agent_id: str, source: BinaryIO, dest: BinaryIO) -> None:
    """Write ``source`` to ``dest`` sealed. Blocking, in bounded memory.

    Raises:
        SnapshotKeyError: No usable ``KESTREL_DATA_KEY``. Nothing is written.
    """
    data_key = os.urandom(_KEY_BYTES)
    try:
        token = encrypt(agent_id, _PURPOSE, data_key)
    except KEY_ERRORS as e:
        raise SnapshotKeyError(
            f"cannot encrypt a snapshot of {agent_id}, so it is not uploaded: {e}"
        ) from e
    header = MAGIC + _TOKEN_LENGTH.pack(len(token)) + token
    cipher, aad = AESGCM(data_key), _aad(agent_id, header)
    dest.write(header)
    frames = _read_frames(source, FRAME_BYTES)
    for index, (frame, last) in enumerate(frames):
        dest.write(cipher.encrypt(_NONCE.pack(index, last), frame, aad))


def open_sealed(agent_id: str, source: BinaryIO, dest: BinaryIO) -> int:
    """Write the sealed ``source`` to ``dest`` opened; return its size.

    ``dest`` holds unauthenticated-as-a-whole output until this returns, so a
    caller must discard it on any exception (see ``write_restored_snapshot``).

    Raises:
        SnapshotKeyError: ``KESTREL_DATA_KEY`` is missing or is another key.
        SnapshotCorruptError: Not a whole, unmodified snapshot of this agent.
    """
    header = _read_exactly(source, len(MAGIC) + _TOKEN_LENGTH.size)
    if not is_sealed(header) or len(header) < len(MAGIC) + _TOKEN_LENGTH.size:
        raise SnapshotCorruptError("not a sealed snapshot")
    (token_length,) = _TOKEN_LENGTH.unpack(header[len(MAGIC):])
    token = _read_exactly(source, token_length)
    if len(token) != token_length:
        raise SnapshotCorruptError("sealed snapshot ends inside its header")
    try:
        cipher = AESGCM(decrypt(agent_id, _PURPOSE, token))
    except KEY_ERRORS as e:
        raise SnapshotKeyError(
            f"this host's KESTREL_DATA_KEY (or its salt) does not open this snapshot "
            f"of {agent_id}: {e}"
        ) from e
    aad = _aad(agent_id, header + token)
    written = 0
    for index, (frame, last) in enumerate(_read_frames(source, FRAME_BYTES + _TAG_BYTES)):
        try:
            plaintext = cipher.decrypt(_NONCE.pack(index, last), frame, aad)
        except (InvalidTag, ValueError) as e:
            raise SnapshotCorruptError(
                f"sealed snapshot of {agent_id} is truncated or modified at frame {index}"
            ) from e
        written += dest.write(plaintext)
    return written


def seal_bytes(agent_id: str, content: bytes) -> bytes:
    dest = io.BytesIO()
    seal(agent_id, io.BytesIO(content), dest)
    return dest.getvalue()


def write_restored_snapshot(agent_id: str, content: bytes, dest_path: Path) -> tuple[int, bool]:
    """Write a downloaded snapshot to ``dest_path`` as a SQLite file. Blocking.

    ``dest_path`` appears only once the whole snapshot has authenticated; on
    any failure it is left as it was. Returns the size, and whether the
    snapshot was sealed: ``False`` is an upload from before snapshots were.
    """
    sealed = is_sealed(content)
    if not sealed and not is_plaintext_sqlite(content):
        raise SnapshotCorruptError("downloaded snapshot is neither sealed nor a SQLite file")
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    # Closed before it is renamed or removed: Windows refuses both while the
    # file is open.
    tmp = tempfile.NamedTemporaryFile(
        dir=dest_path.parent, prefix=f".{dest_path.name}.", suffix=".restoring", delete=False
    )
    tmp_path = Path(tmp.name)
    try:
        with tmp:
            if sealed:
                written = open_sealed(agent_id, io.BytesIO(content), tmp)
            else:
                written = tmp.write(content)
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(tmp_path, dest_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return written, sealed


def _aad(agent_id: str, header: bytes) -> bytes:
    return header + agent_id.encode("utf-8")


def _read_frames(source: BinaryIO, size: int) -> Iterator[tuple[bytes, bool]]:
    """``source`` in ``size`` pieces, each with whether it is the last. An
    empty source is one empty last piece."""
    current = _read_exactly(source, size)
    while True:
        following = _read_exactly(source, size) if len(current) == size else b""
        yield current, not following
        if not following:
            return
        current = following


def _read_exactly(source: BinaryIO, size: int) -> bytes:
    """``size`` bytes, or fewer only at the end: a stream's ``read`` may
    return less than was asked for while there is more to come."""
    parts, wanted = [], size
    while wanted and (part := source.read(wanted)):
        parts.append(part)
        wanted -= len(part)
    return b"".join(parts)


__all__ = [
    "SNAPSHOT_ENCRYPTION",
    "SnapshotCorruptError",
    "SnapshotCryptoError",
    "SnapshotKeyError",
    "is_plaintext_sqlite",
    "is_sealed",
    "open_sealed",
    "seal",
    "seal_bytes",
    "write_restored_snapshot",
]
