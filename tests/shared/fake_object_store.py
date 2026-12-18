"""An in-memory ``ObjectStore`` that keeps the SDK's contract, with fault injection.

Shared by the deploy lock tests (#4412 L4) and the release tests that keep
their lock and release records beside it (#4412 L5). Two version rules:
unique per write (GCS, Azure) and derived from content (S3), where storing
earlier bytes again brings back their version.
"""

from __future__ import annotations

import hashlib
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import ClassVar, Optional

from kestrel_sdk.objectstore import (
    ObjectAlreadyExistsError,
    ObjectNotFoundError,
    ObjectStat,
    VersionMismatchError,
)

from kestrel_sovereign.features.deploy.lock import LockRecord

KEY = "locks/prod"
START = datetime(2026, 12, 18, 12, 0, tzinfo=timezone.utc)


@dataclass
class _Fault:
    operation: str
    error: BaseException
    land: bool
    deferred: bool = False
    key: Optional[str] = None


@dataclass
class _Object:
    data: bytes
    version: str


class FakeObjectStore:
    """In-memory ObjectStore. Subclasses declare the version rule."""

    versions_unique_per_write: ClassVar[bool]

    def __init__(self) -> None:
        self._objects: dict[str, _Object] = {}
        self._generation = 0
        self._mutex = threading.Lock()
        self._faults: list[_Fault] = []
        self.before: dict[str, Callable[[], None]] = {}
        self.calls: list[str] = []
        self.stored: list[bytes] = []
        self._deferred: list[tuple[str, bytes, Callable[[Optional[_Object]], bool]]] = []

    # Test controls ---------------------------------------------------------

    def inject(
        self,
        operation: str,
        error: BaseException,
        *,
        land: bool = False,
        deferred: bool = False,
        key: Optional[str] = None,
    ) -> None:
        """Make the next ``operation`` call raise ``error`` (on ``key`` only, if given).

        For a write, ``land=True`` stores its bytes first (when its
        precondition holds) and then raises: the response was lost.
        ``deferred=True`` raises at once and keeps the request, which
        :meth:`land_deferred` applies later, precondition and all: a client
        thread the caller gave up on, still sending.
        """
        self._faults.append(_Fault(operation, error, land, deferred, key))

    def land_deferred(self) -> bool:
        """Apply the oldest deferred write if its precondition still holds."""
        key, data, allowed = self._deferred.pop(0)
        with self._mutex:
            if not allowed(self._objects.get(key)):
                return False
            self._put(key, data)
            return True

    def raw(self, key: str = KEY) -> Optional[bytes]:
        found = self._objects.get(key)
        return None if found is None else found.data

    def record(self, key: str = KEY) -> LockRecord:
        return LockRecord.from_bytes(self._objects[key].data, where="fake")

    def put_raw(self, data: bytes, key: str = KEY) -> None:
        with self._mutex:
            self._put(key, data)

    def writes(self) -> int:
        return sum(call in ("save_if_absent", "write_if_version_matches", "save") for call in self.calls)

    # Internals -------------------------------------------------------------

    def _version(self, data: bytes) -> str:
        if self.versions_unique_per_write:
            self._generation += 1
            return str(self._generation)
        return '"' + hashlib.md5(data).hexdigest() + '"'

    def _put(self, key: str, data: bytes) -> ObjectStat:
        version = self._version(data)
        self._objects[key] = _Object(data, version)
        self.stored.append(data)
        return ObjectStat(version=version, size=len(data), metadata={})

    def _enter(self, operation: str, key: str) -> Optional[_Fault]:
        self.calls.append(operation)
        hook = self.before.get(operation)
        if hook is not None:
            hook()
        for index, fault in enumerate(self._faults):
            if fault.operation == operation and fault.key in (None, key):
                return self._faults.pop(index)
        return None

    def _write(self, operation: str, key: str, data: bytes, allowed: Callable[[Optional[_Object]], bool], refusal: BaseException) -> ObjectStat:
        assert isinstance(data, bytes)
        fault = self._enter(operation, key)
        with self._mutex:
            if fault is not None and fault.deferred:
                self._deferred.append((key, data, allowed))
                raise fault.error
            if fault is not None and not fault.land:
                raise fault.error
            if not allowed(self._objects.get(key)):
                raise refusal
            stat = self._put(key, data)
        if fault is not None:
            raise fault.error
        return stat

    # The ObjectStore protocol ----------------------------------------------

    def load(self, key: str) -> bytes:
        fault = self._enter("load", key)
        if fault is not None:
            raise fault.error
        with self._mutex:
            found = self._objects.get(key)
            if found is None:
                raise ObjectNotFoundError(key)
            return found.data

    def load_if_exists(self, key: str) -> Optional[bytes]:
        try:
            return self.load(key)
        except ObjectNotFoundError:
            return None

    def save(self, key: str, data: bytes, *, content_type: Optional[str] = None, metadata: Optional[Mapping[str, str]] = None) -> ObjectStat:
        return self._write("save", key, data, lambda current: True, AssertionError())

    def save_if_absent(self, key: str, data: bytes, *, content_type: Optional[str] = None, metadata: Optional[Mapping[str, str]] = None) -> ObjectStat:
        return self._write(
            "save_if_absent", key, data, lambda current: current is None, ObjectAlreadyExistsError(key)
        )

    def write_if_version_matches(self, key: str, data: bytes, *, expected_version: str, content_type: Optional[str] = None, metadata: Optional[Mapping[str, str]] = None) -> ObjectStat:
        return self._write(
            "write_if_version_matches",
            key,
            data,
            lambda current: current is not None and current.version == expected_version,
            VersionMismatchError(key, expected_version),
        )

    def delete(self, key: str) -> None:
        self.calls.append("delete")
        with self._mutex:
            self._objects.pop(key, None)

    def delete_prefix(self, prefix: str) -> int:
        keys = [key for key in self._objects if key.startswith(prefix)]
        for key in keys:
            self.delete(key)
        return len(keys)

    def presigned_url(self, key: str, *, expires_in: timedelta) -> str:
        return f"fake://{key}?signed"

    def durable_url(self, key: str) -> str:
        return f"fake://{key}"

    def head(self, key: str) -> Optional[ObjectStat]:
        fault = self._enter("head", key)
        if fault is not None:
            raise fault.error
        with self._mutex:
            found = self._objects.get(key)
            if found is None:
                return None
            return ObjectStat(version=found.version, size=len(found.data), metadata={})

    def stat(self, key: str) -> ObjectStat:
        found = self.head(key)
        if found is None:
            raise ObjectNotFoundError(key)
        return found


class UniqueVersionStore(FakeObjectStore):
    """GCS and Azure: every write makes a new version."""

    versions_unique_per_write: ClassVar[bool] = True


class ContentVersionStore(FakeObjectStore):
    """S3: the version is derived from the bytes (an MD5 ETag)."""

    versions_unique_per_write: ClassVar[bool] = False


class FakeTransportError(Exception):
    """Stands in for a provider client's own failure (azure.core, google.api_core)."""


class FakeClock:
    """A wall clock and a monotonic clock that tests move by hand."""

    def __init__(self, start: datetime = START) -> None:
        self.now = start
        self.ticks = 1000.0

    def wall(self) -> datetime:
        return self.now

    def mono(self) -> float:
        return self.ticks

    def advance(self, delta: timedelta) -> None:
        self.now += delta
        self.ticks += delta.total_seconds()

    def host_sleep(self, delta: timedelta) -> None:
        """A host that sleeps: the wall clock moves and the monotonic clock does not."""
        self.now += delta
