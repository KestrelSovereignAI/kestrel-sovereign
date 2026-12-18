"""Profile-declared health probes (#4412 L3b).

A profile declares the health probes of its app's container in the
provider-neutral table ``[profiles.<name>.probes]``. The table has up to three
subtables, ``startup``, ``liveness`` and ``readiness``, and each one declares
an HTTP GET probe:

* ``path`` (required): the request path. It must start with ``/``.
* ``port``: the container port. It defaults to the profile's ``port``.
* ``initial_delay_seconds``, ``period_seconds``, ``timeout_seconds`` and
  ``failure_threshold``: the timings.

**Unset means undeclared.** A subtable that is left out declares no probe of
that kind, so the platform's default probe of that kind applies. A timing that
is left out is not sent, so the platform's default for that one field applies.
Kestrel adds no defaults of its own apart from ``port``.

This module reads the table and checks its keys and types. Each backend checks
the ranges it accepts and writes the probes itself: Azure Container Apps writes
them on each new revision. Cloud Run refuses a declared probe by name until
#4535, because there it keeps the probes of the existing service.

The table is read when an operation uses it, not when the config loads, so a
malformed table refuses only that profile's operations. ``deploy_lock`` is
read the same way.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum
from typing import Dict, Mapping, Optional, Tuple

from .models import DeployManagerError, DeploymentProfile


class ProbeKind(Enum):
    """The kinds of probe a profile can declare, in the order they are written."""

    STARTUP = "startup"
    LIVENESS = "liveness"
    READINESS = "readiness"


#: The timings a probe may set. Each one is a whole number, and one that is
#: left out is not sent.
PROBE_TIMINGS: Tuple[str, ...] = (
    "initial_delay_seconds",
    "period_seconds",
    "timeout_seconds",
    "failure_threshold",
)
#: Every key a probe subtable takes.
PROBE_KEYS: Tuple[str, ...] = ("path", "port") + PROBE_TIMINGS
_MIN_PORT = 1
_MAX_PORT = 65535
#: An HTTP request path: a ``/`` followed by printable ASCII with no space.
_PATH = re.compile(r"/[\x21-\x7e]*")


class ProbeDeclarationError(DeployManagerError):
    """A profile's ``probes`` table cannot be read as declared probes."""


@dataclass(frozen=True)
class HttpProbe:
    """One declared HTTP GET probe. A timing set to ``None`` was not declared."""

    kind: ProbeKind
    path: str
    port: int
    initial_delay_seconds: Optional[int] = None
    period_seconds: Optional[int] = None
    timeout_seconds: Optional[int] = None
    failure_threshold: Optional[int] = None

    def timings(self) -> Dict[str, int]:
        """Only the timings the profile declared, keyed by their names in ``PROBE_TIMINGS``."""
        declared = {name: getattr(self, name) for name in PROBE_TIMINGS}
        return {name: value for name, value in declared.items() if value is not None}


def _where(profile: DeploymentProfile) -> str:
    return f"profile for service {profile.service_name!r}"


def _whole_number(value: object) -> bool:
    # Exactly int: TOML booleans are ints in Python, and a float is not a count.
    return type(value) is int


def _probe(profile: DeploymentProfile, kind: ProbeKind, raw: object) -> HttpProbe:
    table = f"[probes.{kind.value}]"
    where = _where(profile)
    if not isinstance(raw, Mapping):
        raise ProbeDeclarationError(
            f"{where}: {table} must be a table, not {type(raw).__name__}"
        )
    unknown = sorted(str(key) for key in raw if key not in PROBE_KEYS)
    if unknown:
        raise ProbeDeclarationError(
            f"{where}: {table} has unknown keys {', '.join(unknown)}; it takes "
            f"{', '.join(PROBE_KEYS)}"
        )
    if "path" not in raw:
        raise ProbeDeclarationError(
            f"{where}: {table} sets no path; an HTTP probe needs the path it requests"
        )
    path = raw["path"]
    if type(path) is not str or _PATH.fullmatch(path) is None:
        raise ProbeDeclarationError(
            f"{where}: {table} path = {path!r} is not a request path: it must start with "
            "'/' and hold printable characters without spaces"
        )
    port = raw.get("port", profile.port)
    if not _whole_number(port) or not _MIN_PORT <= port <= _MAX_PORT:
        raise ProbeDeclarationError(
            f"{where}: {table} port = {port!r} is not a port number "
            f"({_MIN_PORT}-{_MAX_PORT})"
        )
    timings: Dict[str, int] = {}
    for name in PROBE_TIMINGS:
        if name not in raw:
            continue
        value = raw[name]
        if not _whole_number(value):
            raise ProbeDeclarationError(
                f"{where}: {table} {name} = {value!r} must be a whole number"
            )
        timings[name] = value
    return HttpProbe(kind=kind, path=path, port=port, **timings)


def declared_probes(profile: DeploymentProfile) -> Tuple[HttpProbe, ...]:
    """The probes ``profile`` declares, in ``ProbeKind`` order; ``()`` when none are.

    Raises:
        ProbeDeclarationError: the table or a subtable is not a table, a key
            is unknown, the path is missing or not a request path, the port is
            not a port number, or a timing is not a whole number. The message
            names the subtable and the key.
    """
    raw = profile.probes
    where = _where(profile)
    if not isinstance(raw, Mapping):
        raise ProbeDeclarationError(
            f"{where}: [probes] must be a table, not {type(raw).__name__}"
        )
    kinds = {kind.value: kind for kind in ProbeKind}
    unknown = sorted(str(key) for key in raw if key not in kinds)
    if unknown:
        raise ProbeDeclarationError(
            f"{where}: [probes] has unknown keys {', '.join(unknown)}; it takes "
            f"{', '.join(kinds)}"
        )
    return tuple(_probe(profile, kind, raw[kind.value]) for kind in ProbeKind if kind.value in raw)
