"""Host-supervised Arize Phoenix subprocess + same-origin embed helpers (#2570).

Part of the OTel-native pivot (kestrel-feature-observability#32). The deployed
host (``kestrel_sovereign.server:app``) supervises **one** Phoenix instance per
deployment the same way it supervises agents: a detached subprocess whose
stdout/stderr are redirected to a log file, its PID tracked on disk, and a
bounded health wait after spawn.

Three responsibilities live here so ``server.py`` stays thin:

1. :class:`PhoenixSupervisor` — spawn/stop the ``phoenix serve`` subprocess bound
   to ``127.0.0.1`` only (sovereign; never exposed). SQLite storage lives in a
   dedicated private host-data directory, never an implicit source checkout.
2. Embed session cookie — :func:`issue_embed_cookie` / :func:`verify_embed_cookie`
   mint and validate a short-lived, signed, ``HttpOnly`` ``SameSite=Lax`` cookie
   scoped to ``/phoenix``. This is what lets the console iframe load the Phoenix
   UI same-origin with **no credentials in the URL**.
3. Reverse proxy — :func:`proxy_to_phoenix` streams an authenticated
   ``/phoenix/{path}`` request through to the local Phoenix, rewriting the path
   to Phoenix's configured host-root-path.

Handle-only ownership: a supervisor owns exactly one process, the child it
spawned in this host process, held through its own ``Popen`` handle. It never
adopts or signals any other process on the strength of a PID record or a
listener table. At boot, if a configured Phoenix port is held by anything at
all, or this store's PID record names a process that may still run (a
possible orphan of an earlier run), supervision fails closed with a message
on how to verify what holds it; nothing is contacted or signalled. The cost
is that an orphan left by a hard-killed host is no longer cleaned up
automatically. Nothing exports traces to this host's collector: an exporter
holds a bare URL, not an owner, so an OTLP endpoint naming this host's
Phoenix ports is withheld (:func:`withhold_own_collector_endpoint`). After
startup the proxy, mint and health check that the child holds both of its
ports before each use, but a connection made after a successful check is not
bound to the checked process. Those are limits documented in
``docs/architecture/security/PHOENIX_TRACE_CUSTODY.md``; this module does not
claim exclusive ownership of either port.

Graceful degrade is a hard requirement: if ``arize-phoenix`` is not importable,
:func:`phoenix_available` returns ``False`` and the host is unaffected — one log
line, ``/phoenix/`` returns a clear 503. Opt out even when installed with
``KESTREL_PHOENIX_ENABLED=0``.
"""

from __future__ import annotations

import errno
import importlib.util
import ipaddress
import json
import logging
import os
import secrets
import shutil
import signal
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from collections.abc import Mapping, MutableMapping
from typing import TYPE_CHECKING, Optional
from urllib.parse import urlsplit

import httpx
import itsdangerous
import psutil
from starlette.requests import Request
from starlette.responses import JSONResponse, Response, StreamingResponse

from kestrel_sovereign.paths import PHOENIX_WORKING_DIR_ENV, runtime_path_env
from kestrel_sovereign.telemetry import OTLP_ENDPOINT_VARIABLES
from kestrel_sovereign.private_storage import (
    PRIVATE_DIRECTORY_MODE,
    PRIVATE_FILE_MODE,
    PrivateStorageError as PhoenixStorageError,
    absolute_without_following_leaf as _absolute_without_following_leaf,
    ensure_private_directory as _ensure_private_directory,
    open_private_file as _open_private_file,
    path_exists as _path_exists,
)

if TYPE_CHECKING:
    from kestrel_sovereign.multi_agent.process_manager import PidStatus

logger = logging.getLogger(__name__)

# Phoenix is bound to loopback ONLY. It is sovereign infrastructure — the trace
# backend must never be reachable except through the host's authenticated
# reverse proxy. This is deliberately not configurable.
PHOENIX_BIND_HOST = "127.0.0.1"

#: Default Phoenix HTTP/UI port (also serves HTTP OTLP at ``/v1/traces``).
DEFAULT_PHOENIX_PORT = 6006
#: Default Phoenix gRPC OTLP collector port. Phoenix binds it on the IPv6
#: wildcard itself (#4681); ownership requires the child to hold it too.
DEFAULT_PHOENIX_GRPC_PORT = 4317

#: Sub-path the UI is served under for same-origin embedding.
PHOENIX_ROOT_PATH = "/phoenix"

PRIVATE_CHILD_UMASK = 0o077

#: Default Phoenix project the host + every agent it spawns group their traces
#: under when the operator hasn't pinned one — a single ``kestrel-fleet`` project
#: instead of Phoenix's ``default`` (obs#32). The SDK's tracing bootstrap reads
#: ``KESTREL_OTEL_PROJECT`` (SDK >= 0.30.2); autowiring it here on ``os.environ``
#: means the host process AND subprocess agents that inherit the env pick it up.
DEFAULT_OTEL_PROJECT = "kestrel-fleet"

# --- Embed session cookie ------------------------------------------------
#: Cookie the console mints via ``POST /api/host/phoenix/session`` and the
#: browser then auto-attaches to iframe ``/phoenix`` requests.
EMBED_COOKIE_NAME = "kestrel_phoenix_embed"
#: Scope the cookie to ``/phoenix`` so it is never sent to any other endpoint.
EMBED_COOKIE_PATH = "/phoenix"
#: Short-lived by design (relative to the 7-day main session cookie).
EMBED_TTL_SECONDS = 8 * 3600
_EMBED_SALT = "kestrel-phoenix-embed-v1"

# Proxy timeouts — Phoenix is local, but the UI holds long-poll/streaming
# connections, so the read timeout is generous.
_PROXY_CONNECT_TIMEOUT = 5.0
_PROXY_READ_TIMEOUT = 300.0

_HOP_BY_HOP = {"host", "transfer-encoding", "connection", "keep-alive"}


# ---------------------------------------------------------------------------
# Config resolution
# ---------------------------------------------------------------------------


def _truthy(value: Optional[str]) -> bool:
    return (value or "").strip().lower() in ("1", "true", "yes", "on")


def _falsy(value: Optional[str]) -> bool:
    return (value or "").strip().lower() in ("0", "false", "no", "off")


def phoenix_available() -> bool:
    """Return whether ``arize-phoenix`` is importable (the ``phoenix`` package)."""
    try:
        return importlib.util.find_spec("phoenix") is not None
    except (ImportError, ValueError):
        return False


def phoenix_enabled() -> bool:
    """Return whether the host should supervise Phoenix.

    Enabled by default whenever ``arize-phoenix`` is installed. Opt out with
    ``KESTREL_PHOENIX_ENABLED=0`` even when installed.

    This is the *installed-and-not-opted-out* predicate. Whether the host
    lifespan should actually spawn the subprocess right now is
    :func:`should_supervise_phoenix`, which additionally suppresses auto-start
    inside the automated test suite.
    """
    if _falsy(os.environ.get("KESTREL_PHOENIX_ENABLED")):
        return False
    return phoenix_available()


def _running_under_pytest() -> bool:
    """True when executing inside the pytest test suite.

    ``pytest`` is always imported into ``sys.modules`` for a test run and never
    in a real ``uvicorn``/``gunicorn`` host process, so this cleanly separates
    the two. ``PYTEST_CURRENT_TEST`` is also honoured for defence in depth.
    """
    return "PYTEST_CURRENT_TEST" in os.environ or "pytest" in sys.modules


def should_supervise_phoenix() -> bool:
    """Whether the host lifespan should actually launch a supervised Phoenix.

    This is :func:`phoenix_enabled` **and** not running under pytest. The host
    must never spawn a *real* Phoenix subprocess during automated tests — issue
    #2570 acceptance is explicit: "no real Phoenix needed in CI", and the
    dedicated tests stub the process. Without this guard, every integration
    test that starts the app through ``TestClient`` (triggering the lifespan)
    would spawn a heavyweight Phoenix subprocess and then pay its
    SIGTERM/SIGKILL teardown on shutdown — mirroring how agent subprocesses are
    gated out of the test path (``KESTREL_MULTI_AGENT``).

    Direct :meth:`PhoenixSupervisor.start` calls are intentionally *not* guarded
    here, so unit tests can still exercise the (stubbed) spawn/stop lifecycle.
    """
    if _running_under_pytest():
        return False
    return phoenix_enabled()


def phoenix_port(env: Optional[Mapping[str, str]] = None) -> int:
    """Phoenix HTTP/UI port (``KESTREL_PHOENIX_PORT``, default 6006).

    Read from ``env`` when given (an environment being built for a child),
    otherwise from this process's environment.
    """
    source = os.environ if env is None else env
    try:
        return int(source.get("KESTREL_PHOENIX_PORT", DEFAULT_PHOENIX_PORT))
    except (TypeError, ValueError):
        return DEFAULT_PHOENIX_PORT


def phoenix_grpc_port(env: Optional[Mapping[str, str]] = None) -> int:
    """Phoenix gRPC OTLP port (``KESTREL_PHOENIX_GRPC_PORT``, default 4317).

    Read from ``env`` when given, as :func:`phoenix_port` is.
    """
    source = os.environ if env is None else env
    try:
        return int(
            source.get("KESTREL_PHOENIX_GRPC_PORT", DEFAULT_PHOENIX_GRPC_PORT)
        )
    except (TypeError, ValueError):
        return DEFAULT_PHOENIX_GRPC_PORT


def phoenix_host_data_root() -> Path:
    """Private host-runtime root used for Phoenix when no override is set.

    An explicit ``KESTREL_HOME`` is an operator custody decision and is
    honoured. Without one, source-checkout discovery is intentionally ignored:
    trace data belongs under ``~/.kestrel/host-data``, never in a repository
    merely because Kestrel was launched from that repository.
    """
    from kestrel_sovereign.paths import host_data_dir

    return host_data_dir()


def phoenix_working_dir() -> Path:
    """Resolve the validated Phoenix working-directory destination.

    ``KESTREL_PHOENIX_WORKING_DIR`` is the explicit per-service override.
    Otherwise the store is isolated under :func:`phoenix_host_data_root`.
    Resolution has no filesystem side effects; :meth:`PhoenixSupervisor.prepare_storage`
    owns secure creation, hardening, and migration.
    """
    override = runtime_path_env(PHOENIX_WORKING_DIR_ENV)
    if override:
        return _absolute_without_following_leaf(Path(override))
    return phoenix_host_data_root() / "phoenix"


def legacy_phoenix_working_dir() -> Path:
    """Return the pre-#2609 project-relative trace-store location."""
    from kestrel_sovereign.paths import project_dir

    return _absolute_without_following_leaf(project_dir() / "phoenix")


def _names_local_port(endpoint: str, ports: frozenset[int]) -> bool:
    """Whether ``endpoint`` is a URL on this machine at one of ``ports``.

    This machine means ``localhost``, a loopback address, or an unspecified
    address (``0.0.0.0``, ``::``), which a connect also sends here. A name
    that only resolves here is not recognised: nothing is resolved.
    """
    try:
        parts = urlsplit(endpoint.strip())
        port = parts.port
    except ValueError:
        return False
    if port is None:
        port = {"http": 80, "https": 443}.get(parts.scheme.lower())
    host = (parts.hostname or "").lower()
    if port not in ports or not host:
        return False
    if host == "localhost" or host.endswith(".localhost"):
        return True
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return False
    # ``::ffff:127.0.0.1`` is loopback. Recent releases say so themselves,
    # older ones (3.11.1 checked) do not, so unwrap it here.
    mapped = getattr(address, "ipv4_mapped", None)
    if mapped is not None:
        address = mapped
    return address.is_loopback or address.is_unspecified


def withhold_own_collector_endpoint(env: MutableMapping[str, str]) -> tuple[str, ...]:
    """Remove every OTLP endpoint in ``env`` that names this host's Phoenix ports.

    No exporter can be held to this host's own child (#4668, ruling
    rv-4668-1): it sends to whoever holds the port when a span leaves. So an
    endpoint on this machine at this host's ``KESTREL_PHOENIX_PORT`` or
    ``KESTREL_PHOENIX_GRPC_PORT`` is never kept, whoever set it. That
    includes the value older Kestrel hosts set automatically, which a restart
    carries into the new host's environment, where it would otherwise look
    like an operator's choice. An endpoint naming any other destination is
    the operator's and is left alone. The ports are read from ``env`` itself,
    so an environment built for a child is judged by that child's ports.

    Logs a warning naming each variable removed, never its value, and
    returns their names.
    """
    ports = frozenset({phoenix_port(env), phoenix_grpc_port(env)})
    removed = []
    for name in OTLP_ENDPOINT_VARIABLES:
        value = env.get(name)
        if value and _names_local_port(value, ports):
            del env[name]
            removed.append(name)
    if removed:
        logger.warning(
            "Withheld %s: it names this host's own Phoenix ports (%s), and no "
            "exporter can be held to this host's own collector (#4668). "
            "Nothing exports traces unless an endpoint names another "
            "collector; see PHOENIX_TRACE_CUSTODY.md.",
            ", ".join(removed),
            ", ".join(str(port) for port in sorted(ports)),
        )
    return tuple(removed)


def autowire_otel_project(env: Optional[dict] = None) -> Optional[str]:
    """Zero-config wiring (INV-SOLO): default ``KESTREL_OTEL_PROJECT``.

    Group the host's own traces and every span its spawned agents emit under a
    single ``kestrel-fleet`` Phoenix project rather than Phoenix's ``default``,
    but ONLY when the operator has not already pinned a project. Mutates ``env``
    in place (defaults to ``os.environ``, so both this process and env inherited
    by spawned agents pick it up) and returns the project it set, or ``None``
    when it left an operator-provided value untouched.
    """
    target = env if env is not None else os.environ
    if target.get("KESTREL_OTEL_PROJECT"):
        return None
    target["KESTREL_OTEL_PROJECT"] = DEFAULT_OTEL_PROJECT
    return DEFAULT_OTEL_PROJECT


# ---------------------------------------------------------------------------
# Private storage custody
# ---------------------------------------------------------------------------


def _secure_storage_tree(root: Path) -> None:
    """Reject links/special files and restrict an existing store recursively."""
    if not _path_exists(root):
        return
    _ensure_private_directory(root)
    try:
        entries = list(os.scandir(root))
    except OSError as exc:
        raise PhoenixStorageError(
            f"cannot enumerate Phoenix storage {root}: {exc}"
        ) from exc

    for entry in entries:
        path = Path(entry.path)
        try:
            st = entry.stat(follow_symlinks=False)
        except OSError as exc:
            raise PhoenixStorageError(
                f"cannot inspect Phoenix storage entry {path}: {exc}"
            ) from exc
        if stat.S_ISLNK(st.st_mode):
            raise PhoenixStorageError(
                f"Phoenix storage contains a symbolic link; refusing custody: {path}"
            )
        if stat.S_ISDIR(st.st_mode):
            _secure_storage_tree(path)
            continue
        if not stat.S_ISREG(st.st_mode):
            raise PhoenixStorageError(
                f"Phoenix storage contains a special file; refusing custody: {path}"
            )
        # ``DirEntry.stat()`` above is the fast cached path (Win32
        # FindFirstFile/FindNextFile data on Windows) and does not reliably
        # populate ``st_nlink`` there — it reports 0 for perfectly normal,
        # single-link files. A full ``os.stat()`` call forces the real
        # syscall (GetFileInformationByHandle) and reports the correct
        # count. Without this, the hard-link check below always raises on
        # Windows, permanently refusing Phoenix custody regardless of the
        # file's actual state.
        try:
            nlink = os.stat(path, follow_symlinks=False).st_nlink
        except OSError as exc:
            raise PhoenixStorageError(
                f"cannot inspect Phoenix storage entry {path}: {exc}"
            ) from exc
        if nlink != 1:
            raise PhoenixStorageError(
                f"Phoenix storage file has {nlink} hard links; exclusive "
                f"custody cannot be established: {path}"
            )
        try:
            path.chmod(PRIVATE_FILE_MODE)
        except OSError as exc:
            raise PhoenixStorageError(
                f"cannot restrict Phoenix file {path} to mode 0600: {exc}"
            ) from exc


def _copy_store_across_filesystems(source: Path, destination: Path) -> None:
    """Copy a stopped, already-hardened store through a private staging dir."""
    try:
        staging = Path(
            tempfile.mkdtemp(prefix=".phoenix-migrate-", dir=destination.parent)
        )
        staging.chmod(PRIVATE_DIRECTORY_MODE)
    except OSError as exc:
        raise PhoenixStorageError(
            f"cannot create private Phoenix migration staging directory: {exc}"
        ) from exc

    try:
        for entry in source.iterdir():
            target = staging / entry.name
            if entry.is_dir():
                shutil.copytree(entry, target, copy_function=shutil.copy2)
            else:
                shutil.copy2(entry, target)
        _secure_storage_tree(staging)
        os.replace(staging, destination)
        _secure_storage_tree(destination)
        shutil.rmtree(source)
    except (OSError, shutil.Error) as exc:
        try:
            if _path_exists(staging):
                shutil.rmtree(staging)
        except OSError:
            pass
        raise PhoenixStorageError(
            f"cannot safely migrate Phoenix storage from {source} to "
            f"{destination}: {exc}"
        ) from exc


def _unlink_quietly(path: Path) -> None:
    """Remove a file this module created, logging rather than raising."""
    try:
        path.unlink(missing_ok=True)
    except OSError as exc:
        logger.warning("Could not remove %s: %s", path, exc)


# ---------------------------------------------------------------------------
# Process identity and port ownership
# ---------------------------------------------------------------------------

_PID_RECORD_MAX_BYTES = 4096
#: How long a verdict that this host's own child holds the port is reused by
#: the proxy, the mint and health before the process table is consulted again.
_OWNERSHIP_CACHE_SECONDS = 1.0
#: Interval between polls of the child while waiting for it to exit. Each poll
#: takes the process lock; the sleep between polls does not.
_CHILD_POLL_INTERVAL_SECONDS = 0.1
#: Bounded wait for the child to exit after SIGKILL.
_KILL_WAIT_SECONDS = 5.0


def child_reaping_disabled() -> bool:
    """Whether the kernel reaps this process's children without ``waitpid``.

    With ``SIGCHLD`` set to ``SIG_IGN`` (POSIX), an exited child is reaped at
    once, so its PID can be reused while its ``Popen`` handle still reports
    it unwaited: the handle no longer pins the PID, and every handle-based
    guarantee in this module is void. ``SA_NOCLDWAIT`` has the same effect
    but cannot be read from Python, so it remains an assumption (see the
    custody guide).
    """
    sigchld = getattr(signal, "SIGCHLD", None)
    return sigchld is not None and signal.getsignal(sigchld) == signal.SIG_IGN


class PhoenixOwnershipError(PhoenixStorageError):
    """A configured Phoenix port, or this store's PID record, is not clear.

    Raised when a port is held by anything at all before this host spawns its
    child, or when the record names a process that may still run (a possible
    orphan of an earlier run). A subclass of the custody error, so every
    caller that already fails closed on custody (no spawn, ``/phoenix`` 503)
    does the same.
    """


class ProcessInspectionError(RuntimeError):
    """The operating system would not say what a PID currently is."""


@dataclass(frozen=True)
class ProcessIdentity:
    """A process as its PID-record identity (#2995, #3797).

    ``started_at`` is the wall-clock start instant every Kestrel PID record
    carries. ``birth_id`` is the kernel's own lifetime identity for the
    process (Linux boot-relative start ticks, Darwin's unique process ID), as
    read by :meth:`ProcessManager.process_birth_identity`; ``None`` where the
    platform cannot provide one.
    """

    pid: int
    started_at: Optional[float]
    birth_id: Optional[str] = None


@dataclass(frozen=True)
class _PidRecord:
    """What this store's ``phoenix.pid`` says a previous run launched.

    The fields :meth:`ProcessManager.write_pid` records for agents and hosts,
    plus ``birth_id`` as the serving record keeps it.
    """

    pid: int
    #: ``None`` for a pre-ownership bare-PID record, or one without a start.
    started_at: Optional[float]
    #: The trace store the child was launched for.
    root: Optional[str]
    birth_id: Optional[str] = None


def _record_key(
    entry: ProcessIdentity | _PidRecord,
) -> tuple[int, Optional[float], Optional[str]]:
    """The fields that tell one recorded process lifetime from another."""
    return (entry.pid, entry.started_at, entry.birth_id)


class ProcessTable:
    """Process facts for the supervisor; it never signals anything.

    Two questions only. Is a recorded PID provably *stale* (nothing runs as
    it, or what does belongs to another process lifetime)? And does the child
    this host holds a ``Popen`` handle to listen on an address? Staleness is
    decided by the rule every Kestrel PID record uses,
    :meth:`ProcessManager.identify_recorded_process`, with the kernel birth
    identity where the platform provides one. A recorded PID that is not
    provably stale is never adopted or signalled, whatever its identity:
    the supervisor refuses and names it as a possible orphan. Injected into
    :class:`PhoenixSupervisor` so tests never consult real processes.
    """

    def __init__(self) -> None:
        self._birth_supported: Optional[bool] = None

    def birth_supported(self) -> bool:
        """Whether this process can read kernel birth identities at all.

        Probed on this process's own PID. On a platform without the kernel
        interface (Windows), or in a PID namespace whose ``/proc`` is not its
        own, the shared reader refuses.
        """
        if self._birth_supported is None:
            from kestrel_sovereign.multi_agent.process_manager import ProcessManager

            try:
                ProcessManager.process_birth_identity(os.getpid())
                self._birth_supported = True
            except (OSError, ValueError):
                self._birth_supported = False
        return self._birth_supported

    def start_time(self, pid: int) -> Optional[float]:
        """When ``pid`` started, or ``None`` when that cannot be established."""
        from kestrel_sovereign.multi_agent.process_manager import ProcessManager

        return ProcessManager.process_start_time(pid)

    def birth_identity(self, pid: int) -> Optional[str]:
        """The kernel birth identity of ``pid``; ``None`` where unsupported.

        Raises:
            ProcessInspectionError: the platform supports birth identities
                but this PID's cannot be read (it may already have exited).
        """
        if not self.birth_supported():
            return None
        from kestrel_sovereign.multi_agent.process_manager import ProcessManager

        try:
            return ProcessManager.process_birth_identity(pid)
        except (OSError, ValueError) as exc:
            raise ProcessInspectionError(
                f"cannot read the kernel birth identity of PID {pid}: {exc}"
            ) from exc

    def identify(
        self, identity: ProcessIdentity, source: str
    ) -> tuple["PidStatus", str]:
        """STALE, LIVE or UNDECIDABLE for the process ``identity`` names.

        Only STALE matters to the supervisor; LIVE and UNDECIDABLE both mean
        "not provably gone".
        """
        from kestrel_sovereign.multi_agent.process_manager import ProcessManager

        if identity.birth_id is not None and self.birth_supported():
            return ProcessManager.identify_recorded_process(
                identity.pid,
                identity.started_at,
                source,
                recorded_birth=identity.birth_id,
                require_birth=True,
            )
        # Never take the birth path where it is unsupported: its absence probe
        # is ``os.kill(pid, 0)``, which on Windows terminates the process.
        return ProcessManager.identify_recorded_process(
            identity.pid, identity.started_at, source
        )

    def _descendants(self, pid: int) -> list[int]:
        """PIDs descending from ``pid`` (psutil primitive)."""
        try:
            return [child.pid for child in psutil.Process(pid).children(recursive=True)]
        except psutil.NoSuchProcess:
            return []
        except psutil.Error as exc:
            raise ProcessInspectionError(
                f"cannot list children of PID {pid}: {exc}"
            ) from exc

    def _listen_addresses(self, pid: int) -> frozenset[tuple[str, int]]:
        """``(ip, port)`` of each LISTEN socket ``pid`` holds (psutil primitive)."""
        try:
            connections = psutil.Process(pid).net_connections(kind="inet")
        except psutil.NoSuchProcess:
            return frozenset()
        except psutil.Error as exc:
            raise ProcessInspectionError(
                f"cannot inspect sockets of PID {pid}: {exc}"
            ) from exc
        return frozenset(
            (conn.laddr.ip, conn.laddr.port)
            for conn in connections
            if conn.status == psutil.CONN_LISTEN and conn.laddr
        )

    def with_descendants(self, pid: int) -> frozenset[int]:
        """``pid`` and every PID descending from it.

        Only for the child the caller holds through its own unreaped
        ``Popen`` handle, like :meth:`listen_addresses_with_descendants`.

        Raises:
            ProcessInspectionError: the descendants cannot be listed.
        """
        return frozenset((pid, *self._descendants(pid)))

    def listen_addresses_with_descendants(
        self, pid: int
    ) -> frozenset[tuple[str, int]]:
        """``(ip, port)`` of every LISTEN socket ``pid`` or a descendant holds.

        Only for the child the caller holds through its own unreaped
        ``Popen`` handle, whose PID the kernel cannot hand to another process.
        This says which sockets the child holds; it does not say no other
        process shares those ports (the custody guide's limits).

        Raises:
            ProcessInspectionError: the sockets or descendants cannot be read.
        """
        held = set(self._listen_addresses(pid))
        for child in self._descendants(pid):
            held |= self._listen_addresses(child)
        return frozenset(held)


def default_process_table() -> ProcessTable:
    """The process table a supervisor uses when none is injected."""
    return ProcessTable()


#: The IPv4 wildcard address, probed beside the loopback address.
_WILDCARD_HOST = "0.0.0.0"


def port_in_use(host: str, port: int) -> bool:
    """Whether ``port`` is held, judged by bind attempts without contacting a holder.

    Two binds, never a connection or ``listen()``, so no byte reaches
    whatever holds the port and nothing is exposed. ``host`` catches an
    exact-address holder. The wildcard address catches a holder on all
    interfaces, which BSD-derived kernels (macOS) let coexist with a
    loopback bind; it receives loopback traffic whenever no exact socket is
    bound, for instance after this store's child exits. ``SO_REUSEADDR``
    (POSIX) keeps TIME_WAIT remnants of this store's own stopped child from
    reading as a holder; ``SO_EXCLUSIVEADDRUSE`` (Windows) makes any existing
    binding refuse. Any bind failure counts as in use, so an unexpected error
    fails closed. IPv6-only holders are not probed: nothing here connects
    over IPv6.
    """
    for address in dict.fromkeys((host, _WILDCARD_HOST)):
        try:
            # Creating the socket can fail too (descriptor exhaustion): that
            # is an unanswered question, so it counts as in use.
            probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        except OSError as exc:
            logger.debug("Cannot create a Phoenix port probe: %s", exc)
            return True
        try:
            if sys.platform == "win32":
                probe.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            else:
                probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            probe.bind((address, port))
        except OSError as exc:
            logger.debug("Phoenix port %s:%s is not bindable: %s", address, port, exc)
            return True
        finally:
            probe.close()
    return False


# ---------------------------------------------------------------------------
# Supervisor
# ---------------------------------------------------------------------------


class PhoenixSupervisor:
    """Supervise a single Phoenix subprocess, mirroring the agent process model.

    The subprocess is spawned detached (its own session/process group) with
    stdout+stderr redirected straight to ``phoenix.log`` in the working dir, and
    its identity (PID, start time, kernel birth identity) recorded in
    ``phoenix.pid``. This matches
    :class:`~kestrel_sovereign.multi_agent.process_manager.ProcessManager`'s
    ``_spawn_detached`` pattern.

    The supervisor owns exactly one process: the child it spawned, held
    through its own ``Popen`` handle. It never adopts or signals anything
    else. The PID record exists so a later run can tell a stale record (safe
    to discard) from a possible orphan (refused, for the operator to stop).
    """

    def __init__(
        self,
        *,
        host: str = PHOENIX_BIND_HOST,
        port: Optional[int] = None,
        grpc_port: Optional[int] = None,
        working_dir: Optional[Path] = None,
        root_path: Optional[str] = None,
        process_table: Optional[ProcessTable] = None,
    ) -> None:
        self.host = host
        self.port = port if port is not None else phoenix_port()
        self.grpc_port = grpc_port if grpc_port is not None else phoenix_grpc_port()
        self._uses_default_working_dir = (
            working_dir is None and not runtime_path_env(PHOENIX_WORKING_DIR_ENV)
        )
        self.working_dir = (
            _absolute_without_following_leaf(Path(working_dir))
            if working_dir is not None
            else phoenix_working_dir()
        )
        self._storage_prepared = False
        # The required Phoenix release supports the host root path. Keep its
        # imports and configuration side effects inside the supervised child.
        self.root_path = root_path if root_path is not None else PHOENIX_ROOT_PATH
        self.process: Optional[subprocess.Popen] = None
        self._processes = (
            process_table if process_table is not None else default_process_table()
        )
        # Every poll, signal and reap of ``self.process``, and every change of
        # ``self.process`` itself, happens under this lock. ``Popen`` polls and
        # then signals without holding its own lock across both, so a reap by
        # another thread in between (the startup executor versus the event
        # loop's ownership checks) would free the PID before the signal. With
        # all of this class's reaps serialized here, an unreaped handle pins
        # its PID for as long as the lock is held. Re-entrant because the
        # ownership check polls inside its own critical section.
        self._process_lock = threading.RLock()
        # Identity of the child this supervisor spawned, for ``phoenix.pid``.
        # Ownership checks use the handle's own ``pid``, never this.
        self._spawned_identity: Optional[ProcessIdentity] = None
        # The identity this supervisor last wrote to ``phoenix.pid``. Shutdown
        # removes the record only while it still names exactly that child.
        self._written_record: Optional[ProcessIdentity] = None
        # Why the last :meth:`start` refused, for ``/health/detailed``; ``None``
        # once a start succeeds.
        self.last_refusal: Optional[str] = None
        # (handle, monotonic time, verdict) from the last ownership check.
        self._ownership_verdict: Optional[
            tuple[Optional[subprocess.Popen], float, bool]
        ] = None
        self._client: Optional[httpx.AsyncClient] = None

    # -- paths -----------------------------------------------------------
    @property
    def pid_file(self) -> Path:
        return self.working_dir / "phoenix.pid"

    @property
    def log_file(self) -> Path:
        return self.working_dir / "phoenix.log"

    # -- storage custody -------------------------------------------------
    def prepare_storage(self) -> None:
        """Secure the trace store before OTLP wiring or Phoenix launch.

        New stores are created as ``0700``. Existing stores are recursively
        hardened before any new sensitive bytes can be written. Supervisors
        using the default resolver also migrate the legacy project-relative
        ``phoenix/`` directory when the destination is unambiguous and stopped.

        Raises:
            PhoenixStorageError: custody cannot be established safely. Callers
                must leave tracing disabled in this case.
        """
        if self._storage_prepared:
            return

        if self._uses_default_working_dir:
            _ensure_private_directory(self.working_dir.parent)
            self._migrate_legacy_storage()

        _ensure_private_directory(self.working_dir)
        _secure_storage_tree(self.working_dir)
        self._storage_prepared = True

    def _migrate_legacy_storage(self) -> None:
        legacy = legacy_phoenix_working_dir()
        if legacy == self.working_dir or not _path_exists(legacy):
            return

        # First contain the disclosure in place. If anything after this point
        # fails, the legacy data is still private even though tracing remains
        # disabled until the operator resolves the migration error.
        _secure_storage_tree(legacy)

        # Read as this store's own record is, so a JSON record (one this
        # version wrote while an override pointed here) or an unreadable one
        # defers the migration instead of reading as no writer at all.
        try:
            legacy_record = self._read_pid_record(legacy / "phoenix.pid")
        except PhoenixOwnershipError as exc:
            raise PhoenixStorageError(
                f"legacy Phoenix store {legacy} is not migrated while its PID "
                f"record cannot be read ({exc}); confirm that no Phoenix "
                "serves it, then restart Kestrel to migrate it"
            ) from exc
        if legacy_record is not None and self._pid_alive(legacy_record.pid):
            raise PhoenixStorageError(
                f"legacy Phoenix store {legacy} belongs to live PID "
                f"{legacy_record.pid}; stop that Phoenix process, then restart "
                "Kestrel to migrate it"
            )

        if _path_exists(self.working_dir):
            _secure_storage_tree(self.working_dir)
            raise PhoenixStorageError(
                f"both legacy Phoenix storage {legacy} and destination "
                f"{self.working_dir} contain state; tracing is disabled to avoid "
                "an unsafe database merge. Back up both directories, choose the "
                "authoritative store, then remove or relocate the other."
            )

        try:
            os.replace(legacy, self.working_dir)
            _secure_storage_tree(self.working_dir)
        except OSError as exc:
            if exc.errno != errno.EXDEV:
                raise PhoenixStorageError(
                    f"cannot migrate Phoenix storage from {legacy} to "
                    f"{self.working_dir}: {exc}"
                ) from exc
            _copy_store_across_filesystems(legacy, self.working_dir)

        logger.warning(
            "Migrated legacy Phoenix trace storage from %s to private host-data "
            "directory %s.",
            legacy,
            self.working_dir,
        )

    # -- state -----------------------------------------------------------
    @property
    def running(self) -> bool:
        """True while the child this supervisor spawned runs.

        Process liveness only, from the child's own ``Popen`` handle. The
        session-mint / UI health gate uses :meth:`is_reachable` instead —
        health is *reachability*, not child liveness (#2589).
        """
        return self._live_child() is not None

    # -- reachability (health = can the iframe reach OUR Phoenix) ---------
    def is_healthy(self, timeout: float = 2.0) -> bool:
        """Raw synchronous HTTP probe of the Phoenix port.

        It contacts whatever answers the port, so it is only called right
        after :meth:`owns_collector` found this supervisor's own child
        listening there (:meth:`wait_for_health`). A change of holder between
        the two is the custody guide's check-to-connect limit.
        """
        url = f"http://{self.host}:{self.port}{self.root_path}/"
        try:
            resp = httpx.get(url, timeout=timeout, follow_redirects=False)
            return resp.status_code < 500
        except httpx.HTTPError:
            return False

    async def is_reachable(self, timeout: float = 2.0) -> bool:
        """Whether THIS supervisor's collector answers (#2589).

        The mint, ``/health/detailed`` and the startup wait gate on this rather
        than on ``process.poll()`` alone: a running child that has not bound
        yet is not reachable. Ownership is checked first
        (:meth:`owns_collector`): unless this supervisor's own child holds both
        of its ports, nothing is contacted and the answer is ``False``.
        """
        if not self.owns_collector():
            return False
        url = f"http://{self.host}:{self.port}{self.root_path}/"
        try:
            client = self._proxy_client()
            resp = await client.get(url, timeout=timeout, follow_redirects=False)
            return resp.status_code < 500
        except httpx.HTTPError:
            return False

    # -- PID record: which process this store launched --------------------
    def _read_pid_record(self, path: Optional[Path] = None) -> Optional[_PidRecord]:
        """Read this store's PID record, or the one at ``path``, without
        following a link.

        ``path`` is for the legacy store's record, which is held to the same
        reading. Returns ``None`` only when no record exists. A record that
        exists but cannot be read as one is never treated as absent: absence
        would let a live, unidentified child of this store keep running beside
        a second Phoenix on the same trace store.

        Raises:
            PhoenixOwnershipError: the record exists but is unreadable,
                linked, multiply linked, oversized, or malformed.
        """
        # O_NONBLOCK so a FIFO planted at the record's path cannot block the
        # open (and with it the lifespan); fstat then refuses it as no regular
        # file. Ignored for the regular file a record should be.
        record_path = self.pid_file if path is None else path
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
        try:
            fd = os.open(record_path, flags)
        except FileNotFoundError:
            return None
        except OSError as exc:
            raise PhoenixOwnershipError(
                f"cannot read Phoenix PID record {record_path}: {exc}"
            ) from exc
        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode) or st.st_nlink != 1:
                raise PhoenixOwnershipError(
                    f"Phoenix PID record {record_path} is not a single-link "
                    "regular file; ownership cannot be established"
                )
            raw = os.read(fd, _PID_RECORD_MAX_BYTES + 1)
        except OSError as exc:
            raise PhoenixOwnershipError(
                f"cannot read Phoenix PID record {record_path}: {exc}"
            ) from exc
        finally:
            os.close(fd)
        return self._parse_pid_record(raw, record_path)

    def _parse_pid_record(self, raw: bytes, record_path: Path) -> _PidRecord:
        """Parse the record :meth:`_write_pid_record` writes, or a bare PID.

        Field validation is :func:`recorded_pid` / :func:`recorded_start_time`,
        the validators every Kestrel PID record is read with (#3522).
        """
        from kestrel_sovereign.multi_agent.process_manager import (
            recorded_birth_identity,
            recorded_pid,
            recorded_start_time,
        )

        malformed = (
            f"Phoenix PID record {record_path} is malformed; confirm that no "
            "Phoenix serves this trace store, remove the record, then restart "
            "Kestrel"
        )
        if len(raw) > _PID_RECORD_MAX_BYTES:
            raise PhoenixOwnershipError(malformed)
        try:
            text = raw.decode("ascii").strip()
        except UnicodeDecodeError as exc:
            raise PhoenixOwnershipError(malformed) from exc
        if text.isdigit():
            pid = recorded_pid(int(text))
            if pid is None:
                raise PhoenixOwnershipError(malformed)
            return _PidRecord(pid=pid, started_at=None, root=None)
        try:
            data = json.loads(text)
        except ValueError as exc:
            raise PhoenixOwnershipError(malformed) from exc
        if not isinstance(data, dict):
            raise PhoenixOwnershipError(malformed)
        pid = recorded_pid(data.get("pid"))
        root = data.get("root")
        if pid is None or not isinstance(root, str):
            raise PhoenixOwnershipError(malformed)
        started_at = None
        if "started_at" in data:
            # Present but not a start instant (``null`` included) proves
            # neither that the process is the recorded one nor that it is not.
            started_at = recorded_start_time(data["started_at"])
            if started_at is None:
                raise PhoenixOwnershipError(malformed)
        birth_id = None
        if "birth_id" in data:
            birth_id = recorded_birth_identity(data["birth_id"])
            if birth_id is None:
                raise PhoenixOwnershipError(malformed)
        return _PidRecord(
            pid=pid, started_at=started_at, root=root, birth_id=birth_id
        )

    def _write_pid_record(self, identity: ProcessIdentity) -> None:
        """Atomically record the identity of the child this store launched.

        The fields :meth:`ProcessManager.write_pid` records (``pid``,
        ``started_at``, ``root``, ``port``) plus the gRPC port, so a later boot
        can tell this child from a process that inherited its PID. Written to a
        private staging file and renamed into place, so a crash never leaves a
        truncated record that the next boot would have to refuse.
        """
        self.prepare_storage()
        fields: dict = {
            "pid": identity.pid,
            "started_at": identity.started_at,
            "root": str(self.working_dir),
            "port": self.port,
            "grpc_port": self.grpc_port,
        }
        if identity.birth_id is not None:
            fields["birth_id"] = identity.birth_id
        payload = json.dumps(fields, sort_keys=True).encode("ascii")
        staging = self.pid_file.with_name(
            f".{self.pid_file.name}.{secrets.token_hex(8)}"
        )
        fd = _open_private_file(staging, os.O_WRONLY | os.O_CREAT | os.O_EXCL)
        try:
            try:
                if os.write(fd, payload) != len(payload):
                    raise OSError(errno.EIO, "short write")
                os.fsync(fd)
            finally:
                os.close(fd)
            os.replace(staging, self.pid_file)
        except OSError as exc:
            _unlink_quietly(staging)
            raise PhoenixStorageError(
                f"cannot persist private Phoenix PID record {self.pid_file}: {exc}"
            ) from exc
        self._written_record = identity

    @staticmethod
    def _pid_alive(pid: Optional[int]) -> bool:
        """Whether a process with ``pid`` exists (the legacy-migration guard).

        Existence only, so a reused PID reads as alive. The legacy migration
        uses this to *refuse* moving a store, where that error is safe. It
        never decides anything is safe to signal: the supervisor signals only
        its own ``Popen`` child.
        """
        if not pid:
            return False
        if sys.platform == "win32":
            try:
                import ctypes

                kernel32 = ctypes.windll.kernel32
                handle = kernel32.OpenProcess(0x1000, False, pid)
                if handle:
                    kernel32.CloseHandle(handle)
                    return True
                return False
            except Exception:  # noqa: BLE001
                return False
        try:
            os.kill(pid, 0)
            return True
        except OSError:
            return False

    def _check_recorded_child(self, record: _PidRecord) -> None:
        """Return if ``record`` is provably stale; refuse a possible orphan.

        Stale means :meth:`ProcessManager.identify_recorded_process` (with the
        kernel birth identity where available) proves the recorded process is
        gone: nothing runs as its PID, or what does belongs to another process
        lifetime. Anything else, a matching live process included, may be an
        orphaned Phoenix from an earlier run of this host still writing to the
        store. It is neither adopted nor signalled: this host owns only the
        child it spawns itself.

        Raises:
            PhoenixOwnershipError: the recorded PID may still run.
        """
        from kestrel_sovereign.multi_agent.process_manager import PidStatus

        candidate = ProcessIdentity(record.pid, record.started_at, record.birth_id)
        status, detail = self._processes.identify(candidate, self.pid_file.name)
        if status is PidStatus.STALE:
            return
        raise PhoenixOwnershipError(
            f"Phoenix PID record {self.pid_file} names PID {record.pid}, which "
            f"may still be running ({detail}). It may be an orphaned Phoenix "
            "left by an earlier run of this host, or the Phoenix of another "
            "host using this trace store; this host never adopts or signals a "
            "process it did not spawn. Verify independently what PID "
            f"{record.pid} is, which host started it and which store it "
            "serves, and leave a live peer or an uncertain owner alone. Only "
            "for a confirmed orphan: stop it through your usual process "
            "controls, confirm it has exited and that both Phoenix ports are "
            f"free, then remove {self.pid_file} if it is still present and "
            "unchanged, and restart Kestrel."
        )

    # -- port collisions ---------------------------------------------------
    def _ports(self) -> tuple[int, ...]:
        """The HTTP and gRPC ports this store's child binds, without repeats."""
        return tuple(dict.fromkeys((self.port, self.grpc_port)))

    def _port_listener_pids(self, port: int) -> list[int]:
        """PIDs the OS reports listening on ``port``, for the refusal message.

        Delegates to the shared :meth:`ProcessManager.find_pids_on_port`. The
        result is never ownership evidence: any listener means the port is
        taken. ``[]`` proves nothing on its own, so :meth:`_assess_ports` then
        asks the port itself with a bind attempt.
        """
        from kestrel_sovereign.multi_agent.process_manager import ProcessManager

        try:
            return list(ProcessManager.find_pids_on_port(port))
        except Exception:  # noqa: BLE001 - discovery must never raise into custody
            return []

    def _port_in_use(self, port: int) -> bool:
        """Whether ``port`` is bound, judged by bind attempts (no contact)."""
        return port_in_use(self.host, port)

    def _assess_ports(self) -> None:
        """Refuse unless every configured Phoenix port is free.

        Before this host spawns its child, nothing should hold either port.
        Any holder the listener table names, or a port a bind attempt finds
        taken, is a collision: another host's collector, an orphaned Phoenix
        of this host, or anything else. None of them is adopted, queried, or
        signalled.

        Raises:
            PhoenixOwnershipError: a configured port is taken.
        """
        for port in self._ports():
            pids = self._port_listener_pids(port)
            if pids:
                holders = ", ".join(str(pid) for pid in pids)
                holder = f"held by PID {holders}"
            elif self._port_in_use(port):
                holder = "in use by a process whose PID cannot be identified"
            else:
                continue
            raise PhoenixOwnershipError(
                f"Phoenix port {self.host}:{port} is {holder}. This host did not "
                "spawn it and will not adopt, query, export to, or signal it. "
                "Verify independently what holds it, which host started it and "
                "which store it serves. Leave a live peer or an uncertain owner "
                "alone: give this host its own ports with KESTREL_PHOENIX_PORT "
                "and KESTREL_PHOENIX_GRPC_PORT, or set KESTREL_PHOENIX_ENABLED=0. "
                "Only for a confirmed orphaned Phoenix from an earlier run of "
                "this host: stop it through your usual process controls and "
                "confirm both ports are free. Then restart Kestrel."
                + self._legacy_hint()
            )

    def _legacy_hint(self) -> str:
        """Operator hint when a legacy store may explain a held port."""
        if not self._uses_default_working_dir:
            return ""
        legacy = legacy_phoenix_working_dir()
        if legacy == self.working_dir or not _path_exists(legacy):
            return ""
        return (
            f" A legacy trace store is still present at {legacy}; it is not "
            "migrated while a Phoenix may still be writing to it. If its "
            "Phoenix holds the port, confirm that and stop that process; the "
            "store migrates on the next start."
        )

    def reconcile_storage_conflict(self) -> None:
        """Refuse a possible orphan or a taken port before custody preparation.

        The pre-storage gate. It MUST run before :meth:`prepare_storage` in
        both the host lifespan and :meth:`start`, so a collision stops the boot
        before a child is spawned beside another collector, and before a
        legacy store is migrated out from under a live collector (#2690). Never adopts, signals, or writes; a stale record is
        left for :meth:`_clear_way_for_spawn` to remove once custody is
        established.

        Raises:
            PhoenixOwnershipError: the record names a possible orphan, or a
                configured port is taken; callers leave tracing disabled.
        """
        record = self._read_pid_record()
        if record is not None:
            self._check_recorded_child(record)
        self._assess_ports()

    def _clear_way_for_spawn(self) -> None:
        """Discard a stale record, then require every configured port free.

        Replaces adopt-or-reap (#2589, #2690): a process found from a record
        or the listener table is never adopted or signalled, because neither
        can bind it to this host the way a ``Popen`` handle does. A possible
        orphan, or any holder of a configured port, raises with what to stop.

        Raises:
            PhoenixOwnershipError: possible orphan, a record that changed
                while it was being discarded, or a port collision.
        """
        record = self._read_pid_record()
        if record is not None:
            self._check_recorded_child(record)
            logger.info(
                "Discarding stale Phoenix PID record for PID %s: that process "
                "is gone.",
                record.pid,
            )
            if not self._remove_record_naming(record):
                raise PhoenixOwnershipError(
                    f"Phoenix PID record {self.pid_file} changed while its "
                    "stale entry was being discarded; another host may be "
                    "starting Phoenix on this trace store. Confirm that no "
                    "Phoenix serves it, then restart Kestrel."
                )
        self._assess_ports()

    # -- the child handle: every poll, signal and reap goes through here ----
    def _live_child(self) -> Optional[subprocess.Popen]:
        """The spawned child's handle while it runs, else ``None``.

        A caller that acts on the answer (reads the PID's sockets, signals it)
        must hold ``_process_lock`` across the action, so no other thread can
        reap the child, freeing its PID, in between.
        """
        with self._process_lock:
            proc = self.process
            if proc is None or proc.poll() is not None:
                return None
            return proc

    def _signal_child(self, proc: subprocess.Popen, *, force: bool) -> None:
        """Terminate (or, with ``force``, kill) ``proc`` unless it has exited.

        ``Popen.send_signal`` polls and then calls ``os.kill`` outside its own
        ``_waitpid_lock``; CPython notes that a reap by another thread between
        the two still lets the signal reach a reused PID (bpo-38630). Every
        reap of this child happens in this class under ``_process_lock``, so
        holding it across the poll and the signal closes that window. On
        Windows the signal goes through the process handle itself.
        """
        with self._process_lock:
            if proc.poll() is not None:
                return
            try:
                if force:
                    proc.kill()
                else:
                    proc.terminate()
            except OSError as exc:
                logger.warning(
                    "Could not signal this host's Phoenix child (PID %s): %s",
                    proc.pid,
                    exc,
                )

    def _await_child_exit(self, proc: subprocess.Popen, timeout: float) -> bool:
        """Poll ``proc`` until it exits; ``True`` if it did within ``timeout``.

        Each poll takes the lock; the sleep between polls does not, so the
        event loop's ownership checks are never blocked for the whole wait.
        """
        deadline = time.monotonic() + timeout
        while True:
            with self._process_lock:
                if proc.poll() is not None:
                    return True
            if time.monotonic() >= deadline:
                return False
            time.sleep(_CHILD_POLL_INTERVAL_SECONDS)

    # -- collector ownership after startup ---------------------------------
    def ports_held_by_another(self) -> dict[int, tuple[int, ...]]:
        """Each configured port the listener table shows held by a process
        that is not this host's child, with those PIDs.

        Used once the startup budget is spent, so the disabled reason can name
        a collision (including a split bind, where another process won only
        one of the two ports) rather than a slow first boot. It reads the
        listener table only, never the bind probe: a probe bind could race the
        child's own bind. A holder the table cannot name is not reported, so
        an empty answer proves nothing; it only changes the reason's wording.

        The ownership verdict is fresh, never the cached one
        :meth:`owns_collector` reuses, and the child's own PID and
        descendants never count as another holder: a child that binds just
        before this runs is not a collision. Everything happens under
        ``_process_lock``, so the child cannot be reaped, and its PID reused,
        between the listener read and the exclusion. If the child's
        descendants cannot be listed, every listener counts as another's.
        """
        with self._process_lock:
            self._ownership_verdict = None
            if self.owns_collector():
                return {}
            ours: frozenset[int] = frozenset()
            proc = self._live_child()
            if proc is not None:
                try:
                    ours = self._processes.with_descendants(proc.pid)
                except ProcessInspectionError as exc:
                    logger.warning(
                        "Cannot list the descendants of this host's Phoenix "
                        "child (PID %s), so every holder of its ports counts as "
                        "another process: %s",
                        proc.pid,
                        exc,
                    )
            held: dict[int, tuple[int, ...]] = {}
            for port in self._ports():
                others = tuple(
                    pid for pid in self._port_listener_pids(port) if pid not in ours
                )
                if others:
                    held[port] = others
            return held

    def owns_collector(self) -> bool:
        """Whether this supervisor's own child holds both of its listeners.

        The gate for every path that talks to Phoenix after startup: the
        reverse proxy, the embed-session mint, ``/health/detailed`` and the
        startup reachability wait. The child is proven by its own ``Popen``
        handle: while ``poll()`` reports it running it has not been reaped, so
        the kernel cannot give its PID to another process, and its exit is
        seen on the next check. It, or one of its descendants, must hold a
        LISTEN socket on exactly the loopback address the proxy connects to
        (``host:port``) AND one on the gRPC port. Phoenix binds gRPC on the
        IPv6 wildcard itself (``[::]`` in 17.7 and 20.23), so any address the
        child holds there counts. A split bind, where another process won one
        of the two ports, is not ownership (rv-4668-1).

        This is not exclusive ownership. It does not show that no other
        process shares the port, and the check and the connection that follows
        are separate steps, so a change of holder between them is not excluded
        (the custody guide's check-to-connect limit). A verdict for the same
        handle is reused for ``_OWNERSHIP_CACHE_SECONDS`` so proxied asset
        bursts do not rescan the process table per request.

        The poll and the socket read happen under ``_process_lock``, so the
        child cannot be reaped and its PID reused between them. The PID comes
        from the live handle itself, never from a stored identity, so a
        restart can never make the check read a previous child's PID.
        """
        with self._process_lock:
            proc = self._live_child()
            now = time.monotonic()
            cached = self._ownership_verdict
            if (
                cached is not None
                and cached[0] is proc
                and now - cached[1] < _OWNERSHIP_CACHE_SECONDS
            ):
                return cached[2]
            owned = False
            if proc is not None:
                try:
                    held = self._processes.listen_addresses_with_descendants(
                        proc.pid
                    )
                except ProcessInspectionError as exc:
                    logger.warning(
                        "Cannot check whether this host's Phoenix child (PID %s) "
                        "holds its ports: %s",
                        proc.pid,
                        exc,
                    )
                else:
                    owned = (self.host, self.port) in held and any(
                        port == self.grpc_port for _ip, port in held
                    )
            self._ownership_verdict = (proc, now, owned)
            return owned

    def _discard_spawned_child(self) -> None:
        """Stop the child this supervisor just launched, via its own ``Popen``.

        The handle is detached first, under the lock, so no other thread polls
        it afterwards; then it is terminated, and killed if it outlives the
        bounded wait.
        """
        with self._process_lock:
            proc = self.process
            self.process = None
            self._spawned_identity = None
            self._ownership_verdict = None
        if proc is None:
            return
        self._signal_child(proc, force=False)
        if not self._await_child_exit(proc, _KILL_WAIT_SECONDS):
            self._signal_child(proc, force=True)
            self._await_child_exit(proc, _KILL_WAIT_SECONDS)

    # -- launch ----------------------------------------------------------
    def build_command(self) -> list[str]:
        """The argv used to launch Phoenix as a subprocess."""
        return [sys.executable, "-m", "phoenix.server.main", "serve"]

    def build_env(self, base_env: Optional[dict] = None) -> dict:
        """Compose the child env: loopback bind, port, working dir, root-path."""
        env = dict(base_env if base_env is not None else os.environ)
        env["PHOENIX_HOST"] = self.host
        env["PHOENIX_PORT"] = str(self.port)
        env["PHOENIX_GRPC_PORT"] = str(self.grpc_port)
        env["PHOENIX_WORKING_DIR"] = str(self.working_dir)
        # SQLite storage lives in the working dir.
        env.setdefault(
            "PHOENIX_SQL_DATABASE_URL",
            f"sqlite:///{self.working_dir / 'phoenix.db'}",
        )
        env.setdefault("PYTHONUNBUFFERED", "1")
        # Disable Phoenix's external telemetry pixels (FullStory + Scarf.sh).
        # The UI otherwise loads a scarf.sh tracking pixel that phones home and
        # trips ad/tracker blockers, so the embedded console logs
        # ERR_BLOCKED_BY_CLIENT noise. ``PHOENIX_TELEMETRY_ENABLED`` is the
        # master toggle (phoenix.config.get_env_telemetry_enabled) — verified in
        # the installed 17.x config; it MUST be the literal "true"/"false"
        # Phoenix parses, anything else asserts at Phoenix startup. ``setdefault``
        # so an operator who wants the pixels can still opt back in explicitly.
        env.setdefault("PHOENIX_TELEMETRY_ENABLED", "false")
        if self.root_path:
            env["PHOENIX_HOST_ROOT_PATH"] = self.root_path
        else:
            # Fallback (root-path serving) — make sure a stale value can't leak in.
            env.pop("PHOENIX_HOST_ROOT_PATH", None)
        return env

    def start(self, *, wait_for_health: bool = True, timeout: float = 30.0) -> bool:
        """Spawn this host's Phoenix child; True once it is launched.

        Never adopts: a possible orphan named by the PID record, or any holder
        of a configured port, makes this return ``False``, as do custody and
        launch failures, so the host keeps booting with tracing disabled. The
        reason is logged and kept in :attr:`last_refusal`. An unexpected error
        propagates to the caller, whose supervision task records it as the
        disabled reason.
        """
        self.last_refusal = None
        if not phoenix_enabled():
            logger.info(
                "Phoenix trace backend not enabled "
                "(arize-phoenix not installed or KESTREL_PHOENIX_ENABLED=0) — "
                "skipping Phoenix supervision; /phoenix will return 503."
            )
            self.last_refusal = "the Phoenix trace backend is not enabled"
            return False

        # Collision gate BEFORE storage prep (#2690): a possible orphan or any
        # holder of a configured port stops here, before a legacy store could
        # be migrated out from under a live collector.
        try:
            self.reconcile_storage_conflict()
        except PhoenixStorageError as exc:
            return self._refuse(f"its ports or PID record are not clear: {exc}")

        try:
            self.prepare_storage()
        except PhoenixStorageError as exc:
            return self._refuse(
                f"private storage custody could not be established: {exc}"
            )

        # Never spawn a second child into a held port (#2589 split-brain), and
        # never adopt or signal what holds it: discard a provably stale record,
        # then require every configured port to be free.
        try:
            self._clear_way_for_spawn()
        except PhoenixStorageError as exc:
            return self._refuse(f"its ports or PID record are not clear: {exc}")

        if child_reaping_disabled():
            return self._refuse(
                "SIGCHLD is ignored in this process: the kernel would reap the "
                "child at exit, so its process handle could no longer pin its "
                "PID against reuse"
            )

        try:
            log_fd = _open_private_file(
                self.log_file,
                os.O_WRONLY | os.O_CREAT | os.O_APPEND,
            )
            try:
                kwargs: dict = dict(
                    env=self.build_env(),
                    stdout=log_fd,
                    stderr=subprocess.STDOUT,
                    close_fds=True,
                )
                if sys.platform == "win32":
                    kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
                else:
                    kwargs["start_new_session"] = True
                    # Popen applies this in the child before exec. Phoenix's DB,
                    # WAL, SHM, and any future files are private from their first
                    # inode; no post-write repair window exists.
                    kwargs["umask"] = PRIVATE_CHILD_UMASK
                child = subprocess.Popen(self.build_command(), **kwargs)
            finally:
                os.close(log_fd)
        except (
            OSError,
            ValueError,
            PhoenixStorageError,
            subprocess.SubprocessError,
        ) as exc:
            with self._process_lock:
                self.process = None
                self._spawned_identity = None
                self._ownership_verdict = None
            return self._refuse(f"the Phoenix subprocess could not be launched: {exc}")

        # Freshly spawned: this supervisor owns a real Popen. Publish it under
        # the lock, so readers see either the previous handle or this one,
        # never a mix. Record its start time and birth identity too, so a
        # later run can tell a stale record from a possible orphan. They are
        # read in the same critical section, after a poll that finds the
        # child unreaped, so no concurrent ownership check can reap it and
        # let its PID pass to another process between the poll and the reads.
        identity_error: Optional[ProcessInspectionError] = None
        started_at: Optional[float] = None
        birth_id: Optional[str] = None
        with self._process_lock:
            self.process = child
            self._spawned_identity = None
            self._ownership_verdict = None
            if child.poll() is None:
                started_at = self._processes.start_time(child.pid)
                try:
                    # ``None`` where the platform has no kernel birth
                    # identity; a later run then judges staleness by start
                    # time alone.
                    birth_id = self._processes.birth_identity(child.pid)
                except ProcessInspectionError as exc:
                    identity_error = exc
        if identity_error is not None:
            self._discard_spawned_child()
            return self._refuse(
                f"its child (PID {child.pid}) could not be identified: "
                f"{identity_error}"
            )
        if started_at is None:
            # Exited already, or its start instant cannot be read: without
            # one, no later boot could tell this child from a PID reuse.
            self._discard_spawned_child()
            return self._refuse(
                f"its child (PID {child.pid}) exited or could not be identified "
                f"immediately after launch; inspect {self.log_file}"
            )
        identity = ProcessIdentity(child.pid, started_at, birth_id)
        self._spawned_identity = identity
        try:
            self._write_pid_record(identity)
        except PhoenixStorageError as exc:
            self._discard_spawned_child()
            return self._refuse(f"its PID file could not be secured: {exc}")

        logger.info(
            "Phoenix supervised on %s:%s (PID %s, root_path=%r, working_dir=%s)",
            self.host,
            self.port,
            child.pid,
            self.root_path or "/",
            self.working_dir,
        )

        if wait_for_health:
            if self.wait_for_health(timeout=timeout):
                logger.info("Phoenix is healthy on %s:%s", self.host, self.port)
            else:
                logger.warning(
                    "Phoenix did not report healthy within %.0fs — continuing; "
                    "the UI/collector may still be coming up.",
                    timeout,
                )
        return True

    def _refuse(self, reason: str) -> bool:
        """Log why this start leaves tracing off, keep the reason, return ``False``."""
        self.last_refusal = reason
        logger.error("Phoenix tracing disabled because %s", reason)
        return False

    def wait_for_health(self, timeout: float = 30.0) -> bool:
        """Poll until this supervisor's own child answers, or it dies.

        Any HTTP answer (even a redirect/401) means the server is up, but only
        once :meth:`owns_collector` finds the child listening there: a process
        that holds the port while the child fails to bind is not reported
        healthy by this check.
        """
        deadline = time.time() + timeout
        while time.time() < deadline:
            if not self.running:
                return False
            if self.owns_collector() and self.is_healthy(timeout=2.0):
                return True
            time.sleep(0.5)
        return False

    def stop(self, *, timeout: float = 10.0) -> None:
        """Stop this supervisor's own child, escalating to SIGKILL after ``timeout``.

        Nothing else is ever signalled: the child is stopped through its own
        ``Popen`` handle, whose unreaped PID cannot belong to another process.
        ``phoenix.pid`` is removed only when this supervisor wrote it; a record
        it never wrote is evidence for the next boot and stays, as does a
        record another host has written over it since, and the record of a
        child that could not be confirmed stopped.

        Every poll and signal goes through the ``_process_lock`` helpers, so
        a concurrent ownership check cannot reap the child between a poll and
        a signal here. The handle stays published while the child is being
        stopped, so those checks see it as running until it exits or the kill
        wait is spent. It is then detached either way; a child that outlived
        SIGKILL keeps its record, so the next boot refuses to start beside it.
        """
        with self._process_lock:
            proc = self.process
            self._ownership_verdict = None
        if proc is None:
            self._remove_written_record()
            return
        if self._live_child() is proc:
            logger.info("Stopping Phoenix (PID %s)...", proc.pid)
            self._signal_child(proc, force=False)
            if not self._await_child_exit(proc, timeout):
                logger.warning("Phoenix did not stop gracefully — sending SIGKILL")
                self._signal_child(proc, force=True)
                self._await_child_exit(proc, _KILL_WAIT_SECONDS)
        with self._process_lock:
            exited = proc.poll() is not None
            if self.process is proc:
                self.process = None
                self._spawned_identity = None
                self._ownership_verdict = None
        if not exited:
            logger.error(
                "Phoenix (PID %s) did not exit after SIGKILL; its PID record stays "
                "so the next boot refuses to start beside it.",
                proc.pid,
            )
            return
        self._remove_written_record()
        logger.info("Phoenix stopped")

    def _remove_written_record(self) -> None:
        """Remove the record this supervisor wrote, if it still names that child."""
        written = self._written_record
        if written is not None:
            self._remove_record_naming(written)

    def _remove_record_naming(self, expected: ProcessIdentity | _PidRecord) -> bool:
        """Delete ``phoenix.pid`` only while it still names ``expected``.

        The one way this supervisor removes a record: a stale one being
        discarded before a spawn, or its own at shutdown. The record is read
        again first, because another host on this store may have replaced it
        since it was judged, and that record is evidence for the next boot.
        A record that can no longer be read as one stays too. Returns whether
        no record naming another process remains. The read and the unlink
        are separate steps, so a replacement between them is not excluded;
        the port gate still refuses a second child beside a live one.
        """
        try:
            current = self._read_pid_record()
        except PhoenixOwnershipError as exc:
            logger.warning("Leaving Phoenix PID record in place: %s", exc)
            return False
        if current is not None:
            if _record_key(current) != _record_key(expected):
                logger.warning(
                    "Leaving Phoenix PID record %s: it now names PID %s, not "
                    "PID %s.",
                    self.pid_file,
                    current.pid,
                    expected.pid,
                )
                return False
            _unlink_quietly(self.pid_file)
        written = self._written_record
        if written is not None and _record_key(written) == _record_key(expected):
            self._written_record = None
        return True

    async def aclose(self) -> None:
        """Close the proxy httpx client, if opened."""
        if self._client is not None:
            client = self._client
            await client.aclose()
            if self._client is client:
                self._client = None

    # -- proxy helpers ---------------------------------------------------
    def _proxy_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(
                timeout=httpx.Timeout(
                    connect=_PROXY_CONNECT_TIMEOUT,
                    read=_PROXY_READ_TIMEOUT,
                    write=_PROXY_READ_TIMEOUT,
                    pool=_PROXY_CONNECT_TIMEOUT,
                ),
                follow_redirects=False,
            )
        return self._client

    def upstream_url(self, path: str, query: str = "") -> str:
        """Map an incoming ``/phoenix/{path}`` to the Phoenix upstream URL.

        ASGI ``root_path`` semantics: ``PHOENIX_HOST_ROOT_PATH`` tells Phoenix
        to *generate* URLs under ``/phoenix`` (the SPA basename), but its
        routing still matches the UNPREFIXED path — the reverse proxy is
        expected to strip the prefix before forwarding. Forwarding the prefix
        verbatim makes every asset/API path miss and fall back to the SPA
        index (200 ``text/html`` for ``.js`` → the browser's strict-MIME
        module errors). Verified live on 17.7.0 and 20.23.0: ``/assets/x.js`` → JS,
        ``/phoenix/assets/x.js`` → index fallback.
        """
        rel = path.lstrip("/")
        url = f"http://{self.host}:{self.port}/{rel}"
        if query:
            url = f"{url}?{query}"
        return url


# ---------------------------------------------------------------------------
# Embed session cookie (no credentials in URLs)
# ---------------------------------------------------------------------------


def _serializer(secret: str) -> "itsdangerous.URLSafeTimedSerializer":
    return itsdangerous.URLSafeTimedSerializer(secret, salt=_EMBED_SALT)


def mint_embed_token(secret: str, *, identity: str = "sovereign") -> str:
    """Return a signed, timestamped embed token."""
    return _serializer(secret).dumps({"sub": identity})


def issue_embed_cookie(
    response: Response,
    secret: str,
    *,
    identity: str = "sovereign",
    secure: bool = False,
) -> str:
    """Attach the short-lived embed cookie to ``response``; return the token.

    ``HttpOnly`` (JS can't read it — it only needs to be *sent*), ``SameSite=Lax``
    and scoped to ``/phoenix`` so it is never attached to any other endpoint.
    """
    token = mint_embed_token(secret, identity=identity)
    response.set_cookie(
        EMBED_COOKIE_NAME,
        token,
        max_age=EMBED_TTL_SECONDS,
        path=EMBED_COOKIE_PATH,
        httponly=True,
        samesite="lax",
        secure=secure,
    )
    return token


def verify_embed_cookie(request: Request, secret: str) -> bool:
    """True iff the request carries a valid, unexpired embed cookie."""
    token = request.cookies.get(EMBED_COOKIE_NAME)
    if not token:
        return False
    try:
        _serializer(secret).loads(token, max_age=EMBED_TTL_SECONDS)
        return True
    except itsdangerous.BadData:
        return False


# ---------------------------------------------------------------------------
# Reverse proxy
# ---------------------------------------------------------------------------


def _phoenix_disabled_response() -> JSONResponse:
    return JSONResponse(
        status_code=503,
        content={
            "detail": "Phoenix not enabled",
            "hint": (
                "Install the extra (pip install 'kestrel-sovereign[phoenix]') and "
                "ensure KESTREL_PHOENIX_ENABLED is not 0."
            ),
        },
    )


def _phoenix_not_owned_response() -> JSONResponse:
    return JSONResponse(
        status_code=503,
        content={
            "detail": "Phoenix not served by this host",
            "hint": (
                "The Phoenix port is not held by this host's supervised "
                "collector: it may still be starting, may have exited, or may "
                "belong to another process. See tracing on /health/detailed."
            ),
        },
    )


async def proxy_to_phoenix(
    request: Request,
    supervisor: Optional[PhoenixSupervisor],
    path: str,
) -> Response:
    """Stream an authenticated ``/phoenix/{path}`` request to the local Phoenix.

    Auth is enforced upstream by the host's ``auth_middleware`` (session cookie,
    API key, or the minted embed cookie) — by the time we get here the caller is
    authorized. Returns a clear 503 when Phoenix is not supervised.

    Gating is by *reachability of this host's own collector*, not child
    liveness (#2589): during a non-blocking first boot Phoenix may still be
    coming up. Before
    forwarding, :meth:`PhoenixSupervisor.owns_collector` must confirm that the
    supervisor's own child holds the port; otherwise nothing is sent and the
    caller gets 503. A holder change between that check and the connection is
    not excluded (the custody guide's check-to-use limit). The connection is
    then the readiness test — an unreachable Phoenix returns 503 ("not ready
    yet"), not 502.
    """
    if supervisor is None:
        return _phoenix_disabled_response()
    if not supervisor.owns_collector():
        return _phoenix_not_owned_response()

    client = supervisor._proxy_client()
    target_url = supervisor.upstream_url(path, request.url.query)
    headers = {
        k: v for k, v in request.headers.items() if k.lower() not in _HOP_BY_HOP
    }
    body = await request.body()

    try:
        upstream_req = client.build_request(
            method=request.method,
            url=target_url,
            headers=headers,
            content=body if body else None,
        )
        upstream = await client.send(upstream_req, stream=True)
    except httpx.ConnectError:
        # Not reachable yet (still starting on first boot, or crashed) — 503 so
        # the console retries rather than treating it as a hard proxy error.
        logger.warning("Phoenix is unreachable at %s", target_url)
        return _phoenix_disabled_response()
    except httpx.TimeoutException:
        return JSONResponse(
            status_code=504,
            content={"detail": "Timeout proxying to Phoenix"},
        )

    resp_headers = {
        k: v
        for k, v in upstream.headers.items()
        if k.lower() not in _HOP_BY_HOP | {"content-length"}
    }

    async def _stream():
        try:
            async for chunk in upstream.aiter_raw():
                yield chunk
        finally:
            await upstream.aclose()

    return StreamingResponse(
        _stream(),
        status_code=upstream.status_code,
        headers=resp_headers,
        media_type=upstream.headers.get("content-type"),
    )


__all__ = [
    "PHOENIX_BIND_HOST",
    "PHOENIX_ROOT_PATH",
    "PHOENIX_WORKING_DIR_ENV",
    "DEFAULT_OTEL_PROJECT",
    "EMBED_COOKIE_NAME",
    "EMBED_COOKIE_PATH",
    "EMBED_TTL_SECONDS",
    "PhoenixSupervisor",
    "PhoenixOwnershipError",
    "PhoenixStorageError",
    "ProcessIdentity",
    "ProcessInspectionError",
    "ProcessTable",
    "default_process_table",
    "port_in_use",
    "phoenix_available",
    "phoenix_enabled",
    "should_supervise_phoenix",
    "phoenix_port",
    "phoenix_grpc_port",
    "phoenix_working_dir",
    "phoenix_host_data_root",
    "legacy_phoenix_working_dir",
    "withhold_own_collector_endpoint",
    "autowire_otel_project",
    "mint_embed_token",
    "issue_embed_cookie",
    "verify_embed_cookie",
    "proxy_to_phoenix",
]
