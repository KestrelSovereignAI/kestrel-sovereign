"""
Agent Process Manager - Starts, stops, and monitors agent subprocesses.

The ProcessManager is used by both the CLI (`kestrel start/stop`) and the
host (`host.py` lifespan + API endpoints) to manage agent processes.

Each agent runs as a separate uvicorn process on its own port:
    KESTREL_DB_PATH=agent_data/<agent> PORT=8801 uvicorn kestrel_sovereign.server:app

Note that ``KESTREL_DB_PATH`` scopes an agent only in this separate-process
mode. The in-process host runs every agent in ONE process, so per-agent state
must be bound by parameter there rather than by environment (see #2769).

Remote agents (url-only in config) are ignored — they're not managed by
this host.
"""

import errno
import json
import logging
import math
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Optional

from kestrel_sovereign.a2a.did_registry import (
    A2A_PEER_IDENTITY_DOCUMENTS_ENV,
    A2A_PEER_IDENTITY_DOCUMENTS_FILE_ENV,
    A2A_PEER_IDENTITY_DOCUMENTS_SHA256_ENV,
    A2A_PEER_IDENTITY_ROOTS_ENV,
    A2A_PEER_STABLE_AGENT_ID_FIELD,
    launcher_attested_a2a_verification_document,
    stage_process_a2a_did_registry,
)
from kestrel_sovereign.a2a.transport_auth import (
    A2A_TRANSPORT_ONLY_ENV,
    ensure_a2a_transport_key,
)
from kestrel_sovereign.config import (
    SEMANTIC_CAPABILITIES_CONFIGURED_ENV,
    SEMANTIC_CAPABILITIES_CONFIG_ENV,
    SEMANTIC_INFERENCE_CONFIG_ENV,
    SEMANTIC_MAINTENANCE_CONFIG_ENV,
    SEMANTIC_MAINTENANCE_CONFIGURED_ENV,
)
from kestrel_sovereign.multi_agent.config import (
    MULTI_AGENT_CONFIG_FILENAME,
    LocalAgentConfig,
    MultiAgentConfig,
)

# NOTE: ``IDENTITY_EXPORT_DIR_ENV`` is imported lazily inside ``start_agent``
# (its only use). Pulling it in at module scope would force ``identity``'s
# package ``__init__`` to eager-load the identity exporter → the whole agent
# cognition/LLM stack, so importing this module's lightweight cross-platform
# port/process helpers (e.g. ``find_pids_on_port``, used by phoenix custody
# discovery that must never raise) would transitively depend on that entire
# import graph resolving cleanly. See #2690.

logger = logging.getLogger(__name__)

# Feature discovery, provider catalog loading, and embedding-route validation
# can legitimately take longer than the old 30-second lifecycle window. Keep
# one default for every CLI start/restart/update path; callers may still pass a
# shorter or longer operator-selected timeout explicitly.
DEFAULT_STARTUP_HEALTH_TIMEOUT_SECONDS = 120.0

#: How long uvicorn lets open connections finish after SIGTERM before it
#: cancels them and runs the application's lifespan shutdown. Without a limit
#: uvicorn waits on them for ever, and a loaded console holds an event stream
#: open, so the stop always escalated to SIGKILL and no shutdown work ran:
#: no agent shutdown, Stop receipts, scheduler, host-feature or Phoenix stop
#: (#3781). An integer because that is the type uvicorn's option takes.
SERVER_GRACEFUL_SHUTDOWN_SECONDS = 5

#: The host's whole stop, from SIGTERM to process exit: the one shutdown
#: budget (#4028). ``kestrel terminate`` waits this long before SIGKILL, and
#: the application's lifespan shutdown takes its own deadline for retained
#: remote work from the same number (:data:`HOST_SHUTDOWN_REMOTE_WORK_SECONDS`),
#: so the lifespan returns before the SIGKILL that would cut it off. SIGKILL
#: is left for a process whose local cleanup is wedged. The wait ends as soon
#: as the process exits, so a clean stop costs only the time it takes.
HOST_SHUTDOWN_BUDGET_SECONDS = 60.0

#: The part of the budget retained remote work never gets: uvicorn's graceful
#: window, which runs before the lifespan shutdown starts, and the time the
#: host needs after cancelling that work to finish its local cleanup (storage
#: close), the later shutdown phases and process exit.
HOST_SHUTDOWN_RESERVE_SECONDS = SERVER_GRACEFUL_SHUTDOWN_SECONDS + 10.0

#: How long, from the start of the lifespan shutdown, the host waits for
#: remote work a stopping agent retains (an upload in flight) before it
#: cancels that work and names each cancelled upload.
HOST_SHUTDOWN_REMOTE_WORK_SECONDS = (
    HOST_SHUTDOWN_BUDGET_SECONDS - HOST_SHUTDOWN_RESERVE_SECONDS
)

#: How long a stop waits after SIGTERM before SIGKILL: the host shutdown
#: budget. It covers the graceful window above and then the application's own
#: lifespan shutdown, which stops each agent in turn under its own deadline
#: before host features and Phoenix.
SERVER_TERMINATE_TIMEOUT_SECONDS = HOST_SHUTDOWN_BUDGET_SECONDS

#: How long a stop that had to send SIGKILL waits before it judges whether the
#: process is gone. A server's whole stop therefore lasts at most
#: ``SERVER_TERMINATE_TIMEOUT_SECONDS`` plus this.
SERVER_KILL_GRACE_SECONDS = 0.5

#: A log a detached server writes to is rotated at launch once it reaches this
#: size. The child holds the file for its whole life, so launch is the one
#: point a rotation cannot lose its lines (#3781).
LOG_ROTATION_MAX_BYTES = 64 * 1024 * 1024

#: Rotated generations kept beside a log: ``host.log.1`` is the newest.
LOG_ROTATION_BACKUPS = 5


def server_command(host: str, port: int) -> list[str]:
    """The argv that serves ``kestrel_sovereign.server:app`` on ``host:port``.

    One builder for the fleet host and a standalone agent, so both stop the
    same way: within :data:`SERVER_GRACEFUL_SHUTDOWN_SECONDS` uvicorn stops
    waiting on open connections and runs the application's shutdown.
    """
    return [
        sys.executable, "-m", "uvicorn", "kestrel_sovereign.server:app",
        "--host", host, "--port", str(port),
        "--timeout-graceful-shutdown", str(SERVER_GRACEFUL_SHUTDOWN_SECONDS),
    ]


def rotate_log_file(
    log_file: Path,
    *,
    max_bytes: int = LOG_ROTATION_MAX_BYTES,
    backups: int = LOG_ROTATION_BACKUPS,
) -> bool:
    """Rotate ``log_file`` when it has reached ``max_bytes``; True if it did.

    ``log_file`` becomes ``<name>.1``, each existing ``<name>.N`` moves to
    ``<name>.N+1``, and the generation past ``backups`` is deleted. Call it
    only before a process opens the log: a writer that already holds the file
    keeps writing to the renamed one.
    """
    if backups < 1:
        raise ValueError("a rotated log keeps at least one backup")
    try:
        size = log_file.stat().st_size
    except FileNotFoundError:
        return False
    if size < max_bytes:
        return False

    def generation(n: int) -> Path:
        return log_file.with_name(f"{log_file.name}.{n}")

    generation(backups).unlink(missing_ok=True)
    for n in range(backups - 1, 0, -1):
        if generation(n).exists():
            os.replace(generation(n), generation(n + 1))
    os.replace(log_file, generation(1))
    return True


def _rotate_launch_log(log_file: Path) -> None:
    """Rotate ``log_file`` before a launch opens it; a refusal skips only that.

    Rotation is housekeeping, not part of serving. A log that cannot be moved
    aside (on Windows, a viewer holding it open without delete sharing) is
    appended to as before, and says so, rather than failing the launch.
    """
    try:
        rotate_log_file(log_file)
    except OSError as exc:
        logger.warning(
            "Could not rotate %s before launch; appending to it: %s",
            log_file, exc,
        )


def _open_detached_log(log_file: Path) -> int:
    """Return a child-inheritable append contract, not just a parent CRT flag."""
    if sys.platform != "win32":
        return os.open(log_file, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)

    # Popen duplicates the native Windows handle, not its parent CRT append
    # state. FILE_APPEND_DATA without FILE_WRITE_DATA makes each child write
    # append in the kernel, including independently opened concurrent handles.
    # https://learn.microsoft.com/en-us/windows/win32/fileio/file-access-rights-constants
    import ctypes
    from ctypes import wintypes
    import msvcrt

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateFileW.argtypes = (
        wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID,
        wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE,
    )
    kernel.CreateFileW.restype = wintypes.HANDLE
    kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
    kernel.CloseHandle.restype = wintypes.BOOL
    handle = kernel.CreateFileW(
        os.fspath(log_file),
        0x0004 | 0x00100000,  # FILE_APPEND_DATA | SYNCHRONIZE, never FILE_WRITE_DATA
        0x0001 | 0x0002 | 0x0004,  # share read/write/delete for readers/rotation
        None,  # non-inheritable; Popen duplicates only its explicit stdio handles
        4,  # OPEN_ALWAYS: preserve existing bytes
        0x0080,  # FILE_ATTRIBUTE_NORMAL
        None,
    )
    if handle is None or handle == ctypes.c_void_p(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        fd = msvcrt.open_osfhandle(handle, os.O_WRONLY | os.O_BINARY)
    except BaseException:
        kernel.CloseHandle(handle)
        raise
    # The CRT descriptor now owns the handle; close via os.close from here on.
    try:
        os.set_inheritable(fd, False)
    except BaseException:
        os.close(fd)
        raise
    return fd


#: How far a live process's start time may drift from the recorded one and
#: still be the same process. ``create_time`` is derived from boot time plus
#: the kernel's clock ticks, so a value can wobble in the last decimals across
#: reads; a recycled PID is a whole process launch away, never microseconds.
_PID_START_TIME_TOLERANCE_S = 0.05

#: The largest PID the platform issues: a ``pid_t`` (int32) on POSIX, a DWORD
#: on Windows.
_MAX_PID = 2**32 - 1 if sys.platform == "win32" else 2**31 - 1


def recorded_pid(value: object) -> Optional[int]:
    """``value`` as the PID a record names, or None when it is not one.

    A JSON integer from 1 to the largest PID the platform issues. A bool, a
    float, a string, zero, a negative number or a larger integer is not a
    PID: probing it would ask the process table about a process no record
    could have named, and its absence would prove nothing (#3522).
    """
    if type(value) is int and 0 < value <= _MAX_PID:
        return value
    return None


def recorded_birth_identity(value: object) -> str | None:
    """One canonical kernel-provided unsigned 64-bit lifetime identity."""
    if not isinstance(value, str) or ":" not in value:
        return None
    platform, number = value.split(":", 1)
    if platform not in {"linux", "darwin"} or not number.isascii() or not number.isdecimal():
        return None
    if len(number) > 20 or not 0 <= int(number) < 2**64 or str(int(number)) != number:
        return None
    return value


def recorded_start_time(value: object) -> Optional[float]:
    """``value`` as the start instant a record holds, or None when it is not one.

    A JSON number of seconds since the epoch that is finite and positive. A
    bool, a string, ``NaN``, an infinity (JSON ``Infinity``, or ``1e400``,
    which parses as one), an integer too large for a float, zero or a negative
    number is not: compared with a live process's start time, it would make
    that process look like another one (#3522).
    """
    if type(value) not in (int, float):
        return None
    try:
        start = float(value)
    except OverflowError:
        return None
    if not math.isfinite(start) or start <= 0:
        return None
    return start


#: Test-harness seam (#4605): the test session's own process, as
#: :func:`session_process_marker` writes it. Unset in production, where a
#: signal goes wherever the caller aims it. ``tests/conftest.py`` sets it to
#: the pytest process, and spawned children inherit it, so a stop or orphan
#: reap that a test reaches, in process or through a real ``kestrel`` child,
#: may signal only a process that session started. Orphan reaping finds its
#: targets by port, and a port names whatever listens on it: on a developer
#: machine, the live host on :8888 (#3702, #4605).
TEST_SESSION_PROCESS_ENV = "KESTREL_TEST_SESSION_PROCESS"

#: Audit event (PEP 578) raised on every refusal, so a harness can see one
#: that a broad ``except`` swallowed on its way up.
SIGNAL_REFUSED_AUDIT_EVENT = "kestrel.process.signal_refused"


class SignalOutsideTestSessionError(RuntimeError):
    """A test session tried to signal a process it did not start."""

    def __init__(self, pid: int, reason: str) -> None:
        self.pid = pid
        self.reason = reason
        super().__init__(
            f"refusing to signal PID {pid}: {reason}. {TEST_SESSION_PROCESS_ENV} "
            "is set, so this process runs under a test session, and a test "
            "session may signal only the processes it started. A test reached "
            "a real stop or orphan reap aimed at a process it does not own, "
            "such as a live Kestrel host (#4605)"
        )


def session_process_marker(pid: int, started_at: float) -> str:
    """The :data:`TEST_SESSION_PROCESS_ENV` value naming ``pid``, started at ``started_at``."""
    return f"{pid}@{started_at!r}"


def _parse_session_process_marker(marker: str) -> Optional[tuple[int, float]]:
    """``(pid, started_at)`` from a :func:`session_process_marker` value, or None."""
    pid_text, separator, started_text = marker.partition("@")
    if not separator or not pid_text.isascii() or not pid_text.isdecimal():
        return None
    try:
        started_value = float(started_text)
    except ValueError:
        return None
    pid = recorded_pid(int(pid_text))
    started_at = recorded_start_time(started_value)
    if pid is None or started_at is None:
        return None
    return pid, started_at


def _signal_refusal_reason(pid: int, marker: str) -> Optional[str]:
    """Why the test session ``marker`` names may not signal ``pid``; None if it may.

    It may when ``pid`` descends from the session's process, re-identified by
    its start time so a recycled number cannot stand in for it. Nothing else
    qualifies: not the session's process itself, not its ancestors, and not a
    process whose ancestry cannot be read.
    """
    parsed = _parse_session_process_marker(marker)
    if parsed is None:
        return (
            f"{TEST_SESSION_PROCESS_ENV}={marker!r} does not name a process "
            "as <pid>@<start time>"
        )
    session_pid, session_started_at = parsed
    try:
        import psutil
    except ImportError:
        return "psutil is not installed, so the process's ancestry is unknown"
    try:
        process = psutil.Process(pid)
        ancestors = process.parents()
    except psutil.NoSuchProcess:
        # Nothing is there to signal: the signal itself reports that, and a
        # caller asking about a process that has just exited is not an error.
        return None
    except psutil.Error as exc:
        return f"its ancestry cannot be read ({type(exc).__name__})"
    for ancestor in ancestors:
        if ancestor.pid != session_pid:
            continue
        try:
            started_at = ancestor.create_time()
        except psutil.Error as exc:
            return (
                f"its ancestor PID {session_pid} cannot be identified "
                f"({type(exc).__name__})"
            )
        if abs(started_at - session_started_at) <= _PID_START_TIME_TOLERANCE_S:
            return None
        return (
            f"its ancestor PID {session_pid} is not the test session's process "
            f"(started {started_at!r}, the session's started "
            f"{session_started_at!r})"
        )
    try:
        name = process.name()
    except psutil.Error:
        name = "name unreadable"
    return (
        f"it ({name}) does not descend from the test session's process, "
        f"PID {session_pid}"
    )


def refuse_signal_outside_test_session(pid: int) -> None:
    """Raise unless this process may signal ``pid``.

    A no-op in production, where :data:`TEST_SESSION_PROCESS_ENV` is unset.
    Under a test session only a descendant of the session's process may be
    signalled. A process the session started whose parent then exited has
    been adopted by init and no longer descends from it, so it is refused
    too: the test fails, which costs less than a guess.

    Raises:
        SignalOutsideTestSessionError: The variable is set and ``pid`` is
            not a process its session started. The refusal is also raised
            as :data:`SIGNAL_REFUSED_AUDIT_EVENT`.
    """
    marker = os.environ.get(TEST_SESSION_PROCESS_ENV)
    if marker is None:
        return
    reason = _signal_refusal_reason(pid, marker)
    if reason is None:
        return
    sys.audit(SIGNAL_REFUSED_AUDIT_EVENT, pid, reason)
    raise SignalOutsideTestSessionError(pid, reason)


class PidStatus(str, Enum):
    """What a PID file establishes about the process it names.

    Four outcomes, because the questions "is anything there?" and "is it
    OURS?" have different answers and a nullable integer can carry neither
    (#2995).
    """

    #: No PID file. Nothing was started, or a stop cleared it.
    ABSENT = "absent"
    #: The recorded process is running and is the one that was recorded.
    LIVE = "live"
    #: Nothing runs under that number, or something else does now.
    STALE = "stale"
    #: Something runs under that number but nothing proves whose it is —
    #: a file written before this format. Never treated as LIVE.
    UNDECIDABLE = "undecidable"
    #: The file cannot be read, or does not contain a PID and start time it
    #: could have been written with. Distinct from UNDECIDABLE, which names a
    #: PID that IS running: this establishes no process whatsoever, so calling
    #: it running would be an invention, and calling it stale a guess.
    UNREADABLE = "unreadable"


@dataclass(frozen=True)
class PidRecord:
    """The outcome of a verified PID-file read, and why."""

    status: PidStatus
    pid: Optional[int]
    root: Optional[str]
    port: Optional[int]
    detail: str
    #: The start instant recorded in the FILE, not one looked up later. A
    #: second lookup would re-read whatever holds the number now, so a PID
    #: reused between the read and the kill would be validated against
    #: itself — defeating the check it was meant to satisfy.
    started_at: Optional[float] = None

    @property
    def is_running(self) -> bool:
        """Whether something is running that this file may be signalling.

        UNDECIDABLE counts: a legacy file names a PID that IS running, and
        calling that "not running" would have a guard wave through a live
        agent. It is the *identity* that is unproven, not the existence.
        """
        return self.status in (PidStatus.LIVE, PidStatus.UNDECIDABLE)

    @property
    def needs_cleanup(self) -> bool:
        """Whether this record is known to name nothing worth keeping.

        Only STALE qualifies. UNREADABLE is not cleanup-worthy on its own —
        the file may be unreadable for a reason that has nothing to do with
        the process it names, and deleting it would destroy the only record
        of a host that might still be running.
        """
        return self.status is PidStatus.STALE


@dataclass
class AgentProcess:
    """State for a single managed agent process."""

    name: str
    port: int
    data_dir: Path  # Resolved absolute path
    pid: Optional[int] = None
    pid_file: Optional[Path] = None
    log_file: Optional[Path] = None
    #: The start instant recorded for ``pid``, carried so a stop can prove the
    #: process it is about to signal is still the one registered. Without it
    #: the agent paths signalled whatever held the number, while the host path
    #: was already protected (#2995).
    started_at: Optional[float] = None
    #: Why the last stop left ``pid`` running, phrased to follow the PID:
    #: "is still running after SIGKILL", or "could not be signalled and is
    #: still running" when the stop signal never reached it. None once a stop
    #: succeeds.
    stop_failure: Optional[str] = None


class ProcessManager:
    """Manages agent subprocesses for a Kestrel Host.

    Usage:
        pm = ProcessManager(project_dir=Path("/path/to/kestrel"))
        pm.start_all(multi_agent_config)
        ...
        pm.terminate_all()
    """

    def __init__(self, project_dir: Path):
        self.project_dir = project_dir.resolve()
        self._agents: dict[str, AgentProcess] = {}

    @property
    def agents(self) -> dict[str, AgentProcess]:
        """Registered agent processes (keyed by name)."""
        return dict(self._agents)

    # ------------------------------------------------------------------
    # Low-level helpers (static so CLI can use them without a PM instance)
    # ------------------------------------------------------------------

    @staticmethod
    def is_port_in_use(port: int, host: str = "0.0.0.0") -> bool:
        """Whether a server of ours could NOT bind ``host:port`` right now.

        Every caller is asking one operational question — can the server take
        this address — so the probe performs the same bind the server will,
        under the same options, at the same address.

        Not ``connect_ex``, which asks "is something accepting connections"
        and is wrong in the direction that matters: a listener whose accept
        backlog is full REFUSES new connections while still owning the port.
        Measured — such a listener probes True, then False after a single
        unaccepted connection, while ``bind`` keeps reporting it taken.

        ``SO_REUSEADDR`` is set on POSIX because uvicorn's asyncio server sets
        it there (verified on the live loop), and without it a port left in
        ``TIME_WAIT`` by a clean shutdown reads as occupied. Kestrel would
        then stop the service and refuse to start it again — `restart` and
        `update` both abort on a failed stop — over a port uvicorn could have
        bound immediately. Measured: TIME_WAIT binds fine with the option, and
        a live listener still fails with ``EADDRINUSE``, so nothing is lost.

        It is deliberately NOT set on Windows, where asyncio does not enable
        it either and Winsock's version is far more permissive: there it lets
        a socket bind a port a live listener already holds, which would invert
        this answer and let a stop report success over a running server. The
        option is matched to the platform because the point is to mirror the
        server, not to apply a flag.

        ``host`` must be the address the server is configured to bind, and the
        address family is resolved from it rather than assumed. Measured both
        ways on IPv4: a listener on ``0.0.0.0`` is invisible to a probe of
        ``127.0.0.1``, and one on ``127.0.0.1`` is invisible to a probe of
        ``0.0.0.0``. Forcing ``AF_INET`` had the same effect on a configured
        IPv6 bind such as ``::1`` — the bind raised and a free port read as
        held, breaking start, stop and restart for a configuration uvicorn
        serves happily.
        """
        try:
            candidates = socket.getaddrinfo(
                host or None,
                port,
                type=socket.SOCK_STREAM,
                flags=socket.AI_PASSIVE,
            )
        except socket.gaierror:
            # An address that does not resolve is a configuration fault, not
            # an occupied port. Claiming occupancy here would wedge `stop`
            # into permanent failure over a typo; the bind error surfaces at
            # `start`, where it names the address and is actionable.
            return False

        for family, socktype, proto, _canonname, sockaddr in candidates:
            with socket.socket(family, socktype, proto) as s:
                if sys.platform != "win32":
                    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                if family == socket.AF_INET6:
                    # asyncio sets this before uvicorn binds. Linux defaults an
                    # AF_INET6 socket to dual-stack, so without it a probe of
                    # ``::`` collides with any unrelated IPv4 listener on the
                    # same number and reports a free IPv6 address as occupied.
                    try:
                        s.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 1)
                    except OSError:
                        pass
                try:
                    s.bind(sockaddr)
                except OSError as exc:
                    if exc.errno == errno.EADDRINUSE:
                        return True
                    # Anything else is not occupancy. asyncio's create_server
                    # skips candidates it cannot use (EADDRNOTAVAIL for a
                    # family the host lacks) and binds the rest, so treating
                    # them as "taken" would reject a start uvicorn would have
                    # completed. A genuine misconfiguration still surfaces at
                    # bind time, where it names the address.
                    continue
        return False

    @staticmethod
    def find_pids_on_port(port: int) -> list[int]:
        """Return PIDs of processes currently listening on `port`.

        Used by `kestrel terminate` to reap orphans — servers whose PID file was
        lost or never written, which would otherwise block a subsequent start.
        Returns an empty list on any failure (tool missing, parse error).
        """
        try:
            import psutil
            pids: set[int] = set()
            for c in psutil.net_connections(kind="inet"):
                if (
                    c.status == psutil.CONN_LISTEN
                    and c.laddr
                    and c.laddr.port == port
                    and c.pid is not None
                ):
                    pids.add(c.pid)
            return sorted(pids)
        except (ImportError, Exception):
            pass

        if sys.platform == "win32":
            try:
                out = subprocess.run(
                    ["netstat", "-ano", "-p", "TCP"],
                    capture_output=True, text=True, timeout=5,
                )
                pids: set[int] = set()
                for line in out.stdout.splitlines():
                    parts = line.split()
                    if len(parts) >= 5 and parts[-1].isdigit() and f":{port}" in parts[1] and parts[3].upper() == "LISTENING":
                        pids.add(int(parts[-1]))
                return sorted(pids)
            except (subprocess.TimeoutExpired, FileNotFoundError, OSError):
                return []
        try:
            out = subprocess.run(
                ["lsof", "-iTCP:%d" % port, "-sTCP:LISTEN", "-t", "-Pn"],
                capture_output=True, text=True, timeout=5,
            )
            return sorted({int(p) for p in out.stdout.split() if p.isdigit()})
        except (subprocess.TimeoutExpired, FileNotFoundError, OSError):
            return []

    @staticmethod
    def is_process_running(pid: int) -> bool:
        """Check if a process with the given PID is alive and can still run.

        A zombie is excluded. It has already exited, holds no port and can
        never run again, but ``os.kill(pid, 0)`` succeeds for it — so treating
        PID existence as liveness makes a completed stop look like a failure
        for as long as nobody reaps the child. ``_reap_if_child`` handles the
        children this process parented; this covers the ones it did not, such
        as a container PID 1 that does not reap.
        """
        try:
            import psutil

            try:
                if psutil.Process(pid).status() == psutil.STATUS_ZOMBIE:
                    return False
                # It exists and can still run. Answer here rather than falling
                # through: the syscall probe below cannot see a process owned
                # by another user — ``os.kill`` raises PermissionError for it,
                # which read as "not running". Measured: launchd (PID 1) was
                # reported dead (#2995).
                return True
            except psutil.NoSuchProcess:
                return False
            except psutil.AccessDenied:
                # Visible but not inspectable: it exists, which is the only
                # claim being made here.
                return True
        except ImportError:
            pass  # Fall through to the syscall probe below.

        if sys.platform == "win32":
            try:
                import ctypes
                kernel32 = ctypes.windll.kernel32
                handle = kernel32.OpenProcess(0x1000, False, pid)
                if handle:
                    kernel32.CloseHandle(handle)
                    return True
                return False
            except Exception:
                return False
        else:
            try:
                os.kill(pid, 0)
                return True
            except OSError:
                return False

    @staticmethod
    def process_birth_identity(pid: int) -> str:
        """Read the original kernel birth identity without an epoch conversion.

        Linux stat field 22 is raw boot-relative ticks; Darwin's unique process
        identifier is allocated by the kernel for that process's lifetime.
        Neither depends on wall-clock changes. Missing or opaque data raises;
        callers must distinguish that from a kernel-confirmed absent PID.
        """
        if recorded_pid(pid) is None:
            raise ValueError("Process birth identity requires a positive PID")
        if sys.platform.startswith("linux"):
            if os.readlink("/proc/self") != str(os.getpid()):
                raise OSError(errno.EXDEV, "procfs does not expose this PID namespace")
            raw = Path(f"/proc/{pid}/stat").read_bytes()
            if not raw.startswith(str(pid).encode("ascii") + b" (") or b")" not in raw:
                raise OSError(errno.EIO, "Kernel process stat has no original PID boundary")
            fields = raw.rsplit(b")", 1)[1].split()
            if len(fields) <= 19 or not fields[19].isdigit():
                raise OSError(errno.EIO, "Kernel process stat has no birth identity")
            value = f"linux:{int(fields[19])}"
        elif sys.platform == "darwin":
            import ctypes

            class UniqueProcessInfo(ctypes.Structure):
                # proc_uniqidentifierinfo, XNU proc_info_private.h (API size 56).
                _fields_ = [
                    ("executable_uuid", ctypes.c_ubyte * 16),
                    ("unique_id", ctypes.c_uint64),
                    ("parent_unique_id", ctypes.c_uint64),
                    ("pid_version", ctypes.c_int32),
                    ("parent_pid_version", ctypes.c_int32),
                    ("reserved_a", ctypes.c_uint64),
                    ("reserved_b", ctypes.c_uint64),
                ]

            read = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True).proc_pidinfo
            read.argtypes = (ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_int)
            read.restype = ctypes.c_int
            info = UniqueProcessInfo()
            # PROC_PIDUNIQIDENTIFIERINFO. Executable UUID and PID version may
            # change at exec; only the kernel's process lifetime ID is used.
            if read(pid, 17, 0, ctypes.byref(info), ctypes.sizeof(info)) != ctypes.sizeof(info):
                code = ctypes.get_errno() or errno.EIO
                raise OSError(code, os.strerror(code))
            value = f"darwin:{info.unique_id}"
        else:
            raise OSError(errno.ENOTSUP, "Kernel process birth identity is unavailable")
        if recorded_birth_identity(value) is None:
            raise OSError(errno.EIO, "Kernel process birth identity is invalid")
        return value

    @staticmethod
    def process_start_time(pid: int) -> Optional[float]:
        """When `pid` started, or None if that cannot be established.

        This is what makes PID reuse detectable at all: a recycled number
        belongs to a process that started LATER than the file naming it, and
        no amount of matching on command line can see that — two Kestrel
        checkouts on one machine are identical by argv, which is the normal
        development shape here.

        ``psutil.create_time()`` rather than ``ps -o lstart=``: it is a core
        dependency, needs no subprocess, reads processes owned by other users,
        and carries sub-second precision. ``lstart`` resolves to one second,
        which blurs exactly the case that matters — a PID recycled moments
        after its file was written.
        """
        return ProcessManager._probe_process(pid)[1]

    @staticmethod
    def _probe_process(pid: int) -> tuple[Optional[bool], Optional[float]]:
        """``(exists, started_at)`` for `pid`, keeping "gone" and "opaque" apart.

        Collapsing them is a fail-open bug: a process owned by another
        account, or any process under a Linux ``hidepid`` mount, raises
        ``AccessDenied`` — and reading that as "no such process" would have
        the record call a live host STALE, after which start clears its
        record, status shows it offline, and the encryption backfill happily
        mutates the database it is serving.

        ``exists`` is None when the answer is unknowable, True when the
        process is there, False when it is not.
        """
        try:
            import psutil
        except ImportError:
            return (None, None)
        try:
            process = psutil.Process(pid)
            create_time = process.create_time()
            # A zombie still has a create time, but it has already exited and
            # can never run again. Calling it present would classify the
            # record LIVE while ``is_process_running`` calls the same PID
            # stopped — and status and the guard trust the record, so an
            # exited agent would appear online and block maintenance until
            # someone reaped it.
            if process.status() == psutil.STATUS_ZOMBIE:
                return (False, None)
            return (True, create_time)
        except psutil.NoSuchProcess:
            return (False, None)
        except psutil.AccessDenied:
            # It is there; what it is cannot be established from here.
            return (True, None)
        except Exception:
            return (None, None)

    @staticmethod
    def read_pid_record(pid_file: Path) -> "PidRecord":
        """Read a PID file and say what it actually establishes.

        Four outcomes, not one nullable integer. Collapsing them is what let
        the same ``None`` mean "no agent here", "the file is unreadable" and
        "that process is long gone", so callers could not tell a stopped agent
        from an unanswerable question (#2995).
        """
        if not pid_file.exists():
            return PidRecord(PidStatus.ABSENT, None, None, None,
                             f"no PID file at {pid_file}")
        try:
            raw = pid_file.read_text().strip()
        except (OSError, UnicodeDecodeError) as exc:
            return PidRecord(PidStatus.UNREADABLE, None, None, None,
                             f"cannot read {pid_file}: {exc}")
        if not raw:
            return PidRecord(PidStatus.UNREADABLE, None, None, None,
                             f"{pid_file} is empty")

        recorded_start: Optional[float] = None
        root: Optional[str] = None
        port: Optional[int] = None
        try:
            payload = json.loads(raw)
        except ValueError:
            payload = None

        if isinstance(payload, dict):
            parsed_pid = recorded_pid(payload.get("pid"))
            if parsed_pid is None:
                return PidRecord(PidStatus.UNREADABLE, None, None, None,
                                 f"{pid_file} has no usable pid")
            pid = parsed_pid
            # ``write_pid`` omits ``started_at`` when it cannot be read, so its
            # absence is a record without an identity, as a legacy file is. A
            # value that is not a start time, ``null`` included, is a damaged
            # record: it proves neither that the process is the one recorded
            # nor that it is not.
            if "started_at" in payload:
                recorded_start = recorded_start_time(payload["started_at"])
                if recorded_start is None:
                    return PidRecord(
                        PidStatus.UNREADABLE, None, None, None,
                        f"{pid_file} records a started_at that is not a "
                        "finite, positive time",
                    )
            root = payload.get("root") if isinstance(payload.get("root"), str) else None
            raw_port = payload.get("port")
            port = int(raw_port) if isinstance(raw_port, int) else None
        else:
            # A bare integer, written by a version before this format. The
            # number is real; the identity behind it is simply not recorded.
            try:
                parsed_pid = recorded_pid(int(raw))
            except ValueError:
                parsed_pid = None
            if parsed_pid is None:
                return PidRecord(PidStatus.UNREADABLE, None, None, None,
                                 f"{pid_file} is neither JSON nor a PID")
            pid = parsed_pid

        status, detail = ProcessManager.identify_recorded_process(
            pid, recorded_start, pid_file.name
        )
        return PidRecord(status, pid, root, port, detail, started_at=recorded_start)

    @staticmethod
    def identify_recorded_process(
        pid: int, recorded_start: Optional[float], source: str, *,
        recorded_birth: str | None = None, require_birth: bool = False,
    ) -> tuple[PidStatus, str]:
        """Whether the process running as ``pid`` here is the one a record names.

        ``pid`` and ``recorded_start`` are what :func:`recorded_pid` and
        :func:`recorded_start_time` accepted from the record named ``source``;
        ``recorded_start`` is None when the record holds no start instant.

        STALE only on proof: nothing runs as ``pid``, or what does started at
        another instant than the one recorded. LIVE when it started at that
        instant. UNDECIDABLE otherwise: something runs as ``pid`` and nothing
        proves whose it is, or the process table cannot be read from here.
        """
        if require_birth:
            if recorded_birth_identity(recorded_birth) is None:
                return PidStatus.UNDECIDABLE, f"{source} has no original kernel birth identity"
            try:
                actual_birth = ProcessManager.process_birth_identity(pid)
            except (OSError, ValueError):
                try:
                    os.kill(pid, 0)
                except ProcessLookupError:
                    return PidStatus.STALE, f"kernel confirms no process is running as PID {pid}"
                except OSError:
                    pass
                return PidStatus.UNDECIDABLE, f"PID {pid} kernel birth identity cannot be established"
            if actual_birth == recorded_birth:
                return PidStatus.LIVE, f"PID {pid} retains its original kernel birth identity"
            return PidStatus.STALE, f"PID {pid} belongs to another kernel process lifetime"
        exists, live_start = ProcessManager._probe_process(pid)
        if exists is False:
            # Nothing is running under that number. Whether it once was is not
            # a question this can answer, and does not need to be: there is
            # nothing there to signal or to call running.
            return PidStatus.STALE, f"no process is running as PID {pid}"

        if live_start is None:
            # Either something is there but opaque to us (another account, or
            # hidepid), or psutil could not answer at all. Both are
            # undecidable, and undecidable counts as running — a guard that
            # waves through a database another process may be holding costs
            # more than a refusal the operator can clear.
            return (
                PidStatus.UNDECIDABLE,
                f"PID {pid} exists but its identity cannot be established "
                f"from this process ({'access denied' if exists else 'no probe available'})",
            )

        if recorded_start is None:
            # Legacy file: something IS running as that PID, but nothing
            # recorded says it is ours. Deliberately not called live — the
            # whole point is that a bare integer cannot make that claim.
            return (
                PidStatus.UNDECIDABLE,
                f"PID {pid} is running, but {source} records no instance "
                "identity to check it against (written before #2995)",
            )

        # Same number AND same start instant: it is the process that was
        # recorded. A recycled PID necessarily started later.
        if abs(live_start - recorded_start) <= _PID_START_TIME_TOLERANCE_S:
            return PidStatus.LIVE, f"PID {pid} is the process recorded here"
        return (
            PidStatus.STALE,
            f"PID {pid} belongs to a different process than the one recorded "
            f"(started {live_start:.3f}, {source} says {recorded_start:.3f})",
        )

    @staticmethod
    def read_pid(pid_file: Path) -> Optional[int]:
        """A PID a caller may act on, or None.

        Returns the number only when it still names something: a PID proven to
        belong to another process is withheld, because every caller of this
        went on to probe or signal it. Undecidable legacy files still return
        the PID — refusing there would strand hosts written by an older
        version — so callers that must not signal blind take the record.
        """
        record = ProcessManager.read_pid_record(pid_file)
        if record.status in (PidStatus.LIVE, PidStatus.UNDECIDABLE):
            return record.pid
        return None

    @staticmethod
    def write_pid(
        pid_file: Path,
        pid: int,
        *,
        root: Optional[Path | str] = None,
        port: Optional[int] = None,
    ) -> None:
        """Record a PID together with enough identity to verify it later.

        ``started_at`` is the load-bearing field. ``root`` distinguishes two
        Kestrel checkouts on one machine, and ``port`` records what the
        instance was serving, so a reader can say which instance it found and
        not merely that a number was once written down.
        """
        pid_file.parent.mkdir(parents=True, exist_ok=True)
        payload: dict = {"pid": pid}
        started_at = ProcessManager.process_start_time(pid)
        if started_at is not None:
            payload["started_at"] = started_at
        if root is not None:
            payload["root"] = str(root)
        if port is not None:
            payload["port"] = int(port)
        pid_file.write_text(json.dumps(payload))

    @staticmethod
    def clear_pid(pid_file: Path) -> None:
        """Remove PID file."""
        pid_file.unlink(missing_ok=True)

    @staticmethod
    def agent_pid_file(agent_dir: Path) -> Path:
        """PID file path for an agent process."""
        return agent_dir / "agent.pid"

    @staticmethod
    def agent_log_file(agent_dir: Path) -> Path:
        """Log file path for an agent process."""
        return agent_dir / "agent.log"

    @staticmethod
    def kill_process(
        pid: int,
        force: bool = False,
        *,
        started_at: Optional[float] = None,
    ) -> bool:
        """Send a signal to a process. Returns True if the signal was sent.

        ``started_at`` is the start instant this PID is expected to have. When
        given, the process is re-identified immediately before signalling and
        the signal is withheld if it does not match. Without it this signals
        whatever now holds the number — which after an OOM, a ``kill -9`` or a
        reboot may be an unrelated process that inherited it (#2987).

        Checked here rather than only at the call site because the gap between
        reading a PID file and signalling is precisely where the number can
        change hands.

        Raises:
            SignalOutsideTestSessionError: Under a test session, ``pid`` is
                not a process that session started
                (:func:`refuse_signal_outside_test_session`).
        """
        if started_at is not None:
            live_start = ProcessManager.process_start_time(pid)
            if live_start is None:
                logger.debug("PID %s is gone; nothing to signal", pid)
                return False
            if abs(live_start - started_at) > _PID_START_TIME_TOLERANCE_S:
                logger.error(
                    "Refusing to signal PID %s: it belongs to a different "
                    "process than the one recorded (started %.3f, expected "
                    "%.3f). The recorded process has exited and its number "
                    "was reused.",
                    pid, live_start, started_at,
                )
                return False
        # Here rather than at each caller: an orphan reap aims this at
        # whatever holds a port, and under a test session that can be the
        # operator's live host (#4605).
        refuse_signal_outside_test_session(pid)
        try:
            if sys.platform == "win32":
                subprocess.run(
                    ["taskkill", "/F", "/PID", str(pid)],
                    capture_output=True,
                    check=True,
                )
            else:
                sig = signal.SIGKILL if force else signal.SIGTERM
                os.kill(pid, sig)
            return True
        except (OSError, subprocess.CalledProcessError):
            return False

    @staticmethod
    def wait_for_health(
        port: int,
        timeout: float = DEFAULT_STARTUP_HEALTH_TIMEOUT_SECONDS,
    ) -> bool:
        """Wait for a server's /health endpoint to respond 200."""
        import urllib.request
        import urllib.error

        url = f"http://localhost:{port}/health"
        start = time.time()

        while time.time() - start < timeout:
            try:
                with urllib.request.urlopen(url, timeout=2) as resp:
                    if resp.status == 200:
                        return True
            except (urllib.error.URLError, urllib.error.HTTPError,
                    TimeoutError, OSError):
                pass
            time.sleep(0.5)

        return False

    # ------------------------------------------------------------------
    # Process spawning
    # ------------------------------------------------------------------

    def _load_env(self) -> dict:
        """Load .env file into an env dict copy.

        The body moved to ``paths.spawned_agent_env`` so ``kestrel doctor`` can
        ask this launcher which database a spawned agent will open instead of
        reimplementing the precedence and quietly disagreeing with it (#2892).
        """
        from kestrel_sovereign.paths import spawned_agent_env

        return spawned_agent_env(self.project_dir)

    def _spawn_detached(
        self,
        cmd: list[str],
        env: dict,
        log_file: Path,
        pid_file: Path,
        port: Optional[int] = None,
    ) -> int:
        """Spawn a process whose stdout/stderr go DIRECTLY to ``log_file``
        via inherited file descriptors. No pump thread.

        Use this when the parent (the launcher, e.g. ``kestrel start``)
        EXITS immediately after spawning — the in-process host pattern
        for local dev. The pipe+pump model in ``_spawn`` requires the
        parent to keep running so its daemon pump thread can survive;
        when the launcher exits, that thread dies and the child's
        future stdout writes hit a closed pipe → EPIPE → silently
        swallowed. Runtime log lines (INFO from request handlers,
        ERROR + traceback from exception paths) get LOST.

        With direct fd redirection, the kernel writes the child's
        stdout/stderr straight to ``log_file``. The parent's file
        handle gets closed once Popen has duped it into the child;
        when the parent exits, the child's inherited fd remains valid
        and writes continue without interruption.

        Forces ``PYTHONUNBUFFERED=1`` (see ``_spawn`` for the
        block-buffering rationale).
        """
        log_file.parent.mkdir(parents=True, exist_ok=True)
        _rotate_launch_log(log_file)
        child_env = dict(env)
        child_env.setdefault("PYTHONUNBUFFERED", "1")

        # Open the file with the OS-level append + create flags so two
        # spawns can't truncate each other and the file exists before
        # we hand the fd to the child. ``buffering=0`` because we hand
        # the raw fd to Popen — Python's own buffering layer doesn't
        # matter here.
        log_fd = _open_detached_log(log_file)
        try:
            kwargs = dict(
                cwd=self.project_dir,
                env=child_env,
                stdout=log_fd,
                stderr=subprocess.STDOUT,
                close_fds=True,
            )
            if sys.platform == "win32":
                kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
            else:
                kwargs["start_new_session"] = True
            process = subprocess.Popen(cmd, **kwargs)
        finally:
            # Popen has duped our fd into the child's stdout; close
            # our reference so the parent can exit cleanly. The child's
            # inherited copy is what keeps writes flowing.
            os.close(log_fd)

        self.write_pid(pid_file, process.pid, root=self.project_dir, port=port)
        return process.pid

    def _spawn(
        self,
        cmd: list[str],
        env: dict,
        log_file: Path,
        pid_file: Path,
        agent_name: Optional[str] = None,
        port: Optional[int] = None,
    ) -> int:
        """Spawn a background process. Returns PID.

        Subprocess stdout + stderr are tee'd to two destinations by a
        background daemon thread:
          1. ``log_file`` on disk (preserves the per-agent debug log inside
             the container — same behavior as before).
          2. The parent process's stdout, prefixed with ``[agent:<name>] ``.
             This is what Cloud Run / Cloud Logging captures, so
             ``logger.info`` calls inside agents become visible alongside
             host logs. See issue #812.

        The daemon thread exits naturally when the subprocess closes its
        stdout (i.e. on exit). It uses ``daemon=True`` so a stuck pump can
        never block the host from shutting down.
        """
        log_file.parent.mkdir(parents=True, exist_ok=True)
        _rotate_launch_log(log_file)
        # Force unbuffered stdout in the CHILD process so the pump sees
        # runtime log lines (single-line WARNINGs, exception tracebacks)
        # immediately. Without this, Python detects its stdout isn't a
        # TTY and switches to BLOCK-buffered mode (~4 KiB), which means
        # sparse runtime INFO/WARNING/ERROR lines sit in the child's
        # libc buffer until either the buffer fills or the child exits.
        # On a long-running uvicorn host that bufsize is never met, so
        # host.log appears to "stop" after the chatty startup phase
        # fills the buffer and runtime errors silently vanish. The
        # parent's pump already has ``bufsize=1`` for line-buffered
        # reads on its side — that handles the pipe READ; this env var
        # handles the WRITE.
        child_env = dict(env)
        child_env.setdefault("PYTHONUNBUFFERED", "1")
        kwargs = dict(
            cwd=self.project_dir,
            env=child_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,  # line-buffered (text mode)
        )
        if sys.platform == "win32":
            kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
        else:
            kwargs["start_new_session"] = True
        process = subprocess.Popen(cmd, **kwargs)

        # Tee the pipe to file + parent stdout in a daemon thread.
        prefix = f"[agent:{agent_name}] " if agent_name else "[agent] "
        thread = threading.Thread(
            target=self._pump_stdout,
            args=(process, log_file, prefix),
            daemon=True,
            name=f"stdout-pump-{agent_name or process.pid}",
        )
        thread.start()

        self.write_pid(pid_file, process.pid, root=self.project_dir, port=port)
        return process.pid

    @staticmethod
    def _pump_stdout(
        process: "subprocess.Popen[str]",
        log_file: Path,
        prefix: str,
    ) -> None:
        """Tee ``process.stdout`` to ``log_file`` and the parent's stdout.

        Runs on its own daemon thread until the subprocess closes its pipe.
        Catches and logs any exception so a misbehaving agent's output can
        never crash the pump (which would silently break logging on disk
        going forward).

        Per-line failures on either sink are caught so one broken sink
        (e.g. disk full) cannot starve the other. Each sink emits a single
        warning the first time it fails, then stays silent — otherwise a
        persistent failure would either spam the log or vanish entirely.
        """
        tag = prefix.strip()
        log_warned = False
        stdout_warned = False
        try:
            with open(log_file, "a", encoding="utf-8") as log:
                assert process.stdout is not None  # text=True + PIPE ⇒ TextIO
                for line in process.stdout:
                    try:
                        log.write(line)
                        log.flush()
                    except Exception as exc:
                        if not log_warned:
                            logger.warning(
                                "stdout pump %s: file sink failed (suppressing further warnings): %s",
                                tag, exc,
                            )
                            log_warned = True
                    try:
                        sys.stdout.write(prefix + line)
                        sys.stdout.flush()
                    except Exception as exc:
                        if not stdout_warned:
                            logger.warning(
                                "stdout pump %s: parent stdout sink failed (suppressing further warnings): %s",
                                tag, exc,
                            )
                            stdout_warned = True
        except Exception as exc:
            logger.warning("stdout pump for %s ended unexpectedly: %s", tag, exc)

    # ------------------------------------------------------------------
    # Agent start / stop
    # ------------------------------------------------------------------

    def start_agent(
        self,
        name: str,
        config: LocalAgentConfig,
        host_bind: str = "0.0.0.0",
        host_port: int = 8888,
        standalone: bool = False,
        *,
        roster: Optional[MultiAgentConfig] = None,
        detach_output: bool = False,
    ) -> AgentProcess:
        """Start a single agent process.

        Args:
            name: Agent name (from multi_agent config).
            config: The agent's LocalAgentConfig.
            host_bind: Interface to bind to.
            host_port: Host port (for inter-agent communication).
            standalone: If True, agent serves its own UI (solo mode).
            roster: Active launcher configuration. Bulk starts pass their
                exact in-memory roster so trust construction cannot reload a
                different project file.
            detach_output: Route output directly to the agent log for a
                fire-and-exit launcher. Persistent supervisors retain the
                default log-and-host-stdout pump.

        Returns:
            AgentProcess with pid set on success.

        Raises:
            RuntimeError: If agent can't be started (port in use, already
                          running, validation error).
        """
        resolved_dir = config.resolve_data_dir(self.project_dir)
        identity_export_dir = config.resolve_effective_identity_export_dir(
            self.project_dir
        )
        pid_file = self.agent_pid_file(resolved_dir)
        log_file = self.agent_log_file(resolved_dir)

        # Already running?
        existing = self.read_pid_record(pid_file)
        if existing.is_running:
            ap = AgentProcess(
                name=name,
                port=config.port,
                data_dir=resolved_dir,
                pid=existing.pid,
                pid_file=pid_file,
                log_file=log_file,
                started_at=existing.started_at,
            )
            self._agents[name] = ap
            return ap

        # Keyed on the status rather than on a returned PID: ``read_pid``
        # withholds a stale number by design, so a truthiness test silently
        # stopped clearing the records that most need it (#2995).
        if existing.needs_cleanup:
            self.clear_pid(pid_file)

        # Port check
        if self.is_port_in_use(config.port, host_bind):
            raise RuntimeError(
                f"Agent '{name}': port {config.port} already in use"
            )

        # Runtime validation
        errors = config.validate_runtime(base_dir=self.project_dir)
        if errors:
            raise RuntimeError(
                f"Agent '{name}' validation failed: {errors[0]}"
            )

        # Imported lazily (not at module scope) so the lightweight port/process
        # helpers stay importable without the agent stack — see the module-top
        # note and #2690.
        from kestrel_sovereign.identity.protected_export import (
            IDENTITY_EXPORT_DIR_ENV,
        )

        # Build env
        env = self._load_env()
        from kestrel_sovereign.auth import ASK_API_KEY_ENV, normalize_api_key

        if (
            not standalone
            and normalize_api_key(env.get("KESTREL_API_KEY")) is not None
        ):
            # A same-UID child can read the launcher's project files and, on
            # some platforms, inspect sibling process state. Blanking its
            # inherited variable is therefore not credential isolation. The
            # normal fleet path is the in-process host; a separate-process
            # supervisor must establish an OS/container boundary before it can
            # safely coexist with a sovereign bearer credential.
            raise RuntimeError(
                "Managed subprocess launch refused because this launcher has "
                "a co-resident sovereign credential but cannot attest OS-level "
                "isolation; use the default in-process fleet host or an "
                "isolated deployment"
            )
        # Which constitution governs this agent (#2553). The in-process host
        # passes the per-agent descriptor to ``KestrelAgent``; a child process
        # starts with multi_agent.toml loading disabled, so the environment is
        # its only channel. Resolve the per-agent setting against the launch
        # environment under the same conflict rules, before any side effect,
        # and hand the child exactly one answer. Without this the child audits
        # the packaged constitution while doctor and reanchor resolve the
        # descriptor's source.
        from kestrel_sovereign.constitution.source_descriptor import (
            ConstitutionSourceError,
            pin_source_descriptor_launch_env,
        )

        try:
            pin_source_descriptor_launch_env(
                env, explicit_path=config.constitution_source_descriptor
            )
        except ConstitutionSourceError as exc:
            raise RuntimeError(
                f"Agent '{name}': governing constitution source cannot be "
                f"resolved: {exc}"
            ) from exc
        # Automatic peers receive a transport-only credential, never the
        # sovereign operator key. The selected key is shared by this host's
        # child processes and is route-scoped again by server auth.
        ensure_a2a_transport_key(env, project_root=self.project_dir)
        env[A2A_TRANSPORT_ONLY_ENV] = "false" if standalone else "true"
        if not standalone:
            # A host-managed peer must not inherit sovereign authority. The
            # child's server imports ``.env`` with override=False, so keep an
            # explicit blank sentinel after collision validation rather than
            # deleting this key: deletion would let import-time dotenv loading
            # silently resurrect the host credential. An explicit standalone
            # launch is operator-facing and retains its configured API key.
            env["KESTREL_API_KEY"] = ""
        # A delegated operator key is a client credential for ``kestrel ask``
        # with operator standing; no agent server reads it, standalone or not.
        # Same blank sentinel, for the same dotenv reason (#4613).
        env[ASK_API_KEY_ENV] = ""
        if roster is None:
            try:
                roster = MultiAgentConfig.load(
                    self.project_dir / MULTI_AGENT_CONFIG_FILENAME,
                    auto_discover_fallback=True,
                )
            except Exception as exc:
                raise RuntimeError(
                    "Could not build the subprocess A2A identity registry"
                ) from exc
        local_roster = dict(roster.get_local_agents())
        configured_self = local_roster.get(name)
        if (
            configured_self is not None
            and configured_self.resolve_data_dir(self.project_dir) != resolved_dir
        ):
            raise RuntimeError(
                f"Agent '{name}' does not match the active launcher roster"
            )
        local_roster[name] = config

        # Build immutable public verification documents in the launcher. A
        # managed child receives no sibling-writable paths: each document must
        # first bind to that peer's durable anchor and matching private custody.
        from kestrel_sovereign.identity.local_anchor import (
            AgentDIDLookupMode,
            read_anchor_agent_did_sync,
        )
        from kestrel_sovereign.paths import spawned_agent_data_key

        identity_documents = []
        for peer_name, peer_config in local_roster.items():
            peer_root = peer_config.resolve_data_dir(self.project_dir)
            has_identity_document = bool(
                tuple(peer_root.glob("kestrel_0x*.json"))
                or tuple(peer_root.glob("*_did.json"))
            )
            if not has_identity_document:
                continue
            try:
                expected_did = read_anchor_agent_did_sync(
                    str(peer_root),
                    mode=AgentDIDLookupMode.INSPECTION,
                )
                document = launcher_attested_a2a_verification_document(
                    peer_root,
                    expected_agent_did=expected_did,
                    master_key=spawned_agent_data_key(env, peer_name),
                )
            except Exception as exc:
                raise RuntimeError(
                    "Could not attest subprocess A2A identity for "
                    f"agent '{peer_name}' ({type(exc).__name__})"
                ) from exc
            if document is not None:
                identity_documents.append(
                    {
                        **document,
                        A2A_PEER_STABLE_AGENT_ID_FIELD: expected_did,
                    }
                )
        for inherited_registry_key in (
            A2A_PEER_IDENTITY_ROOTS_ENV,
            A2A_PEER_IDENTITY_DOCUMENTS_ENV,
            A2A_PEER_IDENTITY_DOCUMENTS_FILE_ENV,
            A2A_PEER_IDENTITY_DOCUMENTS_SHA256_ENV,
        ):
            env.pop(inherited_registry_key, None)
        # Host-feature state is fleet-scoped, while the KESTREL_DB_PATH below
        # is deliberately replaced with this one agent's root. Resolve the
        # host path first and publish that exact answer to every child; letting
        # each child derive it after the override partitions Hold latches and
        # every other host feature by agent.
        from kestrel_sovereign.host_features.storage import (
            pin_host_database_launch_context,
        )

        pin_host_database_launch_context(
            env,
            base_dir=self.project_dir,
            project_root=self.project_dir,
        )
        env["KESTREL_DB_PATH"] = str(resolved_dir)
        # A parent-process KESTREL_DATA_DIR is not a per-agent setting. Carry
        # the resolved custody root in a dedicated child-only variable so
        # unrelated KESTREL_DATA_DIR consumers retain their existing meaning.
        env[IDENTITY_EXPORT_DIR_ENV] = str(identity_export_dir)
        env["PORT"] = str(config.port)
        env["KESTREL_SERVE_UI"] = "true" if standalone else "false"
        env["KESTREL_HOST_URL"] = f"http://localhost:{host_port}"
        if env.get("KESTREL_BASE_URL") is not None:
            # The configured public front door routes each child by the exact
            # launcher name, rather than by display name or its signing DID.
            env["KESTREL_A2A_DISCOVERY_AGENT"] = name
        # Unlike an in-process AgentManager, this process handoff cannot pass
        # constructor arguments. Carry the exact per-agent config rather than
        # asking the child to discover a project-global profile. Remove an
        # inherited value when this agent has no configured profile so one
        # sibling's approval cannot cross a process/tenant boundary.
        if config.semantic_inference is None:
            env.pop(SEMANTIC_INFERENCE_CONFIG_ENV, None)
        else:
            try:
                env[SEMANTIC_INFERENCE_CONFIG_ENV] = json.dumps(
                    config.semantic_inference,
                    sort_keys=True,
                )
            except (TypeError, ValueError) as exc:
                raise RuntimeError(
                    f"Agent '{name}' has a non-serializable semantic inference profile"
                ) from exc
        if config.semantic_maintenance is None:
            env.pop(SEMANTIC_MAINTENANCE_CONFIG_ENV, None)
            env.pop(SEMANTIC_MAINTENANCE_CONFIGURED_ENV, None)
        else:
            try:
                env[SEMANTIC_MAINTENANCE_CONFIG_ENV] = json.dumps(
                    config.semantic_maintenance,
                    sort_keys=True,
                )
            except (TypeError, ValueError) as exc:
                raise RuntimeError(
                    f"Agent '{name}' has a non-serializable semantic maintenance budget"
                ) from exc
            env[SEMANTIC_MAINTENANCE_CONFIGURED_ENV] = "1"
        if config.semantic_capabilities is None:
            env.pop(SEMANTIC_CAPABILITIES_CONFIG_ENV, None)
            env.pop(SEMANTIC_CAPABILITIES_CONFIGURED_ENV, None)
        else:
            try:
                env[SEMANTIC_CAPABILITIES_CONFIG_ENV] = json.dumps(
                    config.semantic_capabilities,
                    sort_keys=True,
                )
            except (TypeError, ValueError) as exc:
                raise RuntimeError(
                    f"Agent '{name}' has a non-serializable semantic capability selection"
                ) from exc
            env[SEMANTIC_CAPABILITIES_CONFIGURED_ENV] = "1"

        # Force child agents into single-agent mode. Without this,
        # server.py detects multi_agent.toml in the CWD and enters multi-
        # agent mode, leaving app.state.agent = None → 503 on all endpoints.
        env["KESTREL_MULTI_AGENT_CONFIG"] = "__none__"

        # Per-agent data key: KESTREL_DATA_KEY_CLAW overrides KESTREL_DATA_KEY.
        # The resolution lives in ``paths.spawned_agent_data_key`` so an offline
        # tool can ask which key this agent really starts with instead of
        # reading the pre-override value out of the environment (#2892).
        agent_key_var = f"KESTREL_DATA_KEY_{name.upper()}"
        effective_key = spawned_agent_data_key(env, name)
        if effective_key and effective_key != env.get("KESTREL_DATA_KEY"):
            env["KESTREL_DATA_KEY"] = effective_key
            logger.info(f"Agent '{name}' using per-agent data key from {agent_key_var}")

        cmd = server_command(host_bind, config.port)

        registry_env, registry_file = stage_process_a2a_did_registry(
            identity_documents,
            launch_root=resolved_dir,
        )
        env.update(registry_env)
        try:
            if detach_output:
                # A named CLI launcher returns after readiness. Its child
                # must not depend on a daemon thread in that exiting process
                # for continued logging or safe interpreter shutdown.
                pid = self._spawn_detached(
                    cmd, env, log_file, pid_file, port=config.port
                )
            else:
                pid = self._spawn(
                    cmd, env, log_file, pid_file, agent_name=name, port=config.port
                )
        except BaseException:
            if registry_file is not None:
                registry_file.unlink(missing_ok=True)
            raise
        logger.info(f"Started agent '{name}' on :{config.port} (PID {pid})")

        ap = AgentProcess(
            name=name,
            port=config.port,
            data_dir=resolved_dir,
            pid=pid,
            pid_file=pid_file,
            log_file=log_file,
            # Read back from the file just written, so the in-memory handle
            # and the record on disk name the same instant.
            started_at=self.read_pid_record(pid_file).started_at,
        )
        self._agents[name] = ap
        return ap

    @staticmethod
    def wait_for_exit(pid: int, timeout: float, *, interval: float = 0.25) -> bool:
        """Poll until ``pid`` is no longer running; False if ``timeout`` ran out.

        Returns as soon as the process is gone, so a generous ``timeout``
        costs nothing when the process exits promptly.
        """
        deadline = time.monotonic() + timeout
        while ProcessManager.is_process_running(pid):
            if time.monotonic() >= deadline:
                return False
            time.sleep(interval)
        return True

    def terminate_agent(
        self, name: str, timeout: float = SERVER_TERMINATE_TIMEOUT_SECONDS
    ) -> bool:
        """Terminate a single agent process.

        Args:
            name: Agent name.
            timeout: Seconds to wait for graceful shutdown before SIGKILL.

        Returns:
            True only once the agent is confirmed gone (or was never running).
            False if it is still running: after SIGKILL, or because the stop
            signal could not reach it. ``AgentProcess.stop_failure`` says
            which.

        Termination is reported on the strength of the postcondition, never on the
        strength of having sent a signal: ``kill_process`` cannot signal a
        process owned by another user at all, and a delivered signal is not
        proof it was honoured. On failure the PID file is deliberately left in
        place — it is the only record of a process that outlived the stop, and
        clearing it would strand a live agent with nothing pointing at it.

        Note:
            ``is_process_running`` reports False for a live process owned by
            another user (#2995), so True here is only as strong as that probe.
            Callers that know the agent's port should confirm the port was
            released as well.
        """
        ap = self._agents.get(name)
        if ap is None:
            return True

        # Reap before asking anything about the process. An agent that exited
        # on its own is a zombie until this process — its parent, via
        # ``subprocess.Popen`` — collects it, and termination that returns early
        # because the child is already gone must still not leave that corpse
        # behind for the lifetime of the host.
        if ap.pid is not None:
            self._reap_if_child(ap.pid)

        if ap.pid is None or not self.is_process_running(ap.pid):
            if ap.pid_file:
                self.clear_pid(ap.pid_file)
            ap.pid = None
            ap.stop_failure = None
            return True

        logger.info(f"Terminating agent '{name}' (PID {ap.pid})...")
        signalled = self.kill_process(ap.pid, force=False, started_at=ap.started_at)

        # Force kill if graceful shutdown did not finish in time. A stop
        # signal that never reached the agent (another uid, or a number the
        # recorded process no longer holds) started no shutdown to wait for,
        # and a SIGKILL would be refused the same way: waiting out the whole
        # deadline would only delay saying so (#3781).
        if signalled and not self.wait_for_exit(ap.pid, timeout):
            logger.warning(
                f"Agent '{name}' did not terminate gracefully, sending SIGKILL"
            )
            self.kill_process(ap.pid, force=True, started_at=ap.started_at)
            time.sleep(SERVER_KILL_GRACE_SECONDS)

        # Reap before judging. ``start_agent`` spawns agents with
        # ``subprocess.Popen``, so this process is their parent, and a killed
        # child that nobody waits on stays a ZOMBIE — for which
        # ``os.kill(pid, 0)`` succeeds. Without this, termination that worked
        # perfectly would report failure, and keep reporting it until the
        # parent happened to exit. Measured: state 'Z', probe says alive.
        self._reap_if_child(ap.pid)

        if self.is_process_running(ap.pid):
            ap.stop_failure = (
                "is still running after SIGKILL"
                if signalled
                else "could not be signalled and is still running"
            )
            logger.error(
                f"Agent '{name}' (PID {ap.pid}) {ap.stop_failure}; "
                "leaving the PID file in place"
            )
            return False

        if ap.pid_file:
            self.clear_pid(ap.pid_file)
        ap.pid = None
        ap.stop_failure = None
        logger.info(f"Agent '{name}' terminated")
        return True

    def start_autostart_agents(
        self,
        config: MultiAgentConfig,
    ) -> dict[str, AgentProcess]:
        """Start all agents with autostart=True.

        Args:
            config: MultiAgent configuration.

        Returns:
            Dict of started agent processes.
        """
        started = {}
        for name, agent_cfg in config.get_autostart_agents().items():
            try:
                ap = self.start_agent(
                    name,
                    agent_cfg,
                    config.host.bind,
                    config.host.port,
                    roster=config,
                )
                started[name] = ap
            except RuntimeError as e:
                logger.error(f"Failed to start agent '{name}': {e}")
        return started

    @staticmethod
    def _reap_if_child(pid: int) -> None:
        """Collect `pid`'s exit status if this process is its parent.

        Best effort by design. ``ChildProcessError`` means it is not our
        child — an agent started by an earlier CLI invocation, say — and
        there is nothing to reap; the kernel's own init already handles the
        orphan case. ``waitpid`` is unavailable on Windows, where a killed
        process leaves no zombie to begin with.
        """
        if sys.platform == "win32":
            return
        try:
            os.waitpid(pid, os.WNOHANG)
        except (ChildProcessError, OSError):
            pass

    def terminate_all(
        self, timeout: float = SERVER_TERMINATE_TIMEOUT_SECONDS
    ) -> list[str]:
        """Terminate all managed agent processes.

        Args:
            timeout: Seconds to wait per agent for graceful shutdown.

        Returns:
            The names of agents still running after their stop, in the order
            they were attempted. Empty when every agent stopped. Returned rather
            than discarded so a caller cannot report a clean shutdown over the
            top of an agent that outlived it.
        """
        still_running = []
        for name in list(self._agents):
            if not self.terminate_agent(name, timeout=timeout):
                still_running.append(name)
        return still_running


    def get_agent_status(self, name: str) -> dict:
        """Get status info for a single agent.

        Returns:
            Dict with name, port, pid, status, data_dir, log_file.
        """
        ap = self._agents.get(name)
        if ap is None:
            return {"name": name, "status": "unknown"}

        running = ap.pid is not None and self.is_process_running(ap.pid)
        return {
            "name": name,
            "port": ap.port,
            "pid": ap.pid if running else None,
            "status": "running" if running else "stopped",
            "data_dir": str(ap.data_dir),
            "log_file": str(ap.log_file) if ap.log_file else None,
        }

    def get_all_status(self) -> dict[str, dict]:
        """Get status info for all managed agents."""
        return {name: self.get_agent_status(name) for name in self._agents}

    def read_logs(self, name: str, lines: int = 50) -> Optional[str]:
        """Read the last N lines of an agent's log file.

        Args:
            name: Agent name.
            lines: Number of lines to read from the end.

        Returns:
            Log text, or None if no log file exists.
        """
        ap = self._agents.get(name)
        if ap is None or ap.log_file is None:
            return None

        if not ap.log_file.exists():
            return None

        # Read all lines and return the last N
        try:
            all_lines = ap.log_file.read_text().splitlines()
            return "\n".join(all_lines[-lines:])
        except OSError:
            return None

    def register_agent(
        self,
        name: str,
        config: LocalAgentConfig,
    ) -> AgentProcess:
        """Register an agent without starting it (for status tracking).

        Checks if it's already running from a previous session via PID file.
        """
        resolved_dir = (self.project_dir / config.data_dir).resolve()
        pid_file = self.agent_pid_file(resolved_dir)
        log_file = self.agent_log_file(resolved_dir)

        existing = self.read_pid_record(pid_file)
        pid = existing.pid if existing.is_running else None

        ap = AgentProcess(
            name=name,
            port=config.port,
            data_dir=resolved_dir,
            pid=pid,
            pid_file=pid_file,
            log_file=log_file,
            started_at=existing.started_at if pid else None,
        )
        self._agents[name] = ap
        return ap
