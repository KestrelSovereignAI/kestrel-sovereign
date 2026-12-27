"""Offline stand-ins for the OS facts the Phoenix supervisor consults.

Phoenix ownership tests must never read or signal a real process, and never
bind or contact a real port: a developer machine may be running a live host
whose collector holds the default Phoenix ports. :func:`install_phoenix_harness`
fakes the operating system at narrow seams, so the real staleness rule
(``ProcessManager.identify_recorded_process``) and the supervisor's own logic
run:

* ``ProcessManager``'s process probes: start instant and kernel birth
  identity, answered from an in-memory table;
* the listener lookup (``ProcessManager.find_pids_on_port``), which names only
  processes the table lets it see;
* the bind probe (``PhoenixSupervisor._port_in_use``), which also sees holders
  the listener lookup hides;
* the raw HTTP probe (``PhoenixSupervisor.is_healthy``), recording every
  probe so a test can assert that a held port was never contacted;
* ``os.kill``: signal 0 answers from the table; any real signal to a fake
  process is recorded (the supervisor must never send one by PID); any signal
  to a PID the table does not hold fails the test, since it would reach a
  real process.

These are mocks: they show the supervisor's decisions, not kernel behaviour.
"""

from __future__ import annotations

import errno
import itertools
import os
from collections.abc import Iterable
from dataclasses import dataclass, field

from kestrel_sovereign import phoenix_supervisor as ps
from kestrel_sovereign.multi_agent.process_manager import ProcessManager

LOOPBACK = ps.PHOENIX_BIND_HOST

_births = itertools.count(1)


@dataclass
class FakeProcess:
    started_at: float
    birth_id: str
    parent: int | None = None
    listening: set[tuple[str, int]] = field(default_factory=set)


class FakeProcessTable(ps.ProcessTable):
    """The real :class:`ProcessTable` over an in-memory process list.

    Only the psutil primitives are replaced; identity goes through the real
    code and the harness's ProcessManager fakes.
    """

    def __init__(self) -> None:
        super().__init__()
        self.processes: dict[int, FakeProcess] = {}
        #: PIDs that exist but whose start and birth identity are unreadable.
        self.uninspectable: set[int] = set()
        #: PIDs that received a real signal through ``os.kill``.
        self.delivered: list[int] = []

    def add(
        self,
        pid: int,
        *,
        started_at: float = 1_000.0,
        birth_id: str | None = None,
        parent: int | None = None,
        listening: Iterable[tuple[str, int]] = (),
    ) -> ps.ProcessIdentity:
        """Start a fake process; each call is a new kernel lifetime."""
        birth = birth_id or f"linux:{next(_births)}"
        self.processes[pid] = FakeProcess(started_at, birth, parent, set(listening))
        return ps.ProcessIdentity(pid, started_at, birth)

    def _descendants(self, pid: int) -> list[int]:
        found: list[int] = []
        frontier = [pid]
        while frontier:
            current = frontier.pop()
            for child, process in self.processes.items():
                if process.parent == current and child not in found:
                    found.append(child)
                    frontier.append(child)
        return found

    def _listen_addresses(self, pid: int) -> frozenset[tuple[str, int]]:
        process = self.processes.get(pid)
        return frozenset(process.listening) if process else frozenset()


@dataclass
class PhoenixHarness:
    table: FakeProcessTable
    #: port -> listeners the OS will not attribute to a process (another
    #: user's sockets): invisible to the listener lookup, but bound.
    hidden: dict[int, int] = field(default_factory=dict)
    #: Ports a bind attempt finds taken although no listener is reported.
    bound: set[int] = field(default_factory=set)
    #: Ports whose raw HTTP probe answers.
    healthy_ports: set[int] = field(default_factory=set)
    #: Every port the raw HTTP probe contacted.
    probed_ports: list[int] = field(default_factory=list)
    #: Every port the listener lookup was asked about.
    listener_queries: list[int] = field(default_factory=list)
    #: Whether this "platform" can read kernel birth identities.
    birth_supported: bool = True

    def serve(self, pid: int, ports: Iterable[int], *, host: str = LOOPBACK) -> None:
        """Make ``pid`` listen on ``ports`` (it must exist in the table)."""
        for port in ports:
            self.table.processes[pid].listening.add((host, port))

    def visible_listeners(self, port: int) -> list[int]:
        """PIDs of fake processes listening on ``port``, on any address."""
        return sorted(
            pid
            for pid, process in self.table.processes.items()
            if any(bound_port == port for _ip, bound_port in process.listening)
        )


def install_phoenix_harness(monkeypatch) -> PhoenixHarness:
    harness = PhoenixHarness(FakeProcessTable())
    table = harness.table
    monkeypatch.setattr(ps, "default_process_table", lambda: table)

    def probe(pid: int):
        if pid in table.uninspectable:
            return (True, None)
        process = table.processes.get(pid)
        return (False, None) if process is None else (True, process.started_at)

    def birth_identity(pid: int) -> str:
        if not harness.birth_supported:
            raise OSError(errno.ENOTSUP, "Kernel process birth identity is unavailable")
        if pid == os.getpid():
            return "linux:0"
        if pid in table.uninspectable:
            raise PermissionError(errno.EPERM, "access denied")
        process = table.processes.get(pid)
        if process is None:
            raise FileNotFoundError(errno.ENOENT, "no such process")
        return process.birth_id

    def find_pids_on_port(port: int) -> list[int]:
        harness.listener_queries.append(port)
        return harness.visible_listeners(port)

    monkeypatch.setattr(ProcessManager, "_probe_process", staticmethod(probe))
    monkeypatch.setattr(
        ProcessManager, "process_birth_identity", staticmethod(birth_identity)
    )
    monkeypatch.setattr(ProcessManager, "find_pids_on_port", staticmethod(find_pids_on_port))
    monkeypatch.setattr(
        ps.PhoenixSupervisor,
        "_port_in_use",
        lambda self, port: bool(
            port in harness.bound
            or harness.hidden.get(port)
            or harness.visible_listeners(port)
        ),
    )

    def is_healthy(self, timeout: float = 2.0) -> bool:
        harness.probed_ports.append(self.port)
        return self.port in harness.healthy_ports

    monkeypatch.setattr(ps.PhoenixSupervisor, "is_healthy", is_healthy)

    real_kill = os.kill

    def guarded_kill(pid: int, sig: int) -> None:
        if pid == os.getpid():
            real_kill(pid, sig)
            return
        if pid not in table.processes:
            if sig == 0:
                raise ProcessLookupError(pid)
            raise AssertionError(f"a Phoenix test tried to send signal {sig} to PID {pid}")
        if sig != 0:
            table.delivered.append(pid)

    monkeypatch.setattr(os, "kill", guarded_kill)
    return harness
