"""Keep every test away from the operator's live host processes (#4605).

``tests/conftest.py`` pins every storage root to a temporary directory
(:mod:`tests.shared.host_runtime_isolation`), but a port is not a path. A test's
temporary project has no ``multi_agent.toml``, so its host port was the
production default, :8888, and the lifecycle commands find a host they hold no
record of by its port: ``kestrel terminate`` reaps whatever listens there. Any
test that reached the real stop, restart or update path, in process with the
reap unpatched or through a real ``kestrel`` child that sees none of the test's
patches, killed the live host. It happened on 2026-10-19 (#3702) and again on
2026-12-20, each time through a door the per-test seams had not yet covered.
Three guards close the class instead of the door:

**The port.** :func:`install_session_markers` sets
``KESTREL_TEST_SESSION_HOST_PORT`` to a port that was free when the session
started. ``HostConfig`` takes its default from it, so a registry that names no
port names that one, in process and in every child, which inherits it.

**The signal.** It also sets ``KESTREL_TEST_SESSION_PROCESS`` to this pytest
process (an xdist worker names itself, not its controller). While it is set,
``ProcessManager.kill_process`` refuses to signal any process that does not
descend from it, and raises ``SignalOutsideTestSessionError``: a process this
session did not start, the pytest process itself included, cannot be signalled
from a test whatever port or PID led there. Children inherit the variable, so a
``kestrel`` child's own reap is held to the same rule. The Phoenix supervisor
needs no such check: it signals only the child it spawned, through its own
process handle, and never a process found by PID record or port (#4668).

**The child.** :data:`GUARD` is an audit hook (PEP 578) on every way Python
starts a program. A real ``kestrel`` CLI child, the console script or
``python -m kestrel_sovereign.cli``, is refused with
:class:`KestrelCliSpawnRefused` unless the test is marked
``@pytest.mark.spawns_kestrel_cli``; even then its environment must carry both
variables above, so a scrubbed environment cannot take the child out from
under the other two guards. A refusal, or a refused signal, that a broad
``except`` swallowed still fails the test at teardown; one recorded outside any
test fails the next test at setup.

The child guard reads argv, so it knows the CLI only by those two names, run
directly, through a launcher (:data:`_LAUNCHERS`) or from a shell's ``-c``
line. A child that reaches the CLI through Python code instead, such as
``runpy`` or ``python -c "from kestrel_sovereign.cli import main; main()"``, is
not recognised. Such a child still inherits both variables, so the port and
signal guards hold it unless its environment is also scrubbed.

Per-test seams that predate these guards stay: ``tests/conftest.py`` still runs
``kestrel update``'s fresh-interpreter continuation in process (#3702), so its
tests keep their patches.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
import os
from pathlib import PurePosixPath, PureWindowsPath
import re
import shlex
import socket
import sys
from typing import Optional

import pytest

from kestrel_sovereign.multi_agent.config import (
    DEFAULT_HOST_PORT,
    TEST_SESSION_HOST_PORT_ENV,
)
from kestrel_sovereign.multi_agent.process_manager import (
    SIGNAL_REFUSED_AUDIT_EVENT,
    TEST_SESSION_PROCESS_ENV,
    ProcessManager,
    session_process_marker,
)

PLUGIN_NAME = "kestrel-live-host-guard"

#: The opt-in for a test that must run the real CLI in a child.
SPAWNS_KESTREL_CLI_MARKER = "spawns_kestrel_cli"

#: What a ``kestrel`` child needs in its environment to stay inside the guards.
GUARD_ENVIRONMENT = (TEST_SESSION_HOST_PORT_ENV, TEST_SESSION_PROCESS_ENV)

#: The CLI's module, as ``python -m`` names it.
CLI_MODULE = "kestrel_sovereign.cli"

#: The console script ``pyproject.toml`` installs for the CLI.
CONSOLE_SCRIPT = "kestrel"

#: Programs that run the program their arguments name.
_LAUNCHERS = frozenset({
    "caffeinate", "env", "exec", "nice", "nohup", "setsid", "stdbuf", "sudo",
    "time", "timeout", "uv", "uvx", "xargs",
})

#: Shells whose ``-c`` argument is a command line.
_SHELLS = frozenset({"bash", "dash", "ksh", "sh", "zsh"})

#: Windows executable suffixes a program name may carry.
_EXECUTABLE_SUFFIXES = (".exe", ".cmd", ".bat")

#: ``-m``, alone or after other single-letter interpreter flags (``-Pm``),
#: with the module either attached or as the next argument.
_MODULE_FLAG = re.compile(r"-[A-Za-z]*m(?P<module>.*)")

#: A shell variable assignment that may precede a command's program.
_ASSIGNMENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*=.*")


def free_port() -> int:
    """A loopback port nothing listens on now, and never the production default."""
    while True:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        if port != DEFAULT_HOST_PORT:
            return port


def install_session_markers() -> None:
    """Name this process as the session's and move its host port off :8888.

    Called from the top of ``tests/conftest.py``, before any test, fixture or
    child can run. The process marker always names this process, so an xdist
    worker's tests may signal only what that worker started. The port is kept
    when inherited: a worker shares its controller's.

    Raises:
        RuntimeError: This process's start time cannot be read, so nothing
            could be told apart from it.
    """
    started_at = ProcessManager.process_start_time(os.getpid())
    if started_at is None:
        raise RuntimeError(
            "cannot read this pytest process's start time, so the live-host "
            "guard cannot tell the processes it starts from any other (#4605)"
        )
    os.environ[TEST_SESSION_PROCESS_ENV] = session_process_marker(
        os.getpid(), started_at
    )
    if TEST_SESSION_HOST_PORT_ENV not in os.environ:
        os.environ[TEST_SESSION_HOST_PORT_ENV] = str(free_port())


def session_guard_environment() -> dict[str, str]:
    """The guard variables, for a test that builds a child's environment from scratch."""
    return {name: os.environ[name] for name in GUARD_ENVIRONMENT}


def _unquoted(token: str) -> str:
    """``token`` without the quotes a non-POSIX split leaves around it."""
    if len(token) >= 2 and token[0] == token[-1] and token[0] in "\"'":
        return token[1:-1]
    return token


def _program_name(token: str) -> str:
    """The program ``token`` names, as its basename without a Windows suffix."""
    token = _unquoted(token)
    path = PureWindowsPath(token) if "\\" in token else PurePosixPath(token)
    name = path.name.lower()
    for suffix in _EXECUTABLE_SUFFIXES:
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return name


def _runs_cli_module(argv: Sequence[str]) -> bool:
    """Whether ``argv`` passes an interpreter ``-m kestrel_sovereign.cli``."""
    for index, token in enumerate(argv):
        match = _MODULE_FLAG.fullmatch(token)
        if match is None:
            continue
        module = match.group("module")
        if module == CLI_MODULE:
            return True
        if not module and index + 1 < len(argv) and argv[index + 1] == CLI_MODULE:
            return True
    return False


def _shell_command_line(argv: Sequence[str]) -> Optional[str]:
    """The command line a shell's ``-c`` (or ``-lc``, ``-ec``) runs, if any."""
    for index, token in enumerate(argv[1:], start=1):
        if (
            token.startswith("-")
            and not token.startswith("--")
            and "c" in token[1:]
        ):
            return argv[index + 1] if index + 1 < len(argv) else None
    return None


def command_line_starts_kestrel_cli(command: str, *, posix: bool = os.name != "nt") -> bool:
    """Whether a command line starts the CLI in any of its commands.

    ``posix`` splits it as ``sh`` would; otherwise as a Windows command line,
    where a backslash is a path separator, not an escape (``subprocess`` hands
    the audit hook a Windows argv already joined into one string). A line the
    lexer cannot split is judged by its words alone, so an unbalanced quote
    cannot hide a ``kestrel`` from the guard.
    """
    lexer = shlex.shlex(command, posix=posix, punctuation_chars=True)
    lexer.whitespace_split = True
    try:
        words = [_unquoted(word) for word in lexer]
    except ValueError:
        return CLI_MODULE in command or any(
            _program_name(word) == CONSOLE_SCRIPT for word in command.split()
        )
    commands: list[list[str]] = [[]]
    for word in words:
        if word and set(word) <= set(";&|()"):
            commands.append([])
        else:
            commands[-1].append(word)
    for simple in commands:
        while simple and _ASSIGNMENT.fullmatch(simple[0]):
            simple = simple[1:]
        if argv_starts_kestrel_cli(simple):
            return True
    return False


def argv_starts_kestrel_cli(argv: Sequence[str]) -> bool:
    """Whether running ``argv`` starts the Kestrel CLI.

    The console script (``kestrel``, ``kestrel.exe``), directly or through a
    launcher such as ``uv run``; an interpreter given
    ``-m kestrel_sovereign.cli``; or a shell's ``-c`` line that does either.
    Not a CLI that Python code in the child starts (``runpy``, ``-c``): argv
    does not name it, and the inherited port and signal guards hold it instead.
    """
    if not argv:
        return False
    if _runs_cli_module(argv):
        return True
    program = _program_name(argv[0])
    if program == CONSOLE_SCRIPT:
        return True
    if program in _LAUNCHERS:
        return any(_program_name(token) == CONSOLE_SCRIPT for token in argv[1:])
    if program in _SHELLS:
        line = _shell_command_line(argv)
        return line is not None and command_line_starts_kestrel_cli(line)
    return False


@dataclass(frozen=True)
class Spawn:
    """A program an audit event is about to start."""

    executable: Optional[str]
    argv: tuple[str, ...]
    environment: Optional[Mapping[str, str]]
    shell_line: Optional[str] = None

    def starts_kestrel_cli(self) -> bool:
        if self.shell_line is not None:
            return command_line_starts_kestrel_cli(self.shell_line)
        if self.executable is not None and (
            _program_name(self.executable) == CONSOLE_SCRIPT
        ):
            return True
        return argv_starts_kestrel_cli(self.argv)

    def describe(self) -> str:
        if self.shell_line is not None:
            return self.shell_line
        return shlex.join(self.argv)


def _text(value) -> str:
    return os.fsdecode(value)


def _environment(value) -> Optional[dict[str, str]]:
    if value is None:
        return None
    return {_text(name): _text(setting) for name, setting in value.items()}


#: The audit events that start a program. ``subprocess.Popen`` covers
#: ``subprocess.run`` and the asyncio subprocess functions, which go through it.
SPAWN_EVENTS = frozenset(
    {"os.exec", "os.posix_spawn", "os.spawn", "os.system", "subprocess.Popen"}
)


def spawn_of(event: str, args: tuple) -> Optional[Spawn]:
    """The program ``event`` starts, or None when it starts none."""
    if event == "subprocess.Popen":
        executable, argv, _cwd, environment = args
    elif event in ("os.exec", "os.posix_spawn"):
        executable, argv, environment = args
    elif event == "os.spawn":
        _mode, executable, argv, environment = args
    elif event == "os.system":
        (command,) = args
        return Spawn(None, (), None, shell_line=_text(command))
    else:
        return None
    if isinstance(argv, (str, bytes)):
        return Spawn(
            None if executable is None else _text(executable),
            (), _environment(environment), shell_line=_text(argv),
        )
    return Spawn(
        None if executable is None else _text(executable),
        tuple(_text(token) for token in argv),
        _environment(environment),
    )


class KestrelCliSpawnRefused(RuntimeError):
    """A test tried to start a real ``kestrel`` CLI child the guard did not allow."""


@dataclass(frozen=True)
class Refusal:
    """One thing the guard refused: a ``kestrel`` child or a signal."""

    what: str
    detail: str


class LiveHostGuard:
    """The audit hook behind the child guard, and the record of every refusal.

    Installed once per process (audit hooks are permanent). Spawning the CLI
    is refused unless :meth:`spawns_allowed` is in effect, which the autouse
    fixture below enters for a test marked ``spawns_kestrel_cli``.
    """

    def __init__(self) -> None:
        self._installed = False
        self._spawns_allowed = False
        self._refusals: list[Refusal] = []

    def install(self) -> None:
        if self._installed:
            return
        sys.addaudithook(self._hook)
        self._installed = True

    @contextmanager
    def spawns_allowed(self, allowed: bool = True) -> Iterator[None]:
        previous, self._spawns_allowed = self._spawns_allowed, allowed
        try:
            yield
        finally:
            self._spawns_allowed = previous

    def drain(self) -> list[Refusal]:
        refusals, self._refusals = self._refusals, []
        return refusals

    def _hook(self, event: str, args: tuple) -> None:
        # Every audit event in the process comes through here; the two
        # membership tests are all most of them cost.
        if event == SIGNAL_REFUSED_AUDIT_EVENT:
            pid, reason = args
            self._refusals.append(Refusal("signal", f"PID {pid}: {reason}"))
            return
        if event not in SPAWN_EVENTS:
            return
        spawn = spawn_of(event, args)
        if spawn is None or not spawn.starts_kestrel_cli():
            return
        problem = self._spawn_problem(spawn)
        if problem is None:
            return
        self._refusals.append(Refusal("kestrel child", f"{spawn.describe()}: {problem}"))
        raise KestrelCliSpawnRefused(
            f"the live-host guard (tests/shared/live_host_guard.py) refused to "
            f"start a real kestrel CLI child, {spawn.describe()!r}: {problem}. "
            "A kestrel child sees none of the test's patches, and its stop, "
            "restart and update paths reap whatever holds the host port, which "
            "on a developer machine is the live host (#3702, #4605). Patch the "
            "seam that spawns it, or mark a test that must run the real CLI "
            f"@pytest.mark.{SPAWNS_KESTREL_CLI_MARKER}."
        )

    def _spawn_problem(self, spawn: Spawn) -> Optional[str]:
        if not self._spawns_allowed:
            return f"the test is not marked {SPAWNS_KESTREL_CLI_MARKER}"
        environment = os.environ if spawn.environment is None else spawn.environment
        missing = [name for name in GUARD_ENVIRONMENT if name not in environment]
        if missing:
            return (
                "its environment lacks " + ", ".join(missing)
                + ", so the child would reap the production port; add "
                "session_guard_environment() to it"
            )
        return None


#: The one guard the suite installs (see ``tests/conftest.py``).
GUARD = LiveHostGuard()


def refusal_failure_message(
    refusals: list[Refusal], *, outside_a_test: bool = False
) -> str:
    refused = (
        "something outside any test (in a fixture, or in a thread an earlier "
        "test left running)"
        if outside_a_test
        else "this test something"
    )
    lines = [
        f"The live-host guard refused {refused}, and the refusal was "
        "swallowed on its way up (#4605):"
    ]
    lines.extend(f"  - {refusal.what}: {refusal.detail}" for refusal in refusals)
    return "\n".join(lines)


def register(config: pytest.Config) -> None:
    """Install the guard for every test of the run."""
    GUARD.install()
    config.pluginmanager.register(sys.modules[__name__], PLUGIN_NAME)


@pytest.fixture(autouse=True)
def _live_host_guard(request: pytest.FixtureRequest):
    """Allow a ``kestrel`` child only to a marked test; fail any swallowed refusal.

    A refusal already recorded at setup happened outside any test, where no
    teardown could see it. It fails this test rather than being discarded.
    """
    stale = GUARD.drain()
    if stale:
        pytest.fail(refusal_failure_message(stale, outside_a_test=True), pytrace=False)
    allowed = request.node.get_closest_marker(SPAWNS_KESTREL_CLI_MARKER) is not None
    with GUARD.spawns_allowed(allowed):
        yield
    refusals = GUARD.drain()
    if refusals:
        pytest.fail(refusal_failure_message(refusals), pytrace=False)


@pytest.fixture
def live_host_guard_refusals():
    """For a test that provokes refusals on purpose: they are its to inspect."""
    yield GUARD
    GUARD.drain()
