"""Opt-in test-session diagnostic: was this process scheduled, and was it collecting? (#4321)

Why it exists
=============

CI reported native SQLite close overruns whose time went almost entirely to
``queued_wait``, with the event loop also late (``past_deadline``), while the
other xdist workers kept finishing tests (#4321). Two threads of one process,
its event loop and the connection's worker, stopped together. A held GIL, a
long garbage collection and a descheduled process all look like that. This
plugin records which it was. It is a diagnostic only: it changes no deadline,
timeout, skip or retry, and nothing under ``kestrel_sovereign/``. (It is not
the host's ``kestrel_sovereign.event_loop_watchdog``, which watches one asyncio
loop's heartbeat; this watches whether the process ran at all.)

Turning it on
=============

Set ``KESTREL_TEST_STALL_DIAGNOSTICS_DIR`` to a directory; a relative path is
taken from where pytest was started. Unset or empty, nothing is installed: no
thread and no gc callback. CI's unit, integration and native-PostgreSQL jobs
set it and upload the directory as an artifact.

Every process that runs tests (each xdist worker, or the one process of a
serial run) writes ``stalls-<worker>-<pid>.jsonl`` there, one JSON object per
line: a ``header``, then at most :data:`MAX_RECORDS` ``stall`` and ``gc``
records (later ones are only counted), then a ``summary`` when its session
ends. Each record is flushed as it is written, so a worker that the hang
backstop ended keeps what it recorded, without a summary. The terminal report
ends with one short line per process. Every ``stall`` and ``gc`` record names
its ``worker`` (``gwN``, or ``master`` for a serial run), its ``pid``, and the
``test`` node id and ``phase`` (``setup``, ``call`` or ``teardown``) running
when it happened (``null`` outside a test).

A child pytest that a test starts with this repository's ``tests/conftest.py``
inherits the variable and writes files of its own, under its own pids (a
relative directory is then taken from the child's working directory). The
``header``'s ``run``, xdist's id for the session (``null`` for a serial run),
tells one session's files from another's.

What it records
===============

``stall``: a daemon thread sleeps :data:`SAMPLE_INTERVAL_SECONDS` at a time.
When it resumes more than :data:`STALL_THRESHOLD_SECONDS` later than it asked
to, it was not scheduled for that long, and it writes:

* ``wall_s``: ``time.monotonic()`` from its last sample to this one, its own
  sleep and its writing of the previous records included; ``late_s`` is
  ``wall_s`` less that sleep.
* ``cpu_s``: ``time.process_time()`` over the same span: the CPU time every
  thread of the process used. One thread running throughout makes it about
  ``wall_s``.
* ``gc_s``: the time the process spent in garbage collection during the span,
  a collection still running when the sampler resumed included.
  ``gc_collections``: how many collections ended in it.
* ``began_utc`` and ``ended_utc``, to line the stall up with the CI log.
* ``test_at_end`` and ``phase_at_end``, only when they differ from ``test``
  and ``phase``, which were read when the stall began.

``gc``: a :data:`gc.callbacks` timer writes every collection that took longer
than :data:`SLOW_COLLECTION_SECONDS`: its ``duration_s``, ``generation``,
``collected``, ``uncollectable``, ``ended_utc`` and the ``thread`` it ran on.
Its duration includes the finalizers (``__del__``) the collection ran.

The ``summary`` counts both kinds, names the longest of each, and carries
``sampler_ended_early``: ``null`` when the sampling thread ran until the
session stopped it; otherwise the ``error`` that ended it, when, and the
``last_test`` and ``last_phase`` it sampled in. A sampler that ended early saw
no stall after then, so its summary is not evidence that none happened; the
terminal line says so first.

Both read clocks bound at import, as ``threading`` does: a test that replaces
``time.monotonic`` or ``time.time`` for its own length neither feeds the
sampler fake readings nor has its own fake readings taken by the sampler.

How to read a stall record
==========================

* **CPU advancing** (``cpu_s`` a large part of ``wall_s``) **with a ``gc``
  record** for the same span (and a ``gc_s`` to match): a garbage collection
  held the GIL.
* **CPU advancing without one**: something else held the GIL, such as a C call
  that does not release it.
* **One collection can be several consecutive stalls.** Its gc callbacks and
  finalizers are Python bytecode, where another thread, this sampler
  included, can take the GIL. A stall that ended with the collection still
  running has ``gc_collections`` 0 and carries the collection time so far. The
  collection's ``gc`` record is written after them: read its ``duration_s``
  against their ``gc_s`` together, not against one stall's.
* **CPU frozen** (``cpu_s`` near zero) **is ambiguous**: either the whole
  process was descheduled, or a thread was blocked inside a C call while
  holding the GIL (a lock or I/O wait in code that did not release it). This
  sampler cannot tell those apart. Do not report a frozen-CPU stall as
  "descheduled".

What it does not use
====================

No faulthandler, no signals, no helper process. ``tests/shared/hang_backstop.py``
(#3669) owns the process's one ``faulthandler.dump_traceback_later`` timer, and
``tests/unit/test_ci_timeout_budget.py`` checks that this sampler never touches
it (rv-4321-1). So a stall record says how long and how much CPU, but not which
stack: the signal-based stack dump that could say so was deferred until stalls
show CPU advancing with no matching ``gc`` record.
"""

from __future__ import annotations

import collections
import gc
import os
import threading
from datetime import datetime, timezone
# Bound once, at import, as ``threading`` binds its own clock: tests replace
# ``time.monotonic``, ``time.time`` and others on the module for a test's
# length, some with an iterator each call consumes. Read through the module,
# those fakes would reach the sampling thread and the gc callback, which run
# during every test: the sampler would record fake stalls, die on an exhausted
# iterator, or take a test's own fake readings from it.
from json import dumps as _dumps
from threading import current_thread as _current_thread
from time import monotonic as _monotonic
from time import process_time as _process_time
from time import time as _wall_clock
from pathlib import Path
from typing import Any, Callable, NamedTuple, Optional, TextIO

import pytest

#: Naming a directory here turns the diagnostic on; unset or empty, it is off.
ENV_VAR = "KESTREL_TEST_STALL_DIAGNOSTICS_DIR"
#: The name the plugin is registered under.
PLUGIN_NAME = "kestrel-stall-sampler"
#: The sampling thread's name.
THREAD_NAME = "kestrel-stall-sampler"

#: How long the sampling thread asks to sleep between samples.
SAMPLE_INTERVAL_SECONDS = 0.1
#: How much later than it asked a sample must come to be a stall.
STALL_THRESHOLD_SECONDS = 0.5
#: How long a collection must take to be written.
SLOW_COLLECTION_SECONDS = 0.25
#: How many ``stall`` and ``gc`` records one file holds; the rest are counted.
MAX_RECORDS = 1000
#: How long stopping waits for the sampling thread to exit.
STOP_TIMEOUT_SECONDS = 10.0

#: The ``workeroutput`` key a worker's summary travels to the controller in.
_WORKER_OUTPUT_KEY = "kestrel_stall_sampler"

#: ``(test node id, phase)`` of the test running now, or Nones outside one.
Context = tuple[Optional[str], Optional[str]]


def _no_context() -> Context:
    return None, None


def _utc(seconds: float) -> str:
    return datetime.fromtimestamp(seconds, timezone.utc).isoformat(timespec="milliseconds")


class _Sample(NamedTuple):
    monotonic: float
    cpu: float
    time: float
    gc_seconds: float
    gc_count: int
    context: Context


class StallSampler:
    """A sampling thread and a ``gc.callbacks`` timer writing to ``stream``.

    Only one thread writes to ``stream`` at a time: :meth:`start` writes the
    header before the sampling thread exists, the sampling thread writes while
    it runs, and :meth:`stop` writes the rest after joining it. The gc
    callback, which runs on whichever thread collects, never writes: a
    collection can start inside a write on the sampling thread itself, so the
    callback only queues its record for that thread.
    """

    def __init__(
        self,
        stream: TextIO,
        *,
        worker: str,
        run: Optional[str] = None,
        context: Callable[[], Context] = _no_context,
        interval: float = SAMPLE_INTERVAL_SECONDS,
        stall_threshold: float = STALL_THRESHOLD_SECONDS,
        slow_collection: float = SLOW_COLLECTION_SECONDS,
        max_records: int = MAX_RECORDS,
    ) -> None:
        self._stream = stream
        self._worker = worker
        self._run_id = run
        self._pid = os.getpid()
        self._context = context
        self._interval = interval
        self._stall_threshold = stall_threshold
        self._slow_collection = slow_collection
        self._max_records = max_records
        self._stopping = threading.Event()
        self._thread: Optional[threading.Thread] = None
        # One bound method, so ``gc.callbacks.remove`` removes this one.
        self._callback = self._on_collection
        self._gc_began: Optional[float] = None
        self._gc_seconds = 0.0
        self._gc_count = 0
        self._gc_records: collections.deque[dict[str, Any]] = collections.deque()
        self._stalls = 0
        self._slow_collections = 0
        self._longest_stall: Optional[dict[str, Any]] = None
        self._longest_collection: Optional[dict[str, Any]] = None
        self._written = 0
        self._dropped = 0
        #: Set when the sampling thread ended before :meth:`stop` asked it to.
        self._ended_early: Optional[dict[str, Any]] = None

    @property
    def thread(self) -> Optional[threading.Thread]:
        return self._thread

    def start(self) -> None:
        """Write the header, register the gc callback and start the thread."""
        if self._thread is not None:
            raise RuntimeError("the stall sampler was already started")
        self._write({
            "kind": "header",
            "worker": self._worker,
            "pid": self._pid,
            "run": self._run_id,
            "started_utc": _utc(_wall_clock()),
            "interval_s": self._interval,
            "stall_threshold_s": self._stall_threshold,
            "slow_collection_s": self._slow_collection,
            "max_records": self._max_records,
        })
        gc.callbacks.append(self._callback)
        self._thread = threading.Thread(target=self._run, name=THREAD_NAME, daemon=True)
        self._thread.start()

    def stop(self) -> dict[str, Any]:
        """Remove the gc callback, stop the thread and write the summary.

        Returns the summary written.

        Raises:
            RuntimeError: the sampler was never started, or its thread did not
                exit within :data:`STOP_TIMEOUT_SECONDS`.
        """
        if self._thread is None:
            raise RuntimeError("the stall sampler was never started")
        gc.callbacks.remove(self._callback)
        self._stopping.set()
        self._thread.join(STOP_TIMEOUT_SECONDS)
        if self._thread.is_alive():
            raise RuntimeError(
                f"the stall sampler's thread did not exit within {STOP_TIMEOUT_SECONDS} s"
            )
        self._write_gc_records()
        summary = {
            "kind": "summary",
            "worker": self._worker,
            "pid": self._pid,
            "ended_utc": _utc(_wall_clock()),
            "sampler_ended_early": self._ended_early,
            "stalls": self._stalls,
            "slow_collections": self._slow_collections,
            "records_written": self._written,
            "records_dropped": self._dropped,
            "collections": self._gc_count,
            "gc_s": round(self._gc_seconds, 3),
            "longest_stall": self._longest_stall,
            "longest_collection": self._longest_collection,
        }
        self._write(summary)
        return summary

    def _sample(self) -> _Sample:
        # Read the finished time before the running collection's start, with
        # no call between them, so a collection ending in between is counted
        # once. The running collection counts up to now: the sampler can
        # resume inside a collection's own "stop" callback, before it is
        # credited, and that collection is then most of the stall.
        gc_seconds = self._gc_seconds
        gc_began = self._gc_began
        gc_count = self._gc_count
        now = _monotonic()
        if gc_began is not None:
            gc_seconds += now - gc_began
        return _Sample(
            now, _process_time(), _wall_clock(), gc_seconds, gc_count, self._context(),
        )

    def _run(self) -> None:
        previous: Optional[_Sample] = None
        try:
            previous = self._sample()
            while not self._stopping.wait(self._interval):
                current = self._sample()
                self._tick(previous, current)
                # Not sampled again after writing: a thread that takes the GIL
                # while this one writes, and keeps it, would stall between two
                # samples and never be seen.
                previous = current
        except BaseException as error:
            # Recorded for the summary, then re-raised to threading.excepthook.
            # A sampler that stopped sampling sees no stall from then on; its
            # summary must not read as one that sampled throughout and saw none.
            test, phase = previous.context if previous is not None else (None, None)
            self._ended_early = {
                "error": type(error).__name__,
                "ended_utc": _utc(_wall_clock()),
                "last_test": test,
                "last_phase": phase,
            }
            raise

    def _tick(self, previous: _Sample, current: _Sample) -> None:
        if current.monotonic - previous.monotonic - self._interval > self._stall_threshold:
            self._record_stall(previous, current)
        self._write_gc_records()

    def _record_stall(self, before: _Sample, after: _Sample) -> None:
        wall = after.monotonic - before.monotonic
        test, phase = before.context
        record: dict[str, Any] = {
            "kind": "stall",
            "worker": self._worker,
            "pid": self._pid,
            "test": test,
            "phase": phase,
            "began_utc": _utc(before.time),
            "ended_utc": _utc(after.time),
            "wall_s": round(wall, 3),
            "late_s": round(wall - self._interval, 3),
            "cpu_s": round(after.cpu - before.cpu, 3),
            "gc_s": round(after.gc_seconds - before.gc_seconds, 3),
            "gc_collections": after.gc_count - before.gc_count,
        }
        if after.context != before.context:
            record["test_at_end"], record["phase_at_end"] = after.context
        self._stalls += 1
        if self._longest_stall is None or wall > self._longest_stall["wall_s"]:
            self._longest_stall = record
        self._emit(record)

    def _on_collection(self, phase: str, info: dict[str, int]) -> None:
        # Called for every collection, on whichever thread runs it: keep the
        # fast path to one clock read.
        now = _monotonic()
        if phase == "start":
            self._gc_began = now
            return
        began = self._gc_began
        if began is None:
            # Registered while a collection was running.
            return
        self._gc_began = None
        duration = now - began
        self._gc_seconds += duration
        self._gc_count += 1
        if duration <= self._slow_collection:
            return
        test, test_phase = self._context()
        record = {
            "kind": "gc",
            "worker": self._worker,
            "pid": self._pid,
            "test": test,
            "phase": test_phase,
            "ended_utc": _utc(_wall_clock()),
            "duration_s": round(duration, 3),
            "generation": info.get("generation"),
            "collected": info.get("collected"),
            "uncollectable": info.get("uncollectable"),
            "thread": _current_thread().name,
        }
        self._slow_collections += 1
        if self._longest_collection is None or duration > self._longest_collection["duration_s"]:
            self._longest_collection = record
        self._gc_records.append(record)

    def _write_gc_records(self) -> None:
        while self._gc_records:
            self._emit(self._gc_records.popleft())

    def _emit(self, record: dict[str, Any]) -> None:
        if self._written >= self._max_records:
            self._dropped += 1
            return
        self._written += 1
        self._write(record)

    def _write(self, record: dict[str, Any]) -> None:
        self._stream.write(_dumps(record) + "\n")
        self._stream.flush()


def summary_line(label: str, summary: Optional[dict[str, Any]]) -> str:
    """One terminal-report line for the process ``label``."""
    if summary is None:
        return f"{label}: ended without a summary; what it recorded is in its file"
    parts = []
    ended = summary["sampler_ended_early"]
    if ended is not None:
        last = (
            "no test" if ended["last_test"] is None
            else f"{ended['last_test']} ({ended['last_phase']})"
        )
        parts.append(
            f"SAMPLER ENDED EARLY ({ended['error']}) at {ended['ended_utc']}, last "
            f"sampling in {last}: no stall after that was seen"
        )
    stall = summary["longest_stall"]
    if stall is None:
        parts.append(f"no stall over {STALL_THRESHOLD_SECONDS} s")
    else:
        parts.append(
            f"{summary['stalls']} stall(s), longest {stall['wall_s']:.3f} s wall, "
            f"{stall['cpu_s']:.3f} s CPU, {stall['gc_s']:.3f} s collecting, "
            f"in {_where(stall)}"
        )
    collection = summary["longest_collection"]
    if collection is None:
        parts.append(f"no collection over {SLOW_COLLECTION_SECONDS} s")
    else:
        parts.append(
            f"{summary['slow_collections']} slow collection(s), longest "
            f"{collection['duration_s']:.3f} s (generation {collection['generation']}) "
            f"in {_where(collection)}"
        )
    parts.append(f"{summary['collections']} collections took {summary['gc_s']:.3f} s")
    if summary["records_dropped"]:
        parts.append(f"{summary['records_dropped']} record(s) over the file's limit not written")
    return f"{label} (pid {summary['pid']}): " + "; ".join(parts) + f" -> {summary['path']}"


def _where(record: dict[str, Any]) -> str:
    if record["test"] is None:
        return "no test"
    return f"{record['test']} ({record['phase']})"


class StallDiagnosticPlugin:
    """Run a :class:`StallSampler` in each test-running process of the session."""

    def __init__(self, directory: Path) -> None:
        self._directory = directory
        self._test: Optional[str] = None
        self._phase: Optional[str] = None
        self._sampler: Optional[StallSampler] = None
        self._stream: Optional[TextIO] = None
        self._path: Optional[Path] = None
        #: Each process's summary for the terminal report, None when it ended
        #: without one.
        self._summaries: dict[str, Optional[dict[str, Any]]] = {}

    def _context(self) -> Context:
        return self._test, self._phase

    @pytest.hookimpl(tryfirst=True)
    def pytest_sessionstart(self, session: pytest.Session) -> None:
        config = session.config
        if config.pluginmanager.has_plugin("dsession"):
            # The xdist controller runs no tests; its workers sample themselves.
            return
        workerinput = getattr(config, "workerinput", {})
        worker = workerinput.get("workerid", "master")
        self._directory.mkdir(parents=True, exist_ok=True)
        self._path = self._directory / f"stalls-{worker}-{os.getpid()}.jsonl"
        self._stream = self._path.open("w", encoding="utf-8")
        self._sampler = StallSampler(
            self._stream,
            worker=worker,
            run=workerinput.get("testrunuid"),
            context=self._context,
        )
        self._sampler.start()

    @pytest.hookimpl(wrapper=True, tryfirst=True)
    def pytest_runtest_protocol(self, item: pytest.Item, nextitem: Optional[pytest.Item]):
        self._test = item.nodeid
        try:
            return (yield)
        finally:
            self._test = None
            self._phase = None

    @pytest.hookimpl(wrapper=True, tryfirst=True)
    def pytest_runtest_setup(self, item: pytest.Item):
        self._phase = "setup"
        return (yield)

    @pytest.hookimpl(wrapper=True, tryfirst=True)
    def pytest_runtest_call(self, item: pytest.Item):
        self._phase = "call"
        return (yield)

    @pytest.hookimpl(wrapper=True, tryfirst=True)
    def pytest_runtest_teardown(self, item: pytest.Item, nextitem: Optional[pytest.Item]):
        self._phase = "teardown"
        return (yield)

    @pytest.hookimpl(trylast=True)
    def pytest_sessionfinish(self, session: pytest.Session) -> None:
        """Stop sampling as late as the session allows, and hand on the summary.

        A worker's summary goes to the controller in ``workeroutput``, which
        xdist sends once every ``pytest_sessionfinish`` has run.
        """
        if self._sampler is None:
            return
        sampler, self._sampler = self._sampler, None
        try:
            summary = sampler.stop()
        finally:
            self._stream.close()
        summary["path"] = str(self._path)
        workeroutput = getattr(session.config, "workeroutput", None)
        if workeroutput is None:
            self._summaries[summary["worker"]] = summary
        else:
            workeroutput[_WORKER_OUTPUT_KEY] = summary

    @pytest.hookimpl(optionalhook=True)
    def pytest_testnodedown(self, node: Any, error: object) -> None:
        """Keep, on the xdist controller, the summary a worker sent, if any."""
        output = getattr(node, "workeroutput", None) or {}
        self._summaries[node.gateway.id] = output.get(_WORKER_OUTPUT_KEY)

    def pytest_terminal_summary(self, terminalreporter: Any) -> None:
        if not self._summaries:
            return
        terminalreporter.write_sep("=", f"stall diagnostic (#4321): {self._directory}")
        for label, summary in self._summaries.items():
            terminalreporter.write_line(summary_line(label, summary))


def register(config: pytest.Config) -> None:
    """Install the diagnostic when :data:`ENV_VAR` names a directory.

    Called from ``pytest_configure``. Off, it registers nothing at all.
    """
    directory = os.environ.get(ENV_VAR, "")
    if not directory:
        return
    config.pluginmanager.register(
        StallDiagnosticPlugin(Path(config.invocation_params.dir) / directory),
        PLUGIN_NAME,
    )
