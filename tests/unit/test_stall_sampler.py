"""The opt-in stall diagnostic records what held a test process (#4321).

The sampler's own cases run it in this process against stalls of a known kind:
a C call holding the GIL, a slow collection, a stopped child process. The
plugin's cases run a child pytest that loads only the plugin, as
``tests/conftest.py`` does, so this session's own setting never reaches them
(``tests/shared/child_pytest.py``). ``tests/unit/test_ci_timeout_budget.py``
checks that the sampler leaves the process's crash timer alone, and
``tests/unit/test_hang_backstop.py`` that the hang backstop still fires with it on.
"""

from __future__ import annotations

import ast
import gc
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import textwrap
import threading
import time

import pytest
import yaml

from tests.shared import stall_probes, stall_sampler
from tests.shared.child_pytest import PROJECT_ROOT, child_pytest_env, run_child_pytest
from tests.shared.stall_probes import GilHold, collect_slowly, hold_gil
from tests.shared.stall_sampler import (
    ENV_VAR,
    PLUGIN_NAME,
    SAMPLE_INTERVAL_SECONDS,
    THREAD_NAME,
    StallSampler,
    summary_line,
)
from tests.utils.ci_budget import CI_WORKFLOW

#: How long a held GIL or stopped process lasts: well past the 0.5 s threshold.
STALL_SECONDS = 0.9
#: How long a slow collection's finalizer takes: past the 0.25 s threshold.
SLOW_COLLECTION_SECONDS = 0.35
#: How long a collection's finalizer keeps the GIL. It cannot retry a hold that
#: comes out short, so it asks for more than :data:`STALL_SECONDS`.
GIL_COLLECTION_SECONDS = 1.2
#: How long a hold must last to be a stall by itself: one sampling interval
#: plus the stall threshold is 0.6 s, and the rest is margin. A calibrated hold
#: can come out at well under what it asked for (0.75 s of 1.2 s, seen locally).
STALL_SIZED_HOLD_SECONDS = 0.7
#: How much of a stall during a collection may be something else: at most one
#: sampling interval before the collection began, and setting it up.
NOT_COLLECTING_SECONDS = 0.25
#: CPU time a frozen process may still show over a stall: the sampler's own
#: few samples around it.
FROZEN_CPU_SECONDS = 0.05
#: Rounding in a record, plus clock-read order.
SLACK_SECONDS = 0.005
#: How much of a probe's own measurement of a hold can fall outside the
#: sampler's stall: between the probe's clock read and its C call, the
#: interpreter may hand the GIL to the sampler for one sample.
HANDOFF_SECONDS = 0.05
#: A liveness bound on a child, not a measurement.
CHILD_TIMEOUT_SECONDS = 120
#: What a test's consuming fake ``time.monotonic`` hands out, one per call.
FAKE_MONOTONIC = [0.0, 0.1, 0.2]
#: How many samples the sampler takes while a test's fake clocks are in place.
SAMPLES_IN_THE_WINDOW = 5

requires_gil = pytest.mark.skipif(
    not getattr(sys, "_is_gil_enabled", lambda: True)(),
    reason="a free-threaded build has no GIL to hold",
)


def _records(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _of_kind(records: list[dict], kind: str) -> list[dict]:
    return [record for record in records if record["kind"] == kind]


def _sampled(path: Path, work, *, automatic_collection: bool = True, **options) -> list[dict]:
    """Run ``work`` while a sampler writes to ``path``; return what it wrote.

    With ``automatic_collection`` false, the interpreter's own collections are
    paused for the whole window, so the only collections in it are those
    ``work`` runs. On a long-lived CI worker an automatic full collection can
    take seconds (#4321's own records): one in the window would be a second
    ``gc`` record, and collection time no probe made.
    """
    paused = not automatic_collection and gc.isenabled()
    if paused:
        gc.disable()
    try:
        with path.open("w", encoding="utf-8") as stream:
            sampler = StallSampler(
                stream, worker="probe", context=lambda: ("probe::test", "call"), **options,
            )
            sampler.start()
            try:
                # Let the sampler take its first sample before the stall.
                time.sleep(0.25)
                work()
                # Let it resume and write what it saw.
                time.sleep(0.25)
            finally:
                sampler.stop()
    finally:
        if paused:
            gc.enable()
    return _records(path)


def _sampler_callbacks() -> list:
    return [
        callback for callback in gc.callbacks
        if isinstance(getattr(callback, "__self__", None), StallSampler)
    ]


def _stall_of_the_hold(hold: GilHold, stalls: list[dict]) -> dict:
    """The stall that is the hold :func:`hold_gil` returned.

    A stall covers the hold when it is at least as long, less the handoff.
    ``hold_gil`` repeats a hold that came out short, and a stall includes up
    to one sampling interval besides its hold, so an earlier, shorter hold's
    stall can be long enough to cover the returned one too: holds of 0.9 s and
    0.985 s were stalls of 0.955 s and 1.086 s (#4364). There is at most one
    covering stall per hold made, and the returned hold, made last, is the
    last of them.
    """
    covering = [stall for stall in stalls if stall["wall_s"] >= hold.wall - HANDOFF_SECONDS]
    assert 1 <= len(covering) <= hold.holds, f"hold {hold}, stalls {stalls}"
    return covering[-1]


def _quarter_calibration(patch: pytest.MonkeyPatch) -> None:
    """Make :func:`hold_gil`'s first hold a quarter of what was asked, so it retries."""
    calibrated = stall_probes._items_for
    patch.setattr(stall_probes, "_items_for", lambda seconds: calibrated(seconds) // 4)


@requires_gil
@pytest.mark.parametrize("retried", [False, True], ids=["first-hold", "retried-hold"])
def test_a_held_gil_is_a_stall_with_advancing_cpu(tmp_path, monkeypatch, retried):
    """The whole hold lands in one stall, and so does its CPU time.

    The sampler cannot sample while the hold keeps the GIL, so its sample
    before the stall precedes the hold's C call and its sample after follows it.
    That holds for the hold ``hold_gil`` returns whether it was its first or a
    retry of one that came out short; ``retried-hold`` makes the first short.
    """
    if retried:
        _quarter_calibration(monkeypatch)
    holds = []
    records = _sampled(
        tmp_path / "stalls.jsonl", lambda: holds.append(hold_gil(STALL_SECONDS)),
    )

    (hold,) = holds
    assert hold.wall >= STALL_SECONDS, holds
    assert hold.cpu >= 0.25, f"the hold barely ran ({holds}); the runner starved it"
    if retried:
        assert hold.holds >= 2, f"the first hold was not short: {holds}"
    assert records[0]["kind"] == "header" and records[-1]["kind"] == "summary", records
    stalls = _of_kind(records, "stall")
    stall = _stall_of_the_hold(hold, stalls)
    assert stall["cpu_s"] >= hold.cpu - HANDOFF_SECONDS, (holds, stall)
    assert stall["late_s"] == pytest.approx(stall["wall_s"] - 0.1, abs=0.002), stall
    assert stall["worker"] == "probe" and stall["pid"] == os.getpid(), stall
    assert (stall["test"], stall["phase"]) == ("probe::test", "call"), stall
    # The longest may be an earlier hold's: the sampler keeps the first of equals.
    assert records[-1]["longest_stall"] == max(stalls, key=lambda s: s["wall_s"]), records[-1]


def test_the_returned_hold_is_matched_to_its_own_stall():
    """#4364's own values: a short first hold whose stall covers the second.

    The first hold came out under 0.9 s and was a stall of 0.955 s; the
    second, the one returned, was 0.985 s and a stall of 1.086 s. Both stalls
    are at least 0.985 s less the handoff.
    """
    first, second = {"wall_s": 0.955, "cpu_s": 0.902}, {"wall_s": 1.086, "cpu_s": 1.02}

    assert _stall_of_the_hold(GilHold(0.985, 0.98, 2), [first, second]) is second
    assert _stall_of_the_hold(GilHold(0.985, 0.98, 1), [second]) is second
    # A short stall before it, as a short first hold usually is, covers nothing.
    assert _stall_of_the_hold(GilHold(0.985, 0.98, 2), [{"wall_s": 0.7}, second]) is second
    with pytest.raises(AssertionError):
        # One hold cannot be two stalls: the sampler split it, or made one up.
        _stall_of_the_hold(GilHold(0.985, 0.98, 1), [first, second])
    with pytest.raises(AssertionError):
        _stall_of_the_hold(GilHold(0.985, 0.98, 3), [first, second, second, second])
    with pytest.raises(AssertionError):
        # No stall holds the whole hold.
        _stall_of_the_hold(GilHold(0.985, 0.98, 2), [first | {"wall_s": 0.9}])


@pytest.mark.skipif(
    not hasattr(signal, "SIGSTOP"), reason="this platform cannot stop a process",
)
def test_a_stopped_process_is_a_stall_with_frozen_cpu(tmp_path):
    """A child whose sampler is idle is stopped and resumed by this test.

    The sampler itself sends no signal: the test stops its own child.
    """
    path = tmp_path / "stalls.jsonl"
    child = subprocess.Popen(
        [
            sys.executable, "-c",
            textwrap.dedent(
                """
                import sys
                from tests.shared.stall_sampler import StallSampler

                with open(sys.argv[1], "w", encoding="utf-8") as stream:
                    sampler = StallSampler(stream, worker="stopped")
                    sampler.start()
                    print("sampling", flush=True)
                    sys.stdin.readline()
                    sampler.stop()
                """
            ),
            str(path),
        ],
        cwd=PROJECT_ROOT,
        env=child_pytest_env(),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert child.stdout.readline() == "sampling\n"
        time.sleep(0.25)
        os.kill(child.pid, signal.SIGSTOP)
        stopped = time.monotonic()
        try:
            time.sleep(STALL_SECONDS)
        finally:
            os.kill(child.pid, signal.SIGCONT)
        stopped = time.monotonic() - stopped
        time.sleep(0.25)
        child.communicate("stop\n", timeout=CHILD_TIMEOUT_SECONDS)
    finally:
        if child.poll() is None:
            child.kill()
            child.wait()
    assert child.returncode == 0

    records = _records(path)
    stalls = [
        stall for stall in _of_kind(records, "stall")
        if stall["wall_s"] >= stopped - 0.1 - SLACK_SECONDS
    ]
    assert len(stalls) == 1, (stopped, records)
    (stall,) = stalls
    assert stall["cpu_s"] <= FROZEN_CPU_SECONDS, stall
    assert stall["worker"] == "stopped" and stall["pid"] == child.pid, stall
    assert stall["test"] is None and stall["phase"] is None, stall


def test_a_slow_collection_is_a_gc_record(tmp_path):
    slow_collections = []
    records = _sampled(
        tmp_path / "stalls.jsonl",
        lambda: slow_collections.append(collect_slowly(SLOW_COLLECTION_SECONDS)),
        automatic_collection=False,
    )

    ((duration, _),) = slow_collections
    collections_ = _of_kind(records, "gc")
    assert len(collections_) == 1, (slow_collections, records)
    (collection,) = collections_
    assert collection["duration_s"] == pytest.approx(duration, abs=SLACK_SECONDS), collection
    assert collection["generation"] == 2, collection
    assert collection["thread"] == threading.current_thread().name, collection
    assert collection["worker"] == "probe" and collection["pid"] == os.getpid(), collection
    assert (collection["test"], collection["phase"]) == ("probe::test", "call"), collection
    summary = records[-1]
    assert summary["slow_collections"] == 1 and summary["longest_collection"] == collection
    assert summary["collections"] >= 1 and summary["gc_s"] >= duration - SLACK_SECONDS


@requires_gil
@pytest.mark.parametrize("finalizers", [1, 2], ids=["one-finalizer", "two-finalizers"])
def test_a_stall_during_a_collection_carries_the_collection_time(tmp_path, finalizers):
    """What "CPU advancing with a slow-collection record" looks like.

    One collection can be several stalls. Its finalizers and gc callbacks are
    Python bytecode, where the interpreter can hand the GIL to the sampler: on
    CI a long-lived worker's collection traversed its heap for ~2 s, then its
    finalizer's bytecode let the sampler in, and one 3.6 s collection was two
    stalls (#4321, run 47029416189). Two finalizers make that split here, most
    times. So this asserts what holds however the collection is split: each
    finalizer's hold, one C call, lies in a stall that carries it as collection
    and CPU time; every stall was the collection; and together they carry no
    more collection time than it took. A stall that ended with the collection
    still running carries what it had run so far.
    """
    slow_collections = []
    records = _sampled(
        tmp_path / "stalls.jsonl",
        lambda: slow_collections.append(
            collect_slowly(GIL_COLLECTION_SECONDS, holding_the_gil=True, finalizers=finalizers),
        ),
        automatic_collection=False,
    )

    ((_, holds),) = slow_collections
    assert len(holds) == finalizers, slow_collections
    assert min(wall for wall, _ in holds) >= STALL_SIZED_HOLD_SECONDS, (
        f"a hold came out too short to be a stall by itself: {slow_collections}"
    )
    (collection,) = _of_kind(records, "gc")
    assert collection["generation"] == 2, collection
    assert collection["duration_s"] >= sum(wall for wall, _ in holds) - SLACK_SECONDS, (
        slow_collections, collection,
    )
    stalls = _of_kind(records, "stall")
    context = f"collection {collection}, holds {holds}, stalls {stalls}"
    for stall in stalls:
        # Each was the collection, but for at most one sampling interval
        # before it began; and none carries more collection time than it took.
        assert stall["wall_s"] - NOT_COLLECTING_SECONDS <= stall["gc_s"], context
        assert stall["gc_s"] <= stall["wall_s"] + SLACK_SECONDS, context
    assert sum(stall["gc_s"] for stall in stalls) <= collection["duration_s"] + SLACK_SECONDS, (
        context
    )
    for wall, cpu in holds:
        assert any(
            stall["gc_s"] >= wall - HANDOFF_SECONDS and stall["cpu_s"] >= cpu - HANDOFF_SECONDS
            for stall in stalls
        ), f"no stall carries the hold ({wall:.3f} s, {cpu:.3f} s CPU): {context}"


def test_records_past_the_limit_are_counted_and_not_written(tmp_path):
    records = _sampled(
        tmp_path / "stalls.jsonl",
        lambda: [gc.collect() for _ in range(5)],
        slow_collection=0.0,
        max_records=3,
    )

    assert len(records) == 5, records
    assert records[0]["kind"] == "header" and records[-1]["kind"] == "summary", records
    summary = records[-1]
    assert summary["records_written"] == 3
    assert summary["slow_collections"] >= 5
    assert summary["records_dropped"] == summary["stalls"] + summary["slow_collections"] - 3


def test_a_stall_that_spans_two_tests_names_both(tmp_path):
    with (tmp_path / "stalls.jsonl").open("w", encoding="utf-8") as stream:
        sampler = StallSampler(stream, worker="probe")
        before = stall_sampler._Sample(10.0, 1.0, 1000.0, 0.5, 3, ("a.py::test_a", "teardown"))
        after = stall_sampler._Sample(11.0, 1.0, 1001.0, 0.5, 3, ("a.py::test_b", "setup"))
        sampler._record_stall(before, after)
        same = after._replace(context=before.context)
        sampler._record_stall(before, same)
    spanning, within = _records(tmp_path / "stalls.jsonl")
    assert (spanning["test"], spanning["phase"]) == ("a.py::test_a", "teardown"), spanning
    assert (spanning["test_at_end"], spanning["phase_at_end"]) == ("a.py::test_b", "setup")
    assert "test_at_end" not in within and "phase_at_end" not in within, within
    assert (spanning["wall_s"], spanning["cpu_s"], spanning["gc_s"]) == (1.0, 0.0, 0.0)


def test_a_stall_while_the_sampler_writes_is_not_lost(tmp_path):
    """Nothing between two samples falls outside both gaps.

    Another thread can take the GIL while the sampler writes its previous
    records, and keep it. Had the sampler sampled again after writing, that
    whole stall would lie between two samples and never be recorded: the
    held-GIL test above missed its stall in 2 of 15 runs that way. Here the
    sampler's first tick is held up for a known time instead.
    """
    held_up = []

    class HeldUpOnce(StallSampler):
        def _tick(self, previous, current):
            super()._tick(previous, current)
            if not held_up:
                held_up.append(current.monotonic)
                time.sleep(STALL_SECONDS)

    path = tmp_path / "stalls.jsonl"
    with path.open("w", encoding="utf-8") as stream:
        sampler = HeldUpOnce(stream, worker="probe")
        sampler.start()
        try:
            time.sleep(STALL_SECONDS + 0.4)
        finally:
            sampler.stop()

    (stall,) = _of_kind(_records(path), "stall")
    assert stall["wall_s"] >= STALL_SECONDS, stall
    assert stall["cpu_s"] <= FROZEN_CPU_SECONDS, stall


def test_stopping_removes_the_callback_and_ends_the_thread(tmp_path):
    with (tmp_path / "stalls.jsonl").open("w", encoding="utf-8") as stream:
        sampler = StallSampler(stream, worker="probe")
        sampler.start()
        try:
            assert sampler.thread.is_alive()
            assert sampler.thread.name == THREAD_NAME and sampler.thread.daemon
            assert [callback.__self__ for callback in _sampler_callbacks()].count(sampler) == 1
        finally:
            sampler.stop()
    assert not sampler.thread.is_alive()
    assert sampler not in [callback.__self__ for callback in _sampler_callbacks()]


def test_the_sampler_uses_no_faulthandler_signal_or_helper_process():
    """rv-4321-1: the hang backstop owns faulthandler's one timer.

    ``tests/unit/test_ci_timeout_budget.py`` checks the same at run time.
    """
    forbidden = {"faulthandler", "signal", "subprocess", "multiprocessing"}
    tree = ast.parse(Path(stall_sampler.__file__).read_text(encoding="utf-8"))
    used = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            used.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            used.add(node.module.split(".")[0])
        elif isinstance(node, ast.Name):
            used.add(node.id)
    assert not used & forbidden, used & forbidden


def test_this_session_installs_the_diagnostic_only_when_asked(pytestconfig):
    """``tests/conftest.py`` registers it exactly when the variable names a directory."""
    asked = bool(os.environ.get(ENV_VAR))
    assert pytestconfig.pluginmanager.has_plugin(PLUGIN_NAME) is asked
    assert bool([t for t in threading.enumerate() if t.name == THREAD_NAME]) is asked
    assert bool(_sampler_callbacks()) is asked


class _ReplacedClock:
    """A fake a test puts on the ``time`` module, recording who reads it.

    With ``values`` it hands them out one per call and then runs out, as
    ``test_clean_install_local_cleanup``'s ``time.monotonic`` does; without, it
    returns 0.0 every time, as ``test_ssrf_guard``'s does. Only the test's own
    thread and the sampler's are recorded and served from ``values``: a thread
    an earlier test left running in this worker is not what this test
    measures, and must not use up the test's values.
    """

    def __init__(self, values: list[float] | None = None) -> None:
        self._values = None if values is None else iter(values)
        self._owner = threading.current_thread()
        #: Set while the test reads the clock itself.
        self.test_reading = False
        #: Who read it: "the test", "the sampler", or "the test's thread
        #: outside its own reads" (a gc callback running on it).
        self.reads: list[str] = []

    def __call__(self) -> float:
        thread = threading.current_thread()
        if thread.name == THREAD_NAME:
            self.reads.append("the sampler")
        elif thread is self._owner:
            self.reads.append(
                "the test" if self.test_reading else "the test's thread outside its own reads"
            )
        else:
            return 0.0
        return 0.0 if self._values is None else next(self._values)


def _replace_clocks(patch: pytest.MonkeyPatch) -> dict[str, _ReplacedClock]:
    clocks = {
        "monotonic": _ReplacedClock(FAKE_MONOTONIC),
        "process_time": _ReplacedClock(),
        "time": _ReplacedClock(),
    }
    for name, clock in clocks.items():
        patch.setattr(time, name, clock)
    return clocks


def test_a_test_that_replaces_the_clocks_neither_feeds_nor_loses_them_to_the_sampler(tmp_path):
    """Tests replace ``time.monotonic`` and others on the module for their length.

    Read through the module, those fakes reached the sampling thread and the
    gc callback, which run during every test. A consuming fake ended the
    sampling thread on ``StopIteration``, after which every stall went unseen
    and the summary still said "no stall"; a constant one made a 19-day stall;
    and a collection on the test's thread took the test's own fake readings
    from it. The window here spans the sampler's samples and a collection
    (every one is timed and written, ``slow_collection=0.0``), and the sampler
    runs across both of its edges.
    """
    path = tmp_path / "stalls.jsonl"
    with path.open("w", encoding="utf-8") as stream:
        sampler = StallSampler(stream, worker="probe", slow_collection=0.0)
        began = time.monotonic()
        sampler.start()
        try:
            time.sleep(0.25)
            with pytest.MonkeyPatch.context() as patch:
                clocks = _replace_clocks(patch)
                gc.collect()
                time.sleep(SAMPLES_IN_THE_WINDOW * SAMPLE_INTERVAL_SECONDS)
                clocks["monotonic"].test_reading = True
                try:
                    own = [time.monotonic() for _ in FAKE_MONOTONIC]
                except StopIteration:
                    own = None
            alive = sampler.thread.is_alive()
            time.sleep(0.25)
        finally:
            summary = sampler.stop()
        elapsed = time.monotonic() - began

    reads = {name: clock.reads for name, clock in clocks.items()}
    assert reads == {
        "monotonic": ["the test"] * len(FAKE_MONOTONIC), "process_time": [], "time": [],
    }, reads
    assert own == FAKE_MONOTONIC, own
    assert alive and summary["sampler_ended_early"] is None, summary
    records = _records(path)
    assert summary["slow_collections"] >= 1 and _of_kind(records, "gc"), records
    for record in _of_kind(records, "stall"):
        # A real stall could happen on a loaded runner; one made of a fake
        # reading cannot fit in the time this test took.
        assert 0 < record["wall_s"] <= elapsed, (elapsed, record)
    for record in _of_kind(records, "gc"):
        assert 0 <= record["duration_s"] <= elapsed, (elapsed, record)
        assert record["ended_utc"] >= records[0]["started_utc"], (records[0], record)


def test_starting_and_stopping_read_no_clock_a_test_replaced(tmp_path):
    """The header and summary are written at a session's edges, inside no test.

    They still must not read a replaced clock: a test that starts its own
    sampler, as these do, would have its fake readings taken.
    """
    with pytest.MonkeyPatch.context() as patch:
        clocks = _replace_clocks(patch)
        with (tmp_path / "stalls.jsonl").open("w", encoding="utf-8") as stream:
            sampler = StallSampler(stream, worker="probe")
            sampler.start()
            sampler.stop()

    reads = {name: clock.reads for name, clock in clocks.items()}
    assert reads == {"monotonic": [], "process_time": [], "time": []}, reads


def test_a_sampler_that_ends_early_says_so(tmp_path, monkeypatch):
    """A sampling thread that died must not read as one that saw no stall.

    Its error still reaches ``threading.excepthook``; its summary, and the
    terminal line made from it, say first that it ended and when.
    """
    died = []
    monkeypatch.setattr(threading, "excepthook", died.append)
    samples = []

    def context():
        samples.append(None)
        if len(samples) > 3:
            raise RuntimeError("reading the running test failed")
        return "probe::test", "call"

    path = tmp_path / "stalls.jsonl"
    with path.open("w", encoding="utf-8") as stream:
        sampler = StallSampler(stream, worker="probe", context=context)
        sampler.start()
        sampler.thread.join(CHILD_TIMEOUT_SECONDS)
        assert not sampler.thread.is_alive(), "the sampler outlived its failing context"
        summary = sampler.stop()

    assert [hook.exc_type for hook in died] == [RuntimeError], died
    ended = summary["sampler_ended_early"]
    assert ended is not None and ended["error"] == "RuntimeError", summary
    assert (ended["last_test"], ended["last_phase"]) == ("probe::test", "call"), ended
    assert ended["ended_utc"] >= _records(path)[0]["started_utc"], ended
    assert _records(path)[-1] == summary
    line = summary_line("master", {**summary, "path": str(path)})
    assert line.startswith(
        f"master (pid {os.getpid()}): SAMPLER ENDED EARLY (RuntimeError) at {ended['ended_utc']}, "
        "last sampling in probe::test (call): no stall after that was seen; "
    ), line


def test_the_sampler_reads_no_clock_through_the_time_module():
    """Every clock is bound at import, the stall path's included.

    The cases above put no stall inside a replaced clock's window, so a clock
    read added where a stall is recorded would pass them.
    """
    tree = ast.parse(Path(stall_sampler.__file__).read_text(encoding="utf-8"))
    imported = {
        alias.name for node in ast.walk(tree) if isinstance(node, ast.Import)
        for alias in node.names
    }
    assert not imported & {"time", "json"}, imported


# -- The plugin, in a child pytest -------------------------------------------

CHILD_CONFTEST = textwrap.dedent(
    """
    import gc
    import json
    import os
    import threading

    from tests.shared import stall_probes, stall_sampler


    def pytest_configure(config):
        stall_sampler.register(config)


    def pytest_unconfigure(config):
        # After every pytest_sessionfinish: what the sampler left running.
        report = {
            "threads": [
                thread.name for thread in threading.enumerate()
                if thread.name == stall_sampler.THREAD_NAME
            ],
            "callbacks": sum(
                isinstance(getattr(callback, "__self__", None), stall_sampler.StallSampler)
                for callback in gc.callbacks
            ),
        }
        path = config.rootpath / f"unconfigured-{os.getpid()}.json"
        path.write_text(json.dumps(report), encoding="utf-8")
    """
)

SAMPLED_PROBES = textwrap.dedent(
    f"""
    import gc
    import threading
    import time

    import pytest

    from tests.shared import stall_probes, stall_sampler
    from tests.shared.stall_probes import collect_slowly, hold_gil


    @pytest.fixture
    def collects_slowly_in_teardown():
        yield
        collect_slowly({SLOW_COLLECTION_SECONDS})


    def test_sampling_while_it_runs():
        threads = [t for t in threading.enumerate() if t.name == stall_sampler.THREAD_NAME]
        assert len(threads) == 1 and threads[0].is_alive() and threads[0].daemon
        assert sum(
            isinstance(getattr(callback, "__self__", None), stall_sampler.StallSampler)
            for callback in gc.callbacks
        ) == 1


    def test_holds_the_gil():
        # Let the sampler take a sample in this phase before the stall.
        time.sleep(0.25)
        hold_gil({STALL_SECONDS})


    def test_collects_slowly(collects_slowly_in_teardown):
        pass
    """
)

UNSAMPLED_PROBES = textwrap.dedent(
    """
    import gc
    import threading

    from tests.shared import stall_probes, stall_sampler


    def test_nothing_is_installed(pytestconfig):
        assert not [t for t in threading.enumerate() if t.name == stall_sampler.THREAD_NAME]
        assert not [
            callback for callback in gc.callbacks
            if isinstance(getattr(callback, "__self__", None), stall_sampler.StallSampler)
        ]
        assert not pytestconfig.pluginmanager.has_plugin(stall_sampler.PLUGIN_NAME)
    """
)


def _run_child(directory: Path, *, probes: str, workers: int) -> str:
    completed = run_child_pytest(
        directory,
        conftest=CHILD_CONFTEST,
        test_file="test_probes.py",
        source=probes,
        args=["test_probes.py", "-p", "xdist", "-n", str(workers), "-v"],
        timeout=CHILD_TIMEOUT_SECONDS,
    )
    return f"exit status {completed.returncode}\n{completed.stdout}"


@pytest.mark.parametrize("setting", [None, ""], ids=["unset", "empty"])
def test_off_by_default_nothing_is_installed(tmp_path, monkeypatch, setting):
    if setting is None:
        monkeypatch.delenv(ENV_VAR, raising=False)
    else:
        monkeypatch.setenv(ENV_VAR, setting)

    output = _run_child(tmp_path, probes=UNSAMPLED_PROBES, workers=0)

    assert output.startswith("exit status 0\n"), output
    assert "stall diagnostic" not in output, output
    assert not list(tmp_path.rglob("stalls-*.jsonl")), output


@pytest.fixture(scope="module", params=[0, 2], ids=["serial", "xdist"])
def sampled_child(request, tmp_path_factory):
    """A child session with the diagnostic on: (output, its directory, workers)."""
    directory = tmp_path_factory.mktemp("sampled")
    diagnostics = directory / "diagnostics"
    with pytest.MonkeyPatch.context() as environment:
        environment.setenv(ENV_VAR, str(diagnostics))
        output = _run_child(directory, probes=SAMPLED_PROBES, workers=request.param)
    return output, directory, request.param


def _files(diagnostics: Path) -> dict[str, list[dict]]:
    """Each process's records, by the worker its file names."""
    files = {}
    for path in diagnostics.glob("stalls-*.jsonl"):
        worker, pid = re.fullmatch(r"stalls-(\w+)-(\d+)\.jsonl", path.name).groups()
        records = _records(path)
        assert {record["worker"] for record in records} == {worker}, path
        assert {record["pid"] for record in records} == {int(pid)}, path
        files[worker] = records
    return files


def test_each_process_writes_a_file_and_a_summary_line(sampled_child):
    output, directory, workers = sampled_child

    assert output.startswith("exit status 0\n"), output
    files = _files(directory / "diagnostics")
    expected = {"master"} if workers == 0 else {f"gw{n}" for n in range(workers)}
    assert set(files) == expected, (files, output)
    runs = {records[0]["run"] for records in files.values()}
    assert len(runs) == 1 and (None in runs) is (workers == 0), runs
    for worker, records in files.items():
        assert records[0]["kind"] == "header", records
        assert records[-1]["kind"] == "summary", records
        assert re.search(
            rf"^{worker} \(pid {records[0]['pid']}\): .* -> .*stalls-{worker}-\d+\.jsonl$",
            output, re.M,
        ), output
    assert f"stall diagnostic (#4321): {directory / 'diagnostics'}" in output, output


def test_records_name_the_test_and_phase_that_was_running(sampled_child):
    output, directory, _ = sampled_child
    records = [r for file in _files(directory / "diagnostics").values() for r in file]

    held = [
        stall for stall in _of_kind(records, "stall")
        if stall["test"] == "test_probes.py::test_holds_the_gil"
    ]
    assert held and {stall["phase"] for stall in held} == {"call"}, records
    assert max(stall["cpu_s"] for stall in held) >= 0.25, held
    (collection,) = [
        record for record in _of_kind(records, "gc")
        if record["test"] == "test_probes.py::test_collects_slowly"
    ]
    assert collection["phase"] == "teardown", collection
    assert collection["duration_s"] >= SLOW_COLLECTION_SECONDS - SLACK_SECONDS, collection


def test_at_session_end_the_sampler_has_stopped_and_its_callback_is_gone(sampled_child):
    output, directory, workers = sampled_child

    # Including test_sampling_while_it_runs: both were there during the session.
    assert re.search(r"^=+ 3 passed", output, re.M), output
    reports = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in directory.glob("unconfigured-*.json")
    ]
    # The controller too, under xdist: it ran no sampler.
    assert len(reports) == (1 if workers == 0 else workers + 1), reports
    assert reports == [{"threads": [], "callbacks": 0}] * len(reports), reports


# -- CI wiring ----------------------------------------------------------------

#: (job, name of its pytest step): the jobs the diagnostic runs in.
SAMPLED_JOBS = [
    ("unit-tests", "Run unit tests"),
    ("integration-tests", "Run integration tests"),
    ("native-postgres-tests", "Run required native PostgreSQL tests"),
]


@pytest.mark.parametrize(("job", "step_name"), SAMPLED_JOBS)
def test_ci_turns_the_diagnostic_on_and_keeps_its_files(job, step_name):
    steps = yaml.safe_load(CI_WORKFLOW.read_text())["jobs"][job]["steps"]
    (run,) = [step for step in steps if step.get("name") == step_name]
    directory = run["env"][ENV_VAR]
    assert directory, run["env"]

    uploads = [
        step for step in steps[steps.index(run) + 1:]
        if step.get("uses", "").startswith("actions/upload-artifact@")
        and directory in str(step["with"]["path"])
    ]
    assert len(uploads) == 1, uploads
    (upload,) = uploads
    assert upload["if"] == "always()", upload
    # unit-shard-coverage downloads every ``unit-shard-*`` artifact as manifests.
    assert upload["with"]["name"].startswith("stall-diagnostics-"), upload
    assert "${{ github.run_attempt }}" in upload["with"]["name"], upload
