"""The Stop owner lease reads one clock, and production injects none (#4340).

``DistributedInvocationRegistry`` and ``OwnerHeartbeat`` take one optional
monotonic clock. The registry passes its clock to the heartbeat it builds and
to every renewal's clock reading, so a lease age never compares instants read
from two clocks. Production passes none, which reads ``time.monotonic()`` at
each use. Tests inject a clock they advance themselves, so the time a real
database commit takes adds no lease age.
"""

import ast
import asyncio
import logging
import re
import threading
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI

# Imported at collection: importing the server configures logging, which
# would drop a test's caplog handler if it happened inside that test.
from kestrel_sovereign import server
from kestrel_sovereign.stop import invocation as invocation_module
from kestrel_sovereign.stop import owner_heartbeat as owner_heartbeat_module
from kestrel_sovereign.stop.owner_heartbeat import LEASE_ENDED
from tests.unit.test_distributed_stop_invocations import (
    _ManualClock,
    _RenewalGate,
    _ReplicaAgent,
    _stop_relay,
    _wait_for,
)
from tests.unit.test_stop_owner_lease import (  # noqa: F401 - the imported fixture
    _DECLINED_GAPS,
    _LEASE,
    _POLL,
    _admit,
    _suffix,
    stop_database,
)

_STOP_OWNER_LEASE_MODULES = (invocation_module, owner_heartbeat_module)


# Every ``time`` function that could stand in for the lease clock.
_TIME_READS = frozenset(
    {"monotonic", "monotonic_ns", "perf_counter", "perf_counter_ns", "time", "time_ns"}
)


def _clock_reads(module) -> list[tuple[int, str | None]]:
    """Every place ``module`` names a ``time`` clock, with its function.

    Each entry is the line and the name of the innermost function holding
    it, or ``None`` at module level. ``from time import monotonic`` and an
    aliased ``import time`` count as well, since either would let a read
    bypass the one clock.
    """

    tree = ast.parse(Path(module.__file__).read_text())
    found: list[tuple[int, str | None]] = []

    def visit(node: ast.AST, function: str | None) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            function = node.name
        if (
            isinstance(node, ast.Attribute)
            and node.attr in _TIME_READS
            and isinstance(node.value, ast.Name)
            and node.value.id == "time"
        ):
            found.append((node.lineno, function))
        if isinstance(node, ast.ImportFrom) and node.module == "time":
            found.append((node.lineno, function))
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "time" and alias.asname not in (None, "time"):
                    found.append((node.lineno, function))
        for child in ast.iter_child_nodes(node):
            visit(child, function)

    visit(tree, None)
    return found


def test_the_lease_modules_read_time_monotonic_only_in_the_one_clock_helper():
    """No lease-age read can bypass the injected clock (#4340, condition 1).

    ``monotonic_now`` is the only place either module reads the time: the
    heartbeat, the registry and each renewal's clock reading go through it
    with the registry's one clock. A new ``time.monotonic()`` anywhere else
    in either module fails this test, whatever it would be used for.
    """

    reads = {module.__name__: _clock_reads(module) for module in _STOP_OWNER_LEASE_MODULES}

    assert reads[invocation_module.__name__] == [], reads
    assert [function for _line, function in reads[owner_heartbeat_module.__name__]] == [
        "monotonic_now"
    ], reads
    assert invocation_module.monotonic_now is owner_heartbeat_module.monotonic_now


# A call whose clock argument this test cannot read: ``*args`` or ``**kwargs``.
_UNREADABLE = object()


@dataclass(frozen=True)
class _ClockTaker:
    """A function in the lease modules that takes the lease clock.

    ``name`` is how a call names it: the function's name, or the class's for
    a constructor. ``owner`` is the class a method belongs to, ``None`` for a
    function or a constructor. ``position`` is where a caller passes the
    clock among its positional arguments, ``None`` when it is keyword-only.
    """

    name: str
    owner: str | None
    position: int | None


def _scoped(tree: ast.AST):
    """Every node with the innermost function holding it, the class whose
    body holds it directly, and the innermost class holding it at any depth."""

    def visit(node, function, direct, enclosing):
        yield node, function, direct, enclosing
        if isinstance(node, ast.ClassDef):
            direct = enclosing = node.name
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            function, direct = node, None
        for child in ast.iter_child_nodes(node):
            yield from visit(child, function, direct, enclosing)

    yield from visit(tree, None, None, None)


def _is_lease_clock(argument: ast.arg) -> bool:
    """A parameter named ``clock`` typed as the lease clock. Elsewhere in
    these modules ``clock`` names a ``_ClockReading``, which is not one."""

    return (
        argument.arg == "clock"
        and argument.annotation is not None
        and "MonotonicClock" in ast.unparse(argument.annotation)
    )


def _takes_lease_clock(function) -> bool:
    arguments = function.args
    return any(
        _is_lease_clock(argument)
        for argument in (
            *arguments.posonlyargs,
            *arguments.args,
            *arguments.kwonlyargs,
        )
    )


def _clock_taker(function, method_of: str | None) -> _ClockTaker | None:
    if not _takes_lease_clock(function):
        return None
    positional = [*function.args.posonlyargs, *function.args.args]
    static = any(
        isinstance(decorator, ast.Name) and decorator.id == "staticmethod"
        for decorator in function.decorator_list
    )
    if method_of is not None and not static:
        positional = positional[1:]  # ``self`` or ``cls``
    position = next(
        (index for index, argument in enumerate(positional) if _is_lease_clock(argument)),
        None,
    )
    if function.name == "__init__":
        return _ClockTaker(method_of, None, position)
    return _ClockTaker(function.name, method_of, position)


def _calls_the_taker(receiver: ast.AST | None, owner: str, enclosing: str | None) -> bool:
    """Whether a call on ``receiver`` calls ``owner``'s method: through
    ``self`` or ``cls`` inside it, the class itself, or an instance just built."""

    if isinstance(receiver, ast.Name):
        return receiver.id == owner or (
            receiver.id in ("self", "cls") and enclosing == owner
        )
    return (
        isinstance(receiver, ast.Call)
        and isinstance(receiver.func, ast.Name)
        and receiver.func.id == owner
    )


def _clock_argument(call: ast.Call, taker: _ClockTaker):
    """The expression ``call`` passes as the lease clock, ``None`` when it
    passes none, or ``_UNREADABLE``."""

    for keyword in call.keywords:
        if keyword.arg == "clock":
            return keyword.value
        if keyword.arg is None:
            return _UNREADABLE
    if taker.position is None:
        return None
    for argument in call.args[: taker.position + 1]:
        if isinstance(argument, ast.Starred):
            return _UNREADABLE
    if len(call.args) > taker.position:
        return call.args[taker.position]
    return None


def _rebinds_clock(function) -> bool:
    return any(
        isinstance(node, ast.Name)
        and node.id == "clock"
        and not isinstance(node.ctx, ast.Load)
        for node in ast.walk(function)
    )


def _clock_argument_problem(argument, function) -> str | None:
    """Why ``argument`` is not the registry's one clock, or ``None``.

    The one clock reaches a call only as ``self._clock``, which each
    constructor takes from its own ``clock`` (checked separately), or as the
    calling function's own lease ``clock`` parameter, never rebound.
    """

    if argument is None:
        return "passes no clock, so it reads time.monotonic()"
    if argument is _UNREADABLE:
        return "passes its clock where this test cannot read it"
    if (
        isinstance(argument, ast.Attribute)
        and argument.attr == "_clock"
        and isinstance(argument.value, ast.Name)
        and argument.value.id == "self"
    ):
        return None
    if isinstance(argument, ast.Name) and argument.id == "clock":
        if function is None or not _takes_lease_clock(function):
            return "passes a `clock` that is not its function's lease clock"
        if _rebinds_clock(function):
            return f"passes `clock` after {function.name} rebinds it"
        return None
    return f"passes {ast.unparse(argument)} as its clock"


def test_every_call_that_takes_the_lease_clock_passes_the_one_clock():
    """No call into the lease clock path drops or replaces the registry's
    clock (#4340, condition 1).

    Every call in the two lease modules to a function or constructor that
    takes the lease clock (``monotonic_now``, ``_ClockReading.read``, the
    renewal path, ``OwnerHeartbeat``) passes it, as ``self._clock`` or as the
    caller's own ``clock`` parameter. A call that passes ``None``, any other
    value, or nothing, reads ``time.monotonic()`` or a second clock for a
    lease age, and fails here, on whichever path it lies: the renewal that
    changed no row included.
    """

    trees = {
        module.__name__: ast.parse(Path(module.__file__).read_text())
        for module in _STOP_OWNER_LEASE_MODULES
    }
    defined: Counter[str] = Counter()
    takers: dict[str, _ClockTaker] = {}
    for tree in trees.values():
        for node, _function, direct, _enclosing in _scoped(tree):
            if isinstance(node, ast.ClassDef):
                defined[node.name] += 1
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            defined[node.name] += 1
            taker = _clock_taker(node, direct)
            if taker is not None:
                assert taker.name not in takers, taker
                takers[taker.name] = taker
    # A new function taking the clock joins this set deliberately; one that
    # stopped being found here would mean the scan no longer sees the path.
    assert set(takers) == {
        "monotonic_now",
        "read",
        "poll_owner",
        "_renew_owner",
        "_renewal_declined",
        "OwnerHeartbeat",
        "DistributedInvocationRegistry",
    }, takers

    violations: list[str] = []
    checked: Counter[str] = Counter()
    holders: set[str] = set()
    for module_name, tree in trees.items():
        for node, function, _direct, enclosing in _scoped(tree):
            if isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                for target in targets:
                    if not (
                        isinstance(target, ast.Attribute)
                        and target.attr == "_clock"
                        and isinstance(target.value, ast.Name)
                        and target.value.id == "self"
                    ):
                        continue
                    if (
                        isinstance(node, (ast.Assign, ast.AnnAssign))
                        and function is not None
                        and function.name == "__init__"
                        and _takes_lease_clock(function)
                        and not _rebinds_clock(function)
                        and isinstance(node.value, ast.Name)
                        and node.value.id == "clock"
                    ):
                        holders.add(enclosing)
                    else:
                        violations.append(
                            f"{module_name}:{node.lineno}: self._clock is set "
                            "other than from its constructor's own clock"
                        )
            if not isinstance(node, ast.Call):
                continue
            callee = node.func
            if isinstance(callee, ast.Name):
                name, receiver = callee.id, None
            elif isinstance(callee, ast.Attribute):
                name, receiver = callee.attr, callee.value
            else:
                continue
            taker = takers.get(name)
            if taker is None:
                continue
            if (
                taker.owner is not None
                and defined[name] > 1
                and not _calls_the_taker(receiver, taker.owner, enclosing)
            ):
                # Another class's method of that name, such as the lease
                # store's ``read``.
                continue
            checked[name] += 1
            problem = _clock_argument_problem(_clock_argument(node, taker), function)
            if problem is not None:
                violations.append(f"{module_name}:{node.lineno}: {name}(...) {problem}")

    assert not violations, "\n".join(violations)
    assert holders == {"OwnerHeartbeat", "DistributedInvocationRegistry"}, holders
    # Every taker but the registry, which only the server constructs, is
    # called inside these modules, and each such call was checked.
    assert set(checked) == set(takers) - {"DistributedInvocationRegistry"}, checked
    # ``read`` is checked on both renewal paths, the declined one included.
    assert checked["read"] == 2, checked


def test_without_a_clock_the_helper_reads_time_monotonic_at_each_call(monkeypatch):
    """The default reads ``time.monotonic()`` when called, never a function
    bound when the module was imported (#4340, condition 2)."""

    # Only the module's own ``time`` name is replaced, so ``time.monotonic``
    # itself, which ``loop.time()`` and every other module read, is never
    # touched. The fake answers only this thread: a leftover heartbeat
    # thread elsewhere in the worker, which reads through that name, keeps
    # the real clock. A function bound at import ignores the replacement
    # and fails here.
    readings = iter([10.0, 20.0])
    this_thread = threading.get_ident()
    real_monotonic = time.monotonic

    def monotonic() -> float:
        if threading.get_ident() != this_thread:
            return real_monotonic()
        return next(readings)

    with monkeypatch.context() as patched:
        patched.setattr(
            owner_heartbeat_module, "time", SimpleNamespace(monotonic=monotonic)
        )
        assert owner_heartbeat_module.monotonic_now(None) == 10.0
        assert owner_heartbeat_module.monotonic_now(None) == 20.0
    assert owner_heartbeat_module.time is time
    assert owner_heartbeat_module.monotonic_now(lambda: 7.5) == 7.5


def test_the_manual_clock_is_safe_to_read_from_another_thread():
    """The heartbeat reads the test's clock on its own thread (#4340,
    condition 4): every read sees a whole instant, never one that went back."""

    clock = _ManualClock(start=0.0)
    steps = 20_000
    stop = threading.Event()
    went_back: list[tuple[float, float]] = []
    seen: list[float] = []

    def read() -> None:
        last = clock()
        while not stop.is_set():
            now = clock()
            if now < last:
                went_back.append((last, now))
            last = now
        seen.append(last)

    reader = threading.Thread(target=read)
    reader.start()
    try:
        for _ in range(steps):
            clock.advance(0.25)
    finally:
        stop.set()
        reader.join(10)
    assert not reader.is_alive()
    assert not went_back, went_back
    (last,) = seen
    assert last <= clock() == steps * 0.25
    with pytest.raises(ValueError):
        clock.advance(-0.25)
    with pytest.raises(ValueError):
        clock.move_to(clock() - 1.0)


@pytest.mark.asyncio
@pytest.mark.timeout(60)
async def test_every_lease_age_is_read_by_the_one_injected_clock(
    stop_database,  # noqa: F811 - the imported fixture
    monkeypatch,
    caplog,
):
    """Every instant the registry and its heartbeat judge the lease by is a
    reading of the injected clock, and only that clock ages the lease.

    The clock starts a billion seconds from ``time.monotonic()``. A lease
    age taken between it and the real clock would fence at once, or never,
    and an instant read from the real clock would not equal any instant the
    test set. While the clock stands still, real renewals, however slow,
    age nothing; one lease of it ages the lease by exactly one lease.
    """

    caplog.set_level(logging.ERROR, logger="kestrel_sovereign.stop.invocation")
    clock = _ManualClock()
    start = clock()
    assert abs(start - time.monotonic()) > 1_000_000
    gate = _RenewalGate(monkeypatch)
    _database, _store, registry = await stop_database.owner(clock=clock)
    heartbeat = registry._heartbeat
    generation_id = await _admit(registry, _ReplicaAgent(f"did:test:clock-{_suffix()}"))
    try:
        # The registry folds renewals that read the clocks, while the clock
        # stands still at ``start``.
        await _wait_for(lambda: registry._clock_gaps is not None)
        await asyncio.sleep(10 * _POLL)
        renewal = heartbeat.latest_renewed()
        assert heartbeat.launched_at == start
        assert renewal.started == renewal.finished == start, renewal
        assert all(seconds == 0.0 for _phase, seconds in renewal.phases), renewal
        assert renewal.poll.clock.monotonic == start, renewal.poll.clock
        assert registry._active[generation_id].admitted_at == start
        assert registry._renewed_at[generation_id] == start
        assert registry._observed_at == start
        assert registry._clock_gaps.monotonic_seconds == 0.0
        assert registry.owner_lifecycle_status == "healthy"
        assert not registry.fences, registry.fences

        # A quarter lease of the clock: the heartbeat's next renewal begins
        # at it, and the registry folds that in.
        moved = clock.advance(_LEASE / 4)
        await _wait_for(lambda: registry._renewed_at[generation_id] == moved)
        assert heartbeat.latest_renewed().poll.clock.monotonic == moved
        assert not registry.fences, registry.fences

        # Park a renewal that began at ``moved``; then one lease of the clock
        # and nothing else ages the lease, by exactly one lease.
        await gate.close()
        await _stop_relay(registry)
        registry._observe_owner_heartbeat()
        assert registry._observed_at == moved
        assert not registry._lease_lost, registry.owner_fence_reason
        fenced_at = clock.advance(_LEASE)
        registry._observe_owner_heartbeat()
        assert registry._lease_lost
        assert registry._candidate_since == fenced_at
        reason = registry.fences[0][1]
        lapse = re.match(
            r"owner lease not renewed for ([0-9.]+) s \(lease is ([0-9.]+) s\): "
            r"its renewal has been in flight for ([0-9.]+) s; between the last "
            r"two observed renewals the wall clock moved [+-][0-9.]+ s and the "
            r"monotonic clock ([+-][0-9.]+) s",
            reason,
        )
        assert lapse is not None, reason
        assert float(lapse.group(1)) == float(lapse.group(2)) == _LEASE, reason
        assert float(lapse.group(3)) == _LEASE, reason
        assert 0.0 <= float(lapse.group(4)) <= _LEASE, reason
        observed = re.search(
            r"The registry last observed the owner heartbeat ([0-9.]+) s earlier",
            "\n".join(record.getMessage() for record in caplog.records),
        )
        assert observed is not None
        assert float(observed.group(1)) == _LEASE

        # The heartbeat renews the next identity at the clock's instant, and
        # ownership is re-established under it.
        gate.open()
        async with registry._registration_lock:
            await registry._reacquire_owner_lease()
        assert not registry._lease_lost, registry.owner_fence_reason
        assert registry.owner_epoch == 2
        assert heartbeat.latest_accepted(registry._owner_id).started == fenced_at
    finally:
        gate.release()


@pytest.mark.asyncio
@pytest.mark.timeout(60)
async def test_a_renewal_that_changed_no_row_reads_the_one_injected_clock(
    stop_database,  # noqa: F811 - the imported fixture
):
    """The clock reading a declined renewal takes is the injected clock's
    too (#4340, condition 1).

    A renewal that changed no row reads the clocks after its read-back
    (#4300), on a path of its own. Its monotonic side is the instant the
    test set, and the fence names a monotonic gap of exactly zero from the
    last observed renewal: one read from ``time.monotonic()`` would be about
    a billion seconds away.
    """

    clock = _ManualClock()
    _database, store, registry = await stop_database.owner(clock=clock)
    heartbeat = registry._heartbeat
    owner_id = registry._owner_id
    generation_id = await _admit(
        registry, _ReplicaAgent(f"did:test:clock-declined-{_suffix()}")
    )
    await _wait_for(lambda: registry._clock_gaps is not None)
    moved = clock.advance(_LEASE / 4)
    # The registry has observed a renewal that read the clock at ``moved``.
    await _wait_for(lambda: registry._renewed_at[generation_id] == moved)
    assert not registry.fences, registry.fences

    await store.lease_db.execute(
        "UPDATE stop_owner_leases SET ended_at = renewed_at WHERE owner_id = ?",
        (owner_id,),
    )
    await _wait_for(lambda: bool(registry.fences))

    over = heartbeat.lease_over(owner_id).over
    assert over.outcome == LEASE_ENDED, over
    assert over.clock is not None, over
    assert over.clock.monotonic == moved == clock(), over.clock
    reason = registry.fences[0][1]
    assert reason.startswith("owner lease was declared ended"), reason
    # Only the monotonic side is injected; the wall gap is the database's real
    # clock. A real stall of a second or more between the two renewals (a slow
    # commit, a GC pause on a CI runner) therefore moves the wall gap past the
    # frozen monotonic gap by the discontinuity threshold, and the reason gains
    # ": clock discontinuity". That suffix is about the wall clock, not about
    # which clock the monotonic reading came from, so it is allowed here.
    gaps = re.search(_DECLINED_GAPS + r"(?:: clock discontinuity)?$", reason)
    assert gaps is not None, reason
    assert float(gaps.group(2)) == 0.0, reason


@pytest.mark.asyncio
@pytest.mark.timeout(60)
async def test_the_servers_registry_and_its_heartbeat_are_given_no_clock(
    tmp_path, monkeypatch
):
    """Production never injects a clock (#4340, condition 3): the registry
    the server builds, and the heartbeat it starts, read ``time.monotonic()``.
    """

    from kestrel_sovereign.host_features import storage

    path = tmp_path / "host-stop-receipts.db"
    monkeypatch.setenv("KESTREL_DB_BACKEND", "sqlite")
    monkeypatch.setattr(storage, "prepare_host_database", lambda: path)
    monkeypatch.setattr(
        storage, "validate_sqlite_family_private", lambda _path, **_label: None
    )
    app = FastAPI()
    await server._initialize_stop_receipts(app)
    try:
        registry = app.state.distributed_invocation_registry
        assert registry is not None, app.state.stop_receipt_store_error
        heartbeat = registry._heartbeat
        assert registry._clock is None
        assert heartbeat._clock is None
        await _wait_for(lambda: heartbeat.latest_renewed() is not None)
        renewal = heartbeat.latest_renewed()
        assert abs(time.monotonic() - renewal.started) < 60, renewal
        assert abs(time.monotonic() - renewal.poll.clock.monotonic) < 60, renewal
    finally:
        await server._shutdown_stop_receipts(app)
