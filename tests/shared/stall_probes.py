"""Deterministic stalls for the stall sampler's tests (#4321).

``tests/shared/stall_sampler.py`` reads a held GIL, a slow garbage collection
and a stopped process apart by the CPU time a stall used. These make the first
two on demand, and measure what they made; a test makes the third by stopping a
child process of its own.
"""

from __future__ import annotations

import collections
import functools
import gc
import itertools
import time
from typing import NamedTuple

#: How many items a calibration run consumes: a few milliseconds' worth.
_CALIBRATION_ITEMS = 2_000_000
#: How many calibration runs :func:`_items_for` takes the fastest of. A slow
#: run makes every hold short: a short burst of work can run at half the speed
#: of a long one (a lower clock, or an efficiency core it then leaves).
_CALIBRATION_RUNS = 10
#: How many times :func:`hold_gil` retries a hold that came out too short.
_HOLD_ATTEMPTS = 3

# ``deque(iterator, maxlen=0)`` drains an iterator inside one C call that never
# returns to the interpreter, so no other thread can take the GIL until it ends.
_consume = functools.partial(collections.deque, maxlen=0)


def _timed(items: int) -> float:
    began = time.perf_counter()
    _consume(itertools.repeat(None, items))
    return time.perf_counter() - began


def _items_for(seconds: float) -> int:
    """How many items one :func:`_consume` call takes about ``seconds`` on."""
    fastest = min(_timed(_CALIBRATION_ITEMS) for _ in range(_CALIBRATION_RUNS))
    return max(1, int(seconds / max(fastest, 1e-9) * _CALIBRATION_ITEMS))


class GilHold(NamedTuple):
    """What :func:`hold_gil` measured."""

    #: ``time.monotonic()`` seconds around the last hold.
    wall: float
    #: ``time.process_time()`` seconds around the last hold.
    cpu: float
    #: How many holds were made: the last, and every shorter one before it.
    holds: int


def hold_gil(seconds: float) -> GilHold:
    """Spin in one C call that keeps the GIL for at least ``seconds``.

    The call's length is calibrated from short runs first. A hold that comes
    out shorter than asked is repeated, longer, as a second hold: between the
    two, other threads run. An earlier hold can be nearly as long as the last
    one, so a sampler running meanwhile may record a stall for each (#4364).

    Returns:
        The last hold's wall and CPU time, and how many holds there were.
    """
    items = _items_for(seconds)
    for holds in range(1, _HOLD_ATTEMPTS + 1):
        wall, cpu = time.monotonic(), time.process_time()
        _consume(itertools.repeat(None, items))
        wall, cpu = time.monotonic() - wall, time.process_time() - cpu
        if wall >= seconds:
            break
        items = int(items * seconds / max(wall, 1e-9) * 1.2) + 1
    return GilHold(wall, cpu, holds)


class SlowCollection(NamedTuple):
    """What :func:`collect_slowly` measured."""

    #: ``time.monotonic()`` seconds around the whole collection.
    duration: float
    #: ``(wall, cpu)`` around each finalizer's hold, in the order they ran:
    #: ``time.monotonic()`` and ``time.process_time()`` seconds.
    holds: tuple[tuple[float, float], ...]


class _SlowFinalizer:
    """A cycle only the collector frees, whose finalizer takes its time.

    With ``items``, the finalizer spins in one :func:`_consume` call of that
    many items, keeping the GIL; without, it sleeps ``seconds``. It appends
    the hold's ``(wall, cpu)`` to ``holds``.
    """

    def __init__(self, seconds: float, items: int | None, holds: list) -> None:
        self.cycle = self
        self.seconds = seconds
        self.items = items
        self.holds = holds

    def __del__(self) -> None:
        wall, cpu = time.monotonic(), time.process_time()
        if self.items is None:
            time.sleep(self.seconds)
        else:
            _consume(itertools.repeat(None, self.items))
        self.holds.append((time.monotonic() - wall, time.process_time() - cpu))


def collect_slowly(
    seconds: float, *, holding_the_gil: bool = False, finalizers: int = 1,
) -> SlowCollection:
    """Run one full collection whose ``finalizers`` each take about ``seconds``.

    Each finalizer sleeps (releasing the GIL) or, with ``holding_the_gil``,
    spins for about ``seconds`` in one C call calibrated beforehand, so no
    other thread runs until it returns. Automatic collection is paused
    meanwhile, so it is this explicit collection that frees the cycles.

    A collection is not one GIL hold, even when its finalizers hold it: its
    finalizers and gc callbacks are Python bytecode, where the interpreter can
    hand the GIL to another thread. Between two finalizers it usually does.
    So can the bytecode after a long traversal of the process's heap, as on a
    long-lived CI worker (#4321). Only each finalizer's own C call is one hold.

    Returns:
        The collection's duration and each finalizer's hold.
    """
    items = _items_for(seconds) if holding_the_gil else None
    holds: list[tuple[float, float]] = []
    enabled = gc.isenabled()
    gc.disable()
    try:
        for _ in range(finalizers):
            _SlowFinalizer(seconds, items, holds)
        began = time.monotonic()
        gc.collect()
        return SlowCollection(time.monotonic() - began, tuple(holds))
    finally:
        if enabled:
            gc.enable()
