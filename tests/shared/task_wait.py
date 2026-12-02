"""Wait for the event an assertion is about, or for the task under test to end.

A fixed wall-clock budget around such a wait turns a slow host into a failure
that names nothing: the event was late, or the task under test failed first,
and the report cannot say which (#4313, #4314, #4330). These waits end only on
the event or on the task under test ending; neither is decided by a clock.
A genuine hang is bounded by the shared thread-measured hang guard
(``HANG_GUARD_SECONDS``), whose failure names the step that never happened,
the caller's pending state, and where each task under test is parked.
"""

import asyncio
import traceback

from tests.shared.native_task_diagnostics import original_task_tails
from tests.utils.virtual_clock import HANG_GUARD_SECONDS, await_within_hang_guard


async def unless_task_ends(awaitable, task, *, step, state=None, seconds=HANG_GUARD_SECONDS):
    """Await ``awaitable`` unless ``task`` ends first.

    Returns ``(True, result)`` when the awaitable completed and ``(False, None)``
    when ``task`` ended first. The awaitable is then cancelled and joined, so a
    condition the task's last step satisfied must be re-read by the caller (an
    ``Event`` that is set, an item left in a ``Queue``). An awaitable that
    raised re-raises here. ``state`` returns the caller's pending state for a
    hang report.
    """
    waiter = asyncio.ensure_future(awaitable)
    try:
        await _within_hang_guard({waiter, task}, (task,), asyncio.FIRST_COMPLETED, step, state, seconds)
    finally:
        if not waiter.done():
            waiter.cancel()
        await asyncio.gather(waiter, return_exceptions=True)
    if waiter.cancelled():
        return False, None
    return True, waiter.result()


async def until_tasks_end(tasks, *, step, state=None, seconds=HANG_GUARD_SECONDS):
    """Wait for every task in ``tasks`` to end, without observing its outcome."""
    tasks = tuple(tasks)
    if tasks:
        await _within_hang_guard(set(tasks), tasks, asyncio.ALL_COMPLETED, step, state, seconds)


def task_outcome(task):
    """Name what the task under test did: where it is parked, or how it ended.

    Reading a raised exception marks it retrieved; the caller still joins the
    task, which raises it again wherever the test awaits it.
    """
    if not task.done():
        return "still running:\n" + "\n".join(original_task_tails((task,)))
    if task.cancelled():
        return "cancelled"
    error = task.exception()
    if error is None:
        return f"returned {task.result()!r}"
    return "raised:\n" + "".join(traceback.format_exception(error))


async def _within_hang_guard(futures, described, return_when, step, state, seconds):
    try:
        await await_within_hang_guard(
            asyncio.wait(futures, return_when=return_when), step=step, seconds=seconds,
        )
    except AssertionError as hang:
        report = [str(hang)]
        if state is not None:
            report.append(state())
        report.extend("task under test " + task_outcome(task) for task in described)
        raise AssertionError("; ".join(report)) from None
