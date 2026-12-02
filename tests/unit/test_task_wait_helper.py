"""The shared wait for an assertion's event or the end of the task under test."""

import asyncio

import pytest

from tests.shared.task_wait import task_outcome, unless_task_ends, until_tasks_end


async def test_the_awaited_event_wins_while_the_task_still_runs():
    release = asyncio.Event()
    task = asyncio.create_task(release.wait())
    queue = asyncio.Queue()
    queue.put_nowait("delivered")
    try:
        assert await unless_task_ends(queue.get(), task, step="delivery") == (True, "delivered")
        assert not task.done()
    finally:
        release.set()
        await task


async def test_a_task_that_ends_first_cancels_and_joins_the_waiter():
    waits = []

    async def awaited():
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            waits.append("cancelled")
            raise

    async def ends():
        await asyncio.sleep(0)

    task = asyncio.create_task(ends())
    assert await unless_task_ends(awaited(), task, step="an event") == (False, None)
    assert task.done() and waits == ["cancelled"]


async def test_an_already_ended_task_returns_without_waiting():
    task = asyncio.create_task(asyncio.sleep(0))
    await task
    assert await unless_task_ends(asyncio.Event().wait(), task, step="an event") == (False, None)


async def test_a_failing_awaitable_is_raised_not_reported_as_the_task_ending():
    release = asyncio.Event()
    task = asyncio.create_task(release.wait())

    async def fails():
        raise LookupError("the awaited operation failed")

    try:
        with pytest.raises(LookupError, match="the awaited operation failed"):
            await unless_task_ends(fails(), task, step="an operation")
    finally:
        release.set()
        await task


async def test_a_hang_names_the_step_the_pending_state_and_where_the_task_is_parked():
    release = asyncio.Event()

    async def parked_on_release():
        await release.wait()

    task = asyncio.create_task(parked_on_release(), name="the-task-under-test")
    try:
        with pytest.raises(AssertionError) as hang:
            await unless_task_ends(
                asyncio.Event().wait(), task, step="the injected exit",
                state=lambda: "subscribers: none", seconds=0.05,
            )
        report = str(hang.value)
        assert report.startswith("the injected exit did not happen within the 0.05s hang guard")
        assert "subscribers: none" in report
        assert "task under test still running" in report and "parked_on_release" in report
        assert not task.done()
    finally:
        release.set()
        await task


async def test_until_tasks_end_waits_for_every_task_and_reports_a_hang():
    release = asyncio.Event()
    quick = asyncio.create_task(asyncio.sleep(0))
    slow = asyncio.create_task(release.wait(), name="slow-original")
    with pytest.raises(AssertionError) as hang:
        await until_tasks_end((quick, slow), step="the originals to retire", seconds=0.05)
    assert "the originals to retire did not happen" in str(hang.value)
    assert "slow-original" in str(hang.value) and quick.done()
    release.set()
    await until_tasks_end((quick, slow), step="the originals to retire")
    assert slow.done()
    await until_tasks_end((), step="nothing")


async def test_task_outcome_names_each_way_a_task_can_stand():
    release = asyncio.Event()

    async def parked_here():
        await release.wait()

    running = asyncio.create_task(parked_here(), name="the-task-under-test")
    await asyncio.sleep(0)
    described = task_outcome(running)
    assert described.startswith("still running:")
    assert "the-task-under-test" in described and "parked_here" in described
    release.set()
    await running

    assert task_outcome(running) == "returned None"

    async def raises():
        raise RuntimeError("the actual cause")

    failed = asyncio.create_task(raises())
    await asyncio.gather(failed, return_exceptions=True)
    described = task_outcome(failed)
    assert described.startswith("raised:")
    assert "RuntimeError: the actual cause" in described and "in raises" in described

    cancelled = asyncio.create_task(asyncio.Event().wait())
    await asyncio.sleep(0)
    cancelled.cancel()
    await asyncio.gather(cancelled, return_exceptions=True)
    assert task_outcome(cancelled) == "cancelled"
