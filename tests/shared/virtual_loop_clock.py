"""Move the running event loop's clock forward without waiting (#4368)."""

import asyncio
from contextlib import contextmanager
from typing import Callable, Iterator


@contextmanager
def virtual_loop_time() -> Iterator[Callable[[float], None]]:
    """Yield ``advance(seconds)``, which jumps the running loop's clock.

    Every deadline the loop keeps (``asyncio.timeout``, ``wait_for``, a
    ``sleep``) is read from ``loop.time()``, so one that the jump passes
    fires at the loop's next turn, exactly as if that much time had gone by.
    A test can then play a twelve-minute download in milliseconds and still
    meet any bound the code under test sets.
    """
    loop = asyncio.get_running_loop()
    real_time = loop.time
    offset = 0.0

    def advance(seconds: float) -> None:
        nonlocal offset
        offset += seconds

    loop.time = lambda: real_time() + offset
    try:
        yield advance
    finally:
        del loop.time
