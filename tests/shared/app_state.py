"""Put a shared app's ``state`` keys back as a test found them (#4297).

``kestrel_sovereign.server.app`` is one object for the whole test process. A
test that runs its real lifespan (``with TestClient(app)``) leaves behind every
key that lifespan writes to ``app.state``: ``startup_error``,
``phoenix_disabled_reason``, the feature-router registries and more. Any later
test in the same process that serves this app reads them, and a stale
``startup_error`` alone turns its ``/health`` into a 503.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

from starlette.applications import Starlette


@contextmanager
def restored_app_state(app: Starlette) -> Iterator[None]:
    """Snapshot ``app.state``'s keys and restore them on exit, even after a failure.

    Every key the body added is removed, every key it removed is put back, and
    every key it replaced holds its original object again. The snapshot is of
    Starlette's ``State`` storage itself, so no key the lifespan writes escapes
    it. The restore is shallow: an object already in ``app.state`` that the body
    mutates in place keeps that mutation.
    """
    saved = dict(app.state._state)
    try:
        yield
    finally:
        app.state._state.clear()
        app.state._state.update(saved)
