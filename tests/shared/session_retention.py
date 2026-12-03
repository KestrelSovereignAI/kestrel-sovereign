"""Release what a test session would otherwise hold until it ends (#4355).

Why it exists
=============

CI's unit workers stopped for 1 to 5 s at a time in full garbage collections
(#4355). A full collection traverses every container object the process holds,
explicit ``gc.collect()`` calls in tests included, and a worker's heap grew
through the run. Three holders kept the objects of finished tests until the
session ended. Each is released here at the point it stops being needed. What
session setup built, which every test needs until the end, is then frozen once,
so a collection stops traversing it. No test sees anything different.

What it releases
================

* **The source of each recorded warning.** pytest's warnings plugin passes
  every warning a test phase captured to ``pytest_warning_recorded`` through
  ``call_historic``, so pluggy keeps the arguments of every call for the rest
  of the session, to replay them to plugins registered later. A warning's
  ``source`` is the object it is about. For "coroutine ... was never awaited"
  that is the coroutine, whose frame holds what the test built; an
  ``AsyncMock``'s coroutine holds the mock's whole tree of children and calls.
  Once every implementation of the hook has run, this plugin drops the
  ``source``. The category, message, file and line stay in the history.
  pytest reads ``source`` only while it reports the warning, to say where a
  ``ResourceWarning``'s object was allocated when tracemalloc is tracing.
  Warnings raised while the session is configured keep their ``source``: they
  are replayed to each plugin as it registers, the terminal reporter after
  this one.
* **FastAPI's callable-classification caches.** ``fastapi.dependencies.models``
  memoizes, per dependency callable, whether it is a generator, an async
  generator or a coroutine function, in three ``lru_cache``\\ s of 4,096
  entries each, keyed by a strong reference to the callable. A host builds
  its app once. Tests build one per test, so the caches keep every test's
  dependency closures, and the agents and mocks they close over, until 4,096
  newer ones push them out. They are cleared after each test.
* **An xdist worker's terminal-report statistics.** pytest's terminal reporter
  keeps every report, deselected item and warning report for the summary it
  prints at the end. A worker's summary is printed nowhere: the controller
  reports from the reports each worker sends it. With the unit tier's sharding
  every worker also deselects the other shard, items its reporter then kept
  for the whole run. In a worker the lists are emptied once collection is
  reported and after each test. A serial session keeps them for its summary.

What it freezes
===============

Once collection has finished, and a worker has released its deselected items,
the objects that collection built (every imported module, class and function,
and this process's test items) are moved into the permanent generation with one
``gc.freeze()``. A collection, automatic or a test's own ``gc.collect()``, then
traverses only what was allocated afterwards. Freezing never stops an object
being freed when its last reference goes; it only keeps the cyclic collector
from freeing a frozen object that later becomes part of an unreachable cycle.
Everything a test builds, fixtures of every scope included, is created after
the freeze and is collected and finalized as before. ``gc.get_objects()`` and
``gc.get_referrers()`` do not report frozen objects; no test reads them.
There is one freeze and no ``gc.disable()`` (rv-4355-1).

A cache or registry that tests fill is not worth releasing here unless it holds
the objects of finished tests in numbers a full collection notices. #4355
records how each one above was measured.
"""

from __future__ import annotations

import gc
import sys
import warnings

import pytest

PLUGIN_NAME = "kestrel-session-retention"

#: The module whose caches :func:`clear_fastapi_classification_caches` clears.
FASTAPI_DEPENDENCY_MODELS = "fastapi.dependencies.models"
#: Its ``lru_cache``\ s keyed by a strong reference to a dependency callable.
FASTAPI_CLASSIFICATION_CACHES = (
    "_is_gen_callable_cached",
    "_is_async_gen_callable_cached",
    "_is_coroutine_callable_cached",
)


def clear_fastapi_classification_caches() -> None:
    """Empty FastAPI's classification caches, if FastAPI has been imported.

    A cache that is no longer there raises ``AttributeError``: a FastAPI that
    renamed one would otherwise keep every test's callables again, silently.
    """
    module = sys.modules.get(FASTAPI_DEPENDENCY_MODELS)
    if module is None:
        return
    for name in FASTAPI_CLASSIFICATION_CACHES:
        getattr(module, name).cache_clear()


def release_reporter_statistics(config: pytest.Config) -> None:
    """Empty the terminal reporter's lists, keeping their keys.

    Only for an xdist worker, whose summary is printed nowhere. The keys stay,
    so the reporter's choice of summary colour, which reads them, is unchanged.
    """
    reporter = config.pluginmanager.get_plugin("terminalreporter")
    if reporter is None:
        return
    for entries in reporter.stats.values():
        entries.clear()


def freeze_session_setup() -> None:
    """Freeze, once, what session setup built; collect its garbage first."""
    gc.collect()
    gc.freeze()


class SessionRetention:
    """The hooks that release each holder; see the module docstring."""

    def __init__(self, config: pytest.Config) -> None:
        self._config = config
        #: Set in an xdist worker before any plugin is configured.
        self._worker = hasattr(config, "workerinput")

    @pytest.hookimpl(trylast=True)
    def pytest_warning_recorded(self, warning_message: warnings.WarningMessage, when: str) -> None:
        # trylast, so the reporters have already read the source. The hook is
        # historic, and pluggy refuses a wrapper on a historic hook.
        if when == "config":
            # Raised before this plugin was registered: pluggy replays the
            # call to each plugin as it registers, and the terminal reporter
            # registers after this one, so trylast cannot order the replay.
            # A few such warnings per session; none is a finished test's.
            return
        warning_message.source = None

    @pytest.hookimpl(trylast=True)
    def pytest_collection_finish(self, session: pytest.Session) -> None:
        # trylast: after "collected ... deselected" is reported. A worker's
        # deselected items sit in reference cycles, so they are released
        # before the freeze, which would otherwise keep them.
        if self._worker:
            release_reporter_statistics(self._config)
        freeze_session_setup()

    @pytest.hookimpl(trylast=True)
    def pytest_runtest_logfinish(self) -> None:
        clear_fastapi_classification_caches()
        if self._worker:
            release_reporter_statistics(self._config)


def register(config: pytest.Config) -> None:
    """Install the releases for every test of the run. Called from ``pytest_configure``."""
    config.pluginmanager.register(SessionRetention(config), PLUGIN_NAME)
