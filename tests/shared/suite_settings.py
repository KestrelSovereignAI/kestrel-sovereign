"""The one file of settings the test suite loads into ``os.environ`` (#4826).

``pytest_configure`` loads settings before collection so that ``skipif``
conditions can see them: a database URL, or a provider key for the tests that
call a live provider. They come from a test-only file, never from a
checkout's ``.env``. That file holds the keys the checkout's own server runs
with, and a test process that carried them could print one in a failing
assertion.

The file is ``<checkout>/.env.test`` (gitignored; copy ``.env.test.example``),
or the file :data:`SETTINGS_FILE_ENV` names. A linked worktree reads its own
``.env.test``, never the main checkout's. Values already in the environment
win, so a job can still set them directly.

Loading it also turns every other ``.env`` load off for the run, as some CI
jobs already do for themselves: package code loads ``./.env`` as it is imported
(``kestrel_sovereign.server`` does), and so do some integration modules, which
would put a checkout's ``.env`` back. The processes a test starts inherit the
setting. A test that exercises a loader clears it with ``monkeypatch``.
"""

from __future__ import annotations

from collections.abc import Mapping
import os
from pathlib import Path

from dotenv import dotenv_values
import pytest

#: Names the settings file explicitly; it must then exist.
SETTINGS_FILE_ENV = "KESTREL_TEST_ENV_FILE"
#: The settings file a checkout keeps for its tests, when nothing names one.
SETTINGS_FILE_NAME = ".env.test"
#: python-dotenv's switch: when truthy, ``load_dotenv`` loads nothing.
DOTENV_DISABLED_ENV = "PYTHON_DOTENV_DISABLED"


def suite_settings_file(checkout: Path, environ: Mapping[str, str]) -> Path | None:
    """The settings file for tests run from ``checkout``, or None when there is none."""
    named = environ.get(SETTINGS_FILE_ENV)
    if named:
        path = Path(named)
        if not path.is_file():
            raise pytest.UsageError(
                f"{SETTINGS_FILE_ENV}={named} names no file. Unset it, or point "
                f"it at a test settings file (see .env.test.example)."
            )
        return path
    default = checkout / SETTINGS_FILE_NAME
    return default if default.is_file() else None


def load_suite_settings(checkout: Path) -> Path | None:
    """Load :func:`suite_settings_file` into ``os.environ``, then turn every
    other ``.env`` load off; return the file loaded.

    Read with ``dotenv_values``, which ``PYTHON_DOTENV_DISABLED`` does not
    stop, so the settings file loads whether or not the switch was already on.
    """
    path = suite_settings_file(checkout, os.environ)
    if path is not None:
        if os.environ.get(SETTINGS_FILE_ENV):
            # A relative name means this process's directory; the processes
            # a run starts (run_tests.py's pytest) can start somewhere else.
            os.environ[SETTINGS_FILE_ENV] = str(path.resolve())
        for name, value in dotenv_values(path).items():
            if value is not None:
                os.environ.setdefault(name, value)
    os.environ[DOTENV_DISABLED_ENV] = "1"
    return path
