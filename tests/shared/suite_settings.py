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
"""

from __future__ import annotations

from collections.abc import Mapping
import os
from pathlib import Path

from dotenv import load_dotenv
import pytest

#: Names the settings file explicitly; it must then exist.
SETTINGS_FILE_ENV = "KESTREL_TEST_ENV_FILE"
#: The settings file a checkout keeps for its tests, when nothing names one.
SETTINGS_FILE_NAME = ".env.test"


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
    """Load :func:`suite_settings_file` into ``os.environ``; return the file loaded."""
    path = suite_settings_file(checkout, os.environ)
    if path is not None:
        load_dotenv(path, override=False)
    return path
