"""The WARNING-or-worse log records a test captured, in a comparable form."""

from __future__ import annotations

import logging

import pytest

FailureRecord = tuple[str, int, str, BaseException | None]


def failure_records(caplog: pytest.LogCaptureFixture) -> list[FailureRecord]:
    """Each captured WARNING-or-worse record: logger, level, message, exception.

    The exception is the one attached to the record, so a test can check it
    is the very error the code handled; ``exc_info is not None`` cannot, since
    ``exc_info=True`` outside an ``except`` block stores ``(None, None, None)``.
    """
    return [
        (
            record.name,
            record.levelno,
            record.getMessage(),
            record.exc_info[1] if record.exc_info else None,
        )
        for record in caplog.records
        if record.levelno >= logging.WARNING
    ]
