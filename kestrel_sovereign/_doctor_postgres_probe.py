"""Bounded asyncpg worker for ``kestrel doctor``.

Doctor launches this module with the same executable, environment, and working
directory as the agent.  The process boundary lets the parent enforce a finite
deadline without changing any asyncpg connection setting.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import re
import sys

ERROR_KIND_CONNECTION = "connection"
ERROR_KIND_QUERY = "query"
ERROR_KIND_SETUP = "setup"
ERROR_KIND_DIAGNOSTIC = "diagnostic"

#: The longest ``statement_timeout`` the worker sets: one hour, the most
#: ``KESTREL_DOCTOR_POSTGRES_TIMEOUT_SECONDS`` allows. Doctor derives that
#: setting's bound from this value, so it never asks for more.
MAX_STATEMENT_TIMEOUT_MS = 3_600_000


class ProbeError(RuntimeError):
    """A worker failure safe to return over the JSON protocol."""


class ProbeConnectionError(ProbeError):
    """The spawned runtime's asyncpg connection failed."""


class ProbeStatementError(ProbeError):
    """A statement failed on an open connection.

    ``sqlstate`` is the server's five-character error code when the driver
    reported one, so the parent can say *why* it failed (#4531): only
    ``42501`` (``insufficient_privilege``) is a missing grant. ``kind`` is
    the protocol kind that says which statement it was.
    """

    kind: str

    def __init__(self, message: str, *, sqlstate: str | None = None) -> None:
        super().__init__(message)
        self.sqlstate = sqlstate


class ProbeQueryError(ProbeStatementError):
    """The connection opened, but the governance query failed."""

    kind = ERROR_KIND_QUERY


class ProbeSetupError(ProbeStatementError):
    """Doctor's own setup for a bounded probe failed (#4530).

    Before the identity check and the query, the worker opens a transaction
    and sets a transaction-local ``statement_timeout``. Those are doctor's
    steps, not part of the read being diagnosed: when one fails, that read
    never ran, so the failure is no evidence about the runtime's access or
    grants.
    """

    kind = ERROR_KIND_SETUP


_SQLSTATE = re.compile(r"[0-9A-Z]{5}")


def sqlstate_of(exc: BaseException) -> str | None:
    """Return the first well-formed SQLSTATE in ``exc``'s cause chain."""
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        code = getattr(current, "sqlstate", None)
        if isinstance(code, str) and _SQLSTATE.fullmatch(code):
            return code
        current = current.__cause__ or current.__context__
    return None


def _emit_phase(*, connected: bool) -> None:
    """Flush one bounded, non-secret breadcrumb outside the JSON channel."""
    phase = "connected; querying" if connected else "connecting"
    sys.stderr.write(f"PostgreSQL diagnostic phase: {phase}\n")
    sys.stderr.flush()


def set_statement_timeout_sql(statement_timeout_ms: object) -> str:
    """The ``SET LOCAL statement_timeout`` statement for one probe (#4530).

    ``SET LOCAL`` needs no privilege, where ``set_config()`` needs EXECUTE,
    which a hardened database may have revoked from PUBLIC. ``SET`` takes no
    bind parameters, so the value is formatted into the statement, and only
    once it is proven to be a plain ``int`` from 1 to
    ``MAX_STATEMENT_TIMEOUT_MS``: ``bool``, ``float``, ``str`` and ``int``
    subclasses are all refused.
    """
    if (
        type(statement_timeout_ms) is not int
        or not 1 <= statement_timeout_ms <= MAX_STATEMENT_TIMEOUT_MS
    ):
        raise ProbeError(
            "statement_timeout_ms must be an integer from 1 to "
            f"{MAX_STATEMENT_TIMEOUT_MS}"
        )
    return f"SET LOCAL statement_timeout = {statement_timeout_ms:d}"


async def _query(
    connection,
    sql: str,
    params: tuple | list,
    *,
    expected_cluster_identity: str | None,
):
    if expected_cluster_identity is not None:
        actual_cluster_identity = await connection.fetchval(
            "SELECT system_identifier::text "
            "FROM pg_catalog.pg_control_system()"
        )
        if (
            not isinstance(actual_cluster_identity, str)
            or not actual_cluster_identity.strip()
            or actual_cluster_identity != expected_cluster_identity
        ):
            raise ProbeQueryError(
                "diagnostic query connection is not on the expected "
                "PostgreSQL cluster"
            )
    return await connection.fetch(sql, *params)


async def _fetch_rows(
    dsn: str,
    sql: str,
    params: tuple | list,
    *,
    connect=None,
    expected_cluster_identity: str | None = None,
    statement_timeout_ms: int | None = None,
) -> list:
    set_timeout_sql = (
        None
        if statement_timeout_ms is None
        else set_statement_timeout_sql(statement_timeout_ms)
    )
    if connect is None:
        try:
            import asyncpg
        except ImportError as exc:
            raise ProbeError(
                "spawned agent Python environment could not import asyncpg"
            ) from exc
        connect = asyncpg.connect

    _emit_phase(connected=False)
    try:
        connection = await connect(dsn)
    except Exception as exc:
        raise ProbeConnectionError(str(exc)) from exc

    _emit_phase(connected=True)
    # True while doctor's own setup runs, so its failure is not reported as
    # the query's (#4530).
    setting_up = set_timeout_sql is not None
    try:
        if set_timeout_sql is None:
            records = await _query(
                connection,
                sql,
                params,
                expected_cluster_identity=expected_cluster_identity,
            )
        else:
            # The server enforces the deadline itself (#4530): a worker the
            # parent kills cannot leave its query running. SET LOCAL scope,
            # so nothing outlives this transaction, even through a pooler.
            # No ``async with``: on a connection the server closed, its
            # rollback raises a new error that hides the server's reason.
            # On failure the close below ends the transaction instead.
            transaction = connection.transaction()
            await transaction.start()
            await connection.execute(set_timeout_sql)
            setting_up = False
            records = await _query(
                connection,
                sql,
                params,
                expected_cluster_identity=expected_cluster_identity,
            )
            await transaction.commit()
    except ProbeQueryError:
        with contextlib.suppress(Exception):
            await connection.close()
        raise
    except Exception as exc:
        with contextlib.suppress(Exception):
            await connection.close()
        sqlstate = sqlstate_of(exc)
        if sqlstate is None and isinstance(exc, OSError):
            # The socket failed under an open connection: that is a
            # connection failure, not something the query itself did.
            raise ProbeConnectionError(str(exc)) from exc
        if setting_up:
            raise ProbeSetupError(
                f"doctor could not set its statement_timeout: {exc}",
                sqlstate=sqlstate,
            ) from exc
        raise ProbeQueryError(str(exc), sqlstate=sqlstate) from exc

    rows = [list(record) for record in records]
    try:
        await connection.close()
    except Exception as exc:
        raise ProbeError(
            "asyncpg could not close the diagnostic connection cleanly"
        ) from exc
    return rows


def fetch_rows_in_process(
    dsn: str,
    sql: str,
    params: tuple | list,
    *,
    connect=None,
    expected_cluster_identity: str | None = None,
    statement_timeout_ms: int | None = None,
) -> list:
    """Connect and query through asyncpg in the current process."""
    return asyncio.run(
        _fetch_rows(
            dsn,
            sql,
            params,
            connect=connect,
            expected_cluster_identity=expected_cluster_identity,
            statement_timeout_ms=statement_timeout_ms,
        )
    )


def main() -> None:
    """Serve one JSON request on stdin and one JSON response on stdout."""
    try:
        request = json.loads(sys.stdin.read())
        rows = fetch_rows_in_process(
            request["dsn"],
            request["sql"],
            request.get("params", []),
            expected_cluster_identity=request.get("expected_cluster_identity"),
            statement_timeout_ms=request.get("statement_timeout_ms"),
        )
        output = json.dumps({"ok": True, "rows": rows})
    except ProbeConnectionError as exc:
        output = json.dumps(
            {"ok": False, "kind": ERROR_KIND_CONNECTION, "error": str(exc)}
        )
    except ProbeStatementError as exc:
        response = {"ok": False, "kind": exc.kind, "error": str(exc)}
        if exc.sqlstate is not None:
            response["sqlstate"] = exc.sqlstate
        output = json.dumps(response)
    except Exception as exc:  # noqa: BLE001 - protocol carries redacted text later
        output = json.dumps(
            {"ok": False, "kind": ERROR_KIND_DIAGNOSTIC, "error": str(exc)}
        )
    sys.stdout.write(output)


if __name__ == "__main__":  # pragma: no cover - exercised through subprocess
    main()
