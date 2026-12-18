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
ERROR_KIND_DIAGNOSTIC = "diagnostic"


class ProbeError(RuntimeError):
    """A worker failure safe to return over the JSON protocol."""


class ProbeConnectionError(ProbeError):
    """The spawned runtime's asyncpg connection failed."""


class ProbeQueryError(ProbeError):
    """The connection opened, but the governance query failed.

    ``sqlstate`` is the server's five-character error code when the driver
    reported one, so the parent can say *why* the query failed (#4531): only
    ``42501`` (``insufficient_privilege``) is a missing grant.
    """

    def __init__(self, message: str, *, sqlstate: str | None = None) -> None:
        super().__init__(message)
        self.sqlstate = sqlstate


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


_SET_STATEMENT_TIMEOUT_SQL = (
    "SELECT pg_catalog.set_config('statement_timeout', $1, true)"
)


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
    try:
        if statement_timeout_ms is None:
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
            async with connection.transaction():
                await connection.fetchval(
                    _SET_STATEMENT_TIMEOUT_SQL, str(statement_timeout_ms)
                )
                records = await _query(
                    connection,
                    sql,
                    params,
                    expected_cluster_identity=expected_cluster_identity,
                )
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


def _statement_timeout_ms(request: dict) -> int | None:
    value = request.get("statement_timeout_ms")
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ProbeError("statement_timeout_ms must be a positive integer")
    return value


def main() -> None:
    """Serve one JSON request on stdin and one JSON response on stdout."""
    try:
        request = json.loads(sys.stdin.read())
        rows = fetch_rows_in_process(
            request["dsn"],
            request["sql"],
            request.get("params", []),
            expected_cluster_identity=request.get("expected_cluster_identity"),
            statement_timeout_ms=_statement_timeout_ms(request),
        )
        output = json.dumps({"ok": True, "rows": rows})
    except ProbeConnectionError as exc:
        output = json.dumps(
            {"ok": False, "kind": ERROR_KIND_CONNECTION, "error": str(exc)}
        )
    except ProbeQueryError as exc:
        response = {"ok": False, "kind": ERROR_KIND_QUERY, "error": str(exc)}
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
