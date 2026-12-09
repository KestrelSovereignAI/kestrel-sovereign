"""
Async Database for Kestrel Storage.

Unified async database interface supporting SQLite and PostgreSQL.
All queries use SQLite-style ? placeholders - automatically converted for PostgreSQL.
"""
import asyncio
import hashlib
import logging
import os
import re
import sqlite3
import weakref
from contextlib import asynccontextmanager, closing
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, List, Optional, Set, Tuple

from kestrel_sovereign.execution_custody import (
    ExecutionCommitOutcomeError,
    execution_terminal_error,
    is_execution_control_error,
)
from .db.after_commit import AfterCommitCallback, call_after_backend_commit
from .db.sqlite import (
    CANCELLATION_CLEANUP_FINISHED,
    _minimum_close_timeout_s,
)
from .conversation_created_at import (
    CONSTRAINT_NAME as CREATED_AT_CONSTRAINT,
)
from .conversation_created_at import (
    UNDATED_DDL,
    UNDATED_TABLE,
    canonical_created_at,
    conversation_history_ddl,
    created_at_bind,
    created_at_check,
    derived_stamp,
    noncanonical_predicate,
    repairable_bulk_update,
)
from .db import (
    ConnectionError,
    DatabaseBackend,
    DatabaseError,
    SQLiteBackend,
    TransactionError,
    get_backend,
    normalize_schema,
)
from .node_scope import (
    FREE_SUFFIX_PREFIXES,
    SCOPED_ID_PREFIXES,
    TOKEN_SUFFIX_PREFIXES,
    scoped_id_head_sql,
    scoped_id_remainder_sql,
    scoped_id_sql,
)
from .session_id_column import backfill_statement
from . import node_type_registry

logger = logging.getLogger(__name__)


_BACKFILL_LOCK_DOMAIN = b"kestrel:schema-backfill-lock:v1\0"


class DatabaseRetirementError(ConnectionError):
    """Owned database retirement is uncertain; retain its owner and artifacts."""

    def __init__(self, db: "AsyncDatabase", operation_error: BaseException | None, cleanup_error: BaseException | None = None):
        super().__init__("Database retirement did not complete; retain recovery evidence")
        self.retirement_owner = db
        self.operation_error = operation_error
        self.cleanup_error = cleanup_error


class DatabaseInitializationCleanupError(ConnectionError):
    """Initialization failed without proof that its owned resources retired.

    Callers must retain files and other recovery evidence on this exception.
    An ordinary initialization failure (including cancellation) is delivered
    only after the factory's connected backend has closed successfully.
    """

    def __init__(self, initialization_error: BaseException, cleanup_error: BaseException | None = None, *, retirement_owner: "AsyncDatabase | None" = None):
        super().__init__(
            "Database initialization cleanup did not complete; retain recovery evidence"
        )
        self.initialization_error = initialization_error
        self.cleanup_error = cleanup_error
        self.retirement_owner = retirement_owner


def _only_caller_withdrawal(errors: List[BaseException | None]) -> bool:
    """Whether a close's only outcomes are plain cancellations.

    A plain cancellation carries no explicit cause and no execution control
    evidence: ``execution_terminal_error`` would deliver it as the close's
    outcome only while no other error is present. A cancellation carrying a
    cause or control evidence is not plain; neither is any other error.
    """
    present = [error for error in errors if error is not None]
    return bool(present) and all(
        isinstance(error, asyncio.CancelledError)
        and error.__cause__ is None
        and not is_execution_control_error(error)
        for error in present
    )


async def _close_owned_database(db: "AsyncDatabase", operation_error: BaseException | None = None) -> None:
    """Settle the one owned close through repeated cancellation on every exit."""
    from kestrel_sovereign.execution_custody import bind_execution_cleanup
    with bind_execution_cleanup(db):

        from kestrel_sovereign._async_ownership import await_owned_operation

        outcome = await await_owned_operation(
            db.close(), name="owned-database-retirement",
            retain_originals=True, retirement_resource=db,
        )
        close_exc = outcome.error
        if close_exc is not None:
            # Keep the resource-retirement wrapper/owner AND the original control
            # cause. A failed close cannot turn uncertain COMMIT into plain error.
            # This finite lifecycle also retains the actual observer withdrawal;
            # selecting a stronger close/body receipt must not discard it.
            cause = execution_terminal_error(
                operation_error, close_exc, outcome.cancellation,
                retain_originals=True, isolate_control_originals=True,
            )
            raise DatabaseRetirementError(db, operation_error, close_exc) from cause
        if db.connection_retirement_pending:
            failure = DatabaseRetirementError(db, operation_error)
            raise failure from execution_terminal_error(
                operation_error, outcome.cancellation, retain_originals=True,
                isolate_control_originals=True,
            )
        if outcome.cancellation is not None:
            terminal = execution_terminal_error(
                operation_error, outcome.cancellation,
                retain_originals=True, prefer_cancellation=True,
                isolate_control_originals=True,
            )
            terminal.add_note("Caller cancellation occurred during joined database retirement")
            raise terminal


async def _close_failed_database_initialization(db: "AsyncDatabase", initialization_error: BaseException) -> None:
    """Retain the initialization failure contract around canonical retirement."""
    try:
        await _close_owned_database(db, initialization_error)
    except DatabaseRetirementError as retirement_error:
        failure = DatabaseInitializationCleanupError(
            initialization_error, retirement_error.cleanup_error, retirement_owner=db,
        )
        cause = execution_terminal_error(
            initialization_error, retirement_error, retain_originals=True,
        )
        raise failure from cause


#: ``(name, table, columns)`` of the index that makes the #2959 projection worth
#: having — Phase C lists an agent's sessions newest-activity-first.
#:
#: There is deliberately no completion-marker constant beside this. The #2959
#: projection is a rebuildable cache whose watermark records the state of history
#: it has accounted for, so the watermark IS its marker; a ``schema_backfills``
#: row asserting "built" would be a second, weaker claim about the same thing,
#: and the weaker one is the one that goes on saying "done" after the table has
#: drifted. Nothing needs building at boot: a fresh watermark is *invalid*, which
#: is detected on first read and rebuilt then.
#:
#: Declared here and created through :meth:`AsyncDatabase.ensure_index` rather
#: than as a ``CREATE INDEX IF NOT EXISTS`` line in ``CORE_SCHEMA``, because that
#: spelling is idempotent in SEQUENCE and unsafe in PARALLEL: PostgreSQL
#: evaluates the existence test before taking the lock that would exclude a
#: peer, so two ``from_pool()`` initializers racing the first post-upgrade boot
#: can both proceed and one dies on ``pg_class``' unique index — failing its
#: whole request, not merely skipping an index. ``ensure_index`` owns the
#: probe → lock → re-probe that closes it. (The older index lines still in
#: ``CORE_SCHEMA`` predate that helper; this one has no excuse to join them.)
#:
#: One tuple, unpacked into the call and read by the test that races it, so the
#: declaration a concurrency test exercises is provably the shipped one.
#: Name and table only — the columns come from ``SESSION_ORDER`` at ensure time,
#: because they are dialect-dependent (the tie-break is compared bytewise, which
#: PostgreSQL needs told) and because an index that does not carry every key the
#: page orders by does not bound the page.
_SESSION_PROJECTION_INDEX = (
    "idx_conversation_sessions_recent",
    "conversation_sessions",
)

#: Daily cache-effectiveness buckets for #3019. Kept out of ``CORE_SCHEMA``
#: because ``CREATE TABLE IF NOT EXISTS`` is only idempotent in sequence on
#: PostgreSQL; concurrent ``from_pool()`` initializers can both pass its
#: catalogue probe before either relation exists. ``_ensure_model_usage_periods``
#: owns the probe -> migration lock -> re-probe that makes first-upgrade boot
#: safe under a request burst.
_MODEL_USAGE_PERIODS_DDL = """
CREATE TABLE IF NOT EXISTS model_usage_periods (
    period_start TIMESTAMP NOT NULL,
    model_id TEXT NOT NULL,
    provider TEXT NOT NULL,
    use_count INTEGER NOT NULL DEFAULT 0,
    total_tokens BIGINT NOT NULL DEFAULT 0,
    cache_creation_input_tokens BIGINT NOT NULL DEFAULT 0,
    cache_read_input_tokens BIGINT NOT NULL DEFAULT 0,
    cache_creation_input_tokens_report_count BIGINT NOT NULL DEFAULT 0,
    cache_read_input_tokens_report_count BIGINT NOT NULL DEFAULT 0,
    PRIMARY KEY (period_start, model_id, provider)
)
"""

_MODEL_USAGE_PERIODS_INDEX = (
    "idx_model_usage_periods_start",
    "model_usage_periods",
    "period_start",
)

#: ``wait_signal_rekeys`` — append-only audit of every change the wait
#: reconciler makes to a delivered ``wait_signal_state`` row WITHOUT waking the
#: agent (#3390). One row per re-key of ``last_signaled_outcome`` to the token
#: the same terminal event is now polled under. ``reason`` is one of:
#:
#: * ``reclassified`` — the provider labels the delivered event differently
#:   (its outcome class changed; its native status or event did not);
#: * ``view_switched`` — the provider reads the event through another view
#:   (#3399);
#: * ``identity_adopted`` — the provider began naming terminal events after
#:   the row was delivered (#3399);
#: * ``identity_dropped`` — the provider stopped naming them.
#:
#: A classifier change used to read every delivered row as a new transition
#: and replay its whole history as first deliveries. That re-key is now
#: silent, so this table is the only place it is visible.
#:
#: Kept out of ``CORE_SCHEMA`` for the reason given above
#: ``_MODEL_USAGE_PERIODS_DDL``: ``_ensure_wait_signal_rekeys`` creates it
#: through probe -> migration lock -> re-probe, and its index through
#: ``ensure_index``.
_WAIT_SIGNAL_REKEYS_DDL = """
CREATE TABLE IF NOT EXISTS wait_signal_rekeys (
    id TEXT PRIMARY KEY,
    agent_id TEXT NOT NULL DEFAULT '',
    kind TEXT NOT NULL,
    handle TEXT NOT NULL,
    previous_token TEXT NOT NULL,
    token TEXT NOT NULL,
    reason TEXT NOT NULL,
    recorded_at TIMESTAMP NOT NULL
)
"""

_WAIT_SIGNAL_REKEYS_INDEX = (
    "idx_wait_signal_rekeys_handle",
    "wait_signal_rekeys",
    "agent_id, kind, handle",
)

#: ``strategy_ledger_row_attestations`` -- append-only record of the session
#: each strategy-ledger row's content was recorded in, as host code attested it
#: before the row reached ``STRATEGY_LEDGER.yaml`` (#3990). The file is in the
#: agent's own data directory, so this table, which only host code writes, is
#: where a row's session comes from; see
#: ``kestrel_sovereign.storage.ledger_row_attestations``. An empty
#: ``session_id`` is a turn with no session. The primary key is the only index
#: it needs: every read is one agent's rows.
#:
#: Kept out of ``CORE_SCHEMA`` for the reason given above
#: ``_MODEL_USAGE_PERIODS_DDL``: ``_ensure_strategy_ledger_row_attestations``
#: creates it through probe -> migration lock -> re-probe.
_STRATEGY_LEDGER_ROW_ATTESTATIONS_DDL = """
CREATE TABLE IF NOT EXISTS strategy_ledger_row_attestations (
    agent_id TEXT NOT NULL,
    section TEXT NOT NULL,
    content_digest TEXT NOT NULL,
    session_id TEXT NOT NULL,
    attested_at TEXT NOT NULL,
    PRIMARY KEY (agent_id, section, content_digest, session_id)
)
"""

#: ``corpus_exclusion_watermarks`` -- per agent, the highest sequence of the
#: Sovereign-signed corpus exclusion manifest a governed corpus build has
#: admitted, and that manifest's digest (#3893). A build refuses a lower
#: sequence, so an older signed manifest that excluded less cannot be put back;
#: see ``kestrel_sovereign.storage.corpus_exclusion_watermarks``. ``BIGINT``
#: holds every sequence a manifest may carry, on both backends.
#:
#: Kept out of ``CORE_SCHEMA`` for the reason given above
#: ``_MODEL_USAGE_PERIODS_DDL``: ``_ensure_corpus_exclusion_watermarks``
#: creates it through probe -> migration lock -> re-probe.
_CORPUS_EXCLUSION_WATERMARKS_DDL = """
CREATE TABLE IF NOT EXISTS corpus_exclusion_watermarks (
    agent_id TEXT NOT NULL PRIMARY KEY,
    sequence BIGINT NOT NULL,
    manifest_sha256 TEXT NOT NULL,
    recorded_at TEXT NOT NULL
)
"""

#: ``(name, table, columns)`` of the index that makes the #2959 staleness probe
#: the "one indexed ``max(id)`` lookup" it is described as.
#:
#: ``idx_conversation_agent_id`` is not enough on PostgreSQL. It covers
#: ``agent_id`` alone, so ``MAX(id) WHERE agent_id = ?`` has to walk every index
#: entry for that agent and visit the heap for each — O(history), for a question
#: that should be one backward index step. SQLite gets the same plan for free
#: because ``id`` is its rowid and every index carries the rowid as a trailing
#: key column; PostgreSQL has no such implicit column and must be told.
_SESSION_FRONTIER_INDEX = (
    "idx_conversation_agent_row_id",
    "conversation_history",
    "agent_id, id",
)


def _collapse_ws(text: str) -> str:
    """Normalize whitespace so stored DDL can be compared to a declaration.

    SQLite returns the ``CREATE TABLE`` statement byte-for-byte as whichever
    build wrote it, so an expression that is semantically identical can differ
    in line breaks and indentation.
    """
    return " ".join(text.split())


def _backfill_lock_id(name: str) -> int:
    """Stable signed-64-bit PostgreSQL advisory-lock key for a one-time backfill.

    Used to serialize the first post-upgrade run across concurrent initializers
    so a request burst doesn't stampede the heavy migration. Hash collisions
    only serialize unrelated backfills; they cannot affect correctness.
    """
    payload = _BACKFILL_LOCK_DOMAIN + name.encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big", signed=True)


#: ``schema_backfills`` marker of the #4257 ownership repair.
OWNERSHIP_4257_REPAIR = "ownership_4257_repair"

#: Every owner row the #4257 repair removed or added, with every column of
#: both owner tables: deleting its ``added`` rows and re-inserting its
#: ``removed`` rows restores both tables exactly. Operator-only: no store
#: method, tool or agent-bound read touches it, because a ``concept:`` node id
#: carries label text. Created inside the repair's own lock and transaction,
#: never in ``CORE_SCHEMA`` (a parallel ``CREATE TABLE IF NOT EXISTS`` races
#: on PostgreSQL).
_OWNERSHIP_REPAIR_LEDGER_DDL = """
CREATE TABLE IF NOT EXISTS ownership_repair_ledger (
    repair TEXT NOT NULL,
    action TEXT NOT NULL,
    kind TEXT NOT NULL,
    rule TEXT NOT NULL,
    node_id TEXT,
    source_id TEXT,
    target_id TEXT,
    label TEXT,
    agent_id TEXT NOT NULL,
    decided_by TEXT NOT NULL,
    recorded_at TEXT NOT NULL,
    CHECK (
        (kind = 'node' AND node_id IS NOT NULL
            AND source_id IS NULL AND target_id IS NULL AND label IS NULL)
        OR (kind = 'edge' AND node_id IS NULL
            AND source_id IS NOT NULL AND target_id IS NOT NULL
            AND label IS NOT NULL)
    )
)
"""


def _ownerless_edge_owners_sql(restriction: str = "") -> str:
    """SELECT each ownerless edge whose endpoints have exactly one common owner.

    Rows are ``(source_id, target_id, label, agent_id)``, ``agent_id`` being
    that one owner. An ownerless legacy edge can be assigned only then.
    Existing edge ownership is authoritative and independent of endpoint
    ownership: rerunning this must never grant a newly-added common node owner
    access to another tenant's already-owned edge payload.

    The #2649 backfill takes every such edge; the #4257 repair passes a
    ``restriction`` over ``e`` (graph_edges) that bounds it to edges at the
    nodes it removed.
    """
    bound = f"AND ({restriction}) " if restriction else ""
    return (
        "SELECT e.source_id, e.target_id, e.label, MIN(src.agent_id) AS agent_id "
        "FROM graph_edges e "
        "JOIN graph_node_owners src ON src.node_id = e.source_id "
        "JOIN graph_node_owners dst "
        "  ON dst.node_id = e.target_id "
        " AND dst.agent_id = src.agent_id "
        "WHERE NOT EXISTS ("
        "  SELECT 1 FROM graph_edge_owners existing_owner "
        "  WHERE existing_owner.source_id = e.source_id "
        "    AND existing_owner.target_id = e.target_id "
        "    AND existing_owner.label = e.label"
        ") "
        + bound
        + "GROUP BY e.source_id, e.target_id, e.label "
        "HAVING COUNT(DISTINCT src.agent_id) = 1"
    )


_SQLSTATE = re.compile(r"[0-9A-Z]{5}")


def database_error_summary(error: BaseException) -> str:
    """Name a database error by its classes and SQLSTATE, never by its text.

    A driver's text can carry row data: a PostgreSQL constraint error ends in a
    DETAIL line quoting the key's values, and a ``concept:`` node id holds
    label text. This names the error and each error it was raised from
    (``QueryError from UniqueViolationError``), plus the first SQLSTATE among
    them, so a surface every agent on a shared database reads (health,
    ``health_log``) can say what failed without saying which row. The full
    text belongs in the log alone (#4293).
    """
    names: List[str] = []
    sqlstate: Optional[str] = None
    seen: Set[int] = set()
    current: Optional[BaseException] = error
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        names.append(type(current).__name__)
        code = getattr(current, "sqlstate", None)
        if sqlstate is None and isinstance(code, str) and _SQLSTATE.fullmatch(code):
            sqlstate = code
        current = current.__cause__
    summary = " from ".join(names)
    return summary if sqlstate is None else f"{summary} (SQLSTATE {sqlstate})"


class OwnershipRepairError(RuntimeError):
    """The #4257 ownership repair refused to run, or failed and rolled back.

    A refusal is raised before the repair writes anything; a database failure
    inside it is raised after its own transaction has rolled back. Either way
    nothing it did remains. ``_init_schema`` catches exactly this error, logs
    it and continues boot; every other error propagates.

    ``str()`` is the full account, for the ERROR log. ``reason`` is what is
    kept for health: a refusal's own words, or for a database failure its
    error classes and SQLSTATE (:func:`database_error_summary`), never the
    driver's text.
    """

    def __init__(self, message: str, *, reason: Optional[str] = None) -> None:
        super().__init__(message)
        self.reason = message if reason is None else reason


@dataclass(frozen=True)
class OwnershipRepairState:
    """Whether the #4257 repair is still pending on one database (F3).

    ``attempted`` and ``reason`` describe this process only: an attempt in
    progress has no reason yet, and a refusal or failure keeps its reason here
    until the process ends. Another process, or one that never attempted the
    repair, knows only that it is pending.

    ``refused_on_every_start`` is the exception: a backend that cannot say
    whether a transaction is open is refused by F1 every time, so no start can
    run the repair there. ``reason`` then says so even before an attempt.
    """

    pending: bool
    attempted: bool = False
    reason: Optional[str] = None
    refused_on_every_start: bool = False


@dataclass
class _OwnershipRepairAttempt:
    """This process's attempt at the #4257 repair on one database."""

    #: The refusal or failure, once there is one.
    reason: Optional[str] = None
    #: The connection an in-memory database's key names. Its ``id`` can be
    #: reused once the connection is collected, so the entry checks it is
    #: still the same object.
    connection: Optional["weakref.ReferenceType[Any]"] = None


#: Each database this process attempted the #4257 repair on, by key (S5). An
#: entry exists while an attempt runs and after it is refused or fails, so a
#: ``from_pool()`` burst attempts at most once per process. A success removes
#: its entry: the marker is the durable truth, and the next process start
#: retries a database whose marker is missing.
_OWNERSHIP_REPAIR_ATTEMPTS: Dict[Tuple[Any, ...], _OwnershipRepairAttempt] = {}

#: The entry recorded, once per process, when a database could not be
#: identified for the guard (``_ownership_repair_key`` failed). Nothing tells
#: one unidentified database from another, so the first one's ERROR stands for
#: all of them and is not logged again; each database object keeps its own
#: reason for health (#4293).
_UNIDENTIFIED_OWNERSHIP_REPAIR: Tuple[str] = ("unidentified",)

#: The opening of every ERROR line the #4257 repair logs while it is pending.
#: Doctor, which cannot read another process's reason, names this line.
OWNERSHIP_4257_PENDING_LOG = f"Ownership repair {OWNERSHIP_4257_REPAIR} (#4257) is pending"

#: Why no start can run the repair on a backend that cannot say whether a
#: transaction is open, before this process has attempted it there.
_OWNERSHIP_REPAIR_ALWAYS_REFUSED = (
    "this database adapter cannot say whether a transaction is open, and the "
    "repair runs only when none is, so every start refuses it"
)


def sqlite_ownership_repair_key(path: str) -> Tuple[str, str]:
    """The guard key of a SQLite database file: its real path.

    Two spellings of one file (relative, absolute, through a symbolic link)
    share one key.
    """
    return ("sqlite", os.path.realpath(path))


def _ownership_repair_attempt(
    key: Tuple[Any, ...], connection: Any
) -> Optional[_OwnershipRepairAttempt]:
    """This process's attempt for ``key``, unless it belonged to a dead connection."""
    attempt = _OWNERSHIP_REPAIR_ATTEMPTS.get(key)
    if (
        attempt is not None
        and attempt.connection is not None
        and attempt.connection() is not connection
    ):
        del _OWNERSHIP_REPAIR_ATTEMPTS[key]
        return None
    return attempt


def _transaction_origin(error: BaseException) -> BaseException:
    """``error`` without the ``TransactionError`` an owning transaction wrapped it in."""
    origin = error
    while isinstance(origin, TransactionError) and isinstance(
        origin.__cause__, Exception
    ):
        origin = origin.__cause__
    return origin


def _ownership_repair_failure(error: Exception) -> BaseException:
    """What an error inside the #4257 repair becomes at its boundary (F2).

    Execution control, ``ExecutionCommitOutcomeError`` included, is returned
    unchanged: whether the repair committed is then unknown. A database
    failure becomes :class:`OwnershipRepairError`, whose message carries the
    driver's text for the log and whose ``reason`` carries only its classes
    and SQLSTATE. Anything else, such as a ``TypeError``, is a defect in the
    repair and is returned as raised, not as the ``TransactionError`` the
    owning transaction wrapped it in, so it propagates and fails loudly.
    """
    if is_execution_control_error(error) or isinstance(
        error, ExecutionCommitOutcomeError
    ):
        return error
    origin = _transaction_origin(error)
    if isinstance(origin, OwnershipRepairError):
        return origin
    if isinstance(origin, (DatabaseError, sqlite3.Error)):
        failure = OwnershipRepairError(
            f"failed: {type(origin).__name__}: {origin}",
            reason=f"failed: {database_error_summary(origin)}",
        )
        failure.__cause__ = error
        return failure
    return origin


#: The counts the #4257 repair logs, in the order it logs them. ``U`` is the
#: number of removed nodes left with no owner row at all.
_OWNERSHIP_4257_COUNTS = ("K1", "K2", "D1", "D2", "D3", "E1", "E2", "U")


def _ownership_4257_rule(
    node_id: str,
    owner: str,
    prefix: str,
    tag: Any,
    roots: Set[str],
) -> Tuple[str, Optional[str]]:
    """Judge one candidate owner row of the #4257 repair: ``(rule, decided_by)``.

    A candidate is an owner row ``(N, X)`` where ``N`` begins ``P || X || ':'``
    for an id-family prefix ``P`` and the rest of ``N`` is empty or holds a
    ``:``: a row the old prefix loop could write and the twin cannot.
    ``tag`` is the node's ``properties.agent_id``. The rules are disjoint,
    and each is checked whole, in this order:

    ====  ==================================================  ======  ==========
    rule  condition                                           action  decided_by
    ====  ==================================================  ======  ==========
    D1    tag non-empty and not X                             delete  the tag
    D2    tag empty; P is ``message:``, ``action:`` or        delete  P
          ``graduation:``; the rest of N holds a ``:``
    D3    tag empty; P is ``concept:`` or ``decision:``;      delete  longest Y
          another root Y begins ``X || ':'`` and N begins
          ``P || Y || ':'``
    K1    tag = X                                             keep
    K2    anything else                                       keep    (counted)
    ====  ==================================================  ======  ==========

    D1 rests on the tag and D2 on the suffix a token family always writes.
    D3 is a tie-break in favour of the longer root, not a contradiction:
    ``concept:{X}:b:foo`` is X's concept ``b:foo`` or Y's ``foo``, and nothing
    in the row says which. Keeping X's row would leave two owners on one node,
    and the repair never runs again. A root is an owner row whose node id is
    its agent id.
    """
    tag = None if tag is None else str(tag)
    if tag and tag != owner:
        return "D1", tag
    # A token family never writes ':' in its suffix, so a remainder holding
    # one is a longer DID's id. An empty remainder is no such evidence:
    # ``{P}{X}:`` can name only X, so it falls through to K2 (rv-4257-4).
    remainder = node_id[len(prefix) + len(owner) + 1:]
    if not tag and prefix in TOKEN_SUFFIX_PREFIXES and ":" in remainder:
        return "D2", prefix
    if not tag and prefix in FREE_SUFFIX_PREFIXES:
        longer = [
            root for root in roots
            if root != owner
            and root.startswith(owner + ":")
            and node_id.startswith(prefix + root + ":")
        ]
        if longer:
            return "D3", max(longer, key=len)
    if tag == owner:
        return "K1", None
    return "K2", None


# Core schema - written in SQLite style, converted for PostgreSQL
CORE_SCHEMA = """
CREATE TABLE IF NOT EXISTS files (
    content_hash TEXT PRIMARY KEY,
    original_name TEXT NOT NULL,
    content BLOB,
    metadata TEXT
);

-- A content-addressed blob can be referenced by more than one agent, but the
-- physical ``files`` row is not itself a tenant boundary.  Keep the reference
-- metadata beside the authoritative owner witness so a tenant-bound reader
-- never learns another tenant's filename or metadata through deduplication.
CREATE TABLE IF NOT EXISTS file_owners (
    content_hash TEXT NOT NULL,
    agent_id TEXT NOT NULL,
    original_name TEXT NOT NULL,
    metadata TEXT,
    PRIMARY KEY (content_hash, agent_id)
);

CREATE INDEX IF NOT EXISTS idx_file_owners_agent
    ON file_owners(agent_id, content_hash);

CREATE TABLE IF NOT EXISTS graph_nodes (
    node_id TEXT PRIMARY KEY,
    node_type TEXT NOT NULL,
    label TEXT NOT NULL,
    properties TEXT
);

CREATE INDEX IF NOT EXISTS idx_graph_nodes_type ON graph_nodes(node_type);
CREATE INDEX IF NOT EXISTS idx_graph_nodes_type_label ON graph_nodes(node_type, label);

CREATE TABLE IF NOT EXISTS graph_edges (
    source_id TEXT NOT NULL,
    target_id TEXT NOT NULL,
    label TEXT NOT NULL,
    properties TEXT,
    PRIMARY KEY (source_id, target_id, label)
);

CREATE INDEX IF NOT EXISTS idx_graph_edges_target ON graph_edges(target_id, label);
CREATE INDEX IF NOT EXISTS idx_graph_edges_label ON graph_edges(label);

-- Authoritative tenant ownership for graph rows.  Ownership is kept outside
-- properties JSON because graph nodes such as content-addressed constitutions
-- can legitimately be shared by multiple agents, while an edge has its own
-- disclosure boundary independent of either endpoint (#2649).
CREATE TABLE IF NOT EXISTS graph_node_owners (
    node_id TEXT NOT NULL,
    agent_id TEXT NOT NULL,
    PRIMARY KEY (node_id, agent_id)
);

CREATE INDEX IF NOT EXISTS idx_graph_node_owners_agent
    ON graph_node_owners(agent_id, node_id);

CREATE TABLE IF NOT EXISTS graph_edge_owners (
    source_id TEXT NOT NULL,
    target_id TEXT NOT NULL,
    label TEXT NOT NULL,
    agent_id TEXT NOT NULL,
    PRIMARY KEY (source_id, target_id, label, agent_id)
);

CREATE INDEX IF NOT EXISTS idx_graph_edge_owners_agent
    ON graph_edge_owners(agent_id, source_id, target_id, label);

CREATE TABLE IF NOT EXISTS document_chunks (
    chunk_id INTEGER PRIMARY KEY AUTOINCREMENT,
    file_hash TEXT NOT NULL,
    content TEXT NOT NULL,
    embedding BLOB
);

-- Chunk text is caller-supplied and is therefore a separate tenant
-- capability from the content-addressed file bytes. Two agents may own the
-- same file without sharing annotations or derived chunk content.
CREATE TABLE IF NOT EXISTS document_chunk_owners (
    chunk_id INTEGER NOT NULL,
    agent_id TEXT NOT NULL,
    PRIMARY KEY (chunk_id, agent_id)
);

CREATE INDEX IF NOT EXISTS idx_document_chunk_owners_agent
    ON document_chunk_owners(agent_id, chunk_id);

-- One-time data-migration markers. Expensive backfills (e.g. the #2649
-- ownership ledgers) record a row here once they succeed so they are not
-- re-run on every _init_schema()/from_pool() — repeated multi-join scans on a
-- populated database caused lock contention and statement timeouts.
CREATE TABLE IF NOT EXISTS schema_backfills (
    name TEXT PRIMARY KEY,
    completed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- conversation_history is created from
-- ``conversation_created_at.conversation_history_ddl()``, immediately before
-- this schema runs, and NOT from this text. Its CHECK is per-backend, and
-- ``normalize_schema`` strips ``DEFAULT CURRENT_TIMESTAMP`` on the way to
-- SQLite (#3048) — the column that has to stop being nullable is the last one
-- that can afford to lose its default. The indexes below still belong here,
-- because the table exists by the time they run.

CREATE TABLE IF NOT EXISTS conversation_lexical_tokens (
    agent_id TEXT NOT NULL,
    lexical_index_id TEXT NOT NULL,
    token_hash TEXT NOT NULL,
    PRIMARY KEY (agent_id, lexical_index_id, token_hash)
);

CREATE INDEX IF NOT EXISTS idx_conversation_lexical_token_lookup
    ON conversation_lexical_tokens(agent_id, token_hash);

CREATE INDEX IF NOT EXISTS idx_conversation_agent_id ON conversation_history(agent_id);
CREATE INDEX IF NOT EXISTS idx_conversation_agent_created_at
    ON conversation_history(agent_id, created_at DESC);
-- idx_conversation_deleted_at lives in _init_schema (after the
-- soft-delete migration runs). Legacy DBs predate the column and
-- would crash here. See #795.

-- User-assigned conversation titles (issue #716).  Decoupled from
-- conversation_history so renames are a single-row upsert instead of a
-- metadata-JSON edit on an encrypted message.  Nullable name means
-- "cleared — use the computed display title instead."
CREATE TABLE IF NOT EXISTS conversation_titles (
    agent_id   TEXT NOT NULL,
    session_id TEXT NOT NULL,
    name       TEXT,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (agent_id, session_id)
);

CREATE INDEX IF NOT EXISTS idx_conversation_titles_agent
    ON conversation_titles(agent_id);

-- The #2959 session projection -- conversation_sessions, its watermark and the
-- change ledger the triggers fill -- is deliberately NOT declared in this
-- block. Those three tables and the triggers that keep them honest are one
-- design (a table without its trigger is a projection that reports itself
-- current forever), and CREATE TABLE IF NOT EXISTS in this loop is idempotent
-- in SEQUENCE but unsafe in PARALLEL: _init_schema runs on every from_pool(),
-- so a post-upgrade request burst has concurrent initializers racing in
-- PostgreSQL's catalogs. They are created together through
-- AsyncDatabase.ensure_session_projection_schema, which owns the probe ->
-- migration lock -> re-probe that closes it. The DDL lives beside the contract
-- in storage/conversation_sessions.py.

CREATE TABLE IF NOT EXISTS model_usage (
    model_id TEXT PRIMARY KEY,
    provider TEXT NOT NULL,
    last_used TIMESTAMP NOT NULL,
    use_count INTEGER DEFAULT 0,
    total_tokens INTEGER DEFAULT 0,
    cache_creation_input_tokens BIGINT NOT NULL DEFAULT 0,
    cache_read_input_tokens BIGINT NOT NULL DEFAULT 0,
    cache_creation_input_tokens_report_count BIGINT NOT NULL DEFAULT 0,
    cache_read_input_tokens_report_count BIGINT NOT NULL DEFAULT 0,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS wallet_state (
    agent_id TEXT PRIMARY KEY,
    main_balance TEXT NOT NULL,
    audit_balance TEXT NOT NULL,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS wallet_transactions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    agent_id TEXT NOT NULL,
    transaction_type TEXT NOT NULL,
    currency TEXT NOT NULL DEFAULT 'FIL',
    amount TEXT NOT NULL,
    memo TEXT,
    new_balance TEXT NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS temporal_patterns (
    id TEXT PRIMARY KEY,
    agent_id TEXT NOT NULL,
    pattern_type TEXT NOT NULL,
    description TEXT NOT NULL,
    trigger_conditions TEXT,
    confidence REAL DEFAULT 0.0,
    observations INTEGER DEFAULT 0,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_temporal_patterns_agent ON temporal_patterns(agent_id);

CREATE TABLE IF NOT EXISTS memory_episodes (
    id TEXT PRIMARY KEY,
    agent_id TEXT NOT NULL,
    title TEXT NOT NULL,
    summary TEXT,
    timespan_start TIMESTAMP,
    timespan_end TIMESTAMP,
    key_message_ids TEXT,
    emotional_arc TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    importance REAL DEFAULT 0.5,
    access_count INTEGER DEFAULT 0,
    embedding_vec BLOB,
    embedding_profile_id TEXT,
    excluded_from_context INTEGER DEFAULT 0
);

CREATE INDEX IF NOT EXISTS idx_memory_episodes_agent ON memory_episodes(agent_id);

CREATE TABLE IF NOT EXISTS reflection_insights (
    id TEXT PRIMARY KEY,
    agent_id TEXT NOT NULL,
    session_id TEXT,
    type TEXT NOT NULL,
    title TEXT NOT NULL,
    description TEXT,
    evidence TEXT,
    confidence REAL DEFAULT 0.5,
    actionable INTEGER DEFAULT 0,
    suggested_action TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_reflection_insights_agent ON reflection_insights(agent_id);
CREATE INDEX IF NOT EXISTS idx_reflection_insights_session ON reflection_insights(session_id);

CREATE TABLE IF NOT EXISTS reflection_sessions (
    id TEXT PRIMARY KEY,
    agent_id TEXT NOT NULL,
    trigger TEXT NOT NULL,
    started_at TIMESTAMP,
    completed_at TIMESTAMP,
    interactions_analyzed INTEGER DEFAULT 0,
    episodes_analyzed INTEGER DEFAULT 0,
    insights_generated INTEGER DEFAULT 0,
    improvements_proposed INTEGER DEFAULT 0,
    improvements_approved INTEGER DEFAULT 0,
    error TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_reflection_sessions_agent ON reflection_sessions(agent_id);

CREATE TABLE IF NOT EXISTS improvement_proposals (
    id TEXT PRIMARY KEY,
    agent_id TEXT NOT NULL,
    insight_id TEXT,
    title TEXT NOT NULL,
    description TEXT,
    change_type TEXT NOT NULL,
    proposed_change TEXT NOT NULL,
    requires_approval INTEGER DEFAULT 1,
    approved INTEGER DEFAULT 0,
    rejection_reason TEXT,
    approved_at TIMESTAMP,
    approved_by TEXT,
    applied_at TIMESTAMP,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_improvement_proposals_agent ON improvement_proposals(agent_id);

CREATE TABLE IF NOT EXISTS behavior_rules (
    id TEXT PRIMARY KEY,
    agent_id TEXT NOT NULL,
    proposal_id TEXT NOT NULL,
    trigger_condition TEXT NOT NULL,
    action TEXT NOT NULL,
    change_type TEXT NOT NULL,
    active INTEGER DEFAULT 1,
    priority INTEGER DEFAULT 0,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    deactivated_at TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_behavior_rules_agent ON behavior_rules(agent_id);
CREATE INDEX IF NOT EXISTS idx_behavior_rules_active ON behavior_rules(agent_id, active);

-- Service API Key Management (BYOK + Managed)
CREATE TABLE IF NOT EXISTS service_providers (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    supports_sub_accounts INTEGER DEFAULT 0,
    referral_program_url TEXT,
    api_docs_url TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS user_service_keys (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    provider_id TEXT NOT NULL,
    key_mode TEXT NOT NULL CHECK (key_mode IN ('byok', 'managed')),
    encrypted_key BLOB NOT NULL,
    key_hash TEXT NOT NULL,
    quota_limit INTEGER,
    quota_used INTEGER DEFAULT 0,
    referral_code TEXT,
    is_active INTEGER DEFAULT 1,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    expires_at TIMESTAMP,
    UNIQUE(user_id, provider_id)
);

CREATE INDEX IF NOT EXISTS idx_user_service_keys_user ON user_service_keys(user_id);
CREATE INDEX IF NOT EXISTS idx_user_service_keys_provider ON user_service_keys(provider_id);

CREATE TABLE IF NOT EXISTS agent_service_keys (
    id TEXT PRIMARY KEY,
    agent_did TEXT NOT NULL,
    provider_id TEXT NOT NULL,
    encrypted_key TEXT NOT NULL,
    key_hash TEXT NOT NULL,
    quota_limit INTEGER,
    quota_used INTEGER DEFAULT 0,
    is_active INTEGER DEFAULT 1,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(agent_did, provider_id)
);

CREATE INDEX IF NOT EXISTS idx_agent_service_keys_agent ON agent_service_keys(agent_did);
CREATE INDEX IF NOT EXISTS idx_agent_service_keys_provider ON agent_service_keys(provider_id);

-- Zero-knowledge user BYOK credentials. The platform stores only ciphertext
-- plus per-row KDF salt and AEAD nonce. Decryption requires a per-request user
-- passphrase and never falls back to KESTREL_DATA_KEY or any host/user master.
CREATE TABLE IF NOT EXISTS user_byok_service_keys (
    id TEXT PRIMARY KEY,
    agent_did TEXT NOT NULL,
    provider_id TEXT NOT NULL,
    encrypted_key TEXT NOT NULL,
    key_salt TEXT NOT NULL,
    key_nonce TEXT NOT NULL,
    key_hash TEXT NOT NULL,
    kdf TEXT NOT NULL DEFAULT 'PBKDF2-SHA256',
    kdf_iterations INTEGER NOT NULL DEFAULT 600000,
    is_active INTEGER DEFAULT 1,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(agent_did, provider_id)
);

CREATE INDEX IF NOT EXISTS idx_user_byok_keys_agent ON user_byok_service_keys(agent_did);
CREATE INDEX IF NOT EXISTS idx_user_byok_keys_provider ON user_byok_service_keys(provider_id);

-- Host (operator) master credentials for the HOST_MASTER_PROVISIONED
-- payer-policy path. Single host per deployment. The user-master and
-- sponsor variants follow. All three are written through
-- kestrel_sovereign.security.principal_master_key_store. See
-- kestrel_sovereign.security.host_key_storage.HostKeyStorage.
CREATE TABLE IF NOT EXISTS host_service_keys (
    id TEXT PRIMARY KEY,
    provider_id TEXT NOT NULL UNIQUE,
    encrypted_key TEXT NOT NULL,
    key_hash TEXT NOT NULL,
    is_active INTEGER DEFAULT 1,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_host_service_keys_provider ON host_service_keys(provider_id);

-- Per-user master credentials for the USER_MASTER_PROVISIONED payer-policy
-- path: a named user's master account funds an agent, and the resolver mints
-- a per-agent child against it (same shape as host_service_keys, but scoped
-- per master_did = the funding user's DID). See
-- kestrel_sovereign.security.user_master_key_storage.UserMasterKeyStorage.
CREATE TABLE IF NOT EXISTS user_master_service_keys (
    id TEXT PRIMARY KEY,
    master_did TEXT NOT NULL,
    provider_id TEXT NOT NULL,
    encrypted_key TEXT NOT NULL,
    key_hash TEXT NOT NULL,
    is_active INTEGER DEFAULT 1,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(master_did, provider_id)
);

CREATE INDEX IF NOT EXISTS idx_user_master_keys_did ON user_master_service_keys(master_did);
CREATE INDEX IF NOT EXISTS idx_user_master_keys_provider ON user_master_service_keys(provider_id);

-- Per-sponsor master credentials for the SPONSOR payer-policy path: a named
-- third party (e.g. an org) funds agents, and the resolver mints a per-agent
-- child against the sponsor's master (same shape as user_master_service_keys,
-- scoped per master_did = the sponsor's DID). See
-- kestrel_sovereign.security.sponsor_key_storage.SponsorKeyStorage.
CREATE TABLE IF NOT EXISTS sponsor_master_service_keys (
    id TEXT PRIMARY KEY,
    master_did TEXT NOT NULL,
    provider_id TEXT NOT NULL,
    encrypted_key TEXT NOT NULL,
    key_hash TEXT NOT NULL,
    is_active INTEGER DEFAULT 1,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(master_did, provider_id)
);

CREATE INDEX IF NOT EXISTS idx_sponsor_master_keys_did ON sponsor_master_service_keys(master_did);
CREATE INDEX IF NOT EXISTS idx_sponsor_master_keys_provider ON sponsor_master_service_keys(provider_id);

-- Sponsor -> beneficiary (agent) roster: which sponsor funds which agent. A
-- policy builder consults this to set PayerSpec(kind=SPONSOR, master_did=...)
-- for an enrolled agent. One funding sponsor per agent (per-agent model).
-- Authority/consent for enrollment is a product concern, not enforced here.
-- (Schema comments must not contain a semicolon: _init_schema splits on it.)
CREATE TABLE IF NOT EXISTS sponsor_beneficiaries (
    sponsor_did TEXT NOT NULL,
    agent_did TEXT NOT NULL,
    is_active INTEGER DEFAULT 1,
    enrolled_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (agent_did)
);

CREATE INDEX IF NOT EXISTS idx_sponsor_beneficiaries_sponsor ON sponsor_beneficiaries(sponsor_did);

CREATE TABLE IF NOT EXISTS service_key_usage (
    id TEXT PRIMARY KEY,
    key_id TEXT NOT NULL,
    key_type TEXT NOT NULL CHECK (key_type IN ('user', 'agent', 'companion')),
    provider_id TEXT NOT NULL,
    operation TEXT NOT NULL,
    units_consumed INTEGER DEFAULT 1,
    cost_estimate_usd REAL,
    companion_id TEXT,
    request_metadata TEXT,
    recorded_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_service_key_usage_key ON service_key_usage(key_id);
CREATE INDEX IF NOT EXISTS idx_service_key_usage_recorded ON service_key_usage(recorded_at);

CREATE TABLE IF NOT EXISTS agent_metadata (
    agent_id TEXT NOT NULL,
    key TEXT NOT NULL,
    value TEXT NOT NULL,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (agent_id, key)
);

CREATE INDEX IF NOT EXISTS idx_agent_metadata_agent ON agent_metadata(agent_id);

-- Private resources attached to a local agent identity record. Resource
-- contents are encrypted before storage. Public metadata must only contain
-- safe pointers/hashes/provenance and never the private body.
CREATE TABLE IF NOT EXISTS agent_identity_resources (
    id TEXT PRIMARY KEY,
    agent_id TEXT NOT NULL,
    resource_id TEXT NOT NULL,
    resource_type TEXT NOT NULL,
    version INTEGER NOT NULL,
    is_current INTEGER DEFAULT 0,
    content_ciphertext BLOB NOT NULL,
    content_hash TEXT NOT NULL,
    content_bytes INTEGER NOT NULL,
    encryption TEXT NOT NULL,
    provenance TEXT,
    public_metadata TEXT,
    anchoring_metadata TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(agent_id, resource_type, version)
);

CREATE INDEX IF NOT EXISTS idx_agent_identity_resources_agent
    ON agent_identity_resources(agent_id, resource_type);
CREATE INDEX IF NOT EXISTS idx_agent_identity_resources_current
    ON agent_identity_resources(agent_id, resource_type, is_current);
CREATE INDEX IF NOT EXISTS idx_agent_identity_resources_resource
    ON agent_identity_resources(resource_id);

-- Bootstrap Config: Per-agent configuration for bootstrap file loading convention
CREATE TABLE IF NOT EXISTS bootstrap_config (
    id TEXT PRIMARY KEY,
    agent_id TEXT NOT NULL,
    file_name TEXT NOT NULL,
    file_path TEXT DEFAULT '',
    enabled INTEGER DEFAULT 1,
    priority INTEGER DEFAULT 100,
    max_size_bytes INTEGER DEFAULT 10240,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_bootstrap_config_agent ON bootstrap_config(agent_id);
CREATE UNIQUE INDEX IF NOT EXISTS idx_bootstrap_config_agent_file ON bootstrap_config(agent_id, file_name);

-- Saved Items: Unified storage for stashes, files, excerpts, and structured items
CREATE TABLE IF NOT EXISTS saved_items (
    id TEXT PRIMARY KEY,
    agent_id TEXT NOT NULL,
    item_type TEXT NOT NULL,
    name TEXT NOT NULL,
    summary TEXT,
    content TEXT NOT NULL,
    content_hash TEXT,
    ipfs_cid TEXT,
    embedding BLOB,
    source_type TEXT,
    source_ref TEXT,
    schema_id TEXT,
    tags TEXT,
    metadata TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_saved_items_agent ON saved_items(agent_id);
CREATE INDEX IF NOT EXISTS idx_saved_items_type ON saved_items(agent_id, item_type);
CREATE INDEX IF NOT EXISTS idx_saved_items_hash ON saved_items(content_hash);

-- ============================================================================
-- wait_signal_state — durable dedup/delivery ledger for the generic wait
-- reconciler (Wave 2 of #1860). One row per (agent_id, kind, handle) the
-- reconciler has observed. Mirrors what talon_monitor used to stash inside
-- jobs.json (last_signaled_status plus the pending_signal_* fields), but
-- generically for EVERY MonitorableWaitable provider.
--
--   - last_signaled_outcome  application-level dedup: the terminal Outcome
--                            value we have already delivered a signal for, so
--                            the next tick does not re-fire the same transition
--   - last_delivery_*        diagnostics plus retry accounting (attempts caps
--                            the soft-fail retry loop, MAX_DELIVERY_ATTEMPTS).
--                            last_delivery_status composes the dispatch result
--                            with a VISIBILITY verdict (ok_queued /
--                            ok_unsurfaced / ok_unbound /
--                            ok_visibility_unknown) so it can never again read
--                            a bare "ok" for a wake nobody could see (#2922)
--   - last_surface_status    the dispatcher's raw account of what the
--                            signal_completed SSE emit did (queued / buffered
--                            / rejected / emit_failed / no_emitter /
--                            not_applicable / unknown). Diagnostic provenance
--                            for the composed status above. NULL on rows
--                            predating #2922 and on non-delivery outcomes
--   - pending_signal_*       the two-phase harvest set: a signal we enqueued
--                            but have not yet confirmed delivered, cleared on
--                            harvest (record_delivery) so a restart that lost
--                            the in-memory task re-detects and retries
--   - watching               explicit watched-handle flag: the agent called
--                            wait(target, mode="signal") to register a watch on
--                            this (kind, handle). The reconciler polls watched
--                            handles via provider.poll() even when the provider
--                            is poll-only (not MonitorableWaitable), so EVERY
--                            async waitable is wakeable without auto-waking all
--                            tasks (which would self-wake on inbound work)
--                            (cleared again when the watch fires, #3399)
--   - watch_baseline         the terminal-event token a watch was (re)armed
--                            over (#3399): the wake in flight, else the one
--                            last delivered, when the agent registered it.
--                            Delivering any other token disarms the watch, so
--                            re-registering a watch that has fired re-arms it
--                            instead of leaving it inert
--   - watch_origin_session_id the chat session of the turn that registered
--                            the watch (#3663). The reconciler binds the wake
--                            to it, and asks the provider only when it is
--                            NULL. A registration made outside any session
--                            keeps the stored value, so re-arming from an
--                            unattended context does not unbind the chain
--   - last_delivered_at      the time of the last delivered wake for this
--                            handle: when the poll that built it began, never
--                            the later harvest. Unlike
--                            last_delivery_attempt_at, a later transition's
--                            attempts never overwrite it, so a re-emitted
--                            wake can say when the handle was last woken and
--                            whether its event is older than that (#3390)
--
-- ``agent_id`` scopes rows to the OWNING agent for shared-backend isolation,
-- like the sender-scoped native question ledger.
CREATE TABLE IF NOT EXISTS wait_signal_state (
    agent_id TEXT NOT NULL DEFAULT '',
    kind TEXT NOT NULL,
    handle TEXT NOT NULL,
    last_signaled_outcome TEXT,
    last_delivery_status TEXT,
    last_surface_status TEXT,
    last_delivery_error TEXT,
    last_delivery_attempts INTEGER NOT NULL DEFAULT 0,
    last_delivery_attempt_at TIMESTAMP,
    -- Attempts belong to a TRANSITION, not to a handle (#3105). A provider
    -- that corrects a terminal state (talon finished_unknown -> failed) starts
    -- a new transition whose first wake is news, not attempt N+1 of the old
    -- one. This records which signaled token the counter is counting.
    attempts_signaled_target TEXT NOT NULL DEFAULT '',
    -- When the current attempt was DISPATCHED. last_delivery_attempt_at is
    -- rewritten at harvest time, so it answers "when did we last look", not
    -- "when did we try" — a difference measured at 41 minutes live.
    last_attempt_started_at TIMESTAMP,
    -- A wake whose cognition could not run because the model provider named
    -- its own retry time (#3302) is parked until then instead of spending
    -- delivery attempts inside that window. NULL when nothing is parked.
    delivery_deferred_until TIMESTAMP,
    -- How many times this transition's wake was parked that way.
    delivery_deferrals INTEGER NOT NULL DEFAULT 0,
    -- The recorded attempt count a wake was locked at when it reached the
    -- retry cap (#3391), copied from last_delivery_attempts by the lock
    -- itself. NULL on every row that is not currently locked.
    delivery_locked_attempts INTEGER,
    pending_signal_id TEXT,
    pending_signaled_target TEXT,
    pending_signal_enqueued_at TIMESTAMP,
    watching INTEGER NOT NULL DEFAULT 0,
    watch_baseline TEXT,
    watch_origin_session_id TEXT,
    last_delivered_at TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (agent_id, kind, handle)
);
CREATE INDEX IF NOT EXISTS idx_wait_signal_state_pending
    ON wait_signal_state(agent_id, pending_signal_id);

-- ============================================================================
-- operator_notice_audit — lifecycle record for turn-time operator notices
-- (#2530). One row per source event in one notice. Rows sharing a notice_id
-- move together.
--
-- NOTE: _init_schema splits this file on the statement separator with no SQL
-- parser, so a semicolon anywhere in these comments silently cuts the
-- following CREATE in half and breaks schema init for EVERY table below it.
-- Keep prose here semicolon-free (see
-- test_core_schema_statements_are_executable).
--
-- An operator notice annotates a turn already in flight (auto-mode change,
-- low token budget, governance delta). It never wakes the agent and never
-- originates work, so it is NOT a signal and does not belong in signal_log —
-- writing it there required fabricating an unregistered SourceRegistration
-- and a hardcoded delivered:true. This table is that record's own home.
--
--   - state          collected -> injected -> delivered | failed | cancelled.
--                    collected/injected are explicitly NOT delivery claims.
--                    A row stuck there IS the negative evidence that a notice
--                    was consumed and then lost.
--   - durable_trace  whether the notice left something durable behind. True
--                    only for a persisted fallback (user-role) notice. Inline
--                    system notices are ephemeral by construction (#2009).
--   - requeued       whether the producer's pending events and dedupe state
--                    were rolled back so the notice retries next turn.
--
-- Payloads are operator facts and routing metadata only — the rendered notice
-- prose and user content never reach this table. See
-- kestrel_sovereign/storage/operator_notice_store.py.
CREATE TABLE IF NOT EXISTS operator_notice_audit (
    id TEXT PRIMARY KEY,
    notice_id TEXT NOT NULL,
    agent_id TEXT NOT NULL DEFAULT '',
    session_id TEXT,
    source TEXT NOT NULL,
    event_index INTEGER NOT NULL DEFAULT 0,
    delivery_role TEXT NOT NULL,
    fallback INTEGER NOT NULL DEFAULT 0,
    route TEXT NOT NULL DEFAULT '',
    payload TEXT,
    state TEXT NOT NULL DEFAULT 'collected' CHECK (
        state IN ('collected', 'injected', 'delivered', 'failed', 'cancelled')
    ),
    state_reason TEXT NOT NULL DEFAULT '',
    durable_trace INTEGER NOT NULL DEFAULT 0,
    requeued INTEGER NOT NULL DEFAULT 0,
    collected_at TIMESTAMP NOT NULL,
    injected_at TIMESTAMP,
    settled_at TIMESTAMP,
    retention_until TIMESTAMP NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_operator_notice_audit_notice
    ON operator_notice_audit(agent_id, notice_id);
CREATE INDEX IF NOT EXISTS idx_operator_notice_audit_state
    ON operator_notice_audit(agent_id, state);
CREATE INDEX IF NOT EXISTS idx_operator_notice_audit_retention
    ON operator_notice_audit(retention_until);
"""

# Backend-specific JSON-path indexes on graph_nodes properties.
# These cannot go through normalize_schema because the JSON extraction
# syntax differs fundamentally between SQLite and PostgreSQL.
_SQLITE_JSON_INDEXES = """
CREATE INDEX IF NOT EXISTS idx_graph_nodes_agent
  ON graph_nodes(node_type, json_extract(properties, '$.agent_id'));
CREATE INDEX IF NOT EXISTS idx_graph_nodes_action_status
  ON graph_nodes(json_extract(properties, '$.status'))
  WHERE node_type = 'action_item';
CREATE INDEX IF NOT EXISTS idx_graph_nodes_todo_status
  ON graph_nodes(json_extract(properties, '$.status'))
  WHERE node_type = 'todo_item';
CREATE INDEX IF NOT EXISTS idx_graph_nodes_todo_scope
  ON graph_nodes(json_extract(properties, '$.scope'))
  WHERE node_type = 'todo_item';
"""

#: The two created-at partial indexes on ``graph_nodes``, as (index family,
#: node_type). They are NOT in the DDL blocks beside this: their definition is
#: computed per backend and goes through ``ensure_index``, which fingerprints
#: the name, serializes initializers, creates before it retires, and retires
#: the bare legacy index as a member of the same family (#3255).
_GRAPH_CREATED_AT_INDEXES = (
    ("idx_graph_nodes_action_created", "action_item"),
    ("idx_graph_nodes_todo_created", "todo_item"),
)


def graph_created_at_index_columns(backend_type: str) -> str:
    """The created-at index expression that matches the created-ordered
    graph query (``ORDER BY created_at DESC NULLS LAST``) on ``backend_type``.

    On Postgres a plain ``ORDER BY expr DESC`` is DESC NULLS FIRST, which a
    backward scan of an ASC index serves, but ``DESC NULLS LAST`` matches
    neither direction of that index and the planner falls back to a
    sequential scan (measured at 200k rows: 0.04 ms to 122 ms), so the index
    is stored DESC NULLS LAST. SQLite's DESC is already NULLS LAST and its
    ``CREATE INDEX`` rejects a NULLS clause, so its expression carries none.
    """
    if backend_type == "postgres":
        return "((properties::jsonb->>'created_at')) DESC NULLS LAST"
    return "json_extract(properties, '$.created_at')"


_POSTGRES_JSON_INDEXES = """
CREATE INDEX IF NOT EXISTS idx_graph_nodes_agent
  ON graph_nodes(node_type, (properties::jsonb->>'agent_id'));
CREATE INDEX IF NOT EXISTS idx_graph_nodes_action_status
  ON graph_nodes((properties::jsonb->>'status'))
  WHERE node_type = 'action_item';
CREATE INDEX IF NOT EXISTS idx_graph_nodes_todo_status
  ON graph_nodes((properties::jsonb->>'status'))
  WHERE node_type = 'todo_item';
CREATE INDEX IF NOT EXISTS idx_graph_nodes_todo_scope
  ON graph_nodes((properties::jsonb->>'scope'))
  WHERE node_type = 'todo_item';
CREATE INDEX IF NOT EXISTS idx_graph_nodes_properties_gin
  ON graph_nodes USING GIN ((properties::jsonb));
"""

#: Hex digits in an index-name fingerprint. Named because ``_index_family``
#: matches on it: a family boundary and the names it generates have to be the
#: same length or the boundary is not exact.
_FINGERPRINT_HEX = 8

#: PostgreSQL truncates an identifier over this many BYTES without complaining,
#: after which the exact probe cannot find what was just created and boot
#: raises. SQLite has no such limit, but one rule is easier to keep true.
_MAX_IDENTIFIER_BYTES = 63


def _fingerprinted_index_name(name: str, fingerprint: str) -> str:
    """``name`` plus its fingerprint, within PostgreSQL's identifier limit.

    The BASE is shortened, never the fingerprint: the suffix is what makes a
    changed definition a changed name, and truncating it would collapse
    distinct definitions onto one name — reintroducing the exact bug this
    mechanism exists to fix, in a form far harder to see.
    """
    suffix = f"_{fingerprint}"
    budget = _MAX_IDENTIFIER_BYTES - len(suffix.encode("utf-8"))
    trimmed = name.encode("utf-8")[:budget].decode("utf-8", "ignore")
    return f"{trimmed}{suffix}"


def _definition_fingerprint(backend_type: str, columns: str, where: str) -> str:
    """A short digest of what an index actually IS, for its name to carry.

    Covers the backend as well as the expression: the same call renders a
    different index on each engine, and a database that somehow saw both must
    not treat them as the same object.
    """
    material = "\n".join((backend_type, columns, where)).encode("utf-8")
    return hashlib.blake2s(material, digest_size=4).hexdigest()


def core_schema_sql(backend_type: str) -> str:
    """The whole core schema for one backend, in dependency order.

    ``CORE_SCHEMA`` stopped being the whole of it when #3009 moved
    ``conversation_history`` into ``conversation_created_at``: its CHECK is
    per-backend, and ``normalize_schema`` strips the column default on the way
    to SQLite (#3048). Its indexes stayed behind in ``CORE_SCHEMA``, so the
    table has to come FIRST.

    This exists because three callers build a database out of that text and
    each was silently left with a schema missing one table — and, because the
    indexes are still declared, an error rather than a quiet gap. They asked
    for "the core schema" and should go on getting it; where a table happens to
    be declared is this module's business, not theirs.
    """
    return (
        conversation_history_ddl(backend_type).replace(
            "CREATE TABLE {table}",
            "CREATE TABLE IF NOT EXISTS conversation_history",
        )
        + ";\n"
        + normalize_schema(CORE_SCHEMA, backend_type)
    )


def validate_sqlite_core_schema_readiness(db_path: str | Path) -> None:
    """Prove core host schema DDL can initialize without mutating the store.

    ``CREATE TABLE IF NOT EXISTS`` accepts an existing table without checking
    its columns; a later mandatory index statement then fails startup. Clone a
    consistent read-only snapshot into memory and run the same core DDL there,
    so Doctor detects that incompatibility while leaving live custody bytes
    untouched. An absent database remains a valid first-boot target.
    """

    database = Path(db_path).expanduser().resolve(strict=False)
    if not database.exists():
        return
    # Match Hold's diagnostic-open contract.  Opening a lone WAL in read-only
    # mode can still create the missing shared-memory sidecar.  Reject the
    # incomplete pair before SQLite is called so Doctor remains non-mutating.
    wal_present = Path(f"{database}-wal").exists()
    shm_present = Path(f"{database}-shm").exists()
    if wal_present != shm_present:
        raise ValueError(
            "SQLite core host schema cannot be inspected with an incomplete "
            "WAL sidecar pair"
        )
    flags = "mode=ro" if wal_present else "mode=ro&immutable=1"
    try:
        with closing(
            sqlite3.connect(f"{database.as_uri()}?{flags}", uri=True)
        ) as source, closing(sqlite3.connect(":memory:")) as snapshot:
            source.execute("PRAGMA query_only = ON")
            source.backup(snapshot)
            snapshot.executescript(core_schema_sql("sqlite"))
            snapshot.executescript(_SQLITE_JSON_INDEXES)
    except sqlite3.Error as exc:
        raise ValueError(
            f"SQLite core host schema cannot initialize: {exc}"
        ) from exc


class AsyncDatabase:
    """
    Async database manager supporting SQLite and PostgreSQL.
    
    Initialize with either:
    - A DatabaseBackend instance
    - A config dict (creates appropriate backend)
    """
    
    def __init__(self, backend: DatabaseBackend):
        """
        Initialize with a database backend.
        
        Args:
            backend: DatabaseBackend instance (SQLiteBackend or PostgresBackend)
        """
        self._backend = backend
        self._initialized = False
        # Active SQLAlchemy access and shutdown lifecycle ownership are
        # deliberately separate.  The active cache is cleared before disposal
        # so a later primary close never repeats abandoned pre-close work; the
        # retirement owner remains reachable until engine disposal and every
        # dialect-specific connection retirement have completed.
        self._sovereign_sqla_factory = None
        self._sovereign_sqla_retirement_owner = None
        # Why this database could not be identified for the #4257 repair's
        # guard, while it cannot (``_attempt_ownership_4257_repair``).
        self._ownership_repair_unidentified: Optional[str] = None

    @classmethod
    async def from_connected_backend(
        cls,
        backend: DatabaseBackend,
        *,
        initialization_guard: Any = None,
        schema_initializer: Optional[
            Callable[["AsyncDatabase"], Awaitable[None]]
        ] = None,
    ) -> "AsyncDatabase":
        """Take ownership of a connected backend and initialize its schema.

        Callers that must inspect a specific connected pool before any schema
        mutation use this boundary rather than discarding that pool and opening
        a second one through :meth:`postgres`. ``initialization_guard`` may be
        an async context manager that serializes the first schema publication;
        it is exited before failure cleanup closes the owned backend. A narrow
        subsystem may supply ``schema_initializer`` when the connected database
        intentionally carries only that subsystem's schema; the default remains
        the complete Kestrel core initializer.
        """

        db = cls(backend)
        initialize_schema = (
            db._init_schema
            if schema_initializer is None
            else lambda: schema_initializer(db)
        )
        try:
            if initialization_guard is None:
                await initialize_schema()
            else:
                async with initialization_guard:
                    await initialize_schema()
        except BaseException as initialization_error:
            await _close_failed_database_initialization(db, initialization_error)
            raise
        db._initialized = True
        return db
    
    @classmethod
    async def create(cls, config: Optional[Dict[str, Any]] = None) -> "AsyncDatabase":
        """
        Factory method to create and connect a database.
        
        Args:
            config: Configuration dict with 'backend' key ('sqlite' or 'postgres')
                   and backend-specific options
        
        Returns:
            Connected AsyncDatabase instance
        """
        backend = await get_backend(config)
        return await cls.from_connected_backend(backend)
    
    @classmethod
    async def sqlite(
        cls,
        db_path: str,
        *,
        schema_initializer: Optional[
            Callable[["AsyncDatabase"], Awaitable[None]]
        ] = None,
        cold_read: bool = False,
    ) -> "AsyncDatabase":
        """Create SQLite database at given path.

        ``schema_initializer`` is passed to :meth:`from_connected_backend`.

        ``cold_read`` opens an existing database read-only through
        :class:`SQLiteBackend`'s cold-read connection: it never sets the
        journal mode and fails on a database that does not exist rather than
        creating it. A cold read must supply ``schema_initializer``, because the
        default one runs DDL the connection cannot execute. The caller must
        call the backend's ``assert_cold_read_still_valid`` before acting on
        what it read.

        Connection acquisition is settled even under repeated cancellation:
        a worker cannot be abandoned before ownership reaches this factory.
        Ordinary failures prove retirement; uncertain cleanup raises
        :class:`DatabaseInitializationCleanupError` instead.
        """
        if cold_read and schema_initializer is None:
            raise ValueError(
                "a cold read cannot run the default schema initializer; "
                "pass a schema_initializer that issues no DDL"
            )
        backend = SQLiteBackend(db_path, cold_read=cold_read)
        db = cls(backend)
        connect = asyncio.create_task(backend.connect(), name="sqlite-database-initialization")
        cancelled = False
        try:
            while not connect.done():
                try:
                    await asyncio.shield(connect)
                except asyncio.CancelledError:
                    cancelled = True
                except Exception:
                    break  # deliver the joined task's failure below
            try:
                connect.result()
            except BaseException as connect_error:
                if cancelled:
                    raise asyncio.CancelledError() from connect_error
                raise
            if cancelled:
                raise asyncio.CancelledError()
        except BaseException as initialization_error:
            await _close_failed_database_initialization(db, initialization_error)
            raise
        db = await cls.from_connected_backend(
            backend, schema_initializer=schema_initializer
        )
        logger.info(f"SQLite database connected: {db_path}")
        return db
    
    @classmethod
    async def postgres(
        cls,
        dsn: str,
        *,
        min_pool_size: int = 2,
        max_pool_size: int = 10,
        schema_initializer: Optional[
            Callable[["AsyncDatabase"], Awaitable[None]]
        ] = None,
    ) -> "AsyncDatabase":
        """Create a PostgreSQL database with an explicitly bounded pool.

        ``schema_initializer`` is passed to :meth:`from_connected_backend`.
        """
        from .db.postgres import PostgresBackend

        backend = PostgresBackend(
            dsn=dsn,
            min_pool_size=min_pool_size,
            max_pool_size=max_pool_size,
        )
        await backend.connect()
        db = await cls.from_connected_backend(
            backend, schema_initializer=schema_initializer
        )
        logger.info("PostgreSQL database connected")
        return db

    @classmethod
    async def from_pool(
        cls,
        pool,
        *,
        advisory_dsn: Optional[str] = None,
        advisory_connect_kwargs: Optional[Dict[str, Any]] = None,
    ) -> "AsyncDatabase":
        """
        Create AsyncDatabase from an existing asyncpg connection pool.

        This is useful for multi-tenant deployments where
        a shared pool is managed by the application server.

        Note: close() will NOT close the underlying pool.

        Args:
            pool: asyncpg.Pool instance
            advisory_dsn: DSN for the separate bounded advisory-lock pool.
                Required by PostgreSQL scheduler gates when the caller wraps a
                pre-existing pool.
            advisory_connect_kwargs: Options for that pool, for example a
                non-default PostgreSQL ``search_path``.

        Returns:
            AsyncDatabase wrapping the pool
        """
        from .db.postgres import PostgresBackend
        backend = PostgresBackend.from_pool(
            pool,
            advisory_dsn=advisory_dsn,
            advisory_connect_kwargs=advisory_connect_kwargs,
        )
        db = cls(backend)
        await db._init_schema()
        db._initialized = True
        logger.info("PostgreSQL database created from existing pool")
        return db
    
    @property
    def backend(self) -> DatabaseBackend:
        """Get the underlying database backend."""
        return self._backend
    
    @property
    def backend_type(self) -> str:
        """Get backend type: 'sqlite' or 'postgres'."""
        return self._backend.backend_type

    @property
    def nested_transaction_strategy(self) -> str | None:
        """How this backend isolates a same-task nested transaction.

        ``savepoint`` means an inner failure rolls back independently;
        ``joined`` means the inner scope shares its caller's transaction and
        must compensate any partial work before propagating an error.
        Unknown backends return ``None`` so durability-sensitive callers fail
        closed instead of guessing from a backend name.
        """
        strategy = getattr(self._backend, "nested_transaction_strategy", None)
        return strategy if strategy in {"savepoint", "joined"} else None

    @property
    def isolates_nested_savepoints(self) -> bool:
        """Whether ``transaction(savepoint=True)`` inside an open transaction
        rolls back on its own: an explicit savepoint extension, or nested
        scopes that are savepoints already. Unknown backends answer ``False``.
        """
        return (
            "savepoint" in getattr(self._backend, "transaction_options", ())
            or self.nested_transaction_strategy == "savepoint"
        )

    @property
    def owns_open_transaction(self) -> bool | None:
        """Whether the current task has a transaction open on this database.

        When it does, a ``transaction()`` entered now joins it, and its writes
        commit only when the outer one does. Unknown backends return ``None``
        so callers that must commit before acting fail closed.
        """
        owns = getattr(self._backend, "owns_open_transaction", None)
        return owns if isinstance(owns, bool) else None

    def call_after_commit(self, callback: AfterCommitCallback) -> bool:
        """Run *callback* once the current task's writes so far have committed.

        Inside a transaction this task owns, *callback* runs after that
        transaction commits and never if it rolls back; a savepoint that rolls
        back discards what was registered inside it. With no transaction open
        the writes committed on their own, so it runs now.

        Returns ``False``, without running *callback*, when the backend cannot
        report its commits and a transaction may be open: whether the writes
        will persist is then unknown.
        """
        return call_after_backend_commit(self._backend, callback)

    async def _init_schema(self) -> None:
        """Create database tables if they don't exist."""
        # Through the accessor, not CORE_SCHEMA directly: conversation_history
        # is declared per-backend and has to be created before the indexes
        # CORE_SCHEMA still carries for it. See ``core_schema_sql``.
        schema = core_schema_sql(self.backend_type)

        # Execute each statement separately for PostgreSQL compatibility
        for statement in schema.split(';'):
            statement = statement.strip()
            if statement:
                await self._backend.execute(statement)

        # JSON-path indexes use backend-specific syntax that cannot be
        # normalised by simple regex, so we pick the right DDL block here.
        json_indexes = (
            _POSTGRES_JSON_INDEXES if self.backend_type == "postgres"
            else _SQLITE_JSON_INDEXES
        )
        for statement in json_indexes.split(';'):
            statement = statement.strip()
            if statement:
                await self._backend.execute(statement)
        # The created-at partial indexes go through ensure_index: the bare
        # DDL above is idempotent in sequence but not in parallel, and the
        # definition is computed per backend, so the fingerprinted name is
        # what tells a changed ordering from the index that served the old
        # one (#3255).
        created_at_columns = graph_created_at_index_columns(self.backend_type)
        for family, node_type in _GRAPH_CREATED_AT_INDEXES:
            await self.ensure_index(
                family, "graph_nodes", created_at_columns,
                where=f"node_type = '{node_type}'",
            )
        # The in-edge order column, derived by the database from each edge's
        # properties and indexed in the order a linked recall pages (#4283).
        await self.ensure_graph_edge_order()

        # Cache-effectiveness observability (#3019). Existing model_usage
        # databases predate these provider-reported counters, so the greenfield
        # CREATE shape above is insufficient on upgrade. Keep the additions in
        # one concurrency-safe migration. Legacy rows start with zero cache
        # totals and zero report counts: consumers can therefore distinguish
        # unknown historical/provider telemetry from a reported cache miss.
        await self.migrate_columns_once(
            "model_usage",
            (
                (
                    "cache_creation_input_tokens",
                    "BIGINT NOT NULL DEFAULT 0",
                ),
                (
                    "cache_read_input_tokens",
                    "BIGINT NOT NULL DEFAULT 0",
                ),
                (
                    "cache_creation_input_tokens_report_count",
                    "BIGINT NOT NULL DEFAULT 0",
                ),
                (
                    "cache_read_input_tokens_report_count",
                    "BIGINT NOT NULL DEFAULT 0",
                ),
            ),
        )
        await self._ensure_model_usage_periods()
        # Canonical semantic assertions are an additive, normalized authority
        # behind this same AsyncDatabase.  Do not place their lifecycle and
        # provenance state in graph JSON: the migration owns one transactional
        # schema on both SQLite and PostgreSQL and propagates failure so a
        # partial authority is never treated as ready.
        from .sqla.migrations import (
            migrate_legacy_graph_fact_migration_state,
            migrate_semantic_assertion_store,
            migrate_semantic_governed_artifacts,
            migrate_semantic_maintenance,
            migrate_semantic_validation_reports,
            migrate_semantic_vector_projection,
        )
        await migrate_semantic_assertion_store(self)
        await migrate_semantic_vector_projection(self)
        await migrate_semantic_governed_artifacts(self)
        # A corpus artifact names the corpus exclusion manifest it was built
        # under (#3893), so it is served only while that manifest is the
        # host's current one. Existing rows keep NULL: built before manifests
        # existed, consuming them is refused until they are rebuilt.
        await self.migrate_columns_once(
            "semantic_governed_artifacts",
            (
                ("exclusion_manifest_sha256", "TEXT"),
                ("exclusion_manifest_sequence", "BIGINT"),
            ),
        )
        await migrate_semantic_validation_reports(self)
        await migrate_semantic_maintenance(self)
        await migrate_legacy_graph_fact_migration_state(self)

        # #2649: legacy graph/file/chunk rows predate the authoritative
        # ownership ledgers above. These backfills prove ownership only from
        # existing agent tags/roots/edges, leaving ambiguous rows unowned so
        # explorer reads fail closed. They are ONE-TIME migrations for legacy
        # data — new rows record ownership at write time (async_graph_store /
        # async_file_store / async_rag_store) — but each does heavy multi-join
        # INSERT...SELECT scans. _init_schema runs on every from_pool(), which
        # frinz calls per request, so running them unconditionally made
        # concurrent inits contend on the ownership tables and time out
        # (statement timeout / hung companion creation). Gate behind a
        # persistent marker so they run at most once; after that _init_schema
        # stays cheap. The steady-state fast path skips without taking any lock;
        # only the first post-upgrade run enters the serialized runner below.
        if not await self._backfill_completed("ownership_2649"):
            await self._run_ownership_backfills_once("ownership_2649")
        # #4257: before that backfill compared ids whole, its prefix loop could
        # give one agent owner rows for the nodes of another whose DID extends
        # its own. A database that ran it keeps those rows until this one-time
        # repair removes the ones something contradicts. Same steady-state fast
        # path as above; a refused or failed repair is logged and boot goes on.
        if not await self._backfill_completed(OWNERSHIP_4257_REPAIR):
            await self._attempt_ownership_4257_repair()

        # Soft-delete migration (#763): add deleted_at to conversation_history
        # for databases created before soft-delete shipped. Idempotent — does
        # nothing on fresh databases (column already in CREATE TABLE). The
        # dependent index is created only after we verify the column is
        # present, otherwise legacy DBs blow up at boot (#795).
        await self._migrate_add_column(
            "conversation_history", "deleted_at", "TIMESTAMP DEFAULT NULL"
        )
        # Archive state (#2149): add archived_at to conversation_history,
        # mirroring the soft-delete deleted_at column. Idempotent — no-op on
        # fresh databases (column already in CREATE TABLE). The dependent
        # index is created below only after verifying the column is present.
        await self._migrate_add_column(
            "conversation_history", "archived_at", "TIMESTAMP DEFAULT NULL"
        )
        # Canonical/transport split (#1402): add rendered_content to hold the
        # byte-stable replay form (memories + RAG baked in) separately from
        # the canonical raw user turn in `content`. Legacy rows have a NULL
        # rendered_content; lazy migration in AsyncConversationStore splits
        # them on first read.
        await self._migrate_add_column(
            "conversation_history", "rendered_content", "TEXT DEFAULT NULL"
        )
        # #1370: assistant messages now stamp the exact resolved
        # route/model that produced the text. Nullable by design:
        # legacy rows predate the signal, restore/import rows may not
        # carry it, and UI/API consumers must tolerate missing values.
        await self._migrate_add_column(
            "conversation_history", "model", "TEXT DEFAULT NULL"
        )
        await self._migrate_add_column(
            "conversation_history", "provider", "TEXT DEFAULT NULL"
        )
        # #2958: session identity becomes an indexable column instead of a
        # value buried in metadata JSON. Backfilled from metadata in the same
        # transaction as the ALTER; a row keeps the column's NULL default
        # wherever metadata holds no session id, or holds one outside the
        # column's portable contract.
        await self._migrate_conversation_session_id_column()
        # Decay-aware forgetting (#1674): memory_episodes need a decay signal
        # before they can be deleted by importance rather than raw age. Stamp
        # the consolidator's avg-importance per episode; legacy episodes default
        # to 0.5 (neutral) so they decay on the median half-life until rewritten.
        await self._migrate_add_column(
            "memory_episodes", "importance", "REAL DEFAULT 0.5"
        )
        # Relevance-based episode recall + access tracking (#1674 P2): episodes
        # carry an embedding of their title+summary (reusing the shared vector
        # backend, same path as saved_items) so genuinely-relevant past episodes
        # can resurface; access_count is the rehearsal signal fed into decay so
        # consulted episodes resist the deletion tier. Legacy episodes get NULL
        # embeddings (recall falls back to keyword) and access_count 0.
        await self._migrate_add_column(
            "memory_episodes", "access_count", "INTEGER DEFAULT 0"
        )
        # embedding_vec is BLOB on SQLite, BYTEA on Postgres (a native pgvector
        # column is a later phase, mirroring saved_items #1447; the SQLite
        # PurePythonBackend and the keyword fallback both work today).
        _episode_blob_type = (
            "BYTEA" if self.backend_type == "postgres" else "BLOB"
        )
        await self._migrate_add_column(
            "memory_episodes", "embedding_vec", _episode_blob_type
        )
        await self._migrate_add_column(
            "memory_episodes", "embedding_profile_id", "TEXT DEFAULT NULL"
        )
        # An episode is a derivative of its key conversation artifacts.  When
        # governed fact erasure excludes one of those artifacts, retain the
        # episode for audit/recovery but keep it permanently out of prompt
        # retrieval.  Legacy episodes remain visible by default.
        await self._migrate_add_column(
            "memory_episodes", "excluded_from_context", "INTEGER DEFAULT 0"
        )
        # Managed service-key storage: agent_service_keys gained key_hash +
        # quota columns after its initial release, but the table is created
        # with CREATE TABLE IF NOT EXISTS, so databases predating those columns
        # never received them. store_key then fails its INSERT ("column
        # key_hash of relation agent_service_keys does not exist"), and because
        # per-user provider-key injection is fail-open, callers silently fall
        # back to the shared platform key — disabling per-user metering/caps
        # with no hard error. Migrate the post-initial columns idempotently.
        # key_hash is nullable here (not NOT NULL as in the CREATE TABLE) so the
        # ALTER also succeeds on tables that already hold legacy rows; store_key
        # always supplies it on new inserts.
        await self._migrate_add_column(
            "agent_service_keys", "key_hash", "TEXT"
        )
        await self._migrate_add_column(
            "agent_service_keys", "quota_limit", "INTEGER"
        )
        await self._migrate_add_column(
            "agent_service_keys", "quota_used", "INTEGER DEFAULT 0"
        )
        await self._migrate_add_column(
            "agent_service_keys", "is_active", "INTEGER DEFAULT 1"
        )
        # Wait-reconciler visibility accounting (#2922): the ledger gained a
        # column recording what the dispatcher's signal_completed emit actually
        # did, so "persisted" and "reached a live consumer" stop sharing one
        # field. wait_signal_state is created with CREATE TABLE IF NOT EXISTS,
        # so databases predating this column never receive it from the schema;
        # migrate it idempotently. Legacy rows keep NULL — genuinely unknown,
        # which is what the reconciler reports for them.
        await self._migrate_add_column(
            "wait_signal_state", "last_surface_status", "TEXT"
        )
        # Attempt provenance (#3105), same reasoning as the column above: the
        # table is CREATE TABLE IF NOT EXISTS, so an existing database never
        # receives these from the schema. No backfill — the defaults are the
        # honest legacy answer. An existing row mid-retry has an empty
        # ``attempts_signaled_target``, so its next detect reads as a new
        # transition and restarts the counter at 1. That is a one-time, bounded
        # loss of cap history in the direction of delivering rather than
        # suppressing, which is the safe direction for a wake.
        await self._migrate_add_column(
            "wait_signal_state", "attempts_signaled_target",
            "TEXT NOT NULL DEFAULT ''",
        )
        await self._migrate_add_column(
            "wait_signal_state", "last_attempt_started_at", "TIMESTAMP"
        )
        # Provider-advised deferral (#3302), same reasoning again. Legacy rows
        # read as "nothing parked, never deferred", which is true of them.
        await self._migrate_add_column(
            "wait_signal_state", "delivery_deferred_until", "TIMESTAMP"
        )
        await self._migrate_add_column(
            "wait_signal_state", "delivery_deferrals",
            "INTEGER NOT NULL DEFAULT 0",
        )
        # The attempt count a lock fired at (#3391). No backfill: a legacy
        # lock's counter may have been rewritten by a later dispatch, so NULL
        # ("not recorded") is the honest answer, and ``wait_status`` reports
        # the live counter beside it.
        await self._migrate_add_column(
            "wait_signal_state", "delivery_locked_attempts", "INTEGER"
        )
        # Watch re-arm baseline (#3399), same reasoning again. A legacy row
        # reads NULL: a watch that already fired stays retired exactly as it
        # was until the agent registers it again, so the upgrade replays
        # nothing.
        await self._migrate_add_column(
            "wait_signal_state", "watch_baseline", "TEXT"
        )
        # The session that registered a watch (#3663). No backfill: nothing
        # recorded which turn armed a legacy watch, so NULL is the honest
        # answer, and a NULL row is bound exactly as before — through the
        # provider's own ``origin_session_id``, when it has one.
        await self._migrate_add_column(
            "wait_signal_state", "watch_origin_session_id", "TEXT"
        )
        # Last delivered wake (#3390). Unlike the columns above, this one has
        # an honest legacy answer to backfill for some rows. Where the locked
        # token was delivered (a persisted ``ok``/``coalesced`` status) and
        # nothing has been dispatched since (no wake pending), the delivered
        # attempt is the row's last dispatch, and ``last_attempt_started_at``
        # (#3105) dates it.
        #
        # Never ``last_delivery_attempt_at``: that is the harvest, a tick after
        # the wake, and an event that finished in between would read as older
        # than the wake and be announced as a replay. A row with no dispatch
        # time (delivered before #3105), mid-retry, pending, hard-failed, or
        # never delivered stays NULL, which never labels a wake a replay.
        await self.migrate_columns_once(
            "wait_signal_state",
            (("last_delivered_at", "TIMESTAMP"),),
            backfills={
                "last_delivered_at": (
                    "UPDATE wait_signal_state "
                    "SET last_delivered_at = last_attempt_started_at "
                    "WHERE last_signaled_outcome IS NOT NULL "
                    "AND pending_signal_id IS NULL "
                    "AND last_attempt_started_at IS NOT NULL "
                    "AND (last_delivery_status LIKE 'ok%' "
                    "OR last_delivery_status LIKE 'coalesced%')",
                    (),
                ),
            },
        )
        await self._ensure_wait_signal_rekeys()
        await self._ensure_strategy_ledger_row_attestations()
        await self._ensure_corpus_exclusion_watermarks()
        await self._ensure_node_type_registry()
        # Both indexes go through ``ensure_index`` rather than a bare
        # ``CREATE INDEX IF NOT EXISTS``: that spelling is idempotent in
        # sequence but not safe in parallel, and ``_init_schema`` runs on every
        # ``from_pool()``. The column probes stay — unlike the session_id
        # migration, these ALTERs are non-fatal, so the column genuinely may be
        # absent here (#795).
        if await self._column_exists("conversation_history", "deleted_at"):
            await self.ensure_index(
                "idx_conversation_deleted_at",
                "conversation_history",
                "agent_id, deleted_at",
            )
        else:
            logger.error(
                "Skipping idx_conversation_deleted_at: column missing after "
                "migration. This indicates a migration failure — see "
                "preceding logs."
            )
        if await self._column_exists("conversation_history", "archived_at"):
            await self.ensure_index(
                "idx_conversation_archived_at",
                "conversation_history",
                "agent_id, archived_at",
            )
        else:
            logger.error(
                "Skipping idx_conversation_archived_at: column missing after "
                "migration. This indicates a migration failure — see "
                "preceding logs."
            )

        # Phase 2 of #1447: add a parallel ``saved_items.embedding_vec``
        # column for the SQLA + pgvector code path. On PG it's
        # ``vector(N)`` indexed with HNSW; on SQLite it's BLOB. It
        # copies the legacy ``embedding`` BYTEA / BLOB values, which
        # nothing writes any more (#3411) and which the retirement
        # migration below drops once every vector is copied.
        # Idempotent: skips cleanly if the column already exists.
        # Wrapped in ``db.transaction()`` internally so any partial
        # failure rolls back. See sqla/migrations.py for details.
        try:
            from .sqla.migrations import migrate_saved_items_add_embedding_vec
            await migrate_saved_items_add_embedding_vec(self)
        except Exception as e:
            # Migration failure is non-fatal for startup — saved-items
            # search falls back to the legacy in-Python path via
            # SavedItemsStore's existing fallback chain. Log loudly so
            # operators see it on the next boot.
            logger.error(
                "Phase-2 saved_items embedding_vec migration failed: %s. "
                "Falling back to BYTEA + PurePythonBackend until next "
                "boot.", e, exc_info=True,
            )

        # Same Phase-2 treatment for ``document_chunks`` (the
        # AsyncRAGStore backing table). Idempotent + transactional +
        # dim-sniffed, just like the saved_items migration above.
        # Independent try/except so a failure on one table doesn't
        # block the other from migrating.
        try:
            from .sqla.migrations import migrate_document_chunks_add_embedding_vec
            await migrate_document_chunks_add_embedding_vec(self)
        except Exception as e:
            logger.error(
                "Phase-2 document_chunks embedding_vec migration failed: %s. "
                "AsyncRAGStore search falls back to in-Python cosine until "
                "next boot.", e, exc_info=True,
            )

        # Phase 3 of #2684 (#3411): drop the legacy ``embedding`` column
        # from each table once the verify gate is met there — every
        # stored vector is in ``embedding_vec``. It refuses, keeping the
        # column and its data, otherwise; see sqla/migrations.py.
        # Independent per table, and non-fatal: nothing writes the legacy
        # column any more, so keeping it costs only disk.
        #
        # First, copy any vector still held only in the legacy column
        # into an ``embedding_vec`` the migrations above did not create
        # (#3414): a first embedded write creates it without copying.
        # A failed copy leaves those rows blocking the retirement.
        for table in ("saved_items", "document_chunks"):
            try:
                from .sqla.migrations import (
                    migrate_backfill_legacy_embedding_vec,
                )
                await migrate_backfill_legacy_embedding_vec(self, table)
            except Exception as e:
                logger.error(
                    "Copying legacy %s.embedding vectors into embedding_vec "
                    "failed: %s. Rows holding a vector only there stay out "
                    "of vector search; the next boot retries.",
                    table, e, exc_info=True,
                )
            try:
                from .sqla.migrations import (
                    migrate_retire_legacy_embedding_column,
                )
                await migrate_retire_legacy_embedding_column(self, table)
            except Exception as e:
                logger.error(
                    "Retiring the legacy %s.embedding column failed: %s. "
                    "The column is kept; the next boot retries.",
                    table, e, exc_info=True,
                )

        # Greenfield ``embedding_vec`` column on ``conversation_history``
        # for the SQLAlchemy/vector path that will back
        # ``MemoryRetriever`` cosine scoring. No legacy embedding
        # column exists to migrate from; the dim is taken from
        # ``KESTREL_EMBEDDING_DIM`` (default 768 for Ollama
        # ``nomic-embed-text``). Idempotent + transactional; failure
        # is non-fatal because the current retriever still falls back
        # to keyword/concept overlap.
        try:
            from .sqla.migrations import (
                migrate_conversation_history_add_embedding_vec,
            )
            await migrate_conversation_history_add_embedding_vec(self)
        except Exception as e:
            logger.error(
                "conversation_history embedding_vec migration failed: %s. "
                "MemoryRetriever falls back to keyword-overlap semantic "
                "scoring until next boot.", e, exc_info=True,
            )

        # #1477 — add ``embedding_profile_id`` column to all three
        # embedded tables + create the ``embedding_profiles``
        # registry. Each migration is idempotent + transactional
        # internally; failures here are non-fatal because the kNN
        # filter treats a missing column as "no profile id to
        # match" (column missing → SELECT errors out → caller
        # falls through to keyword search). Operators see clear
        # logs on the next boot.
        try:
            from .sqla.migrations import (
                migrate_add_embedding_profile_id,
                migrate_create_embedding_profiles,
                migrate_embedding_profiles_add_parity,
            )
            await migrate_create_embedding_profiles(self)
            await migrate_embedding_profiles_add_parity(self)
            for table in (
                "conversation_history",
                "saved_items",
                "document_chunks",
            ):
                await migrate_add_embedding_profile_id(self, table=table)
        except Exception as e:
            logger.error(
                "embedding_profile_id migration failed: %s. "
                "Storage writes will leave the column NULL; profile-"
                "filtered kNN reads will skip those rows. Operators "
                "should re-run ``kestrel-sovereign embeddings reindex`` "
                "once the underlying cause is fixed.", e, exc_info=True,
            )

        # #2339 — keyed blind-token index for exact recall over encrypted
        # conversation rows. Missing coverage remains on the full-scan fallback,
        # so migration failure degrades performance rather than correctness.
        try:
            from .sqla.migrations import migrate_conversation_lexical_index
            await migrate_conversation_lexical_index(self)
        except Exception as e:
            logger.error(
                "conversation lexical-index migration failed: %s. Exact "
                "legacy recall will keep using the decrypt-scan bridge until "
                "the next successful migration.", e, exc_info=True,
            )

        # compress → compact terminology rename: rewrite persisted
        # session-compaction metadata strings (marker ``type`` values,
        # ``salvage_reason``, key renames) so readers never need
        # dual-string compat. Idempotent + transactional; non-fatal
        # because untouched legacy rows only degrade transcript
        # annotations and consolidator marker-state checks, not boot.
        try:
            from .sqla.migrations import migrate_compaction_terminology
            await migrate_compaction_terminology(self)
        except Exception as e:
            logger.error(
                "compaction-terminology migration failed: %s. Legacy "
                "'compression' metadata rows remain until next boot.",
                e, exc_info=True,
            )

        # #2012: relink conversation messages whose session_id was stored as a
        # bare integer (the list endpoint's old row-id key, echoed back by the
        # UI) to the canonical UUID on the session's new_session marker — in
        # both conversation_history and conversation_titles. Idempotent +
        # transactional; non-fatal because un-relinked rows only degrade the
        # web message pane on refresh, not boot.
        try:
            from .sqla.migrations import migrate_canonical_session_ids
            await migrate_canonical_session_ids(self)
        except Exception as e:
            logger.error(
                "canonical-session-id migration (#2012) failed: %s. Legacy "
                "integer-keyed messages remain split until next boot.",
                e, exc_info=True,
            )

        # #2959: the session projection's tables, change triggers and indexes,
        # all behind one concurrency-safe boundary. LAST, and specifically after
        # the #2012 relink above, because that migration REWRITES session_id:
        # creating the triggers first would count the relink's own UPDATEs as
        # changes, which is harmless but pointless work on every boot that finds
        # something to relink.
        #
        # No projection is BUILT here, and that is the contract rather than an
        # omission. It is a rebuildable cache whose watermark starts *invalid*,
        # so the first read finds it stale and rebuilds it then. A boot-time
        # backfill would have to sit behind a completion marker that would go on
        # claiming "built" for a table the next relink had already moved.
        # #3009: conversation_history.created_at gains the guarantee its
        # readers have been standing in for. Before the projection's schema
        # pass, which the docstring on the method explains at length: on SQLite
        # the retrofit rebuilds the table and takes the #2959 triggers with it.
        await self._migrate_conversation_created_at()

        await self.ensure_session_projection_schema()

        logger.debug(f"Database schema initialized ({self.backend_type})")

    async def _backfill_graph_ownership(self) -> None:
        """Backfill authoritative graph ownership without guessing.

        Existing databases used ``properties.agent_id`` for most private
        nodes, but message nodes and agent roots were known exceptions.  Edge
        ownership was previously inferred from endpoint membership, which is
        unsafe for cross-tenant links and loses valid edges to shared nodes.
        This migration records only mechanically provable ownership.

        An id proves its owner only as ``{family}:{agent}:{s}`` with ``s``
        non-empty and colon-free, compared whole (``node_scope``): a DID can
        extend another, so a prefix match would hand ``did:test:a`` the nodes
        of ``did:test:a:b`` (#4257). An id whose remainder holds ``:``, or a
        ``concept:``/``decision:`` id whose root nests under another root,
        gets its owner from ``properties.agent_id`` (the first statement
        below) or stays unowned.
        """

        def insert_ignore(table: str, columns: str, select_sql: str) -> str:
            if self.backend_type == "postgres":
                return (
                    f"INSERT INTO {table} ({columns}) {select_sql} "
                    "ON CONFLICT DO NOTHING"
                )
            return f"INSERT OR IGNORE INTO {table} ({columns}) {select_sql}"

        node_agent = (
            "(properties::jsonb->>'agent_id')"
            if self.backend_type == "postgres"
            else "json_extract(properties, '$.agent_id')"
        )
        root_constitution_hash = (
            "(root.properties::jsonb->>'constitution_hash')"
            if self.backend_type == "postgres"
            else "json_extract(root.properties, '$.constitution_hash')"
        )

        async with self.transaction():
            # Explicit legacy tags remain authoritative.
            await self.execute(
                insert_ignore(
                    "graph_node_owners",
                    "node_id, agent_id",
                    "SELECT node_id, " + node_agent + " FROM graph_nodes "
                    "WHERE " + node_agent + " IS NOT NULL "
                    "AND " + node_agent + " <> ''",
                )
            )

            # The DID-keyed agent row is its own canonical owner.
            await self.execute(
                insert_ignore(
                    "graph_node_owners",
                    "node_id, agent_id",
                    "SELECT node_id, node_id FROM graph_nodes "
                    "WHERE node_type = 'agent' AND node_id <> ''",
                )
            )

            # These writers encode the complete agent DID between a stable
            # prefix and a colon-free suffix.  The scoped-id twin compares the
            # agent part whole, by exact length rather than LIKE, so hostile
            # '%'/'_' identifiers cannot act as wildcards and a DID extending
            # another root's DID is not read as that root's id (#4257).  A
            # concept or decision suffix may itself hold ':', so under a root
            # that nests in a shorter root such an id cannot say whose it is:
            # those roots are skipped, and the node is owned through its tag
            # or not at all.
            for prefix in SCOPED_ID_PREFIXES:
                nested_root_skip = (
                    " AND NOT EXISTS ("
                    "  SELECT 1 FROM graph_node_owners shorter "
                    "  WHERE shorter.node_id = shorter.agent_id "
                    "    AND substr(roots.agent_id, 1, length(shorter.agent_id) + 1) "
                    "        = shorter.agent_id || ':'"
                    ")"
                    if prefix in FREE_SUFFIX_PREFIXES
                    else ""
                )
                await self.execute(
                    insert_ignore(
                        "graph_node_owners",
                        "node_id, agent_id",
                        "SELECT n.node_id, roots.agent_id "
                        "FROM graph_nodes n "
                        "JOIN graph_node_owners roots ON roots.node_id = roots.agent_id "
                        "WHERE "
                        + scoped_id_sql(
                            self.backend_type,
                            node_id="n.node_id",
                            prefix=prefix,
                            agent_id="roots.agent_id",
                        )
                        + nested_root_skip,
                    ),
                )

            # The pre-v2 identity importer namespaced relationship and skill
            # nodes as ``{agent_id[:20]}_<raw-id>``.  The prefix alone is not
            # ownership proof because many did:pkh identities share those
            # first 20 characters.  Admit it only when exactly one canonical
            # agent root references the node; a collision referenced by two
            # roots deliberately remains unowned.
            await self.execute(
                insert_ignore(
                    "graph_node_owners",
                    "node_id, agent_id",
                    "SELECT n.node_id, roots.agent_id "
                    "FROM graph_nodes n "
                    "JOIN graph_edges e ON e.target_id = n.node_id "
                    "JOIN graph_node_owners roots "
                    "  ON roots.node_id = e.source_id "
                    " AND roots.agent_id = e.source_id "
                    "WHERE n.node_type IN ('user', 'skill') "
                    "AND substr(n.node_id, 1, length(substr(roots.agent_id, 1, 20)) + 1) "
                    "    = substr(roots.agent_id, 1, 20) || '_' "
                    "AND NOT EXISTS ("
                    "  SELECT 1 FROM graph_edges other_e "
                    "  JOIN graph_node_owners other_roots "
                    "    ON other_roots.node_id = other_e.source_id "
                    "   AND other_roots.agent_id = other_e.source_id "
                    "  WHERE other_e.target_id = n.node_id "
                    "    AND other_roots.agent_id <> roots.agent_id"
                    ")",
                )
            )

            # Legacy migration records were not namespaced.  A migrated_via
            # edge from exactly one self-owned agent root is the durable proof
            # of ownership; duplicate/colliding references fail closed.
            await self.execute(
                insert_ignore(
                    "graph_node_owners",
                    "node_id, agent_id",
                    "SELECT n.node_id, roots.agent_id "
                    "FROM graph_nodes n "
                    "JOIN graph_edges e "
                    "  ON e.target_id = n.node_id AND e.label = 'migrated_via' "
                    "JOIN graph_node_owners roots "
                    "  ON roots.node_id = e.source_id "
                    " AND roots.agent_id = e.source_id "
                    "WHERE n.node_type = 'migration_record' "
                    "AND NOT EXISTS ("
                    "  SELECT 1 FROM graph_edges other_e "
                    "  JOIN graph_node_owners other_roots "
                    "    ON other_roots.node_id = other_e.source_id "
                    "   AND other_roots.agent_id = other_e.source_id "
                    "  WHERE other_e.target_id = n.node_id "
                    "    AND other_e.label = 'migrated_via' "
                    "    AND other_roots.agent_id <> roots.agent_id"
                    ")",
                )
            )

            await self.execute(
                insert_ignore(
                    "graph_node_owners",
                    "node_id, agent_id",
                    "SELECT n.node_id, roots.agent_id "
                    "FROM graph_nodes n "
                    "JOIN graph_node_owners roots ON roots.node_id = roots.agent_id "
                    "WHERE n.node_id = roots.agent_id || '#soul'",
                )
            )

            # Consolidated episode graph nodes use the same stable id as the
            # authoritative memory_episodes row, whose physical agent_id
            # column predates the graph ownership ledger.
            await self.execute(
                insert_ignore(
                    "graph_node_owners",
                    "node_id, agent_id",
                    "SELECT n.node_id, episodes.agent_id "
                    "FROM graph_nodes n "
                    "JOIN memory_episodes episodes ON episodes.id = n.node_id "
                    "WHERE n.node_type = 'episode' "
                    "AND episodes.agent_id <> ''",
                )
            )

            # A legacy constitution node is shared content, but each root can
            # prove its own ownership reference by matching the target to the
            # hash persisted on that exact root.  This is stronger than
            # trusting a governed_by label on an arbitrary edge.
            await self.execute(
                insert_ignore(
                    "graph_node_owners",
                    "node_id, agent_id",
                    "SELECT target.node_id, roots.agent_id "
                    "FROM graph_edges e "
                    "JOIN graph_nodes root ON root.node_id = e.source_id "
                    "JOIN graph_nodes target ON target.node_id = e.target_id "
                    "JOIN graph_node_owners roots "
                    "  ON roots.node_id = root.node_id "
                    " AND roots.agent_id = root.node_id "
                    "WHERE e.label = 'governed_by' "
                    "AND root.node_type = 'agent' "
                    "AND target.node_type = 'document' "
                    "AND " + root_constitution_hash + " = e.target_id",
                )
            )

            # A spawned child authors its outbound lineage witness even when
            # the parent node is absent from the child's private database or is
            # owned only by the parent in a shared database. The canonical
            # agent-root source proves which child owns this intentional
            # cross-agent edge; endpoint co-ownership is not required.
            await self.execute(
                insert_ignore(
                    "graph_edge_owners",
                    "source_id, target_id, label, agent_id",
                    "SELECT e.source_id, e.target_id, e.label, roots.agent_id "
                    "FROM graph_edges e "
                    "JOIN graph_node_owners roots "
                    "  ON roots.node_id = e.source_id "
                    " AND roots.agent_id = e.source_id "
                    "WHERE e.label = 'spawned_by'",
                )
            )

            await self.execute(
                insert_ignore(
                    "graph_edge_owners",
                    "source_id, target_id, label, agent_id",
                    _ownerless_edge_owners_sql(),
                )
            )

    async def _backfill_file_ownership(self) -> None:
        """Backfill only legacy files anchored by a canonical agent root.

        Generic blobs historically had no authoritative owner.  Metadata JSON
        is intentionally not trusted for migration because it was not an
        isolation boundary and may be caller-controlled. An orphan graph node
        is insufficient too: a tenant could name it after a known foreign
        content hash. Only a canonical constitution/avatar pointer on a
        self-owned agent root, with its matching relationship and typed target,
        is accepted; ambiguous roots fail closed.
        """

        root_constitution_hash = (
            "(root.properties::jsonb->>'constitution_hash')"
            if self.backend_type == "postgres"
            else "json_extract(root.properties, '$.constitution_hash')"
        )
        root_avatar_hash = (
            "(root.properties::jsonb->>'avatar_hash')"
            if self.backend_type == "postgres"
            else "json_extract(root.properties, '$.avatar_hash')"
        )
        target_avatar_hash = (
            "COALESCE(target.properties::jsonb->>'hash', e.target_id)"
            if self.backend_type == "postgres"
            else "COALESCE(json_extract(target.properties, '$.hash'), e.target_id)"
        )
        proven_owners = f"""
            SELECT DISTINCT e.target_id AS content_hash,
                   roots.agent_id AS agent_id,
                   'constitution' AS reference_kind
            FROM graph_edges e
            JOIN graph_nodes root ON root.node_id = e.source_id
            JOIN graph_nodes target ON target.node_id = e.target_id
            JOIN graph_node_owners roots
              ON roots.node_id = root.node_id
             AND roots.agent_id = root.node_id
            WHERE e.label = 'governed_by'
              AND root.node_type = 'agent'
              AND target.node_type = 'document'
              AND target.label = 'KESTREL_CONSTITUTION'
              AND {root_constitution_hash} = e.target_id
            UNION ALL
            SELECT avatar_witnesses.content_hash,
                   MIN(avatar_witnesses.agent_id) AS agent_id,
                   'avatar' AS reference_kind
            FROM (
                SELECT {target_avatar_hash} AS content_hash,
                       roots.agent_id AS agent_id
                FROM graph_edges e
                JOIN graph_nodes root ON root.node_id = e.source_id
                JOIN graph_nodes target ON target.node_id = e.target_id
                JOIN graph_node_owners roots
                  ON roots.node_id = root.node_id
                 AND roots.agent_id = root.node_id
                WHERE e.label = 'has_avatar'
                  AND root.node_type = 'agent'
                  AND target.node_type = 'avatar'
                  AND {root_avatar_hash} = {target_avatar_hash}
            ) avatar_witnesses
            GROUP BY avatar_witnesses.content_hash
            HAVING COUNT(DISTINCT avatar_witnesses.agent_id) = 1
        """

        if self.backend_type == "postgres":
            sql = f"""
                INSERT INTO file_owners
                    (content_hash, agent_id, original_name, metadata)
                SELECT f.content_hash, owners.agent_id,
                       CASE WHEN owners.reference_kind = 'constitution'
                            THEN 'KESTREL_CONSTITUTION.md'
                            ELSE f.original_name END,
                       CASE WHEN owners.reference_kind = 'constitution'
                            THEN '{{}}'
                            ELSE f.metadata END
                FROM files f
                JOIN ({proven_owners}) owners
                  ON owners.content_hash = f.content_hash
                WHERE NOT EXISTS (
                      SELECT 1 FROM file_owners existing_owner
                      WHERE existing_owner.content_hash = f.content_hash
                        AND existing_owner.agent_id = owners.agent_id
                  )
                ON CONFLICT DO NOTHING
            """
        else:
            sql = f"""
                INSERT OR IGNORE INTO file_owners
                    (content_hash, agent_id, original_name, metadata)
                SELECT f.content_hash, owners.agent_id,
                       CASE WHEN owners.reference_kind = 'constitution'
                            THEN 'KESTREL_CONSTITUTION.md'
                            ELSE f.original_name END,
                       CASE WHEN owners.reference_kind = 'constitution'
                            THEN '{{}}'
                            ELSE f.metadata END
                FROM files f
                JOIN ({proven_owners}) owners
                  ON owners.content_hash = f.content_hash
                WHERE NOT EXISTS (
                      SELECT 1 FROM file_owners existing_owner
                      WHERE existing_owner.content_hash = f.content_hash
                        AND existing_owner.agent_id = owners.agent_id
                  )
            """
        await self.execute(sql)

    async def _backfill_document_chunk_ownership(self) -> None:
        """Assign legacy chunks only from an unambiguous file capability.

        Resolve single-owner files FIRST (aggregate ``file_owners`` by
        content_hash), then join to chunks. Grouping after the chunk×owner
        join instead — the original shape — explodes on a content_hash owned
        by many agents (e.g. a shared default/constitution blob): 26k chunks ×
        1.4k owners is tens of millions of rows just to discard them via
        ``HAVING COUNT(DISTINCT ...) = 1``. Pre-aggregating keeps the driving
        set at one row per single-owner file. Semantically identical: a chunk
        is owned iff its file has exactly one distinct owner.
        """

        insert = (
            "INSERT INTO document_chunk_owners (chunk_id, agent_id)"
            if self.backend_type == "postgres"
            else "INSERT OR IGNORE INTO document_chunk_owners (chunk_id, agent_id)"
        )
        conflict = " ON CONFLICT DO NOTHING" if self.backend_type == "postgres" else ""
        sql = f"""
            {insert}
            SELECT chunks.chunk_id, single_owner.agent_id
            FROM document_chunks chunks
            JOIN (
                SELECT content_hash, MIN(agent_id) AS agent_id
                FROM file_owners
                GROUP BY content_hash
                HAVING COUNT(DISTINCT agent_id) = 1
            ) single_owner
              ON single_owner.content_hash = chunks.file_hash
            WHERE NOT EXISTS (
                SELECT 1 FROM document_chunk_owners existing_owner
                WHERE existing_owner.chunk_id = chunks.chunk_id
            ){conflict}
        """
        await self.execute(sql)

    async def _backfill_completed(self, name: str) -> bool:
        """True if the named one-time backfill has already recorded success.

        Backed by the ``schema_backfills`` marker table (created in
        CORE_SCHEMA, so it exists before this is called). Lets ``_init_schema``
        skip expensive one-time migrations on the vast majority of
        ``from_pool()`` calls instead of re-scanning every time.
        """
        row = await self._backend.fetch_one(
            "SELECT 1 FROM schema_backfills WHERE name = ?", (name,)
        )
        return row is not None

    async def _mark_backfill_completed(self, name: str) -> None:
        """Record that the named one-time backfill has completed. Idempotent."""
        if self.backend_type == "postgres":
            await self._backend.execute(
                "INSERT INTO schema_backfills (name, completed_at) "
                "VALUES (?, CURRENT_TIMESTAMP) ON CONFLICT DO NOTHING",
                (name,),
            )
        else:
            await self._backend.execute(
                "INSERT OR IGNORE INTO schema_backfills (name, completed_at) "
                "VALUES (?, CURRENT_TIMESTAMP)",
                (name,),
            )

    @asynccontextmanager
    async def migration_lock(self, name: str):
        """Serialize a one-time migration across concurrent initializers.

        ``_init_schema`` runs on every ``from_pool()`` (frinz calls it per
        request), so without this a post-upgrade request burst has every
        initializer observe the same un-migrated database and do the work
        concurrently — the lock contention and statement timeouts #2649
        targeted. Exactly one holder runs at a time for a given ``name``;
        the rest wait and then find the work already done.

        Two obligations on the caller, both load-bearing:

        1. **Re-check your own gate after entering.** A concurrent initializer
           may have finished while this one waited on the lock, so the check
           that decided to enter is stale by the time the body runs.
        2. **Do the whole migration inside the block.** It is one transaction,
           so an interrupted upgrade rolls back every part of it and the next
           boot retries from a consistent state. Work split across the
           boundary can commit half — a schema change whose data backfill
           never ran, which no later boot will notice is missing.

        Postgres takes a transaction-scoped advisory lock keyed on ``name``.
        SQLite begins the transaction IMMEDIATE: a deferred ``BEGIN`` that has
        already read fails outright when it later tries to upgrade to the
        writer slot, instead of waiting out ``busy_timeout`` and retrying.
        """
        if self.backend_type == "postgres":
            async with self.transaction():
                await self._backend.execute(
                    "SELECT pg_advisory_xact_lock(?)", (_backfill_lock_id(name),)
                )
                yield
            return
        if self.backend_type == "sqlite":
            async with self._backend.transaction(immediate=True):  # type: ignore[call-arg]
                yield
            return
        # No other backend ships with a concurrent initializer, so a plain
        # transaction preserves the atomicity guarantee above; only the
        # mutual exclusion is unavailable.
        async with self.transaction():
            yield

    async def _missing_columns(self, table: str, columns) -> list:
        """Which of ``columns`` are not yet on ``table``, in the given order."""
        missing = []
        for column, col_def in columns:
            if not await self._column_exists(table, column):
                missing.append((column, col_def))
        return missing

    async def migrate_columns_once(
        self, table: str, columns, backfills=None, *, lock_name: str = "",
    ) -> None:
        """Add missing columns and their legacy backfills to ``table``, atomically.

        Callers declare WHAT to migrate; this owns HOW. ``columns`` is an
        ordered sequence of ``(name, column_definition)``. ``backfills`` maps a
        column name to the ``(sql, params)`` that puts pre-existing rows into
        the shape that column implies — keyed by the column whose *addition*
        makes the backfill necessary.

        **The schema is the marker.** A backfill is needed exactly when this
        call is the one adding its column, so no separate ledger is kept. Each
        ALTER and its backfill run inside one ``migration_lock`` transaction:
        both land or neither does, and the next boot retries from the same
        starting point.

        That atomicity is the point. Doing it by hand — an ALTER per statement,
        inferring "already migrated" from the ALTER *raising* — cannot tell a
        duplicate column from a genuinely failed one (lock timeout, disk
        pressure, a Postgres permission error), and leaves a window in which
        the column commits but its backfill never runs. Nothing later can
        detect that window, because the column is present, so every subsequent
        boot skips the backfill forever. A ledger would detect it at the cost
        of a second source of truth that can disagree with the schema; one
        transaction removes it from the state space instead.

        A backfill must never run against a column that was already there.
        These statements rewrite live rows the running system owns, and the
        damage is silent — see ``restart_requests``, where re-running one would
        mark a genuinely undelivered wake as delivered and suppress the sweep
        still retrying it.

        ``columns`` order is honoured, so a backfill may read a column an
        earlier entry backfills.

        Raises if any column is still missing afterwards, rather than reporting
        success and letting every later read fail: callers project their full
        column list, so one silently-skipped ALTER breaks the table for the
        rest of the boot.

        ``lock_name`` defaults to ``<table>_columns``; pass one only to share a
        lock with another migration that must not run concurrently.
        """
        # Materialized because ``columns`` is probed three times — before the
        # lock, again under it, and once more to verify. A one-shot iterable
        # would drain on the first probe, so no ALTER would run AND the
        # verification below would see nothing missing and report success:
        # the guarantee in this docstring, defeated by the same exhausted
        # iterator that skipped the work. Cheap insurance on a public API that
        # cannot see what its callers pass.
        columns = tuple(columns)
        backfills = backfills or {}
        if not await self._missing_columns(table, columns):
            return
        async with self.migration_lock(lock_name or f"{table}_columns"):
            # Re-checked under the lock: a concurrent initializer may have run
            # the whole migration while this one waited.
            for column, col_def in await self._missing_columns(table, columns):
                await self._migrate_add_column(table, column, col_def)
                backfill = backfills.get(column)
                if backfill is not None:
                    sql, params = backfill
                    await self.execute(sql, params)
                    logger.info(
                        "%s: added %s and backfilled pre-existing rows",
                        table, column,
                    )
            still_missing = [
                c for c, _ in await self._missing_columns(table, columns)
            ]
            if still_missing:
                raise RuntimeError(
                    f"{table} is missing column(s) after migration: "
                    + ", ".join(still_missing)
                )

    async def _ensure_model_usage_periods(self) -> None:
        """Create #3019's daily usage buckets safely under concurrent boot.

        The lifetime ``model_usage`` table deliberately retains its historical
        ``model_id`` key so old-revision writers remain valid during a rolling
        deployment. This companion table supplies the missing provider and UTC
        period dimensions without rewriting that contract.

        Use the same probe -> migration lock -> re-probe discipline as the
        newer schema helpers. A bare ``CREATE TABLE IF NOT EXISTS`` in
        ``CORE_SCHEMA`` is unsafe when PostgreSQL initializers race: both can
        observe the missing relation before catalogue locking excludes either,
        and one request loses on ``pg_class``'s unique index.
        """
        table = "model_usage_periods"
        if not await self.table_exists(table):
            async with self.migration_lock(f"create_{table}"):
                if not await self.table_exists(table):
                    await self.execute(_MODEL_USAGE_PERIODS_DDL)

        if not await self.table_exists(table):
            raise RuntimeError(
                "model_usage_periods was not created; cache-token usage "
                "cannot be reported by period"
            )
        # Development builds of #3019 may already have created the table before
        # report availability became part of the aggregate contract. Keep this
        # additive path safe and truthful too.
        await self.migrate_columns_once(
            table,
            (
                (
                    "cache_creation_input_tokens_report_count",
                    "BIGINT NOT NULL DEFAULT 0",
                ),
                (
                    "cache_read_input_tokens_report_count",
                    "BIGINT NOT NULL DEFAULT 0",
                ),
            ),
        )
        await self.ensure_index(*_MODEL_USAGE_PERIODS_INDEX)

    async def _ensure_wait_signal_rekeys(self) -> None:
        """Create the #3390 re-key audit table safely under concurrent boot.

        New in an upgrade, so the first post-upgrade PostgreSQL boot is
        exactly the request burst ``_ensure_model_usage_periods`` describes:
        a bare ``CREATE TABLE IF NOT EXISTS`` lets two initializers pass the
        catalogue probe together and one fails its whole ``from_pool()`` on
        ``pg_class``'s unique index. Same probe -> migration lock -> re-probe,
        and the index through ``ensure_index``.
        """
        table = "wait_signal_rekeys"
        if not await self.table_exists(table):
            async with self.migration_lock(f"create_{table}"):
                if not await self.table_exists(table):
                    await self.execute(_WAIT_SIGNAL_REKEYS_DDL)

        if not await self.table_exists(table):
            raise RuntimeError(
                "wait_signal_rekeys was not created; delivered wait wakes "
                "cannot be re-keyed without an audit record"
            )
        await self.ensure_index(*_WAIT_SIGNAL_REKEYS_INDEX)

    async def _ensure_strategy_ledger_row_attestations(self) -> None:
        """Create the #3990 ledger-row attestation table safely under concurrent boot.

        New in an upgrade, so the first post-upgrade PostgreSQL boot races
        exactly as ``_ensure_wait_signal_rekeys`` describes. Same probe ->
        migration lock -> re-probe.
        """
        table = "strategy_ledger_row_attestations"
        if not await self.table_exists(table):
            async with self.migration_lock(f"create_{table}"):
                if not await self.table_exists(table):
                    await self.execute(_STRATEGY_LEDGER_ROW_ATTESTATIONS_DDL)

        if not await self.table_exists(table):
            raise RuntimeError(
                f"{table} was not created; a strategy-ledger row's session "
                "cannot be attested where the agent cannot write"
            )

    async def _ensure_corpus_exclusion_watermarks(self) -> None:
        """Create the #3893 exclusion-manifest watermark table under concurrent boot.

        New in an upgrade, so the first post-upgrade PostgreSQL boot races
        exactly as ``_ensure_wait_signal_rekeys`` describes. Same probe ->
        migration lock -> re-probe.
        """
        table = "corpus_exclusion_watermarks"
        if not await self.table_exists(table):
            async with self.migration_lock(f"create_{table}"):
                if not await self.table_exists(table):
                    await self.execute(_CORPUS_EXCLUSION_WATERMARKS_DDL)

        if not await self.table_exists(table):
            raise RuntimeError(
                f"{table} was not created; a governed corpus could not refuse "
                "an exclusion manifest that moved back"
            )

    async def _ensure_node_type_registry(self) -> None:
        """Create and seed the #4153 node-type registry under concurrent boot.

        New in an upgrade, so the first post-upgrade PostgreSQL boot races
        exactly as ``_ensure_wait_signal_rekeys`` describes. Same probe ->
        migration lock -> re-probe for the table. The seed entries are
        registered once, under their own ``schema_backfills`` marker, and
        inside the same lock and transaction as that marker. Seeding never
        replaces an entry already registered, so a durable entry outlives
        every later boot. The entries a later seed changes, ``decision`` and
        ``action_item``, are each changed by that seed's own migration and
        marker (:func:`node_type_registry.apply_seed_v2`,
        :func:`node_type_registry.apply_seed_v3`).

        The probe is :meth:`_node_type_registry_in_creation_schema`, not
        :meth:`table_exists`, so the table is found in the schema it is
        created in.
        """
        table = node_type_registry.TABLE
        if not await self._node_type_registry_in_creation_schema():
            async with self.migration_lock(f"create_{table}"):
                if not await self._node_type_registry_in_creation_schema():
                    await self.execute(node_type_registry.DDL)

        if not await self._node_type_registry_in_creation_schema():
            raise RuntimeError(
                f"{table} was not created; graph node types would have no "
                "owning feature or canonical home on record"
            )
        marker = node_type_registry.SEED_MARKER
        if not await self._backfill_completed(marker):
            async with self.migration_lock(marker):
                if not await self._backfill_completed(marker):
                    await node_type_registry.seed_node_type_registry(self)
                    await self._mark_backfill_completed(marker)

        # rv-4244-1's split of ``decision``, then rv-4156-1's correction of
        # ``action_item``'s retire behaviour.
        await self._apply_node_type_seed_migration(
            node_type_registry.SEED_V2_MARKER, node_type_registry.apply_seed_v2
        )
        await self._apply_node_type_seed_migration(
            node_type_registry.SEED_V3_MARKER, node_type_registry.apply_seed_v3
        )

    async def _apply_node_type_seed_migration(self, marker: str, migrate) -> None:
        """Run one node-type registry seed migration, once, under its marker.

        It runs in the same transaction as its marker, and is reported only
        once that has committed, so a rolled-back run reports nothing; a
        refusal raises before it writes.
        """
        report = None
        if not await self._backfill_completed(marker):
            try:
                async with self.migration_lock(marker):
                    if not await self._backfill_completed(marker):
                        report = await migrate(self)
                        await self._mark_backfill_completed(marker)
            except TransactionError as exc:
                # The migration transaction wraps what its block raised. A
                # refusal is a named boot outcome, not a storage fault. It is
                # raised with its own cause: ``from exc`` would make the chain
                # a cycle, ``exc`` being caused by it.
                refused = exc.__cause__
                if isinstance(refused, node_type_registry.SeedMigrationRefused):
                    raise refused from refused.__cause__
                raise
        if report is not None:
            log = logger.warning if report.needs_attention else logger.info
            log("%s: %s", marker, report.describe())

    async def _node_type_registry_in_creation_schema(self) -> bool:
        """Whether the registry exists in the schema its DDL creates it in.

        On PostgreSQL :meth:`table_exists` answers for every schema on the
        search path, while ``CREATE TABLE IF NOT EXISTS`` creates in
        ``current_schema()``, the first one. A registry in a later schema
        would pass for this one: the table would never be created here, and
        the seed would go to the other schema under a marker recorded in this
        one's ``schema_backfills``. Once the table is in ``current_schema()``,
        every unqualified read and write finds it first. The catalog is read
        directly, as ``PostgresBackend.table_exists`` reads it, so a fresh
        statement sees DDL a concurrent initializer committed. SQLite's
        ``table_exists`` already reads ``main``, where ``CREATE TABLE``
        writes. The search-path probe every other table uses is #4239.
        """
        if self.backend_type == "postgres":
            return bool(await self.fetchval(
                "SELECT EXISTS ("
                "SELECT 1 FROM pg_catalog.pg_class relation "
                "JOIN pg_catalog.pg_namespace namespace "
                "ON namespace.oid = relation.relnamespace "
                "WHERE relation.relname = ? "
                "AND namespace.nspname = current_schema())",
                (node_type_registry.TABLE,),
            ))
        return await self.table_exists(node_type_registry.TABLE)

    async def ensure_index(
        self, name: str, table: str, columns: str, *, lock_name: str = "",
        where: str = "",
    ) -> None:
        """Create an index if it is absent, serialized across initializers.

        ``IF NOT EXISTS`` is not the whole answer, which is why this exists.
        It makes the statement idempotent in SEQUENCE — run twice, the second
        is a no-op — but it does not make it safe in PARALLEL. Postgres
        evaluates the existence test before taking the lock that would exclude
        a peer, so two initializers that pass it together both proceed to build
        the index and one loses on ``pg_class``' unique index
        (``duplicate key value ... pg_class_relname_nsp_index``). ``_init_schema``
        runs on every ``from_pool()`` — frinz calls it per request — so a
        post-upgrade request burst is exactly the parallel case, and the loser
        does not merely skip the index: its whole initialization raises and the
        request fails.

        Same probe → lock → re-probe as :meth:`ensure_check_constraint`, for
        the same reason: the check that decided to enter is stale by the time
        the lock is held.

        Returns only once ``table`` really carries ``name``, and raises
        otherwise. That last check is not belt-and-braces: the probe above asks
        about the (name, table) PAIR, while ``IF NOT EXISTS`` is satisfied by
        the NAME alone — index names are unique per database on SQLite and per
        schema on PostgreSQL, both wider than one table. Given a same-named
        index on a different table the two disagree, and the disagreement is
        silent in the worst direction: the probe says "absent", the DDL says
        "already there" and does nothing, and the only symptom is a query plan.
        Verified against both engines rather than inferred — sqlite 3.50 and
        PostgreSQL 16.14 each no-op.

        ``columns`` is the index expression as it appears inside the
        parentheses (``"agent_id, session_id"``). Neither it nor ``name`` may
        come from untrusted input — both are interpolated, as no backend binds
        parameters into DDL.

        **The name carries a fingerprint of the definition**, so ``name`` is a
        family rather than an object: ``idx_foo`` becomes ``idx_foo_a1b2c3d4``
        and a changed ``columns``/``where`` is a different name. Members of the
        family that do not match are dropped.

        Without that, this method answers "is there an index called X on this
        table" and nothing answers "is it the index we meant". Several of these
        definitions are COMPUTED — ``canonical_order_index_columns()`` renders
        the ordering key per backend — so changing the ordering leaves the old
        index in place, matching nothing the new ``ORDER BY`` asks for. The
        symptom is a query plan: no error, no missing index, just the
        O(history) scan the epic exists to remove, silently back.

        The fingerprint is in the NAME because that is the only place both
        engines compare exactly. SQLite stores the ``CREATE INDEX`` verbatim, so
        its text could be compared; PostgreSQL normalizes it —
        ``(agent_id, created_at ASC NULLS FIRST, id ASC)`` reads back as
        ``USING btree (agent_id, created_at NULLS FIRST, id)`` — so a text
        comparison there rebuilds on every boot. Measured on PostgreSQL 16.14.
        Same reasoning, and the same shape, as the #2998 trigger names.
        """
        wanted = _fingerprinted_index_name(
            name, _definition_fingerprint(self.backend_type, columns, where)
        )
        if await self._index_exists(wanted, table):
            return
        created = False
        async with self.migration_lock(lock_name or f"index_{name}"):
            # Re-probed under the lock: a concurrent initializer may have
            # created it while this one waited.
            if not await self._index_exists(wanted, table):
                await self._backend.execute(
                    f"CREATE INDEX IF NOT EXISTS {wanted} ON {table}({columns})"
                    + (f" WHERE {where}" if where else "")
                )
                created = True
            # Created BEFORE the superseded members are dropped. A window with
            # two indexes is a little redundant work; a window with none is the
            # unindexed scan this exists to prevent, taken during a boot.
            for stale in await self._index_family(name, table):
                if stale != wanted:
                    schema = await self._index_namespace(stale, table)
                    qualified = (
                        f"{self._quoted(schema)}.{self._quoted(stale)}"
                        if schema else self._quoted(stale)
                    )
                    await self._backend.execute(
                        f"DROP INDEX IF EXISTS {qualified}"
                    )
                    logger.info(
                        "%s: retired index %s; its definition moved", table, stale
                    )
        # Outside the lock deliberately: the statement has committed, so this
        # reads what the next boot would read, and a raise here is the caller's
        # own error rather than a rolled-back transaction's.
        if not await self._index_exists(wanted, table):
            owner = await self._index_name_owner(wanted, table)
            raise RuntimeError(
                f"{table}: index {wanted}({columns}) was not created. The name "
                f"is already taken by "
                + (f"an index on {owner!r}" if owner else "another relation")
                + " — index names are unique per database on SQLite and per "
                "schema on PostgreSQL, so CREATE INDEX IF NOT EXISTS treated "
                "it as already present and did nothing. Rename one of them."
            )
        if created:
            logger.info("%s: created index %s(%s)", table, wanted, columns)

    async def ensure_graph_edge_order(self) -> None:
        """Install ``graph_edges.recorded_at``, its triggers, backfill and index (#4283).

        In the order C4 of rv-4283-1 sets, each step through the migration
        API:

        1. **The column and this version's triggers, in one**
           ``migration_lock`` **transaction.** The column never exists without
           the triggers that derive it, so no row is ever written to it
           underived. Every trigger, function and ``schema_backfills`` marker
           that carries the mechanism's name prefix but is not this version's
           is retired in the same transaction, after this version's objects
           exist: a writer sees the old version or the new one, never both and
           never neither (rv-4283-4). A boot that had to change the set of
           triggers also clears this version's marker in that transaction,
           because rows written while the set was wrong may hold a value the
           rule does not give, and the backfill then derives every edge again.
        2. **The backfill, in batches** (:meth:`_backfill_graph_edge_order`).
           The triggers already derive every row written from step 1 on, so
           the backfill only has to reach rows that existed before it. Its
           marker carries the version, so no other version's walker can mark
           it done.
        3. **The index** that serves :meth:`AsyncGraphStore.query_in_edges`,
           built once over derived values.

        WHAT is installed is :mod:`kestrel_sovereign.storage.graph_edge_order`'s
        to say; this method owns HOW. Objects and markers are compared by name:
        the names carry the version, and a change to what is rendered bumps it.
        Like every step of ``_init_schema`` it probes before taking any lock,
        so a current database pays a handful of catalogue reads and nothing
        more.
        """
        from .graph_edge_order import (
            EDGE_ORDER_COLUMN,
            EDGE_ORDER_INDEX,
            EDGE_ORDER_MECHANISM_LOCK,
            EDGE_ORDER_NAME_PREFIX,
            EDGE_TABLE,
            edge_order_backfill_marker,
            edge_order_index_columns,
            edge_order_mechanism,
        )

        mechanism = edge_order_mechanism(self.backend_type)
        marker = edge_order_backfill_marker()
        wanted_triggers = {obj.name for obj in mechanism if obj.kind == "trigger"}
        wanted_functions = {
            (obj.name, obj.arguments) for obj in mechanism if obj.kind == "function"
        }

        async def installed() -> Tuple[Set[str], Set[Tuple[str, str]]]:
            return (
                await self._trigger_family(EDGE_ORDER_NAME_PREFIX, EDGE_TABLE),
                await self._function_family(EDGE_ORDER_NAME_PREFIX),
            )

        async def foreign_markers() -> Set[str]:
            return await self._backfill_marker_family(EDGE_ORDER_NAME_PREFIX) - {marker}

        triggers, functions = await installed()
        if (
            not await self._column_exists(EDGE_TABLE, EDGE_ORDER_COLUMN)
            or triggers != wanted_triggers
            or functions != wanted_functions
            or await foreign_markers()
        ):
            async with self.migration_lock(EDGE_ORDER_MECHANISM_LOCK):
                # Re-probed under the lock: a concurrent initializer may have
                # installed all of it while this one waited. The column is
                # added first and unconditionally: on PostgreSQL ``ADD COLUMN
                # IF NOT EXISTS`` takes the table's ACCESS EXCLUSIVE lock even
                # when the column exists. Every later statement here then runs
                # under the strongest lock already held, so none upgrades one.
                # An install that took CREATE TRIGGER's lock first and DROP
                # TRIGGER's after it would deadlock with a transaction that
                # read the table and then writes it.
                await self._migrate_add_column(EDGE_TABLE, EDGE_ORDER_COLUMN, "TEXT")
                triggers, functions = await installed()
                # Functions before the triggers that execute them, and the
                # foreign objects retired in the same transaction, so a writer
                # outside it sees the old set or the new one and never a table
                # with no trigger deriving the column.
                for obj in mechanism:
                    if obj.kind == "function" and (obj.name, obj.arguments) not in functions:
                        await self._backend.execute(obj.ddl)
                        logger.info("created function %s (#4283)", obj.name)
                for obj in mechanism:
                    if obj.kind == "trigger" and obj.name not in triggers:
                        await self._backend.execute(obj.ddl)
                        logger.info("created trigger %s (#4283)", obj.name)
                for name in sorted(triggers - wanted_triggers):
                    await self._backend.execute(self._drop_trigger_sql(name, EDGE_TABLE))
                    logger.info("retired foreign trigger %s (#4283)", name)
                # No CASCADE: a dependency this did not account for raises
                # rather than taking a live trigger down with it.
                for name, arguments in sorted(functions - wanted_functions):
                    await self._backend.execute(
                        f"DROP FUNCTION IF EXISTS {self._quoted(name)}({arguments})"
                    )
                    logger.info("retired foreign function %s(%s) (#4283)", name, arguments)
                retired = await foreign_markers()
                if triggers != wanted_triggers:
                    retired.add(marker)
                for name in sorted(retired):
                    await self._backend.execute(
                        "DELETE FROM schema_backfills WHERE name = ?", (name,)
                    )
                    logger.info("cleared backfill marker %s (#4283)", name)

        # Outside the lock deliberately: the statements have committed, so this
        # reads what the next boot would read. Markers are not checked here:
        # a walker of another version that is still running may write its own
        # marker again, which changes nothing this version reads, and the next
        # boot retires it.
        triggers, functions = await installed()
        if (
            not await self._column_exists(EDGE_TABLE, EDGE_ORDER_COLUMN)
            or triggers != wanted_triggers
            or functions != wanted_functions
        ):
            raise RuntimeError(
                f"{EDGE_TABLE}.{EDGE_ORDER_COLUMN} does not carry exactly the "
                f"triggers and functions this build names (installed: "
                f"{sorted(triggers)}, {sorted(functions)}; wanted: "
                f"{sorted(wanted_triggers)}, {sorted(wanted_functions)}). Without "
                "them the in-edge order would be read from a column nothing keeps "
                "current."
            )

        if not await self._backfill_completed(marker):
            await self._backfill_graph_edge_order()
        await self.ensure_index(
            EDGE_ORDER_INDEX, EDGE_TABLE, edge_order_index_columns(self.backend_type)
        )

    async def _backfill_graph_edge_order(self) -> None:
        """Derive ``recorded_at`` for every existing edge, a batch at a time.

        Edges are walked in primary-key order, :data:`EDGE_ORDER_BACKFILL_BATCH`
        at a time, each batch its own ``migration_lock`` transaction, so no
        transaction holds the table for the whole walk and an interrupted walk
        keeps the batches it finished. The marker is written with the last
        batch. A batch writes only the rows whose column differs from the
        derived value.

        Walkers do not share their progress. Each walker that finds the marker
        unwritten walks from the first row, and reads and evaluates every
        batch again, whether or not another walker already derived it; only
        the writes are skipped, since a derived row no longer differs. The
        result converges: every walker writes the value the one rule gives,
        and a walker stops at its next batch once any walker has written the
        marker. (That concurrent walkers repeat the reads is a known cost,
        tracked on its own.)

        The marker, and so the lock each batch holds, carry the version. If
        another version installs while this walker runs, this walker can only
        mark this version done, which the other version never reads (rv-4283-4).
        On SQLite its later writes are re-derived by the other version's
        triggers, which also fire on an update of ``recorded_at``. On
        PostgreSQL its next batch that reads any edges calls this version's
        value function, which that install dropped, and raises, whether or not
        any edge differs; a final batch that reads none calls nothing and marks
        this version done.
        """
        from .graph_edge_order import (
            EDGE_ORDER_BACKFILL_BATCH,
            EDGE_ORDER_COLUMN,
            EDGE_TABLE,
            edge_order_backfill_marker,
            edge_order_derived_sql,
        )

        marker = edge_order_backfill_marker()
        derived = edge_order_derived_sql(self.backend_type, "properties")
        differs = "IS DISTINCT FROM" if self.backend_type == "postgres" else "IS NOT"
        key = "(source_id, target_id, label)"
        after: Optional[Tuple[str, str, str]] = None
        batches = 0
        while True:
            async with self.migration_lock(marker):
                if await self._backfill_completed(marker):
                    return
                lower = f"{key} > (?, ?, ?)" if after is not None else "1 = 1"
                lower_params = tuple(after) if after is not None else ()
                keys = await self._backend.fetch_all(
                    f"SELECT source_id, target_id, label FROM {EDGE_TABLE} "
                    f"WHERE {lower} ORDER BY source_id, target_id, label LIMIT ?",
                    lower_params + (EDGE_ORDER_BACKFILL_BATCH,),
                )
                if keys:
                    last = keys[-1]
                    upper = (last[0], last[1], last[2])
                    await self._backend.execute(
                        f"UPDATE {EDGE_TABLE} SET {EDGE_ORDER_COLUMN} = {derived} "
                        f"WHERE {lower} AND {key} <= (?, ?, ?) "
                        f"AND {EDGE_ORDER_COLUMN} {differs} {derived}",
                        lower_params + upper,
                    )
                    batches += 1
                    after = upper
                if len(keys) < EDGE_ORDER_BACKFILL_BATCH:
                    await self._mark_backfill_completed(marker)
                    logger.info(
                        "%s: derived %s for existing edges in %d batch(es) (#4283)",
                        EDGE_TABLE, EDGE_ORDER_COLUMN, batches,
                    )
                    return

    async def ensure_session_projection_schema(self) -> None:
        """Create the #2959 projection's tables, triggers and indexes. (#2959)

        One boundary for all of them, because they are one design: a table
        without its change trigger is a projection that reports itself current
        forever, and an index created beside a table that a peer initializer is
        still creating is a request that fails rather than an index that is
        merely late.

        **Why not ``CORE_SCHEMA``.** That loop issues bare
        ``CREATE TABLE IF NOT EXISTS`` statements, which are idempotent in
        SEQUENCE and unsafe in PARALLEL for the same reason
        :meth:`ensure_index` exists: PostgreSQL evaluates the existence test
        before taking the lock that would exclude a peer, so two initializers
        racing the first post-upgrade boot can both proceed and one dies on
        ``pg_class``' unique index — failing its whole ``from_pool()``, which
        frinz calls per request. Everything here therefore goes through
        probe → ``migration_lock`` → re-probe.

        **The fast path takes no lock**, which matters because this runs on
        every ``from_pool()`` and not only after an upgrade: a database whose
        objects are all present answers with one existence probe per object and
        never enters the lock at all.

        Ordering inside the lock is load-bearing. Tables before triggers,
        because a trigger's target and the table it writes into must both exist
        — PostgreSQL refuses the ``CREATE TRIGGER`` outright, while SQLite
        accepts it and fails at *fire* time, which is a boot that looks fine
        until the first message is written. The PL/pgSQL function before the
        triggers that call it, for the same reason.

        The DDL itself lives in
        :mod:`kestrel_sovereign.storage.conversation_sessions`, beside the
        contract it implements and the column list the triggers watch. This
        method owns HOW to create things safely; that module owns WHAT.
        """
        from .conversation_sessions import (
            CHANGES_PRE_SLOT_TABLE,
            CHANGES_SLOT_COLUMN,
            FUNCTION_NAME_PREFIX,
            NON_NULL_PROJECTION_COLUMNS,
            TRIGGER_NAME_PREFIX,
            WATERMARK_EPOCH_COLUMN,
            WATERMARK_REVISION_COLUMN,
            active_history_predicate,
            archived_history_predicate,
            canonical_order_index_columns,
            changes_slot_migration,
            emptied_cache_invalidation,
            live_history_predicate,
            mutation_trigger_functions,
            mutation_triggers,
            projection_tables,
            publishing_agent_ledger_seed,
            shape_change_invalidation,
        )
        from .session_grouping import session_order_index_columns

        tables = projection_tables()
        triggers = mutation_triggers(self.backend_type)
        functions = mutation_trigger_functions(self.backend_type)
        wanted_triggers = {name: ddl for name, ddl in triggers}
        wanted_functions = {name: ddl for name, ddl in functions}

        missing_tables = [
            (table, ddl)
            for table, ddl in tables
            if not await self.table_exists(table)
        ]
        # A projection table carrying an EARLIER shape is as good as missing.
        # #2960 made ``started_at`` / ``last_message_at`` NOT NULL — the page's
        # keyset predicate cannot seek while it must also admit NULL — and a
        # database created before that still permits one. There is no ALTER for
        # it on SQLite and no reason to reach for one on either engine: this
        # table is a rebuildable cache, so the migration is to drop it and let a
        # repair derive it again, which is cheaper than rewriting it in place.
        async def _predates_the_not_null_stamps(table: str) -> bool:
            for column in NON_NULL_PROJECTION_COLUMNS:
                if await self._column_accepts_null(table, column):
                    return True
            return False

        outdated_tables = [
            table
            for table in ("conversation_sessions",)
            if not any(table == name for name, _ in missing_tables)
            and await _predates_the_not_null_stamps(table)
        ]
        # A counter ledger from before #3005 has no `slot`, and `slot` is half
        # of its primary key -- so the CREATE TABLE IF NOT EXISTS below is a
        # no-op on it and `shape_change_invalidation`, which addresses slot 0,
        # raises. That failure is swallowed by `build_host_context` into
        # `db=None`, and a host then boots with its whole operator run plane
        # missing while /health reports ok (#3058).
        # Existence comes from the probe above rather than a second query of
        # its own: this method runs on every from_pool(), so a duplicate
        # `SELECT to_regclass` here is a round trip on every request. Only the
        # column probe is new work, and the re-probe under the lock still
        # settles any race.
        changes_present = not any(
            name == "conversation_history_changes" for name, _ in missing_tables
        )
        changes_predates_slot = changes_present and not await self._column_exists(
            "conversation_history_changes", CHANGES_SLOT_COLUMN
        )
        # Set equality, not "are the ones I want present". The names carry the
        # mechanism's fingerprint, so a database running a SUPERSEDED shape has
        # names this run has never heard of — and that database is exactly the
        # one that used to be missed (#2998).
        installed_triggers = await self._trigger_family(
            TRIGGER_NAME_PREFIX, "conversation_history"
        )
        installed_functions = await self._trigger_function_family(
            FUNCTION_NAME_PREFIX
        )
        if (
            missing_tables
            or outdated_tables
            or changes_predates_slot
            or installed_triggers != set(wanted_triggers)
            or installed_functions != set(wanted_functions)
        ):
            async with self.migration_lock("conversation_sessions_2959"):
                # Re-probed under the lock: a concurrent initializer may have
                # replaced this while this one waited.
                # Whether this block leaves `conversation_sessions` EMPTY —
                # by replacing it, or by creating one that was not there.
                emptied_the_cache = False
                # FIRST, and re-probed under the lock: everything below this
                # point may address slot 0, and on a pre-#3005 ledger there is
                # no such column to address.
                if await self.table_exists(
                    "conversation_history_changes"
                ) and not await self._column_exists(
                    "conversation_history_changes", CHANGES_SLOT_COLUMN
                ):
                    # A leftover from a migration interrupted before the drop.
                    # The rename/copy/drop is one transaction, so this should
                    # be unreachable -- but a leftover would make the RENAME
                    # below fail on the name already existing, turning a
                    # recoverable state into a boot that never succeeds again.
                    await self._backend.execute(
                        f"DROP TABLE IF EXISTS {self._quoted(CHANGES_PRE_SLOT_TABLE)}"
                    )
                    for statement in changes_slot_migration(self.backend_type):
                        await self._backend.execute(statement)
                    logger.info(
                        "migrated conversation_history_changes to the sharded "
                        "shape, counters preserved at slot 0 (#3058)"
                    )
                for table in outdated_tables:
                    if not await _predates_the_not_null_stamps(table):
                        continue
                    await self._backend.execute(
                        f"DROP TABLE IF EXISTS {self._quoted(table)}"
                    )
                    logger.info(
                        "dropped %s: it predates the NOT NULL stamps and will "
                        "be derived again (#2960)", table,
                    )
                    # No flag set here on purpose: a dropped table is recreated
                    # by the loop below, which is where "the cache is empty" is
                    # recorded. Setting it in both places reads as belt and
                    # braces and is really one statement that cannot change the
                    # outcome — a mutation removing it survived, which is what
                    # that always means.
                # Re-probed under the lock: a concurrent initializer may have
                # created every one of these while this one waited.
                for table, ddl in tables:
                    if not await self.table_exists(table):
                        await self._backend.execute(
                            normalize_schema(ddl, self.backend_type)
                        )
                        logger.info("created %s (#2959)", table)
                        # Creating this one is the same event as replacing it,
                        # and both reach here by ordinary routes: a restore that
                        # carried the watermarks but not the cache, or a hand
                        # recovery that dropped it. The watermarks then describe
                        # rows that are gone, `is_stale()` compares numbers that
                        # still match, and the projection reports itself current
                        # over an EMPTY table — so the conversation list serves
                        # nothing, for ever, beside intact history. Measured
                        # before this was here.
                        if table == "conversation_sessions":
                            emptied_the_cache = True
                if emptied_the_cache:
                    # Two statements, because one of them can match no rows.
                    #
                    # Rotating the generation is the mechanism already written
                    # for "the shape moved": both `is_stale` and `_plan` read a
                    # changed generation as counters belonging to a different
                    # incarnation, and answer REBUILD — including for a repair
                    # already in flight, whose publish fence re-reads it. But it
                    # updates the LEDGER, and an agent can have a watermark with
                    # no ledger row at all (a projection built before the
                    # triggers existed, a restore that carried one table and not
                    # the other). Its generation is '' and its stamp is 0, which
                    # is precisely what a missing ledger reads back as, so the
                    # rotation touches nothing and the numbers go on agreeing.
                    await self._backend.execute(
                        shape_change_invalidation(self.backend_type)
                    )
                    await self._backend.execute(emptied_cache_invalidation())
                    logger.info(
                        "conversation_sessions is empty; every agent's "
                        "projection will be derived again (#2960)"
                    )
                installed_triggers = await self._trigger_family(
                    TRIGGER_NAME_PREFIX, "conversation_history"
                )
                installed_functions = await self._trigger_function_family(
                    FUNCTION_NAME_PREFIX
                )
                # CREATE BEFORE DROP, and the order is the whole safety
                # argument. Between the two there is a moment when the old
                # shape and the new one are both installed, and every row
                # event is counted twice. That is survivable: a doubled delta
                # fails the equality `_plan` requires, and a failed equality
                # costs a full rebuild. Dropping first would instead leave a
                # window with NO stamp, in which writes land unrecorded and the
                # projection afterwards reports itself current — the one
                # outcome this design does not tolerate. Slow beats silent.
                changed = False
                for name, ddl in functions:
                    if name not in installed_functions:
                        await self._backend.execute(ddl)
                        logger.info("created function %s (#2959)", name)
                        changed = True
                for name, ddl in triggers:
                    if name not in installed_triggers:
                        await self._backend.execute(ddl)
                        logger.info("created trigger %s (#2959)", name)
                        changed = True
                for name in sorted(installed_triggers - set(wanted_triggers)):
                    await self._backend.execute(self._drop_trigger_sql(
                        name, "conversation_history"
                    ))
                    logger.info("retired superseded trigger %s (#2998)", name)
                # Functions last: PostgreSQL refuses to drop one a trigger
                # still uses, and the triggers that used these are gone by now.
                # No CASCADE, so a dependency we failed to account for raises
                # here rather than taking a live trigger down with it.
                for name in sorted(installed_functions - set(wanted_functions)):
                    await self._backend.execute(
                        f"DROP FUNCTION IF EXISTS {self._quoted(name)}()"
                    )
                    logger.info("retired superseded function %s (#2998)", name)
                    changed = True
                if changed:
                    # LAST, and only when the shape actually moved. Counters
                    # accumulated under a different definition of "a change"
                    # cannot be compared to ones accumulated under this
                    # definition, and a watermark that still matches such a
                    # counter is a projection reporting itself current about a
                    # change it was never told of. On a fresh database this
                    # updates nothing, because there is nothing yet to
                    # disbelieve.
                    #
                    # It is also what makes a MIXED DEPLOYMENT safe rather than
                    # merely unlikely. Two revisions with different watched
                    # lists each see the other's objects as superseded, and
                    # this runs on every `from_pool()`, so the shape flaps —
                    # but a revision cannot read the projection without first
                    # passing through here, and every flip retires the
                    # counters. A write that landed while the narrower shape
                    # was installed is therefore repaired before the revision
                    # that cares about it reads anything. The cost is that each
                    # flip rebuilds every agent, which is why this logs how
                    # many rather than staying quiet.
                    retired = await self._backend.execute(
                        shape_change_invalidation(self.backend_type)
                    )
                    # And the watermarks, for the same reason the emptied-cache
                    # path above runs both: rotating the generation retires the
                    # counters a watermark is compared against, but only where
                    # a counter row EXISTS. An agent whose projection was built
                    # before the triggers were installed, or restored without
                    # its ledger, reads back generation '' and stamp 0 — which
                    # is exactly what a missing ledger reads back as, so the
                    # numbers go on agreeing and the rotation touches nothing.
                    # That hole was survivable while the shape was the trigger
                    # DDL; it is not now the shape includes the GROUPING
                    # (#3098), because a grouping change makes every stored
                    # session suspect and those agents are the ones with the
                    # oldest projections.
                    await self._backend.execute(emptied_cache_invalidation())
                    # And a ledger row for every agent that could publish
                    # without one, because the two statements above are claims
                    # a fence may not look at. An older revision's rebuild
                    # already running for such an agent re-reads the
                    # GENERATION before it publishes, still sees the empty
                    # string, finds it unchanged, and commits a valid
                    # watermark over the invalidation — after which both
                    # revisions compare two empty generations that agree. The
                    # agent that most needs this is the one whose FIRST
                    # rebuild is in flight, which has no watermark either.
                    await self._backend.execute(
                        publishing_agent_ledger_seed(self.backend_type)
                    )
                    logger.info(
                        "change-stamp shape moved; retired the counters for "
                        "%s agent(s) and every watermark, which will rebuild "
                        "(#2998, #3098)",
                        retired,
                    )

        # Outside the lock deliberately: the statements have committed, so this
        # reads what the next boot would read, and a raise here is this
        # method's own error rather than a rolled-back transaction's.
        for table, _ddl in tables:
            if not await self.table_exists(table):
                raise RuntimeError(
                    f"{table} was not created; the #2959 session projection "
                    "cannot be maintained without it"
                )
        final_triggers = await self._trigger_family(
            TRIGGER_NAME_PREFIX, "conversation_history"
        )
        if final_triggers != set(wanted_triggers):
            missing = sorted(set(wanted_triggers) - final_triggers)
            stray = sorted(final_triggers - set(wanted_triggers))
            raise RuntimeError(
                "conversation_history: the change-stamp triggers are not the "
                f"ones this build defines (missing: {missing or 'none'}; "
                f"superseded and still installed: {stray or 'none'}). Without "
                "the right ones the session projection cannot detect that a "
                "row changed, and would report itself current forever."
            )

        # Additive, for a watermark table created before #2960 gave it a write
        # counter. Through the shared helper rather than by hand: it does the
        # ALTER and its verification inside one migration lock, and a column
        # that silently failed to land here would make the page fence compare
        # a value that never moves.
        await self.migrate_columns_once(
            "conversation_session_watermarks",
            (
                (WATERMARK_REVISION_COLUMN, "BIGINT NOT NULL DEFAULT 0"),
                (WATERMARK_EPOCH_COLUMN, "TEXT NOT NULL DEFAULT ''"),
            ),
        )
        await self.ensure_index(
            *_SESSION_PROJECTION_INDEX,
            f"agent_id, {session_order_index_columns(self.backend_type)}",
        )
        # FULL, and it stays full. `_max_id()` and `_rows_above()` deliberately
        # count EVERY row — the watermark's target is `MAX(id)` over all of
        # history, live or not — so a partial index cannot answer them, and
        # narrowing this one sent the hot repair path back to scanning the
        # agent's whole history on PostgreSQL. Added a partial one below rather
        # than narrowing this one; they serve different queries.
        await self.ensure_index(*_SESSION_FRONTIER_INDEX)
        # PARTIAL, for the chunk walk, which asks only about live rows. `LIMIT`
        # bounds the rows a chunk RETURNS, not the rows it reads: an agent whose
        # history is mostly trashed or archived would scan past all of it to
        # find one chunk of live rows — inside `BEGIN IMMEDIATE`, so on SQLite
        # that blocks every writer. Measured at 200,000 trashed rows before 50
        # live ones: 9.8 ms and O(history) on the full index, 0.0 ms here.
        await self.ensure_index(
            "idx_conversation_agent_live_row_id",
            "conversation_history",
            "agent_id, id",
            where=live_history_predicate(),
        )
        # The index that keeps `canonical_order()` a bounded traversal. Its
        # columns are the ORDER BY's own key expressions, so it cannot drift
        # from the ordering it exists for — and without it BOTH engines fall
        # back to reading and sorting the agent's whole live history before
        # applying LIMIT, which is the O(history) cost this epic removes.
        # One per view, both partial. The list filters on liveness as well as
        # ordering by the canonical keys, and an index that carries the ordering
        # but not the filter still walks past every non-matching row before
        # `LIMIT` is satisfied — page-bounded in the plan's shape but O(history)
        # in what it reads, for an agent whose newest history is mostly trashed.
        await self.ensure_index(
            "idx_conversation_agent_canonical",
            "conversation_history",
            canonical_order_index_columns(self.backend_type),
            where=active_history_predicate(),
        )
        await self.ensure_index(
            "idx_conversation_agent_canonical_archived",
            "conversation_history",
            canonical_order_index_columns(self.backend_type),
            where=archived_history_predicate(),
        )

    @staticmethod
    def _quoted(name: str) -> str:
        """``name`` as a quoted SQL identifier, for the DROPs below.

        Object names cannot be bound as parameters, so they have to be
        interpolated. The names being dropped are read back OUT of the
        catalogue rather than assembled here, and quoting rather than
        validating is the difference between a database that can be swept and
        one that cannot: a stray object whose name this build would never
        produce is exactly the thing the sweep exists to remove, so refusing to
        spell it would wedge every boot with the mess still installed.

        Both dialects quote with ``"`` and escape an embedded one by doubling,
        so one spelling serves.
        """
        return '"' + str(name).replace('"', '""') + '"'

    def _drop_trigger_sql(self, name: str, table: str) -> str:
        """``DROP TRIGGER`` in this engine's dialect.

        PostgreSQL scopes a trigger to its table and demands ``ON``; SQLite
        scopes it to the database and rejects the clause.
        """
        dropped = self._quoted(name)
        if self.backend_type == "postgres":
            return f"DROP TRIGGER IF EXISTS {dropped} ON {self._quoted(table)}"
        return f"DROP TRIGGER IF EXISTS {dropped}"

    async def _trigger_family(self, prefix: str, table: str) -> Set[str]:
        """Every trigger on ``table`` whose name begins with ``prefix``.

        Enumerating rather than probing one name at a time is what makes a
        SUPERSEDED shape visible. The names carry a fingerprint of the
        mechanism, so the question worth asking is not "is the trigger I want
        here" — it is "what is here", answered against the set this build
        defines (#2998).

        Asked of the TABLE, never of the prefix alone, for the reason
        :meth:`_index_exists` spells out: on PostgreSQL a trigger name is unique
        only per table, and on SQLite only per database — so the name-only
        question has a different answer from the one the ``CREATE TRIGGER`` will
        act on.

        ``tgisinternal`` excludes the triggers PostgreSQL creates for foreign
        keys and constraints, which share the namespace and would otherwise let
        an unrelated constraint's trigger answer for one of ours.
        """
        if self.backend_type == "postgres":
            rows = await self._backend.fetch_all(
                "SELECT tgname FROM pg_trigger "
                "WHERE tgrelid = to_regclass(?) AND NOT tgisinternal",
                (table,),
            )
        else:
            rows = await self._backend.fetch_all(
                "SELECT name FROM sqlite_master "
                "WHERE type = 'trigger' AND tbl_name = ?",
                (table,),
            )
        # Filtered here rather than in SQL: the two dialects disagree about how
        # a literal underscore is escaped inside LIKE, and both prefixes are
        # mostly underscores.
        return {row[0] for row in (rows or []) if str(row[0]).startswith(prefix)}

    async def _trigger_function_family(self, prefix: str) -> Set[str]:
        """Every zero-argument trigger function named with ``prefix``.

        Empty on SQLite, which has no function objects — its trigger bodies are
        the statements themselves, so a trigger's shape is wholly described by
        the trigger.

        Narrowed to ``returns trigger`` and ``pronargs = 0`` so that the DROP
        this feeds needs no argument list to be unambiguous, and so an unrelated
        function that happens to share the prefix is not swept up by it.

        ``current_schema()`` because that is where an unqualified ``CREATE
        FUNCTION`` puts it — the same schema the triggers will resolve the name
        in.
        """
        if self.backend_type != "postgres":
            return set()
        rows = await self._backend.fetch_all(
            "SELECT p.proname FROM pg_proc p "
            "JOIN pg_namespace n ON n.oid = p.pronamespace "
            "WHERE n.nspname = current_schema() "
            "AND p.prorettype = 'pg_catalog.trigger'::regtype "
            "AND p.pronargs = 0",
            (),
        )
        return {row[0] for row in (rows or []) if str(row[0]).startswith(prefix)}

    async def _function_family(self, prefix: str) -> Set[Tuple[str, str]]:
        """Every function named with ``prefix``, as ``(name, arguments)``.

        :meth:`_trigger_function_family` with any signature, for a mechanism
        whose functions are not all trigger functions (#4283). The arguments
        are ``pg_get_function_identity_arguments``, which is what tells
        overloads of one name apart and what a ``DROP FUNCTION`` needs to name
        one of them. Empty on SQLite, which has no function objects.
        ``current_schema()`` for the reason :meth:`_trigger_function_family`
        gives.
        """
        if self.backend_type != "postgres":
            return set()
        rows = await self._backend.fetch_all(
            "SELECT p.proname, pg_get_function_identity_arguments(p.oid) "
            "FROM pg_proc p JOIN pg_namespace n ON n.oid = p.pronamespace "
            "WHERE n.nspname = current_schema() AND starts_with(p.proname, ?)",
            (prefix,),
        )
        return {(row[0], row[1]) for row in (rows or [])}

    async def _backfill_marker_family(self, prefix: str) -> Set[str]:
        """Every ``schema_backfills`` marker named with ``prefix`` (#4283).

        The marker table is small, so it is read whole and filtered here, for
        the reason :meth:`_trigger_family` gives about ``LIKE`` and
        underscores.
        """
        rows = await self._backend.fetch_all("SELECT name FROM schema_backfills", ())
        return {row[0] for row in (rows or []) if str(row[0]).startswith(prefix)}

    async def _index_name_owner(self, name: str, table: str) -> Optional[str]:
        """Which relation already holds the index name ``name``, if any.

        Only ever consulted to name a collision in the error above, so it
        answers with a display string and ``None`` rather than raising: a
        diagnostic that can itself fail would replace the message it exists to
        improve.

        Scoped to the namespace the ``CREATE INDEX`` would have written into,
        because that is the scope the collision happened in — on PostgreSQL an
        index in a *different* schema is not a collision at all (the migration
        succeeds beside its own table), so reporting one would send the reader
        after the wrong object.
        """
        if self.backend_type == "postgres":
            row = await self._backend.fetch_one(
                "SELECT COALESCE(owner.relname, taken.relname) "
                "FROM pg_class taken "
                "LEFT JOIN pg_index i ON i.indexrelid = taken.oid "
                "LEFT JOIN pg_class owner ON owner.oid = i.indrelid "
                "WHERE taken.relname = ? AND taken.relnamespace = "
                "(SELECT relnamespace FROM pg_class WHERE oid = to_regclass(?))",
                (name, table),
            )
        else:
            # SQLite has one namespace per database file, so no scoping term.
            row = await self._backend.fetch_one(
                "SELECT tbl_name FROM sqlite_master WHERE name = ?", (name,)
            )
        return row[0] if row and row[0] else None

    async def _index_family(self, name: str, table: str) -> Set[str]:
        """Every index on ``table`` that is a member of the ``name`` family.

        A member is ``<name>`` itself or ``<name>_<fingerprint>``, and nothing
        else. Three things that a prefix test gets wrong, all of them silent:

        * ``idx_foo_archived_<hash>`` begins with ``idx_foo_`` but belongs to a
          DIFFERENT family that this method's caller also manages. Matched by
          prefix, ensuring the active index drops the archived one on every
          boot, which then gets rebuilt by the next call — a full index rebuild
          of the biggest table, every boot, reported nowhere.
        * SQL ``LIKE`` treats ``_`` as a single-character wildcard, and every
          name here is full of them, so the pattern was looser still.
        * The BARE name is a member. Databases predating the fingerprint have
          indexes called exactly ``name``; excluded from the family they are
          never retired, so every upgraded database keeps a duplicate (on
          PostgreSQL) or a stale expression index (on SQLite) forever, paying
          write amplification on ``conversation_history`` for it.

        Filtered in Python against an anchored pattern rather than in SQL, so
        there is no escaping to get wrong and the boundary is exact.
        """
        member = re.compile(rf"\A{re.escape(name)}(_[0-9a-f]{{{_FINGERPRINT_HEX}}})?\Z")
        if self.backend_type == "postgres":
            rows = await self._backend.fetch_all(
                "SELECT c.relname FROM pg_index i "
                "JOIN pg_class c ON c.oid = i.indexrelid "
                "WHERE i.indrelid = to_regclass(?)",
                (table,),
            )
        else:
            rows = await self._backend.fetch_all(
                "SELECT name FROM sqlite_master WHERE type = 'index' "
                "AND tbl_name = ?",
                (table,),
            )
        return {row[0] for row in rows if member.match(row[0])}

    async def _index_namespace(self, name: str, table: str) -> Optional[str]:
        """The schema holding ``table``'s index called ``name``, on PostgreSQL.

        A bare ``DROP INDEX`` resolves by ``search_path``, so with a same-named
        index in an EARLIER schema it removes that one and leaves the target's
        alone — the same trap ``_index_exists`` documents for the probe, in the
        destructive direction. The catalogue already knows which relation was
        found; the drop is qualified with it.
        """
        if self.backend_type != "postgres":
            return None
        row = await self._backend.fetch_one(
            "SELECT n.nspname FROM pg_index i "
            "JOIN pg_class c ON c.oid = i.indexrelid "
            "JOIN pg_namespace n ON n.oid = c.relnamespace "
            "WHERE i.indrelid = to_regclass(?) AND c.relname = ?",
            (table, name),
        )
        return row[0] if row else None

    async def _index_exists(self, name: str, table: str) -> bool:
        """Whether ``table`` already carries an index called ``name``.

        Asked of the TABLE, never of the index name alone. An index name is
        only unique within its schema, so ``to_regclass(name)`` answers about
        the first index of that name on the search path — which need not be the
        one beside the table an unqualified ``CREATE INDEX`` would build. With a
        decoy index in an earlier schema and the target table in a later one,
        the name-only probe reports "present", the index is never created, and
        nothing downstream notices: ``CREATE INDEX IF NOT EXISTS`` would have
        shrugged too, and the only symptom is a query plan.

        ``to_regclass(table)`` resolves the same relation the ``CREATE INDEX``
        will target — the reasoning ``_column_exists`` spells out — and
        ``pg_index.indrelid`` then restricts the answer to indexes that actually
        belong to it. SQLite's ``sqlite_master.tbl_name`` is the same question
        in that dialect's terms.
        """
        if self.backend_type == "postgres":
            row = await self._backend.fetch_one(
                "SELECT COUNT(*) FROM pg_index i "
                "JOIN pg_class c ON c.oid = i.indexrelid "
                "WHERE i.indrelid = to_regclass(?) AND c.relname = ?",
                (table, name),
            )
        else:
            row = await self._backend.fetch_one(
                "SELECT COUNT(*) FROM sqlite_master "
                "WHERE type = 'index' AND name = ? AND tbl_name = ?",
                (name, table),
            )
        return bool(row and row[0])

    def _conversation_session_id_backfill(self) -> tuple:
        """``(sql, params)`` lifting legacy ``metadata.session_id`` into the column.

        The statement itself is owned by
        :mod:`kestrel_sovereign.storage.session_id_column`, next to the Python
        predicate the write path stamps with and the contract both derive from.
        Two spellings of one rule is the shape that drifts, so they are not
        allowed to live in different files.
        """
        return backfill_statement(self.backend_type)

    async def _migrate_conversation_session_id_column(self) -> None:
        """Give ``conversation_history.session_id`` a column and an index (#2958).

        Session identity has only ever lived inside each row's ``metadata``
        JSON. A value inside a JSON blob cannot be indexed, so
        ``list_conversations`` could not query by it and had to oversample
        history and hope the session it wanted was in the window.

        The ALTER and the legacy backfill are declared together so
        ``migrate_columns_once`` runs them in ONE transaction: a column that
        exists without its backfill is undetectable afterwards (the schema is
        the marker), so it must not be reachable.

        Additive for this release — the write path stamps the column but every
        reader still resolves sessions through metadata, which stays
        authoritative until the read path moves (#2948). The column is
        therefore allowed to be NULL wherever the backfill could not safely
        derive a value, and Phase C has to tolerate that anyway.
        """
        await self.migrate_columns_once(
            "conversation_history",
            (("session_id", "TEXT DEFAULT NULL"),),
            {"session_id": self._conversation_session_id_backfill()},
        )
        # The column is guaranteed here — migrate_columns_once raises unless it
        # landed — but the INDEX still needs ``ensure_index``: that guarantee is
        # about the schema, not about how many initializers are building the
        # index at once. The ALTER is serialized by its own migration lock; a
        # bare CREATE INDEX after it is not, and two boots racing there is a
        # failed request rather than a skipped index.
        # ``created_at, id`` trail the pair so the projection can seek the newest
        # UNSTAMPED row rather than sort them: with ``(agent_id, session_id)``
        # alone SQLite answers that with ``USE TEMP B-TREE FOR ORDER BY`` over
        # every NULL row of the agent's, inside the repair's write transaction,
        # once per chunk — O(legacy rows) per append on exactly the histories
        # #3061 exists to make cheap. ``id`` follows because the probe orders by
        # the canonical pair: SQLite appends the rowid to every index and would
        # be satisfied without it, PostgreSQL would sort the whole tie group at
        # the newest second before taking one row. It leaves the
        # ``session_id = ?`` lookups this index was added for seeking exactly as
        # before.
        await self.ensure_index(
            "idx_conversation_agent_session",
            "conversation_history",
            "agent_id, session_id, created_at, id",
        )

    async def _migrate_conversation_created_at(self) -> None:
        """Give ``conversation_history.created_at`` a guarantee (#3009).

        The column promised nothing: nullable, and on SQLite holding whatever
        text a writer supplied, because ``TIMESTAMP`` there is NUMERIC affinity
        and an ISO string is stored as TEXT. Every reader carried a fallback
        for a value only that absence let through. This installs the CHECK the
        readers have been standing in for, and repairs whatever a database
        already holds so the CHECK can be true of it.

        Idempotent and cheap after the first run: the constraint IS the marker,
        so a database that has it skips the scan entirely — no separate ledger
        that could disagree with the schema.

        Ordered BEFORE ``ensure_session_projection_schema``, and that is
        load-bearing rather than tidy. On SQLite the retrofit rebuilds the
        table, and ``DROP TABLE`` takes the #2959 change triggers with it.
        Running the projection's schema pass afterwards finds the trigger
        family missing, recreates it, and — because the shape changed —
        rotates the generation, which invalidates a projection whose rows were
        just rewritten underneath it. Reversed, the projection would go on
        claiming to be current for a table it no longer has triggers on.
        """
        # Created by the migration that writes to it, and OUTSIDE the
        # constraint probe below, so it exists on every boot rather than only
        # on the one that retrofits. A database born with the constraint never
        # reaches the repair, and would otherwise have nowhere to answer "which
        # rows did a repair have to date from a neighbour" — including "none",
        # which is the answer on every healthy host and still worth being able
        # to ask for. Not routed through ``normalize_schema`` for the same
        # reason as conversation_history itself: it would strip
        # ``recorded_at``'s default on the way to SQLite (#3048), which its NOT
        # NULL then makes unsatisfiable.
        #
        # Probe -> lock -> re-probe, not a bare ``CREATE TABLE IF NOT EXISTS``.
        # That spelling is idempotent in SEQUENCE and unsafe in PARALLEL, which
        # is the same trap ``ensure_index`` documents at length: PostgreSQL
        # evaluates the existence test before taking the lock that would
        # exclude a peer, so two initializers that pass it together both build
        # the relation and the loser fails on ``pg_class``'s unique index.
        # ``_init_schema`` runs on every ``from_pool()`` — frinz calls it per
        # request — so the first post-upgrade request burst IS the parallel
        # case, and the loser does not merely skip the table: its whole
        # initialization raises and the request fails.
        if not await self.table_exists(UNDATED_TABLE):
            async with self.migration_lock(f"create_{UNDATED_TABLE}"):
                if not await self.table_exists(UNDATED_TABLE):
                    await self.execute(UNDATED_DDL)
        await self.ensure_check_constraint(
            "conversation_history",
            CREATED_AT_CONSTRAINT,
            created_at_check(self.backend_type),
            canonical_ddl=conversation_history_ddl(self.backend_type),
            remediation=self._repair_conversation_created_at,
        )

    async def _repair_conversation_created_at(self) -> None:
        """Make every existing ``created_at`` canonical, in three passes.

        Runs inside ``ensure_check_constraint``'s migration transaction, so a
        failure anywhere leaves both the rows and the constraint untouched.

        1. **The engine's pass.** One set-based UPDATE re-spells every row
           SQLite can read: a ``T`` separator, a ``Z``, an offset (converted to
           UTC), a bare date, fractional seconds. Nothing on PostgreSQL, where
           a ``timestamp`` column has no spelling to get wrong.
        2. **Python's pass**, over what the engine could not read. It accepts
           more — ``2026-01-02Z``, a lowercase ``t``, the basic form — and
           re-spells those exactly. Second, deliberately: it and ``strftime``
           disagree about an impossible day-of-month, and running the engine
           first means such a value is normalized by the reading that can
           handle it rather than thrown to the derivation below.
        3. **Derivation**, for a value neither can read. The row takes its
           nearest readable neighbour's stamp — which is what every reader
           already computed for it — and the original text is recorded in
           ``conversation_history_undated`` beside it. That table is the whole
           reason this is a repair rather than a quiet overwrite: the database
           is being rewritten in place, so a value not kept here is gone.
        """
        broken = await self.fetchone(
            "SELECT COUNT(*) FROM conversation_history WHERE "
            + noncanonical_predicate(self.backend_type)
        )
        if not broken or not broken[0]:
            return

        bulk = repairable_bulk_update(self.backend_type)
        if bulk:
            await self.execute(bulk)

        residue = await self.fetchall(
            "SELECT id, agent_id, created_at FROM conversation_history "
            "WHERE " + noncanonical_predicate(self.backend_type)
            + " ORDER BY id"
        )
        repaired, derived = 0, 0
        for message_id, agent_id, raw in residue:
            stamp = canonical_created_at(raw)
            origin = "stored"
            if stamp is None:
                stamp, origin = derived_stamp(
                    await self._readable_neighbour(agent_id, message_id, "<"),
                    await self._readable_neighbour(agent_id, message_id, ">"),
                )
                derived += 1
            else:
                repaired += 1
            await self.execute(
                "UPDATE conversation_history SET created_at = ? WHERE id = ?",
                (created_at_bind(self.backend_type, stamp), message_id),
            )
            if origin == "stored":
                continue
            await self.execute(
                f"INSERT INTO {UNDATED_TABLE} "
                "(message_id, agent_id, original_created_at, "
                "derived_created_at, derived_from) VALUES (?, ?, ?, ?, ?) "
                "ON CONFLICT DO NOTHING",
                (
                    message_id, agent_id,
                    None if raw is None else str(raw),
                    created_at_bind(self.backend_type, stamp),
                    origin,
                ),
            )
        rewritten = broken[0] - len(residue)
        logger.info(
            "conversation_history.created_at: %d row(s) were not canonical — "
            "%d re-spelled by the engine, %d by the parser, %d dated from a "
            "neighbour and recorded in %s (#3009)",
            broken[0], rewritten, repaired, derived, UNDATED_TABLE,
        )
        if derived:
            logger.warning(
                "conversation_history.created_at: %d row(s) carried a value "
                "nothing could date. Their original text is in %s; the stamp "
                "now stored is the neighbouring row's, which is what the "
                "readers were already using for them.",
                derived, UNDATED_TABLE,
            )

    async def _readable_neighbour(
        self, agent_id: str, message_id: int, direction: str
    ) -> Optional[str]:
        """The canonical stamp of the nearest datable row on one side of a row.

        ``direction`` is ``"<"`` for the predecessor or ``">"`` for the
        successor. Scoped to the agent, because a stamp borrowed across a
        tenant boundary would date one agent's message from another's history.
        Rows repaired earlier in this pass are eligible: their value is by then
        their own nearest readable predecessor's, so a run of undatable rows
        converges on the same stamp whichever way it is read.
        """
        order = "DESC" if direction == "<" else "ASC"
        row = await self.fetchone(
            "SELECT created_at FROM conversation_history "
            f"WHERE agent_id = ? AND id {direction} ? "
            f"AND ({created_at_check(self.backend_type)}) "
            f"ORDER BY id {order} LIMIT 1",
            (agent_id, message_id),
        )
        return canonical_created_at(row[0]) if row else None

    async def ensure_check_constraint(
        self,
        table: str,
        constraint: str,
        expression: str,
        *,
        canonical_ddl: str,
        remediation=None,
        lock_name: str = "",
    ) -> None:
        """Make a CHECK constraint true of ``table``, however it was created.

        Callers declare WHAT must hold; this owns HOW on each backend. A table
        created fresh carries its constraints in the ``CREATE TABLE``; one that
        gained the column by ``ALTER`` does not, and no ALTER can retrofit a
        CHECK on SQLite. Without this the two shapes diverge permanently and
        nothing detects it — a column whose guarantee its readers assume but
        whose schema does not enforce (#2804, the shape of #2774).

        ``canonical_ddl`` is the full ``CREATE TABLE`` for the desired shape,
        with the table name written as ``{table}``. The same template creates
        the table fresh and rebuilds it here, so the two cannot drift — passing
        a second, hand-copied spelling is exactly the divergence being fixed.

        ``remediation`` is applied under the lock BEFORE the constraint —
        either ``(sql, params)`` or a zero-argument coroutine function, for a
        repair no single statement can express. Rows predating the constraint
        may already violate it, and both backends refuse to add it while they
        do — Postgres fails ``VALIDATE``, SQLite fails the rebuild's INSERT.
        Deciding what those rows become is the caller's: only it knows which
        value is the safe one. A callable runs inside this method's transaction
        and must not open its own, so a failed repair rolls back with the
        constraint that depended on it.

        Idempotent and safe to call every boot: it probes first, and the whole
        migration runs inside one ``migration_lock`` transaction, so an
        interrupted rebuild rolls back rather than leaving a half-copied table.
        """
        if not await self.table_exists(table):
            # Nothing to retrofit. A later CREATE will use canonical_ddl.
            return
        if await self._check_constraint_exists(table, constraint, expression):
            return

        async with self.migration_lock(lock_name or f"{table}_{constraint}"):
            # Re-probed under the lock: a concurrent initializer may have
            # rebuilt the table while this one waited.
            if await self._check_constraint_exists(table, constraint, expression):
                return
            if callable(remediation):
                await remediation()
            elif remediation is not None:
                sql, params = remediation
                await self.execute(sql, params)

            if self.backend_type == "postgres":
                # NOT VALID adds the constraint without scanning the table, so
                # new writes are enforced immediately and the (potentially
                # long) scan does not hold an ACCESS EXCLUSIVE lock. VALIDATE
                # then takes only a SHARE UPDATE EXCLUSIVE lock. Both inside
                # the migration transaction: if VALIDATE finds a violation the
                # ADD rolls back too, rather than leaving an unvalidated
                # constraint nobody knows is unvalidated.
                await self.execute(
                    f"ALTER TABLE {table} ADD CONSTRAINT {constraint} "
                    f"CHECK ({expression}) NOT VALID"
                )
                await self.execute(
                    f"ALTER TABLE {table} VALIDATE CONSTRAINT {constraint}"
                )
            else:
                await self._sqlite_rebuild_table(table, canonical_ddl)

            if not await self._check_constraint_exists(
                table, constraint, expression
            ):
                raise RuntimeError(
                    f"{table} still lacks CHECK constraint {constraint!r} "
                    "after migration"
                )
            logger.info("%s: enforced CHECK constraint %s", table, constraint)

    async def _check_constraint_exists(
        self, table: str, constraint: str, expression: str
    ) -> bool:
        """Report whether ``table`` already enforces this CHECK."""
        if self.backend_type == "postgres":
            # Same ``to_regclass`` reasoning as ``_column_exists``: probe the
            # relation the search path actually resolves, not one named by a
            # guessed schema.
            row = await self._backend.fetch_one(
                "SELECT COUNT(*) FROM pg_constraint "
                "WHERE conrelid = to_regclass(?) AND conname = ? "
                "AND contype = 'c' AND convalidated",
                (table, constraint),
            )
            return bool(row and row[0])

        # SQLite keeps constraints only in the table's DDL text, so that text
        # is the only place to ask. Compared with whitespace collapsed because
        # SQLite stores the CREATE statement verbatim, including the layout of
        # whichever build wrote it.
        row = await self._backend.fetch_one(
            "SELECT sql FROM sqlite_master WHERE type='table' AND name=?",
            (table,),
        )
        if not row or not row[0]:
            return False
        return _collapse_ws(expression) in _collapse_ws(row[0])

    async def rebuild_sqlite_table(self, table: str, canonical_ddl: str) -> None:
        """Rebuild ``table`` from ``canonical_ddl`` inside the caller's lock.

        For a schema owner that changes a SQLite constraint no ``ALTER`` can
        reach. The caller must already hold its ``migration_lock`` transaction.
        """

        if self.backend_type != "sqlite":
            raise RuntimeError("rebuild_sqlite_table is SQLite-only")
        await self._sqlite_rebuild_table(table, canonical_ddl)

    async def _sqlite_rebuild_table(self, table: str, canonical_ddl: str) -> None:
        """Rebuild a SQLite table into its canonical shape, preserving rows.

        SQLite has no ``ADD CONSTRAINT``; the documented remedy is to build the
        new table, copy, drop, and rename. Indexes are read back from
        ``sqlite_master`` and replayed, because ``DROP TABLE`` takes them with
        it and a silently-missing index degrades queries without failing them.

        **Columns the canonical DDL does not declare are carried across**, with
        the type and default the live table gives them. A constraint retrofit
        is not a reshaping: a column present here but absent from the template
        is almost always one a later ``ALTER`` added — ``conversation_history``
        gains ``embedding_vec`` and ``embedding_profile_id`` that way, in
        backend-shaped migrations no single template can declare — and copying
        only the intersection would silently delete every stored embedding on
        SQLite. This helper cannot tell a deliberate removal from an
        un-templated column, so it keeps the data and lets the caller drop a
        column explicitly if it ever means to.

        Runs inside the caller's ``migration_lock`` transaction, so a failure
        anywhere leaves the original table untouched.
        """
        staging = f"{table}__rebuild"
        live = [
            (r[1], r[2], r[3], r[4])
            for r in await self._backend.fetch_all(
                f"PRAGMA table_info('{table}')"
            )
        ]
        old_columns = [name for name, _type, _notnull, _default in live]
        index_ddl = [
            r[0]
            for r in await self._backend.fetch_all(
                "SELECT sql FROM sqlite_master WHERE type='index' "
                "AND tbl_name=? AND sql IS NOT NULL",
                (table,),
            )
        ]

        await self.execute(f"DROP TABLE IF EXISTS {staging}")
        await self.execute(canonical_ddl.format(table=staging))
        new_columns = [
            r[1]
            for r in await self._backend.fetch_all(
                f"PRAGMA table_info('{staging}')"
            )
        ]
        # Copy the intersection in the NEW table's order, then everything the
        # template did not declare. A column the new shape adds takes its
        # declared default rather than a NULL the DDL may forbid.
        shared = [c for c in new_columns if c in old_columns]
        if not shared:
            raise RuntimeError(
                f"{table}: canonical DDL shares no columns with the live "
                "table; refusing to rebuild"
            )
        carried = [c for c in old_columns if c not in new_columns]
        for name, col_type, notnull, default in live:
            if name not in carried:
                continue
            # Spelled from what the live table reports, so a carried column
            # keeps the shape it had. ``ADD COLUMN`` cannot introduce NOT NULL
            # without a default, but a column that reached the live table by
            # ``ADD COLUMN`` already satisfies that; anything else raises here
            # rather than being quietly dropped.
            definition = f"{name} {col_type or 'BLOB'}"
            if default is not None:
                definition += f" DEFAULT {default}"
            if notnull:
                definition += " NOT NULL"
            await self.execute(f"ALTER TABLE {staging} ADD COLUMN {definition}")
        column_list = ", ".join(shared + carried)
        await self.execute(
            f"INSERT INTO {staging} ({column_list}) "
            f"SELECT {column_list} FROM {table}"
        )
        await self.execute(f"DROP TABLE {table}")
        await self.execute(f"ALTER TABLE {staging} RENAME TO {table}")
        for statement in index_ddl:
            await self.execute(statement)

    async def _run_ownership_backfills_once(self, name: str) -> None:
        """Run the #2649 ownership backfills exactly once, serialized."""
        async with self.migration_lock(name):
            # Double-checked: a concurrent initializer may have completed the
            # migration between the fast-path check and acquiring the lock.
            if await self._backfill_completed(name):
                return
            await self._backfill_graph_ownership()
            await self._backfill_file_ownership()
            await self._backfill_document_chunk_ownership()
            await self._mark_backfill_completed(name)

    def _ownership_repair_connection(self) -> Optional[Any]:
        """The connection an unshared database is keyed by, else ``None``.

        A SQLite file is shared by every connection that opens it and is keyed
        by its path. An in-memory database, or a backend with no file, exists
        only on its own connection, so its key is that connection.
        """
        if self.backend_type == "postgres":
            return None
        if self.backend_type == "sqlite":
            path = getattr(self._backend, "db_path", None)
            if isinstance(path, str) and path and path != ":memory:":
                return None
        return self._backend

    async def _ownership_repair_key(self) -> Tuple[Any, ...]:
        """The key of this database in the per-process #4257 guard (S5).

        SQLite: the real path of the file. PostgreSQL: the host, port and
        database name the server reports for this session, never the DSN,
        which carries credentials and can spell one database many ways. The
        port is the server's own setting, which a Unix-socket session also
        reports (its address is NULL). The current schema is part of it,
        because two schemas of one database hold two sets of owner tables. An
        in-memory database: its connection.
        """
        connection = self._ownership_repair_connection()
        if connection is not None:
            return ("connection", self.backend_type, id(connection))
        if self.backend_type == "sqlite":
            return sqlite_ownership_repair_key(self._backend.db_path)
        row = await self._backend.fetch_one(
            "SELECT host(inet_server_addr()), current_setting('port'), "
            "current_database(), current_schema()"
        )
        return ("postgres", *row)

    async def ownership_repair_state(self) -> OwnershipRepairState:
        """Whether the #4257 repair is pending here, and why if this process knows.

        Read by health (F3). A reason never carries a driver's text, only
        error classes and a SQLSTATE (#4293). Query failures propagate to the
        caller, except that a database this process could not identify reports
        that, as it did at boot.
        """
        if await self._backfill_completed(OWNERSHIP_4257_REPAIR):
            return OwnershipRepairState(pending=False)
        refused = self.owns_open_transaction is None
        unidentified = self._ownership_repair_unidentified
        try:
            key = await self._ownership_repair_key()
        except Exception as error:
            if unidentified is None or not isinstance(
                _ownership_repair_failure(error), OwnershipRepairError
            ):
                raise
            attempt = None
        else:
            attempt = _ownership_repair_attempt(
                key, self._ownership_repair_connection()
            )
        if attempt is not None:
            reason = attempt.reason
        elif unidentified is not None:
            reason = unidentified
        else:
            return OwnershipRepairState(
                pending=True,
                reason=_OWNERSHIP_REPAIR_ALWAYS_REFUSED if refused else None,
                refused_on_every_start=refused,
            )
        return OwnershipRepairState(
            pending=True,
            attempted=True,
            reason=reason,
            refused_on_every_start=refused,
        )

    async def _attempt_ownership_4257_repair(self) -> None:
        """Attempt the #4257 repair at most once per process for this database.

        A refusal or a database failure (:class:`OwnershipRepairError`) is
        logged with its traceback and kept for health; boot continues with the
        repair pending, and the next process start retries it (P1, F2, F3).
        A database that cannot be identified for the guard is recorded too, so
        health names why, and its ERROR is logged once per process, not on
        every ``_init_schema`` (#4293). Every other error propagates unchanged.
        """
        try:
            key = await self._ownership_repair_key()
        except Exception as error:
            failure = _ownership_repair_failure(error)
            if not isinstance(failure, OwnershipRepairError):
                raise failure
            self._record_unidentified_ownership_repair(error, failure)
            return
        self._ownership_repair_unidentified = None
        connection = self._ownership_repair_connection()
        if _ownership_repair_attempt(key, connection) is not None:
            return
        attempt = _OwnershipRepairAttempt(
            connection=None if connection is None else weakref.ref(connection)
        )
        _OWNERSHIP_REPAIR_ATTEMPTS[key] = attempt
        try:
            await self._repair_ownership_4257()
        except OwnershipRepairError as error:
            attempt.reason = error.reason
            logger.error(
                "%s: the attempt %s. Boot continues; the next start of this "
                "process retries it.",
                OWNERSHIP_4257_PENDING_LOG, error, exc_info=True,
            )
            return
        except BaseException:
            if _OWNERSHIP_REPAIR_ATTEMPTS.get(key) is attempt:
                del _OWNERSHIP_REPAIR_ATTEMPTS[key]
            raise
        if _OWNERSHIP_REPAIR_ATTEMPTS.get(key) is attempt:
            del _OWNERSHIP_REPAIR_ATTEMPTS[key]

    def _record_unidentified_ownership_repair(
        self, error: Exception, failure: OwnershipRepairError
    ) -> None:
        """Record that this database could not be identified for the repair.

        Health reads the reason from this database object. The ERROR is logged
        for the first such database in the process only: the guard cannot tell
        one unidentified database from another, and a ``from_pool()`` burst
        would otherwise log it on every request.
        """
        reason = (
            "could not identify this database for it: "
            f"{database_error_summary(_transaction_origin(error))}"
        )
        self._ownership_repair_unidentified = reason
        if _UNIDENTIFIED_OWNERSHIP_REPAIR in _OWNERSHIP_REPAIR_ATTEMPTS:
            return
        _OWNERSHIP_REPAIR_ATTEMPTS[_UNIDENTIFIED_OWNERSHIP_REPAIR] = (
            _OwnershipRepairAttempt(reason=reason)
        )
        logger.error(
            "%s: this database could not be identified for it, so it was not "
            "attempted (%s). Later databases this process cannot identify are "
            "not logged again.",
            OWNERSHIP_4257_PENDING_LOG, failure, exc_info=True,
        )

    async def _repair_ownership_4257(self) -> Optional[Dict[str, int]]:
        """Remove the owner rows the old backfill loop wrote against the evidence (#4257).

        The rule table is :func:`_ownership_4257_rule`. Every removal, and
        every edge-owner row the repair adds, is written to the
        ``ownership_repair_ledger`` first; the edge-owner rows it adds are
        inserted from those ledger rows, so the table and its ledger cannot
        diverge. One transaction holds the ledger, the owner changes and the
        marker, under ``migration_lock``: a failure leaves none of them.

        It runs only when this task has no transaction open here (F1). Inside
        one, SQLite would join the caller's transaction and a failure part-way
        would commit with it; an unknown answer refuses too. A refusal or a
        database failure raises :class:`OwnershipRepairError`; execution
        control propagates unchanged; any other error is a defect and
        propagates as itself. Returns the counts it logged, or ``None`` when a
        rival had already completed the repair.
        """
        if self.owns_open_transaction is not False:
            raise OwnershipRepairError(
                "was refused: it runs only with no transaction open on this "
                "database, and this task holds one (or the backend cannot say)"
            )
        counts: Optional[Dict[str, int]] = None
        try:
            async with self.migration_lock(OWNERSHIP_4257_REPAIR):
                # A rival initializer may have finished while this one waited.
                if await self._backfill_completed(OWNERSHIP_4257_REPAIR):
                    return None
                counts = await self._apply_ownership_4257_repair()
                await self._mark_backfill_completed(OWNERSHIP_4257_REPAIR)
        except Exception as error:
            raise _ownership_repair_failure(error)
        logger.info(
            "Ownership repair %s (#4257) complete: K1=%d K2=%d D1=%d D2=%d "
            "D3=%d E1=%d E2=%d U=%d",
            OWNERSHIP_4257_REPAIR,
            *(counts[rule] for rule in _OWNERSHIP_4257_COUNTS),
        )
        return counts

    async def _apply_ownership_4257_repair(self) -> Dict[str, int]:
        """The repair's writes, inside the caller's lock; returns its counts."""
        recorded_at = datetime.now(timezone.utc).isoformat()
        run = (OWNERSHIP_4257_REPAIR, recorded_at)
        counts = dict.fromkeys(_OWNERSHIP_4257_COUNTS, 0)
        await self.execute(_OWNERSHIP_REPAIR_LEDGER_DDL)

        roots = {
            row[0]
            for row in await self.fetchall(
                "SELECT agent_id FROM graph_node_owners WHERE node_id = agent_id"
            )
        }
        tag = (
            "(n.properties::jsonb->>'agent_id')"
            if self.backend_type == "postgres"
            else "json_extract(n.properties, '$.agent_id')"
        )
        removals: List[Tuple[str, str, str, str]] = []
        for prefix in SCOPED_ID_PREFIXES:
            could_name = scoped_id_head_sql(
                node_id="o.node_id", prefix=prefix, agent_id="o.agent_id"
            )
            clean_rest = scoped_id_remainder_sql(
                self.backend_type,
                node_id="o.node_id",
                prefix=prefix,
                agent_id="o.agent_id",
            )
            # The rows the old loop could write and the twin cannot: the id
            # begins P || X || ':' and the rest is empty or holds ':'.
            candidates = await self.fetchall(
                f"SELECT o.node_id, o.agent_id, {tag} "
                "FROM graph_node_owners o "
                "LEFT JOIN graph_nodes n ON n.node_id = o.node_id "
                f"WHERE {could_name} AND NOT {clean_rest}"
            )
            for node_id, owner, node_tag in candidates:
                rule, decided_by = _ownership_4257_rule(
                    node_id, owner, prefix, node_tag, roots
                )
                counts[rule] += 1
                if decided_by is not None:
                    removals.append((rule, node_id, owner, decided_by))

        for rule, node_id, owner, decided_by in removals:
            await self.execute(
                "INSERT INTO ownership_repair_ledger "
                "(repair, action, kind, rule, node_id, agent_id, decided_by, "
                "recorded_at) VALUES (?, 'removed', 'node', ?, ?, ?, ?, ?)",
                (OWNERSHIP_4257_REPAIR, rule, node_id, owner, decided_by, recorded_at),
            )

        removed_nodes = (
            "SELECT removed.node_id FROM ownership_repair_ledger removed "
            "WHERE removed.repair = ? AND removed.recorded_at = ? "
            "AND removed.kind = 'node' AND removed.action = 'removed' "
            "AND removed.rule IN ({rules})"
        )
        proven = removed_nodes.format(rules="'D1', 'D2'")
        tied = removed_nodes.format(rules="'D3'")

        # E1: X's edge-owner rows at a node X no longer owns.
        await self.execute(
            "INSERT INTO ownership_repair_ledger "
            "(repair, action, kind, rule, source_id, target_id, label, agent_id, "
            "decided_by, recorded_at) "
            "SELECT CAST(? AS TEXT), 'removed', 'edge', 'E1', geo.source_id, "
            "geo.target_id, geo.label, geo.agent_id, MIN(removed.node_id), "
            "CAST(? AS TEXT) "
            "FROM graph_edge_owners geo "
            "JOIN ownership_repair_ledger removed "
            "  ON removed.repair = ? AND removed.recorded_at = ? "
            " AND removed.kind = 'node' AND removed.action = 'removed' "
            " AND removed.agent_id = geo.agent_id "
            " AND (removed.node_id = geo.source_id "
            "      OR removed.node_id = geo.target_id) "
            "GROUP BY geo.source_id, geo.target_id, geo.label, geo.agent_id",
            run + run,
        )
        await self.execute(
            "DELETE FROM graph_node_owners WHERE EXISTS ("
            "  SELECT 1 FROM ownership_repair_ledger removed "
            "  WHERE removed.repair = ? AND removed.recorded_at = ? "
            "    AND removed.kind = 'node' AND removed.action = 'removed' "
            "    AND removed.node_id = graph_node_owners.node_id "
            "    AND removed.agent_id = graph_node_owners.agent_id"
            ")",
            run,
        )

        # E2: an ownerless edge at a node removed under D1 or D2 now has one
        # common owner. Not at a D3 node: a tie-break proves no ownership, and
        # re-arming its edge would give the longer root a payload it could not
        # read before. Evaluated before the E1 rows go, so an edge whose only
        # owner E1 removes counts as owned and is not handed to another agent.
        await self.execute(
            "INSERT INTO ownership_repair_ledger "
            "(repair, action, kind, rule, source_id, target_id, label, agent_id, "
            "decided_by, recorded_at) "
            "SELECT CAST(? AS TEXT), 'added', 'edge', 'E2', granted.source_id, "
            "granted.target_id, granted.label, granted.agent_id, "
            f"CASE WHEN granted.source_id IN ({proven}) "
            "THEN granted.source_id ELSE granted.target_id END, "
            "CAST(? AS TEXT) "
            "FROM ("
            + _ownerless_edge_owners_sql(
                f"(e.source_id IN ({proven}) OR e.target_id IN ({proven})) "
                f"AND e.source_id NOT IN ({tied}) "
                f"AND e.target_id NOT IN ({tied})"
            )
            + ") granted",
            (OWNERSHIP_4257_REPAIR,) + run + (recorded_at,) + run * 4,
        )
        await self.execute(
            "DELETE FROM graph_edge_owners WHERE EXISTS ("
            "  SELECT 1 FROM ownership_repair_ledger removed "
            "  WHERE removed.repair = ? AND removed.recorded_at = ? "
            "    AND removed.kind = 'edge' AND removed.action = 'removed' "
            "    AND removed.source_id = graph_edge_owners.source_id "
            "    AND removed.target_id = graph_edge_owners.target_id "
            "    AND removed.label = graph_edge_owners.label "
            "    AND removed.agent_id = graph_edge_owners.agent_id"
            ")",
            run,
        )
        await self.execute(
            "INSERT INTO graph_edge_owners (source_id, target_id, label, agent_id) "
            "SELECT added.source_id, added.target_id, added.label, added.agent_id "
            "FROM ownership_repair_ledger added "
            "WHERE added.repair = ? AND added.recorded_at = ? "
            "AND added.kind = 'edge' AND added.action = 'added'",
            run,
        )

        for rule, count in await self.fetchall(
            "SELECT rule, COUNT(*) FROM ownership_repair_ledger "
            "WHERE repair = ? AND recorded_at = ? AND kind = 'edge' "
            "GROUP BY rule",
            run,
        ):
            counts[rule] = int(count)
        unowned = await self.fetchone(
            "SELECT COUNT(DISTINCT removed.node_id) "
            "FROM ownership_repair_ledger removed "
            "WHERE removed.repair = ? AND removed.recorded_at = ? "
            "AND removed.kind = 'node' AND removed.action = 'removed' "
            "AND NOT EXISTS ("
            "  SELECT 1 FROM graph_node_owners remaining "
            "  WHERE remaining.node_id = removed.node_id"
            ")",
            run,
        )
        counts["U"] = int(unowned[0])
        return counts

    async def _migrate_add_column(
        self, table: str, column: str, col_def: str
    ) -> None:
        """Add a column to an existing table if it isn't already present.

        Idempotent across both backends — Postgres uses ``ADD COLUMN IF
        NOT EXISTS``; SQLite checks ``pragma_table_info`` first. Real
        failures (locked DB, disk full, syntactically-bad ``col_def``)
        propagate to the caller; previously they were swallowed at debug
        level, which let dependent index creation crash boot with a
        misleading error (#795).
        """
        if self.backend_type == "postgres":
            await self._backend.execute(
                f"ALTER TABLE {table} ADD COLUMN IF NOT EXISTS {column} {col_def}"
            )
            return

        row = await self._backend.fetch_one(
            f"SELECT COUNT(*) FROM pragma_table_info('{table}') "
            f"WHERE name='{column}'"
        )
        if row and row[0] == 0:
            await self._backend.execute(
                f"ALTER TABLE {table} ADD COLUMN {column} {col_def}"
            )
            logger.info(f"Migrated {table}: added {column} column")

    async def _column_exists(self, table: str, column: str) -> bool:
        """Verify a column exists on a table after a migration ran."""
        if self.backend_type == "postgres":
            # Probe the relation the search path actually resolves — the same
            # one ``ALTER TABLE`` and every unqualified read will hit — rather
            # than a schema guessed by name. Both name-based forms are wrong
            # in opposite directions: an unscoped ``information_schema`` query
            # unions columns from EVERY schema on the path, so a same-named
            # table elsewhere reports columns this one lacks and the migration
            # is skipped as already-applied; scoping to ``current_schema()``
            # names only the FIRST schema on the path, so a table resolving
            # from a later one reports every column missing and the migration
            # never converges. ``to_regclass`` asks the question the ALTER
            # answers. Matches ``PostgresBackend.table_exists`` and the
            # conversation-store column probe.
            row = await self._backend.fetch_one(
                "SELECT COUNT(*) FROM pg_attribute "
                "WHERE attrelid = to_regclass(?) AND attname = ? "
                "AND attnum > 0 AND NOT attisdropped",
                (table, column),
            )
        else:
            row = await self._backend.fetch_one(
                f"SELECT COUNT(*) FROM pragma_table_info('{table}') "
                f"WHERE name='{column}'"
            )
        return bool(row and row[0] > 0)

    async def _column_accepts_null(self, table: str, column: str) -> bool:
        """Whether ``table.column`` still permits NULL.

        Asked of the same relation ``ALTER TABLE`` and every unqualified read
        resolve — ``to_regclass`` on PostgreSQL, ``pragma_table_info`` on SQLite
        — for the reason :meth:`_column_exists` spells out: a name-based
        ``information_schema`` probe answers about whichever same-named table
        the search path happens to union in.

        A column that does not exist reads as ``False``: "this column accepts
        NULL" is a claim about a column, and the absent one is not a nullable
        one. The callers that care create the table when it is missing.
        """
        if self.backend_type == "postgres":
            row = await self._backend.fetch_one(
                "SELECT attnotnull FROM pg_attribute "
                "WHERE attrelid = to_regclass(?) AND attname = ? "
                "AND attnum > 0 AND NOT attisdropped",
                (table, column),
            )
        else:
            row = await self._backend.fetch_one(
                f"SELECT \"notnull\" FROM pragma_table_info('{table}') "
                f"WHERE name='{column}'"
            )
        return bool(row) and not bool(row[0])

    async def _column_has_default(self, table: str, column: str) -> bool:
        """Whether ``table.column`` has a database-side default.

        An absent column returns ``False``. PostgreSQL resolves the same
        search-path relation as unqualified DDL via ``to_regclass``; SQLite
        reports the live default through ``pragma_table_info``.
        """
        if self.backend_type == "postgres":
            row = await self._backend.fetch_one(
                "SELECT atthasdef FROM pg_attribute "
                "WHERE attrelid = to_regclass(?) AND attname = ? "
                "AND attnum > 0 AND NOT attisdropped",
                (table, column),
            )
            return bool(row and row[0])
        row = await self._backend.fetch_one(
            f"SELECT dflt_value FROM pragma_table_info('{table}') "
            f"WHERE name='{column}'"
        )
        return bool(row and row[0] is not None)

    # ─────────────────────────────────────────────────────────────────
    # Query methods - delegate to backend
    # ─────────────────────────────────────────────────────────────────
    
    async def execute(self, sql: str, params: tuple = ()) -> int:
        """Execute a write query. Returns rows affected."""
        return await self._backend.execute(sql, params)
    
    async def execute_commit(self, sql: str, params: tuple = ()) -> int:
        """Execute a write query (commit is automatic). Returns rows affected."""
        # Backend handles commits automatically, this is for API compatibility
        return await self._backend.execute(sql, params)
    
    async def execute_many(self, sql: str, params_list: List[tuple]) -> int:
        """Execute query with multiple parameter sets."""
        return await self._backend.execute_many(sql, params_list)

    async def execute_script(self, script: str) -> None:
        """Execute a multi-statement SQL script (table creation, migrations).

        Pass-through to the underlying DatabaseBackend. Feature stores
        resolved via :func:`resolve_feature_database` get an AsyncDatabase
        (not the raw backend) and rely on this method for CREATE TABLE
        IF NOT EXISTS blocks. Without it, every feature with a schema
        bootstrap (e.g. kestrel-feature-healthcare's FhirResourceStore)
        raises AttributeError at agent init and the whole agent fails to
        load.
        """
        await self._backend.execute_script(script)
    
    async def fetchone(self, sql: str, params: tuple = ()) -> Optional[Tuple[Any, ...]]:
        """Fetch a single row."""
        return await self._backend.fetch_one(sql, params)

    async def fetchone_diagnostic(
        self, sql: str, params: tuple = ()
    ) -> Optional[Tuple[Any, ...]]:
        """Fetch committed state without waiting on SQLite cleanup."""
        fetch = getattr(self._backend, "fetch_one_diagnostic", None)
        if fetch is None:
            fetch = self._backend.fetch_one
        return await fetch(sql, params)
    
    async def fetchall(self, sql: str, params: tuple = ()) -> List[Tuple[Any, ...]]:
        """Fetch all rows."""
        return await self._backend.fetch_all(sql, params)

    async def fetchall_diagnostic(
        self, sql: str, params: tuple = ()
    ) -> List[Tuple[Any, ...]]:
        """Fetch committed rows without waiting on SQLite cleanup."""
        fetch = getattr(self._backend, "fetch_all_diagnostic", None)
        if fetch is None:
            fetch = self._backend.fetch_all
        return await fetch(sql, params)
    
    async def fetchval(self, sql: str, params: tuple = ()) -> Optional[Any]:
        """Fetch a single value."""
        return await self._backend.fetch_val(sql, params)
    
    @asynccontextmanager
    async def transaction(self, *, immediate: bool = False, savepoint: bool = False):
        """Transaction context manager with automatic rollback on error.

        ``immediate`` asks SQLite for its writer slot at ``BEGIN`` instead of on
        the first write. Pass it for a read-then-write unit: a deferred
        transaction that has already read cannot upgrade, so a second writer
        fails outright rather than waiting its turn. It is ignored on backends
        whose transactions do not have the deferred/immediate distinction —
        PostgreSQL serializes such a unit with a row lock instead (see
        ``ConversationSessionProjection._claim``).
        """
        options = {}
        if self.backend_type == "sqlite":
            if immediate:
                # Older adapters supported only immediate; never send a new
                # false-valued keyword to an unchanged transaction contract.
                import inspect
                if "immediate" not in inspect.signature(self._backend.transaction).parameters:
                    raise NotImplementedError("Backend does not support immediate transactions")
                options["immediate"] = True
        if savepoint:
            if (
                not self.isolates_nested_savepoints
                and self.owns_open_transaction is not False
            ):
                # Unknown optional SDK custody cannot prove a top-level
                # rollback boundary, regardless of the adapter's type name.
                raise NotImplementedError("Backend does not support isolated nested transactions with unknown or active caller custody")
            if "savepoint" in getattr(self._backend, "transaction_options", ()):
                options["savepoint"] = True
            # An intrinsic savepoint contract needs no extension keyword
            # (e.g. the native PostgreSQL adapter).
        async with self._backend.transaction(**options):
            yield
    
    async def table_exists(self, table_name: str) -> bool:
        """Check if a table exists."""
        return await self._backend.table_exists(table_name)

    async def column_exists(self, table_name: str, column_name: str) -> bool:
        """Check whether a column exists using backend-safe catalog lookup."""
        return await self._column_exists(table_name, column_name)

    async def column_accepts_null(self, table_name: str, column_name: str) -> bool:
        """Check whether an existing column accepts NULL.

        Returns ``False`` when the column is absent. Callers that must
        distinguish an absent column from a NOT NULL column must first call
        :meth:`column_exists`.
        """
        return await self._column_accepts_null(table_name, column_name)

    async def column_has_default(self, table_name: str, column_name: str) -> bool:
        """Check whether an existing column has a database-side default.

        Returns ``False`` when the column is absent.
        """
        return await self._column_has_default(table_name, column_name)

    async def table_exists_diagnostic(self, table_name: str) -> bool:
        """Check schema state without waiting on SQLite cleanup."""
        check = getattr(self._backend, "table_exists_diagnostic", None)
        if check is None:
            check = self._backend.table_exists
        return await check(table_name)
    
    async def commit(self) -> None:
        """Commit transaction (no-op, commits are automatic in new backend)."""
        # Backend handles commits automatically per-query outside transactions
        pass
    
    async def dispose_cached_sqla_factory(self) -> None:
        """Dispose the optional cached SQLAlchemy engine.

        The SQLAlchemy engine is an independent resource from the primary
        :class:`DatabaseBackend` connection.  Keep this phase separately
        callable so shutdown orchestration can bound engine disposal without
        stealing the primary SQLite connection's worker-drain reservation.
        Clearing the cache *before* the await makes a timed-out or abandoned
        disposal a one-shot attempt: a later backend close must not repeat the
        same unbounded pre-close work and starve the primary connection.  The
        separate retirement owner remains reachable through cancellation
        and hard ``GeneratorExit`` abandonment without making the closing
        factory look active or reusable.
        """
        # If the SQLA helper ever cached a session factory on us
        # (``kestrel_sovereign.storage.sqla.make_session_factory``),
        # dispose its engine first so the underlying connection pool
        # is released cleanly before the AsyncDatabase backend
        # shuts down. The cache is best-effort and may be absent in
        # tests / fresh DBs — guard with ``getattr``.
        sqla_factory = getattr(self, "_sovereign_sqla_factory", None)
        self._sovereign_sqla_factory = None
        if sqla_factory is not None:
            self._sovereign_sqla_retirement_owner = sqla_factory
            # The caller owns the ordering between this independent engine and
            # the primary backend.  Do not turn a failed engine close into a
            # false success here: ``close()`` still gives the primary backend
            # its close chance before reporting this failure, and whole-agent
            # shutdown records it as degraded after that same primary close.
            await sqla_factory.close()
            if not sqla_factory.retirement_pending:
                sqla_factory.finalize_retirement()
                self._sovereign_sqla_retirement_owner = None

    async def finalize_retired_sqla_factory(self) -> None:
        """Finalize and detach a prior SQLAlchemy retirement owner."""
        owner = getattr(self, "_sovereign_sqla_retirement_owner", None)
        if owner is None:
            return
        if owner.retirement_pending:
            raise ConnectionError(
                "SQLAlchemy engine or connection retirement is still pending; "
                "the database lifecycle owner cannot be detached"
            )
        # ``SovereignSqlaSessionFactory.close`` is deliberately one-shot.  A
        # completed disposal error was already surfaced to the close caller;
        # retrying the same failed task cannot improve cleanup.  Once engine
        # disposal and every tracked connection retirement have settled,
        # permanent factory admission fencing makes detaching safe.
        try:
            owner.finalize_retirement()
        finally:
            # A settled failure is surfaced exactly once, but no longer owns a
            # live resource.  Detaching here lets a later initialize proceed
            # only after the caller has observed that failure.
            if (
                self._sovereign_sqla_retirement_owner is owner
                and not owner.retirement_pending
            ):
                self._sovereign_sqla_retirement_owner = None

    @property
    def connection_retirement_pending(self) -> bool:
        """Whether this database still owns any retiring connection resource."""
        backend_pending = getattr(
            self._backend, "connection_retirement_pending", False
        )
        factories = (
            getattr(self, "_sovereign_sqla_factory", None),
            getattr(self, "_sovereign_sqla_retirement_owner", None),
        )
        factory_pending = any(
            getattr(factory, "retirement_pending", False)
            is True
            for factory in factories
        )
        return backend_pending is True or factory_pending

    def _retiring_connection_owners(self) -> list[Any]:
        """The backend and SQLAlchemy factories still reporting a retirement."""
        owners: list[Any] = []
        if getattr(self._backend, "connection_retirement_pending", False) is True:
            owners.append(self._backend)
        for factory in (
            getattr(self, "_sovereign_sqla_factory", None),
            getattr(self, "_sovereign_sqla_retirement_owner", None),
        ):
            if (
                getattr(factory, "retirement_pending", False) is True
                and all(factory is not known for known in owners)
            ):
                owners.append(factory)
        return owners

    @staticmethod
    def _connection_owner_failed(owner: Any) -> bool:
        failed = getattr(owner, "connection_retirement_failed", None)
        if failed is None:
            failed = getattr(owner, "retirement_failed", None)
        # An owner that cannot say its retirement can still complete is never
        # waited on forever: it reads as failed (fail closed, #4328).
        return failed is not False

    @property
    def connection_retirement_failed(self) -> bool:
        """Whether a retirement is pending that nothing left can complete (#4328).

        True when every owner still reporting a retiring connection (the
        backend, the cached SQLAlchemy engine) reports that its retirement
        failed: a close whose native retirement was never confirmed, with no
        worker or task left that could confirm it. It never reads retired.
        """
        owners = self._retiring_connection_owners()
        return bool(owners) and all(
            self._connection_owner_failed(owner) for owner in owners
        )

    async def wait_for_connection_retirement(self) -> None:
        """Return once ``connection_retirement_pending`` reads False, or once
        ``connection_retirement_failed`` reads True (#4328).

        It waits on whichever owner still reports a retiring connection: the
        backend's closes (a worker still in its native close, or a close
        still running after its worker exited) and the cached SQLAlchemy
        engine, including when the engine is the only thing retiring. It
        never raises a close's outcome; those stay with their own owners.
        """
        while True:
            owners = [
                owner for owner in self._retiring_connection_owners()
                if not self._connection_owner_failed(owner)
            ]
            if not owners:
                return
            owner = owners[0]
            if owner is self._backend:
                await owner.wait_for_connection_retirement()
            else:
                await owner.wait_for_retirement()

    @property
    def cancellation_cleanup_pending(self) -> bool:
        """Whether work a cancelled caller abandoned may still be running.

        Only SQLite's aiosqlite worker can outlive the cancelled await that
        queued it; other backends report False (#2978).
        """
        pending = getattr(self._backend, "cancellation_cleanup_pending", False)
        return pending is True

    async def await_cancellation_cleanup(self) -> str:
        """Wait, within the backend's own bound, for abandoned work to finish.

        See :meth:`SQLiteBackend.await_cancellation_cleanup`. A backend with
        no such work reports it finished.
        """
        wait = getattr(self._backend, "await_cancellation_cleanup", None)
        if wait is None:
            return CANCELLATION_CLEANUP_FINISHED
        return await wait()

    def quarantine_cancellation_cleanup(self) -> bool:
        """Fail later operations closed until abandoned work has finished."""
        quarantine = getattr(
            self._backend, "quarantine_cancellation_cleanup", None
        )
        return quarantine() is True if quarantine is not None else False

    def add_cancellation_cleanup_callback(
        self, callback: Callable[[str], None]
    ) -> bool:
        """Call ``callback(outcome)`` once pending abandoned work settles."""
        add = getattr(self._backend, "add_cancellation_cleanup_callback", None)
        return add(callback) is True if add is not None else False

    @property
    def minimum_sqla_factory_close_timeout_s(self) -> float:
        """Return the cached SQLAlchemy factory's optional close reservation."""
        factory = getattr(self, "_sovereign_sqla_factory", None) or getattr(
            self, "_sovereign_sqla_retirement_owner", None
        )
        value = getattr(factory, "minimum_close_timeout_s", 0.0)
        return value if isinstance(value, (int, float)) and value > 0 else 0.0

    @property
    def minimum_potential_sqla_factory_close_timeout_s(self) -> float:
        """Return the reservation needed if a SQLite factory is created later.

        Features may first use vector storage during their own shutdown and
        create the cached factory after the agent has already composed its
        durable-tail budget.  A file-backed SQLite factory needs one
        aiosqlite worker-shutdown window, but it has no cancelled-write drain
        and therefore does not need the primary backend's two-phase budget.
        Expose that potential lifecycle requirement even while no factory is
        cached yet. Other backends retain their zero-reservation behavior.
        """
        cached = self.minimum_sqla_factory_close_timeout_s
        if cached > 0.0:
            return cached
        if self.backend_type != "sqlite":
            return 0.0
        return _minimum_close_timeout_s()

    async def close(self) -> None:
        """Close the SQLAlchemy factory and primary backend connection.

        A cancellation during optional SQLAlchemy disposal must not skip the
        primary backend close.  SQLAlchemy engine retirement stays owned for
        every dialect; SQLite additionally owns an aiosqlite worker whose
        shutdown has to run before the caller tears down its event loop.
        Propagate cancellation only after those owned lifecycles have had their
        chance to complete.
        """
        from kestrel_sovereign._async_ownership import (
            await_owned_operation,
        )
        from kestrel_sovereign.execution_custody import bind_execution_cleanup
        errors = []
        # Independent resource retirement must finish even if an earlier owner
        # reports grouped control or the caller is cancelled during a join.
        for index, operation in enumerate((self.dispose_cached_sqla_factory, self._backend.close)):
            with bind_execution_cleanup(self):
                outcome = await await_owned_operation(
                    operation(), retirement_resource=self, retain_originals=True,
                    cancel_on_caller_cancellation=index == 0,
                )
            errors.extend((outcome.error, outcome.cancellation))
        self._initialized = False

        retirement_owner = getattr(
            self, "_sovereign_sqla_retirement_owner", None
        )
        if retirement_owner is not None:
            if retirement_owner.retirement_pending:
                # Reported beside any other close error too: a primary close
                # overrun, say, is about another resource and must not hide
                # this one (#4000). A caller's own withdrawal, alone, stays
                # its outcome: this error would otherwise be selected in its
                # place, and a cancelled close would end in ConnectionError.
                if not _only_caller_withdrawal(errors):
                    errors.append(ConnectionError(
                        "SQLAlchemy engine or connection retirement is still "
                        "pending after the primary database connection closed"
                    ))
            else:
                # This finalizer has no suspension and native retirement has
                # already settled. Harvest its reporting inline, never in an
                # unreturned Task that could consume unseen terminal evidence.
                try:
                    await self.finalize_retired_sqla_factory()
                except BaseException as error:
                    errors.append(error)
        terminal = execution_terminal_error(*errors, retain_originals=True, isolate_control_originals=True)
        if terminal is not None:
            raise terminal

        logger.debug("Database connection closed")
    
    async def __aenter__(self):
        if not self._initialized:
            await self._init_schema()
            self._initialized = True
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        await self.close()
