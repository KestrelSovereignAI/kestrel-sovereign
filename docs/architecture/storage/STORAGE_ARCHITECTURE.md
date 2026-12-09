---
type: Architecture Spec
title: Kestrel Storage Architecture
description: '**Status:** Active implementation snapshot **Last updated:** 2026-05-31'
resource: /docs/architecture/storage/STORAGE_ARCHITECTURE.md
tags:
- docs
- architecture
- architecture-spec
timestamp: '2026-07-26T00:00:00Z'
status: active
owner: architecture
canonical: true
generated: false
privacy: public
---

# Kestrel Storage Architecture

**Status:** Active implementation snapshot
**Last updated:** 2026-10-10

This document describes the storage stack that is in the current repository.
Older versions of this page described a pre-async, pre-SQLAlchemy migration plan;
that plan is no longer the source of truth.

> **Semantic knowledge boundary:** The current graph, RAG, saved-item, memory,
> and vector surfaces described here are implementation storage surfaces; they
> are not competing semantic truth stores. The design-of-record for the planned
> canonical assertion layer, standards profiles, lifecycle, privacy, and
> migration boundary is [Semantic Knowledge Architecture](SEMANTIC_KNOWLEDGE_ARCHITECTURE.md).
> Nothing in this page claims that its current tables already implement that
> layer.

## Current Shape

Kestrel storage has three layers:

1. `AsyncStorage` is the high-level facade used by agents. It composes file,
   conversation, graph, and RAG stores.
2. `AsyncDatabase` owns schema initialization, backend-agnostic SQL execution,
   and idempotent startup migrations.
3. SQLAlchemy mappings and vector backends provide typed vector search for
   tables that need kNN retrieval.

The default local backend is SQLite. PostgreSQL is supported through the async
backend layer by setting `KESTREL_DB_BACKEND=postgres` and a PostgreSQL DSN
through `KESTREL_DATABASE_URL` or explicit configuration.

**PostgreSQL 16 is the floor** (#2988). The `conversation_history.session_id`
backfill (#2958) has to *skip* metadata it cannot cast rather than raise on it:
a raise inside a startup migration rolls back the whole migration, and because
the schema is the marker, the next boot retries from the same row and fails
identically. The guard that makes skipping possible is
`pg_input_is_valid(metadata, 'jsonb')` — 16+, and it answers "would this cast
succeed?" without performing the cast.

Nothing weaker works, because the documents `jsonb` rejects cannot be
enumerated from outside the parser. `IS JSON OBJECT` (also 16+) returns *true*
for both a NUL escape and a lone surrogate, and `::jsonb` then raises on each —
measured on 16.14. `IS JSON OBJECT` is still in the statement, for the
different job of proving the document is an object before `json_object_keys` is
asked about it.

On PostgreSQL 15 the backfill fails during schema initialization rather than
degrading quietly. CI and the devcontainer pin `pgvector/pgvector:pg16`.

## Backend Layer

`AsyncDatabase` wraps a `DatabaseBackend`:

| Backend | Implementation | Notes |
|---|---|---|
| SQLite | `storage/db/sqlite.py` | Local default; file-backed; vector search uses Python cosine fallback today. |
| PostgreSQL | `storage/db/postgres.py` | Cloud/server-capable; vector search uses pgvector where the table has a vector column and HNSW index. |

Application code writes SQLite-style `?` placeholders. The backend layer
normalizes SQL for PostgreSQL where needed.

### Hosted execution custody

`kestrel_sovereign.execution_custody` carries a host-authored immutable
companion/DID/owner/runtime-generation binding. The host implements
`ExecutionFence.require_work()` for synchronous admission checks and
`lock_and_validate(connection)` for validation on the native mutation's actual
PostgreSQL connection. Validators lock authority rows before graph/file rows,
retain those locks through commit, and must not begin or commit a transaction.
They do not derive authority from telemetry, trace IDs or tool arguments.

Pass the original `ExecutionCustody` to `KestrelAgent(execution_custody=...)` or
`PostgresBackend.from_pool(..., execution_custody=...)`. It is retained on the
runtime/backend and combined with ambient admissions, so background tasks and
foreign turn executors cannot silently become unfenced. Explicit transaction
membership is fixed at entry; introducing a new admission inside it is refused
before SQL. Copied children retain irrevocable denial after retirement.

Native `advisory_locks(..., on_loss=...)` yields an `AdvisoryLease` for the exact
physical session. Physical loss is observed during acquisition and ownership;
normal release retires the handle without a loss notification. The scheduler
uses this capability, its existing claim CAS, and captured host generation for
renewal and effect admission. Replacement locks never repair old admissions.
No invocation-long transaction or additional authority pool is introduced.

Custody-bound SQLite bootstrap and SQLAlchemy execution are refused, including
cached sessions/connections. Rollback and close remain available. Hosted stream
cleanup cannot dispatch cognition/tools or perform general storage writes. The
native Stop store may settle only an existing exact generation/owner identity
through its fixed terminal CAS on the same bounded operational pool. Completed
effects whose ordinary checkpoint cannot be made durable remain in Stop's
unresolved ledger, not a clean completion. This cannot recall an external
effect already submitted before authority was lost.

`execution_commit_outcome(error)` distinguishes successful commit followed by
denial (`committed`) from lost commit acknowledgement (`unknown`), including
legacy storage exception wrapping. Reanchor reports reconciliation required
and enters SafeMode; neither outcome is described as rollback or safe to retry.
Single-query, batch and script checkouts retain commit state through pool reset
and release. Such uncertainty irreversibly denies further work in the original
admission even if a legacy caller catches its error; only trusted reconciliation
and a new admission can reopen work. Invocation, scheduler source/dispatcher,
tool and transport boundaries preserve this evidence, and joined parallel
children cannot discard it in favor of an ordinary sibling error.
Successful native COMMIT and reset are different from unresolved acknowledgement
or retirement: an observer cancellation can carry their exact owned receipt
without fencing healthy scopes. A local denial still permanently denies its
original scope. Pending reset, actual ACK/reset failure, physical debt and
unscoped control never use this settled-local classification. Only native
epilogues are joined this way; transaction bodies remain cancellable. See
[`EXECUTION_CUSTODY.md`](../../development/EXECUTION_CUSTODY.md) for receipt and
scope-provenance details.
This is an opt-in native contract, not evidence that a downstream host has
installed it or passed live rollout acceptance.

### SQLite close budget

Close observes a retained rollback drain's completion separately from its
terminal error. A drain's cancellation is not cancellation of the close caller;
real caller cancellation (including a request pending before close starts) is
delivered only after drain and native connection retirement. Original control
errors and failed native closers remain failures, not successful shutdown.

Every aiosqlite connection Kestrel opens is closed under one budget, which
covers aiosqlite's `close()` and then the exit of the connection's worker
thread. `KESTREL_AIOSQLITE_WORKER_SHUTDOWN_TIMEOUT_S` sets it:

- **What it bounds.** SQLite's own close runs inside the window. When the last
  connection to a WAL database closes, SQLite checkpoints the whole `-wal`
  into the main file, fsyncs it and deletes the `-wal`. The budget therefore
  bounds that disk I/O as well as the thread exit. One 10 ms poll interval is
  added to it, so errors name `1.01s`.
- **Default:** `1.0` seconds. Values below `0.01` are raised to `0.01`.
- **Read once, at import** of `kestrel_sovereign/storage/db/sqlite.py`. Set it
  in the environment before the process starts; changing it afterwards has no
  effect.
- **It also sizes the shutdown reservation.** SQLite storage advertises the
  budget as `minimum_close_timeout_s`, and whole-agent shutdown reserves that
  much of its own budget for the storage close (`_resolve_shutdown_budget` in
  `kestrel_sovereign/kestrel_agent.py`). A larger value leaves less time for
  the shutdown steps before it, and takes the whole shutdown budget once it
  exceeds it.

A close that overruns the budget raises `ConnectionError` and logs the same
message once at WARNING, with what the close had to do (#3460):

```text
SQLite connection close did not complete within 1.01s (elapsed=1.012s budget=1.01s retire_wait=0.000s checkpoint>=1.011s close=not-started queued_wait=0.001s past_deadline=0.002s database=kestrel_prime.db journal_mode=wal wal_bytes=2525592 wal_pages=613)
```

- `elapsed` is measured from the start of the close; `budget` is the
  configured budget.
- The next five fields say where `elapsed` went (#4000). `retire_wait` is
  the time the backend's close waited for a cancelled write's drain before
  closing the connection; nothing else is counted there. `checkpoint` is
  the worker's native close, timed on the worker: for the last connection to
  a WAL database, SQLite runs the final checkpoint inside it. `close` is the
  time after the native close returned, for the worker's exit and the
  close's acknowledgement. `queued_wait` runs from starting this
  connection's close until the worker began the native close, so a worker
  still running an earlier statement shows there.
- `queued_wait=not-queued` means this close did not start the native close
  itself: it joined a close task started elsewhere, either a close of the
  same connection that an earlier caller left retained or one its own caller
  supplied (as the SQLAlchemy factory does when it retires its drivers).
  That task's time before this close began is then in `checkpoint` and
  `close`, not in `retire_wait`.
- A phase still running is written `>=` its time so far, and one not reached
  `not-started`. For a connection whose native close is not timed (one
  another opener created), `checkpoint`, `close` and `queued_wait` are all
  `unknown`, except that a close that joined another's task still writes
  `queued_wait=not-queued`.
- `past_deadline` is how long after the close's deadline the overrun was
  seen. Above zero, the event loop ran nothing when the deadline fell, or a
  wait before it did not stop at the deadline.
- `database` is the file's basename only, never its path.
- `journal_mode` is what SQLite reported when the backend set it at connect.
  It is `unknown` where the opener does not set it: cold reads, backup
  targets and SQLAlchemy engines.
- `wal_bytes` is the size of the `-wal`, from a `stat` taken before the close
  began. `wal_pages` counts the frames that size holds, one page each, using
  the page size the backend read at connect; it is `unknown` where the opener
  has no page size, on the same three paths. Both are `unknown` if the `stat`
  failed, and `absent` when there is no `-wal`. They are omitted for a
  database known not to be in WAL mode. The `-wal` is never opened: every
  close takes this reading, and on ext4 a read can update the file's access
  time, which can wait on the filesystem journal during the very fsync stalls
  this reports on.

A worker that outlives the window reports the same fields after
`SQLite worker did not terminate`.

Either overrun raises `SQLiteCloseOverrunError`, a `ConnectionError`, and the
backend keeps the close until its worker exits. The backend's close then also
reports `SQLite connection worker did not retire by its close deadline; its
retirement is unconfirmed` (`SQLiteWorkerNotRetiredError`, a
`ConnectionError`), and `connect` refuses with the same error until that
retirement is confirmed. It is a result: nothing waits on the retirement
there. An `AsyncDatabase` close whose cached SQLAlchemy engine has not retired
reports that beside any other close error, an overrun included (#4000). It
never replaces a caller's own cancellation: a close whose only outcome is
that withdrawal still ends in `CancelledError`, as before.

An overrun is only an overrun report (`is_close_overrun_report`) when it
carries no control or COMMIT-outcome evidence and its explicit causes carry
nothing but its own report. That is:

- its own deadline, meaning the `TimeoutError` its timer raised and that
  timer's cancellation, both marked where the timer fired. Any other timeout
  or cancellation it carries, such as a drain's or an I/O `ETIMEDOUT`, is a
  failure;
- `SQLiteWorkerNotRetiredError`;
- an `interrupt()` that failed with `Cannot operate on a closed database`.
  For a connection that times its native close, this counts only once that
  close is recorded as started. Connections opened here, snapshot reads'
  included, are timed. An untimed connection, such as a SQLAlchemy engine's
  aiosqlite connection, cannot show where its close was, and its interrupt
  is accepted as before.

An exception group only carries its members, and each member is judged on
its own. An overrun that carries any other failure is that failure too, and
is raised (#4000).

In agent shutdown, a storage close that overruns while the bounded shutdown
tail's `storage-close` step still watches it leaves the durable cleanup
degraded, and the agent records that result: every later shutdown of the same
agent returns and reports it (`durable cleanup was DEGRADED`). A caller whose
own deadline fell during the close receives its cancellation; it is not kept,
so no later shutdown or lifespan teardown raises it (#4000). That holds when a
tail step's admission was refused as well: the refusal is raised to that
caller together with its withdrawal, and its teardown does not then wait for
the close it withdrew from.

The tail may instead stop watching the close before it ends: its step guard
runs out, or the caller's deadline, by default the durable tail's own, leaves
it no time. The close is
then retained, and every later shutdown or completion join that sees it end
classifies it the same way, concurrent ones included. It is recorded as
degraded, as above, when it ended in an overrun report and its task was never
asked to cancel, whether or not the worker the close left running has retired
yet (#4328): the first observer may come before that worker exits or after.
A retained close that failed, carries control evidence, or whose task was
asked to cancel is raised. Each classification is logged with the overrun's
cause chain.

A shutdown that completes DEGRADED can therefore leave a worker still in its
native close. Nothing that cannot be undone is released for that agent until
it has exited (#4328). Every such release goes through one function,
`AgentResourceReleases.release_agent_resources`
(`kestrel_sovereign.multi_agent.agent_release`):

- the refund of the agent's delegated budget, then the pruning of its mandate
  and parent edge;
- the removal of its runtime namespace, by any of the three offboarding paths;
- the end of its quarantine reservation, which lets the same name be admitted
  again and its databases reopen;
- a new host lifespan.

The owner of those releases, the agent manager (or, in the standalone
topology, the server), retains a `StorageRetirementHandle` when it starts the
agent's shutdown, before anything is admitted. The handle holds the agent's
primary database and the shutdown, never the agent, and reads one of three
states live (`StorageRetirementState`):

- `RETIRING`: the shutdown is still running, or the database reports a
  connection retirement that can still end. Anything the database cannot
  answer reads as retiring (fail closed).
- `NOT_RETIRING`: nothing is retiring. That includes a shutdown that ended
  without ever starting the storage close; such a release is admitted at
  once rather than waiting forever.
- `FAILED`: the database reports a retirement that nothing left can
  complete (`connection_retirement_failed`): a retained close whose worker
  exited and whose close and retirement tasks finished, with the native
  connection's retirement never confirmed.

While the handle is retiring, the function registers the release on the
handle and returns `AgentReleaseDeferred`. That is not a failure: removal
returns, a spawn rollback does not retry, and a fleet shutdown logs itself
incomplete and returns. The name stays reserved, and a retried DELETE gets a
409. One runner per agent awaits the handle and then runs the whole
registered release once. It waits on the database's own close, retirement and
SQLAlchemy disposal tasks, including a close still running after its worker
exited, and an engine that is the only thing retiring. Nothing polls for it.

A refund admitted at once is an ordinary release that the terminal drain
joins, and a drain that has sealed admission refuses a new one. A spawn
rollback's refund is the exception: the rollback owns and joins it, and the
drain joins the rollback, so it is admitted while sealed and its failure
reaches the rollback alone, leaving no unsafe ordinary-release record.

A handle that reads `FAILED` releases nothing, and nothing waits on it. The
release stays registered (`AgentReleaseDeferred` with `held` set), the name
stays reserved, and one `StorageRetirementFailed` is recorded for the agent.
`/health/detailed` names it under the `agent_resource_releases` check, and an
operator releases it with the sovereign-only
`POST /api/host/releases/failed-storage/{name}` (body: a `reason`), which
calls `AgentManager.release_after_failed_storage_retirement` and runs the
registered release once. Health and the host release routes ask one function,
`host_release_manager`, which manager they mean: a fleet's, or on a
standalone server the manager the root's Spawn feature owns for its spawn
tree (kept by the feature while the root serves, and retained once a
soft-disable or the root's shutdown stopped the tree). A standalone
`/health/detailed` adds that manager's `agent_resource_releases` check to the
root's own result. The route answers only while a lifespan is serving: a
manager kept after its lifespan ended (below) is released by an embedding
host calling that method itself, or by ending the process.

A deferred refund is also a durable obligation in the host's
`agent_data/.kestrel-delegated-obligations.json`, written when it is deferred,
so a crash leaves the debt visible. It is `open`, with no amount and no
reason: the release's own deferral is not a settlement deferral reason. The
release is registered, with its runner armed, before that record is written,
so a write that fails is raised without leaving the release with nothing to
run it. A record a crash leaves while its refund is deferred has no amount and
is never settled by core: an operator resolves it by hand. Once no live
release owns it, `/health/detailed` lists it under
`stranded_deferred_obligations`, read from the same obligation report, and the
check fails, so it never reads as a deferral that resolves itself. Settling and resolving are
described under "Budget Delegation" in
`docs/architecture/core/AGENT_ECOSYSTEM.md`.

The server keeps a fleet's agent manager, a standalone root's spawn manager,
or the standalone handle, until then, and refuses a new lifespan meanwhile. A
failure a deferred release left behind is surfaced in that refusal:
`Exception`s are grouped into it, and any other `BaseException` (a
`CancelledError`) propagates as itself. Such a failure is not a record of its
own. It is kept only while the one record that owns it is outstanding, and
`/health/detailed` lists it under `deferred_release_failures` with that
record, failing the check:

- a refund failure, by its unsafe ordinary-release record
  (`unsafe_removal_budget_release:<id>`, cleared by
  `AgentManager.acknowledge_unsafe_removal_budget_release_failure`);
- a runtime removal failure, by its unsafe quarantined cleanup record
  (`unsafe_quarantined_shutdown:<id>`, cleared by
  `AgentManager.acknowledge_unsafe_quarantined_shutdown_failure`);
- a failed storage close (`failed_storage_close:<name>`), by the operator's
  release above.

Acknowledging that record lets go of the failure, so a manager kept for it is
let go at the next lifespan start rather than kept for good. A record evicted
to keep its bound stays outstanding until the matching aggregate eviction
acknowledgement. A refund held for an operator (`DelegatedRefundHeld`) is not
kept this way: its durable obligation in `operator_conflict_hold` owns it,
outlives the manager, and is resolved through the obligation route.
`kestrel shell` and `python -m kestrel_sovereign.main` print that the agent's
storage is not yet
released and exit; the process waits on the worker before it ends. A
storage close run by the dispatcher-fenced continuation is not covered: its
join retries the continuation once, and while the worker is still in its
native close that retry fails too. The join then raises
`DurableShutdownContinuationError`, a `RuntimeError`, from the retry's own
failure (#4322).

A file-backed snapshot read (one made while another task holds the write
transaction) has its rows before its connection closes. If that close
overruns and the read itself succeeded, the read returns its rows and logs a
second WARNING. It does not raise a `QueryError` (#3782). The read still
fails when the read itself failed, when the overrun is not only an overrun
report (it carries control evidence or another failure), or when the reading
task was cancelled during the close.

## SQLAlchemy Layer

SQLAlchemy is used for typed ORM views and vector search, not as a wholesale
replacement for the raw `AsyncDatabase` facade. `make_session_factory(db)`
constructs a SQLAlchemy async engine pointed at the same SQLite file or
PostgreSQL DSN and caches it on the `AsyncDatabase` for the app lifetime.

The current SQLAlchemy-mapped vector tables are:

| Table | Mapping | Vector column | Status |
|---|---|---|---|
| `saved_items` | `storage/sqla/saved_item.py` | `embedding_vec` | Active vector backend path; the only embedding column writers use (#3411). |
| `document_chunks` | `storage/sqla/document_chunk.py` | `embedding_vec` | Active RAG vector backend path; the only embedding column writers use (#3411). |
| `conversation_history` | `storage/sqla/conversation_message.py` | `embedding_vec` | Storage/schema groundwork landed; `MemoryRetriever` still uses keyword/concept overlap in the current tree. |

`embedding_vec` is the canonical vector column. Nothing writes the legacy
`embedding` column on `saved_items` and `document_chunks` any more, and a
startup migration drops it once no row depends on it (#2684, #3411). The
former legacy readers and writers, the `embedding_vec` verify/backfill helper,
and the retirement gate are described in
[Legacy Embedding Column Inventory](EMBEDDING_COLUMN_RETIREMENT.md).

## Vector Search

The vector backend factory dispatches by SQLAlchemy dialect:

| Dialect | Backend | Behavior |
|---|---|---|
| PostgreSQL | `PgVectorBackend` | Uses pgvector `<=>` and HNSW indexes. |
| SQLite / other | `PurePythonBackend` | Reads embeddings through SQLAlchemy and computes cosine in Python. |

`SqliteVecBackend` is still a future extension point. Do not document sqlite-vec
as shipped until the backend exists in `storage/vector/`.

## Embedding Generation

Embedding storage and vector search are separate from embedding generation.
Saved-items and RAG now resolve embeddings through the active agent-scoped LLM
provider route when that route advertises embedding support:

- OpenAI defaults to `text-embedding-3-small` at 1536 dimensions.
- Google/Gemini and Vertex default to `text-embedding-004` at 768 dimensions.
- Ollama defaults to `nomic-embed-text` at 768 dimensions.
- Anthropic advertises no embedding API. OpenRouter is disabled by default and
  advertises embeddings only for a route with an explicit `embedding_model`
  and `embedding_dim`; otherwise storage falls back to text/BM25/LIKE search.

The provider adapter boundary is a common Python shape, not a common semantic
space: `Optional[list[float]]` for one embedding and one batch result slot per
input text. Switching embedding models or providers can change both vector
dimension and ranking behavior, so existing rows need re-embedding or matching
vector columns before mixed-model semantic search should be trusted.

## Startup Migrations

`AsyncDatabase._init_schema()` runs the core schema and then idempotent
migrations from `storage/sqla/migrations.py`:

- `saved_items.embedding_vec`
- `document_chunks.embedding_vec`
- `conversation_history.embedding_vec`
- `conversation_history.rendered_content`
- `conversation_history.deleted_at`
- `conversation_history.session_id`

On PostgreSQL, vector migrations create the `vector` extension where needed and
add HNSW indexes. On SQLite, vector columns are `BLOB`s and use the pure-Python
backend.

Failures in vector migrations are non-fatal for startup. The affected feature
falls back to the legacy search path and logs the failure for the next boot.

### The derived `session_id` column

`conversation_history.session_id` is a **derived duplicate** of
`metadata.session_id`, added so sessions can be indexed (#2958). Metadata stays
authoritative; the column exists to be queried. Its one invariant is:

> The column may be NULL where session grouping is canonical.
> It may never disagree.

Which values may be copied into it is decided in exactly one place —
`storage/session_id_column.py` — and compiled into three renderings that have to
agree: Python for the write paths, SQLite and PostgreSQL for the two halves of
the legacy backfill. The rule is deliberately narrower than the grouper's, so
anything the three readers would spell differently (a non-string JSON value, a
non-ASCII identifier, a NUL, an id too long for a B-tree entry, or a
`session_id` key that appears twice in one document) lands as NULL rather than
as a value one backend agrees with and another does not.

After insertion, `update_message_metadata` is the one door that can rewrite
`metadata.session_id`, so it moves the column in the same statement. The column
follows the metadata down to NULL wherever the JSON merge cannot speak for the
whole document — and both engines have a shape where they decline to merge
while still reporting success. A metadata root that is not an object (`42`,
`[]`, `"text"`, JSON `null`) comes back from SQLite's `json_set` with nothing
added to it, and is *concatenated into an array* rather than merged by
PostgreSQL's `jsonb ||`; on SQLite a document carrying `session_id` twice keeps
the second occurrence, which is the one session grouping reads. None of those
rows ends up carrying the incoming id, so none of them may have it stamped. A
SQL `NULL` metadata column is not one of these cases — it is an absence, the
merge's `COALESCE` makes it `{}`, and it stamps normally.

Indexes for these migrations go through `AsyncDatabase.ensure_index`, not a bare
`CREATE INDEX IF NOT EXISTS`: that spelling is idempotent in sequence but races
in parallel, and `_init_schema` runs on every `from_pool()`. `ensure_index`
returns only once the named index really exists on the named table, and raises
otherwise — `IF NOT EXISTS` is satisfied by the name alone, which is unique per
database on SQLite and per schema on PostgreSQL, so a same-named index on
another table would otherwise make the DDL a silent no-op.

### The derived `graph_edges.recorded_at` column

`graph_edges.recorded_at` is a derived copy of the edge's
`properties.recorded_at`, added so a linked recall can page a concept's
in-edges through an index rather than sorting all of them on every page
(#4283). `AsyncGraphStore.query_in_edges` orders by it, newest first and
unstamped last, then by source, both by code point. The index is
`(target_id, label, recorded_at DESC NULLS LAST, source_id)`: it holds the
whole key, `target_id`, `label` and `source_id`, as well as the stamp. The
rule and the DDL live in `kestrel_sovereign.storage.graph_edge_order`.

**The database fills the column.** Triggers derive it on every insert and on
every update that names `properties` or `recorded_at`. On PostgreSQL this is a
`BEFORE` trigger; on SQLite, an `AFTER INSERT` trigger and an
`AFTER UPDATE OF properties, recorded_at` trigger. No writer sets the column,
so the identity importer, the continuity verifier and raw SQL are covered as
the store is. Once the writing statement has finished, the row holds the
derived value, whatever value the writer supplied. When the statement itself
sees it differs by backend:

- On PostgreSQL the `BEFORE` trigger sets the value before the row is
  written, so the statement sees the derived value: `RETURNING recorded_at`
  reports it.
- SQLite cannot assign a row in a `BEFORE` trigger, so the `AFTER` trigger
  corrects the row once it is written, and the writing statement does not see
  the correction: `RETURNING recorded_at` reports the value the statement
  wrote, not the derived one: the writer's own value; for an `INSERT` that
  does not name the column, its default, NULL; for an `UPDATE` that does not
  name it, the previous value. Read the row again after the statement to see
  the derived value.

The table now has five columns, so a positional
`INSERT INTO graph_edges VALUES (?, ?, ?, ?)` fails: name the columns.

**One rule.** The column holds the string value of `properties.recorded_at`
when the backend accepts the document as JSON and the string is at most 64
bytes of UTF-8, and NULL otherwise: no key, a value that is not a string, a
longer string, NULL properties, or a refused document. PostgreSQL
accepts what `::jsonb` parses. SQLite accepts what one-argument `json_valid`
accepts; the same guard is used whatever the library. A refused document's
edge orders as unstamped on that backend, whatever its `recorded_at` says, and
no write raises on one. Before #4283 the read's ordering raised on a document
neither backend parses, and SQLite 3.42 and later read JSON5 documents as
stamped; both now order as unstamped.

**A stamp is at most 64 bytes** (rv-4283-5). A string over 64 bytes of UTF-8
orders as unstamped, as a value that is not a string does, on both backends;
exactly 64 bytes is a stamp. The length is counted in bytes, never
characters: `octet_length` on PostgreSQL, and on SQLite the length of the
value cast to a BLOB, since `length` of text counts characters and stops at a
NUL. Both count bytes of the database's text encoding, which is UTF-8 in a
SQLite database Kestrel creates and in a PostgreSQL database created with the
UTF8 encoding. The bound is part of the one rule, so the triggers and the
backfill apply it alike, and an edge an older release wrote with a longer
stamp is backfilled as unstamped. The store's only writer of stamped edges
(`schema_router`) writes `datetime.now(timezone.utc).isoformat()`, at most 32
bytes. Without the bound, on PostgreSQL an edge stamped with a long string the
server cannot compress would fail its write at the index, outside the
trigger's guard, and an existing one would stop every boot at `CREATE INDEX`;
a 6,000-byte stamp of random letters and digits does both.

**The named exception: a long key on PostgreSQL** (rv-4283-5). The stamp
bound cannot make every row of the index fit, because the index also holds
`target_id`, `label` and `source_id`. PostgreSQL caps a btree index row at
2,704 bytes (on its default 8 kB page, after compression), and the primary
key `(source_id, target_id, label)` holds the same key without the stamp. So
on PostgreSQL an edge whose key, in text the server cannot compress, is within
about 64 bytes of that cap fits the primary key and fails this index. Its
write raises `index row size … exceeds btree version 4 maximum 2704 for index
"idx_graph_edges_target_recorded_at_…"` (SQLSTATE 54000), where the same write
succeeded before #4283. With a 33-byte target, an 8-byte label and a 64-byte
stamp, a 2,584-byte source writes, 2,585 to 2,649 bytes fail this index, and
2,650 fails the primary key, as it did before; unstamped, only 2,641 to 2,649
fail this index. `test_a_key_at_the_window_edge_writes_or_fails_by_the_index_name`
in `tests/integration/test_graph_edge_order_backends.py` pins both edges of
the window.

**An existing such edge stops the boot.** The backfill finishes, and its
batches stay committed; then `CREATE INDEX` fails by the index's name, and
every later boot fails the same way until the edge is removed or its key
shortened, and every transaction that was open when that happened has ended:
`CREATE INDEX` still indexes a removed row while a transaction that could see
it is open. There is no degraded boot that serves without the index.
`test_an_existing_key_in_the_window_stops_every_boot` pins a boot on each
side of the window's edge. A byte bound on graph node and edge ids, which
would keep such keys out, is
[#4357](https://github.com/KestrelSovereignAI/kestrel-sovereign/issues/4357).
SQLite has no row cap, so neither applies there.

**Before a PostgreSQL deployment takes this release** (rv-4283-6), this returns
0 in every schema that has a `graph_edges` table:

```sql
SELECT count(*) FROM graph_edges
WHERE octet_length(target_id) + octet_length(label) + octet_length(source_id) > 2613;
```

2,613 is the longest key that fits whatever its shape. A row of this index is
an 8-byte header, then the target, the label and the source, each behind a
length of at most 4 bytes, and a stamp of at most 64 bytes behind a 1-byte
length. The label and the source, when long, are aligned to 4, which adds at
most 3 bytes each. The target is not, since it follows the header. So a row is
at most the key plus 8 + 12 + 65 + 6 = 91 bytes, and the cap is 2,704. A key
of 2,614 bytes does fail in one shape (a 129-byte target, a 400-byte label, a
64-byte stamp), so the bound is exact;
`test_the_pre_upgrade_check_is_the_smallest_failing_key` pins both sides. Most
shapes fit more, and a key the server can compress may fit, so a match needs a
look rather than a deletion. A match blocks that deployment, not the release:
[#4361](https://github.com/KestrelSovereignAI/kestrel-sovereign/issues/4361)
tracks which deployments have run it.

**The column holds only text a reader can decode.** SQLite's `json_extract`
decodes an escaped lone surrogate (`\ud800`) to the surrogate's three-byte
encoding, which is not UTF-8. A column holding it could not be read as text,
so `SELECT *` on `graph_edges`, which is what the Database Explorer runs, would
fail on every page holding that edge, although its `properties` (where the
escape is plain ASCII) read without error. So on SQLite a stamp whose bytes
hold an encoded surrogate (the byte `ED` followed by a byte from `A0` to `BF`)
is NULL. PostgreSQL gives the same: `jsonb` refuses the escape, and the whole
document with it. A surrogate elsewhere in the document leaves SQLite's stamp
as it is.

One case remains on SQLite: its JSON functions do not check that a document's
own bytes are UTF-8, so a writer that binds `properties` as bytes that are not
UTF-8 (a BLOB) puts the same bytes in the column, and a generic reader of
`graph_edges.recorded_at` then meets text that is not UTF-8. No in-tree writer
binds bytes: each binds the text `json.dumps` makes, which escapes every
character outside ASCII, or `{}`, or NULL.

The read still decodes each edge's properties with Python's `json` module.
That reads `NaN`, `Infinity`, the escapes in the table below and large
numbers, so what a writer using `json.dumps` produces is read back without
error. It raises, as it did before #4283, on a document `json` does not read:
text that is not JSON, the other JSON5 forms, a raw control character in a
string, a leading byte-order mark, and nesting past the interpreter's
recursion limit (measured: an object 1001 levels deep raises on Python
3.11.14, and reads on 3.12.12, 3.13.11 and 3.14.2).

The documents each backend refuses. Where only one backend refuses a
document, the edge orders as unstamped on that backend and by its stamp on
the other. No write raises on either backend. No read raises either, except
where Python's `json` cannot decode the properties, as above: on Python 3.11
that includes the nesting-depth class. Each of those four classes (the
escaped NUL, the lone surrogate elsewhere in the document, `1e999999` and the
nesting depth) has a test on both backends,
`test_a_class_one_backend_refuses_orders_as_unstamped_there` in
`tests/integration/test_graph_edge_order_backends.py`:

| Document | SQLite | PostgreSQL |
|---|---|---|
| Not JSON: truncated, empty, a syntax error, a leading byte-order mark | refused | refused |
| JSON5: `NaN`, `Infinity` and `-Infinity` (what `json.dumps` writes for a float that is not finite), unquoted or single-quoted keys, trailing commas, comments, hex numbers, a leading `+` or `.`, a trailing `.`, leading zeros, `\x` escapes | refused | refused |
| A raw control character (tab, newline, U+0001 measured) inside a string | refused | refused |
| An escaped NUL (`\u0000`) anywhere in the document | accepted | refused: the edge is unstamped on PostgreSQL only |
| An escaped lone surrogate (`\ud800`) in the `recorded_at` string | accepted; the stamp is NULL | refused |
| An escaped lone surrogate anywhere else in the document | accepted | refused: the edge is unstamped on PostgreSQL only |
| A number beyond the range of PostgreSQL's `numeric` (`1e999999`) | accepted | refused: the edge is unstamped on PostgreSQL only |
| More than 1000 levels deep, counting the outer object | refused on 3.45.1 and later: the edge is unstamped on SQLite only; up to 2000 levels accepted on 3.40.0 and earlier (3.41 to 3.44 not measured) | accepted (measured to 5000 on PostgreSQL 16); refused past the server's stack depth limit (100000 levels measured), where both backends refuse |
| A document over `jsonb`'s size limits | not measured | refused by the error class the trigger catches; not measured |
| A BLOB holding JSON text | accepted, read as that text | does not apply |
| A BLOB holding SQLite's binary JSONB | refused (measured on 3.45.1 and 3.50.4) | does not apply |
| `recorded_at` twice in the outer object | accepted; the stamp is the first (measured on 3.35.5 to 3.53.1) | accepted; the stamp is the last |

The last row is a fifth class, where both backends accept the document and
stamp the edge differently. The read before #4283 split the same way, and no
in-tree writer produces it: `json.dumps` of a dict writes each key once.

`resolved_from` is a free-text concept label, so on PostgreSQL a label holding
a NUL or a lone surrogate makes its edge order as unstamped.

**The rule's text does not depend on the SQLite library.** The trigger DDL,
the object names and the backfill marker are the same for every library, so a
file opened by one library and then another runs the same rule throughout and
is not derived again because the library changed. What the rule gives was
measured on SQLite 3.35.5, 3.37.2, 3.40.0, 3.45.1, 3.46.1, 3.50.4 and 3.53.1
over 46 documents covering the classes above, and over every code point of the
Basic Multilingual Plane but NUL as a stamp, alone and after two other
characters (196,605 documents, NULL exactly for the surrogates on every
library). The libraries agree on all of them except two classes, where their
own JSON functions differ:

- 1001 to 2000 levels deep, which 3.40.0 and earlier accept and 3.45.1 and
  later refuse;
- a stamp containing an escaped NUL, which `json_extract` on 3.40.0 and
  earlier ends at the NUL.

For these two classes an edge keeps the value of the library that last wrote
its `properties` or `recorded_at`, until one of them is written again. A file
moved from one side of that line to the other and back keeps the other
side's values for such edges. The one-argument `json_valid` guard cannot
close either class, since both are the libraries' own answers. The store's
only writer of stamped edges (`schema_router`) writes `datetime.isoformat()`
stamps and flat properties, so it produces neither; the other in-tree writers
write `{}`, NULL, or copy an existing edge's properties. The project declares
no minimum SQLite version. Conversation writes use `RETURNING`
unconditionally, so 3.35.0 is the effective floor.

**Versioned names.** Every trigger and function of the mechanism, and its
backfill marker, is named `graph_edges_recorded_at_v<N>_<role>`: version 1's
SQLite triggers are `graph_edges_recorded_at_v1_insert` and
`graph_edges_recorded_at_v1_update`, its PostgreSQL value function, trigger
function and trigger `graph_edges_recorded_at_v1_value`,
`graph_edges_recorded_at_v1_stamp` and `graph_edges_recorded_at_v1_stamp`, and
its marker `graph_edges_recorded_at_v1_backfill`. `N` is
`EDGE_ORDER_VERSION`, a constant of the build rather than a fingerprint
computed at boot. `tests/unit/test_graph_edge_order.py` pins a hash of each
backend's rendered DDL to it and fails when the DDL changes and the version
does not, so a change to the rule renames every object and the marker. Boot
still compares the installed objects with the build's by name.

**Migration.** `AsyncDatabase.ensure_graph_edge_order` adds the column and
this version's triggers in one `migration_lock` transaction. It then backfills
existing edges in batches, each batch its own transaction, under this
version's marker, and builds the index through `ensure_index`. Every trigger,
function and `schema_backfills` marker carrying the `graph_edges_recorded_at_`
prefix that is not this version's is retired in the transaction that installs
this version's objects. So an upgrade from version 1 to version 2 drops
version 1's triggers, functions and marker in the same transaction that
creates version 2's, and version 1's triggers never fire beside version 2's. A
boot that has to change the set of triggers also clears its own version's
marker in that transaction, so the backfill derives every edge again: rows
written while the set was wrong may hold a value the rule does not give.

The marker carries the version, so a version 1 walker still running when
version 2 installs can only mark version 1 done, which version 2 never reads.
On SQLite its later writes are re-derived by version 2's triggers, which also
fire on an update of `recorded_at`. On PostgreSQL its next batch that reads
any edges calls version 1's value function, which version 2's install
dropped, and raises; a final batch that reads none calls nothing and marks
version 1 done.
Version 2's own walk derives every edge. A database is meant to be upgraded by one build
at a time: booting an older build again retires the newer version's objects
as foreign and derives every edge under the older rule.

### Reporting a pending #4257 ownership repair

`_init_schema` runs the one-time `ownership_4257_repair` on every database it
opens, the host-features database included. A refused or failed attempt is
logged at ERROR and boot continues with the repair pending. Two surfaces
report it while its marker is missing (#4293):

- **Health** (`check_ownership_repair`, kept in `health_log`) gives this
  process's reason. A database error is named by its classes and SQLSTATE
  only, such as `failed: QueryError from UniqueViolationError (SQLSTATE
  23505)`: a PostgreSQL DETAIL line quotes the key's values, a `concept:` id
  holds label text, and every agent on a shared database reads the same
  check. The driver's text stays in the ERROR line. An adapter that cannot
  say whether a transaction is open is refused on every start, so health
  reports it as a failure, not a warning. A database the guard cannot
  identify is recorded too, and its ERROR is logged once per process.
- **Doctor** reports each agent database and the host-features database as
  pending, without a reason: the reason lives only in the process that made
  the attempt. Doctor is usually run while the host is down, so its warning
  names the ERROR line to look for, `Ownership repair ownership_4257_repair
  (#4257) is pending`, rather than health.

This amends rv-4257-3, which had doctor report the reason as well.

## Retrieval Surfaces

| Surface | Data | Search path |
|---|---|---|
| Cognitive memory | `conversation_history` + graph metadata | `MemoryRetriever` six-factor scoring; semantic factor is currently keyword/concept overlap. |
| RAG documents | `document_chunks` | Embedding search through SQLAlchemy/vector backend plus BM25 and LIKE fallback. |
| Saved items | `saved_items` | Embedding search through SQLAlchemy/vector backend with legacy fallback. |
| A2A task archive | A2A memory service tables | Full-text search for archived task transcripts. |

These retrieval surfaces return stored material or ranked candidates. A vector
hit, property-graph node, conversation summary, or RAG chunk is not a canonical
semantic assertion merely because it is retrieved. The future assertion layer
will filter lifecycle and privacy state before ranking these projections; see
[Semantic Knowledge Architecture](SEMANTIC_KNOWLEDGE_ARCHITECTURE.md).

## Privacy And Encryption Notes

- `EPHEMERAL` privacy mode avoids persistent conversation storage.
- `DEIDENTIFIED` is a fail-closed preset: `PrivacyEnforcingStorage` denies
  every generic durable write. It is not a synonym for `NORMAL` or
  `ANONYMOUS`; the `storage=deidentified` setting alone does not authorize a
  semantic, graph, vector, memory, export, or training write. The only durable
  write it admits is `store_deidentified_records`, which persists the output of
  the `kestrel_sovereign.deidentification` pipeline together with its
  validated Safe Harbor (or Expert Determination) evidence artifact, in one
  transaction. See [Privacy Modes](../security/PRIVACY_MODES.md).
- Conversation content can be encrypted at rest through the conversation store.
- The SQLAlchemy vector backends operate on precomputed embedding columns and do
  not decrypt `content` / `rendered_content`.
- Export/import and backup behavior is owned by sovereignty/storage-tier code,
  not by the vector backend.
- `AsyncGraphStore` ownership ledgers constrain current graph rows by agent;
  they do not supply the planned assertion revision, provenance, ontology, or
  inference-retraction contract. That contract is intentionally additive.

## Operational Notes

- SQLite is appropriate for local, single-agent use and test environments.
- PostgreSQL is the production/concurrent backend.
- Switching embedding models can change vector dimension. Existing vector
  columns are not automatically resized; operators need an explicit re-embedding
  or migration plan before changing dimensions on a populated deployment.
