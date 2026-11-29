---
type: Developer Guide
title: Transaction-bound hosted execution custody
description: Native host generation validation, exact advisory custody and cleanup boundaries.
status: proposed
privacy: public
tags:
- development
- storage
- authority
---

# Transaction-bound hosted execution custody

Core issue #3569 extends existing PostgreSQL advisory and native transaction
custody. This is a host authority contract, not a causation-derived permission.

Privacy policy retention and exclusive execution have separate lifetimes within
one `ReentrantTransitionLock`. Journal admission records the original native
lifetime without pinning policy, so independent approvals and privacy revocation
can progress. Turn entry uses `policy_span()` after the conversation lock; a
non-turn invocation activates its policy span at the first effect. Each effect
and identity write acquires the exclusive writer through classification and
settlement. Releasing that writer does not delay asynchronous acceptance: the
original journal lifetime retains accepted workers until journal finalization.
An explicit resident task context preserves runtime ownership and cannot enroll
a continuing service as an invocation child. A captured token identifies the live policy span and
never grants writer ownership or original execution admission. Ordinary token
writers are distinct from the original root and accepted native children;
neither an effect nor child acceptance can borrow their token membership.
Concurrent original members join one first activation of their lifetime.
Privacy draining excludes callers actually waiting for the current task,
whose completion depends on its return, while still joining independent peers.
Each durable shared frame has one live gate-owned record; copied context routes
reentry but cannot substitute for the actual frame owner during cycle checks.

The shared native task helpers record exact accepted tasks before dispatch.
`owned_native_wait` records actual must-join dependencies for every static task
and each original callback accepted during its wait. Gather, bounded joins and
callback readers share that observation boundary; creation ancestry cannot
substitute for an actual wait or grant execution authority. An owned join parks the current writer for those original execution owners and
restores its full frame before any parent continuation or exception handler
resumes. A close wrapper may delegate that loan to an original source sibling
only through active waits whose endpoints have original admission in the same
lifetime. Borrowed observers and generic join ancestry cannot bridge that path.
Bounded observation includes writer restoration: later withdrawals remain with
the first cancellation, and the original task is sampled after restoration.
A still-pending handoff retains its exact task and finite observation errors;
shared native-source projections exclude the observer's cancellations.
Writer restoration, privacy lifetime closure, native-work joins and journal
closure use the same finite observation composer. It keeps original cause and
group graphs intact; an ordinary cancellation envelope retains its original
withdrawal while preserving each original in its explicit graph. Codex sends
failed native callback admission to the original turn even if the callback
body never entered. The shared Codex connection retains only native source
facts, while each turn receives its own complete observation evidence.
Both bounded and ordinary joins retain a successful collected result when
writer restoration adds an independent observation error.

Stream taps transfer short provider work through the actual text producer's
native factory, rather than treating its policy token as child admission.
`AgentStreamTap.producer_privacy()` is an asynchronous context manager yielding
that factory. Provider acquisition and each sentence finish within this native
admission; waiting for more text does not hold a provider writer. If the text
lifetime is closing, admission waits for its original physical work and the
acknowledged drain handoff. A successful final drain retains the same request
generation and receives a native factory for its own policy decision. The
native worker binds the privacy identity established by its actual admission,
clearing a copied retired text token when it opens a fresh policy span. All
other turn values come from the consumer context copied at Task construction;
the tap does not rebind any part of the consumer's turn context by hand.
Stopped, foreign, or unsuccessfully completed deliveries cannot admit work.

`reserve_execution_stream()` reserves that original native producer before its
parent admission closes, using the same forwarder as `execution_stream()`.
Reservation does not advance the source: its first admitted consumer pull opens
the dispatch gate. Every later consumer adds its custody to that same producer,
including work already queued on a native executor. A lifecycle may derive its
descendant factory inside the actually admitted producer; copying the original
parent factory cannot authorize descendants after that parent begins closing.
An invalid descendant lifecycle fails before source work. Callers must close a
reserved stream even when it is never pulled. The forwarder retains one owned
close operation across repeated or concurrent observers, preserving original
admission and physical-close failures without closing the source twice. A
reserved producer that never entered its body is joined before its acquired
source is closed; an entered generator advances and closes in its original Task
and context.
Children already queued before a later consumer retain the shared stream scope
membership too. Work checks and explicit backend snapshots read that membership
at dispatch; authority validation also locks scopes added during an original
validator's wait. Current visual-row admissions capture a read-only work check
over those same live scope references; a queued native COMMIT checks them again
inside its actual SQLite worker, where event-loop ContextVars are unavailable.
This check grants no authority and does not change original-result privileges.

The forwarder reserves its single retirement owner before producer admission.
A lifecycle cleanup factory admits that owner into the original native lifetime
without holding a privacy writer while it waits for a close request. Each close
observer lends its writer to that same admitted retirement owner; its actual
source join can delegate the loan to the original producer. A failed producer
does not have to remain writer-eligible for an acquired source to be closed.
Producer completion opens the retirement gate even without another consumer
pull. Failed cleanup admission retains the acquired resource and exact accepted
task, when any, and refuses payload dispatch. The producer registration callback
keeps its two-argument physical-owner contract. Optional resource registration
also receives the forwarder, allowing a feature to keep that original producer
in its inventory until the retained retirement task settles.

Close suppresses only its own private interruption of an unentered producer;
native admission/COMMIT failures and real observer withdrawals remain visible.
Finite close observations use the canonical observation composer for ordinary
errors too, preserving each retained source graph and excluding an earlier
caller's withdrawal from later observers. Invalid cleanup factories must fail
with resource debt: neither an absent return nor a published non-Task value is
an admitted physical retirement owner. Repeated close retains an original
cancellation carrying native control; it does not acknowledge that failure away.
The native Task must carry this exact original admission binding; a completed
Task borrowed from another operation cannot certify cleanup. After terminal
consumption, any unacknowledged physical source close still harvests the same
producer and watcher outcome, including entered sources, without closing twice.
Terminal-marker delivery can precede the producer's native epilogue. Retirement
joins that same producer and watcher even while either remains pending. A
delivered body error or work-only refusal does not itself mean physical close
failed; it can be omitted only after the terminal reader joined without
withdrawal and the original source close acknowledged. A separate native
epilogue or watcher failure, COMMIT/UNKNOWN evidence, and retirement debt remain
visible. Source-only control projection is not a filter for ordinary physical
errors.
Genuine source cancellation remains visible even after terminal delivery; only
the iterator's own requested close interruption can be suppressed. The shared
terminal classifier also preserves SDK effect uncertainty. A bare work refusal
is not a physical close failure, but its cause cannot hide an uncertain effect.
Source unwinding, cancellation observation, and requested-close suppression use
the same terminal classifier. Once the source has handled its private close
interruption, a later completion-publication failure is independent evidence,
including a plain cancellation. A prior cancellation request cannot acknowledge
that later failure away. Terminal inspection reads the original task receipt.
Watcher Stop suppression additionally requires the exact original cancellation
recorded from an actual watcher cancellation request. Independent watcher
publication and completion failures stay visible even when they are plain
cancellation. Before its first step, a failed watcher cannot cancel the source
unless the watcher itself received a real cancellation request; uncertain
completion evidence remains a failure rather than that private handoff.
Writer restoration preserves a collected physical-close result alongside a
later observer withdrawal. A terminal pull before close cannot discard an unentered producer's
original admission failure; the closer observes the canonical source-owner
outcome without starting or closing another source.

Closing journal admission uses the original native parent-admission tree of a
retained worker, not the writer-loan wait graph. Its admitted gather children can
finish in the original journal; unrelated native siblings and copied-context
observers cannot obtain that business authority. Python task ancestry alone is
not a native admission receipt.

Gather retains this barrier through sibling cancellation and physical
harvesting. Stream producers relinquish the writer at the controlled item
handshake and reacquire it before advancing. Codex reader callbacks use an
original callback cohort accepted before their task gate opens. Arbitrary Event
waits, copied context, and eventual join edges cannot lend a writer.

Span closure closes root factories and drains original accepted work before
releasing policy retention. Accepted continuations retain their original native
receipts while closing; stale tokens and factories fail explicitly. Journal
completion signals retain their exact executor association rather than acting
as execution identities themselves.

SDK 0.51.2's shared host error policy preserves original decorated-tool errors
when the host declares durable effect ownership. Core classifies an ordinary
post-dispatch exception as unconfirmed before task, workflow, or transport
projection. An explicit returned failure or a nominal known resource conflict
remains a definite returned error. Existing cancellation, control, and unknown
outcome carriers retain their original identity and evidence.

Corpus-profile surveys and operator reindexing preserve original native control
before unreadable-table/zero-count fallbacks, batch splitting, failed-row
accounting or registry/parity success. Actual localhost SDK outputs, scoped
PostgreSQL vector writes and post-COMMIT release-ACK failures exercise these
producer boundaries, including the real model-preference callback wired to the
LLM service. A committed first-row failure cannot continue into a second row.
Ordinary availability failures retain their best-effort behavior and legitimate
bounded split retry. These are component/native proofs, not full Agent READY,
authenticated HTTP or public-provider acceptance. Explicit component DDL does
not certify startup migrations; legacy cross-schema migration probes are tracked
separately in #3673. Settings/CLI consumers and sibling context tools remain
under the cumulative review ledger, not cleared merely by these producer
tests. The task-list HTTP wrapper likewise propagates the identity
helper's original receipt instead of replacing it with an ordinary HTTP500.

Shared conversation history, selection, compaction, summary and stash producers
preserve original native control through their typed and generic availability
handlers. Context tools do the same before producing ToolResult errors, empty
history or dry-run success. Native tests exercise actual scoped PostgreSQL reads,
metadata/summary/saved-item writes and locally served SDK summary responses; a
committed first mutation cannot continue into another row or an audit write.
Compatibility carriers explicitly retain the observed original receipt, not an
invented acknowledgement. Healthy mark/stash/list/pop operations retain the
stored rows without model requests. Stash JSON encodes the known native
created_at datetime without mutating source rows or stringifying arbitrary
metadata. Component Agent projections still do not establish genesis/READY or
authenticated HTTP. Other cumulative lifecycle and settings/CLI findings remain
open until independently cleared.

Pre-turn Codex-thread compaction preserves that same original control before
either turn-entry caller can continue or reset the thread. Native component
tests traverse actual history reads, summary insertion and metadata updates;
the adapter occupancy is a declared cache input, not a live Codex session.
Embedding settings likewise observe the actual scheduled route-preference writer
before returning success and preserve its retained native outcome. Shared CLI
metadata, registry and active-profile reads and their reindex consumers preserve
control before missing-configuration or unavailable-count fallbacks. Ordinary
availability behavior remains unchanged. The complete settings operation also
observes profile writers scheduled during its asynchronous response echo, not
only the writer scheduled by the initial route update.

Embedding discovery/settings/parity HTTP consumers, persisted and runtime pin
application, reindex target resolution and both offline CLI resolution helpers
preserve canonical control before best-effort reconciliation, active-route
fallback, typed HTTP400/409 validation or ordinary HTTP500/refusal conversion.
Request-body readers also preserve an explicit native control carrier before
their ordinary malformed-body default. Ordinary unavailable providers and
invalid operator pins retain their prior compatibility behavior. The boundary
matrix runs actual scoped corpus/settings SQL, real local-SDK operations and
the original retired PostgreSQL lease denial at named consumer callbacks. The
three-dimensional fixture schema/configuration is an explicit component input,
not startup-migration or full deployed-schema acceptance. Transparent factories
use an explicitly borrowed usage database and independently retire constructed
services; this does not clear F63's default/private SDK lifetime inventory.

The existing database retirement owner retains finite original body, closer
and caller-withdrawal evidence together, including failure wrapping during
initialization. Physical close is joined before any receipt is returned;
retirement uncertainty still exposes the same database recovery owner. An
actual cancellation observed during that join cannot disappear just because
native control is stronger or the closer also fails. This uses the existing
canonical original-preserving composition, not another closer, replay grant
or an unbounded history of subsequent readers. CLI-owned SQLite workers and
the initialization closer are physically retired in the regression cases.
These changes remain subject to whole cumulative independent review; the
other open lifecycle, admission and provider findings are not waived.

Preference and modality persistence drains project each finite invocation's
original writer/observer evidence through a fresh explicit carrier after all
accepted writers join. Mandate-entry's outer drain observer preserves its own
withdrawal too. The service's long-lived strongest-writer latch remains
separate: later uncancelled readers receive the original native writer control,
not previous callers' cancellations or a growing observer history. Original
PG metadata writes/COMMIT/release, actual Agent callbacks, actual endpoint and
mandate bodies exercise preference draining; sibling SQLite writers exercise
the related modality consumer with declared compatibility receipts.

The outer service close-completion join also retains its finite observations:
two distinct drain observers can carry different actual withdrawals while
joining the same native writer. Selecting one strongest native receipt must
not discard those originals. This composition uses a fresh carrier; the
bounded writer latch and physical native close owners stay unchanged.

Bridge session, logging, initialization, status/history, tool enumeration and
HTTP availability consumers likewise propagate canonical control before
best-effort fallback or success. Native lease denials are delivered after real
PG/SQLite statements at explicit component callbacks; these tests do not claim
native lost-COMMIT or authenticated gateway acceptance. The healthy hour count
uses a bound UTC ISO cutoff matching persisted timestamps on both backends,
not SQLite-only SQL or a differently formatted text comparison.

Bridge stream teardown preserves both the interrupted serializer's original
carrier and its separate source owner's cleanup failure. The source owner's
own cancellation is not a substitute for the transport observer's withdrawal.
Request completion still waits for the actual source retirement and marks
uncertain cleanup abandoned; original retention never becomes a successful ACK.

Constitution/doctrine audit, anchor, governing-text and pre-turn consumers
propagate native execution control before ordinary compatibility fallbacks.
A pre-turn refusal after ephemeral receipt registration and causation binding
clears both capabilities before propagation, including cancellation. The
native tests run actual dispatcher/SQL/lease boundaries with declared governance
hooks; they do not establish full Agent genesis, amendment approval or READY.

Standalone spawn shutdown likewise distinguishes cooperative restore-task
withdrawal from a cancellation carrier with native control provenance. It joins
the same accepted restore owner before propagating its original native denial;
ordinary restoration failures remain failures. The native regression declares
the accepted restore handle as component input, not complete Manager recovery.

Database recovery tests inspect the exact original operation/publication and
cleanup errors in the full explicit carrier chain and retain the same database
owner. Selecting only the cleanup exception as an immediate cause would erase
part of that finite evidence. The inception cases keep the actual SQLite file
and connection owned while retirement is uncertain, then physically close in
test cleanup; the lightweight Hold backend contract test is not native PG
retirement proof. These stronger assertions do not waive uncertain cleanup.

The scheduler lock-expiry fixture refreshes its activity snapshot while its
original blocker transaction keeps the row unchanged. It observes only waiters
blocked by that exact session. A deliberately pre-warmed snapshot and bounded
setup-overlap cases exercise the observer instead of depending on the first
poll's timing. PostgreSQL documents transaction-local activity caching and
[snapshot refresh](https://www.postgresql.org/docs/16/monitoring-stats.html).
Production lease checks, expiry and native retirement deadlines are unchanged.

Endpoint-launched reindex jobs publish through the existing agent background
owner and canonical original-preserving Task wrapper. Publication accepts fresh
coroutines, not borrowed Tasks; refused Task creation closes unstarted work.
The job retains its original control privately for subsequent polling while
the agent retains its bounded terminal receipt. Neither public error strings
nor a completed Task certify reconciliation. The existing 32-job limit refuses
new publication when only live or control-bearing jobs remain; mutable business
status cannot retire a physically pending owner. Ordinary caller withdrawal
remains cancellation, not successful background completion. Native tests run
actual PostgreSQL/pgvector reindex writes and batched loopback SDK traffic;
Task-factory observers forward actual Tasks, including an earlier cancellation
observer, without fabricating completion. These remain component inputs, not
registered Agent READY or authenticated HTTP acceptance. Reconcile, synchronous
compatibility and remaining HTTP/CLI/lifecycle sites stay open in the cumulative
ledger; none of these local checks constitutes independent release approval.

The native SDK acquisition/retirement test compares lifecycle events and the
actual pending native-close Task's join dependency instead of demanding SDK
startup within one second. A delayed local transport exercises that distinction;
the complete test still has a finite 30-second deadline including cleanup.
Both implementation and fixture observe and join the actual native Task. No
production SDK, storage or shutdown deadline is extended by this test change.

Reindex job projection also observes its original Task when cancellation occurs
before the body takes its first step. The existing Agent shutdown helper cancels
and joins that accepted owner; public reads and pruning derive terminal state
from its actual receipt even when an earlier Task-factory observer runs before
publisher callbacks. Once observed, repeated polls do not manufacture new
business-progress timestamps. Native control remains private and unprunable;
ordinary unstarted cancellation becomes a terminal, reclaimable job.

The operator embedding CLI uses the existing owned-database retirement boundary,
passing its original body receipt. Native import/open control cannot become a
connection-error exit, and unsuccessful close admission or physical retirement
cannot leave a successful body result as the CLI outcome. Native tests run the
actual CLI in its own event loop with a real SQLite connection, independent
read-only observation, joined workers and an actual retired PostgreSQL lease
receipt. Lookup/callback failures are explicit component fault boundaries, not
proof of complete Agent startup, operator authentication or production recovery.

Telemetry publication honors that same fresh-coroutine contract. Refusal cannot
retry an operation already closed by the canonical Agent publisher; a proxy-owned
publication also uses the canonical Task constructor. Native control and caller
cancellation propagate, while ordinary advisory refusal retains coalesced refresh
flags for a later explicit event without scheduling a retry loop. An invalid
publisher return is an interface error, not a native publication acknowledgment.
These component checks construct the actual proxy but do not initialize a child
or certify READY, observer-executor retirement, or the remaining isolated-runtime
admission/quarantine boundaries in the cumulative ledger.

The unrelated backup/restore and privacy-persistence unit fixtures have explicit
scope too. Backup fixtures disable provider embeddings and refuse provider
resolution; their finite ten-second cleanup window is not a change to the
production one-second SQLite worker policy. The delayed-close case still runs
the actual native close and joins its original worker after a failed observation.
The timestamp-coercion branch test remains SQLite with a declared dialect input,
not native PostgreSQL restore acceptance. Privacy-persistence fixtures initialize
the actual Agent with every mandatory sovereignty feature and no optional feature
catalog or sync service, rather than spending its five-second shutdown fair share
on unrelated optional workers. Unknown-COMMIT purge errors remain fail-closed;
no production shutdown or purge budget, control classifier or outcome is relaxed.

Snapshot upload retirement uses the existing native close owner, opting into
retaining the opening cancellation and original close error together. Refused
close admission retains the exact unstarted client; repeated caller withdrawal
joins the accepted closer rather than cancelling it. Snapshot, target-loop and
periodic-loop normalization cannot turn that debt into a failed-result value.
Shutdown retains the same failed worker for repeated observers. Ordinary HTTP
availability errors with successful retirement retain their failed-result
behavior. Native loopback HTTPX/httpcore/SQLite tests cover these transitions;
they do not establish public-service/TLS deployment or Agent READY acceptance.

Canonical SOUL reads, seed promotion/refresh, graph linking and database-backed
bootstrap configuration preserve native storage control before legacy fallback.
Private identity ciphertext is written as bytes to BLOB/BYTEA, and timestamp
parameters as native UTC database values, while provenance remains ISO text.
Legacy SQLite text ciphertext is still readable. Disposable-key PostgreSQL and
SQLite round trips and post-COMMIT release-ACK fault cases prove these helper
boundaries, not complete Agent genesis, inherited-constitution policy or READY.

Native response retirement retains each failed resource and its original close
task even when the SDK has already set an optimistic closed flag. Repeated
shutdown joins that task; it does not retry the close or erase unresolved debt.
Ordinary caller cancellation after a successful close is not cleanup failure.
Retention pruning after a successful snapshot uses the same native close owner
and control classifier as the upload itself; it cannot consume shutdown
cancellation as a `prune_error` annotation on an otherwise successful result.
The Agent's finite snapshot/stop guard stops observation, not physical ownership:
it retains the exact original Task through canonical retirement debt instead of
closing the coroutine joining a native client. Its existing lifetime retains
each eventual original failure, including distinct concurrent snapshot/stop
failures. Timely completion uses the canonical owned-Task receipt too, so an
earlier exception reader cannot consume a cancelled Task's original carrier.
The finite tail retains each actual observer cancellation, including repeated
withdrawals, alongside native close failures; it does not reduce them to a
boolean or substitute a child's cancellation. Reporting preserves an original
callback cancellation even when physical close succeeded and its explicit
cause is an ordinary HTTP error. Explicit shutdown completion joins pending
original owners without
cancelling them, rejoining completed owners, or joining self/actual ancestors.
Neither a timeout, an observer notification nor a resource label is a close ACK.
All Agent terminal-inventory entry paths preserve original carriers by default,
including a native snapshot failure followed by refused stop-Task admission.
The immediate tail caller and later lifecycle completion observe the same full
evidence, not different exceptions with only copied resource metadata.
Physical continuation completion is separate from observer withdrawal: an
ordinary retained cancellation is reported to the public waiter only after
cleanup joins, and cannot cancel the completed owner or prevent retry of a
withdrawn cleanup observer. Native execution control still fails closed before
serving-record release; a successful independent close cannot clear its debt.

Memory consolidation, forgetting and paired graph-node deletion propagate native
storage control before ordinary report/zero-count/skip fallbacks. Episode cutoff
binds use the existing native timestamp adapter, and decay accepts native naive
UTC PostgreSQL datetimes as well as SQLite ISO text. Real PostgreSQL tests check
post-COMMIT release-ACK faults through the consolidator, MemorySystem and partial
Agent sleep helper, plus actual graph-node deletion with its episode row still
retained. These are native helper/consumer proofs, not full sleep/Agent READY or
external-provider acceptance.

RAG and governed semantic recall likewise propagate original native storage
control through ContextBuilder and ContextManager rather than rendering error
strings, unavailable metadata or warning sections as turn context. Native tests
exercise the authenticated locally-incepted identity and PostgreSQL ledger/RAG
paths with embeddings explicitly unavailable, not model or full READY acceptance.
Cold initialization, ingress release and reanchor cleanup preserve original
unknown/committed receipts ahead of cancellation. HTTP peer envelopes and
private ingress redaction carry only safe control/outcome classifications, not
private provider prose. Scheduler telemetry harvests cause-bearing cancelled
receipts before releasing the publisher task and latches them for readiness.

Stream lifecycle inheritance requires the actual constructing producer task;
a copied ContextVar in a sibling cannot confer privacy-frame reentry. Text
taps retain the original producer agent, admission scopes and request generation.
A TTS consumer cannot substitute its own agent or a replacement request with the
same opaque ID. Waiting for tapped text holds no privacy mutex; each native
synthesis validates original producer custody and fresh privacy policy. Direct
realtime cognition admission reads durable constitutional restrictions and the
completed hash-bound governance receipt before minting a session.
Captured constitutional validators are repeated before result/credential
publication as well as native dispatch. A tapped HTTP response retains the
same request generation through every outer forwarding layer's EOF and close.
Later revocation cannot replace an original failed native closer's debt with
an unowned denial.

Scheduler admission owns its original short database mutation through the
native COMMIT acknowledgement. Stop is reported after that owner settles and
before any scheduled effect begins; genuine commit uncertainty is preserved.
`execution_denial_scopes(error)` reports exact original scope provenance only
when all explicit authority carriers are scoped and none carries commit
uncertainty. Combining runtime and occurrence denials retains both scopes;
an unscoped authority error is never reclassified as occurrence-only retirement.

PostgreSQL moves only its native transaction exit and pool reset into original
owned completion tasks. Transaction bodies, context-manager yields and token
resets remain in the caller; arbitrary resolvers and gates are not shielded.
The strong native contract accepts an actual asyncpg pool. A caller-context
wrapper must cooperate through `PostgresPoolAdapter(pool, wrapper)`: `wrapper`
is an async context-manager factory receiving Core's managed native checkout;
it enters that manager and yields the same connection. Wrapper entry/exit and
their ContextVar tokens stay in the original caller. Core independently retains
and settles the registered native lease, even if wrapper exit omits it or tries
to suppress its terminal control. Arbitrary wrapper awaits remain cancellable.
Opaque legacy acquire wrappers retain ordinary caller-context behavior but
cannot admit execution custody, including custody introduced later inside an
initially unbound operational session. This restriction is explicit, not an
inferred native capability or a bypass of wrapper accounting.
The direct epilogues must be the actual native asyncpg context types, not
context-affine subclasses. A wrapper cannot suppress the original body failure
inside its managed lease: Core records it before invoking wrapper exit, and
does not publish after-commit callbacks for a rolled-back cancellation. After
the entire wrapper exit (including any post-reset await), all retained scopes
are revalidated at the final publication boundary.

Before issuing a committed receipt, one fixed `SELECT 1` on that same held
transaction proves it is not aborted: PostgreSQL can otherwise accept COMMIT
as a silent ROLLBACK. The proof is cancellable and precedes native commit
handoff. The proof itself is not acceptance of COMMIT: ordinary work revalidates every
retained admission after that awaited probe and immediately before native exit
ownership, without another await. Retirement at this boundary rolls the body
back; fixed native cleanup retains its separate post-retirement contract.
Known-commit custody must also own the top-level transaction, not
merely release a savepoint inside a wrapper's external transaction. Custody,
callbacks and fixed cleanup require this proof. Unfenced,
callback-free transactions retain their historical behavior but do not mint a
known-commit receipt without proof. Refusal to create an epilogue owner aborts
only its original native connection, retains the exact resource with no owner
as physical-retirement debt, preserves the original body error explicitly,
and denies the participating scopes. It is not a successful reset/rollback or
permission to retry. A failed native reset likewise aborts that original dirty
session; abort failure remains explicit evidence. The borrowed pool is never
terminated as a substitute for retiring its one lease.
Actual rollback/reset failures preserve the original body cancellation and
closer errors as explicit carriers. Failed physical reset denies every
participating scope even if no commit occurred. Error aggregation separately
retains the bounded unresolved-commit classification of legacy carriers; a
settled acknowledged receipt cannot erase unrelated reconciliation debt just
because the selected exception object changes.

`NativeExecutionObserver` is a passive, original-lifetime inventory for hosts
that hand off cancellation-resistant external providers. Bound observation
adds no execution scope or capability. PostgreSQL reserves the actual checkout
before acquisition can suspend and records only actual transaction-exit/reset
owners, before creating those tasks. Closing new observation admission cannot
cancel those epilogues. `join_accepted()` joins their physical owners and backend
classification independently of the provider's later continuation or exception
suppression; it preserves its own observer cancellation separately.

Classification notifications are not native ACKs or closers. Records remain
open across transaction exit and reset registration. A still-open acquisition,
transaction/operational body or adapter remains explicit resource debt, not an
unbounded provider join or successful physical retirement. Actual committed
facts and hidden UNKNOWN/failed-closer evidence survive alongside that debt.
Successful records are released promptly; unresolved resources remain retained.
The resource strongly retains its original checkout task and every actual
participating body task, including children using an inherited operational
lease. Completed participants are released by their actual task completion;
physical checkout completion removes the remaining participant roots and
callbacks. A detached child cannot disappear while its transaction/debt is
still rooted. Bind observation
before acquiring the original operational/transaction lease. A later observer
on an inherited or already-open unobserved connection is refused before SQL,
not silently attached to an empty inventory. Script SQL uses the same raw
transaction-control refusal as single-query SQL.
The cutoff also applies to NEW work on an already-retained connection.
Explicit transactions revalidate both original custody and observation after
checkout/operational-mutex waits, immediately before native BEGIN; savepoints
revalidate before native entry too. An already-accepted original exit/reset is
cleanup, not a new work admission, and is still physically joined.
An unscoped legacy autocommit query retains autocommit semantics (including
CONCURRENTLY DDL): observation owns its checkout/reset, not a fabricated
explicit-transaction COMMIT receipt. Opaque pools and raw transaction-control
SQL cannot bypass observation. Ordinary unobserved legacy paths are unchanged.
Native aggregation preserves an original enclosing cancellation when its
explicit cause would otherwise be selected; it never creates a reverse cause
edge or drops that cancellation just to avoid a cycle. A failing COMMIT also
retains the original observer cancellation alongside its native failure.
PostgreSQL opts its original epilogue tasks into `create_owned_task`'s
`retain_originals=True` policy at creation, before asyncio can reduce a caused
native cancellation to its cause. Generic task owners keep their established
cleanup-error priority; opting in grants no work or cleanup authority.
Errors or cancellation in wrapper code AFTER successful native reset carry
that same known commit receipt before classification, and all participating
scopes are sampled on that failure path too. They do not invent uncertainty on
healthy scopes merely because a wrapper stopped observing after retirement.
Cancellation while observing a successful native ACK is delivered on the
original cancellation object with an `AcknowledgedExecutionCommit`, not an
invented UNKNOWN. Its commit owner and shared original-reset record are
physical evidence, not an admission or a new generation. The checkout retains
one latest ACK task; earlier escaped receipts observe the same reset owner
without retaining every completed transaction in a long operational session.

After ACK/reset, authority loss is checked even when the caller was cancelled.
Only actual denied scopes retain the known-committed fact; healthy inherited
scopes are not poisoned. `execution_denial_scopes` returns an empty tuple for
a fully retired observer-only receipt, original scopes for a settled scoped
denial, and `None` for pending retirement, UNKNOWN, failed closers, legacy
unresolved commit carriers or any combined unscoped control. A known commit
must never hide another original unscoped failure. These facts remain control
evidence through wrappers and shutdown; they do not imply the whole external
effect completed or permit retry without durable reconciliation. Logical task
name prefixes aid tracing; the native owners are distinct tasks and names grant
no authority. Genuine native ACK/reset/rollback failures still fail closed.

Renewal teardown cooperatively stops the interval and physically joins its
in-flight native transaction before releasing the original advisory exclusion.
Concurrent cognition terminalization callbacks share one exact original-token
owner; its successful receipt prevents a late callback from manufacturing debt
by repeating a CAS against a token already cleared by that same owner.

`PostgresBackend.advisory_locks(..., on_loss=callback)` yields an exact-session
`AdvisoryLease` (or `None` for an empty, unobserved exclusion set). Registering
the callback is part of acquisition. `require_live()` rejects physical session
death, a detached asyncpg pool proxy, and completed retirement. A replacement
session cannot revive that capability. Callbacks are synchronous and invoked at
most once; hosts must synchronously latch denial and their fatal-loss policy.
Callbacks are notification, not instantaneous distributed fencing: asyncpg can
queue them after PostgreSQL has already released the lock.

### Terminal physical barriers (#3739)

`PostgresBackend.advisory_locks(TerminalAdvisoryBarrier(((namespace, key),)))`
uses the **same** bounded advisory allocator, exact-session loss listener,
original native closer and joined checkout/reset owner. The immutable request
requires nonempty signed-32-bit integer pairs (not booleans) and exclusive mode.
It requires the original already-connected backend and shared advisory owner;
retirement or replacement while waiting cannot admit a body on a successor.
It does not connect a replacement operational pool or expose a SQL executor,
connection, arbitrary terminal callback, target claim or provider permission.

The yielded `TerminalAdvisoryLease.require_physical()` proves only that exact
physical exclusion is still live. Its `require_live()` **always denies** ordinary
execution, including through `AdvisoryExecutionFence.require_work()` and
`lock_and_validate()`. The immutable request is itself an always-denying fence,
bound before allocator entry and retained through native retirement. Connection
initializers, loss callbacks, reset owners, the body and copied children all
retain that cleanup-only custody even when the caller had no original scope.
The loss listener explicitly rebinds its original scope union: asyncpg dispatches
from the transport's creation context, so a session first warmed for an ordinary
lease must not lend that unrestricted context to later terminal callbacks.
Native tests reuse that exact warmed session before externally terminating it.
The scope and physical handle retire monotonically; escaping a copied context does
not keep the permission alive. Ordinary advisory handles retain their previous
`require_live()` behavior.

This physical barrier can run behind retained denied or UNKNOWN ancestors; it
neither clears them nor restores ordinary work. All original admissions are
sampled again only after acquisition/body failure, exact-session retirement and
native pool reset have joined. Original control, native failures and actual
caller withdrawals are composed through the canonical finite error contract.
If the original backend/shared owner retires during asynchronous pool creation,
the exact newly owned pool closes through the same backend close owner before
refusal returns. Failed or refused close admission retains its exact pool/Task
debt; it is not a hidden replacement pool or successful retirement.
Hosts must still join their own exact accepted provider/storage/receipt Tasks
and validate original durable operation/target permission in a **fixed terminal
API**. A fresh mutex is not that permission, a producer join, an erasure receipt,
a reconciled COMMIT or a billing settlement.

`test_terminal_advisory_barrier.py` exercises actual isolated PostgreSQL locks,
denied/UNKNOWN ancestors, eager/ordinary children, ordinary-work refusals,
copied scope retirement, actual init/loss/reset callback children, session loss,
a one-slot operational pool, delegated backend retirement during checkout and
pool creation, and repeated withdrawal during acquire/body/release tails.
The existing original-advisory admission/physical-retirement tests also run the
terminal request, retaining real native protocol tails and failed closer debt.
These are native Core boundary proofs, not downstream Frinz adoption, deployed
object erasure, provider/GPU acceptance or published-package evidence.

`bind_execution_custody(fence)` owns one connection-free admission. Its host
`ExecutionFence` supplies immutable generation binding, `require_work()`, and
`lock_and_validate(connection)`. Copied children retain the same irrevocable
revocation state. A normal context exit retires that admission too. Foreign
turn executors carry the admission through the declaration-site turn registry;
binding a snapshot cannot discard a denying ancestor already on that task.

Native PostgreSQL queries validate using the actual mutation's connection and
transaction, before graph/file locks. Autocommit work becomes a short guarded
transaction only when custody is bound. Explicit transactions retain authority
locks through commit. Every query surface participates, including reads,
RETURNING, batch and script execution; SQL verbs cannot reliably classify
whether a query mutates. Validators must lock authority rows (FOR SHARE for
non-key generation updates), check the original identity/owner/generation, and
hold those locks through commit. They must not acquire a second connection,
commit the transaction or publish effects. SQL transaction-control statements
cannot escape a guarded native transaction. SQLite cannot silently execute a
PostgreSQL-authorized scope.

Tool dispatch checks admission after awaited permission hooks, immediately
before execution, and again before publishing its result. Already submitted
remote effects cannot be recalled by cancellation or process termination;
destination-side fencing is required for a stronger external guarantee.

The context owns no connection between operations. A stream retains its
original admission membership across consumer handoff, foreign continuation
and cleanup. A later consumer may add live scopes but cannot silently discard
an earlier retired/denying scope; reopening work requires a newly admitted
operation, not reusing that suspended stream. Children from a retired admission
cannot inherit its replacement. Consumers must join all owned work before
normal advisory retirement. Cleanup does not grant new cognition/tool/storage
authority; terminal identity/token CAS needs its own explicit native custody.

Failed advisory retirement also owns the original native session through its
physical exit. A synchronous asyncpg `terminate()` only aborts the local
transport; it does not prove that PostgreSQL has released the exclusion. Both
advisory APIs use the same owned native closer on failure: cancel/join pending
protocol work, send Terminate and await server EOF. A refused or failed closer
retains the exact original connection and Task (or no admitted Task) as cleanup
debt. A detached proxy never authorizes closing a successor checkout.

Finite public/fleet manager drains collect original observer withdrawals
through the canonical lifecycle observer, including entry serialization,
handoff seals, quarantine/refund joins, reconciliation and unsealing. The
collection is caller-local and used only for isolated terminal composition;
shared bounded source latches and later observers inherit no caller history.
Legacy boolean lifecycle observation remains compatible when no collection is
requested. This changes neither native commit classification nor retry rights.

The native provider service retains the owning agent's runtime custody and
checks each adapter attempt and streamed chunk, including decision discovery,
pin canaries, decisions, embeddings and each internal retry after backoff.
`await_execution_work(owner, operation)` evaluates a lazy operation only after
binding original runtime custody and rechecks it before publishing a result.
Public streams pin the union of every consumer's admission through exceptions,
fallback and finalization, without leaving a binding installed across a yield.
Cancelled or explicitly closed hosted streams finalize under cleanup-only
denial; ordinary usage writes and billing callbacks cannot run there. Explicit
control errors bypass ordinary accounting even for unbound consumers. Ordinary
provider failures with live original authority still record
failed-attempt and known partial-usage accounting. Codex transport readers have a neutral
transport-lifetime context; each tool callback still binds its owning turn.
Authority errors are not provider failures and must never trigger fallback. The AgentManager
accepts a trusted per-agent `execution_custody_factory` before construction;
it also preserves an explicitly bound shared backend and refuses replacing
that binding. Multi-tenant hosts should use an unbound shared operational pool
and inject independent per-agent custody through the factory.

The built-in standalone PostgreSQL server explicitly creates one
`ProcessRuntimeExecutionFence` per agent construction. This declares only the
original process-owned runtime lifetime: it is not a tenant row, distributed
generation or scheduler occurrence. Cold boot checks the launching occurrence
as well, while published resident services retain only the original runtime.
Shutdown retires that local lifetime before yielding. It never retires borrowed
tenant/shared-backend custody; multi-tenant hosts must supply their own native
generation factory. Provider construction validates and binds the original
custody first, and manager-supplied services reuse native agent usage storage.
Both AgentManager and the no-manifest single-agent startup branch supply this
original lifetime before provider construction. Failed single-agent startup
retires it before the real boot coordinator's first rollback await and before
awaiting the owned LLM-service close, including cancellation;
SQLite startup remains unbound. Native startup regressions exercise this
production selection rather than injecting an agent's custody afterward.

Host inception and birth replay may open only their exact local
`kestrel_prime.db` through a private lexical identity-anchor capability. It
retains the SAME original admissions, never drops an ancestor, and expires
irreversibly after the owned database closes; retained handles and copied
children cannot reacquire it. Exact archive reads require the native cold-read
backend. This does not authorize tenant SQLite, arbitrary paths, or general
PostgreSQL bypass: runtime birth replication still validates the destination's
original generation on its actual PostgreSQL transaction. Native file safety
is checked before granting anchor access: symlinks, hard links, directories and
other non-regular leaves retain the public file-validation refusal without
opening, moving or modifying their targets. Inception embedding
and accounting consumers borrow the owned birth database, not a separately
created usage database, and their native provider closure joins before that
database retires. Physical closure never reconciles an uncertain native effect.

Delivery and health workers use the same explicit first-party resident handoff
as scheduler and peer services: they wait for READY and retain the original
runtime, not the completed cold-start occurrence. Ordinary task children retain
every ambient admission.

Provider finalization opens the host-key store only for deferred routes that
need it; non-master payer policies do not open it unnecessarily. Standalone
process-only custody can access the existing operator-owned SQLite `host.db`
through a private host-table accessor retaining the SAME process lifetime.
Its native SQLite authorizer excludes agent/graph tables, database attachment,
export and schema replacement; the ordinary SQLite executor remains forbidden.
Retirement still denies reads/writes, and post-commit loss preserves committed
evidence. Borrowed row/advisory/occurrence custody cannot use this accessor:
multi-tenant hosts must inject their native PostgreSQL host database. The agent
owns and closes a cached local host accessor on boot rollback or shutdown.

The mandatory EPHEMERAL shutdown sweep has a fixed native cleanup entry point
for that original retired standalone process only. It checks the canonical
initialized storage, original backend and agent identity, and freezes the
original entry watermark before acquiring one original-pool connection. Private
connection-bound copies run the existing conversation/lexical, graph ownership,
channel and projection purge algorithms, preserving their destructive audit
sink. No executor escapes, no provider or migration starts, and live storage
and copied children keep their denying original custody. Borrowed tenant
generations cannot use this local-process cleanup entry point. Failure remains
an uncertified purge, not a clean no-trace receipt.

Owned iterators retain the original terminal exception independently of
asyncio task retrieval, which otherwise discards cancellation causes after the
first read. Requested close consumes only a private, control-free interrupt.
Both later closure failures and caller cancellation preserve native authority
and irreversible commit evidence. Completed-effect checkpoint failure likewise
selects terminal evidence across the turn and checkpoint instead of making an
ordinary turn failure retryable.

Parallel tool joins select terminal evidence across the original error and
every joined sibling, including a late pure authority denial behind an ordinary
cancellation. Both ordinary and streaming request cleanup classify that control
carrier as ABANDONED, not an acknowledged Stop.

Concurrent discovery owns each lazy child: control failure cancels and joins
all siblings before choosing terminal evidence, including late uncertain commits.
Tolerant discovery returns only ordinary failures as values. Catalog worker
threads bind the original turn snapshot, and publication rechecks original
custody after lifecycle, cache and worker waits. Isolated wake/provision/restart
also checks the synchronous mutation and child-start boundaries; RPC success
does not publish a channel result after authority loss.

PostgreSQL scheduler execution records `executing` in the existing exact
occurrence log before target dispatch. Only exact-owner live finalization
resolves it into a known outcome. Lease loss, process death or post-dispatch
uncertainty does not authorize replay: recovery disables the schedule with
`unresolved_effect`, retaining the original occurrence evidence for operator
reconciliation. This deliberately trades automatic retry for duplicate-effect
safety; a supplied idempotency key alone is not proof of destination deduplication.
Renewal retains the original resolved runtime and exact advisory effect handle.
Pause retains unresolved occurrence identity, and resume/definition changes
refuse unreconciled `executing` evidence. Commit uncertainty cannot be normalized
into a terminal failed execution or clean Stop settlement. PostgreSQL carries
commit state through pool release/reset (including pinned operational sessions),
so release failure or cancellation after commit does not claim rollback.
Single-query, batch and script checkouts all carry that commit state. An
uncertain/committed outcome also irreversibly latches the original admission:
even a legacy caller that catches or stringifies the error cannot resume work
under it. Reconciliation requires a separately trusted new admission, not
clearing this state or rebinding a replacement lease. Source handlers,
dispatchers, dynamic/direct tools and provider transport callbacks preserve
cause-chained execution control errors. Parallel cleanup joins every child and
preserves any child's commit uncertainty over an ordinary sibling failure.

Provider send and isolated-tool RPC boundaries recheck after startup, traffic,
lock or wake awaits. Decision/embedding accounting retains the entire original
operation's scope; aborted accounting cannot spawn ordinary usage writes.
Native stream forwarding must join its underlying iterator's close under
cleanup-only custody, including transport-handler cleanup. EOF and
close failures are classified before terminal invocation settlement. Boot's
READY transition and deferred readiness likewise retain/check original custody;
denial unwinds already committed boot phases rather than publishing readiness.
Task-status SSE forwarding closes its exact raw TaskManager subscription in the
same advancing task on terminal frames, disconnects and aborts. It needs no new
cleanup Task admission. The canonical closing response's inline-safe mode also
closes on failed transport sends, and its close-aware body releases the quota
if delivery fails before the first pull. Source closure and connection-accounting
cleanup both run before selecting their strongest original receipt. Native
control bypasses generic SSE error/EOF conversion, including control carried
by cancellation;
the response raises an Exception-compatible envelope with that exact original
as its explicit cause, so ASGI task groups cannot consume native cancellation
as ordinary disconnect. Ordinary client withdrawal and error frames remain
compatible. Native PostgreSQL store/TaskManager tests prove this helper boundary
using an already-admitted recipient view and actual ASGI 2.3/2.4 response
execution, not peer signatures, full Agent startup or READY.

Default Agent/Bridge responses retain their deferred, context-safe body close.
Their producer uses the same ASGI control envelope as the inline-safe mode.
Canonical close-task admission names the exact original body: refusal closes
the unstarted coroutine/wrapper and retains that body as unresolved retirement
debt, never a successful close. Accepted close owners physically join despite
repeated observer withdrawal; original delivery, withdrawal and native close
evidence are selected together. Native response tests cover these helper
boundaries with actual PostgreSQL owners, not a paid model or full Agent.

Wait ownership and origin-session resolution retain native execution control
before watch admission or wake construction. Task and outbound-A2A providers do
not treat that control as unverifiable ownership or an ordinary pending poll;
the generic ownership/origin adapters do not turn it into absent session data.
Ordinary backend/provider errors retain their established availability behavior.
Native store/provider tests also verify that failed ownership reads do not
persist local watches;
their admitted recipient/provider inputs are not full Agent/READY acceptance.

Core and Workflow callbacks share the canonical `kestrel_sovereign.callbacks`
return-value contract. Only a synchronous answer or one fresh coroutine is
driven in the original caller context. A returned Task/Future, including one
returned by a fresh coroutine, remains with its original owner; refusal retains
that exact unresolved awaitable and grants no watch or replacement wake.
Ownership answers must be bool/None, not the truthiness of a task or data row.
Public blocking/signal waits, reconciliation, monitor enumeration, enqueue and
harvest, metadata callbacks and the fallback driver preserve original native
control rather than rendering failure text, skipping, retrying or inventing a
failed delivery. The fallback's feature owner retains its original failure for
shutdown. Native callback/consumer tests exercise these helper boundaries with
real stores and owned work, not full Agent readiness or paid cognition.

Durable-resume privacy, registration and poll callbacks follow that same
contract. Completed dispatch harvest reads the canonical retained Task receipt,
including after the actual Agent completion callback retrieved cancellation
first. The original wake/handle remains until metadata classification and its
durable write finish. This reconciler singleton retains unresolved native
control for its lifetime: later ticks raise that original control before any
new work, rather than inventing restart loss or retrying a failed admission.
This retention grants no new authority or acknowledgment. Tests use actual
durable dispatcher/stores and Agent completion methods with native-I/O cognition
inputs; those inputs are not full Agent genesis/READY or model acceptance.

Public watch, signal-wait and durable-resume admission share that singleton's
same serialized live operation. A failed or concurrently failing consumer
cannot acknowledge new work. First-reference validation stays lazy and performs
one ownership read; if another caller creates/fails the singleton during that
read, admission still joins the existing original lifetime before writing.

Audit anchoring retains original native control through initialization, anchor
reads, file/anchor/graph writes, auto-anchoring and response-audit notification.
It cannot report native retirement/commit control as a missing anchor, hash-only
fallback, ordinary failed tool, or successful anchor. Ordinary availability
failures retain their established behavior. Native tests use actual permission
logs, content-addressed file/graph storage and guarded PostgreSQL with fresh
disposable data keys; they are not full Agent/model/audit-verdict acceptance.

A2A boot reuses the guarded native storage backend, including DSN-only agents;
individual stores do not own its pool. Inbound verification/authorization and
peer tools retain the original runtime throughout the operation. Operational
sessions remember every participating admission until physical release and
revalidate before publishing even a successfully released result. Hosted usage
writers are joined through cancellation/timeout; Codex drains late inline-tool
control evidence before unregistering the turn sink. Scheduler cold preparation
is already an executing occurrence: uncertain bootstrap cannot advance or replay
the original schedule. A known feature-unavailable deferral restores only the
same live claim, never an uncertain occurrence under fresh authority.

Stream forwarding captures declaration-site turn capabilities before moving
execution to its source owner, including privacy-lock reentry and the requested
session. Conversation ownership is not delegated: child wakes queue for distinct
turns. A shared close record reaches that source and its
children before cancellation starts unwinding an actively advancing generator;
ordinary storage/provider/tool work is then denied, even while runtime custody
is otherwise live. Closing one stream does not revoke its reusable runtime.
Provider classification, retry and fallback preserve cause-chained control
evidence before ordinary failed-invocation accounting.

Normal stream EOF is distinct from an abort: successful source exhaustion does
not mark already queued, independently admitted child turns cleanup-only. Abort
or failed close still denies the source and its copied children before unwinding.

First-party resident services have an explicit runtime-lifetime handoff. Their
creation checks every current admission, and effect loops wait for successful
READY publication (which checks those admissions again). Supervision, idle
monitoring, heartbeat, resume monitoring and standalone scheduler loops then
carry the SAME immutable runtime custody, not the retired request/occurrence
that cold-booted them. Durable owner-heartbeat timers may protect admitted boot
work before READY; their rollback ownership remains explicit. No effect child or
foreign turn receives this handoff: ordinary background tasks still inherit all
denying ancestors. Revoking the original runtime still denies resident work.
Cancellation and typed Stop/self-fence carriers preserve cause-chained native
control evidence before classification: an unknown/committed cognition effect
is failed, non-ACKable and non-retryable, including retained late completions.
Renewal loss carries its original exception through cooperative cancellation
or retained late route completion, rather than reducing control to a reason
string. Exact-token failure NACKs and fallback releases use the same control
settlement as success ACKs. Managed cognition retry releases (including Hold)
retain the original owner/token, without a live lease. Both polling and exact
event claims exclude a sibling while that owner is live; the original live
scope may retry normally, and stopped/stale owners keep ordinary at-least-once
crash recovery. Lost release ACKs can therefore be settled by the fixed
original-token terminal CAS without exposing work to a sibling. A receipt
whose terminal CAS no longer matches remains explicit cleanup debt: it is not permission to stop the owner
or manufacture another delivery. No terminal receipt is written while a
retained route can still perform effects.
Renewal retirement joins the original child even under repeated cancellation
of the context body or its closer. Late native commit/control evidence is
selected before the body's cancellation can bypass receipt settlement. A
retained ordinary route also classifies failures from its eventual native
lease release. Confirmed joined terminalization clears debt before propagating
caller cancellation; a failed child retains exact debt and blocks retirement.
Detached ingress completion pins its publication-time custody and rechecks
before every RPC, including after retry backoff; a replacement runtime cannot
authorize an old callback. Cause-carried control from a cancelled facade is
harvested from the original owned operation before shield cancellation can
erase it, and does not become an ordinary completion retry.
Peers' restored-question replay and hourly backstop use one feature-owned
resident driver after READY. Restored subscriptions, deferred terminal-signal
joins and retries inherit that original runtime root. Newly committed outbound
questions likewise publish only their registered subscription as a resident
source, after POST/correlation insert under live caller admission; subscriptions
still verify the persisted outbound route and current peer scope. Ordinary
children receive no such handoff. Feature disable and boot
rollback still cancel/join exactly the feature's owned tasks.
The A2A expiry/receiver-settlement integration starts exactly one hourly
backstop, alongside the feature-owned boot settlement and lease-delay recovery.
Claim checks, renewals, confirmations, receiver reads and every replay/sweep
retry boundary propagate original control receipts, not retryable non-delivery.
Lease-renewing delivery waits and bounded receiver settlement physically join
their original native child on cancellation/deadline; a late commit receipt
wins over that interruption. Delivered-wake retirement and cancellation restore
likewise join their original row-write owner before releasing the producer.
SDK event-reader callbacks are explicit new inbound events, not continuations
of the completed boot claim. The registered exact-client handoff joins its
callback under the same original runtime; owned routing waits for READY. It
cannot redirect to a replacement client or generation. The now-tracked resume
observer is infrastructure for restart-idle classification, not permanent user
work, and its callback preserves cause-chained control failures.

Explicit cognition control errors, including cause-wrapped unknown/committed
outcomes, must escape the durable result normalizer. Its exact managed delivery
is terminal FAILED, never ordinary RETRY or terminal-ACKable; a retained route's
late control outcome uses the same rule. Native terminal cleanup is a fixed
original agent/consumer/delivery/owner/token CAS on the existing backend, not a
generic SQL executor or new admission. No new provider cursor acknowledgement
is inferred. SDK outcome uncertainty and unconfirmed required audits use this
same nonretryable delivery rule through completed-result reads, claim settlement,
retained-task cleanup and public error propagation. They do not imply Core
authority loss. Delivery retention explicitly opts into
`execution_native_source_error(..., include_tool_terminal=True)`; its default
Core source projection and the authority predicate remain unchanged. The opt-in
recovers exact original SDK/audit sources from canonical finite envelopes and
excludes unrelated observer withdrawals, rather than retaining observer history.
Completed cognition reads share one canonical outcome reader, including the
returned result as well as the Task's exception. A reconciliation result retains
its actual original exception in a private slot that is absent from public
dataclass fields and serialization. Immediate and retained reconciliation both
join the same exact-token terminalizer. A failed terminal write retains that
source and its original claim for bounded metadata reconciliation, rather than
releasing work for replay. The terminal row uses the canonical content-free
failure message. The shared tool-delivery classifier also covers operation
conflict, superseded/closed attempts and existing-operation reconciliation;
their meaning cannot be downgraded by an ordinary sibling error. Core authority
classification remains separate.
Signal delivery observers read the canonical original completion after a native
success as well as after exceptions. SDK/audit uncertainty cannot authorize a
successful checkpoint or ordinary replay restoration. Their supervisor finalizer
uses the same finite observation composer to retain an independent finalizer
failure without changing the original source graph or public SDK/audit type.
Failed terminal writes remain exact-identity cleanup debt and block
clean owner release. Cleanup liveness can update only an existing unstopped
managed owner that still holds a leased or receipt-pending retry cognition,
under the canonical recovery
serialization key; it cannot insert or revive an owner or authorize ordinary
work. This is live-process debt ownership, not a new guarantee of durable
terminal evidence while PostgreSQL is unreachable or after process loss.
Runtime retirement also retains fixed original-backend cleanup for unactivated
initial reservations and exact original raw-handoff owner/token compensation.
It cannot create an owner, transfer a lease, clear a successor's token, or admit
general SQL. Idle shutdown can stop its existing owner and close storage after
ordinary authority has retired. Cancellation-resistant cognition instead keeps
the original owner live through cleanup-only heartbeat/re-arm until its owned
work is joined; only then is that owner marked stopped.
This protection also applies before shutdown and before terminal cleanup debt
exists: a still-running retained cognition owns the exact existing lease.
Its heartbeat and timer re-arm must not request live runtime admission after
revocation, recover deliveries, or admit replacement cognition.
Ordinary idempotent cognition retains its documented at-least-once
crash recovery contract; these explicit control outcomes require reconciliation.
Assistant persistence, response audits (including their hook manager), and
conversation embedding fallbacks preserve control evidence instead of allowing
cancellation, advisory policy or keyword fallback to erase it. A default native
LLM service reuses storage's initialized PostgreSQL usage database before boot
consumers; an externally supplied service retains its own host binding.
Optional wake-reply ID readback and the console's single-message endpoint also
propagate original native control/retirement failures before applying ordinary
lookup, decryption or HTTP-error normalization. A missing reply or ordinary
database read error keeps its established optional/UI behavior; an original
failed RESET and its resource/closer are not a missing message.

Scheduler effect markers lock the exact claim first and sample database lease
time in a separate statement after the row lock is held. Each confirmed renewal
also supplies a conservative monotonic deadline measured from before renewal
checkout. Synchronous effect guards enforce that deadline, and a separately
owned watcher expires/cancels/joins work even while renewal is blocked. A late
renewal acknowledgement cannot revive an expired admission; watcher and renewal
tasks are joined before occurrence ownership is released.
The canonical `ConfirmedLeaseDeadline` owns this monotonic lifetime algorithm;
scheduler state retains its existing stop/custody fields and delegates its
watcher to that same implementation. The deadline alone is not distributed
authority. Downstream hosts must retain their exact-token validation, attach
their backend-specific execution fence, and physically join original native
COMMIT/RESET owners even when the confirmed interval expires. Invalid/nonfinite
or already-expired confirmations fail closed and cannot revive lost work.

Custody-bound durable-signal boot uses transactional creation/repair of its
exact source-sequence index, retaining generation locks through commit. Unbound
host maintenance keeps concurrent index DDL. Large preexisting ledgers should
be migrated before runtime admission to avoid a blocking bootstrap index build.

## Delivery status

Standalone host-key SQLite writes revalidate the original process custody
after acquiring the actual writer lock and after native statement completion,
before COMMIT. Host scripts use the existing owning transaction, so retirement
cannot publish a partial multi-statement script. A successful COMMIT followed
by loss still preserves committed evidence rather than permitting replay.
Every host write form uses one native COMMIT handoff. An interrupted or failed
acknowledgment preserves `unknown` evidence on every original retained/ambient
scope before cleanup; a later rollback failure or repeated cancellation cannot
erase that evidence. Rollback after COMMIT is not proof that the effect vanished.
Selected legacy error wrappers retain their original explicit control cause:
later rollback or A2A readback failures become context, not replacement causes.
All database factories use the same joined retirement boundary; cancellation
after uncertain initialization cannot supersede the original COMMIT receipt,
and unsuccessful cleanup retains its database owner and both failure objects.
A2A producer, command, worker, completion, and best-effort projection boundaries
propagate cause-carried control instead of converting it into a task error,
retry, completion wake, or successful projection. A durable terminal token
permits ordinary transport reconciliation, never new authority after retirement.
Store retirement still attempts every owner, selecting irreversible control
ahead of an earlier ordinary close failure when reporting joined failures.
Registered feature handlers and public task tools follow the same rule:
neither a live parent admission nor a narrower child's completed native effect
permits conversion of control into a fresh FAILED result or workflow retry.
Config loading/persistence cannot normalize control as missing configuration
or a best-effort write failure. PostgreSQL native rollback and physical pool
release retain the original body receipt even if their cleanup raises another
error or cancellation. Explicit exception-group members retain their strongest
control evidence; incidental implicit handling context does not grant authority.
Background task managers harvest original child cancellation before discarding
completed tasks and retain unresolved receipts through subsequent drain/close.
Feature-owned ordinary and resident tasks share that first terminal receipt
with their agent owner. Completed-task removal cannot erase it, and repeated
joins cannot replace a cause-bearing cancellation with a fresh cancellation.
Feature retirement still unregisters its sleep hooks after a control-bearing
child failure. Full feature removal attempts every independent inverse and
selects irreversible control evidence ahead of an earlier ordinary cleanup
failure, retaining the failed feature owner for later joined retirement.
Signal terminal-delivery helpers preserve the same original dispatch receipt
before non-delivery, cancellation or detached-enqueue normalization. Peers
cannot restore a completed-effect question to WAITING on that control path;
neither a delivery supervisor's cancellation cleanup nor local finalizer may
turn it into an automatic retry. Ordinary delivery failure and control-free
shutdown still retain their documented restore/retry behavior.
The real agent shutdown joins every later resource owner before reporting that
receipt. Physical retirement is not reconciliation or an acknowledged Stop.
The earlier durable-admission Future also preserves original control instead
of publishing retryable NOT_ADMITTED: channel cognition/terminal ingress and
the isolated producer cannot issue a provider retry or ACK from that error.
All four isolated ingress owners (detached, deferred, legacy queue and provider
ACK/retry completion) harvest the same first owned-task receipt before removing
their task/client references. One strongest control receipt survives physical
proxy retirement and denies later ingress/completion; successful provider RPCs
recheck the original admission before publishing their result. Terminal joins
harvest completed owners independently of callback scheduling. Ordinary live
provider failures retain their existing bounded retry behavior.
Late facade operations, including health/lifecycle and ACKs beyond their
cancellation grace, harvest the same first canonical receipt before removing
their retained owner. Same-loop Future/Task receipts remain exact; foreign
owner loops consume private source outcomes locally and export only a newly
constructed fixed authority/commit category, never the private exception graph.
Privacy mandates, state writes, restoration and recovery reads preserve these
same native control carriers before ordinary refusal/best-effort handling.
Constructed-Agent and batch rollback select original initializer receipts only
after all independent cleanup joins. Isolated stage, promote, abort and legacy
authority reconciliation likewise quarantine without retrying a native
uncertainty as a fresh read/CAS. Lifecycle deadlines retain the first child
receipt without accumulating abandoned waiter callbacks or reader tracebacks.
Provisional host onboarding keeps its original rollback record before Task
admission. Refused admission closes the unstarted coroutine; accepted callback
publication failure joins that same start-gated Task. Failed rollback remains
in the original agent slot and cannot be committed or retried as a new native
attempt. Batch initialization inventories acceptance inside its protected
lifetime and releases the construction barrier before joining cancellation
unwind; an already-cancelling initializer never receives a second interrupt.
If a Task rejects the canonical join's completion callback, the must-join owner
retains that publication error and observes the same Task through a yielding
timer, without a replacement collector, native cancellation or zero-delay
loop. Explicitly borrowed observers retain their non-owning withdrawal policy.
Agent shutdown gives each accepted prefix cleanup one scheduling opportunity,
including a step reached after the live prefix budget has expired. That turn
is charged to the existing absolute slice, not a renewed timeout. Its deadline
timer and actual observer withdrawals share one cooperative interrupt; the
same native Task is then joined through repeated cancellation before durable
storage is closed. Refused admission closes the original coroutine, and failed
publication joins the accepted start gate instead of losing its native error.
Explicit terminal retirement retries serialize on the same exact-client lock;
another owner's uncertain stop cannot silently skip that fresh bounded retry.
Agent, Feature and A2A background owners retain one strongest control receipt
(unknown commit before committed before authority, first identity at equal
strength), not an append-only traceback list. Completed task graphs are released.
Model/embedding preference callbacks do not swallow native
control, and their completed-task drainer retains one strongest original task
receipt. Late unbound modality accounting keeps its existing two-second caller
deadline, but a native COMMIT/ACK failure afterward survives task removal and
is reported by drain/close. LLM close bounds each join and its cancellation
grace (100ms), retains the exact unfinished operation for later close, and
attempts independent resources before propagating strongest control. Caller
cancellation hands remaining resources to these same service-owned tasks,
without another full wait per resource. Pending cleanup raises explicit debt;
usage storage waits for physical writer settlement and never closes underneath
a retained writer. Late completions harvest one strongest receipt, and retries
join the same operation rather than duplicate an uncertain native effect;
closing physical resources never certifies reconciliation of an uncertain write.
Actual agent retirement also fences its borrowed preference/accounting storage
and local host-key accessor behind these same native LLM owners. The bounded
shutdown attempt hands the dependency to one durable continuation; the explicit
host/reaper join settles the original owners before storage or serving-record
release and reports their strongest original receipt. Failed construction
registers the unpublished provider before cleanup awaits. Pending or uncertain
cleanup keeps that exact provider and original scope in manager/server custody,
blocks replacement birth and shared-pool release, and is retried by host teardown
without recreating an uncertain native close. Ordinary settled close failures
retain their compatibility behavior. Server cancellation/group handling cannot
strip a native control cause or hide it behind an earlier ordinary failure.
Terminal host drain joins the unpublished provider's physical close owner,
not another bounded close attempt. If construction produced an Agent before
initialization failed, the host retains that Agent privately instead of closing
its provider beneath cognition, storage, or a rollback continuation. A failed
host-key database factory likewise transfers its actual retirement owner into
Agent custody before propagating the original initialization receipt.
Every lifecycle consumer joins the exact continuation before reporting any
outcome, including cancellation-containing groups. Child timeout cancellation
does not manufacture caller cancellation. Fleet/quarantine retirement and
delegated result reads retain the original strongest native control receipt;
completed-task removal or bounded diagnostic eviction cannot acknowledge it.
Retained native receipts freeze their original explicit-carrier tracebacks:
repeated CAS heartbeats or delegated-result reads preserve the same exception,
cause/group and commit outcome without retaining every later reader frame.
Batch startup, admission release and PostgreSQL pool/scheduler rollback select
the strongest native receipt only after independent cleanup has settled; an
ordinary startup failure or caller cancellation cannot replace that receipt.
Failed single-agent birth records native control on the actual retained Agent.
Private-route renewal carries the original runtime and ambient scopes across
the coordinator lock and revalidates immediately before provider touch. A
bounded host close cannot cancel the route's physical request/client drain.
Rotated and unpublished route clients use the same native-close registry as
ordinary providers; uncertain close is retained, never recreated on a retry.
Cancellation while acquiring the publication lock or draining the prior route
physically retires the newly constructed, unpublished client through that same
registry before reporting the original strongest receipt. The pinned old route
remains owned, and a started drain stays fail-closed; cancellation never
certifies its release or silently re-arms it.
The original Service close caller latches private-route admission closed before
any cleanup await or Task allocation. Its outer route closer registers that
same Service as the native retirement resource before admission, so refusal
cannot hide its still-live SDK or remove its unpublished lifecycle owner.
A rotation that was already draining rechecks shutdown before publication;
its timeout cannot reopen admission after shutdown has won. These boundaries
are exercised with actual loopback SDK/HTTP transports and original pinned
requests. Trusted lease inputs in those tests do not establish a provider
canary, GPU allocation, full Agent startup or live READY.

Durable owner-heartbeat failure re-arms bounded cleanup liveness even before a
late cognition owner or terminalization debt is installed. Re-arm retains the
denying original context, not a fresh admission. Cognition and cleanup callbacks
harvest cancellation-containing exception groups before removing owners; native
control terminalizes the original exact delivery rather than releasing it for
retry. Spawn tools likewise preserve a distinct child's control denial when
the parent's own admission is still live.
Deferred OpenRouter provisioning validates the original admission after client
acquisition and immediately before each POST, including retries after backoff.
Cause-carried control errors bypass retry/error normalization; ordinary live
rate limits retain their existing bounded retry policy.

Idle-restart inspection ignores only the exact original live occurrence of
its own scheduled restart coordinator, carried by the existing revocable
scheduler scope across awaited dispatch tasks. Other schedules, same-named
tasks and co-hosted work still block. Delivery and health polling residents
are infrastructure; actual delivery attempts, including their durable receipt,
are separately tracked ordinary children and remain restart blockers.

Forwarded streams establish their requested session before capturing the
explicit turn/privacy-reentry carriers. They do not delegate the conversation
hold: a child wake must queue for a distinct cognition turn. Scheduler cold
preparation and dispatch run in one joined owner under the original confirmed
deadline; expiry synchronously denies cancellation-resistant bootstrap children
and interrupts/joins the owner, without holding database locks across boot.
Cause-aware control classification applies before outer retries, stale-route
or canary results, timeout conversion, subagent envelopes and failed-wake
envelopes. Streaming settlement keeps unknown/committed evidence ahead of any
checkpoint denial. Ordinary provider/validation failures with live original
authority still record content-free accounting; control/cancellation cleanup
does not reopen ordinary accounting writes.

This is an implementation checkpoint, **not release approval**. Real native
tests cover session termination/release races, original-generation scheduler
renewal, retained runtime/backend denials, native graph/file/conversation writes,
fixed transaction membership/lock ordering, commit acknowledgement loss
(including cancellation), reanchor reconciliation and exact Stop settlement.
Hosted cleanup preserves failed checkpoints in the existing unresolved ledger
without reopening general work. SQLAlchemy cached/yielded execution remains
explicitly unsupported under custody; rollback/close remain available.

An exact cognition terminalization or cleanup-liveness CAS returning no match
is not proof of successful cleanup. Original control debt remains retained,
shutdown remains fenced, and successor-owned deliveries are never overwritten.
Only the original retry capability is eligible for exact terminal cleanup.
The resident store also retains local release-receipt custody until its native
ACK joins: neither its own drainer nor an exact-event callback may replace that
token while the release is outstanding. Successful ACK restores normal
same-owner retry; control-bearing failure retains exclusion until exact cleanup
succeeds. Executable drain queries apply the same live-owner exclusions before
their limit, and excluded rows trigger bounded liveness polling rather than a
zero-delay database/task loop. No additional database lease or pool is created.
Repeated retries retain bounded diagnostic notes rather than
manufacturing another owner or acknowledgement. Operator reconciliation is
required when the original lease can no longer establish terminal state.

The first distributed Stop admission settles control-bearing failures of its
confirmation read as `ABANDONED` before asynchronous cleanup can claim
`COMPLETED`. (Only the owner heartbeat, on its own thread and connection,
renews the owner lease; #3889.) Control a heartbeat renewal raised outranks
every lease-loss outcome of admission and turn binding: the caller receives
that original exception, and from then on the registry settles no generation
as `COMPLETED`, only as `ABANDONED`. A settlement decides again once its
transaction holds the database, before it deletes anything, so one that was
queued behind another writer when the renewal failed is `ABANDONED` too. Both native
HTTP and bridge invocation/streaming routes classify explicit control causes
before ordinary Stop, retry, refusal or provider-error normalization. Source
closure and transport cleanup select original terminal evidence before later
cleanup noise; an abandoned stream never becomes a retry recommendation or
an acknowledged Stop.

The process-wide distributed Stop registry retains its original host/storage
custody separately from caller scopes. A pure, originally scoped tenant/turn
denial remains on that caller's receipt and does not fence unrelated active
generations. Loss of the registry's own original custody, unscoped denial,
uncertain commit, or native retirement debt still fences the shared owner;
caller-local classification never grants a replacement admission or receipt.

Explicit native retirement debt is execution control even when the original
closer raised an ordinary exception. The canonical control classifier preserves
that actual resource/closer evidence through availability and tool-error paths.
An outer tap HTTP body retains its original failure and close task: failed
body/physical retirement releases the original generation as `ABANDONED`, and
repeated close returns the same receipt rather than successful completion.

Scheduler finalization stops future renewal intervals only after acquiring its
original live-token row lock. Its own committed token clearance is not external
lease loss; original in-flight renewal/finalizer acknowledgements still join,
and the original confirmed deadline is never extended by this stop signal.
Cognition terminalizers share pending native tasks, but successful completion
retains only a weak original-delivery receipt. Completed tasks and their signal
contexts are released; the receipt expires with its original delivery owners.

Scheduler dispatch classifies every explicit execution-control carrier before
ordinary task-failure and typed feature/owner/unavailable normalization. Even
when only a child admission is denied and the outer claim remains live, the
original executing occurrence stays unresolved; no failed finalization, claim
clearance, or recurring schedule advancement can acknowledge that effect.

Local identity anchors and process host keys use one SQLite native COMMIT
handoff. It retains every original admission before queuing COMMIT, latches
uncertain acknowledgements before rollback cleanup, and checks those same
admissions after successful acknowledgement. Retirement after a successful
COMMIT is reported as committed, never as rollback. Bound scripts use that
owning transaction rather than sqlite3's implicit executescript commits.

Native SDK, HTTP transport and usage-database close owners are not cancelled
merely because a bounded caller's join expired. The original owner remains
pending until physical close finishes; terminal host retirement joins it before
closing borrowed storage. Provider is_closed flags alone are not physical-close
evidence. Batch initializer recovery joins the original initializer Tasks
directly through repeated cancellation before retiring all unpublished agents;
it does not need a new collector Task to recover a successful private result. Inception,
embedding/recall compatibility fallbacks and modality accounting preserve native
control receipts before ordinary error/cancellation normalization; uncertainty
cannot authorize another INSERT, vector rewrite or legacy retrieval retry.

Memory readers select their existing fenced native path before attempting an
unsupported SQLAlchemy executor. The canonical factory's explicit
`native_read_fallback=True` option validates every original scope and returns
`None` without creating an engine when custody is present. This is capability
selection, not recovery from a caught authority error: it creates no scope,
lease or permission. Default factory calls remain strict. Positive and negative
reader caches cannot hide revocation, uncertainty or scoped cleanup-only
admission; ordinary unbound vector reads still use their original factory.

Memory-context retrieval retains those same originals: index DDL,
MemoryManager, ContextManager and public emotional recall cannot turn native
control into readiness, absent memories, warning sections or failed tools.
Rehearsal writes use canonical owned Tasks and capture their original immutable
scope membership before dispatch. Completion harvests one strongest opaque,
foreign, commit or retirement receipt before releasing each Task; drains report
that runtime control even when no Task remains pending. A pure typed denial
proven only to that child's exact original admissions stays on its Task and
reaches its original caller without poisoning separately admitted turns. Mixed,
unproven, committed or debt-bearing control cannot take that local path.
Original scoped calls join their writes before context
publication. Legacy unbound callers keep background behavior, but later reads,
new schedules, emotion/importance reads, application writes and shutdown still
observe retained control. Partial Task
admission closes the refused coroutine and cancels/joins accepted siblings.
Ordinary write availability remains handled inside update_access; failures
escaping the owner/admission boundary cannot authorize context publication.

Finite LLM attempt accounting composes the original body withdrawal and the
original recording outcome using the canonical classifier. An absent commit
marker is not proof that authority or retirement control is ordinary or local
to the cancelled caller, including an actual second accounting cancellation.
Hot memory receipts stay bounded; a cancelled drain
groups its finite originals without adding caller history to the hot receipt.

Refusal to allocate an original physical closer is explicit resource/None
retirement debt, not successful closure: HTTP response inventories keep the
actual handle and database shutdown still attempts each independent backend
owner. Refused unstarted coroutines are closed. Partial iterator registration
or watcher startup retains and cancels its original dispatch-gated producer;
the async forwarding boundary joins that same producer and watcher before
reconciling only its exact constructor reservation. No source body is admitted
on registration failure. SQLAlchemy read/write sessions use one lifecycle that
explicitly aggregates original work/COMMIT denial with rollback and exit errors,
instead of relying on implicit exception context. These are candidate contracts,
not a claim of whole-branch approval or public artifact verification.

Failed boot joins the original LLM preference/accounting and native provider
owners before retiring their borrowed database. Dispatcher cleanup control is
not a request to retry cancellation indefinitely. Every independent feature
and resource inverse is attempted even when another returns a cancellation or
native exception group; FAILED is published before the strongest original
control receipt propagates. The serving-record audit remains conservative for
uncertified close owners even after physical cleanup finishes. Optional startup
initialization, inference-lease tools and model selection preserve explicit
control causes/groups before formatting ordinary failures or taking fallbacks.

Native SDK stream acquisition retains the opened resource through post-open
authority validation. A rejected handle is closed under cleanup-only custody
before its original denial escapes. Every adapter forwarding layer owns and
joins its inner iterator, and native response closure preserves original
control receipts even when Stop races a completed child or cleanup fails.

Authenticated hosts may admit a care-only Telegram acknowledgement through
the durable non-cognitive terminal path. Its sanitized content reaches
registered workflow observers, but no cognition delivery is created. A child
wire descriptor cannot request this host-only classification; a later ordinary
retry cannot upgrade its retained source event into cognition. The host must
fence the current outstanding wait, reply identity, owner, route and config
generation through admission. This does not bypass privacy, sender or Hold
policy, or replace Workflows' signal/deadline CAS.

SDK HTTP responses retain one native close owner before iteration, so an
implicit SDK/HTTPX EOF close and explicit adapter teardown join the same
physical resource retirement. SDK generators that hide their response (Ollama)
install that same owner at HTTPX's pre-body response hook, capturing each
request's own custody rather than the first caller's scope on a shared client.
The custody hook runs before existing response observers, since an observer
may itself consume/close the body before SDK parsing begins. Native HTTPX
types are retained independently of catalog test doubles and client factories.
Non-streaming chat, embeddings, model discovery, files, batch operations and
raw SDK calls install that same response hook before dispatch. HTTPX's
internal read/close therefore cannot retire the response without joining its
one retained native task. Best-effort metadata/embedding fallbacks preserve
explicit control causes/groups rather than returning an empty successful
result after uncertain cleanup.
A cancelled successful Codex session-lock
acquisition releases that exact lock before reporting cancellation.

Dispatcher withdrawal joins both monitor and cognition owners before reporting
validation withdrawal; a worker's original uncertain/committed receipt wins
over cancellation. Event persistence, activation, reservation repair, legacy
upgrade and outcome writers preserve original control evidence rather than
returning retryable failure. Outcome control is retained in one bounded
dispatcher fence even when the writer completed before shutdown joined it;
accepted writers and repairs settle before the owner can be released.
Each dispatch and outcome-drain reader restores the fence's frozen traceback
before raising the same receipt, so repeated heartbeat/retry reads cannot
retain an unbounded stack of previous consumers.

Private terminal-only ACK retries bind the original normalized envelope with
the existing per-agent keyed integrity mechanism. The terminal marker is
reasserted only after proving the retained terminal consumer row; ANONYMOUS
retains no extra plaintext, and privacy-elided channels use that verified
terminal receipt without creating a cognition delivery. Unverifiable legacy
private content and altered sender/content/correlation metadata fail closed.
Keyless NORMAL channel receipts use the retained source payload's original
sender as replay identity; their validated opaque caller label remains an
audit identity and is never compared to a raw provider sender identifier.

Inference acquisition/reconciliation captures original runtime membership before
waiting for its coordinator lock and checks it before provider acquisition;
replacing the service's current admission cannot rescue the waiting caller.
Scheduler effect/watch/renewal retirement and Codex inline-tool checkpointing
select the original strongest body/child receipt only after physical joins.
Completed health writes retain control evidence before pending-owner removal,
and repeated feature shutdown reports that same receipt. Delivery queue tools
preserve native database control instead of converting it into a failed result.

SQLite retirement retains the original unfinished close task even after its
native worker has exited. Repeated caller cancellation cannot shed that later
receipt, and a benign interrupt message cannot override an explicit control
cause. Generation/tool-loop errors and anti-repeat checkpoint errors are
selected together: a weaker checkpoint failure never replaces an original
unknown/committed result. Operator audit and fallback-conversation writers
propagate native control instead of requeueing an uncertain persisted notice.
Shared embedding discovery uses one physically joined owned task, so every
coalesced reader retrieves the same original receipt, including cancellation
carriers whose cause would otherwise be consumed by the first reader.

See the [canonical storage contract](../architecture/storage/STORAGE_ARCHITECTURE.md#hosted-execution-custody)
for installation and limitations. Full independent review, repository/CI gates,
immutable publication/verification and Frinz generation adoption/live acceptance
remain required; a source check is not evidence of downstream rollout.
## Native peer and constitutional receipts

Temporary local-peer HTTP clients and their responses retain the original
physical close owner. Repeated caller cancellation cannot discard a transport
or response body merely because HTTPX has already marked its facade closed.
Subscription deadlines may end ordinary waiting, but an explicit control
receipt carried by the timeout is propagated, never normalized to EOF.

Constitutional-state persistence likewise preserves native committed/unknown
receipts. An authorized Safe Mode exit may have committed before its connection
release acknowledgement fails; that is a reconciliation requirement, not proof
that the state was never persisted. The in-memory Safe Mode remains closed until
the original outcome has been reconciled.

## Bounded observation is not native settlement

`wait_owned_or_pending` observes an already lifecycle-retained task. The first
caller cancellation starts one finite positive grace deadline and forwards at
most one stop request; subsequent cancellation cannot extend that deadline or
reinterrupt cleanup. `PendingOwnedTask` means the observer abandoned unfinished
work. It is neither a terminal task outcome nor an unknown commit receipt.
Callers must retain the exact owner, harvest its late native evidence and join it
with `await_owned_task` at the owning lifecycle boundary.

`ReentrantTransitionLock.start_owned_native_work` retains a fixed body before
dispatch, including under eager task creation. An actual admitted foreign-mutex
owner registers that exact continuation as its frame dependency; a copied token
alone grants no mutex bypass. Other workers enter the ordinary serialized path
and recheck live policy there. Foreign-frame exit drains its dependencies before
unlocking, and the original base turn retains its existing physical drain.
`privacy_transition` joins entered native dependencies before changing policy;
queued, not-yet-admitted workers revalidate after acquiring the lock instead.
These enclosing joins can outlast the observer grace. Native unknown/committed
receipts and repeated lifecycle observations always retain the original carrier.

`ExecutionStreamLifecycle` is an opt-in physical lifetime for lazy stream
producers. Its factory receives the lazy body and original context; its start
callback registers the actual producer task before any source step, including
under eager task creation. It is inherited only within opted-in source work,
not by unrelated Core cognition streams. The lifetime admission runs before
native advancement and before returning each item to a consumer. Shutdown must
close paused iterators as well as join their exact tasks; a task join alone
cannot release a producer waiting for another consumer pull.

`capture_native_work_factory` retains the constructing owner's held privacy
frame for a deferred source without starting it. A live foreign frame permits
only its exact registered native tasks to reenter and to register transitive
native continuations. An ended frame cannot be revived, and an arbitrary child
with copied ContextVars still queues on the ordinary reentry mutex. Foreign
exit drains newly registered dependencies until the original graph is empty.

## Successful stream drain and native cognition dispatch

Text EOF is not Stop. A successfully completed tap retains one reference to
the exact original request generation before text endpoint cleanup. Its one
speech owner releases that reference only after queued text and final buffered
synthesis physically drain. Stop and abandonment continue to deny this same
generation; same-ID redelivery cannot lend a replacement. A late Stop declines
the handoff without retroactively failing an already-published text response.
Unclaimed completed queues expire after 30 seconds. The actual text privacy
owner transfers its held-span token only to a matching agent/request generation;
speech waits for text without holding that span and validates each synthesis.

`bind_native_execution_admission` carries original trusted asynchronous read-only
admission validators to native HTTP dispatch. Each request captures its validators
before observers, and the original transport runs them after every observer and
immediately before sending. Realtime cognition binds a fixed constitutional
revision/generation/hash, including through awaited model discovery. Durable
healthy rows never override locally unpersisted Safe Mode or pending restrictions.

Deferred native resources also retain their original read-only gate inventory
through `capture_native_execution_admission` and
`bind_native_execution_admission_snapshot`. Original gates join current caller
gates at a handoff; a later caller cannot replace the original resource's policy.
`require_native_execution_admission` revalidates that inventory before an owned
child's actual lazy dispatch and before final disclosure. Execution stream
forwarders retain the constructing inventory, checking both physical source work
and final consumer delivery, including buffered bytes. Trusted turn-relative lock
reentry is bound only while validating, never across delivery to a foreign caller.
This does not mint a replacement scope or recall an already-submitted effect.

Immutable launch artifacts selected inside a mutable namespace retain a durable
restrictive marker on the owned namespace, not on the VENV/BIN itself. Canonical
no-follow cleanup refuses that marker before deleting any contents, including
cold offboarding after proxies, process settings and manager witnesses disappear.
It is cleanup denial, never provisioning/launch authority or a cleanup override.
Session-only ISOLATED file bytes retain their matching metadata in session memory;
session clearing/EPHEMERAL purge clears both without persistent file writes.

Runtime-owner heartbeat teardown joins its original native SQL operation rather
than cancelling a possibly submitted COMMIT. An ordinary failed native closer is
retained background retirement debt even without a commit/authority exception;
successful physical close plus caller cancellation remains cancellation alone.

Browser realtime cancellation closes response admission even before a response
ID is known. A buffered pre-cancellation input commit cannot reopen it: new audio
requires the original ordered input-buffer-clear acknowledgement followed by a
fresh commit. Late response IDs and tool arguments remain cancelled; user input
transcripts remain independently deliverable.

Scheduler telemetry observation remains bounded, but retiring its observer joins
each already-accepted native SQL write through its original COMMIT acknowledgement.
Cancellation stops publication between statements; it does not manufacture an
unknown transaction outcome by interrupting a healthy COMMIT. Genuine native
unknown/committed receipts still fence readiness and remain available at shutdown.

A pure, originally scoped scheduler occurrence denial retires that occurrence,
not the shared host. The runner retains at most 32 original receipts without
reauthorizing an expired claim. Localization requires the exact scopes minted
by that original occurrence and its actual runner, not a shared fence class,
an inherited scope, or another admission on the same runner. Later observers
may retain the same already-proven receipt after its context has reset, but
historical proof cannot override a different active occurrence. Provenance
travels with the original carrier independently of the bounded 32-entry
diagnostic history; filling that history does not turn a local expiry into a
host failure. Creation is recorded through the canonical custody scope's
pre-validation hook, so an already-expired original deadline remains attributable
even when entry denies before yielding. Registration grants no work permission.
Acknowledged, successfully retired COMMIT control still fences readiness;
an empty denial tuple or a simultaneous local expiry cannot demote that fact.
Runtime/unscoped denial, native close debt and
committed/unknown outcomes still latch host readiness failure. After-commit
callbacks preserve that committed distinction across explicit cancellation
causes and exception groups; ordinary reporting errors remain nonfatal.
Admission of a lease watcher belongs inside that original effect's physical
join boundary. Refusing the watcher closes its unaccepted coroutine and still
joins the already-accepted effect before its occurrence can retire. Terminal
selection retains both the original admission failure and any stronger native
commit/cleanup receipt. A scheduled blocking worker with real PostgreSQL
COMMIT-acknowledgement loss exercises the original copied custody and physical
join; it does not establish full Agent startup, genesis or READY.
The same admission failure remains infrastructure failure even when the
original worker settles without a typed native receipt. The existing readiness
latch prevents preparation or dispatch catches from rewriting the executing
marker into an ordinary failed target result. Original errors are propagated
without relabelling an observer allocation problem as missing target features.
Embedding-width diagnostics likewise propagate original database control rather
than treating authority/ACK loss as unavailable recall metadata.

Reanchor inspection propagates original canonical control carriers before
formatting operator diagnostics, including the initial runtime read, local
birth-anchor retargeting and bootstrap-custody inspection. An ordinary database
availability error still returns a readable `ReanchorResult`; authority denial,
native retirement debt and unknown/committed evidence do not become one.

Core delivery renewal acquires the exact delivery's PostgreSQL row lock or
SQLite writer reservation before sampling its clock. An expired token cannot
be revived by time spent waiting on that serialization point. A successful
renewal returns its row from the same transaction. Delivery disable stops new
polls and unstarted batch entries, wakes the idle interval, and physically joins
accepted delivery/status operations through their original COMMIT acknowledgement;
cancellation of the stop caller does not cancel those operations.
A resident that has not entered the queue loop may instead be cancelled while
waiting at the agent's separate READY publication barrier. No queue SQL or
delivery effect has then been accepted. The loop marks entry synchronously
before its first await; teardown checks that mark without yielding, so boot
rollback can retire the dormant resident without cancelling a native ACK.

Hosted default-VENV provisioning also consults retained immutable launch custody.
Removing an operator setting does not authorize upgrade, adoption or manifest
stamping of the same artifact. The no-follow restrictive namespace marker survives
process loss and denies default provisioning in that namespace when the specific
protected subtree can no longer be proved. It remains denial evidence, not launch
authority, and Core never clears it or mutates the operator artifact to bypass it.

Operator-notice settlement and stream closure retain the original turn failure
alongside any independently guarded audit/cleanup failure. Observability purge
keeps its per-table string diagnostics but also retains original exceptions in
the explicit cause chain; an uncertain DELETE is not optional telemetry noise.
Independent sweeps are attempted, while the original backend still refuses SQL
after native uncertainty. Reanchor embedding cleanup records its actual service
as unstarted retirement debt when closer allocation fails, preserving the body
transaction's committed/unknown disposition rather than implying rollback.
These native tests exercise the original storage operations; the embedding-span
proof does not replace signed-amendment authorization coverage.

Reentrant feature shutdown checks the live physical join graph before each
join, excluding itself and actual waiting callers without dropping their
original ownership roots. A snapshot taken before another owner enters shutdown
is not permission to join it later. Completion removes each original root only
when that Task actually finishes. This bookkeeping grants no execution authority.
Codex's abandoned per-thread
mutex acquisition releases synchronously, without requiring another Task to
admit Lock.release. Asynchronous abandoned-result cleanup uses canonical closer
admission, retaining its original returned resource if that admission fails.

Host-context bootstrap preserves original authority/commit/retirement controls
instead of returning them as degraded-state text. Ordinary capability failures
retain the separately documented degraded-context behavior. Cleanup registers
each actual resource before close-Task admission, joins accepted original close
operations, and attempts independent resources even when another close reports
native debt. Session factories retire before their borrowed databases. Failed
or unaccepted original owners remain retained across retries; another resource's
successful close cannot acknowledge their debt. The original caller owns this
drain without an extra all-resource collector Task. Local SQLite constructor/
closer fault tests cover these contracts, not live server READY publication or
hosted Workflow acceptance.
Failed host-feature stop/control hooks and unsafe declarative teardown retain
the same feature and original error in that context-owned inventory, rather
than treating contribution deactivation as successful retirement. Stop retries
and context cleanup report that error without replaying the failed hook; a new
feature-start epoch is rejected before contribution activation. Independent
peers and databases still receive cleanup attempts before that error propagates.
Operation-qualified entries distinguish a feature's failed stop hook from its
independent database close even when both belong to the same object. Ordinary
optional imperative-hook failures keep their logged compatibility behavior.
Native PostgreSQL acknowledgement-loss and actual SQLite-close tests cover
these failed-hook retries, not concurrent lifecycle coordinators or live READY.
The actual server startup consumer also consults that retained inventory before
opening host-policy publication. An ordinary opening error cannot make unsafe
declarative rollback optional, and both original errors survive propagation.
An actual empty-roster server startup with SQLite and genuine missing-registration
rollback validates this boundary without faking Agent readiness or calling a
provider. Ordinary reversible optional-feature failures remain compatible.

Admission-gate release is an in-memory Condition operation owned by the original
caller, not a newly admitted cleanup Task. Cancellation can retry only lock
acquisition; decrement and notification do not suspend, so native work is never
replayed and admission is released once. PostgreSQL mutation/COMMIT-ACK fault
tests cover task refusal and repeated caller withdrawal at this gate boundary;
they do not certify the complete isolated RPC or READY path.

Health shutdown likewise drains its existing loop, finite persistence and base
feature owners directly, preserving original native control alongside later
cleanup/cancellation. It does not require fresh observer Tasks before either
drain. Tests drive the actual HealthFeature public methods on an unpublished
native SQLite agent and hold the original COMMIT acknowledgement through caller
withdrawal. They prove physical write settlement and retained UNKNOWN, not live
agent readiness or provider behavior.

Health diagnostic normalizers preserve original execution control instead of
turning it into fail/warn dictionaries or generic HTTP errors. Fleet probes
retain ordinary per-agent diagnostics but use canonical original Task ownership
for control/cancellation and accepted sibling joins. Eight actual PostgreSQL
cases cover database, Scheduler, bootstrap, trigger, server fallback/outage and
fleet-reader paths after a real committed mutation loses its acknowledgement.
The fleet-reader proof uses an unpublished actual Agent, not a fabricated
manager roster or a claim of live fleet READY acceptance. Other component
normalizers and full live-host acceptance still require the whole review gate.

After an ordinary host opening failure, caller cancellation observed during
original-resource cleanup remains cancellation once that cleanup joins. The
canonical terminal selector's lifecycle opt-in preserves the opening failure
as explicit evidence; it never outranks native authority, UNKNOWN or retirement
debt. Standalone Hold startup invokes the shared original context drain directly
and propagates its actual cleanup debt alongside the startup failure. Actual
partial Agent initialization and SQLite schema/COMMIT/close faults cover these
contracts without bypassing mandatory features or publishing READY.

Agent-owned standalone Hold shutdown also enters that original context drain
directly. Caller withdrawal is reported only after the actual resource closers
join; failed native owners remain in the original context. Server phases retain
their separate cancellation-shielded Tasks, but canonical admission closes an
unaccepted operation and records the actual still-owned resources as unstarted
retirement debt. A refused phase cannot skip later independent drains or replace
an earlier native body receipt. These tests exercise actual partial Agent and
server teardown consumers with SQLite resources and PostgreSQL COMMIT-ACK
faults, not full server startup or READY. Scheduler startup/preflight allocation
sites remain separate findings, not covered by this shutdown repair.

Paired PostgreSQL Hold preflight retires each independent backend through the
canonical owned admission and physical join. Refusing one closer retains that
exact backend as unstarted debt and does not skip its peer. The failed opening,
native close evidence and actual observer withdrawal remain original explicit
carriers through both connection validation and database initialization cleanup;
string notes and reconstructed cancellation are not settlement evidence. Native
failed-preflight tests deliberately reject a same-cluster pair: they establish
error/retirement custody, not successful independent-cluster Hold deployment.

Independent teardown is dependency-aware. Refused or failed Scheduler/Agent
phases leave their consumers' Hold context, Stop evidence and shared pools
owned and live, with explicit unstarted retirement debt. They do not prevent
independent drains such as the Phoenix proxy. Native tests exercise an actual
partial Agent and an actual prepared/polling Scheduler, original Hold reads,
SQLite workers and a loopback HTTPX proxy. They schedule no cognition and
establish neither cold-agent readiness nor complete server acceptance.
Phoenix retains the exact accepted proxy closer or its admission failure;
failed client closure cannot clear its original supervisor/client reference.
Process termination is still attempted independently. No Phoenix process is
started or adopted by the native proxy tests.

Host-Scheduler shutdown aggregates the original runner receipt with independent
storage retirement instead of replacing it in a finally block. Each original
application reference clears only after that owner's successful stop/close.
The PostgreSQL proof drives a real polling runner into native COMMIT-ACK loss,
then refuses its original backend closer; successful independent storage
closure is tested separately. Neither case claims a scheduled cognition or
server READY result.

Bounded Stop cleanup is not a physical-retirement acknowledgement. Cooperative
tail drains and distributed invocation closure raise an explicit pending-owner
timeout when their budget expires with original Tasks still unfinished. The
receipt retains the original registry and exact Tasks without cancelling them;
server teardown therefore keeps the registry and blocks dependent retirement.
Distributed closure still attempts independent owner abandonment, but does not
erase local generation bookkeeping while original settlement remains live.
Later joins preserve any actual native COMMIT/retirement failure rather than
replacing it with the earlier timeout. Cooperative drain budgets are finite
and nonnegative, and observer withdrawal is handled in the original drain
without allocating a replacement collector. Native proofs hold PostgreSQL
acknowledgements after real COMMIT through all three server registry-close
paths; they do not establish full startup, scheduled cognition or READY.

Both Stop drains use the same absolute-deadline observer for original Tasks.
Direct distributed-close withdrawal is aggregated with already-known native
control and pending-owner debt, rather than escaping as plain cancellation.
Independent owner abandonment uses the canonical owned fan-out: a refused
admission retains the registry, later epochs still get an attempt, and every
accepted child joins without sibling cancellation before the terminal result.
The native tests distinguish a pending COMMIT acknowledgement from an accepted
abandonment producer paused before its original database operation; neither
boundary manufactures a physical-retirement acknowledgement.

Health's database deadline checks original control evidence on the timeout
carrier before producing a diagnostic. Native PostgreSQL health-query tests
hold the original authority-transaction COMMIT acknowledgement through actual
deadline cancellation and prove that its COMMITTED receipt and physical pool
retirement survive both public feature and server-fallback consumers.

Finite health writes and gate transitions use canonical coroutine admission,
including closure when the original Task factory refuses admission. Health
retains its existing running-loop creation surface; an explicit foreign loop
is refused before work. Gate transitions preserve their coroutine-only input
contract and do not adopt a borrowed native Task. The gate proof covers the
actual lifecycle helper, not a complete SDK child/reload handshake.

Offline evidence fixtures also own their native resources: operator-notice
databases close in fixture teardown and assert their original worker exits;
legacy structural Health mocks close coroutines they deliberately suppress.
Those mocks are not native ACK/READY evidence. Standalone startup failure tests
use SQLite's actual schema authorizer rather than depending on which optional
feature registrations happen to be available in a larger suite.

LLM cleanup registers original clients and owned usage databases before closer
Task admission. Refusal retains the exact resource and error, closes the fresh
coroutine, and does not skip independent clients. Unpublished-provider refusal
keeps the original service in its host registry. Failed native owners cannot
be replaced by a speculative second close. Usage retirement joins the original
preference/modality writer Tasks even if their drain-wrapper admission failed;
the usage database reference clears only after physical close succeeds.
Native tests use actual SDK clients with loopback HTTPX sockets and actual
SQLite writers, not provider requests, fabricated ACKs or READY publication.

Memory rehearsal records keep the exact accepted Task list for each call,
including children whose completion callback already removed them from the
runtime registry. Request joins and exceptional cancellation use only that
list; component shutdown alone drains the runtime-wide inventory. An owned
child cancelled by concurrent shutdown is not successful context publication.
Finite caller/child cancellation carriers remain distinct from the bounded
runtime receipt, and a pure original-turn denial cannot reach a peer call.

Identity GET/PATCH consumers preserve native authority, COMMIT and retirement
receipts before validation errors, optional description fallback, partial rename
readback or ordinary HTTP shaping. Existing ordinary-error and volatile/partial
outcomes remain unchanged. Native tests use actual initialized PostgreSQL storage
and real COMMIT/RESET followed by a failed release acknowledgement; request/agent
projections and partial-rename outcomes are explicit component inputs, not
authenticated HTTP, full Agent READY or public-provider acceptance. A hosted
stream close likewise surfaces a denied accounting admission while issuing no
billing writes and retaining its original close carrier.

Session-provenance integration tests disable unrelated conversation embeddings
and assert that they construct no ambient LLM service. This prevents unowned
test-only default-service writers; it does not certify the production default
embedding getter or clear the broader private-client lifecycle finding.

A2A hosted legacy policy, published display identity and typed durable-identity
consumers preserve original native control before treating identity as absent
or returning an ordinary 403/503. Existing ordinary policy refusals stay refusals;
propagating uncertainty does not grant a sender admission. Native tests exercise
actual database effects, immutable policy and topology leases with explicit
private roster/requester inputs, not registered Agent READY or peer grants.

Context-status HTTP/tool consumers preserve the same original control before
legacy constitution/reflection/salvage fallback, generic HTTP shaping or typed
tool-error shaping. Tests use the actual dry-run context planner, native stores
and TaskManager; cheap readers issue no model requests. Legacy governing text
and request projections are component inputs, not constitutional anchoring or
authenticated HTTP acceptance. Corpus-profile and embedding-settings/reindex
producer gaps remain separate open findings; these consumer repairs do not
waive their native ownership or publication requirements.

Finite native-control projections use the canonical terminal composer with
isolated original retention. They preserve actual writer/observer identities
without modifying a shared strongest-writer receipt; observing an existing
enclosing carrier again does not build a new wrapper history. Preference and
modality drains, public bounded/native LLM close, and unpublished-provider joins
share that composer. A later successful physical close does not erase an actual
earlier observer withdrawal. Ordinary best-effort writer failures remain ordinary.

Standalone restoration passes original producer outcomes into the same retained
descendant shutdown owner before a bounded return. Later shutdown/readiness and
re-enable observers cannot consume native uncertainty or silently retry restoration.
Actual caller withdrawal stays separate from that retained producer receipt.
Canonical Task admission closes unstarted coroutines; refusal never detaches the
original manager. Native tests cover accepted Tasks and real PG effects with a
retired advisory lease; injected restoration bodies are component seams, not full
manager-tree recovery, verified descendant registration, or Agent READY.

The constitution receipt capability has one dispatch-scoped finally cleanup,
covering partial asynchronous registration, pre-turn resolution, cognition and
post-turn verification. Verification consumes actual receipt records before
cleanup. Actual cancellation is not a missing-receipt result. Tests exercise the
real Agent registry methods and verifier with native PG component effects, not
constitutional amendment approval or a provider-generated answer.

Successful bounded-to-native provider upgrade may resolve an obsolete pending
status error, but preserves actual cancellation carried by the earlier close
Task's error as well as the current observer's cancellation. Both observations
still refer to the same physically joined original SDK owner.

Parallel tool batches submit lazy coroutines through the existing owned fan-out
helper. Refusal of a later Task joins every accepted sibling and closes the
unstarted refused operation before returning the original terminal evidence.
Indexed Task names remain available without a second ownership implementation.
The outer batch uses canonical admission with its original delegated lock context.
Finite fan-out and outer join projections preserve each actual observer
withdrawal without adding that history to a shared child source receipt.
Deferred batch cancellation uses that same projection at all streaming and
non-streaming consumers after the existing persistence checkpoint; the carrier
owns the projection contract rather than each consumer reimplementing it.
Native component tests use actual eager Tasks, PG effects and allocator refusal;
they do not establish a complete Agent turn or external tool acceptance.

These are candidate contracts, not whole-branch review or release approval.

### Bounded ingress observer races

Non-cursor queue backpressure owns only its queue-join and retired-event
observers, not the source worker or its delivery acknowledgement. The canonical
owned gather's optional `FIRST_COMPLETED` policy closes refused original
coroutines, cancels and joins every accepted observer on either winning result
or caller withdrawal, and retains late native cleanup control. Its default
all-completed policy is unchanged. Unsupported policies are rejected before
the operation generator is consumed.

The native component regression uses an existing actual bounded queue/worker,
local PostgreSQL effects and original retired-lease denial. It verifies original
Tasks and cancellation carriers; it does not certify a launched isolated child,
full Agent readiness, provider response, or delivery ACK.

The deferred tool-batch receipt also survives a failing streaming consumer.
An encompassing failure projection joins the original batch outcome, its actual
observer withdrawal and any checkpoint/audit/consumer error through the same
isolated finite composer. Existing checkpoint ordering is unchanged. Native
tests execute all three actual streaming persistence checkpoints after a real
PostgreSQL COMMIT with lost acknowledgement; an ordinary SQL failure or refused
checkpoint Task cannot replace that original UNKNOWN receipt. Declared model
and context inputs are component inputs, not paid-provider or full Agent proof.

The existing deferred carrier retains the same receipt through its producer's
handoff context. Normal continuation confirms delivery through the existing
owned-stream handshake; aborted handoff or generator close projects the original
batch evidence. Finite source/forwarder/close aggregates use isolated original
composition as well: a later admission denial cannot replace the earlier native
receipt, and shared source errors do not acquire unrelated observer history.

### Removal reconciliation and inception retirement

Direct removal carries original observer withdrawals through its final child
tracking reconciliation, not just through the preceding refund. Both unpublished
holds and registered cleanup components retain the native refund receipt and
the actual cancellation from that later join. The finite isolated carrier does
not write the caller's withdrawal into the manager's shared unsafe-refund latch.
The same caller-local collection spans the earlier shutdown/completion joins
and the intervening refund observer, including an already-observed withdrawal.
Refund admission also retains its actual synchronous or Task-allocation failure
before projecting legacy cancelled-Future state. Existing Futures keep their
identity; fresh awaitables use canonical owned admission and coroutine cleanup.
Bounded offboarding retains its actual observer in the pending cleanup carrier;
its worker remains manager-owned and public metadata remains sanitized.
The durable tail recognizes the canonical native database behind storage, not
its SQLite-specific close reservation. PostgreSQL close and optional engine
pre-close retain their original owner through observer withdrawal too. If the
one tail deadline expires, existing retirement debt retains that exact resource
and Task; Python coroutine-frame closure is not physical database retirement.

Auxiliary inception SQLite connections use the canonical owned database closer
with the active publication or inspection error. Refused admission retains the
same database; accepted close is joined through withdrawal. Finite retirement
composition leaves shared operational receipts unchanged. A failed publication
readback cannot discard native execution control or cancellation; artifacts
remain retained unless physical absence was established. These component tests
do not certify successful genesis, provider acceptance or READY.
Auxiliary transaction rollback also retains original body and observer evidence
before the close phase begins; a later successful close cannot reconstruct a
withdrawal that an earlier rollback discarded.
Rollback handoff itself uses canonical admission with the exact original SQLite
connection. A refused drain retains unstarted connection debt and fences later
writes; the finite body/rollback originals are composed before that admission,
including savepoint cleanup and the early uncertain-COMMIT handoff.

Replacement-birth directory custody is not provider-dependent. Database
initialization may fail before returning a handle, and local authority/archive
connections can fail to retire beside a caller-owned PostgreSQL target. The
same inception retirement owner retains those exact owned database resources
and the original OS directory lock. Explicit reconciliation retires owned
databases before releasing that lock; it never adopts the borrowed target.

### Delivery descendant shutdown

Delivery shutdown requests cooperative stop before observing retirement. A
callback (or nested descendant) cannot synchronously join its waiting worker;
the canonical physical join-ancestry graph detects that cycle. The queue reports
pending retirement of the same queue/worker, not successful Stop or delivery ACK.
Restart cannot replace a pending worker or automatically reclaim a delivery whose
original worker failed with native control. No new owner registry is introduced.

If a local provider handles the pending-retirement signal and the original
worker completes its real status ACK successfully, an external close can confirm
retirement and healthy restart remains valid. That settles only the actual
pending worker, never independent UNKNOWN effects. Native tests exercise queue
rows, source/descendant Tasks and PostgreSQL effects; declared local callbacks
are not remote-provider message acceptance or complete Agent shutdown proof.

### SDK closer admission and callback provenance

Anthropic's acquired-stream context uses canonical Task admission for its
physical SDK exit. Refused admission closes the unstarted operation, retains
the actual SDK stream as unstarted retirement debt, and composes the original
body failure with the refusal. Accepted exit preserves its own original
cancellation and later observer withdrawal through isolated finite composition;
the shared body receipt does not acquire unrelated cleanup history. Loopback
HTTP/real SDK and retired PostgreSQL lease tests cover this boundary, not a
provider-generated answer. A caused-cancellation case uses an actual closed
SQLite handle as the ordinary native cause before the SDK's physical close.

The shared Codex connection localizes a settled denial only when every actual
denied scope belongs to the callback's original registration snapshot. Merely
having a handler or a thread ID is insufficient. Foreign or mixed control
retains connection-wide failure; caller-local denial does not poison unrelated
turns. This snapshot is classification evidence, never a new work admission or
execution authority. Tests use native PostgreSQL leases and an owned stdio echo
peer; no Codex binary, credential file or provider call is exercised.

### Withdrawn de-identified saves

A withdrawn pre-COMMIT save releases its privacy lease only after known native
rollback. Failed rollback may arrive inside the child's cancellation carrier;
that original cleanup debt and actual caller withdrawals remain composed, and
the original privacy lease stays held. Writer Task refusal before transaction
acceptance instead closes the unstarted operation and releases only that unused
lease. Native tests persist synthetic evidence through actual storage/PG before
rollback and separately confirm the healthy rollback and refusal paths. They do
not certify production patient data or whole-Agent readiness.

### Reservation repair and quarantine transfer

Post-commit reservation repair uses the original runtime owner/token CAS. An
UNKNOWN acknowledgement, even carried by the repair Task's cancellation, is
terminal evidence: a second CAS miss cannot turn it into a successful repair.
Ordinary withdrawal is deferred through mandatory repair, then reported using
the actual original cancellation. Canonical admission closes refused unstarted
operations; accepted repairs are joined even if later publication fails. The
existing durable-writer safety latch fences subsequent admission and owner
release after uncertain repair, without another ownership registry. Finite
outer composition retains opening and repair failures; ordinary opening-error
priority remains compatible with existing callers.

Quarantine fences delegated spending synchronously but retains the exact hold
until the refund acknowledges success. The same ordinary release owner admits
the refund before quarantine publication. Only accepted publication transfers
that exact Task to the reaper; refusal leaves its existing owner available for
terminal joining. Inner ordinary admission uses the same canonical primitive.
Local PostgreSQL ledger peers establish effects and lost acknowledgements, not
real funds, production wallet acceptance or Agent READY.

Paired Hold probes are lazy owned operations at every consumer. Partial Task
admission joins accepted peers before backend retirement; later peer control
and actual withdrawals survive finite terminal selection. Failed same-cluster
preflight tests do not establish successful independent-cluster Hold boot.

The original removal withdrawal collector also governs exceptional exits,
not only its final success/reconciliation tail. A later quarantine-refund
admission refusal therefore preserves the already-observed caller cancellation
without appending it to the shared refund source. The public durable-shutdown
observer uses the same finite isolation policy beside retained repair control;
its cancellation neither cancels nor replaces the original completion owner.
Canonical Task observation supports this borrowed policy explicitly: actual
caller withdrawal returns immediately, while a successful completion signal
avoids replacing a cancelled source with shield's synthetic cancellation. The
default remains an owning physical join; borrowing cannot forward or own a
pending cancellation request.

### SDK retry and normalization boundaries

Non-stream OpenAI/Anthropic/Ollama SDK operations share the existing native-response
owner across their SDK attempts. The HTTPX `send` boundary records actual
transport, eager-body and async-observer control before SDK normalization; a
retry checks that same operation's original control before dispatch. This is
per-operation evidence, never client-wide poisoning or new work authority.
Fresh caller scopes can reuse the same healthy shared client. Streaming keeps
its existing explicit acquisition/transfer boundaries; private/temporary SDK
client-lifetime inventory is a separate acceptance requirement.

Ollama's actual embedding, chat, raw-request and catalog/capability producers
enter that same operation owner before SDK error normalization. Catalog owners
span both the initial listing and later per-model metadata requests. A SDK
wrapper that suppresses an exception cause, or a capability probe that would
otherwise return ordinary unavailability, cannot consume the owner's original
native control. The measured localhost cases cover installed Ollama 0.6.1;
they are not authenticated generation or production model acceptance.

The [official Python SDK retry contract](https://developers.openai.com/api/reference/python#retries)
documents configurable automatic retries. Installed OpenAI2.46.0 and Anthropic
behavior is measured separately against localhost with real PostgreSQL ACK-loss
receipts, including independently produced original receipts and actual
cause-bearing Task cancellation. These tests make no paid provider requests
and do not claim newer SDK transport/error contracts were exercised.

HTTPX may close an acquired response while still handling a response-observer
failure, before that failure reaches the SDK retry boundary. The same native
response closer therefore uses canonical admission, retaining the exact
response/Task-none debt and closing an unstarted coroutine on refusal. Accepted
native closers and the finite response inventory preserve original body,
retirement and actual observer-withdrawal receipts through isolated composition.
Private close debt does not mutate a shared source exception. Loopback SDK
cases cover both the underlying response close and the actual SDK retry path
with refused inner cleanup; they are not public-provider acceptance.

Finite original retention and isolation are the canonical physical-close
defaults, including outer HTTP-body and adapter stream finalizers. Plain
`GeneratorExit` is iterator-close protocol, not an independent failure to
promote over actual observer cancellation. A control-bearing `GeneratorExit`
still remains original evidence. Failed native retirement keeps its exact
resource and accepted closer on a private debt carrier, never on a shared
source exception; later shutdown observes that same attempt without retrying it.

Core signal terminal/admission handles explicitly borrow their dispatcher-owned
operations. Withdrawing an ACK observer does not cancel a dispatch; explicit
handle cancellation remains available for that purpose. Restart wake consumers
retain original enqueue/ACK control in the feature's existing bounded background
failure owner and fence later wake retries rather than treating UNKNOWN as
retryable absence. These tests use actual Core handles, Agent constructor/task
components and native SQL fault fixtures, not cognition, Agent READY or a host
restart. This does not change or certify standalone SDK consumers outside Core.

An ACK observer's withdrawal does not end its borrowed producer's lifetime.
The existing in-flight row guard survives until the original producer finishes;
its completion callback retains late native control in the existing Feature
owner. Feature disable/re-enable does not erase that pending guard. A replacement
Feature also checks the Agent's existing original control before retrying, so
instance replacement cannot turn retained uncertainty into undelivered absence.

Pending restart rows use that SAME guard set on the existing Agent owner.
Feature instances borrow it; replacing a Feature while its original dispatch
is still pending cannot create a fresh retry namespace. The original producer
and ACK callbacks settle entries in this shared set, not a parallel task index.

Durable cognition settlement registration is an awaited admission boundary.
Task allocation, request binding and callback publication refusal retire the
exact original request generation before returning; an accepted idle barrier
is cancelled and physically joined first. A partially published callback is
removed from the original dispatcher owner. If registration retirement itself
fails, finite isolated composition keeps the opening and cleanup failures plus
the exact Agent/request/generation debt instead of claiming Stop completion.
Constructor/SQLite registration tests establish this finite component boundary,
not distributed Stop, Agent initialization or durable ACK/NACK acceptance.

Invocation child admission applies the same boundary: canonical Task refusal
closes the unstarted operation, and binding/callback-publication failure cancels
and physically joins the exact accepted child before registration cleanup.
Binding rollback removes only its own operation/callback; the caller retains
physical ownership. An abandoned admission cannot resolve completion waiters as
successful execution or release a prior nested registration's reference.

A fired durable-owner monitor timer is not liveness after Task admission or
callback publication fails. Refusal schedules a bounded retry. An accepted
monitor stays in its existing owner slot; the retry observes that SAME Task,
without replacing pending work, and harvests it after physical completion if
its normal callback could not be published. Native ledger/component tests
exercise the cleanup-only owner CAS and preserved lease token, not cognition
execution or initialized Agent readiness.

Original Task acceptance precedes callback publication. Opted-in creators use
one caller-local `OwnedTaskAdmission` cell, not another registry. The canonical
wrapper's start gate also enforces this order with eager factories: native
allocation returns the exact Task into that cell before bookkeeping can fail.
Canonical publication refusal closes the unstarted body and terminates its
accepted wrapper with the original refusal; it is not a native commit outcome.
Agent/global and dispatcher ownership retain that same Task. Their shared
idempotent finisher harvests control before retiring bookkeeping, and delayed
callbacks cannot clear a successor monitor.

Shutdown's physical monitor join uses that SAME terminal harvester before
clearing its slot. An unpublished Agent completion callback cannot make native
control disappear between the first failed shutdown and a later retry. Restart
delivery's exceptional join likewise invokes the existing Agent finisher on
each original accepted Task before releasing its row reservation: replacement
Features see the same source control, not just the old instance's local latch.
Only original Task errors enter that shared owner; observer withdrawal remains
part of the caller's finite outcome.

Restart wake sweeps reserve the Agent's same pending-row set synchronously,
before any stamp or headless-delivery await. One reservation carries one
idempotent release closure through producer and ACK completion. An accepted but
unreturned Core dispatch, or a failed ACK publication, is joined by its existing
async delivery owner without cancelling the borrowed dispatch. A late callback
from an older reservation cannot remove a newer reservation.

The invocation decorator and Kite endpoint share child admission/binding and
exact-generation retirement. Failed admission is ABANDONED even after ordinary
HTTP error normalization; accepted children physically join first. Failed
registrar cleanup retains the actual Agent/request/generation debt with the
opening and cleanup originals. These constructor/SQL component checks are not
full Kite evidence or initialized Agent acceptance.

Google and Vertex model catalogs, including later SDK pages and discovery-service
callers, run inside the canonical GenAI response owner. Supplied route clients
are borrowed; original native control cannot become an empty/cached catalog.
Loopback API-key-mode protocol tests do not certify authenticated Vertex ADC,
provider availability, or private-client lifetime retirement.

Failed Hold admission keeps both the actual read failure and exact-token native
rollback outcome. Local pending-admission bookkeeping can unwind after release,
but that is not a native ACK: the existing durable-writer latch retains release
control and fences fresh claims. Finite outer composition isolates the read
observer from that shared writer source. Native tests exercise both a claimed
lease and an activated initial reservation, preserving attempt-neutral release;
the volatile sidecar is an explicit private component input, not full ingress
or privacy-policy startup certification.

An isolated config transition owns heartbeat and hook admission as one finite
lifetime. Canonical receipts retain accepted Tasks even if callback publication
fails; an already-failed start-gated hook is joined, not cancelled into a new
receipt. The hook settles before heartbeat renewal stops, and independent hook
failure cannot bypass heartbeat stop/join. Original cached Task control survives
another observer retrieving a cancelled Task first. These component tests use
real SDK JSON-RPC and native stores, not whole-Agent READY acceptance.

Semantic maintenance keeps a handled worker error after successful diagnostics
as well as during diagnostic failure. Successful lease retirement preserves the
ordinary status return; failed retirement/admission or actual observer withdrawal
composes the worker and cleanup without rewriting either original source graph.

Completion observation is separate from physical retirement. A failed completion
callback registration or removal can carry native control even when the original
Task physically succeeds. The canonical borrowed join retains removal evidence
before returning caller withdrawal without adopting or cancelling its producer.
Native inventories, resident Feature/Health/Scheduler consumers, private SDK close
owners and SQLite drain joins retain that independent observation. Successful
physical close still releases its actual resource; observation control does not
invent a second closer or phantom physical debt. Iterator terminal readers join
both the original producer and its original cancellation observer before composing
their finite outcomes. Repeated withdrawal cannot interrupt the same unwind twice.

Shared service/private-client latches retain native observation control, not a
previous caller's cancellation. Each finite caller receives its own actual
withdrawal together with the original source evidence. Later uncancelled readers
see the retained source control without inheriting an expanding observer history.
Tests use actual local SDK pools and original native PG/SQLite operations, not
authenticated providers or inference.

Provisional onboarding, scheduler rollback, unpublished agent cleanup, name release
and cap-slot retirement use a retained lifecycle-operation record and the canonical
Task admission receipt. Accepted original cleanup is inventoried before later
admission can fail; refused coroutines close without replacement attempts. The
existing admitted name roots failed private cleanup and cannot be reused merely
because its Task is terminal. A cap-slot retirement must settle before name release.
The cap-slot fixture is declared component input, not signed spawn/budget acceptance.

Feature disable/remove rollback and config recovery cannot reactivate an original
generation across retained native control. The common safe-mode transition marks
integrity uncertain before awaiting independent cleanup and preserves original
native failures through context-rendering boundaries. Subsequent activation and
READY seams refuse while that uncertainty remains. These are component recovery
proofs, not whole-Agent READY or deployed recovery acceptance. Private host-ingress
retention, isolated-runtime terminal admission and the wider recovery/consumer
inventory remain subject to the cumulative independent review ledger.

Finite teardown evidence is not an unbounded worker history. Feature owners keep
one strongest completed-worker receipt; their current terminal join separately
retains its accepted observations and actual caller withdrawal in an isolated
carrier. Health and scheduler do the same, without re-notifying an already
harvested physical result. A close-owned interruption of an ordinary SQLite drain
is not cancellation of the close caller. Native inventory debt also belongs on a
finite carrier, never appended to the original shared receipt.

A withdrawal can carry a separate original native receipt from earlier work.
Private LLM close owners retain that explicit native source for later readers,
not the current caller wrapper. A cancellation which is itself the sole native
receipt cannot be discarded as ordinary withdrawal. Original resource owners
remain unchanged; replay of control never starts another physical closer.

Failed initialization enters the same retained private cleanup as failed batch
publication. Its actual candidate remains on the name admission before withdrawal.
Prepublication rollback likewise inventories its one original attempt and retains
failed-resource debt. Final name-release refusal cannot replace the opening and
rollback evidence which made that name unsafe to reuse.

Contribution preflight fences boot registration, runtime activation and package
enable on native uncertainty. Context suppression still removes stale optional
prompt bytes, but cannot turn native failure into successful privacy recovery.
Synchronous callers latch in-memory Safe Mode and original control without
inventing an asynchronous owner; the async lifecycle persists the restriction.
Registry quarantine continues independent withdrawals and retains native failures
while ordinary third-party error details remain redacted. These remain component
proofs, not whole-Agent or deployed privacy-transition acceptance.

Native HTTP custody recognizes both HTTPX transport families. Current OpenAI
and Anthropic SDKs use HTTPX 2; Google and Ollama still use HTTPX 1. Both response
types share the same original physical close owner and guarded body protocol.
A transport major-version change must not silently bypass request admission,
response acquisition or physical pool retirement. SDK fixtures use their actual
required transport, while the older-family coverage remains independently live.

Spawn's final cap/name retirement returns actual finite withdrawal evidence,
not a boolean or a manufactured cancellation. The public and direct-test tails
save their body outcome before awaiting release and compose independent release
errors without altering the original source. Successful publication semantics
and the existing physical slot/name owners are unchanged.

Canonical isolated compositions privately record their native source projection.
SafeMode latches retain only that source projection; current observer withdrawal
remains in the finite caller result. Unmarked genuine source cancellations and
source groups stay intact, including their native cause. An arbitrary similarly
named exception attribute cannot grant this provenance. This is evidence
projection, not an authority grant, replacement closer or reconciliation ACK.

Before selecting/acquiring a PostgreSQL native path, a trusted observer whose
eager child has not yet published a join relationship yields at most one
cancellable scheduling turn. Actual TaskGroup membership or direct/gather join
edges then authorize observation; inherited context alone still does not. No
global task factory, foreign frame inspection or task scan is installed.

Training distinguishes the current physical release attempt from an operational
submission/compensation failure. Native physical/admission uncertainty retains
its exact owner; an ordinary physical release failure remains retryable even
when the finite result also reports an operational native source. SQLite close
deadline/drain paths retain distinct delivered withdrawals without extending the
original deadline. PostgreSQL COMMIT/rollback exits classify and compose private
evidence without appending caller cancellation or rollback debt to a prior source.
The native tests use real local PG/SQLite effects and declared training/spawn
seams, not authenticated provider billing, signed genesis or deployed acceptance.

Spawn admission covers the original Task's creation and publication as well as
its body: a refused recipe is closed, an accepted Task is recorded before any
await, and the exact cap/name admission is retired even if the body never starts.
Release joins use actual delivered withdrawal objects, never a pending cancellation
count. Batch readiness carries those objects in a finite per-call collection.
Best-effort published readiness may consume an ordinary hook cancellation, but
never one carrying native execution control.

PostgreSQL transaction entry settles eager lineage before selecting even a borrowed
operational connection; inherited context cannot start a native transaction on an
unenrolled preexisting lease. Pool adapters and nested savepoints isolate their
finite failure evidence just like top-level exits. Advisory retirement debt is a
private carrier even when physical close raises the very same original source.
Core diagnostic and commit-classification wrappers forward authenticated source
provenance: current observer withdrawal remains finite, while shared SafeMode and
shutdown latches keep source-only evidence without editing genuine originals.

A refused native closer's fresh debt receipt explicitly owns its original
admission error even when no Task was accepted. Raising that receipt must not
clear the explicit cause. Published-ready rollback likewise carries actual
observer withdrawals in its finite canonical composition, without reconstructing
cancellation or promoting it into shared native-source evidence. A later,
uncancelled shutdown reader reports source control, not an earlier close caller's
withdrawal; the original finite close Task retains that exact withdrawal.

All four spawn rollback phases use original admission receipts and a finite
withdrawal collection, in receipt/roster/runtime/witness order. Failed rollback
keeps its restrictive handoff and live-resource inspection; a refused phase
cannot authorize another spawn or claim that the child/hold has retired.
Background shutdown keeps one strongest source through private metadata carriers,
not completed-worker exception history or writes onto another operation's source.
Advisory cleanup records and joins the accepted original closer even if its
callback publication fails. Whole-agent shutdown separately retains its current
caller's finite evidence without publishing that caller history into shared state.


Tool-effect operation closure also certifies pre-claim work. A required audit
can become uncertain before any business claim exists. The original native
terminal writer persists that uncertainty in the operation latch without
inventing a claim or changing an acknowledged business result. An operation key
is single use. Both interrupted OPEN and completed CLOSED operations require
reconciliation on reuse through `admit`, including claim-free and NOT_EXECUTED
attempts. A physical CLOSED row cannot certify that the original caller observed
its COMMIT acknowledgment. Removing a refusal or restarting cannot reopen that
key. A new explicit intention receives a fresh key; it never supersedes the old
attempt.

The one supersession is `readmit_claim_free` (#4091), for a self-fenced inbound
A2A wake whose durable delivery the dispatcher re-claims. It never reopens a
CLOSED row. It hands an OPEN key to a new attempt only when the key is unlatched
and has no claim other than NOT_EXECUTED, decided from durable claim counts read
under the operation row lock in the same transaction, never from a caller's
acknowledgement. Its authority is minted only by the dispatcher's durable
cognition route from a lease it has just claimed again for one of the three
native A2A cognition consumers. That re-claim does not prove the fenced
attempt's route has settled: a lease can be recovered from an owner whose host
slept while its route still ran, and a route that ignored cancellation is
retained past its lease. The dispatcher therefore mints no authority while any
other of its routes for the same delivery or the same key is unfinished, in
flight or retained. The store supersedes only an attempt its own journal
admitted in this process, since only this process sees its own routes end; an
attempt admitted by another process, or before a restart, keeps the refusal. The
authority names one key, is spent by its first use, and the same transaction
re-checks its lease against the durable delivery ledger. The authority is spent
by the turn's admission even when it was not needed, so a nested admission that
inherits the turn's provenance cannot supersede the turn. Re-admissions per
delivery are capped by `KESTREL_TOOL_EFFECT_MAX_CLAIM_FREE_READMISSIONS`
(default 5), counted by the delivery's attempt number, and each one is logged.
Supersession assigns a fresh attempt ID; the old attempt's claim, settlement and
fixed terminal writer all compare their attempt ID under that row lock and fail
as superseded, while an old claim or CLOSED write that took the lock first makes
the readmission refuse. Every refusal is a reconciliation requirement, so the
delivery fails exactly as it did before.

When a retained route (one that outlived its dispatch after a lease loss or a
cancellation it did not honour) finally settles, its release through
`release_durable_delivery_after_task` re-arms the started consumer's drain from
the row's persisted retry deadline. Both earlier scans saw that row leased and
armed nothing; there is no periodic sweep behind them.

Finite composition preserves the public SDK ResourceOutcomeUnknown type and
the first uncertainty diagnostic in a fresh envelope. Its explicit cause keeps
all original errors; the originals' causes remain immutable. Native control
and explicitly preferred caller cancellation retain their existing priority.

Codex request publication stays behind the original accepted Task's gate until
cohort and request/active-inventory publication succeed. A refused publication
cannot dispatch the tool. The physical wrapper owns scoped completion reporting,
which cannot hide behind a failed payload gate or Task callback subscription.
The exact accepted Task remains in its original callback cohort and settles
before that cohort retires. The adapter joins the cohort even when inventory
publication failed; ordinary scoped failures do not retire a foreign thread's
shared connection.


Journal seal follows physical native completion, including required audits that
have not created business claims. The privacy coordinator owns one canonical
join routine. Journal closure joins its actual admitting Task's accepted native
descendants without retiring borrowed outer privacy backing or joining its
ancestors/unrelated cohorts. It harvests original native control and retirement
debt even when a descendant completed before closure began. Ordinary errors
from task ancestry do not establish this journal's business uncertainty. General
privacy cleanup still joins outstanding owners without replaying handled errors.
Only then does the fixed original terminal writer
capture and persist operation uncertainty. The final privacy retirement reuses
the same join routine and additionally waits for its physical writer.

An owned Task can supply a synchronous completion publisher. The canonical
physical wrapper invokes it outside the payload start gate, after settling the
body, even if Task callback subscriptions failed. A publisher's failure retains
all original causes in a fresh finite envelope. Declared async functions,
callable objects and async generators refuse before native allocation. Deferred
return values fail clearly; they cannot silently leave completion unobserved.
Codex stores the original publisher/caller snapshot with its exact accepted Task
in one inventory. It does not depend on fallible duplicate Task metadata or a
second callback subscription. Connection retirement harvests that same publisher
if cancellation prevented the Task from taking its first step. A caller snapshot
used to classify a scoped refusal still confers no business authority.

After an inline tool returns, a failed Codex reply is delivery uncertainty.
The original physical completion owner publishes it to the journal captured at
registration and to the original handler's terminal latch, independently of the
resident reader's context or a turn event consumer. It blocks a later live
effect and survives operation closure without changing confirmed claims or
successful required audit rows. The original send error remains explicit.

Stream-journal exit and source close use immutable finite observation composition.
An original native closer error cannot acquire GeneratorExit or another finite
observer's cause in its own original graph.

OwnedTaskHandoff owns a finite native outcome through delivery. Streaming
producers keep its handoff active until consumer advance; non-streaming journal
returns keep that same handoff active through journal retirement. If retirement
raises before the result reaches its consumer, both the native source and the
original caller withdrawal remain explicit. The handoff grants no work authority.
Every source graph, including ordinary SDK unknowns and cancellation, stays
immutable when the consumer itself fails; the canonical observation composer
retains the finite delivery error separately.

A fresh explicit intent must pass its original caller's live/native-scope and
uncertainty checks before durable admission. Admitted same-input nested turns
share one live uncertainty fence in both directions, while retaining distinct
durable operation keys. No copied context or unrelated task acquires authority.
The live fence also observes already-completed native controls through the same
original-child selector used by journal closure. It projects physical sources,
not a finite observer's withdrawal or ordinary foreign consumer failures.

Claim admission and protected pre-body audit use the same reconciliation
classification as Root closure. A native COMMIT acknowledgment or retirement
failure reaches the live journal latch before an enclosing feature can catch it
and request another effect. Known validation refusals remain recoverable. Claim
counts reflect the actual SQL outcome; uncertainty never invents a business claim.

Operation uncertainty includes the Root's original SDK unknown-outcome, native
commit outcome and unresolved native retirement debt, even if no individual
business claimant populated the live uncertainty list. Known claim-free
precondition refusals retain their known classification and can be followed by
a new explicit intention. They never authorize implicit reuse of the closed
operation key or invent an uncertain business claim. Aggregated denial scopes preserve exact
original scope identities and membership; finite composition does not promise
a particular ordering for independent source errors.

A journal publishes its own qualifying terminal into that shared live fence
before its first retirement await, after joining native owners, and if the
terminal writer fails. The fixed writer derives its persistent latch from the
same fence. Claim-free SDK unknowns therefore cannot close a nested operation
and then resume an unfenced parent, even on the same original Task or while
native retirement remains pending. Repeated publication retains one original
terminal carrier; known refusals remain recoverable.

An independent input detaches inherited business context only when no original
native privacy lifetime belongs to its executing Task and the canonical request
registration/bound-operation inventory proves that exact Task owns its active
delivery. Registration records its original Task weakly; a copied generation or
an agent-global active projection grants no such ownership. Actual nested native
members retain their parent's fence. Matching copied retry ids/generations also
cannot reuse a live journal from another Task: a fresh input must readmit the
original durable key and honor OPEN/reconciliation and input-conflict refusal.
Publishing a request-operation binding also requires an original active owner;
a copied requester cannot add itself to that authority-bearing inventory.
An original requester may explicitly capture a revocable binding publisher for
its response driver. The iterator publishes its actual producer before opening
the payload gate. The same inventory pairs that producer with its cancellation
task, so Stop retains the existing final-item/cleanup handshake. Publication
uses the captured delivery's cancellation generation and expires with that
registration; it grants no input ownership to the foreign response driver.
Chat and bridge capture the same stream-binding callback at original request
registration. Neither deferred serializer may publish from copied context after
the producer has started. Both publish the actual producer and its existing
Stop watcher before opening the payload gate.

The original owned-task completion receipt snapshots the physical Task outcome in
the creator's first done callback, including cancelled outer completion wrappers.
A body diagnostic cache cannot replace that result, and a foreign native await
cannot erase it for a later lifecycle join. The original retain-originals policy
still controls ordinary cancellation normalization. Observation-publication failure
is explicitly caused by its original error; pending Stop requests do not convert
a synchronously raised publication cancellation into a private interrupt. Repeated
owner joins preserve independent failures without repeating physical source close.

An original admission token authenticates private cancellation at source entry,
unwind and watcher handoff. A request count or prior close alone cannot erase a
distinct physical cancellation. If the original terminal-capture callback was
refused and cancelled completion cannot be reconstructed after native consumption,
the same receipt/Task retain unobservable-completion uncertainty and retirement
debt. A later source close cannot prove that lost completion ordinary or settled.

Dispatcher error suppression uses the shared terminal-delivery classifier,
including original SDK and audit uncertainty through cancellation causes and
exception groups. Monitored withdrawal and lease renewal join the original
worker before applying that rule. An uncertain effect cannot become a proven
no-op or acknowledged turn. The same rule governs persistence, post-commit
repair and outcome-log loss; the existing bounded writer latch retains only
original terminal sources, without finite observer history. Core authority
classification remains separate: a terminal tool failure grants no authority
and does not by itself revoke a resident runtime. Cognition's existing typed
reconciliation result still maps non-Core terminal failures to the public
content-free failed result before durable settlement.
A completed cancelled cognition task is harvested before reading its physical
result, because native `Task.result()` can consume its original cancellation
cause. Successful results still share the canonical completion observation.

Owned gather retains late sibling terminal delivery through the shared rule,
even after a successful FIRST_COMPLETED winner or an earlier ordinary failure.
A cancellation-shaped SDK/audit source is not ordinary sibling cleanup.
Typed cognition failures and Stop dispositions are constructed by the same
failure-result factory that schedules their audit. The queued and returned
result have the same identity until public normalization, so the original
terminal audit is submitted once without exposing private reconciliation data.

Tool-terminal source projection honors authenticated Core source provenance.
An explicitly source-free Core admission refusal after a healthy journal COMMIT
remains a finite observer result; scanning its leaves cannot make it a native
writer failure. Additional non-Core SDK/audit or reconciliation sources are
still retained exactly, including when independently composed with that finite
refusal. The foreground observer keeps the actual committed/refused evidence;
only genuine native sources enter the shared writer latch.
