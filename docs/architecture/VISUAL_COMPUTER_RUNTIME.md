---
type: Architecture Spec
title: Governed visual computer runtime
description: Governed provider-neutral visual runtime source, local browser delivery boundaries, and remaining remote and product acceptance gates.
resource: /docs/architecture/VISUAL_COMPUTER_RUNTIME.md
tags:
- docs
- architecture
- architecture-spec
timestamp: '2026-10-26T00:00:00Z'
status: implementation-candidate
owner: architecture
canonical: false
generated: false
privacy: public
---

# Governed visual computer runtime

`VisualComputerFeature` owns `/api/visual-computer` and its console Computer
panel. It is independent of the legacy `ComputerUseFeature` host file/shell
grants. Default configuration exposes no visual tools or routes.

The host loads environment factories from
`kestrel_sovereign.environment_providers` and computer factories from
`kestrel_sovereign.computer_drivers`. Entry points construct their own SDK
protocol with trusted private settings. No shell/local-host fallback exists.
The built-in `local-docker-browser` adapter ships in Core; its pinned worker
image must be built and verified separately. Registering its factory is not
evidence that its worker or Docker boundary is ready.

Enable only after installing the concrete driver and building its pinned
worker image. The local Docker image reference identifies the inspected local
image configuration digest; it is not a mutable tag or an implicit pull.

```toml
[features.visual_computer]
enabled = true
granted_actions = [
  "visual.admit", "visual.status", "visual.observe", "visual.act",
  "visual.stop", "visual.takeover", "visual.handback", "visual.release",
]
permitted_locations = ["local"]
max_lifetime_seconds = 1800
max_hourly_cost_usd = "0"
max_total_cost_usd = "0"
operation_seconds = 30

[features.visual_computer.providers.local-docker-browser]
docker_socket = "/var/run/docker.sock"
image = "worker@sha256:REPLACE_WITH_LOCAL_IMAGE_CONFIGURATION_DIGEST"
profile_id = "offline-v1"

[features.visual_computer.drivers.local-docker-browser]
docker_socket = "/var/run/docker.sock"
```

Only a current explicit sovereign API-key credential is admitted. Cookie, JWT,
peer, unattended and delegated callers have no visual grant. The host derives
tenant/principal/acting-agent from the original selected agent, never JSON,
resource names, causation frames, URLs or a submitted OperatorContext. The
request context, current credential, exact feature generation and visual grant
are checked at operations and private delivery through the shared host
capability and outer ASGI transport gates. Full raw-data privacy policy applies
to views, observations, takeover and handback. Stop and physical release return
only minimal safety acknowledgements and remain usable in volatile modes.
Remote environments also need current processing/destination policy; no remote
provider is enabled by these local settings.

The original agent's AsyncDatabase stores encrypted request constraints,
accepted quote, resource lease, private connection, session, current frame
metadata, original action intents and receipts. Screen pixels are response-only;
raw recording is disabled. The existing offline key-rotation registry rewraps
the visual envelope root. Missing or incorrectly keyed original custody fails
closed. Single owning host-process semantics match the existing artifact
service; this is not a distributed authority registry.

Admission commits the request and exact accepted quote before acquisition.
Pending physical leases can open a driver, but only a subsequent provider
inspection proving ready enables interaction. Unknown acquisition/open outcomes
retain the original request/session/quote/connection and require explicit
`POST /requests/{request_id}/reconcile`. A released request is a tombstone and
cannot silently acquire another resource. Reconciliation never extends the
original lease lifetime.

Each action requires the current frame, epoch, original action ID and a deadline
within both the current grant and operation bounds. Acceptance is persisted
before input. Reusing an action ID with changed input conflicts. Accepted
uncertain input cannot be replayed; use
`GET /sessions/{session_id}/actions/{action_id}`. A fresh host process fences
normal input until `POST /sessions/{session_id}/reconcile` verifies the exact
accepted session and all unknown actions have been resolved. A replacement
worker cannot be adopted through a reused resource name.

New host action acceptance records a preparation before the one-shot durable
dispatch CAS. Original authorization, session/lease/epoch and the accepted frame
revision are checked again after that CAS and before the driver is entered.
Preparation alone permits no input: an interrupted preparation can become an
exact `denied` receipt during original-ID status reconciliation. A known local
failure after acknowledged dispatch CAS but before driver entry also records
that no input was dispatched. Legacy receipt-less records and a lost dispatch
checkpoint acknowledgement remain dispatch-possible; they are never replayed.
A generic driver conflict, timeout, cancellation or invalid receipt is not
proof of no effect. The browser worker journals exact negative receipts for
its authenticated synchronous pre-effect refusals, including stale frames and
epochs. Status reconciles those receipts using the original action ID; input
resumes only after unresolved actions have terminal receipts.

Agent and manual input have distinct original result owners. Before consuming
a manual frame, the host authenticates the full human request, installed
consumer lease and pixel-free frame against the same encrypted action, private
lease and session rows under both current input and view grants. Its fixed
negative-result owner retains the original database, key, privacy holds and
ciphertext CAS through native writer completion. Global turn retirement permits
only that original, physically joined no-dispatch fact to clear the pending
projection; it grants no ordinary SQL, input, observation or delivery. Later
frame clearing or control changes do not erase this historical fact. Agent and
human owners cannot settle each other's rows or facts.

The Docker trace includes nested manual action RPCs and marks input possible
before the first partial stdin write. A partial send or lost acknowledgement
stays unknown. When the complete original RPC reaches the worker after Stop or
handback, the worker authenticates its originally issued consumer lease before
journaling a pre-effect denied receipt; current lease eligibility is still
checked before any input or repeated act delivery. The host uses the published
SDK required by `pyproject.toml` and pinned in `uv.lock`; each worker image has
its own normal-index dependency input and hash lock. Core successor
review, CI and actual merged-base host/worker acceptance remain release gates;
SDK installability does not establish Core product readiness.

The default limits are 256 active or unresolved requests and 4096 retained
actions across an owner's live sessions and unresolved released sessions.
Terminal action payloads are reclaimed only after verified physical release;
unknown actions and uncertain leases keep both custody and their capacity
charge. Released requests retain immutable encrypted constraints, original
session/owner/lease bindings and their IDs in the same canonical request row.
Obsolete connection, frame and control derivatives are removed. A released
session cannot accept input, control, reconciliation or new action IDs, even
when its terminal action payloads were reclaimed. Exact-ID request lookup
retains its tombstone; ordinary lifecycle/operator listings scan only active
or unresolved custody. Minimal anti-resurrection request history necessarily
grows with distinct released IDs; these live-capacity bounds do not claim a
bounded lifetime tombstone store. Raw pixels remain response-only.

The operator view shows custody phase, controller, epoch, resource state and
reconciliation requirements. Stop fences input cooperatively. Takeover drains
or reconciles accepted work through the driver's priority control path and
suspends agent observations. Handback is explicit, advances the epoch and
requires a new observation before input. Physical release is a distinct
operation; timeout, failure and lease expiry do not prove physical cleanup.

A lost control reply leaves the original control request pending in encrypted
custody. Retry that SAME request ID and input under current authorization.
The existing worker returns its recorded successful receipt without applying
the control twice, after checking the original owner, lease, driver and epoch.
Worker-side reconciliation requires that exact resulting session to remain
current and unexpired. A later transition, changed input or unknown original
close cannot become a successful old worker receipt or restore an older input
epoch. A cached host acknowledgement is an original factual receipt; it does
not establish current readiness or permission for further input.
Safety calls consume no normal action/history slots. Lifecycle withdrawal
fences retained sessions, while periodic maintenance releases expired or idle
original leases. Uncertain cleanup retains its lease/connection for retries.

This milestone's host and persistent-storage tests use bounded SDK driver
doubles and actual server authentication/routing. They do not establish real
Docker, remote-provider, human interactive transport, network-egress, workspace
transfer or full epic readiness. Concrete driver and product composition must
supply those measurements. Offline browsing stays explicitly gated from network
access until active-call egress holds the exact originating authorization lease;
autonomous browser authority is not inferred from attribution.

## Active-call egress and priority safety

A concrete network adapter may accept the trusted `EgressGuard` callback in
`visual_computer.egress`. The runtime activates it only while one original
`driver.act` RPC is running. Each borrowed gateway task presents the exact
session/owner/lease/epoch/action ID, holds the callback context through socket
and reply cleanup, and calls its synchronous check before each network effect.
The callback does not mint an OperatorContext, consult causation, acquire a
replacement privacy lease, or survive the originating RPC. The runtime revokes,
cancels and physically joins accepted gateway tasks before that original lease
exits. Job counts and grant/action deadlines are bounded. These host hooks are
not proof that the concrete gateway's DNS, redirect, transport or destination
policy has passed its separate production tests.

Priority Stop and release retain exact binding, freshness, current grant,
capability and boundary checks, while bypassing fresh privacy/authority read
admission. Otherwise a queued privacy writer could wait for a blocked action
while Stop waited behind that same writer. This exception returns no raw data
and is never registered as a raw-operation lease: nested observations still
acquire the ordinary gates and satisfy the complete privacy policy. Artifact
erasure keeps its existing admission behavior.

Workspace transfer uses the same original host operation boundary but requires
a verified paused session with no controller and the exact current control
epoch. A new control intent invalidates that transfer's synchronous check.
Observation/model operations continue to require a ready agent controller.

`visual_plan(session_id, prompt)` invokes `VisualInference` using the original
bound caller and the agent's existing LLM service. An optional trusted
`visual_model` setting selects an explicit model; model input cannot override
that selection. The authenticated `POST /sessions/{id}/plan` accepts only
`{"prompt":"task text"}` and uses the same operation. An optional trusted
`visual_request_options` mapping carries SDK reasoning or native `raw` options
through the existing adapter, and requires an explicit configured visual model.
It is not accepted from a tool task, page, model output or HTTP caller.
Current processing privacy forces the existing router's local
policy when required. The result contains one host-generated, observation-bound
ActionRequest or a finished answer. It does not automatically submit input;
execution and original-ID status reconciliation use the existing action tools.

`visual_computer_step(session_id, action_id, prompt)` plans one action and submits
it within that same original caller operation. The caller supplies a stable
`action_id`. A native, current admission first claims that ID in the existing
encrypted action table and waits for the original transaction COMMIT and reset
acknowledgments. Only the exact original step owner may plan and promote that
claim into the ordinary prepared-action and one-shot dispatch path. Inference
holds neither a SQL transaction nor the session lock, so priority Stop can
fence it promptly. Both OBSERVE and ACT remain current through model and driver
I/O; ordinary tool security policy still applies. No new grant, queue or store
is introduced, and the current claim writer has no late-result privilege.

The claim binds the original owner/session, prompt and host model/configuration
facts. A repeat checks the same row before inference: a terminal SDK receipt or
host no-action result is returned, while planning and uncertain dispatch remain
UNKNOWN and are never planned or typed again. The one exception is a plan that
the step's own owner saw fail before any proposal was bound: that step ends
`failed` (below). Changed prompt, configuration or
source facts conflict with that original ID. Real input reconciliation also
requires STATUS; returning an already terminal result does not. A host no-action
result is a separate terminal fact with `receipt=null`, not an SDK input receipt.
Missing or uncertain claim acknowledgment admits no model or input. Absence by
itself is insufficient: a replacement must win a fresh atomic INSERT and native
acknowledgment against every original writer. A committed planning intent stays
charged across restart, Stop and physical release. Terminal payload reclamation
follows the existing verified-release rules; unresolved ownership is not freed
from task completion or inventory absence. The existing 15-second action
proposal, frame, lease and original operation deadlines remain unchanged.

A step whose plan fails before a proposal is bound ends `failed` (#4709,
rulings rv-4709-1, rv-4709-1a and rv-4709-1b; #4714, ruling rv-4714-1), but only when the live step
owner saw the failure and its type says how the plan ended. The owner writes `failed` under
the session lock, as a compare-and-swap against the planning record it
claimed, through its own native write mode, and only while no proposal is
bound. A failed record is not pending, so the session can take a new step.
The first call still raises its original error unchanged, unless writing
`failed` produced execution-control evidence (below). The same step ID
then returns `{"action_id", "state": "failed", "reason", "image_sent",
"receipt": null}` with `attribution: null` and `attribution_state:
"not_retained"`, and is never planned again; a new step ID may run. `reason`
is one of six values:

- `refused_before_dispatch`: the managed lease route refused the screenshot
  before sending it. Only this reason carries `refused_check`, which names the
  check that refused. A route-qualified pin never takes the lease route, so a
  pinned call reaches it only with a bare model name.
- `record_store_refused`: the model-call store refused the plan after the
  claim (see the model-call rows below).
- `provider_failed`: the routes the call tried are spent. Either every route
  the walk tried failed or was refused, or the preferred vendor's routes ran
  out and only unconfigured vendors were left, or the route the call pinned
  (a route-qualified model such as `openai:first`) failed or was refused. The
  LLM service marks exactly these three errors (`mark_routes_spent` in
  `llm/retry.py`), and only when at least one route was tried. A route
  refused inside the walk counts as tried, whether the vision gate refused it
  or its catalog lacks the model.
- `request_rejected`: a route answered the request with a 400 that
  `is_provider_bad_request` in `llm/retry.py` recognises: an
  `openai.BadRequestError` or an `anthropic.BadRequestError` whose own status
  code is exactly 400 (#4714, #4722). The service raises that at once
  without trying another route, whether the route was walked or pinned, and
  marks exactly that error (`mark_request_rejected`). Visual planning calls
  the non-streaming `generate_with_messages`, which marks it, as
  `get_response` also does (#4726); the streaming walks do not. Two kinds
  of 400 are not recognised and stay a route failure: a walked route falls
  through to the next route, which then receives the screenshot, and a
  pinned route ends `provider_failed`.
  - A subscription's plan-limit window, which wears a 400 though the request
    was fine. `is_plan_limit_error` recognises it, and it keeps its retry
    budget first (rv-4722-2).
  - A 400 from a library the predicate does not name: google-genai,
    Ollama's client, the Codex app-server and Claude Code.

  The managed lease route's 400 is marked too, at `generate_with_messages`'
  lease attempt (#4698), through the same predicate: the lease route raises
  it at once as `private inference route rejected the request; no cloud
  fallback was attempted`. Every other lease failure stays the route's one
  unmarked error. The streaming lease paths and `generate` stay unmarked.
- `proposal_rejected`: a model answered, but its output was not a valid
  proposal (over 64 KiB, or not the required JSON object), it proposed an
  action the session does not offer or a click outside the screen, or the
  action request built from it was invalid.
- `screen_changed`: the screen changed while the model was planning.

`image_sent` says whether the screenshot left this host during the plan, read
from the plan's own attempt rows: `none` when the plan wrote no row or every
row says `not_sent`, `some` when any row says otherwise, and `unknown` when a
row failed to write. `request_rejected` is the exception for a plan with no
row: the request went out, so with no row to say what it carried, the record
says `unknown`, never `none`. `proposal_rejected` and `screen_changed` are always
`some`, since a model answered. So `provider_failed` with `image_sent:
"none"` means no route took the screenshot, including the case where every
route was refused.

Everything else leaves the record planning and UNKNOWN, as before: the step
deadline, cancellation, execution-control and custody errors, a harness-owned
route failure, a route-selection failure (including a walk that tried no
route, because none was configured, every route was disabled or none was
local in a local-only call), the plan's own model-call timeout, a failure of
the second observation, any error that is not classified, and any failure
after the proposal is bound. rv-4714-1 keeps the harness-owned and
route-selection cases planning: a transport error does not show that the
harness turn ended, and the errors raised before any attempt are an open set
with no closed type to allow. If visual planning ever streams, the change
that makes it stream must mark the streaming walks under the same rules. The
write of `failed` is never assumed to have landed. If it fails with an
ordinary error, that is logged at WARNING by type only and the plan's own
error is raised. The record stays planning, unless the error came after the
write committed (the step's authority was withdrawn in that instant), when it
is `failed`; a repeat of the same step ID says which. If the native writer
refuses it (the compare-and-swap found other bytes) or its acknowledgment is
lost, that is execution-control evidence and reaches the caller in place of
the plan's error. The record is then what the database committed: planning
after a refusal, and `failed` when the write committed before its
acknowledgment was lost, which a repeat of the same ID reports. A planning
record that an earlier release left behind stays UNKNOWN; nothing sweeps it.
The record keeps its kind, `visual-step-v1`. `reason`, `refused_check` and
`image_sent` appear only on a failed record, so planning and finished records
are written exactly as before. Downgrading is
fail-closed: code from before #4709 cannot read a failed record and raises
`CustodyIntegrityError` for it. What that code then does with the session has
not been established.

Each proposal starts with a fresh driver screenshot and retains the original
session/grant/privacy operation through model delivery. PNG identity, dimensions,
byte count, epoch and freshness are checked before image transport. Every model
attempt uses the existing router, configured fallback policy, image folding and
finished-generation gate. Concrete model discovery must positively advertise
vision, and the adapter must identify a supported byte-image transport. Cold or
unknown vision metadata is an explicit refusal; refresh the existing model
catalog before using that route. Text readiness alone is insufficient, including
on a private inference lease. No browser/model location pairing is implicitly
authorized by choosing the other location.

The original host caller deadline uses the configured `operation_seconds`,
bounded by `max_lifetime_seconds`; the default remains 30 seconds. Increasing
that trusted budget never extends an existing context, resource lease, accepted
action or the independent 60-second frame freshness check. Grant and control
revocation remain immediate, including during a longer local model call. Local
Ollama model vision evidence comes from `/api/show` capabilities, not model-name
heuristics. Rejected model output is never repaired into an accepted action.

The existing native execution admission carries the retained visual check to
each actual HTTP dispatch, including SDK retries after request observers. It is
also checked before and after non-HTTP provider attempts. A takeover, grant
withdrawal or expired operation stops fallback and withholds the proposal. A
retired callback cannot regain authority in a copied task. The model may propose
only an SDK action or completion: IDs, deadlines, owner and epoch are host-owned.
Generated clicks are checked against the original frame before being offered;
execution revalidates them through the runtime's accepted-action ledger.

Before offering input, the host observes again under the retained original
caller/control operation. Its verified pixels, dimensions and epoch must match
the model's original frame exactly; any change refuses the proposal. The action
uses that fresh observation ID and a short deadline. The response preserves both
`model_frame` and the action's `frame` as distinct correlation facts. This does
not renew the original model-frame freshness, caller deadline or control epoch,
and does not relax a driver's shorter input-frame window. No new model call or
input is submitted automatically when the screen changes.

Visual prompts, images, answers and provider exception chains are withheld from
LLM telemetry. Content-free model/usage/failure classification remains available.

Which route saw an observation is reported, not inferred (#3712, rulings
rv-3712-1, rv-3712-1a, rv-3712-1b and rv-3712-1c). Each plan gets its own
random correlation ID.
The trail has two kinds of record, joined by a per-attempt `attempt_id`:

- An `llm.dispatch:` line means the attempt was dispatched to that route. The
  non-streaming runner (the one visual inference uses) writes it after the
  attempt's guards, with nothing awaited between it and the adapter call; an
  attempt its guards refuse writes none. The streaming runners write it after
  their entry guards, and the stream's own admission re-checks and task
  hand-off come after the line, so a refusal there leaves a line for an
  adapter that never ran. Either way the line cannot tell whether the call
  reached the wire, so the dispatch lines are an upper bound on which routes
  saw the screenshot, not an exact list. Its fields are a closed set:
  `attempt_id`, `provider`, `model` (the model the attempt asked for), `path`,
  `locality` and `correlation_id`.
- An `llm_calls` row and an `llm.usage:` line mean the attempt ended under
  authority, with an answer or with an error (including one that failed
  before a fallback answered). They carry the same `attempt_id`, correlation
  ID and `locality`, and the model that answered.

A dispatch line with neither means the outcome was not recorded: the attempt
was cancelled (including by the plan's own time limit), or the plan lost its
execution authority after the screenshot was dispatched. Nothing is accounted
in either case, by design. The row alone also holds `record_labels`:
`visual_session_id`, plus `visual_action_id` for a step. Each value is a
digest, never the ID: `hmac:v1:` and an HMAC-SHA256, under the visual custody
key, of a domain tag and `[kind, id]`. The visual layer computes it
(`VisualCustodyRepository.attribution_label`), so the LLM service and the row
never see a raw ID, and the invocation context refuses any label value that
is not such a digest. Rows are durable history, so this holds in every
privacy mode, including with no privacy provider bound; the mode's gate
still applies on top. To find a known session's attempts, compute its digest
with the same helper. A step's action ID is unique only within its session
(callers choose it, and the same ID may recur in other sessions), so find a
step's attempts by its action digest together with its session's digest.
Lookup works only while the same custody key is loaded, and with no key
loaded a label is omitted, never written raw.
Computer IDs are private metadata, as in the access log, so neither log line,
no span and no logged error carries them or their digests; when the store
fails to write a row with labels or redacted content, its warning names the
exception class only. One exposure sits outside the LLM layer: with DEBUG
logging on, aiosqlite's statement tracer prints the parameters of every SQL
statement: the visual repository's raw action ID, and a SQLite store's row
metadata with the label digests, in every mode whose store keeps that
metadata. Keep the `aiosqlite` logger above DEBUG where these IDs matter; the
issue #3998 tracks it. The labels sit under their own key, from a closed set
of keys, so they can never replace a field the LLM service writes. A route is
`local` only when its `is_local` flag is `True`. (The local-only routing filter
accepts any truthy flag, so a route with a truthy non-boolean flag is routed as
local but reported `remote`, which errs on the safe side.) Other configured
routes and the managed inference lease are `remote`. An attempt recorded
without its route is `unknown`, never local. `visual_plan` and the first
`visual_computer_step` call return `attribution`: `provider`, `model`,
`locality`, `image_transport` and `vision_admission` taken from the response
the LLM service stamped, and the plan's own `correlation_id`. An unstamped
response, or a stamp outside the closed sets below, reports `unknown`; nothing
is filled from the requested model or configuration. A repeated step ID returns
`attribution: null` with `attribution_state: "not_retained"`, because step
records do not store it. The rows are the durable account of attempts that
ended, including after a crash before the step record finished, so no
screenshot leaves unless its row can be written (#4699, rulings rv-4699-1 and
rv-4699-1a). `plan` checks before it observes, and `visual_computer_step`
before it claims its planning record, so a step refused there leaves nothing
to reconcile and the same step ID can run once the store is back. If the
latch is set after that check, while the step is planning, the refusal comes
after the claim, and the step ends `failed` with `reason:
"record_store_refused"` (#4709, above). With no model-call store attached to
the LLM service it
raises `VisualRecordRefused`, a `ResourceUnsupported` whose `reason` is
`visual_attribution_store_unavailable`, with a message that says how a store
is attached. An
agent attaches its observability store at boot. After a row failed to write,
and until any model-call row lands again, it names
`visual_attribution_store_failing`. Ordinary model calls keep writing rows, so
a store that recovers clears this without a restart. Nothing is observed or
sent, and the HTTP surface returns 422 `visual_unsupported` with the reason
beside it (`{"error": {"code": "visual_unsupported", "reason": ...}}`). The
plan's model
call also carries `require_record` on its invocation context, and every
attempt checks the store again just before dispatch, so a fallback route never
receives the screenshot once a row has failed to write, and the walk does not
move past that refusal. Because the latch is shared, another call's row can
land between two attempts of one plan; a failed row of the plan's own still
refuses its next attempt. When an earlier route of the same plan had already
received the screenshot, the refusal is `VisualRecordRefusedAfterSend`, a
`VisualRecordRefused` that says so: its `attribution` names the last route
whose adapter ran and whose attempt record does not say `not_sent` (a Codex
attempt refused at its own payload check sent nothing, #4715) (provider,
model, locality and the plan's `correlation_id`;
`image_transport` and `vision_admission` are `unknown`), its
`attribution_state` is `not_recorded` when a row of the plan failed to write
and, when that route's row landed and another call's failure set the latch,
the state a plan reports for its rows (`first_call`, or `metadata_withheld`
in a mode that withholds row metadata, below), and its message carries the same facts instead of "Nothing was
sent". Over HTTP the 422 body carries both fields beside the code and the
reason. The plan
whose answering row failed still proceeds: its `attribution` is a true account
of the call, so it is kept, with `attribution_state: "not_recorded"` in place
of `"first_call"`, and its action is not blocked. The failure is logged at
ERROR with the plan's correlation ID and the attempt ID, and its `llm.usage:`
line is still written, which is then the only record of that attempt. Only a
call that requires its row is logged at ERROR and reported `not_recorded`;
every HTTP request carries a correlation ID, so that alone marks nothing, and
any other call whose row fails is logged at WARNING as before. Non-visual
calls are never refused for this. The health check `llm_call_record` says whether a
visual plan would be refused now (`details.visual_planning`). It warns with no
store attached, and once any row write failed, with the count since start,
which does not reset. An execution-control error raised by the store is not a
store failure and is re-raised, as before. The dispatch and usage lines are written to the same
logger at the same level (INFO), so a log configuration that drops one drops
both; they are log lines, not store records. The store's privacy mode applies
to the row's metadata too. In EPHEMERAL, ISOLATED and DEIDENTIFIED modes the
whole metadata (locality, attempt ID, correlation ID, labels) is withheld from
the row, except `inference_lease_id` and `refused_check` (below), and in
ANONYMOUS mode its strings are anonymized. In those modes, too,
the log lines are the only record, and they carry no visual IDs. Such a row is
written but cannot be joined to the plan, so the plan reports
`attribution_state: "metadata_withheld"` and keeps its `attribution` (#4699
item 5, ruling rv-4699-2). The state is decided per row, not by mode: the
store returns the metadata it persisted (`LoggedLLMCall`), and a row counts
as kept only when its `correlation_id`, `attempt_id`, `locality` and
`record_labels` are exactly what was sent. So the elided modes, a privacy
policy that cannot be read and an anonymizer failure all give
`metadata_withheld`; ANONYMOUS gives `first_call` only when the anonymizer
left those four values intact; and a store that does not report what it
persisted gives `metadata_withheld`. The re-stamped `inference_lease_id` and
`refused_check` do not make a row count as kept. A withheld row is a
successful write: it sets no latch, counts no failure in health, and does not
stop a fallback route. `not_recorded` wins when any row of the plan failed to
write. The four states a plan, a step or the HTTP plan route returns
unchanged are `first_call`, `not_recorded`, `metadata_withheld` and, for a
repeated step ID, `not_retained`. A Kite acceptance run cannot cite a
`metadata_withheld` row: it must run in a mode that keeps the metadata. In a mode that
withholds row metadata, the only join from a visual session
to its log lines is the `attribution.correlation_id` that `plan` returns; after
a crash before `plan` returns there is none. That gap is accepted (rv-3712-1c).
Structured decisions (`decide`) and the other modality recorders do not write
dispatch lines; they do not carry screenshots.

Each attempt that carries the observation also says how it carried it (#3712,
rulings rv-3712-2, rv-3712-3 and rv-3712-3a). `image_transport` is the image
format in the request the attempt actually sent, read from that request, not
from what the route declares: `openai_image_url`, `anthropic_content_block`,
`gemini_inline_data`, `ollama_images`, `codex_local_image` or
`codex_image_url`; `not_sent` when nothing went out; `unknown` when the request
mixes formats or uses one no adapter here builds. `vision_admission` lists, in
order, the strict gate's checks that passed: `route_declared` (only when the
route declares capabilities at all), `transport_format`, `adapter_attach`,
`model_discovered`, and last `payload_carries_image`, which holds the attempt to
the request it sends. A Codex attempt checks `codex_catalog` on the model it
selected, inside its own attempt, in place of `model_discovered`. Both fields
are on every attempt's row and on the response, from closed sets, with no
provider text.

A route the gate refuses before dispatch leaves one failed row: `image_transport:
not_sent`, the checks that passed, and `refused_check`, the first check that
failed. It names the route and model that were refused, carries the plan's
correlation ID and labels, and has no `attempt_id` and no `llm.dispatch:` line,
because nothing was dispatched. It bills nothing. It is still a failed call on
its `llm.usage:` line and in `kestrel_llm_calls_total{success="False"}`, so that
counter is not a pure provider error rate. The health check does not judge a
route by a refused row, and the store keeps `refused_check` in every privacy
mode so it can tell; caller metadata cannot supply it. A refusal inside a Codex
attempt is recorded by that attempt, with its `attempt_id`. A refused route
falls through to the next route as any failed route does.

A managed inference lease's `vision` capability is the lease request's own
word, not evidence about the model it serves. The gate admits a visual plan on
a lease only on its provider's statement on the READY lease the call pinned
(`InferenceLease.model_statement`, #4698), never on the shared model cache:

- the lease is exactly the SDK's `InferenceLease` and its statement says the
  served model takes images: the check `lease_model_statement` passes, and the
  attempt is then held to its payload (`payload_carries_image`) and recorded
  like any admitted attempt;
- the provider stated nothing, or the lease is any other type:
  `lease_model_evidence`;
- the statement leaves images out: `lease_model_statement`.

The statement's basis is recorded with the lease and not weighed. It covers
only the lease's own model: a call that overrides the model sends one the
provider stated nothing about, and is refused as `lease_model_evidence`. Each
renewal replaces the lease the route holds, so a READY lease that no longer
states images admits none; a released lease drops its statement. A statement persisted with the lease never admits: on
restore, the provider's re-fetched READY lease governs, and a difference from
the persisted one is logged by kind (`added`, `withdrawn`, `changed`). A stored
statement that cannot be rebuilt counts as absent.

On a refusal nothing is sent and no other route is tried. `plan` raises
`ResourceUnsupported` with a fixed message naming the reason, and the HTTP
surface returns 422 `visual_unsupported`. The lease records
`last_remote_error: vision_admission_refused` and keeps serving text calls.
`get_backend_status()["lease_vision_statement"]` reports whether the active
lease's statement admits the vision it was requested with: `no_lease`,
`not_requested`, `admits`, `unstated` or `contradicts_request`. A statement
admits but does not prove: proof needs a live run whose answer depends on the
image.
Private artifact/computer HTTP URLs are excluded before optional OTel span
construction; access and inner error paths redact private identifiers as well.

## Current remote control-plane custody

The optional Runpod source adapter uses the same encrypted request row and native
SQL journal as local sessions. It requires public SDK 0.45 acquisition contracts
and separately negotiated Core native HTTP admission API 2, acquisition capability
1, environment quote capability 1 and current lifecycle capability 1. A package
version alone does not establish those capabilities. The matching vendor source
must provide its canonical prepared producer, bounded private plan codec and
identity-encoding quote/lifecycle profiles; no provider entrypoint is registered.

An original current ADMIT operation may capture the exact catalog plan, independent
capabilities, quote, account/credential selector and native TLS/source bindings in
one quoted CAS and native COMMIT/reset acknowledgment. The original preparation
then retains the exact create bytes and worker identity on that same row. Only the
original dispatch checkpoint acknowledgment arms one native create. Lost or unknown
acknowledgments, including unknown creates without a Pod ID, never permit replay.
The native producer must persist its bounded non-cost identity/UNKNOWN fact before
optional cost parsing; a returned provider DTO cannot replace that acknowledgment.

Current quote/inspect/release writes use a distinct closed current owner alongside
Step. They cannot enter Signal, Action, Human or Acquisition late-result privileges. Both
current owners share the existing native SQLite/PG engine, physical backing and
COMMIT/reset seals. Step's owner-row capacity lock, auxiliary relation checks and
planning-row discriminator remain intact. Late native Acquisition facts grant no
new request, parse, data delivery, release or other I/O authority.

Inspect requires a current original ADMIT grant. Foreground release requires a
separate current RELEASE grant and drains older calls before activating itself;
its exact intent acknowledgment precedes the original-ID GET/DELETE. A native 204
is retained only as a control-plane fact: SDK state remains UNKNOWN, SQL released
remains false and billing/physical teardown remain unverified. No lease ID, plan,
encrypted row, runtime generation or source signature restores sovereign RELEASE
after a restart. Maintenance retains the original Pod/cost debt instead of issuing
automatic DELETE. A fresh explicit foreground release is the supported recovery.

That recovery requires the original stored quote/plan and its exact vendor
program, API-key fingerprint, CA bytes and account binding. Upgrading the vendor
or rotating the key/CA can make Core inspection and foreground release unavailable.
This source has no identity-rotation or permission-reconstruction bypass; retain
the original Pod/cost debt and use a separately authorized operator recovery when
those exact bindings cannot be supplied. Acquisition-only native rows without the
private quote likewise refuse connect and Core foreground erase. Their Pod facts
remain retained; they cannot fall through to ordinary provider cleanup.

Periodic maintenance retires genuinely never-dispatched expired requests. For a
possible native Pod it may fence expired input use, but it cannot revoke a fresh
independently admitted quote/inspect/release or issue resident DELETE. Ordinary
deterministic providers retain their existing fixed-lifetime cleanup contract.

Owner-scoped STATUS includes the public SDK lease's `provider_resource_id`, so a
Pod ID may be visible to that authorized caller/model. Private fact `repr` and
generic dumps are not a promise to redact that public field. Worker credentials,
connection endpoints, plan bytes and private bootstrap content remain excluded.

The current strict CPU profile does not establish an authenticated isolated remote
browser. Connect/bootstrap, renewal, remote worker/display transport, native amd64
admission and physical cloud billing/termination conformance remain unsupported.

The private native preparation stores only a repository-keyed, domain-separated
fingerprint of the exact request, headers, configuration, source programs and
original row/request/quote/attempt/preparation identities. Bearer headers and the
credential-bearing client configuration remain in the live original binding;
they are not serialized into the row. Rebinding must reproduce the same complete
fingerprint, and changed credentials or native facts refuse without dispatch.

Runtime admission refuses the authenticated native acquisition profile before
attaching its producer, saving its preparation or acknowledging dispatch. The
restriction belongs to the original runtime provider invocation and accepted
Acquisition registration before the provider receives the facade. Canonical
allocation and its native COMMIT/reset ACK occur first, so even a provider that
never enters its SDK operation can leave an unprepared checkpoint. Its one-shot
SDK operation exposes that same attempt. Closing the root releases its physical
hold after the original joins, but retains the invocation restriction until the
outer Core context has actually finalized. Fresh issuance before, inside or after
the SDK operation cannot remove it; this uses the original Task, repository and
consumer lineage rather than stale ciphertext or row revision. It does not depend on a
provider name, the request's location label or the presence of a private quote.
A catalog quote and current read-only inspection remain available. Explicit
repository-issued producer conformance is a separate source-test scope, not a
runtime admission or a supported remote worker. Existing deterministic providers
continue under their own supported contracts.

Overlapping foreground RELEASE operations or withdrawal may leave the original
DELETE outcome uncertain. A later 404 is not an authenticated physical-destruction
or final-billing receipt; the original resource identity, intent and cost debt
remain. A fresh RELEASE checks no location (#3712, rulings rv-3712-5 and
rv-3712-6): disabling remote processing, or withdrawing `remote` from the
operator's permitted locations, never stops a Pod being deleted, since refusing
the release would leave a paid Pod running. A grant governs admission and new
data going out, not teardown. The release's other currentness checks (the
original activation, lease and provider identity, execution custody and host
configuration) are unchanged.

The sealed native Acquisition receipt has no original no-send attestation. A
failure without a known Pod ID therefore retains charged UNKNOWN debt even when
Task completion or local socket state appears to suggest no send. Those local
observations cannot refund capacity, prove no cloud effect, or authorize another
create. This is a conservative recovery limitation, not a new sent=false field or
automatic cleanup permission.

The same immutable Acquisition acceptance also restricts the Runtime facade and
the invocation context inherited by child tasks, including a child that resumes
after the parent invocation returns. Within that inherited lineage, changing
the request row or forwarding the guard does not permit fresh issuance. The
context value only restricts issuance; it grants no host, native, or persistence
authority. The trusted direct repository/source issuer accepts a caller-supplied
synchronous checker. A task created before the invocation can use that API with
another quoted row and a forwarded checker outside the inherited restriction;
this does not establish an independent authenticated host admission. Physical
close and outer retirement still use the same original owner, backend hold, and
actual native joins.


### Worker build dependencies and validation scope

The public SDK dependency is declared in `pyproject.toml` and resolved in
`uv.lock`. The separate two-domain worker input pins its SDK version in
`docker/visual-browser/requirements-two-domain.in`; its target lock records
the corresponding complete package hashes.
The Core pin in both worker requirements files must match the project version.
Build the ordinary Core wheel and regenerate the target dependency lock with
that wheel's exact hash before building worker images. Constrain shared package
versions to `uv.lock`; the pinned browser image owns its Playwright/pyee pair.
The worker dependency test rejects unrelated drift from Core's tested lock. The version test checks
both requirements files so a Core release cannot silently keep an older wheel.

The closed v2 profile and `core-sdk046-two-domain-v2` schema identity refer to
its original contracts. They do not negotiate an installed SDK version or
provide a compatibility fallback. Dependency installation requires full package
namespace and RECORD verification; current and minimum Python versions and the
native worker must be tested against the same candidate. Earlier validation
retains its original source, package and environment identities.

A dependency declaration or successful installation does not register the
worker or establish cgroup-zero, broker outbound isolation, cognitive, cloud or
end-to-end product readiness.
