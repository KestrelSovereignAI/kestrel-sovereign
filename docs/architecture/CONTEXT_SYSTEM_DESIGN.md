---
type: Architecture Spec
title: Kestrel Context Management Contract
description: Canonical current-state contract for prompt assembly, persistence, budgeting, pruning, retrieval, provider rendering, and context diagnostics.
resource: /docs/architecture/CONTEXT_SYSTEM_DESIGN.md
tags:
- docs
- architecture
- architecture-spec
- context
timestamp: '2026-07-25T00:00:00Z'
status: active
owner: context-runtime
canonical: true
generated: false
privacy: public
---

# Kestrel Context Management Contract

> **Status: active and canonical.** This page describes the current context
> runtime. It is the source of truth for what Kestrel stores, selects, budgets,
> renders, and reports. Provider routing remains canonical in
> [LLM Service Architecture](LLM_SERVICE_ARCHITECTURE.md), and the proposed
> end-state for automatic lossless pruning remains separately marked as design
> in [Context C Durable Salvage](CONTEXT_C_DURABLE_SALVAGE.md).

## Status vocabulary

This page uses four labels deliberately:

| Label | Meaning |
|---|---|
| **Shipped** | Runs on the normal production turn path. |
| **Conditional** | Implemented, but only runs for a named route, privacy mode, configuration, feature flag, or data shape. |
| **Diagnostic** | Observes or estimates runtime state; it is not proof of provider-native payload framing or committed side effects. |
| **Aspirational** | Design intent that is not a current runtime guarantee. |

## Contract at a glance

The production path is a selection-and-rendering pipeline, not a second copy of
conversation storage:

```text
canonical session history
    + stable system/constitution/tool-schema inputs
    + eligible episodes, memories, and query-dependent RAG
    -> route-qualified elastic token budget
    -> cache-stable, lumpy history selection
    -> rendered current user turn
    -> persist canonical input + exact rendered sent form
    -> provider adapter transport
```

The single coordinator is
[`ContextManager.build_context_plan()`](../../kestrel_sovereign/agent/context_manager.py).
`build_context()` commits the plan's declared side effects for a live turn;
HTTP/tool diagnostics render it without those writes.

## Ownership and source anchors

| Responsibility | Current owner |
|---|---|
| Typed live/dry build plan, section ordering, retrieval gates, elastic allocation, pruning, degraded mode, and side-effect commit | [`kestrel_sovereign/agent/context_manager.py`](../../kestrel_sovereign/agent/context_manager.py) |
| System-construction and history-rendering primitives; legacy measurement adapter | [`kestrel_sovereign/agent/context_builder.py`](../../kestrel_sovereign/agent/context_builder.py) |
| Typed plan/section results, rendered-message emission, wrappers, lumpy anchor, microcompaction, and prune-span primitives | [`kestrel_sovereign/agent/context_stages.py`](../../kestrel_sovereign/agent/context_stages.py) |
| Fixed, adaptive, and production elastic budgets; response reserve | [`kestrel_sovereign/agent/token_budget.py`](../../kestrel_sovereign/agent/token_budget.py) |
| Route/model context limits and token counting | [`kestrel_sovereign/agent/token_counter.py`](../../kestrel_sovereign/agent/token_counter.py) and [`kestrel_sovereign/llm/model_catalog.py`](../../kestrel_sovereign/llm/model_catalog.py) |
| Canonical and rendered conversation persistence | [`kestrel_sovereign/storage/async_conversation_store.py`](../../kestrel_sovereign/storage/async_conversation_store.py) |
| Turn orchestration, feature-prompt gate, and sent-form write | [`kestrel_sovereign/kestrel_agent.py`](../../kestrel_sovereign/kestrel_agent.py) and [`kestrel_sovereign/agent/streaming.py`](../../kestrel_sovereign/agent/streaming.py) |
| Provider payload transformation and provider-specific constraints | [`kestrel_sovereign/llm/`](../../kestrel_sovereign/llm/) |
| `/api/agent/context-status` and shared status computation | [`kestrel_sovereign/endpoints/agent.py`](../../kestrel_sovereign/endpoints/agent.py) |
| Context tools and manual context-management operations | [`kestrel_sovereign/features/context/feature.py`](../../kestrel_sovereign/features/context/feature.py) |

`context_manager` coordinates both production and dry-run status plans.
`ContextBuilder.measure_context_breakdown()` remains only as a compatibility
adapter over that coordinator.

## The shipped production turn

### 1. Resolve route identity and the usable window

The selected LLM identity is route-qualified (`vendor:route/model`) before
budget construction. `TokenCounter` resolves the context limit with this
precedence:

1. a cap for the selected route;
2. a runtime-discovered limit for the model;
3. a cached limit from an earlier discovery;
4. a catalogued model limit;
5. the conservative fallback of 32,768 tokens.

Route caps have their own precedence: environment override, runtime-discovered
cap, then configuration/catalog cap. This matters when a model advertises a
larger window than the transport route permits.

Kestrel reserves **1,024 tokens** for the response. The production input budget
is therefore:

```text
total input budget = resolved context limit - 1,024 response reserve
```

Token counting uses the model tokenizer when available and a character-based
estimate otherwise. Message accounting also includes per-message and
conversation framing overhead. Counts remain estimates until a provider reports
actual usage.

### 2. Establish the mandatory system floor

The stable system section contains the core system prompt and constitution.
Tool schemas are not part of that mandatory floor. Context diagnostics
estimate them as a separate section because providers receive them through
their tool-definition channel rather than as ordinary chat text; the
provider's final schema encoding is not budget-exact.

Production creates an **elastic** budget. The mandatory system measurement may
raise the system allocation above the adaptive share. The increase is funded,
in order, by reducing RAG, memories, episodes, and history. If the mandatory
floor itself cannot fit, `ContextManager` returns degraded mode and the agent
refuses to call the LLM with a known-oversized prompt.

The adaptive starting shares are:

| Conversation size | System | History | Episodes | Memories | RAG |
|---|---:|---:|---:|---:|---:|
| Short, fewer than 10 messages | 15% | 60% | 5% | 5% | 15% |
| Medium, 10–29 messages | 15% | 40% | 20% | 10% | 15% |
| Long, 30 or more messages | 15% | 25% | 35% | 10% | 15% |

These are starting allocations, not hard partitions. When a section is
finalized below its allocation, its slack becomes available to later sections.
In the current production order, history is finalized after retrieval and can
use the slack left by all earlier sections.

The reductions that fund the mandatory floor and the tool schemas take the
memories slice before the history slice, whatever the history needs. So
before memory retrieval runs, the planner gives recall back what they took
from its share, out of the part of the history slice that the history and
the pinned summary will not use. Only a history the lumpy anchor keeps whole
lends, and only down to its own size as the formatter sends it and as the
anchor counts it, so the anchor stays at the start. A history the anchor
cuts lends nothing. Released slack is never lent: RAG, and a latest exchange
larger than the history slice, draw on it after recall as before. The loan
also leaves the room the serving step needs beside the sections, measured on
the payload it sends: the live message, the security addendum, the extension
prefix, the attachment hint, the `<retrieved_context>` wrapper, released
slack, and what recall and RAG may still fill of their own slices. The loan
size is decided before retrieval. Recall's slice stays within its starting
share. Any unused part goes back to history before the planner releases
ordinary memory slack for RAG. The history plan reports the history
allocation from before the loan. An optional addition that the serving
step makes only when it fits, such as the features prompt, can find less
room than before.

The separately configured system-prompt byte budget applies while bootstrap,
state/doctrine, per-turn addendum, reflection, and episode material is
assembled. Priority-aware truncation and append guards keep lower-priority
optional material from silently displacing the constitutional floor. The
loaded-feature prompt is handled later by its own total-token gate.

### 3. Read canonical, session-scoped history

Outside `EPHEMERAL` privacy mode, each production turn preloads at most the
latest **50** eligible entries from the active session. For persistent
history, session membership determines eligibility for the preload. The
reader then removes rows marked `excluded_from_context`. To detect a cut,
the native reader checks metadata for earlier rows in that session that
are **not** marked `excluded_from_context`. It need not decrypt them.
When the window cuts off the start of the conversation, the planner drops
the rows before the first user turn. The load cut alone
never retires or summarizes those rows. A full window alone does not
establish a cut. An original agent greeting or summary can stay.

`ISOLATED` history uses a session buffer and has no persistent row ids.
The same 50-entry limit applies to the read.
In `EPHEMERAL` mode Kestrel intentionally supplies the system/constitution plus an
ephemeral notice, without persisted history, memory, or RAG.

Conversation rows have two different content contracts:

| Field | Contract |
|---|---|
| `content` | Canonical conversation content used by search, recall, summarization, and user-facing history. For a user turn this is the clean input, normally in the standard user-input wrapper, without retrieved context injected into it. |
| `rendered_content` with `metadata.sent_form=true` | Write-once transport form that was actually sent for that user/system turn, including any retrieval block. It is the record of what was sent. System rows replay it unchanged, and operator notices replay it behind the time line described below; past user turns do not replay it. |

The split prevents transient retrieval text from becoming the user's canonical
utterance, and from being sent again on later turns. Both columns use the
conversation store's configured encryption path. Legacy **user** rows with
`sent_form` metadata that stored rendered bytes in `content` are split during
read and opportunistically migrated.

`ContextBuilder.format_conversation_history()` replays a past user turn without
the memory and RAG text it was sent with: only the live turn carries retrieved
context. The replayed form is rebuilt from `content` through the live user
prompt template with an empty context. It is never cut out of
`rendered_content`, and nothing is written back. A legacy user row without the
`sent_form` marker is wrapped with the current anti-injection user wrapper.
Canonical content, not injected transport text, is what manual compaction and
conversation search consume. This governs history that Kestrel sends. A resumed
Codex thread keeps its earlier turns on the provider's side, as they were sent.

Every replayed message in the user's role (the person's turns, operator
notices, imported transcripts) opens with one line that says when it was sent,
for example `<message_meta>sent 2026-03-02 09:15 UTC</message_meta>` (#4801).
The time is the row's stored `created_at` in whole minutes, so a row renders
the same bytes on every turn and after a restart, and the line counts toward
the history budget and the lumpy anchor. It is added on replay only: no column
changes. The line sits outside `<user_input>`, a literal copy typed inside a
message is defanged like `<user_input>`, and the system prompt tells the model
that Kestrel wrote it. Assistant replies carry no time line, because a model
shown its earlier replies each opening with a time tends to open the next one
with one as well; a reply is dated by the message that opened its exchange.
System rows carry none, because a summary row's time is when it was written,
not when its facts were said. Rows with no stored time (the session-local
buffers of the volatile privacy modes) carry none. The live turn carries none,
so a resumed Codex thread, which holds the turns as they were sent live, has no
time line for them; a reseeded thread does. Every note shown beside a history
message comes from `conversation_speakers.history_message_labels`.

Before history rendering, microcompaction replaces older, unprotected tool
result bodies in the in-memory history copy with compact JSON markers while
preserving tool-call pairing. The five most recent tool results are kept by
default; `KESTREL_MICROCOMPACT_KEEP_RECENT` configures the count. Protected,
decay-protected, and already-excluded rows are skipped. This stage does not
overwrite the canonical database rows.

### 4. Build stable and dynamic sections

`context_stages` provides typed sections and canonical wrappers. The stable
system prefix is finalized before turn-dependent retrieval. Reflection and
episode blocks are optional and budget-gated; episode loading starts only for
longer histories and is bounded by both count and byte/token budgets.

Retrieved memory and RAG are deliberately outside the stable system prefix.
They are joined into the current user transport under
`<retrieved_context>...</retrieved_context>`. Moving this material out of the
system prefix keeps old cacheable bytes stationary from one turn to the next.

### 5. Apply retrieval insertion and exclusion gates

Retrieval is **query dependent**. The current user query is passed to both
memory retrieval and RAG; Kestrel does not preload a fixed RAG block for every
turn.

Production applies these gates:

- Trivial turns, such as acknowledgements without a substantive query, skip
  both memory retrieval and RAG.
- The privacy mode must permit the relevant storage/retrieval operation.
- The corresponding retriever must exist and return content.
- Memory results must satisfy the configured score and relevance floors
  (`0.3` and `0.2` by default).
- RAG chunks must satisfy the configured RAG score floor (`0.5` by default).
- The elastic section must still have capacity. A section is omitted when its
  formatted insertion cannot fit. When recall found rows and none fit what it
  was offered, the memories section says how many it found and what it was
  offered, and the memory manager logs a warning. "No relevant memories" means
  that it found none.
- Retrieval failures are recorded as warnings and do not replace canonical
  history.

Recall leaves out the rows this turn already shows: those the history window
holds whole, and the pinned summary, which it may still repeat as a clip (see
below). A row that was pruned, or cut to fit, can
still be recalled. History is fitted after recall, so its window is estimated
first and checked once it is final; if the estimate was wrong in a way that
matters, recall runs a second time inside the space the first block used. When
the serving model's window is unknown, no history row is excluded: showing a row
twice is better than losing it. A prune at serving time, for example after a
fallback to a smaller model, is not seen by this check.

The memories block shows up to five recalled rows. Each shows at most its first
200 characters, except a summary row: the system row that compaction, a
conversation summary or a durable salvage leaves in place of the rows it takes
out of context. That row is the only way those rows come back without a search,
so it is shown whole when it fits. Every cut is marked with how much is shown
(`... [cut: 200 of 1,340 characters shown]`), and made before escaping. Summary
text is escaped as user text is, because a summarizer can copy a forged
delimiter out of a user turn.

A long summary does not push the other memories out. It is cut until the first
three of the others that would show without it still do, or all of them if there
are fewer. Three things follow in a small window:

- A summary is never cut below 200 characters. When that and three others do not
  fit, others give way. For another session's summary that is one turn, since
  once it is pinned (below) it takes no memory's place. One that is not pinned,
  such as the session's own, takes the place on every turn that matches it, as
  any other row of 200 characters would. This starts at a recall budget of about
  390 tokens when the other rows are long, which is a window of 8k in a new
  session.
- If not even one other memory would be left, the summary is left out instead.
  It is not pinned then, so a session with a recall budget that small goes
  without it on every turn that also matches another memory.
- A second summary keeps room for 200 characters of its own, so a longer or
  better match does not hide it. When there is no room for that beside the first
  and the three others, it is left out of that turn. If the first is then
  pinned, it no longer competes. If not (it is the session's own, or the session
  already has a pin), the second shows only for a question it matches better.

The memory retriever is invoked read-only from context assembly. Retrieval
results are transport material for this turn; they do not mutate the user's
canonical utterance.

#### The pinned summary

A new session reaches an earlier session's compaction summary only through
recall, which trivial and unrelated follow-ups do not trigger. The first
summary row of another session that a session's own recall shows is therefore
**pinned** for the rest of the session
([`pinned_summary.py`](../../kestrel_sovereign/agent/pinned_summary.py)):

- The turn that recalled it, and every turn after it, stores the row id as
  `pinned_summary_id` in its user row's metadata, never the text. The pin is
  stored data, and it is read from the session's stored rows rather than its
  history, so it survives a restart, and a compaction that takes every such turn
  out of context. Existing rows are not changed.
- A pinned summary is not always a sent one. `pinned_summary_sent` on the user
  row says whether the turn's plan held the message. The prompt is fitted again
  for each model call, so `pinned_summary_sent` on the assistant row says whether
  the calls a provider answered had it: true for all of them, false for none, and
  `"some_calls"` when they differ, for example when tool output took its room
  after the first call. The assistant row's value wins. A turn that was stopped
  or failed stores it too, on its empty row or its tool checkpoint. A row without
  the key adds nothing to the plan: no provider had answered, or the dispatcher
  sends the plan as it is.
- Each later turn reads the summary from its own row and sends it as one
  message ahead of the history, in the `<retrieved_context>` envelope, escaped.
  Only the row decides those bytes, so the message stays in the cached prefix.
- It is shown whole up to 10% of the whole payload budget, and otherwise cut
  with a mark. That limit does not follow the section slices, which change as
  the conversation grows. `search_memory` still finds what a cut removed. A
  superseded row is shown with a label.
- It is paid from slack that earlier sections released, then from the history
  slice, so live recall keeps its own slice. Older messages are pruned before
  it, so in a long session it can cost up to 10% of the payload budget in
  history. The latest exchange (the user's newest stored message and all that
  follows it) and the live message never pay for it. If they would have to, the
  turn goes without the summary and is planned as if there were none. When
  the whole exchange cannot fit, `prune_around_pinned_summary` first tries to
  keep the summary and the complete reply. The summary gives way if that lets
  the turn retain a complete reply it would otherwise lose.
- For the latest ordinary question and reply, `fit_latest_reply` can replace
  the question with its marked beginning and end, down to the mark alone.
  It cuts before escaping and measures the rendered candidate. The full
  question remains available for recall. The history diagnostics identify
  the original as `clipped_question_row_id`. A clip never counts as a whole
  row sent. Durable salvage leaves the question and reply together until the
  exchange leaves the budget. With intervening tool calls, pair fitting
  declines and records a diagnostic. A completed tool exchange must fit whole.
- One reply whose question was cut may follow the summary, if both fit: the last
  one before the next message from the user, with the results of the tools it
  called. It can be of an older exchange. The model then sees a reply without its
  question. The summary is a user message, so the request does not open on the
  reply. When a later call of the turn drops the summary, the reply goes with it.
  Its row stays stored, and the next plan loads it again.
- The planner includes the live question, wrapped, and the dynamic user
  context when fitting a marked pair.
  The serving prompt can still have a different budget. It takes the summary
  back, if that fits, by the same rule. It does not when the memories block
  already shows the summary's row, or when the summary is over the 10% of the
  serving model's own budget. The summary is not cut again for that model, so one
  that was cut to size for a larger window usually stays out.
- The results of this turn's own tools are part of the live turn, so the summary
  goes before any of them is cut. The results of earlier turns are history.
- A question that matches the summary also gets a clip of it from recall: the
  row's first 200 characters, marked `[clip of pinned summary <row id>]`, with
  the row's own time and the mark of any cut. The summary's message does not reach the model on every
  route: a reused Codex thread is sent only the live message, and a smaller
  serving window can drop it. The clip shows only when recall would have
  returned the row had it not been left out, after the same withheld and
  superseded checks. It has a place on top of the usual five memories and comes
  last, so those stay byte for byte as they are without it, and when recall's
  tokens run out the clip is what is left out. That includes every turn on which
  another summary is recalled and cut, since that one uses the room that is left.
  The clip costs about 100 tokens for English prose. A question that does not match gets no clip.
- With an embedding service, recall asks the answerability judge about the
  pinned row in a call of its own, after the call for the other rows. The
  judge reads the same text of it as of any row, its first 1,200 characters.
  The call is made only for a row that passed the relevance floor and the rank.
  If it fails, the other memories stay and the clip needs every word of the
  question, as any row does when the judge fails. If the first call failed,
  there is no second.
- There is one slot. When the pinned row was folded into a later summary, the
  slot follows the stored `summarized_into` link to it, if recall could show
  that summary. The next user row records the new id, and the prompt cache
  misses once. If history already holds the later summary, no message is sent.
  When the pinned row can no longer be recalled, the slot is open until recall
  shows another session's summary.
- A session whose recall never shows a summary has no pin. Sessions store no
  link to an earlier session, and the newest summary is never a default.
- When storage cannot say which row is pinned, the turn goes without the
  summary, with a warning, and records no pin. The next turn reads it again.

A resumed Codex thread is sent only the live message, so it does not get this
message, and `pinned_summary_sent` is false, unless an earlier call of the same
turn sent the summary to that thread. It holds only what the recalling turn
showed: the whole summary, or its beginning when it was cut to fit. A fact past
that cut does not reach the thread, except through `search_memory`. A fresh
thread is reseeded with the pinned summary and the history.

### 6. Select cache-stable history with lumpy pruning

Within that at-most-50-entry production preload, history is not continuously
squeezed by a few messages on every turn.
`compute_lumpy_anchor()` selects a suffix that fits a stable target. The anchor
uses the section's **history allocation**, rather than the turn's temporary
elastic slack, so a small change in retrieved material does not move the
history boundary. The part of a pinned summary that history pays for comes off
that allocation first. It depends only on the tool schemas and the system
prompt with its episodes. Those are sent ahead of the history, so a change in
them has already ended the cached prefix.

When the window must shrink, Kestrel drops an older chunk and targets 75% of
the available budget by default. `KESTREL_PRUNE_TARGET_FRAC` can configure that
fraction from `0.05` through `1.0`. This hysteresis makes the selected suffix
remain stable for several turns, which gives prefix caches a useful run of
identical history.

There are two additional guards:

- history is pre-trimmed for message-wrapper overhead; and
- a safety-net lumpy prune runs if final assembly still exceeds the total
  elastic budget.

A full 50-entry window alone cannot tell us whether the reader left out a
question. When the reader finds an older row in the same scope that is
not marked `excluded_from_context`,
`settle_opening` drops the detached prefix before planning recall or choosing
a pin. The user may still recall those rows. The history section counts them
in `messages_total` and `messages_omitted_at_load`. Only a later budget cut
can request durable salvage. Otherwise the marker that salvage writes could
move the window again and cause another unnecessary write.

After a budget or serving cut, `settle_opening` requires a user message first
or one reply directly behind the pinned summary. A tool result goes with its
call, and a reply that lacks a required tool result goes too. This rule also
applies to adapters that accept other openings. The Claude CLI, for example,
packs history into a single user message.

So a history that was loaded without any message from the user is lost whole
once it is cut, or down to its last reply behind the pinned summary. A turn
stores the user's message before its reply, so either that write failed or the
50-entry preload left the message out. The stage that loses the history logs a
warning with the session id and the number of messages loaded. The turn then
records `history_without_user_dropped` on the assistant row it stores, and on
its user row too when the plan was the stage that lost it. No earlier row is
changed.

When neither the preload nor the budget cuts the history, its first row
can be the session's own summary or a message the agent sent first.
When the preload starts between a question and its answer, and an older row
not marked `excluded_from_context` shows the cut, the planner drops the
detached answer before fitting the remaining history.

A single oversized message is emitted as an in-memory head/tail excerpt with a
pointer to the stored row. The canonical database row is not overwritten.

**Shipped default:** dropped history is omitted from the provider window but
remains stored. This is not the same as an automatic durable summary.
Feature-flagged salvage is described under
[Durable salvage status](#durable-salvage-status).

### 7. Gate the loaded-feature prompt

The loaded-feature prompt is assembled after `ContextManager` returns. The
same helper is used by streaming and non-streaming chat.

When budget accounting is available, Kestrel measures:

- the context already assembled;
- the current user prompt increment;
- the security addendum; and
- the cached `LOADED FEATURES` section.

If the projection would exceed `budget_summary.total_budget`, the loaded-feature
text is omitted for that turn. This does **not** unregister tools: enabled tool
schemas still travel through the tool-definition channel, and commands remain
callable through the tool registry. The gate protects the provider input
window; it is not a feature-disable operation. It does not have a
provider-exact tool-schema/framing count, so it can still understate the final
wire payload.

### 8. Persist the sent form and invoke the adapter

For a normal stored user turn, Kestrel writes the canonical wrapped input to
`content` and the fully rendered user transport to `rendered_content`, with
`sent_form=true`. The write occurs as part of turn orchestration in both
streaming and non-streaming paths.

The selected LLM adapter then transforms the generic messages and tools into
the provider's transport. Provider payloads are therefore downstream products
of context assembly, not canonical conversation history.

## Cache-stability contract

Kestrel can make the provider prefix cache-friendly, but it cannot guarantee a
provider cache hit.

**Shipped invariants:**

- stable system/constitution bytes precede turn-dependent retrieval;
- a stored message replays with the same bytes on every later turn. A user turn
  that carried retrieved context changes once, when it goes from live to
  history, so an automatic prefix cache misses from that turn on;
- dynamic retrieval is attached to the current user turn;
- the pinned summary leads the history with the same bytes on every turn. The
  turn after it is pinned is the first to carry it, so that turn misses once;
- the history suffix moves in chunks rather than one message at a time; and
- provider adapters apply only the cache controls their route supports.

Cache stability can still be lost when the route/model/tool fingerprint
changes, the system/constitution changes, manual compaction rewrites the
selected history, a provider evicts its cache, or a route does not expose a
prompt-cache facility.

## Provider transport constraints and route caps

The generic context contract ends at the adapter boundary. Current adapters
apply these material transformations:

| Route family | Current transport behavior |
|---|---|
| Anthropic / Claude | Extracts the leading system prompt into Anthropic's top-level system field, converts tool results to Anthropic blocks, and attaches supported ephemeral cache-control breakpoints to stable system/tools/history positions. Inline system messages are retained only when the selected route **and model** advertise support; otherwise the adapter repairs/demotes them. |
| Native OpenAI | Sends OpenAI message/tool forms and may supply a stable `prompt_cache_key`. Compatible OpenAI-shaped routes are not assumed to support native-only cache or message features. |
| Gemini / Vertex | Converts messages to native role/parts structures. A system instruction may be represented as an initial user turn plus a model acknowledgement where required by the transport. |
| Ollama | Sends Ollama chat messages and separate image fields. `num_ctx` is a route option and can cap the usable window independently of a model-family headline limit. |
| `openai:plan` Codex | The leading system message becomes thread instructions. An existing Codex thread receives only the latest user input because Codex retains prior turns server-side; a fresh thread is seeded from Kestrel's selected transcript. Changes to thread-scoped model/instruction/tool settings invalidate the cached thread. So does a turn Kestrel abandons before Codex ends it (an idle or inactivity timeout, a Stop), because Codex may still be running that turn on the thread. |

For `openai:plan`, the per-turn Kestrel projection and Codex's server-side
thread occupancy are different measurements. Codex token-usage notifications
drive the latter. Do not infer server thread occupancy from the size of one
outbound turn.

Above the configured occupancy threshold the pre-turn check first estimates a
fresh thread seeded from Kestrel's own history (#4800,
[`agent/codex_reseed.py`](../../kestrel_sovereign/agent/codex_reseed.py)).
Codex keeps every turn as it was sent, retrieved context included, and Kestrel
replays past turns without it, so the fresh seed can be far smaller. The
estimate reads the history with the turn's own loader and counter and adds
the pinned summary, the incoming message, the ceiling of the turn's retrieval
budget and the thread's fixed cost: measured on the thread's first request,
and never under the configured Codex base
(`KESTREL_OPENAI_PLAN_RESEED_FIXED_TOKENS`, default 8,650) plus Kestrel's count
of the thread's instructions and tools. The read is the whole session, back to
its last compaction summary or to its start, bounded by the recorded plan's
history allocation in tokens rather than by the 50-row window ordinary turns
read (#4852): it widens until it holds the session and stops when the rows
read spend that allocation, and a read that stops there is cut. The turn that
seeds the fresh thread reads the same way, through the same bound. Nothing was
compacted, so while that reset stands a drop of the session's thread between
turns (a Stop, a poisoned or refused turn) makes the next turn read the same
way too, bounded by the session's latest plan. Kestrel does not predict a
turn's route, so that turn reads this way whichever provider serves it, and
recording its plan spends the read; every other turn reads the row window.
When the seed fits under the threshold and would hold the whole session
history, Kestrel resets the thread alone and stores nothing. The history is
whole only when the read was not cut at the allocation, no row is over the
per-message cap, the planner's recorded plan for the thread's latest turn
([`HistoryPlanSignal`](../../kestrel_sovereign/agent/context_stages.py)) kept
every row it loaded as that turn's prompt was sent (a row settled away where a
cut read opens belongs to the cut, not to the plan), and the whole history,
the pinned summary and the incoming message fit the smaller of that plan's history
allocation and the one the reseed turn will plan with. The second is sized by
the planner's own budget at the current row count, because the history share
steps down at 10 and 30 rows; a check that fails only against it is logged as
"allocation moved". With a recorded plan the whole estimate is sized for the
model that plan's budget was sized for (the turn's route model), not the
active model selection.
Otherwise, or when the estimate cannot be computed, Kestrel makes a
best-effort attempt to compact durable session history and resets the Codex
thread only after that compaction reports success. Too-short history and any
compaction error leave the thread unchanged and allow the turn to proceed.

Two rules stop a reset without compaction from repeating: a thread that is
back at the threshold within four turns of one compacts without a new
estimate, and a reseed turn whose read was cut, or that did not send every
loaded row whole (in its plan or in the prompt prepared for Codex), compacts
at the next turn at any occupancy. The second rule holds for every fresh
thread seeded while the reset stands, not only the first. A changed thread
configuration replaces the thread during a turn that has already read the row
window; if that window left out part of the session, the next turn compacts.
The adapter keeps these facts per session in
[`llm/codex_thread_seed.py`](../../kestrel_sovereign/llm/codex_thread_seed.py).

See the adapter modules in [`kestrel_sovereign/llm/`](../../kestrel_sovereign/llm/)
and the routing contract in
[LLM Service Architecture](LLM_SERVICE_ARCHITECTURE.md).

## Context diagnostics

### HTTP surface

`GET /api/agent/context-status` is the shared diagnostic entry point.

- Without an active session, it returns an idle status and does not query
  storage.
- For an active session, diagnostics load the same latest **50** eligible rows
  as the production turn and apply the same opening rule.
- Diagnostics read the same anchored governing constitution as a live turn.
  That read is explicitly non-mutating: a status request never creates or
  anchors a missing constitution, and the measurement fails instead of
  silently substituting an empty policy.
- The default (`full=false`) is a cheap, deliberately incomplete plan. It
  measures stable sections, history, pruning, and best-effort tool schemas but
  intentionally omits memory and RAG acquisition; those rows are reported as
  `unknown` or `skipped` with no token value.
- `full=true` uses the latest stored canonical user turn as the retrieval query
  and executes the production relevance gates, read-only memory/RAG lookup,
  elastic finalization, lumpy anchor, microcompaction, wrapper accounting, and
  final prune decisions. If no stored user query exists, the RAG row is
  explicitly labeled as lacking a representative query.

The response includes the resolved model/route identity, context limit,
response reserve, total budget, measured section breakdown, utilization and
warning status, route-cap details, salvage counters, and—when available—the
separate Codex thread occupancy. Tool-schema counts remain best-effort
estimates; provider framing is outside the plan. `silently_pruned_path_active`
is derived from the dry plan's projected prune span: it remains active when
automatic salvage is disabled or when any omitted in-memory/id-less row cannot
be linked to durable evidence. It is a projection, not observation that a
particular turn did or did not commit salvage evidence.

### Kestrel-plan parity boundary

`ContextManager.build_context_plan()` is the single context coordinator.
Production commits the plan's declared access/salvage side effects and renders
it; `context-status?full=true` renders the same plan in dry-run mode without
those writes. Both non-streaming and streaming live turns use the same
session-briefing decision. Dry-run salvage output reports id-bearing writes
that a live turn would require and separately counts pruned rows that cannot
map to durable ids, rather than pretending either class committed evidence.

This parity covers Kestrel's generic system prompt, history messages, dynamic
retrieval block, tool-schema estimate, and prune decisions. Provider-native
framing, stateful provider thread occupancy, and content transformations remain
owned by the selected adapter and are not represented as Kestrel context-plan
bytes. The cheap `full=false` response is explicitly incomplete as described
above.

## Context feature and tool surface

The bundled Context feature exposes `context_status` using the same shared
status computation as the HTTP endpoint, in cheap mode for the active session.
It also exposes explicit operations for:

- summarizing or hierarchically compacting selected history;
- marking, excluding, and restoring messages;
- creating, listing, inspecting, applying, popping, dropping, and saving
  context stashes; and
- recursively querying a bounded context source.

These tools are operator/agent-invoked persistence operations. In particular,
`compact_context` creates a durable summary marker and marks original rows
excluded; the originals remain restorable. A summary marker is filed in the
session its originals share. When they share none, it follows the newest
stored row. These tools must not be described as proof
that automatic Context C salvage runs on every production prune.

The generated tool and command inventory remains
[`KESTREL_FEATURES.md`](../../KESTREL_FEATURES.md).

## Durable salvage status

Three distinct behaviors coexist:

| Behavior | Status |
|---|---|
| Default lumpy history omission; source rows remain stored | **Shipped** |
| Manual durable compaction/exclusion through Context tools | **Shipped**, when invoked |
| Codex occupancy-triggered durable compaction | **Conditional best-effort**, on `openai:plan`, when a reset without compaction would not carry the whole history (#4800); the thread resets only after successful compaction |
| Synchronous salvage marker/write plus background `SalvageWorker` processing during automatic pruning | **Conditional**, behind `KESTREL_CONTEXT_C_DURABLE_SALVAGE` and limited to pruned spans that map to id-bearing persistent history |
| Complete automatic Context C lifecycle and all guarantees in the original design | **Aspirational** |

When the experimental flag is enabled, the planner describes every projected
pruned span. Its id-bearing subset enters the conditional path and fails closed
if the durable store or marker/write is unavailable. Any id-less subset—such as
`ISOLATED` in-memory history—is reported as unmappable and does not enter that
write branch. The asynchronous worker and janitor live in
[`kestrel_sovereign/agent/salvage.py`](../../kestrel_sovereign/agent/salvage.py).
The plan-derived status indicator is still a projection rather than per-turn
commit evidence, and this partial implementation does not make every state
machine, dispatcher, UX, or recovery guarantee in the design record current.
See
[Context C Durable Salvage](CONTEXT_C_DURABLE_SALVAGE.md) for the intended
end state.

## Evidence and regression anchors

Focused tests for the runtime contracts include:

- canonical versus rendered storage and replay:
  [`test_canonical_transport_split.py`](../../tests/unit/test_canonical_transport_split.py)
  and
  [`test_conversation_sent_form.py`](../../tests/unit/test_conversation_sent_form.py);
- elastic budgets and route caps:
  [`test_elastic_token_budget.py`](../../tests/unit/test_elastic_token_budget.py)
  and
  [`test_model_catalog.py`](../../tests/unit/test_model_catalog.py);
- lumpy pruning and cache stability:
  [`test_lumpy_prune.py`](../../tests/unit/test_lumpy_prune.py);
- retrieval and whole-window measurement:
  [`test_context_stages_equivalence.py`](../../tests/unit/test_context_stages_equivalence.py)
  and
  [`test_context_breakdown_measurement.py`](../../tests/unit/test_context_breakdown_measurement.py);
- context-status behavior:
  [`test_context_management.py`](../../tests/unit/test_context_management.py).

## Related contracts

- [LLM Service Architecture](LLM_SERVICE_ARCHITECTURE.md) — vendor, route,
  model, adapter, and mandate ownership.
- [Memory System](MEMORY_SYSTEM.md) — memory scoring and consolidation.
- [Memory Ownership](MEMORY_OWNERSHIP.md) — ownership boundaries among
  storage, retrieval, context, and features.
- [Storage Architecture](storage/STORAGE_ARCHITECTURE.md) — persistence
  backends and data-layer contracts.
- [Context C Durable Salvage](CONTEXT_C_DURABLE_SALVAGE.md) — explicitly
  aspirational automatic-salvage design.
