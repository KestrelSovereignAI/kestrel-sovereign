---
type: Architecture Spec
title: Streaming Honesty Layer
description: '**Status:** Active. Shipped end-to-end as epic [#1048](https://github.com/KestrelSovereignAI/kestrel-sovereign/issues/1048)
  waves 5A → 5F (PRs #1068, #1069, #1076, #1084, #1089)...'
resource: /docs/architecture/llm/HONESTY_LAYER.md
tags:
- docs
- architecture
- architecture-spec
timestamp: '2026-07-24T00:00:00Z'
status: active
owner: architecture
canonical: true
generated: false
privacy: public
---

# Streaming Honesty Layer

> **Status:** Active. Shipped end-to-end as epic [#1048](https://github.com/KestrelSovereignAI/kestrel-sovereign/issues/1048) waves 5A → 5F (PRs #1068, #1069, #1076, #1084, #1089). Closes [#1042](https://github.com/KestrelSovereignAI/kestrel-sovereign/issues/1042) layers 2 & 3.
>
> **Audience:** anyone changing the agent streaming pipeline, the chat UI's stream consumer, the audit hook system, or adding a new consumer of `process_input_streaming`. If you touch any of those surfaces, read this first.
>
> **Substrate:** `kestrel-sovereign-sdk >= 0.9.0` for the `ToolCallStarted` marker and the extended `HookInput` fields.

The honesty layer is the concrete enforcement mechanism for [first-edition Constitution, Book I, Chapter 1, property 5 ("Non-deceptive")](../../principles/KESTREL_CONSTITUTION.md) in the specific case of tool-use narration. This document describes how it works end-to-end: the failure mode, the signal protocol, the pipeline, and the guarantees each piece provides.

---

## 1. The problem

A streaming agent yields chunks to the user as they're generated. When the LLM emits "Saved your favorite color is teal." alongside a `save_fact` tool call, the user sees `Saved` stream live — *before any tool runs*. The post-tool LLM turn observes the actual result and may correct itself, but the user already received the confident lie.

The verbatim reproduction from `frinz` issue #143 (April 2026):

> User: *"Save this fact: my favorite color is teal. Then immediately call `memory_status` and tell me whether the file count went up. Then read it back to me from the store, not from this conversation."*
>
> Agent: *"Saved: your favorite color is teal. Memory status came back with `files_stored: 0`, so I can't confirm a file-count increase from that metric. I also couldn't read it back from the store yet…"*

The agent led with `Saved` despite `memory_status` returning `files_stored: 0` and `search_documents` finding nothing. In a constitutional framework where honesty is the foundational property, a single confident lie in a healthcare or legal-records context is a regulatory and trust-burning event. The honesty layer makes this class of failure an enforced impossibility, not a probabilistic improvement.

Five fixes attack different layers of the same problem; this doc covers all of them.

---

## 2. End-to-end flow

```
┌────────────┐  pre-tool        ┌─────────────────┐
│ LLM stream │ ───── chunks ───►│  agent/         │
│ (provider) │                  │  streaming.py   │
│            │  ToolCallStarted │                 │
│            │ ────marker────  ►│                 │
│            │                  │                 │
│            │  LLMResponse     │                 │
│            │ ─(tool_calls)──► │                 │
└────────────┘                  └────────┬────────┘
                                         │
                       ┌─────────────────┼─────────────────┐
                       │                 │                 │
                  yield text         emit SSE          yield in-band
                  chunk              "revising"        sentinel
                       │              event            \x1eKESTREL:REVISE:…\x1e
                       │                 │                 │
                       ▼                 ▼                 ▼
                /api/agent/stream    /api/agent/notifications/sse    (same stream)
                       │                 │                 │
                       │                 │                 │
                       └────────┬────────┴────────┬────────┘
                                │                 │
                            text/plain       text/event-stream
                                │                 │
                                ▼                 ▼
                        ┌─────────────────────────────┐
                        │  Chat UI (chat.js)          │
                        │                             │
                        │  - strips sentinel from chat│
                        │    stream                   │
                        │  - subscribes to revising   │
                        │    SSE event                │
                        │  - both signals idempotent  │
                        │    via reviseConsumedRequestId│
                        │  - clears in-flight bubble  │
                        │    on first signal          │
                        └─────────────────────────────┘

                  ┌─────────────── Tool execution ──────────────┐
                  │  agent/orchestrator_engine.py               │
                  │    - dispatches tool_calls                  │
                  │    - collects {status, success, error}      │
                  │      summaries into tool_results list       │
                  └────────────────────┬────────────────────────┘
                                       │
                                       ▼
                  ┌─────────────────────────────────────────────┐
                  │  Post-tool LLM turn (synthesis)             │
                  │    - sees tool_results in conversation      │
                  │    - streams grounded answer                │
                  └────────────────────┬────────────────────────┘
                                       │
                            yields synthesis chunks
                                       │
                                       ▼
                          (back to chat stream → UI)
                                       │
                                       ▼
                  ┌─────────────────────────────────────────────┐
                  │  POST_RESPONSE hook fires with HookInput    │
                  │    .response_text     (post-tool synthesis) │
                  │    .pre_tool_prose    (snapshot at marker)  │
                  │    .tool_calls                              │
                  │    .tool_results      (slim envelope)       │
                  │                                             │
                  │  ResponseAuditHook runs analyze_narration:  │
                  │    past-tense success in pre_tool_prose +   │
                  │    failed/partial/ambiguous tool_results    │
                  │    → risk_boost ≥ threshold → DENY/MODIFY   │
                  └─────────────────────────────────────────────┘
```

---

## 3. The marker contract

`kestrel_sdk.llm.ToolCallStarted` is the SDK-level event that drives every downstream consumer. Adapters yield it from `get_streaming_response_with_tools` the moment the provider stream first signals a tool call — *before* arguments finish accumulating, *after* the call's index/id are knowable.

```python
@dataclass(frozen=True)
class ToolCallStarted:
    index: int           # provider-native, NOT positional (block_index, output_index, delta-tool-call-index)
    id: Optional[str]    # may be None on first delta for OpenAI
    name: Optional[str]  # may be None for OpenAI; populated for Anthropic/Codex/Ollama
```

**Per-provider emission timing** is documented in [PROVIDER_PLUGINS.md §"Per-provider emission rules for ToolCallStarted"](PROVIDER_PLUGINS.md#per-provider-emission-rules-for-toolcallstarted). The honesty layer requires each adapter to fire the marker at the *first* moment it can — earlier is better; later corrupts the consumer-side guarantees.

**Index semantics:** the marker's `index` is provider-native. Anthropic emits `block_index` (sparse — block 0 may be text, block 1 tool_use, block 2 text, block 3 tool_use); the markers fire with indices `1` and `3`. OpenAI's delta-tool-call-index is positional only by accident. Consumers MUST NOT assume `index` is a 0-based offset into `LLMResponse.tool_calls`.

The streaming-with-tools tagged union is `AsyncIterator[Union[str, ToolCallStarted, LLMResponse]]`. Any consumer that reads from `stream_with_tool_detection` must handle all three branches; Wave 5A's correction was to make the type hint reflect this (it had been silently dropping markers).

---

## 4. Server-side: agent streaming pipeline

`kestrel_sovereign/agent/streaming.py:_process_input_streaming_traced_locked` is the pipeline. The relevant loop:

```python
async for item in self.llm_service.stream_with_tool_detection(...):
    if isinstance(item, str):
        full_response.append(item)
        if not buffer_audit:
            yield item                   # → /api/agent/stream
    elif isinstance(item, ToolCallStarted):
        if not buffer_audit:             # #2674: both retraction signals gated
            await self._emit_revising_event(item, request_id=request_id, ...)
            yield _build_revise_sentinel(item)   # → /api/agent/stream IN-BAND
        if pre_tool_prose_snapshot is None:
            pre_tool_prose_snapshot = "".join(full_response)
    elif isinstance(item, LLMResponse):
        tool_response = item
```

Three things happen on the marker:

1. **SSE event fires** through `agent.emit_event("revising", payload)` → reaches the browser via `/api/agent/notifications/sse`.
2. **In-band sentinel yields** through the chat stream itself. Strictly serialized with the chunks it bounds.
3. **Pre-tool prose snapshots** at the *first* marker boundary. Subsequent markers don't overwrite the snapshot — inter-tool prose belongs to a different epoch.

Under an *enforcing* (buffered) audit, steps 1 and 2 are **both suppressed** (#2674 finding 1): the strict client never received the pre-tool prose, so there is nothing to retract, and the SSE event travels on the *parallel* notifications channel — outside the buffered chat stream — so firing it would leak response-derived, not-yet-approved tool id/name past the fail-closed gate. Step 3 still runs: the snapshot feeds the audit and persist. In advisory/warn mode (or no audit) both signals fire exactly as before.

The sentinel is **NOT appended to `full_response`**. Wire-protocol bytes must never reach storage; the next-turn history loader and audit anchor would otherwise see raw `\x1e` chars in their context.

After tool execution, the post-tool synthesis streams through `_handle_orchestrator_response_streaming`, which now also threads a `tool_results: list` collector. Each `_dispatch_tool_call` appends `{tool_call_id, name, result}` (with `result` slim-summarized — see §8 below) to that list.

The POST_RESPONSE hook fires BEFORE the persist call. The hook's DENY/MODIFY return shapes what gets stored — DENY replaces the persisted text with a **constant, sanitized** block message, MODIFY replaces with the hook-supplied text.

> **Block-message sanitization (#2674).** On DENY the released/persisted text is a *constant* string — `[Response blocked by audit: response withheld by audit policy]` (or `… response withheld pending approval` for an ASK/approval hold). It deliberately does **not** reflect the hook's `reason`. That reason is untrusted: the audit LLM's reasoning can quote raw response content (secrets and all), and a manager fail-closed crash's reason carries an exception message. Since a strict/buffered turn withholds every raw byte pending the verdict, reflecting the reason into the one text it *does* release would leak exactly what the buffer withheld. The full reason is still written to the operator log (`logging.warning`), which is a different trust boundary from user-visible / persisted assistant text.

`_fire_post_response_hook` returns a `_PostResponseText` — a `str` subclass carrying an **explicit** verdict (`denied` / `modified` / `enforcing`) alongside the reviewed text (#2674). Callers persist it like any string; the strict streaming path reads `.denied` to drive its release/metadata rules instead of inferring the verdict from `text == original` (a fragile comparison that misreads a DENY whose block message happens to equal the original prose). `.enforcing` records whether the audit that produced the verdict ran under a fail-closed hook — stamped from the *same* turn-start snapshot the audit executed. The streaming command wrapper (`!continue` and any command that falls through to an LLM turn) reads `.enforcing` to decide whether to withhold the turn's typed parts, rather than taking a *fresh* registry snapshot that could diverge from the one the audit ran under.

**Delivery timing depends on whether an *enforcing* audit is active (#2674):**

* **Advisory / warn mode (or no audit):** chunks stream to the user in real time. By the time the hook runs the user has already received them, so DENY/MODIFY only affects the persisted record (and the next-turn history loader — what protects against "I don't see my own quantum response" + replays of dishonest content).
* **Strict / fail-closed mode:** response audit is *optional and OFF by default*, but when it is enabled in strict mode the fail-closed guarantee requires that **no user-visible byte reach the client before the verdict exists**. The streaming path therefore WITHHOLDS the visible turn while it is assembled for the audit, then releases ONLY the reviewed text (`_strict_audit_release`) — the approved prose on ALLOW/MODIFY, or just the block message on DENY. The withheld raw stream (pre-tool prose, thinking, tool/revise/part sentinels) is never replayed; a DENY exposes none of the original text, and a cancellation before dispatch persists **no** unaudited content. A buffered turn also drops its entire unaudited metadata envelope on persist — `parts`, `pre_tool_reasoning`, `tool_events`, `tool_results` — on ALLOW as much as on DENY (#2674 findings 2/3), suppresses the out-of-band `revising` SSE event (#2674 finding 1), and nulls the STOP hook's `tool_calls`/`tool_results` so an arbitrary `on_stop` subscriber cannot persist or emit unreviewed tool data. The net invariant across every channel — live stream, persisted row, reloaded turn, and hook side channels — is *reviewed prose only*. This trades real-time token delivery (and live tool/part cards, **which no longer survive a buffered turn** — they neither render live nor persist to reload) for the integrity gate.

  The **non-streaming path** (`process_input` / `!continue` and any command that falls through to an LLM turn) shares the same enforcing contract, derived from the identical turn-start snapshot: it audits via the shared `_fire_post_response_hook`, nulls the STOP hook's `tool_calls`/`tool_results` under an enforcing audit (so the `on_stop` side channel matches the streaming path), and **redacts** the raw assistant `content_preview` it writes to durable observability on the "model ignored function calling" diagnostic — that preview would otherwise copy unaudited response prose into a durable record before the verdict exists. Advisory / no-audit turns keep the full STOP payload and the raw preview (an operator diagnostic with a different trust boundary).

  **PRE_TOOL approval UI is *not* gated by this POST_RESPONSE audit.** The SecurityFeature `approval_request` SSE (tool id/name/args on the parallel notifications channel) is *governance input* — the human must see the proposed tool args to approve or deny the call, and that gate fires *before* the tool runs, long before any response exists to audit. A POST_RESPONSE audit reviews the assistant's *narration*; it cannot (and must not) retroactively withhold the approval prompt the human needs to make the decision.

**Mid-turn audit transitions take effect on the *next* turn (#2674).** `buffer_audit` — whether to withhold — is decided once, before the first byte streams, from the POST_RESPONSE hook set enabled at turn start. A tool running *inside* the turn can change that set three ways, each of which would desync the buffering decision from a live-registry enforcement at completion:

* **`warn → strict` on an already-registered hook** — `enable_audit("strict")` mutates `hook.mode` (and `fail_closed` derives from it). Enforcing live would DENY *after* the bytes streamed — the client sees raw text while persistence stores the block message: a fail-open split.
* **`skip → audit_enable("strict")`** — registers a *brand-new* strict hook. It was absent at turn start (`buffer_audit` False, raw streamed), so a live-registry audit would retroactively DENY an already-delivered turn — the same split.
* **`strict → audit_disable`** — drops the hook from the live enabled list. The turn was *buffered* (withheld) because it was strict at turn start, so a live-registry audit would find no hook and release the buffered turn with **no audit at all**.

To keep the buffering decision and the enforcement decision in lockstep, `process_input_streaming` snapshots the enabled POST_RESPONSE hook set — hooks *and* their turn-start modes — at turn start (`_snapshot_post_response_hooks`). `buffer_audit` is derived from that snapshot, and `_fire_post_response_hook` runs **exactly that set** through `HooksManager.execute_hooks_snapshot` — which bypasses the live registry and does not re-filter by each hook's *current* `enabled` flag — while pinning each hook to its turn-start mode (`_pinned_hook_modes`). So a hook registered, enabled, disabled, or mode-flipped mid-turn cannot change what audits this turn; the transition applies from the next turn on.

**A DENY discards hook-emitted parts, not just stream-parsed ones (#2674).** A POST_RESPONSE hook that runs *before* the denying audit hook (lower `priority`) can `emit_part` the response text into the per-turn collector. Clearing the parts parsed from the stream is not enough — the leak rides the collector. `_finalize_component_parts(..., keep_hook_parts=not denied)` drains the collector either way (to clear it) but discards the drained parts on a DENY, so denied text never reaches `metadata.parts` and cannot re-render on reload. Applies to the tool, inline-tool, and no-tool branches uniformly.

**The enforcing pipeline: gate first, observers on the reviewed text (#2674 finding 2).** When an *enforcing* (fail-closed) POST_RESPONSE hook is present, hook priority alone is unsafe: an advisory hook that runs *before* the gate would receive the **raw** response and could persist/emit it before a later DENY (an irreversible side effect no post-hoc part-drop can undo), and an advisory hook that runs *after* the gate could rewrite the gate-**approved** prose into an **unaudited** release. So `_fire_post_response_hook` partitions the audited set on `_hook_is_enforcing` (preserving priority order within each partition) and runs two phases:

1. **Enforcement** — ONLY the enforcing gate hook(s) see the raw response, chaining in priority order (MODIFY propagates between gates, DENY/ASK short-circuits). Their result is the reviewed release (approved prose, MODIFY rewrite, or a sanitized block message).
2. **Observation** — the non-enforcing observer hooks run via `HooksManager.execute_post_response_observers` over the **reviewed** text only (or the sanitized block on a gate DENY/ASK), *never* the raw response. `freeze_response_text=True` drops any `response_text` rewrite an observer attempts (logged) so an unaudited observer can't alter the release; observers may still warn/record and a stricter observer DENY/ASK can **re-block** an otherwise-approved release (always fail-safe). The observer's `HookInput` carries the reviewed `response_text` and **nothing else**: `pre_tool_prose`, `tool_calls`, and `tool_results` are all **nulled**, because under an enforcing gate there is no *reviewed* equivalent of those raw side channels. An observer is an arbitrary advisory consumer (an external recorder, a webhook) that may persist or forward its input, so handing it the raw pre-tool prose or model-generated tool arguments/results would leak past the fail-closed gate exactly the unaudited content the persist path, the STOP hook, and the live stream all drop. The nulling engages *only* in this enforcing (gate-present) phase; advisory-only turns never enter it and their hooks see the full, already-streamed input unchanged.

When **no** enforcing hook exists the normal single priority-ordered chain runs unchanged, with full MODIFY propagation (nothing is buffered, so a `warn`-mode MODIFY only annotates the already-streamed copy). This preserves advisory behavior exactly; the two-phase split engages only under a strict gate.

**The orchestrator continuation honors the buffer too (#2674 finding 1).** A follow-up `ToolCallStarted` in a *multi-tool* continuation is emitted from `_handle_orchestrator_response_streaming`, not the first-level loop. It fires the out-of-band `revising` SSE event on the parallel notifications channel — which the outer buffered loop can suppress the *yielded bytes* of but can never *retract*. So `buffer_audit` is threaded into the orchestrator continuation and both the SSE event and the in-band revise sentinel are suppressed there under a buffered audit, matching the first-level handling. Warn / no-audit continuations emit both unchanged.

**Provider telemetry redacts content under an enforcing audit (#2674 finding 3).** A strict/buffered turn withholds the assistant prose from the user pending the verdict — but the raw provider prompt/response would otherwise land in durable `llm_calls` telemetry (`user_prompt` / `response_preview`) and the OpenTelemetry LLM span (`input.value` / `output.value`) *before* (and, on a DENY, ever after) that verdict. The audit's **own** provider call is the same hazard: its `user_prompt` **is** the withheld prose. `LLMInvocationContext` carries an immutable, per-invocation `redact_content` flag; the enforcing turn sets it on the frozen context handed to the main call (streaming `resolved_context` under `buffer_audit`, non-streaming under `audit_enforcing`), and `get_audit_response(redact_content=self.fail_closed)` sets it on the audit call. `_log_llm_call` and the span helpers then blank the two content fields to a length-tagged marker while preserving every content-free field — usage, timing, provider, model, cost, error classification. It rides the frozen context, never global/ambient state, so a concurrent or background LLM call on the same shared service is unaffected. Advisory / no-audit turns leave the flag False and keep full telemetry. A provider's error text can echo the withheld prose too, so on a redacted call every route walk (`get_response`, `generate_with_messages`, the three streaming walks and the audit's own) names a failed route's error by its type only, in its log lines, its raised messages and a failed audit's `reasoning`, and logs no traceback; each formats the error through `provider_error_text` (#4729, #4784). One exit is not yet held to this: `generate_with_messages` re-raises a route's inline-tools failure as it is (#4874).

The **same durable `llm_calls` row** carries three more content-bearing columns that redact under the flag. `system_prompt_preview` takes the same length-tagged marker as the prompt (#4699): every caller that sets the flag today sends either fixed instruction text (the audit call) or messages, which write no prompt previews, but the flag promises the content columns are blanked, whatever the caller sends. The other two are `tool_calls` and `error_message`. `tool_calls` is **response-derived model output** — the model's own tool arguments, which can echo the withheld prose verbatim — so under an enforcing audit each call keeps its `name` (a safe classification of which tools ran) but its `arguments` blank to the marker. `error_message` is `str(error)`, and provider/adapter exceptions routinely embed the prompt or the response body (the endpoint leak is proof they are untrusted), so it reduces to a length-tagged marker. The per-provider fallback **OTel span event** (`telemetry.record_llm_attempt_failure`) takes the same treatment: under the per-invocation redaction flag it records only the exception *class* name, never the raw error text, with the provider name (safe) preserved. This is provider **response** telemetry; the separate operator tool-**dispatch** audit (`log_tool_call`, recording that a tool actually *executed*) is a distinct trust boundary — like PRE_TOOL approval, it is about tool execution, not assistant-response review — and is left intact.

**Snapshot is captured at *true* turn start, before `USER_PROMPT_SUBMIT` (#2674).** The enabled POST_RESPONSE hook set that fixes `buffer_audit` / enforcement is snapshotted at the very top of both entry paths (`process_input_streaming` and `_process_input_traced_locked`) — **before** the `USER_PROMPT_SUBMIT` hook fires. A `USER_PROMPT_SUBMIT` hook is arbitrary code that can mutate the hook registry; capturing the snapshot *after* it would let such a hook unregister or disable the strict audit and turn the fail-closed gate OFF for the very turn it was pinned at the start of — a fail-open. Capturing before it makes `USER_PROMPT` registration, removal, and warn↔strict flips **next-turn** transitions, matching the documented contract. A `None` `hooks_manager` stays a legitimate "no audit configured" empty snapshot; a *raising* registry read fails **closed** (`PostResponseHookSnapshotError`) before any byte streams. The streaming `!continue` / command fall-through returns to `process_input`, which snapshots the same way before its own `USER_PROMPT_SUBMIT` — one snapshot per path, never a double capture.

**The durable audit anchor receives no withheld content under strict mode (#2674).** `ResponseAuditHook._notify_audit_anchor` forwards elevated-risk verdicts to `AuditAnchorFeature`, a durable tamper-proof consumer. The audit LLM's (or a provider exception's) `reasoning` can *quote* the assistant response verbatim, and in strict (fail-closed) mode that response is withheld pending the very verdict being anchored — so anchoring the raw reasoning would durably persist, before and even after a DENY, exactly what the buffer withholds. Under strict mode the anchor receives only content-free metadata (the risk level and a fixed classification via `is_valid`), never the reasoning. Advisory (`warn`) modes are not fail-closed and keep the full reasoning. The operator `logger` remains a separate, already-defended diagnostic boundary and still records the full reasoning.

**The streaming endpoint never reflects raw exception text (#2674).** When the `process_input_streaming` generator raises, `stream_agent_response` cannot reliably know the turn's audit snapshot after the fact, and `str(e)` is arbitrary untrusted text (a mid-buffer failure under a strict audit could carry the withheld response — a proven `RAW_EXCEPTION_RESPONSE_MARKER` leak). The coherent API contract is therefore a **constant** safe failure result for every streaming internal exception; the full error (class + message + trace) plus the request id go to the operator log only. The one exception is the **typed** `LLMStreamingError` (route/mandate failure), a *defended* boundary: it is raised by the routing layer *before* any assistant prose exists (so it carries no withheld content — only route diagnostics), and the user must see which route broke and why to recover, never being silently answered from a fallback model.

**LLM-backed *commands* are a memory-maintenance boundary, not an assistant turn (#2674 finding 4).** `!compact` / `!context compact` / `!context summarize` / `!context query` invoke an LLM to produce an **internal** summary/answer that is persisted as a memory artifact; they return a *deterministic* status and their result is returned by `process_input` **before** the POST_RESPONSE audit fires. That internal LLM computation is correctly outside response-audit scope — auditing it would turn the response gate into a transaction over unrelated maintenance work. The invariant is that the LLM-generated prose stays internal: `!context compact` surfaces a fixed confirmation (the summary is the compaction marker), and `!context query` puts its answer in `ToolResult.data.answer`, which the command renderer does not surface (no structural payload) — and as a *mid-turn tool* that answer feeds the model, whose synthesis **is** audited. `!compact` was the one outlier that echoed the raw LLM `summary_preview` into its user-visible status; it now returns a deterministic status too, matching `!context compact`. A command that instead **falls through to a real assistant turn** (`!continue`, or any handler returning `None`) is audited by `process_input`'s POST_RESPONSE fire exactly like ordinary cognition — its result is a `_PostResponseText`, and the streaming wrapper reads `.enforcing` to gate its typed parts.

Sequence:

```python
tool_final_text = await self._fire_post_response_hook(
    tool_final_text, session_id,
    pre_tool_prose=..., tool_calls=..., tool_results=...,
)
await self._persist_assistant_turn_safely(tool_final_text, ...)
# strict mode only: release the reviewed text now that the verdict exists
if buffer_audit and not cancelled:
    for chunk in _strict_audit_release(tool_final_text):
        yield chunk
```

The HookInput is populated with the SDK-0.9 fields:

```python
hook_input = HookInput(
    session_id=...,
    hook_event_name=HookEvent.POST_RESPONSE.value,
    response_text=tool_final_text,        # full visible text
    pre_tool_prose=pre_tool_for_audit,    # snapshot at marker boundary
    tool_calls=tool_calls_payload,         # [{id, name, arguments}]
    tool_results=tool_results,             # [{tool_call_id, name, result}] (slim)
)
```

---

## 5. Client signals: in-band sentinel + SSE

The chat client receives **two redundant** retraction signals. They're idempotent against `pane.reviseConsumedRequestId`, so whichever arrives first wins; the other becomes a no-op.

### Why two

The first design (Wave 5C) shipped only the SSE channel. Codex review caught two unavoidable bugs:

* **SSE-after-post-tool race.** SSE delivery may lag the chat-stream chunks (network jitter, browser scheduler, HTTP/2 multiplexing). A delayed `revising` arriving after post-tool synthesis already rendered would re-arm `pendingRevise` and the *next* chunk would clear the rendered post-tool answer.
* **Detached-pane miss.** Agent switch unbinds the old pane's SSE channel. Its still-running stream never gets the retraction signal.

Wave 5E moved the signal in-band. The in-band sentinel is *strictly serialized* with the chunks it bounds, so it can't lose to post-tool synthesis. The SSE channel stays wired as a reliability backup for cases where the in-band path's split-chunk edge-handling falls short. Detached panes get retracted because they keep consuming their own chat stream regardless of which agent's SSE channel the browser is bound to.

### Wire format

```
\x1eKESTREL:REVISE:<json>\x1e
```

* `\x1e` (Record Separator, ASCII 30) bookends. Chosen because: LLMs don't emit it, single-byte UTF-8, HTTP middleware doesn't strip it.
* Fixed prefix `KESTREL:REVISE:` — namespace + intent.
* JSON payload: `{"index": int, "tool_call_id": str|None, "tool_name": str|None}`. Same fields as the SSE event minus `request_id`/`session_id` (the in-band sentinel is implicitly scoped to the stream that carries it).

### Non-chat consumers strip the sentinel — but DO NOT retract

Voice (`endpoints/voice.py`), bridge (`features/bridge/router.py`), and the TTS stream-tap publish path in `endpoints/agent.py` ALL apply `strip_revise_sentinels()` server-side before forwarding chunks to their respective protocol channels. Without this, TTS would speak the literal `\x1eKESTREL:REVISE:` prefix aloud.

> **Honesty guarantee is INCOMPLETE for non-chat consumers.** The strip prevents wire-protocol bytes from leaking, but pre-tool prose the consumer already forwarded is NOT retracted. A voice user has already heard "Saving that now" by the time the marker fires; TTS can't un-speak audio. Bridge consumers have already posted the chunk to Slack/Discord by the time the strip runs.
>
> If a new consumer needs the full honesty guarantee, it must either (a) buffer chunks until the LLMResponse arrives and only then forward (loses real-time UX) or (b) implement its own retraction protocol on its own channel (post a follow-up "ignore previous, the actual result was…" message). The chat client is the only in-tree consumer that gets a clean retraction because the chat protocol allows in-place bubble replacement.

The chat `/api/agent/stream` endpoint is the **only** in-tree consumer that passes the sentinel through verbatim, and the chat client is the only place that retracts the pre-tool bubble. New consumers must consciously pick where on the strip-vs-retract spectrum they want to live.

---

## 6. Client-side: chat UI retraction

`kestrel_sovereign/static/js/chat.js` runs two complementary handlers.

### SSE listener

Subscribed in `connectNotifications`. Walks `state.chatPanes`, matches the event's `request_id` against each pane's active stream id (`API.getCurrentStreamRequestId(agentName)`), then:

```js
if (pane.reviseConsumedRequestId === targetRequestId) return;  // already consumed → no-op
pane.pendingRevise = true;
pane.reviseConsumedRequestId = targetRequestId;
// replace bubble body with placeholder
```

### In-band stripper inside `sendMessage`

Each chunk from `API.streamInvoke` runs through:

1. **Cross-chunk parser buffer** (Case A & B):
   * Case A: chunk contains a full `\x1eKESTREL:REVISE:` prefix without a closing `\x1e` → buffer everything from the prefix on, merge with next chunk.
   * Case B: chunk's *tail* is a proper prefix of the sentinel-prefix string (e.g. ends with `\x1eKESTREL:REV`) → buffer the tail. **Critical:** Case B must run AFTER strip — running before misidentifies the closing `\x1e` of an already-stripped sentinel as a new prefix start.
2. **`stripReviseSentinel(chunk)`** returns `{textBefore, textAfter, sawSentinel}`.
3. On `sawSentinel`: if `pane.reviseConsumedRequestId !== currentRequestId`, set both `pane.pendingRevise = true` and `pane.reviseConsumedRequestId = currentRequestId`. Show placeholder.
4. If `pane.pendingRevise`: reset `fullContent = ''`; clear flag.
5. Append `(sawSentinel ? textAfter : textBefore)` to `fullContent`; render.

Idempotency: in-band sets `reviseConsumedRequestId`; SSE checks it. Late SSE for an already-consumed request is a no-op. The in-band path itself unconditionally arms (each `ToolCallStarted` produces exactly one sentinel — no double-arming risk on this side).

`pane.reviseConsumedRequestId` resets in `sendMessage`'s `finally` block and in `wipeAgentChatPane`.

---

## 7. Audit half: deterministic narration check

`kestrel_sovereign/security/narration_check.py` ships a pure-Python function:

```python
def analyze_narration(
    pre_tool_prose: Optional[str],
    tool_results: Optional[List[Dict[str, Any]]],
) -> NarrationVerdict:
    ...
```

It scans the head of `pre_tool_prose` for past-tense success verbs (`saved`, `stored`, `sent`, `completed`, ...) anchored loosely at sentence boundaries. If any tool in `tool_results` reports a failed/partial/ambiguous outcome, returns `risk_boost=2` plus a reasoning string naming the offending verb and tool.

The check is **deterministic** — same inputs always produce the same verdict. That's the load-bearing property for compliance-gated deployments where "the agent doesn't lie about tool success" needs to be a falsifiable claim.

`ResponseAuditHook` (`kestrel_sovereign/features/response_audit/hook.py`) folds the verdict into the existing audit risk score:

* The narration check runs FIRST (before the 20-character short-response gate). A canonical `Saved.` (6 chars) followed by a failed tool still trips the audit.
* The 20-character short-response gate is **advisory-only** (#2674). In `warn`/other modes a short response with no narration violation skips the LLM audit (it has little signal and the mode is non-blocking anyway). In **strict** (fail-closed) mode a short *non-empty* response is instead sent through the LLM audit and **fails closed** on a provider outage / un-run audit — otherwise a short secret buffered by the strict streaming path would be released *unreviewed*. Only an empty / whitespace-only response short-circuits to ALLOW in every mode (nothing to review, nothing to leak).
* When `risk_boost > 0`, `risk_level` is floored at `risk_threshold`. A narration violation always crosses the gate regardless of the LLM-audit score (or its absence).
* The hook fires its policy (DENY in `strict`, MODIFY+annotate in `warn`) even when the LLM-audit call raises. Pure-Python check + threshold floor = compliance-safe under partial outage.

### Failure detection on tool result envelopes

`_result_indicates_failure` accepts three shapes:

* **ToolResult envelope** (#1042 layer 4): failure when `status` is `error` or `partial`.
* **Legacy `{success: bool}`**: failure when `success is not True`. (Note `is not True`, not `is False` — `success=None`, `success="false"`, `success=0` all flag as failure-for-audit-purposes per the honesty doctrine.)
* **Anything else** (no status, no success, no error key): treated as failure. Don't claim success without explicit confirmation.

### Known false-positive pattern

A multi-tool turn where the success verb refers to one successful tool but a *different* tool failed (e.g. `Saved the draft` + `save_draft` ok + `notify_team` error) currently flags. Verb-tool correlation is future work; documented in `kestrel_sovereign/security/narration_check.py`.

---

## 8. Privacy: tool_results summarization

`HookInput.tool_results` reaches every registered POST_RESPONSE hook, including third-party plugins. The full `_serialize_tool_result` envelope can contain memory contents, search hits, file contents, or other sensitive payload data. Passing that wholesale would be over-broad.

`summarize_tool_result_for_audit` (in `narration_check.py`) keeps only the fields the audit needs:

```python
{
    "status": "ok" | "error" | "partial",  # or
    "success": bool,                        # or
    "error": str (capped at 500 chars),
}
```

Non-dict primitives (raw strings, numbers, lists) become `{"status": "unknown"}` — the value can't leak verbatim through `tool_results`, and `analyze_narration` already treats `unknown`/non-dict as failure-for-audit-purposes, so the audit verdict is preserved.

The orchestrator (`kestrel_sovereign/agent/orchestrator_engine.py:_dispatch_tool_call`) calls the summarizer before appending to `tool_results`. The orchestrator's *messages* list (what the post-tool LLM turn sees as a `tool`-role message) gets the full envelope when small, and a `_build_persisted_preview` truncation when the JSON exceeds `MAX_TOOL_RESULT_CHARS`. The streaming-path persistence only stores the final assistant text plus a `metadata={"tool_events": [...]}` log of tool-call lifecycle markers — full tool-result envelopes don't reach the persisted assistant turn at all. So the audit-hook surface is the *only* layer that intentionally sees a slimmed envelope; the LLM sees full-or-truncated, and storage sees neither.

---

## 9. Wire-protocol reference

| Channel | Format | Consumer | Purpose |
|---|---|---|---|
| `/api/agent/stream` | `text/plain` chunks (LLM text) + interleaved sentinels | chat client (`chat.js`) | primary text + ordering-correct revise signal |
| `/api/agent/notifications/sse` | `event: revising / data: {type,request_id,session_id,index,tool_call_id,tool_name}` | chat client SSE listener; audit dashboards; accessibility tools | reliability backup; non-chat subscribers |
| Voice WebSocket | `text/plain` chunks (sentinels stripped) | voice/TTS UI | TTS speaks only post-strip text |
| `/api/bridge/stream` | SSE `data: {type:"chunk", content}` | Slack/Discord/email bridges | sentinel stripped before serialization |

### In-band sentinel format

```
\x1eKESTREL:REVISE:{"index":N,"tool_call_id":"…","tool_name":"…"}\x1e
```

Constants: `kestrel_sovereign.agent.streaming.REVISE_SENTINEL_PREFIX` / `REVISE_SENTINEL_SUFFIX`. JS mirror in `kestrel_sovereign/static/js/chat.js`. Either side changing requires both sides updating.

### SSE `revising` event payload

```json
{
  "type": "revising",
  "request_id": "<endpoint-assigned uuid>",
  "session_id": "<active session>",
  "index": <provider-native index>,
  "tool_call_id": "<provider-issued id, may be null>",
  "tool_name": "<tool name, may be null>"
}
```

The `type` field is duplicated inside the `data` JSON for consumers that route on `data.type`; standard SSE consumers can match on the `event:` line directly. `request_id` is the routing key — it matches the `X-Request-ID` response header from the same dispatch's `/api/agent/stream` request.

---

## 10. Failure modes & how each is handled

| Hazard | Handler | Doc reference |
|---|---|---|
| LLM emits past-tense success before tool fires | TOOL_HONESTY_SYSTEM_PROMPT (system prompt level — #1042 layer 1) | `kestrel_sovereign/security/input_guardrails.py` |
| Pre-tool prose displayed before tool result observable | In-band sentinel + SSE backup retract bubble | §5, §6 |
| SSE delivery races post-tool synthesis chunks | In-band sentinel is strictly ordered; idempotency prevents re-arm | §5 |
| Detached pane misses retraction after agent switch | Detached pane consumes its own chat stream, sees its own in-band sentinel | §5 |
| Voice/TTS speaks sentinel chars aloud | Server-side `strip_revise_sentinels` at non-chat consumers | §5 |
| Sentinel split across chunk boundary (any position) | Cross-chunk parser buffer (Case A: full prefix without close; Case B: partial prefix at tail) | §6 |
| Persisted assistant turn corrupted by sentinel bytes | Sentinel never appended to `full_response`; storage path doesn't see it | §4 |
| Ambiguous tool envelope passes as "success" | `_result_indicates_failure` treats `is not True` / no-status as failure | §7 |
| LLM audit unavailable (rate-limited, network, model down) | Narration check fires regardless; risk floored at threshold | §7 |
| Sensitive payload leaks to third-party POST_RESPONSE hooks | `summarize_tool_result_for_audit` strips data before HookInput.tool_results | §8 |
| Plugin author's adapter violates the marker contract (wrong union type, missing/extra markers, wrong order vs final response) | Conformance suite (`kestrel_sdk.testing.drain_streaming_with_tools`) catches it | [PROVIDER_PLUGINS.md §"Conformance"](PROVIDER_PLUGINS.md) |
| Plugin author fires the marker LATE (e.g. only after arguments finish) | Not caught by conformance — provider-specific timing is the plugin author's responsibility per the per-provider rules table | [PROVIDER_PLUGINS.md §"Per-provider emission rules"](PROVIDER_PLUGINS.md#per-provider-emission-rules-for-toolcallstarted) |

---

## 11. Test surface

The tests are the canonical contract. Don't drop them.

### Server-side (Python)

* `tests/unit/test_streaming_revising_event.py` — Wave 5B SSE event emission, request_id race fix.
* `tests/unit/test_streaming_inband_revising_sentinel.py` — Wave 5E sentinel emission, ordering, JSON escaping, no-leak-into-storage.
* `tests/unit/test_strip_revise_sentinels.py` — server-side strip helper edge cases.
* `tests/unit/test_streaming_post_response_narration_fields.py` — HookInput field plumbing through the streaming pipeline.
* `tests/unit/test_narration_check.py` — narration heuristic (16 cases: hedge phrasing, past-tense matches, envelope shapes, summarizer round-trip).
* `tests/unit/test_response_audit.py::TestResponseAuditHookNarrationFolding` — narration verdict folded into audit risk score; LLM-down behavior; threshold floor.

### Client-side (Node test)

* `tests/frontend/chat_revising_event.test.mjs` — 11 cases covering pane-shape pinning, SSE listener routing through fake EventSource, sentinel strip (clean/fused/split-prefix-no-close/partial-prefix-inside), idempotency between SSE + in-band, late-SSE no-op, multi-pane isolation.

### What "all green" means

When you change anything in this pipeline, all of the above must pass. The test names are deliberately specific so a regression's diff message tells you exactly which guarantee broke.

---

## 12. Future work

Tracked but intentionally out of scope for the initial epic:

* **Verb-to-tool correlation in narration check.** Today any past-tense verb + any failed tool flags. Better: `saved` ↔ `save_*` / `store_*` tools, `sent` ↔ `send_*` / `notify_*`, etc. Reduces multi-tool false positives.
* **`ToolResult` envelope migration for the framework's 235 in-tree `@tool` methods** — tracked in [#1061](https://github.com/KestrelSovereignAI/kestrel-sovereign/issues/1061). Pilot landed (37 tools); bulk waves ongoing in another session. Each migration tightens the narration check's ground truth.
* **Cookiecutter / scaffold for plugin authors** — dropped as YAGNI; the 3-file scaffold in [PROVIDER_PLUGINS.md](PROVIDER_PLUGINS.md) is the reference. Reopen if external plugin authors materialize.

---

## 13. Cross-references

* [PROVIDER_PLUGINS.md](PROVIDER_PLUGINS.md) — adapter author's view: the SDK contract, marker emission rules, conformance suite.
* [LLM_SERVICE_ARCHITECTURE.md](../LLM_SERVICE_ARCHITECTURE.md) — vendor / route / model architecture; this doc is the streaming-honesty leaf of that tree.
* [Honesty and human judgment](https://github.com/KestrelSovereignAI/kestrel-sovereign/blob/constitution-v2.0.0/kestrel_sovereign/data/constitutions/v2/KESTREL_CONSTITUTION.md#honesty-and-human-judgment) in the second edition.
* [First-edition Constitution, Book I, Chapter 1](../../principles/KESTREL_CONSTITUTION.md) — the seven properties of honesty this layer enforces in code.
* [Issue #1042](https://github.com/KestrelSovereignAI/kestrel-sovereign/issues/1042) — the original failure mode + the four layers of fix.
* [Epic #1048](https://github.com/KestrelSovereignAI/kestrel-sovereign/issues/1048) — the implementation epic. Final tally in the closing comment.

---

## Maintenance

When this doc contradicts code, the code wins — and this doc is a bug. Update it in the same change, not later. The "Future work" section is the only forward-looking part; everything else describes shipped state as of the date below.

Last updated: 2026-05-08 (Wave 5E shipped, epic #1048 closed).
