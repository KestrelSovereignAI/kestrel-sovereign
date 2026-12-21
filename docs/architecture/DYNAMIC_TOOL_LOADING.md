---
type: Architecture Spec
title: Dynamic Tool Loading
description: '**Status:** Implemented **Author:** Design review **Date:** 2026-02-16
  **Affected files:** `kestrel_sovereign/kestrel_agent.py`, `kestrel_sovereign/features/base.py`,
  `kestrel_s...'
resource: /docs/architecture/DYNAMIC_TOOL_LOADING.md
tags:
- docs
- architecture
- architecture-spec
timestamp: '2026-07-24T00:00:00Z'
status: experimental
owner: architecture
canonical: false
generated: false
privacy: public
---

# Dynamic Tool Loading

**Status:** Implemented
**Author:** Design review
**Date:** 2026-02-16
**Affected files:** `kestrel_sovereign/kestrel_agent.py`, `kestrel_sovereign/features/base.py`, `kestrel_sovereign/prompts/system_prompt.md`

---

## Problem Statement

The Kestrel agent uses an orchestrator/subagent architecture where 25 features expose 147 individual tools. Every feature call today requires **two LLM roundtrips**:

1. **Orchestrator LLM** decides which feature to call, generates `task` and `context` strings.
2. **Subagent LLM** receives the task, decides which of the feature's tools to call, executes them, and returns a text summary.

This means even a trivial read operation like "what model am I using?" costs two LLM calls: the orchestrator dispatches to `model_agent(task="get current model")`, the ModelAgent subagent LLM decides to call `get_current_model()`, executes it, and summarizes the result back.

### Consequences

- **Latency**: Every feature interaction takes 2-4 seconds minimum (two LLM calls).
- **Cost**: Double token consumption for simple queries.
- **Behavioral impact**: The orchestrator naturally stops after one batch of subagent dispatches and asks the user what to do next. Because each dispatch is expensive, the LLM is reluctant to chain multiple operations autonomously.
- **Wasted reasoning**: The subagent LLM call for `list_models` is pure overhead -- there is no decision to make, just a function to call.

## Proposed Solution: Dynamic Tool Loading

After the orchestrator dispatches to a feature via the subagent path, that feature's individual tools become available for **direct calling** in subsequent orchestrator turns. No subagent LLM hop required.

### Lifecycle

```
Session start:
  Orchestrator sees 25 feature-level dispatch tools (unchanged from today)

First contact with a feature (subagent dispatch):
  orchestrator -> model_agent(task="list models") -> subagent LLM -> list_models() -> result
  Side effect: ModelAgent's 7 individual tools are registered with the orchestrator

Subsequent calls (direct execution):
  orchestrator -> list_models(provider="openai") -> tool.execute() -> JSON result
  No subagent LLM, no second roundtrip. Just function execution.
```

### Tool List Growth

The orchestrator starts with 25 tools (one per feature). As features are explored through subagent dispatch, their individual tools are added. After exploring 5 features, the orchestrator might have 55-60 total tools. This remains well within the context limits of any modern LLM.

## Architecture Details

### Current Flow (unchanged for subagent dispatch)

This is the existing code path in `_handle_orchestrator_response()` at line 1046 of `kestrel_agent.py`:

```python
# Orchestrator calls model_agent(task="list models", context="...")
feature = features_by_tool_name.get(tool_name)  # finds ModelAgent
result = await feature.execute_as_subagent(task=task, context=context)
# execute_as_subagent() makes its own LLM call, runs tools, returns text
```

### New Flow (direct execution for explored features)

When the orchestrator calls a tool name that matches an individual tool from an explored feature, bypass the subagent entirely:

```python
# Orchestrator calls list_models(provider="openai") directly
tool = direct_tools_by_name.get(tool_name)  # finds the AgentTool instance
result = await tool.execute(**args)
result = _serialize_tool_result(result)
# No LLM call. Just function execution -> JSON result.
```

### State Tracking

Add a set to track which features have been explored, and a dict mapping individual tool names to their `AgentTool` instances:

```python
# On KestrelAgent (or scoped to the orchestrator loop)
self._explored_features: Set[str] = set()
self._direct_tools: Dict[str, AgentTool] = {}        # tool_name -> AgentTool
self._direct_tool_defs: List[Dict[str, Any]] = []    # OpenAI format definitions
self._tool_to_feature: Dict[str, str] = {}           # tool_name -> feature_name
```

### Registration After Subagent Dispatch

After a successful `execute_as_subagent()` call, register the feature's individual tools:

```python
# In _handle_orchestrator_response(), after line 1062
result = await feature.execute_as_subagent(task=task, context=context)

# --- NEW: Register individual tools for direct calling ---
if feature.tool_name not in self._explored_features:
    self._explored_features.add(feature.tool_name)
    for tool in feature.get_tools():
        self._direct_tools[tool.name] = tool
        self._direct_tool_defs.append(tool.schema.to_openai_format())
        self._tool_to_feature[tool.name] = feature.tool_name
    logging.info(
        f"[DYNAMIC-TOOLS] Explored {feature.tool_name}, "
        f"registered {len(feature.get_tools())} direct tools. "
        f"Total direct tools: {len(self._direct_tools)}"
    )
```

### Tool Dispatch Logic

Modify the dispatch logic in `_handle_orchestrator_response()` to check direct tools before falling through to the unknown-tool error:

```python
# Current code at line 1046:
feature = features_by_tool_name.get(tool_name)
if feature:
    # ... existing subagent dispatch ...

# NEW: Check if this is a direct tool from an explored feature
elif tool_name in self._direct_tools:
    try:
        tool = self._direct_tools[tool_name]
        raw_result = await tool.execute(**args)
        result = _serialize_tool_result(raw_result)

        dispatch_duration = int((time.time() - dispatch_start) * 1000)
        await self.observability_store.log_tool_response(
            event_id=dispatch_event_id,
            success=True,
            duration_ms=dispatch_duration,
        )
        logging.info(
            f"[DIRECT-TOOL] {tool_name} executed directly "
            f"({dispatch_duration}ms)"
        )
    except Exception as e:
        logging.error(f"[DIRECT-TOOL] {tool_name} failed: {e}")
        result = {"success": False, "error": str(e)}
        # ... log failure ...

else:
    result = {"success": False, "error": f"Unknown feature tool: {tool_name}"}
```

### Dynamic Tool List for LLM Calls

The `feature_tools` list passed to `generate_with_messages()` must include both the original feature dispatch tools and any direct tools from explored features:

```python
# In _build_feature_tools() or at the call site
def _build_all_tools(self) -> List[Dict[str, Any]]:
    """Build combined tool list: feature dispatchers + explored individual tools."""
    tools = self._build_feature_tools()     # 25 feature-level tools
    tools.extend(self._direct_tool_defs)    # Individual tools from explored features
    return tools
```

This combined list is what gets passed to the LLM on each subsequent call within the orchestrator loop. The LLM can then choose between dispatching to a feature (for complex multi-step tasks) or calling an individual tool directly (for simple operations).

### Streaming Handler

The same changes apply to `_handle_orchestrator_response_streaming()` (line 1162). The direct tool dispatch path is identical except for the streaming activity indicators:

```python
elif tool_name in self._direct_tools:
    tool = self._direct_tools[tool_name]
    raw_result = await tool.execute(**args)
    result = _serialize_tool_result(raw_result)
    dispatch_duration = int((time.time() - dispatch_start) * 1000)
    yield f"-> {tool_name} ({dispatch_duration}ms)\n"
```

## What Changes

### `kestrel_sovereign/kestrel_agent.py`

| Location | Change |
|----------|--------|
| `__init__()` | Add `_explored_features`, `_direct_tools`, `_direct_tool_defs`, `_tool_to_feature` |
| `_build_feature_tools()` | Rename or add `_build_all_tools()` that appends `_direct_tool_defs` |
| `_handle_orchestrator_response()` | Add `elif tool_name in self._direct_tools` branch; after subagent dispatch, register tools |
| `_handle_orchestrator_response_streaming()` | Same direct-tool branch as non-streaming version |
| Tool list passed to `generate_with_messages()` | Use combined list instead of feature-only list |

### `kestrel_sovereign/features/base.py`

| Location | Change |
|----------|--------|
| `Feature` class | Add `get_tools_openai_format()` convenience method (optional -- callers can already do `[t.schema.to_openai_format() for t in feature.get_tools()]`) |

### `kestrel_sovereign/prompts/system_prompt.md`

| Location | Change |
|----------|--------|
| "HOW TO USE TOOLS" section | Add note explaining that after exploring a feature, its individual tools become available for direct calling |

## What Does NOT Change

- **Feature code**: No new decorators, annotations, or interfaces. Every existing `@tool` method works as-is.
- **Subagent dispatch**: The `execute_as_subagent()` path remains fully functional. The orchestrator can still delegate complex multi-step tasks to subagents.
- **`!command` routing**: Commands typed by the user still go through `CommandHandler`.
- **Feature isolation**: Subagent calls still get their own system prompt, LLM context, and tool scope.
- **Tool schemas**: `ToolSchema.to_openai_format()` already produces the correct format for individual tools.
- **Result serialization**: `_serialize_tool_result()` already handles all tool return types.
- **All 147 tools**: Every tool continues to work through the subagent path. Direct calling is purely additive.

## Example Flow

```
User: "Run a full diagnostic"

--- Round 1: Subagent dispatches (orchestrator -> 3 features) ---

orchestrator LLM call #1:
  -> model_agent(task="list models and check status")
     subagent LLM call -> list_models() -> get_current_model() -> text result
     Side effect: 7 ModelAgent tools now available directly

  -> memory_feature(task="check memory status")
     subagent LLM call -> memory_status() -> text result
     Side effect: 9 MemoryFeature tools now available directly

  -> task_feature(task="list pending tasks")
     subagent LLM call -> list_my_tasks() -> text result
     Side effect: 5 TaskFeature tools now available directly

[3 subagent LLM calls. 21 individual tools now registered for direct use.]

--- Round 2: Direct calls (NO subagent hops) ---

orchestrator LLM call #2 (tool list now includes 25 + 21 = 46 tools):
  -> get_current_model()         -> direct execute -> JSON
  -> get_episodes(limit=5)       -> direct execute -> JSON
  -> check_task_status(id="x")   -> direct execute -> JSON
  -> memory_status()             -> direct execute -> JSON
  -> wallet_balance()            -> Unknown (wallet not yet explored)

orchestrator LLM call #3 (same 46 tools, results from call #2):
  -> wallet_feature(task="check balance")  -> subagent dispatch
     Side effect: 13 WalletFeature tools now registered

[Total tools now: 25 + 21 + 13 = 59]

--- Round 3: Final synthesis ---

orchestrator LLM call #4: No tool calls, generates diagnostic report.
```

**Before dynamic tool loading:** This would require 4+ subagent dispatches with 4+ subagent LLM calls, plus orchestrator calls = ~8 LLM roundtrips.

**After:** 4 orchestrator LLM calls + 3 subagent LLM calls = 7 total, with Round 2 executing 4 tool calls at near-zero cost (no LLM, just function execution).

The real win is behavioral: after Round 1, the orchestrator sees cheap direct tools and is far more willing to chain calls autonomously instead of stopping to ask the user.

## Risks and Mitigations

### Tool count growth

**Risk**: If the user explores many features in one session, the tool list could grow large enough to degrade LLM performance or exceed context limits.

**Mitigation**: Cap the direct tool count at ~60-70. If the limit is reached, evict tools from the least-recently-used feature. Feature dispatch tools (the original 25) are never evicted. At 70 tools with ~100 tokens per tool definition, the tool section is ~7K tokens -- well within budget.

```python
MAX_DIRECT_TOOLS = 60

def _maybe_evict_direct_tools(self):
    """Evict least-recently-used feature's tools if over limit."""
    while len(self._direct_tools) > MAX_DIRECT_TOOLS:
        # Find the feature explored longest ago
        oldest = next(iter(self._explored_features))  # Set preserves insertion order in 3.7+
        self._evict_feature_tools(oldest)
```

### Loss of subagent context isolation

**Risk**: Direct calls skip the subagent's system prompt and multi-tool reasoning. A complex task that requires the subagent to chain multiple tools with intermediate reasoning would fail if called directly.

**Mitigation**: This is acceptable because:
1. The orchestrator still has the feature dispatch tool available. For complex tasks, it will naturally choose the higher-level dispatch.
2. Direct calls are best suited for simple read/query operations (`list_models`, `memory_status`, `get_episodes`).
3. The orchestrator LLM provides its own reasoning between direct tool calls -- it just cannot access the feature-specific system prompt.

### Name collisions between features

**Risk**: Two features could have tools with the same name (e.g., both have a `status` tool).

**Mitigation**: Prefix individual tool names with the feature name during registration if a collision is detected:

```python
if tool.name in self._direct_tools:
    # Collision - prefix with feature name
    prefixed_name = f"{feature.tool_name}__{tool.name}"
    self._direct_tools[prefixed_name] = tool
    # Update the OpenAI format definition too
```

In practice, current tools already use descriptive names (`list_models`, `memory_status`, `check_task_status`) so collisions are unlikely. A scan of all 147 current tool names should be done before implementation to verify.

### Direct call results differ from subagent results

**Risk**: Direct calls return raw JSON from `tool.execute()`, while subagent calls return a text summary from the subagent LLM. The orchestrator needs to handle both formats.

**Mitigation**: This is already handled. The orchestrator receives tool results as JSON in the `tool` role message regardless of whether the result came from a subagent or direct execution. The `_serialize_tool_result()` function ensures consistent JSON serialization. The subagent path wraps results in `{"success": True, "result": ...}`, and direct calls will use the same wrapper via `tool.execute()` which already returns that format (see `DynamicTool.execute()` in `base.py` line 593).

### Guardrail allowlist drift (#2929)

**Risk**: Every mechanism on this page *mutates the advertised tool list mid-turn* — exploration removes a feature's dispatcher from the schema view, LRU eviction sheds direct tools, and a context profile can hide either. The orchestrator's pre-execution guardrail (`validate_tool_arguments(..., known_tools=...)`) originally took that advertised view as its allowlist, so a name that dispatched successfully one call ago was rejected as "unknown" on the next — before the permission layer, and therefore with no `security_audit_log` row.

**Mitigation**: The allowlist is *derived*, never advertised-view-shaped:

- `_known_tool_names()` = the advertised view ∪ `_registered_tool_names()` (every enabled feature's dispatcher name and `@tool` names, plus every mounted direct tool). Loaded ⇒ known, by construction.
- `_dispatch_tool_call` resolves a name the visible maps don't carry against the same registry (a context-hidden dispatcher, or an unpromoted `@tool`) and dispatches it through the identical `PRE_TOOL_USE`/`POST_TOOL_USE` envelope — visibility is a prompt-budget decision, not a capability boundary. A soft-disabled feature (`enabled=False`) *is* a boundary and stays excluded.
- Both refusal paths (`tool_validation`, `tool_resolution`) write a `security_audit_log` row via `kestrel_sovereign.security.tool_audit.record_tool_rejection`, so a bounce is observable instead of inferred.

Regression coverage: `tests/unit/test_tool_allowlist_registry.py`.

### Same-turn allowlist shrink (#2935)

**Risk**: The orchestrator loops re-derive `_known_tool_names()` at the top of every tool iteration, so the set is rebuilt mid-turn by design. After #2929 one input could still shrink it with no configuration change. Exploring a feature mid-turn mounts its tools, and LRU eviction can then unmount an owner whose tools no feature's `get_tools()` carries: an MCP server's tools, or a tool renamed `<owner>__<name>` on a collision. That name leaves the registry. A tool that answered at call N was refused at call N+1 as not in the allowlist. Evicting a feature's own tools is harmless, since they stay resolvable through the feature.

**Mitigation**: while the agent's turn is live, `_maybe_evict_direct_tools` skips an owner holding a tool that turn was already allowed to call that no loaded feature provides. It reads the agent's live turn, not the calling task's, so a background MCP remount cannot unmount it either. Both routes a turn's tools take record what they let through: `_dispatch_tool_call` for the orchestrator loops and `execute_named_tool` for the codex inline executor, so a codex turn's MCP tool is held as well. Both position the call with one helper, `begin_tool_call`. A call a running tool makes by name in the same turn (a workflow runner, `signal_dispatch`) is recorded at that tool's own call index, not counted as a new call, and is held too. The call in flight is turn-scoped state (`kestrel_sovereign.turn_scope`), so this holds when the nested call runs on a codex reader task that a feature subagent's inline executor dispatched; it ends for every task holding it when the call returns.

At the cap, when every older owner is pinned or held, the owner whose registration overflowed the cap is the one LRU takes. An explored feature stays reachable through its dispatcher; an MCP server's mount is refused, and `register_dynamic_tools` returns how many of its tools are still mounted (none). Either way the eviction is logged at WARNING with the evicted tools and the held owners it passed over; an ordinary eviction stays at INFO. If no owner at all is evictable, nothing is unmounted: eviction stops with a WARNING naming the pinned and held owners, and the direct-tool count stays over the cap until the first registration after the turn. LRU applies normally to the next turn.

**Evidence**: every `_dispatch_tool_call` refusal carries what the allowlist held at that instant, built by `kestrel_sovereign.agent.tool_allowlist`. It goes into the `tool_guardrails` audit row (`tool_validation` or `tool_resolution`), ahead of the masked `args=`, and is logged at WARNING. It holds names, counts and digests only, never arguments:

- `in_set`, `size`, and a 16-hex SHA-256 digest of the sorted name set;
- `registry_generation`, the counter of registry changes that produced the set, and `registry_generation_now`. Mount, unmount, eviction, the constitution receipt tool, and feature load, enable and teardown each advance the counter;
- `features_enabled` (enabled/loaded) and `unreadable_features`, the features whose `get_tools()` raised and so dropped their names without any registry change;
- `turn`, `call` (how many tool calls into the turn, the constitution receipt call included), and `accepted_earlier_this_turn`. When it is `yes`, the call index, size, digest and generation of the most recent acceptance follow, so the transition is visible in one row.

On the `execute_named_tool` route the allowlist is the registry it resolves against (`_registered_tool_names()`). Its argument-check refusal writes the same evidence into its audit row. A name it cannot resolve raises `ToolNotRegisteredError` as before and logs the evidence: at WARNING when the turn already called that name, at INFO otherwise, since callers also probe for optional tools this way.

Feature enable and disable through the endpoints set `enabled` directly in places, so the feature counts, not only the generation, show a feature-map change.

Regression coverage: `tests.unit.test_tool_allowlist_turn_evidence`.

### Dispatcher arguments carried to direct tools (#3396)

**Risk**: A feature dispatcher takes `task` and `context`, and callers keep passing them after a feature's tools become direct. A `@tool` method that does not declare them raised `TypeError` before running, losing the rest of the call (a `shell` call's `capture_output=true`, for one). A misspelt argument is the opposite risk: dropping it would run the tool with a default.

**Mitigation**: Both direct-tool paths, `_dispatch_direct_tool` and `execute_named_tool`, pass the arguments through `kestrel_sovereign.agent.direct_tool_arguments.normalize_direct_tool_arguments` before `PRE_TOOL_USE`:

- An argument the tool's schema accepts passes through, `task` and `context` included. A native `@tool` method's arguments are first coerced to their declared types (below).
- A native `@tool` method's wrapper, Core's `DynamicTool` and the SDK's alike, coerces its arguments with the SDK's `coerce_tool_arguments` when it runs, so `"30"` reaches the method as `30` (#3921). The same coercion runs before `PRE_TOOL_USE` here, on a feature subagent's tool calls, in `TaskManager.execute_skill` and in the scheduler's hook gate (`SchedulerFeature._run_tool_hook_gated`), so the hooks authorize and the `a2a_tool_dispatches` row records the binding the tool runs with. A value its type refuses fails the call with the wrapper's message, naming the parameter and the type it expects. Any other tool's arguments are not coerced, since its `execute` receives them as sent.
- A `PRE_TOOL_USE` hook that rewrites an argument to a value the wrapper would still coerce (`limit: "7"`), by MODIFY or by mutating `tool_input` in place and allowing the call, has the call refused, on every one of those paths, the governed binding and the scheduler's hook gate included (`hook_rewrite_argument_error`). Every hook after the rewrite authorized `"7"` and the dispatch row records it, but the wrapper would run the method with `7`. The error names the rewritten parameters and their declared types, not their values. A rewrite in the declared types runs as authorized.
- A call the hooks refuse (DENY or ASK) is recorded with the arguments as they stood when the deciding hook ran: the hook input's `tool_input` after any earlier rewrite or in-place mutation, overridden by the deciding output's own `updated_input` (`decided_tool_input`, #3953). A call that runs is recorded with the same binding. So a redaction an earlier hook made stays in the dispatch row of a call a later hook denies, on the direct, named, governed binding and feature-dispatcher paths, and for a dispatcher's `PRE_SUBAGENT_CALL` refusal too. The chat loop records a `PRE_SUBAGENT_CALL` ASK as `policy_denied` with `error_class` `ApprovalRequired`: `result_status` has no approval value, and the `approval_required` it was given before failed the table's CHECK, so no row was written. A dispatcher whose `PRE_TOOL_USE` chain refuses still fires `POST_SUBAGENT_CALL`, and that hook receives the same refused arguments, from the chat loop and by name alike, whether or not the named caller captures them, and when the chat loop's response write fails and its error recovery fires the hook.
- `task` and `context` are dropped when the schema does not accept them and the call still carries what the tool needs.
- A call that dropping them would leave incomplete is refused instead (#3571): a tool that takes parameters would get none, or a required parameter (a JSON Schema's `required` list, or a `ToolParameter`'s `required` flag) is missing. Callers write the request itself into them (`get_github_issue_comments(context="issue_number=3552")`); dropping them ran the tool without it, so a required parameter failed as missing although the call had named it, and an optional one silently took its default. The error names the missing required parameters and the tool's parameters, and the refusal writes a `tool_validation` audit row carrying the arguments the call sent.
- Any other argument the schema does not accept refuses the call. The error lists the tool's parameters and suggests the closest one (`pr_number` → `pull_number`). The refusal writes a `tool_validation` audit row.
- What a schema accepts is the schema's own answer, not membership of `properties`, and the tool's original schema answers wherever there is one. A JSON-Schema object accepts its `properties` and every name a `patternProperties` pattern matches (unanchored, as JSON Schema defines). Unless `additionalProperties` is `false`, it accepts every other name as well, and validating those is left to the server.
- An isolated feature's tool is judged by the `input_schema` its service advertised (`IsolatedFeatureTool.input_schema`; any proxy may carry one as `input_schema` or `inputSchema`), never by the `ToolSchema` parameter list derived from it, which drops `additionalProperties` and `patternProperties`. A proxy whose service advertised no schema object leaves the arguments unchanged. An MCP tool's JSON Schema is its `schema.parameters`.
- Only a tool with no original schema, a native `@tool` method, is judged by its `ToolSchema` parameter list, which accepts exactly its parameters. A tool with no schema of either shape leaves the arguments unchanged.
- A server's pattern is never run as a regular expression: `(?:x?){4000000000}` exhausts memory matching even `task`, and `^(a+)+$` backtracks for minutes on a long model-chosen name, all on the event loop. Patterns are compared with `task` and `context` only, and only a literal one, optionally anchored with `^`/`$` (`^x-`, `^context$`), is evaluated, by string comparison. A generic name that any other pattern might match passes through, as does any other name a closed schema leaves to its patterns; the server validates them.

### Isolated tool schemas reach the model whole (#3925)

**Risk**: An isolated tool's model-facing `function.parameters` was rebuilt from the flat `ToolParameter` list derived from its service's `input_schema`. That list keeps each top-level property's type, description, default, enum and items, so nested `properties` and `required`, `additionalProperties`, nullable unions (`["string", "null"]` became `string`), `anyOf` and `$ref` never reached the model.

**Mitigation**:

- An `IsolatedFeatureTool` whose service advertised a schema object offers a deep copy of that schema, verbatim, as `function.parameters`, on the direct-tool mount and the feature-subagent path alike. `schema.parameters` stays flat for command help and argument-name checks, and marks a `[T, "null"]` property `nullable`.

**Contract.** A schema is data. Core never fetches anything it names. What it does with a schema is decided by closed rules, so a JSON Schema keyword no rule names cannot change the outcome. Every schema is either rejected at registration, sent as it is, or sent weakened: a weakened schema admits everything the original admits, and more. No rule tells a provider a type or constraint the schema does not, except that a tool's arguments, which are always an object, are sent to Ollama as one.

*Rejected at registration.* Registration raises `IsolatedToolSchemaError`, a preparation error, so the feature is unavailable and its child is retired. Its `problem` is one of:

- `TOO_DEEP`: an object or array is nested more than `MAX_ISOLATED_TOOL_SCHEMA_DEPTH` (64) levels deep, data under `default` or `examples` included. Copying the schema for the model, and every provider SDK encoding it, recurse through each level, while the isolated transport's JSON decoder admits documents far deeper than the interpreter stack.
- `NOT_JSON`: a value a request cannot carry: a number JSON cannot spell (`NaN`, `Infinity` or `-Infinity`), or a string or member name holding an unpaired surrogate, which UTF-8 cannot encode. The transport's decoder admits both, and the OpenAI SDK and httpx refuse to encode them.
- `NON_LOCAL_REFERENCE`: a `$ref`, `$dynamicRef` or `$recursiveRef` key whose value is a string not starting with `#`. Every object in the schema is checked, whatever keyword holds it: `contentSchema`, a vendor's `x-` keyword, `default`, `enum` and `examples` alike. A key whose value is not a string names nothing to fetch, so a property named `$ref` is not a reference.

The checks run in that order. Nothing else is rejected.

*Sent as it is.* OpenAI, OpenRouter, Anthropic, Claude Max and Codex receive the schema verbatim.

*Resolved.* Only the Google and Vertex adapters resolve references, because google-genai's `Schema` has no `$ref`. They resolve a local JSON pointer (`#` or `#/...`) only when the whole schema is one resource: no object below the root declares a string `$id` (or draft-04's `id`), and no object anywhere uses `$anchor`, `$dynamicAnchor`, `$dynamicRef`, `$recursiveAnchor` or `$recursiveRef`. The fragment is percent-decoded whole before it is read as a JSON pointer (RFC 6901 §6), so `#/$defs/a%2F$defs%2Fb` names `b` under `$defs` under `a`, and each token then unescapes `~1` and `~0`. The pointer is read against the document root. The target is inlined, with only the annotations `title`, `description`, `default` and `example` from beside the `$ref`.

*Weakened.* Each adapter's own conversion is the one place a keyword its provider cannot express is weakened:

- Ollama's SDK keeps only a property's `type`, `items`, `description` and `enum`. The adapter (`_ollama_parameters`) first makes the schema fit the SDK's models, which otherwise refuse the whole request: a `required` that is not a list of names, a property's `type`, `description` or `enum` of the wrong shape, and properties that are not an object are dropped; a property whose schema is `false` is omitted, and one that is not an object becomes `{}`. The SDK drops `$ref` and `prefixItems` but keeps fields beside them, so beside a `$ref` only a property's `description` (the root's `type` and `$defs`) stays, and `items` beside `prefixItems` is dropped. The SDK can send no root `type` but `"object"`, which a tool's arguments always are, so a root `type` that says anything else is dropped and sent as `"object"`.
- The Google and Vertex adapters project the schema into google-genai's `Schema` (`kestrel_sovereign.llm.gemini_schema.gemini_parameters`), which otherwise refuses the whole request: a `type` list becomes `nullable` or an `anyOf` (each type once, and a keyword that applies to none of the types dropped); a `type` that is not a JSON type name, and a keyword value of the wrong shape for its `Schema` field (a `description` that is not a string, a negative `minLength`, a `minimum` that is not finite or that a float cannot hold exactly, ...), are dropped; `oneOf` becomes `anyOf`; `additionalProperties` beside `patternProperties`, and `items` beside `prefixItems`, are dropped; and keywords outside `Schema` are dropped. Every reference that is not resolved becomes `{}` (any value): a non-local one, one in a schema of more than one resource, one that recurs into itself, one past the expansion budget (`MAX_REFERENCE_EXPANSIONS`, 256), and one whose pointer names no schema object. So does every constraint beside a `$ref`, which drafts disagree on and which, laid over the target, could close an object the schema leaves open. Inlining is bounded in depth separately from count (`MAX_PROJECTION_DEPTH`, 64, each inlined reference counting a level): a shallow schema whose references chain through object properties would otherwise recurse as deep as the chain is long. Past the depth a subschema becomes `{}`, and a keyword value nested deeper than the depth left is dropped.

The projections never raise: one tool's schema must not fail every turn it is offered on. When a reference or the depth bound costs Gemini a constraint, one warning from `kestrel_sovereign.llm.gemini_schema` names the tool (at most 200 characters) and counts each kind of weakening, never quoting the schema's own text.

Regression coverage: `tests.unit.test_isolated_tool_schema_exposure` and `tests.unit.test_tool_schema_provider_dialects`.

### A subagent's own calls in the dispatch log (#3778)

**Risk**: `a2a_tool_dispatches`, which `kestrel tool-dispatches` reads, recorded a feature dispatcher call only as its envelope. The calls the feature's subagent made inside it reached `security_audit_log` and nowhere else, so an irreversible call made through a subagent (a `talon_claim`, the `talon_cancel` that stopped it) could not be found where operators look for what an agent called.

**Mitigation**: `Feature._execute_subagent_tool`, the one path both of a subagent's doors (its own tool loop and the inline executor the codex app-server calls) run a tool through, writes a row for every call that completes, whatever its outcome: run, raised, refused by `PRE_TOOL_USE` (`policy_denied`, `PermissionDenied` or `ApprovalRequired`), refused before it ran (`ToolArgumentError`, `ToolArgumentRewriteError`), or not in the subagent's palette (`UnknownToolError`). Its `adapter` is `subagent:<Feature>.<tool>`. It is written in the calling task after `POST_TOOL_USE`, as the chat loop writes its own, so a call made inside the caller's database transaction writes its row in that transaction. A failed `ToolResult` keeps its status, and its error is the row's `error_message`.

Every row has a `dispatch_id`. Each positioned dispatch's `ToolCallContext` carries a durable `ledger_id`, and the envelope row is written with it: by the chat loop (including the required row a deferred result's completion writes), and by `execute_named_tool` for a feature dispatcher, on every transport. Once that row is written, the codex inline executor receives its single-use receipt, carrying the result's serialized form, so its executed-call recorder does not write the envelope a second time. When the envelope's own write is not confirmed, the executor receives the plain serialized payload, and the recorder writes the row under the same id. The envelope's row and the executor name the arguments the subagent ran with, after the inner `PRE_TOOL_USE` chain's rewrites. The executor returns an `InlineToolOutcome`, still the `(effective_args, result)` pair, naming the id, and the adapter copies it onto the call's executed entry. A subagent reads the id of the dispatch it runs inside once, when it starts, and each of its rows records it as `parent_dispatch_id`. A subagent run outside any dispatch, such as an A2A skill, records none. "Who cancelled this job?" is then one query: find the `talon_cancel` row, and the row whose `dispatch_id` is its `parent_dispatch_id` is the envelope, with the task the agent gave it.

A subagent's row, or a named envelope's, that the ledger refuses or fails to write is never reported as written. Native storage refuses one once execution authority is revoked, and no authority to write after that is added. The refusal is logged once, as a `WARNING` (`a2a_tool_dispatches row not written`) naming the `dispatch_id`, the tool, its `parent_dispatch_id` and the cause, and the call's own outcome or error propagates unchanged. A write whose COMMIT outcome is unknown or committed, or that left a native resource unretired, may have written its row: its `WARNING` says `write outcome unknown` (or `committed`), and that error is raised, so the caller reconciles rather than retries. A call that a cancellation or Stop ends before its row is written records nothing, as a top-level call does; the envelope's row is likewise written when the dispatch ends, so if the process is lost before then, its subagent's rows name a parent that has no row. Recording an interrupted call, and writing the envelope ahead and finalizing it afterwards, are the executor's "persist dispatch evidence" step (#3978).

Regression coverage: `tests.unit.test_subagent_tool_dispatch_ledger`.

### A subagent re-typing what its tools read (#4582)

**Risk**: A subagent that read a large file answered "read X" by typing the file back to the orchestrator. On 2026-12-19 a 98,932-character read took 0.4 s, and the subagent's reply took 256 s and 34,655 output tokens. The orchestrator then read the same text a second time.

**Mitigation** (architect ruling rv-4582-1):

- **Output cap.** Every model call a subagent makes carries `max_tokens`: `KESTREL_SUBAGENT_MAX_OUTPUT_TOKENS`, 2,000 tokens by default. That covers the first `generate`, each continuation and each repair. A reply cut at the cap returns `success: false`, `incomplete: true`, `reason: "output_cap"`, with none of its text and with its refs. It is not retried at a higher cap. Its error names the cap that cut it: a route whose `max_output_tokens` is lower sends that cap instead (Ollama does), and the error then names the route's setting rather than `KESTREL_SUBAGENT_MAX_OUTPUT_TOKENS`. On thinking models the cap includes reasoning tokens. The Codex app-server route takes no output cap, so these calls are not capped there.
- **Refs.** A tool result over `orchestrator_result_cap()` whose tool declares a paged, revision-pinned read (`kestrel_sovereign.features.result_refs.paged_read`) comes back as a ref beside the result: `{tool, args, revision, total_chars, sha256}`. There is no blob store. The orchestrator reads the text itself by calling `tool` with `args` plus `offset` and `limit`, one page within the cap at a time, and the pages hash to `sha256`. A tool without the declaration gets no ref, and only the output cap bounds it. A reply cut at the output cap is the one failed dispatch that still mounts its feature's tools: the provider accepted their definitions and they ran, and a ref names one the turn must call. The ref is made after the call is recorded and confirmed, so a result it cannot measure is a known failure, not an unconfirmed effect.
- **Prompt.** The dispatcher's `task` asks for the orchestrator's question. Features built on the SDK base, such as GitHub's, get the same `task` description: `ensure_subagent_dispatch` replaces the SDK base's own `to_orchestrator_tool` with Core's, and keeps a feature's override. The subagent prompt tells it to answer the task, never reproduce tool output, and cite refs. This is hygiene: the cap is the guarantee.

Regression coverage: `tests.unit.test_subagent_output_cap_4582`.

### Session persistence

**Risk**: If explored tools persist across sessions, the tool list could be stale after feature code changes or restarts.

**Mitigation**: Explored tools are session-scoped. The `_explored_features` set and `_direct_tools` dict are initialized empty on each agent construction. They are populated organically during the conversation and discarded when the session ends. No persistence, no staleness.

## Estimated Effort

| Area | Scope |
|------|-------|
| Core implementation | ~100-150 lines across `kestrel_agent.py` and `features/base.py` |
| Streaming handler | ~30 lines (mirror of non-streaming changes) |
| System prompt update | ~5 lines added to `system_prompt.md` |
| Unit tests | Test direct dispatch, test explore-then-direct flow, test eviction |
| Integration tests | Test full conversation with mixed subagent/direct calls |
| Migration | None -- purely additive, backwards compatible |

## Testing Plan

### Unit Tests

```python
async def test_direct_tool_registration():
    """After subagent dispatch, feature tools are registered."""
    agent = await create_test_agent()
    assert len(agent._direct_tools) == 0

    # Dispatch to model_agent via subagent
    await agent._handle_orchestrator_response(...)

    # ModelAgent's tools should now be registered
    assert "list_models" in agent._direct_tools
    assert "get_current_model" in agent._direct_tools
    assert "model_agent" in agent._explored_features


async def test_direct_tool_execution():
    """Direct tools execute without subagent LLM hop."""
    agent = await create_test_agent()
    # Pre-register a tool
    agent._direct_tools["list_models"] = mock_tool

    # When orchestrator calls list_models, it should execute directly
    # (not go through execute_as_subagent)
    result = await agent._direct_tools["list_models"].execute()
    assert result["success"] is True


async def test_tool_eviction():
    """Least-recently-used feature tools are evicted at capacity."""
    agent = await create_test_agent()
    # Register tools from many features to exceed MAX_DIRECT_TOOLS
    # Verify oldest feature's tools are evicted first


async def test_feature_dispatch_still_works():
    """Subagent dispatch continues to work for explored features."""
    agent = await create_test_agent()
    # Explore model_agent
    # Then call model_agent(task="complex multi-step task")
    # Should still go through execute_as_subagent, not direct
```

### Integration Tests

```python
async def test_explore_then_direct_flow():
    """Full conversation: subagent dispatch -> direct tool calls."""
    # Send message that triggers model_agent subagent dispatch
    # Verify model_agent tools are now in the tool list
    # Send follow-up that should trigger direct list_models call
    # Verify no subagent LLM call was made for the direct call
```

## Open Questions

1. **Should the system prompt describe individual tools from explored features?** Currently the LOADED FEATURES section lists features and their commands. After exploration, the orchestrator sees individual tools in its function calling schema, but the system prompt does not describe them. The LLM should handle this fine since tool definitions include descriptions, but explicit prompt guidance could help.

2. **Should certain tools be excluded from direct registration?** Some tools may have side effects that benefit from subagent reasoning (e.g., `delete_episode`, `set_model`). A `direct_callable: bool` flag on `ToolSchema` could control this, but adds complexity. Start without this and add if needed.

3. **Should direct tools be available across orchestrator turns or only within a single `_handle_orchestrator_response` call?** The proposal scopes them to the session (agent lifetime). This means a second user message in the same session benefits from prior exploration. This is the intended behavior -- tools explored in turn 1 are available in turn 2.
