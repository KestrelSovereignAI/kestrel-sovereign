---
type: Architecture Spec
title: LLM Provider Capabilities
description: 'Kestrel tracks adapter-level capabilities separately from per-model
  `ModelInfo`. Both live in `kestrel-sovereign-sdk`: `ModelInfo` describes discovered
  models, while provider ca...'
resource: /docs/architecture/LLM_PROVIDER_CAPABILITIES.md
tags:
- docs
- architecture
- architecture-spec
timestamp: '2026-06-18T00:00:00Z'
status: needs-revalidation
owner: architecture
canonical: false
generated: false
privacy: public
---

# LLM Provider Capabilities

Kestrel tracks adapter-level capabilities separately from per-model
`ModelInfo`. Both live in `kestrel-sovereign-sdk`: `ModelInfo` describes
discovered models, while provider capabilities describe how an adapter can
speak to its upstream API.

Adapters may implement:

```python
def provider_capabilities(self) -> ProviderCapabilities | dict:
    ...
```

Adapters return `kestrel_sdk.llm.ProviderCapabilities`. During migration,
third-party provider packages may return the same shape as a plain dict; core
normalizes that into the SDK dataclass before putting it on `ProviderInfo`.

The core fields are:

- `supports_tools`: adapter can request tool/function calls.
- `supports_streaming`: adapter can stream assistant text.
- `supports_vision`: adapter can send image input.
- `supports_structured_output`: adapter can request schema-constrained output.
- `structured_output_mode`: `json_schema`, `json_object`, `provider_native`,
  `schema_format`, `tool_forced`, `none`, or `unknown`.
- `tool_streaming_mode`: `native_delta`, `nonstream_fallback`,
  `inline_executor`, `none`, or `unknown`.
- `vision_input_mode`: provider wire format for images.
- `model_dependent`: capability names that still vary by model or upstream
  route.
- `notes`: short operator-facing caveats.

Current high-level matrix:

| Provider | Tools | Streaming | Vision | Structured Output | Notes |
| --- | --- | --- | --- | --- | --- |
| OpenAI | yes | yes | model-dependent | `json_schema` | Native OpenAI request shapes. |
| OpenRouter | model-dependent | yes | model-dependent | model-dependent `json_schema` | Upstream model support is authoritative. |
| Anthropic / Claude Max | yes | yes | yes | `json_schema` | Native `output_config` structured output; Opus/Sonnet 5.5 refuse a forced `tool_choice` (#3492). |
| Google Gemini direct | yes | yes | yes | no | `response_format` is not wired into this adapter yet. |
| Vertex AI | model-dependent | yes | model-dependent | model-dependent `provider_native` | Uses Gemini/Vertex `response_schema`. |
| Ollama | model-dependent | yes | model-dependent | model-dependent `schema_format` | Depends on local model capabilities. |
| Codex app-server | yes | yes | no | no | Tools are dynamic app-server events. |
| Mock | no | yes | no | no | Demo text only. |

## Measure one route and model

Core #4686 provides an operator-run suite through the isolated test agent's
`POST /api/agents/<name>/api/agent/invoke` endpoint. Fixture revision
`route-conformance-1` uses the agent's configured direct Chat Completions
adapter and its native SDK client. It exercises bounded fixture turns with
one synthetic lookup tool through Core's provider admission, completion and
usage accounting. The suite publishes measurements for later qualification.

### Run on an isolated host

1. Use a disposable [Kite host](testing/LIVE_AGENT_DOGFOODING.md) with its own
   home, database, API key and loopback port. Create Kite with
   `kestrel create Kite --test` if it does not exist. Configure the direct
   Core and plugin routes on this host using isolated provider credentials.
   Obtain explicit operator approval for each provider destination and its
   spend before running. Use the approved destination and exact model ID.
   Finish the agent's normal genesis audit before the suite. The last successful
   integrity audit must be less than 24 hours old and the interaction count
   must be below the configured audit interval. The suite checks admission
   without running an audit. If it returns `409 route_conformance_unavailable`
   for constitutional admission, resolve any restriction and complete a
   normal audited turn before retrying.
2. Start that host with `KESTREL_LIVE_TESTS=1` and
   `KESTREL_ROUTE_CONFORMANCE_AGENT_DID` set to Kite's exact DID. Keep Kite in
   normal privacy mode with observability storage. Only a direct loopback
   request authenticated with that host's own Sovereign API key can spend
   the suite budget. Store the key in `KESTREL_ROUTE_CONFORMANCE_API_KEY` in
   the operator shell.
3. From the candidate Core checkout, first run the baseline on a trusted
   Chat Completions route, then record evidence for the installed plugin.
   Keep the model under test, the writer and the reviewer on three different
   providers for each change that uses this evidence. Set the shell
   variables below to the approved test values. A reasoning setting of
   `default` requests no explicit effort and records declared reasoning control as
   untested. For a reasoning-capable model, use an explicit supported effort
   such as `low` to measure that check.

```bash
KESTREL_LIVE_TESTS=1 uv run python -m scripts.route_conformance \
  --base-url http://127.0.0.1:8777 --agent Kite --expected-agent-did "$KITE_DID" \
  --route openai:api --model "$CORE_PINNED_MODEL" --reasoning-setting "$CORE_EFFORT" \
  --max-requests 10 --max-output-tokens 9224 > core-route-conformance.json

KESTREL_LIVE_TESTS=1 uv run python -m scripts.route_conformance \
  --base-url http://127.0.0.1:8777 --agent Kite --expected-agent-did "$KITE_DID" \
  --route xai:api --model "$PLUGIN_PINNED_MODEL" --reasoning-setting "$PLUGIN_EFFORT" \
  --max-requests 10 --max-output-tokens 9224 > plugin-route-conformance.json
```

The budget covers one suite invocation, including both tool continuations.
The server checks the full planned request count and sum of output ceilings
before sending anything. Each admitted wire call must carry the exact model,
effort and output ceiling. It accepts one POST per attempt, refuses redirects
and repeat sends, and uses a fixed synthetic input with a 64 KiB maximum
encoded request size. The Sovereign's explicit route choice uses ordinary
override authority, including the configured provider deny rules. The budget
limits request count and requested output tokens. Provider pricing, input
and image billing still depend on the chosen route. Prefer capped test
credentials. Revision 1 supports direct OpenAI SDK Chat Completions routes,
including compatible plugins such as xAI. Brokered
routes such as OpenRouter and other native transports need their own bounded
wire evidence before they can be included.

The CLI writes the record even when a check fails. It exits nonzero on failed
checks or unverified serving identity. A provider may politely decline in
ordinary text without emitting a native refusal. This leaves the refusal check
failed. Keep those records as well as successful ones. Disable the host's live
opt-in when finished.

### Result contract, schema version 1

The invoke response contains `route_conformance`. The same record is written
to the test agent's observability metrics as `llm.route_conformance`. Read up
to 50 recent records from `route_conformance` in the test agent's
`GET /api/models` response or in `GET /api/observability/summary`, which
applies its usual time window. The agent-scoped observations retain failures
and untested checks. Ordinary CI exercises the contract with local synthetic
HTTP and SSE replies only.

| Field | Meaning |
| --- | --- |
| `schema_version` | Integer format version, currently 1. |
| `transport` | `chat_completions` for this suite. |
| `suite_revision` | Version of the fixture prompts, requirements, and scoring rules. |
| `route` | Exact configured `vendor:route` used for every attempt. |
| `requested_model`, `serving_model` | The requested pin and the exact native model reported alongside usage. An unverified run or a detected model substitution has a null serving model. A substituted model reported with usage is retained on that attempt. |
| `reasoning_setting` | Effort requested for the suite, or `default` when no explicit effort was requested. |
| `recorded_at` | UTC completion time. |
| `budget` | Requested request/output limits, wire requests sent, and summed output ceilings reserved. |
| `checks` | Mapping from stable check name to `declared`, `status`, `reason`, and `attempts`. |

Each attempt carries whether a wire request was sent, HTTP status when
available, elapsed milliseconds, the output ceiling, observed wire reasoning
effort, normalized terminal verdict, and native usage. Usage fields are
`serving_model`, `input_tokens`, `output_tokens`, and `reasoning_tokens`.
Unavailable counts are null. The record contains only operational evidence.

For #4542, use the check name as the task key, `route` and `serving_model` as
the pinned serving identity, `reasoning_setting` as the reasoning key, and
`suite_revision` as the evaluation revision. Qualification requires a
non-null `serving_model` derived from native usage evidence. A missing usage
witness on a successful HTTP response ends the run before the next probe.
Earlier checks remain individually attributable to their own observed usage.

`declared` is the adapter's capability claim. It is null for baseline checks
that have no declaration. A `confirmed` result requires positive fixture
evidence. `failed` records a failed check with a bounded reason. For example,
a route can report `"declared": true, "status": "failed"` for vision after
rejecting the native image request. `untested` covers undeclared capabilities,
reasoning without an explicit positive setting, and checks skipped after the
suite lost its serving evidence. When the adapter tries to send a different
effort, the wire refuses the request and the check is `untested` with reason
`reasoning_setting_not_applied`. The unsent attempt retains the effort the
adapter put in the request, such as `none` for native OpenAI GPT-5.6 function
tools under `default`. A 429 or 5xx on the one provider request
records `untested` with reason `provider_unavailable` and the HTTP status on
the attempt. The run retains any verified serving model and moves on to the
next check. A repeat send after a successful HTTP response fails the check
and ends the run.

| Check | Evidence required |
| --- | --- |
| `basic_turn` | A naturally completed exact text answer. |
| `native_tool_continuation` | One valid native lookup call and a second native request with the same tool schema and matching result ID. The reply must use the fixture value supplied only in the tool result. |
| `structured_output` | A strict native JSON schema request and a response that validates against the fixture and contains its expected values. |
| `streaming_with_tools` | A native tool delta, a complete tool-call envelope, and a streamed final answer using the tool result. |
| `vision` | A native image request and the correct label for the fixture image. |
| `reasoning_control` | The explicit effort sent on the wire, the expected answer and positive provider-reported reasoning tokens. |
| `refusal` | A native refusal signal that Core's completion gate rejected as an answer. |
| `truncation` | A native output-limit stop at the fixture's eight-token request ceiling that Core's completion gate rejected as an answer. |
