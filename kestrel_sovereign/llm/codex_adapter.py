"""Codex Provider Adapter — OpenAI ChatGPT subscription via the official
``@openai/codex`` app-server.

OpenAI officially sanctions third-party harnesses on a ChatGPT
subscription (Altman, 2026-05-02: *"you can sign in to openclaw with
your chatgpt account now and use your subscription there"*). The
sanctioned mechanism — the one OpenClaw uses — is to drive the official
``codex app-server`` binary over local stdio JSON-RPC. The binary owns
OAuth (``~/.codex/auth.json``), token refresh, account identification
and the chatgpt.com transport. We identify as ourselves in the
handshake; no impersonation.

This replaces the previous hand-rolled HTTP client that POSTed directly
to ``chatgpt.com/backend-api/codex/responses``. That reimplementation
got cut off by OpenAI's edge with opaque ``503 upstream connect`` errors
once the backend required traffic through the versioned app-server
protocol. All of the old OAuth/JWT/SSE/refresh machinery is gone — the
binary does it now.

Statefulness: the app-server is thread-stateful (it retains conversation
history server-side per thread). Kestrel's adapter contract is stateless
(full history every call). We bridge by keying a Codex ``threadId`` to
kestrel's stable ``session_id``.

Tool calls: the app-server runs a *server-driven* tool loop —
``dynamicTools`` → server emits ``item/tool/call`` (server→client RPC)
mid-turn, expects an inline reply, then resumes. We bridge that to
kestrel's existing security-gated tool dispatcher via a per-turn
``tool_executor`` callback: every call still fires kestrel's
``PRE_TOOL_USE``/``POST_TOOL_USE`` hooks, ``SecurityHook``, the approval
queue, and denied-tool stripping. Codex-native shell, filesystem,
browser, plugin, MCP, and hook execution is disabled; native mutation
escalations are unconditionally declined. The adapter therefore relays
host actions only through Kestrel's hooked executor (#1965).
"""
from __future__ import annotations

from contextlib import aclosing

import asyncio
import base64
import binascii
import functools
import json
import logging
import os
import random
import sys
import tempfile
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Any,
    AsyncIterator,
    Awaitable,
    Callable,
    Dict,
    List,
    Optional,
    Tuple,
    Type,
    Union,
)

from kestrel_sdk.llm import (
    ProviderCapabilities,
    StructuredOutputMode,
    ToolCallStarted,
    ToolStreamingMode,
    VisionInputMode,
)
from pydantic import BaseModel

from kestrel_sovereign.logging_config import exception_log_summary
from kestrel_sovereign.tools.execution_outcome import _HostToolFailure
from kestrel_sovereign._async_ownership import await_owned_task
from kestrel_sovereign.execution_custody import (
    execution_terminal_error,
    is_tool_execution_terminal_error,
    owned_execution_stream,
    require_native_execution_admission,
)

from .completion_protocol import decode_tool_arguments
from .adapter import LLMAdapter, LLMResponse, OperatorInstruction, RepairInstruction, ThinkingDelta, ToolCall
from .call_progress import report_call_progress
from .cancellation import CancelToken, await_or_cancelled, raise_if_cancelled
from .image_transport import (
    CODEX_CATALOG,
    NOT_SENT,
    PAYLOAD_CARRIES_IMAGE,
    VISION_REFUSAL_TEXT,
    VisionAdmission,
    classify_codex_turn_input,
)
from .codex_app_server import (
    _CODEX_INFERENCE_FEATURE_ALLOWLIST,
    CodexAppServerClient,
    CodexAppServerError,
    CodexAppServerFrameTooLarge,
    CodexAppServerRuntimeChanged,
    CodexAppServerTransportError,
    CodexNativeItemRefusal,
    CodexProtocolRefusal,
    codex_item_refusal,
    codex_turn_items_refusal,
)
from .codex_reasoning import (
    normalize_codex_reasoning_effort,
    read_codex_model_list,
    reasoning_capability_from_models,
)
from .codex_thread_seed import CodexSeedLedger, CodexSeedState
from .continuation_store import ContinuationStore, InMemoryContinuationStore
from .gpt5_overlay import prepend_gpt5_overlay
from .generation_gate import UnfinishedAfterInlineToolsError
from .model_metadata import ModelInfo
from .output_ceiling import attach_stop_reason

if TYPE_CHECKING:
    from kestrel_sovereign.features.computer_use.policy import Decision

logger = logging.getLogger(__name__)

# Signature of the kestrel-side tool executor the orchestrator wires in.
# Returns a dict with at minimum ``success: bool``; ``result`` carries
# the tool's payload (already passed through POST_TOOL_USE hooks).
# Async ``(name, args) -> (effective_args, result)``. The kestrel-side
# wrapper returns the post-hook args alongside the result so the
# adapter can record the *actually-executed* arguments into audit /
# UI breadcrumbs — pre-hook args may carry values a PRE_TOOL_USE
# redactor intentionally stripped. An ``InlineToolOutcome`` also names
# the dispatch row the call is recorded under (#3778).
ToolExecutor = Callable[
    [str, Dict[str, Any]],
    Awaitable[Tuple[Dict[str, Any], Any]],
]


@dataclass(frozen=True)
class _CodexModelCatalog:
    """One process's model/list response and normalized model metadata."""

    rows: List[Dict[str, Any]]
    models: List[Dict[str, Any]]
    runtime: str | None = None


@dataclass(frozen=True)
class _CodexTurnSettings:
    """One immutable model/config selection shared by both turn RPCs.

    ``model`` is the optional wire override after the account-cache guard;
    ``selected_model`` is the concrete model whose capability ceiling applies
    (the wire override or the effective Codex config default). Resolving this
    once prevents a cache refresh between ``thread/start`` and ``turn/start``
    from switching either model or reasoning effort mid-turn.
    """

    model: Optional[str]
    selected_model: Optional[str]
    configured_reasoning_effort: Optional[str]
    reasoning_effort: Optional[str]
    cwd: str


@dataclass(frozen=True)
class CodexPromptTurn:
    """The catalog and effective settings used to render one outbound turn."""

    catalog: _CodexModelCatalog
    settings: _CodexTurnSettings
    recovered_runtime_change: bool = False
    refresh_after_runtime_change: Optional[
        Callable[[CodexAppServerRuntimeChanged], Awaitable[CodexRetriedPromptTurn]]
    ] = None


@dataclass(frozen=True)
class CodexRetriedPromptTurn:
    prompt_turn: CodexPromptTurn
    model: str
    messages: list[dict[str, Any]]
    keep_trailing_system: bool
    eager_images: Optional[list[Union[str, bytes]]]
    eager_image_message_end: int


# Exact structured flags reported by the supported desktop app-server builds.
_CODEX_STRUCTURED_DENIAL_MEMBERS = {
    "guardianv2": "thread_context",
    "guardianv3": "shadow_enabled",
}


def _unverified_feature_denials(
    features: dict[str, Any], required: tuple[str, ...],
) -> list[str]:
    """Verify scalar and reviewed structured denials in the effective config."""
    unverified = []
    # The CLI inventory omits legacy aliases. In 0.177.1, for example,
    # connectors=true can enable apps even with apps=false. Check both
    # required denials and every effective non-inference key.
    candidates = set(required) | (features.keys() - _CODEX_INFERENCE_FEATURE_ALLOWLIST.keys())
    for name in candidates:
        value = features.get(name)
        if value is False:
            continue
        # config/read exposes both a typed parent and the literal dotted
        # flag. Require both representations to agree. Do not generalize
        # this schema to future tools or accept other falsey JSON values.
        member = _CODEX_STRUCTURED_DENIAL_MEMBERS.get(name)
        if (
            member is not None
            and isinstance(value, dict)
            and value.keys() == {"enabled", member}
            and value["enabled"] is False
            and value[member] is False
            and features.get(f"{name}.{member}") is False
        ):
            continue
        unverified.append(name)
    return sorted(unverified)


def _system_content_text(content: Any) -> str:
    """Flatten a ``system``-role message's content to plain text."""
    if isinstance(content, list):
        return " ".join(
            p.get("text", "") for p in content
            if isinstance(p, dict) and p.get("type") == "text"
        )
    return content or ""


def _extract_instructions_and_input(messages, *, keep_trailing_system: bool = False):
    """Split messages into thread instructions, input, and a per-turn
    developer-instructions string.

    The leading ``system`` message is the durable thread system prompt →
    ``instructions`` (consumed once at ``thread/start``).

    When ``keep_trailing_system`` is set and the final message is a
    mid-conversation ``system`` turn — the operator-signal inline delivery
    (auto-mode / token-budget / governance) appended after the user turn —
    it is peeled off and returned separately as ``turn_developer_instructions``.
    The caller routes it to the app-server's per-turn
    ``collaborationMode.settings.developer_instructions`` channel (the codex
    equivalent of an OpenAI ``developer`` message) instead of letting it
    overwrite the thread-level system prompt. Mirrors kestrel-claw's
    ``buildTurnCollaborationMode`` (run-attempt.ts / thread-lifecycle.ts).

    Returns ``(instructions, input_messages, turn_developer_instructions)``.
    """
    working = list(messages)
    turn_developer_instructions: Optional[str] = None
    if (
        keep_trailing_system
        and working
        and working[-1].get("role") == "system"
    ):
        turn_developer_instructions = (
            _system_content_text(working.pop().get("content", "")) or None
        )

    instructions = None
    input_messages = []
    for msg in working:
        if msg.get("role") == "system":
            instructions = _system_content_text(msg.get("content", ""))
        else:
            input_messages.append(msg)
    return instructions, input_messages, turn_developer_instructions


# Codex dynamicTool namespace for kestrel tools. The codex app-server
# has its own native tool surface (``spawn_agent``, ``shell``,
# ``apply_patch``, ``web_search``, ``read_file``, …) registered in a
# process-global handler registry inside ``codex_core``. Advertising a
# dynamicTool with the same name but no namespace collides with codex's
# own — the second registration panics with
# ``handler for tool <name> already registered`` and the app-server
# exits. Kestrel hit this with the SpawnFeature (``spawn_agent``,
# ``core = true`` in feature_registry.toml) as soon as a session
# triggered a second ``thread/start`` (model switch / config change
# / fingerprint mismatch).
#
# OpenClaw solves the same class of collision by namespacing every
# dynamicToolSpec under ``"openclaw"`` (kestrel-claw
# extensions/codex/src/app-server/dynamic-tools.ts:64). We follow the
# same pattern with ``"kestrel"``. The codex protocol's
# ``CodexDynamicToolCallParams`` carries ``namespace`` back to us on
# every ``item/tool/call``; the tool ``name`` field stays as-is, so
# kestrel-side dispatch via ``execute_named_tool`` continues to work
# without a stripping step.
_KESTREL_TOOL_NAMESPACE = "kestrel"


# The codex app-server RESERVES the ``mcp__`` tool-name prefix for its own
# MCP integration. ``namespace="kestrel"`` (above) dodges built-in
# *namespace* collisions, but codex *also* validates the dynamicTool
# ``name`` string itself against a reserved-prefix set — advertising a
# tool whose name starts with ``mcp__`` is rejected with JSON-RPC
# ``-32600`` ("dynamic tool name is reserved") on the next turn. Since
# kestrel-feature-mcp mounts tools as ``mcp__<server>__<tool>`` (correct
# for Anthropic/Claude), MCP + ``openai:plan`` are mutually broken the
# moment any server's tools mount (#2008).
#
# Fix: in the codex bridge *only*, alias any reserved-prefix tool name to
# a safe one on the way out, and restore the real name before dispatch.
# The MCP feature's standard ``mcp__`` naming is left untouched. Add
# ``(reserved_prefix, alias_prefix)`` pairs here if codex reserves more.
_CODEX_RESERVED_TOOL_PREFIX_ALIASES = (("mcp__", "mcptool__"),)


def _codex_safe_tool_name(name: str) -> str:
    """Alias a tool name out of any codex-reserved prefix, else return it
    unchanged."""
    for reserved, alias in _CODEX_RESERVED_TOOL_PREFIX_ALIASES:
        if name.startswith(reserved):
            return alias + name[len(reserved):]
    return name


def _codex_tool_name_aliases(tools) -> Dict[str, str]:
    """Build an INJECTIVE ``{alias_name: original_name}`` map for every tool
    whose name uses a codex-reserved prefix.

    Only genuinely-aliased tools appear in the map, so the reverse lookup
    in the dispatch handler is unambiguous. The map is also guaranteed
    collision-free: if a chosen alias would clash with a real (non-aliased)
    tool already advertised under that name — e.g. an MCP tool
    ``mcp__srv__echo`` aliasing onto an existing feature tool literally
    named ``mcptool__srv__echo`` — a numeric suffix is appended until the
    alias is unique. Without this, both tools would advertise under one
    name and every call would mis-dispatch to the MCP tool, shadowing the
    real one (codex review P2). Deterministic for a given tool order, so
    independent callers (the converter and the handler-map builder)
    produce identical maps.
    """
    names = [
        tool["function"]["name"]
        for tool in tools or []
        if tool.get("type") == "function"
    ]
    # Non-aliased tool names occupy the advertised namespace as-is; an
    # alias must never collide with one of them, nor with another alias.
    taken = {n for n in names if _codex_safe_tool_name(n) == n}
    aliases: Dict[str, str] = {}
    for name in names:
        safe = _codex_safe_tool_name(name)
        if safe == name:
            continue
        candidate, suffix = safe, 1
        while candidate in taken:
            candidate = f"{safe}__{suffix}"
            suffix += 1
        aliases[candidate] = name
        taken.add(candidate)
    return aliases


def _convert_tools_to_codex_dynamic_tools(tools):
    """Convert OpenAI function-tool defs to the app-server's
    ``CodexDynamicToolSpec`` shape: ``{name, description, inputSchema,
    namespace}``.

    The field name diverges from the Responses-API ``parameters`` and the
    wrapper ``{"type":"function", "function":{…}}`` is dropped — the
    app-server tool spec is its own protocol (see ``protocol.ts:67-71``
    in ``kestrel-claw/extensions/codex``).

    ``namespace`` is set to ``"kestrel"`` on every entry so our tools
    register in their own slot inside ``codex_core``'s tool handler
    registry, avoiding collisions with codex-native built-ins (most
    visibly ``spawn_agent``, which kestrel also exposes via the
    SpawnFeature).
    """
    if not tools:
        return None
    # Use the injective alias map so a reserved-prefix tool is advertised
    # under the SAME collision-free name the dispatch handler will reverse
    # (see _codex_tool_name_aliases). The map is keyed alias→original;
    # invert it to rename originals on the way out.
    original_to_alias = {
        orig: alias for alias, orig in _codex_tool_name_aliases(tools).items()
    }
    out = []
    for tool in tools:
        if tool.get("type") == "function":
            func = tool["function"]
            out.append({
                "name": original_to_alias.get(func["name"], func["name"]),
                "description": func.get("description", ""),
                "inputSchema": func.get("parameters", {"type": "object"}),
                "namespace": _KESTREL_TOOL_NAMESPACE,
            })
    return out or None


CodexTurnInput = Union[str, List[Dict[str, Any]]]


def _msg_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            p.get("text", "") for p in content
            if isinstance(p, dict) and p.get("type") in ("text", "input_text")
        )
    return "" if content is None else str(content)


def _content_has_image_parts(content: Any) -> bool:
    if not isinstance(content, list):
        return False
    return any(
        isinstance(part, dict)
        and part.get("type") in ("image_url", "input_image")
        for part in content
    )


def _image_url_from_part(
    part: Dict[str, Any],
) -> Tuple[Optional[str], Optional[Any]]:
    image_url = part.get("image_url")
    detail = part.get("detail")
    if isinstance(image_url, str):
        return image_url, detail
    if isinstance(image_url, dict):
        return image_url.get("url"), image_url.get("detail", detail)
    return None, detail


def _content_to_codex_input_parts(content: Any) -> List[Dict[str, Any]]:
    """Convert OpenAI chat content parts to Codex app-server user inputs.

    Kestrel's upstream vision path carries images in Chat Completions shape
    (``{"type": "image_url", "image_url": {"url": "data:..."}}``). The
    app-server protocol accepts ``UserInput`` objects, where the corresponding
    wire item is ``{"type": "image", "url": "data:..."}``.
    """
    if isinstance(content, str):
        return [{"type": "text", "text": content}]
    if not isinstance(content, list):
        text = "" if content is None else str(content)
        return [{"type": "text", "text": text}]

    out: List[Dict[str, Any]] = []
    for part in content:
        if not isinstance(part, dict):
            logger.warning(
                "CodexAdapter: dropping unsupported non-dict content part "
                "(#847): %r",
                part,
            )
            continue
        ptype = part.get("type")
        if ptype in ("text", "input_text"):
            text = part.get("text")
            if text:
                out.append({"type": "text", "text": str(text)})
            continue
        if ptype in ("image_url", "input_image"):
            url, detail = _image_url_from_part(part)
            if url:
                item: Dict[str, Any] = {
                    "type": "image",
                    "url": url,
                }
                if detail:
                    item["detail"] = detail
                out.append(item)
            else:
                logger.warning(
                    "CodexAdapter: dropping image content part without URL "
                    "(#847): %r",
                    part,
                )
            continue
        logger.warning(
            "CodexAdapter: dropping unsupported content part type %r (#847)",
            ptype,
        )
    return out


def _build_turn_input(
    input_messages: List[Dict[str, Any]], *, fresh_thread: bool
) -> CodexTurnInput:
    """Text to send for this turn.

    Include the latest user message and any completed exchanges after it.
    Another route may have produced those exchanges after this thread last
    ran. Only a fresh thread needs the transcript from before the user message.
    """
    last_user_idx = None
    for i in range(len(input_messages) - 1, -1, -1):
        if input_messages[i].get("role") == "user" and not isinstance(
            input_messages[i], (OperatorInstruction, RepairInstruction),
        ):
            last_user_idx = i
            break
    latest = (
        input_messages[last_user_idx]["content"]
        if last_user_idx is not None else ""
    )
    latest_text = _msg_text(latest)
    latest_has_images = _content_has_image_parts(latest)
    if last_user_idx is None:
        return _content_to_codex_input_parts(latest) if latest_has_images else latest_text

    prior_messages = input_messages[:last_user_idx] if fresh_thread else []
    lines = []
    for message in prior_messages:
        role = message.get("role", "user")
        text = _msg_text(message.get("content"))
        if role == "assistant" and message.get("tool_calls"):
            calls = ", ".join(
                call.get("function", {}).get("name", "?") for call in message["tool_calls"]
            )
            text = (text + f" [called tools: {calls}]").strip()
        if text:
            lines.append(f"{role}: {text}")

    before = "\n".join(lines)
    continuation = input_messages[last_user_idx + 1:]
    operator_notice = ""
    if continuation and isinstance(continuation[0], OperatorInstruction):
        operator_notice = "\n\n" + continuation[0]["content"]
        continuation = continuation[1:]
    repair = ""
    if continuation and isinstance(continuation[-1], RepairInstruction):
        repair = "\n\n" + continuation[-1]["content"]
        continuation = continuation[:-1]
    prefix = f"Conversation so far (for context):\n{before}\n\nCurrent message:\n" if before else ""
    suffix = operator_notice + (
        "\n\nCompleted continuation history (JSON):\n" + json.dumps(continuation, ensure_ascii=False)
        if continuation else ""
    ) + repair
    if not latest_has_images:
        return prefix + latest_text + suffix
    parts = _content_to_codex_input_parts(latest)
    if prefix:
        parts.insert(0, {"type": "text", "text": prefix})
    if suffix:
        parts.append({"type": "text", "text": suffix})
    return parts


def _turn_input_to_request_input(
    turn_input: CodexTurnInput,
) -> List[Dict[str, Any]]:
    if isinstance(turn_input, list):
        return turn_input
    return [{"type": "text", "text": turn_input}]


_DATA_IMAGE_SUFFIXES = {
    "image/gif": ".gif",
    "image/jpeg": ".jpg",
    "image/png": ".png",
    "image/webp": ".webp",
}


def _cleanup_app_server_data_images(
    paths: List[Path], *, retirement_owner: Optional[asyncio.Task[Any]] = None,
) -> List[OSError]:
    """Attempt every owned unlink without bypassing later retirement."""
    failures: List[OSError] = []
    for path in paths:
        try:
            path.unlink(missing_ok=True)
        except OSError as error:
            if retirement_owner is not None:
                # This synchronous unlink ran in the already accepted turn
                # owner. Retain that actual failed attempt, not a fabricated
                # cleanup Task or an ordinary provider-availability failure.
                error._kestrel_native_retirement_debts = (
                    *getattr(error, "_kestrel_native_retirement_debts", ()),
                    (path, retirement_owner),
                )
            failures.append(error)
    return failures


def _materialize_app_server_data_images(
    request_input: List[Dict[str, Any]],
    *, retirement_owner: Optional[asyncio.Task[Any]] = None,
) -> Tuple[List[Dict[str, Any]], List[Path]]:
    """Turn inline image data URLs into temporary ``localImage`` inputs.

    Codex app-server's current ``UserInput`` schema distinguishes remote image
    URLs (``image``) from filesystem images (``localImage``). It accepts the
    data-URL string as an ``image`` item but cannot infer its format and may
    drop it as ``unsupported image unknown``. Materialize supported base64
    image MIME types and return every path so the turn's ``finally`` block can
    unlink them. Leave unsupported/non-base64 data URLs on the wire: the app
    server can ignore an unsupported attachment without aborting the user's
    accompanying text turn. Drop corrupt supported-image payloads locally for
    the same reason: one malformed attachment must not discard valid text.
    """
    materialized: List[Dict[str, Any]] = []
    temp_paths: List[Path] = []
    try:
        for item in request_input:
            url = item.get("url") if item.get("type") == "image" else None
            if not isinstance(url, str) or not url.lower().startswith("data:"):
                materialized.append(item)
                continue

            header, separator, encoded = url.partition(",")
            media_type = header[5:].split(";", 1)[0].lower()
            suffix = _DATA_IMAGE_SUFFIXES.get(media_type)
            if not separator or ";base64" not in header.lower() or suffix is None:
                logger.warning(
                    "CodexAdapter: leaving unsupported inline image for app-server "
                    "fallback (media_type=%s)",
                    media_type or "unknown",
                )
                materialized.append(item)
                continue
            try:
                payload = base64.b64decode(encoded, validate=True)
            except (binascii.Error, ValueError):
                logger.warning(
                    "CodexAdapter: dropping corrupt inline image while preserving "
                    "the text turn (media_type=%s)",
                    media_type,
                )
                continue

            image_file = tempfile.NamedTemporaryFile(
                prefix="kestrel-codex-image-",
                suffix=suffix,
                delete=False,
            )
            path = Path(image_file.name)
            # Constructor acceptance owns this native artifact, even if its
            # context entry, write, flush or close fails before publication.
            temp_paths.append(path)
            with image_file:
                image_file.write(payload)
            local_item: Dict[str, Any] = {
                "type": "localImage",
                "path": str(path),
            }
            if item.get("detail"):
                local_item["detail"] = item["detail"]
            materialized.append(local_item)
    except BaseException as error:
        cleanup_errors = _cleanup_app_server_data_images(
            temp_paths, retirement_owner=retirement_owner,
        )
        if cleanup_errors:
            raise execution_terminal_error(
                error, *cleanup_errors, retain_originals=True,
                isolate_control_originals=True,
            )
        raise
    return materialized, temp_paths


def _turn_input_text_for_estimate(turn_input: CodexTurnInput) -> str:
    if isinstance(turn_input, str):
        return turn_input
    return "".join(
        part.get("text", "")
        for part in turn_input
        if isinstance(part, dict)
        and part.get("type") in ("text", "input_text")
    )


def _usage_from(tu: dict) -> Dict[str, Optional[int]]:
    # ``total`` is cumulative for the whole reused Codex thread.  Durable
    # usage accounting is per invocation, so prefer the latest-turn bucket;
    # retain ``total`` as a compatibility fallback for older app servers.
    # The app-server already emits all three latest-turn spellings below in
    # supported versions (and pairs snake-case blocks with snake-case fields),
    # so usage accounting must mirror the occupancy parser's wire tolerance.
    source = tu or {}
    usage = (
        source.get("last")
        or source.get("lastTokenUsage")
        or source.get("last_token_usage")
        or source.get("total")
        or {}
    )

    def token_field(*names: str) -> Optional[int]:
        for name in names:
            value = usage.get(name)
            if isinstance(value, int) and not isinstance(value, bool):
                return value
        return None

    inp = token_field("inputTokens", "input_tokens")
    out = token_field("outputTokens", "output_tokens")
    tot = token_field("totalTokens", "total_tokens")
    cached = token_field("cachedInputTokens", "cached_input_tokens")
    if cached is not None:
        if inp is not None:
            inp = max(0, inp - cached)
        if tot is not None:
            tot = max(0, tot - cached)
    if tot is None and (inp is not None or out is not None):
        tot = (inp or 0) + (out or 0)
    return {
        "input_tokens": inp,
        "output_tokens": out,
        "total_tokens": tot,
        "cache_read_input_tokens": cached,
    }


# Item types the app-server emits for a "the model invoked a tool" lifecycle.
# These all surface tool activity to the user — whether they ran inside the
# app-server (commandExecution, fileChange, webSearch) or were dispatched
# back to kestrel via item/tool/call (dynamicToolCall, mcpToolCall,
# functionCall, customToolCall). The chat-UI activity parser keys on the
# 🔧 / ✓ / ❌ marker lines we yield as TEXT for each of these — same wire
# protocol the orchestrator-dispatched path uses (see
# ``orchestrator_engine._stream_with_tools`` line "Calling {tc.name}...").
_TOOL_ITEM_TYPES = frozenset({
    "dynamicToolCall", "mcpToolCall", "functionCall", "function_call",
    "toolCall", "customToolCall", "commandExecution", "fileChange", "webSearch",
})

# These item types resolve to an inline kestrel tool-call (via the
# ``item/tool/call`` server→client RPC). They MUST be tracked in
# ``executed_tool_calls`` so the orchestrator can fold them into the
# persisted chat-history breadcrumbs.
_KESTREL_DISPATCHED_TOOL_ITEM_TYPES = frozenset({
    "dynamicToolCall", "mcpToolCall", "functionCall", "function_call",
    "toolCall", "customToolCall",
})

# Codex thread/start sandbox + approval profile (#1965).
# Constants so the same values feed both the params block AND the
# thread fingerprint — without them as a single source of truth a
# silent edit to one but not the other would let a session reuse a
# cached thread whose boundary no longer matches.
_CODEX_SANDBOX = "read-only"
_CODEX_APPROVAL_POLICY = "never"


def _item_display_label(item: Dict[str, Any]) -> str:
    """Human label for an item/started or item/completed marker.

    Tools dispatched back to kestrel use the tool name; codex-native
    items (commandExecution, fileChange) use a stable short label so the
    chat-UI parser groups successive output lines under one card.
    """
    itype = item.get("type") or ""
    if itype == "commandExecution":
        return "shell"
    if itype == "fileChange":
        return "apply_patch"
    if itype == "webSearch":
        return "web_search"
    return item.get("name") or item.get("tool") or itype or "tool"


def _format_command_summary(command: Any) -> Optional[str]:
    """One-line preview of a shell command for the start marker.

    Strings stay as-is (truncated); list shapes (``["bash","-lc","..."]``)
    are joined with spaces so the user sees the actual command, not a
    JSON literal. Returns ``None`` when there is nothing worth showing.
    """
    if isinstance(command, str):
        text = command
    elif isinstance(command, list):
        text = " ".join(str(c) for c in command if c is not None)
    else:
        return None
    text = text.strip()
    if not text:
        return None
    # Single-line, capped — fits one marker line in chat without
    # collapsing a multi-line heredoc into noise.
    text = text.replace("\n", " ").replace("\r", " ")
    if len(text) > 200:
        text = text[:197] + "..."
    return text


def _result_to_codex_response(
    result: Any,
    *,
    tool_name: str = "",
    feature_name: str = "",
    recent_decisions: Optional[list] = None,
) -> Dict[str, Any]:
    """Marshal a kestrel tool result into the codex
    ``CodexDynamicToolCallResponse`` shape.

    Kestrel tool dispatchers conventionally return a dict with
    ``success: bool`` and either ``result`` (payload) or ``error`` (msg).
    Anything else is best-effort serialized.

    On a FAILURE result, the raw ``error`` text is rewritten through
    :func:`classify_and_render_failure` so the LLM never sees Codex's
    misleading ``"rejected by user"`` substring as a literal claim of
    user denial when no audit row backs it (#1563 root cause). The
    typed outcome + recovery hint replaces the raw string in the
    LLM-visible ``inputText``; the raw error is preserved inside the
    rendered block so the LLM still has the original wording for
    debugging context.
    """
    if isinstance(result, _HostToolFailure):
        return {
            "contentItems": [{"type": "inputText", "text": (
                f"Tool failed.\nOutcome: {result.outcome}\n"
                "Evidence: host execution boundary\n"
                "Recovery: " + result.message
            )}],
            "success": False,
        }
    # ToolResult (#1061): kestrel's standard envelope. After PR-E
    # every in-tree @tool returns one — the legacy ``{success: bool}``
    # dict path is the EXCEPTION now, not the rule. Catch ToolResult
    # before the dict / non-dict branches so a ``ToolResult.failed(...)``
    # carrying a misleading raw error string still routes through the
    # classifier (codex P1 round 1 — a direct repro showed the rewrite
    # would otherwise stringify it raw with ``success=True``).
    if _is_toolresult(result):
        status = str(getattr(result, "status", "")).lower()
        err = getattr(result, "error", None)
        # ``ToolResultStatus.ERROR`` / ``PARTIAL`` are non-success;
        # ``OK`` is success. The status enum string-coerces with a
        # ``ToolResultStatus.OK`` repr on Python 3.13, but
        # ``str(enum) == "ToolResultStatus.OK"`` — match either.
        success = "error" not in status and "partial" not in status
        if success:
            data = getattr(result, "data", None)
            confirmation = getattr(result, "confirmation", None)
            # Read/list/search tools carry their payload in ``data`` — the model
            # needs it to answer. Present BOTH confirmation and data when data is
            # present (matching the pre-#F025 nested path, which returned the
            # whole serialized envelope); collapse to the bare confirmation
            # string for write-style tools whose data is absent.
            if data is not None:
                text = {"confirmation": confirmation, "data": data}
            else:
                text = confirmation
        elif "partial" in status:
            # PARTIAL: surface BOTH halves — the completed confirmation AND the
            # caveat — so the next turn can honestly report what succeeded and
            # what didn't (#1042). Non-success so it still routes through the
            # classifier, but the confirmation is not discarded.
            confirmation = getattr(result, "confirmation", None)
            halves = [p for p in (confirmation, err) if isinstance(p, str) and p]
            text = " — ".join(halves) if halves else str(result)
        else:
            text = err if isinstance(err, str) and err else str(result)
    elif isinstance(result, dict) and _is_flat_toolresult(result):
        # Unified flat ToolResult envelope (#F025) — same shape the object
        # branch above handles, but already serialized to a dict. Mirror its
        # semantics: OK is success (surface confirmation/data); ERROR/PARTIAL
        # are non-success (surface the error) so they route through the failure
        # classifier rather than being narrated as success. The strict
        # discriminator avoids misreading a legacy payload that merely carries a
        # ``status`` domain field (codex P2).
        status = result.get("status")
        success = status == "ok"
        if success:
            confirmation = result.get("confirmation")
            data = result.get("data")
            # Preserve the data payload for read/list/search tools (see the
            # ToolResult-object branch above); bare confirmation for write-style.
            if data is not None:
                text = {"confirmation": confirmation, "data": data}
            else:
                text = confirmation
        elif status == "partial":
            # PARTIAL: surface BOTH the completed confirmation AND the caveat so
            # the next turn can honestly narrate what succeeded and what didn't
            # (#1042) — mirrors the ToolResult-object branch above.
            confirmation = result.get("confirmation")
            err = result.get("error")
            halves = [p for p in (confirmation, err) if isinstance(p, str) and p]
            text = " — ".join(halves) if halves else result
        else:
            err = result.get("error")
            text = err if isinstance(err, str) and err else result
    elif isinstance(result, dict):
        success = bool(result.get("success", True))
        if success and "result" in result:
            text = result["result"]
        elif "error" in result:
            text = result["error"]
        else:
            text = result
    else:
        success = True
        text = result
    if not isinstance(text, str):
        try:
            text = json.dumps(text, default=str)
        except Exception:
            text = str(text)
    if not success:
        text = classify_and_render_failure(
            text,
            tool_name=tool_name,
            feature_name=feature_name,
            recent_decisions=recent_decisions,
        )
    return {
        "contentItems": [{"type": "inputText", "text": text}],
        "success": success,
    }


def _is_toolresult(obj: Any) -> bool:
    """Duck-typed ToolResult check — avoids a hard import of
    ``kestrel_sdk.tools.result`` at the LLM-adapter layer so a future
    SDK move can't break the codex marshaller. The contract this
    relies on is the public ``status`` + ``error`` + ``data`` +
    ``confirmation`` field set documented at the ToolResult class.
    """
    return (
        hasattr(obj, "status")
        and hasattr(obj, "error")
        and hasattr(obj, "data")
        and hasattr(obj, "confirmation")
    )


def _is_flat_toolresult(value: Any) -> bool:
    """Serialized (flat) ToolResult envelope discriminator (#F025).

    The dict counterpart of :func:`_is_toolresult`. Kept import-free at the
    LLM-adapter layer for the same reason (mirrors
    ``kestrel_sovereign.features.base.is_flat_toolresult_envelope``). A real
    ``ToolResult.to_dict()`` satisfies the invariants — OK has ``confirmation``,
    ERROR has ``error``, PARTIAL has both — so a legacy payload that merely
    carries a ``status`` domain field is not misread as an envelope.
    """
    if not isinstance(value, dict):
        return False
    status = value.get("status")
    if status == "ok":
        return "confirmation" in value
    if status == "error":
        return "error" in value
    if status == "partial":
        return "confirmation" in value and "error" in value
    return False


# Recovery hints per outcome — what the LLM should TRY NEXT for each
# typed failure. Pairs with the escalation classifier so a downstream
# LLM gets actionable next-step guidance, not just a typed label.
_RECOVERY_HINTS: Dict[str, str] = {
    "user_denied": (
        "respect the user's denial. Stop attempting this "
        "command. Ask the user whether they want a different approach."
    ),
    "policy_blocked": (
        "try the operator-approval queue (file a request "
        "via the security feature), or use a tool that runs without "
        "this policy gate. Do NOT claim the user denied — this was "
        "a policy/plumbing refusal, not a user decision."
    ),
    "sandbox_blocked": (
        "this is a sandbox refusal, NOT a user denial. "
        "Try a less-privileged path, request elevation via the "
        "restart_coordinator update path if appropriate, or surface "
        "the block honestly to the user. The Codex CLI's literal "
        "\"rejected by user\" wording is its sandbox diagnostic, not "
        "evidence the user decided anything."
    ),
    "tooling_error": (
        "check that the tool/binary is installed and "
        "reachable, retry once if the error looks transient (RPC "
        "timeout, network blip), or surface the tooling problem to "
        "the user. Do NOT attribute this to a user denial."
    ),
    "unconfirmed": (
        "the outcome is unconfirmed. Tell the user the "
        "command result could not be confirmed and ask how they "
        "want to proceed. Do NOT guess that the user denied it."
    ),
    "validation_error": (
        "this is an input-validation error — a bad/invalid/missing "
        "argument, NOT a denial, block, or sandbox refusal. Re-read the "
        "tool's parameters (the raw error names the offending field and "
        "the accepted values), correct that argument, and retry. Do NOT "
        "stop or claim the user denied this."
    ),
}


def classify_and_render_failure(
    raw_error: str,
    *,
    tool_name: str = "",
    feature_name: str = "",
    recent_decisions: Optional[list] = None,
) -> str:
    """Convert a raw tool error string into the LLM-visible failure
    block: typed outcome + classifier reasoning + recovery hint +
    preserved raw error.

    The block format is deliberately structured so the downstream
    LLM can parse it (or just read the ``Outcome:`` and ``Recovery:``
    lines) without having to interpret the misleading raw wording
    Codex hands us. The raw error stays inside the block so any
    other diagnostic value (file paths, exit codes, etc.) is not
    lost.
    """
    from kestrel_sovereign.llm.escalation_classifier import (
        classify_escalation_failure,
    )
    decision = classify_escalation_failure(
        raw_error,
        recent_decisions=recent_decisions or [],
        tool_name=tool_name,
        feature_name=feature_name,
    )
    outcome = decision.outcome.value
    hint = _RECOVERY_HINTS.get(outcome, _RECOVERY_HINTS["unconfirmed"])
    raw_block = (raw_error or "").strip()
    if not raw_block:
        raw_block = "(no raw error message)"
    return (
        f"Tool failed.\n"
        f"Outcome: {outcome}\n"
        f"Reason: {decision.reason}\n"
        f"Evidence: {decision.evidence_source}\n"
        f"Recovery: {hint}\n"
        f"Raw error (for diagnostic context — do NOT echo verbatim "
        f"as a user denial claim):\n"
        f"  {raw_block}"
    )


_CODEX_RETRY_BASE_SECONDS = 5.0
_CODEX_RETRY_JITTER_SECONDS = 2.0


def _codex_retry_wait_seconds() -> float:
    """How long ``_run_turn_with_retry`` waits between attempts.

    Module-level seam: tests monkey-patch this to ``lambda: 0.0`` to
    avoid burning real wall-clock seconds in the retry path. Production
    returns a 5-7s jittered float — minute-scale stalls don't benefit
    from sub-second backoff and a small jitter prevents synchronized
    second-attempt spikes when multiple agents hit the same upstream
    blip.
    """
    return _CODEX_RETRY_BASE_SECONDS + random.uniform(0, _CODEX_RETRY_JITTER_SECONDS)


def _env_int(name: str) -> Optional[int]:
    """Parse an int env var, or ``None`` when unset/blank/invalid.

    Used for operator knobs like ``KESTREL_OPENAI_PLAN_AUTO_COMPACT_LIMIT``
    where an absent/garbage value must cleanly mean "no override" rather than
    crash thread setup.
    """
    raw = os.environ.get(name)
    if not raw:
        return None
    try:
        return int(raw.strip())
    except (ValueError, AttributeError):
        return None


async def _acquire_thread_turn_lock(lock: asyncio.Lock, cancel_token: Optional[CancelToken]) -> None:
    """Retain the exact successful acquisition if Stop wins its handoff."""
    def release_abandoned(acquired):
        if acquired:
            lock.release()
    await await_or_cancelled(
        lock.acquire(), cancel_token, abandoned_result_cleanup=release_abandoned,
    )


class CodexAdapter(LLMAdapter):
    """OpenAI ChatGPT-subscription adapter backed by the codex app-server."""

    def __init__(
        self, continuation_store: Optional[ContinuationStore] = None,
        *, selection_hints: tuple[str, ...] = (),
    ):
        self.name = "openai_plan"
        self._selection_hints = selection_hints
        # Accepted for API stability; the app-server owns continuity via
        # server-side threads, so it is not used for replay anymore.
        self._continuation_store: ContinuationStore = (
            continuation_store if continuation_store is not None
            else InMemoryContinuationStore()
        )
        self._client: Optional[CodexAppServerClient] = None
        self._model_catalog: List[Dict[str, Any]] = []
        self._live_model_rows: List[Dict[str, Any]] = []
        self._model_catalog_loaded = False
        self._model_catalog_invalidated = False
        self._model_catalog_published_at = 0.0
        self._model_catalog_runtime: str | None = None
        self.model_catalog_failure: Optional[str] = None
        self._configured_codex_model: Optional[str] = None
        self._codex_config_known = False
        # session_id → (thread_id, fingerprint). The fingerprint guards
        # against silently reusing a thread whose initial config (model,
        # system prompt, tool set) no longer matches what the caller is
        # asking for — those settings only take effect at thread/start,
        # so a mismatch must force a fresh thread (loses server-side
        # history for that session, same posture as OpenClaw's
        # ``dynamicToolsFingerprint`` reset).
        self._session_threads: Dict[str, Tuple[str, str]] = {}
        self._thread_models: Dict[str, str] = {}
        # #1844: codex's TRUE server-side thread occupancy, keyed by
        # session_id. On openai:plan Kestrel sends only the incremental
        # turn while codex accumulates the full thread server-side, so the
        # context monitor's per-turn payload measurement is NOT the number
        # that actually fills the window and triggers codex auto-compaction.
        # Captured from ``thread/tokenUsage/updated`` and read by
        # ``/context-status`` via ``get_thread_occupancy`` so a low per-turn
        # reading can't masquerade as a low context.
        self._last_thread_usage: Dict[str, Dict[str, Optional[int]]] = {}
        # #4800: how each session's thread was seeded, for the pre-turn
        # check that may reset a thread by reseeding alone.
        self._seeds = CodexSeedLedger()
        # Per-session lock for ``_ensure_thread`` lookup-or-create — two
        # concurrent first calls on the same session_id would otherwise
        # both call thread/start and race to overwrite the cache,
        # leaving one thread orphaned with whichever turn was mid-flight.
        self._session_locks: Dict[str, "asyncio.Lock"] = {}
        # Per-thread serialization: the codex app-server allows only one
        # active turn per thread. Two concurrent ``_run_turn`` calls on
        # the same thread (same session_id) would race on the turn-sink
        # registration; the lock makes them queue cleanly instead.
        self._thread_locks: Dict[str, "asyncio.Lock"] = {}
        # #1563 pre-response rewrite: optional agent reference whose
        # ``SecurityFeature.permission_store`` we can cross-reference
        # when classifying a failure. When unset (test stubs, headless
        # host) the classifier falls through to raw-error pattern
        # matching, which is sufficient for the primary bug — a Codex
        # ``"rejected by user"`` sandbox string still classifies as
        # SANDBOX_BLOCKED on raw-error patterns alone. The audit
        # cross-check is defense-in-depth: even with no audit, the
        # post-response audit hook (#1568) catches any LLM that
        # produces user-denial wording from the rewritten typed
        # block.
        self._agent_for_audit: Any = None
        # Native approval handlers are registered once per (agent, app), but
        # unlike the pre-#1965 bridge they can only decline. Tracking the
        # binding keeps concurrent turns from racing on global handler keys.
        self._codex_bridge_for_agent: Any = None
        self._codex_bridge_for_app: Any = None
        self._codex_bridge_unregisters: List[Callable[[], None]] = []
    def attach_agent_for_audit(self, agent: Any) -> None:
        """Bind the running agent so failure-result rewrite can pull
        recent ``SecurityFeature.permission_store.get_audit_log`` rows
        (#1563). Optional — see ``_recent_security_decisions``.
        Idempotent; safe to call before every turn.

        Native Codex approvals are always declined; this reference is for
        Kestrel dynamic-tool failure classification and decline telemetry.
        """
        if self._agent_for_audit is not agent:
            self._teardown_codex_approval_bridge()
        self._agent_for_audit = agent
        if self._client is not None and hasattr(
            self._client, "attach_audit_agent"
        ):
            self._client.attach_audit_agent(agent)

    def _resolve_agent_workspace_dir(self) -> Optional[str]:
        """Return the per-agent workspace dir for codex's ``cwd`` (#1734).

        Resolves to ``<agent_data_dir>/workspace/`` where
        ``agent_data_dir`` is the directory containing the agent's
        sqlite db (``agent.storage_path`` is the db path itself).
        Returns ``None`` when no agent is attached, no usable
        ``storage_path`` is available, the path resolves to a symlink
        (refused for safety), or directory creation fails.

        Auto-creates the workspace dir on first call so codex's
        ``thread/start`` doesn't fail on a missing path. ``mkdir`` is
        idempotent and ``exist_ok=True`` so concurrent thread starts
        for the same agent race safely.

        Symlink rejection (codex #1734 review P0): ``mkdir(exist_ok=True)``
        accepts a pre-existing symlink to a directory, so an attacker
        with write access to ``<agent_data_dir>`` could plant
        ``workspace -> /Volumes/data2/projects/kestrel-sovereign`` and
        gain a workspace-write boundary on the host repo. After
        ``mkdir`` we ``lstat`` the path and refuse if it's a symlink.
        We also verify the resolved real path is still inside the
        agent's data dir.

        Acknowledged TOCTOU window: between this validation and the
        time codex consumes ``cwd`` from ``thread/start``, an attacker
        with write access to ``<agent_data_dir>`` could swap
        ``workspace`` for a symlink. Closing this within pure-Python
        would require codex to consume a file descriptor we opened
        with ``O_NOFOLLOW``, which the codex app-server protocol does
        not support today. The threat model already requires write
        access to ``<agent_data_dir>``, at which point the attacker
        can also modify the agent's DB / bootstrap / kestrel.toml
        directly — the marginal additional capability from a
        post-validation symlink swap is small enough to accept.
        """
        agent = self._agent_for_audit
        if agent is None:
            return None
        storage_path = getattr(agent, "storage_path", None)
        if not storage_path:
            return None
        try:
            agent_data = Path(storage_path).parent
            from kestrel_sovereign.paths import agent_workspace_path

            workspace = agent_workspace_path(storage_path)
            workspace.mkdir(parents=True, exist_ok=True)
            # Codex review P0: refuse if the path is a symlink at any
            # point (the target leaf or any ancestor up to agent_data).
            if workspace.is_symlink():
                logger.warning(
                    "codex_adapter: workspace dir %s is a symlink — "
                    "refusing (potential sandbox escape)", workspace,
                )
                return None
            # Verify the resolved real path is still under agent_data.
            real_workspace = workspace.resolve()
            real_agent_data = agent_data.resolve()
            try:
                real_workspace.relative_to(real_agent_data)
            except ValueError:
                logger.warning(
                    "codex_adapter: workspace dir %s resolves outside "
                    "agent_data (%s → %s) — refusing (potential "
                    "sandbox escape)",
                    workspace, real_workspace, real_agent_data,
                )
                return None
            return str(real_workspace)
        except Exception as exc:  # noqa: BLE001
            logger.debug(
                "codex_adapter: workspace dir resolution failed: %s", exc,
            )
            return None

    def _resolve_thread_cwd(self) -> str:
        """Single source of truth for the codex thread ``cwd`` (#1734).

        Priority:

        1. ``KESTREL_CODEX_CWD`` (operator/daemon override).
        2. Per-agent workspace dir from
           :meth:`_resolve_agent_workspace_dir` (auto-created,
           symlink-rejected).
        3. If an agent is attached but step 2 failed: a deterministic
           per-agent tempdir under ``tempfile.gettempdir()``. The
           workspace-write sandbox already allows ``/tmp`` so this
           dir is safe; the agent name makes it stable across
           restarts. This is the codex review P0 fix — without it,
           an attached agent could fall through to ``Path.cwd()`` and
           inherit the host process cwd as its sandbox boundary.
        4. ``Path.cwd()`` only when NO agent is attached (headless
           tests, adapter-direct callers).
        """
        override = os.environ.get("KESTREL_CODEX_CWD")
        if override:
            return override
        workspace = self._resolve_agent_workspace_dir()
        if workspace:
            return workspace
        agent = self._agent_for_audit
        if agent is not None:
            # Attached but workspace resolution failed (missing
            # storage_path, mkdir denied, symlink, etc.). Fail closed:
            # NEVER inherit Path.cwd() with an attached agent — that's
            # the host-repo-as-sandbox-root risk codex review caught.
            import tempfile
            agent_name = (
                getattr(agent, "_agent_name", None)
                or getattr(agent, "did", None)
                or "anonymous"
            )
            # Sanitize to a safe path component.
            safe_name = "".join(
                c if c.isalnum() or c in "-_." else "_" for c in str(agent_name)
            )[:64]
            tempdir_root = Path(tempfile.gettempdir())
            fallback = tempdir_root / "kestrel-codex" / safe_name
            try:
                fallback.mkdir(parents=True, exist_ok=True)
                # Codex review round 2 P0: the leaf-only check missed
                # a pre-planted parent symlink (e.g. ``/tmp/kestrel-codex
                # -> /attacker/path``). Require the resolved real path
                # to live under the resolved tempdir root — that
                # rejects parent-symlink escapes too.
                real_fallback = fallback.resolve()
                real_tempdir = tempdir_root.resolve()
                try:
                    real_fallback.relative_to(real_tempdir)
                except ValueError:
                    logger.warning(
                        "codex_adapter: fallback tempdir %s resolves "
                        "outside %s (%s) — refusing (potential parent "
                        "symlink escape)",
                        fallback, real_tempdir, real_fallback,
                    )
                else:
                    if not fallback.is_symlink():
                        logger.warning(
                            "codex_adapter: per-agent workspace unavailable; "
                            "using fallback tempdir %s (sandbox boundary)",
                            real_fallback,
                        )
                        return str(real_fallback)
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "codex_adapter: fallback tempdir failed: %s — last "
                    "resort: tempdir root", exc,
                )
            # Last resort when even per-agent tempdir is unusable: the
            # tempdir root itself. Still safer than Path.cwd() (host
            # repo) — codex's workspace-write whitelist already
            # includes /tmp / $TMPDIR.
            return str(tempdir_root.resolve())
        return str(Path.cwd())

    def _teardown_codex_approval_bridge(self) -> None:
        """Drop hard-decline handlers bound to a prior (agent, app)."""
        for unregister in self._codex_bridge_unregisters:
            try:
                unregister()
            except Exception:  # noqa: BLE001
                pass
        prior_app = self._codex_bridge_for_app
        if prior_app is not None and hasattr(prior_app, "attach_audit_agent"):
            try:
                prior_app.attach_audit_agent(None)
            except Exception:  # noqa: BLE001
                pass
        self._codex_bridge_unregisters = []
        self._codex_bridge_for_agent = None
        self._codex_bridge_for_app = None

    @staticmethod
    def _make_codex_native_decline_handler(
        kind: str,
    ) -> Callable[[Dict[str, Any]], Awaitable[Dict[str, Any]]]:
        """Return an unconditional decline for a provider-native action."""
        async def handler(_params: Dict[str, Any]) -> Dict[str, Any]:
            logger.warning(
                "Declining forbidden Codex-native %s escalation; use a "
                "Kestrel dynamic tool so policy and audit gates run",
                kind,
            )
            return {"decision": "decline"}

        return handler

    def _ensure_codex_approval_bridge(
        self, app: "CodexAppServerClient",
    ) -> None:
        """Install hard-decline handlers for native mutation requests.

        The method name is retained for compatibility with existing adapter
        lifecycle tests, but this is no longer an approval bridge: it cannot
        accept a native action under any Kestrel policy or auto-mode setting.
        """
        agent = self._agent_for_audit
        if agent is None:
            return
        if (
            self._codex_bridge_for_agent is agent
            and self._codex_bridge_for_app is app
        ):
            return
        self._teardown_codex_approval_bridge()
        for kind in ("commandExecution", "fileChange"):
            method = f"item/{kind}/requestApproval"
            self._codex_bridge_unregisters.append(
                app.register_server_request_handler(
                    method,
                    self._make_codex_native_decline_handler(kind),
                    thread_id=None,
                )
            )
        self._codex_bridge_for_agent = agent
        self._codex_bridge_for_app = app
        if hasattr(app, "attach_audit_agent"):
            app.attach_audit_agent(agent)

    async def _recent_security_decisions(self, limit: int = 50) -> list:
        """Pull recent audit rows for the pre-response classifier.

        Best-effort: missing agent / SecurityFeature / permission_store
        / read failure all degrade to an empty list so the classifier
        falls through to raw-error pattern matching. A failure-result
        rewrite must never raise out of this path.
        """
        agent = self._agent_for_audit
        if agent is None:
            return []
        try:
            features = getattr(agent, "features", {}) or {}
            if isinstance(features, dict):
                security = features.get("SecurityFeature")
            else:
                security = next(
                    (f for f in features
                     if type(f).__name__ == "SecurityFeature"),
                    None,
                )
            if security is None:
                return []
            store = getattr(security, "permission_store", None)
            if store is None or not hasattr(store, "get_audit_log"):
                return []
            return await store.get_audit_log(limit=limit)
        except Exception as exc:  # noqa: BLE001
            logger.debug(
                "CodexAdapter: recent_security_decisions failed: %s", exc,
            )
            return []

    def provider_capabilities(self) -> ProviderCapabilities:
        return ProviderCapabilities(
            supports_tools=True,
            supports_streaming=True,
            supports_vision=True,
            supports_structured_output=False,
            # Mid-conversation operator signals ride the app-server's per-turn
            # ``collaborationMode.settings.developer_instructions`` channel (the
            # codex equivalent of an OpenAI ``developer`` message), so
            # operator_signals delivers them inline instead of as a
            # user-visible ``<operator_notice>`` bubble. See ``_run_turn``.
            supports_inline_system=True,
            structured_output_mode=StructuredOutputMode.NONE,
            tool_streaming_mode=ToolStreamingMode.INLINE_EXECUTOR,
            vision_input_mode=VisionInputMode.OPENAI_IMAGE_URL,
            notes=(
                "Host actions execute only through Kestrel dynamic tool events.",
                "Codex-native executable tool surfaces are disabled.",
                "OpenAI image_url parts are translated to app-server image inputs.",
            ),
        )

    # ----------------------------------------------------------- app-server glue
    def _app_server(self) -> CodexAppServerClient:
        if self._client is None or (
            isinstance(self._client, CodexAppServerClient)
            and self._client.replaceable_after_failed_startup
        ):
            if self._client is not None:
                self._model_catalog_invalidated = True
                self._configured_codex_model = None
                self._codex_config_known = False
            self._client = CodexAppServerClient(require_chatgpt_account=True)
            if hasattr(self._client, "attach_audit_agent"):
                self._client.attach_audit_agent(self._agent_for_audit)
        return self._client

    @staticmethod
    def _app_server_runtime(app: CodexAppServerClient | None) -> str | None:
        return app.thread_runtime if isinstance(app, CodexAppServerClient) else None

    @staticmethod
    def _model_param(model: str) -> Optional[str]:
        # The route's configured model is often "auto"; the app-server
        # rejects that. Omit so it uses the subscription default.
        if not model or model in ("auto", "default"):
            return None
        return model

    async def _read_effective_codex_config(self, app: CodexAppServerClient, cwd: str) -> dict:
        self._codex_config_known = False
        config_snapshot = await app.request(
            "config/read",
            {"cwd": cwd, "includeLayers": False},
            timeout=30,
        )
        if not isinstance(config_snapshot, dict):
            raise CodexAppServerError(
                "codex config/read returned a non-object response; update the "
                "Codex app/CLI before starting a turn."
            )
        effective_config = config_snapshot.get("config")
        if effective_config is None:
            effective_config = {}
        elif not isinstance(effective_config, dict):
            raise CodexAppServerError(
                "codex config/read returned a non-object config; update the "
                "Codex app/CLI before starting a turn."
            )
        configured_model = effective_config.get("model")
        if configured_model is not None and not isinstance(configured_model, str):
            raise CodexAppServerError("Codex config model must be a string.")
        self._configured_codex_model = configured_model
        self._codex_config_known = True
        return effective_config

    async def _resolve_codex_turn_settings(
        self,
        app: CodexAppServerClient,
        model: str,
        catalog: Optional[_CodexModelCatalog] = None,
    ) -> _CodexTurnSettings:
        """Freeze effective settings using this turn's own live catalog."""
        cwd = self._resolve_thread_cwd()
        effective_config = await self._read_effective_codex_config(app, cwd)
        features = effective_config.get("features") or {}
        if not isinstance(features, dict):
            raise CodexAppServerError(
                "codex config/read returned non-object feature settings; "
                "refusing to start without a verifiable native-tool boundary."
            )
        enabled_native = _unverified_feature_denials(
            features, getattr(app, "_disabled_active_features", ()),
        )
        ambient_execution = sorted(
            key for key in ("hooks", "mcp_servers", "notify")
            if effective_config.get(key)
        )
        web_search = effective_config.get("web_search")
        if web_search not in (None, "disabled"):
            ambient_execution.append(f"web_search={web_search}")
        if effective_config.get("tools_view_image") is True:
            ambient_execution.append("tools_view_image")
        agents_config = effective_config.get("agents")
        if isinstance(agents_config, dict) and agents_config.get("enabled") is True:
            ambient_execution.append("agents.enabled")
        if enabled_native or ambient_execution:
            unsafe = enabled_native + ambient_execution
            raise CodexAppServerError(
                "Codex native-tool isolation is not disabled in effective "
                f"configuration ({', '.join(unsafe)}); refusing openai:plan "
                "because host actions must use Kestrel dynamic tools."
            )
        configured_model = effective_config.get("model")
        model_param = (
            self._effective_model_param(model, catalog) or self._codex_hinted_model(catalog)
        )
        if model_param is None and configured_model:
            try:
                self._effective_model_param(configured_model, catalog)
            except CodexAppServerError as exc:
                raise CodexAppServerError(
                    f"Configured Codex model {configured_model!r} is absent from this account's "
                    "live openai:plan catalog. Update the Codex model configuration or pin "
                    "an available openai:plan model."
                ) from exc
        selected_model = model_param or configured_model or self._codex_default_model(catalog)
        configured_effort = effective_config.get("model_reasoning_effort")
        reasoning_effort: Optional[str] = None
        if configured_effort is not None:
            if catalog is None and not self._model_catalog_loaded:
                catalog = await self._refresh_codex_models(app)
            capability = reasoning_capability_from_models(
                catalog.rows if catalog is not None else self._live_model_rows,
                selected_model,
            )
            reasoning_effort = normalize_codex_reasoning_effort(
                configured_effort,
                capability,
                model=selected_model,
            )

        return _CodexTurnSettings(
            model=model_param,
            selected_model=selected_model,
            configured_reasoning_effort=configured_effort,
            reasoning_effort=reasoning_effort,
            cwd=cwd,
        )

    async def prepare_prompt_turn(
        self, model: str, cancel_token: Optional[CancelToken] = None,
        *, recover_runtime: bool = True,
    ) -> CodexPromptTurn:
        """Resolve under the native RPC deadlines and pin the rendered model."""
        try:
            prepared = await self._read_prompt_turn(
                self._app_server(), model, cancel_token, verify_default=True,
            )
        except CodexAppServerRuntimeChanged:
            if not recover_runtime:
                raise
            # Share the native turn's single pre-submit process-change retry.
            await require_native_execution_admission(self)
            prepared = await self._read_prompt_turn(
                self._app_server(), model, cancel_token, verify_default=True,
            )
            prepared = replace(prepared, recovered_runtime_change=True)
        return replace(
            prepared, settings=replace(prepared.settings, model=prepared.settings.selected_model),
        )

    async def _read_prompt_turn(
        self, app: CodexAppServerClient, model: str, cancel_token: Optional[CancelToken],
        *, verify_default: bool = False,
    ) -> CodexPromptTurn:
        raise_if_cancelled(cancel_token)
        catalog = await self._load_live_codex_models(app, cancel_token)
        try:
            raise_if_cancelled(cancel_token)
            read_settings = self._resolve_codex_turn_settings(app, model, catalog)
            settings = (await read_settings if cancel_token is None else
                        await await_or_cancelled(read_settings, cancel_token))
            raise_if_cancelled(cancel_token)
            if verify_default and settings.selected_model is None:
                selected = await self._read_subscription_default(app, model, settings, catalog.runtime)
                raise_if_cancelled(cancel_token)
                capability = reasoning_capability_from_models(catalog.rows, selected)
                settings = replace(
                    settings,
                    selected_model=selected,
                    reasoning_effort=normalize_codex_reasoning_effort(
                        settings.configured_reasoning_effort, capability, model=selected,
                    ),
                )
            self._publish_codex_models(catalog)
        except (Exception, asyncio.CancelledError):
            self.invalidate_model_catalog()
            raise
        return CodexPromptTurn(catalog, settings)

    async def _read_subscription_default(
        self, app: CodexAppServerClient, model: str, settings: _CodexTurnSettings, runtime: Optional[str],
    ) -> str:
        """Read the app-server's acknowledgment without submitting a turn."""
        request_options = {"expected_runtime": runtime} if runtime is not None else {}
        thread_id, _ = await self._ensure_thread(
            app, None, model, None, None, resolved_settings=settings, runtime=runtime,
            ephemeral_probe=True,
        )
        selected = self._thread_models.pop(thread_id, None)
        try:
            await app.request(
                "thread/unsubscribe", {"threadId": thread_id}, timeout=30, **request_options,
            )
        finally:
            # No turn sink is opened for this read, so release the start here.
            app.close_turn_sink(thread_id)
        if selected is None:
            raise CodexAppServerTransportError(
                "Codex did not identify its subscription default on thread/start."
            )
        return selected

    @staticmethod
    def _catalog_supports_eager_images(catalog: _CodexModelCatalog, model: str) -> bool:
        return any(
            (row.get("model") or row.get("id")) == model
            and isinstance(row.get("inputModalities"), list)
            and "image" in row["inputModalities"]
            for row in catalog.rows
        )

    @staticmethod
    async def _validate_codex_item_type(app: CodexAppServerClient, item: dict) -> None:
        refusal = codex_item_refusal(item)
        if refusal is not None:
            raise refusal

    @staticmethod
    def _thread_fingerprint(
        model_param: Optional[str], instructions: Optional[str],
        dynamic_tools: Optional[List[Dict[str, Any]]],
        *,
        cwd: Optional[str] = None,
        sandbox: Optional[str] = None,
        approval_policy: Optional[str] = None,
        reasoning_effort: Optional[str] = None,
        runtime: Optional[str] = None,
    ) -> str:
        """Stable hash of every thread-scoped setting the app-server
        only consumes at ``thread/start``. Used to invalidate a cached
        thread when the caller asks for different model / instructions
        / tools / cwd / sandbox / approval_policy — those changes are
        otherwise silently ignored.

        #1734 codex review folds ``cwd`` + ``sandbox`` +
        ``approval_policy`` into the fingerprint. #2488 also includes the
        effective reasoning effort. Without these values, a
        session that initially started without an attached agent
        (cwd → process cwd fallback) would silently keep that cwd
        when the agent attached later — codex never replays
        ``thread/start`` for an existing thread.
        """
        import hashlib

        payload = json.dumps(
            {
                "m": model_param or "",
                "i": instructions or "",
                "t": dynamic_tools or [],
                "c": cwd or "",
                "s": sandbox or "",
                "a": approval_policy or "",
                "r": reasoning_effort or "",
                "runtime": runtime or "",
            },
            sort_keys=True, separators=(",", ":"), default=str,
        )
        return hashlib.sha256(payload.encode()).hexdigest()[:16]

    def _fingerprint_for_turn(self, settings, instructions, dynamic_tools, runtime):
        return self._thread_fingerprint(
            settings.selected_model, instructions, dynamic_tools,
            cwd=settings.cwd, sandbox=_CODEX_SANDBOX, approval_policy=_CODEX_APPROVAL_POLICY,
            reasoning_effort=settings.reasoning_effort, runtime=runtime,
        )

    async def _ensure_thread(
        self, app: CodexAppServerClient, session_id: Optional[str],
        model: str, instructions: Optional[str],
        dynamic_tools: Optional[List[Dict[str, Any]]],
        *,
        resolved_settings: Optional[_CodexTurnSettings] = None,
        runtime: str | None = None,
        ephemeral_probe: bool = False,
    ) -> Tuple[str, bool]:
        """Return ``(thread_id, is_fresh)`` for this session.

        ``dynamic_tools`` (codex spec shape) are registered at
        ``thread/start`` per the kestrel-claw reference — turn-level
        registration is a documented protocol option but not what
        OpenClaw uses, and empirically the model only sees tools when
        they're declared at the thread level.

        On a session whose cached thread was built with different
        model/instructions/tools, start a fresh thread (the app-server
        won't apply those changes to an existing thread). This loses
        server-side history for the session at that boundary —
        unavoidable given the protocol; mirrors OpenClaw's fingerprint
        reset behaviour.
        """
        settings = resolved_settings or await self._resolve_codex_turn_settings(
            app,
            model,
        )
        # The transport's per-thread direct-tool catalog must match the model
        # already selected from the live route, including when using auto.
        m = settings.selected_model if dynamic_tools else settings.model
        # #1734 codex review: cwd + sandbox + approval_policy are
        # thread-scoped settings codex only consumes at thread/start,
        # so they MUST be in the fingerprint. Without that, a session
        # that initially started without an attached agent (cwd fell
        # back to tempdir / Path.cwd()) would keep that cwd silently
        # when the agent attached later — codex never replays
        # thread/start for an existing thread.
        thread_cwd = settings.cwd
        fingerprint = self._fingerprint_for_turn(settings, instructions, dynamic_tools, runtime)

        # Per-session lock; bare path for session-less calls (each
        # ephemeral thread is independent — no race possible).
        if session_id:
            lock = self._session_locks.setdefault(session_id, asyncio.Lock())
            await lock.acquire()
        else:
            lock = None
        try:
            if runtime is not None and self._app_server_runtime(app) != runtime:
                raise CodexAppServerRuntimeChanged("Codex process changed before thread selection")
            if session_id and session_id in self._session_threads:
                cached_id, cached_fp = self._session_threads[session_id]
                if cached_fp == fingerprint:
                    return cached_id, False
                logger.info(
                    "codex session %s thread config changed (%s → %s); "
                    "starting fresh thread",
                    session_id, cached_fp, fingerprint,
                )
                # Cached thread no longer matches; drop it.
                self._drop_session_thread(session_id)
            # cwd is already resolved (and locked into the fingerprint)
            # at the top of _ensure_thread — reuse it so the value sent
            # to thread/start matches the value in the fingerprint
            # entry.
            cwd = thread_cwd
            # Parity with kestrel-claw's thread-lifecycle.ts:599-619:
            # ``experimentalRawEvents`` flips codex's notification stream from
            # the legacy aggregated shape (which our adapter never wired up)
            # to the granular ``item/agentMessage/delta`` /
            # ``item/reasoning/textDelta`` / ``item/tool/call`` events that
            # ``_run_turn`` reads. Without it, codex enters ``session_loop``
            # and the response surfaces via a different channel, so kestrel
            # sees zero events and trips the 300s idle timeout.
            # ``persistExtendedHistory`` mirrors what claw asks for so
            # multi-turn sessions retain the full prior context server-side.
            params: Dict[str, Any] = {
                # #1965: Codex is an inference transport, not Kestrel's tool
                # host. Read-only blocks its still-advertised apply_patch tool;
                # process + thread feature controls remove native shell,
                # browser, plugin, MCP, hook, and computer-use surfaces.
                "sandbox": _CODEX_SANDBOX,
                # Native elevation must never be accepted. Authorized host
                # actions are Kestrel dynamic tools and use Kestrel's own
                # policy/approval/audit pipeline instead.
                "approvalPolicy": _CODEX_APPROVAL_POLICY,
                "cwd": cwd,
                "experimentalRawEvents": True,
                "persistExtendedHistory": not ephemeral_probe,
                # Repeat the process's complete feature denial in the thread
                # configuration so per-thread overrides cannot revive tools.
                "config": {
                    **{
                        f"features.{feature}": False
                        for feature in getattr(app, "_disabled_native_features", ())
                    },
                    "web_search": "disabled",
                    "agents.enabled": False,
                },
            }
            if ephemeral_probe:
                params["ephemeral"] = True
            # #1844 Stage 2: optionally raise codex's own auto-compaction
            # ceiling so KESTREL drives compaction first (observably, via
            # ContextManager + reset_thread reseed) instead of codex
            # compacting the thread opaquely server-side. Operator opt-in:
            # the primary mechanism is Kestrel's pre-turn compaction at the
            # occupancy threshold, which keeps the thread small enough that
            # codex's default limit is never reached — so this is left UNSET
            # (codex default) unless an operator deliberately tunes it.
            # ``model_auto_compact_token_limit`` + its scope are real codex
            # config keys (verified in the 0.138 binary).
            _ac_limit = _env_int("KESTREL_OPENAI_PLAN_AUTO_COMPACT_LIMIT")
            if _ac_limit and _ac_limit > 0:
                params["config"]["model_auto_compact_token_limit"] = _ac_limit
                params["config"]["model_auto_compact_token_limit_scope"] = (
                    os.environ.get(
                        "KESTREL_OPENAI_PLAN_AUTO_COMPACT_SCOPE", "all"
                    )
                )
            if m:
                params["model"] = m
            if settings.reasoning_effort is not None:
                params["config"]["model_reasoning_effort"] = (
                    settings.reasoning_effort
                )
            if (
                settings.reasoning_effort
                != settings.configured_reasoning_effort
            ):
                logger.warning(
                    "codex: model %r does not support configured reasoning "
                    "effort %r; using advertised ceiling %r (#2488)",
                    settings.selected_model,
                    settings.configured_reasoning_effort,
                    settings.reasoning_effort,
                )
            if instructions:
                params["developerInstructions"] = instructions
            if dynamic_tools:
                params["dynamicTools"] = dynamic_tools
            request_options = {"expected_runtime": runtime} if runtime is not None else {}
            result = await app.request("thread/start", params, timeout=60, **request_options)
            if not isinstance(result, dict) or result.get("approvalPolicy") != _CODEX_APPROVAL_POLICY:
                raise CodexAppServerError(
                    "Codex thread/start did not apply approvalPolicy=never; "
                    f"reported {result.get('approvalPolicy') if isinstance(result, dict) else result!r}"
                )
            sandbox = result.get("sandbox")
            if (
                not isinstance(sandbox, dict)
                or sandbox.get("type") != "readOnly"
                or sandbox.get("networkAccess") is not False
            ):
                raise CodexAppServerError(
                    f"Codex thread/start did not apply the read-only sandbox: {sandbox!r}"
                )
            thread_id = (result or {}).get("thread", {}).get("id")
            if not thread_id:
                raise CodexAppServerError(
                    f"thread/start returned no thread id: {result!r}"
                )
            # #1503 follow-up: codex's ``thread/start`` response carries
            # the server-reported per-thread / per-plan context window.
            # Codex's binary surfaces fields named ``model_context_window``,
            # ``max_context_window``, ``auto_compact_token_limit``, and
            # ``effective_context_window_percent`` on its ThreadSettings
            # snapshot. The smallest is the actual per-turn ceiling for
            # this session under THIS plan — feed it to the catalog as
            # the runtime-discovered route cap so context-status + the
            # ContextManager elastic budget track ground truth instead
            # of an empirical static guess that goes stale every time
            # OpenAI tunes the subscription tier.
            acknowledged_model = result.get("model")
            if isinstance(acknowledged_model, str) and acknowledged_model:
                self._thread_models[thread_id] = acknowledged_model
            self._record_discovered_route_cap_from_thread_start(
                m or self._thread_models.get(thread_id), result,
            )
            if session_id:
                self._session_threads[session_id] = (thread_id, fingerprint)
                # Fresh thread → no accumulated server-side history yet; drop
                # any stale occupancy so /context-status starts from empty.
                self._forget_thread_usage(session_id)
            return thread_id, True
        finally:
            if lock is not None:
                lock.release()

    # Field names codex's ``thread/start`` response carries on its
    # ThreadSettings snapshot (verified from the codex binary strings
    # table). camelCase first per codex-rs convention, snake_case
    # fallbacks in case the wire format drifts.
    _DISCOVERED_CAP_FIELDS = (
        "autoCompactTokenLimit",
        "auto_compact_token_limit",
        "modelContextWindow",
        "model_context_window",
        "maxContextWindow",
        "max_context_window",
    )

    # Catalog route key this adapter discovers caps for. CodexAdapter
    # is openai:plan-only by design; if a future adapter ever serves a
    # different capped route (e.g. a hypothetical openai:plan-pro
    # bridge) it would carry its own route key here. Hardcoded
    # because ``self.name`` is the SDK identifier ("openai_plan") and
    # downstream catalog / context-status look up by the route form
    # ``"openai:plan"`` — codex round 1 P2 on this PR.
    _DISCOVERED_CAP_ROUTE_KEY = "openai:plan"

    def _record_discovered_route_cap_from_thread_start(
        self,
        full_model_id: Optional[str],
        thread_start_result: Optional[Dict[str, Any]],
    ) -> None:
        """Capture the per-turn ceiling codex reports on ``thread/start``.

        Codex's response carries (server-named) fields on the thread
        settings snapshot that describe the actual upstream ceiling
        for this session under this plan. ``autoCompactTokenLimit``
        is the closest to a per-turn cap (it's where codex itself
        starts compacting); ``modelContextWindow`` /
        ``maxContextWindow`` describe the model's headroom. Take the
        smallest positive integer of whatever fields are present and
        fold it into the catalog as a runtime-discovered route cap
        keyed by ``openai:plan`` (the route, NOT the model id —
        downstream lookups are route-qualified) so context-status +
        the ContextManager elastic budget read it.

        Best-effort: missing fields / unparseable values silently
        degrade to "no discovery this turn" (operator's env override
        and the static config layers still apply via the normal
        precedence chain). ``full_model_id`` is taken only for the
        diagnostic log; the discovery applies to the entire route.
        """
        if not isinstance(thread_start_result, dict):
            return
        # Probe the top level of the response AND its nested
        # ``thread`` / ``threadSettings`` / ``thread_settings`` /
        # ``settings`` blocks, because the field placement isn't stable
        # across codex versions (the v0.135 strings table shows both
        # shapes). Also descend ONE level into the thread block so a
        # ``{"thread": {"settings": {...}}}`` shape is found — codex
        # round 2 P2 on this PR.
        probe_sources: List[Dict[str, Any]] = [thread_start_result]
        _SETTINGS_KEYS = ("thread", "threadSettings", "thread_settings", "settings")
        for nest_key in _SETTINGS_KEYS:
            nested = thread_start_result.get(nest_key)
            if isinstance(nested, dict):
                probe_sources.append(nested)
                # Codex sometimes places the snapshot one level deeper
                # under ``thread.settings`` / ``thread.threadSettings``.
                for inner_key in _SETTINGS_KEYS:
                    inner = nested.get(inner_key)
                    if isinstance(inner, dict):
                        probe_sources.append(inner)
        candidates: List[int] = []
        for src in probe_sources:
            for field in self._DISCOVERED_CAP_FIELDS:
                value = src.get(field)
                if isinstance(value, bool):
                    # ``True`` is technically an int subclass; skip it
                    # so a stray bool flag doesn't get treated as a
                    # 1-token cap.
                    continue
                if isinstance(value, int) and value > 0:
                    candidates.append(value)
        if not candidates:
            return
        discovered_cap = min(candidates)
        try:
            from .model_catalog import get_catalog_service
            catalog = get_catalog_service()
        except Exception as e:
            logger.debug(
                "codex discovered route cap %d for %s but catalog "
                "service unavailable (%s); not recording",
                discovered_cap, full_model_id, e,
            )
            return
        try:
            catalog.set_discovered_route_context_cap(
                self._DISCOVERED_CAP_ROUTE_KEY, discovered_cap,
            )
            logger.info(
                "codex thread/start: discovered route cap for %s = %d "
                "(model=%s, fields={%s})",
                self._DISCOVERED_CAP_ROUTE_KEY, discovered_cap,
                full_model_id or "auto",
                ", ".join(
                    f"{field}={src.get(field)}"
                    for src in probe_sources for field in self._DISCOVERED_CAP_FIELDS
                    if isinstance(src.get(field), int)
                    and not isinstance(src.get(field), bool)
                ),
            )
        except Exception as e:
            logger.debug(
                "failed to record discovered route cap %d on %s: %s",
                discovered_cap, self._DISCOVERED_CAP_ROUTE_KEY, e,
            )

    def _record_thread_occupancy(
        self,
        session_id: Optional[str],
        token_usage: Optional[Dict[str, Any]],
    ) -> Optional[int]:
        """Record codex's TRUE server-side thread occupancy for a session.

        On openai:plan, Kestrel sends only the incremental turn while codex
        accumulates the full conversation thread server-side
        (``persistExtendedHistory``). The context monitor would otherwise
        only ever see Kestrel's small per-turn assembled payload — NOT the
        number that actually fills the window and trips codex's lossy
        server-side auto-compaction (#1844). Codex's
        ``thread/tokenUsage/updated`` carries ``tokenUsage.last`` (the most
        recent request's input = current thread size) and
        ``modelContextWindow`` (the ceiling). Capture occupancy keyed by
        session so ``/context-status`` can report the real number.

        Best-effort: missing/unparseable fields leave the prior snapshot
        intact and never raise into the turn pipeline. Returns the input
        tokens recorded, or None when nothing was.
        """
        if not session_id or not isinstance(token_usage, dict):
            return None
        # Codex's wire format isn't stable across versions/spellings; accept
        # camelCase and snake_case for the ``last`` block and its fields,
        # mirroring the defensive probing the discovered-cap path uses.
        last = (
            token_usage.get("last")
            or token_usage.get("lastTokenUsage")
            or token_usage.get("last_token_usage")
            or {}
        )
        if not isinstance(last, dict):
            return None

        def _pos_int(value: Any) -> Optional[int]:
            # ``bool`` is an int subclass — reject so a stray flag isn't
            # treated as a 1-token occupancy.
            if isinstance(value, bool) or not isinstance(value, int):
                return None
            return value if value > 0 else None

        def _first_field(src: Dict[str, Any], *names: str) -> Optional[int]:
            for name in names:
                got = _pos_int(src.get(name))
                if got is not None:
                    return got
            return None

        # The most recent request's input tokens are the live thread size
        # fed to the model; fall back to that request's total tokens.
        used = _first_field(
            last, "inputTokens", "input_tokens", "totalTokens", "total_tokens"
        )
        if used is None:
            return None
        window = _first_field(
            token_usage, "modelContextWindow", "model_context_window"
        )
        self._thread_usage_map()[session_id] = {
            "used_tokens": used,
            "window_tokens": window,
        }
        return used

    def _thread_usage_map(self) -> Dict[str, Dict[str, Optional[int]]]:
        """Lazy-safe accessor for the per-session occupancy cache.

        ``__init__`` always creates ``_last_thread_usage``, but several of
        the callers below run from error-recovery paths (idle-timeout / retry
        thread teardown). If the attribute were ever absent there, raising a
        fresh ``AttributeError`` would mask the real transport error being
        recovered from — so resolve it defensively and create on demand.
        """
        m = getattr(self, "_last_thread_usage", None)
        if m is None:
            m = {}
            self._last_thread_usage = m
        return m

    def _forget_thread_usage(self, session_id: Optional[str]) -> None:
        """Drop the cached occupancy snapshot for a session.

        Call whenever the underlying codex thread is invalidated or
        recreated (fingerprint mismatch, fresh ``thread/start``, idle-timeout
        recovery). The new server-side thread is empty, so the prior snapshot
        is stale — otherwise ``/context-status`` would keep reporting a dead
        thread's high occupancy until the next ``thread/tokenUsage/updated``
        arrives (#1844, codex review round 2).
        """
        if session_id:
            self._thread_usage_map().pop(session_id, None)

    def _drop_session_thread(self, session_id: Optional[str]) -> bool:
        """Drop a session's cached codex thread and its occupancy.

        The adapter drops a thread for its own reasons (a changed thread
        configuration, a poisoned or unsubmitted turn). That is not a
        compaction: the next thread is seeded from the same history, so the
        session's seed record keeps its reseed marker, forced compaction and
        recorded plan (#4800). Returns True if a thread was cached.
        """
        if not session_id:
            return False
        thread = self._session_threads.pop(session_id, None)
        if thread is not None:
            self._thread_models.pop(thread[0], None)
        self._forget_thread_usage(session_id)
        self._seeds.thread_dropped(session_id)
        return thread is not None

    def reset_thread(
        self, session_id: Optional[str], *, reseeded_estimate: Optional[int] = None,
    ) -> bool:
        """Drop the cached codex thread (and its occupancy) for a session so
        the NEXT turn starts a fresh ``thread/start``.

        Combined with ``_build_turn_input(fresh_thread=True)`` — which resends
        the full "Conversation so far" history — this re-seeds the server-side
        thread from Kestrel's CURRENT conversation history. When the caller
        has just compacted that history (durably, via
        ``ContextManager.compact_session``), the freshly-seeded thread carries
        the compacted view instead of codex's accumulated full thread. This is
        the keystone of Kestrel-owned compaction on openai:plan (#1844 Stage
        2): Kestrel decides WHEN to compact and WHAT survives, rather than
        codex auto-compacting opaquely server-side.

        ``reseeded_estimate`` marks a reset without compaction (#4800): the
        pre-turn check estimated the fresh seed at that many tokens and reset
        the thread alone. Without it the reset follows a compaction, which
        clears the session's seed record. Returns True if a thread was
        actually cached for the session.
        """
        dropped = self._drop_session_thread(session_id)
        self._seeds.reset(session_id, reseeded_estimate=reseeded_estimate)
        return dropped

    def get_thread_occupancy(
        self, session_id: Optional[str],
    ) -> Optional[Dict[str, Any]]:
        """Return codex's last-known TRUE thread occupancy for a session,
        or ``None`` when unknown. Surfaced by ``/context-status`` so a low
        per-turn payload can't masquerade as a low context (#1844)."""
        if not session_id:
            return None
        snap = self._thread_usage_map().get(session_id)
        if not snap:
            return None
        used = snap.get("used_tokens")
        window = snap.get("window_tokens")
        pct: Optional[float] = None
        if isinstance(used, int) and isinstance(window, int) and window > 0:
            pct = round((used / window) * 100.0, 1)
        return {
            "used_tokens": used,
            "window_tokens": window,
            "occupancy_percent": pct,
        }

    def note_history_plan(
        self, session_id: Optional[str], plan: Any, *, served: bool = False,
    ) -> None:
        """Hold the history plan of the turn about to be sent (#4800).

        ``plan`` is the turn's ``ContextResult.history_plan`` (None when the
        planner recorded none). Once Codex accepts the turn it is recorded
        with the thread the turn reached, for the next pre-turn check. With
        ``served`` it is that plan as the attempt being prepared renders it,
        and replaces the turn's plan until Codex accepts the turn.
        """
        self._seeds.note_plan(session_id, plan, served=served)

    def thread_seed_state(self, session_id: str) -> CodexSeedState:
        """How the session's current thread was seeded (#4800)."""
        cached = self._session_threads.get(session_id)
        return self._seeds.state(session_id, cached[0] if cached else None)

    def _fresh_thread_counts(
        self, selected_model: Optional[str], instructions: Optional[str],
        dynamic_tools: Optional[List[Dict[str, Any]]], turn_input: Any,
        developer: Optional[str],
    ) -> Dict[str, Optional[int]]:
        """Kestrel's counts of a fresh thread's first request (#4800).

        ``first_input_tokens`` is the turn text, which the measured fixed cost
        subtracts from the request's input tokens; ``instructions_tools_tokens``
        is the rest of the counted request, the thread's instructions and tool
        schemas, which the default fixed cost adds to the Codex base. They
        split one count of the request, so the measured and the default fixed
        cost cover the same parts of it (rv-4800-3 item 3). Both are None when
        no live model names the counter.
        """
        if not selected_model:
            return {"instructions_tools_tokens": None, "first_input_tokens": None}
        from kestrel_sovereign.agent.context_builder import _count_tool_schema_tokens
        from kestrel_sovereign.agent.token_counter import get_token_counter

        counter = get_token_counter(f"openai:plan/{selected_model}")
        request = counter.count_rendered_messages(
            self._turn_budget_messages(instructions, turn_input, developer))
        first_input = counter.count_rendered_messages(
            self._turn_budget_messages(None, turn_input, developer))
        return {
            "instructions_tools_tokens": (
                request - first_input + _count_tool_schema_tokens(counter, dynamic_tools)),
            "first_input_tokens": first_input,
        }

    # Notification methods (codex sends these on the wire after a turn
    # advances; ``method`` is the JSON-RPC method name). Only the first
    # is the canonical per-turn ceiling, but accept either of the
    # historical snake_case spellings in case codex versions differ.
    _DISCOVERED_CAP_EVENT_METHODS = frozenset({
        "thread/tokenUsage/updated",
        "thread/token_usage/updated",
    })

    def _record_discovered_route_cap_from_event(
        self,
        params: Optional[Dict[str, Any]],
    ) -> None:
        """Capture the per-turn ceiling codex reports on the wire.

        Codex's ``thread/tokenUsage/updated`` notification carries
        ``tokenUsage.modelContextWindow`` — the per-session, per-plan
        ceiling the upstream actually enforces for the current
        thread. Verified on a live ChatGPT-Pro session 2026-06-03
        (#1518). The event fires AFTER each turn's final answer is
        emitted but before ``turn/completed``, so the captured value
        applies starting at the NEXT turn (the catalog's discovered
        layer then wins precedence per #1517).

        Best-effort: missing fields / unparseable values silently
        degrade to "no discovery this turn" (operator's env override
        and the static config layers still apply via the normal
        precedence chain). Catalog write failures are logged at debug
        and dropped — the recorder cannot crash the turn pipeline.
        """
        if not isinstance(params, dict):
            return
        token_usage = params.get("tokenUsage") or params.get("token_usage")
        if not isinstance(token_usage, dict):
            return
        for field in ("modelContextWindow", "model_context_window"):
            value = token_usage.get(field)
            if isinstance(value, bool):
                # ``True`` is an int subclass; reject so a stray flag
                # doesn't get treated as a 1-token cap.
                continue
            if isinstance(value, int) and value > 0:
                self._fold_discovered_cap(value, source=f"tokenUsage.{field}")
                return

    def _fold_discovered_cap(self, cap: int, *, source: str) -> None:
        """Push a discovered cap into the catalog. Shared sink for the
        thread/start path and the event path so they stay symmetric in
        catalog state, logging, and error handling."""
        try:
            from .model_catalog import get_catalog_service
            catalog = get_catalog_service()
        except Exception as e:
            logger.debug(
                "discovered route cap %d from %s but catalog service "
                "unavailable (%s); not recording",
                cap, source, e,
            )
            return
        try:
            # Compare against the DISCOVERED layer specifically, not the
            # merged precedence value. ``get_route_context_cap`` returns
            # the env override when one's set, which would never equal
            # the codex-reported value and so would defeat the anti-flood
            # guard (codex round 2 P3 on #1518).
            previous = getattr(catalog, "_discovered_route_context_caps", {}).get(
                self._DISCOVERED_CAP_ROUTE_KEY
            )
            catalog.set_discovered_route_context_cap(
                self._DISCOVERED_CAP_ROUTE_KEY, cap,
            )
            if previous != cap:
                logger.info(
                    "codex %s: route cap for %s now %d (was %s)",
                    source, self._DISCOVERED_CAP_ROUTE_KEY, cap, previous,
                )
        except Exception as e:
            logger.debug(
                "failed to record discovered route cap %d on %s from %s: %s",
                cap, self._DISCOVERED_CAP_ROUTE_KEY, source, e,
            )

    def _make_tool_call_handler(
        self, executor: ToolExecutor, thread_id: str,
        allowed_tools: frozenset,
        executed_log: Optional[List[Dict[str, Any]]] = None,
        tool_aliases: Optional[Dict[str, str]] = None,
        active_handlers: Optional[set[asyncio.Task[Any]]] = None,
        terminal_errors: Optional[list[BaseException]] = None,
    ) -> Callable[[Dict[str, Any]], Awaitable[Dict[str, Any]]]:
        """Wrap ``executor`` into an app-server ``item/tool/call``
        handler scoped to this turn's thread.

        Defenses:

        * ``threadId`` mismatch → reject (server-request handlers are
          keyed by method+thread; a stray callback for another turn
          must not execute against the wrong session).
        * ``tool`` name not in ``allowed_tools`` → reject. The advertised
          dynamic-tool set for this turn is the only thing the executor
          should run; a hallucinated/malformed tool name could otherwise
          resolve through the orchestrator's full registry, bypassing
          per-turn restrictions (denied-tool stripping, capability
          gating).

        ``tool_aliases`` (optional): ``{advertised_name: real_name}`` for
        tools whose real name was aliased out of a codex-reserved prefix
        (``mcp__`` → ``mcptool__``, #2008). codex calls the alias; we
        restore the real name *after* the allow-set check (which is keyed
        on advertised names) and dispatch + log under the real name so
        ``execute_named_tool`` resolves the actual MCP tool.

        ``executed_log`` (optional): each successful execution appends
        ``{id, name, arguments, result}`` so callers can surface the
        same chat-history breadcrumbs the orchestrator-dispatched path
        produces. ``id`` is the app-server's own ``callId`` so audit
        trails align with codex-side ids.
        """

        async def _handle(params: Dict[str, Any]) -> Dict[str, Any]:
            if params.get("threadId") != thread_id:
                return {
                    "contentItems": [{
                        "type": "inputText",
                        "text": "tool call belonged to a different turn",
                    }],
                    "success": False,
                }
            name = params.get("tool") or params.get("name") or ""
            if name not in allowed_tools:
                logger.warning(
                    "codex requested tool %r not in advertised set %s; "
                    "refusing dispatch", name, sorted(allowed_tools),
                )
                return {
                    "contentItems": [{
                        "type": "inputText",
                        "text": (
                            f"tool {name!r} not advertised for this turn"
                        ),
                    }],
                    "success": False,
                }
            # codex advertised (and therefore calls) the alias for any
            # reserved-prefix tool; restore the real name now — after the
            # allow-set check, which is keyed on advertised names — so
            # dispatch, breadcrumbs, and failure messages all use the
            # tool's true ``mcp__...`` name (#2008).
            if tool_aliases:
                name = tool_aliases.get(name, name)
            raw_arguments = params.get("arguments")
            args = decode_tool_arguments({} if raw_arguments is None else raw_arguments)
            call_id = params.get("callId") or params.get("id") or ""
            # The executor returns (effective_args, result) — effective
            # args are what actually ran after PRE_TOOL_USE hooks, so
            # the breadcrumb reflects the redacted/rewritten payload,
            # not the model's pre-hook arguments.
            effective_args: Dict[str, Any] = (
                args
            )
            try:
                ret = await executor(name, args)
            except Exception as e:
                from kestrel_sovereign.execution_custody import (
                    is_tool_execution_terminal_error,
                )
                if is_tool_execution_terminal_error(e):
                    raise
                logger.warning("tool_executor(%s) raised: %s", name, exception_log_summary(e))
                err_result = {"success": False, "error": f"{e}"}
                # Failed inline tool calls must remain observable —
                # mirrors the orchestrator-dispatched path, which
                # records error results in tool_results/tool_events.
                if executed_log is not None:
                    executed_log.append({
                        "id": call_id, "name": name,
                        "arguments": effective_args,
                        "result": err_result,
                    })
                # Same classifier-rewrite the success-shaped failure
                # path uses, so a raised-exception tool error never
                # bypasses the honesty contract (#1563).
                rendered = classify_and_render_failure(
                    f"tool {name!r} raised: {e}",
                    tool_name=name,
                    recent_decisions=await self._recent_security_decisions(),
                )
                return {
                    "contentItems": [{
                        "type": "inputText",
                        "text": rendered,
                    }],
                    "success": False,
                }
            # Real orchestrator-side executor returns (effective_args,
            # result). Permissive: simpler tools/tests may return just
            # the result — in which case effective_args == args.
            if (
                isinstance(ret, tuple) and len(ret) == 2
                and isinstance(ret[0], dict)
            ):
                effective_args, result = ret
            else:
                result = ret
            if executed_log is not None:
                executed_entry: Dict[str, Any] = {
                    "id": call_id, "name": name,
                    "arguments": effective_args,
                    "result": result,
                }
                # The dispatch row this call is recorded under, so the
                # calls a feature subagent made inside it can name it (#3778).
                from .adapter import inline_tool_dispatch_id

                dispatch_id = inline_tool_dispatch_id(ret)
                if dispatch_id is not None:
                    executed_entry["dispatch_id"] = dispatch_id
                executed_log.append(executed_entry)
            # Pass tool/feature scope + audit slice so the classifier
            # has the right evidence to classify a failure against
            # (#1563). For success results these are unused. The
            # failure-detection here must mirror _result_to_codex_response
            # so a ToolResult.failed / PARTIAL handler path still gets
            # the audit (codex P1 round 2 — the previous dict-only check
            # missed the ToolResult path entirely).
            is_failure = False
            if _is_toolresult(result):
                status = str(getattr(result, "status", "")).lower()
                is_failure = "error" in status or "partial" in status
            elif isinstance(result, dict):
                # Prefer the flat ToolResult ``status`` (unified shape #F025)
                # over ``success`` — a serialized error/partial envelope may
                # reach here before ``success`` is derived, and gating the audit
                # slice on ``success`` alone would misclassify an audited
                # user-denial as a sandbox/policy block (codex P2). Strict
                # discriminator so a legacy ``status`` domain field isn't
                # misread as an envelope.
                if _is_flat_toolresult(result):
                    is_failure = result.get("status") in ("error", "partial")
                else:
                    is_failure = not bool(result.get("success", True))
            return _result_to_codex_response(
                result,
                tool_name=name,
                recent_decisions=(
                    await self._recent_security_decisions()
                    if is_failure and not isinstance(result, _HostToolFailure)
                    else None
                ),
            )

        terminal_error: BaseException | None = None

        def reply_delivery_failed(error):
            nonlocal terminal_error
            from kestrel_sovereign.execution_custody import execution_observation_error
            terminal_error = execution_observation_error(terminal_error, error)
            if terminal_errors is not None:
                terminal_errors.append(terminal_error)
            return terminal_error

        async def handler(params: Dict[str, Any]) -> Dict[str, Any]:
            nonlocal terminal_error
            task = asyncio.current_task()
            if active_handlers is not None and task is not None:
                active_handlers.add(task)
            try:
                if terminal_error is not None:
                    raise terminal_error
                return await _handle(params)
            except BaseException as error:
                from kestrel_sovereign.execution_custody import (
                    is_tool_execution_terminal_error,
                )
                if is_tool_execution_terminal_error(error):
                    terminal_error = error
                    # Reader dispatch deliberately turns this into a protocol
                    # error reply and a normal task return. The turn owner
                    # therefore needs evidence independent of its event sink.
                    if terminal_errors is not None:
                        terminal_errors.append(error)
                raise
            finally:
                if active_handlers is not None and task is not None:
                    active_handlers.discard(task)

        # CodexAppServerClient reads this marker synchronously when it creates
        # the reader-owned dispatch task. The coroutine-level add above remains
        # useful for compatible test/client doubles, but it is too late to
        # close the create_task-before-first-timeslice Stop race by itself.
        if active_handlers is not None:
            setattr(handler, "_codex_active_tasks", active_handlers)
        handler._codex_reply_delivery_failed = reply_delivery_failed
        return handler

    def _make_codex_approval_handler(
        self, agent: Any, kind: str,
    ) -> Callable[[Dict[str, Any]], Awaitable[Dict[str, Any]]]:
        """Legacy policy evaluator; runtime registration is forbidden.

        Kept temporarily as a private compatibility seam for the historical
        policy regression suite. ``_ensure_codex_approval_bridge`` registers
        :meth:`_make_codex_native_decline_handler`, never this handler.

        Previously this bridged codex's sandbox-approval RPCs through Kestrel's
        :class:`ApprovalQueue` (#1575).

        ``kind`` is ``"commandExecution"`` or ``"fileChange"``. The
        returned handler is registered globally on the app-server
        (codex's approval params don't carry ``threadId`` the way
        ``item/tool/call`` does); concurrent same-adapter turns share
        it, which is correct because they share the attached agent.

        Two gates fire in order:

        1. **Kestrel policy gate.** ``BinaryPolicy`` for commandExecution
           (binary not allow-listed → hard DENY); ``PathPolicy`` for
           fileChange (path on deny-list → hard DENY). Without this,
           auto-mode would auto-approve through the queue and codex
           could run any binary or write any path. Codex review #1575
           round 1 P1.
        2. **ApprovalQueue.** Keyed as ``feature_name="codex_native"``,
           ``tool_name=kind``. The security feature registers these as
           ``ALWAYS_ASK`` by default so global auto-mode does not silently
           approve destructive native sandbox requests; operator DENY in
           the permission store hard-stops it; every decision is audited.

        Reply shape mirrors codex's
        ``CommandExecutionApprovalDecision`` /
        ``FileChangeApprovalDecision`` enums (verified against the
        codex binary's serde labels): ``accept`` /
        ``acceptForSession`` / ``decline`` / ``abort``. ANY approval
        maps to ``accept`` (single-RPC scope is safe; the queue's
        permission store handles "always" scope on the Kestrel side).

        Failure modes are all conservative: missing SecurityFeature,
        missing ApprovalQueue, exception → ``decline``.
        """

        request_method = f"item/{kind}/requestApproval"

        async def handler(params: Dict[str, Any]) -> Dict[str, Any]:
            tool_summary = self._summarize_approval_tool(kind, params or {})
            try:
                from kestrel_sovereign.features.computer_use.policy import (
                    Decision,
                )
                # Gate 1: Kestrel policy. Three outcomes (#1694):
                #   DENY              → record + decline (no queue)
                #   ALLOW             → record + accept (no queue)
                #   REQUIRE_APPROVAL  → fall through to queue (Gate 2)
                policy_dec, policy_reason = self._codex_policy_precheck(
                    agent, kind, params or {},
                )
                if policy_dec is Decision.DENY:
                    logger.info(
                        "codex_approval_bridge(%s): policy DENY (%s) — "
                        "declining", kind, policy_reason,
                    )
                    await self._record_codex_decline(
                        agent, request_method, tool_summary,
                        f"policy_deny:{policy_reason}",
                    )
                    return {"decision": "decline"}
                if policy_dec is Decision.ALLOW:
                    logger.info(
                        "codex_approval_bridge(%s): policy ALLOW (%s) — "
                        "auto-accepting (pre-approved binary)",
                        kind, policy_reason,
                    )
                    # Record the auto-approve event so the operational
                    # state block + audit surface show that codex
                    # asked, kestrel pre-approved, and the queue was
                    # bypassed. ``policy_allow`` reason distinguishes
                    # it from a queue-approved or a default-decline.
                    await self._record_codex_decline(
                        agent, request_method, tool_summary,
                        f"policy_allow:{policy_reason}",
                        status="auto_approved",
                    )
                    return {"decision": "accept"}

                # Gate 2: ApprovalQueue routing.
                features = getattr(agent, "features", {}) or {}
                if isinstance(features, dict):
                    security = features.get("SecurityFeature")
                else:
                    security = next(
                        (f for f in features
                         if type(f).__name__ == "SecurityFeature"),
                        None,
                    )
                queue = (
                    getattr(security, "approval_queue", None)
                    if security is not None
                    else None
                )
                if queue is None:
                    await self._record_codex_decline(
                        agent, request_method, tool_summary,
                        "no_approval_queue",
                    )
                    return {"decision": "decline"}
                # Bound the wait so a turn can't hang forever if no
                # operator is at the wheel. 120s is below codex's
                # 300s turn watchdog
                # (reference_codex_app_server_idle_timeout) — long
                # enough for a human to decide, short enough that a
                # runaway prompt times out cleanly.
                approved, _scope = await queue.request_approval(
                    feature_name="codex_native",
                    tool_name=kind,
                    tool_args=params or {},
                    timeout=120.0,
                )
                if not approved:
                    await self._record_codex_decline(
                        agent, request_method, tool_summary,
                        "queue_denied",
                    )
                return {"decision": "accept" if approved else "decline"}
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "codex_approval_bridge(%s) failed: %s — declining",
                    kind, exc,
                )
                await self._record_codex_decline(
                    agent, request_method, tool_summary,
                    f"exception:{type(exc).__name__}",
                )
                return {"decision": "decline"}

        return handler

    @staticmethod
    def _summarize_approval_tool(kind: str, params: Dict[str, Any]) -> str:
        """Extract a short human-readable tool descriptor from codex's
        approval RPC params, for the decline event's ``tool`` field.

        commandExecution → the command string (first match).
        fileChange → the affected paths joined.
        Falls back to ``kind`` if nothing else is extractable.
        """
        try:
            if kind == "commandExecution":
                cmd = params.get("command")
                if isinstance(cmd, str) and cmd:
                    return cmd
                actions = params.get("commandActions") or []
                for act in actions:
                    if isinstance(act, dict):
                        argv = act.get("argv") or act.get("command")
                        if argv:
                            if isinstance(argv, list):
                                return " ".join(str(a) for a in argv)
                            return str(argv)
            elif kind == "fileChange":
                changes = (
                    params.get("fileChanges")
                    or params.get("changes")
                    or params.get("files")
                    or []
                )
                paths = []
                for ch in changes:
                    if isinstance(ch, dict):
                        p = ch.get("path") or ch.get("absolutePath")
                        if p:
                            paths.append(str(p))
                if paths:
                    return ", ".join(paths)
        except Exception:  # noqa: BLE001 - best effort
            pass
        return kind

    @staticmethod
    async def _record_codex_decline(
        agent: Any,
        request: str,
        tool: str,
        reason: str,
        *,
        status: str = "declined",
    ) -> None:
        """Best-effort event write. Never raises — the codex turn must
        not break on an audit-store failure.

        ``status`` defaults to ``"declined"`` (the original use). The
        bridge passes ``"auto_approved"`` when policy ALLOW short-
        circuits a queue request (#1694). The operational-state block
        intentionally filters to ``status="declined"`` only — its job
        is to surface what BLOCKED a turn, not what we did for the
        agent. The auto-approved rows live in this typed event log
        purely for after-the-fact audit (DID-scoped) and don't show
        up in the next-turn operational summary."""
        try:
            from kestrel_sovereign.features.storage_access import (
                resolve_feature_database,
            )
            db = resolve_feature_database(agent)
            if db is None:
                return
            from kestrel_sovereign.llm.codex_decline_events import (
                ensure_codex_decline_events_table,
                record_decline,
            )
            await ensure_codex_decline_events_table(db)
            agent_id = (
                getattr(agent, "did", None)
                or getattr(agent, "_agent_name", None)
                or "anonymous"
            )
            await record_decline(
                db,
                agent_id=str(agent_id),
                request=request,
                tool=tool,
                reason=reason,
                status=status,
            )
        except Exception as exc:  # noqa: BLE001
            logger.debug(
                "codex_decline_events: record failed (%s) — %s",
                reason, exc,
            )

    @staticmethod
    def _codex_policy_precheck(
        agent: Any, kind: str, params: Dict[str, Any],
    ) -> Tuple["Decision", str]:
        """Run BinaryPolicy/PathPolicy against an inbound codex
        approval request.

        Returns ``(Decision, reason)``:

        - ``(DENY, reason)`` — safety/policy refuse. Bridge declines
          without queueing.
        - ``(ALLOW, reason)`` — allow-listed binary (#1694). Bridge
          short-circuits to ``accept`` without queueing — the operator
          has pre-approved this binary via ``auto_approved_binaries``.
        - ``(REQUIRE_APPROVAL, reason)`` — no allow-list match, no
          policy deny. Bridge falls through to the ApprovalQueue.

        Fail-closed: any failure to evaluate (missing feature, missing
        policy attribute, malformed payload, parse error) returns
        ``(DENY, "<reason>")`` rather than passing through. The policy
        gate is the *anti-auto-mode-blanket* shield; if the gate itself
        is unhealthy, the safe default is decline.
        """
        try:
            from kestrel_sovereign.features.computer_use.policy import (
                Decision,
                evaluate_argv_paths,
            )
        except Exception:  # noqa: BLE001 - import path failure → fail closed
            return (Decision.DENY, "policy_module_import_failed")  # type: ignore[name-defined]
        try:
            cu = None
            features = getattr(agent, "features", {}) or {}
            if isinstance(features, dict):
                cu = features.get("ComputerUseFeature")
            else:
                cu = next(
                    (f for f in features
                     if type(f).__name__ == "ComputerUseFeature"),
                    None,
                )
            if cu is None:
                # Fail closed (codex review #1575 round 2 P1): an agent
                # without ComputerUseFeature has no policy gate to
                # evaluate, so blanket auto-mode approval would let
                # codex run any command / write any path. Decline
                # rather than pass through to the queue.
                return (Decision.DENY, "no_computer_use_feature")
            if kind == "commandExecution":
                policy = getattr(cu, "_binary_policy", None)
                if policy is None:
                    return (Decision.DENY, "no_binary_policy")
                # F137: BinaryPolicy only vets ``argv[0]``. The native
                # codex command surface is a second production path (the
                # first is ``ComputerUseFeature.shell()``); without a
                # PathPolicy pass here an auto-approved reader such as
                # ``cat``/``rg`` would read a ``deny_paths`` file with no
                # approval through the bridge. Fail closed if the path
                # gate is absent — the fileChange branch already does the
                # same, and initialization builds both policies together.
                path_policy = getattr(cu, "_path_policy", None)
                if path_policy is None:
                    return (Decision.DENY, "no_path_policy")
                # Resolve relative argv tokens the way codex would run
                # them: request cwd → KESTREL_CODEX_CWD → process cwd
                # (same fallback the fileChange branch uses below).
                cmd_cwd = Path(
                    params.get("cwd")
                    or os.environ.get("KESTREL_CODEX_CWD")
                    or str(Path.cwd())
                )
                # Codex's params shape evolved: legacy carried a flat
                # ``command`` string; newer
                # ``CommandExecutionRequestApprovalParams`` carries
                # ``commandActions`` (parsed argv variants). Accept
                # both. Fail closed if NEITHER is present (codex
                # review #1575 round 3 P1): with no command to
                # evaluate, the policy gate is effectively absent and
                # auto-mode would blanket-approve.
                argv_lists: List[Any] = []
                actions = params.get("commandActions") or []
                # Strict per-entry validation (codex review #1575
                # round 5 P1): any malformed entry in the array fails
                # closed. Silent-skipping a bad entry while a sibling
                # passes would let auto-mode approve the whole request.
                for act in actions or []:
                    if not isinstance(act, dict):
                        return (
                            Decision.DENY,
                            f"malformed_command_action:{type(act).__name__}",
                        )
                    argv = act.get("argv") or act.get("command")
                    if not argv:
                        return (Decision.DENY, "command_action_missing_argv")
                    argv_lists.append(argv)
                cmd = params.get("command")
                if cmd:
                    argv_lists.append(cmd)
                if not argv_lists:
                    return (Decision.DENY, "no_command_in_params")
                # Evaluate every argv entry. Aggregate to the strictest
                # outcome across the batch (#1694):
                #   - ANY DENY → DENY (deny-wins)
                #   - else ANY REQUIRE_APPROVAL → REQUIRE_APPROVAL
                #     (mixed batches go through the queue)
                #   - else all ALLOW → ALLOW (auto-approve)
                # The compound-command guard lives inside
                # ``BinaryPolicy.evaluate`` itself (codex review P1):
                # passing a raw flat ``command`` string downgrades
                # ALLOW → REQUIRE_APPROVAL when the body contains an
                # unquoted shell control char. Parsed
                # ``commandActions[].argv`` entries are trusted.
                aggregate = Decision.ALLOW
                aggregate_reason = "allow"
                for argv in argv_lists:
                    # Per-argv fail-closed (codex review #1575 round
                    # 4 P1): an unparseable shell string would
                    # otherwise raise out of BinaryPolicy.evaluate and
                    # the outer except would swallow → pass through to
                    # the queue auto-approve. Decline instead.
                    try:
                        result = policy.evaluate(argv)
                    except Exception as eval_exc:  # noqa: BLE001
                        logger.warning(
                            "codex_policy_precheck commandExecution: "
                            "BinaryPolicy.evaluate(%r) raised %s — "
                            "declining (fail closed)",
                            argv, eval_exc,
                        )
                        return (
                            Decision.DENY, f"binary_eval_failed:{argv!r}",
                        )
                    rdec = getattr(result, "decision", None)
                    rrule = getattr(result, "rule", "") or ""
                    if rdec is Decision.DENY:
                        return (Decision.DENY, f"binary:{rrule or argv}")
                    if rdec is Decision.REQUIRE_APPROVAL:
                        aggregate = Decision.REQUIRE_APPROVAL
                        aggregate_reason = rrule or f"no_match:{argv}"
                    # ALLOW: leave aggregate as-is (only downgrades to
                    # REQUIRE_APPROVAL if a later entry isn't allow-listed).
                    # F137: BinaryPolicy stopped at ``argv[0]``. Vet the
                    # argument paths too so an auto-approved reader can't
                    # slip a ``deny_paths`` file (hard DENY) — and can't
                    # bypass the queue for an existing, non-allow-listed
                    # path (downgrade ALLOW → REQUIRE_APPROVAL). Per-argv
                    # fail-closed to match the binary eval above.
                    try:
                        argv_path = evaluate_argv_paths(
                            argv, path_policy, cwd=cmd_cwd
                        )
                    except Exception as path_exc:  # noqa: BLE001
                        logger.warning(
                            "codex_policy_precheck commandExecution: "
                            "evaluate_argv_paths(%r) raised %s — "
                            "declining (fail closed)",
                            argv, path_exc,
                        )
                        return (
                            Decision.DENY, f"path_eval_failed:{argv!r}",
                        )
                    if argv_path.decision is Decision.DENY:
                        return (
                            Decision.DENY,
                            f"path:{argv_path.rule}:{argv_path.path}",
                        )
                    if argv_path.decision is Decision.REQUIRE_APPROVAL:
                        aggregate = Decision.REQUIRE_APPROVAL
                        aggregate_reason = f"path:{argv_path.rule}"
                return (aggregate, aggregate_reason)
            elif kind == "fileChange":
                policy = getattr(cu, "_path_policy", None)
                if policy is None:
                    return (Decision.DENY, "no_path_policy")
                # Newer shape: ``fileChanges`` list with ``path`` per entry.
                # Legacy/alt: ``changes`` or ``files``.
                changes = (
                    params.get("fileChanges")
                    or params.get("changes")
                    or params.get("files")
                    or []
                )
                # Resolve cwd-relative paths before evaluating (codex
                # review #1575 round 2 P1): a deny-list of absolute
                # paths would miss ``foo/bar.txt`` even when the
                # resolved absolute is under a deny prefix. Prefer
                # params.cwd → KESTREL_CODEX_CWD → process cwd.
                cwd_str = (
                    params.get("cwd")
                    or os.environ.get("KESTREL_CODEX_CWD")
                    or str(Path.cwd())
                )
                cwd = Path(cwd_str)
                # Fail closed if no changes were sent (codex review
                # #1575 round 3 P1): an empty/malformed payload would
                # otherwise pass through to the queue and auto-mode
                # would blanket-approve.
                if not changes:
                    return (Decision.DENY, "no_changes_in_params")
                # Strict per-entry validation (codex review #1575
                # round 5 P1): a non-dict entry or a dict missing
                # ``path`` / ``absolutePath`` must decline. Silently
                # skipping while a sibling passes would let auto-mode
                # approve the whole request.
                for change in changes or []:
                    if not isinstance(change, dict):
                        return (
                            Decision.DENY,
                            f"malformed_change:{type(change).__name__}",
                        )
                    path_str = change.get("path") or change.get("absolutePath")
                    if not path_str:
                        return (Decision.DENY, "change_missing_path")
                evaluated_any = False
                for change in changes or []:
                    path_str = change.get("path") or change.get("absolutePath")
                    evaluated_any = True
                    p = Path(path_str).expanduser()
                    if not p.is_absolute():
                        p = (cwd / p)
                    # Lexical absolute — avoids FileNotFoundError on
                    # resolve(strict=True) for files codex is about to
                    # CREATE. Symlink-escape protection lives in the
                    # PathPolicy's allow/deny lists themselves.
                    try:
                        p = Path(os.path.normpath(str(p)))
                    except Exception:  # noqa: BLE001
                        pass
                    try:
                        result = policy.evaluate(p, write=True)
                    except Exception as eval_exc:  # noqa: BLE001
                        # Same per-path fail-closed as commandExecution
                        # (codex review #1575 round 4 P1).
                        logger.warning(
                            "codex_policy_precheck fileChange: "
                            "PathPolicy.evaluate(%s) raised %s — "
                            "declining (fail closed)",
                            p, eval_exc,
                        )
                        return (Decision.DENY, f"path_eval_failed:{p}")
                    if getattr(result, "decision", None) is Decision.DENY:
                        return (Decision.DENY, f"path:{p}")
                if not evaluated_any:
                    return (Decision.DENY, "no_evaluable_path_in_params")
                # Path writes that passed deny but are not on the
                # allow-list (or are allow-listed writes) all carry
                # REQUIRE_APPROVAL today — PathPolicy is intentionally
                # not changing in #1694, so we fall through to the
                # ApprovalQueue (no fileChange auto-approve short-circuit).
                return (Decision.REQUIRE_APPROVAL, "fileChange_passed_policy")
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "codex_policy_precheck(%s) failed unexpectedly: %s — "
                "declining (fail closed)", kind, exc,
            )
            return (Decision.DENY, f"precheck_exception:{type(exc).__name__}")
        # Unknown kind — be conservative.
        return (Decision.DENY, f"unknown_kind:{kind}")

    async def _iter_with_overflow_hint(
        self,
        app: Any,
        sink: "asyncio.Queue[dict]",
        est_payload_tokens: int,
        thread_id: Optional[str] = None,
        cancel_token: Optional[CancelToken] = None,
    ) -> AsyncIterator[dict]:
        """Stream turn events; rewrite the idle-timeout error with a
        route-cap hint so the operator can act on it.

        The app-server raises ``CodexAppServerError("codex turn idle
        for Ns with no completion")`` when ChatGPT-subscription
        (openai:plan) accepts a turn whose payload exceeds the
        per-turn cap — codex's upstream websocket opens, no events
        come back, our 300s idle watchdog fires. The base message
        doesn't tell the operator *why*, which makes #1395 the kind
        of bug you only diagnose by re-reading the transport doc.
        Here we attach the route, the est payload size, and the env
        knob so the operator can raise the cap or shorten the turn.
        """
        try:
            async with owned_execution_stream(self, app.iter_turn_events(
                sink, thread_id=thread_id, cancel_token=cancel_token
            )) as _owned_forwarder_2646:
                async for ev in _owned_forwarder_2646:
                    yield ev
        except CodexAppServerError as e:
            msg = str(e)
            if "idle for" in msg and "no completion" in msg:
                from .model_catalog import get_catalog_service
                try:
                    # ``get_route_context_cap`` — caps moved to
                    # ``[route_context_caps]`` in PR #1396 round-3;
                    # ``get_context_limit`` would always report
                    # ``unset`` for the operator (codex round-4 P3).
                    cap = get_catalog_service().get_route_context_cap(
                        "openai:plan"
                    )
                except Exception:
                    cap = None
                # Branch the hint by payload vs cap (#1410). When the
                # payload is *under* the cap, "compact or raise the
                # cap" is wrong advice — the failure is an upstream
                # codex/ChatGPT-Plus stall, not a payload-too-big
                # rejection. iter_turn_events has already appended
                # stderr + codex-rs log tails to ``msg``; the operator
                # sees the actual root cause without being misdirected
                # toward compaction that can't help.
                exceeds_cap = (
                    isinstance(cap, int) and est_payload_tokens > cap
                )
                if exceeds_cap:
                    hint = (
                        f"openai:plan (codex app-server) — est turn "
                        f"payload ~{est_payload_tokens} tokens EXCEEDS "
                        f"the openai:plan per-turn cap ({cap}). "
                        "ChatGPT-Plus has a per-turn payload limit "
                        "below the model's context window — when the "
                        "payload exceeds it, codex opens the upstream "
                        "websocket but never returns response.completed. "
                        "Either compact this session's history "
                        "(kestrel context compact) or raise the cap "
                        "via KESTREL_OPENAI_PLAN_CONTEXT_CAP."
                    )
                else:
                    cap_str = f"{cap}" if isinstance(cap, int) else "unset"
                    hint = (
                        f"openai:plan (codex app-server) — est turn "
                        f"payload ~{est_payload_tokens} tokens is "
                        f"within the per-turn cap ({cap_str}); this "
                        "is a transient upstream codex / ChatGPT-Plus "
                        "stall, not a payload-cap problem. Retry once; "
                        "if persistent, switch to a non-plan route "
                        "(openai:api) or check server logs for the "
                        "codex stderr / codex-rs log tail (kept out "
                        "of this message to avoid cross-session leaks)."
                    )
                # The original ``e`` is a ``CodexAppServerTransportError``
                # (idle timeout from ``iter_turn_events``). Preserve the
                # transport classification so streaming.py's harness-owned
                # check still recognizes it after the hint rewrite. See
                # #1429.
                rewritten = CodexAppServerTransportError(f"{msg} — {hint}")
                # Surface the cap-vs-payload determination as an
                # attribute so ``_run_turn_with_retry`` (#1411) can gate
                # its one-shot retry on "under cap only" without
                # re-parsing the hint string. ONLY set the attribute
                # when we actually have a known integer cap to compare
                # against — leaving it unset for unknown caps means the
                # retry wrapper's ``getattr(e, "exceeds_cap", True)``
                # default kicks in and skips retry. Otherwise a missing
                # ``[route_context_caps]`` entry would let us silently
                # retry an over-cap stall and burn another 300s. Codex
                # review round 4 caught this.
                if isinstance(cap, int):
                    rewritten.exceeds_cap = exceeds_cap
                raise rewritten from e
            raise

    def _forget_unsubmitted_thread(self, session_id: Optional[str], thread_id: str, fresh: bool) -> None:
        """Drop a thread this turn started but never submitted to.

        A rejected first submission never seeded replay, so the session must
        not resume a thread that holds none of its history.
        """
        cached = self._session_threads.get(session_id) if session_id else None
        if fresh and cached and cached[0] == thread_id:
            self._drop_session_thread(session_id)

    async def _run_turn(
        self, model: str, messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]], session_id: Optional[str],
        tool_executor: Optional[ToolExecutor],
        cancel_token: Optional[CancelToken] = None,
        keep_trailing_system: bool = False,
        eager_images: Optional[list[Union[str, bytes]]] = None,
        require_images: bool = False,
        eager_image_message_end: Optional[int] = None,
        codex_prompt_turn: Optional[CodexPromptTurn] = None,
        enforce_prompt_budget: bool = False,
        image_admission: Optional[VisionAdmission] = None,
    ) -> AsyncIterator[dict]:
        """Drive one turn; yield normalized events:

        ``{"text": str}`` | ``{"thinking": str}`` |
        ``{"tool_call": ToolCall}`` | ``{"final": (text, [ToolCall], usage)}``

        ``image_admission`` is a strict visual attempt's admission record
        (#3712, rv-3712-2 condition 4). This turn selects the model and
        attaches the image itself, so it records the catalog check on the
        model it sends and the image format in the ``turn/start`` input it
        builds, and refuses when that input carries no image.
        """
        if eager_images:
            await require_native_execution_admission(self)
        app = self._app_server()
        raise_if_cancelled(cancel_token)
        # Sanctioned subscription model + tools requires a hook-enforcing
        # executor (the app-server runs an inline tool loop). Without
        # one, the model would request tools and we'd have no safe way
        # to run them — fail loud rather than silently decline + corrupt
        # the loop.
        dyn = self.prompt_budget_tools(tools)
        # {advertised_alias: real_name} for any tool aliased out of a
        # codex-reserved prefix (#2008). Empty unless an MCP tool is in
        # the set. Reversed in the item/tool/call dispatch handler.
        tool_aliases = _codex_tool_name_aliases(tools)
        if dyn and tool_executor is None:
            # The app-server runs tools inline mid-turn via item/tool/call;
            # without a kestrel-side executor wired through the orchestrator
            # we'd have no safe way to honor that callback. The only caller
            # that supplies tools today is the orchestrator (which always
            # passes ``tool_executor`` per ``_make_inline_tool_executor``).
            # If you're hitting this from anywhere else, route that
            # tool-using call through the orchestrator path, or pick
            # ``openai:api`` (the standard stateless interface composes
            # with kestrel's tool model directly).
            raise CodexAppServerError(
                "openai:plan (codex app-server) requires a tool_executor "
                "callback when tools are provided — orchestrator-driven "
                "dispatch only. For non-orchestrator tool-using callers, "
                "use openai:api or thread an executor through "
                "generate_with_messages / stream_with_tool_detection."
            )
        resolved = codex_prompt_turn or await self._read_prompt_turn(app, model, cancel_token)
        catalog, turn_settings = resolved.catalog, resolved.settings
        runtime = catalog.runtime
        raise_if_cancelled(cancel_token)
        if eager_images:
            if image_admission is not None:
                image_admission.begin_attempt()
            selected = turn_settings.selected_model
            if not selected:
                raise CodexAppServerError("No live openai:plan model could be resolved for this image turn.")
            # Send the same model whose catalog entry authorizes the image.
            turn_settings = replace(turn_settings, model=selected)
            if self._catalog_supports_eager_images(catalog, selected):
                if image_admission is not None:
                    image_admission.attempt_passed(CODEX_CATALOG)
                prefix = messages[:eager_image_message_end]
                suffix = messages[eager_image_message_end:] if eager_image_message_end is not None else []
                messages = self.attach_images_to_last_user_message(prefix, eager_images) + suffix
            elif require_images:
                if image_admission is not None:
                    image_admission.refused(CODEX_CATALOG)
                raise CodexAppServerError(VISION_REFUSAL_TEXT)
            else:
                logger.warning(
                    "Eager vision: openai:plan/%s is not vision-capable; skipped %d image attachment(s)",
                    selected, len(eager_images),
                )
        instructions, input_messages, turn_developer_instructions = self._format_turn_prompt(
            turn_settings.selected_model or model, messages,
            keep_trailing_system=keep_trailing_system,
        )
        if turn_developer_instructions and not turn_settings.selected_model:
            raise CodexAppServerError(
                "Codex cannot deliver inline operator instructions without a live model identifier."
            )
        raise_if_cancelled(cancel_token)
        thread_id, fresh = await self._ensure_thread(
            app,
            session_id,
            model,
            instructions,
            dyn,
            resolved_settings=turn_settings,
            runtime=runtime,
        )
        turn_input = _build_turn_input(input_messages, fresh_thread=fresh)

        # Serialize per-thread: the app-server runs one active turn per
        # thread; concurrent ``_run_turn`` calls that share a thread
        # (same session_id) must not race on the turn-sink / handler
        # registrations. ``setdefault`` keeps lock identity stable.
        lock = self._thread_locks.setdefault(thread_id, asyncio.Lock())
        await _acquire_thread_turn_lock(lock, cancel_token)

        # Defense against concurrent same-session idle-timeout invalidation:
        # while we were queued on this thread lock, another same-session
        # turn may have idle-timed-out on the same thread and popped the
        # session→thread cache in its ``except CodexAppServerTransportError``
        # arm below. If our cached ``thread_id`` no longer matches what
        # ``_session_threads[session_id]`` points at, the thread is hung
        # on the remote side — running ``turn/start`` against it now
        # would yield stale events from the failed turn or be rejected
        # outright. Re-resolve via ``_ensure_thread`` to get a fresh
        # thread. Repeats while a poisoned thread keeps being handed to
        # us by a tight cascade of failures (extremely unlikely, but the
        # while-loop costs nothing in the common no-race case).
        # Guard on truthy ``session_id`` — empty-string session ids are
        # treated as sessionless by ``_ensure_thread`` (it gates on
        # ``if session_id``), so the cache is never written and this
        # loop would spin forever rebuilding fresh threads. Codex review
        # round 4 caught the empty-string case.
        # See #1411 codex review rounds 3 and 4.
        while session_id:
            cached = self._session_threads.get(session_id)
            if cached is not None and cached[0] == thread_id:
                break
            lock.release()
            thread_id, fresh = await self._ensure_thread(
                app,
                session_id,
                model,
                instructions,
                dyn,
                resolved_settings=turn_settings,
                runtime=runtime,
            )
            turn_input = _build_turn_input(input_messages, fresh_thread=fresh)
            lock = self._thread_locks.setdefault(thread_id, asyncio.Lock())
            await _acquire_thread_turn_lock(lock, cancel_token)

        if fresh and session_id:
            self._seeds.thread_started(
                session_id, thread_id, **self._fresh_thread_counts(
                    turn_settings.selected_model or self._thread_models.get(thread_id),
                    instructions, dyn, turn_input, turn_developer_instructions,
                ),
            )

        # Per-turn record of every inline-executed tool call. Surfaced
        # on the final LLMResponse so the orchestrator can render
        # chat-history breadcrumbs generically (any adapter that runs
        # tools inline uses this same channel).
        executed_log: List[Dict[str, Any]] = []
        # App-server dispatches item/tool/call on reader-owned tasks that are
        # independent of this turn task. Track the whole handler lifetime so a
        # cooperative Stop cannot resolve while a side effect is still live.
        active_inline_tool_handlers: set[asyncio.Task[Any]] = set()
        inline_terminal_errors: list[BaseException] = []
        unregisters: List[Callable[[], None]] = []
        from kestrel_sovereign._async_ownership import OwnedCallbackScope
        callback_scope = OwnedCallbackScope()
        if tool_executor is not None and dyn:
            # Only register an item/tool/call handler when tools were
            # actually advertised this turn. A handler on a text-only
            # turn would be a footgun — an unsolicited or hallucinated
            # tool request from the app-server could otherwise execute
            # against the orchestrator's full tool registry, bypassing
            # the per-turn restriction. Combined with the allow-set
            # check inside the handler, this is defense in depth.
            allowed_tools = frozenset(t["name"] for t in dyn if t.get("name"))
            # Thread-scoped registration: concurrent turns on different
            # threads each get their own ``item/tool/call`` handler and
            # the dispatcher routes by ``params.threadId``. Without
            # scoping, a second turn's registration would silently
            # overwrite an in-flight turn's handler.
            inline_handler = self._make_tool_call_handler(
                tool_executor, thread_id, allowed_tools, executed_log,
                tool_aliases, active_inline_tool_handlers, inline_terminal_errors,
            )
            inline_handler._codex_native_callback_scope = callback_scope
            unregisters.append(app.register_server_request_handler(
                "item/tool/call", inline_handler, thread_id=thread_id,
            ))

        # Defense in depth: explicit native approval handlers always decline,
        # even if Codex emits a request despite approval_policy=never. They
        # cannot consult auto-mode or accept; authorized host actions use the
        # Kestrel dynamic-tool handler above.
        self._ensure_codex_approval_bridge(app)

        sink = app.open_turn_sink(thread_id)
        temp_image_paths: List[Path] = []
        image_retirement_owner = asyncio.current_task()
        # Whether the app-server ended the turn (``turn/completed``). Until it
        # does, a caller that abandons the turn leaves it running on the
        # thread (see below).
        turn_ended = False
        turn_start_response = None
        try:
            if enforce_prompt_budget:
                from kestrel_sovereign.agent.context_builder import _count_tool_schema_tokens
                from kestrel_sovereign.agent.token_budget import RESPONSE_RESERVE
                from kestrel_sovereign.agent.token_counter import get_token_counter

                budget_model = f"openai:plan/{turn_settings.selected_model}"
                counter = get_token_counter(budget_model)
                window = counter.resolved_context_limit()
                if window is not None:
                    limit = max(0, window - RESPONSE_RESERVE)
                    measured = counter.count_rendered_messages(
                        self._turn_budget_messages(instructions, turn_input, turn_developer_instructions),
                    ) + _count_tool_schema_tokens(counter, dyn)
                    if measured > limit:
                        self._forget_unsubmitted_thread(session_id, thread_id, fresh)
                        raise CodexAppServerError(
                            f"Turn context for {budget_model} exceeds its payload budget ({measured} > {limit} tokens)"
                        )
            # dynamicTools are registered at thread/start; turn/start carries
            # the user input plus per-turn overrides that mirror what
            # kestrel-claw's working client sends (run-attempt.ts:2313).
            # Without these, codex 0.131.0+ in app-server mode hangs after
            # ``session_loop: enter`` — the model/cwd/effort defaults from
            # thread/start aren't picked up by the turn pipeline.
            # cwd resolution mirrors ``thread/start`` (#1734) — same
            # priority order so per-turn overrides stay consistent
            # with the workspace boundary the sandbox is enforcing.
            request_input, temp_image_paths = _materialize_app_server_data_images(
                _turn_input_to_request_input(turn_input),
                retirement_owner=image_retirement_owner,
            )
            # Recorded when ``turn/start`` is written to the app-server, never
            # at the check: a failure before the write leaves this turn's
            # record ``not_sent`` (#4724, rv-4724-1).
            image_written: Optional[Callable[[], None]] = None
            if image_admission is not None:
                # Materializing drops a corrupt image and the prompt format
                # can lose one, so read what this turn will actually send.
                transport = classify_codex_turn_input(request_input)
                if transport == NOT_SENT:
                    image_admission.refused(PAYLOAD_CARRIES_IMAGE)
                    self._forget_unsubmitted_thread(session_id, thread_id, fresh)
                    raise CodexAppServerError(VISION_REFUSAL_TEXT)
                image_admission.attempt_passed(PAYLOAD_CARRIES_IMAGE)
                image_written = functools.partial(image_admission.sent, transport)
            turn_params: Dict[str, Any] = {
                "threadId": thread_id,
                "input": request_input,
                "cwd": turn_settings.cwd,
            }
            # Reuse _model_param's sentinel filter — "auto"/"default" are
            # kestrel-side route placeholders, not real model ids; the
            # app-server rejects them. Codex review (#1388 P1) caught
            # that the previous unconditional pass would break
            # ``openai:plan`` agents whose route was configured with
            # ``model = "auto"``.
            m_for_turn = turn_settings.model
            if m_for_turn:
                turn_params["model"] = m_for_turn
            # Codex app-server v2's turn/start schema names the top-level
            # reasoning override ``effort`` (not model_reasoning_effort). Reuse
            # the exact immutable value sent through thread/start so a config
            # or model-cache refresh cannot create a split-brain turn.
            if turn_settings.reasoning_effort is not None:
                turn_params["effort"] = turn_settings.reasoning_effort
            # Deliver a mid-conversation operator signal (governance /
            # auto-mode / token-budget) inline via the app-server's per-turn
            # developer channel — the codex equivalent of an OpenAI
            # ``developer`` message — so it reaches the model without
            # surfacing as a user-visible ``<operator_notice>`` bubble. Only
            # set on turns that actually carry a signal; when absent the
            # param is omitted so codex keeps its built-in Default-mode
            # preset (applied only when ``developer_instructions`` is null).
            # Mirrors kestrel-claw's ``collaborationMode`` turn param, whose
            # ``settings`` codex validates as ``{model, reasoning_effort,
            # developer_instructions}``. Use the frozen selection, including
            # the live catalog default when the route is configured as auto.
            if turn_developer_instructions:
                turn_params["collaborationMode"] = {
                    "mode": "default",
                    "settings": {
                        "model": turn_settings.selected_model,
                        # collaborationMode takes precedence over top-level
                        # ``effort`` when present, so it must carry the same
                        # normalized value rather than restoring the ambient
                        # (possibly unsupported) configuration.
                        "reasoning_effort": turn_settings.reasoning_effort,
                        "developer_instructions": turn_developer_instructions,
                    },
                }
            from kestrel_sovereign.execution_custody import require_execution_work
            require_execution_work()
            request_options = {"expected_runtime": runtime} if runtime is not None else {}
            if image_written is not None:
                # Only the request that carries the image fires it.
                request_options["on_write"] = image_written
            async with callback_scope.wait():
                turn_start_response = await app.request("turn/start", turn_params, timeout=60, **request_options)
            if isinstance(turn_start_response, dict):
                refusal = codex_turn_items_refusal(turn_start_response.get("turn"))
                if refusal is not None:
                    raise refusal
            self._seeds.turn_submitted(session_id, thread_id)

            text_parts: List[str] = []
            final_text: Optional[str] = None
            # The ``turn/completed`` status: the turn's stop reason (#3552).
            turn_status: Optional[str] = None
            answered_model = (
                turn_settings.model or self._thread_models.get(thread_id)
                or turn_settings.selected_model
            )
            tool_calls: List[ToolCall] = []
            usage: Dict[str, Optional[int]] = {}
            seen_tool_ids: set = set()
            # #2675: the clean prose the model emitted BEFORE the first
            # inline tool call — the non-streaming equivalent of the
            # streaming path's ``pre_tool_prose_snapshot``. Codex executes
            # kestrel-dispatched tools inline (``tool_calls`` stays ``None``
            # on the returned ``LLMResponse``; the calls surface via
            # ``executed_tool_calls``), so ``content`` alone is the FULL
            # turn (pre- AND post-tool synthesis) — it cannot stand in for
            # "what the agent said it was about to do". Snapshot ``text_parts``
            # at the FIRST ``{"tool_call": tc}`` boundary (== streaming's first
            # ``ToolCallStarted``) so POST_RESPONSE narration auditing gets the
            # same pre-tool prose on both transports. ``None`` when no inline
            # tool fired; tool sentinels are never in ``text_parts`` so this is
            # already clean (streaming strips them via ``_parse_stream_sentinels``).
            pre_tool_prose_snapshot: Optional[str] = None
            # Tool items the user has seen a "🔧 Calling X..." line for.
            # We dedupe BOTH on start and on complete so retries or
            # split-event quirks can't produce a stray marker line that
            # the chat-UI parser would group into a phantom card.
            started_item_ids: set = set()
            completed_item_ids: set = set()

            turn_input_len_chars = len(_turn_input_text_for_estimate(turn_input))
            instructions_len_chars = len(instructions or "")
            # Estimated payload-cap hint for the idle-timeout branch
            # below. We don't want to import the TokenCounter here
            # (circular with agent/), so a ~4-chars-per-token estimate
            # is enough to tell the operator whether they're near the
            # cap. Real budget enforcement lives in ContextManager
            # via the catalog override #1395 wired in.
            est_payload_tokens = (
                turn_input_len_chars + instructions_len_chars
            ) // 4

            async with owned_execution_stream(self, self._iter_with_overflow_hint(
                app, sink, est_payload_tokens, thread_id=thread_id,
                cancel_token=cancel_token,
            )) as _owned_forwarder_2982:
                while True:
                    try:
                        async with callback_scope.wait():
                            ev = await anext(_owned_forwarder_2982)
                    except StopAsyncIteration:
                        break
                    raise_if_cancelled(cancel_token)
                    method = ev.get("method")
                    p = ev.get("params") or {}
                    # #1518: codex's per-session per-plan ceiling is reported on
                    # the notification stream (NOT on the thread/start response —
                    # confirmed by live observation 2026-06-03 against pro plan,
                    # see #1518 body for the dump). ``thread/tokenUsage/updated``
                    # carries ``tokenUsage.modelContextWindow`` which is the real
                    # binding constraint codex enforces for THIS thread. Capture
                    # it and let the catalog's discovered layer win over the
                    # static config. Best-effort; no-op when the field is absent.
                    if method in self._DISCOVERED_CAP_EVENT_METHODS:
                        self._record_discovered_route_cap_from_event(p)
                        # #1844: capture codex's TRUE server-side thread
                        # occupancy alongside the discovered cap, on the SAME
                        # accepted-method set + both wire spellings, so a host
                        # emitting ``thread/token_usage/updated`` isn't silently
                        # left with ``codex_thread: null`` in /context-status.
                        used = self._record_thread_occupancy(
                            session_id,
                            p.get("tokenUsage") or p.get("token_usage") or {},
                        )
                        self._seeds.usage_observed(
                            session_id, thread_id, used,
                            inline_tools_ran=bool(executed_log),
                        )
                    if method == "item/agentMessage/delta":
                        delta = p.get("delta") or ""
                        if delta:
                            text_parts.append(delta)
                            yield {"text": delta}
                    elif method in (
                        "item/reasoning/textDelta",
                        "item/reasoning/summaryTextDelta",
                    ):
                        d = p.get("delta") or ""
                        if d:
                            yield {"thinking": d}
                    elif method == "item/started":
                        # Tool activity marker for the chat-UI parser. Fires
                        # BEFORE the kestrel-dispatched ``item/tool/call`` RPC
                        # AND before codex-native tool execution
                        # (commandExecution / fileChange / webSearch), so the
                        # user sees "🔧 Calling X..." right as codex commits
                        # to using the tool — same UX timing as the
                        # orchestrator-dispatched path (which yields the same
                        # marker shape immediately after a tool_calls
                        # detection).
                        item = p.get("item") or {}
                        itype = item.get("type") or ""
                        iid = item.get("id") or item.get("callId") or ""
                        await self._validate_codex_item_type(app, item)
                        # Only dedupe when the protocol gives us an id;
                        # falling back to ``""`` would collapse every
                        # id-less item into one dedupe slot and silently
                        # drop subsequent start markers (codex P2).
                        already_started = bool(iid) and iid in started_item_ids
                        if itype in _TOOL_ITEM_TYPES and not already_started:
                            if iid:
                                started_item_ids.add(iid)
                            label = _item_display_label(item)
                            # Shell items get a one-line command preview so
                            # the user sees what's running, not just "shell"
                            # — codex's native shell is the dominant tool in
                            # this surface, and a bare "shell" marker is the
                            # bulk of what made the chat feel opaque in
                            # Nellie's session.
                            detail = (
                                _format_command_summary(item.get("command"))
                                if itype == "commandExecution" else None
                            )
                            # #1659: typed in-band tool sentinel instead of the
                            # "🔧 Calling X..." emoji text. Same wire channel as
                            # REVISE/THINK; the chat client renders the card from
                            # this and the persisted tool_events metadata.
                            from kestrel_sovereign.agent.streaming import (
                                _build_tool_sentinel,
                            )
                            line = _build_tool_sentinel("start", label, detail=detail)
                            # NOT appended to ``text_parts`` — those rebuild
                            # ``LLMResponse.content`` as a clean string when
                            # the app-server doesn't deliver an agentMessage
                            # item/completed. Wire markers leaking into
                            # ``content`` would surface as literal "🔧"
                            # characters in audit logs, narration checks,
                            # and any non-chat reader of the response.
                            yield {"text": line}
                    elif method == "item/completed":
                        item = p.get("item") or {}
                        itype = item.get("type")
                        iid = item.get("id") or item.get("callId") or ""
                        await self._validate_codex_item_type(app, item)
                        if itype == "agentMessage":
                            final_text = item.get("text") or final_text
                        elif itype in _TOOL_ITEM_TYPES:
                            # Completion marker. Emit even if we missed the
                            # paired item/started (some app-server builds
                            # collapse start+complete for very fast items)
                            # — without a completion line the chat-UI parser
                            # leaves the card in a "running" state forever.
                            # Same dedupe carve-out as item/started: only
                            # gate on iid when one was supplied; missing-id
                            # items always emit so they're not collapsed
                            # into a single phantom (codex P2).
                            already_completed = bool(iid) and iid in completed_item_ids
                            if already_completed:
                                # Defensive: never two ✓ lines for one item.
                                pass
                            else:
                                if iid:
                                    completed_item_ids.add(iid)
                                label = _item_display_label(item)
                                status = (
                                    item.get("status")
                                    or item.get("state")
                                    or ""
                                )
                                failed = (
                                    isinstance(status, str)
                                    and status.lower() in ("failed", "error", "blocked")
                                ) or bool(item.get("error"))
                                # #1659: typed done/error sentinel (was ✓/❌ text).
                                from kestrel_sovereign.agent.streaming import (
                                    _build_tool_sentinel,
                                )
                                err = item.get("error")
                                line = _build_tool_sentinel(
                                    "error" if failed else "done",
                                    label,
                                    detail=(str(err)[:200] if (failed and err) else None),
                                )
                                # See start-marker note: NOT appended to
                                # ``text_parts``; markers stay on the wire,
                                # not in LLMResponse.content.
                                yield {"text": line}
                            # Kestrel-dispatched tools additionally surface
                            # ToolCallStarted for the honesty-layer revising
                            # sentinel + populate the executed_log folded into
                            # chat history. Provider-native types were rejected
                            # above and can never reach this marker path.
                            if itype in _KESTREL_DISPATCHED_TOOL_ITEM_TYPES:
                                # See dedupe carve-out above. The
                                # ``ToolCallStarted`` honesty-layer signal
                                # MUST fire per tool — collapsing two
                                # id-less calls into one would silently
                                # break narration auditing.
                                if iid and iid in seen_tool_ids:
                                    continue
                                if iid:
                                    seen_tool_ids.add(iid)
                                native_args = item.get("arguments")
                                raw_args = decode_tool_arguments({} if native_args is None else native_args)
                                tc = ToolCall(
                                    id=iid,
                                    name=item.get("name") or item.get("tool") or "",
                                    arguments=(
                                        raw_args
                                    ),
                                )
                                # Critical: the app-server has ALREADY executed
                                # this tool inline via our item/tool/call handler.
                                # Yield ToolCallStarted for UI/honesty-layer
                                # signaling, but DO NOT add to ``tool_calls`` —
                                # surfacing it would make the orchestrator
                                # re-dispatch through ``_execute_tool_batch`` and
                                # duplicate every tool's side effects.
                                #
                                # #2675: snapshot the pre-tool prose at this FIRST
                                # tool boundary (mirrors StreamingMixin snapshotting
                                # at the first ``ToolCallStarted``). Later markers are
                                # inter-tool prose, not pre-tool, so guard on ``None``.
                                if pre_tool_prose_snapshot is None:
                                    pre_tool_prose_snapshot = "".join(text_parts)
                                yield {"tool_call": tc}
                    elif method in self._DISCOVERED_CAP_EVENT_METHODS:
                        usage = _usage_from(
                            p.get("tokenUsage") or p.get("token_usage") or {}
                        )
                    elif method == "model/rerouted":
                        if isinstance(p.get("toModel"), str) and p["toModel"]:
                            answered_model = p["toModel"]
                    elif method == "turn/failed":
                        refusal = codex_turn_items_refusal(p.get("turn"))
                        if refusal is not None:
                            raise refusal
                        err = p.get("error") or p.get("turn", {}).get("error") or {}
                        raise CodexAppServerError(
                            f"codex turn failed: "
                            f"{err.get('message') or err or 'unknown'}"
                        )
                    elif method == "error":
                        # Standalone error event — codex emits this (instead of,
                        # or in addition to, ``turn/failed``) when the upstream
                        # Responses API rejects the request. Pre-#1438 this was
                        # silently ignored: the read loop kept going, the turn
                        # ended with empty content, and the caller got HTTP 200
                        # with ``response=""`` — the honesty floor was breached
                        # because codex told us the request failed and we
                        # relayed it as a clean response. Smoking gun: a
                        # ChatGPT-Plus account asking for ``gpt-5.5-pro`` got
                        # "model is not supported when using Codex with a
                        # ChatGPT account" silently swallowed instead of
                        # surfaced. ``willRetry=True`` is codex's signal that
                        # it's about to retry internally — leave those alone;
                        # only escalate when retry is off.
                        will_retry = bool(p.get("willRetry", False))
                        if not will_retry:
                            err = p.get("error") or {}
                            msg = (
                                err.get("message") if isinstance(err, dict)
                                else str(err)
                            )
                            raise CodexAppServerError(
                                f"codex turn failed: {msg or 'unknown'}"
                            )
                    elif method == "turn/completed":
                        refusal = codex_turn_items_refusal(p.get("turn"))
                        if refusal is not None:
                            raise refusal
                        # Terminal event. If the turn entered failed state
                        # (upstream rejection that didn't already raise via
                        # the ``error`` branch), surface it as an exception
                        # rather than letting the loop fall through to the
                        # final yield with empty content. Same honesty
                        # rationale as the ``error`` branch.
                        turn_ended = True
                        turn_info = p.get("turn") or {}
                        turn_status = turn_info.get("status")
                        if turn_status == "failed":
                            err = turn_info.get("error") or {}
                            msg = (
                                err.get("message") if isinstance(err, dict)
                                else str(err)
                            )
                            raise CodexAppServerError(
                                f"codex turn completed in failed state: "
                                f"{msg or 'unknown'}"
                            )
                    # Otherwise terminates iter_turn_events normally.

            content = final_text if final_text is not None else "".join(text_parts)
            yield {
                "final": (content or None, tool_calls or None, usage),
                # How the turn ended (``completed``, ``interrupted``), recorded
                # on the response as its stop reason (#3552).
                "stop_reason": turn_status,
                "model": answered_model,
                # The orchestrator reads this via getattr(response,
                # "executed_tool_calls", None) and produces standard
                # chat-history breadcrumbs from it.
                "executed": list(executed_log),
                # #2675: pre-tool prose snapshot (None when no inline tool
                # fired). ``get_response`` attaches it to the LLMResponse so
                # the non-streaming POST_RESPONSE narration check gets the same
                # pre-tool evidence the streaming path already captures.
                "pre_tool_prose": pre_tool_prose_snapshot,
            }
        except (CodexAppServerTransportError, CodexAppServerFrameTooLarge) as e:
            # Invalidate the session→thread cache BEFORE the ``finally``
            # below releases the per-thread lock, so a same-session call
            # queued on ``_session_locks[session_id]`` sees the popped
            # cache and starts a fresh thread via ``_ensure_thread``.
            # If we relied on the retry wrapper to pop after this method
            # returns, the lock release would already have unblocked the
            # queued caller — it could grab the still-hung thread before
            # our pop ran. See #1411 codex review round 2.
            #
            # Assistant-stage idle timeouts and discarded oversized frames
            # both leave the remote turn's state unknown: Codex can still
            # consider the original thread active after Kestrel has stopped
            # consuming it. Reusing that thread risks a rejected turn/start
            # or stale events. Other transport errors do not carry that
            # evidence, so preserve their session history.
            msg = str(e)
            poisoned_turn = isinstance(e, CodexAppServerFrameTooLarge) or (
                "idle for" in msg and "no completion" in msg
            )
            # Match ``_ensure_thread``'s truthy session_id semantics —
            # empty-string session_ids never write to ``_session_threads``,
            # so resetting them is a no-op but also signals intent.
            if session_id and poisoned_turn:
                self._drop_session_thread(session_id)
            raise
        except BaseException as error:
            # The caller abandoned the turn before the app-server ended it:
            # the orchestrator's inactivity watchdog (#3552, which fires
            # before the transport's own idle timeout) or a Stop cancelled
            # it, or the consumer stopped reading. The remote turn may still
            # be running, so the thread is poisoned exactly as by an idle
            # timeout. Invalidate it the same way, before ``finally``
            # releases the thread lock to a queued same-session call.
            from kestrel_sovereign.execution_custody import is_host_control_error
            # Host control also ends consumption before provider completion.
            # Retire its unfinished thread without revoking unrelated turns.
            if session_id and not turn_ended and (
                    isinstance(error, (asyncio.CancelledError, GeneratorExit, CodexProtocolRefusal))
                    or is_host_control_error(error)):
                self._drop_session_thread(session_id)
            raise
        finally:
            unwind_error = sys.exception()
            refusal = unwind_error if isinstance(unwind_error, CodexProtocolRefusal) else None
            callback_scope.close()
            inline_terminal_errors.extend(_cleanup_app_server_data_images(
                temp_image_paths, retirement_owner=image_retirement_owner,
            ))
            # Close admission before joining. A handler selected by the reader
            # before this point registers itself in ``active_inline_tool_handlers``
            # synchronously, before its first await, so it cannot slip between
            # unregistration and the snapshot below.
            for _unreg in unregisters:
                try:
                    _unreg()
                except Exception:  # noqa: BLE001 - cleanup is best-effort
                    pass
            pending_cleanup_cancellation = (
                unwind_error
                if isinstance(unwind_error, asyncio.CancelledError)
                else None
            )
            checkpoint_error = None
            try:
                # These handlers already have physical reader-owned Tasks.
                # Retiring them must not depend on admitting another collector
                # Task, or an allocator refusal releases the mutex underneath
                # an accepted effect. Close admission above, then join originals.
                while active_inline_tool_handlers or callback_scope.tasks:
                    for handler_owner in tuple(active_inline_tool_handlers | callback_scope.tasks):
                        outcome = await await_owned_task(handler_owner)
                        # Physical settlement, not deferred callback ordering,
                        # retires this original member of the closed cohort.
                        active_inline_tool_handlers.discard(handler_owner)
                        callback_scope.tasks.discard(handler_owner)
                        if outcome.error is not None:
                            inline_terminal_errors.append(outcome.error)
                        if outcome.cancellation is not None:
                            inline_terminal_errors.append(outcome.cancellation)
                            if pending_cleanup_cancellation is None:
                                pending_cleanup_cancellation = outcome.cancellation
                # A failed turn/start may never have consumed the reader's
                # refusal notification. Recover the latch before closing the
                # sink, once all accepted tool effects have settled.
                if refusal is None and not turn_ended and isinstance(app, CodexAppServerClient):
                    refusal = app.turn_protocol_refusal(thread_id)
                failed_start_after_tool = (
                    turn_start_response is None and bool(executed_log)
                    and isinstance(unwind_error, CodexAppServerError)
                    and not is_tool_execution_terminal_error(unwind_error)
                )
                if session_id and not turn_ended and (refusal is not None or failed_start_after_tool):
                    self._drop_session_thread(session_id)
                if refusal is not None:
                    if isinstance(refusal, CodexNativeItemRefusal):
                        try:
                            await refusal.audit(app)
                        except BaseException as audit_error:
                            inline_terminal_errors.append(audit_error)
                if pending_cleanup_cancellation is not None and executed_log:
                    checkpoint = getattr(
                        tool_executor,
                        "persist_completed_effects",
                        None,
                    )
                    if callable(checkpoint):
                        from kestrel_sovereign._async_ownership import await_owned_operation
                        checkpoint_outcome = await await_owned_operation(
                            checkpoint(list(executed_log)),
                            name="codex-inline-tool-stop-checkpoint",
                            retirement_resource=tool_executor, retain_originals=True,
                        )
                        if checkpoint_outcome.cancellation is not None:
                            inline_terminal_errors.append(checkpoint_outcome.cancellation)
                        if checkpoint_outcome.error is not None:
                            checkpoint_error = checkpoint_outcome.error
                        else:
                            setattr(
                                pending_cleanup_cancellation,
                                "_kestrel_completed_effect_checkpointed",
                                True,
                            )
                from kestrel_sovereign.tools.effect_journal import tool_input_suspension
                if not turn_ended and (
                    tool_input_suspension(unwind_error) is not None
                    or refusal is not None
                ):
                    # Original callbacks have physically settled and admission
                    # is closed. Stop remote inference through its native RPC,
                    # without cancelling a still-running governed tool owner.
                    started_turn = (turn_start_response.get('turn')
                        if isinstance(turn_start_response, dict) else None)
                    turn_id = started_turn.get('id') if isinstance(started_turn, dict) else None
                    if not isinstance(turn_id, str) or not turn_id.strip():
                        inline_terminal_errors.append(CodexAppServerError(
                            'Codex has no original turn id for interruption'))
                    else:
                        from kestrel_sovereign._async_ownership import await_owned_operation
                        interrupted = await await_owned_operation(
                            app.request('turn/interrupt', {'threadId': thread_id, 'turnId': turn_id}),
                            name='codex-input-suspension-interrupt',
                            retirement_resource=app, retain_originals=True,
                        )
                        if interrupted.error is not None:
                            inline_terminal_errors.append(interrupted.error)
                        elif not isinstance(interrupted.result, dict):
                            inline_terminal_errors.append(CodexAppServerError(
                                'Codex input suspension interruption returned an invalid acknowledgement'))
                        if interrupted.cancellation is not None:
                            inline_terminal_errors.append(interrupted.cancellation)
            finally:
                try:
                    app.close_turn_sink(thread_id)
                finally:
                    if not session_id:
                        self._thread_models.pop(thread_id, None)
                    lock.release()
            failure = refusal or unwind_error
            if failure is not None and executed_log and (refusal is not None or failed_start_after_tool):
                # Capture after joining the original callback owners. A tool
                # that was already running at refusal can finish during cleanup.
                unfinished = UnfinishedAfterInlineToolsError(
                    "openai:plan", failure, executed_tool_calls=executed_log,
                )
                unfinished.__cause__ = failure
                failure = unfinished
            terminal_error = execution_terminal_error(
                failure, unwind_error if refusal is not None and refusal is not unwind_error else None,
                *inline_terminal_errors,
                pending_cleanup_cancellation, checkpoint_error,
                retain_originals=True,
                prefer_cancellation=isinstance(unwind_error, asyncio.CancelledError),
                isolate_control_originals=True,
            )
            if terminal_error is not None:
                raise terminal_error

    async def _run_turn_with_retry(
        self,
        model: str,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]],
        session_id: Optional[str],
        tool_executor: Optional[ToolExecutor],
        cancel_token: Optional[CancelToken] = None,
        keep_trailing_system: bool = False,
        eager_images: Optional[list[Union[str, bytes]]] = None,
        require_images: bool = False,
        eager_image_message_end: Optional[int] = None,
        codex_prompt_turn: Optional[CodexPromptTurn] = None,
        image_admission: Optional[VisionAdmission] = None,
    ) -> AsyncIterator[dict]:
        """Retry a rejected process generation or a narrowly classified idle stall.

        A process-change refusal occurs before thread or turn submission.
        Rebuild from Kestrel's history on the new process, including for
        tool-bearing turns, since the retired attempt cannot have run tools.

        Mirrors openclaw's "harness owns transport" pattern (commit
        ``3a64dc7623`` and the per-turn watchdog work that followed):
        a codex idle-timeout under cap is the kind of transient
        upstream stall that one retry can recover, but escalating it
        to a different provider would give the user a wrong-model
        answer (the case #1431 just locked down at the streaming
        boundary).

        Retry fires only when **all** gates pass:

        1. The exception is :class:`CodexAppServerTransportError`.
        2. The message contains ``"idle for"`` *and* ``"no completion"``
           — i.e. the assistant-stage idle watchdog tripped, not a
           prompt-stage RPC timeout or a connection drop.
        3. The exception's ``exceeds_cap`` attribute is ``False``.
           Over-cap stalls are caused by the ChatGPT-Plus per-turn
           payload limit; retry without compaction can't recover.
        4. Zero events have been yielded to the caller on this attempt.
           If any text / thinking / tool-call delta has already
           reached the caller, a retry would duplicate observable
           output — worse than failing.

        Tool-bearing turns are ineligible for idle retry because the remote
        turn may have already completed an inline tool effect (#1411).

        On retry exhaustion, the second-attempt exception is augmented
        with ``" (retried once after first idle-timeout; second attempt
        also failed)"`` so operators can see the retry happened. The
        transport classification and ``exceeds_cap`` attribute are
        preserved so the streaming.py harness-owned check still kicks
        in (#1429 contract).
        """
        from kestrel_sovereign.execution_custody import require_execution_work
        require_execution_work()
        prompt_turn_for_send = codex_prompt_turn
        retrying_idle = False
        for first_attempt in (True, False):
            require_execution_work()
            events_yielded = 0
            image_options = (
                {"eager_images": eager_images, "require_images": require_images} if eager_images else {}
            )
            if eager_image_message_end is not None:
                image_options["eager_image_message_end"] = eager_image_message_end
            if eager_images and image_admission is not None:
                image_options["image_admission"] = image_admission
            try:
                async with owned_execution_stream(self, self._run_turn(
                    model, messages, tools or None, session_id, tool_executor if tools else None,
                    cancel_token=cancel_token,
                    keep_trailing_system=keep_trailing_system,
                    **({"codex_prompt_turn": prompt_turn_for_send} if prompt_turn_for_send is not None else {}),
                    **({"enforce_prompt_budget": True} if codex_prompt_turn is not None else {}),
                    **image_options,
                )) as _owned_forwarder_3410:
                    async for ev in _owned_forwarder_3410:
                        events_yielded += 1
                        yield ev
                return
            except CodexAppServerTransportError as e:
                if not first_attempt:
                    if retrying_idle:
                        raise self._annotate_retry_exhaustion(e) from e
                    raise
                if events_yielded > 0:
                    raise
                prompt_turn_for_send = None
                if isinstance(e, CodexAppServerRuntimeChanged):
                    if codex_prompt_turn is not None and codex_prompt_turn.recovered_runtime_change:
                        raise
                    refresh = codex_prompt_turn.refresh_after_runtime_change if codex_prompt_turn else None
                    if refresh is not None:
                        recovered = await refresh(e)
                        prompt_turn_for_send = recovered.prompt_turn
                        model, messages = recovered.model, recovered.messages
                        keep_trailing_system = recovered.keep_trailing_system
                        eager_images, eager_image_message_end = recovered.eager_images, recovered.eager_image_message_end
                    continue
                if tools:
                    raise
                msg = str(e)
                if "idle for" not in msg or "no completion" not in msg:
                    raise
                # ``exceeds_cap`` is False only when the hint-rewrite
                # in ``_iter_with_overflow_hint`` actually ran and
                # determined the payload is within the cap. Default
                # to True (skip retry) when the attribute is absent —
                # safer than retrying a stall we don't fully classify.
                if getattr(e, "exceeds_cap", True):
                    raise
                # Belt-and-suspenders cache invalidation. ``_run_turn``
                # itself pops the cache in its ``except`` arm BEFORE
                # releasing the per-thread lock — that's the race-free
                # invalidation point. This pop is redundant in the
                # normal path; kept so a future refactor that drops
                # ``_run_turn``'s pop still has the wrapper's pop as a
                # last line of defense. Truthy guard matches
                # ``_ensure_thread``'s ``if session_id`` gate so an
                # empty-string id (treated as sessionless upstream)
                # doesn't trigger a spurious pop attempt.
                if session_id:
                    self._drop_session_thread(session_id)
                wait_s = _codex_retry_wait_seconds()
                logger.warning(
                    "codex idle-timeout under cap with zero events; "
                    "retrying once on fresh thread after %.1fs "
                    "(session=%s, model=%s)",
                    wait_s, session_id, model,
                )
                retrying_idle = True
                await await_or_cancelled(asyncio.sleep(wait_s), cancel_token)

    @staticmethod
    def _annotate_retry_exhaustion(
        exc: CodexAppServerTransportError,
    ) -> CodexAppServerTransportError:
        """Wrap a second-attempt transport error with retry context.

        Preserves the transport classification (so the streaming
        harness-owned check still recognizes it) and the
        ``exceeds_cap`` attribute (so any future caller-side logic
        can read it).
        """
        suffix = " (retried once after first idle-timeout; second attempt also failed)"
        annotated = CodexAppServerTransportError(f"{exc}{suffix}")
        if hasattr(exc, "exceeds_cap"):
            annotated.exceeds_cap = exc.exceeds_cap
        return annotated

    # --------------------------------------------------------------- public API
    async def get_response(
        self,
        client: Any,
        model: str,
        messages: List[Dict[str, Any]],
        format: Optional[str] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
        response_format: Optional[Type[BaseModel]] = None,
        **kwargs,
    ) -> LLMResponse:
        session_id = kwargs.get("session_id")
        tool_executor = kwargs.get("tool_executor")
        cancel_token = kwargs.get("cancel_token")
        keep_trailing_system = bool(kwargs.get("keep_trailing_system"))
        eager_images = kwargs.get("eager_images")
        image_options = (
            {"eager_images": eager_images, "require_images": bool(kwargs.get("require_images"))}
            if eager_images else {}
        )
        if kwargs.get("eager_image_message_end") is not None:
            image_options["eager_image_message_end"] = kwargs["eager_image_message_end"]
        if eager_images and kwargs.get("image_admission") is not None:
            image_options["image_admission"] = kwargs["image_admission"]
        content: Optional[str] = None
        tool_calls: Optional[List[ToolCall]] = None
        usage: Dict[str, Optional[int]] = {}
        executed: List[Dict[str, Any]] = []
        pre_tool_prose: Optional[str] = None
        stop_reason: Optional[str] = None
        answered_model: Optional[str] = None
        async with owned_execution_stream(self, self._run_turn_with_retry(
            model, messages, tools, session_id, tool_executor,
            cancel_token=cancel_token,
            keep_trailing_system=keep_trailing_system,
            **({"codex_prompt_turn": kwargs["codex_prompt_turn"]}
               if kwargs.get("codex_prompt_turn") is not None else {}),
            **image_options,
        )) as _owned_forwarder_3492:
            async for ev in _owned_forwarder_3492:
                # Every turn event is the app-server still answering (#3552).
                report_call_progress()
                if "final" in ev:
                    content, tool_calls, usage = ev["final"]
                    executed = ev.get("executed") or []
                    pre_tool_prose = ev.get("pre_tool_prose")
                    stop_reason = ev.get("stop_reason")
                    answered_model = ev.get("model")
        resp = attach_stop_reason(LLMResponse(
            content=content,
            tool_calls=tool_calls,
            input_tokens=usage.get("input_tokens"),
            output_tokens=usage.get("output_tokens"),
            total_tokens=usage.get("total_tokens"),
            cache_read_input_tokens=usage.get("cache_read_input_tokens"),
        ), stop_reason)
        resp.model = answered_model
        # Attach inline-executed tool record as a runtime attribute. The
        # SDK ``LLMResponse`` dataclass is not frozen, so this is a
        # legal (if currently undocumented) extension. A follow-up SDK
        # release will formalize ``executed_tool_calls`` as a typed
        # field; the orchestrator already reads via ``getattr`` so the
        # typed upgrade is a no-op behaviorally.
        if executed:
            resp.executed_tool_calls = executed
        # #2675: preserve the marker-bound pre-tool prose snapshot so the
        # non-streaming POST_RESPONSE narration check (kestrel_agent's #2675
        # assembly) sees the SAME pre-tool evidence the streaming path
        # captures. This is NOT ``content`` (which is the full pre+post-tool
        # turn); it is the clean prose emitted before the first inline tool.
        # Attached only when an inline tool actually fired.
        if executed and pre_tool_prose is not None:
            resp.pre_tool_prose = pre_tool_prose
        return resp

    async def get_streaming_response(
        self,
        client: Any,
        model: str,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        response_format: Optional[Type[BaseModel]] = None,
        **kwargs,
    ) -> AsyncIterator[Union[str, LLMResponse]]:
        """Yield plain text and one terminal response from the canonical stream."""
        kwargs = {**kwargs, "tool_executor": None}
        async with aclosing(self._plain_stream(
            client=client, model=model, messages=messages, tools=tools,
            response_format=response_format, **kwargs,
        )) as stream:
            async for item in stream:
                yield item

    async def get_streaming_response_with_tools(
        self,
        client: Any,
        model: str,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        response_format: Optional[Type[BaseModel]] = None,
        **kwargs,
    ) -> AsyncIterator[Union[str, ThinkingDelta, ToolCallStarted, LLMResponse]]:
        session_id = kwargs.get("session_id")
        tool_executor = kwargs.get("tool_executor")
        cancel_token = kwargs.get("cancel_token")
        keep_trailing_system = bool(kwargs.get("keep_trailing_system"))
        eager_images = kwargs.get("eager_images")
        image_options = {"eager_images": eager_images} if eager_images else {}
        if kwargs.get("eager_image_message_end") is not None:
            image_options["eager_image_message_end"] = kwargs["eager_image_message_end"]
        idx = 0
        # This is the canonical usage-bearing stream for both tool and plain
        # callers.  The retry helper already bypasses retries when ``tools`` is
        # truthy, so tool-call semantics remain unchanged while text-only
        # callers retain the safe pre-output idle retry of get_streaming_response.
        async with owned_execution_stream(self, self._run_turn_with_retry(
            model, messages, tools, session_id, tool_executor,
            cancel_token=cancel_token,
            keep_trailing_system=keep_trailing_system,
            **({"codex_prompt_turn": kwargs["codex_prompt_turn"]}
               if kwargs.get("codex_prompt_turn") is not None else {}),
            **image_options,
        )) as _owned_forwarder_3570:
            async for ev in _owned_forwarder_3570:
                if "text" in ev:
                    yield ev["text"]
                elif "thinking" in ev:
                    yield ThinkingDelta(ev["thinking"], provider="codex")
                elif "tool_call" in ev:
                    tc = ev["tool_call"]
                    yield ToolCallStarted(idx, tc.id or None, tc.name or None)
                    idx += 1
                elif "final" in ev:
                    content, tcs, usage = ev["final"]
                    resp = attach_stop_reason(LLMResponse(
                        content=content,
                        tool_calls=tcs,
                        input_tokens=usage.get("input_tokens"),
                        output_tokens=usage.get("output_tokens"),
                        total_tokens=usage.get("total_tokens"),
                        cache_read_input_tokens=usage.get("cache_read_input_tokens"),
                    ), ev.get("stop_reason"))
                    resp.model = ev.get("model")
                    executed = ev.get("executed") or []
                    if executed:
                        resp.executed_tool_calls = executed
                    yield resp

    async def list_models(self, client: Any = None) -> List[ModelInfo]:
        """Discover this account's current serveable models from app-server."""
        app = self._app_server()
        catalog = await self._load_live_codex_models(app)
        try:
            await self._read_effective_codex_config(app, self._resolve_thread_cwd())
            self._publish_codex_models(catalog)
        except (Exception, asyncio.CancelledError):
            self._model_catalog_invalidated = True
            raise
        return self._visible_codex_models(catalog)

    def current_catalog_models(self, *, max_age: Optional[float] = None) -> Optional[list[ModelInfo]]:
        """Project the same verified snapshot used by explicit plan pins."""
        membership = self.live_model_membership()
        if membership is None:
            return None
        if max_age is not None and time.monotonic() - self._model_catalog_published_at >= max_age:
            return []
        return self._visible_codex_models() if membership else []

    def invalidate_model_catalog(self) -> None:
        """Discard the use of a snapshot whose discovery failed admission."""
        self._model_catalog_invalidated = True

    async def _load_live_codex_models(
        self, app: CodexAppServerClient, cancel_token: Optional[CancelToken] = None,
    ) -> _CodexModelCatalog:
        try:
            await app.ensure_started()
            return await await_or_cancelled(self._read_codex_models(app), cancel_token)
        except (Exception, asyncio.CancelledError):
            self._model_catalog_invalidated = True
            raise

    def _visible_codex_models(self, catalog: Optional[_CodexModelCatalog] = None) -> List[ModelInfo]:
        from .model_metadata import ModelCategory

        out: List[ModelInfo] = []
        for entry in catalog.models if catalog is not None else self._read_codex_models_cache():
            if not isinstance(entry, dict):
                continue
            if entry.get("visibility") != "list":
                continue
            slug = entry.get("slug")
            if not slug:
                continue
            priority = entry.get("priority")
            is_featured = isinstance(priority, (int, float)) and priority <= 10
            out.append(ModelInfo(
                id=slug,
                provider="openai",
                display_name=entry.get("display_name") or slug,
                category=ModelCategory.CHAT,
                is_featured=is_featured,
                is_hidden=False,
                supports_tools=True,
                supports_streaming=True,
            ))
        return out

    async def _refresh_codex_models(self, app: CodexAppServerClient) -> _CodexModelCatalog:
        catalog = await self._read_codex_models(app)
        self._publish_codex_models(catalog)
        return catalog

    async def _read_codex_models(self, app: CodexAppServerClient) -> _CodexModelCatalog:
        runtime = self._app_server_runtime(app)
        rows = await read_codex_model_list(app)
        if isinstance(app, CodexAppServerClient) and (runtime is None or app.thread_runtime != runtime):
            raise CodexAppServerRuntimeChanged("Codex process changed during model discovery")
        if not rows:
            raise CodexAppServerError("model/list returned no models for openai:plan")
        catalog: List[Dict[str, Any]] = []
        for row in rows:
            slug = row.get("model") or row.get("id")
            if not isinstance(slug, str) or not slug:
                raise CodexAppServerError("model/list returned a model without an id")
            catalog.append({
                "slug": slug,
                "display_name": row.get("displayName") or slug,
                "visibility": "hide" if row.get("hidden") else "list",
                "priority": row.get("priority"),
            })
        return _CodexModelCatalog(rows=rows, models=catalog, runtime=runtime)

    def _publish_codex_models(self, catalog: _CodexModelCatalog) -> None:
        from .model_cache import get_shared_model_cache

        if catalog.runtime is not None and self._app_server_runtime(self._client) != catalog.runtime:
            raise CodexAppServerRuntimeChanged("Codex process changed before model catalog publication")
        get_shared_model_cache().snapshot()
        self._model_catalog = catalog.models
        self._live_model_rows = catalog.rows
        self._model_catalog_loaded = True
        self._model_catalog_invalidated = False
        self._model_catalog_published_at = time.monotonic()
        self._model_catalog_runtime = catalog.runtime
        self.model_catalog_failure = None

    def _read_codex_models_cache(self) -> List[Dict[str, Any]]:
        """Current process's model snapshot (legacy accessor for callers)."""
        return self._model_catalog

    def _codex_serveable_slugs(self) -> set:
        """Every model slug the account's codex can run (any visibility).

        The 400 "model is not supported" rejection fires for slugs ABSENT from
        this set (e.g. ``gpt-5.5-pro``), so serveability is membership here —
        including ``visibility=="hide"`` codex-internal models. Empty set before
        the live catalog has loaded.
        """
        return {
            e["slug"]
            for e in self._read_codex_models_cache()
            if isinstance(e, dict) and e.get("slug")
        }

    def _effective_model_param(
        self, model: Optional[str], catalog: Optional[_CodexModelCatalog] = None,
    ) -> Optional[str]:
        """Final guard before a model reaches codex (the choke-point).

        Refuse an explicit model absent from the running process's catalog.
        """
        m = self._model_param(model)
        if m is None:
            return None
        serveable = (
            {entry["slug"] for entry in catalog.models} if catalog is not None
            else self._codex_serveable_slugs()
        )
        if (catalog is not None or self._model_catalog_loaded) and m not in serveable:
            raise CodexAppServerError(
                f"codex model {m!r} is not in this account's live openai:plan "
                f"catalog {sorted(serveable)}; refusing a silent model change."
            )
        return m

    def _codex_default_model(self, catalog: Optional[_CodexModelCatalog] = None) -> Optional[str]:
        for row in catalog.rows if catalog is not None else self._live_model_rows:
            if row.get("isDefault") is True:
                slug = row.get("model") or row.get("id")
                if isinstance(slug, str) and slug:
                    return slug
        return None

    def _codex_hinted_model(self, catalog: Optional[_CodexModelCatalog] = None) -> Optional[str]:
        if not self._selection_hints:
            return None
        from .model_selection import _match_model_selection_hint

        match = _match_model_selection_hint(
            self._visible_codex_models(catalog), self._selection_hints,
        )
        return match.id if match else None

    def current_auto_model(self) -> Optional[str]:
        """Best available model identity for synchronous context budgeting."""
        membership = self.live_model_membership()
        if not membership:
            return None
        hinted = self._codex_hinted_model()
        if hinted:
            return hinted
        if not self._codex_config_known:
            return None
        if self._configured_codex_model:
            return self._configured_codex_model if self._configured_codex_model in membership else None
        return self._codex_default_model()

    def live_model_membership(self) -> Optional[set[str]]:
        """Return verified membership, empty if invalidated and None before discovery."""
        if self._model_catalog_invalidated or (
            isinstance(self._client, CodexAppServerClient) and not self._client._initialized
        ) or (
            self._model_catalog_runtime is not None
            and self._app_server_runtime(self._client) != self._model_catalog_runtime
        ):
            return set()
        return self._codex_serveable_slugs() if self._model_catalog_loaded else None

    def _model_supports_inline_system(self, model: Optional[str]) -> bool:
        """Whether an inline operator signal can ride this turn's model.

        Inline delivery uses the per-turn
        ``collaborationMode.settings.developer_instructions`` channel, and
        codex validates ``settings`` with a required ``model`` field. An
        ``auto``/``default`` route uses the current catalog's default if known.
        Turns with no nameable model use the user-visible notice. The operator-
        signal producer consults this (``supports_inline_system_for_next_route``)
        to decide delivery *before* peeling the trailing system turn, so a
        signal is never silently dropped. Mirrors the Anthropic adapter's
        model-gated ``_model_supports_inline_system``.
        """
        try:
            return (
                self._effective_model_param(model) or self._codex_hinted_model()
                or self._codex_default_model()
            ) is not None
        except CodexAppServerError:
            return False

    def contribute_system_prompt(
        self, model_id: str, base: Optional[str]
    ) -> Optional[str]:
        return prepend_gpt5_overlay(base, model_id)

    def _format_turn_prompt(self, model, messages, *, keep_trailing_system):
        instructions, inputs, developer = _extract_instructions_and_input(
            messages, keep_trailing_system=keep_trailing_system,
        )
        return self.contribute_system_prompt(model, instructions), inputs, developer

    def prompt_budget_messages(
        self, model, messages, *, keep_trailing_system, tools, session_id=None, prompt_turn=None,
    ):
        """Measure the same thread instructions and developer notice sent by Codex."""
        instructions, inputs, developer = self._format_turn_prompt(
            model, messages, keep_trailing_system=keep_trailing_system,
        )
        cached = self._session_threads.get(session_id) if session_id else None
        reusable = False
        if cached and prompt_turn is not None:
            fingerprint = self._fingerprint_for_turn(
                prompt_turn.settings, instructions, self.prompt_budget_tools(tools),
                prompt_turn.catalog.runtime,
            )
            reusable = cached[1] == fingerprint
        turn_input = _build_turn_input(inputs, fresh_thread=not reusable)
        return self._turn_budget_messages(instructions, turn_input, developer)

    @staticmethod
    def prompt_budget_tools(tools):
        """Return the dynamic tool schemas registered with the serving thread."""
        return _convert_tools_to_codex_dynamic_tools(tools)

    @staticmethod
    def _turn_budget_messages(instructions, turn_input, developer):
        inputs = [{"role": "user", "content": turn_input}]
        if instructions:
            inputs.insert(0, {"role": "system", "content": instructions})
        if developer:
            inputs.append({"role": "developer", "content": developer})
        return inputs

    def cost_per_1m_tokens(self) -> Optional[Dict[str, float]]:
        return {"input": 0.0, "output": 0.0}

    def substrate_type(self) -> Optional[str]:
        return "gpt"

    def display_name(self) -> Optional[str]:
        return "OpenAI Codex (plan)"

    def key_env_var(self) -> Optional[str]:
        # Auth is delegated to the codex binary's ~/.codex/auth.json.
        return None

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None
