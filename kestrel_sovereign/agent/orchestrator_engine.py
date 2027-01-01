"""
Orchestrator engine mixin for tool execution and response handling.

Extracted from kestrel_agent.py — handles the core orchestrator loop:
- Tool execution with hook enforcement (PRE/POST_TOOL_USE)
- Non-streaming orchestrator response handling
- Streaming orchestrator response handling
- Message pruning for context pressure management
- Diminishing returns detection (stop loops producing negligible output)
- Context analysis: duplicate detection and token attribution by source
"""

import asyncio
import contextvars
import json
import logging
import os
import re
import sys
import time
import uuid
from contextlib import AbstractAsyncContextManager, aclosing, contextmanager, nullcontext
from copy import deepcopy
from dataclasses import dataclass
from typing import (
    Any,
    AsyncIterator,
    Awaitable,
    Callable,
    Dict,
    Iterator,
    List,
    Mapping,
    Optional,
    Tuple,
    TypeVar,
    Union,
)

from kestrel_sdk.hooks.base import HookEvent, HookInput
from kestrel_sdk.llm import ToolCallStarted
from kestrel_sdk.resources import ResourceConflict, ResourceOutcomeUnknown, ResourceUnsupported, observed_outcome_unknown
from kestrel_sdk.tools import DeferredToolResult
from kestrel_sdk.tools.base import ToolSchema
from kestrel_sovereign.hooks.decision_gate import feature_dispatch_scope, host_approval_scope
from kestrel_sovereign.tools.native_action import (
    NativeActionInvocation, action_audit, action_parameter_audit, snapshot_action_context,
)

from kestrel_sovereign._async_ownership import (
    OwnedTaskHandoff,
    OwnedTaskOutcome,
    await_owned_task,
    create_owned_task,
    gather_owned,
    raise_owned_outcome,
)
from kestrel_sovereign.a2a.stores.unified.observability_store import (
    ToolDispatchEntry,
    infer_tool_result_status,
    tool_result_size_bytes,
)
from kestrel_sovereign.agent.context_stages import (
    ClippedQuestion, PinnedSummary, fit_latest_reply, latest_exchange, opens_exchange,
    prune_around_pinned_summary, settle_opening,
)
from kestrel_sovereign.agent.direct_tool_arguments import (
    ToolArgumentRewriteError,
    hook_rewrite_argument_error,
    normalize_direct_tool_arguments,
)
from kestrel_sovereign.llm.adapter import (
    InlineToolOutcome,
    RepairInstruction,
    ToolInputSuspensionResponse,
    LLMResponse,
    ThinkingDelta,
    tool_call_history_entry,
)
from kestrel_sovereign.llm.call_progress import (
    FIRST_TOKEN_PHASE,
    INTER_CHUNK_PHASE,
    NON_STREAMING_PHASE,
    AttemptInactivityTimeout,
    call_progress_listener,
)
from kestrel_sovereign.llm.generation_gate import failure_summary, judge_generation
from kestrel_sovereign.llm.invocation_context import LLMInvocationContext
from kestrel_sovereign.llm.output_ceiling import IncompleteGenerationError
from kestrel_sovereign.turn_completion import (
    confirm_unfinished,
    confirms_complete,
    repair_addition,
    settle_repaired_content,
    turn_completion_repair_prompt,
)
from kestrel_sovereign.agent.invocation import (
    current_invocation_effect_checkpoint,
    current_invocation_id,
    mark_current_invocation_effect_completed,
)

# Re-use streaming.py's in-band sentinel builders for follow-up
# ToolCallStarted events so the chat UI's revise-on-tool semantic
# applies uniformly to first-level AND multi-iteration tool calls
# (codex P1 on PR #1346: follow-up pre-tool prose was streamed without
# the honesty-layer clear).
from kestrel_sovereign.agent.parts import (
    bind_part_collector,
    build_part_sentinel,
    current_part_collector,
    current_tool_publication_context,
    drain_parts,
    sanitize_part,
)
from kestrel_sovereign.agent.streaming import (
    _STRICT_AUDIT_TOOL_BATCH_CHECKPOINT_METADATA,
    INCOMPLETE_GENERATION_TOOL_BATCH_CHECKPOINT,
    STRICT_AUDIT_CANCELLED_TOOL_BATCH_CHECKPOINT,
    _build_revise_sentinel,
    _build_tool_sentinel,
    _stopped_generation,
)
from kestrel_sovereign.execution_custody import (
    ExecutionAuthorityError,
    ToolAuditUnconfirmedError,
    is_tool_execution_terminal_error,
    execution_cleanup_debts,
    execution_commit_outcome,
    execution_terminal_error,
    retained_execution_error,
    is_execution_control_error,
    require_execution_work,
)
from kestrel_sovereign.hooks.decision_gate import (
    arguments_refusal,
    call_check_scope,
    decided_tool_input,
    dispatch_approval_refusal,
    evaluate_blocking_decision,
)
from kestrel_sovereign.logging_config import (
    content_log_summary,
    exception_frames,
    exception_log_summary,
)
from kestrel_sovereign.agent.tool_allowlist import (
    ToolCallContext,
    allowlist_evidence,
    begin_tool_call,
    record_tool_acceptance,
    tool_call_scope,
)
from kestrel_sovereign.security.input_guardrails import validate_tool_arguments
from kestrel_sovereign.security.tool_audit import (
    ACTION_TOOL_RESOLUTION,
    ACTION_TOOL_VALIDATION,
    record_tool_rejection,
)
from kestrel_sovereign.storage.privacy_wrapper import (
    held_transition_reentry_token,
)
from kestrel_sovereign.telemetry import (
    KESTREL_AGENT_NAME,
    KESTREL_SESSION_ID,
    OI_SPAN_KIND,
    OI_SPAN_KIND_CHAIN,
    optional_span,
    # One definition of "is this an actual session?", shared with the LLM and
    # signal-dispatch spans that stamp the same value (#2940).
    real_session_id,
)
from kestrel_sovereign.tools.execution_outcome import (
    TOOL_OUTCOME_UNCONFIRMED,
    TOOL_PRECONDITION_CHANGED,
    _HostToolFailure,
    _PreconditionFailedToolResult,
    _PrivateToolResult,
    _UnconfirmedToolResult,
)
from kestrel_sovereign.turn_scope import capture_turn_scope

# These constants are also defined in kestrel_agent.py — import from there at
# runtime so that env-var overrides are respected.  The mixin accesses them via
# module-level names; kestrel_agent.py re-exports them.
MAX_TOOL_ITERATIONS = None  # set by _init_constants()
MAX_TOOL_RESULT_CHARS = None
CONTEXT_RESERVE_FRACTION = None
KESTREL_DIMINISHING_THRESHOLD = None
KESTREL_MAX_LOW_DELTA = None
KESTREL_BUDGET_STOP_PCT = None
MAX_TOOL_CONCURRENCY = int(os.environ.get("KESTREL_MAX_TOOL_CONCURRENCY", "10"))

# Last-resort context window for orchestrator pruning when neither the LLM
# service nor the model catalogue can name one. Only reached after an explicit
# warning naming the model that failed to resolve — never as a silent default.
_DEFAULT_ORCHESTRATOR_CONTEXT_LIMIT = 131072

# Error classes for a call its arguments refused: the input guardrail's
# (``validate_tool_arguments``) and the direct-tool argument check's
# (``normalize_direct_tool_arguments``). Both errors name the caller's
# arguments, so the model gets the error and a log line gets this class and
# its ``content_log_summary`` (#3919).
_TOOL_VALIDATION_ERROR = "ToolValidationError"
_TOOL_ARGUMENT_ERROR = "ToolArgumentError"

# Inactivity watchdog for every streamed orchestrator LLM call: the turn's
# first ``stream_with_tool_detection`` (#3552) and each tool-loop follow-up, so
# a hung upstream (anthropic 429 backoff, network blip, frozen provider queue,
# a local model still loading) surfaces as a visible failure instead of silent
# dead air. It fires after this many seconds WITHOUT provider progress (#3300)
# — re-armed on every stream item and on every provider event the adapter
# reports that yields none (#3357) — so a long but progressing response is
# never killed, and it applies PER call, so a long multi-iteration turn isn't
# either. See ``LLMCallWatchdog``.
ORCHESTRATOR_TURN_TIMEOUT_SECS = float(
    os.environ.get("KESTREL_ORCHESTRATOR_TURN_TIMEOUT_SECS", "180")
)

_T = TypeVar("_T")


class LLMCallInactivityTimeout(IncompleteGenerationError):
    """An orchestrator LLM call went its whole inactivity bound without progress.

    ``provider`` and ``model`` name the attempt the call was waiting on when
    it was abandoned, or are ``None`` if no provider attempt had started.
    """

    def __init__(
        self,
        timeout: float,
        *,
        provider: Optional[str] = None,
        model: Optional[str] = None,
    ) -> None:
        self.timeout = timeout
        self.provider = provider
        self.model = model
        self.summary = f"timeout after {int(timeout)}s"
        super().__init__(
            f"LLM call produced nothing for {timeout:g}s and was abandoned"
        )


class LLMCallWatchdog:
    """The inactivity bound on one orchestrator LLM call.

    One code path for every call a turn makes (#3552): its first call, each
    tool-loop follow-up, and the premature-yield repair, streamed or not. The
    bound re-arms on every sign of progress, so a response that is still
    arriving is never cut however long it runs (#3300). A call that goes
    ``timeout`` seconds without progress, including before its first, has its
    pending wait cancelled, which closes the provider request, and raises
    :class:`LLMCallInactivityTimeout`.

    * :meth:`watch` bounds a streamed call. Each item it yields is progress,
      and so is each provider event its adapter reports that yields no item
      (#3357): a tool call's arguments, held until the call is whole, or
      thinking that is not displayed.
    * :meth:`call` bounds a non-streaming call, which yields nothing until it
      returns. Its progress is what the adapter reports while the answer
      arrives; a call whose adapter reports none is bounded as a whole.

    Reported progress travels on :mod:`kestrel_sovereign.llm.call_progress`,
    never in the stream, so it re-arms the bound without reaching a consumer.
    The same channel names the route and model each attempt waits on, so a
    call abandoned on its bound is logged at WARNING with the provider that
    went silent (#2658). Starting an attempt is not progress.

    Only time spent waiting on the provider counts. Time the consumer spends
    on an item does not, and neither does an inline tool the provider is
    waiting on (:meth:`tool_running`): an adapter that runs tools inside the
    call (the codex app-server) is silent for as long as the tool takes.

    A call that falls back across routes is timed per candidate (#1968). The
    service hands each candidate attempt of the call to this watchdog
    (:meth:`attempt_stream`, :meth:`attempt_call`), which bounds it by that
    candidate's own route (:meth:`attempt_timeout`): a streamed attempt by
    its wait for its first item and then by each wait between items, a
    non-streaming one by its silence until it answers. While an attempt is
    awaited its bound replaces the call's. An attempt that goes its bound
    without progress raises
    :class:`~kestrel_sovereign.llm.call_progress.AttemptInactivityTimeout`
    inside the dispatch loop, which moves on to its next admitted candidate
    as after any other failure. So a hung cloud primary still fails at the
    short bound, and a slow local fallback runs to its own route's. The
    call's bound covers what happens outside the attempts.
    """

    def __init__(
        self,
        timeout: float,
        *,
        attempt_timeout: Optional[Callable[[Mapping[str, Any]], float]] = None,
    ) -> None:
        self.timeout = timeout
        self._attempt_timeout = attempt_timeout
        # The bounds armed on the call's task, innermost last. Only the
        # innermost runs; each one it encloses is suspended until it ends.
        self._deadlines: List[Tuple[asyncio.Timeout, float]] = []
        self._owner: Optional[asyncio.Task] = None
        self._tools_running = 0
        self._provider: Optional[str] = None
        self._model: Optional[str] = None

    @classmethod
    def for_call(
        cls,
        llm_service: Any,
        *,
        model_override: Optional[str],
        force_local_only: bool,
        streaming: bool = True,
    ) -> "LLMCallWatchdog":
        """The watchdog for one call, never firing before its LLM client would.

        #1966: a slow local route (e.g. GLM via llama_cpp with a large
        timeout) lifts the bound to that route's own request timeout, so the
        route ``timeout`` is the single knob. Scoped to THIS call's candidate
        routes (the resolution the dispatch will use), so an explicit cloud
        selection in a mixed deployment keeps the default.

        A non-streaming call (``streaming=False``) whose adapter reports no
        progress is silent until it answers, so its client's own timeout is
        the earliest point a hang can be told from a long answer: every
        candidate's timeout lifts its bound, cloud routes included.

        Each candidate attempt is bounded by the same rule applied to that
        candidate alone (#1968): the default, lifted to the candidate's
        client timeout when it is a local route, or when the call does not
        stream.
        """
        floor = ORCHESTRATOR_TURN_TIMEOUT_SECS
        timeout = floor
        try:
            candidates, _ = llm_service.resolve_provider_routing(
                model_override=model_override,
                force_local_only=force_local_only,
            )
            if streaming:
                route_timeout = llm_service.effective_request_timeout(candidates)
            else:
                route_timeout = llm_service.effective_request_timeout(
                    candidates, completion_only=True,
                )
            if route_timeout and route_timeout > timeout:
                timeout = route_timeout
        except Exception:
            # Routing that cannot be resolved here fails again, loudly, in the
            # call itself; the default bound still applies to it.
            pass

        def attempt_timeout(route: Mapping[str, Any]) -> float:
            if streaming:
                lifted = llm_service.effective_request_timeout([route])
            else:
                lifted = llm_service.effective_request_timeout(
                    [route], completion_only=True,
                )
            return lifted if lifted and lifted > floor else floor

        return cls(timeout, attempt_timeout=attempt_timeout)

    @classmethod
    async def bound_completion(
        cls,
        llm_service: Any,
        pending: Awaitable[_T],
        *,
        model_override: Optional[str] = None,
    ) -> _T:
        """Await a non-streaming call a turn makes outside its model loop.

        The genesis audit, the bootstrap SOUL.md generation, the compaction
        and ``!context`` summaries and ``!context query`` hold a turn (or
        every first turn) just as cognition does, so they carry the same
        bound as its calls (#2658). The bound is resolved for the routes the
        call itself selects: pass the ``model_override`` it was given.
        """
        watchdog = cls.for_call(
            llm_service, model_override=model_override, force_local_only=False,
            streaming=False,
        )
        return await watchdog.call(pending)

    async def watch(self, stream: AsyncIterator[Any]) -> AsyncIterator[Any]:
        """Yield ``stream``'s items, bounding the wait for each one."""
        iterator = stream.__aiter__()
        try:
            while True:
                try:
                    item = await self._bounded(iterator.__anext__())
                except StopAsyncIteration:
                    return
                yield item
        finally:
            aclose = getattr(iterator, "aclose", None)
            if aclose is not None:
                await aclose()

    async def call(self, pending: Awaitable[_T]) -> _T:
        """Await the non-streaming call ``pending``, bounding its silence."""
        return await self._bounded(pending)

    def _owns_current_source(self) -> bool:
        from kestrel_sovereign._async_ownership import owned_iterator_parent_tasks
        return (
            asyncio.current_task() is self._owner
            or self._owner in owned_iterator_parent_tasks()
        )

    async def _bounded(self, pending: Awaitable[_T]) -> _T:
        self._owner = asyncio.current_task()
        deadline = asyncio.timeout(None)
        try:
            async with deadline:
                with self._innermost(deadline, self.timeout), call_progress_listener(
                    self._rearm, self._attempting, self,
                ):
                    return await pending
        except TimeoutError as exc:
            if not deadline.expired():
                raise
            if self._provider is None:
                waiting_on = "no provider attempt had started"
            else:
                waiting_on = f"provider {self._provider}, model {self._model}"
            logging.warning(
                "[ORCHESTRATOR] LLM call produced nothing for %ss (%s); "
                "abandoning it as a failed attempt", self.timeout, waiting_on,
            )
            raise LLMCallInactivityTimeout(
                self.timeout, provider=self._provider, model=self._model,
            ) from exc

    def attempt_timeout(self, route: Mapping[str, Any]) -> float:
        """The bound, in seconds, on one attempt at candidate ``route``."""
        if self._attempt_timeout is None:
            return self.timeout
        return self._attempt_timeout(route)

    def attempt_stream(
        self,
        route: Mapping[str, Any],
        provider: str,
        model: str,
        stream: AsyncIterator[Any],
    ) -> AsyncIterator[Any]:
        """``stream``, a streamed attempt at candidate ``route``, its time to
        its first item and each wait between items bounded by the route."""
        if not self._owns_current_source():
            # Not this call's attempt: an inline tool's own model call, on
            # the task its transport runs the tool on.
            return stream
        return self._watch_attempt(
            stream, self.attempt_timeout(route), provider=provider, model=model,
        )

    async def attempt_call(
        self,
        route: Mapping[str, Any],
        provider: str,
        model: str,
        pending: Awaitable[_T],
    ) -> _T:
        """Await ``pending``, a non-streaming attempt at candidate ``route``,
        bounding its silence by the route."""
        if not self._owns_current_source():
            return await pending
        return await self._bounded_attempt(
            pending, self.attempt_timeout(route),
            provider=provider, model=model, phase=NON_STREAMING_PHASE,
        )

    async def _watch_attempt(
        self,
        stream: AsyncIterator[Any],
        limit: float,
        *,
        provider: str,
        model: str,
    ) -> AsyncIterator[Any]:
        iterator = stream.__aiter__()
        phase = FIRST_TOKEN_PHASE
        try:
            while True:
                try:
                    item = await self._bounded_attempt(
                        iterator.__anext__(), limit,
                        provider=provider, model=model, phase=phase,
                    )
                except StopAsyncIteration:
                    return
                phase = INTER_CHUNK_PHASE
                yield item
        finally:
            aclose = getattr(iterator, "aclose", None)
            if aclose is not None:
                await aclose()

    async def _bounded_attempt(
        self,
        pending: Awaitable[_T],
        limit: float,
        *,
        provider: str,
        model: str,
        phase: str,
    ) -> _T:
        deadline = asyncio.timeout(None)
        try:
            async with deadline:
                with self._innermost(deadline, limit):
                    return await pending
        except TimeoutError as exc:
            if not deadline.expired():
                raise
            logging.warning(
                "[ORCHESTRATOR] LLM call produced nothing for %gs (provider %s, "
                "model %s, phase %s); abandoning this candidate as a failed "
                "attempt", limit, provider, model, phase,
            )
            raise AttemptInactivityTimeout(
                provider=provider, model=model, phase=phase, timeout=limit,
            ) from exc

    @contextmanager
    def _innermost(self, deadline: asyncio.Timeout, limit: float) -> Iterator[None]:
        """Make ``deadline``, re-armed to ``limit``, the bound in force,
        suspending the one it encloses until it ends."""
        if self._deadlines:
            enclosing, _ = self._deadlines[-1]
            if not enclosing.expired():
                enclosing.reschedule(None)
        entry = (deadline, limit)
        self._deadlines.append(entry)
        self._rearm()
        try:
            yield
        finally:
            self._deadlines.remove(entry)
            # The enclosing bound resumes with its whole window: nothing it
            # bounds was waiting while the inner bound ran.
            self._rearm()

    def _attempting(self, provider: str, model: str) -> None:
        # While an inline tool runs the call is not waiting on its provider,
        # so an attempt reported then is the tool's own nested call.
        if self._tools_running:
            return
        self._provider = provider
        self._model = model

    @contextmanager
    def tool_running(self) -> Iterator[None]:
        """Suspend the bound while an inline tool runs inside the call."""
        self._tools_running += 1
        self._rearm()
        try:
            yield
        finally:
            self._tools_running -= 1
            self._rearm()

    def _rearm(self) -> None:
        if not self._deadlines:
            return
        pending, limit = self._deadlines[-1]
        if pending.expired():
            return
        if self._tools_running:
            pending.reschedule(None)
        else:
            pending.reschedule(asyncio.get_running_loop().time() + limit)

CONTINUATION_INTENT_RE = re.compile(
    r"\b("
    r"let me|i(?:'ll| will| am going to)|"
    r"one moment|hang on|checking|calling|running|searching|looking up"
    r")\b.{0,80}\b("
    r"check|look|search|call|run|fetch|inspect|open|query|verify|use|try|"
    r"github|tool|cli|browser|file|repo|issue|database|db"
    r")\b",
    re.IGNORECASE | re.DOTALL,
)

# Some models (notably Anthropic-family) occasionally emit tool-call *syntax*
# as literal assistant TEXT instead of as a structured ``tool_use`` block —
# e.g. ``<function_calls><invoke name="todo_add">…</invoke></function_calls>``
# or a bare ``<invoke name="…">``/``<tool_call>{…}</tool_call>``. When that
# happens the framework sees only text: no tool runs, yet the model often
# narrates fabricated success ("got ID 4 … no errors"). Detect the textual
# form so the same repair turn that handles a narrated-but-uncalled tool also
# nudges the model to re-emit the call as a real structured tool_use.
#
# The pattern requires an actual *invocation shape*, not a bare tag mention, so
# answers that merely DISCUSS this markup ("the `<invoke>` tag", "`<tool_call>`
# syntax") don't trip it: an ``<invoke>``/``<tool_use>`` carrying a ``name=``
# attribute, a ``<function_calls>`` wrapper immediately enclosing an
# ``<invoke>``, or a ``<tool_call>`` opening a JSON/named payload. Callers also
# strip fenced/inline code first (see ``_tool_call_emitted_as_text``) so
# documentation examples in code blocks are exempt.
TOOL_CALL_AS_TEXT_RE = re.compile(
    r"<\s*invoke\b[^>]*\bname\s*="
    r"|<\s*tool_use\b[^>]*\bname\s*="
    r"|<\s*function_calls\s*>\s*<\s*(?:invoke|tool_call|tool_use)\b"
    r"|<\s*tool_call\s*>\s*[\{\"]",
    re.IGNORECASE | re.DOTALL,
)

# Fenced ```code``` blocks and inline `code` spans are stripped before the
# tool-call-as-text check: a model making a real (mis-emitted) call writes the
# markup raw, whereas documentation/examples of the markup live in code.
_CODE_SPAN_RE = re.compile(r"```.*?```|~~~.*?~~~|`[^`]*`", re.DOTALL)

TURN_COMPLETION_REPAIR_PROMPT = turn_completion_repair_prompt("turn")

TOOL_CALL_AS_TEXT_REPAIR_PROMPT = """Your previous message contained tool-call markup (for example <function_calls>/<invoke>/<tool_call>) written as plain text. That is NOT a real tool call — nothing was executed, so any result you described was fabricated.

Make the call for real now using the structured tool-calling mechanism (emit an actual tool_use block), or, if no tool is needed, give the final answer with no tool-call markup. Do not write tool-call tags as text again."""


def _init_constants():
    """Lazily import constants from kestrel_agent to avoid circular imports."""
    global MAX_TOOL_ITERATIONS, MAX_TOOL_RESULT_CHARS, CONTEXT_RESERVE_FRACTION
    global KESTREL_DIMINISHING_THRESHOLD, KESTREL_MAX_LOW_DELTA, KESTREL_BUDGET_STOP_PCT
    if MAX_TOOL_ITERATIONS is None:
        from kestrel_sovereign import kestrel_agent as _ka
        MAX_TOOL_ITERATIONS = _ka.MAX_TOOL_ITERATIONS
        MAX_TOOL_RESULT_CHARS = _ka.MAX_TOOL_RESULT_CHARS
        CONTEXT_RESERVE_FRACTION = _ka.CONTEXT_RESERVE_FRACTION
        KESTREL_DIMINISHING_THRESHOLD = _ka.KESTREL_DIMINISHING_THRESHOLD
        KESTREL_MAX_LOW_DELTA = _ka.KESTREL_MAX_LOW_DELTA
        KESTREL_BUDGET_STOP_PCT = _ka.KESTREL_BUDGET_STOP_PCT


@dataclass
class IterationTracker:
    """Track consecutive low-output reasoning-only iterations for diminishing returns detection.

    Only counts iterations where the LLM produced no tool calls (reasoning-only).
    Iterations with tool calls are intentionally small text output and are not
    counted toward the diminishing returns threshold.
    """

    consecutive_low_delta: int = 0
    threshold: int = 500       # min output tokens per reasoning-only iteration
    max_low_delta: int = 5     # consecutive low-delta iterations before stop
    budget_stop_pct: int = 90  # stop if iteration > this % of max_iterations

    def record(self, response: LLMResponse) -> None:
        """Record an iteration's output and update the consecutive counter.

        Only reasoning-only iterations (no tool calls) are evaluated.
        Iterations where the LLM requested tool calls reset the counter.
        """
        if response.has_tool_calls:
            # Tool-call iterations are intentionally small — reset counter
            self.consecutive_low_delta = 0
            return

        output_tokens = response.output_tokens
        if output_tokens is None:
            # Fallback: estimate tokens from content length
            content_len = len(response.content or "")
            output_tokens = content_len // 4

        if output_tokens < self.threshold:
            self.consecutive_low_delta += 1
        else:
            self.consecutive_low_delta = 0

    def should_stop(self, iteration: int, max_iterations: int) -> bool:
        """Return True if the loop should stop due to diminishing returns."""
        # Check consecutive low-delta reasoning-only iterations
        if self.consecutive_low_delta >= self.max_low_delta:
            return True
        # Check budget exhaustion
        budget_limit = max_iterations * self.budget_stop_pct / 100
        if iteration >= budget_limit:
            return True
        return False


PREVIEW_HEAD_CHARS = 2000
PREVIEW_TAIL_CHARS = 500


def _build_persisted_preview(
    result_json: str, tool_name: str, original_len: int, *, cap: Optional[int] = None,
) -> str:
    """
    Build a preview for a large tool result.

    Includes the head and tail of the result so the agent sees both
    the beginning context and any trailing errors/summaries.

    Args:
        result_json: The full serialized tool result
        tool_name: Name of the tool that produced the result
        original_len: Original length in characters
        cap: Maximum length of the message, including the notice

    Returns:
        Preview string with head, tail, and size metadata
    """
    def compact_preview(limit: int) -> str:
        # Budget the notice for the largest possible omitted count.
        def notice(count: int) -> str:
            return f"[Incomplete: {count:,} chars omitted. No continuation.]\n"

        room = limit - len(notice(original_len))
        if room < 0:
            return "[Incomplete. No continuation.]"[:max(0, limit)]
        return notice(original_len - room) + result_json[:room]

    if original_len <= PREVIEW_HEAD_CHARS + PREVIEW_TAIL_CHARS:
        if cap is not None and original_len > cap:
            return compact_preview(cap)
        return result_json
    omitted = original_len - PREVIEW_HEAD_CHARS - PREVIEW_TAIL_CHARS
    preview = "\n".join([
        f"[Large tool output — {original_len:,} chars from {tool_name}]",
        "Incomplete. No continuation is available for this preview. "
        "Do not infer the missing text or repeat an action to recover it.",
        "",
        f"Preview (first {PREVIEW_HEAD_CHARS} chars):",
        result_json[:PREVIEW_HEAD_CHARS],
        "",
        f"... [{omitted:,} chars omitted] ...",
        "",
        f"Tail (last {PREVIEW_TAIL_CHARS} chars):",
        result_json[-PREVIEW_TAIL_CHARS:],
    ])
    if cap is not None and len(preview) > cap:
        return compact_preview(cap) if original_len > cap else result_json
    return preview


PRUNED_TOOL_RESULT_PREFIX = "[Tool result dropped for context pressure"


def _recorded_tool_result_status(content: str) -> str:
    """The outcome a tool message's content recorded about the call.

    Read through ``summarize_tool_result_for_audit``, the slim envelope the
    narration check reads, so the pruning stub and the honesty layer agree on
    which fields record an outcome. A ToolResult ``status`` is reported as
    written; a legacy ``success`` flag is ``ok`` or ``error``; a bare
    ``error`` is ``error``. Anything else, including content that is not a
    JSON object (a raw value, or the head/tail preview of an oversized
    result), recorded nothing readable here and is ``unknown``.
    """
    from kestrel_sdk.tools.result import ToolResultStatus
    from kestrel_sovereign.security.narration_check import (
        summarize_tool_result_for_audit,
    )

    try:
        envelope = summarize_tool_result_for_audit(json.loads(content))
    except (ValueError, RecursionError):
        return "unknown"
    status = envelope.get("status")
    if isinstance(status, str) and status in {m.value for m in ToolResultStatus}:
        return status
    success = envelope.get("success")
    if success is True:
        return ToolResultStatus.OK.value
    if success is False or envelope.get("error"):
        return ToolResultStatus.ERROR.value
    return "unknown"


def _pruned_tool_result_stub(content: str) -> str:
    """What replaces a tool result pruned for context pressure (#4076).

    It states the size that was dropped and that nothing was kept, and claims
    no outcome beyond the one the result recorded. The old stub said "Tool
    completed successfully", so a dropped read looked like a complete one
    (#3016).
    """
    return (
        f"{PRUNED_TOOL_RESULT_PREFIX}: was {len(content):,} chars. "
        "The content is not retained and cannot be reread. "
        f"Recorded status: {_recorded_tool_result_status(content)}.]"
    )


class ContextStats:
    """
    Incremental accumulator for context analysis.

    Records tool calls as they happen during dispatch, enabling O(1) status
    queries for duplicate detection and token attribution by source.

    Designed to be attached to the agent instance and reset on session change
    or context compaction.
    """

    def __init__(self):
        self._last_session_id: Optional[str] = None
        self.reset()

    def check_session(self, session_id: Optional[str]):
        """Reset stats if session has changed."""
        if session_id and session_id != self._last_session_id:
            if self._last_session_id is not None:
                logging.debug("[CONTEXT_STATS] Session changed, resetting stats")
            self._last_session_id = session_id
            self.reset()

    def reset(self):
        """Clear all accumulated stats. Call on session change or compaction."""
        # List of recorded tool calls in dispatch order
        self._calls: List[Dict[str, Any]] = []
        # Set of normalized signatures for duplicate detection
        self._seen_signatures: set = set()
        # Counts by tool name
        self._tool_counts: Dict[str, int] = {}
        # Total result chars by tool name (proxy for token cost)
        self._tool_result_chars: Dict[str, int] = {}
        # Duplicate call entries
        self._duplicates: List[Dict[str, Any]] = []

    @staticmethod
    def _normalize_input(tool_name: str, args: dict) -> str:
        """
        Build a normalized signature for duplicate detection.

        Normalizes file paths with os.path.abspath and strips whitespace
        on string values to catch near-duplicate calls.
        """
        normalized_args = {}
        for key, value in sorted(args.items()):
            if isinstance(value, str):
                stripped = value.strip()
                # Normalize anything that looks like a file path
                if "/" in stripped or "\\" in stripped:
                    try:
                        stripped = os.path.abspath(stripped)
                    except (ValueError, OSError):
                        pass
                normalized_args[key] = stripped
            else:
                normalized_args[key] = value
        return f"{tool_name}:{json.dumps(normalized_args, sort_keys=True)}"

    def record(self, tool_name: str, args: dict, result_chars: int):
        """
        Record a tool call. Called from _dispatch_tool_call at dispatch time.

        Args:
            tool_name: Name of the tool that was called.
            args: Arguments passed to the tool.
            result_chars: Character count of the serialized result.
        """
        signature = self._normalize_input(tool_name, args)
        is_duplicate = signature in self._seen_signatures
        self._seen_signatures.add(signature)

        entry = {
            "tool_name": tool_name,
            "input_summary": self._summarize_input(args),
            "result_chars": result_chars,
            "is_duplicate": is_duplicate,
            "call_index": len(self._calls),
        }
        self._calls.append(entry)

        # Update counters
        self._tool_counts[tool_name] = self._tool_counts.get(tool_name, 0) + 1
        self._tool_result_chars[tool_name] = (
            self._tool_result_chars.get(tool_name, 0) + result_chars
        )

        if is_duplicate:
            self._duplicates.append(entry)

    @staticmethod
    def _summarize_input(args: dict, max_len: int = 120) -> str:
        """Create a short human-readable summary of tool input args."""
        if not args:
            return "(no args)"
        parts = []
        for key, value in args.items():
            val_str = str(value)
            if len(val_str) > 60:
                val_str = val_str[:57] + "..."
            parts.append(f"{key}={val_str}")
        summary = ", ".join(parts)
        if len(summary) > max_len:
            summary = summary[: max_len - 3] + "..."
        return summary

    def get_analysis(self) -> Dict[str, Any]:
        """
        Return the accumulated analysis dict. O(1) — reads pre-computed data.

        Designed to be nested into the existing get_status() response.
        """
        total_calls = len(self._calls)
        duplicate_count = len(self._duplicates)
        total_result_chars = sum(self._tool_result_chars.values())

        # Build per-tool attribution
        attribution = {}
        for tool_name in self._tool_counts:
            chars = self._tool_result_chars.get(tool_name, 0)
            attribution[tool_name] = {
                "calls": self._tool_counts[tool_name],
                "result_chars": chars,
                "percent_of_total": (
                    round(chars / total_result_chars * 100, 1)
                    if total_result_chars > 0
                    else 0.0
                ),
            }

        # Sort attribution by result_chars descending
        sorted_attribution = dict(
            sorted(attribution.items(), key=lambda x: x[1]["result_chars"], reverse=True)
        )

        return {
            "total_tool_calls": total_calls,
            "unique_tool_calls": total_calls - duplicate_count,
            "duplicate_tool_calls": duplicate_count,
            "duplicate_percent": (
                round(duplicate_count / total_calls * 100, 1)
                if total_calls > 0
                else 0.0
            ),
            "total_result_chars": total_result_chars,
            "attribution_by_tool": sorted_attribution,
            "duplicates": [
                {
                    "tool_name": d["tool_name"],
                    "input_summary": d["input_summary"],
                    "call_index": d["call_index"],
                }
                for d in self._duplicates
            ],
        }


class ToolNotRegisteredError(ValueError):
    """A named tool is absent from the agent's enabled registry.

    This pre-execution lookup refusal is distinct from a tool-body failure.
    Once execution starts, ordinary exceptions, including ValueError, become
    ResourceOutcomeUnknown unless they carry a known resource precondition
    refusal or original terminal evidence. Reconcile unknown outcomes before
    retrying rather than assuming an argument correction is safe.
    """


def is_failure_envelope(result: Any) -> bool:
    """Whether ``result`` is a failure envelope from a tool or a subagent.

    Three shapes: a host failure marker (``_HostToolFailure``),
    ``{'success': False, ...}`` (codex's inline wrapper and a feature
    subagent's failure path), and a failed ToolResult serialized flat,
    ``{'status': 'error', 'error': ...}``. Anything else is not a failure.
    """
    from kestrel_sovereign.features.base import is_flat_toolresult_envelope

    if isinstance(result, _HostToolFailure):
        return True
    if not isinstance(result, dict):
        return False
    return result.get("success") is False or (
        is_flat_toolresult_envelope(result) and result.get("status") == "error"
    )


def _extract_inline_error_fields(result: Any) -> tuple[Optional[str], Optional[str]]:
    """Pull ``error_message`` / ``error_class`` out of an inline-executed
    tool's result envelope so the ``a2a_tool_dispatches`` row carries
    the same diagnostic shape as the orchestrator-dispatched path
    (which passes them explicitly via ``dispatch_meta``).

    Inline tools surface failures in a few common shapes — codex's
    inline wrapper writes ``{'success': False, 'error': '<repr>'}``;
    feature subagents return ``{'success': False, 'error': ...}`` too;
    a failed ToolResult serializes, via ``_serialize_tool_result``, to the
    flat ``{'status': 'error', 'error': ...}`` envelope. We honour those and
    otherwise return ``(None, None)`` so ``result_status`` inference at the
    SDK layer still drives the status column accurately.
    """
    if isinstance(result, _HostToolFailure):
        return result.message, result.error_class
    if is_failure_envelope(result):
        err = result.get("error")
        if isinstance(err, str) and err:
            return err, "InlineToolFailure"
        if err is not None:
            return str(err), "InlineToolFailure"
    return None, None


class _AuditedDeferredResult(_PrivateToolResult):
    """Single-use dispatch receipt; serialization carries only result data.

    An inline adapter's history recorder must not write a second dispatch for
    the same execution. The receipt belongs to the exact host, session and
    tool. Copies and public named-call returns are ordinary dictionaries.
    """

    def __init__(self, result, *, host, tool_name, session_id):
        super().__init__(result)
        self._host, self._tool_name = host, tool_name
        self._session_id = real_session_id(session_id)
        self._claimed = False

    def claim(self, host, tool_name, session_id):
        if (self._claimed or self._host is not host or self._tool_name != tool_name
                or self._session_id != real_session_id(session_id)):
            return False
        self._claimed = True
        return True


class _AuditedUnconfirmedToolResult(_AuditedDeferredResult, _UnconfirmedToolResult):
    """Unconfirmed delivery after the host acknowledged the original audit."""


def _discard_tool_supplied_receipt(result):
    """A tool-supplied marker cannot attest to its own enclosing execution."""
    if isinstance(result, (_AuditedDeferredResult, _HostToolFailure)):
        return dict(result)
    return result


def _mark_tool_dispatch_audited(dispatch_meta, bound_execution=None, *, status):
    if dispatch_meta is not None:
        dispatch_meta["audit_recorded"] = True
        dispatch_meta["status"] = status
    if bound_execution is not None:
        bound_execution.audit_recorded = True


def _record_tool_arguments(dispatch_meta, arguments, bound_execution=None):
    """Retain the exact hook decision arguments for normal and terminal audit.

    A rewrite or redaction must survive a refusal or an uncertain effect;
    recording the earlier input would undo the hook's decision (#3953).
    """
    if dispatch_meta is not None:
        dispatch_meta["arguments"] = arguments
    if bound_execution is not None:
        bound_execution.arguments = arguments


def _returned_tool_status(result, dispatch_meta) -> str:
    """The one outcome both audit tables record for a tool that returned (#3924).

    ``a2a_observability.success`` and ``a2a_tool_dispatches.result_status``
    are both written from this value: it is kept in ``dispatch_meta`` as the
    dispatch row's ``status_hint``. A deferred result's dispatch row was
    written before it returned, from the status recorded there.
    """
    status = dispatch_meta.get("status") if dispatch_meta else None
    if status is None:
        status = infer_tool_result_status(result)
        if dispatch_meta is not None:
            dispatch_meta["status"] = status
    return status


def _raise_terminal_tool_error(error, dispatch_meta):
    """An observer failure cannot relabel an already-confirmed tool effect."""
    if is_tool_execution_terminal_error(error):
        raise error
    if dispatch_meta is not None and dispatch_meta.get("audit_recorded"):
        raise ResourceOutcomeUnknown(
            "Tool completed and its dispatch was recorded, but final delivery failed. Do not replay",
        ) from error


async def _record_terminal_tool_dispatch(host, error, execution, dispatch_meta, **row):
    """Preserve the mandatory diagnostic row before propagating uncertainty."""
    if dispatch_meta.get("audit_recorded"):
        return
    from kestrel_sovereign.agent.tool_registry import _record_incomplete_tool_dispatch

    await _record_incomplete_tool_dispatch(host, execution, error=error, **row)
    _mark_tool_dispatch_audited(dispatch_meta, execution, status="error")


async def _run_tool_execution(host, operation, *, execution, dispatch_meta,
                             session_id, on_failure, on_terminal, recover_audited=False):
    """Protect the complete tool operation, through result delivery and audit.

    The supplied operation retains execution and completion before an
    error-recovering consumer can see its result. Nested stages may return
    to another protected operation; serialization, policy, required audit
    and final shaping must not reach an adapter outside that protection.
    """
    from kestrel_sovereign.tools.effect_journal import (
        current_tool_effect_turn, refused_before_effect, requires_tool_effect_reconciliation,
    )

    turn = current_tool_effect_turn(host)
    if turn is not None:
        turn.require_confirmed()
    try:
        if turn is not None:
            turn.require_effect_admission()
        result = await operation()
        if turn is not None:
            turn.require_confirmed()
        return result
    except BaseException as error:
        if execution.returned or (turn is not None and requires_tool_effect_reconciliation(error)):
            # All producers retain completion uncertainty before either an
            # inline recovery or terminal propagation can hide it from Root.
            # Required audit can become uncertain before a tool body starts.
            from kestrel_sovereign.tools.effect_journal import record_tool_effect_completion_failure

            error = record_tool_effect_completion_failure(host, error)
        if not isinstance(error, Exception):
            # Cancellation and process-control carriers retain the same
            # object after recording uncertainty; they are never tool replies.
            raise error
        if is_tool_execution_terminal_error(error):
            if execution.started:
                mark_current_invocation_effect_completed(session_id)
            if execution.started and observed_outcome_unknown(error) and not is_execution_control_error(error):
                try:
                    require_execution_work(host)
                    await on_terminal(error)
                except BaseException as audit_error:
                    raise execution_terminal_error(error, audit_error,
                        retain_originals=True, isolate_control_originals=True)
            raise error
        if not recover_audited:
            _raise_terminal_tool_error(error, dispatch_meta)
        # The same classification the effect journal settled the claim with.
        unknown = execution.returned or (
            execution.started and not isinstance(error, ResourceConflict)
            and not refused_before_effect(execution.effect_boundary, error)
        )
        if unknown:
            # Anti-repeat evidence must reach the owning turn before Stop can
            # prevent delivery of this failure. This is not business success.
            mark_current_invocation_effect_completed(session_id)
            require_execution_work(host)
        return await on_failure(error, unknown)


async def _execute_feature_subagent(host, feature, dispatch, arguments, *,
        selected_generation, validate_feature_registration, execution,
        dispatch_meta, audit_args, session_id,
        adapter, dispatch_start, dispatch_id):
    """Journal a custom dispatcher as one opaque effect.

    The canonical Core/SDK subagent loop owns its individual leaf claims.
    An override may perform effects outside those leaves, so its entire body
    needs the same native admission, uncertainty and audit boundary as a tool.
    Only the actual canonical bound implementation qualifies for leaf ownership.
    """
    from types import MethodType
    from kestrel_sovereign.features.base import Feature, stopped_before_dispatch
    from kestrel_sovereign.tools.effect_journal import execute_tool_effect

    native_loop = (type(dispatch) is MethodType
        and dispatch.__self__ is feature
        and dispatch.__func__ is Feature.execute_as_subagent)
    _record_tool_arguments(dispatch_meta, audit_args, execution)

    def validate():
        current = feature.execute_as_subagent
        same_dispatch = (current is dispatch or (
            type(current) is MethodType and type(dispatch) is MethodType
            and current.__self__ is dispatch.__self__
            and current.__func__ is dispatch.__func__))
        validate_feature_registration()
        if not same_dispatch:
            raise ResourceConflict("Original feature dispatcher registration changed")

    async def execute():
        execution.started = True
        result = await dispatch(**arguments)
        execution.returned = True
        return result

    async def operation():
        if native_loop:
            validate()
            result = await dispatch(**arguments, _validate_registration=validate,
                _dispatch_execution=execution, _dispatch_host=host)
            validate()
            return result
        # A custom dispatcher need not check Stop, and the turn may have been
        # stopped during any await on the way here, an approval's audit write
        # included. The journal asks at the last moment before the dispatcher
        # starts; a refusal starts nothing and settles NOT_EXECUTED (#4821).
        return await execute_tool_effect(host,
            registration=["feature_subagent", feature.name, feature.tool_name],
            arguments=audit_args, execute=execute,
            expected_generation=selected_generation, validate_registration=validate,
            refusal_before_start=lambda: stopped_before_dispatch(feature, host))

    async def failed(error, unknown):
        raise error

    return await _run_tool_execution(host, operation,
        execution=execution, dispatch_meta=dispatch_meta, session_id=session_id,
        on_failure=failed,
        on_terminal=lambda error: _record_terminal_tool_dispatch(
            host, error, execution, dispatch_meta, tool_name=feature.tool_name,
            adapter=adapter, args=audit_args, session_id=session_id,
            dispatch_start=dispatch_start, dispatch_id=dispatch_id))


async def _record_inline_tool_dispatch(host, entry, *, session_id, features_by_tool_name):
    """One recorder for both streaming and non-streaming inline history."""
    result = entry["result"]
    if isinstance(result, _AuditedDeferredResult) and result.claim(host, entry["name"], session_id):
        return
    args = entry["arguments"]
    adapter = "inline:" + OrchestratorEngineMixin._tool_call_adapter(
        host, entry["name"], features_by_tool_name,
    )
    error_message, error_class = _extract_inline_error_fields(result)
    await OrchestratorEngineMixin._log_tool_dispatch(
        host, tool_name=entry["name"], adapter=adapter,
        args=args if isinstance(args, dict) else {}, result=result,
        session_id=session_id, dispatch_start=time.time(),
        error_message=error_message, error_class=error_class,
        dispatch_id=entry.get("dispatch_id"),
    )


def _report_unwritten_dispatch(row, error) -> None:
    """The one report of a dispatch row its write did not confirm (#3778)."""
    outcome = execution_commit_outcome(error)
    logging.warning(
        "[TOOL-DISPATCH] a2a_tool_dispatches row %s: dispatch_id=%s "
        "tool=%s parent_dispatch_id=%s cause=%s",
        "not written" if outcome is None else f"write outcome {outcome}",
        row["dispatch_id"], row.get("tool_name"), row.get("parent_dispatch_id"),
        exception_log_summary(error),
    )


async def _write_tool_dispatch(host, *, on_written=None, execution_witness=None, **row) -> None:
    """Write one best-effort ``a2a_tool_dispatches`` row (#3778).

    The row is written in the calling task, as ``_log_tool_dispatch`` writes
    every other row, so a write inside the caller's transaction joins it.
    ``on_written`` runs only once the row is written. The ledger's own writer
    swallows a failed best-effort write, so this one writes as required and
    reads the failure itself: a refused write (native storage refuses one
    once the execution's authority is revoked) or a failed one is reported
    once, as a WARNING naming the row, and the caller's outcome stands. A
    write whose COMMIT outcome is unknown or committed, or that left a native
    resource unretired, may have written the row: it is reported the same
    way, then raised, so the caller reconciles rather than retries. A host
    with no ``log_tool_dispatch`` writer is written to as before, and its row
    is never taken for written: nothing there can say whether it was.
    """
    row = {**row, "dispatch_id": row.get("dispatch_id") or uuid.uuid4().hex}
    if execution_witness is not None:
        await OrchestratorEngineMixin._log_tool_dispatch(host, **row,
            required=True, execution_witness=execution_witness)
        if on_written is not None:
            on_written()
        return
    store = getattr(host, "observability_store", None)
    if getattr(store, "log_tool_dispatch", None) is None:
        await OrchestratorEngineMixin._log_tool_dispatch(host, **row)
        return
    try:
        await OrchestratorEngineMixin._log_tool_dispatch(host, **row, required=True)
    except Exception as error:
        _report_unwritten_dispatch(row, error)
        if execution_commit_outcome(error) is not None or execution_cleanup_debts(error):
            raise
        return
    if on_written is not None:
        on_written()


# Where ``_complete_post_tool_result`` publishes. The default is the live chat
# turn the call runs in. A feature subagent names the collector its parent turn
# dispatched it with, since its own plain buffer is no chat destination. A
# headless call (an A2A skill) has none: the factory runs with no context and
# no collector, and nothing it returns is emitted into a chat.
_CURRENT_TURN = object()
HEADLESS_PUBLICATION = object()


def _publication_scope(destination):
    if destination is _CURRENT_TURN:
        return nullcontext()
    return bind_part_collector(None if destination is HEADLESS_PUBLICATION else destination)


async def _complete_post_tool_result(host, result, post_input, *, adapter,
                                     dispatch_start, on_audited=None,
                                     destination=_CURRENT_TURN,
                                     dispatch_id=None, parent_dispatch_id=None,
                                     execution_witness=None):
    """Complete policy and required audit before invoking a private UI factory.

    Every Core route that can receive a ``DeferredToolResult`` completes it
    here; ``destination`` (see ``_CURRENT_TURN``) is the only difference.
    ``dispatch_id`` names the row, and ``parent_dispatch_id`` the dispatch the
    call ran inside, for a feature subagent's own call (#3778).
    """
    async def record_required_audit(payload):
        error_message, error_class = _extract_inline_error_fields(payload)
        status = infer_tool_result_status(payload)
        await OrchestratorEngineMixin._log_tool_dispatch(
            host, tool_name=post_input.tool_name, adapter=adapter,
            args=post_input.tool_input, result=payload,
            session_id=post_input.session_id, dispatch_start=dispatch_start,
            status_hint=status, error_message=error_message, error_class=error_class,
            required=True, dispatch_id=dispatch_id, parent_dispatch_id=parent_dispatch_id,
            execution_witness=execution_witness)
        if on_audited is not None:
            on_audited(status)
        require_execution_work(host)

    deferred = isinstance(result, DeferredToolResult)
    post_outputs = await host.hooks_manager.execute_hooks_parallel(
        HookEvent.POST_TOOL_USE, post_input,
        **({"require_complete": True} if deferred else {}),
    )
    require_execution_work(host)
    if not isinstance(result, DeferredToolResult):
        if execution_witness is not None:
            from kestrel_sovereign.features.base import _serialize_tool_result
            await record_required_audit(_serialize_tool_result(result))
        return _discard_tool_supplied_receipt(result)
    allowed = all(evaluate_blocking_decision(output) is None for output in post_outputs)
    post_result = post_input.tool_response
    if not isinstance(post_result, dict):
        # Consume the private factory, then fail the invalid policy contract.
        # This must not be mistaken for a UI callback failure or restore data
        # removed by the policy's replacement.
        result.finalize(post_result, allowed=False)
    reviewed = deepcopy(dict(post_result))
    try:
        await record_required_audit(reviewed)
    except BaseException as error:
        # Consume the factory when storage or Stop prevents publication.
        # Execution already happened: never invite a replay to recover its UI.
        try:
            result.finalize(post_result, allowed=False)
        except RuntimeError as discard_error:
            # A second holder may already have consumed this one-shot result.
            # Retain that diagnostic without replacing the original write or
            # control failure, including its existing physical cause chain.
            error = execution_terminal_error(
                error, discard_error, retain_originals=True, prefer_cancellation=True,
            )
        if not isinstance(error, Exception) or is_execution_control_error(error):
            raise error
        raise ToolAuditUnconfirmedError(
            "Tool completed, but its audit could not be confirmed; UI withheld. "
            "Reconcile before retrying. Do not replay to recover the UI",
        ) from error
    try:
        changed_during_audit = dict(post_result) != reviewed
        # The destination is resolved, and the factory runs, under the
        # destination's collector: a publisher may consult that turn too.
        with _publication_scope(destination):
            completed = result.finalize(
                post_result, allowed=allowed and not changed_during_audit,
                context=current_tool_publication_context(host, post_input.session_id),
            )
    except Exception as error:
        if is_execution_control_error(error):
            raise
        # This is a separate UI operation after confirmed tool execution.
        # Report its failure through the existing notice channel; do not turn
        # the completed tool into a retryable error or expose callback text.
        logging.getLogger(__name__).error("Deferred UI publication failed (%s)", type(error).__name__)
        payload = reviewed
        added = [{"type": "notice", "data": {
            "level": "error", "title": "Tool UI delivery failed",
            "body": "The tool completed, but its UI could not be delivered. Do not run it again to recover the UI.",
        }}]
        appended_parts = added
    else:
        # The completed policy projection is sealed before awaiting storage.
        # A retained tool reference cannot replace it during that await.
        payload = reviewed if changed_during_audit else completed.result
        added = completed.parts
        appended_parts = None
    from kestrel_sovereign.features.base import _attach_envelope_parts
    _attach_envelope_parts(payload, payload.pop("parts", None), None,
                           appended_parts=appended_parts)
    if destination is not HEADLESS_PUBLICATION:
        host._reemit_envelope_parts({"parts": added})
    return _AuditedDeferredResult(payload, host=host, tool_name=post_input.tool_name,
                                  session_id=post_input.session_id)


class OrchestratorEngineMixin:
    """Mixin providing orchestrator loop methods for KestrelAgent."""

    supports_deferred_tool_results: bool = True
    supports_audited_deferred_tool_results: bool = True
    supports_tool_publication_context: bool = True
    # Registry-mounted tools require this exact-True host contract. Their
    # model, named, inline and bound dispatch preserve uncertainty after
    # execution starts; an unconfirmed required audit terminates delivery and
    # route fallback. Registration alone does not establish these guarantees.
    supports_unconfirmed_tool_outcomes: bool = True
    # Native persistent claims fence replay across host restart. Bound calls
    # require the SDK's explicit operation_id and retain original custody.
    supports_durable_tool_effects: bool = True

    @staticmethod
    def _signals_unfinished_tool_work(content: Optional[str]) -> bool:
        """Return True when assistant text promises more tool-backed work.

        Covers two no-structured-tool-call failure modes that both warrant a
        single repair turn:

        * the model *narrates* a future tool call ("let me check the repo…")
          but emits no ``tool_use`` block, and
        * the model writes tool-call *syntax* as literal text (e.g.
          ``<function_calls><invoke name="…">…``) instead of a structured
          call — which executes nothing and tends to be followed by
          fabricated success.
        """
        if not content:
            return False
        return bool(
            CONTINUATION_INTENT_RE.search(content)
            or OrchestratorEngineMixin._tool_call_emitted_as_text(content)
        )

    @staticmethod
    def _tool_call_emitted_as_text(content: Optional[str]) -> bool:
        """True when assistant text contains a literal tool-call *invocation*.

        Fenced/inline code is stripped first so documentation or examples that
        merely quote the markup (in ``` blocks or `backticks`) don't count —
        only a raw, real invocation shape does.
        """
        if not content:
            return False
        stripped = _CODE_SPAN_RE.sub(" ", content)
        return bool(TOOL_CALL_AS_TEXT_RE.search(stripped))

    @staticmethod
    def _append_missing_tool_call_repair(messages: list, content: str) -> list:
        """Return a repaired message list for one no-tool continuation retry.

        Picks the repair directive by failure mode: a literal tool-call-as-text
        emission gets the sterner prompt that explicitly calls out the
        fabricated-result risk, while a plain narrated continuation gets the
        general completion nudge.
        """
        repaired = list(messages)
        repaired.append({"role": "assistant", "content": content or ""})
        repair_prompt = (
            TOOL_CALL_AS_TEXT_REPAIR_PROMPT
            if OrchestratorEngineMixin._tool_call_emitted_as_text(content)
            else TURN_COMPLETION_REPAIR_PROMPT
        )
        repaired.append(RepairInstruction(role="user", content=repair_prompt))
        return repaired

    async def _repair_premature_turn_yield(
        self,
        response: LLMResponse,
        messages: list,
        tools: List[Dict[str, Any]],
        force_local_only: bool,
        effective_model: str,
        session_id: Optional[str],
        *,
        streaming: bool = False,
        request_id: Optional[str] = None,
        invocation_context=None,
        original_delivered: bool = False,
        request: Optional[str] = None,
        images: Optional[list[bytes]] = None,
        prepare_attempt=None,
        note_call=None,
    ) -> Union[str, LLMResponse]:
        """Give the model one more step when it narrates continuing but emits no tool call.

        ``request`` is the user text the message answers, for the decision
        check (#3527).

        ``original_delivered`` says the repaired message has already been
        yielded to the client (the streaming tool loop streams text as it
        arrives), so a finished answer needs only the repair's addition.
        """
        content = response.content or ""
        if not tools or not OrchestratorEngineMixin._signals_unfinished_tool_work(content):
            return response
        # Markup written as text executed nothing and is never an answer; a
        # narrated continuation is usually a finished answer's plan, so it is
        # confirmed first when the decision check is on (#3527).
        if not OrchestratorEngineMixin._tool_call_emitted_as_text(content) and not (
            await confirm_unfinished(
                self.llm_service, content, request=request,
                local_only=force_local_only, session_id=session_id,
            )
        ):
            # The message is the answer, as written. One already streamed to
            # the client has nothing left to deliver: like a confirmed repair
            # (``_settle_repaired_turn``), only an addition would follow it,
            # and there is none.
            if original_delivered:
                response.content = ""
            return response

        logging.warning(
            "[ORCHESTRATOR%s] Model signaled continuation without tool_calls; issuing one repair turn",
            "-STREAM" if streaming else "",
        )
        # #2614: propagate the caller's explicit invocation_context (if any)
        # so the repair turn's metering/tracing sees the same correlation
        # identity as the original turn. Without this, an explicit-context
        # caller loses companion/user attribution on repair calls (there is
        # no ambient set_observability_context state to recover from).
        repaired = await OrchestratorEngineMixin._generate_with_messages_bounded(
            self,
            executor_session_id=session_id,
            messages=OrchestratorEngineMixin._append_missing_tool_call_repair(messages, content),
            tools=tools or None,
            force_local_only=force_local_only,
            model_override=effective_model,
            session_id=session_id,
            cancel_token=(
                (lambda: self.is_request_cancelled(request_id))
                if request_id else None
            ),
            invocation_context=invocation_context,
            note_call=note_call,
            **({"images": images, "require_images": False} if images else {}),
            **({"prepare_attempt": prepare_attempt} if prepare_attempt else {}),
        )
        if isinstance(repaired, ToolInputSuspensionResponse):
            return repaired
        return OrchestratorEngineMixin._settle_repaired_turn(
            content, repaired, original_delivered=original_delivered,
        )

    @staticmethod
    def _settle_repaired_turn(
        original: str,
        repaired: Union[str, LLMResponse],
        *,
        original_delivered: bool,
    ) -> Union[str, LLMResponse]:
        """The repair's result, with a finished answer kept.

        A repair that acted, by a structured tool call or by tools an adapter
        ran inline (``executed_tool_calls``, the codex app-server), goes on as
        the turn. A repair of tool-call markup written as text replaces that
        text, which executed nothing and was never an answer, and so does a
        reply that does not confirm completion: it is the model's new answer.
        A confirming reply means the message was the answer, so the turn
        delivers that message followed by any addition, never the reply to the
        runtime's check alone. When the message has already reached the client,
        only the addition is left to deliver.

        The content is settled on the repair's own response object rather than
        a copy: adapters and the service attach runtime attributes to it
        (``executed_tool_calls``, ``model``, ``provider``) that are not
        dataclass fields, and a copy would drop them.
        """
        if isinstance(repaired, str) or repaired.has_tool_calls:
            return repaired
        if getattr(repaired, "executed_tool_calls", None):
            return repaired
        if OrchestratorEngineMixin._tool_call_emitted_as_text(original):
            return repaired
        if not confirms_complete(repaired.content):
            return repaired
        if original_delivered:
            repaired.content = repair_addition(repaired.content)
        else:
            repaired.content = settle_repaired_content(original, repaired.content)
        return repaired

    @host_approval_scope()
    async def _execute_tool_with_hooks(
        self,
        tool_name: str,
        feature_name: str,
        args: dict,
        session_id: str,
        execute_fn,
        prepare_args=None,
        audit_adapter=None,
        on_audited=None,
        on_refused=None,
        dispatch_id=None,
        execution_witness=None,
    ) -> dict:
        """
        Execute a tool with PRE_TOOL_USE and POST_TOOL_USE hook enforcement.

        This is the single entry point for all tool execution in the orchestrator
        loop, ensuring security hooks (permissions, audit logging) are always
        invoked regardless of whether the tool is a feature subagent dispatch
        or a direct tool call.

        Args:
            tool_name: Name of the tool being called
            feature_name: Name of the owning feature (for permission lookup)
            args: Arguments to pass to the tool
            session_id: Session ID for hook context
            execute_fn: Async callable that performs the actual tool execution.
                        Called with the post-hook args; should return the tool
                        result.
            on_refused: Called, when the hooks DENY or ASK, with the arguments
                        as they stood when the deciding hook ran, so the
                        caller records the refused call with them rather than
                        with ``args`` (#3953).
            dispatch_id: The ``ledger_id`` of the dispatch, which a deferred
                        result's row is written under. A feature subagent's
                        own calls name it as their parent (#3778).

        Returns:
            Tool result dict, or an error dict if permission was denied.
        """
        # --- PRE_TOOL_USE hooks ---
        hook_input = HookInput(
            session_id=session_id,
            hook_event_name=HookEvent.PRE_TOOL_USE.value,
            tool_name=tool_name,
            tool_input=args,
            feature_name=feature_name,
            native_action=(snapshot_action_context(execution_witness.native_action)
                if execution_witness is not None and execution_witness.native_action is not None else None),
        )

        # A dispatch approval this chain takes is this call's to check, and
        # no other call's, and the check ends with the scope (#4821).
        with call_check_scope(hook_input) as approval_check:
            hook_output = await self.hooks_manager.execute_hooks(
                HookEvent.PRE_TOOL_USE,
                hook_input,
            )

            # DENY and ASK are BOTH blocking (F038): an ASK routes the call
            # to the approval queue and the tool MUST NOT run until approval
            # lands. The shared gate keeps this contract identical to
            # ``execute_named_tool`` and the subagent/scheduler paths. A
            # dispatch a person's approval answered runs only as the call
            # they approved, with the arguments they approved, whatever a
            # later hook rewrote (#4821). One snapshot of the decided
            # arguments is checked, run and recorded, and only a JSON object
            # runs: nothing earlier stands in for it.
            decided = decided_tool_input(hook_input, hook_output)
            blocked = (
                evaluate_blocking_decision(hook_output)
                or dispatch_approval_refusal(approval_check, hook_input, decided)
                or arguments_refusal(decided)
            )
        if blocked is not None:
            logging.info(
                "[HOOKS] Tool blocked (%s): %s.%s - reason %s",
                blocked.decision.value, feature_name, tool_name,
                content_log_summary(str(blocked.reason)),
            )
            if on_refused is not None:
                on_refused(decided)
            return blocked.envelope

        args = decided
        if prepare_args is not None:
            args = prepare_args(args)

        # --- Execute the tool ---
        # Deliberately no span here (#2639): the observability hook's
        # OpenInference TOOL span is the one source of truth for tool
        # executions — a telemetry-layer ``agent.tool_execution`` span would
        # double-instrument the call and root as the ``unknown`` agent.
        exec_start = time.time()
        require_execution_work(self)
        result = await execute_fn(deepcopy(args) if prepare_args is not None else args)
        mark_current_invocation_effect_completed(session_id)
        require_execution_work(self)
        exec_duration_ms = int((time.time() - exec_start) * 1000)

        # #2641: envelope-carried parts → this turn's collector, BEFORE the
        # POST_TOOL_USE hooks fire. A POST hook may emit its own parts; the
        # pre-envelope collector path always delivered tool-body parts first
        # (they were appended during execution), so the envelope re-emit must
        # keep that outbound-stream ordering.
        self._reemit_envelope_parts(result)

        # --- POST_TOOL_USE hooks (parallel, non-blocking) ---
        post_hook_input = HookInput(
            session_id=session_id,
            hook_event_name=HookEvent.POST_TOOL_USE.value,
            tool_name=tool_name,
            tool_input=args,
            feature_name=feature_name,
            tool_response=result if isinstance(result, dict) else {"result": str(result)},
            execution_time_ms=exec_duration_ms,
            native_action=(snapshot_action_context(execution_witness.native_action)
                if execution_witness is not None and execution_witness.native_action is not None else None),
        )
        return await _complete_post_tool_result(
            self, result, post_hook_input,
            adapter=audit_adapter or f"{feature_name}.{tool_name}",
            dispatch_start=exec_start, on_audited=on_audited,
            dispatch_id=dispatch_id, execution_witness=execution_witness,
        )

    async def _generate_with_messages_bounded(
        self,
        *,
        executor_session_id: Optional[str],
        note_call: Optional[Callable[[list], None]] = None,
        **call_kwargs: Any,
    ) -> Union[str, LLMResponse]:
        """``llm_service.generate_with_messages`` under the turn's inactivity bound.

        The non-streaming counterpart of :meth:`LLMCallWatchdog.watch` (#3552):
        the turn's first non-streaming call, each tool-loop follow-up and the
        premature-yield repair all go through here, so none can hold the turn
        lock indefinitely. The call's inline tool executor, built for
        ``executor_session_id``, suspends the bound while a tool runs.

        ``note_call`` is told the messages of a call that the model answered.
        """
        from kestrel_sovereign.tools.effect_journal import tool_input_suspension
        watchdog = LLMCallWatchdog.for_call(
            self.llm_service,
            model_override=call_kwargs.get("model_override"),
            force_local_only=bool(call_kwargs.get("force_local_only")),
            streaming=False,
        )
        try:
            response = await watchdog.call(self.llm_service.generate_with_messages(
                tool_executor=self._make_inline_tool_executor(
                    executor_session_id, watchdog=watchdog,
                ),
                **call_kwargs,
            ))
        except Exception as exc:
            suspension = tool_input_suspension(exc)
            if suspension is not None:
                return ToolInputSuspensionResponse(suspension, self)
            await OrchestratorEngineMixin._settle_failed_generation(
                self, exc, session_id=call_kwargs.get("session_id"),
            )
            raise
        if note_call is not None:
            note_call(call_kwargs["messages"])
        return response

    async def _stream_with_tool_detection_bounded(
        self,
        watchdog: LLMCallWatchdog,
        note_call: Optional[Callable[[list], None]] = None,
        **call_kwargs: Any,
    ) -> AsyncIterator[Any]:
        """``llm_service.stream_with_tool_detection`` under ``watchdog``.

        The streamed counterpart of :meth:`_generate_with_messages_bounded`:
        the turn's first streamed call and each tool-loop follow-up go through
        here, bounded by the same inactivity watchdog (#3552), and a call that
        raises is settled by :meth:`_settle_failed_generation` before the
        error reaches the turn. ``note_call`` is told the messages of a call
        at its first output.
        """
        from kestrel_sovereign.tools.effect_journal import tool_input_suspension
        try:
            async with aclosing(watchdog.watch(
                self.llm_service.stream_with_tool_detection(**call_kwargs)
            )) as stream:
                async for item in stream:
                    if note_call is not None:
                        note_call(call_kwargs["messages"])
                        note_call = None
                    yield item
        except Exception as exc:
            suspension = tool_input_suspension(exc)
            if suspension is not None:
                yield ToolInputSuspensionResponse(suspension, self)
                return
            await OrchestratorEngineMixin._settle_failed_generation(
                self, exc, session_id=call_kwargs.get("session_id"),
            )
            raise

    async def _settle_failed_generation(
        self,
        error: BaseException,
        *,
        session_id: Optional[str],
    ) -> BaseException:
        """Settle a turn's model call that raised; return the gate's verdict.

        A call that raised is never accepted
        (:func:`~kestrel_sovereign.llm.generation_gate.judge_generation`), so
        the turn records no answer (#3552). If tools already acted in this
        turn and nothing has recorded that yet, the fixed checkpoint is
        persisted, so the next turn does not repeat them: the Stop checkpoint
        when the request was stopped meanwhile, else the incomplete-generation
        one. Every turn model call, first or follow-up, streamed or not, is
        settled here.
        """
        failure = judge_generation(error=error)
        state = current_invocation_effect_checkpoint()
        if state is not None and state.completed and not state.checkpointed:
            request_id = current_invocation_id()
            stopped = _stopped_generation(self, request_id) is not None
            try:
                await OrchestratorEngineMixin._persist_completed_tool_stop_checkpoint(
                    self,
                    session_id=session_id or state.session_id,
                    request_id=request_id,
                    checkpoint=(
                        STRICT_AUDIT_CANCELLED_TOOL_BATCH_CHECKPOINT if stopped
                        else INCOMPLETE_GENERATION_TOOL_BATCH_CHECKPOINT
                    ),
                )
            except BaseException as checkpoint_error:
                raise execution_terminal_error(error, checkpoint_error)
        return failure

    def _make_inline_tool_executor(
        self,
        session_id: str,
        watchdog: Optional[LLMCallWatchdog] = None,
    ):
        """Return an async ``(name, args) -> result`` callable bound to
        this agent's hooks/registry, for transports that run an inline
        tool loop *inside* a single LLM turn (the codex app-server's
        ``item/tool/call`` server→client RPC is the current consumer).

        The callable delegates to :meth:`execute_named_tool`, so every
        gate the chat path enforces — ``PRE_TOOL_USE``/``POST_TOOL_USE``
        hooks, ``SecurityHook``, the approval queue, denied-tool
        stripping — fires exactly as it does for orchestrator-driven
        dispatch. Adapters that don't run an inline tool loop ignore
        the callable.

        ``watchdog`` is the inactivity bound on the LLM call this executor
        serves; it is suspended while a tool runs, since a tool's run time is
        not the provider going silent.
        """
        # Capture EVERY turn-scoped value on the OWNING turn task, at closure
        # creation. The codex app-server dispatches each ``item/tool/call`` on
        # a reader-spawned task whose context is a frozen copy of the reader's
        # — taken before this turn published anything — so without
        # re-presentation an inline tool reads each turn-scoped ContextVar at
        # its default: parts dropped (#2081), transition-lock deadlock (#2672),
        # restart wakes routed nowhere (#2965), the dispatching signal lost
        # (#3112), and ``turn_id`` / the causation chain stamped as empty
        # (#3114). The set is declared where each ContextVar is defined (see
        # ``kestrel_sovereign.turn_scope``), not listed here, so a new
        # turn-scoped value is carried without touching this executor. Capture
        # per closure (per turn) keeps concurrent turns multiplexed over one
        # app-server routing to their own state.
        from kestrel_sovereign.tools.effect_journal import (
            ToolInputSuspended, current_tool_effect_turn, tool_effect_input_waiting,
        )
        turn_scope = capture_turn_scope(self)
        original_turn = current_tool_effect_turn(self)
        completed = []
        request_id = current_invocation_id()
        effect_checkpoint = current_invocation_effect_checkpoint()

        async def _exec(name: str, args: dict):
            # Capture the post-hook args so the inline adapter's
            # breadcrumb records what actually ran (PRE_TOOL_USE
            # redactors stay applied in audit/UI/STOP-hook
            # surfaces — pre-hook args would leak redacted values).
            capture: Dict[str, Any] = {}
            paused = watchdog.tool_running() if watchdog is not None else nullcontext()
            with paused, turn_scope.bind():
                if tool_effect_input_waiting(self):
                    raise ToolInputSuspended(original_turn, completed, turn_scope)
                callback_id = uuid.uuid4().hex
                result = await self.execute_named_tool(
                    name, args, session_id=session_id, source="codex_app_server",
                    _capture=capture,
                )
                require_execution_work(self)
                outcome = InlineToolOutcome(capture.get("effective_args", args), result,
                    capture.get("dispatch_id"))
                completed.append(dict(id=callback_id, name=name,
                    arguments=deepcopy(outcome[0]), result=result, dispatch_id=outcome.dispatch_id))
                suspension = (ToolInputSuspended(original_turn, completed, turn_scope)
                    if tool_effect_input_waiting(self) else None)
            # The Codex reader owns this callback on an old task context.  Pass
            # the turn's captured mutable state explicitly: a ContextVar lookup
            # here would see the reader's stale pre-turn snapshot.
            mark_current_invocation_effect_completed(
                session_id,
                checkpoint=effect_checkpoint,
            )
            if suspension is not None:
                raise suspension
            return outcome

        async def _persist_completed_effects(executed: list[dict]) -> None:
            """Checkpoint an inline effect before transport cancellation wins."""

            if not executed:
                return
            await self._persist_completed_tool_stop_checkpoint(
                session_id=session_id,
                request_id=request_id,
            )

        # Codex runs the callable on a reader-owned task and therefore owns the
        # only cancellation boundary that can see both the completed inline
        # effect log and the pending turn cancellation.  Publish a narrow
        # callback on the callable itself so the adapter can make that boundary
        # durable without learning anything about Kestrel's storage layer.
        _exec.persist_completed_effects = _persist_completed_effects

        return _exec

    async def _persist_completed_tool_stop_checkpoint(
        self,
        *,
        session_id: Optional[str],
        request_id: Optional[str],
        checkpoint: str = STRICT_AUDIT_CANCELLED_TOOL_BATCH_CHECKPOINT,
    ) -> None:
        """Persist fixed anti-repeat evidence for a completed batch.

        The turn records no answer: Stop cancelled it (the default
        ``checkpoint``), or its model did not finish afterwards (#3552).
        """

        await self._persist_assistant_turn_safely(
            checkpoint,
            metadata={
                "tool_batch_checkpoint": dict(
                    _STRICT_AUDIT_TOOL_BATCH_CHECKPOINT_METADATA[
                        "tool_batch_checkpoint"
                    ]
                )
            },
            session_id=session_id,
            request_id=request_id,
            require_success=True,
        )

    def _capture_transition_reentry_token(self):
        """Capture the owning turn's transition-lock reentry token, or ``None``.

        Called on the turn task inside the streamed turn's held transition lock
        (``_make_inline_tool_executor`` runs there), so the returned token
        authorizes re-entry into THAT span from the codex app-server's reader task
        (#2672 review P1). Returns ``None`` when no lock is held (off a streamed
        turn — nothing to re-enter) or the agent shape has no transition lock
        (tests / CLI), in which case the inline write runs unguarded or on the turn
        task. Never raises — token capture must not break tool dispatch.
        """
        return held_transition_reentry_token(self)

    async def _append_executed_tool_breadcrumbs(
        self, messages: list,
        executed: list,
        tool_results: Optional[list] = None,
        *,
        session_id: Optional[str] = None,
    ) -> None:
        """Persist inline-executed tool calls into the same chat-history
        shape the orchestrator's normal tool loop produces, so the UI
        renders calls + results and observability sees them.

        Generic over adapter: any adapter that runs tools inline
        (codex's ``item/tool/call`` RPC today; potentially MCP / voice
        realtime tomorrow) attaches an ``executed_tool_calls`` list to
        its returned ``LLMResponse``. Each entry is a dict of
        ``{id, name, arguments, result}``. This helper translates them
        into ``{role:"assistant", tool_calls:[...]}`` + one
        ``{role:"tool", tool_call_id, content}`` per call — the same
        message sequence ``_execute_tool_batch`` produces for the
        orchestrator-dispatched path.

        Call this BEFORE appending the LLMResponse's final assistant
        text to ``messages`` so the chat history reads left-to-right
        as: tool calls advertised → tool results returned → model's
        synthesized reply.

        Also records each inline-executed call into
        ``a2a_tool_dispatches`` via ``_log_tool_dispatch`` so the
        observability view sees the dominant execution path for
        codex-app-server-backed models (gpt-5.5 plan). Without this,
        ``a2a_tool_dispatches`` only captured the orchestrator-
        dispatched loop, and inline-executed tools (the majority of
        runtime calls on Emma / Meridian today) silently bypassed
        structured logging — there was no way to query "what tool
        did Emma call, did it succeed, what was the error" from the
        database. Inline calls have no native latency measurement
        (the adapter doesn't surface it on the ``executed`` entry),
        so ``latency_ms`` is recorded as 0; result envelope shape
        still drives ``result_status`` / ``error_class`` /
        ``error_message`` accurately via ``infer_tool_result_status``.
        """
        if not executed:
            return
        from kestrel_sovereign.features.base import _serialize_tool_result
        from kestrel_sovereign.security.narration_check import (
            summarize_tool_result_for_audit,
        )

        tool_calls_msg = [
            {
                "id": e["id"],
                "type": "function",
                "function": {
                    "name": e["name"],
                    "arguments": json.dumps(e["arguments"]),
                },
            }
            for e in executed
        ]
        messages.append({
            "role": "assistant", "content": "", "tool_calls": tool_calls_msg,
        })
        features_by_tool_name = (
            self._visible_features_by_tool_name()
            if hasattr(self, "_visible_features_by_tool_name") else {}
        )
        for e in executed:
            serialized = _serialize_tool_result(e["result"])
            messages.append({
                "role": "tool",
                "tool_call_id": e["id"],
                "content": json.dumps(serialized),
            })
            if tool_results is not None:
                tool_results.append({
                    "tool_call_id": e["id"],
                    "name": e["name"],
                    "arguments": e["arguments"],
                    "result": summarize_tool_result_for_audit(serialized),
                })

            await _record_inline_tool_dispatch(
                self, e, session_id=session_id,
                features_by_tool_name=features_by_tool_name,
            )

    async def execute_named_tool(
        self,
        tool_name: str,
        args: dict,
        *,
        session_id: str,
        source: str = "external",
        operation_id: str | None = None,
        argument_guard: Callable[[dict, ToolSchema], Awaitable[None]] | None = None,
        execution_lifetime: Callable[[], AbstractAsyncContextManager] | None = None,
        _capture: Optional[Dict[str, Any]] = None,
    ) -> Any:
        """Transport-agnostic governed tool dispatch.

        Resolves ``tool_name`` across the agent's enabled features and runs
        it through the PRE/POST_TOOL_USE hook stack.  Any external
        transport that needs to invoke a named tool — voice realtime, MCP,
        A2A, future Talon CLI — should call this method rather than
        ``tool.execute(**args)`` directly; the latter bypasses the
        governance, audit, and honesty-layer guards the platform's other
        surfaces depend on.

        Differs from the chat path's ``_execute_tool_with_hooks`` in one
        important respect: if a PRE_TOOL_USE hook returns
        ``updated_input``, those updated args are what the tool actually
        runs with.  Input-rewriting hooks (PII redaction, normalization,
        argument constraint) are a primary use case for external
        transports — a voice agent invoking ``send_email`` may legitimately
        have an upstream redactor on the args, and the tool MUST execute
        with the redacted version.  The chat-path hook wrapper documents
        a different (LLM-self-correcting) contract; that's intentional
        there, not mirrored here.

        Args:
            tool_name: Name of the tool to invoke.  Must match a tool
                exposed by one of the agent's currently-enabled features.
            args: Tool arguments.
            session_id: Caller's session identifier — propagated into hook
                context for ACL lookup and audit logs.
            source: Free-form label for audit logs identifying the calling
                transport (e.g. ``"voice_realtime"``, ``"mcp"``).  Logged
                only; does not change dispatch behavior.
            operation_id: Stable intention key required for an external call
                outside a governed turn. Redelivery must retain it; a new
                intention must use a new key. Inner calls reuse their turn.
            argument_guard: Trusted host guard for a directly registered tool's
                owned effective arguments and selected tool schema after hook
                rewrites, including that schema's defaults. Raise to refuse.
                Subagent and receipt-only paths refuse this direct-tool guard.
            execution_lifetime: Trusted host context retained across the selected
                direct handler and its commit, after journal admission. It does
                not enclose journal claim/settlement or hook execution. Subagent
                and receipt-only paths refuse this context.

        Returns:
            On execution: whatever the tool returns (typically a
            ToolResult instance for #1061-migrated tools, a dict for
            legacy ones).
            On hook denial: an error envelope
            ``{"success": False, "error": "Permission denied: <reason>"}``
            so callers can surface the denial to the model as a
            normal-shaped tool result rather than wedging the session.

        Raises:
            ToolNotRegisteredError: ``tool_name`` is not registered with
                any enabled feature. Catch this type specifically for an
                optional-tool probe.
            ResourceOutcomeUnknown: execution started but its result or final
                delivery could not be confirmed. Reconcile before retrying;
                the private cause retains the original exception. Tool-local
                ValueError is not evidence that execution never happened; do
                not automatically correct and retry it.
        """
        from kestrel_sovereign.signals.constitution_canary import (
            PHANTOM_RECEIPT_TOOL_NAME,
        )
        if tool_name == PHANTOM_RECEIPT_TOOL_NAME and (argument_guard is not None or execution_lifetime is not None):
            raise ResourceUnsupported("Direct-tool guards cannot govern receipt-only dispatch")

        if operation_id is not None:
            from kestrel_sovereign.agent.invocation import validate_invocation_id
            from kestrel_sovereign.tools.effect_invocation import ToolEffectOperation

            operation_id = validate_invocation_id(operation_id)
            if tool_name != PHANTOM_RECEIPT_TOOL_NAME:
                owned_args = deepcopy(args)
                outcome = await self._execute_tool_operation_at_stop_boundary(
                    lambda: self.execute_named_tool(tool_name, owned_args, session_id=session_id,
                        source=source, argument_guard=argument_guard, execution_lifetime=execution_lifetime, _capture=_capture),
                    name='named-tool-invocation', cancel_on_caller_cancellation=True,
                    tool_operation=ToolEffectOperation('named_tool', operation_id,
                        'named-registry', tool_name, owned_args, session_id))
                return raise_owned_outcome(outcome, operation='named tool operation', retain_originals=True)

        # #2935: count the call into its turn, as ``_dispatch_tool_call`` does
        # for the orchestrator loops, so the codex inline executor's calls
        # reach the same ledger (and an MCP tool it called is not evicted by a
        # later exploration). A call a running tool makes from inside its own
        # call keeps that call's position instead. This path resolves against
        # the registry, so the registry is the allowlist recorded for it.
        registered = getattr(self, "_registered_tool_names", None)
        call_context = begin_tool_call(
            self, registered() if callable(registered) else frozenset()
        )
        if _capture is not None:
            # The row the inline caller records this call under, which a
            # feature subagent's own calls name as their parent (#3778).
            _capture["dispatch_id"] = call_context.ledger_id

        if tool_name == PHANTOM_RECEIPT_TOOL_NAME:
            handler = getattr(self, "_handle_constitution_receipt_tool", None)
            if not callable(handler):
                raise ToolNotRegisteredError(
                    f"Tool {tool_name!r} is not registered with any enabled "
                    "feature on this agent"
                )
            return await handler(**(args or {}))

        from kestrel_sovereign.agent.tool_registry import _ToolExecution
        execution, dispatch_meta = _ToolExecution(), {}
        dispatch_start = time.time()

        async def run():
            result = await self._dispatch_named_tool(
                tool_name, args, session_id=session_id, source=source,
                _capture=_capture, call_context=call_context,
                execution=execution, dispatch_meta=dispatch_meta,
                argument_guard=argument_guard, execution_lifetime=execution_lifetime,
            )

            if _capture is None and not dispatch_meta.get("audit_recorded"):
                error_message, error_class = _extract_inline_error_fields(result)
                await self._log_tool_dispatch(
                    tool_name=tool_name,
                    adapter=f"named:{source}:" + self._tool_call_adapter(tool_name, {}),
                    args=dispatch_meta.get("arguments", args), result=result,
                    session_id=session_id, dispatch_start=dispatch_start,
                    error_message=error_message, error_class=error_class,
                    dispatch_id=call_context.ledger_id, required=True,
                    execution_witness=execution,
                )
                _mark_tool_dispatch_audited(dispatch_meta, execution,
                    status=infer_tool_result_status(result))
            if isinstance(result, _AuditedDeferredResult) and _capture is None:
                return dict(result)
            if (_capture is not None and execution.audit_recorded
                    and not isinstance(result, (_AuditedDeferredResult, _HostToolFailure))):
                # The normal completion path now owns its required row too.
                # Mint the same host receipt used by deferred completion so
                # adapter history cannot write a second enclosing dispatch.
                from kestrel_sovereign.features.base import _serialize_tool_result

                payload = _serialize_tool_result(result)
                if not isinstance(payload, dict):
                    payload = {"result": payload}
                return _AuditedDeferredResult(payload, host=self, tool_name=tool_name,
                    session_id=session_id)
            return result

        async def failed(error, unknown):
            if not unknown:
                if (_capture is not None and execution.started
                        and isinstance(error, ResourceConflict)):
                    logging.warning(
                        "[GOVERNED-DISPATCH] %s precondition refused: %s\n%s",
                        tool_name, exception_log_summary(error), exception_frames(error),
                    )
                    return _PreconditionFailedToolResult({
                        "success": False, "error": TOOL_PRECONDITION_CHANGED,
                    })
                raise error
            logging.error(
                "[GOVERNED-DISPATCH] %s failed: %s\n%s",
                tool_name, exception_log_summary(error), exception_frames(error),
            )
            if _capture is None:
                raise ResourceOutcomeUnknown(TOOL_OUTCOME_UNCONFIRMED) from error
            payload = {"success": False, "error": TOOL_OUTCOME_UNCONFIRMED}
            if dispatch_meta.get("audit_recorded"):
                return _AuditedUnconfirmedToolResult(
                    payload, host=self, tool_name=tool_name, session_id=session_id,
                )
            return _UnconfirmedToolResult(payload)

        with tool_call_scope(self, call_context):
            try:
                return await _run_tool_execution(
                    self, run, execution=execution, dispatch_meta=dispatch_meta,
                    session_id=session_id, on_failure=failed,
                    on_terminal=lambda error: _record_terminal_tool_dispatch(
                        self, error, execution, dispatch_meta,
                        tool_name=tool_name,
                        adapter=f"named:{source}:" + self._tool_call_adapter(tool_name, {}),
                        args=dispatch_meta.get("arguments", args), session_id=session_id,
                        dispatch_start=dispatch_start, dispatch_id=call_context.ledger_id),
                    recover_audited=_capture is not None,
                )
            finally:
                execution.release_owner_lease(self)

    @host_approval_scope()
    async def _dispatch_named_tool(
        self,
        tool_name: str,
        args: dict,
        *,
        session_id: str,
        source: str,
        _capture: Optional[Dict[str, Any]],
        call_context: ToolCallContext,
        execution,
        dispatch_meta,
        argument_guard: Callable[[dict, ToolSchema], Awaitable[None]] | None = None,
        execution_lifetime: Callable[[], AbstractAsyncContextManager] | None = None,
    ) -> Any:
        """Resolve and run one :meth:`execute_named_tool` call.

        ``call_context`` is the call's place in its turn. The name is recorded
        as accepted once the guardrails let it through, exactly where the chat
        path records it (#2935).
        """
        found_tool, found_feature = self._resolve_named_tool(tool_name)
        from kestrel_sovereign.agent.tool_allowlist import registry_generation

        selected_generation = registry_generation(self)
        direct_tool_feature_name: Optional[str] = None
        if found_tool is None and tool_name in getattr(self, "_direct_tools", {}):
            # Dynamically-mounted tools — e.g. an MCP server's tools mounted as
            # first-class LLM tools via ``register_dynamic_tools`` — live in the
            # ``_direct_tools`` registry, NOT in any feature's ``get_tools()``.
            # The chat path dispatches these via ``_dispatch_direct_tool``, but
            # ``execute_named_tool`` (codex inline-executor, voice realtime, A2A,
            # the MCP managed-call path) only walked feature tools + subagent
            # dispatchers — so a dynamically-mounted tool the LLM was explicitly
            # told it could call failed with ToolNotRegisteredError. Resolve it
            # here so every transport can dispatch it. (Emma's MCP dogfood:
            # ``mcp__<server>__<tool>`` was advertised but "not registered with
            # any enabled feature" on invocation.) The shared input-guardrail /
            # PRE+POST hook / permission flow below then applies uniformly.
            found_tool = self._direct_tools[tool_name]
            execution.capture_registration(self, tool_name, found_tool)
            direct_tool_feature_name = self._security_feature_name_for_tool(
                tool_name
            )
        if found_tool is None:
            # Subagent-dispatcher fallback. Every feature that supports
            # subagent dispatch is advertised to the LLM as a tool named
            # ``feature.tool_name`` (e.g. ``memory_feature``,
            # ``security_feature``, ``peers_feature``) — the orchestrator
            # tool def comes from ``Feature.to_orchestrator_tool``. The
            # chat path resolves these via ``_visible_features_by_tool_name``
            # and dispatches through ``_dispatch_feature_tool``. Before
            # this fallback existed, ``execute_named_tool`` only walked
            # ``feature.get_tools()`` (the @tool-decorated methods inside
            # a feature) and missed the dispatcher tool entirely — so
            # any external transport (codex inline-executor, voice
            # realtime, future MCP/A2A) that received a ``memory_feature``
            # call from the LLM raised ToolNotRegisteredError even
            # though the LLM had been explicitly told the tool exists.
            # Emma confirmed the symptom: she could see the tool in her
            # advertised set, the workflow path could invoke it, but
            # direct invocation via the inline executor failed.
            subagent_feature = self._resolve_named_subagent(tool_name)
            if subagent_feature is not None:
                if argument_guard is not None or execution_lifetime is not None:
                    raise ResourceUnsupported("Direct-tool guards cannot govern subagent dispatch")
                return await self._execute_named_subagent(
                    subagent_feature, tool_name=tool_name, args=args,
                    session_id=session_id, source=source, _capture=_capture,
                    call_context=call_context, execution=execution,
                    dispatch_meta=dispatch_meta,
                )
            evidence = allowlist_evidence(self, call_context, tool_name)
            if evidence is not None:
                # Say what the registry held at that instant. A caller may
                # probe for an optional tool this way, so only the #2935
                # symptom (a name this turn already called) is a WARNING.
                logging.log(
                    logging.WARNING if evidence.accepted_earlier_this_turn
                    else logging.INFO,
                    "[GOVERNED-DISPATCH] source=%s refused tool %r: not "
                    "registered | %s",
                    source, tool_name, evidence.describe(),
                )
            raise ToolNotRegisteredError(
                f"Tool {tool_name!r} is not registered with any enabled "
                f"feature on this agent"
            )

        feature_name = (
            direct_tool_feature_name
            or getattr(found_feature, "tool_name", None)
            or getattr(found_feature, "name", None)
            or type(found_feature).__name__
        )

        # Run the same input guardrail the chat path uses (#697-based
        # validation): args must be a dict, every value must be a JSON
        # type, no string field can exceed ``MAX_TOOL_ARG_LENGTH``.
        # Without this, a realtime / MCP / A2A caller could ship a
        # non-dict ``arguments`` (crashes at ``**effective_args``) or
        # an oversize string payload that bypasses the documented
        # guardrails and reaches the tool directly.
        is_valid, validation_error = validate_tool_arguments(tool_name, args)
        if not is_valid:
            logging.warning(
                "[GOVERNED-DISPATCH] arg validation failed source=%s tool=%s err=%s %s",
                source, tool_name, _TOOL_VALIDATION_ERROR,
                content_log_summary(str(validation_error)),
            )
            return {"success": False, "error": f"Invalid tool arguments: {validation_error}"}

        # #3396: the same direct-tool argument rules as the chat path's
        # ``_dispatch_direct_tool``, applied before PRE_TOOL_USE.
        args, argument_error = normalize_direct_tool_arguments(
            tool_name, found_tool, args
        )
        if argument_error is not None:
            logging.warning(
                "[GOVERNED-DISPATCH] argument check failed source=%s tool=%s err=%s %s",
                source, tool_name, _TOOL_ARGUMENT_ERROR,
                content_log_summary(argument_error),
            )
            await record_tool_rejection(
                self,
                tool_name=tool_name,
                reason=argument_error,
                action=ACTION_TOOL_VALIDATION,
                args=args,
                evidence=allowlist_evidence(self, call_context, tool_name),
            )
            return {"success": False, "error": f"Invalid tool arguments: {argument_error}"}
        # The argument check is the last guardrail, as in ``_dispatch_direct_tool``.
        record_tool_acceptance(self, call_context, tool_name)

        logging.info(
            "[GOVERNED-DISPATCH] source=%s session=%s tool=%s feature=%s",
            source, session_id, tool_name, feature_name,
        )
        from kestrel_sovereign.tools.effect_journal import (
            execute_tool_effect, require_persistent_tool_effects,
        )
        require_persistent_tool_effects(self)
        from kestrel_sovereign.agent.tool_registry import _capture_tool_feature_registration

        registration_validator = _capture_tool_feature_registration(self, found_tool,
            found_feature if found_feature is not None else self._feature_for_tool_owner(
                self._tool_to_feature.get(tool_name)), tool_name=tool_name)

        # --- PRE_TOOL_USE hook ---
        # The real HookManager threads input through the hook chain,
        # mutating ``pre_input.tool_input`` whenever a MODIFY hook
        # returns ``updated_input``; the final HookOutput at the end of
        # the chain is a fresh ``allow()`` with NO ``updated_input``
        # set.  So to read post-MODIFY args we look at
        # ``pre_input.tool_input`` (the threaded payload), not at the
        # returned HookOutput.  Single-hook fixtures and unit tests
        # that return ``updated_input`` directly on a HookOutput are
        # honored too for the case where a hook short-circuits with
        # modified input.
        pre_input = HookInput(
            session_id=session_id,
            hook_event_name=HookEvent.PRE_TOOL_USE.value,
            tool_name=tool_name,
            tool_input=args,
            feature_name=feature_name,
        )
        pre_output = await self.hooks_manager.execute_hooks(
            HookEvent.PRE_TOOL_USE, pre_input,
        )
        # Resolve effective args (post-hook) BEFORE the deny/ASK
        # branches so the inline-executor wrapper's audit reflects
        # the hook-rewritten arguments even when the dispatch is
        # blocked. A PRE_TOOL_USE redactor running before a denial
        # must not be undone by the breadcrumb.
        post_hook_args = decided_tool_input(pre_input, pre_output)
        _record_tool_arguments(dispatch_meta, post_hook_args, execution)
        if _capture is not None:
            _capture["effective_args"] = post_hook_args

        # ASK is just as blocking as DENY — a hook returning ASK is
        # routing the call to an approval queue and the tool MUST NOT
        # run until that approval lands.  Surfaced to the caller as a
        # tool-shaped error so the realtime model can self-correct
        # rather than wedge the session waiting on a side channel. The
        # shared gate keeps this identical across every dispatch surface,
        # and refuses a call whose hooks decided on arguments that are not a
        # JSON object: it could only fail once started (#4821).
        blocked = evaluate_blocking_decision(pre_output) or arguments_refusal(post_hook_args)
        if blocked is not None:
            logging.info(
                "[GOVERNED-DISPATCH] blocked (%s) source=%s tool=%s reason %s",
                blocked.decision.value, source, tool_name,
                content_log_summary(str(blocked.reason)),
            )
            return blocked.envelope

        # #3921: the hooks authorized ``post_hook_args``; a rewrite the tool's
        # wrapper would still coerce is not what it runs with.
        rewrite_error = hook_rewrite_argument_error(tool_name, found_tool, post_hook_args)
        if rewrite_error is not None:
            logging.warning(
                "[GOVERNED-DISPATCH] hook rewrite refused source=%s tool=%s err=%s %s",
                source, tool_name, ToolArgumentRewriteError.__name__,
                content_log_summary(rewrite_error),
            )
            return {"success": False, "error": f"Invalid tool arguments: {rewrite_error}"}

        # Honor hook-rewritten args at execution time.  Use explicit
        # ``is not None`` checks rather than truthiness — a hook may
        # legitimately rewrite args to ``{}`` (a constraint hook
        # clearing all arguments), and an ``or`` fallback would silently
        # discard that rewrite.  ``pre_output.updated_input`` covers
        # the single-hook short-circuit shape;  ``pre_input.tool_input``
        # carries the real HookManager's MODIFY accumulation across a
        # multi-hook chain (and defaults to ``args`` when no MODIFY ran).
        effective_args = post_hook_args
        if argument_guard is not None:
            await argument_guard(effective_args, found_tool.schema)
        effective_args = deepcopy(effective_args)
        execution.arguments = effective_args
        dispatch_meta['arguments'] = effective_args

        # --- Execute the tool ---
        # Deliberately no span here (#2639): the observability hook's
        # OpenInference TOOL span is the one source of truth for tool
        # executions.
        exec_start = time.time()
        require_execution_work(self)

        async def execute_registered():
            execution.started = True
            result = await found_tool.execute(**effective_args)
            execution.returned = True
            return result

        result = await execute_tool_effect(self, registration=[feature_name, tool_name],
            arguments=effective_args, execute=execute_registered,
            expected_generation=selected_generation, validate_registration=registration_validator,
            execution_lifetime=execution_lifetime, witness=execution)
        mark_current_invocation_effect_completed(session_id)
        require_execution_work(self)
        exec_duration_ms = int((time.time() - exec_start) * 1000)
        # #2641: envelope-carried parts → the owning turn's collector. The
        # codex inline executor wraps this call in ``bind_part_collector``, so
        # a tool that attached parts to its envelope (explicit
        # ``ToolResult.parts`` or the no-collector ``emit_part`` fallback)
        # still lands them on the turn. Collector-less transports (voice,
        # MCP, A2A) no-op and keep the envelope copy.
        self._reemit_envelope_parts(result)

        # --- POST_TOOL_USE hook (parallel, non-blocking) ---
        post_input = HookInput(
            session_id=session_id,
            hook_event_name=HookEvent.POST_TOOL_USE.value,
            tool_name=tool_name,
            tool_input=effective_args,
            feature_name=feature_name,
            tool_response=result if isinstance(result, dict) else {"result": str(result)},
            execution_time_ms=exec_duration_ms,
        )
        return await _complete_post_tool_result(
            self, result, post_input, adapter=f"named:{source}:{feature_name}.{tool_name}",
            dispatch_start=exec_start, dispatch_id=call_context.ledger_id,
            execution_witness=execution,
            on_audited=lambda status: _mark_tool_dispatch_audited(
                dispatch_meta, execution, status=status,
            ),
        )

    def _resolve_named_tool(self, tool_name: str) -> tuple[Any, Any]:
        """Find an ``(AgentTool, Feature)`` pair by tool name.

        Walks ``self.features`` directly rather than the explored-tools
        cache so external transports work on features that haven't been
        subagent-dispatched yet (the cache only fills after first chat
        dispatch into a feature).  First match wins — tool names are
        expected to be globally unique within an agent's enabled-feature
        set.

        A soft-disabled feature (kept LOADED with ``enabled=False`` by the
        ``/disable`` endpoint so ``/enable`` can restore the same instance)
        is skipped: its ``@tool`` methods must NOT resolve while disabled,
        matching the "not registered with any enabled feature" contract
        ``execute_named_tool`` documents (kestrel-sovereign#2522 P1). The
        subagent-dispatcher fallback is gated the same way — it resolves
        through ``_visible_features_by_tool_name``, which also honours
        ``enabled``.

        Returns ``(None, None)`` when no enabled feature exposes a tool by
        that name; the public ``execute_named_tool`` turns that into a
        ``ValueError`` (or, for subagent-dispatcher names, falls through
        to ``_resolve_named_subagent``).
        """
        features = getattr(self, "features", {}) or {}
        for feature in features.values():
            if not getattr(feature, "enabled", True):
                continue
            get_tools = getattr(feature, "get_tools", None)
            if get_tools is None:
                continue
            try:
                tools = get_tools() or []
            except Exception:  # noqa: BLE001 — one broken feature mustn't block lookup
                continue
            for tool in tools:
                if getattr(tool, "name", None) == tool_name:
                    return tool, feature
        return None, None

    def _resolve_named_subagent(self, tool_name: str) -> Optional[Any]:
        """Find a Feature whose subagent-dispatcher tool name matches.

        Each feature that supports subagent dispatch is advertised to
        the LLM with the orchestrator-tool def from
        ``Feature.to_orchestrator_tool()`` — its ``name`` is
        ``feature.tool_name`` (snake_case class name, e.g.
        ``memory_feature``). The chat path resolves these via
        ``_visible_features_by_tool_name``; this helper is the
        equivalent for ``execute_named_tool`` so external transports
        can also dispatch them.

        Returns ``None`` when no feature claims this name or when no
        feature supports subagent dispatch (matches the visibility
        rules the chat path uses).
        """
        features_by_name = getattr(self, "_visible_features_by_tool_name", None)
        if not callable(features_by_name):
            return None
        try:
            visible = features_by_name() or {}
        except Exception:  # noqa: BLE001 — diagnostics elsewhere
            return None
        return visible.get(tool_name)

    @host_approval_scope()
    @feature_dispatch_scope()
    async def _execute_named_subagent(
        self,
        feature: Any,
        *,
        tool_name: str,
        args: dict,
        session_id: str,
        source: str,
        _capture: Optional[Dict[str, Any]] = None,
        call_context: Optional[ToolCallContext] = None,
        execution=None,
        dispatch_meta: Optional[Dict[str, Any]] = None,
    ) -> Any:
        """Run a feature subagent through the governance stack.

        Mirrors ``_dispatch_feature_tool`` (the chat path) but in the
        ``execute_named_tool`` shape: no streaming/event-emit side
        channels. The hooks (``PRE_SUBAGENT_CALL`` / ``POST_SUBAGENT_CALL``)
        and denied-tools stripping ARE applied — that's the security
        envelope subagent dispatch sits inside, separate from the
        ``PRE_TOOL_USE`` / ``POST_TOOL_USE`` envelope individual tools
        sit inside.

        The envelope's ``a2a_tool_dispatches`` row is written here, under
        ``call_context.ledger_id``, once the dispatch completes: refused,
        failed or returned (#3778). The subagent's own calls name that id as
        their parent, so the row is written on every transport, including
        one with no inline caller to record it, and before a codex turn that
        ran it could fail ahead of recording its executed calls. The codex
        inline caller (``_capture``) receives the single-use receipt that the
        row was written, so its recorder does not write it again. When the
        write was not confirmed it receives the plain payload instead, and its
        recorder writes the row under the same id. Either carries the result's
        serialized form, so a ``ToolResult`` keeps its status. Every other
        caller receives the result itself. The row and the inline caller name
        the arguments the subagent ran with, after the inner ``PRE_TOOL_USE``
        chain's rewrites.

        Args:
            feature: The Feature subagent to dispatch to.
            tool_name: Original tool name the caller invoked (passed
                into hook context).
            args: Dispatch args. The LLM-facing tool def declares
                ``task`` (required) and ``context`` (optional); we
                surface both.
            session_id / source / _capture: Same as ``execute_named_tool``.
            call_context: The call's place in its turn (#2935), recorded as
                accepted once the argument guardrail passes, before the
                permission hooks, as the chat path records a subagent call.
            execution / dispatch_meta: ``execute_named_tool``'s execution
                facts, marked audited once the envelope's row is written.
        """
        from kestrel_sovereign.features.base import feature_hook_name

        feature_name = feature_hook_name(feature)
        dispatch_start = time.time()
        adapter = f"named:{source}:{type(feature).__name__}.execute_as_subagent"
        from kestrel_sovereign.agent.tool_allowlist import registry_generation

        selected_generation = registry_generation(self)
        feature_dispatch = feature.execute_as_subagent
        from kestrel_sovereign.agent.tool_registry import _capture_tool_feature_registration
        validate_feature_registration = _capture_tool_feature_registration(
            self, None, feature, require_registered=True)

        async def _recorded(row_args, result, *, status=None, error_class=None,
                            error_message=None):
            """Write the envelope's row, then return what the caller receives."""
            payload = result
            if not isinstance(payload, dict):
                from kestrel_sovereign.features.base import _serialize_tool_result

                payload = _serialize_tool_result(result)
                if not isinstance(payload, dict):
                    payload = {"result": payload}
            if error_class is None and error_message is None:
                error_message, error_class = _extract_inline_error_fields(payload)
            status = infer_tool_result_status(payload, status)
            written = []

            def _on_written():
                written.append(True)
                _mark_tool_dispatch_audited(dispatch_meta, execution, status=status)

            await _write_tool_dispatch(
                self, tool_name=tool_name, adapter=adapter,
                args=row_args if isinstance(row_args, dict) else {}, result=payload,
                session_id=session_id, dispatch_start=dispatch_start,
                status_hint=status, error_class=error_class,
                error_message=error_message,
                dispatch_id=None if call_context is None else call_context.ledger_id,
                on_written=_on_written, execution_witness=execution,
            )
            if _capture is None:
                return result
            if not written:
                # No row to vouch for: the inline recorder writes it, under
                # the same ``dispatch_id``, from the plain payload.
                return payload
            return _AuditedDeferredResult(
                payload, host=self, tool_name=tool_name, session_id=session_id,
            )

        # Same arg-validation guardrail individual tools get.
        is_valid, validation_error = validate_tool_arguments(tool_name, args)
        if not is_valid:
            logging.warning(
                "[GOVERNED-DISPATCH] subagent arg validation failed source=%s feature=%s "
                "err=%s %s",
                source, feature_name, _TOOL_VALIDATION_ERROR,
                content_log_summary(str(validation_error)),
            )
            return await _recorded(
                args,
                {"success": False, "error": f"Invalid tool arguments: {validation_error}"},
                status="error", error_class=_TOOL_VALIDATION_ERROR,
                error_message=f"Tool validation failed: {validation_error}",
            )
        record_tool_acceptance(self, call_context, tool_name)

        logging.info(
            "[GOVERNED-DISPATCH] source=%s session=%s subagent=%s",
            source, session_id, feature_name,
        )

        # --- PRE_SUBAGENT_CALL hook ---
        pre_input = HookInput(
            session_id=session_id,
            hook_event_name=HookEvent.PRE_SUBAGENT_CALL.value,
            tool_name=tool_name,
            tool_input=args,
            feature_name=feature_name,
        )
        pre_output = await self.hooks_manager.execute_hooks(
            HookEvent.PRE_SUBAGENT_CALL, pre_input,
        )
        post_hook_args = decided_tool_input(pre_input, pre_output)
        _record_tool_arguments(dispatch_meta, post_hook_args, execution)
        if _capture is not None:
            _capture["effective_args"] = post_hook_args

        # The call carries on with exactly what this chain decided, and only
        # a JSON object: the call as it stood before the chain does not stand
        # in for anything else (#4821).
        blocked = evaluate_blocking_decision(pre_output) or arguments_refusal(post_hook_args)
        if blocked is not None:
            logging.info(
                "[GOVERNED-DISPATCH] subagent blocked (%s) source=%s feature=%s reason %s",
                blocked.decision.value, source, feature_name,
                content_log_summary(str(blocked.reason)),
            )
            # As the chat path records a refused subagent call (#3953): an
            # ASK is a ``policy_denied`` row its ``error_class`` names.
            return await _recorded(
                post_hook_args, blocked.envelope, status="policy_denied",
                error_class="ApprovalRequired" if blocked.is_ask else "PermissionDenied",
                error_message=blocked.reason,
            )

        effective_args = post_hook_args
        denied_tools = await self._get_denied_tools(feature_name)
        if denied_tools:
            logging.info(
                "[SECURITY] stripping denied tools from subagent %s: %s",
                feature_name, denied_tools,
            )

        # Parity with chat path's ``_dispatch_feature_tool``: it fires
        # the inner PRE_TOOL_USE / POST_TOOL_USE envelope around the
        # actual ``execute_as_subagent`` call (via
        # ``_execute_tool_with_hooks``). Hooks registered only for
        # PRE_TOOL_USE that today observe chat-path feature dispatches
        # (audit / observability / argument-redactor hooks) must see
        # the same call on the codex inline-executor path — otherwise
        # this fix would create a transport-side asymmetry in the
        # governance envelope (codex review P1 on PR #1385).
        inner_pre = HookInput(
            session_id=session_id,
            hook_event_name=HookEvent.PRE_TOOL_USE.value,
            tool_name=tool_name,
            tool_input=effective_args,
            feature_name=feature_name,
        )
        with call_check_scope(inner_pre) as approval_check:
            inner_pre_output = await self.hooks_manager.execute_hooks(
                HookEvent.PRE_TOOL_USE, inner_pre,
            )
            # PRE_TOOL_USE can also DENY/ASK (e.g. SecurityHook enforcing
            # a deny-list per-tool); honor that even though the outer
            # PRE_SUBAGENT_CALL already passed. A dispatch a person's
            # approval answered runs only as the call they approved, with
            # the arguments they approved; the check ends with the scope
            # (#4821). One snapshot of the decided arguments is checked, run
            # and recorded, and only a JSON object runs.
            inner_decided = decided_tool_input(inner_pre, inner_pre_output)
            inner_blocked = (
                evaluate_blocking_decision(inner_pre_output)
                or dispatch_approval_refusal(approval_check, inner_pre, inner_decided)
                or arguments_refusal(inner_decided)
            )
        if inner_blocked is not None:
            # The breadcrumb and the completion hook both report what this
            # chain refused, not what the outer PRE_SUBAGENT_CALL chain
            # allowed: a redaction made before the refusal stays made (#3953).
            refused_args = inner_decided
            if _capture is not None:
                _capture["effective_args"] = refused_args
            await self._fire_post_subagent_hook(
                session_id=session_id, tool_name=tool_name,
                feature_name=feature_name, effective_args=refused_args,
                result=inner_blocked.envelope,
                exec_duration_ms=0,
            )
            return await _recorded(
                refused_args, inner_blocked.envelope, status="policy_denied",
                error_class=(
                    "ApprovalRequired" if inner_blocked.is_ask else "PermissionDenied"
                ),
                error_message=inner_blocked.reason,
            )
        # Honor inner-MODIFY rewrites for the same reason the outer
        # hook does — a PRE_TOOL_USE redactor on subagent args must
        # apply to the call that actually runs. The call runs with the
        # snapshot the check above read, a JSON object, and only with it:
        # neither the call nor an argument a hook removed from it is restored
        # from an earlier view of the call, so it does not run and is not
        # recorded (#4821). The completion hooks, the envelope's row and the
        # inline caller all report the binding that ran, not one a redactor
        # rewrote before it ran (#3778).
        effective_args = inner_decided
        if _capture is not None:
            _capture["effective_args"] = effective_args
        task = effective_args.get("task", "")
        context = effective_args.get("context")

        exec_start = time.time()
        # Codex P2 on PR #1385: chat-path ``_dispatch_feature_tool``
        # catches subagent exceptions and returns a tool-shaped error
        # envelope (via ``_handle_feature_error``) instead of letting
        # them propagate. For the codex inline-executor path the same
        # contract matters: an exception should become a
        # model-visible failure result, not a transport-level error
        # that kills the whole stream. POST_SUBAGENT_CALL still fires
        # on the failure path so observability/audit hooks see every
        # dispatch outcome.
        require_execution_work(self)
        try:
            with optional_span("agent.feature_dispatch", {
                OI_SPAN_KIND: OI_SPAN_KIND_CHAIN,
                # Read defensively: this mixin can be hosted by a minimal /
                # duck-typed object with no ``agent_name`` (see the dispatcher
                # site in #2699). ``optional_span`` drops the None, so telemetry
                # stamping never turns into a hard dependency that crashes an
                # otherwise-valid dispatch.
                KESTREL_AGENT_NAME: getattr(self, "agent_name", None),
                # #2916: group the dispatch under the same session band as the
                # turn span that drove it. ``real_session_id`` drops the
                # sentinels this parameter also carries, and ``optional_span``
                # then drops the None.
                KESTREL_SESSION_ID: real_session_id(session_id),
                "agent.session_id": real_session_id(session_id),
                "feature.name": getattr(feature, "tool_name", feature_name),
                "tool.source": source,
            }):
                result = await _execute_feature_subagent(
                    self, feature, feature_dispatch,
                    dict(task=task, context=context, denied_tools=denied_tools),
                    selected_generation=selected_generation,
                    validate_feature_registration=validate_feature_registration,
                    execution=execution,
                    dispatch_meta=dispatch_meta, audit_args=effective_args,
                    session_id=session_id, adapter=adapter,
                    dispatch_start=dispatch_start, dispatch_id=call_context.ledger_id)
                result = _discard_tool_supplied_receipt(result)
                mark_current_invocation_effect_completed(session_id)
                require_execution_work(self)
        except ExecutionAuthorityError:
            raise
        except Exception as e:  # noqa: BLE001 — boundary catch is the contract
            if is_tool_execution_terminal_error(e) or isinstance(e, ResourceConflict):
                raise
            logging.warning(
                "[GOVERNED-DISPATCH] subagent execute raised source=%s feature=%s err=%s\n%s",
                source, feature_name, exception_log_summary(e), exception_frames(e),
            )
            exec_duration_ms = int((time.time() - exec_start) * 1000)
            err_result = {
                "success": False,
                "error": f"Subagent {feature_name} failed: {e}",
            }
            await self._fire_post_subagent_hook(
                session_id=session_id, tool_name=tool_name,
                feature_name=feature_name, effective_args=effective_args,
                result=err_result, exec_duration_ms=exec_duration_ms,
            )
            return await _recorded(
                effective_args, err_result, status="error",
                error_class=type(e).__name__, error_message=str(e),
            )
        exec_duration_ms = int((time.time() - exec_start) * 1000)
        # #2641: envelope-carried subagent parts → this turn's collector (the
        # codex inline executor re-binds it around this call, so parts emitted
        # on the app-server's reader tasks still reach the owning turn).
        self._reemit_envelope_parts(result)
        self._register_explored_feature_tools_after_dispatch(feature, result)

        # Emit tool update event for progressive disclosure (#1315)
        # After exploring a feature for the first time, notify connected clients
        # (particularly realtime voice sessions) of the updated tool registry
        await self._emit_tool_update_event(session_id)

        # --- POST_TOOL_USE hook (inner envelope; parity with chat path) ---
        inner_post = HookInput(
            session_id=session_id,
            hook_event_name=HookEvent.POST_TOOL_USE.value,
            tool_name=tool_name,
            tool_input=effective_args,
            feature_name=feature_name,
            tool_response=result if isinstance(result, dict) else {"result": str(result)},
            execution_time_ms=exec_duration_ms,
        )
        await self.hooks_manager.execute_hooks_parallel(
            HookEvent.POST_TOOL_USE, inner_post,
        )

        # --- POST_SUBAGENT_CALL hook (outer envelope) ---
        await self._fire_post_subagent_hook(
            session_id=session_id, tool_name=tool_name,
            feature_name=feature_name, effective_args=effective_args,
            result=result, exec_duration_ms=exec_duration_ms,
        )
        recorded = await _recorded(effective_args, result)
        require_execution_work(self)
        return recorded

    async def _fire_post_subagent_hook(
        self,
        *,
        session_id: str,
        tool_name: str,
        feature_name: str,
        effective_args: dict,
        result: Any,
        exec_duration_ms: int,
    ) -> None:
        """Emit POST_SUBAGENT_CALL. Factored out so failure paths
        (PRE_TOOL_USE deny, subagent exception) can still fire it
        without duplicating the HookInput construction."""
        post_input = HookInput(
            session_id=session_id,
            hook_event_name=HookEvent.POST_SUBAGENT_CALL.value,
            tool_name=tool_name,
            tool_input=effective_args,
            feature_name=feature_name,
            tool_response=result if isinstance(result, dict) else {"result": str(result)},
            execution_time_ms=exec_duration_ms,
        )
        await self.hooks_manager.execute_hooks_parallel(
            HookEvent.POST_SUBAGENT_CALL, post_input,
        )

    def _register_explored_feature_tools_after_dispatch(self, feature: Any, result: Any) -> None:
        """Mount a feature's tools as direct tools once a dispatch to it succeeded.

        A failed dispatch mounts nothing. Mounted tools stay in every later
        request for the life of the process, so mounting after a failure makes
        the failure permanent. On 2026-12-17 an MCPAgent dispatch failed
        because the provider refused requests carrying its tool definitions.
        The failure path still mounted those 11 tools, and every later request
        from that agent was refused until a restart.
        """
        if is_failure_envelope(result):
            logging.info(
                "[DYNAMIC-TOOLS] Not mounting tools for %r: its dispatch failed",
                getattr(feature, "tool_name", feature),
            )
            return
        self._register_explored_feature_tools(feature)

    async def _emit_tool_update_event(self, session_id: str) -> None:
        """Emit a tools_updated SSE event for progressive disclosure (#1315).

        Called after _register_explored_feature_tools to notify connected
        clients (particularly realtime voice sessions) that the bounded tool
        registry has changed. Clients can then push a session.update over
        their data channel to refresh the LLM's advertised tool set.
        """
        try:
            # Build the updated bounded tool list (same view the voice session
            # would get on initial mint)
            tools = self.build_progressive_tool_schemas(
                include_direct_tools=False,
                max_direct_tools=60,
            )

            await self.emit_event("tools_updated", {
                "session_id": session_id,
                "tools": tools,
            })
        except Exception as e:
            if is_execution_control_error(e):
                raise
            # Never let event emission break the tool execution path
            logging.warning(
                "Failed to emit tools_updated event for session %s: %s",
                session_id, e, exc_info=True,
            )

    # ------------------------------------------------------------------
    # Shared helpers used by both streaming and non-streaming loops
    # ------------------------------------------------------------------

    @staticmethod
    def _reemit_envelope_parts(result: Any) -> None:
        """Deliver envelope-carried typed parts into the active turn collector.

        #2641: tools (and whole subagent runs) can attach first-class parts to
        their result envelope's ``parts`` field instead of relying on the
        ``emit_part`` ContextVar reaching them. After a dispatch returns, this
        re-emits each entry into the parent turn's collector so the eventual
        PART sentinels land exactly where they always did — right after the
        dispatching tool. Entries are re-sanitized (same type/size rules as
        ``emit_part``); off a streaming turn (no collector bound) this is a
        no-op and the envelope remains the caller's to consume.
        """
        if not isinstance(result, dict):
            return
        parts = result.get("parts")
        if not isinstance(parts, list) or not parts:
            return
        collector = current_part_collector()
        if collector is None:
            return
        for entry in parts:
            clean = sanitize_part(entry)
            if clean is not None:
                collector.append(clean)

    @staticmethod
    def _build_tool_calls_msg(tool_calls) -> list:
        """Convert LLMResponse tool_calls to OpenAI-format dicts."""
        return [tool_call_history_entry(tc) for tc in tool_calls]

    @staticmethod
    def _extract_response_reasoning_content(response: LLMResponse) -> Optional[str]:
        """Return provider reasoning that must be replayed with tool history."""
        raw = getattr(response, "raw", None)
        if isinstance(raw, dict):
            reasoning = raw.get("reasoning_content")
            return reasoning if isinstance(reasoning, str) and reasoning else None

        try:
            message = raw.choices[0].message
        except (AttributeError, IndexError, TypeError):
            return None

        reasoning = getattr(message, "reasoning_content", None)
        return reasoning if isinstance(reasoning, str) and reasoning else None

    def _build_assistant_tool_history_msg(self, response: LLMResponse) -> dict:
        """Build an assistant history message for replaying tool calls."""
        assistant_msg = {"role": "assistant", "content": response.content or ""}
        if response.tool_calls:
            assistant_msg["tool_calls"] = self._build_tool_calls_msg(response.tool_calls)

        reasoning_content = self._extract_response_reasoning_content(response)
        # Reasoning replay is only valid for assistant tool-call history.
        # Text-only answers keep provider reasoning out of follow-up context.
        if reasoning_content and response.tool_calls:
            assistant_msg["reasoning_content"] = reasoning_content

        return assistant_msg

    async def _dispatch_tool_call(
        self,
        tool_call,
        features_by_tool_name: dict,
        known_tools: set,
        messages: list,
        iteration: int,
        user_message: Optional[str],
        *,
        tool_events: Optional[list] = None,
        tool_results: Optional[list] = None,
        streaming: bool = False,
        session_id: str = "orchestrator",
        effective_model: Optional[str] = None,
        bound_tool=None,
        bound_execution=None,
        source: str = "model",
    ):
        """
        Dispatch a single tool call — used by both streaming and non-streaming loops.

        Yields status strings when streaming=True.
        Returns the tool result dict.
        """
        _init_constants()
        tool_name = tool_call.name
        args = tool_call.arguments if isinstance(tool_call.arguments, dict) else {}
        log_prefix = "[ORCHESTRATOR-STREAM]" if streaming else "[ORCHESTRATOR]"
        dispatch_start = time.time()
        dispatch_meta: Dict[str, Any] = {}
        bound_adapter = f"{bound_tool.owner}.{tool_name}" if bound_tool is not None else None

        from kestrel_sovereign.signals.constitution_canary import (
            PHANTOM_RECEIPT_TOOL_NAME,
        )

        # #2935: count this call into its turn, so a refusal can say where in
        # the turn it happened and whether the name was accepted earlier. The
        # constitution receipt call is a call of the turn too.
        call_context = begin_tool_call(self, known_tools)

        if bound_tool is not None:
            bound_tool.require_current()
            if not callable(getattr(getattr(self, "observability_store", None), "log_tool_dispatch", None)):
                raise ResourceUnsupported("Required tool dispatch audit store is unavailable")

        if tool_name == PHANTOM_RECEIPT_TOOL_NAME and bound_tool is None:
            handler = getattr(self, "_handle_constitution_receipt_tool", None)
            if not callable(handler):
                result = {
                    "success": False,
                    "error": "constitution receipt handler unavailable",
                }
            else:
                result = await handler(**args)
            result_json = json.dumps(result)
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": result_json,
                }
            )
            if tool_results is not None:
                tool_results.append(
                    {
                        "tool_call_id": tool_call.id,
                        "name": tool_name,
                        "arguments": args,
                        "result": {
                            "success": bool(result.get("success")),
                            "status": "ok" if result.get("success") else "error",
                        },
                    }
                )
            return result

        # Validate tool arguments before execution
        native_context = bound_execution.native_action if bound_execution is not None else None
        is_valid, validation_error = validate_tool_arguments(
            tool_name, args, known_tools=known_tools,
            **({'redact_paths': True} if native_context is not None else {}),
        )
        if not is_valid:
            logging.warning(
                "%s Tool validation failed: tool=%r err=%s %s",
                log_prefix, tool_name, _TOOL_VALIDATION_ERROR,
                content_log_summary(str(validation_error)),
            )
            # #2929: this refusal happens BEFORE PRE_TOOL_USE, so nothing else
            # in the stack will record it. Write the security-audit row here or
            # the call vanishes with no evidence it was ever attempted.
            await record_tool_rejection(
                self,
                tool_name=tool_name,
                reason=validation_error or "tool validation failed",
                action=ACTION_TOOL_VALIDATION,
                args=args,
                native_action=native_context,
                evidence=allowlist_evidence(self, call_context, tool_name),
            )
            result = {"success": False, "error": f"Tool validation failed: {validation_error}"}
            # #1659: a start sentinel was already emitted for this call, so it
            # must terminate — record start+error tool_events here (this path
            # returns before the normal start append) so the card renders as an
            # error on reload, and the post-batch sentinel emit resolves it live.
            if streaming and tool_events is not None:
                tool_events.append({'type': 'start', 'tool': tool_name})
                tool_events.append({
                    'type': 'error', 'tool': tool_name,
                    'error': f'Tool validation failed: {validation_error}',
                })
            from kestrel_sovereign.features.base import _serialize_tool_result
            from kestrel_sovereign.security.narration_check import (
                summarize_tool_result_for_audit,
            )
            serialized_result = _serialize_tool_result(result)
            result_json = json.dumps(serialized_result)
            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": result_json
            })
            if tool_results is not None:
                tool_results.append({
                    "tool_call_id": tool_call.id,
                    "name": tool_name,
                    "arguments": args,
                    "result": summarize_tool_result_for_audit(serialized_result),
                })
            await OrchestratorEngineMixin._log_tool_dispatch(
                self,
                tool_name=tool_name,
                adapter=bound_adapter or OrchestratorEngineMixin._tool_call_adapter(
                    self, tool_name, features_by_tool_name
                ),
                args=args,
                result=result,
                session_id=session_id,
                dispatch_start=dispatch_start,
                status_hint="error",
                error_class=_TOOL_VALIDATION_ERROR,
                error_message=f"Tool validation failed: {validation_error}",
                dispatch_id=call_context.ledger_id,
                **({"required": True} if bound_tool is not None else {}),
                execution_witness=bound_execution,
            )
            if bound_execution is not None:
                bound_execution.audit_recorded = True
            return result

        # Stream tool start indicator
        if streaming and tool_events is not None:
            tool_events.append({'type': 'start', 'tool': tool_name})

        dispatch_event_id = await self.observability_store.log_tool_call(
            agent_name=self.did,
            tool_name=f"feature_dispatch:{tool_name}",
            metadata={**({'arguments': args} if native_context is None else action_audit(native_context, args)),
                      'iteration': iteration, 'source': source},
            **({"session_id": session_id} if bound_tool is not None else {}),
        )

        if bound_execution is not None:
            bound_execution.admitted = True

        feature = features_by_tool_name.get(tool_name)
        result = None
        # A name the *visible* maps don't carry may still be live: a
        # context-hidden feature dispatcher, or a feature tool that hasn't been
        # promoted to a direct schema yet. Resolve those against the registry
        # rather than reporting a loaded capability as unknown (#2929) — the
        # governance envelope is identical either way, since both branches
        # dispatch through the same PRE/POST_TOOL_USE path.
        registered_tool = registered_feature = None
        if feature is None and tool_name not in self._direct_tools:
            feature = self._registered_features_by_tool_name().get(tool_name)
            if feature is None:
                registered_tool, registered_feature = self._resolve_named_tool(
                    tool_name
                )

        # A tool that dispatches another by name from here makes a nested
        # call, positioned at this one rather than counted again (#2935).
        with tool_call_scope(self, call_context):
            if bound_tool is not None:
                result = await self._dispatch_direct_tool(
                    tool_call, tool_name, args, dispatch_start, dispatch_event_id,
                    tool_events=tool_events, streaming=streaming,
                    session_id=session_id, dispatch_meta=dispatch_meta,
                    call_context=call_context, tool=bound_tool.tool,
                    bound_tool=bound_tool, feature_name=bound_tool.security_feature,
                    bound_execution=bound_execution,
                )
            elif feature:
                # The guardrails are done with a subagent dispatch; anything that
                # refuses it from here on is the permission layer's decision.
                record_tool_acceptance(self, call_context, tool_name)
                result = await self._dispatch_feature_tool(
                    tool_call, feature, args, dispatch_start, dispatch_event_id,
                    user_message, tool_events=tool_events, streaming=streaming,
                    session_id=session_id, dispatch_meta=dispatch_meta,
                    effective_model=effective_model,
                    dispatch_id=call_context.ledger_id,
                )
            elif tool_name in self._direct_tools:
                result = await self._dispatch_direct_tool(
                    tool_call, tool_name, args, dispatch_start, dispatch_event_id,
                    tool_events=tool_events, streaming=streaming,
                    session_id=session_id, dispatch_meta=dispatch_meta,
                    call_context=call_context,
                )
            elif registered_tool is not None:
                result = await self._dispatch_direct_tool(
                    tool_call, tool_name, args, dispatch_start, dispatch_event_id,
                    tool_events=tool_events, streaming=streaming,
                    session_id=session_id, dispatch_meta=dispatch_meta,
                    tool=registered_tool, feature=registered_feature,
                    feature_name=(
                        getattr(registered_feature, "name", None)
                        or type(registered_feature).__name__
                    ),
                    call_context=call_context,
                )
            else:
                result = {"success": False, "error": f"Unknown feature tool: {tool_name}"}
                dispatch_meta.update({
                    "status": "error",
                    "error_class": "UnknownToolError",
                    "error_message": f"Unknown feature tool: {tool_name}",
                })
                dispatch_duration = int((time.time() - dispatch_start) * 1000)
                await self.observability_store.log_tool_response(
                    event_id=dispatch_event_id,
                    success=False,
                    duration_ms=dispatch_duration,
                    error_message=f"Unknown feature tool: {tool_name}",
                )
                if not streaming:
                    await self.observability_store.log_error(
                        agent_name=self.did,
                        error_type="unknown_feature_tool",
                        error_message=f"Unknown feature tool: {tool_name}",
                        metadata={"tool_name": tool_name, "available": list(features_by_tool_name.keys())}
                    )
                if streaming and tool_events is not None:
                    tool_events.append({'type': 'error', 'tool': tool_name, 'error': f'Unknown feature tool: {tool_name}'})
                # #2929: a name that survived the allowlist but resolves to no
                # loaded feature is still a refused capability request — record it
                # in the security audit alongside the guardrail rejections.
                await record_tool_rejection(
                    self,
                    tool_name=tool_name,
                    reason=f"Unknown feature tool: {tool_name}",
                    action=ACTION_TOOL_RESOLUTION,
                    args=args,
                    evidence=allowlist_evidence(self, call_context, tool_name),
                )

        # Add tool result to messages (with persistence for large results)
        from kestrel_sovereign.features.base import _serialize_tool_result
        from kestrel_sovereign.security.narration_check import (
            summarize_tool_result_for_audit,
        )
        serialized_result = _serialize_tool_result(result)
        result_json = json.dumps(serialized_result)

        if len(result_json) > MAX_TOOL_RESULT_CHARS:
            original_len = len(result_json)
            result_json = _build_persisted_preview(
                result_json, tool_name, original_len, cap=MAX_TOOL_RESULT_CHARS,
            )
            logging.info(f"{log_prefix} Large tool result ({original_len} chars) replaced with preview")
        else:
            logging.debug(
                "%s Tool result: chars=%d",
                log_prefix,
                len(result_json),
            )
        messages.append({
            "role": "tool",
            "tool_call_id": tool_call.id,
            "content": result_json
        })
        # Surface a SLIM result envelope for the post-response
        # narration check (#1042 layer 3). The summary keeps only
        # status/success/error — the fields ``analyze_narration``
        # actually reads — so registered POST_RESPONSE hooks
        # (including third-party plugins) don't receive sensitive
        # payload data. Caller passes ``tool_results=None`` when
        # narration check is disabled (ad-hoc paths, tests, non-
        # streaming flows that don't need it).
        if tool_results is not None:
            tool_results.append({
                "tool_call_id": tool_call.id,
                "name": tool_name,
                "arguments": args,
                "result": summarize_tool_result_for_audit(serialized_result),
            })

        # Record into context stats accumulator (if available on the agent)
        context_stats = getattr(self, "context_stats", None)
        if context_stats is not None and bound_tool is None:
            context_stats.record(tool_name, args, len(result_json))

        audited = (isinstance(result, _AuditedDeferredResult)
                   and result.claim(self, tool_name, session_id))
        if not audited and not dispatch_meta.get("audit_recorded"):
            await OrchestratorEngineMixin._log_tool_dispatch(
                self,
                tool_name=tool_name,
                adapter=bound_adapter or OrchestratorEngineMixin._tool_call_adapter(
                    self, tool_name, features_by_tool_name
                ),
                args=dispatch_meta.get("arguments", args),
                result=result,
                session_id=session_id,
                dispatch_start=dispatch_start,
                status_hint=dispatch_meta.get("status"),
                error_class=dispatch_meta.get("error_class"),
                error_message=dispatch_meta.get("error_message"),
                # A feature subagent's own calls name this row as their parent.
                dispatch_id=call_context.ledger_id,
                **({"required": True} if bound_tool is not None else {}),
                execution_witness=bound_execution,
            )

        if bound_execution is not None:
            bound_execution.audit_recorded = True

        if bound_tool is not None and dispatch_meta.get("binding_expired"):
            raise ResourceConflict("Tool registration expired; reopen the originating view")
        if bound_tool is not None and dispatch_meta.get("outcome_unknown"):
            raise ResourceOutcomeUnknown(dispatch_meta["error_message"]) from dispatch_meta["outcome_error"]

        return dict(result) if isinstance(result, _AuditedDeferredResult) else result

    def _tool_call_adapter(self, tool_name: str, features_by_tool_name: dict) -> str:
        """Return a stable adapter identifier for a dispatched tool call."""
        feature = features_by_tool_name.get(tool_name)
        if feature is not None:
            return f"{type(feature).__name__}.execute_as_subagent"
        feature_name = getattr(self, "_tool_to_feature", {}).get(tool_name)
        if feature_name:
            return f"{feature_name}.{tool_name}"
        return tool_name

    async def _log_tool_dispatch(
        self,
        *,
        tool_name: str,
        adapter: str,
        args: dict,
        result: Any,
        session_id: Optional[str],
        dispatch_start: float,
        status_hint: Optional[str] = None,
        error_class: Optional[str] = None,
        error_message: Optional[str] = None,
        required: bool = False,
        dispatch_id: Optional[str] = None,
        parent_dispatch_id: Optional[str] = None,
        execution_witness=None,
    ) -> None:
        """Build the canonical dispatch entry, optionally requiring persistence.

        ``dispatch_id`` names the row (the store assigns one when it is
        ``None``); ``parent_dispatch_id`` names the dispatch this call ran
        inside, such as the feature subagent envelope that made it (#3778).
        A native witness owns one joined write attempt, including its physical
        acknowledgment, before cancellation may retire the original owner.
        """
        if execution_witness is not None:
            if execution_witness.audit_attempted:
                if execution_witness.audit_error is not None:
                    raise retained_execution_error(execution_witness.audit_error)
                if execution_witness.audit_recorded:
                    return
                raise RuntimeError("Original tool dispatch audit is still pending")
            execution_witness.audit_attempted = True
            required = True
        try:
            observability_store = getattr(self, "observability_store", None)
            if observability_store is None:
                if required:
                    raise ResourceUnsupported("Required tool dispatch audit store is unavailable")
                return
            log_dispatch = getattr(observability_store, "log_tool_dispatch", None)
            if log_dispatch is None and not required:
                log_dispatch = getattr(observability_store, "log_structured_tool_call", None)
            if log_dispatch is None:
                if required:
                    raise ResourceUnsupported("Required tool dispatch audit writer is unavailable")
                return
            normalized_session_id = real_session_id(session_id)
            entry = ToolDispatchEntry(
                agent_did=self.did,
                session_id=normalized_session_id,
                turn_id=(
                    self._get_current_turn_id()
                    if callable(getattr(self, "_get_current_turn_id", None))
                    else None
                ) or "turn_unknown",
                tool_name=tool_name,
                adapter=adapter,
                args_redacted=(action_parameter_audit(args)
                    if execution_witness is not None and execution_witness.native_action is not None else args),
                result_status=infer_tool_result_status(result, status_hint),
                error_class=error_class,
                error_message=error_message,
                latency_ms=int((time.time() - dispatch_start) * 1000),
                result_size_bytes=tool_result_size_bytes(result),
                dispatch_id=dispatch_id,
                parent_dispatch_id=parent_dispatch_id,
                native_action=(execution_witness.native_action.to_dict()
                    if execution_witness is not None and execution_witness.native_action is not None else None),
            )
            if execution_witness is None:
                await log_dispatch(entry, **({"required": True} if required else {}))
            else:
                async def persist_original_audit():
                    await log_dispatch(entry, required=True)
                    # Retain the physical acknowledgement before propagating
                    # cancellation or any later ownership-cleanup failure.
                    execution_witness.audit_recorded = True

                outcome = await OrchestratorEngineMixin._execute_tool_operation_at_stop_boundary(
                    self, persist_original_audit, name="required-tool-dispatch-audit",
                )
                raise_owned_outcome(outcome, operation="original required tool dispatch audit",
                    retain_originals=True)
        except BaseException as exc:
            if execution_witness is not None:
                if execution_witness.audit_recorded:
                    raise
                if isinstance(exc, Exception) and not is_tool_execution_terminal_error(exc):
                    failure = ToolAuditUnconfirmedError(
                        "Required tool dispatch audit could not be confirmed. "
                        "Reconcile before retrying. Do not replay")
                    failure.__cause__ = exc
                    execution_witness.audit_error = failure
                    raise failure
                execution_witness.audit_error = exc
            if not isinstance(exc, Exception) or required or is_execution_control_error(exc):
                raise
            print(
                "a2a_tool_dispatches dispatch wrapper failed: "
                f"{exception_log_summary(exc)}",
                file=sys.stderr,
            )
        else:
            if execution_witness is not None:
                execution_witness.audit_recorded = True


    async def _dispatch_feature_tool(
        self, tool_call, feature, args, dispatch_start, dispatch_event_id,
        user_message, *, tool_events=None, streaming=False, session_id="orchestrator",
        dispatch_meta=None, effective_model=None, dispatch_id=None,
    ):
        """Dispatch to a feature subagent with hook enforcement.

        ``effective_model`` is the route/model the orchestrator resolved for
        this turn; it's forwarded into ``execute_as_subagent`` so the subagent's
        own reasoning call targets the same route the main turn used (#2352).

        ``dispatch_id`` is the dispatch's ``ledger_id``. The subagent's own
        calls name it as their parent, so a deferred result's row, which its
        completion writes here, is written under it too (#3778).
        """
        tool_name = tool_call.name
        from kestrel_sovereign.features.base import feature_hook_name

        hook_feature_name = feature_hook_name(feature)
        from kestrel_sovereign.agent.tool_allowlist import registry_generation
        from kestrel_sovereign.agent.tool_registry import _ToolExecution

        selected_generation = registry_generation(self)
        feature_dispatch = feature.execute_as_subagent
        from kestrel_sovereign.agent.tool_registry import _capture_tool_feature_registration
        validate_feature_registration = _capture_tool_feature_registration(
            self, None, feature, require_registered=True)
        execution = _ToolExecution()
        if dispatch_meta is None:
            dispatch_meta = {}

        refused: Dict[str, Any] = {}

        # One dispatch, one question: the PRE_TOOL_USE pass below does not
        # ask again about a call a person approved at PRE_SUBAGENT_CALL.
        @feature_dispatch_scope()
        async def operation():
            # --- PRE_SUBAGENT_CALL hooks ---
            subagent_hook_input = HookInput(
                session_id=session_id,
                hook_event_name=HookEvent.PRE_SUBAGENT_CALL.value,
                tool_name=tool_name,
                tool_input=args,
                feature_name=hook_feature_name,
            )
            subagent_hook_output = await self.hooks_manager.execute_hooks(
                HookEvent.PRE_SUBAGENT_CALL, subagent_hook_input
            )
            # DENY and ASK both block the subagent dispatch (F038). An ASK
            # routes to the approval queue; the subagent must NOT run now.
            blocked = evaluate_blocking_decision(
                subagent_hook_output,
                deny_reason_default="Subagent call blocked by policy",
            )
            if blocked is not None:
                reason = blocked.reason
                logging.warning(
                    "[HOOKS] Subagent blocked (%s): %s.%s - reason %s",
                    blocked.decision.value, hook_feature_name, tool_name,
                    content_log_summary(str(reason)),
                )
                result = blocked.envelope
                _record_tool_arguments(
                    dispatch_meta,
                    decided_tool_input(subagent_hook_input, subagent_hook_output),
                )
                if dispatch_meta is not None:
                    # ``a2a_tool_dispatches.result_status`` has no approval
                    # status, and the writer swallows a CHECK failure: an ASK is
                    # a ``policy_denied`` row its ``error_class`` names, or no
                    # row at all (#3953).
                    dispatch_meta.update({
                        "status": "policy_denied",
                        "error_class": (
                            "ApprovalRequired" if blocked.is_ask else "PermissionDenied"
                        ),
                        "error_message": reason,
                    })

                dispatch_duration = int((time.time() - dispatch_start) * 1000)
                await self.observability_store.log_tool_response(
                    event_id=dispatch_event_id,
                    success=False,
                    duration_ms=dispatch_duration,
                    error_message=reason,
                )
                if streaming and tool_events is not None:
                    tool_events.append({'type': 'error', 'tool': tool_name, 'error': reason[:200]})
                return result

            # Subagent hook allowed — collect denied tools before dispatch
            denied_tools = await self._get_denied_tools(hook_feature_name)
            if denied_tools:
                logging.info(f"[SECURITY] Stripping denied tools from {hook_feature_name}: {denied_tools}")

            async def _exec_feature(effective_args, f=feature, dt=denied_tools, em=effective_model):
                task = effective_args.get("task", "")
                context = effective_args.get("context")
                if not context and user_message:
                    context = f"User's original request: {user_message}"
                log_tag = "[STREAM] " if streaming else ""
                logging.info(f"{log_tag}Dispatching to feature subagent: {f.tool_name}")
                with optional_span("agent.feature_dispatch", {
                    OI_SPAN_KIND: OI_SPAN_KIND_CHAIN,
                    # Defensive read — minimal mixin hosts may lack ``agent_name``;
                    # ``optional_span`` drops the None (matches the site above).
                    KESTREL_AGENT_NAME: getattr(self, "agent_name", None),
                    # #2916: same session band as the driving turn span (matches
                    # the ``_execute_named_subagent`` site above).
                    KESTREL_SESSION_ID: real_session_id(session_id),
                    "agent.session_id": real_session_id(session_id),
                    "feature.name": f.tool_name,
                }):
                    r = await _execute_feature_subagent(
                        self, f, feature_dispatch,
                        dict(task=task, context=context, denied_tools=dt, model_override=em),
                        selected_generation=selected_generation,
                        validate_feature_registration=validate_feature_registration,
                        execution=execution,
                        dispatch_meta=dispatch_meta, audit_args=effective_args,
                        session_id=session_id,
                        adapter=f"{type(f).__name__}.execute_as_subagent",
                        dispatch_start=dispatch_start, dispatch_id=dispatch_id)
                self._register_explored_feature_tools_after_dispatch(f, r)
                return r

            # What the PRE_TOOL_USE chain refused, if it refuses: the dispatch row
            # and the completion hook report it rather than ``args``, on the error
            # path too, where a failed response write sends a refused call (#3953).

            def _on_refused(arguments):
                refused["arguments"] = arguments
                _record_tool_arguments(dispatch_meta, arguments)

            result = await self._execute_tool_with_hooks(
                tool_name=tool_name,
                feature_name=hook_feature_name,
                args=args,
                session_id=session_id,
                execute_fn=_exec_feature,
                audit_adapter=f"{type(feature).__name__}.execute_as_subagent",
                on_audited=lambda status: _mark_tool_dispatch_audited(
                    dispatch_meta, execution, status=status,
                ),
                on_refused=_on_refused,
                dispatch_id=dispatch_id, execution_witness=execution,
            )
            # #2641: parts the subagent's tools produced ride the result
            # envelope; ``_execute_tool_with_hooks`` re-emitted them into this
            # turn's collector before firing POST_TOOL_USE, so the streaming
            # loop drains them right after this dispatch's card and ahead of
            # any POST-hook-emitted parts.

            status = _returned_tool_status(result, dispatch_meta)
            dispatch_duration = int((time.time() - dispatch_start) * 1000)
            await self.observability_store.log_tool_response(
                event_id=dispatch_event_id,
                success=status == "success",
                duration_ms=dispatch_duration,
            )

            # Fire POST_SUBAGENT_CALL hook (non-blocking, parallel)
            post_hook_input = HookInput(
                session_id=session_id,
                hook_event_name=HookEvent.POST_SUBAGENT_CALL.value,
                tool_name=tool_name,
                tool_input=refused.get("arguments", args),
                feature_name=hook_feature_name,
                tool_response=result if isinstance(result, dict) else {"result": str(result)},
                execution_time_ms=dispatch_duration,
            )
            await self.hooks_manager.execute_hooks_parallel(
                HookEvent.POST_SUBAGENT_CALL, post_hook_input
            )
            require_execution_work(self)

            if streaming and tool_events is not None:
                tool_events.append({'type': 'complete', 'tool': tool_name, 'ms': dispatch_duration})
            return result

        async def failed(error, unknown):
            return await self._handle_feature_error(
                error, tool_name, hook_feature_name, refused.get("arguments", args),
                dispatch_start, dispatch_event_id, tool_events=tool_events,
                streaming=streaming, session_id=session_id,
                log_traceback=not isinstance(error, (
                    ConnectionError, TimeoutError, ValueError, KeyError, TypeError, AttributeError)),
                dispatch_meta=dispatch_meta,
            )

        return await _run_tool_execution(
            self, operation, execution=execution, dispatch_meta=dispatch_meta,
            session_id=session_id, on_failure=failed,
            on_terminal=lambda error: _record_terminal_tool_dispatch(
                self, error, execution, dispatch_meta, tool_name=tool_name,
                adapter=f"{type(feature).__name__}.execute_as_subagent",
                args=dispatch_meta.get("arguments", refused.get("arguments", args)),
                session_id=session_id, dispatch_start=dispatch_start,
                dispatch_id=dispatch_id),
        )

    def _security_feature_name_for_tool(self, tool_name: str) -> str:
        """Return the canonical feature name (PascalCase = ``feature.name``)
        used by the security permission store, given a direct-tool name.

        ``_tool_to_feature`` stores ``feature.tool_name`` (snake_case) so the
        feature_features inventory can map back to a feature object. The
        permission store, however, keys on ``feature.name`` (PascalCase, =
        ``type(feature).__name__``) — every other call site
        (``_dispatch_to_feature_subagent``, ``_get_denied_tools``, the
        ``set_permission`` tool docstring example "WalletAgent") writes/reads
        PascalCase. Without translating at the direct-tool boundary, every
        ``set_permission("TaskFeature", ...)`` row was invisible to direct
        invocations like ``respond_to_a2a_task`` — and the security hook
        defaulted to ASK, queueing approvals that no user was watching for
        in signal-driven cognition turns (#1427).
        """
        snake = self._tool_to_feature.get(tool_name)
        if not snake:
            return tool_name
        feature = self._feature_for_tool_owner(snake)
        return getattr(feature, "name", snake) if feature is not None else snake

    async def _get_denied_tools(self, feature_name: str) -> set:
        """Get tools denied by security policy for a feature.

        Queries the permission store to find which of this feature's tools
        are set to DENY. These tools should be stripped from the subagent's
        tool palette before dispatch — the LLM cannot call what it cannot see.
        """
        try:
            security_feature = self.features.get("SecurityFeature")
            if not security_feature:
                return set()

            store = getattr(security_feature, "permission_store", None)
            if not store or not callable(getattr(store, "get_permission", None)):
                return set()

            from kestrel_sovereign.features.security.permissions import (
                PermissionLevel,
                PermissionStore,
            )
            if not isinstance(store, PermissionStore):
                return set()

            from kestrel_sovereign.features.base import feature_hook_name

            feature = next(
                (candidate for candidate in self.features.values()
                 if feature_hook_name(candidate) == feature_name),
                None,
            )
            if not feature or not callable(getattr(feature, "get_tools", None)):
                return set()

            denied = set()
            for tool_obj in feature.get_tools():
                level = await store.get_permission(feature_name, tool_obj.name)
                if level == PermissionLevel.DENY:
                    denied.add(tool_obj.name)

            return denied
        except ExecutionAuthorityError:
            raise
        except Exception as e:
            if is_execution_control_error(e):
                raise
            logging.debug(f"[SECURITY] Could not check denied tools: {e}")
            return set()

    async def _handle_feature_error(
        self, error, tool_name, hook_feature_name, args, dispatch_start,
        dispatch_event_id, *, tool_events=None, streaming=False, log_traceback=False,
        session_id="orchestrator",
        dispatch_meta=None,
    ):
        """Handle feature execution error with logging and hooks."""
        if log_traceback:
            logging.error(
                "Feature %s execution failed: %s\n%s",
                tool_name, exception_log_summary(error), exception_frames(error),
            )
        else:
            logging.error(
                "Feature %s execution failed: %s",
                tool_name, exception_log_summary(error),
            )
        result = {"success": False, "error": str(error)}
        if dispatch_meta is not None:
            status = "timeout" if isinstance(error, TimeoutError) else "error"
            dispatch_meta.update({
                "status": status,
                "error_class": type(error).__name__,
                "error_message": str(error),
            })

        dispatch_duration = int((time.time() - dispatch_start) * 1000)
        await self.observability_store.log_tool_response(
            event_id=dispatch_event_id,
            success=False,
            duration_ms=dispatch_duration,
            error_message=str(error),
        )

        # Fire POST_SUBAGENT_CALL hook on failure
        post_hook_input = HookInput(
            session_id=session_id,
            hook_event_name=HookEvent.POST_SUBAGENT_CALL.value,
            tool_name=tool_name,
            tool_input=args,
            feature_name=hook_feature_name,
            tool_response={"success": False, "error": str(error)},
            execution_time_ms=dispatch_duration,
        )
        await self.hooks_manager.execute_hooks_parallel(
            HookEvent.POST_SUBAGENT_CALL, post_hook_input
        )

        if streaming and tool_events is not None:
            tool_events.append({'type': 'error', 'tool': tool_name, 'error': str(error)[:200]})
        return result

    async def _dispatch_direct_tool(
        self, tool_call, tool_name, args, dispatch_start, dispatch_event_id,
        *, tool_events=None, streaming=False, session_id="orchestrator",
        dispatch_meta=None, tool=None, feature_name=None, feature=None,
        call_context: Optional[ToolCallContext] = None,
        bound_tool=None,
        bound_execution=None,
    ):
        """Dispatch a direct tool call (no subagent LLM hop).

        ``tool`` / ``feature_name`` let a caller dispatch a tool resolved
        straight off its owning feature (#2929) — an unpromoted ``@tool`` never
        entered ``_direct_tools``, and ``_security_feature_name_for_tool``
        would fall back to the tool's own name for it, silently detaching the
        permission lookup from the feature that owns the tool.

        ``call_context`` is the call's place in its turn (#2935): the argument
        check below is the last guardrail, so the name is recorded as accepted
        only once it passes, and its refusal carries the allowlist evidence.
        """
        from kestrel_sovereign.agent.tool_registry import _ToolExecution

        # Model and externally bound calls share the same execution facts.
        # A caller that did not supply a witness still needs to distinguish
        # pre-execution refusal from a failure after effects became possible.
        execution = bound_execution if bound_execution is not None else _ToolExecution()
        native = (NativeActionInvocation(execution.action_declaration, execution.native_action)
                  if execution.native_action is not None else None)
        dispatch_meta = {} if dispatch_meta is None else dispatch_meta
        tool = tool if tool is not None else self._direct_tools[tool_name]
        from kestrel_sovereign.agent.tool_allowlist import registry_generation

        execution.capture_registration(self, tool_name, tool, bound_tool)
        selected_generation = registry_generation(self)
        hook_feature_name = (
            feature_name or self._security_feature_name_for_tool(tool_name)
        )
        from kestrel_sovereign.agent.tool_registry import _capture_tool_feature_registration

        registration_validator = _capture_tool_feature_registration(self, tool,
            feature if feature is not None else self._feature_for_tool_owner(
                self._tool_to_feature.get(tool_name)), tool_name=tool_name)

        async def _failed(error_message, *, error_class, status="error"):
            if dispatch_meta is not None:
                dispatch_meta.update({
                    "status": status,
                    "error_class": error_class,
                    "error_message": error_message,
                })
            dispatch_duration = int((time.time() - dispatch_start) * 1000)
            await self.observability_store.log_tool_response(
                event_id=dispatch_event_id,
                success=False,
                duration_ms=dispatch_duration,
                error_message=error_message,
            )
            if streaming and tool_events is not None:
                tool_events.append({'type': 'error', 'tool': tool_name, 'error': error_message[:200]})
            return {"success": False, "error": error_message}

        # #3396: before PRE_TOOL_USE, so hooks, approvals, and the audit see
        # exactly the arguments the tool will run with.
        if native is None:
            args, argument_error = normalize_direct_tool_arguments(tool_name, tool, args)
        else:
            try:
                args, argument_error = native.validate(args), None
            except ValueError as error:
                argument_error = str(error)
        if argument_error is not None:
            logging.warning(
                "[DIRECT-TOOL] %s refused: %s %s",
                tool_name, _TOOL_ARGUMENT_ERROR, content_log_summary(argument_error),
            )
            await record_tool_rejection(
                self,
                tool_name=tool_name,
                reason=argument_error,
                action=ACTION_TOOL_VALIDATION,
                args=args,
                native_action=native.context if native is not None else None,
                evidence=allowlist_evidence(self, call_context, tool_name),
            )
            return await _failed(argument_error, error_class=_TOOL_ARGUMENT_ERROR)
        record_tool_acceptance(self, call_context, tool_name)
        if dispatch_meta is not None:
            # The dispatch row records the binding the hooks authorize (and,
            # once it runs, the one that ran), not the raw call: normalization
            # may have coerced ``"30"`` to ``30`` (#3921).
            dispatch_meta["arguments"] = args

        def _prepare_bound_arguments(effective_args):
            if native is not None:
                snapshot = deepcopy(effective_args)
                execution.arguments = snapshot
                dispatch_meta['arguments'] = snapshot
                bound_tool.require_current()
                return native.validate(snapshot)
            # A rewrite the hooks authorized must already be the binding that
            # runs; normalizing it would coerce it after authorization (#3921).
            rewrite_error = hook_rewrite_argument_error(tool_name, tool, effective_args)
            error = None
            if rewrite_error is None:
                effective_args, error = normalize_direct_tool_arguments(
                    tool_name, tool, effective_args,
                )
            snapshot = deepcopy(effective_args)
            execution.arguments = snapshot
            dispatch_meta["arguments"] = snapshot
            if rewrite_error is not None:
                raise ToolArgumentRewriteError(rewrite_error)
            if error is not None:
                raise ValueError(error)
            valid, error = validate_tool_arguments(tool_name, snapshot)
            if not valid:
                raise ValueError(error)
            return snapshot

        async def _exec_direct(effective_args, t=tool):
            if bound_tool is not None:
                dispatch_meta["binding_expired"] = not bound_tool.is_current
                bound_tool.require_current()
            else:
                if dispatch_meta is not None:
                    dispatch_meta["arguments"] = effective_args
                rewrite_error = hook_rewrite_argument_error(tool_name, t, effective_args)
                if rewrite_error is not None:
                    raise ToolArgumentRewriteError(rewrite_error)
            effective_args = deepcopy(effective_args)
            execution.arguments = effective_args
            dispatch_meta['arguments'] = effective_args
            async def execute_registered():
                execution.started = True
                result = (await native.declaration.handler(snapshot_action_context(native.context),
                                                          deepcopy(effective_args))
                          if native is not None else await t.execute(**effective_args))
                execution.returned = True
                return result

            from kestrel_sovereign.tools.effect_journal import (
                execute_tool_effect, tool_effect_boundary,
            )

            registration = [hook_feature_name, tool_name]
            if native is not None:
                registration.append({'native_action': native.context.to_dict()})
            # The journal and ``_run_tool_execution`` read this one record.
            execution.effect_boundary = tool_effect_boundary(t) if native is None else None
            return await execute_tool_effect(self, registration=registration,
                arguments=effective_args, execute=execute_registered,
                expected_generation=selected_generation,
                validate_registration=bound_tool.require_current if bound_tool is not None else registration_validator,
                witness=execution, effect_boundary=execution.effect_boundary)

        async def run():
            from kestrel_sovereign.tools.effect_journal import require_persistent_tool_effects

            require_persistent_tool_effects(self)
            result = await self._execute_tool_with_hooks(
                tool_name=tool_name,
                feature_name=hook_feature_name,
                args=args,
                session_id=session_id,
                execute_fn=_exec_direct,
                audit_adapter=(f"{bound_tool.owner}.{tool_name}" if bound_tool is not None
                               else OrchestratorEngineMixin._tool_call_adapter(self, tool_name, {})),
                on_audited=lambda status: _mark_tool_dispatch_audited(
                    dispatch_meta, execution, status=status,
                ),
                execution_witness=execution,
                on_refused=lambda arguments: _record_tool_arguments(
                    dispatch_meta, arguments, execution,
                ),
                dispatch_id=None if call_context is None else call_context.ledger_id,
                **({"prepare_args": _prepare_bound_arguments} if bound_tool is not None else {}),
            )
            # #2641: direct tools carry the same envelope contract as
            # subagent dispatch (matters after progressive disclosure: an
            # explored feature's tools re-register as DIRECT tools, so the
            # second call to a parts-returning tool lands here rather than
            # in ``_dispatch_feature_tool``). ``_execute_tool_with_hooks``
            # re-emitted the envelope parts before POST_TOOL_USE fired.

            status = _returned_tool_status(result, dispatch_meta)
            dispatch_duration = int((time.time() - dispatch_start) * 1000)
            await self.observability_store.log_tool_response(
                event_id=dispatch_event_id,
                success=status == "success",
                duration_ms=dispatch_duration,
            )
            if not streaming:
                logging.info(f"[DIRECT-TOOL] {tool_name} ({dispatch_duration}ms)")
            if streaming and tool_events is not None:
                tool_events.append({'type': 'complete', 'tool': tool_name, 'ms': dispatch_duration})
            return result

        async def failed(e, unknown):
            logging.error(
                "[DIRECT-TOOL] %s failed: %s", tool_name, exception_log_summary(e),
            )
            if unknown:
                dispatch_meta["outcome_unknown"] = True
                dispatch_meta["outcome_error"] = e
                return await _failed(
                    TOOL_OUTCOME_UNCONFIRMED,
                    error_class="ResourceOutcomeUnknown", status="error",
                )
            from kestrel_sovereign.tools.effect_journal import refused_before_effect

            # A raise nobody anticipated is named by its type for the model;
            # its message alone may not say what failed (#4096, R11).
            refused = execution.started and refused_before_effect(execution.effect_boundary, e)
            return await _failed(
                f"{type(e).__name__}: {e}" if refused else str(e),
                error_class=type(e).__name__,
                status="timeout" if isinstance(e, TimeoutError) else "error",
            )

        try:
            return await _run_tool_execution(
                self, run, execution=execution, dispatch_meta=dispatch_meta,
                session_id=session_id, on_failure=failed,
                on_terminal=lambda error: _record_terminal_tool_dispatch(
                    self, error, execution, dispatch_meta,
                    tool_name=tool_name,
                    adapter=(f"{bound_tool.owner}.{tool_name}" if bound_tool is not None
                        else self._tool_call_adapter(tool_name, {})),
                    args=dispatch_meta.get("arguments", args), session_id=session_id,
                    dispatch_start=dispatch_start,
                    dispatch_id=call_context.ledger_id if call_context is not None else None),
            )
        finally:
            execution.release_owner_lease(self)

    # ------------------------------------------------------------------
    # Tool concurrency batching
    # ------------------------------------------------------------------

    def _is_direct_tool_concurrency_safe(self, tool_name: str) -> bool:
        """Check if a direct tool (promoted via LRU) is concurrency-safe."""
        tool = self._direct_tools.get(tool_name)
        if tool and hasattr(tool, 'schema') and hasattr(tool.schema, 'is_concurrency_safe'):
            return tool.schema.is_concurrency_safe
        return False

    def _partition_tool_calls(self, tool_calls, features_by_tool_name: dict) -> list:
        """
        Partition tool calls into batches for concurrent/serial execution.

        Consecutive concurrency-safe DIRECT tools are grouped into parallel
        batches. Feature subagent dispatches and unsafe tools run serially.

        Returns list of (is_parallel, [tool_calls]) tuples.
        """
        batches = []
        current_parallel = []

        for tc in tool_calls:
            name = tc.name
            # Feature dispatches are NEVER parallel (they use shared LLM)
            is_feature = name in features_by_tool_name
            is_direct_safe = (not is_feature and
                              name in self._direct_tools and
                              self._is_direct_tool_concurrency_safe(name))

            if is_direct_safe:
                current_parallel.append(tc)
            else:
                # Flush any pending parallel batch
                if current_parallel:
                    batches.append((True, current_parallel))
                    current_parallel = []
                batches.append((False, [tc]))

        if current_parallel:
            batches.append((True, current_parallel))

        return batches

    async def _execute_tool_batch(
        self,
        tool_calls,
        features_by_tool_name: dict,
        known_tools: set,
        messages: list,
        iteration: int,
        user_message: Optional[str],
        *,
        tool_events: Optional[list] = None,
        tool_results: Optional[list] = None,
        streaming: bool = False,
        session_id: str = "orchestrator",
        part_emit_buffer: Optional[list] = None,
        effective_model: Optional[str] = None,
    ):
        """
        Execute a batch of tool calls, using parallelism where safe.

        #1914: when ``part_emit_buffer`` is provided, parts emitted via
        ``emit_part`` are drained after EACH tool (serial) — or after the gather
        (parallel, where order is undefined) — and recorded as
        ``(terminal_tool_event_index, [parts])`` so the streaming caller can
        yield each component bubble right after its producing tool's card,
        instead of bunching all parts after the whole batch.

        Partitions into parallel/serial batches. Parallel batches use
        asyncio.gather with a semaphore. All tool results are appended
        to messages in the ORIGINAL REQUEST ORDER.

        Key design: parallel tools still go through _dispatch_tool_call(),
        which handles hooks, observability, context_stats, and result
        formatting. Nothing is bypassed.
        """
        batches = self._partition_tool_calls(tool_calls, features_by_tool_name)

        def _collect_parts():
            # #1914: associate the parts a tool just emitted with its terminal
            # event (the last appended tool_event), so the caller can interleave
            # the component bubble right after that tool's card.
            if part_emit_buffer is None or not tool_events:
                return
            drained = drain_parts()
            if drained:
                part_emit_buffer.append((len(tool_events) - 1, drained))

        if len(batches) == 1 and not batches[0][0]:
            # Single serial batch (most common case) — no overhead
            for tc in batches[0][1]:
                await self._dispatch_tool_call(
                    tc, features_by_tool_name, known_tools, messages,
                    iteration, user_message,
                    tool_events=tool_events, tool_results=tool_results,
                    streaming=streaming, session_id=session_id,
                    effective_model=effective_model,
                )
                _collect_parts()
            return

        semaphore = asyncio.Semaphore(MAX_TOOL_CONCURRENCY)

        for is_parallel, batch_tcs in batches:
            if not is_parallel or len(batch_tcs) == 1:
                # Serial execution
                for tc in batch_tcs:
                    await self._dispatch_tool_call(
                        tc, features_by_tool_name, known_tools, messages,
                        iteration, user_message,
                        tool_events=tool_events, tool_results=tool_results,
                        streaming=streaming, session_id=session_id,
                        effective_model=effective_model,
                    )
                    _collect_parts()
            else:
                # Parallel execution of concurrency-safe direct tools
                logging.info(
                    f"[CONCURRENCY] Executing {len(batch_tcs)} tools in parallel "
                    f"(max {MAX_TOOL_CONCURRENCY})"
                )

                # Each tool dispatches into its own temporary message
                # list to avoid ordering issues on the shared messages
                # list, and into its own per_tool_results list so
                # concurrent appends to ``tool_results`` can't
                # interleave — merged in original request order after
                # gather. Buffers are keyed by INDEX, not ``tc.id``,
                # so duplicate or empty ids (defensive — codex P3
                # of #1076) can't collide.
                per_tool_messages: list = [[] for _ in batch_tcs]
                per_tool_results: Optional[list] = (
                    [[] for _ in batch_tcs] if tool_results is not None else None
                )

                async def _run_one(tc, msg_list, res_list, em=effective_model):
                    async with semaphore:
                        await self._dispatch_tool_call(
                            tc, features_by_tool_name, known_tools, msg_list,
                            iteration, user_message,
                            tool_events=tool_events, tool_results=res_list,
                            streaming=streaming, session_id=session_id,
                            effective_model=em,
                        )

                await gather_owned(
                    (
                        (lambda i=i, tc=tc: _run_one(
                            tc, per_tool_messages[i],
                            per_tool_results[i] if per_tool_results is not None else None))
                        for i, tc in enumerate(batch_tcs)
                    ),
                    retain_originals=True,
                    isolate_control_originals=True,
                    name_prefix="orchestrator-parallel-tool",
                    work_factory=self._get_privacy_transition_lock().capture_native_work_factory(acquire_span=False),
                )

                # Append results in original request order
                for i in range(len(batch_tcs)):
                    messages.extend(per_tool_messages[i])
                    if per_tool_results is not None and tool_results is not None:
                        tool_results.extend(per_tool_results[i])
                # Parallel tools have no defined relative order, so drain their
                # parts once after the gather and attach to the last event.
                _collect_parts()

    async def _execute_tool_operation_at_stop_boundary(
        self, operation, *, name, cancel_on_caller_cancellation=False, finalize=None,
        tool_operation=None,
    ):
        """Join a tool operation and its audit under the original turn scope.

        Factories allocate coroutines only after native Task admission.
        Model batches finish their admitted work. External callers may forward
        cancellation once so an approval or transport can unwind; both paths
        still join the original owner and any required audit before returning.
        """
        # Capture before the first foreign task is constructed. Both the
        # lifecycle and operation handoffs must retain this exact held frame;
        # the later invocation decorator cannot recover an already lost owner.
        start_privacy_work = self._get_privacy_transition_lock().capture_native_work_factory(acquire_span=False)

        async def join_original_operation():
            turn_scope = capture_turn_scope(self)
            task_context = contextvars.copy_context()
            lock_manager = None
            get_lock_manager = getattr(type(self), "_get_lock_manager", None)
            if callable(get_lock_manager):
                lock_manager = get_lock_manager(self)
            delegate = getattr(lock_manager, "delegate_current_task_ownership", None)
            if callable(delegate):
                delegate(task_context)

            async def run_scoped(factory):
                with turn_scope.bind():
                    return await factory()

            owner = start_privacy_work(
                lambda: run_scoped(operation), name=name, context=task_context,
            )
            outcome = await await_owned_task(
                owner, cancel_on_caller_cancellation=cancel_on_caller_cancellation,
            )
            if finalize is not None:
                audit_owner = start_privacy_work(
                    lambda: run_scoped(lambda: finalize(outcome)), name=name + "-audit",
                    context=task_context,
                )
                audit = await await_owned_task(audit_owner, pending_cancellation=outcome.cancellation)
                outcome = OwnedTaskOutcome(
                    outcome.result,
                    execution_terminal_error(
                        outcome.error, audit.error, retain_originals=True,
                        isolate_control_originals=True,
                    ),
                    audit.cancellation,
                )
            return outcome

        if tool_operation is None:
            return await join_original_operation()

        from kestrel_sovereign.agent.invocation import bind_async_invocation
        from kestrel_sovereign.auth import capture_caller_context_binding
        from kestrel_sovereign.tools.effect_invocation import journal_tool_operation

        @bind_async_invocation("invocation_id", track_request_lifecycle=True)
        async def invoke_external(agent, *, invocation_id, caller_binding, session_id):
            async with journal_tool_operation(agent, tool_operation):
                outcome = await join_original_operation()
                return raise_owned_outcome(outcome, operation=name, retain_originals=True)

        caller_binding = capture_caller_context_binding()
        external = start_privacy_work(lambda: invoke_external(self,
            invocation_id=tool_operation.operation_id, caller_binding=caller_binding,
            session_id=tool_operation.session_id), name=name + "-lifecycle")
        return await await_owned_task(external,
            cancel_on_caller_cancellation=cancel_on_caller_cancellation)

    async def _execute_tool_batch_at_stop_boundary(
        self,
        *args,
        defer_cancellation_to_persistence: bool = False,
        **kwargs,
    ):
        """Finish a side-effecting batch before propagating cancellation.

        Cooperative Stop may cancel the top-level invocation task at any
        await.  A tool batch is not such a boundary: cancelling it halfway can
        leave an external effect committed while the corresponding tool result
        is absent from history.  Give the batch its own lifecycle owner, join
        it through repeated caller cancellation, and only then let Stop unwind
        the turn.  The next loop checkpoint observes the cancellation flag and
        prevents another tool or provider round-trip.
        """

        tool_results = kwargs.get("tool_results")
        result_count = len(tool_results) if isinstance(tool_results, list) else None
        outcome = await OrchestratorEngineMixin._execute_tool_operation_at_stop_boundary(
            self, lambda: self._execute_tool_batch(*args, **kwargs),
            name="orchestrator-tool-batch",
        )
        if (
            result_count is not None
            and len(tool_results) > result_count
        ):
            mark_current_invocation_effect_completed(kwargs.get("session_id"))
        if defer_cancellation_to_persistence and outcome.cancellation is not None:
            return OwnedTaskHandoff(outcome, operation="side-effecting orchestrator tool batch")
        return raise_owned_outcome(
            outcome,
            operation="side-effecting orchestrator tool batch",
            retain_originals=True,
        )

    # ------------------------------------------------------------------
    # Non-streaming orchestrator response handler
    # ------------------------------------------------------------------

    @staticmethod
    def _seed_orchestrator_messages(
        system_prompt: str,
        conversation_history: Optional[List[Dict[str, Any]]],
        user_message: Optional[str],
        log_prefix: str,
    ) -> tuple[List[Dict[str, Any]], frozenset]:
        """Rebuild the turn's message prefix for a tool continuation.

        A continuation must reconstruct the SAME prefix the turn's first
        provider call used — ``[system, *history, user]`` — not just
        ``[system, user]``. Seeding only the current user turn (#2841) left
        every post-tool synthesis call answering from a blank conversation:
        the model that writes the user-visible text had no memory of any
        prior turn, so it contradicted itself, re-asked for information it
        had already been given, and reported the session as fresh. The first
        call was always correct, which is why this read as a memory/context
        bug rather than an orchestrator one.

        ``conversation_history`` is the caller's already-budgeted, already
        session-filtered ``ContextResult.messages`` — the exact list the
        first call sent — so replaying it here keeps the provider-side
        prefix byte-stable (Anthropic ``messages[-2]``/``[-4]`` cache
        markers, llama.cpp KV, OpenAI prefix caching) instead of presenting
        a different prefix on every continuation.

        Returns ``(messages, history_ids)``. ``history_ids`` identifies the
        replayed rows by object identity so the prefix bounds can be
        RE-derived for every list (see :meth:`_prefix_bounds`) rather than
        computed once here — a prune can shed some of them, which shifts
        every seed-time index.
        """
        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
        ]

        history_ids: frozenset = frozenset()
        if conversation_history:
            messages.extend(conversation_history)
            history_ids = frozenset(id(m) for m in conversation_history)
            logging.debug(
                "[%s] Seeded continuation with %d prior-turn messages",
                log_prefix,
                len(conversation_history),
            )

        if user_message:
            messages.append({"role": "user", "content": user_message})
            logging.debug(
                "[%s] Added user message to context: chars=%d",
                log_prefix,
                len(user_message),
            )
        else:
            logging.warning(
                f"[{log_prefix}] No user_message provided - LLM won't have context for tool results!"
            )

        return messages, history_ids

    @staticmethod
    def _prefix_bounds(
        messages: List[Dict[str, Any]],
        history_ids: frozenset,
        has_user_message: bool,
    ) -> tuple[int, int]:
        """Derive ``(protected_prefix, history_len)`` for the CURRENT array.

        Must be recomputed for every list, not cached from seed time. A prune
        that sheds replayed history returns a shorter list — so a seed-time
        ``protected_prefix`` would, in that list, reach past the current
        user turn and misclassify this turn's own tool exchange as sheddable
        history. That could drop the live request or an assistant ``tool_use``
        while leaving its ``tool_result`` orphaned, which providers reject
        outright (codex review, #2841).

        Identity (``id``) is the stable marker: the seeded rows are the caller's
        own dicts and the prune only ever drops or replaces whole entries, never
        rewrites a replayed row in place.
        """
        # A newly rendered clip took a replayed row's place and therefore
        # has a different identity. It must never displace the live turn.
        history_len = sum(1 for m in messages if id(m) in history_ids or isinstance(m, ClippedQuestion))
        return 1 + history_len + (1 if has_user_message else 0), history_len

    async def _handle_orchestrator_response(
        self,
        response: Union[str, LLMResponse],
        feature_tools: List[Dict[str, Any]],
        system_prompt: str,
        force_local_only: bool,
        effective_model: str,
        max_iterations: int = None,
        user_message: str = None,
        session_id: Optional[str] = None,
        tool_results: Optional[list] = None,
        invocation_context=None,
        conversation_history: Optional[List[Dict[str, Any]]] = None,
        continuation_user_content: Optional[str] = None,
        prepare_attempt=None,
        note_call=None,
    ) -> str:
        """Run the non-streaming loop behind a completed-effect Stop fence."""

        captured_results = tool_results if tool_results is not None else []
        had_inline_effect = bool(getattr(response, "executed_tool_calls", None))
        try:
            return await OrchestratorEngineMixin._handle_orchestrator_response_impl(
                self,
                response=response,
                feature_tools=feature_tools,
                system_prompt=system_prompt,
                force_local_only=force_local_only,
                effective_model=effective_model,
                max_iterations=max_iterations,
                user_message=user_message,
                session_id=session_id,
                tool_results=captured_results,
                invocation_context=invocation_context,
                conversation_history=conversation_history,
                continuation_user_content=continuation_user_content,
                prepare_attempt=prepare_attempt,
                note_call=note_call,
            )
        except asyncio.CancelledError as error:
            state = current_invocation_effect_checkpoint()
            already_checkpointed = bool(
                getattr(error, "_kestrel_completed_effect_checkpointed", False)
                or (state is not None and state.checkpointed)
            )
            if (had_inline_effect or captured_results) and not already_checkpointed:
                try:
                    await self._persist_completed_tool_stop_checkpoint(
                        session_id=session_id,
                        request_id=current_invocation_id(),
                    )
                except BaseException as checkpoint_error:
                    raise execution_terminal_error(error, checkpoint_error)
                if state is not None:
                    state.checkpointed = True
                setattr(error, "_kestrel_completed_effect_checkpointed", True)
            raise

    async def _handle_orchestrator_response_impl(
        self,
        response: Union[str, LLMResponse],
        feature_tools: List[Dict[str, Any]],
        system_prompt: str,
        force_local_only: bool,
        effective_model: str,
        max_iterations: int = None,
        user_message: str = None,
        session_id: Optional[str] = None,
        tool_results: Optional[list] = None,
        invocation_context=None,
        conversation_history: Optional[List[Dict[str, Any]]] = None,
        continuation_user_content: Optional[str] = None,
        prepare_attempt=None,
        note_call=None,
    ) -> str:
        """
        Handle the orchestrator's response, executing any tool calls.

        If the LLM returns tool_calls, we dispatch them to the appropriate
        features (as subagents), then continue the conversation with results.

        Args:
            tool_results: Optional out-parameter mirroring the streaming
                handler. When passed, each tool dispatch appends its
                ``{tool_call_id, name, result}`` envelope so the caller can
                forward them to the STOP HookInput (#1238 — non-streaming
                parity with the streaming path's existing plumbing).
            conversation_history: The turn's budgeted prior-turn messages
                (``ContextResult.messages``). Replayed ahead of
                ``user_message`` so tool continuations keep the session's
                context instead of answering from a blank conversation
                (#2841).
        """
        _init_constants()
        from kestrel_sovereign.tools.effect_journal import TOOL_INPUT_REQUIRED_MESSAGE, tool_effect_input_waiting
        if max_iterations is None:
            max_iterations = MAX_TOOL_ITERATIONS

        if isinstance(response, ToolInputSuspensionResponse):
            await self._append_executed_tool_breadcrumbs([], response.executed_tool_calls,
                tool_results, session_id=session_id)
            return TOOL_INPUT_REQUIRED_MESSAGE
        if isinstance(response, str):
            return TOOL_INPUT_REQUIRED_MESSAGE if tool_effect_input_waiting(self) else response

        # Build message history for multi-turn tool calling
        messages, history_ids = OrchestratorEngineMixin._seed_orchestrator_messages(
            system_prompt,
            conversation_history,
            continuation_user_content or user_message,
            "ORCHESTRATOR",
        )

        if not response.has_tool_calls:
            if (not tool_effect_input_waiting(self) and feature_tools
                    and OrchestratorEngineMixin._signals_unfinished_tool_work(response.content or "")):
                # #2841: this array now carries replayed history, and the repair
                # helper appends another exchange and calls the provider WITHOUT
                # pruning. Size it here or a near-budget turn overflows on the
                # repair call (codex review r5).
                sent = messages
                if prepare_attempt is None:
                    sent = OrchestratorEngineMixin._prune_repair_messages(
                        self, messages, feature_tools, history_ids,
                        bool(continuation_user_content or user_message),
                        effective_model, invocation_context=invocation_context,
                    )
                response = await self._repair_premature_turn_yield(
                    response=response,
                    request=continuation_user_content or user_message,
                    messages=sent,
                    tools=feature_tools,
                    note_call=note_call,
                    force_local_only=force_local_only,
                    effective_model=effective_model,
                    session_id=session_id,
                    invocation_context=invocation_context,
                    **({"prepare_attempt": prepare_attempt} if prepare_attempt else {}),
                )
                if isinstance(response, ToolInputSuspensionResponse):
                    await self._append_executed_tool_breadcrumbs([], response.executed_tool_calls,
                        tool_results, session_id=session_id)
                    return TOOL_INPUT_REQUIRED_MESSAGE
                if isinstance(response, str):
                    return response
            if not response.has_tool_calls:
                # Inline-executing adapters (codex app-server today)
                # surface what they ran via ``executed_tool_calls`` on
                # the response. Even when no orchestrator-dispatched
                # tool_calls follow, record those into the chat-history
                # ``messages`` and the STOP hook's ``tool_results`` so
                # the rest of the system (audit log, reflection #1238,
                # downstream hooks) sees the same envelopes it would for
                # the orchestrator-dispatched path.
                executed = getattr(response, "executed_tool_calls", None)
                if executed:
                    await self._append_executed_tool_breadcrumbs(
                        messages, executed, tool_results,
                        session_id=session_id,
                    )
                    messages.append({
                        "role": "assistant",
                        "content": response.content or "",
                    })
                return TOOL_INPUT_REQUIRED_MESSAGE if tool_effect_input_waiting(self) else response.content or ""

        # Add initial assistant response with tool calls
        messages.append(self._build_assistant_tool_history_msg(response))

        tracker = IterationTracker(
            threshold=KESTREL_DIMINISHING_THRESHOLD,
            max_low_delta=KESTREL_MAX_LOW_DELTA,
            budget_stop_pct=KESTREL_BUDGET_STOP_PCT,
        )
        for iteration in range(max_iterations):
            if iteration >= max_iterations * 0.8:
                logging.warning(f"[ORCHESTRATOR] Approaching max iterations: {iteration + 1}/{max_iterations}")

            features_by_tool_name = self._visible_features_by_tool_name()
            known_tools = self._known_tool_names()
            batch_result = await self._execute_tool_batch_at_stop_boundary(
                response.tool_calls, features_by_tool_name, known_tools,
                messages, iteration, user_message,
                tool_results=tool_results,
                session_id=session_id,
                effective_model=effective_model,
                defer_cancellation_to_persistence=True,
            )
            if isinstance(batch_result, OwnedTaskHandoff):
                batch_result.raise_outcome()

            if tool_effect_input_waiting(self):
                return TOOL_INPUT_REQUIRED_MESSAGE

            # Continue conversation with tool results
            all_tools = self._build_all_tools()
            # ``messages`` keeps the whole turn, and every pass is pruned from
            # it. A later pass can drop the pinned summary, and then sends the
            # older messages again that an earlier pass dropped for it.
            sent = messages
            if prepare_attempt is None:
                protected_prefix, history_len = OrchestratorEngineMixin._prefix_bounds(
                    messages, history_ids, bool(continuation_user_content or user_message)
                )
                sent = self._prune_orchestrator_messages(
                    messages, all_tools, protected_prefix=protected_prefix,
                    history_len=history_len, model=effective_model,
                )

            logging.info(f"[ORCHESTRATOR] Calling LLM with {len(sent)} messages, {len(all_tools)} tools")
            # #2614: propagate the caller's explicit invocation_context (if
            # any) so each tool-loop continuation keeps the original turn's
            # correlation identity for metering/tracing.
            response = await OrchestratorEngineMixin._generate_with_messages_bounded(
                self,
                executor_session_id=session_id,
                note_call=note_call,
                messages=sent,
                tools=all_tools or None,
                force_local_only=force_local_only,
                model_override=effective_model,
                session_id=session_id,
                invocation_context=invocation_context,
                **({"prepare_attempt": prepare_attempt} if prepare_attempt else {}),
            )

            if isinstance(response, ToolInputSuspensionResponse):
                await self._append_executed_tool_breadcrumbs([], response.executed_tool_calls,
                    tool_results, session_id=session_id)
                return TOOL_INPUT_REQUIRED_MESSAGE
            if isinstance(response, str):
                logging.debug(
                    "[ORCHESTRATOR] Final response (string): chars=%d",
                    len(response),
                )
                return response

            if not response.has_tool_calls:
                if all_tools and OrchestratorEngineMixin._signals_unfinished_tool_work(response.content or ""):
                    response = await self._repair_premature_turn_yield(
                        response=response,
                        request=continuation_user_content or user_message,
                        messages=sent,
                        tools=all_tools,
                        note_call=note_call,
                        force_local_only=force_local_only,
                        effective_model=effective_model,
                        session_id=session_id,
                        invocation_context=invocation_context,
                        **({"prepare_attempt": prepare_attempt} if prepare_attempt else {}),
                    )
                    if isinstance(response, ToolInputSuspensionResponse):
                        await self._append_executed_tool_breadcrumbs([], response.executed_tool_calls,
                            tool_results, session_id=session_id)
                        return TOOL_INPUT_REQUIRED_MESSAGE
                    if isinstance(response, str):
                        logging.debug(
                            "[ORCHESTRATOR] Final response after repair: chars=%d",
                            len(response),
                        )
                        return response
                    if response.has_tool_calls:
                        messages.append(self._build_assistant_tool_history_msg(response))
                        continue
                final_content = response.content or ""
                logging.debug(
                    "[ORCHESTRATOR] Final response (no more tool calls): chars=%d",
                    len(final_content),
                )
                return final_content

            # Track diminishing returns on this response before continuing
            tracker.record(response)
            if tracker.should_stop(iteration, max_iterations):
                logging.warning(
                    f"[ORCHESTRATOR] Diminishing returns detected at iteration {iteration + 1}/{max_iterations} "
                    f"(consecutive_low_delta={tracker.consecutive_low_delta}). Stopping."
                )
                return response.content or "Stopped: diminishing returns detected"

            messages.append(self._build_assistant_tool_history_msg(response))

        logging.warning("Max tool call iterations reached")
        return response.content or "Error: Maximum tool call iterations exceeded"

    # ------------------------------------------------------------------
    # Message pruning
    # ------------------------------------------------------------------

    def _prune_repair_messages(
        self, messages: list, tools: list, history_ids: frozenset,
        has_user_message: bool, model: Optional[str],
        *, invocation_context: Optional[LLMInvocationContext] = None,
    ) -> list:
        """Model-aware prune for a repair turn's message array (#2841).

        ``_repair_premature_turn_yield`` appends an assistant turn plus another
        user prompt and calls the provider directly, with no pruning of its
        own. That was harmless while the array was just ``[system, user]``;
        once history is replayed, a turn that fit the first call can overflow
        on the repair call.
        """
        plan_model = getattr(invocation_context, "budgeted_plan_model", None)
        if plan_model and model in (
            None, "auto", "openai", "openai/auto", "openai:plan", "openai:plan/auto", plan_model,
        ):
            model = f"openai:plan/{plan_model}"
        protected_prefix, history_len = OrchestratorEngineMixin._prefix_bounds(
            messages, history_ids, has_user_message
        )
        return self._prune_orchestrator_messages(
            messages, tools, protected_prefix=protected_prefix,
            history_len=history_len, model=model,
        )

    @staticmethod
    def _active_route_qualified_model(llm_service: Any) -> Optional[str]:
        """The active model, route-qualified when the service can name it.

        ``get_active_model_selection()`` is the canonical source ContextManager
        plans against and yields "vendor:route/model"; ``get_active_model_id()``
        yields only the bare model and so loses any route-level cap.
        """
        selection = getattr(llm_service, "get_active_model_selection", None)
        if callable(selection):
            try:
                qualified = (selection() or {}).get("model")
            except Exception as exc:  # noqa: BLE001
                if is_execution_control_error(exc):
                    raise
                logging.debug(
                    "[ORCHESTRATOR] get_active_model_selection failed (%s); "
                    "falling back to get_active_model_id.", exc,
                )
            else:
                if qualified and qualified != "auto":
                    return qualified
        active = getattr(llm_service, "get_active_model_id", None)
        if callable(active):
            try:
                resolved = active()
            except Exception as exc:  # noqa: BLE001
                if is_execution_control_error(exc):
                    raise
                logging.warning(
                    "[ORCHESTRATOR] Could not resolve the active model for "
                    "continuation pruning (%s).", exc,
                )
            else:
                if resolved and resolved != "auto":
                    return resolved
        return None

    @staticmethod
    def _resolve_orchestrator_context_limit(llm_service: Any, model: Optional[str]) -> int:
        """Resolve the continuation's real context window.

        ``LLMService`` has no ``_context_limit`` attribute, so the legacy
        ``getattr(..., None) or 131072`` always resolved to 131072 regardless of
        the model actually serving the turn. That was survivable while
        continuations carried only ``[system, user]``; replaying history (#2841)
        makes the payload large enough that a sub-131K window (many local and
        small-context routes) would sail past the prune untouched and come back
        as a provider context-length error. Resolve from the model's own
        catalogued window instead (codex review, #2841).
        """
        explicit = getattr(llm_service, "_context_limit", None)
        if explicit:
            return int(explicit)
        if not model:
            # ``effective_model`` is None whenever the turn carried no override
            # AND ``check_solvency()`` declined to name one — which it does for
            # every agent without a wallet, i.e. the common case. Falling
            # straight through to the default would leave most turns pruning
            # against a window nothing served (codex review r3, #2841).
            model = OrchestratorEngineMixin._active_route_qualified_model(llm_service)
        elif ":" not in model:
            # A bare/provider-only override ("gpt-5.5", "openai/gpt-5.5") names
            # the model but NOT the serving route, and a route can carry a
            # per-turn cap far below the model's own window. If the active
            # selection is a route-qualified id for this same model, prefer it
            # so the cap is honoured (codex review r5, #2841).
            qualified = OrchestratorEngineMixin._active_route_qualified_model(
                llm_service
            )
            if (
                qualified
                and ":" in qualified
                and qualified.split("/")[-1] == model.split("/")[-1]
            ):
                model = qualified
        if model:
            try:
                from kestrel_sovereign.agent.token_counter import get_token_counter

                limit = get_token_counter(model).get_context_limit()
                if limit:
                    return int(limit)
            except Exception as exc:  # noqa: BLE001
                if is_execution_control_error(exc):
                    raise
                # Never silently substitute a window we can't justify — say
                # which model failed to resolve and that the default is a guess.
                logging.warning(
                    "[ORCHESTRATOR] Could not resolve a context limit for %s "
                    "(%s); pruning against the %d default, which may not match "
                    "the served route.",
                    model, exc, _DEFAULT_ORCHESTRATOR_CONTEXT_LIMIT,
                )
        return _DEFAULT_ORCHESTRATOR_CONTEXT_LIMIT

    def _prune_orchestrator_messages(
        self, messages: list, tools: list, context_limit: int = None,
        protected_prefix: int = 2, history_len: int = 0,
        model: Optional[str] = None,
        *,
        measure_messages=None,
        message_budget: Optional[int] = None,
        prune_tool_results: bool = True,
    ) -> list:
        """Prune orchestrator messages to stay within context limits.

        Strategy, cheapest-to-lose first:

        1. Shed the OLDEST replayed prior-turn messages.
        2. Only if that is not enough, drop oversized tool results, replacing
           each with ``_pruned_tool_result_stub``: its size, that its content
           is not retained, and the status it recorded.

        Stale history before live tool output: the synthesis call exists to
        report what the tool returned, so destroying that result while an old
        exchange nobody needed still occupies the same bytes would defeat the
        turn (codex review r4).

        ``system`` and the current user turn are never dropped — without them
        the continuation cannot answer at all.

        ``protected_prefix`` is the number of leading messages that form the
        turn's conversation prefix — ``system`` + any replayed prior-turn
        history + the current user turn — and ``history_len`` is how many of
        those are the replayed history (see ``_seed_orchestrator_messages``).
        They default to the historical ``[system, user]`` shape with no
        history. Before #2841 the boundary was hard-coded to ``messages[:2]``,
        which mis-sliced once history was replayed.

        Step 2 exists because #2841 made continuations carry history: tool
        truncation alone is no longer a sufficient pressure valve, since a long
        session's history can exceed the ceiling on its own with no oversized
        tool result to reclaim.

        A resolved attempt supplies its own measurement and ceiling. Other
        callers retain the historical character estimate.
        """
        def _total_chars(msgs):
            total = 0
            for m in msgs:
                total += len(m.get("content", "") or "")
                for tc in m.get("tool_calls", []):
                    total += len(json.dumps(tc.get("function", {}).get("arguments", {})))
            return total

        if measure_messages is None:
            _init_constants()
            if context_limit is None:
                context_limit = OrchestratorEngineMixin._resolve_orchestrator_context_limit(
                    self.llm_service, model,
                )
            tool_chars = sum(len(json.dumps(t)) for t in tools) if tools else 0
            message_budget = (
                int(context_limit * 3.5 * (1 - CONTEXT_RESERVE_FRACTION)) - tool_chars
            )
            measure_messages = _total_chars

        current = measure_messages(messages)
        if current <= message_budget:
            return messages

        logging.warning("[ORCHESTRATOR] Pruning context to fit the next request")
        protected = messages[:protected_prefix]  # system + history + user
        middle = messages[protected_prefix:]

        # Step 1 — shed the oldest replayed prior turns FIRST. Stale history is
        # the cheapest thing in the payload to lose; this turn's tool output is
        # the most expensive, since the synthesis call exists precisely to
        # report it. Truncating the live result first (the pre-#2841 order, when
        # history was not in the array at all) could destroy the lookup the
        # answer depends on while an old exchange nobody needed sat untouched
        # and would have freed the same bytes (codex review r4).
        # ``system`` (index 0) and the current user turn (the tail of
        # ``protected``) are structural and never dropped.
        if history_len and measure_messages(protected + middle) > message_budget:
            head = protected[:1]
            replayed = protected[1:1 + history_len]
            slot = replayed[0] if isinstance(replayed[0], PinnedSummary) else None
            replayed = replayed[slot is not None:]
            tail = protected[1 + history_len:]

            def newest_that_fit(pinned) -> tuple[list, bool]:
                """The newest messages that fit beside ``pinned``, and whether all of it fits."""
                lead = head + ([] if pinned is None else [pinned])

                def fits(history) -> bool:
                    return measure_messages(lead + history + tail + middle) <= message_budget

                history = list(replayed)
                while history and not fits(history):
                    history.pop(0)
                # A shed cuts mid-exchange (codex review, #2841).
                settle_opening(
                    history, cut=len(history) < len(replayed), after_slot=pinned is not None)
                history = fit_latest_reply(
                    history, exchange, after_slot=pinned is not None, fits=fits)
                return history, fits(history)

            exchange = latest_exchange(replayed, lambda message: getattr(
                message, "opens_exchange", opens_exchange(message)))
            kept, history = prune_around_pinned_summary(slot, exchange, newest_that_fit)
            if kept is not slot:
                logging.warning(
                    "[ORCHESTRATOR] Context pressure — left the pinned summary "
                    "out of the continuation.")
            shed = len(replayed) - len(history)
            if shed:
                logging.warning(
                    "[ORCHESTRATOR] Context pressure — dropped %d/%d oldest "
                    "replayed history message(s) from the continuation.",
                    shed,
                    len(replayed),
                )
            protected = head + ([] if kept is None else [kept]) + history + tail

        if not prune_tool_results:
            return protected + middle

        # Step 2 — only if shedding every replayed turn still left the payload
        # over: start reclaiming this turn's own tool output.
        for i, msg in enumerate(middle):
            if measure_messages(protected + middle) <= message_budget:
                break
            content = msg.get("content")
            if msg.get("role") == "tool" and isinstance(content, str) and len(content) > 200:
                middle[i] = {
                    "role": "tool",
                    "tool_call_id": msg.get("tool_call_id", ""),
                    "content": _pruned_tool_result_stub(content),
                }

        return protected + middle

    # ------------------------------------------------------------------
    # Streaming orchestrator response handler
    # ------------------------------------------------------------------

    async def _handle_orchestrator_response_streaming(
        self,
        response,
        feature_tools: list,
        system_prompt: str,
        force_local_only: bool,
        effective_model: str,
        max_iterations: int = None,
        user_message: str = None,
        tool_events: list = None,
        tool_results: list = None,
        session_id: Optional[str] = None,
        request_id: Optional[str] = None,
        images: Optional[list] = None,
        invocation_context=None,
        buffer_audit: bool = False,
        conversation_history: Optional[List[Dict[str, Any]]] = None,
        continuation_user_content: Optional[str] = None,
        prepare_attempt=None,
        note_call=None,
    ):
        """
        Streaming version of _handle_orchestrator_response.

        Executes tool calls synchronously, then streams the final LLM response.
        Tool execution cannot be streamed (we need complete results), but the
        final text response streams token-by-token.

        ``buffer_audit`` (#2674 finding 1): True when an enforcing (strict /
        fail-closed) POST_RESPONSE audit is withholding this turn's visible
        output pending the verdict. The outer streaming loop suppresses the
        BYTES this generator yields, but a follow-up ``ToolCallStarted`` in a
        multi-tool continuation ALSO fires an out-of-band ``revising`` SSE event
        on the parallel notifications channel — which the outer loop cannot
        retract. Under buffering we therefore suppress BOTH that SSE event and
        the in-band revise sentinel here, exactly as the first-level handler in
        ``agent/streaming.py`` does: the strict client never received the
        pre-tool prose (nothing to retract), and both signals carry
        response-derived tool id/name the audit has not yet approved. Warn /
        no-audit turns (``buffer_audit`` False) keep emitting both unchanged.

        A follow-up call (or its repair) that ends unfinished — silent past
        its ``LLMCallWatchdog`` bound, or stopped at its route's output cap —
        is raised out of this generator as the failed attempt it is (#3552),
        after an error tool card when the turn is not buffered. The caller
        persists no answer, only the completed tool batch's checkpoint.

        ``conversation_history`` (#2841): the turn's budgeted prior-turn
        messages (``ContextResult.messages``). Replayed ahead of the current
        user turn so the post-tool synthesis call — the one that writes the
        text the user actually reads — keeps the session's context instead of
        answering from a blank conversation.

        ``continuation_user_content`` (#2841): the exact bytes the turn's first
        provider call sent as its last user message — the RENDERED prompt
        (memories + RAG folded in) plus any lazy-attachment hint. This path
        passes raw ``user_input`` as ``user_message`` because that same string
        becomes a dispatched subagent's "User's original request" context,
        which must stay clean user speech. Reconstructing the provider prefix
        needs the rendered form, so the two are carried separately rather than
        conflated — without it the synthesis call silently lost the CURRENT
        turn's retrieved context (codex review r3).

        Yields:
            Text chunks as they arrive from the LLM
        """
        _init_constants()
        from kestrel_sovereign.tools.effect_journal import TOOL_INPUT_REQUIRED_MESSAGE, tool_effect_input_waiting
        if max_iterations is None:
            max_iterations = MAX_TOOL_ITERATIONS

        if isinstance(response, ToolInputSuspensionResponse):
            yield response
            return
        if isinstance(response, str):
            yield ToolInputSuspensionResponse.from_current_turn(self) if tool_effect_input_waiting(self) else response
            return

        messages, history_ids = OrchestratorEngineMixin._seed_orchestrator_messages(
            system_prompt,
            conversation_history,
            continuation_user_content or user_message,
            "ORCHESTRATOR-STREAM",
        )

        if not response.has_tool_calls:
            if (not tool_effect_input_waiting(self) and feature_tools
                    and OrchestratorEngineMixin._signals_unfinished_tool_work(response.content or "")):
                # #2841: see the non-streaming site — prune before repairing.
                sent = messages
                if prepare_attempt is None:
                    sent = OrchestratorEngineMixin._prune_repair_messages(
                        self, messages, feature_tools, history_ids,
                        bool(continuation_user_content or user_message),
                        effective_model, invocation_context=invocation_context,
                    )
                response = await self._repair_premature_turn_yield(
                    response=response,
                    request=continuation_user_content or user_message,
                    messages=sent,
                    tools=feature_tools,
                    note_call=note_call,
                    force_local_only=force_local_only,
                    effective_model=effective_model,
                    session_id=session_id,
                    streaming=True,
                    **({"images": images} if images else {}),
                    **({"prepare_attempt": prepare_attempt} if prepare_attempt else {}),
                    request_id=request_id,
                    invocation_context=invocation_context,
                )
                if isinstance(response, ToolInputSuspensionResponse):
                    yield response
                    return
                if isinstance(response, str):
                    yield response
                    return
            if not response.has_tool_calls:
                yield ToolInputSuspensionResponse.from_current_turn(self) if tool_effect_input_waiting(self) else response.content or ""
                return

        messages.append(self._build_assistant_tool_history_msg(response))

        tracker = IterationTracker(
            threshold=KESTREL_DIMINISHING_THRESHOLD,
            max_low_delta=KESTREL_MAX_LOW_DELTA,
            budget_stop_pct=KESTREL_BUDGET_STOP_PCT,
        )
        def _cancelled() -> bool:
            # #1256: honor stop-button cancellation between tool batches.
            # We never abort an in-flight ``_execute_tool_batch`` mid-call —
            # tools have side effects we can't undo, and ``await``ing the
            # batch to completion keeps the in-memory messages array's
            # tool_use/tool_result pairing valid. Cancellation here just
            # prevents the NEXT iteration's tool batch and the NEXT LLM
            # round-trip from firing.
            return bool(request_id) and self.is_request_cancelled(request_id)

        # The "\n---\n" separator is part of the chat UI's wire protocol
        # (chat.js splits on it to delimit tool activity from synthesis).
        # Pre-rewrite it fired exactly once, before the FIRST follow-up
        # LLM call after tool execution. Preserve that semantic across
        # multi-iteration turns: emit once per turn, not per iteration.
        followup_separator_emitted = False

        for iteration in range(max_iterations):
            if _cancelled():
                return

            if tool_effect_input_waiting(self):
                yield ToolInputSuspensionResponse.from_current_turn(self)
                return

            # Stream tool starts for user visibility as typed in-band
            # sentinels (#1659) — the chat client renders the card; the
            # persisted ``tool_events`` metadata (position-stamped from
            # these) is the source of truth on reload. Replaces the old
            # "🔧 Calling X..." emoji text.
            for tc_index, tc in enumerate(response.tool_calls):
                yield _build_tool_sentinel("start", tc.name, index=tc_index)

            features_by_tool_name = self._visible_features_by_tool_name()
            known_tools = self._known_tool_names()
            events_before = len(tool_events) if tool_events is not None else 0
            # #1914: per-tool part associations recorded by _execute_tool_batch,
            # as (terminal_event_index, [parts]). Lets us yield each component
            # bubble right after its producing tool's card in a multi-tool batch.
            part_emit_buffer: list = []
            batch_result = await self._execute_tool_batch_at_stop_boundary(
                response.tool_calls, features_by_tool_name, known_tools,
                messages, iteration, user_message,
                tool_events=tool_events, tool_results=tool_results, streaming=True,
                session_id=session_id, part_emit_buffer=part_emit_buffer,
                effective_model=effective_model,
                defer_cancellation_to_persistence=True,
            )
            if isinstance(batch_result, OwnedTaskHandoff):
                # The side effect and its result are complete, but Stop cancelled
                # the invocation owner while this batch was in flight. Hand the
                # captured cancellation to StreamingMixin without emitting any
                # more client-visible bytes; it re-raises only after durable
                # conversation history contains the completed result.
                with batch_result.handoff():
                    yield batch_result
                return
            _parts_by_event_index: dict = {}
            for _evt_idx, _evt_parts in part_emit_buffer:
                _parts_by_event_index.setdefault(_evt_idx, []).extend(_evt_parts)
            _emitted_any_part = False

            def _yield_parts_for(_idx):
                nonlocal _emitted_any_part
                _out = []
                for _part in _parts_by_event_index.get(_idx, []):
                    _sentinel = build_part_sentinel(_part)
                    if _sentinel:
                        _emitted_any_part = True
                        _out.append(_sentinel)
                return _out

            # #1659: _execute_tool_batch isn't a generator, so it records the
            # batch's outcome into tool_events (complete/error) but can't yield
            # the terminal sentinels itself. Emit them here from the events it
            # just appended so the live cards resolve out of "running" — and so
            # error/validation-failure paths (which only append to tool_events)
            # surface as error cards live, not just on reload.
            # #1914: right after each tool's terminal sentinel, yield the parts
            # that tool emitted, so a component bubble lands at the point its
            # producing tool ran even within a multi-tool batch.
            if tool_events is not None:
                for _abs_i, ev in enumerate(
                    tool_events[events_before:], start=events_before,
                ):
                    if ev.get('type') == 'complete':
                        yield _build_tool_sentinel(
                            'done', ev.get('tool', ''), ms=ev.get('ms'),
                        )
                    elif ev.get('type') == 'error':
                        yield _build_tool_sentinel(
                            'error', ev.get('tool', ''), detail=ev.get('error'),
                        )
                    for _ps in _yield_parts_for(_abs_i):
                        yield _ps

            # Safety net: any parts not associated with a yielded event index
            # (e.g. an event index past the slice) still get emitted once.
            _seen_idx = set(range(events_before, len(tool_events or [])))
            for _idx in sorted(_parts_by_event_index):
                if _idx not in _seen_idx:
                    for _ps in _yield_parts_for(_idx):
                        yield _ps
            if _emitted_any_part:
                # A part seals the tool bubble, so the follow-up answer opens a
                # fresh bubble. The ``\n---\n`` tool/answer separator is only
                # stripped by the renderer when it directly follows tool cards in
                # the SAME bubble — orphaned at the top of the post-part bubble it
                # renders as a raw horizontal rule (and persists into post-tool
                # content, breaking the tool-before-part order on reload). The
                # part bubble already delimits tool activity from the answer, so
                # suppress the separator for this turn.
                followup_separator_emitted = True

            if _cancelled():
                # Tool batch finished cleanly; skip synthesis. The user
                # already saw the "🔧 Calling X..." markers and any
                # pre-tool prose; the assistant turn persists with that
                # partial visible text plus the ``cancelled`` metadata
                # marker set by the persist helper.
                return

            if tool_effect_input_waiting(self):
                yield ToolInputSuspensionResponse.from_current_turn(self)
                return

            all_tools = self._build_all_tools()
            # Pruned from the whole turn on every pass: see the non-streaming loop.
            sent = messages
            if prepare_attempt is None:
                protected_prefix, history_len = OrchestratorEngineMixin._prefix_bounds(
                    messages, history_ids, bool(continuation_user_content or user_message)
                )
                sent = self._prune_orchestrator_messages(
                    messages, all_tools, protected_prefix=protected_prefix,
                    history_len=history_len, model=effective_model,
                )

            logging.info(f"[ORCHESTRATOR-STREAM] Checking for more tool calls with {len(sent)} messages, {len(all_tools)} tools")
            # Replaced the prior generate_with_messages → stream_with_messages
            # ("double LLM call per iteration") pattern with a single
            # stream_with_tool_detection call. The old shape buffered the
            # entire follow-up response BEFORE yielding any byte to the
            # user, then made a second identical request to actually
            # stream the answer. Two consequences the user reported:
            #   1. Visibility: between batches the chat went silent for
            #      the entire round-trip of the buffered call — Emma's
            #      "🔧 Calling mesh_inbox..." then nothing was this gap.
            #   2. Hang surface: a slow/stuck upstream (anthropic rate-
            #      limit retry, network blip, queue backup) had no
            #      bounding; the buffered await just sat.
            # The streaming primitive yields text/thinking/tool-start
            # events as they arrive AND a final LLMResponse with any
            # detected tool_calls — single pass, no double-call waste,
            # and the per-call inactivity watchdog below surfaces a
            # hang as a visible failure marker rather than silent dead
            # air.
            iter_text_chunks: List[str] = []
            response = None
            incomplete: Optional[Exception] = None
            # Separator emission is deferred until the first TEXT chunk
            # arrives. Two reasons:
            #   1. If the iteration goes straight to another tool_call
            #      (no continuation text), no separator should appear —
            #      we're still in "tool activity" territory.
            #   2. If the iteration TIMES OUT before text, the ❌ marker
            #      must land in the tool-activity block (chat.js
            #      ``splitToolActivity`` puts everything AFTER the first
            #      ``\n---\n`` into "response", not "toolActivity" — a
            #      timeout marker rendered as response prose loses its
            #      tool-card error styling).
            # #3300/#3552: the same inactivity bound as the turn's first call
            # (``LLMCallWatchdog``). It re-arms on every item and on every
            # provider event the adapter reports (#3357), so a response that
            # is still arriving is never cut off however long it runs, while a
            # stream that goes silent for the bound — including before its
            # first event — trips it.
            watchdog = LLMCallWatchdog.for_call(
                self.llm_service,
                model_override=effective_model,
                force_local_only=force_local_only,
            )
            try:
                async with aclosing(
                    OrchestratorEngineMixin._stream_with_tool_detection_bounded(
                        self,
                        watchdog,
                        note_call=note_call,
                        messages=sent,
                        tools=all_tools or None,
                        force_local_only=force_local_only,
                        model_override=effective_model,
                        session_id=session_id,
                        tool_executor=self._make_inline_tool_executor(
                            session_id, watchdog=watchdog,
                        ),
                        invocation_context=invocation_context,
                        **({"prepare_attempt": prepare_attempt} if prepare_attempt else {}),
                        # #1662: keep the pasted image visible to the model that
                        # synthesizes the post-tool answer. The fold targets the
                        # genuine prompt turn (tool_result turns are skipped), so
                        # "what's in this image?" + a tool call still sees it.
                        images=images,
                        cancel_token=(
                            (lambda: self.is_request_cancelled(request_id))
                            if request_id else None
                        ),
                    )
                ) as followup_stream:
                    async for item in followup_stream:
                        if isinstance(item, ToolInputSuspensionResponse):
                            yield item
                            return
                        if _cancelled():
                            break
                        if isinstance(item, str):
                            # Lazy-emit the separator the first time any
                            # text arrives in any iteration. Keeps the
                            # pre-rewrite "exactly once per turn" semantic
                            # AND positions it as the boundary between
                            # the tool activity block and the model's
                            # streamed continuation (matching the chat-UI
                            # parser's expectations).
                            if not followup_separator_emitted:
                                yield "\n---\n"
                                followup_separator_emitted = True
                            iter_text_chunks.append(item)
                            yield item
                        elif isinstance(item, ThinkingDelta):
                            # streaming.py's wrapper converts ThinkingDelta
                            # to the in-band think sentinel; pass through.
                            yield item
                        elif isinstance(item, ToolCallStarted):
                            # Honesty-layer revise sentinel for follow-up
                            # tool starts. Mirrors streaming.py's first-
                            # level handling (lines 363-391): when a tool
                            # is about to fire, the model's pre-tool
                            # prose for THIS tool may have been
                            # speculative — fire the SSE revising event
                            # and yield the in-band revise sentinel so
                            # the chat client can clear the in-flight
                            # bubble. Without this, a follow-up tool
                            # call's pre-tool prose stays on screen
                            # unverified (codex P1 on PR #1346).
                            #
                            # #2674 finding 1: suppress BOTH signals under an
                            # enforcing (buffered) audit. The out-of-band SSE
                            # event rides the parallel notifications channel
                            # OUTSIDE the buffered chat stream, so firing it would
                            # leak unaudited (possibly-to-be-denied) tool metadata
                            # past the fail-closed gate; the outer loop can
                            # suppress the yielded sentinel bytes but never the
                            # already-delivered SSE event.
                            if not buffer_audit:
                                await self._emit_revising_event(
                                    item,
                                    session_id=session_id,
                                    request_id=request_id,
                                )
                                yield _build_revise_sentinel(item)
                        elif isinstance(item, LLMResponse):
                            response = item
            except Exception as exc:
                # #3552: the follow-up was not accepted — it went silent past
                # the watchdog, stopped without a natural end, or failed. The
                # bounded call already settled it (its completed tool batch is
                # checkpointed).
                incomplete = exc

            if _cancelled():
                return

            if incomplete is not None:
                # The attempt failed: raise it out of the turn, which persists
                # no answer. Its partial prose is never recorded as one.
                # #1659: shown live as an error tool card, not response prose;
                # under an enforcing audit (#2674) nothing unreviewed is
                # emitted, and the failure reaches the client as the stream's
                # own error notice.
                if not buffer_audit:
                    yield _build_tool_sentinel(
                        'error', 'llm', detail=failure_summary(incomplete),
                    )
                raise incomplete

            if response is None:
                # Stream produced no LLMResponse — either an empty stream
                # or an adapter that doesn't emit one. Whatever text
                # arrived is already in iter_text_chunks (yielded to the
                # user); nothing further to do for this turn.
                return

            if isinstance(response, ToolInputSuspensionResponse):
                yield response
                return
            if isinstance(response, str):
                yield response
                return

            if not response.has_tool_calls:
                streamed_text = "".join(iter_text_chunks)
                repaired_missing_tool_call = (
                    bool(all_tools)
                    and OrchestratorEngineMixin._signals_unfinished_tool_work(
                        streamed_text or response.content or ""
                    )
                )
                if repaired_missing_tool_call:
                    try:
                        response = await self._repair_premature_turn_yield(
                            response=response,
                            request=continuation_user_content or user_message,
                            messages=sent,
                            tools=all_tools,
                            note_call=note_call,
                            force_local_only=force_local_only,
                            effective_model=effective_model,
                            session_id=session_id,
                            streaming=True,
                            **({"images": images} if images else {}),
                            **({"prepare_attempt": prepare_attempt} if prepare_attempt else {}),
                            request_id=request_id,
                            invocation_context=invocation_context,
                            original_delivered=bool(streamed_text),
                        )
                    except Exception as exc:
                        # The repair is part of this follow-up: one that is
                        # not accepted fails it the same way (#3552).
                        if _cancelled():
                            return
                        if not buffer_audit:
                            yield _build_tool_sentinel(
                                'error', 'llm', detail=failure_summary(exc),
                            )
                        raise
                    if isinstance(response, ToolInputSuspensionResponse):
                        yield response
                        return
                    if isinstance(response, str):
                        yield response
                        return
                    if response.has_tool_calls:
                        messages.append(self._build_assistant_tool_history_msg(response))
                        continue
                    # Repair is non-streaming (buffered LLMResponse). When the
                    # repaired text was streamed above, this is only what the
                    # repair adds to it; otherwise it is the whole answer.
                    if response.content:
                        yield (
                            f"\n\n{response.content}" if streamed_text
                            else response.content
                        )
                    return
                # Text-only response: already streamed to user during the
                # tool-detection pass. No second LLM round-trip needed —
                # that was the wasted call the previous architecture
                # made.
                return

            # Track diminishing returns on this response before continuing
            tracker.record(response)
            if tracker.should_stop(iteration, max_iterations):
                logging.warning(
                    f"[ORCHESTRATOR-STREAM] Diminishing returns detected at iteration {iteration + 1}/{max_iterations} "
                    f"(consecutive_low_delta={tracker.consecutive_low_delta}). Stopping."
                )
                yield response.content or "Stopped: diminishing returns detected"
                return

            messages.append(self._build_assistant_tool_history_msg(response))

        logging.warning("Max tool call iterations reached")
        yield "Error: Maximum tool call iterations exceeded"
