import asyncio
import contextlib
import inspect
import json
import logging
import os
import re
import sys
import time
from uuid import uuid4
from contextvars import ContextVar
from typing import (
    TYPE_CHECKING,
    Any,
    Awaitable,
    Callable,
    ClassVar,
    Dict,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    Union,
)
from typing import (
    Type as Type,
)

if TYPE_CHECKING:
    from kestrel_sdk.hooks.base import Hook

    from kestrel_sovereign.agent.token_counter import PrivacyEpoch
from abc import ABC as ABC
from abc import abstractmethod

# Import public native protocol values directly. The host's a2a package still
# owns lifecycle services; importing it here would re-enter early feature boot.
from kestrel_sdk.native_a2a.helpers.proto_helpers import new_raw_artifact, new_text_message
from kestrel_sdk.native_a2a.types import Task, TaskState, TaskStatus
from google.protobuf.json_format import MessageToDict

# The SDK Feature is the canonical base class for feature packages.
# Sovereign's richer Feature inherits from it so extracted packages that
# subclass kestrel_sdk.features.base.Feature are also recognized as
# kestrel_sovereign.features.base.Feature at runtime (issubclass passes).
from kestrel_sdk.features.base import Feature as _SdkFeature

# One source of truth for tool-schema generation: the @tool decorator and its
# docstring parser live in the SDK. Sovereign re-exports them (not a second
# copy) so both in-tree and external features share the SDK's annotation
# resolution — Optional[X] / PEP 604 unions / PEP 563 string annotations map to
# real JSON types instead of silently degrading to "string" (review finding
# F003). The two former in-tree copies were verified behaviourally identical to
# these across every feature docstring in the tree before removal.
from kestrel_sdk.features.base import parse_docstring_params as parse_docstring_params
from kestrel_sdk.features.base import tool as tool
from kestrel_sdk.features.ui import UIContributions
from kestrel_sdk.features.host_errors import host_owns_tool_error_boundary
from kestrel_sdk.tools.base import AgentTool, ToolSchema
from kestrel_sdk.tools.base import ToolCategory as ToolCategory
from kestrel_sdk.tools.base import ToolParameter as ToolParameter
from kestrel_sdk.tools import coerce_tool_arguments
from kestrel_sdk.tools.result import ToolResult, ToolResultStatus
from kestrel_sdk.tools.deferred import DeferredToolResult
from kestrel_sdk.resources import ResourceConflict, ResourceError, ResourceOutcomeUnknown, observed_outcome_unknown

from kestrel_sovereign.hooks.decision_gate import host_approval_scope
from kestrel_sovereign.execution_custody import (
    ExecutionAuthorityError,
    execution_evidence_carriers,
    execution_work_operation,
    is_execution_control_error,
    is_tool_execution_terminal_error,
    require_execution_work,
)
from kestrel_sovereign.logging_config import (
    content_log_summary,
    exception_frames,
    exception_log_summary,
)
from kestrel_sovereign.turn_completion import (
    confirm_unfinished,
    settle_repaired_content,
    turn_completion_repair_prompt,
)
from kestrel_sovereign.turn_scope import capture_turn_scope, turn_scoped

logger = logging.getLogger(__name__)

# Maximum tool call iterations (configurable via environment variable)
# Increased to 50 for long-running tasks like code analysis and multi-step operations
MAX_TOOL_ITERATIONS = int(os.environ.get("KESTREL_MAX_TOOL_ITERATIONS", "50"))


# Fraction of the model's context window a subagent may fill before the loop
# refuses to continue. The remainder covers the response and the provider's
# own accounting slack. A module constant, not a class attribute: the dispatch
# cluster is grafted onto external features method by method
# (``subagent_dispatch.ensure_subagent_dispatch``), and a class attribute
# read through ``self`` is not carried across — #3298, where every external
# feature's subagent died on its first budget check.
SUBAGENT_CONTEXT_FRACTION = 0.85

# Every ResourceOutcomeUnknown turned into an ordinary result while
# ``handle_task`` runs a skill (#3946). The result stays what a model has always
# seen; only the task boundary learns the skill may already have acted. Bound
# by ``handle_task`` and carried with the turn's scope (below), unbound (None)
# everywhere else. Every boundary that flattens one reports it through
# ``report_flattened_outcome_unknown``.
_flattened_outcome_unknown: ContextVar[list[ResourceOutcomeUnknown] | None] = (
    ContextVar("kestrel_flattened_outcome_unknown", default=None)
)


@contextlib.contextmanager
def _bind_flattened_outcome_unknown(
    flattened: list[ResourceOutcomeUnknown] | None,
):
    """Report into ``flattened`` for the block (``None``: into no task)."""
    token = _flattened_outcome_unknown.set(flattened)
    try:
        yield
    finally:
        _flattened_outcome_unknown.reset(token)


# A skill's tools can run on a task that holds none of its context: the codex
# app-server runs a feature subagent's inline tools on its reader's tasks. The
# skill's capture follows them there like the rest of the turn's state, so an
# unknown outcome flattened on that task still reaches its ``handle_task``. An
# executor built outside one carries None, and reports reach no task.
turn_scoped(
    "flattened_outcome_unknown",
    variables=(_flattened_outcome_unknown,),
    capture=lambda _agent: _flattened_outcome_unknown.get(),
    bind=_bind_flattened_outcome_unknown,
)


def report_flattened_outcome_unknown(error: BaseException) -> None:
    """Tell the A2A skill running now that it flattened an unknown outcome.

    A tool boundary that returns an error carrying a
    ``ResourceOutcomeUnknown`` (``observed_outcome_unknown``) as an ordinary
    result calls this with the error, so ``handle_task`` marks its task
    ``outcome_unknown``, whatever state it ends in, and no caller runs the
    skill again (#3946). The reporters are this module's @tool wrapper, the
    method guard an SDK feature's @tool methods get at discovery
    (``subagent_dispatch``), a feature subagent's tool step and its failure
    envelope, its inline tool executor (whose adapter returns what it raises
    to the model), and a workflow with a step whose task carries the flag,
    whatever that step's status. A skill run as a task inside another skill
    passes what it observed to that skill's task itself, whatever that skill
    returns. A tool its transport runs on another task reports there through
    the turn's scope. A no-op outside ``handle_task`` and for an error that
    carries none, so a model-facing call is unchanged.
    """
    flattened = _flattened_outcome_unknown.get()
    if flattened is not None:
        flattened.extend(observed_outcome_unknown(error))


class SubagentContextBudgetExceeded(RuntimeError):
    """A subagent's accumulated messages no longer fit its model's window.

    Raised rather than returned as a string so the failure reaches the
    envelope honestly. ``execute_as_subagent``'s boundary turns an exception
    into ``{"success": False, "error": ...}``; a returned ``"Error: ..."``
    string would have been wrapped as ``{"success": True}``, which
    ``infer_tool_result_status`` reads as a successful dispatch and
    ``_result_indicates_failure`` reads as no failure -- so an outage-class
    event would be invisible on both the dispatch log and the narration
    audit, the two surfaces an operator would check.
    """


class _SubagentSendCheck:
    """What the subagent's gate decided about one request before it was sent.

    ``refusal`` is the operator-facing reason when the request may not be
    sent. ``bound`` is the measurement, captured before the send, that a
    provider's count for this request is later fed against; ``None`` when no
    limit is known for the model and nothing was measured.
    """

    __slots__ = ("refusal", "bound")

    def __init__(self, refusal: Optional[str], bound: Optional[Any]) -> None:
        self.refusal = refusal
        self.bound = bound


class _SubagentDispatchJournal:
    """The child dispatches one feature-subagent invocation made (#4036).

    ``execute_as_subagent`` classifies its own failure from this record. A
    failure is an uncertain tool effect only when uncertainty was observed,
    and a child without a confirmed outcome is one place it is observed. That
    a child started says nothing about a failure that came after it: a
    refusal or a rejected request from the subagent's own model call, once
    every child it ran was confirmed, acted on nothing.

    Every child dispatch passes ``_execute_subagent_tool``, from the tool
    loop and from the inline executor alike, and is recorded there. A child
    is confirmed once that call delivers its result, by which point the
    effect journal has settled it and its dispatch row is written. A child
    that raised is confirmed only if its error carries no reconciliation debt
    and either its body never started or the effect journal settled it as a
    known conflict. Every other child, including one still running, is
    unconfirmed.
    """

    def __init__(self) -> None:
        self._opened = 0
        self._confirmed = 0

    @contextlib.contextmanager
    def child(self, execution: Any):
        """Record one child dispatch, whose execution facts are ``execution``."""
        from kestrel_sovereign.tools.effect_journal import (
            is_known_tool_conflict, requires_tool_effect_reconciliation,
        )

        self._opened += 1
        try:
            yield
        except BaseException as error:
            if not requires_tool_effect_reconciliation(error) and (
                not execution.started
                or (not execution.returned and is_known_tool_conflict(error))
            ):
                self._confirmed += 1
            raise
        self._confirmed += 1

    def all_confirmed(self) -> bool:
        """Whether every child dispatch recorded so far has a confirmed outcome."""
        return self._confirmed == self._opened


CONTINUATION_INTENT_RE = re.compile(
    r"\b("
    r"let me|i(?:'ll| will| am going to)|"
    r"one moment|hang on|checking|calling|running|searching|looking up"
    r")\b.{0,80}\b("
    r"check|look|search|call|run|fetch|inspect|open|query|verify|use|try|"
    r"github|tool|cli|browser|file|repo|issue|database|db|workflow|job|"
    r"dispatch|provider"
    r")\b",
    re.IGNORECASE | re.DOTALL,
)

TURN_COMPLETION_REPAIR_PROMPT = turn_completion_repair_prompt("task")


def is_flat_toolresult_envelope(value: Any) -> bool:
    """True if ``value`` is a serialized (flat) ToolResult envelope (#F025).

    Discriminates a real ``ToolResult.to_dict()`` from an arbitrary dict that
    merely has a ``status`` domain field. A genuine envelope satisfies the
    ToolResult invariants (enforced in ``ToolResult.__post_init__``): OK carries
    a ``confirmation``, ERROR carries an ``error``, PARTIAL carries both. A
    legacy service payload like ``{"status": "ok", "items": [...]}`` therefore
    does NOT match and keeps its raw shape.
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


def is_isolated_proxy_feature(feature: object) -> bool:
    """Recognize an existing proxy without importing the optional runtime."""
    runtime = sys.modules.get("kestrel_sovereign.features.isolated_runtime")
    proxy_type = getattr(runtime, "ProxyFeature", None)
    return isinstance(proxy_type, type) and isinstance(feature, proxy_type)


def feature_hook_name(feature: Any) -> str:
    """Use the registered identity for an isolated feature's policy hooks."""
    return feature.name if is_isolated_proxy_feature(feature) else type(feature).__name__


def orchestrator_result_cap() -> int:
    """The orchestrator's per-tool-result cap (``MAX_TOOL_RESULT_CHARS``).

    Read from the orchestrator constant rather than hardcoded so the two can
    never drift back into conflict (F086): a serialized result larger than
    this cap is silently replaced downstream with a head+tail preview, and a
    feature that does not size against it can have its most important bytes
    fall in the discarded middle.

    The configured value is returned as it is, however small: the orchestrator
    applies no floor, so a floor here would size results past the cap that
    replaces them (#3740: at 900, a 997-character page reached the model as a
    preview). A value below zero is returned as zero, which no result fits.
    """
    try:
        from kestrel_sovereign.kestrel_agent import MAX_TOOL_RESULT_CHARS
    except Exception:  # pragma: no cover - defensive import fallback
        MAX_TOOL_RESULT_CHARS = 8000
    return max(0, int(MAX_TOOL_RESULT_CHARS))


#: How much of a failed call's reason a Stopped subagent result quotes.
#: The result lists every call, so each reason stays to one short line.
_STOPPED_REASON_CHARS = 160

#: What a subagent tool call asked for after its turn was stopped returns.
_STOPPED_CALL_REFUSAL = "stopped: the turn was stopped, so this call was not run"


def _call_outcome(name: Any, result: Any) -> str:
    """One call as a stopped subagent reports it: its name and what it returned.

    The loop sees what a call returned, not which effects it had. A call that
    returned a failure may have acted first, and a gate can refuse after the
    tool's body began. So the line gives the tool's own reason and no verdict
    such as "completed" or "not run" (#4821).

    Classified by ``infer_tool_result_status``, as the dispatch record of the
    same call is, so the two never disagree. A PARTIAL result carries
    ``success: True`` beside its error and is named as partial.
    """
    from kestrel_sovereign.a2a.stores.unified.observability_store import (
        infer_tool_result_status,
    )

    def field_of(key: str) -> Any:
        value = result.get(key) if isinstance(result, dict) else getattr(result, key, None)
        return getattr(value, "value", value)

    status = infer_tool_result_status(result)
    if status == "empty":
        return f"{name}: returned no result"
    if status == "success":
        return f"{name}: returned success"
    lines = str(field_of("error") or "").strip().splitlines()
    reason = lines[0][:_STOPPED_REASON_CHARS] if lines else "no reason given"
    kind = "a partial result" if str(field_of("status")).lower() == "partial" else "a failure"
    return f"{name}: returned {kind} ({reason})"


def _executed_call_outcomes(entries: Any) -> list[str]:
    """Each call in a route's inline-call log (``executed_tool_calls``), as a stopped subagent reports it."""
    outcomes = []
    for entry in entries or ():
        record = entry if isinstance(entry, dict) else {}
        outcomes.append(_call_outcome(record.get("name") or "an inline call", record.get("result")))
    return outcomes


def _inline_call_outcomes(response: Any) -> list[str]:
    """The calls a route ran inside the model call that returned ``response``."""
    return _executed_call_outcomes(getattr(response, "executed_tool_calls", None))


class _SubagentStoppedText(str):
    """What a feature subagent run returns when it ended because its turn was stopped.

    ``Feature._subagent_stopped_result`` builds it. Every reader of the loop's
    text reads it as plain text; its type tells ``execute_as_subagent`` that
    the run stopped rather than finished, so the dispatch returns it as a
    failure, as a dispatch stopped before it started does (#4842). A stopped
    subagent did not do its task, and a dispatch that worked mounts its
    feature's tools.
    """


def _stopped_dispatch_result(text: str) -> dict[str, Any]:
    """The result of a feature dispatch that its turn's Stop ended (#4821, #4842)."""
    return {"success": False, "error": str(text)}


class _SubagentRequestStopped(Exception):
    """A subagent model request that its turn's Stop cancelled (#4842).

    ``calls`` are the calls the route ran inside that request, each as
    :func:`_call_outcome` reports it. No response carries them; the inline
    executor that answered them kept them (``_make_feature_inline_tool_executor``).
    """

    def __init__(self, calls: Sequence[str]):
        super().__init__("the turn was stopped during a subagent model request")
        self.calls = list(calls)


def _cancelled_by_turn_stop(stop_requested: Optional[Callable[[], bool]]) -> bool:
    """Whether a ``CancelledError`` from a subagent's model request is its turn's Stop.

    A route honours a request's ``cancel_token`` by raising ``CancelledError``
    in the task awaiting the request, a task nobody cancelled. A task that was
    cancelled must see that cancellation propagate, never a result in its
    place: outside a tool batch, Stop cancels the invocation's own task too.
    """
    if stop_requested is None or not stop_requested():
        return False
    task = asyncio.current_task()
    return task is not None and task.cancelling() == 0


def serialized_result_len(result: Any, *, tool_name: str = "") -> int:
    """Length of a result exactly as the orchestrator measures it.

    The cap is applied to ``len(json.dumps(...))`` of what the orchestrator
    receives, so callers size against that same shape rather than a raw
    character count — JSON escaping of quotes, backslashes and non-ASCII can
    expand a body several-fold past its ``len()``.

    What it receives is not the bare ToolResult: ``DynamicTool.execute``
    wraps it, adding ``tool`` and ``success`` on top of ``to_dict()``.
    Measuring the unwrapped form is short by those keys, which is invisible
    until a result lands in the gap — measured, 7,967 unwrapped against an
    8,000 cap became 8,001 wrapped, and the orchestrator discarded output
    from a result that called itself complete. ``tool_name`` is the caller's
    own name; leaving it empty still counts the keys.
    """
    return len(serialized_result_json(result, tool_name=tool_name))


def serialized_result_json(result: Any, *, tool_name: str) -> str:
    """Serialize a successful read as DynamicTool and the orchestrator do."""
    import json as _json

    # DynamicTool unwraps the result before the orchestrator walks its
    # nested values. YAML ledger dates in particular need that second step.
    if isinstance(result, ToolResult) and not isinstance(result, DeferredToolResult):
        result = result.to_dict()
    payload = _serialize_tool_result(result)
    if isinstance(payload, dict):
        payload = {**payload, "tool": tool_name, "success": True}
    return _json.dumps(payload)


def largest_fitting_result(
    build: Callable[[int], Any],
    lo: int,
    hi: int,
    *,
    cap: int,
    tool_name: str,
) -> Optional[tuple[int, Any]]:
    """The largest ``n`` in ``[lo, hi]`` whose ``build(n)`` fits ``cap``.

    ``build(n)`` returns a tool result that grows with ``n`` — a chunk's end,
    a snippet's width, a count of hits — and each candidate is measured with
    :func:`serialized_result_len`, the orchestrator's own measure. Returns
    ``(n, result)`` for the best one, or ``None`` when not even ``build(lo)``
    fits.

    Growth need not be strictly monotone (a dropped ellipsis can make a wider
    snippet a few characters shorter): only measured results are returned, so
    the worst a non-monotone step costs is a slightly smaller ``n``, never a
    result over the cap.
    """
    best: Optional[tuple[int, Any]] = None
    while lo <= hi:
        mid = (lo + hi) // 2
        result = build(mid)
        if serialized_result_len(result, tool_name=tool_name) <= cap:
            best = (mid, result)
            lo = mid + 1
        else:
            hi = mid - 1
    return best


def _invoke_subagent_prompt(
    prompt_builder: Callable[..., str],
    runtime_tools: list[Any],
) -> str:
    """Call a feature prompt override through its published signature.

    The SDK's external-feature contract allowed ``_get_subagent_prompt(self)``
    before Core supplied the filtered runtime toolset. Published features such
    as VisualIdentityFeature still use that override. Inspect the *bound*
    method before calling it; do not catch a TypeError raised inside a prompt
    builder, which would disguise a real feature bug as an old signature.
    """
    signature = inspect.signature(prompt_builder)
    try:
        signature.bind(runtime_tools)
    except TypeError:
        try:
            signature.bind(runtime_tools=runtime_tools)
        except TypeError:
            signature.bind()
            return prompt_builder()
        return prompt_builder(runtime_tools=runtime_tools)
    return prompt_builder(runtime_tools)


def _serialize_tool_result(result: Any) -> Any:
    """Convert a tool result to a JSON-serializable format.

    Handles dataclasses with to_dict(), lists, enums, and nested structures.

    A ``DeferredToolResult`` is refused: rebuilding it as a plain dict drops
    its private publication. A route must complete it first, through
    ``_complete_post_tool_result``, then serialize the public result.
    """
    if isinstance(result, DeferredToolResult):
        raise TypeError(
            "A deferred tool result must be completed before it is serialized"
        )
    if result is None or isinstance(result, (str, int, float, bool)):
        return result
    if isinstance(result, dict):
        return {k: _serialize_tool_result(v) for k, v in result.items()}
    if isinstance(result, (list, tuple)):
        return [_serialize_tool_result(item) for item in result]
    if hasattr(result, 'to_dict'):
        return result.to_dict()
    if hasattr(result, 'value'):  # Enum
        return result.value
    return str(result)


def _attach_envelope_parts(
    response: Dict[str, Any],
    explicit_parts: Any,
    buffered_parts: Optional[List[dict]],
    *,
    appended_parts: Any = None,
) -> None:
    """Attach first-class typed parts to a tool-result envelope (#2641).

    ``buffered_parts`` holds ``emit_part`` calls that found no turn collector
    (buffered on the "tool result under construction" contextvar);
    ``explicit_parts`` is an optional ``ToolResult.parts`` list a tool returned
    directly. Both are sanitized with the same type/size rules ``emit_part``
    applies, then written to ``response["parts"]`` — the envelope-carried form
    subagent dispatch passes through to the parent turn's collector. The key is
    only present when at least one valid part exists, so envelopes without
    parts are byte-identical to the pre-#2641 shape.
    ``appended_parts`` follows the existing parts, including a deferred UI
    publication or its delivery-error notice after post-tool policy.
    """
    entries: List[Any] = []
    if buffered_parts:
        entries.extend(buffered_parts)
    if isinstance(explicit_parts, (list, tuple)):
        entries.extend(explicit_parts)
    if isinstance(appended_parts, (list, tuple)):
        entries.extend(appended_parts)
    if not entries:
        return
    # Lazy import: features.base is imported very early and importing
    # ``kestrel_sovereign.agent`` at module scope would re-enter this module
    # through the agent package's __init__ chain (same class of cycle as #1792).
    from kestrel_sovereign.agent.parts import sanitize_part
    clean = [p for p in (sanitize_part(e) for e in entries) if p is not None]
    if len(clean) != len(entries):
        logger.warning(
            "Dropped %d invalid typed part entries from %s tool-result envelope",
            len(entries) - len(clean), response.get("tool"),
        )
    # Overwrite rather than merge: ``explicit_parts`` IS the authoritative
    # source for anything a serializer may already have copied into the dict.
    response.pop("parts", None)
    if clean:
        response["parts"] = clean


async def _complete_feature_deferred_result(
    feature: Any,
    result: DeferredToolResult,
    *,
    host: Any,
    execution_witness: Any,
    dispatch_id: str,
    tool_name: str,
    tool_input: Dict[str, Any],
    session_id: str,
    exec_start: float,
    adapter: str,
    destination: Any,
    parent_dispatch_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Complete a feature route's deferred result at the main boundary.

    The feature-subagent and A2A skill routes run a tool outside the chat
    dispatch, so they complete its deferred result here: post-tool policy,
    the required dispatch row, then ``finalize`` at ``destination``, all in
    ``_complete_post_tool_result``. Only the public result is returned. A host
    without that completion withholds the UI, and the tool is not replayed.
    ``parent_dispatch_id`` names the dispatch a feature subagent's own call
    ran inside (#3778).
    """
    from kestrel_sdk.hooks.base import HookEvent, HookInput
    from kestrel_sdk.resources import ResourceUnsupported
    from kestrel_sovereign.agent.orchestrator_engine import _complete_post_tool_result

    if getattr(host, "supports_audited_deferred_tool_results", False) is not True:
        result.finalize(result, allowed=False)
        raise ResourceUnsupported(
            "Tool completed, but this host cannot complete its deferred result; "
            "UI withheld. Do not replay to recover the UI",
        )
    post_input = HookInput(
        session_id=session_id,
        hook_event_name=HookEvent.POST_TOOL_USE.value,
        tool_name=tool_name,
        tool_input=tool_input,
        feature_name=feature_hook_name(feature),
        tool_response=result,
        execution_time_ms=int((time.time() - exec_start) * 1000),
    )
    completed = await _complete_post_tool_result(
        host, result, post_input, adapter=adapter,
        dispatch_start=exec_start, destination=destination,
        parent_dispatch_id=parent_dispatch_id, dispatch_id=dispatch_id,
        execution_witness=execution_witness,
    )
    return dict(completed)


def _subagent_turn_identity(session_id: Optional[str]):
    """Name a subagent LLM call's turn session WITHOUT joining its LLM thread.

    ``generate_with_messages(session_id=...)`` carries two different facts on
    one parameter: *which Timeline band this span belongs to* and *which
    provider conversation to continue*. For the orchestrator's own turn they
    are the same session. For a feature subagent they are not — it runs inside
    the user's turn (so its spans belong in that band, #2940) but it is a
    separate LLM conversation with its own system prompt and its own tool
    palette.

    Passing the turn's session on the wire would therefore make continuation-
    backed providers treat the subagent as the user's conversation. Concretely
    on ``openai:plan``: ``CodexAdapter._ensure_thread`` keys its thread cache on
    ``session_id`` and fingerprints ``(model, instructions, tools)``, so the
    subagent's differing prompt/tools would evict the user conversation's
    thread ("starting fresh thread" — losing its server-side history), cache
    the subagent's thread under the user's session id, and get evicted right
    back by the next user-facing turn. That is the same corruption the
    ``per-turn-reflection::<session>`` namespacing exists to prevent, and the
    #2841/#2845 continuation-loss class.

    So the session rides :class:`LLMInvocationContext` instead — the carrier
    the span and per-session metering already read (``_llm_request_span`` is
    handed ``invocation_context.session_id``), and which nothing provider-
    facing consumes. Returns ``None`` for a sessionless call so the resolver
    keeps using ambient identity untouched; a returned context sets only the
    session, and ``resolve_invocation_context`` merges the ambient
    companion/user/correlation fields and OR-s ``redact_content`` over it.
    """
    if not session_id:
        return None
    # Function-local like every other ``kestrel_sovereign`` import in this
    # module: features.base is imported very early in the discovery chain, so
    # its module-level surface is kept to ``kestrel_sdk`` (the #1792 class of
    # re-entrancy). This particular target is cycle-free on its own —
    # ``kestrel_sovereign.llm`` is a namespace package and invocation_context
    # imports only logging_config — so the local import is convention, not a
    # workaround.
    from kestrel_sovereign.llm.invocation_context import LLMInvocationContext

    return LLMInvocationContext(session_id=session_id)


def stopped_before_dispatch(feature: Any, host: Any) -> dict[str, Any] | None:
    """The result of a feature dispatch whose turn was stopped before its dispatcher started.

    ``None`` when the turn was not stopped. A tool batch runs its calls after
    a Stop (it is joined, not cancelled), so a dispatch can start after its
    turn was stopped, and it sends nothing then, whichever dispatcher it has
    (#4821). The canonical subagent loop asks before its first request; for
    a feature's own ``execute_as_subagent``, which need not check Stop, the
    host asks at the last moment before it starts, after every await on the
    way there, such as an approval's audit write. The result is a failure:
    nothing ran, and a dispatch that worked mounts its feature's tools.
    """
    from kestrel_sovereign.agent.request_lifecycle import current_turn_cancel_token

    stop_requested = current_turn_cancel_token(host)
    if stop_requested is None or not stop_requested():
        return None
    require_execution_work(host)
    return _stopped_dispatch_result(Feature._subagent_stopped_result(feature, ()))


class Feature(_SdkFeature):
    """
    Base class for Kestrel Features, including host services and subagents.

    Extends the SDK's minimal Feature interface with sovereign-specific runtime
    behavior (LLM calls, subagent execution, hook enforcement). Packages that
    subclass kestrel_sdk.features.base.Feature are ALSO recognized as sovereign
    Features at discovery time because of this inheritance chain.

    A Feature encapsulates a specific domain of functionality (e.g., Sovereignty, MCP, Models).
    It can expose methods as Tools to the agent, and can be called AS a tool by the orchestrator
    with its own LLM context (A2A pattern).
    """

    # Node type used for persisting feature config in the knowledge graph.
    _CONFIG_NODE_TYPE = "feature_config"

    # Services that only contribute HTTP/lifecycle capabilities must opt out
    # until they have executable model-facing tools. The registry uses this
    # same gate for schemas, prompts, and actual subagent dispatch targets.
    supports_subagent_dispatch: ClassVar[bool] = True

    #: The closed vocabulary of ``data["reason_code"]`` values each of this
    #: feature's tools may return in a failed result, keyed by tool name.
    #: When a scheduled tool fails, the scheduler names the cause in the
    #: dispatch failure — text that leaves the redaction/cap boundary for
    #: ``signal_log.error`` — only by membership here, never by shape (#3184).
    #: A code that is not declared is dropped and logged as undeclared. Read
    #: by attribute name, so an out-of-tree feature (subclassing the SDK
    #: Feature) declares it the same way.
    tool_reason_codes: ClassVar[Mapping[str, frozenset[str]]] = {}

    def __init__(self, agent):
        self.agent = agent
        self._execution_custody = getattr(agent, "_execution_custody", None)
        self.name = self.__class__.__name__
        self.disabled_skills: set = set()

    @staticmethod
    def _signals_unfinished_tool_work(content: Optional[str]) -> bool:
        """Return True when assistant text promises more tool-backed work."""
        if not content:
            return False
        return bool(CONTINUATION_INTENT_RE.search(content))

    @staticmethod
    def _append_missing_tool_call_repair(messages: list, content: str) -> list:
        """Return a repaired message list for one no-tool continuation retry."""
        repaired = list(messages)
        repaired.append({"role": "assistant", "content": content or ""})
        repaired.append({"role": "user", "content": TURN_COMPLETION_REPAIR_PROMPT})
        return repaired

    @staticmethod
    def _extract_response_reasoning_content(response: Any) -> Optional[str]:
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

    def _build_subagent_assistant_tool_history_msg(self, response: Any) -> dict:
        """Build assistant tool-call history for feature subagent loops."""
        from kestrel_sovereign.llm.adapter import tool_call_history_entry

        message = {
            "role": "assistant",
            "content": getattr(response, "content", None) or "",
            "tool_calls": [
                tool_call_history_entry(tc) for tc in response.tool_calls
            ],
        }

        reasoning_content = self._extract_response_reasoning_content(response)
        if reasoning_content and getattr(response, "tool_calls", None):
            message["reasoning_content"] = reasoning_content

        return message

    async def _repair_subagent_premature_yield(
        self,
        response: Any,
        messages: list,
        tools: List[Dict[str, Any]],
        tool_executor: Optional[Any] = None,
        model_override: Optional[str] = None,
        session_id: Optional[str] = None,
        request: Optional[str] = None,
        budget_model: Optional[str] = None,
        budget_route: Optional[str] = None,
        _dispatch_host: Optional[Any] = None,
        stop_requested: Optional[Callable[[], bool]] = None,
        calls_made: Sequence[str] = (),
    ) -> Any:
        """Give a feature subagent one more step when it narrates but emits no tool.

        ``request`` is the task prompt the message answers, for the decision
        check (#3527).

        ``budget_model`` and ``budget_route`` are the model and route the loop
        learned from the last response. The repair request, the narration and
        the repair prompt included, is gated on them right before it is sent
        (#4068).

        ``tool_executor`` is threaded through to ``generate_with_messages``
        so codex-routed repair turns don't hit the same "requires a
        tool_executor callback" error the initial subagent call was
        wired around (codex round 1 P2 on #1461 follow-up).

        ``session_id`` is the session of the turn that dispatched the subagent,
        resolved once in :meth:`execute_as_subagent` and handed down. A repair
        turn is part of the same turn as the call it repairs, so it belongs in
        that turn's Timeline band; without it the repair span exported
        sessionless and became a band of its own (#2940). It travels as the
        invocation *identity*, never as the wire ``session_id`` — see
        :func:`_subagent_turn_identity` for why that distinction is load-bearing.
        """
        host = _dispatch_host if _dispatch_host is not None else self.agent
        from kestrel_sovereign.tools.effect_journal import current_tool_effect_turn

        turn = current_tool_effect_turn(host)
        content = getattr(response, "content", "") or ""
        if not tools or not self._signals_unfinished_tool_work(content):
            return response
        # Confirming and repairing each ask a model again. After the turn was
        # stopped neither may. The message may be a finished answer that
        # matches the pattern, or narration; the result keeps it beside how
        # far the subagent got (#4821).
        if stop_requested is not None and stop_requested():
            return self._subagent_stopped_result(calls_made, last_message=content)
        # The pattern is usually a finished answer's plan; confirm it first
        # when the decision check is on (#3527).
        require_execution_work(host)
        if turn is not None:
            turn.require_confirmed()
        unfinished = await confirm_unfinished(
            host.llm_service, content, request=request, session_id=session_id,
        )
        # A provider can catch a terminal inline leaf while this decision
        # awaits. Recheck the original turn before another model is called.
        if turn is not None:
            turn.require_confirmed()
        if not unfinished:
            return response
        # The decision above is a model request too, and Stop can land
        # while it runs.
        if stop_requested is not None and stop_requested():
            return self._subagent_stopped_result(calls_made, last_message=content)

        logger.warning(
            "[SUBAGENT %s] Model signaled continuation without tool_calls; issuing one repair turn",
            self.name,
        )
        repair_messages = self._append_missing_tool_call_repair(messages, content)
        repair_tools = tools if tools else None
        check = self._subagent_gate_send(
            repair_messages, budget_model or model_override, repair_tools,
            system=None, route=budget_route, _dispatch_host=host,
        )
        require_execution_work(host)
        try:
            repaired = await self._subagent_measured_send(
                check,
                lambda: host.llm_service.generate_with_messages(
                    messages=repair_messages,
                    tools=repair_tools,
                    tool_executor=tool_executor,
                    model_override=model_override,
                    invocation_context=_subagent_turn_identity(session_id),
                    cancel_token=stop_requested,
                ),
                stop_requested=stop_requested,
                tool_executor=tool_executor,
                _dispatch_host=host,
            )
        except _SubagentRequestStopped as stopped_request:
            return self._subagent_stopped_result(
                [*calls_made, *stopped_request.calls], last_message=content,
            )
        require_execution_work(host)
        # A repair that neither calls a tool nor ran one inline either confirms
        # the message was the subagent's answer (keep it, followed by anything
        # the repair adds) or is a new answer. Settled on the response itself,
        # not a copy, so the runtime attributes adapters attach to it
        # (``model``, ``executed_tool_calls``) survive.
        if (
            not isinstance(repaired, str)
            and not getattr(repaired, "tool_calls", None)
            and not getattr(repaired, "executed_tool_calls", None)
        ):
            repaired.content = settle_repaired_content(content, repaired.content)
        return repaired

    # =========================================================================
    # Lifecycle Methods
    # =========================================================================

    @abstractmethod
    async def initialize(self):
        """Initialize the feature."""
        pass

    async def shutdown(self):
        """Cleanup resources.

        Reverses **every** post-load registration a feature makes on the agent
        so runtime disable, soft-disable, and boot rollback all leave nothing
        stranded (kestrel-sovereign#2522). Boot rollback
        (``KestrelAgent._boot_teardown_features``) and runtime disable both call
        ``shutdown()`` (via ``_unregister_feature_runtime``), so a feature that
        registered any of the following and then hit a later boot-phase failure
        must not leave feature-bound handlers / closures / loops stranded:

        * dispatcher **signal sources** and ``task:`` / other provider-defined
          **wait providers** (P2);
        * long-lived **background tasks** it started via
          :meth:`_track_owned_background_task` — e.g. Peers' hourly expiry sweep,
          which the agent's global reap only cancels at FULL shutdown, so
          without feature ownership a disabled feature's loop keeps running (P1);
        * **sleep hooks** it appended to ``agent.sleep_hooks`` via
          :meth:`_register_sleep_hook` — e.g. Memory's ReflectionSleepHook (P1).

        Each teardown is best-effort and idempotent so repeated shutdowns are
        safe. Overrides that do their own teardown should call
        ``await super().shutdown()``.
        """
        failures = []
        for release in (
            self._unregister_owned_signal_sources,
            self._unregister_owned_wait_providers,
            self._cancel_owned_background_tasks,
            self._unregister_owned_sleep_hooks,
        ):
            try:
                await release()
            except BaseException as error:
                if not is_execution_control_error(error) and not isinstance(error, asyncio.CancelledError):
                    raise
                failures.append(error)
        if failures:
            from kestrel_sovereign.execution_custody import execution_terminal_error
            raise execution_terminal_error(*failures, retain_originals=True, isolate_control_originals=True)

    # ------------------------------------------------------------------
    # Signal-source ownership (#2522 P2)
    #
    # A feature that self-registers dispatcher sources must be able to remove
    # *exactly the sources it created* on shutdown / boot rollback — never a
    # host's pre-existing source. It records the names it newly registered here
    # and tears them down in ``shutdown()``.
    # ------------------------------------------------------------------
    @staticmethod
    def _registry_holds_claims(registry) -> bool:
        """Can *registry* record who holds a source, in a stated role?

        The ONE capability question asked about a signal registry, and it asks
        about the WHOLE contract a claim needs: state the owner and the role at
        registration, and release by owner and role at teardown. It used to be
        asked twice with two different markers — ``adopt`` when registering,
        ``release_all`` when tearing down — and two questions about one
        capability is how the ledgers this replaced came to disagree (#3053).

        Both halves are checked because they arrived at different times: a
        registry written against the ledger as it first shipped has
        ``release_all`` and takes ``owner=`` but not ``role=``, and calling it
        with the keyword is a ``TypeError`` mid-``initialize()``. Such a
        registry takes the name-tracking path instead — no claims, but correct
        teardown, which is the half that cannot be skipped.

        Asked about ``register_with_policy``, the call every registration can
        be expressed as. ``register_batch`` is asked about SEPARATELY, at the
        point of use (:meth:`_register_signal_sources`), because it is an
        optimisation rather than a capability: a registry that cannot take the
        role in its batch — or has no batch at all — can still hold claims
        perfectly well one source at a time. Requiring both here refused a
        registry over a method it did not need, and pushed it onto the name
        path, whose teardown removes by name and cannot see a peer's claim.

        A method taking ``**kwargs`` counts. That is the forwarding-proxy
        shape, and refusing it would push a proxy onto the name path, whose
        teardown removes by name and cannot see a peer's claim in the registry
        behind it. The other way round — a registry that accepts the keyword
        and ignores it — leaks a claim its teardown never releases. A leak is
        the better failure than deleting a source something else is dispatching
        on, so that is the way this errs.

        No compatibility path for the shape in between, deliberately. The claims
        ledger's first form — ``adopt`` / ``release_all`` / ``owner=`` without
        ``role=`` — exists only in unreleased main (#3053 landed after v0.53.4
        and ships in the same release as this), so nothing was ever built
        against it. Keeping a path for it would mean keeping ``adopt``'s
        ``created=`` flag, which is the guess this change exists to delete.
        """
        if not hasattr(registry, "release_all"):
            return False
        return Feature._takes_claim_role(
            getattr(registry, "register_with_policy", None)
        )

    @staticmethod
    def _takes_claim_role(method) -> bool:
        """Can *method* be told which role a claim is held in?

        ``**kwargs`` counts — see :meth:`_registry_holds_claims` for why that
        is the direction to err in.
        """
        if not callable(method):
            return False
        try:
            parameters = inspect.signature(method).parameters
        except (TypeError, ValueError):  # a C callable, or an odd wrapper
            return False
        if "role" in parameters:
            return True
        return any(
            p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters.values()
        )

    def _register_signal_sources(self, registrations, policy):
        """Register signal sources AS THIS FEATURE; return the outcomes.

        The one door imperative registration goes through. Ownership is stated
        at the moment of registration, so ``owner=None`` means the host and
        nothing has to be inferred from the policy — the guess that three
        consecutive review rounds each found a different edge of (#3074).

        A registry that predates the claims ledger cannot take ``owner=``. For
        that case ONLY, the names this feature created are tracked on the
        feature, because nothing else can know them and its sources would
        otherwise never be torn down. That is not the second ledger #3053
        removed: there is exactly one record per registry, and which one is
        decided by what the registry can actually do.

        The registry is always the agent's. It used to be overridable, for a
        feature that had resolved one itself — but teardown reads the agent's,
        so an override could only ever be a way for the two halves to disagree
        about which registry holds the claim. Every call site was passing the
        agent's registry anyway.

        A caller that decides it cannot use what it registered must hand the
        claim back (:meth:`_disown_signal_sources`) — taking it at registration
        and declining afterwards are two halves of one door.
        """
        registry = getattr(getattr(self, "agent", None), "signal_registry", None)
        if registry is None:
            return []
        items = (
            list(registrations)
            if isinstance(registrations, (list, tuple, set))
            else [registrations]
        )
        if not items:
            return []
        claims = self._registry_holds_claims(registry)
        owner_kw = {}
        if claims:
            # CLAIM_IMPERATIVE, because this is the feature registering a source
            # ITSELF. Its declared contributions claim the other role, and
            # `shutdown()` releases only this one — the two are torn down by
            # different paths and either can fail alone (#3053).
            from kestrel_sovereign.signals import CLAIM_IMPERATIVE

            owner_kw = {"owner": self, "role": CLAIM_IMPERATIVE}
        batch = getattr(registry, "register_batch", None)
        register = getattr(registry, "register_with_policy", None)
        # The batch is asked about HERE, not in the capability question, because
        # it is an optimisation and not a capability: a registry with no batch,
        # or one that cannot take the role in it, still holds claims perfectly
        # well one source at a time. What it costs is atomicity, which matters
        # only under the raising policies — every imperative site registers
        # OPTIONAL, where each source is independent by definition.
        usable_batch = callable(batch) and (
            not claims or self._takes_claim_role(batch)
        )
        if len(items) > 1 and usable_batch:
            # Several sources go through `register_batch` because it is ATOMIC
            # under the raising policies: registering them one at a time would
            # leave a half-registered set behind on the failure the batch exists
            # to roll back.
            outcomes = list(batch(items, policy, **owner_kw))
        elif callable(register):
            outcomes = [register(item, policy, **owner_kw) for item in items]
        else:
            return []
        if not claims:
            self._track_unowned_signal_sources(outcomes)
        return outcomes

    def _signal_source_names(self, outcomes, *, created_only: bool):
        """Names out of whatever a ``register_*`` call returned.

        Accepts a :class:`RegistrationOutcome`, a list of them, a list of
        names, or a single name, because the helpers this reads from return all
        four shapes. *created_only* excludes a source this feature merely rode
        as an equivalent incumbent — the distinction a name-tracking registry
        has no way to express, so it must not remove what it did not create.
        """
        try:
            from kestrel_sovereign.signals import (
                RegistrationOutcome,
                RegistrationState,
            )
        except Exception:  # pragma: no cover - signals always importable in-tree
            RegistrationOutcome = None  # type: ignore[assignment]
            RegistrationState = None  # type: ignore[assignment]

        items = outcomes if isinstance(outcomes, (list, tuple, set)) else [outcomes]
        names = []
        for item in items:
            if isinstance(item, str):
                # A name-list helper already excluded sources a host owned, so
                # anything reaching here by name was created by this feature.
                names.append(item)
            elif (
                RegistrationOutcome is not None
                and isinstance(item, RegistrationOutcome)
            ):
                if item.state is RegistrationState.REGISTERED:
                    names.append(item.name)
                elif (
                    not created_only
                    and item.state is RegistrationState.ALREADY_EQUIVALENT
                ):
                    # Rode an incumbent: a real dependency, but not this
                    # feature's to remove — it claims ALONGSIDE the holder.
                    names.append(item.name)
        return names

    def _track_unowned_signal_sources(self, outcomes) -> None:
        """Record names for a registry that cannot hold claims."""
        owned = getattr(self, "_owned_signal_source_names", None)
        if owned is None:
            owned = []
            self._owned_signal_source_names = owned
        for name in self._signal_source_names(outcomes, created_only=True):
            if name not in owned:
                owned.append(name)

    def _drop_tracked_signal_sources(self, registry, names) -> None:
        """Unregister *names* this feature created, and stop tracking them.

        The whole of the name-tracking path's removal, in one place: teardown
        and declining a source do the same thing to it, and having them differ
        is how declining left a source registered AND untracked — dispatchable
        forever, and no longer removable by shutdown.

        Best-effort and idempotent: unregistering an already-absent source is a
        benign no-op, so repeated shutdowns are safe.
        """
        owned = getattr(self, "_owned_signal_source_names", None) or []
        removing = [name for name in owned if name in names]
        self._owned_signal_source_names = [n for n in owned if n not in removing]
        for name in removing:
            try:
                registry.unregister(name)
            except Exception as exc:  # noqa: BLE001 - best-effort teardown
                logger.warning(
                    "feature '%s': could not unregister signal source '%s': %s",
                    getattr(self, "name", type(self).__name__),
                    name,
                    exc,
                )

    def _disown_signal_sources(self, outcomes) -> None:
        """Hand back claims :meth:`_register_signal_sources` took.

        For a feature that registers a source and then finds it cannot use it.
        The claim is taken at registration now, so declining has to give it
        back — and giving back the LAST claim on a source removes it, which is
        the right answer: nothing needs a source its only holder refused.

        Reads the agent's registry, the same one
        :meth:`_register_signal_sources` claimed through — releasing from a
        different instance than the one holding the claim is the divergence
        that removing the override closed.
        """
        registry = getattr(getattr(self, "agent", None), "signal_registry", None)
        if registry is None:
            return
        names = self._signal_source_names(outcomes, created_only=False)
        if not self._registry_holds_claims(registry):
            # Only what this feature CREATED is removed — a ridden incumbent is
            # a peer's, and this path has no claims to express shared use. But
            # what it created IS removed: dropping only the bookkeeping left a
            # refused source dispatchable and beyond the reach of shutdown.
            self._drop_tracked_signal_sources(registry, names)
            return
        from kestrel_sovereign.signals import CLAIM_IMPERATIVE

        for name in names:
            try:
                registry.release(name, self, CLAIM_IMPERATIVE)
            except Exception as exc:  # noqa: BLE001 - best-effort
                logger.warning(
                    "feature '%s': could not release signal source '%s': %s",
                    getattr(self, "name", type(self).__name__),
                    name,
                    exc,
                )

    async def _unregister_owned_signal_sources(self) -> None:
        """Unregister the signal sources this feature registered (#2522 P2).

        Best-effort and idempotent: unregistering an already-absent source is a
        benign no-op, so repeated shutdowns are safe.
        """
        registry = getattr(getattr(self, "agent", None), "signal_registry", None)
        if registry is None:
            return
        if not self._registry_holds_claims(registry):
            # Registry without the ownership API: fall back to removing exactly
            # the names recorded for it.
            self._drop_tracked_signal_sources(
                registry, list(getattr(self, "_owned_signal_source_names", None) or ()),
            )
            return
        try:
            # ONLY the sources this feature registered itself. Its declared
            # contributions are released by the contribution runtime, which is a
            # different teardown that can fail on its own — and
            # `_unregister_feature_runtime` deliberately continues to here after
            # a rejected `deactivate()`. Releasing both roles together dropped a
            # still-active contribution's claim (#3053).
            from kestrel_sovereign.signals import CLAIM_IMPERATIVE

            registry.release_all(self, CLAIM_IMPERATIVE)
        except Exception as exc:  # noqa: BLE001 - best-effort teardown
            logger.warning(
                "feature '%s': could not release its signal sources: %s",
                getattr(self, "name", type(self).__name__),
                exc,
            )

    # ------------------------------------------------------------------
    # Wait-provider ownership (#2522, identity-aware stack in P3)
    #
    # Features register a ``Waitable`` provider (for example ``task:`` or a
    # workflow-owned kind) with the agent's WaitRegistry in
    # ``post_all_features_loaded``. The registry keeps a
    # per-kind ownership STACK, so a feature only needs to record the exact
    # provider it pushed; on ``shutdown()`` (runtime disable AND boot rollback)
    # it removes that provider from the stack by IDENTITY, and the registry lets
    # the nearest still-live predecessor become effective. This restores the
    # host provider a feature displaced — but only while the feature's own
    # provider is still current — and never a newer provider some other owner
    # installed after us, nor an already-removed (disabled) predecessor. The
    # feature no longer saves a "previous" snapshot: that snapshot could name a
    # provider a later teardown already removed, which is exactly how a
    # ``host → A → B`` chain used to resurrect a disabled A on ``disable B``.
    # ------------------------------------------------------------------
    def _register_wait_provider(self, registry, provider, *, replace: bool = True):
        """Register ``provider`` on ``registry`` and record it for teardown.

        The single call features use in ``post_all_features_loaded``. It records
        the exact provider this feature pushed so :meth:`shutdown` can remove it
        from the registry's per-kind stack by identity (#2522 P3). This is the
        wait-provider analogue of :meth:`_register_signal_sources`.
        """
        kind = getattr(provider, "kind", None)
        owned = getattr(self, "_owned_wait_providers", None)
        if owned is None:
            owned = []
            self._owned_wait_providers = owned
        if kind:
            for index, (owned_kind, owned_provider) in enumerate(owned):
                if owned_kind == kind:
                    # Re-registering this kind in one live cycle with a NEW
                    # provider object: drop our previous provider from the stack
                    # first so we don't leave a self-owned entry buried beneath
                    # the new one (the displaced host/other provider is kept —
                    # it lives further down the stack, untouched).
                    if owned_provider is not provider and hasattr(
                        registry, "deregister"
                    ):
                        registry.deregister(kind, owned_provider)
                    owned[index] = (kind, provider)
                    break
            else:
                owned.append((kind, provider))
        registry.register(provider, replace=replace)

    async def _unregister_owned_wait_providers(self) -> None:
        """Remove the wait providers this feature pushed (#2522 P3).

        For each kind this feature registered, remove its own provider from the
        registry's per-kind stack by identity. The registry then lets the
        nearest still-live predecessor become effective again — never a newer
        provider some other owner installed after us, and never a predecessor an
        earlier teardown already removed. Best-effort and idempotent: a provider
        already gone from the stack is a benign no-op, so repeated shutdowns are
        safe.
        """
        owned = getattr(self, "_owned_wait_providers", None)
        if not owned:
            return
        registry = getattr(getattr(self, "agent", None), "wait_registry", None)
        if registry is not None:
            for kind, provider in owned:
                try:
                    if hasattr(registry, "deregister"):
                        registry.deregister(kind, provider)
                    elif hasattr(registry, "restore_if_current"):
                        # Registry predating the stack API: identity-aware
                        # single-slot teardown still removes our provider.
                        registry.restore_if_current(kind, provider)
                    elif hasattr(registry, "unregister"):
                        # Oldest fallback: a plain unregister clears the slot.
                        registry.unregister(kind)
                except Exception as exc:  # noqa: BLE001 - best-effort teardown
                    logger.warning(
                        "feature '%s': could not remove wait provider "
                        "kind '%s': %s",
                        getattr(self, "name", type(self).__name__),
                        kind,
                        exc,
                    )
        self._owned_wait_providers = []

    # ------------------------------------------------------------------
    # Background-task ownership (#2522 P1)
    #
    # A feature that starts a long-lived agent-owned background task in
    # ``post_all_features_loaded`` (Peers' hourly expiry sweep) must be able to
    # cancel EXACTLY the tasks it started on shutdown / boot rollback / soft
    # disable. The agent's global ``_shutdown_background_tasks`` only reaps at
    # FULL agent shutdown, so without feature ownership a disabled feature's
    # loop keeps running against a torn-down feature.
    # ------------------------------------------------------------------
    def _track_owned_background_task(
        self, coro, *, name: str, _resident_owner: bool = False, admission=None,
    ) -> asyncio.Task:
        """Start an agent-owned background task AND record it for feature
        teardown (#2522 P1).

        Delegates to ``agent._track_background_task`` so the task still lives in
        the agent's global reap set (the full-shutdown safety net), but also
        records it here so :meth:`shutdown` cancels exactly this feature's tasks
        on runtime disable / boot rollback / soft disable. Returns the created
        ``asyncio.Task``. This is the background-task analogue of
        :meth:`_register_signal_sources` / :meth:`_register_wait_provider`.
        """
        agent = getattr(self, "agent", None)
        runtime_track = getattr(type(agent), "_track_runtime_task", None)
        track = (
            agent._track_runtime_task
            if _resident_owner and callable(runtime_track)
            else getattr(agent, "_track_background_task", None)
        )
        if not callable(track):
            # The agent owns background-task lifecycle; a feature can't safely
            # start an unreaped task. Fail loudly rather than leak the coroutine.
            coro.close()
            raise RuntimeError(
                f"feature '{getattr(self, 'name', type(self).__name__)}': agent "
                "has no _track_background_task; cannot own background task "
                f"'{name}'"
            )
        owned = getattr(self, "_owned_background_tasks", None)
        if owned is None:
            owned = []
            self._owned_background_tasks = owned
        options = {"admission": admission} if admission is not None else {}
        try:
            task = track(coro, name=name, **options)
        finally:
            if admission is not None and admission.task is not None:
                owned.append(admission.task)
        if admission is None:
            owned.append(task)
        # Self-clean on completion so repeated / unbounded spawners (Peers'
        # per-question supervisors, RestartCoordinator's per-restart ack) don't
        # accumulate finished-task refs here — the mirror of the agent's global
        # set auto-discard. ``_owned`` binds THIS list, so a late callback firing
        # after :meth:`_cancel_owned_background_tasks` rebinds the attribute is a
        # harmless no-op rather than touching the fresh list (#2522 P1/P2).
        def completed(finished, _owned=owned):
            from kestrel_sovereign._async_ownership import owned_task_error
            self._remember_background_control(owned_task_error(finished))
            if finished in _owned:
                _owned.remove(finished)
        task.add_done_callback(completed)
        return task

    def _remember_background_control(self, error: BaseException | None) -> None:
        from kestrel_sovereign.execution_custody import execution_cleanup_debts
        if error is None or not (is_execution_control_error(error) or execution_cleanup_debts(error)):
            return
        from kestrel_sovereign.execution_custody import execution_terminal_error
        self._owned_background_control = execution_terminal_error(
            vars(self).get("_owned_background_control"), error,
        )

    def _track_owned_runtime_task(self, coro, *, name: str) -> asyncio.Task:
        """Own an explicit resident service through READY and feature teardown.

        Only first-party lifecycle publication uses this handoff. Ordinary
        effect children continue using `_track_owned_background_task` and keep
        every caller admission. Core's resident tracker validates creation and
        carries the same irreversible runtime generation, never a replacement.
        Legacy standalone agents retain their existing background-task scope.
        """
        return self._track_owned_background_task(
            coro, name=name, _resident_owner=True,
        )

    async def _cancel_owned_background_tasks(self) -> None:
        """Cancel exactly the background tasks this feature started (#2522 P1).

        Best-effort and idempotent: a task already finished / cancelled is a
        benign no-op, so repeated shutdowns are safe. Only tasks this feature
        started via :meth:`_track_owned_background_task` are cancelled — never a
        host's or another feature's. The agent's ``done_callback`` drops the
        cancelled task from its global set, so this does not leave a dangling
        reference there.
        """
        owned = getattr(self, "_owned_background_tasks", ()) or ()
        current = asyncio.current_task()
        from kestrel_sovereign._async_ownership import owned_task_join_ancestors
        reentrant = owned_task_join_ancestors(current) | {current}
        tasks = tuple(task for task in owned if task not in reentrant)
        pending = [task for task in tasks if not task.done()]
        for task in pending:
            task.cancel()
        from kestrel_sovereign._async_ownership import (
            await_owned_task,
        )
        from kestrel_sovereign.execution_custody import execution_terminal_error
        cancellations, observations = [], []
        joined = []
        for task in tasks:
            if task is current or task in owned_task_join_ancestors(current):
                continue
            outcome = await await_owned_task(task)
            self._remember_background_control(outcome.error)
            if is_execution_control_error(outcome.error):
                observations.append(outcome.error)
            joined.append(task)
            if outcome.cancellation is not None:
                cancellations.append(outcome.cancellation)
        # Reentrant shutdown can originate in one of these actual Tasks. It
        # cannot cancel/join itself or its actual waiting callers. Keep their
        # ORIGINAL list/root so existing
        # completion callback removes it only when it physically finishes; do
        # not publish a fresh list that strands that callback's ownership.
        if isinstance(owned, list):
            for task in joined:
                if task in owned:
                    owned.remove(task)
        terminal = execution_terminal_error(
            vars(self).get("_owned_background_control"), *observations, *cancellations,
            retain_originals=True, isolate_control_originals=True,
        )
        if terminal is not None:
            raise terminal

    # ------------------------------------------------------------------
    # Sleep-hook ownership (#2522 P1)
    #
    # A feature that appends a ``*SleepHook`` to ``agent.sleep_hooks`` in
    # ``post_all_features_loaded`` (Memory's ReflectionSleepHook) must remove
    # exactly its own hook on shutdown / boot rollback / soft disable — never
    # another feature's or a host's. Ownership is tracked by object IDENTITY.
    # ------------------------------------------------------------------
    def _register_sleep_hook(self, agent, hook) -> None:
        """Append ``hook`` to ``agent.sleep_hooks`` and record it for teardown.

        Records the exact instance so :meth:`shutdown` removes ONLY this
        feature's hook (by identity) on runtime disable / boot rollback / soft
        disable. Idempotent per instance: re-registering the same hook object
        neither double-appends to ``agent.sleep_hooks`` nor double-tracks it.
        """
        hooks = getattr(agent, "sleep_hooks", None)
        if hooks is None:
            hooks = []
            agent.sleep_hooks = hooks
        owned = getattr(self, "_owned_sleep_hooks", None)
        if owned is None:
            owned = []
            self._owned_sleep_hooks = owned
        if not any(existing is hook for existing in hooks):
            hooks.append(hook)
        if not any(existing is hook for existing in owned):
            owned.append(hook)

    async def _unregister_owned_sleep_hooks(self) -> None:
        """Remove exactly the sleep hooks this feature registered (#2522 P1).

        Removes by object identity so a hook another feature/host appended is
        never touched. Best-effort and idempotent: a hook already gone is a
        benign no-op, so repeated shutdowns are safe.
        """
        owned = getattr(self, "_owned_sleep_hooks", None)
        if not owned:
            return
        hooks = getattr(getattr(self, "agent", None), "sleep_hooks", None)
        if isinstance(hooks, list):
            for hook in owned:
                for index in range(len(hooks) - 1, -1, -1):
                    if hooks[index] is hook:
                        del hooks[index]
        self._owned_sleep_hooks = []

    async def on_enable(self):
        """Called when feature is enabled.

        Register hooks, start background tasks. Hooks returned by
        ``get_hooks()`` are auto-registered before this method is called,
        so only use this for additional setup beyond hook registration.
        """
        pass

    async def on_disable(self):
        """Called when feature is disabled.

        Unregister hooks, stop background tasks. Hooks returned by
        ``get_hooks()`` are auto-unregistered after this method is called,
        so only use this for additional teardown beyond hook unregistration.
        """
        pass

    async def on_remove(self):
        """Called before feature package is uninstalled. Clean up stored data."""
        pass

    def get_hooks(self) -> List["Hook"]:
        """Return hooks this feature wants registered.

        Hooks are auto-registered with the agent's HooksManager when the
        feature is enabled, and auto-unregistered when disabled. Features
        that need hooks should override this instead of manually calling
        ``hooks_manager.register()``.

        Returns:
            List of Hook instances to register.
        """
        return []

    def get_router(self):
        """Return a FastAPI APIRouter to mount, or None.

        Features that expose HTTP endpoints can override this to return
        an APIRouter instance. The agent will include the router in the
        FastAPI app after all features are loaded.

        Returns:
            Optional APIRouter instance, or None.
        """
        return None

    def get_ui_contributions(self) -> Optional["UIContributions"]:
        """Static assets + entry modules this feature contributes to the web UI.

        Returns a ``UIContributions`` descriptor or ``None``. Mirrors
        ``get_router()``: the server discovers it after all features load,
        mounts any declared ``static_dir`` at ``/features/{name}/static/``, and
        merges the manifest into ``GET /api/ui/contributions`` (enabled-only).
        The frontend boot loader dynamically ``import()``s the declared modules
        in order; each module registers its slot contributions via
        ``UI.register(...)``.

        Returns:
            Optional ``UIContributions``, or None.
        """
        return None

    @property
    def promote_tools_on_startup(self) -> bool:
        """Whether this feature's individual tools should be direct at startup.

        Most features start as a single dispatcher tool and promote their
        individual tools after first use. Features with meta-orchestration or
        agent-management tools can opt in here so startup remains generic.
        """
        return False

    async def post_all_features_loaded(self, agent):
        """Called after ALL features are discovered and initialized.

        Use this for cross-feature wiring that depends on other features
        being available. The ``agent.features`` dict is fully populated
        when this method is called.

        Args:
            agent: The KestrelAgent instance with all features loaded.
        """
        pass

    @property
    def config_schema(self) -> Optional[Dict]:
        """JSON Schema for feature configuration.

        UI can render a form from this schema. Return None if the feature
        has no user-configurable settings.
        """
        return None

    async def get_config(self) -> Dict:
        """Return the feature's current configuration."""
        return {}

    async def set_config(self, config: Dict) -> None:
        """Update the feature's configuration.

        Args:
            config: New configuration values (validated against config_schema).
        """
        pass

    # ------------------------------------------------------------------
    # Config persistence helpers
    # ------------------------------------------------------------------

    def _config_node_id(self) -> str:
        """Return the graph node ID used to persist this feature's config."""
        return f"feature_config:{self.name}"

    async def load_persisted_config(
        self, *, raise_on_error: bool = False
    ) -> Optional[Dict]:
        """Load persisted config from agent storage (graph store).

        Returns the stored config dict, or None if nothing is persisted.  The
        default remains best-effort for existing feature implementations;
        callers that must not confuse a failed durable read with an absent
        config can request the original storage exception.
        """
        storage = getattr(self.agent, "storage", None)
        if storage is None:
            return None
        # The graph-store contract is asynchronous. A non-async ``get_node``
        # surface is not a configured graph store, so retain the historical
        # absent-storage result rather than treating it as a durable read.
        get_node = getattr(storage, "get_node", None)
        if not inspect.iscoroutinefunction(get_node):
            return None
        try:
            node = await get_node(self._config_node_id())
            if node is not None:
                config = node.properties.get("config")
                if isinstance(config, str):
                    config = json.loads(config)
                # Restore disabled_skills from persisted config
                disabled = config.get("disabled_skills") if config else None
                if isinstance(disabled, list):
                    self.disabled_skills = set(disabled)
                return config
        except Exception as error:
            if is_execution_control_error(error) or raise_on_error:
                raise
            logger.warning("Failed to load persisted config for %s", self.name)
        return None

    async def persist_config(self, config: Dict) -> None:
        """Save config to agent storage (graph store).

        Stores the config as a graph node so it survives restarts.
        """
        storage = getattr(self.agent, "storage", None)
        if storage is None:
            logger.debug(f"No storage available to persist config for {self.name}")
            return
        # Privacy boundary (#2672): the feature ``config`` is an arbitrary,
        # operator-influenced settings dict (it can hold API keys and free-form
        # values), so it is gated at its single source of truth rather than by
        # blanket-trusting a ``feature_config`` node type. Persisting config is
        # purely a survive-restarts cache; a volatile privacy mode's contract is
        # "don't persist", and the feature still boots and re-derives its config
        # from kestrel.toml, so skip the durable write entirely while volatile.
        allows = getattr(storage, "allows_persistent_writes", None)
        if callable(allows):
            try:
                permitted = bool(allows())
            except Exception as error:  # noqa: BLE001 - ordinary policy failure denies
                if is_execution_control_error(error):
                    raise
                permitted = False
            if not permitted:
                logger.debug(
                    "Skipping durable config persist for %s — persistent writes "
                    "are disabled in the current privacy mode (#2672)",
                    self.name,
                )
                return
        try:
            from kestrel_sovereign.storage.async_graph_store import GraphNode
            node = GraphNode(
                node_id=self._config_node_id(),
                node_type=self._CONFIG_NODE_TYPE,
                label=f"{self.name} config",
                properties={"config": config},
            )
            await storage.add_node(node)
        except Exception as e:
            if is_execution_control_error(e):
                raise
            logger.warning(f"Failed to persist config for {self.name}: {e}")

    # =========================================================================
    # Feature-as-Subagent Interface (A2A Pattern)
    # =========================================================================

    @property
    def tool_name(self) -> str:
        """
        Name used when this feature is called as a tool by the orchestrator.
        Converts class name to snake_case (e.g., ModelAgent -> model_agent).
        """
        # Convert CamelCase to snake_case
        name = self.name
        # Insert underscore before uppercase letters and lowercase everything
        import re
        snake = re.sub(r'(?<!^)(?=[A-Z])', '_', name).lower()
        return snake

    @property
    @abstractmethod
    def tool_description(self) -> str:
        """
        Description of what this feature/subagent can do.
        This is shown to the orchestrator LLM when selecting which feature to call.

        Example:
            "Manage LLM models - list available models, change active model, pull new models"
        """
        pass

    # =========================================================================
    # A2A Protocol Implementation
    # =========================================================================

    async def handle_task(
        self, task: Task, *, arguments: dict[str, Any] | None = None
    ) -> Task:
        """Execute an explicit skill using native A2A task and artifact values.

        The SDK Feature contributes skills from ToolSchema. The host owns its
        signed Agent Card; features do not publish cards or wire identities.
        """
        host = self.agent
        if not isinstance(task, Task):
            raise TypeError("Feature task handling requires an official A2A Task")
        metadata = MessageToDict(task.metadata)
        skill_name = metadata.get("skill")
        args = metadata.get("args", {}) if arguments is None else arguments
        if not isinstance(skill_name, str) or not skill_name:
            task.status.CopyFrom(
                TaskStatus(
                    state=TaskState.TASK_STATE_REJECTED,
                    message=new_text_message(
                        "An explicit skill is required",
                        task_id=task.id,
                        context_id=task.context_id,
                    ),
                )
            )
            return task
        selected = self._get_tool_by_name(skill_name)
        if selected is None or not isinstance(args, dict):
            task.status.CopyFrom(
                TaskStatus(
                    state=TaskState.TASK_STATE_REJECTED,
                    message=new_text_message(
                        f"Unknown skill or invalid arguments: {skill_name}",
                        task_id=task.id,
                        context_id=task.context_id,
                    ),
                )
            )
            return task
        from kestrel_sovereign.agent.direct_tool_arguments import normalize_direct_tool_arguments

        args, argument_error = normalize_direct_tool_arguments(skill_name, selected, args)
        if argument_error is not None:
            task.status.CopyFrom(TaskStatus(
                state=TaskState.TASK_STATE_REJECTED,
                message=new_text_message(argument_error, task_id=task.id, context_id=task.context_id),
            ))
            return task
        from kestrel_sovereign.tools.effect_journal import (
            execute_tool_effect, require_persistent_tool_effects,
            record_tool_effect_completion_failure,
        )
        require_persistent_tool_effects(host)

        from kestrel_sovereign.agent.tool_registry import (
            _ToolExecution, _capture_tool_feature_registration,
        )

        require_original_feature_registration = _capture_tool_feature_registration(host, selected, self)
        execution = _ToolExecution()
        dispatch_id = uuid4().hex

        async def execute_registered():
            execution.started = True
            result = await selected.execute(**args)
            execution.returned = True
            return result

        task.status.CopyFrom(TaskStatus(state=TaskState.TASK_STATE_WORKING))
        from kestrel_sovereign.a2a.lifecycle import mark_outcome_unknown

        # A skill that may already have acted marks its task outcome_unknown,
        # so its caller never runs it again (#3946). A boundary that returns
        # such an error as a plain result reports it here instead
        # (``report_flattened_outcome_unknown``). What was observed decides
        # the flag, never the task's state: a workflow with one uncertain step
        # and one that succeeded completes with a partial result.
        flattened: list[ResourceOutcomeUnknown] = []
        # The capture of a skill whose execution runs this one as a task, if
        # any. Whatever that skill makes of this task, its own execution
        # observed what this one did, so it may not run again either.
        enclosing = _flattened_outcome_unknown.get()

        def settle_outcome(raised: BaseException | None = None) -> None:
            observed = [*flattened, *observed_outcome_unknown(raised)]
            if is_tool_execution_terminal_error(raised) and not any(value is raised for value in observed):
                observed.append(raised)
            if not observed:
                return
            mark_outcome_unknown(task)
            if enclosing is not None:
                enclosing.extend(observed)

        try:
            exec_start = time.time()
            # Bound until the result is settled, not only while the skill
            # runs: a deferred result's POST_TOOL_USE hooks run after the
            # skill returns, and a skill they run as a task is part of this
            # task's execution like one the skill ran itself.
            with _bind_flattened_outcome_unknown(flattened):
                result = await execute_tool_effect(host,
                    registration=[type(self).__name__, skill_name], arguments=args,
                    validate_registration=require_original_feature_registration,
                    execute=execute_registered)
                if isinstance(result, DeferredToolResult):
                    # An A2A task has no chat, so its publication is headless.
                    # The artifact carries only the completed public result.
                    from kestrel_sovereign.agent.orchestrator_engine import (
                        HEADLESS_PUBLICATION,
                    )

                    result = await _complete_feature_deferred_result(
                        self, result, host=host, tool_name=skill_name, tool_input=args,
                        session_id="", exec_start=exec_start,
                        adapter=f"a2a:{type(self).__name__}.{skill_name}",
                        destination=HEADLESS_PUBLICATION,
                        execution_witness=execution, dispatch_id=dispatch_id,
                    )
                result = _serialize_tool_result(result)
                # Inline standard JSON preserves integer types and identifiers
                # beyond binary64 precision. Encoding must succeed before the
                # task may claim completion after its tool effect.
                from kestrel_sovereign.a2a.media import encode_inline_json

                payload = encode_inline_json(result)
                artifact = new_raw_artifact(
                    f"{skill_name}_result", payload, media_type="application/json"
                )
                task.artifacts.append(artifact)
                failed = (
                    isinstance(result, dict) and (
                        result.get("success") is False
                        or (is_flat_toolresult_envelope(result) and result["status"] == ToolResultStatus.ERROR)
                    )
                )
                task.status.CopyFrom(
                    TaskStatus(
                        state=TaskState.TASK_STATE_FAILED
                        if failed
                        else TaskState.TASK_STATE_COMPLETED,
                        message=new_text_message(
                            str(result.get("error") or "Tool reported failure without error details") if failed else f"Completed {skill_name}",
                            task_id=task.id,
                            context_id=task.context_id,
                        ),
                    )
                )
                settle_outcome()
                return task

        except BaseException as error:
            if execution.returned:
                error = record_tool_effect_completion_failure(host, error)
            if not issubclass(type(error), Exception) or is_execution_control_error(error):
                raise error
            logger.error(
                "Feature %s task handling failed for %s: %s\n%s",
                self.name, skill_name, exception_log_summary(error),
                exception_frames(error),
            )
            task.status.CopyFrom(
                TaskStatus(
                    state=TaskState.TASK_STATE_FAILED,
                    message=new_text_message(
                        str(error), task_id=task.id, context_id=task.context_id
                    ),
                )
            )
            settle_outcome(error)
            return task
    def _get_tool_by_name(self, name: str) -> Optional[AgentTool]:
        """Get a tool by its name."""
        for tool in self.get_tools():
            if tool.name == name:
                return tool
        return None

    def to_orchestrator_tool(self) -> Dict[str, Any]:
        """
        Convert this feature to an orchestrator-level tool definition.

        The orchestrator sees features as high-level tools, not individual
        tool methods. Each feature gets a 'task' parameter describing what
        the orchestrator wants it to do.

        Returns:
            OpenAI function calling format tool definition
        """
        return {
            "type": "function",
            "function": {
                "name": self.tool_name,
                "description": self.tool_description,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "task": {
                            "type": "string",
                            "description": "What you want this agent to do"
                        },
                        "context": {
                            "type": "string",
                            "description": "Optional additional context from the conversation"
                        }
                    },
                    "required": ["task"]
                }
            }
        }

    def _turn_session_id(self) -> Optional[str]:
        """The chat session of the turn this feature call is running for.

        Feature work is dispatched from inside a turn but is not handed the
        turn's session, so anything that must name it — a wake routed back to
        the originating window, the Timeline band an ``llm.*`` span belongs to
        (#2940) — has to ask the agent. Goes through the turn lifecycle's
        :meth:`~kestrel_sovereign.agent.turn_lifecycle.TurnLifecycleMixin.get_turn_bound_session_id`
        rather than reading ``agent._active_session_id`` directly: that
        attribute is agent-global, so unattended work (a cron tick, a task
        detached from a turn that has since exited) would otherwise read
        whichever *concurrent* chat turn happens to be in flight. The lifecycle
        pairs it with the task-local turn id and answers None unless the caller
        owns the live turn.

        None outside a turn, for a session-less turn, and for any agent double
        that does not implement the accessor — all of which mean "no chat
        window", which callers treat as system-initiated.

        A session is returned exactly as the lifecycle reports it, never
        stripped: it is the key the turn's conversation rows are filed under,
        and a trimmed copy would name a session no row belongs to (#3875).
        """
        agent = getattr(self, "agent", None)
        if agent is None:
            return None
        resolve = getattr(agent, "get_turn_bound_session_id", None)
        if not callable(resolve):
            # Compatibility for older agents while the public SDK-facing
            # lifecycle accessor rolls out.
            resolve = getattr(agent, "_get_turn_bound_session_id", None)
        if not callable(resolve):
            return None
        try:
            session_id = resolve()
        except Exception:  # pragma: no cover - defensive; stub agents
            return None
        if isinstance(session_id, str) and session_id.strip():
            return session_id
        return None

    def _owns_live_turn(self) -> bool:
        """True when this feature call is running inside the agent's live turn.

        Use this — not ``_turn_session_id()`` truthiness — for any guard that
        asks "is this agent-authored, in-turn work?". ``_turn_session_id()``
        answers None for a live turn that simply has no chat session, which is
        indistinguishable from a caller with no turn at all; a guard built on
        it refuses legitimate session-less turns and is the reason #3112's
        first in-turn check was wrong.

        False for an agent that does not implement the accessor. That is
        deliberately the SAFE direction for a refusal guard: an agent double
        we cannot interrogate is treated as not-in-turn rather than waved
        through.
        """
        agent = getattr(self, "agent", None)
        if agent is None:
            return False
        resolve = getattr(agent, "owns_live_turn", None)
        if not callable(resolve):
            return False
        try:
            return bool(resolve())
        except Exception:  # pragma: no cover - defensive; stub agents
            return False

    async def execute_as_subagent(
        self,
        task: str,
        context: Optional[str] = None,
        max_iterations: Optional[int] = None,
        denied_tools: Optional[set] = None,
        model_override: Optional[str] = None,
        *,
        _validate_registration: Optional[Callable[[], None]] = None,
        _dispatch_execution: Optional[Any] = None,
        _dispatch_host: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """
        Execute this feature as a subagent with its own LLM context.

        This is the A2A (Agent-to-Agent) pattern. When the orchestrator calls
        a feature as a tool, the feature:
        1. Gets its own system prompt (feature-specific)
        2. Receives the task from the orchestrator
        3. Has access to ITS OWN tools only (minus any denied by security)
        4. Makes its own LLM call(s) to decide what to do
        5. Returns results to the orchestrator

        Args:
            task: What the orchestrator wants this feature to do
            context: Optional conversation context from the orchestrator
            denied_tools: Tool names denied by security policy (stripped from palette)
            model_override: The route/model the orchestrator resolved for THIS
                turn (``vendor:route/model``). Threaded in so the subagent's own
                reasoning call targets the exact route the main turn used, instead
                of falling back to default route_priority resolution — which set
                ``provider=unknown`` and rejected valid model+route combinations
                on the subagent path (#2352). ``None`` preserves the legacy
                default-resolution behaviour for callers that don't have a
                resolved model (e.g. some external transports).

        Returns:
            Dict with success status and result. When any tool in the subagent
            run produced first-class typed parts (#2641) — via ``emit_part`` or
            an envelope-carried ``parts`` field — they are returned under a
            ``parts`` key so the orchestrator's dispatch site can re-emit them
            into the parent turn's collector. Callers that don't handle parts
            can ignore the key.
        """
        host = _dispatch_host if _dispatch_host is not None else self.agent
        # Subagent-local buffer for typed parts (#2641). Tools executed inside
        # this subagent — via the post-LLM loop OR the codex inline executor,
        # which runs on a reader-spawned task with a frozen context — deposit
        # their parts here, and the envelope carries them back to the
        # dispatching orchestrator by contract instead of ContextVar
        # happenstance.
        subagent_parts: List[dict] = []
        # This invocation's own record of the child dispatches it makes, which
        # decides whether a failure of the run is an uncertain effect (#4036).
        dispatch_journal = _SubagentDispatchJournal()
        if _validate_registration is not None:
            _validate_registration()
        try:
            # The canonical runtime toolset for this invocation: the feature's
            # own tools minus anything security denied, plus the framework's
            # lent context-retrieval tools. The advertised schemas, the prompt
            # and the loop's executable map all derive from THIS list.
            available_tools = self._compose_subagent_runtime_tools(denied_tools)
            if denied_tools:
                logger.info(
                    f"Feature {self.name}: stripped {len(denied_tools)} denied tools, "
                    f"{len(available_tools)} remaining"
                )

            # If ALL tools are denied, return immediately with denial
            if not available_tools and denied_tools:
                denied_list = ", ".join(sorted(denied_tools))
                return {
                    "success": False,
                    "error": f"All tools in {self.name} are blocked by security policy (denied: {denied_list}). "
                             f"The requested operation cannot be performed.",
                }

            feature_tools = [
                tool.schema.to_openai_format()
                for tool in available_tools
            ]
            logger.debug(f"Feature {self.name} has {len(feature_tools)} tools available")

            # Core's prompt receives the canonical runtime toolset. Existing
            # external features may still override the old no-argument
            # signature. A policy-filtered feature cannot trust ANY override
            # or tool_description to avoid mentioning the denied capability;
            # use the canonical prompt with only the executable palette.
            filtered_feature_tools = bool(denied_tools) and any(
                tool.name in denied_tools for tool in self.get_tools()
            )
            if filtered_feature_tools:
                system_prompt = Feature._get_subagent_prompt(
                    self,
                    available_tools,
                    capability_description="Only the available tools listed below",
                )
            else:
                system_prompt = _invoke_subagent_prompt(
                    self._get_subagent_prompt, available_tools
                )

            # Build user prompt with task and context
            user_prompt = f"Task: {task}"
            if context:
                user_prompt += f"\n\nConversation context: {context}"

            logger.info(
                "Feature %s executing subagent task: %s",
                self.name, content_log_summary(str(task)),
            )

            # ``llm_service.generate`` accepts ``tool_executor`` and
            # delegates to ``get_response`` which calls
            # ``messages_for(adapter)`` per-provider so the message
            # shape gets translated to each route's native format
            # (Gemini's ``parts`` + ``_system`` vs OpenAI's
            # ``role``/``content``). Using ``generate_with_messages``
            # with a hand-built OpenAI-style list would bypass that
            # translation and break Gemini/Vertex routes — codex
            # round 3 P2 on #1461 follow-up.
            # The subagent reasons on behalf of the turn that dispatched it, so
            # every LLM call it makes — this one AND the continuation/repair
            # turns the tool loop drives — joins that turn's session band
            # (#2940), and so does every tool hook it fires, on both doors
            # (#3612). Resolved once here: ``_turn_session_id`` answers from the
            # turn lifecycle, and a multi-step subagent can outlive the turn
            # binding, so re-resolving deeper in the loop would let a long run
            # start stamping None halfway through and split the band anyway.
            turn_session_id = self._turn_session_id()
            # The dispatch that delegated to this subagent, which every tool
            # call it makes is recorded under as its parent (#3778). Resolved
            # once for the same reason as the session.
            from kestrel_sovereign.agent.tool_allowlist import (
                enclosing_dispatch_ledger_id,
            )
            parent_dispatch_id = enclosing_dispatch_ledger_id(host)
            tool_executor = (
                self._make_feature_inline_tool_executor(
                    parts_sink=subagent_parts,
                    runtime_tools=available_tools,
                    session_id=turn_session_id,
                    parent_dispatch_id=parent_dispatch_id,
                    _validate_registration=_validate_registration,
                    _dispatch_execution=_dispatch_execution,
                    _dispatch_journal=dispatch_journal,
                    _dispatch_host=host,
                )
                if feature_tools else None
            )
            # A dispatch that starts after its turn was stopped sends nothing.
            stopped = stopped_before_dispatch(self, host)
            if stopped is not None:
                return stopped
            # Stop cancels each model request this subagent makes while it is
            # in flight (#4842); see ``_subagent_measured_send``.
            from kestrel_sovereign.agent.request_lifecycle import current_turn_cancel_token

            stop_requested = current_turn_cancel_token(host)
            # The first request is gated like every later one (#4068): its
            # system prompt travels beside the user prompt, and the only model
            # known before a response is ``model_override``.
            first_tools = feature_tools if feature_tools else None
            first_check = self._subagent_gate_send(
                [{"role": "user", "content": user_prompt}],
                model_override,
                first_tools,
                system=system_prompt,
                route=None,
                _dispatch_host=host,
            )
            require_execution_work(host)
            try:
                response = await self._subagent_measured_send(
                    first_check,
                    lambda: host.llm_service.generate(
                        system_prompt=system_prompt,
                        user_prompt=user_prompt,
                        tools=first_tools,
                        tool_executor=tool_executor,
                        model_override=model_override,
                        # Safe as the plain parameter here, unlike on the continuation
                        # calls below: ``generate`` never forwards ``session_id`` to an
                        # adapter (it feeds only the invocation context and the span),
                        # so it carries no provider-continuation meaning to collide with.
                        session_id=turn_session_id,
                        # The response that carries the provider's input count, so
                        # a text-only request feeds the token bound too (#4068).
                        return_response=True,
                        cancel_token=stop_requested,
                    ),
                    stop_requested=stop_requested,
                    tool_executor=tool_executor,
                    _dispatch_host=host,
                )
            except _SubagentRequestStopped as stopped_request:
                # No response exists. The loop returns a text response as it
                # is, and a Stopped text is returned below as a failure.
                response = self._subagent_stopped_result(stopped_request.calls)
            if first_tools is None:
                from kestrel_sdk.llm import LLMResponse

                if isinstance(response, LLMResponse):
                    # What ``generate`` returns for a text-only call without
                    # ``return_response``.
                    response = response.content or ""
            require_execution_work(host)

            # Log what we got back
            if hasattr(response, 'tool_calls') and response.tool_calls:
                tool_names = [tc.name for tc in response.tool_calls]
                logger.info(f"Feature {self.name} LLM called tools: {tool_names}")
            else:
                logger.debug(
                    "Feature %s LLM returned text (no tool calls): %s",
                    self.name,
                    content_log_summary(str(response)) if response else "None",
                )

            # Handle tool calls within this feature's context. Thread
            # ``tool_executor`` through so every nested generate_with_
            # messages call (continuation, repair) on the codex-routed
            # path has the executor it needs to satisfy inline tool
            # calls (codex round 1 P2 on #1461 follow-up).
            result = await self._handle_feature_tool_calls(
                response,
                feature_tools,
                system_prompt,
                max_iterations=max_iterations,
                user_prompt=user_prompt,
                tool_executor=tool_executor,
                model_override=model_override,
                parts_sink=subagent_parts,
                session_id=turn_session_id,
                runtime_tools=available_tools,
                parent_dispatch_id=parent_dispatch_id,
                _validate_registration=_validate_registration,
                _dispatch_execution=_dispatch_execution,
                _dispatch_journal=dispatch_journal,
                _dispatch_host=host,
            )

            logger.info(
                "[SUBAGENT-RESULT] Feature %s returning to orchestrator: %s",
                self.name,
                content_log_summary(str(result)) if result else "None",
            )

            # A run its turn's Stop ended is a failure, wherever the loop saw
            # the Stop, as a dispatch stopped before it started is (#4842).
            envelope: Dict[str, Any] = (
                _stopped_dispatch_result(result)
                if isinstance(result, _SubagentStoppedText)
                else {"success": True, "result": result}
            )
            if subagent_parts:
                envelope["parts"] = subagent_parts
            require_execution_work(host)
            return envelope

        except ExecutionAuthorityError:
            raise
        except Exception as e:
            if is_tool_execution_terminal_error(e) or issubclass(type(e), ResourceError):
                raise
            # An uncertain effect only where uncertainty was observed (#4036):
            # an unknown outcome in the cause graph (raised above), commit or
            # cleanup debt, or a child dispatch without a confirmed outcome.
            # Anything else, such as a refusal, a rejected request or the
            # budget refusal from the subagent's own model call after every
            # child was confirmed, is a known failure the parent model sees.
            from kestrel_sovereign.tools.effect_journal import (
                requires_tool_effect_reconciliation,
            )
            if requires_tool_effect_reconciliation(e) or not dispatch_journal.all_confirmed():
                from kestrel_sovereign.tools.execution_outcome import TOOL_OUTCOME_UNCONFIRMED
                raise ResourceOutcomeUnknown(TOOL_OUTCOME_UNCONFIRMED) from e
            logger.error(
                "Feature %s subagent execution failed: %s",
                self.name, exception_log_summary(e),
            )
            report_flattened_outcome_unknown(e)
            err_envelope: Dict[str, Any] = {"success": False, "error": str(e)}
            # Parts emitted before the failure (e.g. a *_pending card) still
            # travel — matching the direct path, where emit_part delivers
            # immediately regardless of how the tool call ends.
            if subagent_parts:
                err_envelope["parts"] = subagent_parts
            return err_envelope

    def _make_feature_inline_tool_executor(
        self,
        parts_sink: Optional[List[dict]] = None,
        runtime_tools: Optional[List[Any]] = None,
        session_id: Optional[str] = None,
        parent_dispatch_id: Optional[str] = None,
        _validate_registration: Optional[Callable[[], None]] = None,
        _dispatch_execution: Optional[Any] = None,
        _dispatch_journal: Optional[_SubagentDispatchJournal] = None,
        _dispatch_host: Optional[Any] = None,
    ):
        """Build an inline ``(name, args) -> result_dict`` async callable
        bound to this invocation's runtime tool palette, gated by the same
        ``PRE_TOOL_USE`` / ``POST_TOOL_USE`` hooks the non-inline
        ``_handle_feature_tool_calls`` path enforces.

        ``runtime_tools`` is the same list the non-inline loop executes
        against. Both paths must resolve a name identically: this one was
        rebuilding the map from an unfiltered ``self.get_tools()``, so the
        two doors to the same tool palette disagreed about which tools
        security had denied.

        ``session_id`` is the dispatching turn's session, resolved once by
        ``execute_as_subagent`` and handed to the tool hooks (#3612) — the
        same value the non-inline loop passes, so both doors file a tool
        call under the same turn. ``parent_dispatch_id`` is likewise the one
        the non-inline loop passes: both doors record a call under the
        dispatch that delegated to the subagent (#3778).

        ``parts_sink`` (#2641) is the subagent-local typed-parts buffer:
        threaded into ``_execute_subagent_tool`` so parts emitted by inline
        tool calls — which the codex app-server dispatches on reader-spawned
        tasks whose frozen context has NO turn collector — land on the sink
        and ride the subagent's result envelope instead of being dropped.
        This is the subagent-path equivalent of the parent-turn
        ``bind_part_collector`` fix in
        ``OrchestratorEngineMixin._make_inline_tool_executor``.

        Required by adapters that execute tool calls INSIDE the LLM
        turn and block until the result arrives — the codex app-server
        (openai:plan, gpt-5.5) is the live case today. Without an
        executor, codex-routed subagent LLM calls fail at the provider
        layer with "requires a tool_executor callback when tools are
        provided", which is what hid Emma's memory_feature failures
        until the observability fix (#1461) made the error visible.

        Scoped to this feature's tools rather than the agent's global
        palette — a subagent shouldn't be able to reach for tools
        outside its own feature mid-turn. A name not in this feature's
        palette returns a structured error envelope; a PRE_TOOL_USE
        deny returns the same PERMISSION DENIED envelope the
        non-inline path produces (codex round 1 P1 on #1461 follow-up
        — without this, hook-gated policies were bypassed by the
        inline-execution path).

        NESTED cross-task bindings (#2672 review P1 follow-up, #2928, #3114).
        This executor is BUILT while ``execute_as_subagent`` runs either on the
        turn's own task tree or on the PARENT inline executor's reader task,
        inside that executor's re-presented turn scope. The codex app-server
        dispatches THIS subagent's OWN inline tools on a SEPARATE,
        freshly-spawned reader task that inherits none of it — so without
        re-presentation a nested durable-identity write would re-acquire the
        transition lock from a token-less foreign task and DEADLOCK against the
        turn that holds it, a nested ``request_restart`` could not name the
        originating window, and ``turn_id`` / the causation chain / the
        dispatching signal would read empty. Capture the whole declared turn
        scope here (``kestrel_sovereign.turn_scope``) and re-present it around
        the subagent tool call — the same seam
        ``OrchestratorEngineMixin._make_inline_tool_executor`` installs for the
        parent turn. Authority-bearing values keep their own rules: an executor
        built outside a live turn captures an explicit unbound value, so it
        grants nothing to unrelated background work.
        """
        host = _dispatch_host if _dispatch_host is not None else self.agent
        turn_scope = capture_turn_scope(host)
        from kestrel_sovereign.agent.request_lifecycle import current_turn_cancel_token

        stop_requested = current_turn_cancel_token(host)
        # Each call this executor answered, in the ``{"name", "result"}``
        # shape of a route's ``executed_tool_calls``. When Stop cancels a
        # provider turn, no response reports the calls it ran; the Stopped
        # result lists them from here (``_subagent_measured_send``, #4842).
        answered: List[Dict[str, Any]] = []

        async def _exec(name: str, args: Dict[str, Any]):
            with turn_scope.bind():
                require_execution_work(host)
                # Stop cancels the provider turn that calls this (#4842), but
                # not at once: each call it asks for after the Stop is refused
                # unrun (#4821).
                if stop_requested is not None and stop_requested():
                    refused = {"success": False, "error": _STOPPED_CALL_REFUSAL}
                    answered.append({"name": name, "result": refused})
                    return args or {}, refused
                try:
                    result = await self._execute_subagent_tool(
                        tool_name=name,
                        args=args or {},
                        tools_by_name={
                            t.name: t for t in (runtime_tools or self.get_tools())
                        },
                        return_with_effective_args=True,
                        parts_sink=parts_sink,
                        session_id=session_id,
                        parent_dispatch_id=parent_dispatch_id,
                        _validate_registration=_validate_registration,
                        _dispatch_execution=_dispatch_execution,
                        _dispatch_journal=_dispatch_journal,
                        _dispatch_host=host,
                    )
                except Exception as error:
                    # The adapter running this executor returns what it raises
                    # to the model as an ordinary tool failure (the Codex
                    # inline handler), so report an unknown outcome it carries
                    # first (#3946). Any error propagates unchanged.
                    report_flattened_outcome_unknown(error)
                    answered.append({"name": name, "result": {"success": False, "error": str(error)}})
                    raise
                require_execution_work(host)
                # The return passes through unchanged, so read it the way the
                # adapter that consumes it does: ``(effective_args, result)``,
                # or the bare result a simpler executor gives.
                answered.append({
                    "name": name,
                    "result": (
                        result[1]
                        if isinstance(result, tuple) and len(result) == 2 and isinstance(result[0], dict)
                        else result
                    ),
                })
                return result

        _exec.answered_calls = answered
        return _exec

    @host_approval_scope()
    async def _execute_subagent_tool(
        self,
        *,
        tool_name: str,
        args: Dict[str, Any],
        tools_by_name: Dict[str, Any],
        return_with_effective_args: bool = False,
        parts_sink: Optional[List[dict]] = None,
        session_id: Optional[str] = None,
        parent_dispatch_id: Optional[str] = None,
        _validate_registration: Optional[Callable[[], None]] = None,
        _dispatch_execution: Optional[Any] = None,
        _dispatch_journal: Optional[_SubagentDispatchJournal] = None,
        _dispatch_host: Optional[Any] = None,
    ) -> Any:
        """Execute one of this feature's tools inside the PRE_TOOL_USE /
        POST_TOOL_USE hook envelope. Shared between the inline-executor
        path (used by codex app-server) and the post-LLM tool loop in
        ``_handle_feature_tool_calls`` so security policies, approval
        prompts, and argument-redaction hooks apply uniformly
        regardless of which transport ran the tool call.

        The envelope matches the chat path's ``_execute_tool_with_hooks``
        (#3612): POST_TOOL_USE fires once the tool has RUN — including a
        run that raised, which is reported as the failure result the model
        sees — and never for a DENY/ASK, which did not run. Both edges carry
        ``session_id``, the session of the turn that dispatched this
        subagent (``""`` for a session-less turn, as ``USER_PROMPT_SUBMIT``
        stamps it). A hook keyed on the session — the observability hook
        pairs a start with its completion and closes leftovers at the turn's
        ``Stop`` — must see the turn the call belongs to. The old constant
        ``"subagent"`` was no session: nothing ever ended it, and it lumped
        every subagent call the agent made, across restarts, into one.

        Every call that completes is recorded in ``a2a_tool_dispatches``,
        whatever its outcome: run, raised, refused by policy, or refused
        before it ran (#3778). The row names ``parent_dispatch_id``, the
        dispatch that delegated to this subagent, so a call made through a
        subagent is found where every other call the agent made is, and
        traced to the envelope that made it. The row is written in this task
        after POST_TOOL_USE, as the chat path writes its row after its hooks.
        A terminal failure retains its original execution and audit evidence.
        Each native dispatch attempts its required row once; an unconfirmed
        write propagates its original uncertainty and cannot invite replay.

        ``_dispatch_journal`` is the invoking subagent's own record of its
        child dispatches (``_SubagentDispatchJournal``, #4036). The call is
        recorded there whatever its outcome, so ``execute_as_subagent`` can
        tell a known failure of its own model call from an uncertain effect.

        ``return_with_effective_args`` controls the return shape:

          - ``False`` (default, used by the post-LLM loop): returns
            just the ``result`` dict. The loop already knows the args.
          - ``True`` (used by the inline executor): returns the
            ``(effective_args, result)`` tuple the codex adapter
            expects. Codex round 4 P1 on #1461 follow-up — without
            this, audit / observability paths (``executed_tool_calls``,
            ``a2a_tool_dispatches.args_redacted``, persisted
            ``tool_results``) record the PRE-redaction args even
            when a hook rewrote them, leaking PII into log storage."""
        host = _dispatch_host if _dispatch_host is not None else self.agent

        from kestrel_sovereign.agent.tool_registry import _capture_tool_feature_registration

        feature_registration = _capture_tool_feature_registration(host, None, self)

        def require_original_registration():
            feature_registration()
            if _validate_registration is not None:
                _validate_registration()

        require_original_registration()

        def _shape(effective_args_value: Dict[str, Any], result_value: Any) -> Any:
            """Return either the raw result or the
            ``(effective_args, result)`` tuple per the
            ``return_with_effective_args`` flag — this is what tells
            the codex adapter which args to log into
            ``executed_tool_calls`` / ``a2a_tool_dispatches``."""
            if return_with_effective_args:
                return (effective_args_value, result_value)
            return result_value

        from kestrel_sovereign.agent.orchestrator_engine import (
            _TOOL_ARGUMENT_ERROR,
            _extract_inline_error_fields,
            _write_tool_dispatch, _run_tool_execution, _record_terminal_tool_dispatch,
        )
        from kestrel_sovereign.agent.tool_registry import _ToolExecution

        execution = _ToolExecution()
        dispatch_meta = {}
        dispatch_id = uuid4().hex
        dispatch_start = time.time()
        dispatch_adapter = f"subagent:{type(self).__name__}.{tool_name}"

        async def _recorded(
            effective_args_value: Dict[str, Any],
            result_value: Any,
            *,
            status: Optional[str] = None,
            error_class: Optional[str] = None,
            error_message: Optional[str] = None,
        ) -> Any:
            """Record the call in ``a2a_tool_dispatches`` under the dispatch
            that delegated to this subagent (#3778), then shape the return."""
            if error_class is None and error_message is None:
                error_message, error_class = _extract_inline_error_fields(result_value)
            await _write_tool_dispatch(
                host, tool_name=tool_name, adapter=dispatch_adapter,
                args=effective_args_value, result=result_value,
                session_id=session_id, dispatch_start=dispatch_start,
                status_hint=status, error_class=error_class,
                error_message=error_message,
                parent_dispatch_id=parent_dispatch_id,
                dispatch_id=dispatch_id, execution_witness=execution,
            )
            return _shape(effective_args_value, result_value)

        effective_args = args

        async def operation():
            nonlocal args, feature_registration, effective_args
            selected_tool = tools_by_name.get(tool_name)
            if selected_tool is None:
                unknown_error = (
                    f"Tool {tool_name!r} is not in subagent "
                    f"{self.name!r}'s palette; available: "
                    f"{sorted(tools_by_name)}"
                )
                return await _recorded(
                    args, {"success": False, "error": unknown_error},
                    status="error", error_class="UnknownToolError",
                    error_message=unknown_error,
                )

            feature_registration = _capture_tool_feature_registration(host, selected_tool, self)

            # #3921: coerce before PRE_TOOL_USE, as the direct and named paths do,
            # so the hooks authorize and the audit records the binding the tool
            # runs with. A value that cannot be coerced fails as the tool's own
            # wrapper fails it.
            from kestrel_sovereign.agent.direct_tool_arguments import (
                ToolArgumentRewriteError,
                coerce_declared_tool_arguments,
                hook_rewrite_argument_error,
                refused_tool_result,
            )
            args, coercion_error = coerce_declared_tool_arguments(
                tool_name, selected_tool, args,
            )
            if coercion_error is not None:
                return await _recorded(
                    args, refused_tool_result(tool_name, coercion_error),
                    status="error", error_class=_TOOL_ARGUMENT_ERROR,
                    error_message=coercion_error,
                )

            from kestrel_sovereign.tools.effect_journal import (
                execute_tool_effect, require_persistent_tool_effects,
            )
            from kestrel_sovereign.agent.tool_allowlist import registry_generation

            selected_generation = registry_generation(host)
            require_persistent_tool_effects(host)

            # #2641: bind the subagent-local parts sink as the active collector
            # for the WHOLE gated call — PRE_TOOL_USE hooks included, not just the
            # tool body — so ``emit_part`` lands deterministically on THIS
            # subagent's buffer no matter which task/context the transport
            # dispatched the call on (the codex app-server runs inline calls on
            # reader-spawned tasks whose frozen context has no live collector —
            # the exact gap parts.py documents for the parent-turn executor).
            # Covering the hooks matters for ordering: a part emitted by a PRE
            # hook must land on the same buffer as the tool's own parts, in
            # emission order (hook part first). This binding is the ONLY
            # ContextVar-side capture the subagent path performs — the ambient
            # collector outside this scope is the PARENT turn's (the dispatch
            # loop runs on the parent's task, and orchestrator+feature share one
            # hooks manager in production), so draining it from subagent code
            # steals the outer PRE_TOOL_USE gate's parts and reorders them
            # behind tool-body parts (#2641 review P1, both rounds).
            #
            # The parent's collector is read, never drained: a deferred result
            # publishes to the parent turn's chat destination (#3922), and this
            # subagent's own buffer is no destination.
            from kestrel_sovereign.agent.parts import current_part_collector
            parent_collector = current_part_collector()
            if parts_sink is None:
                sink_scope = contextlib.nullcontext()
            else:
                from kestrel_sovereign.agent.parts import bind_part_collector
                sink_scope = bind_part_collector(parts_sink)

            hook_session_id = session_id or ""
            with sink_scope:
                hooks_manager = getattr(host, "hooks_manager", None)
                effective_args = args
                if hooks_manager is not None:
                    from kestrel_sdk.hooks.base import (
                        HookEvent,
                        HookInput,
                    )
                    hook_input = HookInput(
                        session_id=hook_session_id,
                        hook_event_name=HookEvent.PRE_TOOL_USE.value,
                        tool_name=tool_name,
                        tool_input=args,
                        feature_name=feature_hook_name(self),
                    )
                    hook_output = await hooks_manager.execute_hooks(
                        HookEvent.PRE_TOOL_USE, hook_input,
                    )
                    require_original_registration()
                    # Compute the effective args from the post-hook state FIRST,
                    # before the block check. A hook chain may redact via an
                    # early MODIFY hook (in-place mutation of
                    # ``hook_input.tool_input``) and then DENY via a later
                    # PermissionHook; the blocking branch must surface the
                    # REDACTED args to the codex audit path or PII the
                    # redaction hook removed will leak straight into
                    # ``a2a_tool_dispatches.args_redacted`` /
                    # ``executed_tool_calls``. Codex round 5 P1 on #1461
                    # follow-up.
                    from kestrel_sovereign.hooks.decision_gate import decided_tool_input
                    effective_args = decided_tool_input(hook_input, hook_output)

                    # The loop and inline executors share the same DENY, ASK,
                    # and explicit-stop rule as the orchestrator, and refuse
                    # arguments that are not a JSON object as it does (#4821).
                    from kestrel_sovereign.hooks.decision_gate import (
                        arguments_refusal, evaluate_blocking_decision,
                    )

                    blocked = (evaluate_blocking_decision(hook_output)
                               or arguments_refusal(effective_args))
                    if blocked is not None:
                        reason = blocked.reason
                        decision_label = (
                            "APPROVAL REQUIRED" if blocked.is_ask else "PERMISSION DENIED"
                        )
                        logger.info(
                            "[SUBAGENT-TOOL] %s blocked (%s): reason %s",
                            tool_name, decision_label, content_log_summary(str(reason)),
                        )
                        # Surface the POST-hook args even on the block path —
                        # an upstream redaction hook may have run before the
                        # downstream permission hook denied, and the codex
                        # audit row should record the redacted form, not the
                        # raw PII (codex round 5 P1 on #1461 follow-up).
                        #
                        # ``result_status`` has no approval status: an ASK is a
                        # ``policy_denied`` row its ``error_class`` names, as on
                        # the chat path (#3953).
                        return await _recorded(effective_args, {
                            "success": False,
                            "error": (
                                f"{decision_label}: {reason}. The tool was "
                                f"NOT executed. Do NOT tell the user this "
                                f"action succeeded — inform them it was "
                                f"blocked by security policy."
                            ),
                        }, status="policy_denied", error_class=(
                            "ApprovalRequired" if decision_label == "APPROVAL REQUIRED"
                            else "PermissionDenied"
                        ), error_message=reason)
                    # ``effective_args`` was already resolved above to the
                    # post-hook state (mutated ``tool_input`` first, then any
                    # ``updated_input`` override) — see the comment block
                    # before the DENY/ASK branch.
                    #
                    # #3921: those are the arguments the hooks authorized. A
                    # rewrite the tool's wrapper would still coerce is not what
                    # it would run with, so it does not run.
                    rewrite_error = hook_rewrite_argument_error(
                        tool_name, selected_tool, effective_args,
                    )
                    if rewrite_error is not None:
                        logger.info(
                            "[SUBAGENT-TOOL] %s hook rewrite refused: %s",
                            tool_name, content_log_summary(rewrite_error),
                        )
                        return await _recorded(
                            effective_args, refused_tool_result(tool_name, rewrite_error),
                            status="error",
                            error_class=ToolArgumentRewriteError.__name__,
                            error_message=rewrite_error,
                        )

                require_execution_work(host)
                exec_start = time.time()

                async def execute():
                    execution.started = True
                    if _dispatch_execution is not None:
                        _dispatch_execution.started = True
                    result = await selected_tool.execute(**effective_args)
                    execution.returned = True
                    if _dispatch_execution is not None:
                        _dispatch_execution.returned = True
                    return result

                result = await execute_tool_effect(host,
                    registration=[type(self).__name__, tool_name], arguments=effective_args,
                    expected_generation=selected_generation,
                    validate_registration=require_original_registration,
                    execute=execute, witness=execution)

                from kestrel_sovereign.agent.invocation import (
                    mark_current_invocation_effect_completed,
                )

                mark_current_invocation_effect_completed(None)
                require_execution_work(host)
                deferred = isinstance(result, DeferredToolResult)
                serialized = result if deferred else _serialize_tool_result(result)
                # Harvest envelope-carried parts (``ToolResult.parts`` / a result
                # dict's ``parts`` field) into the sink too — the explicit,
                # ContextVar-free half of the #2641 contract. The envelope keeps
                # its copy; delivery to the outbound stream happens once, at the
                # orchestrator's dispatch site. Harvested BEFORE POST_TOOL_USE
                # fires, so a part a POST hook emits lands after the tool's own,
                # the order the chat path keeps.
                if parts_sink is not None and isinstance(serialized, dict):
                    envelope_parts = serialized.get("parts")
                    if isinstance(envelope_parts, list) and envelope_parts:
                        parts_sink.extend(envelope_parts)
                if deferred:
                    # Its POST_TOOL_USE, required dispatch row and publication
                    # all run at the main completion boundary. The subagent's
                    # model sees only the completed public result.
                    completed = await _complete_feature_deferred_result(
                        self, result, host=host, tool_name=tool_name, tool_input=effective_args,
                        session_id=hook_session_id, exec_start=exec_start,
                        adapter=dispatch_adapter,
                        destination=parent_collector,
                        parent_dispatch_id=parent_dispatch_id, dispatch_id=dispatch_id,
                        execution_witness=execution,
                    )
                    require_execution_work(host)
                    return _shape(effective_args, completed)
                exec_duration_ms = int((time.time() - exec_start) * 1000)

                if hooks_manager is not None:
                    post_hook_input = HookInput(
                        session_id=hook_session_id,
                        hook_event_name=HookEvent.POST_TOOL_USE.value,
                        tool_name=tool_name,
                        tool_input=effective_args,
                        feature_name=feature_hook_name(self),
                        tool_response=(
                            serialized
                            if isinstance(serialized, dict)
                            else {"result": str(serialized)}
                        ),
                        execution_time_ms=exec_duration_ms,
                    )
                    await hooks_manager.execute_hooks_parallel(
                        HookEvent.POST_TOOL_USE, post_hook_input,
                    )
                recorded = await _recorded(effective_args, serialized)
                require_execution_work(host)
                return recorded

        async def failed(error, unknown):
            raise error

        journal_scope = (
            contextlib.nullcontext() if _dispatch_journal is None
            else _dispatch_journal.child(execution)
        )
        with journal_scope:
            return await _run_tool_execution(host, operation,
                execution=execution, dispatch_meta=dispatch_meta, session_id=session_id,
                on_failure=failed,
                on_terminal=lambda error: _record_terminal_tool_dispatch(
                    host, error, execution, dispatch_meta, tool_name=tool_name,
                    adapter=dispatch_adapter, args=effective_args, session_id=session_id,
                    dispatch_start=dispatch_start, dispatch_id=dispatch_id,
                    parent_dispatch_id=parent_dispatch_id))

    def _compose_subagent_runtime_tools(
        self, denied_tools: Optional[Any] = None
    ) -> List[Any]:
        """The canonical tool set for ONE subagent invocation.

        Three things have to agree — the schemas advertised to the model, the
        "your tools are" line in the subagent prompt, and ``tools_by_name``,
        the map the loop executes against. Before this they were derived
        separately and disagreed in two ways:

        * ``execute_as_subagent`` filtered ``denied_tools`` out of the
          advertised schemas, but both the prompt and ``tools_by_name`` were
          rebuilt from an unfiltered ``self.get_tools()``. A denied tool was
          therefore still *executable* if its name reached the loop — the
          model was not offered it, which is why this had not bitten, but the
          policy was enforced only by omission.
        * The prompt listed tools the model was not given, and (once tools are
          lent) would omit tools it was.

        Deriving all three from this one list is what keeps them from drifting
        again.
        """
        denied = set(denied_tools or ())
        return [t for t in self.get_tools() if t.name not in denied]

    def _get_subagent_prompt(
        self,
        runtime_tools: Optional[List[Any]] = None,
        *,
        capability_description: Optional[str] = None,
    ) -> str:
        """
        Get the system prompt for this feature's subagent context.

        ``runtime_tools`` is the toolset the model will actually be given for
        this invocation (see ``_compose_subagent_runtime_tools``). It is passed
        rather than re-derived so the prompt cannot name a different set from
        the one the loop advertises and executes. Omitted, it falls back to
        ``get_tools()`` for callers and subclasses that predate this. The
        dispatch boundary also accepts a feature's older no-argument override.

        Override this in subclasses for more specialized prompts.
        """
        source = runtime_tools if runtime_tools is not None else self.get_tools()
        tool_names = [t.name for t in source]
        tools_list = ", ".join(tool_names) if tool_names else "None"
        description = (
            capability_description
            if capability_description is not None
            else self.tool_description
        )

        return f"""EXECUTION MODE: You are now executing as the {self.name} subagent.

You have been invoked to perform a specific task. DO NOT engage in conversation.
DO NOT ask clarifying questions. DO NOT respond with greetings or pleasantries.
DO NOT say you are "awaiting task input" - you already have a task.
EXECUTE THE TASK IMMEDIATELY using your tools.

Your capabilities: {description}
Available tools: {tools_list}

EXECUTION PROTOCOL:
1. The task is in the next message - execute it immediately
2. Call the appropriate tool(s) to complete the task
3. If a tool fails or returns no results, report what you tried and what happened
4. Do NOT ask for more input - summarize results and complete your response
5. Use function calling to invoke tools - do not describe actions, DO THEM
6. If multiple tools are needed, call them in sequence
7. After getting tool results (success or failure), provide a brief summary
8. For an image requested by the task and actually generated by a permitted
   tool, include its returned user-visible URL as a Markdown image in the final
   response. Never invent an image URL or expose a non-user-visible URL.

CRITICAL: You have ONE task. Execute it now. Do not wait for more input.

ABSOLUTE PROHIBITION - NEVER FABRICATE:
- NEVER invent a CID, hash, transaction ID, wallet address, or any cryptographic value
- NEVER generate a plausible-looking result without actually calling a tool
- If a tool call fails or is not available, say so explicitly - do not fill in fake values
- A fabricated cryptographic value is a lie and a constitutional violation"""

    def _subagent_context_budget(self, model: Optional[str]) -> Optional[int]:
        """Token ceiling for one subagent's message array, or None to skip.

        Uses ``resolved_context_limit`` -- the limit actually KNOWN for this
        model -- not ``get_context_limit``, which substitutes a 32768 default
        for anything it cannot resolve. Enforcing against that default would
        refuse a subagent at ~28k while it is really running on a
        1,000,000-token window. None means "do not enforce"; the provider's
        own limit still backstops.
        """
        if not model:
            return None
        try:
            from kestrel_sovereign.agent.token_counter import get_token_counter

            limit = get_token_counter(model).resolved_context_limit()
        except Exception as e:
            logger.warning(
                "%s: no context limit for %r (%s); the subagent's requests are "
                "not bounded", self.name, model, type(e).__name__,
            )
            return None
        if not limit or limit <= 0:
            return None
        return int(limit * SUBAGENT_CONTEXT_FRACTION)

    @staticmethod
    def _subagent_wire_chars(messages: List[Dict[str, Any]]) -> str:
        """The payload the gate counted with ``count`` before #4068.

        Kept only for the old count a refusal's log line reports beside the
        bound. The gate itself measures with ``TokenCounter.upper_bound``.
        """
        import json as _json

        try:
            return _json.dumps(messages, default=str)
        except (TypeError, ValueError):
            return "".join(str(m) for m in messages)

    def _subagent_context_overflow(
        self,
        messages: List[Dict[str, Any]],
        model: Optional[str],
        tools: Optional[List[Dict[str, Any]]] = None,
        *,
        system: Optional[str],
        route: Optional[str] = None,
        privacy_epoch: Optional["PrivacyEpoch"] = None,
    ) -> _SubagentSendCheck:
        """Decide whether one request, exactly as it will be sent, may be sent.

        ``system`` is the system prompt when it travels beside ``messages``
        (the first ``generate``), and ``None`` when it is the array's first
        message. Every call site passes it. The request is measured with
        ``TokenCounter.upper_bound``, an upper bound from its bytes; tiktoken's
        ``count`` undercounted a Claude request by 43% (#4068).

        Why this refuses instead of trimming. Trimming is model-visible
        pruning, and salvage.py's invariant forbids that without "a
        synchronous durable artifact or lossless pointer". For conversation
        history that machinery exists. For TOOL RESULTS it does not: they are
        never written to ``conversation_history``, so they have no row id to
        salvage; ``_log_tool_dispatch`` records only ``result_status`` and
        ``result_size_bytes``; and the orchestrator's own cap calls
        ``_build_persisted_preview``, which despite its name persists nothing
        -- it keeps a head and a tail and discards the middle irrecoverably.

        So there is nowhere to put what trimming would drop. Refusing loudly
        is the only behaviour that neither loses data nor sends a request the
        provider will certainly reject. Once tool results have a durable home,
        this is the seam that becomes a microcompact-and-salvage step.

        A gate that cannot measure cannot say "fits": a request ``upper_bound``
        refuses, and any error while measuring, is refused too. Only a model
        with no known limit is not enforced.
        """
        from kestrel_sovereign.agent.token_counter import (
            MeasurementRefusal,
            count_token_bound_event,
            get_token_counter,
        )

        budget = self._subagent_context_budget(model)
        if budget is None:
            return _SubagentSendCheck(None, None)
        try:
            counter = get_token_counter(model)
            bound = counter.upper_bound(
                system, messages, tools, route=route, privacy_epoch=privacy_epoch,
            )
        except Exception as error:  # noqa: BLE001 - a gate that cannot measure refuses
            count_token_bound_event("subagent_gate_measure_error")
            logger.warning(
                "[SUBAGENT %s] refused: measuring the request failed (%s) for model %r",
                self.name, type(error).__name__, model,
            )
            return _SubagentSendCheck(
                f"Subagent {self.name!r} cannot send its request: measuring it "
                f"failed ({type(error).__name__}: {error}), and a request that "
                f"cannot be measured is not sent.",
                None,
            )
        if isinstance(bound, MeasurementRefusal):
            count_token_bound_event("subagent_gate_unmeasurable")
            logger.warning(
                "[SUBAGENT %s] refused: %s (model %r)", self.name, bound.reason, model,
            )
            return _SubagentSendCheck(
                f"Subagent {self.name!r} cannot send its request: {bound.reason}, "
                f"and a request that cannot be measured is not sent.",
                None,
            )
        if bound.tokens <= budget:
            return _SubagentSendCheck(None, bound)
        count_token_bound_event("subagent_gate_over_budget")
        logger.warning(
            "[SUBAGENT %s] refused: bound=%d tokens (%d wire bytes) count=%s "
            "budget=%d model=%r route=%s",
            self.name, bound.tokens, bound.wire_bytes,
            self._subagent_old_count(counter, system, messages, tools),
            budget, model, bound.route or "unknown",
        )
        return _SubagentSendCheck(
            f"Subagent {self.name!r} exceeded its context budget: its next "
            f"request is bounded at {bound.tokens:,} tokens against a "
            f"{budget:,} ceiling for model {model!r}. The tool-call loop "
            f"accumulates every tool result and resends them, and tool results "
            f"have no durable store to be salvaged into, so the loop stops here "
            f"rather than dropping them silently or sending a request the "
            f"provider will reject. Narrow the task, or have the tool return less.",
            bound,
        )

    def _subagent_old_count(self, counter: Any, system: Any, messages: Any, tools: Any) -> str:
        """What tiktoken's ``count`` says, for a refusal's log line only."""
        payload = self._subagent_wire_chars(messages)
        if system is not None:
            payload = self._subagent_wire_chars([system]) + payload
        if tools:
            payload += self._subagent_wire_chars(tools)
        try:
            return str(counter.count(payload))
        except Exception as error:  # noqa: BLE001 - the line reports it; the decision stands
            return f"unavailable ({type(error).__name__})"

    def _subagent_gate_send(
        self,
        messages: List[Dict[str, Any]],
        model: Optional[str],
        tools: Optional[List[Dict[str, Any]]],
        *,
        system: Optional[str],
        route: Optional[str],
        _dispatch_host: Optional[Any] = None,
    ) -> _SubagentSendCheck:
        """Run the gate on the request about to be sent; raise when it refuses."""
        host = _dispatch_host if _dispatch_host is not None else self.agent
        _, privacy_epoch = self._subagent_ratchet_privacy(host)
        check = self._subagent_context_overflow(
            messages, model, tools,
            system=system, route=route, privacy_epoch=privacy_epoch,
        )
        if check.refusal is not None:
            logger.error(f"[SUBAGENT {self.name}] {check.refusal}")
            raise SubagentContextBudgetExceeded(check.refusal)
        return check

    @staticmethod
    def _subagent_ratchet_privacy(host: Any) -> Tuple[bool, Optional["PrivacyEpoch"]]:
        """Whether a sample may be persisted now, and whose privacy epoch it belongs to.

        The epoch is the host agent's, owned by its DID: co-hosted agents share
        one ratchet, and a sample held in memory for one agent's epoch is
        neither applied to nor dropped by another agent (#4068). ``None`` when
        the host names no DID or no epoch.
        """
        from kestrel_sovereign.agent.token_counter import PrivacyEpoch
        from kestrel_sovereign.storage.privacy_wrapper import persistent_writes_allowed

        persist = persistent_writes_allowed(getattr(host, "storage", None))
        owner = getattr(host, "did", None)
        epoch_of = getattr(host, "_get_privacy_policy_epoch", None)
        epoch = None
        if callable(epoch_of):
            try:
                epoch = epoch_of()
            except AttributeError:
                epoch = None
        if not (isinstance(owner, str) and owner and isinstance(epoch, str) and epoch):
            return persist, None
        return persist, PrivacyEpoch(owner=owner, epoch=epoch)

    async def _subagent_measured_send(
        self,
        check: _SubagentSendCheck,
        send: Callable[[], Awaitable[Any]],
        *,
        stop_requested: Optional[Callable[[], bool]] = None,
        tool_executor: Optional[Any] = None,
        _dispatch_host: Optional[Any] = None,
    ) -> Any:
        """Await one gated send and feed its count to the ratchet.

        The sample pairs the bytes ``check`` captured before the send with the
        response's total input count, or with the count inside a ``prompt is
        too long`` rejection. A failed send raises the service's own error,
        unchanged, after its counts are fed.

        ``stop_requested`` is the turn's Stop token, which ``send`` passes to
        the request as its ``cancel_token`` (#4842). The subagent runs as one
        call in its turn's tool batch, which Stop joins rather than cancels,
        so a request that stalls would otherwise hold the stopped turn open
        until it ended by itself. The adapter is what honours the token; every
        built-in adapter does, and a request on one that does not runs on
        until it ends. When the token cancels the request, this
        raises :class:`_SubagentRequestStopped` in place of the
        ``CancelledError``, carrying the calls the request ran inline: those
        ``tool_executor`` answered while it was in flight
        (``_make_feature_inline_tool_executor``). A route joins the calls it
        started before its cancellation propagates, so none is missed. The
        caller returns the Stopped result. Any other cancellation propagates,
        and so does one carrying terminal evidence, such as an inline call's
        unknown outcome: it owes reconciliation a Stopped result would drop.

        ``LLMError`` is the base both service failures share. A failed first
        ``generate`` raises ``LLMAllProvidersFailedError`` when every route
        failed, which is not an ``LLMServiceError``; its rejections are fed
        under the route each came from. It raises the marked rejection, an
        ``LLMServiceError``, when a provider answered 400, which ends the walk
        (rv-4726-2); Anthropic's size rejection is such a 400.

        A rejection is fed only under the route that counted it. The bound's
        route is the route of the previous response, and a continuation may
        fail on another one: its count, with that route's overhead, would
        teach the route that rejected it a bound below its own count. A count
        whose route is not known is not learned; it is logged and counted.
        """
        from kestrel_sovereign.llm.error_handling import LLMError

        host = _dispatch_host if _dispatch_host is not None else self.agent
        answered = getattr(tool_executor, "answered_calls", None)
        answered_before = len(answered) if answered is not None else 0
        try:
            response = await send()
        except asyncio.CancelledError as cancellation:
            # A cancellation carrying terminal evidence (an inline call's
            # unknown outcome, folded in by the Codex route) owes
            # reconciliation; a Stopped result would drop it.
            if is_tool_execution_terminal_error(cancellation) or not _cancelled_by_turn_stop(stop_requested):
                raise
            raise _SubagentRequestStopped(
                _executed_call_outcomes((answered or [])[answered_before:]),
            ) from None
        except LLMError as error:
            if check.bound is not None:
                from kestrel_sovereign.agent.token_counter import (
                    count_token_bound_event,
                    rejected_prompt_samples,
                )

                for route, counted in rejected_prompt_samples(error):
                    if route is None:
                        count_token_bound_event("rejection_route_unknown")
                        logger.warning(
                            "[SUBAGENT %s] size rejection not learned: no route attempt "
                            "carries its count (T=%d wire_bytes=%d bound model=%s)",
                            self.name, counted, check.bound.wire_bytes, check.bound.model,
                        )
                        continue
                    # A rejection counts the request as it was sent and names
                    # no model.
                    self._subagent_feed(check, counted, route, host, served_model=None)
            raise
        self._subagent_feed_response(check, response, host)
        return response

    def _subagent_feed_response(self, check: _SubagentSendCheck, response: Any, host: Any) -> None:
        """Feed a response's total input count (input + cache read + cache creation)."""
        if check.bound is None or isinstance(response, str) or response is None:
            return
        # A route that ran tools inside the call reports the count of requests
        # this gate never measured.
        if getattr(response, "executed_tool_calls", None):
            return
        counts = [
            getattr(response, name, None)
            for name in ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")
        ]
        if not isinstance(counts[0], int) or isinstance(counts[0], bool):
            return
        total = sum(
            value for value in counts
            if isinstance(value, int) and not isinstance(value, bool)
        )
        route = self._subagent_response_route(response) or check.bound.route
        served = getattr(response, "model", None)
        self._subagent_feed(
            check, total, route, host,
            served_model=served if isinstance(served, str) else "",
        )

    @staticmethod
    def _subagent_response_route(response: Any) -> Optional[str]:
        """The route the service stamped on a response, when it did."""
        provider = getattr(response, "provider", None)
        return provider if isinstance(provider, str) and provider else None

    def _subagent_bound_target(
        self,
        response: Any,
        *,
        model_override: Optional[str],
        model: Optional[str],
        route: Optional[str],
    ) -> Tuple[Optional[str], Optional[str]]:
        """The model and route the gate bounds the next request against.

        They are the model and route of the most recent response the service
        returned in this run (#4068). Every place the loop assigns a response
        calls this before another gate runs: the first response, the repair
        before the loop, each continuation, and the repair inside the loop. A
        repair can be answered by another route than the response it repairs,
        and that route's learned overhead must bound what is sent next.

        ``model`` and ``route`` are the current values: a response that names
        no model or no route keeps them. ``model_override`` wins over any
        response's model.
        """
        return (
            model_override or getattr(response, "model", None) or model,
            self._subagent_response_route(response) or route,
        )

    def _subagent_feed(
        self, check: _SubagentSendCheck, total: int, route: str, host: Any, *,
        served_model: Optional[str],
    ) -> None:
        """Hand one sample to the ratchet.

        ``served_model`` is the model the response names (``""`` when none),
        or ``None`` for a rejection's count; the ratchet learns a response's
        count only for a model in the bound's family.
        """
        from kestrel_sovereign.agent.token_counter import record_input_sample

        persist, privacy_epoch = self._subagent_ratchet_privacy(host)
        record_input_sample(
            check.bound, total, route=route, served_model=served_model,
            persist=persist, privacy_epoch=privacy_epoch,
        )

    async def _handle_feature_tool_calls(
        self,
        response: Union[str, Any],
        tools: List[Dict[str, Any]],
        system_prompt: str,
        max_iterations: int = None,
        user_prompt: Optional[str] = None,
        tool_executor: Optional[Any] = None,
        model_override: Optional[str] = None,
        parts_sink: Optional[List[dict]] = None,
        session_id: Optional[str] = None,
        runtime_tools: Optional[List[Any]] = None,
        parent_dispatch_id: Optional[str] = None,
        _validate_registration: Optional[Callable[[], None]] = None,
        _dispatch_execution: Optional[Any] = None,
        _dispatch_journal: Optional[_SubagentDispatchJournal] = None,
        _dispatch_host: Optional[Any] = None,
    ) -> str:
        """
        Handle tool calls within this feature's context.

        This is similar to the orchestrator's tool handling but scoped to
        this feature's tools only.

        Args:
            response: Initial LLM response (string or message with tool_calls)
            tools: This feature's tools in OpenAI format
            system_prompt: The feature's system prompt for continuation
            max_iterations: Maximum tool call iterations to prevent infinite loops.
                           Defaults to KESTREL_MAX_TOOL_ITERATIONS env var (default: 5)
            parts_sink: Subagent-local buffer for first-class typed parts
                        (#2641). Threaded into ``_execute_subagent_tool``,
                        which binds it as the active collector for the whole
                        gated call and harvests envelope-carried ``parts``
                        into it, so ``execute_as_subagent`` can return them
                        by contract. The loop itself never drains the ambient
                        collector — that is the parent turn's buffer.
            session_id: Session of the turn that dispatched the subagent,
                        resolved once by ``execute_as_subagent``. Every
                        continuation and repair call this loop makes is part of
                        that same turn, so each stamps it and lands in one
                        Timeline band; a multi-step subagent otherwise split its
                        turn across a band per step (#2940). The tool hooks
                        carry it too (#3612). Applied as the
                        invocation identity — NOT the wire ``session_id``, which
                        is a provider continuation key the subagent must not
                        share (:func:`_subagent_turn_identity`).
            parent_dispatch_id: The ``a2a_tool_dispatches`` id of the dispatch
                        that delegated to this subagent, resolved once by
                        ``execute_as_subagent``. Every tool call this loop
                        runs is recorded with it as its parent (#3778).

        Returns:
            Final text response after all tool calls are processed
        """
        host = _dispatch_host if _dispatch_host is not None else self.agent
        # Use module constant if not explicitly specified
        if max_iterations is None:
            max_iterations = MAX_TOOL_ITERATIONS

        # If response is just a string, return it directly
        if isinstance(response, str):
            return response

        # The model this subagent is ACTUALLY running on. Neither
        # execute_as_subagent call site passes ``model_override``
        # (orchestrator_engine.py:1299 and :1891), so relying on it would
        # leave the budget resolving "auto" -> the 32768 default and refusing
        # a subagent on a 1,000,000-token window at ~28k. ``LLMResponse``
        # carries the model the provider actually served, so the loop learns
        # it from the response it already has. The route that served it is
        # learned the same way, so the gate applies that route's overhead.
        # Both follow the most recent response: every assignment of
        # ``response`` below updates them through ``_subagent_bound_target``.
        effective_model, effective_route = self._subagent_bound_target(
            response, model_override=model_override, model=None, route=None,
        )

        # Build message history for multi-turn tool calling
        messages = [
            {"role": "system", "content": system_prompt},
        ]
        if user_prompt:
            messages.append({"role": "user", "content": user_prompt})

        # This whole loop is ONE call in the parent turn's tool batch, and
        # Stop never cancels a batch: it joins it, then unwinds the turn
        # (``_execute_tool_batch_at_stop_boundary``). The orchestrator's own
        # loop checks for Stop between batches; this nested loop has to check
        # between its own calls, or a Stop waits out every model round-trip
        # and tool call it has left -- up to MAX_TOOL_ITERATIONS of them
        # (#4821). Checked before each tool call and each provider send, the
        # same points at which the orchestrator checks. Each send carries the
        # token too, so Stop cancels a request in flight (#4842). The Codex
        # inline executor (``_make_feature_inline_tool_executor``) runs tools
        # outside this loop and refuses each one asked for after the Stop.
        from kestrel_sovereign.agent.request_lifecycle import current_turn_cancel_token

        stop_requested = current_turn_cancel_token(host)
        # What each call returned, for the result a Stop ends the loop with. A
        # route that runs tools inside the model call (Codex) reports them on
        # the response.
        calls_made = _inline_call_outcomes(response)

        # Check if response has tool_calls attribute
        if not hasattr(response, 'tool_calls') or not response.tool_calls:
            narrated = response
            response = await self._repair_subagent_premature_yield(
                response,
                messages,
                tools,
                tool_executor=tool_executor,
                model_override=model_override,
                session_id=session_id,
                request=user_prompt,
                budget_model=effective_model,
                budget_route=effective_route,
                _dispatch_host=host,
                stop_requested=stop_requested,
                calls_made=calls_made,
            )
            if response is not narrated:
                calls_made += _inline_call_outcomes(response)
            effective_model, effective_route = self._subagent_bound_target(
                response, model_override=model_override,
                model=effective_model, route=effective_route,
            )
            if isinstance(response, str):
                return response
            if not hasattr(response, 'tool_calls') or not response.tool_calls:
                return response.content or ""

        messages.append(self._build_subagent_assistant_tool_history_msg(response))

        # Get tools by name for execution
        # The executable map is the RUNTIME toolset, not an unfiltered
        # re-derivation: rebuilding from ``self.get_tools()`` here put every
        # security-denied tool back into the map (the model was not offered
        # them, so policy held by omission alone) and left lent tools out.
        tools_by_name = {t.name: t for t in (runtime_tools or self.get_tools())}

        for iteration in range(max_iterations):
            # Warn when approaching iteration limit
            if iteration >= max_iterations * 0.8:  # 80% threshold
                logger.warning(f"[SUBAGENT {self.name}] Approaching max iterations: {iteration + 1}/{max_iterations}")
            
            # Execute each tool call
            for tool_call in response.tool_calls:
                if stop_requested is not None and stop_requested():
                    return self._subagent_stopped_result(calls_made)
                tool_name = tool_call.name

                # arguments is already a dict from our ToolCall dataclass
                if isinstance(tool_call.arguments, dict):
                    args = tool_call.arguments
                else:
                    try:
                        args = json.loads(tool_call.arguments)
                    except (json.JSONDecodeError, TypeError):
                        args = {}

                # Execute through the shared hook-enforced helper so
                # this loop AND the inline-executor path apply
                # identical PRE/POST_TOOL_USE envelopes. Without this the
                # codex app-server inline path would bypass security
                # hooks the orchestrator-driven path enforces (codex
                # round 1 P1 on #1461 follow-up).
                call_start = time.monotonic()
                result = await self._execute_subagent_tool(
                    tool_name=tool_name,
                    args=args,
                    tools_by_name=tools_by_name,
                    parts_sink=parts_sink,
                    session_id=session_id,
                    parent_dispatch_id=parent_dispatch_id,
                    _validate_registration=_validate_registration,
                    _dispatch_execution=_dispatch_execution,
                    _dispatch_journal=_dispatch_journal,
                    _dispatch_host=host,
                )
                call_ms = int((time.monotonic() - call_start) * 1000)
                result_str = json.dumps(result) if isinstance(result, dict) else str(result)
                # Non-content facts only: the result is often a decrypted read
                # from the store, and the host log is plaintext (#3919).
                logger.info(
                    "[SUBAGENT-TOOL] %s result (%dms): %s",
                    tool_name, call_ms, content_log_summary(result_str),
                )

                calls_made.append(_call_outcome(tool_name, result))

                # Add tool result to messages
                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": json.dumps(result)
                })

            # Refuse before sending rather than after being rejected. The
            # array grows by a full tool result every iteration and is resent
            # whole, so this is where an unbounded run is caught -- see
            # ``_subagent_context_overflow`` for why it refuses instead of
            # trimming.
            # Stop first: after a Stop the gate's refusal would replace the
            # result that lists what the subagent did.
            if stop_requested is not None and stop_requested():
                return self._subagent_stopped_result(calls_made)
            continuation_tools = tools if tools else None
            check = self._subagent_gate_send(
                messages, effective_model, continuation_tools,
                system=None, route=effective_route, _dispatch_host=host,
            )

            # Continue conversation with tool results — thread the
            # ``tool_executor`` through so codex-routed continuation
            # turns don't hit the same "requires a tool_executor"
            # provider error the initial subagent call avoided
            # (codex round 1 P2 on #1461 follow-up).
            require_execution_work(host)
            try:
                response = await self._subagent_measured_send(
                    check,
                    lambda: host.llm_service.generate_with_messages(
                        messages=messages,
                        tools=continuation_tools,
                        tool_executor=tool_executor,
                        model_override=model_override,
                        # Turn session as invocation identity, not as the wire session:
                        # the subagent shares the turn's Timeline band but must NOT
                        # share its provider thread (:func:`_subagent_turn_identity`).
                        invocation_context=_subagent_turn_identity(session_id),
                        cancel_token=stop_requested,
                    ),
                    stop_requested=stop_requested,
                    tool_executor=tool_executor,
                    _dispatch_host=host,
                )
            except _SubagentRequestStopped as stopped_request:
                return self._subagent_stopped_result([*calls_made, *stopped_request.calls])
            require_execution_work(host)
            calls_made += _inline_call_outcomes(response)

            effective_model, effective_route = self._subagent_bound_target(
                response, model_override=model_override,
                model=effective_model, route=effective_route,
            )

            # If response is string or has no more tool calls, we're done
            if isinstance(response, str):
                return response

            if not hasattr(response, 'tool_calls') or not response.tool_calls:
                # The repair gates its own request, narration and repair prompt
                # included, right before it sends; a final answer that needs no
                # repair sends nothing and is not refused.
                narrated = response
                response = await self._repair_subagent_premature_yield(
                    response,
                    messages,
                    tools,
                    tool_executor=tool_executor,
                    model_override=model_override,
                    session_id=session_id,
                    request=user_prompt,
                    budget_model=effective_model,
                    budget_route=effective_route,
                    _dispatch_host=host,
                    stop_requested=stop_requested,
                    calls_made=calls_made,
                )
                if response is not narrated:
                    calls_made += _inline_call_outcomes(response)
                effective_model, effective_route = self._subagent_bound_target(
                    response, model_override=model_override,
                    model=effective_model, route=effective_route,
                )
                if isinstance(response, str):
                    return response
                if hasattr(response, 'tool_calls') and response.tool_calls:
                    messages.append(self._build_subagent_assistant_tool_history_msg(response))
                    continue
                return response.content or ""

            # Add assistant response with new tool calls to messages
            messages.append(self._build_subagent_assistant_tool_history_msg(response))

        # The last response's calls never run. After a Stop that is the Stop's
        # doing, and the result says what the subagent did.
        if stop_requested is not None and stop_requested():
            return self._subagent_stopped_result(calls_made)
        return "Error: Maximum tool call iterations exceeded"

    def _subagent_stopped_result(
        self, calls_made: Sequence[str], *, last_message: str = "",
    ) -> "_SubagentStoppedText":
        """What a subagent loop returns when it observes its turn's Stop.

        The loop checks Stop before each call and model request it makes, so
        it makes none after this, and a request in flight is cancelled
        (#4842). On a route that runs tools inside the request (Codex), a call
        asked for between the Stop and the cancellation is refused unrun by
        the inline executor and listed with that refusal. The text is the
        dispatch's tool result, which the turn persists before Stop unwinds
        it, so a resumed turn can see what the subagent did; its type makes
        the dispatch a failure (:class:`_SubagentStoppedText`). It lists each
        call with what that call returned (:func:`_call_outcome`) rather than
        a count of "completed" calls: the loop cannot see effects, and a count
        miscounted inline calls one way and refused calls the other (#4821).

        ``last_message`` is a message the subagent's model returned that the
        loop did not get to treat as its answer: the repair that would have
        decided was not sent. It is kept, because it may be the answer.
        """
        logger.info(
            "[SUBAGENT %s] Stop requested for this turn; ending after %d tool call(s)",
            self.name,
            len(calls_made),
        )
        text = (
            f"Stopped: the turn was stopped before the {self.name} subagent "
            "finished. It made no further call or model request once it saw "
            "the Stop."
        )
        if not calls_made:
            text = f"{text} It had made no tool call."
        else:
            text = (
                f"{text} The {len(calls_made)} tool call(s) it made, each with "
                f"what it returned: {'; '.join(calls_made)}."
            )
        if last_message:
            text = f"{text} Its last message, which may be unfinished: {last_message}"
        return _SubagentStoppedText(text)

    # =========================================================================
    # Tool Discovery
    # =========================================================================

    def get_tools(self) -> List[AgentTool]:
        """
        Auto-discover methods decorated with @tool and return them as AgentTool instances.

        ToolSchema is the capability source. The SDK Feature projects native
        AgentSkill values from these schemas when the host builds its card.

        Tools whose names appear in ``self.disabled_skills`` are excluded.
        """
        tools = []
        for name, method in inspect.getmembers(self, predicate=inspect.ismethod):
            if hasattr(method, "_tool_schema"):
                schema_data = method._tool_schema

                # Skip disabled skills
                if schema_data["name"] in self.disabled_skills:
                    continue

                # Create a dynamic AgentTool wrapper
                class DynamicTool(AgentTool):
                    def __init__(self, feature, func, schema_data):
                        self.feature = feature
                        self.func = func
                        self._schema_data = schema_data
                        self._execution_custody = getattr(feature.agent, "_execution_custody", None)

                    @property
                    def name(self) -> str:
                        return self._schema_data["name"]

                    @property
                    def schema(self) -> ToolSchema:
                        return ToolSchema(
                            name=self._schema_data["name"],
                            description=self._schema_data["description"],
                            category=self._schema_data["category"],
                            parameters=self._schema_data["parameters"],
                            command_prefix=self._schema_data.get("command_prefix")
                        )

                    @property
                    def declares_effect_boundary(self) -> bool:
                        """Whether the method marks its effect boundary (#4096)."""
                        from kestrel_sovereign.tools.effect_journal import (
                            method_declares_effect_boundary,
                        )

                        return method_declares_effect_boundary(self.func)

                    @execution_work_operation
                    async def execute(self, **kwargs) -> Dict[str, Any]:
                        host_owns_errors = host_owns_tool_error_boundary(self.feature.agent)
                        # The SDK wrapper's argument coercion, by the SDK's
                        # own function, so a built-in feature gets ``"30"``
                        # as ``30`` exactly as an SDK feature does (#3921).
                        # Dispatch paths coerce before PRE_TOOL_USE too
                        # (``coerce_declared_tool_arguments``) and refuse a
                        # hook rewrite this would still change, so this
                        # leaves an authorized binding unchanged.
                        kwargs, coercion_error = coerce_tool_arguments(
                            self.name, self._schema_data["parameters"], kwargs
                        )
                        if coercion_error is not None:
                            from kestrel_sovereign.agent.direct_tool_arguments import (
                                refused_tool_result,
                            )

                            return refused_tool_result(self.name, coercion_error)

                        # #2641: bind a "tool result under construction"
                        # buffer for the duration of the wrapped call.
                        # ``emit_part`` calls that find no turn collector
                        # (foreign-task transports, subagent loops) land here
                        # and are attached to the returned envelope's
                        # ``parts`` field, making delivery an envelope
                        # contract rather than ContextVar happenstance. Lazy
                        # import for the same #1792-class cycle reason as
                        # ``_attach_envelope_parts``.
                        from kestrel_sovereign.agent.parts import (
                            tool_result_parts_buffer,
                        )
                        with tool_result_parts_buffer() as pending_parts:
                            require_execution_work(self.feature.agent)
                            try:
                                result = await self.func(**kwargs)
                                # Preserve effect evidence at the actual method
                                # return, before a post-return denial can stop
                                # the orchestrator from observing completion.
                                from kestrel_sovereign.agent.invocation import (
                                    mark_current_invocation_effect_completed,
                                )
                                mark_current_invocation_effect_completed(None)
                                require_execution_work(self.feature.agent)
                            except (ExecutionAuthorityError, ResourceOutcomeUnknown):
                                raise
                            except Exception as e:
                                if host_owns_errors or is_tool_execution_terminal_error(e):
                                    raise
                                logger.error(
                                    "Error executing tool %s: %s",
                                    self.name, exception_log_summary(e),
                                )
                                report_flattened_outcome_unknown(e)
                                response: Dict[str, Any] = {
                                    "success": False,
                                    "error": str(e),
                                    "tool": self.name,
                                }
                                # Parts emitted before the failure (e.g. a
                                # *_pending card) still travel, matching the
                                # collector path where emit_part delivers
                                # immediately.
                                _attach_envelope_parts(response, None, pending_parts)
                                return response

                        # ToolResult-returning @tool methods (#1042
                        # layer 4 contract) get serialized at the wrap
                        # site so downstream readers never see the raw
                        # frozen-dataclass instance. Without this,
                        # in-process callers (run_workflow,
                        # check_task_status) end up with a non-JSON-
                        # serializable object embedded in the wire
                        # payload — the workaround was per-callsite
                        # ``_serialize_step_payload`` helpers in
                        # PR-E pilot (#1066) which this fix
                        # supersedes. See #1070.
                        #
                        # Honesty: the wrapper's ``success`` flag
                        # historically meant "the call did not raise."
                        # That conflated transport with semantic
                        # outcome — a migrated tool returning
                        # ``ToolResult.failed`` would still surface
                        # ``success: True`` to callers like
                        # ``command_handler`` that branch on it.
                        # We now derive ``success`` from the
                        # ToolResult status:
                        #   - OK → success=True
                        #   - PARTIAL → success=True (it succeeded
                        #     enough to produce a confirmation; the
                        #     ``error`` field is also populated so
                        #     callers that surface both still get the
                        #     full picture)
                        #   - ERROR → success=False, error copied
                        #     into the wrapper's top-level error
                        if isinstance(result, DeferredToolResult):
                            return result.for_tool(self.name, pending_parts, include_success=True)
                        if isinstance(result, ToolResult):
                            # Unified wire shape (#F025): spread the ToolResult
                            # envelope at the TOP level — matching the SDK
                            # wrapper (kestrel_sdk.features.base.DynamicTool) so
                            # in-tree and external features serialize
                            # identically. ``status``/``confirmation``/
                            # ``error``/``data`` now sit top-level, so the
                            # honesty layer (summarize_tool_result_for_audit
                            # reads top-level ``status``) sees a PARTIAL instead
                            # of it being hidden under a nested ``result`` where
                            # only a derived ``success`` was visible (#F001), and
                            # command_handler renders every feature's
                            # ``!command`` from the same shape (#F002).
                            #
                            # ``success`` is retained (derived from status:
                            # OK/PARTIAL → True, ERROR → False) purely as a
                            # back-compat courtesy for the many existing readers
                            # that branch on it; ``status`` is the canonical
                            # signal going forward.
                            response = result.to_dict()
                            response["tool"] = self.name
                            response["success"] = (
                                result.status is not ToolResultStatus.ERROR
                            )
                            # ``getattr`` because the pinned SDK's ToolResult
                            # predates the ``parts`` field (#2641) — this
                            # honors it as soon as the SDK ships it, and is a
                            # no-op until then.
                            _attach_envelope_parts(
                                response, getattr(result, "parts", None), pending_parts,
                            )
                            from kestrel_sovereign.tools.effect_journal import (
                                transfer_tool_effect_result_observation,
                            )

                            transfer_tool_effect_result_observation(self.feature.agent, result, response)
                            return response

                        # Pre-migration return shape (Dict[str, Any]
                        # or other) — keep the original wrapper. The
                        # ``success: True`` here remains transport-
                        # level for un-migrated tools; the #1061
                        # bulk waves migrate them away one by one.
                        response = {
                            "success": True,
                            "result": result,
                            "tool": self.name,
                        }
                        _attach_envelope_parts(response, None, pending_parts)
                        return response

                tools.append(DynamicTool(self, method, schema_data))
        return tools
