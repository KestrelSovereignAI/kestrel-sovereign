"""Task-local identity for one top-level agent invocation.

Request cancellation has legacy agent-global state because a stop request can
arrive from another task. Provenance cannot use that mutable state: a queued
turn may observe a later request's id. This module carries the immutable
operation identity with the task that is actually executing the turn.
"""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import sys
import uuid
from contextlib import contextmanager
from contextvars import ContextVar, copy_context
from dataclasses import dataclass, field as dataclass_field
from datetime import datetime, timezone
from functools import wraps
from typing import TYPE_CHECKING, Any, AsyncIterator, Awaitable, Callable, Iterator, Mapping, TypeVar
from urllib.parse import quote, unquote_to_bytes

from kestrel_sovereign._async_ownership import await_owned_task
from kestrel_sovereign.auth import (
    caller_context_binding_scope,
    caller_context_lifetime,
    caller_context_scope,
)
from kestrel_sovereign.execution_custody import (
    bind_execution_cleanup,
    bind_execution_custody_snapshot,
    bind_execution_runtime,
    current_execution_custody,
    execution_commit_outcome,
    execution_terminal_error,
    is_execution_control_error,
    is_tool_execution_terminal_error,
    require_execution_work,
)
from kestrel_sovereign.turn_scope import turn_scoped

if TYPE_CHECKING:
    from kestrel_sovereign.tool_effect_store import ClaimFreeReadmission

MAX_INVOCATION_ID_LENGTH = 256
MAX_PROVENANCE_LOCATOR_BYTES = 8192
_HEADER_UNRESERVED = frozenset(
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-._~"
)

_current_invocation_id: ContextVar[str | None] = ContextVar(
    "kestrel_current_invocation_id",
    default=None,
)


@dataclass(slots=True)
class InvocationEffectCheckpoint:
    """Mutable state shared by every task owned by one turn."""

    completed: bool = False
    checkpointed: bool = False
    session_id: str | None = None
    #: The turn's ``ContextResult``, once it is planned. Each row the turn then
    #: stores for the assistant says what the calls made from it were sent.
    context: Any = None
    #: For each kind of approver, the id of this turn's first approval
    #: request they could answer that timed out with no answer. Once one has,
    #: that approver is not answering this turn, and the approval queue raises
    #: no further request in it that only they could answer (#4821).
    unanswered_approvals: dict[str, str] = dataclass_field(default_factory=dict)
    #: For each kind of approver, when (event-loop time) they last answered
    #: one of this turn's requests. A request that timed out while its
    #: approver was answering another does not mark them unanswered.
    approval_answered_at: dict[str, float] = dataclass_field(default_factory=dict)


_current_effect_checkpoint: ContextVar[InvocationEffectCheckpoint | None] = (
    ContextVar("kestrel_current_effect_checkpoint", default=None)
)


@contextmanager
def _bind_effect_checkpoint(state: InvocationEffectCheckpoint | None) -> Iterator[None]:
    token = _current_effect_checkpoint.set(state)
    try:
        yield
    finally:
        _current_effect_checkpoint.reset(token)


turn_scoped(
    "invocation_effect_checkpoint",
    variables=(_current_effect_checkpoint,),
    capture=lambda owner: _current_effect_checkpoint.get(),
    bind=_bind_effect_checkpoint,
)


@dataclass(frozen=True, slots=True)
class InvocationProvenance:
    """Trusted transport context bound to one top-level agent invocation.

    This is deliberately constructed by an endpoint or other trusted entry
    point, never from a tool's arguments.  Semantic producers can therefore
    record the authenticated requester and transport occurrence without
    accepting authority-bearing provenance fields from model/tool content.
    """

    actor: str | None
    source_kind: str
    source_locator: str
    received_at: str
    input_digest: str | None = None
    operation_key: str | None = None
    # Host-minted, single-use authority to re-admit this input's journal key
    # after a fenced attempt (#4091). Only the durable A2A cognition route
    # attaches it; ``request_provenance`` cannot.
    readmission: ClaimFreeReadmission | None = dataclass_field(default=None, compare=False, repr=False)
    # Who the host verified sent the input that opened this invocation: the
    # principal, channel, scheme and method (#4586). Only the dispatcher sets
    # it, from its own resolution. It attributes; it grants nothing.
    sender: Mapping[str, str] | None = dataclass_field(default=None, compare=False)


_current_invocation_provenance: ContextVar[InvocationProvenance | None] = ContextVar(
    "kestrel_current_invocation_provenance",
    default=None,
)


@contextmanager
def _bind_invocation_identity(
    identity: tuple[str | None, InvocationProvenance | None],
) -> Iterator[None]:
    invocation_id, provenance = identity
    id_token = _current_invocation_id.set(invocation_id)
    provenance_token = _current_invocation_provenance.set(provenance)
    try:
        yield
    finally:
        _current_invocation_provenance.reset(provenance_token)
        _current_invocation_id.reset(id_token)


turn_scoped(
    "invocation_identity",
    variables=(_current_invocation_id, _current_invocation_provenance),
    capture=lambda owner: (_current_invocation_id.get(), _current_invocation_provenance.get()),
    bind=_bind_invocation_identity,
)

_T = TypeVar("_T")


class InvocationCancelledError(Exception):
    """An isolated turn ended without cancelling its long-lived caller."""


class InvocationIdentityConflictError(ValueError):
    """Present retry identifiers disagree about the intended operation."""


class InvocationSelfFencedError(Exception):
    """An invocation stopped because its infrastructure lease became unsafe.

    This deliberately is not an ``InvocationCancelledError``: infrastructure
    lease loss is not evidence that an operator requested or received an
    acknowledged Stop. Durable ingress and HTTP boundaries must therefore keep
    the work retryable instead of consuming it as a terminal no-op.
    """


def _bounded_text(value: object, field: str, maximum: int, *, utf8_bytes: bool = False) -> str:
    """Share Unicode validation while keeping each field's own size contract."""
    if type(maximum) is not int or maximum <= 0:
        raise ValueError(f"{field} limit must be a positive integer")
    unit = "bytes" if utf8_bytes else "characters"
    message = f"{field} must be a non-empty string no longer than {maximum} {unit}"
    if not isinstance(value, str) or not value or (not utf8_bytes and len(value) > maximum):
        raise ValueError(message)
    try:
        encoded = value.encode("utf-8")
    except UnicodeEncodeError as error:
        raise ValueError(f"{field} must be valid Unicode text") from error
    if utf8_bytes and len(encoded) > maximum:
        raise ValueError(message)
    return value


def validate_invocation_id(value: object) -> str:
    """Return a bounded opaque invocation id or reject an invalid one."""
    return _bounded_text(value, "invocation id", MAX_INVOCATION_ID_LENGTH)


def register_request_delivery(
    agent: object,
    request_id: str,
    *,
    nested: bool,
) -> object:
    """Register an explicit delivery boundary with legacy-agent compatibility."""

    registrar = getattr(agent, "register_active_request")
    try:
        parameters = inspect.signature(registrar).parameters.values()
    except (TypeError, ValueError):
        parameters = ()
    supports_boundary = any(parameter.name == "nested" for parameter in parameters)
    if supports_boundary:
        return registrar(request_id, nested=nested)
    return registrar(request_id)


async def admit_request_operation(
    agent, request_id, operation, *, name, context=None, privacy_work_factory=None,
):
    """Accept and bind one child, or physically retire it before returning.

    Registration belongs to the caller. Even canonical callback refusal must
    leave the accepted Task reachable, and failure means ABANDONED bookkeeping
    at that caller, never a successful delivery.
    """
    from kestrel_sovereign._async_ownership import (
        OwnedTaskAdmission, capture_owned_task_lender, create_owned_task,
    )

    from .request_lifecycle import bind_request_operation_if_supported
    admission = OwnedTaskAdmission()
    try:
        if privacy_work_factory is None:
            task = create_owned_task(operation, name=name, context=context,
                                     retain_originals=True, admission=admission,
                                     lender_capture=capture_owned_task_lender())
        else:
            # Transfer only this explicitly admitted child through the held
            # native privacy frame. Copying a token cannot transfer a foreign
            # reentry mutex that the parent must retain until this child ends.
            # The factory accepts a lazy body, so a refused native start has
            # no unstarted request coroutine left outside its own inventory.
            task = privacy_work_factory(operation, context=context, admission=admission)
            task.set_name(name)
        bind_request_operation_if_supported(agent, request_id, task)
        return task
    except BaseException as opening:
        if admission.task is not None:
            cancellation_token = object()
            induced = (not admission.dispatch_refused and not admission.task.done()
                       and not admission.task.cancelling())
            if induced:
                admission.task.cancel(cancellation_token)
            outcome = await await_owned_task(admission.task)
            cleanup_error = outcome.error
            if (isinstance(cleanup_error, asyncio.CancelledError)
                and induced and cleanup_error.args == (cancellation_token,)
                and cleanup_error.__cause__ is None
                and cleanup_error.__context__ in (None, opening)
                and not is_execution_control_error(cleanup_error)):
                cleanup_error = None
            raise execution_terminal_error(
                opening, cleanup_error, outcome.cancellation,
                retain_originals=True, prefer_cancellation=True,
                isolate_control_originals=True,
            )
        raise


def retire_request_delivery(agent, request_id, *, generation=None, abandoned=False, error=None):
    """Release exactly one reference, or retain its actual registration debt."""
    from .request_lifecycle import RequestCompletionDisposition
    options = {"generation": generation} if generation is not None else {}
    if abandoned:
        options["disposition"] = RequestCompletionDisposition.ABANDONED
    try:
        agent._cleanup_cancelled_request(request_id, **options)
    except BaseException as cleanup_error:
        debt = RuntimeError("original request registration did not retire")
        debt._kestrel_native_retirement_debts = (((agent, request_id, generation), None),)
        raise execution_terminal_error(
            error, cleanup_error, debt, retain_originals=True,
            isolate_control_originals=True,
        )


def invocation_id_response_header(value: object) -> str:
    """Return an ASCII-safe representation of an accepted invocation ID.

    Invocation IDs are opaque UTF-8 strings because callers can use their own
    retry keys.  HTTP response headers, however, are Latin-1 in Starlette.  A
    percent-encoded representation preserves that opaque identity on the wire
    without turning a valid request into a post-mutation 500.  Unreserved
    ASCII IDs retain their familiar spelling.
    """
    return quote(validate_invocation_id(value), safe="-._~")


def invocation_id_from_request_header(value: object) -> str:
    """Decode the one-pass wire form used by ``X-Request-ID``.

    Request IDs are opaque Unicode *values*, while HTTP headers are an ASCII
    transport.  ``X-Request-ID`` therefore always uses RFC 3986 percent
    encoding: a client retries with the response value verbatim, and the
    server decodes it exactly once.  Body ``request_id`` / ``invocation_id`` /
    ``id`` values remain literal Unicode.

    This is deliberately not a best-effort decoder.  A literal percent in a
    header value must be sent as ``%25``; otherwise a value such as ``%E2`` is
    ambiguous between an identifier and a wire escape.  Rejecting malformed
    wire forms prevents a double-decoding or a silently forked retry key.
    """
    if not isinstance(value, str):
        raise ValueError("request-id header must be text")
    try:
        value.encode("ascii")
    except UnicodeEncodeError as error:
        raise ValueError(
            "request-id header must use ASCII percent-encoding for Unicode text"
        ) from error

    index = 0
    while index < len(value):
        character = value[index]
        if character in _HEADER_UNRESERVED:
            index += 1
            continue
        if character != "%" or (
            index + 2 >= len(value)
            or value[index + 1] not in "0123456789abcdefABCDEF"
            or value[index + 2] not in "0123456789abcdefABCDEF"
        ):
            raise ValueError(
                "request-id header must percent-encode reserved characters"
            )
        index += 3
    try:
        decoded = unquote_to_bytes(value).decode("utf-8")
    except UnicodeDecodeError as error:
        raise ValueError(
            "request-id header percent escapes must decode to valid UTF-8"
        ) from error
    return validate_invocation_id(decoded)


def invocation_log_correlation(value: object) -> str:
    """Return a non-reversible operator-log correlation for an invocation.

    Transport retry identifiers are client-controlled and can contain private
    content.  They remain opaque to application logs; this short digest lets
    operators correlate related events without persisting the identifier.
    """
    invocation_id = validate_invocation_id(value)
    return hashlib.sha256(invocation_id.encode("utf-8")).hexdigest()[:16]


def new_invocation_id() -> str:
    """Create an opaque identity for a producer without a transport id."""
    return str(uuid.uuid4())


def ensure_invocation_id(value: object = None) -> str:
    """Validate a supplied identity or generate one for a local producer."""
    return new_invocation_id() if value is None else validate_invocation_id(value)


def resolve_transport_invocation_id(
    body: Mapping[str, object] | object | None,
    header_request_id: object = None,
) -> str:
    """Require every present body alias and decoded header to name one intent.

    ``id`` remains the OpenAI-compatible alias. Body values are literal Unicode;
    the header is decoded once before comparing identities.
    """
    identities = []
    for field in ("request_id", "invocation_id", "id"):
        if isinstance(body, Mapping):
            value = body.get(field)
        else:
            value = getattr(body, field, None) if body is not None else None
        if value is not None:
            identities.append(validate_invocation_id(value))
    if header_request_id is not None:
        identities.append(invocation_id_from_request_header(header_request_id))
    if len(set(identities)) > 1:
        raise InvocationIdentityConflictError("Request identity aliases identify different operations")
    return identities[0] if identities else new_invocation_id()


def request_provenance(
    *,
    actor: object = None,
    source_kind: str,
    source_locator: str,
    source_locator_max_bytes: int = MAX_PROVENANCE_LOCATOR_BYTES,
    received_at: str | None = None,
    input_digest: str | None = None,
    operation_key: str | None = None,
) -> InvocationProvenance:
    """Create bounded, endpoint-owned provenance for the current request.

    ``actor`` is optional because a token-authenticated webhook can identify a
    trusted transport without claiming that an untrusted payload sender is the
    actor.  Endpoint code supplies the authenticated ``CallerContext``
    identity when one exists. Source locators have their own UTF-8 byte budget;
    a trusted host may supply the same declared budget as its HTTP resource.
    They are not invocation IDs and do not inherit that field's character cap.
    """
    if actor is not None and not isinstance(actor, str):
        raise ValueError("provenance actor must be text when supplied")
    if actor is not None and not actor:
        actor = None
    source_kind = validate_invocation_id(source_kind)
    source_locator = _bounded_text(source_locator, "provenance source locator",
        source_locator_max_bytes, utf8_bytes=True)
    received_at = received_at or datetime.now(timezone.utc).isoformat()
    return InvocationProvenance(
        actor=actor,
        source_kind=source_kind,
        source_locator=source_locator,
        received_at=received_at,
        input_digest=input_digest,
        operation_key=operation_key,
    )


def new_stream_delivery_id() -> str:
    """Return a server-owned delivery identity distinct from retry identity."""
    return f"stream:{uuid.uuid4()}"


def current_invocation_id() -> str | None:
    """Return the identity bound to this task, never an agent-global fallback."""
    return _current_invocation_id.get()


def current_invocation_effect_checkpoint() -> InvocationEffectCheckpoint | None:
    """Return the turn's shared completed-effect durability state, if bound."""

    return _current_effect_checkpoint.get()


def mark_current_invocation_effect_completed(
    session_id: str | None,
    *,
    checkpoint: InvocationEffectCheckpoint | None = None,
) -> None:
    """Record anti-repeat evidence for a returned or unconfirmed tool operation.

    This does not assert business success or a known external effect.
    """

    state = checkpoint or _current_effect_checkpoint.get()
    if state is not None:
        state.completed = True
        state.checkpointed = False
        if state.session_id is None:
            state.session_id = session_id


def set_current_invocation_context(context: Any) -> None:
    """Name the planned context that the turn's assistant rows report on."""

    state = _current_effect_checkpoint.get()
    if state is not None:
        state.context = context


def record_unanswered_approval(answerer: str, request_id: str) -> None:
    """Record that a request ``answerer`` could answer went unanswered.

    Only the first per answerer is kept: it is the one a later refusal names.
    """

    state = _current_effect_checkpoint.get()
    if state is not None:
        state.unanswered_approvals.setdefault(answerer, request_id)


def current_unanswered_approval(answerer: str) -> str | None:
    """The current turn's first unanswered request ``answerer`` could answer."""

    state = _current_effect_checkpoint.get()
    return None if state is None else state.unanswered_approvals.get(answerer)


def record_approval_answered(answerer: str, at: float) -> None:
    """Record that ``answerer`` decided one of the current turn's requests at ``at``.

    They are answering, so an earlier mark that they were not is dropped.
    """

    state = _current_effect_checkpoint.get()
    if state is not None:
        state.approval_answered_at[answerer] = at
        state.unanswered_approvals.pop(answerer, None)


def approval_answered_since(answerer: str, since: float) -> bool:
    """Whether ``answerer`` decided one of the current turn's requests at or after ``since``."""

    state = _current_effect_checkpoint.get()
    if state is None or answerer not in state.approval_answered_at:
        return False
    return state.approval_answered_at[answerer] >= since


def mark_current_invocation_effect_checkpointed() -> None:
    """Record that the turn's completed effects now have durable evidence."""

    state = _current_effect_checkpoint.get()
    if state is not None and state.completed:
        state.checkpointed = True


def current_invocation_provenance() -> InvocationProvenance | None:
    """Return task-local trusted request provenance, if the entry point bound it."""
    return _current_invocation_provenance.get()


@contextmanager
def _exact_invocation_scope(
    invocation_id: str,
    provenance: InvocationProvenance | None,
    effect_checkpoint: InvocationEffectCheckpoint | None = None,
) -> Iterator[str]:
    """Bind an already-resolved identity and an exact provenance value."""

    with (
        _bind_invocation_identity((invocation_id, provenance)),
        _bind_effect_checkpoint(effect_checkpoint or InvocationEffectCheckpoint()),
    ):
        yield invocation_id


@contextmanager
def invocation_scope(
    invocation_id: object = None,
    *,
    provenance: InvocationProvenance | None = None,
) -> Iterator[str]:
    """Bind one validated identity for the current async task and its awaits."""
    if provenance is not None and not isinstance(provenance, InvocationProvenance):
        raise TypeError("invocation provenance must be endpoint-owned InvocationProvenance")
    effective_id = ensure_invocation_id(invocation_id)
    effective_provenance = (
        provenance
        if provenance is not None
        else _current_invocation_provenance.get()
    )
    with _exact_invocation_scope(effective_id, effective_provenance):
        yield effective_id


def bind_async_invocation(
    parameter: str,
    *,
    track_request_lifecycle: bool = False,
) -> Callable[[Callable[..., Awaitable[_T]]], Callable[..., Awaitable[_T]]]:
    """Bind/generate ``parameter`` for an async top-level turn method.

    ``track_request_lifecycle`` makes the decorated method the canonical
    inventory boundary for every transport that calls it. This avoids a Stop
    implementation that works only for endpoints which remembered to install
    their own lifecycle wrapper.

    A caller_binding argument borrows the original revocable endpoint lifetime.
    A caller argument owns a new endpoint lifetime. They cannot both confer
    authority on the same invocation.
    """
    def decorate(function: Callable[..., Awaitable[_T]]) -> Callable[..., Awaitable[_T]]:
        signature = inspect.signature(function)

        @wraps(function)
        async def wrapped(*args: Any, **kwargs: Any) -> _T:
            bound = signature.bind_partial(*args, **kwargs)
            if "caller_binding" in bound.arguments:
                if bound.arguments.get("caller") is not None:
                    raise TypeError("An invocation requires one original caller binding or caller, not both")
                caller_scope = caller_context_binding_scope(bound.arguments["caller_binding"])
            else:
                caller_scope = caller_context_scope(bound.arguments.get("caller"))
            with invocation_scope(
                bound.arguments.get(parameter),
                provenance=bound.arguments.get("invocation_provenance"),
            ) as invocation_id, caller_scope, bind_execution_runtime(args[0] if args else None):
                bound.arguments[parameter] = invocation_id
                lifecycle_owner = args[0] if args else None

                async def invoke_governed():
                    require_execution_work(lifecycle_owner)
                    result = await function(*bound.args, **bound.kwargs)
                    require_execution_work(lifecycle_owner)
                    return result
                registered = False
                registered_generation = None
                cleanup_abandoned = False
                isolated_operation: asyncio.Task[Any] | None = None
                caller_task = asyncio.current_task()
                caller_cancellation_baseline = (
                    caller_task.cancelling() if caller_task is not None else 0
                )

                async def checkpoint_completed_effects() -> None:
                    state = _current_effect_checkpoint.get()
                    if (
                        state is None
                        or not state.completed
                        or state.checkpointed
                        or lifecycle_owner is None
                    ):
                        return
                    checkpoint = getattr(
                        lifecycle_owner,
                        "_persist_completed_tool_stop_checkpoint",
                        None,
                    )
                    if not callable(checkpoint):
                        raise RuntimeError("completed-effect checkpoint is unavailable")
                    await checkpoint(
                        session_id=state.session_id,
                        request_id=invocation_id,
                    )
                    state.checkpointed = True

                async def preserve_failed_effects(error: BaseException) -> None:
                    nonlocal cleanup_abandoned
                    if is_tool_execution_terminal_error(error):
                        # Terminal uncertainty can arrive during owned
                        # cleanup, before a tool marks completion. Retain the
                        # exact lifecycle identity without acknowledging Stop.
                        cleanup_abandoned = True
                    if execution_commit_outcome(error) is not None:
                        return
                    state = _current_effect_checkpoint.get()
                    if state is None or not state.completed or state.checkpointed:
                        return
                    try:
                        with bind_execution_cleanup(lifecycle_owner):
                            await checkpoint_completed_effects()
                    except BaseException as checkpoint_error:
                        # A completed effect without durable anti-repeat
                        # evidence remains unresolved, not a clean failure.
                        # Keep irreversible evidence from either failure;
                        # an ordinary turn error is not rollback proof for
                        # its failed checkpoint. Never reopen ordinary work.
                        cleanup_abandoned = True
                        error.add_note(
                            "completed-effect checkpoint remains unresolved: "
                            f"{type(checkpoint_error).__name__}"
                        )
                        terminal = execution_terminal_error(error, checkpoint_error)
                        if terminal is not error:
                            raise terminal

                if track_request_lifecycle and lifecycle_owner is not None:
                    register = getattr(
                        type(lifecycle_owner),
                        "register_active_request",
                        None,
                    )
                    if callable(register):
                        generation = register_request_delivery(
                            lifecycle_owner,
                            invocation_id,
                            nested=True,
                        )
                        if type(generation) is int:
                            registered_generation = generation
                        registered = True
                try:
                    if registered:
                        await_admission = getattr(
                            type(lifecycle_owner),
                            "await_durable_request_admission",
                            None,
                        )
                        if callable(await_admission) and not await await_admission(
                            lifecycle_owner, invocation_id
                        ):
                            raise InvocationCancelledError(
                                "invocation was stopped before durable admission "
                                f"({invocation_log_correlation(invocation_id)})"
                            )
                        parent_context = copy_context()
                        operation_context = parent_context.copy()
                        from kestrel_sovereign.storage.privacy_wrapper import (
                            capture_transition_lock_reentry,
                        )

                        privacy_work_factory = None
                        if capture_transition_lock_reentry(lifecycle_owner) is not None:
                            privacy_work_factory = (
                                lifecycle_owner._get_privacy_transition_lock()
                                .capture_native_work_factory(acquire_span=False)
                            )
                        dispatcher = getattr(lifecycle_owner, "dispatcher", None)
                        lock_manager = getattr(dispatcher, "lock_manager", None)
                        if lock_manager is None:
                            get_lock_manager = getattr(
                                type(lifecycle_owner),
                                "_get_lock_manager",
                                None,
                            )
                            if callable(get_lock_manager):
                                lock_manager = get_lock_manager(lifecycle_owner)
                        delegate_lock_ownership = getattr(
                            lock_manager,
                            "delegate_current_task_ownership",
                            None,
                        )
                        if callable(delegate_lock_ownership):
                            delegate_lock_ownership(operation_context)

                        capture_transition_delegation = getattr(
                            type(lifecycle_owner),
                            "_capture_committed_feature_transition_delegation",
                            None,
                        )
                        transition_delegation = (
                            capture_transition_delegation(lifecycle_owner)
                            if callable(capture_transition_delegation)
                            else None
                        )

                        async def run_isolated_operation() -> _T:
                            # A streamed command has already linearized Hold in
                            # the generator owner. Transfer that exact snapshot
                            # only to this explicitly created execution task;
                            # arbitrary child tasks still perform a fresh read.
                            from kestrel_sovereign.hold.enforcement import (
                                _adopt_source_disposition_owner,
                                _adopt_turn_admission_snapshot,
                            )

                            with _adopt_turn_admission_snapshot(
                                lifecycle_owner,
                                from_task=caller_task,
                            ), _adopt_source_disposition_owner(
                                lifecycle_owner,
                                from_task=caller_task,
                            ):
                                if transition_delegation is None:
                                    return await invoke_governed()
                                bind_transition_delegation = getattr(
                                    type(lifecycle_owner),
                                    "_bind_committed_feature_transition_delegation",
                                    None,
                                )
                                if not callable(bind_transition_delegation):
                                    raise TypeError(
                                        "committed feature-transition authority "
                                        "cannot be delegated"
                                    )
                                with bind_transition_delegation(
                                    lifecycle_owner,
                                    transition_delegation,
                                ):
                                    return await invoke_governed()

                        try:
                            isolated_operation = await admit_request_operation(
                                lifecycle_owner, invocation_id,
                                (run_isolated_operation if privacy_work_factory is not None
                                 else run_isolated_operation()),
                                name=(
                                    "invocation-turn:"
                                    f"{invocation_log_correlation(invocation_id)}"
                                ),
                                context=operation_context,
                                privacy_work_factory=privacy_work_factory,
                            )
                        except BaseException:
                            cleanup_abandoned = True
                            raise
                        try:
                            from kestrel_sovereign._async_ownership import (
                                owned_native_completion,
                                owned_native_wait,
                            )
                            with owned_native_completion(isolated_operation):
                                async with owned_native_wait((isolated_operation,)):
                                    result = await isolated_operation
                            require_execution_work(lifecycle_owner)
                            # ``Task.cancel()`` is a no-op once the isolated
                            # child has produced a result.  Stop can linearize
                            # in the narrow window between that completion and
                            # this owner resuming, so re-read the exact active
                            # generation before publishing normal output.  No
                            # await follows this check: another request cannot
                            # interleave between the verdict and return.
                            is_cancelled = getattr(
                                type(lifecycle_owner),
                                "is_request_cancelled",
                                None,
                            )
                            if callable(is_cancelled) and is_cancelled(
                                lifecycle_owner, invocation_id
                            ):
                                is_self_fenced = getattr(
                                    type(lifecycle_owner),
                                    "is_request_self_fenced",
                                    None,
                                )
                                cancellation_error = (
                                    InvocationSelfFencedError
                                    if callable(is_self_fenced)
                                    and is_self_fenced(
                                        lifecycle_owner, invocation_id
                                    )
                                    else InvocationCancelledError
                                )
                                raise cancellation_error(
                                    "isolated invocation was stopped after "
                                    "operation completion "
                                    f"({invocation_log_correlation(invocation_id)})"
                                )
                            return result
                        except asyncio.CancelledError as error:
                            # Cancellation is a carrier, not rollback proof.
                            # Preserve native irreversible/control evidence
                            # before checkpointing or classifying typed Stop.
                            if is_tool_execution_terminal_error(error):
                                raise
                            # An adapter/tool batch may have returned normally
                            # before cancellation lands at a later await in the
                            # turn.  The mutable checkpoint state is shared with
                            # every owned child task, so this top-level boundary
                            # closes that post-effect/pre-response window too.
                            await checkpoint_completed_effects()
                            if (
                                caller_task is not None
                                and caller_task.cancelling()
                                > caller_cancellation_baseline
                            ):
                                raise error
                            is_self_fenced = getattr(
                                type(lifecycle_owner),
                                "is_request_self_fenced",
                                None,
                            )
                            cancellation_error = (
                                InvocationSelfFencedError
                                if callable(is_self_fenced)
                                and is_self_fenced(
                                    lifecycle_owner, invocation_id
                                )
                                else InvocationCancelledError
                            )
                            raise cancellation_error(
                                "isolated invocation was cancelled "
                                f"({invocation_log_correlation(invocation_id)})"
                            ) from error
                        finally:
                            # A normal ``await function(...)`` shares ContextVar
                            # updates with its caller. Isolating the cancellable
                            # task must preserve that contract (notably the
                            # constitution-injection audit read immediately
                            # after process_input returns).
                            missing = object()
                            for variable in operation_context:
                                child_value = operation_context.get(
                                    variable, missing
                                )
                                parent_value = parent_context.get(
                                    variable, missing
                                )
                                if (
                                    child_value is not missing
                                    and child_value != parent_value
                                ):
                                    variable.set(child_value)
                    return await invoke_governed()
                except (InvocationCancelledError, InvocationSelfFencedError) as error:
                    # The isolated child cooperatively unwound after Stop or a
                    # lease self-fence. Its cancellation is a successful
                    # lifecycle cleanup, not abandonment. Keep the typed errors
                    # distinct so callers retry only the infrastructure case.
                    await preserve_failed_effects(error)
                    raise
                except BaseException as error:
                    if registered and not cleanup_abandoned:
                        request_cancelled = getattr(
                            type(lifecycle_owner),
                            "is_request_cancelled",
                            None,
                        )
                        try:
                            terminal_without_cleanup_debt = bool(
                                isolated_operation is not None
                                and isolated_operation.done()
                                and (
                                    isinstance(error, asyncio.CancelledError)
                                    or isolated_operation.cancelling() == 0
                                )
                            )
                            if (
                                terminal_without_cleanup_debt
                            ):
                                # Stop may land after the child has already
                                # returned or failed, or a disconnect may race
                                # its terminal state. A completed task with no
                                # cancellation request has already run its
                                # cleanup; the later marker cannot turn an
                                # ordinary terminal failure into abandonment.
                                # A cancellation-driven non-CancelledError
                                # retains ``Task.cancelling() > 0`` and remains
                                # cleanup debt below.
                                cleanup_abandoned = False
                            else:
                                cleanup_abandoned = bool(
                                    callable(request_cancelled)
                                    and request_cancelled(
                                        lifecycle_owner, invocation_id
                                    )
                                )
                        except Exception:
                            # Never hide the turn's original failure. A broken
                            # cancellation predicate is conservatively treated
                            # as failed cleanup.
                            cleanup_abandoned = True
                    await preserve_failed_effects(error)
                    raise
                finally:
                    if registered:
                        retire_request_delivery(
                            lifecycle_owner, invocation_id, generation=registered_generation,
                            abandoned=cleanup_abandoned, error=sys.exception(),
                        )

        return wrapped

    return decorate


def bind_async_generator_invocation(
    parameter: str,
    *,
    track_request_lifecycle: bool = False,
) -> Callable[[Callable[..., AsyncIterator[_T]]], Callable[..., AsyncIterator[_T]]]:
    """Bind/generate ``parameter`` for an async-generator top-level turn.

    Streaming ``request_id`` also drives legacy UI/cancellation routing.  Its
    absence intentionally remains observable to preserve that fallback; use
    the task-local context for provenance without injecting a generated value
    into the method unless the caller explicitly asks for it.
    """
    def decorate(
        function: Callable[..., AsyncIterator[_T]],
    ) -> Callable[..., AsyncIterator[_T]]:
        signature = inspect.signature(function)

        @wraps(function)
        async def wrapped(*args: Any, **kwargs: Any) -> AsyncIterator[_T]:
            bound = signature.bind_partial(*args, **kwargs)
            # Do not hold ContextVar tokens across an outward ``yield``. The
            # consumer is allowed to close this iterator from a cancellation-
            # safe owner task; resetting a token created by the original task
            # from that closer's Context raises ValueError and can falsely make
            # request cleanup look complete. Bind only while advancing or
            # closing the underlying generator, and retain one effective id and
            # provenance for every advance even if different tasks drive it.
            effective_id = ensure_invocation_id(bound.arguments.get(parameter))
            supplied_provenance = bound.arguments.get("invocation_provenance")
            if supplied_provenance is not None and not isinstance(
                supplied_provenance, InvocationProvenance
            ):
                raise TypeError(
                    "invocation provenance must be endpoint-owned "
                    "InvocationProvenance"
                )
            effective_provenance = (
                supplied_provenance
                if supplied_provenance is not None
                else _current_invocation_provenance.get()
            )
            lifecycle_owner = args[0] if args else None
            registered = False
            cleanup_abandoned = False
            effect_checkpoint = InvocationEffectCheckpoint()
            admitted_custody = ()

            async def checkpoint_completed_effects() -> None:
                if (
                    not effect_checkpoint.completed
                    or effect_checkpoint.checkpointed
                    or lifecycle_owner is None
                ):
                    return
                checkpoint = getattr(
                    lifecycle_owner,
                    "_persist_completed_tool_stop_checkpoint",
                    None,
                )
                if not callable(checkpoint):
                    raise RuntimeError("completed-effect checkpoint is unavailable")
                persistence = asyncio.create_task(
                    checkpoint(
                        session_id=effect_checkpoint.session_id,
                        request_id=effective_id,
                    ),
                    name=(
                        "stream-effect-checkpoint:"
                        f"{invocation_log_correlation(effective_id)}"
                    ),
                )
                outcome = await await_owned_task(persistence)
                if outcome.error is not None:
                    if outcome.cancellation is not None:
                        outcome.error.add_note(
                            "caller cancellation remained pending while the "
                            "required streaming effect checkpoint failed"
                        )
                    raise outcome.error
                effect_checkpoint.checkpointed = True
                if outcome.cancellation is not None:
                    raise outcome.cancellation

            if track_request_lifecycle and lifecycle_owner is not None:
                register = getattr(
                    type(lifecycle_owner),
                    "register_active_request",
                    None,
                )
                if callable(register):
                    with bind_execution_runtime(lifecycle_owner):
                        admitted_custody = current_execution_custody(lifecycle_owner)
                        register(lifecycle_owner, effective_id)
                        registered = True
            iterator = None
            with caller_context_lifetime(
                bound.arguments.get("caller")
            ) as caller_binding:
                try:
                    if registered:
                        await_admission = getattr(
                            type(lifecycle_owner),
                            "await_durable_request_admission",
                            None,
                        )
                        with bind_execution_custody_snapshot(admitted_custody), bind_execution_runtime(lifecycle_owner):
                            if callable(await_admission) and not await await_admission(
                                lifecycle_owner, effective_id
                            ):
                                raise InvocationCancelledError(
                                    "streaming invocation was stopped before durable "
                                    "admission "
                                    f"({invocation_log_correlation(effective_id)})"
                                )
                            require_execution_work(lifecycle_owner)
                    iterator = function(*bound.args, **bound.kwargs)
                    while True:
                        with _exact_invocation_scope(
                            effective_id,
                            effective_provenance,
                            effect_checkpoint,
                        ), caller_context_binding_scope(caller_binding), bind_execution_custody_snapshot(admitted_custody), bind_execution_runtime(lifecycle_owner):
                            admitted_custody = current_execution_custody(lifecycle_owner)
                            try:
                                item = await anext(iterator)
                            except StopAsyncIteration:
                                require_execution_work(lifecycle_owner)
                                return
                            require_execution_work(lifecycle_owner)
                        yield item
                finally:
                    active_error = sys.exception()
                    source_close_error = None
                    if active_error is not None and is_tool_execution_terminal_error(active_error):
                        cleanup_abandoned = True
                    try:
                        with _exact_invocation_scope(
                            effective_id,
                            effective_provenance,
                            effect_checkpoint,
                        ), caller_context_binding_scope(caller_binding), bind_execution_cleanup(lifecycle_owner, admitted_custody):
                            try:
                                close_iterator = getattr(iterator, "aclose", None)
                                if callable(close_iterator):
                                    await close_iterator()
                            except BaseException as close_error:
                                source_close_error = close_error
                                if is_tool_execution_terminal_error(close_error):
                                    cleanup_abandoned = True
                                raise execution_terminal_error(active_error, source_close_error)
                            finally:
                                try:
                                    await checkpoint_completed_effects()
                                except BaseException as checkpoint_error:
                                    cleanup_abandoned = cleanup_abandoned or (
                                        effect_checkpoint.completed
                                        and not effect_checkpoint.checkpointed
                                    )
                                    raise execution_terminal_error(
                                        active_error, source_close_error, checkpoint_error
                                    )
                    finally:
                        if registered:
                            if cleanup_abandoned:
                                from .request_lifecycle import (
                                    RequestCompletionDisposition,
                                )

                                lifecycle_owner._cleanup_cancelled_request(
                                    effective_id,
                                    disposition=(
                                        RequestCompletionDisposition.ABANDONED
                                    ),
                                )
                            else:
                                lifecycle_owner._cleanup_cancelled_request(effective_id)

        return wrapped

    return decorate
