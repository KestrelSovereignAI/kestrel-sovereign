"""Revocable turn ownership and one acknowledged boundary for tool effects."""

from __future__ import annotations

import asyncio
from contextlib import AbstractAsyncContextManager, ExitStack, contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass, field
import hashlib
import inspect
import logging
from typing import Any, Awaitable, Callable, Iterator

from kestrel_sovereign.a2a.media import encode_inline_json

from kestrel_sdk.resources import ResourceConflict, observed_outcome_unknown
from kestrel_sdk.tools.result import ToolResult, ToolResultStatus
from kestrel_sovereign._async_ownership import await_owned_task
from kestrel_sovereign.execution_custody import (
    execution_cleanup_debts, execution_commit_outcome, execution_evidence_carriers,
    execution_observation_error, require_execution_work, is_tool_execution_terminal_error,
)
from kestrel_sovereign.tool_effect_errors import (
    ToolEffectInputRequired as ToolEffectInputRequired,
    ToolEffectJournalUnavailable as ToolEffectJournalUnavailable,
    ToolEffectOutcomeUnconfirmed as ToolEffectOutcomeUnconfirmed,
    ToolEffectPrivacyRefused as ToolEffectPrivacyRefused,
    ToolEffectUncertaintySite,
    ToolInputSuspended as ToolInputSuspended,
)
from kestrel_sovereign.tool_effect_store import (
    ClaimFreeReadmission, ToolEffectAttempt, ToolEffectClaim,
    ToolEffectReconciliationRequired, ToolEffectStore,
)
from kestrel_sovereign.tools.effect_failures import (
    carried_uncertainty_sites, describe_uncertainty_site, tool_registration_name,
)
from kestrel_sovereign.tools.execution_outcome import TOOL_OUTCOME_UNCONFIRMED
from kestrel_sovereign.turn_scope import turn_scoped


logger = logging.getLogger(__name__)


TOOL_INPUT_REQUIRED_MESSAGE = 'A tool is waiting for operator input. No final result has been received.'


def tool_input_suspension(error: BaseException | None) -> ToolInputSuspended | None:
    """Read original input control without overriding native terminal failures."""
    from kestrel_sovereign.execution_custody import is_execution_control_error

    if is_execution_control_error(error) or requires_tool_effect_reconciliation(error):
        return None
    nodes = tuple(execution_evidence_carriers(error))
    found = [node for node in nodes if issubclass(type(node), ToolInputSuspended)]
    if not found:
        return None
    for node in nodes:
        if issubclass(type(node), (ToolInputSuspended, BaseExceptionGroup)):
            continue
        # An independent cancellation/failure is not a successful suspension.
        # Read the native descriptor, never an application exception hook.
        if (not issubclass(type(node), Exception)
                or BaseException.__cause__.__get__(node) is None):
            return None
    original = found[0]
    if any(node.turn is not original.turn or node.completed is not original.completed for node in found):
        raise ToolEffectJournalUnavailable('Input suspensions belong to different original providers')
    return original


def requires_tool_effect_reconciliation(error: BaseException | None) -> bool:
    """Native ACK/retirement uncertainty also fences pre-body journal work."""
    return bool(observed_outcome_unknown(error)
        or execution_commit_outcome(error) is not None or execution_cleanup_debts(error))


def is_known_tool_conflict(error: BaseException | None) -> bool:
    """A conflict a started tool raised instead of returning: a known refusal.

    The effect journal settles it ``RETURNED_ERROR``, not ``UNCONFIRMED``. A
    terminal conflict is excluded: it carries its own uncertainty or control.
    """
    return (error is not None and issubclass(type(error), ResourceConflict)
        and not is_tool_execution_terminal_error(error))


def _requires_original_terminal_error(error: BaseException | None) -> bool:
    return ((error is not None and not isinstance(error, Exception))
        or is_tool_execution_terminal_error(error)
        or any(issubclass(type(item), asyncio.CancelledError)
            for item in execution_evidence_carriers(error)))


_EFFECT_BOUNDARY_DECLARATION = '_kestrel_tool_effect_boundary'


@dataclass(eq=False, repr=False)
class ToolEffectBoundary:
    """Where one call of a declaring tool may begin its effect (#4096, R11).

    A tool declares a boundary with :func:`declares_effect_boundary` and marks
    it with :func:`mark_tool_effect_boundary` at the last point before its
    first side effect. Nothing it does before the mark may be able to cause
    the effect later without a new call: a queued job, a deferred execution or
    an approval whose grant runs the effect goes after the mark.
    """

    marked: bool = False


def declares_effect_boundary(func):
    """Declare that a ``@tool`` method marks its effect boundary.

    The declaration belongs to the tool selected for a call, so code the tool
    calls cannot declare a boundary for it. It takes effect only on a door
    that passes the boundary to :func:`execute_tool_effect` (today only the
    direct-tool door). An undeclared tool, or a declared one run through any
    other door, keeps the original rule: any ordinary failure raised after its
    handler started is an uncertain effect.
    """
    setattr(func, _EFFECT_BOUNDARY_DECLARATION, True)
    return func


def method_declares_effect_boundary(func) -> bool:
    """Whether a ``@tool`` method (or its bound method) declared a boundary."""
    return getattr(func, _EFFECT_BOUNDARY_DECLARATION, False) is True


def tool_effect_boundary(tool: object) -> ToolEffectBoundary | None:
    """A new boundary for one call of ``tool``, or None when it declares none."""
    return ToolEffectBoundary() if getattr(tool, 'declares_effect_boundary', False) is True else None


def refused_before_effect(boundary: ToolEffectBoundary | None, error: BaseException | None) -> bool:
    """Whether a raised ``error`` is a known failure because the effect never began.

    Only a declared boundary that was not marked qualifies, and never by the
    error's type: an ``OSError`` can come from either side of an effect.
    Cancellation, terminal errors and errors that carry reconciliation
    evidence keep their original classification.
    """
    return (boundary is not None and not boundary.marked and error is not None
        and not _requires_original_terminal_error(error)
        and not requires_tool_effect_reconciliation(error))


def _record_uncertainty_site(turn, phase: str, *, claim: ToolEffectClaim | None = None,
        claim_state: str | None = None, registration: object = None) -> ToolEffectUncertaintySite:
    """Keep where an uncertainty was recorded beside the turn's fence (#4712)."""
    site = ToolEffectUncertaintySite(
        phase, turn.attempt.attempt_id,
        claim.claim_id if claim is not None else None, claim_state,
        tool_registration_name(registration),
    )
    turn.uncertainty_sites.append(site)
    return site


def _record_uncertain_effect(turn, error: BaseException, *, phase: str,
        claim: ToolEffectClaim | None = None, claim_state: str | None = None,
        registration: object = None,
        message: str = 'tool_effect_outcome_unconfirmed') -> BaseException:
    """Retain the original cause once, independently of acknowledged claims.

    Each newly recorded uncertainty also records its site (#4712), whether or
    not the error is wrapped: the transport that ends the turn names it
    without reading the error's content. An original terminal error is
    retained unwrapped and undecorated. The instance the journal raises to end
    the turn carries its site instead or, when the turn ends on that original
    terminal, the turn's close logs it.
    """
    wrapper = None
    if not _requires_original_terminal_error(error):
        original = error
        error = wrapper = ToolEffectOutcomeUnconfirmed(message)
        error.__cause__ = original
    if not any(item is error for item in turn.unconfirmed):
        turn.unconfirmed.append(error)
        # The journal's own end of a turn, observed again (its turn_terminal),
        # is no new uncertainty: the sites it carries are already recorded.
        if not carried_uncertainty_sites(error):
            site = _record_uncertainty_site(turn, phase, claim=claim, claim_state=claim_state,
                registration=registration)
            if wrapper is not None:
                wrapper.sites = (site,)
    return error


def _turn_outcome_unconfirmed(turn) -> ToolEffectOutcomeUnconfirmed:
    """The journal's own end of an uncertain turn, naming every recorded site."""
    unconfirmed = ToolEffectOutcomeUnconfirmed('tool_effect_outcome_unconfirmed')
    unconfirmed.sites = tuple(turn.uncertainty_sites)
    return unconfirmed


def _log_uncarried_uncertainty(turn, terminal: BaseException) -> None:
    """Name this attempt's sites that an original terminal cannot carry (#4712).

    A terminal the journal must keep unchanged (execution control,
    cancellation, an unwrapped reconciliation-required error) has no
    journal-made carrier for the sites it recorded, so they are logged here
    in the same content-free terms the transports use.
    """
    carried = [site for carrier in execution_evidence_carriers(terminal)
               for site in carried_uncertainty_sites(carrier)]
    missing = [site for site in turn.uncertainty_sites
               if site.attempt_id == turn.attempt.attempt_id
               and not any(site is prior for prior in carried)]
    if missing:
        logger.error("Tool-effect attempt ended on an original terminal with uncertain effects: %s",
            '; '.join(describe_uncertainty_site(site) for site in missing))


def _record_terminal_uncertainty(turn, error: BaseException | None) -> None:
    """Publish this journal's own terminal to its original input's live fence."""
    if requires_tool_effect_reconciliation(error):
        _record_uncertain_effect(turn, error, phase='turn_terminal')


def record_tool_effect_completion_failure(owner, error: BaseException) -> BaseException:
    """Fence failed delivery without rewriting an acknowledged effect/audit."""
    turn = current_tool_effect_turn(owner)
    if turn is None:
        raise ToolEffectJournalUnavailable('tool_effect_attempt_unavailable') from error
    return _record_uncertain_effect(turn, error, phase='completion_failure',
        message=TOOL_OUTCOME_UNCONFIRMED)


def capture_tool_effect_completion_failure():
    """Retain the original journal's failure publisher before reader handoff.

    Publishing failure grants no work authority and never opens a new journal.
    The native callback lifetime must settle before this original journal seals.
    """
    turn = _current_turn.get()
    if turn is None:
        return None

    def record(error):
        return _record_uncertain_effect(turn, error, phase='completion_failure',
            message=TOOL_OUTCOME_UNCONFIRMED)

    return record


def logical_operation_key(value: object) -> str:
    """Encode opaque transport keys once without narrowing their wire domain."""
    encoded = encode_inline_json(["kestrel-tool-effect-client-key-v2", value], sort_keys=True)
    return hashlib.sha256(encoded).hexdigest()


def require_persistent_tool_effects(owner: Any) -> ToolEffectStore:
    """Refuse before approval prompts as well as immediately before claims."""
    if owner is None:
        raise ToolEffectJournalUnavailable("tool_effect_journal_unavailable")
    privacy = owner.privacy_config
    if privacy is None or not privacy.allows_persistent_storage():
        raise ToolEffectPrivacyRefused("tool_effect_privacy_mode_refused")
    store = owner.tool_effect_store
    if not isinstance(store, ToolEffectStore) or not store.initialized:
        raise ToolEffectJournalUnavailable("tool_effect_journal_unavailable")
    return store


@dataclass(eq=False)
class ToolEffectTurn:
    """One live generation, shared with owned readers and nested tool calls."""

    owner: Any
    store: ToolEffectStore
    attempt: ToolEffectAttempt
    invocation_id: str
    generation: int | None = None
    live: bool = True
    closing: bool = False
    pending: dict[asyncio.Future, asyncio.Task] = field(default_factory=dict)
    unconfirmed: list[BaseException] = field(default_factory=list)
    # Where each uncertainty was recorded (#4712); shared like ``unconfirmed``.
    uncertainty_sites: list[ToolEffectUncertaintySite] = field(default_factory=list)
    operator_input_refs: list[str] = field(default_factory=list)

    privacy_lock: Any = field(init=False, repr=False)
    privacy_scope: Any = field(init=False, repr=False)
    owns_privacy_scope: bool = field(init=False, repr=False)
    native_root: asyncio.Task = field(init=False, repr=False)
    _closed_confirmed: bool = field(default=False, init=False, repr=False)

    def __post_init__(self):
        native_root = asyncio.current_task()
        if native_root is None:
            raise RuntimeError("tool effect journal requires its original admitting Task")
        self.native_root = native_root
        self.privacy_lock = self.owner._get_privacy_transition_lock()
        self.privacy_scope, self.owns_privacy_scope = self.privacy_lock.begin_native_scope(self)

    def require_live(self, owner: Any) -> None:
        if self.owner is not owner or not self.live:
            raise ToolEffectJournalUnavailable("tool_effect_attempt_retired")
        if self.closing:
            from kestrel_sovereign.execution_custody import ExecutionAuthorityError
            try:
                self.privacy_lock.require_native_scope(self.privacy_scope,
                    retained_owners=self.pending.values())
            except ExecutionAuthorityError as error:
                raise ToolEffectJournalUnavailable("tool_effect_attempt_retired") from error

    def require_confirmed(self) -> None:
        """An uncertain effect cannot be followed by ordinary turn output."""
        if not self.unconfirmed:
            control = self.privacy_lock.native_scope_control(
                self.privacy_scope, root=self.native_root)
            if requires_tool_effect_reconciliation(control):
                _record_uncertain_effect(self, control, phase='native_scope')
        if self.unconfirmed:
            raise _turn_outcome_unconfirmed(self) from self.unconfirmed[0]

    def require_effect_admission(self) -> None:
        self.require_confirmed()
        if self.operator_input_refs:
            raise ToolEffectInputRequired(TOOL_INPUT_REQUIRED_MESSAGE)

    async def close(self, error: BaseException | None = None) -> None:
        """Join original claimants before closing admission; never cancel them."""
        from kestrel_sovereign._async_ownership import bind_owned_coordinator
        with bind_owned_coordinator(self.privacy_lock):
            self.closing = True
            if self.owns_privacy_scope:
                self.privacy_scope.closing = True
            terminal = error
            finished = False
            try:
                # Publish before the first cleanup await: a nested consumer
                # cannot catch its own terminal and resume an unfenced parent.
                _record_terminal_uncertainty(self, terminal)
                while self.pending:
                    for completion, executor in tuple(self.pending.items()):
                        from kestrel_sovereign._async_ownership import owned_native_wait
                        async with owned_native_wait((executor,)):
                            outcome = await await_owned_task(completion)
                        self.pending.pop(completion, None)
                        terminal = execution_observation_error(
                            terminal, outcome.error, outcome.cancellation,
                            prefer_cancellation=isinstance(terminal, asyncio.CancelledError),
                        )
                # Required pre-claim audit/completion work may have no business
                # claim in pending. Its original native owners must settle
                # BEFORE the fixed terminal writer captures the uncertainty.
                # Keep borrowed outer privacy backing live for that writer.
                terminal = await self.privacy_lock.join_native_scope(
                    self.privacy_scope, terminal, root=self.native_root)
                _record_terminal_uncertainty(self, terminal)
                try:
                    async with self.owner._get_durable_persistence_gate().shared_lock():
                        privacy = self.owner.privacy_config
                        if privacy is None:
                            raise ToolEffectJournalUnavailable("tool_effect_journal_unavailable")
                        if privacy.allows_persistent_storage():
                            uncertain = bool(self.unconfirmed)
                            await self.store.finish(self.attempt, unconfirmed=uncertain)
                            finished = not uncertain
                except BaseException as finish_error:
                    _record_terminal_uncertainty(self, finish_error)
                    terminal = execution_observation_error(terminal, finish_error,
                        prefer_cancellation=isinstance(terminal, asyncio.CancelledError))
                # Keep original terminals and uncertain effects in one finite
                # envelope without decorating either source's graph. A synthetic
                # unknown classification is only for turns without a terminal.
                protected = _requires_original_terminal_error(terminal)
                if self.unconfirmed and protected:
                    terminal = execution_observation_error(terminal, *self.unconfirmed,
                        prefer_cancellation=isinstance(terminal, asyncio.CancelledError))
                if self.unconfirmed and not protected:
                    unknown = _turn_outcome_unconfirmed(self)
                    unknown.__cause__ = execution_observation_error(terminal, *self.unconfirmed,
                        prefer_cancellation=isinstance(terminal, asyncio.CancelledError))
                    terminal = unknown
            finally:
                self.live = False
                if self.owns_privacy_scope:
                    try:
                        await self.privacy_lock.close_native_scope(self.privacy_scope, terminal)
                    except BaseException as retirement_error:
                        terminal = execution_observation_error(terminal, retirement_error,
                            prefer_cancellation=isinstance(terminal, asyncio.CancelledError))
            if terminal is not None:
                if self.unconfirmed:
                    _log_uncarried_uncertainty(self, terminal)
                raise terminal
            self._closed_confirmed = finished

_current_turn: ContextVar[ToolEffectTurn | None] = ContextVar(
    "kestrel_tool_effect_turn", default=None,
)
_current_claim: ContextVar[ToolEffectClaim | None] = ContextVar(
    "kestrel_tool_effect_claim", default=None,
)


@dataclass(frozen=True)
class _ToolEffectRegistration:
    owner: Any
    generation: int
    validate: Callable[[], None]


_current_registration: ContextVar[_ToolEffectRegistration | None] = ContextVar(
    'kestrel_tool_effect_registration', default=None,
)


@dataclass(eq=False, repr=False)
class _ToolEffectExecution:
    owner: Any
    turn: ToolEffectTurn
    claim: ToolEffectClaim
    witness: object
    arguments_json: bytes
    task: asyncio.Task
    live: bool = True
    observation: _ToolEffectResultObservation | None = None


@dataclass(eq=False, repr=False)
class _ToolEffectResultObservation:
    """In-process proof for one original handler result, not a replay permit."""

    turn: ToolEffectTurn
    result: ToolResult | dict[str, Any]
    _acknowledged: bool = False

    @property
    def confirmed(self) -> bool:
        return self._acknowledged and self.turn._closed_confirmed and not self.turn.unconfirmed


# Unlike the turn/claim relation, this proof belongs only to the actual handler
# Task. A foreign reader's turn-scope handoff must never recreate it.
_current_execution: ContextVar[_ToolEffectExecution | None] = ContextVar(
    'kestrel_tool_effect_execution', default=None,
)


# Like the execution proof, the boundary belongs to the claimed handler and
# what it runs in its own context; a turn-scope handoff does not carry it.
_current_boundary: ContextVar[ToolEffectBoundary | None] = ContextVar(
    'kestrel_tool_effect_boundary', default=None,
)


def mark_tool_effect_boundary() -> None:
    """Record that the running call's effect may begin from this point on.

    A no-op outside a claimed call of a tool that declared a boundary.
    """
    boundary = _current_boundary.get()
    if boundary is not None:
        boundary.marked = True


def current_tool_effect_execution(owner: Any) -> _ToolEffectExecution:
    """Require the exact running handler, rather than a journal description."""
    frame = _current_execution.get()
    if (frame is None or not frame.live or frame.owner is not owner
            or frame.task is not asyncio.current_task()
            or _current_turn.get() is not frame.turn or _current_claim.get() is not frame.claim):
        raise ToolEffectJournalUnavailable('Original registered tool handler is not running')
    frame.turn.require_live(owner)
    require_execution_work(owner)
    return frame


def observe_tool_effect_result(owner: Any, result: ToolResult) -> _ToolEffectResultObservation:
    """Retain proof only if this exact value is returned and durably settled."""
    frame = current_tool_effect_execution(owner)
    if type(result) is not ToolResult or result.status is not ToolResultStatus.OK:
        raise TypeError('Tool effect observation requires one successful ToolResult')
    if frame.observation is not None:
        raise ToolEffectJournalUnavailable('Tool effect already has an observed result')
    observed = _ToolEffectResultObservation(frame.turn, result)
    frame.observation = observed
    return observed


def transfer_tool_effect_result_observation(
    owner: Any, original: ToolResult, envelope: dict[str, Any],
) -> None:
    """Carry exact result identity through the built-in ToolResult wrapper."""
    frame = _current_execution.get()
    if frame is not None and frame.observation is not None and frame.observation.result is original:
        current_tool_effect_execution(owner)
        frame.observation.result = envelope


@contextmanager
def bind_tool_effect_registration(owner, generation, validate):
    """Retain an original native provider through approval and owned handoff."""
    token = _current_registration.set(_ToolEffectRegistration(owner, generation, validate))
    try:
        yield
    finally:
        _current_registration.reset(token)


def current_tool_effect_state(owner: Any) -> tuple[ToolEffectTurn | None, ToolEffectClaim | None]:
    """Capture one owner's turn and its exact parent claim together."""
    turn = _current_turn.get()
    return (turn, _current_claim.get()) if turn is not None and turn.owner is owner else (None, None)


def current_tool_effect_turn(owner: Any) -> ToolEffectTurn | None:
    return current_tool_effect_state(owner)[0]


def tool_effect_input_waiting(owner: Any) -> bool:
    turn = current_tool_effect_turn(owner)
    return turn is not None and bool(turn.operator_input_refs)


def record_tool_effect_input_required(owner: Any, reference: str) -> None:
    """Only a persisted host checkpoint in an actual live claim can pause work."""
    from kestrel_sdk._validation import stable_token
    stable_token(reference, 'input reference')
    turn, claim = current_tool_effect_state(owner)
    if turn is None or claim is None or claim.attempt is not turn.attempt:
        raise ToolEffectJournalUnavailable('tool_effect_input_claim_unavailable')
    turn.require_live(owner)
    require_execution_work(owner)
    turn.require_confirmed()
    turn.operator_input_refs.append(reference)


@contextmanager
def bind_tool_effect_turn(
    state: tuple[ToolEffectTurn | None, ToolEffectClaim | None],
) -> Iterator[None]:
    """Re-present the original revocable object; a snapshot cannot revive it."""
    turn_token = _current_turn.set(state[0])
    claim_token = _current_claim.set(state[1])
    from kestrel_sovereign._async_ownership import bind_owned_coordinator
    with ExitStack() as routing:
        if state[0] is not None:
            routing.enter_context(bind_owned_coordinator(state[0].privacy_lock))
        try:
            yield
        finally:
            _current_claim.reset(claim_token)
            _current_turn.reset(turn_token)


turn_scoped(
    "tool_effect_attempt",
    variables=(_current_turn, _current_claim),
    capture=current_tool_effect_state,
    bind=bind_tool_effect_turn,
)


async def admit_tool_effect_turn(
    owner: Any, *, namespace: object, client_key: object, request: object,
    invocation_id: str, readmission: ClaimFreeReadmission | None = None,
) -> ToolEffectTurn | None:
    """Admit before model work, retaining no journal rows in volatile modes.

    ``readmission`` is the host's authority for one re-claimed A2A cognition
    delivery. It is used only when the key was already admitted, and the
    store alone decides whether that earlier attempt left it re-admittable.
    """
    parent = current_tool_effect_turn(owner)
    if parent is not None:
        parent.require_live(owner)
        parent.privacy_lock.require_native_scope(parent.privacy_scope)
        parent.require_effect_admission()
    async with owner._get_durable_persistence_gate().shared_lock():
        privacy = owner.privacy_config
        if privacy is None:
            raise ToolEffectJournalUnavailable("tool_effect_journal_unavailable")
        if not privacy.allows_persistent_storage():
            return None
        store = require_persistent_tool_effects(owner)
        key = logical_operation_key(client_key)
        try:
            attempt = await store.admit(namespace=namespace, client_key=key, request=request)
        except ToolEffectReconciliationRequired:
            if readmission is None:
                raise
            attempt = await store.readmit_claim_free(namespace=namespace, client_key=key,
                request=request, authority=readmission)
        finally:
            # Spent by this input's admission whatever it decided, so a nested
            # admission inheriting the provenance cannot supersede this turn.
            if readmission is not None:
                readmission.spend()
        # Nested intent keys name separate durable operations, but cannot
        # replace this original input's live uncertainty fence in either
        # direction. Native membership was checked before admission above.
        return ToolEffectTurn(owner, store, attempt, invocation_id,
            unconfirmed=parent.unconfirmed if parent is not None else [],
            uncertainty_sites=parent.uncertainty_sites if parent is not None else [],
            operator_input_refs=parent.operator_input_refs if parent is not None else [])


async def execute_tool_effect(
    owner: Any, *, registration: object, arguments: dict,
    execute: Callable[[], Awaitable[Any]],
    validate_registration: Callable[[], None] | None = None,
    expected_generation: int | None = None,
    execution_lifetime: Callable[[], AbstractAsyncContextManager] | None = None,
    witness: object | None = None,
    effect_boundary: ToolEffectBoundary | None = None,
) -> Any:
    """Claim durably and revalidate the selected registration before execution.

    The registry generation is retained in claim evidence, but admission uses
    the selected tool's validator. Unrelated tools can mount or unmount while
    a claim waits for permission.

    ``effect_boundary`` is the selected tool's declared boundary (#4096, R11).
    An ordinary failure it raises before marking it settles ``RETURNED_ERROR``
    and fences nothing, as a known conflict does; after the mark, or with no
    declared boundary, it settles ``UNCONFIRMED``. A journaled effect started
    inside the handler marks the handler's boundary too.
    """
    turn = current_tool_effect_turn(owner)
    if turn is None:
        raise ToolEffectJournalUnavailable("tool_effect_attempt_unavailable")
    turn.require_live(owner)
    turn.require_effect_admission()
    turn.privacy_lock.require_native_scope(turn.privacy_scope)
    arguments_json = encode_inline_json(arguments, sort_keys=True) if witness is not None else None
    # This is a live execution query, not an error-classification dependency.
    # Importing the agent package during journal initialization loops through
    # streaming -> effect_invocation -> this unfinished module.
    from kestrel_sovereign.agent.tool_allowlist import registry_generation

    prepared = _current_registration.get()
    if prepared is not None and prepared.owner is not owner:
        prepared = None
    if prepared is None and validate_registration is None:
        raise TypeError('Tool effect registration validation is required')
    generation = expected_generation
    if generation is None:
        generation = prepared.generation if prepared is not None else registry_generation(owner)
    completion = asyncio.get_running_loop().create_future()
    turn.pending[completion] = asyncio.current_task()
    try:
        # Identity-writing tools reenter the privacy mutex. The transition
        # takes that mutex before the exclusive gate, so every effect must
        # preserve the same mutex -> gate order across its complete dispatch.
        async with owner._get_privacy_transition_lock(), owner._get_durable_persistence_gate().shared_lock():
            turn.require_live(owner)
            store = require_persistent_tool_effects(owner)
            if store is not turn.store:
                raise ToolEffectJournalUnavailable("tool_effect_journal_changed")
            require_execution_work(owner)
            turn.require_effect_admission()
            try:
                claim = await store.claim(
                    turn.attempt, registration=[generation, registration], arguments=arguments,
                    parent=_current_claim.get(),
                )
            except BaseException as admission_error:
                if requires_tool_effect_reconciliation(admission_error):
                    _record_uncertain_effect(turn, admission_error, phase='claim_admission',
                        registration=registration)
                raise
            started = False
            result = None
            error = None
            returned = False
            returned_error = False
            frame = None
            token = _current_claim.set(claim)
            try:
                # Retain host permission across actual handler execution and
                # its commit; journal claim and settlement stay independent.
                # Registration checks run AFTER awaited permission acquisition.
                async with execution_lifetime() if execution_lifetime is not None else nullcontext():
                    require_execution_work(owner)
                    from ..services.sponsor_dispatch import current_dispatch

                    dispatch = current_dispatch()
                    if dispatch is not None:
                        await dispatch.tool(registration)
                        require_execution_work(owner)
                    turn.require_confirmed()
                    validators = ([prepared.validate] if prepared is not None else [])
                    if validate_registration is not None:
                        validators.append(validate_registration)
                    for validate in validators:
                        validation = validate()
                        if validation is not None:
                            if inspect.iscoroutine(validation):
                                validation.close()
                            raise TypeError('Tool registration validation must complete synchronously')
                    frame = (_ToolEffectExecution(owner, turn, claim, witness,
                        arguments_json, asyncio.current_task()) if witness is not None else None)
                    execution_token = _current_execution.set(frame)
                    enclosing = _current_boundary.get()
                    if enclosing is not None:
                        # This effect is the enclosing handler's effect too.
                        enclosing.marked = True
                    boundary_token = _current_boundary.set(effect_boundary)
                    try:
                        started = True
                        result = await execute()
                    finally:
                        _current_boundary.reset(boundary_token)
                        if frame is not None:
                            frame.live = False
                        _current_execution.reset(execution_token)
                    returned = True
                    returned_error = (
                        isinstance(result, ToolResult) and result.status == ToolResultStatus.ERROR
                    ) or (
                        isinstance(result, dict)
                        and (result.get("success") is False or result.get("status") == "error")
                    )
            except BaseException as execution_error:
                error = execution_error
            finally:
                _current_claim.reset(token)
            known_failure = not returned and (is_known_tool_conflict(error)
                or refused_before_effect(effect_boundary, error))
            state = (
                "NOT_EXECUTED" if not started else
                "RETURNED_ERROR" if known_failure else
                "UNCONFIRMED" if error is not None else
                "RETURNED_ERROR" if returned_error else "RETURNED_OK"
            )
            if started and error is not None and not known_failure:
                error = _record_uncertain_effect(turn, error, phase='claimed_effect', claim=claim,
                    claim_state=state, registration=registration)
            try:
                # Ordinary SQL authority is required. A revoked runtime may
                # refuse settlement; the original STARTED row then fences
                # replay. Cleanup never fabricates permission to write SQL.
                await store.settle(claim, state=state)
            except BaseException as settlement_error:
                turn.unconfirmed.append(settlement_error)
                _record_uncertainty_site(turn, 'claim_settlement', claim=claim,
                    claim_state='STARTED', registration=registration)
                error = execution_observation_error(error, settlement_error,
                    prefer_cancellation=isinstance(error, asyncio.CancelledError))
            if error is not None:
                raise error
            if (state == 'RETURNED_OK' and frame is not None and frame.observation is not None
                    and frame.observation.result is result):
                frame.observation._acknowledged = True
            return result
    finally:
        turn.pending.pop(completion, None)
        completion.set_result(None)
