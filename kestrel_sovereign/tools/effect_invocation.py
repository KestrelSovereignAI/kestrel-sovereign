"""Durable operation admission inside the canonical live invocation boundary."""

from contextlib import asynccontextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass
from functools import wraps
import hashlib
import inspect

from kestrel_sovereign.auth import CallerContext, CallerRole, current_caller_context
from kestrel_sovereign.execution_custody import execution_observation_error
from kestrel_sovereign.tools.effect_journal import (
    ToolEffectJournalUnavailable, ToolEffectTurn, admit_tool_effect_turn, bind_tool_effect_turn,
    current_tool_effect_state,
)
from kestrel_sovereign.tool_effect_store import ToolEffectClaim
from kestrel_sovereign._async_ownership import OwnedTaskHandoff
from kestrel_sdk.tools import NativeActionContext


SERVICE_OPERATION_KINDS = frozenset({'signal', 'caller', 'service', 'internal', 'invocation'})


def current_service_operation_attribution() -> tuple[str, str]:
    """Describe the actual ambient namespace; this is never journal authority."""
    from kestrel_sovereign.a2a.media import encode_inline_json

    caller = current_caller_context()
    if caller is not None and caller.role == CallerRole.ANONYMOUS:
        raise ToolEffectJournalUnavailable('Anonymous operations cannot own MCP Tasks')
    namespace = _operation_namespace()
    if namespace[0] == 'anonymous':
        raise ToolEffectJournalUnavailable('Anonymous operations cannot own MCP Tasks')
    kind = namespace[0] if namespace[0] in SERVICE_OPERATION_KINDS else 'invocation'
    digest = hashlib.sha256(encode_inline_json(
        ['mcp-task-service-origin-v1', namespace], sort_keys=True)).hexdigest()
    return kind, digest


def _operation_namespace():
    # Invocation metadata is needed only inside a running operation. Eager
    # imports enter agent streaming while this decorator module is unfinished.
    from kestrel_sovereign.agent.invocation import current_invocation_provenance

    provenance = current_invocation_provenance()
    if provenance is not None and provenance.source_kind == 'signal':
        return ['signal', provenance.source_locator]
    caller = current_caller_context()
    if caller is not None and caller.role != CallerRole.ANONYMOUS:
        return ['caller', caller.role.value, caller.auth_method.value, caller.identity]
    if provenance is not None:
        if provenance.source_kind == 'http_request':
            return ['service', provenance.actor] if provenance.actor else ['anonymous', 'http_request']
        return [provenance.source_kind, provenance.source_locator]
    return ['internal', 'local']


@dataclass
class _JournalInvocation:
    turn: ToolEffectTurn | None
    parent_claim: ToolEffectClaim | None
    root: bool
    delivery: OwnedTaskHandoff | None = None

    def bind(self):
        return bind_tool_effect_turn((self.turn, self.parent_claim))

    async def close(self, error=None):
        with self.bind(), (self.delivery.handoff() if self.delivery is not None else nullcontext()):
            if self.root and self.turn is not None:
                await self.turn.close(error)
            elif error is not None:
                raise error


@dataclass(frozen=True)
class ToolEffectOperation:
    """An external intent, independent of transport/physical View lifetimes."""

    namespace: str
    operation_id: str
    owner: str
    tool_name: str
    arguments: dict
    session_id: str
    native_action: NativeActionContext | None = None


@asynccontextmanager
async def _journal_operation(owner, *, namespace, client_key, request):
    """Own one admitted operation through the original invocation lifecycle."""
    from kestrel_sovereign.tools.effect_journal import require_persistent_tool_effects

    require_persistent_tool_effects(owner)
    from kestrel_sovereign.agent.invocation import current_invocation_id

    turn = await admit_tool_effect_turn(owner,
        namespace=namespace, client_key=client_key, request=request,
        invocation_id=current_invocation_id())
    if turn is None:
        require_persistent_tool_effects(owner)
        raise ToolEffectJournalUnavailable('tool_effect_attempt_unavailable')
    turn.generation = owner._request_generation_for_current_task(turn.invocation_id)
    state = _JournalInvocation(turn, None, True)
    with state.bind():
        try:
            yield
        except BaseException as error:
            await state.close(error)
        else:
            await state.close()


@asynccontextmanager
async def journal_tool_operation(owner, operation: ToolEffectOperation):
    """Admit inside the existing request lifecycle, before approval or effect."""
    caller = current_caller_context() or CallerContext.anonymous()
    request = dict(owner=operation.owner, tool=operation.tool_name,
                   arguments=operation.arguments, session_id=operation.session_id)
    if operation.native_action is not None:
        request['native_action'] = operation.native_action.to_dict()
    async with _journal_operation(owner,
        namespace=[operation.namespace, caller.role.value, caller.auth_method.value, caller.identity],
        client_key=operation.operation_id,
        request=request):
        yield


# The active-request marker a scheduled tool operation registered, bound for
# that operation's own task and its children: (agent DID, tool name, request
# id). Bookkeeping only, never execution authority.
_scheduled_tool_marker: ContextVar[tuple[str, str, str] | None] = ContextVar(
    'scheduled_tool_marker', default=None)


def current_scheduled_tool_request_id(owner, *, tool_name):
    """The active-request id ``owner`` holds for this task's scheduled tool.

    ``run_scheduled_tool_operation`` registers its operation as an active
    request on ``owner`` for as long as the tool runs. A tool that inspects
    ``owner``'s in-flight requests from inside that operation, as the restart
    coordinator's idle gate does (#4598), uses this to recognise its own
    marker by identity. ``None`` unless this task runs inside the scheduled
    operation of ``tool_name`` on ``owner``: outside any scheduled tool, for
    another agent or tool, for a scheduled tool that ran inside an existing
    turn and so registered no marker of its own, and inside a turn the
    operation started, which binds an invocation of its own.
    """
    from kestrel_sovereign.agent.invocation import current_invocation_id

    bound = _scheduled_tool_marker.get()
    if bound is None:
        return None
    agent_id, bound_tool, request_id = bound
    if (agent_id != owner.did or bound_tool != tool_name
            or current_invocation_id() != request_id):
        return None
    return request_id


async def run_scheduled_tool_operation(owner, *, feature_name, tool_name, arguments, operation):
    """Admit a tool from its original durable, revocable scheduler occurrence."""
    from copy import deepcopy
    from kestrel_sovereign.agent.invocation import bind_async_invocation, current_invocation_id
    from kestrel_sovereign.features.scheduler.runner import get_current_scheduler_execution
    from kestrel_sovereign.tools.effect_journal import logical_operation_key

    execution = get_current_scheduler_execution()
    if execution is None or execution.agent_id != owner.did:
        raise ToolEffectJournalUnavailable('tool_effect_scheduler_occurrence_unavailable')
    owned_arguments = deepcopy(arguments)
    turn, _claim = current_tool_effect_state(owner)
    if turn is not None:
        turn.require_live(owner)
        if (turn.invocation_id != current_invocation_id()
                or turn.generation != owner._request_generation_for_current_task(turn.invocation_id)):
            raise ToolEffectJournalUnavailable('tool_effect_generation_unavailable')
        return await operation(owned_arguments)

    operation_id = logical_operation_key(['scheduler', execution.agent_id,
        execution.schedule_id, execution.idempotency_key, feature_name, tool_name])

    @bind_async_invocation('invocation_id', track_request_lifecycle=True)
    async def invoke(agent, *, invocation_id):
        # The lifecycle boundary above registered ``invocation_id`` as an
        # active request on ``agent``; name it for the tool it runs.
        marker = _scheduled_tool_marker.set((execution.agent_id, tool_name, invocation_id))
        try:
            # Transport credentials, recovery attempt numbers and lease tokens
            # cannot mint another identity for this original scheduled intent.
            async with _journal_operation(agent, namespace=['scheduler', execution.agent_id],
                client_key=operation_id,
                request=dict(owner=feature_name, tool=tool_name,
                    arguments=owned_arguments, session_id='scheduler')):
                return await operation(owned_arguments)
        finally:
            _scheduled_tool_marker.reset(marker)

    return await invoke(owner, invocation_id=operation_id)


async def _open_journal_turn(owner, arguments, route):
    from kestrel_sovereign.agent.invocation import (
        current_invocation_id, current_invocation_provenance,
    )

    invocation_id = current_invocation_id()
    if invocation_id is None:
        raise ToolEffectJournalUnavailable('tool_effect_invocation_unavailable')
    generation = owner._request_generation_for_current_task(invocation_id)
    if generation is None:
        raise ToolEffectJournalUnavailable('tool_effect_generation_unavailable')
    turn, parent_claim = current_tool_effect_state(owner)
    root = (turn is None
        or (turn.invocation_id, turn.generation) != (invocation_id, generation)
        or turn.privacy_lock.current_native_scope() is not turn.privacy_scope)
    if root:
        from kestrel_sovereign.agent.runtime_start import (
            require_input_storage_ready, require_runtime_start_allowed,
        )

        require_runtime_start_allowed(owner)
        require_input_storage_ready(owner)
        provenance = current_invocation_provenance()
        request = dict(
            route=provenance.source_locator if provenance is not None else route,
            input=arguments['user_input'], session_id=arguments.get('session_id'),
            model_provider=arguments.get('model_override'),
            attachments=arguments.get('attachments'),
            include_memories=arguments.get('include_memories'),
        )
        if provenance is not None and provenance.input_digest is not None:
            request = dict(route=provenance.source_locator, input_digest=provenance.input_digest)
        # A separately admitted input can inherit stale business context
        # without belonging to its parent's native lifetime. Detach only at
        # this input boundary, using the original request Task inventory.
        # Nested native members and direct copied-context admissions retain
        # the central parent's live/uncertainty checks.
        independent = (turn is not None
            and turn.privacy_lock.current_native_scope() is None
            and owner._request_generation_for_current_task(
                invocation_id, original_only=True) == generation)
        with bind_tool_effect_turn((None, None)) if independent else nullcontext():
            turn = await admit_tool_effect_turn(owner, namespace=_operation_namespace(),
                client_key=(provenance.operation_key if provenance is not None
                            and provenance.operation_key is not None else invocation_id),
                request=request, invocation_id=invocation_id,
                readmission=provenance.readmission if provenance is not None else None)
        if turn is not None:
            turn.generation = generation
    elif turn is not None:
        turn.require_live(owner)
    return _JournalInvocation(turn, None if root else parent_claim, root)


@asynccontextmanager
async def _journal_turn(owner, arguments, route):
    state = await _open_journal_turn(owner, arguments, route)
    with state.bind():
        try:
            yield state
        except BaseException as error:
            await state.close(error)
        else:
            await state.close()


def journal_async_invocation(function):
    """Admit once after lifecycle admission and before the turn body runs.

    The outer invocation decorator owns registration and cancellation. Nested
    calls reuse only that exact live generation. This decorator never starts
    a replacement lifecycle or invents a new authority for journal cleanup.
    """
    signature = inspect.signature(function)

    @wraps(function)
    async def wrapped(*args, **kwargs):
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        async with _journal_turn(args[0], bound.arguments, function.__name__) as state:
            result = await function(*args, **kwargs)
            if isinstance(result, OwnedTaskHandoff):
                state.delivery = result
            return result

    return wrapped


def journal_async_generator_invocation(function):
    """Bind only while advancing or closing, including on a foreign driver."""
    signature = inspect.signature(function)

    @wraps(function)
    async def wrapped(*args, **kwargs):
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        state = await _open_journal_turn(args[0], bound.arguments, function.__name__)
        iterator = function(*args, **kwargs)
        terminal = None
        try:
            while True:
                with state.bind():
                    try:
                        item = await anext(iterator)
                    except StopAsyncIteration:
                        break
                    if state.turn is not None:
                        state.turn.require_confirmed()
                yield item
        except BaseException as error:
            terminal = error
        finally:
            with state.bind():
                try:
                    await iterator.aclose()
                except BaseException as error:
                    terminal = execution_observation_error(terminal, error)
                await state.close(terminal)

    return wrapped
