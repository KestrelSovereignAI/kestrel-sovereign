"""One original current visual step; its row is an intent, never an SDK input receipt.

The durable claim precedes inference. A restarted or concurrent caller can only
inspect an existing intent. Absence alone never arms inference: a fresh native
claim ACK must serialize against every original writer before planning.
"""

import asyncio
import hashlib
import json
import logging
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Literal

from kestrel_sdk.resources import (
    ResourceConflict,
    ResourceNotFound,
    ResourceOutcomeUnknown,
    ResourceScope,
)
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    model_serializer,
    model_validator,
)

from kestrel_sovereign.execution_custody import (
    ExecutionAuthorityError,
    is_execution_control_error,
    require_execution_work,
)
from kestrel_sovereign.llm.image_transport import (
    ATTRIBUTION_NOT_RETAINED,
    IMAGE_SENT_SOME,
    IMAGE_SENT_STATES,
    VISION_CHECKS,
)

logger = logging.getLogger(__name__)

# Why a step's plan failed, as its terminal record says (#4709, rv-4709-1;
# ``request_rejected``: #4714, rv-4714-1). Each is decided from the error's
# type where the plan failed, never from its message; any other failure
# leaves the step planning, for reconciliation.
PLAN_REFUSED_BEFORE_DISPATCH = "refused_before_dispatch"
PLAN_RECORD_STORE_REFUSED = "record_store_refused"
PLAN_PROVIDER_FAILED = "provider_failed"
PLAN_REQUEST_REJECTED = "request_rejected"
PLAN_PROPOSAL_REJECTED = "proposal_rejected"
PLAN_SCREEN_CHANGED = "screen_changed"
PLAN_FAILURE_REASONS = (
    PLAN_REFUSED_BEFORE_DISPATCH,
    PLAN_RECORD_STORE_REFUSED,
    PLAN_PROVIDER_FAILED,
    PLAN_REQUEST_REJECTED,
    PLAN_PROPOSAL_REJECTED,
    PLAN_SCREEN_CHANGED,
)
# A route answered before these, so the screenshot left (rv-4709-1a).
_ANSWERED = (PLAN_PROPOSAL_REJECTED, PLAN_SCREEN_CHANGED)
_FAILURE_FIELDS = ("reason", "refused_check", "image_sent")


def _require_failure(reason, image_sent, refused_check):
    """The closed facts a failed step records, and nothing else (rv-4709-1)."""
    if reason not in PLAN_FAILURE_REASONS or image_sent not in IMAGE_SENT_STATES:
        raise ValueError("unknown visual plan failure")
    if (refused_check is not None) != (reason == PLAN_REFUSED_BEFORE_DISPATCH) or (
        refused_check is not None and refused_check not in VISION_CHECKS
    ):
        raise ValueError("only a strict vision refusal names its check")
    if reason in _ANSWERED and image_sent != IMAGE_SENT_SOME:
        raise ValueError("a route answered, so the screenshot left")


@dataclass(frozen=True)
class PlanFailure:
    """Why a visual plan failed and whether its screenshot left the host
    (#4709, rv-4709-1). The planner attaches one to each error it raises for
    an observed failure; the step records it."""

    reason: str
    image_sent: str
    refused_check: str | None = None

    def __post_init__(self):
        _require_failure(self.reason, self.image_sent, self.refused_check)


class StepIntent(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)
    schema_version: Literal[1] = 1
    scope: ResourceScope
    session_id: str
    action_id: str
    prompt: str = Field(min_length=1, max_length=16384)
    configuration: str = Field(max_length=32768)
    source_sha256: str


class PlanningRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)
    kind: Literal["visual-step-v1"] = "visual-step-v1"
    intent: StepIntent
    session_sha256: str
    state: Literal["planning", "finished", "failed"] = "planning"
    answer: str | None = Field(default=None, max_length=2000)
    # Only a failed step carries these (#4709, rv-4709-1).
    reason: str | None = None
    refused_check: str | None = None
    image_sent: str | None = None

    @model_validator(mode="after")
    def _require_phase(self):
        if self.state == "failed":
            if self.answer is not None:
                raise ValueError("a failed step has no answer")
            _require_failure(self.reason, self.image_sent, self.refused_check)
        elif any(getattr(self, key) is not None for key in _FAILURE_FIELDS):
            raise ValueError("only a failed step names a failure")
        elif self.state == "planning" and self.answer is not None:
            raise ValueError("a planning step has no answer")
        return self

    @model_serializer(mode="wrap")
    def _omit_absent_failure(self, handler):
        # A planning or finished record serializes exactly as before #4709,
        # so code that predates the failed state still opens it.
        data = handler(self)
        if self.state != "failed":
            for key in _FAILURE_FIELDS:
                data.pop(key, None)
        return data

    def pending(self):
        return self.state == "planning"


@dataclass(frozen=True, eq=False, repr=False)
class _StepAdmission:
    issuer: object
    runtime: object
    context: object
    task: object
    intent: object
    session: object
    serial: int
    act: object
    observe: object
    configuration: object
    database: object
    backend: object
    key: object
    backing: object
    generation: object
    backend_scope: object
    work_scopes: tuple
    work_check: object
    expires_at: object


class _OriginalVisualStep:
    """Closed issuer used only in the original feature/runtime lexical call."""

    def __init__(self, runtime, context, intent, session, act, observe, configuration):
        from .runtime import VisualComputerRuntime

        if type(runtime) is not VisualComputerRuntime or type(intent) is not StepIntent:
            raise ExecutionAuthorityError("Original visual step host required")
        from kestrel_sovereign.execution_custody import current_execution_custody, capture_execution_work_check
        from kestrel_sovereign.storage.db.sqlite import SQLiteBackend

        database = runtime.repository.db
        backend = database.backend
        require_execution_work(backend)
        self._admission = _StepAdmission(
            self,
            runtime,
            context,
            asyncio.current_task(),
            intent,
            session.model_copy(deep=True),
            runtime._control_serials.get(
                runtime._key(intent.scope, intent.session_id), 0
            ),
            act,
            observe,
            configuration,
            database,
            backend,
            runtime.repository._key,
            backend._connection if type(backend) is SQLiteBackend else backend._pool,
            backend.connection_generation if type(backend) is SQLiteBackend else None,
            getattr(backend, "_execution_custody", None),
            current_execution_custody(backend),
            capture_execution_work_check(backend),
            min(
                context.expires_at,
                session.expires_at,
                runtime._now() + timedelta(seconds=runtime.policy.operation_seconds),
            ),
        )
        self._active, self._phase = True, "issued"
        self._mutation = None
        self._claim = self._planning = self._proposal = None
        self._bound = False
        runtime.repository._original_results[self] = self._admission
        try:
            self._check_original()
        except BaseException:
            runtime.repository._original_results.pop(self, None)
            self._active = False
            raise

    def _check_original(self):
        a = self._admission
        runtime = a.runtime
        from kestrel_sovereign.storage.db.sqlite import SQLiteBackend

        if (
            type(self) is not _OriginalVisualStep
            or a.issuer is not self
            or not self._active
            or runtime.repository._original_results.get(self) is not a
            or runtime.repository.db is not a.database
            or a.database.backend is not a.backend
            or runtime.repository._key is not a.key
            or getattr(a.backend, "_execution_custody", None) is not a.backend_scope
            or (
                type(a.backend) is SQLiteBackend
                and (
                    a.backend._connection is not a.backing
                    or a.backend.connection_generation != a.generation
                    or a.backend._closing
                )
            )
            or (
                type(a.backend) is not SQLiteBackend
                and a.backend._pool is not a.backing
            )
            or runtime.scope(a.context) != a.intent.scope
            or runtime._control_serials.get(
                runtime._key(a.intent.scope, a.intent.session_id), 0
            )
            != a.serial
            or runtime._now() >= a.expires_at
        ):
            raise ResourceConflict("Original visual step retired")
        for scope in a.work_scopes:
            scope.require_work()
        a.work_check()
        if a.backend_scope is not None:
            a.backend_scope.require_work()
        a.act()
        a.observe()
        a.configuration()

    def _require_owner(self):
        if asyncio.current_task() is not self._admission.task:
            raise ExecutionAuthorityError("Original visual step task required")
        self._check_original()
        require_execution_work(self._admission.runtime.repository.db.backend)

    def _mutation_plain(self, mutation):
        self._check_original()
        if (
            self._mutation is not mutation._acceptance
            or mutation._operation is not self
        ):
            raise ExecutionAuthorityError("Original step mutation differs")
        record = json.loads(mutation._plain)
        step = record.get("kind") == "visual-step-v1"
        failed = step and record.get("state") == "failed"
        if failed != (mutation._mode == "fail"):
            # The one transition into ``failed`` is its own mode (rv-4709-1).
            raise ExecutionAuthorityError("Original step failure transition differs")
        # Only a planning step, or a promoted action, awaits reconciliation.
        pending = int(not step or record.get("state") == "planning")
        return mutation._plain, pending

    async def _write(self, record, parent, *, mode, expected=b""):
        from kestrel_sovereign.storage.current_visual_step import (
            _AcceptedCurrentStep,
            _CurrentVisualStepMutation,
        )
        from kestrel_sovereign.storage.db.sqlite import SQLiteBackend

        self._require_owner()
        repository = self._admission.runtime.repository
        intent = self._admission.intent
        identity = (
            repository._owner(intent.scope),
            repository._address("session", intent.session_id),
            intent.action_id,
        )
        raw = record.model_dump_json().encode()
        acceptance = _AcceptedCurrentStep(
            self, asyncio.current_task(), identity, expected, raw, parent.revision, mode
        )
        self._mutation = acceptance
        repository._original_results[acceptance] = None
        mutation = None
        try:
            mutation = _CurrentVisualStepMutation(repository, acceptance)
            backend = repository.db.backend
            if type(backend) is SQLiteBackend:
                mutation._sqlite_relation = (
                    await backend._read_original_signal_outcome_relation(
                        mutation, capture=True
                    )
                )
                mutation._aux_relations = tuple(
                    [
                        await backend._read_original_signal_outcome_relation(
                            mutation, capture=True, role=role
                        )
                        for role in ("owners", "requests")
                    ]
                )
                valid = mutation._sqlite_relation is not None
            else:
                mutation._postgres_relation = (
                    await backend._capture_original_signal_outcome_relation(mutation)
                )
                mutation._aux_relations = tuple(
                    [
                        await backend._capture_original_signal_outcome_relation(
                            mutation, role=role
                        )
                        for role in ("owners", "requests")
                    ]
                )
                valid = mutation._postgres_relation is not None
            if not valid or any(item is None for item in mutation._aux_relations):
                raise ExecutionAuthorityError(
                    "Current step requires its canonical native relations"
                )
            mutation.bind_relations()
            mutation._query, mutation._match_query = mutation._fixed_queries()
            ack = await mutation.commit_step()
            self._require_owner()
            if (
                ack is not mutation._ack
                or ack.owner is not mutation
                or mutation._phase != "acknowledged"
            ):
                raise ExecutionAuthorityError("Original visual step native ACK absent")
            return bytes(
                mutation._entry.values[3]
                if mode == "claim"
                else mutation._entry.values[0]
            )
        finally:
            if mutation is not None:
                mutation.close()
            else:
                repository._original_results.pop(acceptance, None)
            self._mutation = None

    async def claim(self, parent):
        self._require_owner()
        if self._phase != "issued" or parent.session != self._admission.session:
            raise ExecutionAuthorityError("Original visual step claim differs")
        self._planning = PlanningRecord(
            intent=self._admission.intent,
            session_sha256=hashlib.sha256(
                parent.session.model_dump_json().encode()
            ).hexdigest(),
        )
        self._claim = await self._write(self._planning, parent, mode="claim")
        self._phase = "planning"

    def proposal_action_id(self):
        self._require_owner()
        if self._phase != "planning" or self._claim is None:
            raise ExecutionAuthorityError("Original visual step claim ACK required")
        return self._admission.intent.action_id

    def action_deadline(self):
        self.proposal_action_id()
        return self._admission.expires_at

    def require_plan(self, runtime, context, session_id, prompt):
        self.proposal_action_id()
        a = self._admission
        if (
            runtime is not a.runtime
            or context is not a.context
            or session_id != a.intent.session_id
            or prompt != a.intent.prompt
        ):
            raise ExecutionAuthorityError("Original visual planning frame differs")

    def bind_proposal(self, proposal):
        self._require_owner()
        if self._phase != "planning" or self._bound:
            raise ExecutionAuthorityError("Original visual step proposal differs")
        self._bound = True
        if proposal is not None:
            if (
                proposal.action_id != self.proposal_action_id()
                or proposal.session_id != self._admission.session.session_id
            ):
                raise ExecutionAuthorityError(
                    "Original visual step proposal identity differs"
                )
            self._proposal = proposal.model_copy(deep=True)

    def own_pending(self, scope, session_id, action_id, payload):
        self._require_owner()
        return (
            self._phase == "planning"
            and self._claim is not None
            and (scope, session_id, action_id)
            == (
                self._admission.intent.scope,
                self._admission.intent.session_id,
                self._admission.intent.action_id,
            )
            and bytes(payload) == self._claim
        )

    async def promote(self, parent, request):
        from .repository import ActionRecord

        self._require_owner()
        if (
            self._phase != "planning"
            or self._proposal != request
            or parent.session != self._admission.session
        ):
            raise ExecutionAuthorityError(
                "Only the original step may promote its proposal"
            )
        await self._write(
            ActionRecord(
                request=request,
                dispatch_started=False,
                step_intent=self._admission.intent,
            ),
            parent,
            mode="update",
            expected=self._claim,
        )
        self._phase = "promoted"

    async def finish(self, parent, answer):
        self._require_owner()
        if (
            self._phase != "planning"
            or self._proposal is not None
            or parent.session != self._admission.session
        ):
            raise ExecutionAuthorityError("Original no-action step differs")
        terminal = PlanningRecord.model_validate(
            {
                **self._planning.model_dump(mode="python"),
                "state": "finished",
                "answer": answer,
            }
        )
        await self._write(terminal, parent, mode="update", expected=self._claim)
        self._phase = "finished"
        return {
            "action_id": self._admission.intent.action_id,
            "state": "finished",
            "answer": answer,
            "receipt": None,
        }

    async def fail(self, parent, failure):
        """End a plan that failed before any proposal was bound (rv-4709-1).

        Only this live original owner writes ``failed``, under the session
        lock, as a compare-and-swap against its own claim bytes. The phase
        moves only once the native write is acknowledged; nothing assumes a
        write whose acknowledgment was lost landed.
        """
        self._require_owner()
        if (
            self._phase != "planning"
            or self._bound
            or type(failure) is not PlanFailure
            or parent.session != self._admission.session
        ):
            raise ExecutionAuthorityError("Original failed step differs")
        terminal = PlanningRecord.model_validate(
            {
                **self._planning.model_dump(mode="python"),
                "state": "failed",
                "reason": failure.reason,
                "refused_check": failure.refused_check,
                "image_sent": failure.image_sent,
            }
        )
        await self._write(terminal, parent, mode="fail", expected=self._claim)
        self._phase = "failed"

    def close(self):
        if (
            self._admission.issuer is not self
            or asyncio.current_task() is not self._admission.task
        ):
            raise ExecutionAuthorityError("Original visual step closes in its owner")
        self._active = False
        self._admission.runtime.repository._original_results.pop(self, None)


def step_intent(runtime, context, session_id, action_id, prompt, configuration):
    if (
        type(action_id) is not str
        or not action_id.strip()
        or len(action_id) > 128
        or type(prompt) is not str
        or not prompt.strip()
        or len(prompt.encode()) > 16384
    ):
        raise ValueError("Visual step requires bounded stable action ID and prompt")
    # A descriptive source/configuration binding, never an admission grant.
    directory = Path(__file__).parent
    source = b"".join(
        (directory / name).read_bytes()
        for name in ("step.py", "inference.py", "runtime.py")
    )
    source += (
        directory.parent / "features" / "visual_computer" / "feature.py"
    ).read_bytes()
    normalized = json.dumps(
        configuration,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )
    if len(normalized.encode()) > 32768:
        raise ValueError("Visual step configuration exceeds bounds")
    return StepIntent(
        scope=runtime.scope(context),
        session_id=session_id,
        action_id=action_id,
        prompt=prompt,
        configuration=normalized,
        source_sha256=hashlib.sha256(source).hexdigest(),
    )


def _plan_failure(error):
    """The observed failure a planner error carries, or ``None``.

    An allowlist by type (rv-4709-1): only an error the planner raised for a
    failure it classified carries one. Cancellation, the step deadline,
    execution-control and custody errors and anything else carry none, so the
    step stays planning.
    """
    from .inference import VisualPlanError

    if isinstance(error, VisualPlanError) and type(error.plan_failure) is PlanFailure:
        return error.plan_failure
    return None


async def _end_failed_plan(runtime, owner, scope, session_id, act, failure):
    """Record an observed plan failure; the caller re-raises the original error.

    A write that fails with an ordinary error is logged by type only. The
    record then stays planning, for reconciliation as before (rv-4709-1),
    unless the error came after the write committed, when it is failed. A native
    refusal or a lost acknowledgment is execution-control evidence and is
    raised in place of the plan's error; the record is then what the database
    committed, which a repeat of the same ID reports.
    """
    if failure is None:
        return
    try:
        async with runtime._lock(session_id):
            parent = await runtime.repository.get(scope, session_id=session_id, guard=act)
            await owner.fail(parent, failure)
    except asyncio.CancelledError:
        raise
    except Exception as error:  # noqa: BLE001 - the plan's own error is re-raised
        if is_execution_control_error(error):
            raise
        # The error may come after the write committed (the owner's check
        # refused in that instant), so the record may already be failed.
        logger.warning(
            "Visual step failure (%s) is unconfirmed (%s): the step record is "
            "planning, or failed if the write committed; a repeat of the step ID says which",
            failure.reason,
            type(error).__name__,
        )


# A repeated step ID returns its stored outcome without planning again. Which
# route saw the original observation is not stored with it (#3712, rv-3712-1):
# that is on the first call's result and on the LLM telemetry rows.
_NOT_RETAINED = {"attribution": None, "attribution_state": ATTRIBUTION_NOT_RETAINED}


async def run_step(
    runtime,
    context,
    session_id,
    action_id,
    prompt,
    *,
    admit_plan,
    planner,
    configuration,
    configuration_current,
):
    """Plan and perform one visual step under a stable caller action ID.

    ``admit_plan`` runs before a new step claims its planning record. It
    raises to refuse a step that may not plan now, which leaves no record to
    reconcile (#4699). It never runs for a repeated action ID, which plans
    nothing.

    A plan that fails after the claim, before any proposal is bound, for a
    reason the planner observed, ends the record as ``failed`` with that
    reason and whether the screenshot left (#4709, rv-4709-1): the same ID
    replays it and is never planned again, and a new ID may proceed. Any
    other failure leaves the record planning, for reconciliation.
    """
    from .repository import ActionRecord
    from .runtime import VisualAction

    intent = step_intent(runtime, context, session_id, action_id, prompt, configuration)
    async with runtime.operation(context, VisualAction.ACT) as act:  # noqa: SIM117 - retain both explicit independent grants
        async with runtime.operation(context, VisualAction.OBSERVE) as observe:
            scope = intent.scope
            async with runtime._lock(session_id):
                parent = await runtime.repository.get(
                    scope, session_id=session_id, guard=act
                )
                try:
                    previous = await runtime.repository.action(
                        scope, session_id, action_id, guard=act
                    )
                except ResourceNotFound:
                    previous = None
                if previous is not None:
                    original = (
                        previous.intent
                        if type(previous) is PlanningRecord
                        else previous.step_intent
                    )
                    if original != intent:
                        raise ResourceConflict(
                            "Visual step ID already binds another intent"
                        )
                    act()
                    observe()
                    configuration_current()
                    if type(previous) is PlanningRecord:
                        if previous.state == "finished":
                            return {
                                "action_id": action_id,
                                "state": "finished",
                                "answer": previous.answer,
                                "receipt": None,
                                **_NOT_RETAINED,
                            }
                        if previous.state == "failed":
                            # The ID is spent: never planned again (rv-4709-1).
                            return {
                                "action_id": action_id,
                                "state": "failed",
                                "reason": previous.reason,
                                "image_sent": previous.image_sent,
                                "receipt": None,
                                **_NOT_RETAINED,
                            }
                        raise ResourceOutcomeUnknown(
                            "Original visual step planning requires reconciliation; never replan"
                        )
                    if type(previous) is not ActionRecord:
                        raise ResourceConflict("Original visual step record differs")
                    if (
                        previous.receipt is not None
                        and previous.receipt.outcome != "unknown"
                    ):
                        return {
                            "action_id": action_id,
                            "state": previous.receipt.outcome,
                            "receipt": previous.receipt.model_dump(mode="json"),
                            **_NOT_RETAINED,
                        }
                    reconcile = previous.request
                else:
                    runtime._ready(parent)
                    if await runtime.repository.has_pending_actions(
                        scope, session_id, guard=act
                    ):
                        raise ResourceOutcomeUnknown(
                            "Reconcile original session input before a new step"
                        )
                    admit_plan()
                    owner = _OriginalVisualStep(
                        runtime,
                        context,
                        intent,
                        parent.session,
                        act,
                        observe,
                        configuration_current,
                    )
                    try:
                        await owner.claim(parent)
                    except BaseException:
                        owner.close()
                        raise
                    reconcile = None
            if reconcile is not None:
                receipt = await runtime.action_status(context, session_id, action_id)
                return {
                    "action_id": action_id,
                    "state": receipt.outcome,
                    "receipt": receipt.model_dump(mode="json"),
                    **_NOT_RETAINED,
                }
            try:
                async with asyncio.timeout_at(
                    asyncio.get_running_loop().time()
                    + max(
                        0,
                        (owner._admission.expires_at - runtime._now()).total_seconds(),
                    )
                ):
                    owner.proposal_action_id()  # ACK and original owner before any model/observation work.
                    try:
                        result = await planner(owner)
                    except BaseException as error:
                        await _end_failed_plan(
                            runtime, owner, scope, session_id, act, _plan_failure(error)
                        )
                        raise
                    owner._require_owner()
                    from kestrel_sdk.computer_use import ActionRequest

                    request = result["action_request"]
                    if request is not None:
                        try:
                            request = ActionRequest.model_validate_json(json.dumps(request))
                        except ValidationError:
                            await _end_failed_plan(
                                runtime, owner, scope, session_id, act,
                                PlanFailure(PLAN_PROPOSAL_REJECTED, IMAGE_SENT_SOME),
                            )
                            raise
                    owner.bind_proposal(request)
                    attributed = {
                        "attribution": result["attribution"],
                        # The plan's state, unchanged: ``first_call``,
                        # ``not_recorded`` or ``metadata_withheld`` (#4699).
                        "attribution_state": result["attribution_state"],
                    }
                    if request is None:
                        async with runtime._lock(session_id):
                            parent = await runtime.repository.get(
                                scope, session_id=session_id, guard=act
                            )
                            return {
                                **await owner.finish(parent, result["answer"]),
                                **attributed,
                            }
                    receipt = await runtime.act(context, request, _step_owner=owner)
                    owner._require_owner()
                    return {
                        "action_id": action_id,
                        "state": receipt.outcome,
                        "receipt": receipt.model_dump(mode="json"),
                        **attributed,
                    }
            finally:
                owner.close()
