"""
Privacy-Enforcing Storage Wrapper for Kestrel.

This module provides a storage wrapper that enforces privacy mode restrictions
at the storage layer itself, preventing data leakage by design.

The wrapper intercepts all storage operations and:
1. EPHEMERAL mode: Blocks all write operations (raises PrivacyViolationError)
2. ISOLATED mode: Redirects to in-memory session storage
3. ANONYMOUS mode: Applies PII scrubbing before storage
4. NORMAL/PUBLIC mode: Passes through to underlying storage
5. DEIDENTIFIED mode: Refuses every generic write; the only durable write is
   ``store_deidentified_records``, which requires a validated de-identification
   evidence artifact (see :mod:`kestrel_sovereign.deidentification`)

This is a defense-in-depth measure - even if application code forgets to
check privacy mode, the storage layer will enforce it.
"""

import asyncio
import contextvars
import json
import logging
import re
import sys
import threading
import warnings
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass, field as dataclass_field
from enum import Enum
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from kestrel_sovereign._async_ownership import (
    OwnedTaskAdmission, _AUTOMATIC_TASK_LENDER, _retain_owned_admission_error,
    await_owned_task, capture_owned_task_lender,
    create_owned_task, owned_task_error, raise_owned_outcome,
    without_owned_coordinators,
)
from kestrel_sovereign._async_rwlock import AsyncReaderWriterLock
from kestrel_sovereign.conversation_speakers import ContextHistory
from kestrel_sovereign.deidentification import (
    DEIDENTIFICATION_ASSURANCES,
    DeidentificationResult,
    EvidenceValidationError,
)
from kestrel_sovereign.execution_custody import (
    execution_native_source_error, execution_observation_error,
    is_execution_control_error,
    ExecutionAuthorityError,
)
from kestrel_sovereign.knowledge import IRI, Visibility
from kestrel_sovereign.privacy import (
    PrivacyConfig,
    PrivacyMode,
    get_privacy_preset,
    privacy_config_to_mode,
    privacy_mode_to_config,
)
from kestrel_sovereign.storage.agent_resource_store import (
    SOUL_MARKDOWN_RESOURCE_TYPE,
)
from kestrel_sovereign.storage.async_conversation_store import (
    _escape_like_session_value,
    search_session_summaries,
)
from kestrel_sovereign.storage.async_file_store import IMPORTED_DOCUMENT_TYPE
from kestrel_sovereign.storage.async_graph_store import (
    NodeDeleteResult,
    NodeSwapResult,
)
from kestrel_sovereign.storage.async_rag_store import DocumentIndexingError, PreparedDocumentIndex
from kestrel_sovereign.storage.conversation_ids import coerce_persistent_message_id
from kestrel_sovereign.storage.semantic_binding import SemanticAssertionBinding
from kestrel_sovereign.storage.session_grouping import (
    page_grouped_sessions,
    parse_message_metadata,
    summarize_sessions,
)
from kestrel_sovereign.turn_scope import turn_scoped

# Lazy import to avoid circular dependency with features.privacy
# Note: This global cache is shared across all instances and async contexts.
# The anonymize_text function is stateless and thread-safe, so this is acceptable.
_anonymize_text = None

def get_anonymize_text():
    """Lazy-load the anonymize_text function to avoid circular imports."""
    global _anonymize_text
    if _anonymize_text is None:
        from kestrel_sovereign.features.privacy.pii_detector import anonymize_text
        _anonymize_text = anonymize_text
    return _anonymize_text

logger = logging.getLogger(__name__)


# Stable id bucketing ISOLATED in-memory messages that were stored without an
# explicit session_id, so list_conversation_sessions never returns a synthetic
# index that delete_conversation_session can't resolve (#2019).
_ISOLATED_UNLABELED_SESSION_ID = "session-local"
_SEMANTIC_ASSERTION_SQL_RE = re.compile(r"\bsemantic_[a-z_]+\b", re.IGNORECASE)


def _conv_session_id(conv: Dict[str, Any]) -> Optional[str]:
    """The session id of an in-memory ISOLATED message.

    ISOLATED entries carry ``session_id`` as a top-level field (see
    ``add_conversation``); fall back to ``metadata.session_id`` for safety.
    """
    sid = conv.get("session_id")
    if sid is None:
        sid = (conv.get("metadata") or {}).get("session_id")
    return sid


def _in_session(conv: Dict[str, Any], session_id: Optional[str]) -> bool:
    """True if an in-memory ISOLATED message belongs to ``session_id``.

    ``session_id=None`` means unscoped (every message qualifies). When a
    session is named, a message qualifies only if its own ``session_id``
    matches — so scoped deletes can't reach across isolated conversations that
    happen to share text, and deleting one listed isolated session never wipes
    the others (#2019).
    """
    if session_id is None:
        return True
    sid = _conv_session_id(conv)
    if sid is None:
        # Unlabeled isolated entries are bucketed under the sentinel id that
        # list_conversation_sessions surfaces, so they stay deletable.
        return str(session_id) == _ISOLATED_UNLABELED_SESSION_ID
    return str(sid) == str(session_id)


class PrivacyViolationError(Exception):
    """Raised when a storage operation violates the current privacy mode."""
    pass


PRIVACY_TRANSITION_RETRY_MESSAGE = (
    "Privacy mode change not applied because an explicit fact operation is "
    "still finishing. Retry shortly."
)


class OperationType(Enum):
    """Types of storage operations for permission checking."""
    READ = "read"
    WRITE = "write"
    DELETE = "delete"


class _PrivacyDatabaseView:
    """Compatibility view for legacy database readers behind privacy storage.

    The wrapper used to return its raw :class:`AsyncDatabase`; that object
    exposed ``.backend``, allowing a caller to combine a shared backend with a
    forged ``agent_id`` and obtain another tenant's assertion facade.  This
    view preserves non-semantic legacy helpers while withholding the backend
    and refusing direct semantic-table access.  Assertion operations must use
    the explicit privacy-governed methods on :class:`PrivacyEnforcingStorage`.
    """

    __slots__ = ("__database",)

    def __init__(self, database) -> None:
        self.__database = database

    @property
    def backend(self):
        raise PrivacyViolationError(
            "The raw database backend is not exposed through privacy storage; "
            "use the privacy-governed storage surface."
        )

    @property
    def backend_type(self):
        return self.__database.backend_type

    @staticmethod
    def _assert_no_semantic_sql(args, kwargs) -> None:
        def visit(value) -> bool:
            if isinstance(value, str):
                return bool(_SEMANTIC_ASSERTION_SQL_RE.search(value))
            if isinstance(value, dict):
                return any(visit(item) for item in value.values())
            if isinstance(value, (list, tuple, set, frozenset)):
                return any(visit(item) for item in value)
            return False

        if visit(args) or visit(kwargs):
            raise PrivacyViolationError(
                "Direct semantic assertion database access is refused through "
                "PrivacyEnforcingStorage; use its governed assertion methods."
            )

    @asynccontextmanager
    async def transaction(self, *, immediate: bool = False):
        """Preserve transactions while keeping each proxied call governed."""
        async with self.__database.transaction(immediate=immediate):
            yield self

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        value = getattr(self.__database, name)
        if not callable(value):
            return value

        async def governed(*args, **kwargs):
            self._assert_no_semantic_sql(args, kwargs)
            return await value(*args, **kwargs)

        return governed


# A captured token identifies one live policy span. Every task, including a
# token-bearing reader, still acquires the same exclusive writer. Native joins
# use exact admitted tasks and explicit parking; context alone cannot lend it.
_transition_lock_reentry_token: "contextvars.ContextVar[Optional[object]]" = (
    contextvars.ContextVar("kestrel_transition_lock_reentry_token", default=None)
)


@contextmanager
def bind_transition_lock_reentry(token: Optional[object], *, replace: bool = False):
    """Bind a span identity without granting writer ownership.

    An explicit replacement with None clears an inherited, retired identity
    when an acknowledged continuation acquires its own policy span.
    """
    if token is None and not replace:
        yield
        return
    reset = _transition_lock_reentry_token.set(token)
    try:
        yield
    finally:
        _transition_lock_reentry_token.reset(reset)


@contextmanager
def outside_native_privacy_lifetime():
    """Start independent work outside the caller's native privacy lifetime.

    A Task created inside a turn is enrolled in the turn's native privacy
    lifetime. The turn's effect-journal retirement, which runs after the turn
    has released CONVERSATION, joins every such Task while still holding the
    privacy-transition lock (#4023). Work started here is not enrolled and
    carries no reentry token, so it takes the privacy lock as a turn of its
    own would.
    """
    with without_owned_coordinators(), bind_transition_lock_reentry(None, replace=True):
        yield


def current_bound_reentry_token() -> Optional[object]:
    """Return the transition-lock reentry token currently BOUND on this task, or ``None``.

    Companion to :func:`bind_transition_lock_reentry`. Where
    :meth:`ReentrantTransitionLock.current_reentry_token` reads the token off the
    LOCK (meaningful only on the task that OWNS the lock), this reads it off the
    CONTEXTVAR — i.e. whatever a surrounding :func:`bind_transition_lock_reentry`
    put there. This is what a NESTED inline executor needs (#2672 review P1
    follow-up): the feature-subagent inline executor is BUILT on the parent inline
    executor's reader task, INSIDE that executor's ``bind_transition_lock_reentry``
    scope, so the owning turn's token is visible here even though this task does not
    own the lock. The nested executor captures it and re-presents it around its OWN
    cross-task tool dispatch, so a durable-identity write invoked by a subagent
    re-enters the owning turn's span instead of deadlocking. Returns ``None`` when no
    reentry token is bound (the anthropic path, or a subagent not nested under a held
    turn lock) — so an unrelated background task, which captured no token, still
    serializes.
    """
    return _transition_lock_reentry_token.get()


def held_transition_reentry_token(agent: object) -> Optional[object]:
    """The reentry token of ``agent``'s transition span held by THIS task, or ``None``.

    Reads the token off the lock (:meth:`ReentrantTransitionLock.current_reentry_token`),
    so it is non-``None`` only on the task that owns the span — the turn task
    of a streamed turn. Never raises: token capture must not break dispatch.
    """
    getter = getattr(agent, "_get_privacy_transition_lock", None)
    if not callable(getter):
        return None
    try:
        lock = getter()
    except Exception:  # noqa: BLE001 - never let token capture break dispatch
        return None
    if not isinstance(lock, ReentrantTransitionLock):
        return None
    return lock.current_reentry_token()


def capture_transition_lock_reentry(agent: object) -> Optional[object]:
    """Capture the reentry authority a foreign task needs for ``agent``'s turn.

    The span owner reads it off the lock; a task that is not the owner but is
    running under a re-presented token (a nested inline executor built on a
    reader task, #2672 review P1 follow-up) passes that bound token on. Both
    halves matter: an executor built on the turn task has no bound token, and
    one built on a reader task does not own the lock.
    """
    held = held_transition_reentry_token(agent)
    return held if held is not None else current_bound_reentry_token()


turn_scoped(
    "transition_lock_reentry",
    variables=(_transition_lock_reentry_token,),
    capture=capture_transition_lock_reentry,
    bind=bind_transition_lock_reentry,
)


class _PrivacySpan:
    """A lifetime identity, never an exclusive-writer capability."""

    def __init__(self, coordinator, root, lifetime_owner=None):
        self.coordinator = coordinator
        self.root = root
        self.lifetime_owner = lifetime_owner
        self.closing = False
        self.active = False
        self.activation_lock = asyncio.Lock()
        self.members = {root: None}
        self.admissions = {}
        self.waits = {}


@dataclass
class _ParkedPrivacyWriter:
    task: asyncio.Task
    depth: int
    targets: tuple
    restoring: bool = False


class ReentrantTransitionLock:
    """Retain one policy span and serialize every protected writer within it.

    A live token identifies a span; it never bypasses writer exclusion. Native
    children can borrow exclusion only while their actual writer is parked in
    an owned wait. The suspended parent regains its complete reentrant frame
    before any continuation or exception handler can run.
    """

    def __init__(self):
        self._lock = asyncio.Lock()
        self._token = None
        self._owner = None
        self._writer = None
        self._depth = 0
        self._native_scopes = set()
        self._native_work = set()
        self._parked = []
        self._changed = set()
        self._root_writers = set()
        self._scope_bindings = {}
        self._callback_scopes = {}

    def _notify(self):
        for future in tuple(self._changed):
            if not future.done():
                future.set_result(None)

    async def _wait_change(self):
        future = asyncio.get_running_loop().create_future()
        self._changed.add(future)
        try:
            await future
        finally:
            self._changed.discard(future)

    @property
    def _members(self):
        return self._token.members if self._token is not None else {}

    @property
    def _admissions(self):
        return self._token.admissions if self._token is not None else {}

    def _scope_for(self, task, *, original=False):
        for scope in self._native_scopes:
            if task in scope.members and (not original or task is scope.root or task in scope.admissions):
                return scope
        return None

    def current_native_scope(self):
        return self._scope_for(asyncio.current_task(), original=True)

    def begin_native_scope(self, lifetime_owner):
        """Record original native lifetime without pinning privacy policy."""
        scope = self.current_native_scope()
        if scope is not None:
            return scope, False
        if self._scope_for(asyncio.current_task()) is not None:
            raise ExecutionAuthorityError("native lifetime requires an original root or accepted child")
        scope = _PrivacySpan(self, asyncio.current_task(), lifetime_owner)
        self._native_scopes.add(scope)
        return scope, True

    def require_native_scope(self, scope, *, retained_owners=None):
        if scope not in self._native_scopes or self.current_native_scope() is not scope:
            raise ExecutionAuthorityError("execution requires its original native privacy lifetime")
        if retained_owners is not None and not any(
            (owner is scope.root or owner in scope.admissions)
            and self._descends_from(asyncio.current_task(), owner, scope=scope)
            for owner in retained_owners
        ):
            raise ExecutionAuthorityError("execution requires an original retained native owner")

    def _is_member(self, task):
        return self._scope_for(task, original=True) is not None

    def admit_owned_task(self, parent, task, admission):
        """Enroll the original child before dispatch, even before policy activation."""
        scope = self._scope_for(parent, original=True)
        if scope is None:
            return False
        if type(admission) is not OwnedTaskAdmission or admission.task is not task:
            raise TypeError("privacy membership requires original native acceptance")
        existing = self._scope_for(task)
        if existing is not None:
            if existing is not scope or scope.admissions.get(task) is not admission:
                raise RuntimeError("privacy task has a different original admission")
            return True
        scope.members[task] = parent
        scope.admissions[task] = admission
        task.add_done_callback(lambda _task: self._notify())
        return True

    def current_reentry_token(self):
        scope = self.current_native_scope()
        return scope if scope is self._token else None

    def locked(self):
        return self._lock.locked()

    async def _activate_scope(self, scope):
        if scope not in self._native_scopes:
            raise RuntimeError("privacy policy span is closed or stale")
        if self._token is scope:
            return
        # Exactly one original member acquires the retained base lock. Other
        # members join that activation and recheck it before trying the base.
        async with scope.activation_lock:
            if scope not in self._native_scopes:
                raise RuntimeError("privacy policy span is closed or stale")
            if self._token is scope:
                return
            await self._lock.acquire()
            if scope not in self._native_scopes:
                self._lock.release()
                raise RuntimeError("privacy policy span is closed or stale")
            self._token = scope
            self._owner = scope.root
            scope.active = True

    async def _enter_span(self):
        task = asyncio.current_task()
        scope = self._scope_for(task)
        if scope is not None:
            await self._activate_scope(scope)
            return False
        presented = _transition_lock_reentry_token.get()
        if isinstance(presented, _PrivacySpan) and presented.coordinator is self:
            if presented is not self._token or presented.closing:
                raise RuntimeError("privacy policy span is closed or stale")
            presented.members[task] = None
            return False
        scope, owned = self.begin_native_scope(None)
        try:
            await self._activate_scope(scope)
        except BaseException:
            self._native_scopes.discard(scope)
            raise
        return owned

    @asynccontextmanager
    async def policy_span(self):
        root = await self._enter_span()
        from kestrel_sovereign._async_ownership import bind_owned_coordinator
        try:
            with bind_owned_coordinator(self):
                yield self
        finally:
            if root:
                await self._close_span(sys.exception())

    def _descends_from(self, task, target, *, scope=None):
        members = self._members if scope is None else scope.members
        seen = set()
        while task is not None and task not in seen:
            if task is target:
                return True
            seen.add(task)
            task = members.get(task)
        return False

    def _writer_eligible(self, task):
        if not self._parked:
            return True
        frame = self._parked[-1]
        if frame.restoring:
            return False
        pending, seen = list(frame.targets), set()
        while pending:
            target = pending.pop()
            if target in seen:
                continue
            seen.add(target)
            if target in self._callback_scopes:
                if self._callback_scopes[target] is self._token:
                    pending.extend(target.tasks)
                continue
            if target not in self._admissions or target.done():
                continue
            if self._descends_from(task, target):
                return True
            # Every edge is a currently suspended, originally admitted wait
            # within this exact lifetime. Generic join ancestry is not authority.
            pending.extend(self._token.waits.get(target, ()))
        return False

    def register_callback_scope(self, scope):
        if not self._is_member(asyncio.current_task()):
            raise RuntimeError("callback scope requires original policy membership")
        self._callback_scopes[scope] = self.current_native_scope()

    def callback_accepted(self, scope, task):
        lifetime = self._callback_scopes.get(scope)
        if lifetime is None or self._scope_for(task) is not lifetime or task not in lifetime.admissions:
            raise RuntimeError("callback requires its original native acceptance")
        self._notify()

    async def _acquire_writer(self, task):
        if self._writer is task:
            self._depth += 1
            return
        while self._writer is not None or not self._writer_eligible(task):
            await self._wait_change()
        scope = self._token
        if (scope is None or self._scope_for(task) is not scope
                or (scope.closing and task is not scope.root and task not in scope.admissions)):
            raise RuntimeError("privacy writer no longer belongs to the retained span")
        self._writer, self._depth = task, 1
        ancestor = task
        while ancestor is not None:
            state = getattr(ancestor, "_kestrel_native_privacy_state", None)
            if state is not None:
                state["entered"] = True
            ancestor = self._members.get(ancestor)

    def _pop_scope_binding(self, task):
        bindings = self._scope_bindings[task]
        binding = bindings.pop()
        if not bindings:
            del self._scope_bindings[task]
        return binding

    async def __aenter__(self):
        root = await self._enter_span()
        task = asyncio.current_task()
        from kestrel_sovereign._async_ownership import bind_owned_coordinator
        binding = bind_owned_coordinator(self)
        binding.__enter__()
        self._scope_bindings.setdefault(task, []).append(binding)
        try:
            await self._acquire_writer(task)
        except BaseException:
            self._pop_scope_binding(task).__exit__(*sys.exc_info())
            if root:
                await self._close_span(sys.exception())
            raise
        if root:
            self._root_writers.add(task)
        return self

    async def __aexit__(self, exc_type, exc, tb):
        task = asyncio.current_task()
        if self._writer is not task:
            raise RuntimeError("privacy writer exit requires its actual owner")
        self._depth -= 1
        if not self._depth:
            self._writer = None
            self._notify()
        binding = self._pop_scope_binding(task)
        try:
            if task in self._root_writers and not self._depth:
                self._root_writers.remove(task)
                await self._close_span(exc)
        finally:
            binding.__exit__(exc_type, exc, tb)
        return False

    @asynccontextmanager
    async def park_native_wait(self, targets):
        task = asyncio.current_task()
        scope = self.current_native_scope()
        if scope is None or scope is not self._token:
            yield
            return
        accepted = tuple(target for target in targets
                         if target in self._admissions or self._callback_scopes.get(target) is scope)
        if not accepted:
            yield
            return
        previous = scope.waits.get(task)
        scope.waits[task] = accepted
        self._notify()
        try:
            if self._writer is not task:
                yield
                return
            frame = _ParkedPrivacyWriter(task, self._depth, accepted)
            self._parked.append(frame)
            self._writer, self._depth = None, 0
            self._notify()
            try:
                yield
            finally:
                pending = sys.exception()
                frame.restoring = True
                cancellation = None
                while self._writer is not None or self._parked[-1] is not frame:
                    try:
                        await self._wait_change()
                    except asyncio.CancelledError as error:
                        cancellation = execution_observation_error(cancellation, error, prefer_cancellation=True)
                self._parked.pop()
                self._writer, self._depth = task, frame.depth
                self._notify()
                if cancellation is not None:
                    raise execution_observation_error(pending, cancellation,
                        prefer_cancellation=isinstance(pending, asyncio.CancelledError))
        finally:
            if previous is None:
                scope.waits.pop(task)
            else:
                scope.waits[task] = previous
            self._notify()

    @asynccontextmanager
    async def yield_native_writer(self):
        task = asyncio.current_task()
        if self._writer is not task:
            yield
            return
        depth = self._depth
        self._writer, self._depth = None, 0
        self._notify()
        try:
            yield
        finally:
            pending, cancellation = sys.exception(), None
            while True:
                try:
                    await self._acquire_writer(task)
                    break
                except asyncio.CancelledError as error:
                    cancellation = execution_observation_error(cancellation, error, prefer_cancellation=True)
            self._depth = depth
            if cancellation is not None:
                raise execution_observation_error(pending, cancellation,
                    prefer_cancellation=isinstance(pending, asyncio.CancelledError))

    async def _close_span(self, pending):
        await self.close_native_scope(self._token, pending)

    def _native_scope_children(self, scope, *, root=None):
        """Select only this original lifetime's accepted join obligations."""
        if scope not in self._native_scopes:
            raise RuntimeError("native privacy lifetime is already retired")
        if root is not None and self._scope_for(root, original=True) is not scope:
            raise ExecutionAuthorityError("native join requires its original admitted root")
        from kestrel_sovereign._async_ownership import owned_task_join_ancestors
        current = asyncio.current_task()
        ancestors = owned_task_join_ancestors(current) if root is not None else ()
        return [task for task in scope.admissions
                if task is not current and (root is None or (
                    task is not root and task not in ancestors
                    and self._descends_from(task, root, scope=scope)))]

    def native_scope_control(self, scope, *, root):
        """Observe settled native controls without adopting consumer context.

        Pending work remains owned by the asynchronous join. Ordinary consumer
        failures cannot establish a business journal's uncertainty by ancestry.
        """
        terminal = None
        for child in self._native_scope_children(scope, root=root):
            if child.done():
                error = owned_task_error(child)
                if is_execution_control_error(error):
                    terminal = execution_observation_error(terminal,
                        execution_native_source_error(error))
        return terminal

    async def join_native_scope(self, scope, pending=None, *, root=None):
        """Join original accepted owners without retiring their privacy backing.

        A journal seals only after its own admitted descendants settle. An
        enclosing privacy lifetime can outlive that journal; its ancestors and
        unrelated cohorts are neither business authority nor join obligations.
        Full privacy retirement additionally waits for its physical writer.
        """
        terminal = pending
        harvested = set()
        while True:
            # A journal's seal certifies its whole original subtree, including
            # owners already completed before close. General privacy cleanup
            # only joins outstanding owners; it does not replay handled errors.
            children = [task for task in self._native_scope_children(scope, root=root)
                        if task not in harvested and (root is not None or not task.done())]
            active_writer = root is None and self._token is scope and self._writer is not None
            if not children and not active_writer:
                break
            for child in children:
                outcome = await await_owned_task(child)
                harvested.add(child)
                if outcome.error is not None and is_execution_control_error(outcome.error):
                    terminal = execution_observation_error(terminal, outcome.error,
                        prefer_cancellation=isinstance(terminal, asyncio.CancelledError))
                terminal = execution_observation_error(terminal, outcome.cancellation,
                    prefer_cancellation=isinstance(terminal, asyncio.CancelledError))
            if root is None and self._token is scope and self._writer is not None:
                try:
                    await self._wait_change()
                except asyncio.CancelledError as error:
                    terminal = execution_observation_error(terminal, error,
                        prefer_cancellation=isinstance(terminal, asyncio.CancelledError))
        return terminal

    async def close_native_scope(self, scope, pending=None):
        """Retire originals after their journal and protected writers settle."""
        if scope not in self._native_scopes:
            raise RuntimeError("native privacy lifetime is already retired")
        scope.closing = True
        if self._token is scope and self._writer is asyncio.current_task():
            raise RuntimeError("cannot retire a native lifetime inside its writer frame")
        terminal = await self.join_native_scope(scope, pending)
        if self._token is scope:
            self._token = self._owner = None
            self._lock.release()
        self._native_scopes.remove(scope)
        for cohort, lifetime in tuple(self._callback_scopes.items()):
            if lifetime is scope:
                self._callback_scopes.pop(cohort)
        for task in scope.admissions:
            self._native_work.discard(task)
        scope.members.clear()
        scope.admissions.clear()
        self._notify()
        if terminal is not None and terminal is not pending:
            raise terminal

    def capture_native_work_factory(self, *, acquire_span=True):
        parent = asyncio.current_task()
        captured = self.current_native_scope()
        lender = capture_owned_task_lender()

        def start(operation, context=None, *, name="privacy-owned-native-work", on_completion=None,
                  acquire_span=acquire_span, admission=None, retirement_resource=None,
                  lender_capture=_AUTOMATIC_TASK_LENDER):
            return self.start_owned_native_work(operation, context=context, name=name,
                on_completion=on_completion, acquire_span=acquire_span,
                admission=admission, retirement_resource=retirement_resource,
                _parent=parent if captured is not None else None, _span=captured,
                _lender_capture=lender if lender_capture is _AUTOMATIC_TASK_LENDER else lender_capture)
        return start

    def start_owned_native_work(self, operation, *, context=None,
                                name="privacy-owned-native-work", acquire_span=True,
                                on_completion=None, admission=None, retirement_resource=None,
                                _parent=None, _span=None, _lender_capture=_AUTOMATIC_TASK_LENDER):
        parent = asyncio.current_task() if _parent is None else _parent
        captured = self.current_native_scope() if _span is None else _span
        if captured is not None and (
            captured not in self._native_scopes or self._scope_for(parent, original=True) is not captured
            or parent.done() or (captured.closing and parent not in captured.admissions)
        ):
            raise RuntimeError("native work factory belongs to a closed privacy span")
        retained = asyncio.get_running_loop().create_future()
        state = {"entered": False}

        async def run():
            opening = await retained
            if opening is not None:
                raise opening
            from kestrel_sovereign._async_ownership import bind_owned_coordinator
            # This module owns the privacy carrier. A newly created worker
            # presents its actual admission, while every other turn value stays
            # in the consumer context copied when that Task was constructed.
            with bind_owned_coordinator(self), bind_transition_lock_reentry(captured, replace=True):
                if acquire_span:
                    async with self:
                        return await operation()
                return await operation()

        if admission is None:
            admission = OwnedTaskAdmission()
        lender = (capture_owned_task_lender() if _lender_capture is _AUTOMATIC_TASK_LENDER
                  else _lender_capture)
        opening = None
        try:
            task = create_owned_task(run(), name=name, context=context,
                admission=admission, retain_originals=True, on_completion=on_completion,
                retirement_resource=retirement_resource, lender_capture=lender)
        except BaseException as error:
            if admission.task is None:
                raise
            # Its start gate already failed, but this is still the original
            # accepted Task. Publish its native ownership before handing it
            # to a callback cohort; no failed opening can enter the body.
            task, opening = admission.task, error
        try:
            if captured is not None:
                self.admit_owned_task(parent, task, admission)
            task._kestrel_native_privacy_state = state
            self._native_work.add(task)
            def completed(finished):
                owned_task_error(finished)
                self._native_work.discard(finished)
            task.add_done_callback(completed)
        except BaseException as error:
            self._native_work.discard(task)
            _retain_owned_admission_error(task, execution_observation_error(opening, error),
                admission=admission, gate=retained)
            return task
        retained.set_result(opening)
        return task
    async def join_owned_native_work(self):
        from kestrel_sovereign._async_ownership import owned_task_join_ancestors

        current = asyncio.current_task()
        joining = owned_task_join_ancestors(current)
        terminal = None
        for task in tuple(self._native_work):
            if (task is current or task in joining
                    or not task._kestrel_native_privacy_state["entered"]):
                continue
            outcome = await await_owned_task(task)
            if outcome.error is not None and is_execution_control_error(outcome.error):
                terminal = execution_observation_error(terminal, outcome.error,
                        prefer_cancellation=isinstance(terminal, asyncio.CancelledError))
            terminal = execution_observation_error(terminal, outcome.cancellation,
                    prefer_cancellation=isinstance(terminal, asyncio.CancelledError))
        if terminal is not None:
            raise terminal


@asynccontextmanager
async def optional_transition_lock(lock):
    """Hold ``lock`` for the block if provided, else run unguarded (#2672 review P1).

    ``lock`` is the agent's privacy-transition lock
    (``KestrelAgent._privacy_transition_lock``), the same mutex a privacy-mode
    transition holds while it flips the mode across every state holder. A direct
    durable user-content writer (rename, description, discovery history, user name,
    SOUL) that checks the privacy mode and THEN ``await``s its persistence must
    hold this lock across BOTH steps, or a transition can land the mode change in
    the ``await`` gap — the writer passes the NORMAL-mode check, the mode flips to
    EPHEMERAL, and the write persists anyway. Holding the lock makes the writer and
    the transition mutually exclusive, so the writer either completes fully before
    the flip or re-checks the mode after it and skips. ``None`` (raw storage /
    offline CLI paths with no running agent) runs unguarded, preserving prior
    behaviour.
    """
    if lock is None:
        yield
    else:
        async with lock:
            yield


def persistent_writes_allowed(policy) -> bool:
    """Whether ``policy`` permits durable, user-derived writes now (#2672).

    ``policy`` exposes ``allows_persistent_writes()``: the agent's
    :class:`PrivacyEnforcingStorage`. ``None`` (raw storage, offline CLI,
    tests) imposes no gate, preserving prior behaviour. A probe that raises
    denies: a mode that cannot be read does not permit a write. A writer that
    awaits between this check and its write holds the transition lock across
    both (:func:`optional_transition_lock`).
    """
    if policy is None:
        return True
    try:
        return bool(policy.allows_persistent_writes())
    except Exception as e:  # noqa: BLE001 - a failed probe denies the write
        logger.debug("persist-policy probe failed, denying: %s", type(e).__name__)
        return False


def _resolve_transition_lock(holder):
    """Best-effort resolve an agent's privacy-transition lock, or ``None``.

    Accepts an object exposing ``_get_privacy_transition_lock()`` (the agent) or a
    plain lock. Returns ``None`` when neither is available (test/CLI shapes), so
    the writer runs unguarded rather than failing.
    """
    if holder is None:
        return None
    getter = getattr(holder, "_get_privacy_transition_lock", None)
    if callable(getter):
        try:
            return getter()
        except Exception:  # noqa: BLE001 - never let lock resolution block a write
            return None
    # Already a lock (has async context-manager protocol).
    if hasattr(holder, "__aenter__"):
        return holder
    return None


# ── Shared-lease reentry for the durable persistence gate (#3484) ──
#
# A task holding the gate shared must be able to persist again without waiting:
# once a transition queues, writer preference makes every NEW shared acquire
# wait behind it, and the transition waits for the holder, so a holder that
# acquired again would wait on itself. Keying that reentry on the task is not
# enough. The holder may await work on a child task (``asyncio.wait_for`` on
# Python 3.11, an awaited ``create_task``), and the child's acquire then waits
# behind the queued transition while the holder awaits the child.
#
# Each ``shared()`` frame therefore publishes a hold in this ContextVar. A task
# created inside the frame inherits it, and a live inherited hold admits the
# child to the same lease without waiting. A hold dies when its frame exits, so
# a detached child that runs later finds a dead hold and acquires normally. The
# lease's read lock is released only when its last hold exits, so a child still
# inside when its parent exits keeps the gate held, and a transition still
# waits for every live holder.
_DURABLE_GATE_SHARED_HOLDS: "contextvars.ContextVar[Tuple[_SharedGateHold, ...]]" = (
    contextvars.ContextVar("kestrel_durable_persistence_gate_shared_holds", default=())
)


class _SharedGateLease:
    """One read lease on a gate's lock, released when its last hold exits."""

    __slots__ = ("holds",)

    def __init__(self) -> None:
        self.holds = 0


class _SharedGateHold:
    """One ``shared()`` frame's claim on a lease; live until that frame exits."""

    __slots__ = ("gate", "lease", "task")

    def __init__(self, gate: "DurablePersistenceGate", lease: _SharedGateLease) -> None:
        self.gate = gate
        self.lease = lease
        self.task = asyncio.current_task()

    @property
    def live(self):
        return self in self.gate._shared_frames


class _ExclusiveGateHold:
    """One native exclusive acquisition, never a reusable task credential."""

    __slots__ = ('gate', 'task', 'live', 'holds')

    def __init__(self, gate):
        self.gate = gate
        self.task = asyncio.current_task()
        self.live = True
        self.holds = 1


class _OriginalJournalGateBusy(RuntimeError):
    """The original terminal row cannot immediately retain its privacy policy."""


class DurablePersistenceGate:
    """Shared/exclusive gate between durable signal persistence and a privacy flip (#3316).

    Durable signal persistence computes a privacy projection of the envelope
    and then awaits its commit. Unguarded, a NORMAL projection can be computed,
    the mode can change to EPHEMERAL while the commit is blocked, and the stale
    plaintext projection can commit after the transition. That
    projection-vs-commit race is the only thing this gate guards:

      * ``SignalDispatcher.dispatch_signal`` holds it SHARED around projection
        and durable commit, so concurrent dispatches never serialize on each
        other;
      * ``privacy_transition()`` holds it EXCLUSIVE, acquired after
        CONVERSATION and the privacy-transition lock, so a mode change waits
        for every in-flight persist and no persist can straddle it.

    It is deliberately NOT the privacy-transition lock. Every turn holds that
    lock for its whole body (#3310), so persisting under it queued every signal
    — inbound channel/A2A ACK ingress and the scheduler's cron dispatches alike
    — behind whatever turn was in flight.

    A third holder takes it SHARED: the Workflows ``await_signal`` host hook
    (``KestrelAgent.workflow_await_signal_privacy_transition_lock``, #3484)
    holds it around "privacy check, then matcher/CAS", so no privacy
    transition completes inside that span, and the hook never queues behind
    a turn. A fourth does the same around "privacy check, then store": every
    sovereignty export (#2875), through :func:`guarded_backup_store`, which
    refuses to export without it.

    The gate is a leaf: nothing acquires CONVERSATION or the privacy-transition
    lock while holding it, so the global order stays CONVERSATION -> privacy
    transition -> persistence gate. Exclusive ownership is task-reentrant, and
    the owning task's shared acquisitions are admitted without waiting, so a
    signal dispatched inline by the transition body persists under the mode it
    is installing instead of waiting on its own task.

    Shared ownership is reentrant by context, not by task: a shared frame's
    hold is carried in a ContextVar, so the holder and every task created
    while it holds (and awaited by it) re-enter the same lease without
    waiting. A hook holder that dispatches a signal, directly or from a child
    task, therefore cannot deadlock against a transition queued while it
    holds. A hold dies with its frame; a task that runs after that acquires
    normally. A task inside its own shared frame cannot take the gate
    exclusive; that upgrade would wait on itself, so it is refused. A task
    that only inherited a live hold may be detached from its holder, so its
    transition waits for the lease like any other, unless that holder is
    physically joining the current task. That upgrade is refused as a
    completion cycle; the join cannot grant an exclusive lease. Writer preference comes from
    :class:`AsyncReaderWriterLock`: once a transition queues, new persists
    wait behind it.
    """

    def __init__(self) -> None:
        self._lock = AsyncReaderWriterLock()
        self._owner: Optional["asyncio.Task"] = None
        self._exclusive_hold: Optional[_ExclusiveGateHold] = None
        self._shared_frames: set[_SharedGateHold] = set()
        self._shared_lock = DurablePersistenceGateSharedLock(self)

    def locked(self) -> bool:
        """Whether a persist or a transition currently holds the gate."""
        return self._lock.locked()

    def _owned_by_current_task(self) -> bool:
        task = asyncio.current_task()
        return task is not None and self._owner is task

    def _capture_original_exclusive_hold(self):
        """Capture only the current task's actual lexical acquisition."""
        return self._exclusive_hold if self._owned_by_current_task() else None

    def _release_exclusive_hold(self, hold):
        hold.holds -= 1
        if hold.holds == 0:
            self._exclusive_hold = None
            self._lock.release()

    @asynccontextmanager
    async def _retain_original_exclusive_hold(self, hold):
        """Pin the original lock for a fixed journal child joined by its owner.

        This is not inherited shared or exclusive work authority. Even if the
        original frame unwinds, its native lock cannot be released underneath
        an admitted journal's SQL/COMMIT/reset cleanup.
        """
        if (type(hold) is not _ExclusiveGateHold or hold.gate is not self
                or self._exclusive_hold is not hold or not hold.live):
            raise RuntimeError('Original exclusive privacy hold retired')
        hold.holds += 1
        try:
            yield
        finally:
            self._release_exclusive_hold(hold)

    def _live_shared_hold(self) -> Optional[_SharedGateHold]:
        """The innermost live shared hold on this gate in the current context."""
        for hold in reversed(_DURABLE_GATE_SHARED_HOLDS.get()):
            if hold.gate is self and hold.live:
                return hold
        return None

    def _held_shared_by_current_task(self) -> bool:
        """Refuse upgrades blocked by this task or a caller joining it.

        Original live frames are inventoried by this gate, independent of
        copied or absent task context. Actual joins only detect a completion
        cycle; they never grant admission or allow a lease upgrade.
        """
        from kestrel_sovereign._async_ownership import owned_task_join_ancestors

        task = asyncio.current_task()
        joining = owned_task_join_ancestors(task)
        return any(
            hold.task is task or hold.task in joining
            for hold in self._shared_frames
        )

    @asynccontextmanager
    async def shared(self):
        """Hold the gate for one durable projection-and-commit."""
        if self._owned_by_current_task():
            yield
            return
        inherited = self._live_shared_hold()
        if inherited is None:
            await self._lock.acquire_read()
            lease = _SharedGateLease()
        else:
            lease = inherited.lease
        async with self._hold_shared_lease(lease):
            yield

    @asynccontextmanager
    async def _original_journal(self, exclusive_hold=None):
        """Protect one original journal without waiting on a transition owner.

        Ingress still uses blocking shared admission. Routing runs outside
        that leaf lock, so its later terminal row must not wait for a privacy
        transition which may itself be awaiting the dispatch's completion.
        """
        if exclusive_hold is not None:
            async with self._retain_original_exclusive_hold(exclusive_hold):
                yield
            return
        inherited = self._live_shared_hold()
        if inherited is None:
            if not self._lock.try_acquire_read():
                raise _OriginalJournalGateBusy('Original terminal journal privacy gate busy')
            lease = _SharedGateLease()
        else:
            lease = inherited.lease
        async with self._hold_shared_lease(lease):
            yield

    @asynccontextmanager
    async def _hold_shared_lease(self, lease):
        lease.holds += 1
        hold = _SharedGateHold(self, lease)
        self._shared_frames.add(hold)
        token = _DURABLE_GATE_SHARED_HOLDS.set(
            _DURABLE_GATE_SHARED_HOLDS.get() + (hold,)
        )
        try:
            yield
        finally:
            self._shared_frames.remove(hold)
            lease.holds -= 1
            if lease.holds == 0:
                self._lock.release_read()
            _DURABLE_GATE_SHARED_HOLDS.reset(token)

    def shared_lock(self) -> "DurablePersistenceGateSharedLock":
        """Return this gate's reusable ``async with`` shared-lease object."""
        return self._shared_lock

    @asynccontextmanager
    async def exclusive(self):
        """Hold the gate for one privacy transition.

        A nested acquisition by the owning task holds nothing extra; only the
        outermost frame releases the gate.
        """
        if self._owned_by_current_task():
            yield
            return
        if self._held_shared_by_current_task():
            raise RuntimeError(
                "A task holding the durable persistence gate shared cannot "
                "take it exclusive: the transition would wait on itself"
            )
        await self._lock.acquire()
        self._owner = asyncio.current_task()
        hold = self._exclusive_hold = _ExclusiveGateHold(self)
        try:
            yield
        finally:
            hold.live = False
            self._owner = None
            self._release_exclusive_hold(hold)


class DurablePersistenceGateSharedLock:
    """A reusable async context manager that holds a gate SHARED (#3484).

    :meth:`DurablePersistenceGate.shared` returns a one-shot context manager.
    An integration that is handed one lock object and enters it repeatedly,
    from several tasks at once, needs ``__aenter__``/``__aexit__`` on the
    object itself. Each entry is one :meth:`DurablePersistenceGate.shared`
    frame, released by the task that entered it; nested entries by one task
    unwind in order. An entry made while the caller's context already holds
    the gate, including from a task created inside the holder's span,
    re-enters that lease instead of queueing behind a transition.

    Holding it guarantees one thing: no privacy transition completes while it
    is held, because ``privacy_transition()`` takes the same gate exclusive.
    It does not wait for an in-flight turn, which holds the privacy-transition
    lock and never this gate.
    """

    def __init__(self, gate: DurablePersistenceGate) -> None:
        self._gate = gate
        self._held: Dict["asyncio.Task", List[Any]] = {}

    async def __aenter__(self) -> "DurablePersistenceGateSharedLock":
        task = asyncio.current_task()
        if task is None:
            raise RuntimeError(
                "The durable persistence gate lock requires an asyncio task"
            )
        lease = self._gate.shared()
        await lease.__aenter__()
        self._held.setdefault(task, []).append(lease)
        return self

    async def __aexit__(self, exc_type, exc, tb) -> Optional[bool]:
        task = asyncio.current_task()
        leases = self._held.get(task) if task is not None else None
        if not leases:
            raise RuntimeError(
                "The durable persistence gate lock was released by a task "
                "that does not hold it"
            )
        lease = leases.pop()
        if not leases:
            del self._held[task]
        return await lease.__aexit__(exc_type, exc, tb)


@asynccontextmanager
async def optional_durable_persistence_gate(gate):
    """Hold ``gate`` shared for the block if provided, else run unguarded.

    ``None`` is the lightweight embedding with no privacy-transition machinery
    (a host or test shape that exposes no ``_get_durable_persistence_gate``);
    it has no transition to race, so it persists unguarded as before.
    """
    if gate is None:
        yield
    else:
        async with gate.shared():
            yield


def _resolve_durable_persistence_gate(holder) -> Optional[DurablePersistenceGate]:
    """Return ``holder``'s durable persistence gate, or ``None`` if it has none."""
    getter = getattr(holder, "_get_durable_persistence_gate", None)
    if not callable(getter):
        return None
    return getter()


class PrivacyTransitionGuardUnavailableError(RuntimeError):
    """The holder exposes no durable persistence gate to hold against a transition."""


def require_durable_persistence_gate(holder) -> DurablePersistenceGate:
    """Return ``holder``'s durable persistence gate, refusing when it has none.

    :func:`optional_durable_persistence_gate` runs unguarded without a gate,
    which suits a persist with no privacy check to race. A writer whose
    privacy check authorizes an effect it cannot take back, such as a
    sovereignty export leaving the host (#2875), must not act on a check a
    transition can invalidate before the write lands, so it refuses instead.
    """
    gate = _resolve_durable_persistence_gate(holder)
    if not isinstance(gate, DurablePersistenceGate):
        raise PrivacyTransitionGuardUnavailableError(
            "the agent exposes no durable persistence gate to hold against a "
            "privacy transition"
        )
    return gate


class BackupPolicyUnavailableError(RuntimeError):
    """The storage exposes no privacy policy that could permit a backup."""


def require_backup_permitted(storage) -> None:
    """Refuse unless ``storage``'s current privacy mode permits a backup.

    Reads the policy :meth:`PrivacyEnforcingStorage.create_backup_blob`
    enforces. Raises :class:`PrivacyViolationError` when the mode forbids a
    backup, and :class:`BackupPolicyUnavailableError` when the storage exposes
    no such policy, since a storage with none cannot permit one.
    """
    allows_backups = getattr(storage, "allows_backups", None)
    if not callable(allows_backups):
        raise BackupPolicyUnavailableError(
            "the agent's storage exposes no privacy policy that could permit "
            "a backup"
        )
    if allows_backups() is True:
        return
    mode = getattr(getattr(storage, "privacy_mode", None), "value", None)
    raise PrivacyViolationError(
        f"the agent's privacy mode ({mode}) does not permit backups"
    )


@asynccontextmanager
async def guarded_backup_store(holder, storage):
    """Hold ``holder``'s persistence gate shared across one backup store (#2875).

    The one guard every sovereignty export holds around its store: the
    ``export_sovereignty`` tool (and ``/api/sovereignty/export`` through it)
    and the sleep cycle's export, which the scheduler runs. The policy is read
    after the gate is acquired, so a transition that completed first is seen
    and refused, and one that arrives during the block waits for it, because
    ``privacy_transition()`` takes the same gate exclusive. Raises before the
    block runs when ``holder`` has no gate
    (:class:`PrivacyTransitionGuardUnavailableError`) or the policy refuses
    (see :func:`require_backup_permitted`).

    The block must not release the gate under a store still in flight: run a
    blocking store through
    :func:`kestrel_sovereign._async_ownership.run_blocking_operation`, or an
    owned task, so caller cancellation waits for the store to finish.
    """
    gate = require_durable_persistence_gate(holder)
    async with gate.shared():
        require_backup_permitted(storage)
        yield


def _resolve_privacy_policy_epoch(holder) -> Optional[str]:
    """Return ``holder``'s privacy policy epoch, or ``None`` if it has none.

    ``None`` is the lightweight embedding with no privacy-transition
    machinery: it cannot name the policy an event was committed under, so the
    dispatcher writes that event no ingress trust receipt (#3484). A getter
    that exists but answers with anything other than a non-empty string is a
    defect, not an absent policy, and fails the persist.
    """
    getter = getattr(holder, "_get_privacy_policy_epoch", None)
    if not callable(getter):
        return None
    epoch = getter()
    if type(epoch) is not str or not epoch:
        raise TypeError("privacy policy epoch must be a non-empty string")
    return epoch


# ── Privacy-aware graph write policy (#2672) ─────────────────────────────────
#
# The knowledge graph is durable storage. In a volatile privacy mode —
# EPHEMERAL ("leave no trace"), ISOLATED ("session buffer only"), and
# DEIDENTIFIED (raw content never persists; only evidence-backed de-identified
# records do, through ``store_deidentified_records``): every mode whose policy
# disallows persistent writes — a durable graph write is a real privacy leak.
# Facts, todos, decisions, concepts, and consolidated episodes
# are all derived from user conversation input. The pre-#2672 wrapper waved
# every graph write through as "structural, not PII", which let those
# user-derived nodes reach the backend directly, *outside* the #1760
# post-response gate, and let feature code bypass enforcement entirely by
# reaching through the raw ``.graph`` / ``.graph_store`` surfaces.
#
# A prior revision admitted a small allowlist by node-type/key/label plus a
# generic "is this value content-free-shaped?" check, and used a boolean
# ``control_plane=True`` marker for the value-bearing types. The third Terra
# review rejected both halves:
#
#   * P1 — a generic "short single-line string" check treats any secret under
#     ~512 chars as content-free, so a secret fits inside a ``hash`` / ``type`` /
#     ``source_path`` field. Shape-of-a-string is not semantics-of-a-field.
#   * P2 — ``control_plane=True`` is a publicly forgeable boolean on a public
#     method signature: ANY feature/tool passes it to self-authorize.
#
# The policy is now a TWO-tier default-deny where each tier closes one finding:
#
#   1. Content-free structural types — ``document`` (constitution byte-anchor)
#      and ``audit_anchor`` (tamper-evidence receipt), plus the ``governed_by``
#      governance edge. Their fields are hashes / counts / timestamps / an enum
#      literal BY CONSTRUCTION, so they are admitted on the ordinary (untrusted)
#      path — but every field is now validated by a PER-FIELD SEMANTIC validator
#      (a ``hash`` must be hex of a hash's length, a ``*_at`` must parse as an
#      ISO-8601 timestamp, an ``entries_count`` must be a non-negative int, a
#      ``type`` must be a known literal, ``document.hash`` must equal the node's
#      own content-hash id). A short secret is not a 64-hex digest, not a
#      timestamp, not an int, not the literal ``"Constitution"`` — so it fails
#      closed in EVERY field (finding P1). Labels are pinned to exact literals /
#      a fixed regex.
#
#   2. The ``agent`` control-plane identity node (DID, constitution / doctrine
#      anchors, genesis audit, bootstrap + lifecycle state). It carries the
#      control-plane CAPABILITY marker (``acquire_control_plane_capability()`` —
#      see below). Its content-free fields are per-field validated, and — the
#      load-bearing part — its FREE-TEXT fields (``name`` / ``description`` /
#      ``expected_duration`` identity text AND the governance-receipt blobs
#      ``genesis_audit`` / ``genesis_audit_history`` / ``emancipation_contract`` /
#      ``constitution_reanchor`` / ``doctrine_bundle_reanchor``) are admitted in a
#      volatile mode ONLY when CARRIED ALONG UNCHANGED from the stored node (or the
#      CAS ``expected`` snapshot). That CONTENT check, not the capability, is what
#      closes the free-text leak the review reproduced.
#
#      ``constitution_amendment_artifact`` (the signed reanchor receipt) is NOT a
#      tier-2 type: it is ALWAYS a fresh node (its id is its own content hash), so
#      its free-text ``source_path`` / ``signer`` / ``verification`` could never be
#      carried along — admitting it would be exactly the fresh-free-text channel
#      the review reproduced. It is default-denied. No boot path needs it (see
#      finding P3 below).
#
# IMPORTANT — the capability is same-process defense-in-depth, NOT an unforgeable
# authorization boundary. The third Terra review proved the earlier "unforgeable"
# claim false: the governance writers are mixin methods ON THE AGENT, and feature
# code holds the agent, so ANY in-process signal the writers use (caller-frame
# provenance, a held token, a module singleton) is reachable/forgeable by feature
# code running in the same interpreter — a feature can ``exec`` a helper into a
# real trusted module's ``__dict__`` and obtain the token. The privacy guarantee
# therefore CANNOT rest on caller identity; it rests on CONTENT (per-field
# validation + the carried-along free-text boundary). The genuinely hard boundary
# for untrusted feature code is the separate-process isolated feature runtime
# (``features/isolated_runtime.py``); the capability only keeps FIRST-PARTY
# governance code from accidentally tripping the gate and documents intent.
#
# The two user-derived surfaces the review told us NOT to blanket-trust —
# ``agent.description`` (free text) and ``feature_config.config`` (an arbitrary
# settings dict) — are gated at their SINGLE SOURCE OF TRUTH:
# ``bootstrap.service.persist_agent_description`` and ``Feature.persist_config``
# skip their durable writes entirely in a volatile mode. ``feature_config`` is
# therefore NOT in the allowlist at all, and ``agent.description`` reaching the
# node directly is refused by the carried-along boundary above unless unchanged
# (finding P3).
#
# Finding P3 — preserve volatile boot/governance through the SMALLEST EXPLICIT
# source-of-truth path, never a wrapper free-text channel. The one governance
# receipt that MUST persist fresh in a volatile mode is the first-cognition
# GENESIS AUDIT receipt (it gates cognition and runs regardless of privacy mode).
# It cannot be carried along (it is, by definition, fresh), so admitting it via
# this wrapper would reopen the free-text channel. Instead the genesis-audit
# writers persist it to the RAW store directly
# (``ConstitutionMixin._governance_graph_store`` → ``agent._raw_storage``), the
# same low-level store inception uses for the initial agent node — a first-party,
# content-addressed governance write that never traverses the feature-facing
# wrapper. The other governance ceremonies do not need a fresh wrapper free-text
# write: ``mark_stale_bootstrap`` / the doctrine BOOT anchor copy the node and
# mutate only content-free state (free-text carried unchanged → admitted); the
# runtime ``!reanchor-constitution`` command is blocked earlier by the volatile
# ``store_file`` gate; a runtime doctrine reanchor's fresh ``doctrine_bundle_reanchor``
# receipt fails closed in a volatile mode (a governance ceremony that mutates
# durable state belongs in a persistent mode). NORMAL / PUBLIC / ANONYMOUS are
# unaffected (the wrapper never governs a persistent-write mode).
#
# Residual (documented, not hidden): closing the free-text wrapper channel does
# NOT close the raw store — an in-process feature can still reach
# ``agent._raw_storage`` and write arbitrary nodes/free-text there, exactly like
# the genesis-audit writer does. That is the SAME residual as the raw-store note
# below and requires process isolation to close; this fix only guarantees the
# SANCTIONED wrapper surface is no longer a free-text channel.
#
# The SAME residual covers the ungoverned raw store, ``agent._raw_storage`` (and
# its ``.db``), which every in-process feature can reach off the agent object. It
# is a privileged, first-party control-plane handle — the store BELOW this wrapper
# that core paths use to persist identity/anchor state regardless of privacy mode
# — NOT part of the feature-facing storage API. This wrapper is the governed API
# surface for the SANCTIONED path (features persist via ``agent.storage``); it is
# not, and cannot be, an in-process sandbox, because first-party code sharing this
# interpreter can already reach anything (the capability-forgery note above is the
# same point). What this wrapper DOES guarantee is that the sanctioned surface has
# no accidental leak: ``.graph`` / ``.graph_store`` return a governing proxy that
# refuses the raw ``db`` handle and any un-allowlisted attribute (#2672 review P1),
# so ``storage.graph.db`` / ``storage.graph.<write>`` cannot slip a write past the
# boundary. The hard boundary against UNTRUSTED extension code is process
# isolation (``features/isolated_runtime.py``), which never receives ``_raw_storage``.
#
# Everything else — user-derived types, unknown types (now including
# ``constitution_amendment_artifact``), payload-bearing structural edges, and a
# fresh/changed free-text field — fails closed with a ``PrivacyViolationError``
# the tool caller can see. NORMAL / PUBLIC / ANONYMOUS (any mode that allows
# persistent writes) is unaffected.
#
# The ``agent`` key set is the COMPLETE governance vocabulary the production
# writers set (inception_service, agent/constitution, agent/doctrine_bundle,
# bootstrap/service, features/bootstrap, graduate_service, kestrel_agent,
# setup/constitution_reanchor, setup/overlay_anchor). A field missing here makes
# a born-volatile agent fail closed on a legitimate governance write, so a NEW
# governance field must be added consciously with a validator. Adding a type,
# key, or trusted module REQUIRES a test proving the written node carries no user
# content (see ``tests/unit/test_privacy_graph_boundary.py``).


# ── Control-plane write capability — same-process defense-in-depth (#2672) ────
#
# HONESTY NOTE (corrects an earlier false claim). A prior revision presented this
# capability as an "unforgeable" authorization boundary issued by caller-frame
# module-dict provenance. The third Terra review proved that false: any in-process
# code can ``import`` a trusted module and ``exec`` a helper into its real
# ``__dict__``; that helper's frame then has the exact ``f_globals`` identity the
# issuer checks, so it obtains the genuine token. There is NO same-interpreter
# provenance (module-dict identity, ``__name__``, a code-object check) and NO
# held/module token that feature code cannot reach, because the governance writers
# are mixin methods on the agent and features hold the agent.
#
# So this capability is NOT relied on for the privacy guarantee. The guarantee is
# CONTENT-based: per-field semantic validation for content-free fields, and the
# carried-along free-text boundary (``_StructuralNodeShape.free_text_carry_along``)
# for the ``agent`` node's user-derived free-text — a fresh/changed ``description`` is
# refused even to a caller holding a genuine (forged) capability. The capability
# is kept only as a coarse type gate and to document which writes are governance;
# ``acquire_control_plane_capability()`` still verifies module-dict provenance so
# a stray non-governance import can't casually pass it, but that is convenience,
# not security. The hard boundary for untrusted feature code is process isolation
# (``features/isolated_runtime.py``). This is stated plainly so no future reader
# mistakes the capability for an authorization boundary again.
#
#   * The sole instance is closure-private (no importable module attribute), and
#     the wrapper accepts it by object IDENTITY (``is``) — a boolean, a lookalike,
#     or a fresh ``_ControlPlaneCapability()`` are refused. This stops ACCIDENTAL
#     passes and trivially-forged markers, not a determined in-process attacker.


class _ControlPlaneCapability:
    """Marker that a durable graph write is a first-party governance write.

    Same-process defense-in-depth, NOT an authorization boundary (see the header
    HONESTY NOTE). The sole instance is closure-private and the wrapper checks it
    by ``is`` identity, so a boolean or a fresh ``_ControlPlaneCapability()`` won't
    stand in — this stops accidental/trivially-forged passes, not a determined
    in-process attacker. The privacy guarantee is carried by content validation
    and the carried-along identity boundary, not by this marker.
    """

    __slots__ = ()


# Fully-qualified module names whose namespace may obtain the control-plane
# marker. Each is a first-party governance / identity / bootstrap writer. The
# ``__dict__``-identity check below only distinguishes a casual import from a
# genuine governance write — it is NOT tamper-proof (any in-process code can
# ``exec`` into these modules' dicts; see the header note), which is exactly why
# the privacy guarantee does not rest on it. Adding a module REQUIRES tracing its
# write's input to a governance/identity source of truth and a test.
_TRUSTED_CONTROL_PLANE_MODULES = frozenset({
    "kestrel_sovereign.agent.constitution",
    "kestrel_sovereign.agent.doctrine_bundle",
    "kestrel_sovereign.bootstrap.service",
    "kestrel_sovereign.features.bootstrap.feature",
    "kestrel_sovereign.kestrel_agent",
})


def _build_control_plane_gate():
    """Build the ``(acquire, has)`` pair over a closure-private capability marker.

    The instance is closure-private (bound to no importable module attribute) so
    it can't be casually imported. This is defense-in-depth, not a hard boundary —
    a determined in-process caller can still obtain it (see the header note), which
    is why the privacy guarantee rests on content validation and the carried-along
    identity boundary instead.
    """
    _singleton = _ControlPlaneCapability()

    def acquire_control_plane_capability() -> "_ControlPlaneCapability":
        """Return the control-plane graph-write marker to a first-party writer.

        Verifies MODULE-DICT provenance: the immediate caller's ``f_globals`` must
        BE the ``__dict__`` of a module in :data:`_TRUSTED_CONTROL_PLANE_MODULES`.
        This distinguishes a genuine governance write from a casual import; it is
        NOT tamper-proof (in-process code can ``exec`` into those dicts), so it is
        defense-in-depth, not authorization — the privacy guarantee is enforced by
        content validation and the carried-along identity boundary regardless of
        who holds this marker (#2672 review P1). Call it inline at the write site.
        """
        try:
            caller_globals = sys._getframe(1).f_globals
        except Exception:  # pragma: no cover - frame access should always work
            caller_globals = None
        if caller_globals is not None:
            for module_name in _TRUSTED_CONTROL_PLANE_MODULES:
                module = sys.modules.get(module_name)
                if module is not None and module.__dict__ is caller_globals:
                    return _singleton
        raise PrivacyViolationError(
            "Control-plane graph-write marker refused: it is returned only to code "
            "running in the namespace of a first-party governance/identity/"
            "bootstrap module. This is a defense-in-depth convenience, not an "
            "authorization boundary — the privacy guarantee is enforced by content "
            "validation and the carried-along identity boundary regardless (#2672)."
        )

    def _has_control_plane_capability(capability: Any) -> bool:
        """Whether ``capability`` is the one true control-plane token (by identity)."""
        return capability is _singleton

    return acquire_control_plane_capability, _has_control_plane_capability


acquire_control_plane_capability, _has_control_plane_capability = _build_control_plane_gate()


# ── Per-field semantic validators (#2672 review P1) ──────────────────────────
#
# Each validator answers "is this value a valid, content-free instance of THIS
# field's semantic class?" — not the old "is it a short string?". A short secret
# is not a hash, not a timestamp, not a non-negative int, not a known enum
# literal, so it fails closed in every content-free field surface.

# A hash digest as written by ``store_file`` (SHA-256 → 64 lowercase hex) and by
# the identity/audit writers; the range tolerates other digest widths without
# admitting free text.
_HEX_HASH_RE = re.compile(r"^[0-9a-fA-F]{32,128}$")
# A short structural enum/token: a bootstrap state, a document ``type``, an
# artifact ``type`` — alphanumerics with ``_ . -`` only, no spaces, bounded.
_ENUM_TOKEN_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.\-]{0,63}$")
# An identity token: DID / agent_id / test cycle id — allows the ``:`` and ``%``
# a DID method carries, single-line, bounded.
_ID_TOKEN_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:%#\-]{0,255}$")

_MAX_IDENTITY_TEXT = 100_000  # name / description (capability-gated identity)
_MAX_BOUNDED_TEXT = 8_192     # a bounded free-form receipt/path/reason string
_MAX_PATH = 4_096


def _is_hex_hash(value: Any) -> bool:
    return isinstance(value, str) and bool(_HEX_HASH_RE.fullmatch(value))


def _is_hex_hash_or_none(value: Any) -> bool:
    return value is None or _is_hex_hash(value)


def _is_iso_timestamp(value: Any) -> bool:
    """True if ``value`` parses as an ISO-8601 / SQLite-datetime timestamp.

    Accepts the ISO form the identity writers emit (``datetime.isoformat()``,
    optionally ``Z``-terminated) and the ``YYYY-MM-DD HH:MM:SS`` shape SQLite
    writes. A free-text secret does not parse, so it fails closed.
    """
    if not isinstance(value, str) or not value or len(value) > 64 or "\n" in value:
        return False
    from datetime import datetime
    candidate = value.strip()
    normalized = candidate[:-1] + "+00:00" if candidate.endswith("Z") else candidate
    try:
        datetime.fromisoformat(normalized)
        return True
    except ValueError:
        pass
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%dT%H:%M:%S"):
        try:
            datetime.strptime(candidate, fmt)
            return True
        except ValueError:
            continue
    return False


def _is_iso_timestamp_or_none(value: Any) -> bool:
    return value is None or _is_iso_timestamp(value)


def _is_count(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _is_enum_token(value: Any) -> bool:
    return isinstance(value, str) and bool(_ENUM_TOKEN_RE.fullmatch(value))


def _is_enum_token_or_none(value: Any) -> bool:
    return value is None or _is_enum_token(value)


def _is_bool(value: Any) -> bool:
    return isinstance(value, bool)


def _is_id_token(value: Any) -> bool:
    return isinstance(value, str) and bool(_ID_TOKEN_RE.fullmatch(value))


def _is_id_token_or_none(value: Any) -> bool:
    return value is None or _is_id_token(value)


def _is_numeric_str_or_none(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, bool):
        return False
    if isinstance(value, (int, float)):
        return True
    if not isinstance(value, str) or not value or len(value) > 64:
        return False
    try:
        float(value)
        return True
    except ValueError:
        return False


def _is_bounded_text_or_none(value: Any) -> bool:
    """A bounded, single-line free-form string (or None).

    Used for the agent node's ``expected_duration`` operator free-text. It CANNOT
    be proven content-free by shape, which is exactly why it is a
    ``free_text_carry_along`` field (admitted in a volatile mode only carried along
    unchanged) — this check only bounds length / rejects multi-line blobs as
    defense-in-depth.
    """
    if value is None:
        return True
    return isinstance(value, str) and len(value) <= _MAX_BOUNDED_TEXT and "\n" not in value


#: An opaque, provider-issued credential hash — e.g. the OpenRouter child-key
#: hash the host-owned ``payer_resolver`` writes to the agent node so
#: ``retirement_service`` can revoke the remote key. It is CONTENT-FREE billing
#: metadata (a credential handle), not user text: a bounded, single-line token
#: from the character class hash encodings use (hex plus ``: . _ -`` separators).
#: Whitespace, newlines, and oversized values are refused so it cannot become a
#: smuggling channel (defense-in-depth on the capability-gated ``agent`` node).
_CREDENTIAL_HASH_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9:._\-]{7,255}$")


def _is_credential_hash_or_none(value: Any) -> bool:
    return value is None or (
        isinstance(value, str) and bool(_CREDENTIAL_HASH_RE.fullmatch(value))
    )


def _is_identity_text_or_none(value: Any) -> bool:
    """A bounded identity string (agent name / description / label).

    User-derived, so accepted only on the capability-gated ``agent`` node whose
    single introducer (``persist_agent_description``) is separately source-gated
    in volatile modes — this validator only bounds length and rejects non-strings
    / structured smuggling, it is not the trust boundary (#2672 review P3).
    """
    return value is None or (isinstance(value, str) and len(value) <= _MAX_IDENTITY_TEXT)


def _is_path_list_or_none(value: Any) -> bool:
    if value is None:
        return True
    if not isinstance(value, (list, tuple)):
        return False
    return all(
        isinstance(item, str) and len(item) <= _MAX_PATH and "\n" not in item
        for item in value
    )


def is_valid_doctrine_input_roles(value: Any) -> bool:
    if not isinstance(value, dict):
        return False
    legacy_keys = {"anchored_files", "bootstrap_names"}
    complete_keys = legacy_keys | {"checkout_root", "default_files", "extra_files"}
    sourced_keys = complete_keys | {"bootstrap_sources"}
    targeted_keys = sourced_keys | {"source_targets"}
    if set(value) not in (legacy_keys, complete_keys, sourced_keys, targeted_keys):
        return False
    if not all(
            isinstance(value[key], list)
            and _is_path_list_or_none(value[key])
            and all("\r" not in item for item in value[key])
            for key in ("anchored_files", "bootstrap_names")
    ):
        return False
    if set(value) == legacy_keys:
        return True
    root = value["checkout_root"]
    return (
        isinstance(root, str)
        and 0 < len(root) <= _MAX_PATH
        and "\n" not in root and "\r" not in root
        and all(
            isinstance(value[key], list)
            and _is_path_list_or_none(value[key])
            and all("\r" not in item for item in value[key])
            for key in ("default_files", "extra_files")
        )
        and value["default_files"] + value["extra_files"] == value["anchored_files"]
        and (set(value) != sourced_keys or (
            isinstance(value["bootstrap_sources"], list)
            and _is_path_list_or_none(value["bootstrap_sources"])
            and all("\r" not in item for item in value["bootstrap_sources"])
            and len(value["bootstrap_sources"]) == len(value["bootstrap_names"])
        ))
        and (set(value) != targeted_keys or (
            isinstance(value["source_targets"], list)
            and _is_path_list_or_none(value["source_targets"])
            and all("\r" not in item for item in value["source_targets"])
            and len(value["source_targets"]) == len(value["anchored_files"])
            and isinstance(value["bootstrap_sources"], list)
            and _is_path_list_or_none(value["bootstrap_sources"])
            and all("\r" not in item for item in value["bootstrap_sources"])
            and len(value["bootstrap_sources"]) == len(value["bootstrap_names"])
        ))
    )


def _is_governance_receipt(value: Any, _depth: int = 0) -> bool:
    """A bounded, shallow governance-receipt container (or scalar / None).

    The ``genesis_audit`` / ``emancipation_contract`` / ``*_reanchor`` fields are
    structured receipts (hashes, timestamps, statuses, provenance strings, signed
    contracts) written only by trusted governance code on the capability-gated
    ``agent`` node. This bounds their shape (no oversized blob, no deep nesting)
    as defense-in-depth; the capability is the trust boundary.
    """
    if value is None or isinstance(value, (bool, int, float)):
        return True
    if isinstance(value, str):
        return len(value) <= _MAX_BOUNDED_TEXT
    if _depth >= 6:
        return False
    if isinstance(value, (list, tuple)):
        return all(_is_governance_receipt(item, _depth + 1) for item in value)
    if isinstance(value, dict):
        return all(
            isinstance(key, str) and len(key) <= 128
            and _is_governance_receipt(val, _depth + 1)
            for key, val in value.items()
        )
    return False


@dataclass(frozen=True)
class _StructuralNodeShape:
    """The canonical shape of one allowlisted structural node type.

    ``field_validators`` maps every permitted property key to its per-field
    semantic validator (the allowed key set is exactly its keys). ``requires_capability``
    marks the ``agent`` control-plane identity node, which carries the
    control-plane capability marker in a volatile mode (a same-process
    defense-in-depth signal, not an authorization boundary — see the header
    note); content-free types leave it ``False`` and are admitted on the ordinary
    path purely on strict per-field validation.

    ``free_text_carry_along`` names the node's user-derived / free-text fields
    (identity free-text AND the governance-receipt blobs). No per-field regex can
    prove these content-free, so in a volatile mode they are admitted ONLY when
    CARRIED ALONG UNCHANGED from the stored node (or the CAS ``expected``
    snapshot). A FRESH or CHANGED free-text value is refused even to a caller
    holding the (same-process, forgeable) capability — that CONTENT boundary, not
    the capability, is the load-bearing privacy gate, and it is what closes the
    reproduced free-text forgery leak (#2672 review P1). A genuinely-fresh
    governance receipt (e.g. the genesis-audit receipt at first cognition) is
    therefore NOT written through this wrapper in a volatile mode; it goes to the
    RAW store as the smallest explicit source-of-truth path (see the header note
    and ``ConstitutionMixin._governance_graph_store``).

    ``hash_equals_node_id``, when set, names a property that must equal the node's
    own id (the content hash) — closing the "arbitrary hex in a hash field"
    channel for the constitution ``document`` node.
    """
    field_validators: Dict[str, Any]
    label_literals: Optional[frozenset] = None
    label_regex: Optional[Any] = None  # compiled ``re.Pattern`` or None
    requires_capability: bool = False
    hash_equals_node_id: Optional[str] = None
    free_text_carry_along: frozenset = frozenset()

    @property
    def keys(self) -> frozenset:
        return frozenset(self.field_validators)

    @property
    def label_content_free(self) -> bool:
        """Whether this type's LABEL is validated content-free by shape.

        ``True`` when the label is pinned to a literal set or a strict regex
        (``document`` / ``audit_anchor``): such a label cannot carry user text,
        so it is admitted on content alone. ``False`` when the label is an
        identity-derived free-text string (the ``agent`` node's name) that no
        regex can prove content-free — that label is a top-level free-text field
        and, exactly like the free-text PROPERTIES, is admitted in a volatile
        mode ONLY carried along UNCHANGED from the stored node. This split is the
        per-type label audit the P1 review demanded: EVERY allowlisted type is
        either content-free-labeled or free-text-carried, so no shape can smuggle
        durable user text through ``GraphNode.label`` (#2672 review P1).
        """
        return self.label_literals is not None or self.label_regex is not None


_STRUCTURAL_NODE_SHAPES: Dict[str, _StructuralNodeShape] = {
    # Control-plane identity node — CAPABILITY REQUIRED in volatile modes.
    # Accretes governance/lifecycle metadata over the agent's life. Every
    # content-free governance field is per-field validated (defense-in-depth);
    # the user-derived identity fields ``name`` / ``description`` / label are
    # accepted only because (a) the capability restricts writers to first-party
    # governance code and (b) the ONLY writer that introduces a new
    # ``description`` (``persist_agent_description``) is source-gated to skip in
    # volatile modes, so on this node ``description`` is a carried-along value,
    # never freshly-introduced content (#2672 review P3). The key set is the
    # complete production governance vocabulary; a NEW field must be added here
    # consciously with a validator or a volatile-mode agent fails closed on it.
    "agent": _StructuralNodeShape(
        field_validators={
            "agent_id": _is_id_token,
            "did": _is_id_token,
            "created_at": _is_iso_timestamp,
            "constitution_hash": _is_hex_hash,
            "constitution_overlay_hash": _is_hex_hash_or_none,
            "initialBalance": _is_numeric_str_or_none,
            "name": _is_identity_text_or_none,
            "description": _is_identity_text_or_none,
            # ``avatar_hash`` is the ``store_file`` content hash of the avatar
            # image (hex), never free text — validate it as a hash so it cannot be
            # a smuggling channel on the ordinary path (the image bytes themselves
            # are blocked by the volatile-mode ``store_file`` gate) (#2672 review P1).
            "avatar_hash": _is_hex_hash_or_none,
            "bootstrap_state": _is_enum_token_or_none,
            "bootstrap_status": _is_enum_token_or_none,
            "bootstrap_stale_at": _is_iso_timestamp_or_none,
            "bootstrap_pending_age_seconds": _is_count,
            "genesis_audit": _is_governance_receipt,
            # ``supersede_genesis_audit`` archives the prior receipt here on every
            # signed reanchor, so a volatile-mode reanchor writes this property on
            # the agent node — it MUST be a canonical governance field or the
            # reanchor's agent-node write fails closed and the whole ceremony rolls
            # back (#2672 review: volatile reanchor after audit history).
            "genesis_audit_history": _is_governance_receipt,
            "emancipation_contract": _is_governance_receipt,
            "constitution_reanchor": _is_governance_receipt,
            # ``supersede_constitution_reanchor`` archives the receipt each
            # reanchor replaces here (#2963), exactly as ``supersede_genesis_audit``
            # archives to ``genesis_audit_history`` above. The reanchor write
            # itself does not ride this wrapper in a volatile mode — a CHANGED
            # receipt is refused there and the ceremony uses the raw store (see
            # ``test_volatile_reanchor_superseded_receipt_refused_by_wrapper``).
            # It must still be a canonical key: the allowed key set IS this map's
            # keys, so an agent that accumulated history during a persistent
            # stint would otherwise fail closed on its next ordinary volatile
            # agent-node write, carrying the property along unchanged.
            "constitution_reanchor_history": _is_governance_receipt,
            "doctrine_bundle_hash": _is_hex_hash_or_none,
            "doctrine_bundle_files": _is_path_list_or_none,
            "doctrine_bundle_input_roles": is_valid_doctrine_input_roles,
            "doctrine_bundle_anchored_at": _is_iso_timestamp_or_none,
            "doctrine_bundle_reanchor": _is_governance_receipt,
            "doctrine_bundle_reanchor_history": _is_governance_receipt,
            "doctrine_anchored_paths": _is_path_list_or_none,
            "graduated_at": _is_iso_timestamp_or_none,
            # ``openrouter_key_hash`` is the provider-issued hash of the agent's
            # delegated OpenRouter child key, persisted onto the agent node by the
            # host-owned ``payer_resolver`` so ``retirement_service`` can revoke
            # the remote key at teardown. It is content-free billing/control-plane
            # metadata (a credential handle, never user content), so it is a
            # canonical ``agent`` field validated as an opaque credential hash.
            # WITHOUT it, any agent that already carries the field fails a full
            # agent-node governance upsert closed once volatile — breaking
            # doctrine/bootstrap/audit persistence for delegated-OpenRouter agents
            # (#2672 review P2).
            "openrouter_key_hash": _is_credential_hash_or_none,
            "is_test_instance": _is_bool,
            "test_cycle_id": _is_id_token_or_none,
            # ``expected_duration`` is operator free text ("1 hour", "unspecified").
            "expected_duration": _is_bounded_text_or_none,
            "is_demo": _is_bool,
        },
        requires_capability=True,
        # Every user-derived / free-text field on the agent node. In a volatile
        # mode each is admitted ONLY carried along UNCHANGED from the stored node
        # (the CONTENT boundary that closes the free-text forgery leak, #2672
        # review P1): identity free-text (name / description / expected_duration)
        # AND the governance-receipt blobs (genesis audit, emancipation contract,
        # constitution / doctrine reanchor provenance), none of which a per-field
        # regex can prove content-free. A governance write that copies the node
        # and mutates only content-free state (mark-stale, doctrine boot-anchor)
        # carries these unchanged and passes; a genuinely-fresh receipt (the
        # first-cognition genesis audit) is written to the RAW store instead, so
        # it never needs a fresh free-text admit here.
        free_text_carry_along=frozenset({
            "name",
            "description",
            "expected_duration",
            "genesis_audit",
            "genesis_audit_history",
            "emancipation_contract",
            "constitution_reanchor",
            "constitution_reanchor_history",
            "doctrine_bundle_reanchor",
            "doctrine_bundle_reanchor_history",
            "doctrine_bundle_input_roles",
        }),
        # label = the agent's own name, or ``f"Agent {did}"`` — identity.
    ),
    # Content-free constitution byte-anchor — ORDINARY PATH, strict per-field.
    # ``hash`` must equal the node id (both are the constitution content hash),
    # ``type`` must be the literal ``"Constitution"``, ``created_at`` an ISO
    # timestamp — no field can carry a secret.
    "document": _StructuralNodeShape(
        field_validators={
            "hash": _is_hex_hash,
            "type": lambda v: v == "Constitution",
            "created_at": _is_iso_timestamp,
        },
        label_literals=frozenset({"KESTREL_CONSTITUTION"}),
        hash_equals_node_id="hash",
    ),
    # NOTE: ``constitution_amendment_artifact`` (the signed constitution-reanchor
    # receipt) is DELIBERATELY NOT allowlisted here. Its ``source_path`` /
    # ``signer`` / ``verification`` are free-form governance strings no per-field
    # regex can prove content-free, and — unlike the ``agent`` node's free-text —
    # the artifact is ALWAYS a fresh node (its id is its own content hash, so
    # there is never a stored value to carry along). Admitting it in a volatile
    # mode is therefore an unavoidable fresh-free-text channel, which the third
    # Terra review reproduced (a forged capability persisted arbitrary text in
    # ``source_path`` during EPHEMERAL). It is default-denied instead. No boot
    # path needs it: the runtime ``!reanchor-constitution`` command is already
    # blocked earlier by the volatile-mode ``store_file`` gate, and the offline
    # setup reanchor writes the artifact through the RAW store, outside this
    # wrapper (#2672 review P1).
    #
    # Content-free tamper-evidence anchor — ORDINARY PATH, strict per-field.
    # ``storage_ref`` is a ``store_file`` content hash (hex) or None, never text.
    "audit_anchor": _StructuralNodeShape(
        field_validators={
            "anchor_hash": _is_hex_hash,
            "storage_ref": _is_hex_hash_or_none,
            "entries_count": _is_count,
            "first_entry_at": _is_iso_timestamp_or_none,
            "last_entry_at": _is_iso_timestamp_or_none,
            "created_at": _is_iso_timestamp,
        },
        label_regex=re.compile(r"^Audit Anchor \(\d+ entries\)$"),
    ),
}

# Derived from the shape table so the two can never drift out of sync.
STRUCTURAL_GRAPH_NODE_TYPES = frozenset(_STRUCTURAL_NODE_SHAPES)

# The structural node types the control-plane capability marks (they carry
# free-text fields not provable content-free by shape). Now just the ``agent``
# identity node — ``constitution_amendment_artifact`` was dropped from the
# allowlist entirely (it is always fresh free-text). See the carried-along content
# boundary below and the header note on why the capability is same-process
# defense-in-depth rather than an unforgeable authorization boundary (#2672).
CONTROL_PLANE_ONLY_NODE_TYPES = frozenset(
    node_type
    for node_type, shape in _STRUCTURAL_NODE_SHAPES.items()
    if shape.requires_capability
)

# ── Carried-along free-text boundary (#2672 review P1 — the load-bearing gate) ──
#
# The reproduced review leak was: a feature obtains the (same-process, forgeable)
# capability and persists FRESH free-text — an ``agent.description``, or arbitrary
# text in ``constitution_amendment_artifact.source_path`` — in EPHEMERAL. Caller
# identity cannot stop this: the governance writers ARE mixin methods on the
# agent, and feature code holds the agent, so any in-process token/provenance the
# writers use is reachable by feature code too (the true boundary for untrusted
# code is the separate-process isolated feature runtime).
#
# So the free-text leak is closed by CONTENT, independent of the capability: a
# control-plane node's free-text fields (declared per-type in
# ``_StructuralNodeShape.free_text_carry_along``) may be admitted in a volatile
# mode ONLY when CARRIED ALONG UNCHANGED from the stored node (or the CAS
# ``expected`` snapshot). A governance write that copies the existing node and
# mutates only content-free state (mark-stale, doctrine boot-anchor) keeps these
# equal and passes; a FRESH or CHANGED value is refused REGARDLESS of any
# capability. Because that means a genuinely-fresh governance receipt cannot be
# admitted here, the writers that MUST persist one in a volatile mode (the
# first-cognition genesis audit) write to the RAW store instead — the smallest
# explicit source-of-truth path (#2672 review finding P3). ``avatar_hash`` and the
# other hashes/timestamps/counts are NOT carry-along fields because they are
# validated content-free by shape; ``constitution_amendment_artifact`` is not
# allowlisted at all because it is always fresh (see the note above its former
# entry).


def _free_text_carry_along_fields(node_type) -> frozenset:
    """The declared free-text carry-along fields for a node type (empty if none)."""
    shape = _STRUCTURAL_NODE_SHAPES.get(node_type)
    return shape.free_text_carry_along if shape is not None else frozenset()

# The only structural edge that must survive a volatile-mode write is the
# governance binding ``agent --governed_by--> constitution``, written during the
# startup constitution audit regardless of the agent's configured mode. Every
# content edge (knows / records_action / records_decision / concept
# co-occurrence / memory / todo links) fails closed.
STRUCTURAL_GRAPH_EDGE_LABELS = frozenset({
    "governed_by",
})


@dataclass
class PrivacyPolicy:
    """Defines what operations are allowed in each privacy mode."""
    allow_persistent_write: bool
    allow_persistent_read: bool
    require_anonymization: bool
    use_session_storage: bool
    allow_cloud_backup: bool
    
    @staticmethod
    def for_mode(mode: Union[PrivacyMode, PrivacyConfig, str]) -> "PrivacyPolicy":
        """Get the policy for a given privacy mode or config."""
        # Convert to PrivacyConfig
        if isinstance(mode, PrivacyConfig):
            config = mode
        elif isinstance(mode, PrivacyMode):
            config = privacy_mode_to_config(mode)
        elif isinstance(mode, str):
            config = get_privacy_preset(mode)
        else:
            raise TypeError(f"Expected PrivacyMode, PrivacyConfig, or str, got {type(mode)}")
        
        # Build policy from config flags. ``deidentified`` refuses every
        # generic write: a conversation turn, file, graph node, or assertion
        # carries raw content and no evidence artifact, and plain PII redaction
        # is not de-identification. The one durable write this mode admits is
        # ``PrivacyEnforcingStorage.store_deidentified_records``, which takes a
        # pipeline result and validates its evidence before persisting it.
        if config.requires_deidentification():
            return PrivacyPolicy(
                allow_persistent_write=False,
                allow_persistent_read=True,
                require_anonymization=False,
                use_session_storage=False,
                allow_cloud_backup=False,
            )
        return PrivacyPolicy(
            allow_persistent_write=config.allows_persistent_storage(),
            allow_persistent_read=True,  # Reading existing data is always allowed
            require_anonymization=config.requires_anonymization(),
            use_session_storage=config.uses_temp_storage(),
            allow_cloud_backup=config.allows_persistent_storage() and not config.is_ephemeral()
        )
    
    @staticmethod
    def from_config(config: PrivacyConfig) -> "PrivacyPolicy":
        """Build policy directly from PrivacyConfig."""
        if config.requires_deidentification():
            return PrivacyPolicy(
                allow_persistent_write=False,
                allow_persistent_read=True,
                require_anonymization=False,
                use_session_storage=False,
                allow_cloud_backup=False,
            )
        return PrivacyPolicy(
            allow_persistent_write=config.allows_persistent_storage(),
            allow_persistent_read=True,
            require_anonymization=config.requires_anonymization(),
            use_session_storage=config.uses_temp_storage(),
            allow_cloud_backup=config.allows_persistent_storage()
        )


# ── EPHEMERAL hard-purge result contract (#2673) ─────────────────────────────
#
# The pre-#2673 purge collapsed every sweep outcome into a single integer and
# substituted 0 (or {}) whenever a backend raised, so a caller could not tell
# "nothing to purge" from "could not check/delete". For a mode whose contract is
# "leave no trace" those are materially different states: a clean zero certifies
# no-trace, while a FAILED sweep means the session must be treated as potentially
# leaked. This contract preserves each store's outcome so a required-sweep
# failure fails the mode exit closed instead of reporting a false clean.


class PurgeOutcome(Enum):
    """Outcome of one EPHEMERAL purge sweep (#2673)."""

    CLEAN = "clean"      # sweep ran, 0 rows — happy path, certifies no-trace
    PURGED = "purged"    # sweep ran, >0 rows — a real leak was found and removed
    FAILED = "failed"    # sweep raised — row count UNKNOWN; must not read as clean
    SKIPPED = "skipped"  # sweep not attempted/refused (no watermark, no agent, unwired)


@dataclass(frozen=True)
class StorePurgeResult:
    """Structured outcome of purging one backing store during a session close."""

    store: str
    outcome: PurgeOutcome
    rows: int = 0
    error: Optional[str] = None
    control_error: Optional[BaseException] = dataclass_field(default=None, repr=False, compare=False)

    @property
    def failed(self) -> bool:
        return self.outcome is PurgeOutcome.FAILED


# Content stores that hold user text. A FAILED sweep of any of these means the
# "leave no trace" contract cannot be certified, so mode exit must fail closed.
# The #2959 session projection sweep does not certify CONTENT — it stores a
# pointer and counts, never text — so it is not in this set. It is required
# nonetheless, through `REQUIRED_TRACE_STORES` below, because its residue names
# the agent. Only `REQUIRED_CONTENT_STORES` feeds `leaked_rows`, so a clean
# stint still cannot report a leak it did not have: the case that paragraph
# once warned about — an agent that hard-purged its NORMAL history before
# entering EPHEMERAL, leaving an empty history and a legitimate ledger row —
# is a CLEAN or PURGED outcome, and only a FAILED one closes the exit.
# The observability sink (F076) holds content-free metrics and is NOT required —
# a failure there is recorded but never blocks a transition.
REQUIRED_CONTENT_STORES = frozenset({
    "conversation_history",
    "graph_nodes",
    "channel_messages",
})

#: Stores that hold no user content but whose residue NAMES the agent, and whose
#: sweep must therefore also be certified before EPHEMERAL exit.
#:
#: Kept separate from :data:`REQUIRED_CONTENT_STORES` because the reason differs
#: and the name should not lie: the #2959 projection stores a pointer and
#: counts, never text, which is why it does not certify content. But the
#: contract is "leave no trace", and the history deletions performed by the
#: sweep immediately before it fire the change trigger — so a projection sweep
#: that FAILS leaves a freshly written row carrying this agent's id, after an
#: exit that reported success (round-17 review).
REQUIRED_TRACE_STORES = frozenset({
    "session_projection",
})


DEIDENTIFICATION_EVIDENCE_KIND = "deidentification_evidence"
DEIDENTIFIED_RECORDS_KIND = "deidentified_records"


class _DeidentifiedCommitProgress:
    """How far one de-identified save's commit task got.

    ``committing`` resolves once both documents are written, as leaving the
    transaction issues COMMIT. Before then, cancelling the task rolls the
    transaction back; from then on a failure or cancellation leaves the
    commit's outcome unknown to the wrapper.
    """

    __slots__ = ("committing",)

    def __init__(self) -> None:
        self.committing: asyncio.Future[None] = asyncio.get_running_loop().create_future()


@dataclass(frozen=True)
class DeidentifiedSaveReceipt:
    """Where an evidence-gated de-identified save put its two documents."""

    evidence_id: str
    assurance: str
    evidence_file_hash: str
    records_file_hash: str
    record_count: int


class EphemeralPurgeReport(dict):
    """Result of :meth:`PrivacyEnforcingStorage.purge_ephemeral_session` (#2673).

    Backward-compatible: it IS a ``{store: rows_destroyed}`` mapping, so existing
    callers that read ``report["graph_nodes"]`` or compare ``report == {...}``
    keep working. It ALSO retains each store's structured
    :class:`StorePurgeResult` in :attr:`store_results`, so a FAILED sweep — whose
    true row count is unknown and is surfaced as 0 in the flat mapping — stays
    DISTINGUISHABLE from a clean zero. New callers consult
    :attr:`required_sweep_failed` before trusting the counts and fail the mode
    exit closed when a required content sweep could not be certified.
    """

    def __init__(self, results=None):
        super().__init__()
        self.store_results: Dict[str, StorePurgeResult] = {}
        for result in (results or []):
            self.record(result)

    def record(self, result: "StorePurgeResult") -> None:
        """Retain a store's outcome and mirror its count into the flat mapping.

        A FAILED sweep contributes 0 to the flat mapping (its true count is
        unknown), but is retained as ``FAILED`` in :attr:`store_results` — the 0
        is never allowed to read as clean because :attr:`required_sweep_failed`
        trips on the structured outcome, not the integer.
        """
        self.store_results[result.store] = result
        self[result.store] = int(result.rows or 0)

    @property
    def failed_stores(self) -> "List[StorePurgeResult]":
        return [r for r in self.store_results.values() if r.outcome is PurgeOutcome.FAILED]

    @property
    def required_sweep_failed(self) -> bool:
        """True if any REQUIRED content sweep failed (outcome unknown)."""
        return any(
            r.store in (REQUIRED_CONTENT_STORES | REQUIRED_TRACE_STORES)
            and r.outcome is PurgeOutcome.FAILED
            for r in self.store_results.values()
        )

    @property
    def any_sweep_failed(self) -> bool:
        """True if any sweep failed at all (required or not)."""
        return any(r.outcome is PurgeOutcome.FAILED for r in self.store_results.values())

    @property
    def leaked_rows(self) -> int:
        """Rows destroyed from REQUIRED content stores — a real privacy leak."""
        return sum(
            r.rows for r in self.store_results.values()
            if r.store in REQUIRED_CONTENT_STORES and r.outcome is PurgeOutcome.PURGED
        )


class _PrivacyGuardedSemanticVectorProjection:
    """Dynamic privacy rail for a projection handle retained across transitions."""

    def __init__(self, owner: "PrivacyEnforcingStorage", projection) -> None:
        self._owner = owner
        self._projection = projection

    async def checkpoint(self):
        self._owner._acquire_semantic_vector_lease(write=False)
        try:
            return await self._projection.checkpoint()
        finally:
            self._owner._release_semantic_vector_lease()

    async def sync(self, **kwargs):
        self._owner._acquire_semantic_vector_lease(write=True)
        try:
            return await self._projection.sync(**kwargs)
        finally:
            self._owner._release_semantic_vector_lease()

    async def recall(self, *args, **kwargs):
        self._owner._acquire_semantic_vector_lease(write=False)
        try:
            return await self._projection.recall(*args, **kwargs)
        finally:
            self._owner._release_semantic_vector_lease()

    async def recall_hydrated(self, *args, **kwargs):
        self._owner._acquire_semantic_vector_lease(write=False)
        try:
            return await self._projection.recall_hydrated(*args, **kwargs)
        finally:
            self._owner._release_semantic_vector_lease()

    async def erasure_observation(self):
        self._owner._acquire_semantic_vector_lease(write=False)
        try:
            return await self._projection.erasure_observation()
        finally:
            self._owner._release_semantic_vector_lease()


def _normalized_history_row(row: Sequence[Any]) -> Dict[str, Any]:
    """One ``conversation_history`` tuple as the grouper's message dict.

    ``metadata`` is parsed to a dict here because the ``enc`` / ``sent_form``
    flags on it are what the endpoint's preview decoration reads.
    """
    return {
        "id": row[0],
        "role": row[1],
        "content": row[2],
        "metadata": parse_message_metadata(row[3]),
        "created_at": row[4],
    }


def _page_grouped_sessions(
    rows: List[Dict[str, Any]], *, limit: int, cursor: Optional[str], view: str
) -> Dict[str, Any]:
    """:func:`page_grouped_sessions`, paged by OFFSET (#2960).

    These paths have no table. They derive and order the whole set inside one
    request and then slice it, so a position in that slice is what a cursor
    names here — and an offset is exactly that. The projection's keyset cursor
    would be wrong twice over: nothing bounds a grouped session's id, so the
    token could outgrow the parameter the endpoint accepts (measured: a 4,000
    character id mints a 5,408 character token against a 4,224 bound), and the
    set is re-derived per request anyway, so the stability a keyset buys is
    stability this path never had.
    """
    from .conversation_sessions import decode_offset_cursor, encode_offset_cursor

    offset = decode_offset_cursor(cursor, view) if cursor else 0
    sessions, has_more = page_grouped_sessions(rows, limit=limit, offset=offset)
    next_cursor = (
        encode_offset_cursor(offset + len(sessions), view)
        if has_more and sessions
        else None
    )
    return {"sessions": sessions, "next_cursor": next_cursor}


class PrivacyEnforcingStorage:
    """
    A storage wrapper that enforces privacy mode at the storage layer.
    
    This is a decorator pattern that wraps AsyncStorage and
    intercepts all operations to enforce privacy policies.
    
    Usage:
        async with AsyncStorage(db_path) as storage:
            privacy_storage = PrivacyEnforcingStorage(storage, PrivacyMode.ANONYMOUS)
            await privacy_storage.add_conversation("user", "Hello")
    """
    
    def __init__(self, underlying_storage, privacy_mode: Union[PrivacyMode, PrivacyConfig, str] = PrivacyMode.NORMAL):
        """
        Initialize the privacy-enforcing wrapper.
        
        Args:
            underlying_storage: The real AsyncStorage instance to wrap
            privacy_mode: Initial privacy mode (PrivacyMode, PrivacyConfig, or preset name)
        """
        self._storage = underlying_storage
        # Preserve the agent-bound runtime identity for callers which need to
        # pass it across an explicit governed boundary.  The raw storage still
        # rejects a different per-call selection.
        self.semantic_capabilities = getattr(
            underlying_storage, "semantic_capabilities", None
        )
        self._privacy_config = self._to_config(privacy_mode)
        self._policy = PrivacyPolicy.from_config(self._privacy_config)
        self._session_conversations: List[Dict] = []
        self._session_files: Dict[str, bytes] = {}
        self._session_file_metadata: Dict[str, Dict] = {}
        # UTC timestamp (microseconds, see ``_now_iso``) recorded at the
        # moment the wrapper transitions INTO EPHEMERAL.  The leak-purge
        # (#867) uses this to scope its DELETE so that flipping a long-lived
        # agent into EPHEMERAL for 30 seconds doesn't destroy the months of
        # NORMAL history that preceded it — only rows authored on/after this
        # timestamp can be leaks.  Sweeps whose stamps can precede the write
        # purge from the start of its second (see ``_now_iso``).  None when
        # the agent was never in EPHEMERAL during this process; refreshed
        # each time we re-enter EPHEMERAL.
        self._entered_ephemeral_at: Optional[str] = None
        if self._privacy_config.is_ephemeral():
            self._entered_ephemeral_at = self._now_iso()
        # Optional safety-net sweep for the A2A observability sink (F076). The
        # observability store lives in the TaskManager, not the storage facade,
        # so the agent binds it after construction via
        # ``set_observability_purge``. It receives the entered-ephemeral
        # watermark and returns ``{table: rows_deleted}`` which is merged into
        # the purge breakdown. ``None`` = not wired (no observability sweep).
        self._observability_purge = None
        # ``set_privacy_mode`` is synchronous, while explicit fact operations
        # span async storage awaits.  A short synchronous lease supplies the
        # linearization point those two surfaces otherwise lack: once a fact
        # operation begins, a concurrent config transition is refused instead
        # of taking effect between a durable commit/replay and its return.
        self._explicit_fact_lease_lock = threading.RLock()
        self._active_explicit_fact_leases = 0
        self._active_semantic_vector_leases = 0
        # A governed artifact producer reads canonical assertions and then
        # creates a durable, externally-consumable representation.  It needs
        # the same synchronous linearization point as explicit facts: a
        # privacy transition must not land between the facade's policy check
        # and the producer returning its registered artifact.
        self._active_semantic_artifact_producer_leases = 0
        self._active_session_projection_leases = 0
        # The strategy-ledger assertion producer (#3051) reads the canonical
        # assertions for its predicates and then writes, supersedes or retracts
        # across many awaits. It needs the same synchronous linearization point:
        # a transition landing between the binding and a commit would classify a
        # write under a policy that is no longer in force.
        self._active_ledger_assertion_leases = 0
        # An evidence-gated de-identified save checks the privacy config and
        # then awaits two durable writes; a transition must not land between
        # the check and the commit.
        self._active_deidentified_save_leases = 0
        # One projection lock per canonical ledger file, so overlapping passes
        # over the same ledger serialize while unrelated ledgers do not queue
        # behind one another.  Declared here rather than minted on first use:
        # the map is wrapper state, and a lazily created one is a second place
        # that decides whether this wrapper has any.
        self._ledger_projection_locks: Dict[str, Any] = {}
        # The newest confirmed ledger state each ledger has been projected
        # from, keyed like the locks. Snapshots are captured when a save lands
        # but projected later, after other awaits, so two passes can arrive in
        # the opposite order to their saves; the older one must not reconcile
        # away a row the newer one already wrote.
        self._ledger_projected_sequences: Dict[str, int] = {}

        # Explicit semantic teaching is intentionally captured per wrapper.
        # There is no module-level adapter that accepts caller-supplied storage
        # or binding objects: a feature can call the public methods below only
        # on the actual privacy wrapper it was given.  Aliasing those methods
        # onto raw storage or a forwarding shim does not copy these closures,
        # and the closures always re-check this wrapper's live privacy policy.
        from dataclasses import replace as replace_fact_assertion
        from decimal import Decimal

        from kestrel_sovereign.features.memory_agency.semantic_facts import (
            FactDeleteReceipt,
            FactLifecycleError,
            FactWriteReceipt,
            _adapter_owned,
            _assertion,
            _disposition,
            _is_adapter_source,
            _operation_material,
            _source_for_operation,
            _write_receipt_from_replay,
            map_legacy_fact,
        )
        from kestrel_sovereign.knowledge import (
            AssertionQuery,
            AssertionStatus,
            DirectLineage,
        )
        from kestrel_sovereign.storage.async_assertion_store import (
            AssertionConflictError,
            _governed_assertion_replay_binding,
        )
        from kestrel_sovereign.storage.semantic_validation import (
            SemanticValidationStoreError,
        )

        max_fact_state_retries = 4

        def fact_binding() -> SemanticAssertionBinding:
            self._assert_semantic_assertion_write_allowed("explicit_fact")
            raw_binding = self._storage.semantic_assertion_binding()
            is_public = self._privacy_config.sharing == "public"
            return SemanticAssertionBinding(
                tenant_id=raw_binding.tenant_id,
                owning_agent_id=raw_binding.owning_agent_id,
                privacy_classification="public" if is_public else "normal",
                release_policy_reference=(
                    "policy:privacy:public-v1"
                    if is_public
                    else "policy:privacy:normal-v1"
                ),
                visibility=Visibility.PUBLIC if is_public else Visibility.PRIVATE,
            )

        async def has_adapter_provenance(assertion) -> bool:
            sources = await self.list_assertion_sources(assertion.assertion_id)
            return any(_is_adapter_source(source) for source in sources)

        async def current_for_mapping(mapping):
            assertions = await self.query_assertions(
                AssertionQuery(
                    subject=mapping.subject,
                    predicate=mapping.predicate,
                )
            )
            foreign = [
                item
                for item in assertions
                if not _adapter_owned(item, mapping)
                or not await has_adapter_provenance(item)
            ]
            if foreign:
                raise FactLifecycleError(
                    "the mapped subject/predicate already has a canonical assertion "
                    "outside save_fact; refusing to create a competing preference"
                )
            if len(assertions) > 1:
                raise FactLifecycleError(
                    "multiple current save_fact assertions exist for the mapped "
                    "subject/predicate; repair canonical state before changing it"
                )
            return assertions

        async def adapter_source_reference(assertion) -> str:
            sources = await self.list_assertion_sources(assertion.assertion_id)
            source = next(
                (item for item in sources if _is_adapter_source(item)),
                None,
            )
            if source is None:
                raise FactLifecycleError(
                    "save_fact assertion lacks adapter provenance for lifecycle receipt"
                )
            return source.source_occurrence_id

        async def terminal_for_assertion(candidate, mapping):
            terminal = await self.get_assertion(
                candidate.assertion_id,
                include_inactive=True,
            )
            if terminal is None or terminal.status is AssertionStatus.ACTIVE:
                return None
            if (
                not _adapter_owned(terminal, mapping)
                or not await has_adapter_provenance(terminal)
            ):
                raise FactLifecycleError(
                    "the matching terminal assertion is outside save_fact; "
                    "refusing to restore it"
                )
            if terminal.status is not AssertionStatus.DELETED:
                raise FactLifecycleError(
                    "save_fact cannot revive a retracted, quarantined, or "
                    "superseded assertion"
                )
            return terminal

        def is_retryable_state_conflict(error: Exception) -> bool:
            if isinstance(error, AssertionConflictError):
                return True
            if not isinstance(error, SemanticValidationStoreError):
                return False
            message = str(error)
            return message.startswith(
                (
                    "validation conflict:",
                    "governed initial write cannot replace an existing assertion",
                    "governed supersession requires an active predecessor",
                    "governed restoration requires a current terminal",
                )
            )

        async def save_fact_executor_unleased(
            *,
            subject: str,
            predicate: str,
            value: str,
            confidence: float,
            confidence_requested: float | None = None,
            invocation_id: object = None,
            session_id: str | None = None,
        ) -> FactWriteReceipt:
            from kestrel_sovereign.agent.invocation import ensure_invocation_id

            invocation_id = ensure_invocation_id(invocation_id)
            binding = fact_binding()
            source_session_id = await self.filed_session_id(session_id)
            mapping = map_legacy_fact(
                subject,
                predicate,
                value,
                tenant_id=binding.tenant_id,
            )
            operation_id, digest = _operation_material(
                action="save",
                subject=subject,
                predicate=predicate,
                value=value,
                confidence_requested=(
                    confidence
                    if confidence_requested is None
                    else confidence_requested
                ),
                invocation_id=invocation_id,
            )
            source = _source_for_operation(
                operation_id,
                digest,
                binding.owning_agent_id,
                session_id=source_session_id,
            )
            assertion = _assertion(
                binding=binding,
                mapping=mapping,
                source=source,
                confidence=confidence,
            )
            replay_binding = _governed_assertion_replay_binding(
                assertion,
                source,
                digest,
            )

            for attempt in range(max_fact_state_retries):
                replay = await self._storage._replay_governed_assertion_operation(
                    operation_id,
                    replay_binding,
                )
                if replay is not None:
                    return _write_receipt_from_replay(
                        replay,
                        source=source,
                        operation_id=operation_id,
                    )
                legacy_erased = (
                    await self._storage._terminalize_legacy_erased_explicit_fact_operation(
                        operation_id,
                        replay_binding,
                    )
                )
                if legacy_erased is not None:
                    return _write_receipt_from_replay(
                        legacy_erased,
                        source=source,
                        operation_id=operation_id,
                    )

                current = await current_for_mapping(mapping)
                prior = current[0] if current else None
                try:
                    if (
                        prior is not None
                        and prior.object == mapping.object
                        and prior.confidence == Decimal(str(confidence))
                    ):
                        if not isinstance(prior.lineage, DirectLineage):
                            raise FactLifecycleError(
                                "current save_fact assertion lacks direct provenance"
                            )
                        replacement = replace_fact_assertion(
                            prior,
                            revision_id=source.source_occurrence_id,
                            asserted_at=source.received_at,
                            supersedes_revision_id=None,
                            lineage=DirectLineage(
                                (
                                    *prior.lineage.source_occurrence_ids,
                                    source.source_occurrence_id,
                                )
                            ),
                        )
                        result = await self.append_assertion_source(
                            prior.revision_id,
                            replacement,
                            source_occurrences=(source,),
                            operation_id=operation_id,
                        )
                        if not result.accepted:
                            return FactWriteReceipt(
                                saved=False,
                                assertion_id=None,
                                revision_id=None,
                                validation_disposition=_disposition(result.report),
                                validation_report_id=result.report.report_id,
                                provenance_reference=source.source_occurrence_id,
                                provenance_digest=source.content_digest,
                                operation_id=operation_id,
                                idempotent=False,
                                superseded_assertion_id=prior.assertion_id,
                                error=(
                                    "canonical validation did not accept the "
                                    "fact provenance"
                                ),
                            )
                        return FactWriteReceipt(
                            saved=True,
                            assertion_id=result.replacement.assertion_id,
                            revision_id=result.replacement.revision_id,
                            validation_disposition=_disposition(result.report),
                            validation_report_id=result.report.report_id,
                            provenance_reference=source.source_occurrence_id,
                            provenance_digest=source.content_digest,
                            operation_id=operation_id,
                            idempotent=result.idempotent,
                            superseded_assertion_id=result.predecessor.assertion_id,
                        )

                    if prior is None:
                        terminal = await terminal_for_assertion(
                            assertion,
                            mapping,
                        )
                        if terminal is not None:
                            result = await self._restore_explicit_fact_assertion(
                                terminal.revision_id,
                                assertion,
                                source_occurrences=(source,),
                                operation_id=operation_id,
                            )
                            if not result.accepted:
                                return FactWriteReceipt(
                                    saved=False,
                                    assertion_id=None,
                                    revision_id=None,
                                    validation_disposition=_disposition(
                                        result.report
                                    ),
                                    validation_report_id=(
                                        result.report.report_id
                                    ),
                                    provenance_reference=(
                                        source.source_occurrence_id
                                    ),
                                    provenance_digest=source.content_digest,
                                    operation_id=operation_id,
                                    idempotent=False,
                                    superseded_assertion_id=(
                                        terminal.assertion_id
                                    ),
                                    error=(
                                        "canonical validation did not accept "
                                        "the restored fact"
                                    ),
                                )
                            return FactWriteReceipt(
                                saved=True,
                                assertion_id=(
                                    result.replacement.assertion_id
                                ),
                                revision_id=result.replacement.revision_id,
                                validation_disposition=_disposition(
                                    result.report
                                ),
                                validation_report_id=result.report.report_id,
                                provenance_reference=(
                                    source.source_occurrence_id
                                ),
                                provenance_digest=source.content_digest,
                                operation_id=operation_id,
                                idempotent=result.idempotent,
                                superseded_assertion_id=(
                                    result.predecessor.assertion_id
                                ),
                            )
                        result = await self.put_assertion(
                            assertion,
                            source_occurrences=(source,),
                            operation_id=operation_id,
                        )
                        if not result.accepted:
                            return FactWriteReceipt(
                                saved=False,
                                assertion_id=None,
                                revision_id=None,
                                validation_disposition=_disposition(result.report),
                                validation_report_id=result.report.report_id,
                                provenance_reference=source.source_occurrence_id,
                                provenance_digest=source.content_digest,
                                operation_id=operation_id,
                                idempotent=False,
                                error="canonical validation did not accept the fact",
                            )
                        return FactWriteReceipt(
                            saved=True,
                            assertion_id=result.assertion.assertion_id,
                            revision_id=result.assertion.revision_id,
                            validation_disposition=_disposition(result.report),
                            validation_report_id=result.report.report_id,
                            provenance_reference=source.source_occurrence_id,
                            provenance_digest=source.content_digest,
                            operation_id=operation_id,
                            idempotent=result.idempotent,
                        )

                    result = await self.supersede_assertion(
                        prior.revision_id,
                        assertion,
                        source_occurrences=(source,),
                        operation_id=operation_id,
                    )
                    if not result.accepted:
                        return FactWriteReceipt(
                            saved=False,
                            assertion_id=None,
                            revision_id=None,
                            validation_disposition=_disposition(result.report),
                            validation_report_id=result.report.report_id,
                            provenance_reference=source.source_occurrence_id,
                            provenance_digest=source.content_digest,
                            operation_id=operation_id,
                            idempotent=False,
                            superseded_assertion_id=prior.assertion_id,
                            error=(
                                "canonical validation did not accept the replacement fact"
                            ),
                        )
                    return FactWriteReceipt(
                        saved=True,
                        assertion_id=result.replacement.assertion_id,
                        revision_id=result.replacement.revision_id,
                        validation_disposition=_disposition(result.report),
                        validation_report_id=result.report.report_id,
                        provenance_reference=source.source_occurrence_id,
                        provenance_digest=source.content_digest,
                        operation_id=operation_id,
                        idempotent=result.idempotent,
                        superseded_assertion_id=result.predecessor.assertion_id,
                    )
                except (AssertionConflictError, SemanticValidationStoreError) as error:
                    if (
                        not is_retryable_state_conflict(error)
                        or attempt + 1 == max_fact_state_retries
                    ):
                        if not is_retryable_state_conflict(error):
                            raise
                        raise FactLifecycleError(
                            "canonical fact state changed during bounded write retries"
                        ) from error
            raise AssertionError("bounded fact write loop exhausted")

        async def forget_fact_executor_unleased(
            *,
            subject: str,
            predicate: str,
            invocation_id: object = None,
        ) -> FactDeleteReceipt:
            from kestrel_sovereign.agent.invocation import ensure_invocation_id

            invocation_id = ensure_invocation_id(invocation_id)
            binding = fact_binding()
            mapping = map_legacy_fact(
                subject,
                predicate,
                "forgetting-target",
                tenant_id=binding.tenant_id,
            )
            operation_id, _ = _operation_material(
                action="forget",
                subject=subject,
                predicate=predicate,
                value=None,
                confidence_requested=None,
                invocation_id=invocation_id,
            )

            for attempt in range(max_fact_state_retries):
                replay = (
                    await self._storage._replay_explicit_fact_forget_operation(
                        operation_id,
                        mapping.subject,
                        mapping.predicate,
                    )
                )
                if replay is not None:
                    if not replay.deleted:
                        return FactDeleteReceipt(
                            deleted=False,
                            assertion_id=None,
                            revision_id=None,
                            provenance_reference=None,
                            operation_id=operation_id,
                            idempotent=replay.idempotent,
                            error=(
                                "no current save_fact assertion exists for the "
                                "mapped subject/predicate"
                            ),
                        )
                    deletion = replay.deletion
                    if deletion is None:  # pragma: no cover - property contract
                        raise AssertionError("deleted replay lacks deletion receipt")
                    return FactDeleteReceipt(
                        deleted=True,
                        assertion_id=deletion.deleted.assertion_id,
                        revision_id=deletion.deleted.revision_id,
                        provenance_reference=await adapter_source_reference(
                            deletion.deleted
                        ),
                        operation_id=operation_id,
                        idempotent=True,
                    )

                current = await current_for_mapping(mapping)
                try:
                    if not current:
                        no_op = await self._storage._record_explicit_fact_forget_noop(
                            operation_id,
                            mapping.subject,
                            mapping.predicate,
                        )
                        return FactDeleteReceipt(
                            deleted=False,
                            assertion_id=None,
                            revision_id=None,
                            provenance_reference=None,
                            operation_id=operation_id,
                            idempotent=no_op.idempotent,
                            error=(
                                "no current save_fact assertion exists for the "
                                "mapped subject/predicate"
                            ),
                        )
                    target = current[0]
                    provenance_reference = await adapter_source_reference(target)
                    result = await self._delete_explicit_fact_assertion(
                        target.assertion_id,
                        target.revision_id,
                        operation_id=operation_id,
                        explicit_fact_selector=(
                            mapping.subject,
                            mapping.predicate,
                        )
                    )
                    return FactDeleteReceipt(
                        deleted=True,
                        assertion_id=result.deleted.assertion_id,
                        revision_id=result.deleted.revision_id,
                        provenance_reference=provenance_reference,
                        operation_id=operation_id,
                        idempotent=result.idempotent,
                    )
                except AssertionConflictError as error:
                    if attempt + 1 == max_fact_state_retries:
                        raise FactLifecycleError(
                            "canonical fact state changed during bounded forget retries"
                        ) from error
            raise AssertionError("bounded fact forget loop exhausted")

        async def save_fact_executor(**kwargs) -> FactWriteReceipt:
            self._acquire_explicit_fact_lease()
            try:
                return await save_fact_executor_unleased(**kwargs)
            finally:
                self._release_explicit_fact_lease()

        async def forget_fact_executor(**kwargs) -> FactDeleteReceipt:
            self._acquire_explicit_fact_lease()
            try:
                return await forget_fact_executor_unleased(**kwargs)
            finally:
                self._release_explicit_fact_lease()

        self.__save_explicit_fact = save_fact_executor
        self.__forget_explicit_fact = forget_fact_executor
        logger.info(f"PrivacyEnforcingStorage initialized with config: storage={self._privacy_config.storage}, llm={self._privacy_config.llm_location}")

    def set_observability_purge(self, purge_callable) -> None:
        """Bind the observability safety-net sweep (F076).

        ``purge_callable`` is an async callable ``(since_iso) -> dict`` that
        deletes ``a2a_tool_dispatches`` / ``a2a_observability`` rows authored
        since the watermark. Wired by the agent once its observability store
        exists; called from :meth:`purge_ephemeral_session`.
        """
        self._observability_purge = purge_callable

    @staticmethod
    def _now_utc():
        """The clock :meth:`_now_iso` reads: an aware UTC ``datetime``."""
        from datetime import datetime, timezone
        return datetime.now(timezone.utc)

    @classmethod
    def _now_iso(cls) -> str:
        """Watermark used to scope the EPHEMERAL leak-purge: the exact instant.

        ``YYYY-MM-DD HH:MM:SS.ffffff`` in UTC: SQLite's ``datetime('now')``
        shape (space separator, no offset) plus microseconds. One watermark
        is handed to every sweep, and each store decides what its own
        stamps can honour:

        * the graph sweep compares exactly. It used to be handed whole
          seconds, read a NORMAL node written earlier in the transition
          second as equal to the watermark, and purged it (#3227);
        * the conversation, channel and observability sweeps purge the whole
          transition second, as they did while the watermark carried whole
          seconds. Their stamps can precede the write: SQLite's conversation
          column is whole-second, PostgreSQL's is ``NOW()`` (the writing
          transaction's start), a channel message is stamped when its
          adapter built it, and an observability event may carry its
          producer's time. A leak in that second cannot be told from a row
          written just before the watermark.
        """
        from datetime import timezone
        return cls._now_utc().astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M:%S.%f")

    @property
    def agent_id(self) -> str:
        """Get the agent_id from underlying storage for multi-tenant isolation."""
        return getattr(self._storage, 'agent_id', '')
    
    def _to_config(self, mode: Union[PrivacyMode, PrivacyConfig, str]) -> PrivacyConfig:
        """Convert various mode representations to PrivacyConfig."""
        if isinstance(mode, PrivacyConfig):
            return mode
        elif isinstance(mode, PrivacyMode):
            return privacy_mode_to_config(mode)
        elif isinstance(mode, str):
            return get_privacy_preset(mode)
        else:
            raise TypeError(f"Expected PrivacyMode, PrivacyConfig, or str, got {type(mode)}")

    @property
    def privacy_mode(self) -> PrivacyMode:
        """Backward compatibility: return PrivacyMode enum."""
        return privacy_config_to_mode(self._privacy_config)
    
    @property
    def privacy_config(self) -> PrivacyConfig:
        """Get the current privacy configuration."""
        return self._privacy_config
    
    # Keep _privacy_mode for backward compatibility in error messages
    @property
    def _privacy_mode(self) -> PrivacyMode:
        return self.privacy_mode

    def _acquire_explicit_fact_lease(self) -> None:
        """Linearize one fact operation before any async storage await."""
        with self._explicit_fact_lease_lock:
            self._assert_semantic_assertion_write_allowed("explicit_fact")
            self._active_explicit_fact_leases += 1

    def _release_explicit_fact_lease(self) -> None:
        """Release exactly one fact lease, including cancellation paths."""
        with self._explicit_fact_lease_lock:
            if self._active_explicit_fact_leases <= 0:
                raise RuntimeError("explicit fact privacy lease underflow")
            self._active_explicit_fact_leases -= 1

    def _acquire_semantic_vector_lease(self, *, write: bool) -> None:
        """Atomically check current privacy and lease an awaited vector operation."""
        with self._explicit_fact_lease_lock:
            self._assert_semantic_assertion_read_allowed("semantic vector projection")
            if write:
                self._assert_semantic_assertion_write_allowed("semantic vector projection")
            self._active_semantic_vector_leases += 1

    def _release_semantic_vector_lease(self) -> None:
        with self._explicit_fact_lease_lock:
            if self._active_semantic_vector_leases <= 0:
                raise RuntimeError("semantic vector privacy lease underflow")
            self._active_semantic_vector_leases -= 1

    def _acquire_session_projection_lease(self) -> bool:
        """Fence a session-projection read against a privacy transition.

        Returns whether a lease was taken — ``False`` means the mode is
        EPHEMERAL and the caller must serve nothing rather than build anything.

        The check and the lease are one step, under the same lock every other
        lease uses, and that is the whole point. ``list_session_page`` reads the
        mode and then AWAITS a repair that writes ``conversation_sessions`` and
        its watermark. Without a lease the mode can flip to EPHEMERAL in that
        window and the sweep can finish clearing those tables before the repair
        resumes — so the repair republishes a description of pre-EPHEMERAL
        conversations after the purge reported success. That is precisely the
        hazard #2959 named and #2960 claimed to make unreachable by not
        projecting; not projecting is only true if the decision cannot be
        overtaken by the transition it is deciding about.

        No new mechanism: ``set_privacy_mode`` already refuses a transition
        while any lease is held, so adding this one to that list is the whole
        of the fix.
        """
        with self._explicit_fact_lease_lock:
            if self._privacy_config.is_ephemeral():
                return False
            self._active_session_projection_leases += 1
            return True

    def _release_session_projection_lease(self) -> None:
        """Release one projection lease, including cancellation paths."""
        with self._explicit_fact_lease_lock:
            if self._active_session_projection_leases <= 0:
                raise RuntimeError("session projection privacy lease underflow")
            self._active_session_projection_leases -= 1

    def _acquire_semantic_artifact_producer_lease(self) -> None:
        """Fence a governed artifact producer before its policy checks.

        The lease deliberately precedes both the read and durable-write
        policy checks at the public facade.  Once acquired, a concurrent mode
        transition is refused until the producer has either returned or
        unwound through cancellation.
        """
        with self._explicit_fact_lease_lock:
            self._active_semantic_artifact_producer_leases += 1

    def _release_semantic_artifact_producer_lease(self) -> None:
        """Release one governed producer lease, including cancellation paths."""
        with self._explicit_fact_lease_lock:
            if self._active_semantic_artifact_producer_leases <= 0:
                raise RuntimeError("semantic artifact producer privacy lease underflow")
            self._active_semantic_artifact_producer_leases -= 1

    def _acquire_ledger_assertion_binding(self) -> SemanticAssertionBinding:
        """Atomically check policy, lease the transition, and bind metadata.

        One step, under the lock every other lease uses, and returning the
        binding is the point: a producer that checks the policy, then reads the
        binding, then awaits, has three separate observations of a value that
        can change between them. A transition landing mid-projection would
        classify an assertion ``normal``/``private`` under a policy that had
        already become ``public`` — a durable record of the wrong policy, which
        no later reconciliation corrects because the row itself is unchanged.
        """
        with self._explicit_fact_lease_lock:
            self._assert_semantic_assertion_write_allowed(
                "strategy_ledger_assertions"
            )
            raw_binding = self._storage.semantic_assertion_binding()
            is_public = self._privacy_config.sharing == "public"
            self._active_ledger_assertion_leases += 1
            return SemanticAssertionBinding(
                tenant_id=raw_binding.tenant_id,
                owning_agent_id=raw_binding.owning_agent_id,
                privacy_classification="public" if is_public else "normal",
                release_policy_reference=(
                    "policy:privacy:public-v1"
                    if is_public
                    else "policy:privacy:normal-v1"
                ),
                visibility=Visibility.PUBLIC if is_public else Visibility.PRIVATE,
            )

    def _release_ledger_assertion_lease(self) -> None:
        """Release one ledger-projection lease, including cancellation paths."""
        with self._explicit_fact_lease_lock:
            if self._active_ledger_assertion_leases <= 0:
                raise RuntimeError("strategy ledger assertion privacy lease underflow")
            self._active_ledger_assertion_leases -= 1
    
    def set_privacy_mode(self, mode: Union[PrivacyMode, PrivacyConfig, str]) -> None:
        """
        Change the privacy mode.

        Note: Changing to a more restrictive mode does NOT delete existing data.
        It only affects future operations.

        Records ``_entered_ephemeral_at`` on every transition INTO
        EPHEMERAL so the leak-purge (#867) can scope its DELETE to rows
        authored *during* the EPHEMERAL stint.  Stale watermarks from a
        prior EPHEMERAL stint are overwritten on re-entry; the watermark
        is preserved across the EPHEMERAL→exit transition because the
        purge needs to read it before clearing.
        """
        new_config = self._to_config(mode)
        with self._explicit_fact_lease_lock:
            old_config = self._privacy_config
            if (
                new_config != old_config
                and (
                    self._active_explicit_fact_leases > 0
                    or self._active_semantic_vector_leases > 0
                    or self._active_semantic_artifact_producer_leases > 0
                    or self._active_session_projection_leases > 0
                    or self._active_ledger_assertion_leases > 0
                    or self._active_deidentified_save_leases > 0
                )
            ):
                raise PrivacyViolationError(
                    "privacy configuration transition refused while an "
                    "explicit semantic fact, vector operation, governed artifact "
                    "producer, strategy-ledger assertion projection, "
                    "de-identified record save, or session-projection read is "
                    "in flight; retry the transition after that operation "
                    "completes"
                )
            was_ephemeral = old_config.is_ephemeral()
            is_ephemeral = new_config.is_ephemeral()
            if is_ephemeral and not was_ephemeral:
                self._entered_ephemeral_at = self._now_iso()
            self._privacy_config = new_config
            self._policy = PrivacyPolicy.from_config(self._privacy_config)
        logger.info(f"Privacy config changed: storage={old_config.storage}->{self._privacy_config.storage}, llm={old_config.llm_location}->{self._privacy_config.llm_location}")

    async def _sweep_store(self, store: str, coro_factory) -> "StorePurgeResult":
        """Run one purge sweep, mapping a raised backend error to ``FAILED``.

        ``coro_factory`` is a zero-arg callable returning the awaitable, so this
        helper owns the ``try``/``except``. A raised exception becomes a
        ``FAILED`` outcome (row count UNKNOWN) rather than a clean zero — that is
        the collapse the pre-#2673 code did, which let "could not check/delete"
        read as "nothing found". A successful sweep is ``PURGED`` (>0) or
        ``CLEAN`` (0).
        """
        try:
            rows = await coro_factory()
        except BaseException as e:  # every independent original sweep is settled
            if not is_execution_control_error(e) and not isinstance(e, Exception):
                raise
            logger.warning(
                "purge_ephemeral_session: %s purge failed: %s", store, e
            )
            return StorePurgeResult(store, PurgeOutcome.FAILED, error=repr(e),
                control_error=e if is_execution_control_error(e) else None)
        n = int(rows or 0)
        return StorePurgeResult(
            store, PurgeOutcome.PURGED if n > 0 else PurgeOutcome.CLEAN, rows=n,
        )

    async def purge_ephemeral_session(
        self, reason: str = "ephemeral-session-close"
    ) -> "EphemeralPurgeReport":
        """Hard-purge any data the EPHEMERAL agent may have leaked (#767).

        EPHEMERAL is the strongest privacy guarantee Kestrel offers —
        the contract is "leave no trace." If a write somehow reached
        ``conversation_history``, ``graph_nodes``, or the channels
        feature's ``channel_messages`` table despite the privacy layer
        rejecting persistent writes, this method is the safety net that
        scrubs it.

        Soft-delete (#763) is for *user delete intent* on data the user
        knew was being persisted. EPHEMERAL is the inverse — the user
        explicitly chose "don't persist." Honor that contract by never
        letting EPHEMERAL data live in trash. We bypass the soft-delete
        code path entirely and call the ``purge_*`` primitives.

        Every independent sweep is attempted even if a prior one fails, and each
        outcome is retained (#2673): a raised backend error becomes a ``FAILED``
        store result (row count unknown) rather than a clean zero. If a real leak
        is found it WARNs; if a required sweep fails it logs at ERROR — either is
        a bug in the privacy layer, and these are the operator's signal.

        The session-local in-memory buffer (``_session_conversations``)
        is also cleared as a belt-and-braces measure, in case the
        agent flips out of EPHEMERAL while ISOLATED-style buffering
        accumulated something.

        Args:
            reason: Audit reason. Defaults to ``ephemeral-session-close``.

        Returns:
            An :class:`EphemeralPurgeReport` — a backward-compatible
            ``{store: rows_destroyed}`` mapping that ALSO retains each store's
            structured outcome. A clean zero, a purged non-zero, and a FAILED
            sweep are all distinguishable; ``report.required_sweep_failed`` is
            the caller's fail-closed signal.
        """
        agent_id = self.agent_id
        if not agent_id:
            logger.debug("purge_ephemeral_session: no agent_id, skipping")
            # Not attempted (no tenant to scope to) — SKIPPED, not a failure.
            return EphemeralPurgeReport(
                StorePurgeResult(store, PurgeOutcome.SKIPPED)
                for store in REQUIRED_CONTENT_STORES
            )

        # Belt-and-braces: clear in-memory ISOLATED buffer too. No row
        # count needed — the buffer never persisted.
        self._session_conversations = []
        self._session_files = {}
        self._session_file_metadata = {}

        # Scoped to ``_entered_ephemeral_at`` (#867) so the DELETE only
        # touches rows authored *during* the EPHEMERAL stint.  Without
        # this watermark, flipping a long-lived agent into EPHEMERAL for
        # a few seconds and back out destroyed every preexisting NORMAL
        # row — that's the wipe that prompted the scoping fix.  When the
        # watermark is missing (e.g. the agent was already EPHEMERAL
        # before the wrapper was constructed and we never observed the
        # transition), the scoped purge primitives refuse to delete
        # anything rather than fall back to the unbounded behaviour.
        since = self._entered_ephemeral_at
        if not since:
            logger.warning(
                "purge_ephemeral_session: no entered_ephemeral_at watermark "
                "(agent=%s, reason=%s) — refusing to purge to avoid the "
                "wipe-on-shutdown bug fixed in #867",
                agent_id, reason,
            )
            # A deliberate #867 refusal is SKIPPED, not FAILED — it must not
            # block mode exit. The watermark safety behaviour is preserved.
            return EphemeralPurgeReport(
                StorePurgeResult(store, PurgeOutcome.SKIPPED)
                for store in REQUIRED_CONTENT_STORES
            )

        report = EphemeralPurgeReport()

        # Attempt ALL independent sweeps, retaining each outcome. A failure in
        # one never turns into a clean count and never skips the others (#2673).
        # Every sweep gets the same exact instant; each decides what its own
        # stamps can honour (see ``_now_iso``, #3227).
        report.record(await self._sweep_store(
            "conversation_history",
            lambda: self._storage.purge_conversations_since(since, reason=reason),
        ))
        report.record(await self._sweep_store(
            "graph_nodes",
            lambda: self._storage.purge_agent_graph_nodes(since_iso=since),
        ))
        # Defense-in-depth for the channels feature (#2096 / F112): a leaked
        # channel_messages row must be swept on EPHEMERAL exit, scoped to the
        # same watermark, from the start of its second (#3227). The primitive
        # itself tolerates the table being absent (channels feature never
        # loaded) and returns 0 — only a genuine backend error becomes FAILED
        # here.
        report.record(await self._sweep_store(
            "channel_messages",
            lambda: self._storage.purge_channel_messages_since(since, reason=reason),
        ))

        # Last, because the sweeps above fire the projection's change trigger
        # themselves; clearing first would leave a fresh row naming the very
        # agent being erased.
        #
        # All of it, not just the ledger. At this phase the ledger is the only
        # projection table that ordinarily holds anything — nothing in
        # production maintains the projection yet (Phase C, #2960, is where that
        # starts, and where this question has to be asked again against rows
        # that exist). But the ledger cannot be erased on its own: a stored
        # watermark stamp is only meaningful against the ledger incarnation it
        # was read from, and deleting the row restarts the counter, so a
        # surviving watermark can match it again and report a projection of
        # purged history as CURRENT (round-6 review; see the method).
        #
        # This costs none of the machinery an earlier revision needed — the
        # leak-detection condition, the orphan probe — because that was for the
        # scoped case. Here nothing survives, so the correct projection is the
        # empty one and every row gets the same answer.
        report.record(await self._sweep_store(
            "session_projection",
            lambda: self._storage.purge_session_projection(reason=reason),
        ))

        # Safety net: sweep the A2A observability sink (a2a_tool_dispatches /
        # a2a_observability) for rows authored during the EPHEMERAL stint
        # (F076). Content-free counts that were metered are acceptable losses;
        # the contract is "leave no trace" of user content, and tool-call args
        # are user content. This sink is NOT a required content store, so a
        # failure here is retained (visible) but does not block mode exit.
        observability_control = None
        if self._observability_purge is not None:
            obs_counts: Dict[str, int] = {}
            try:
                obs_counts = await self._observability_purge(since) or {}
            except BaseException as e:  # retain controls through all independent sweeps
                if not is_execution_control_error(e) and not isinstance(e, Exception):
                    raise
                if is_execution_control_error(e):
                    observability_control = e
                # The observability sink is NOT a required content store, so a
                # failure here does not block mode exit — but it must be RETAINED
                # (never silently read as a clean 0). A structured
                # ``ObservabilityPurgeError`` carries the per-table successes and
                # failures, so record each table's true outcome; a plain error
                # means the whole sink outcome is unknown -> one FAILED entry.
                logger.warning(
                    "purge_ephemeral_session: observability sweep failed: %s", e
                )
                partial = getattr(e, "partial_counts", None) or {}
                failures = getattr(e, "failures", None) or {}
                for table, count in partial.items():
                    n = int(count or 0)
                    report.record(StorePurgeResult(
                        table, PurgeOutcome.PURGED if n > 0 else PurgeOutcome.CLEAN, rows=n,
                    ))
                if failures:
                    for table, err in failures.items():
                        report.record(StorePurgeResult(
                            table, PurgeOutcome.FAILED, error=str(err),
                        ))
                else:
                    report.record(StorePurgeResult(
                        "a2a_observability", PurgeOutcome.FAILED, error=repr(e),
                    ))
                obs_counts = {}
            for table, count in obs_counts.items():
                n = int(count or 0)
                report.record(StorePurgeResult(
                    table, PurgeOutcome.PURGED if n > 0 else PurgeOutcome.CLEAN, rows=n,
                ))

        # Three-way accounting (#2673): a FAILED required sweep is the loudest
        # signal — the no-trace contract could not be certified, so log at ERROR
        # (the caller fails the transition closed). A real leak (rows destroyed
        # from a content store) WARNs. Otherwise the sweep is clean. The
        # observability sink is *expected* to hold content-free metric rows
        # (F076), so its swept counts are neither a leak nor a required failure.
        if report.required_sweep_failed:
            logger.error(
                "[privacy] ERROR: EPHEMERAL purge could NOT certify no-trace "
                "(agent=%s, since=%s, reason=%s) — required sweep(s) failed: "
                "%s; the session MUST be treated as potentially leaked",
                agent_id, since, reason,
                {r.store: r.error for r in report.failed_stores},
            )
        elif report.leaked_rows > 0:
            logger.warning(
                "[privacy] WARNING: EPHEMERAL session leaked %d row(s) "
                "into persistent storage (agent=%s, since=%s, breakdown=%s); "
                "hard-purged with reason=%s",
                report.leaked_rows, agent_id, since, dict(report), reason,
            )
        elif report.any_sweep_failed:
            # A non-required sweep (the F076 observability sink) failed. It does
            # not block mode exit, but the purge is NOT clean — it must never
            # read as "no leaks" when a table could not be certified swept.
            logger.warning(
                "[privacy] WARNING: EPHEMERAL purge certified the required "
                "content stores clean, but a non-required sweep FAILED "
                "(agent=%s, since=%s, reason=%s): %s — the observability sink "
                "could not be fully swept",
                agent_id, since, reason,
                {r.store: r.error for r in report.failed_stores},
            )
        else:
            logger.debug(
                "purge_ephemeral_session: clean (no leaks) for agent %s "
                "since %s",
                agent_id, since,
            )

        terminal = execution_observation_error(
            *(result.control_error for result in report.store_results.values()),
            observability_control,
        )
        if terminal is not None:
            # No string report or retry advice can replace the original native
            # outcome; all independent sweeps above have still been attempted.
            raise terminal

        # Clear the watermark only when the sweep ran to completion. If a
        # required sweep FAILED, PRESERVE it so a retry (the agent stays in
        # EPHEMERAL because the caller fails the exit closed) re-scopes to the
        # same stint rather than hitting the #867 no-watermark refusal (#2673).
        # Re-entering EPHEMERAL refreshes it via :meth:`set_privacy_mode`.
        if not report.required_sweep_failed:
            self._entered_ephemeral_at = None

        # Audit-log emission is the caller's responsibility — the agent
        # has natural access to its SecurityFeature; the storage wrapper
        # doesn't and shouldn't try to reach back through layers.
        return report
    
    async def _check_write_permission(self, operation_name: str) -> None:
        """Check if write operations are allowed in current mode."""
        if not self._policy.allow_persistent_write and not self._policy.use_session_storage:
            raise PrivacyViolationError(
                f"Operation '{operation_name}' blocked: persistent writes are disabled in "
                f"current privacy config (storage={self._privacy_config.storage})"
            )
    
    def _anonymize_if_required(self, content: str) -> str:
        """Anonymize content if required by current policy."""
        if self._policy.require_anonymization:
            anonymize_text = get_anonymize_text()
            return anonymize_text(content)
        return content
    
    # === Conversation Storage (Privacy-Sensitive) ===
    
    async def add_conversation(self, role: str, content: str, metadata: Optional[Dict] = None,
                               session_id: Optional[str] = None,
                               rendered_content: Optional[str] = None,
                               model: Optional[str] = None,
                               provider: Optional[str] = None,
                               *,
                               embed: bool = True) -> int | None:
        """
        Add a conversation entry, returning its canonical row ID when persisted.

        Session-local writes return None; a caller-owned transaction must commit
        before a persistent row ID may be exposed as a durable receipt.

        - EPHEMERAL: Raises PrivacyViolationError (use in-memory buffer instead)
        - ISOLATED: Stores in session-local list
        - ANONYMOUS: Anonymizes content before storing
        - NORMAL/PUBLIC: Stores as-is

        Args:
            rendered_content: Write-once transport bytes for byte-stable
                cache replay (#1402); anonymized identically to ``content``
                so the redacted bytes match what was actually sent.
            embed: When False, a persisted row is written without requesting
                a provider embedding; it stores no vector (#4462).
        """
        if self._privacy_config.is_ephemeral():
            raise PrivacyViolationError(
                "Cannot store conversations in ephemeral mode. "
                "Use EphemeralSession for in-memory buffering."
            )
        if not self._policy.allow_persistent_write and not self._policy.use_session_storage:
            raise PrivacyViolationError(
                f"Cannot store conversations in current privacy config "
                f"(storage={self._privacy_config.storage})."
            )

        processed_content = self._anonymize_if_required(content)
        processed_rendered = (
            self._anonymize_if_required(rendered_content)
            if rendered_content is not None else None
        )

        # A copy: the caller's dict may be shared (#3552).
        metadata = {**(metadata or {}), "privacy_mode": self._privacy_mode.value}

        if self._policy.use_session_storage:
            # Store in session-local list (ISOLATED mode). The session
            # buffer IS replayed across turns within the same isolated
            # session, so preserve rendered_content for cache stability
            # (#1402 codex round-1 P2).
            entry = {
                "role": role,
                "content": processed_content,
                "metadata": metadata,
                "session_id": session_id,
                "model": model,
                "provider": provider,
            }
            if processed_rendered is not None:
                entry["rendered_content"] = processed_rendered
            self._session_conversations.append(entry)
            logger.debug(f"Conversation stored in session ({len(self._session_conversations)} total)")
        else:
            # Store in persistent storage
            return await self._storage.add_conversation(
                role, processed_content, metadata, session_id,
                rendered_content=processed_rendered,
                model=model,
                provider=provider,
                embed=embed,
            )
    
    async def resolve_session_id(self, provided: Optional[str]) -> Optional[str]:
        """Surface the effective session_id to the caller.

        EPHEMERAL: no persistence, return whatever was provided (or None).
        ISOLATED: session-local; the in-memory buffer doesn't expose
        time-gap heuristics, so an explicit value passes through and
        ``None`` stays ``None``.
        NORMAL/PUBLIC: delegate to the persistent store, which applies
        the 30-min-gap heuristic.
        """
        if self._privacy_config.is_ephemeral() or self._policy.use_session_storage:
            return provided
        return await self._storage.resolve_session_id(provided)

    async def filed_session_id(self, session_id: Optional[str]) -> Optional[str]:
        """The session a turn's conversation rows are filed under, or None.

        ``session_id`` is the turn's own session key, which the calling
        feature reads through the turn lifecycle exactly as the turn was given
        it; it is never trimmed, because the store files rows under that exact
        key. A named session is canonicalized as the conversation store
        canonicalizes it before filing a row (#2012).
        A turn with no session gets None, never a derived one: the store then
        derives each row's session as it writes it, so no single session is
        the turn's, and a source must name none rather than guess (#3875).

        Resolve it while the turn is live, when its rows are filed: a producer
        that records the session for later projection records this value.
        """
        if not session_id:
            return None
        return await self.resolve_session_id(session_id)

    async def get_conversation_history(
        self, limit: int = 100, session_id: str = None
    ) -> List[Dict]:
        """
        Get conversation history respecting privacy mode.

        Args:
            limit: Maximum number of messages to return
            session_id: If provided, get messages from this session only

        - ISOLATED: Returns session-local history only (ignores session_id)
        - Others: Returns from persistent storage
        """
        if self._policy.use_session_storage:
            return ContextHistory.window(self._session_conversations, limit)
        return await self._storage.get_conversation_history(limit, session_id=session_id)
    
    def clear_session(self) -> int:
        """
        Clear session-local storage (for ISOLATED mode).
        
        Returns:
            Number of items cleared
        """
        count = len(self._session_conversations)
        self._session_conversations.clear()
        self._session_files.clear()
        self._session_file_metadata.clear()
        logger.info(f"Session cleared: {count} conversations")
        return count
    
    async def save_session_to_persistent(self) -> int:
        """
        Save session-local storage to persistent storage (promote ISOLATED to NORMAL).
        
        Returns:
            Number of items saved
        """
        count = 0
        for conv in self._session_conversations:
            await self._storage.add_conversation(
                conv["role"],
                conv["content"],
                conv.get("metadata"),
                conv.get("session_id"),
                rendered_content=conv.get("rendered_content"),
                model=conv.get("model"),
                provider=conv.get("provider"),
            )
            count += 1
        self._session_conversations.clear()
        logger.info(f"Session saved to persistent storage: {count} conversations")
        return count
    
    # === File Storage (Privacy-Sensitive) ===
    
    async def store_file(self, content: bytes, original_name: str, metadata: Optional[Dict] = None) -> str:
        """
        Store a file, respecting privacy mode.
        
        - EPHEMERAL: Raises PrivacyViolationError
        - ISOLATED: Stores in session-local dict
        - Others: Stores in persistent storage
        """
        await self._check_write_permission("store_file")
        
        if self._policy.use_session_storage:
            # Generate hash for session storage
            import hashlib
            content_hash = hashlib.sha256(content).hexdigest()
            self._session_files[content_hash] = content
            self._session_file_metadata[content_hash] = dict(metadata or {})
            logger.debug(f"File stored in session: {original_name} ({content_hash[:8]}...)")
            return content_hash
        
        return await self._storage.store_file(content, original_name, metadata)
    
    async def retrieve_file(self, content_hash: str) -> bytes:
        """
        Retrieve a file, checking session storage first in ISOLATED mode.
        """
        if self._policy.use_session_storage and content_hash in self._session_files:
            return self._session_files[content_hash]
        return await self._storage.retrieve_file(content_hash)

    # === De-identified records (evidence-gated) ===
    #
    # DEIDENTIFIED refuses every generic write above. This is the one durable
    # write it admits, and it admits nothing without a de-identification
    # evidence artifact: the records and their artifact are persisted together
    # in one transaction, the artifact first, so no de-identified record can
    # exist in storage without the audit record that authorized it. The records
    # document is itself the export bundle, which embeds the artifact, so every
    # path that serves it by content hash (``GET /api/files/{hash}``) serves
    # the evidence with the records.

    def _assert_deidentified_save_allowed(self, assurance: str) -> None:
        config = self._privacy_config
        if config.assurance in DEIDENTIFICATION_ASSURANCES and assurance != config.assurance:
            raise PrivacyViolationError(
                "De-identified save blocked: the current privacy config "
                f"requires {config.assurance!r} evidence, the artifact backs "
                f"{assurance!r}."
            )
        if config.requires_deidentification():
            return
        if self._policy.use_session_storage or not self._policy.allow_persistent_write:
            raise PrivacyViolationError(
                "De-identified save blocked: persistent writes are disabled in "
                f"the current privacy config (storage={config.storage})."
            )

    def _acquire_deidentified_save_lease(self, assurance: str) -> None:
        with self._explicit_fact_lease_lock:
            self._assert_deidentified_save_allowed(assurance)
            self._active_deidentified_save_leases += 1

    def _release_deidentified_save_lease(self) -> None:
        with self._explicit_fact_lease_lock:
            if self._active_deidentified_save_leases <= 0:
                raise RuntimeError("de-identified save privacy lease underflow")
            self._active_deidentified_save_leases -= 1

    async def _commit_deidentified_documents(
        self,
        progress: _DeidentifiedCommitProgress,
        evidence_id: str,
        evidence_bytes: bytes,
        records_bytes: bytes,
        base_metadata: Dict[str, Any],
    ) -> Tuple[str, str]:
        """Write the evidence, then the records, in one transaction.

        Returns (evidence file hash, records file hash).
        """
        async with self._storage.transaction():
            evidence_hash = await self._storage.store_file(
                evidence_bytes,
                f"deidentification-evidence-{evidence_id}.json",
                {"kind": DEIDENTIFICATION_EVIDENCE_KIND, **base_metadata},
            )
            records_hash = await self._storage.store_file(
                records_bytes,
                f"deidentified-records-{evidence_id}.json",
                {
                    "kind": DEIDENTIFIED_RECORDS_KIND,
                    "evidence_file_hash": evidence_hash,
                    **base_metadata,
                },
            )
            progress.committing.set_result(None)
        return evidence_hash, records_hash

    async def store_deidentified_records(
        self, result: DeidentificationResult
    ) -> "DeidentifiedSaveReceipt":
        """Persist de-identified records together with their evidence artifact.

        ``result`` must come from
        :class:`~kestrel_sovereign.deidentification.DeidentificationPipeline`.
        Its artifact is re-validated against the records (completeness, the
        output digests, its own digest, residual identifier patterns) before
        anything is written, and the records serialized are exactly the ones
        validated: the records document is ``result.export_bundle()``, which
        embeds the artifact and is read back with
        ``DeidentificationResult.from_export_bundle``. A download of the
        records therefore always carries a verifiable artifact. Whenever the
        config names a de-identification assurance
        (``safe_harbor`` for the DEIDENTIFIED preset) the artifact must back
        it; other persistent modes accept any valid artifact; EPHEMERAL and
        ISOLATED refuse.

        This binds content, not provenance: same-process code that assembles a
        self-consistent artifact for records it chose cannot be told apart from
        the pipeline, exactly as the graph boundary above states for its own
        capability. What it cannot do is save records its artifact does not
        describe, or records still carrying a detectable identifier pattern.

        Both documents are stored as content-addressed JSON files (encrypted at
        rest when a data key is configured). Their metadata is content-free:
        the evidence id, assurance, and digests.

        The save holds the privacy lease that blocks a transition to a
        volatile mode until its commit has resolved. The commit runs in a task
        of the save's own. Until that task issues COMMIT, the caller's
        cancellation withdraws the save and its transaction rolls back; once
        COMMIT is issued, the caller's cancellation is delivered only after
        the documents have committed or rolled back. If COMMIT was issued and
        then failed or was interrupted, whether the documents committed is
        unknown here, so the lease is kept and transitions stay refused until
        restart. A save is refused inside a transaction the calling task
        already has open, which that task would hold until after the save
        returns.
        """
        # Exact type: a subclass could override verify() or records_as_dicts().
        if type(result) is not DeidentificationResult:
            raise PrivacyViolationError(
                "De-identified save blocked: a DeidentificationResult produced "
                "by the de-identification pipeline is required."
            )
        try:
            # Verifies the artifact against the records, then serializes them.
            records_bytes = result.export_bundle()
            # Everything persisted below is taken from those verified bytes,
            # parsed into plain types, never from objects a caller could
            # subclass to report one assurance and serialize another.
            persisted = DeidentificationResult.from_export_bundle(records_bytes)
        except EvidenceValidationError as exc:
            raise PrivacyViolationError(
                f"De-identified save blocked: invalid evidence artifact ({exc})."
            ) from exc
        evidence = persisted.evidence
        record_count = len(persisted.records)
        evidence_bytes = evidence.to_json_bytes()
        base_metadata = {
            "evidence_id": evidence.evidence_id,
            "assurance": evidence.assurance,
            "artifact_digest": evidence.artifact_digest,
            "record_count": record_count,
            "mime_type": "application/json",
        }
        # The lease must outlive the commit. Inside a transaction this task
        # already holds, the documents could commit only with the caller's,
        # after the lease is released, so a transition to a volatile mode
        # could land first; and the commit task below, being another task,
        # would wait on the caller's open transaction while the caller waits
        # on it. Only this task can open a transaction this task holds, so the
        # answer stands until the commit task starts.
        if getattr(self._storage, "owns_open_transaction", None) is not False:
            raise PrivacyViolationError(
                "De-identified save blocked: the save must commit in its own "
                "transaction, but this task already has one open (or the "
                "storage cannot report whether it has)."
            )
        self._acquire_deidentified_save_lease(evidence.assurance)
        # A backend cancelled while awaiting COMMIT returns at once and
        # finishes the commit afterwards: SQLite hands it to a background
        # drain queued behind the worker's COMMIT, and a COMMIT already sent to
        # PostgreSQL may still complete on the server. A lease released on the
        # caller's cancellation would therefore let a transition to a volatile
        # mode land before the documents commit. The commit runs in a task of
        # its own, and the lease is released only once that task has ended
        # with a known outcome.
        progress = _DeidentifiedCommitProgress()
        try:
            commit = create_owned_task(
                self._commit_deidentified_documents(
                    progress, evidence.evidence_id, evidence_bytes, records_bytes, base_metadata
                ),
                name=f"deidentified-save:{evidence.evidence_id}",
                retain_originals=True,
            )
        except BaseException:
            # No transaction was accepted. The refused operation is closed by
            # the canonical owner; there is no native save to fence here.
            self._release_deidentified_save_lease()
            raise
        withdrawn = False
        try:
            # Until COMMIT is issued, cancelling the commit task rolls its
            # transaction back, so the caller's cancellation still withdraws
            # the save with a known outcome. Waits for a writer slot, a pool
            # connection, or a row lock stay cancellable: a timeout can still
            # break a wait on a transaction the caller's own parent holds.
            await asyncio.wait(
                {commit, progress.committing}, return_when=asyncio.FIRST_COMPLETED
            )
        except asyncio.CancelledError as cancelled:
            withdrawn = not progress.committing.done()
            if withdrawn:
                commit.cancel()
            outcome = await await_owned_task(commit, cancelled)
        else:
            outcome = await await_owned_task(commit)
        if outcome.error is not None and progress.committing.done():
            # COMMIT was issued and then failed or was interrupted (once it
            # is issued, only event-loop teardown cancels the commit task). Whether the documents committed is unknown here, so
            # the lease is kept: no transition may follow a commit that can
            # still land.
            logger.error(
                "De-identified save %s failed while committing; privacy "
                "transitions stay refused until restart",
                evidence.evidence_id,
            )
            if outcome.cancellation is not None:
                raise outcome.cancellation from outcome.error
            raise PrivacyViolationError(
                "De-identified save failed while committing, so its commit "
                "outcome is unknown; privacy transitions stay refused until "
                "restart."
            ) from outcome.error
        if is_execution_control_error(outcome.error):
            # Pre-COMMIT withdrawal is a known rollback ONLY after its native
            # epilogue succeeds. A cancelled child can carry failed rollback
            # retirement debt; keep this original privacy lease and all actual
            # observer receipts rather than calling that debt a withdrawal.
            raise_owned_outcome(
                outcome, operation="de-identified save", retain_originals=True,
            )
        self._release_deidentified_save_lease()
        if withdrawn and isinstance(outcome.error, asyncio.CancelledError):
            # That error is the cancellation that withdrew the save, not a
            # failure of its own.
            raise outcome.cancellation
        evidence_hash, records_hash = raise_owned_outcome(
            outcome, operation="de-identified save"
        )
        logger.info(
            "Stored %d de-identified record(s) under evidence %s (assurance=%s)",
            record_count, evidence.evidence_id, evidence.assurance,
        )
        return DeidentifiedSaveReceipt(
            evidence_id=evidence.evidence_id,
            assurance=evidence.assurance,
            evidence_file_hash=evidence_hash,
            records_file_hash=records_hash,
            record_count=record_count,
        )
    
    # === Graph Storage (privacy-governed durable writes — #2672) ===
    #
    # The knowledge graph is durable storage, so its writes are governed by the
    # same privacy contract as conversation history. In a volatile privacy mode
    # (EPHEMERAL / ISOLATED / DEIDENTIFIED — every mode whose policy disallows
    # persistent writes) node, edge, and compare-and-swap writes default-deny.
    # Only these reach the backend: (1) content-free structural types
    # (``document`` / ``audit_anchor`` and the ``governed_by`` edge), validated by
    # strict per-field semantic validators so no user text can ride in a ``hash`` /
    # ``type`` / ``*_at`` field; and (2) the ``agent`` control-plane identity node,
    # whose content-free fields are per-field validated, and whose free-text fields
    # (identity text + governance receipts) are admitted ONLY carried along
    # unchanged (``_enforce_free_text_carry_along``) — the CONTENT check that
    # actually closes the free-text leak, independent of the (same-process,
    # defense-in-depth) capability marker. ``constitution_amendment_artifact`` is
    # no longer admitted at all (it is always fresh free-text). Everything else —
    # user-derived and unknown writes, a fresh/changed free-text field — raises
    # ``PrivacyViolationError`` so the tool caller sees the rejection instead of a
    # silent "success". Reads and deletes are never gated. NORMAL / PUBLIC /
    # ANONYMOUS pass through unchanged.

    @property
    def _graph_writes_governed(self) -> bool:
        """True when durable graph writes must be privacy-governed.

        Governed in every mode whose policy disallows persistent writes —
        EPHEMERAL, ISOLATED, and DEIDENTIFIED. NORMAL / PUBLIC / ANONYMOUS
        (persistent-write modes) pass through unchanged, preserving the
        pre-#2672 durable-mode behaviour. ISOLATED is governed too: unlike
        conversation history it has no in-memory graph buffer, so a durable
        graph write there is a real leak, not a session-local write.
        """
        return not self._policy.allow_persistent_write

    def allows_persistent_writes(self) -> bool:
        """Whether durable, user-derived writes are permitted in the current mode.

        ``True`` in persistent modes (NORMAL / PUBLIC / ANONYMOUS); ``False`` in
        the volatile modes (EPHEMERAL / ISOLATED / DEIDENTIFIED) whose contract
        forbids persisting user-derived content. The memory consolidator consults
        this before persisting a durable episode summary, so manual / scheduled
        consolidation cannot leak a user-derived episode into ``memory_episodes``
        while the agent is volatile (#2672).
        """
        return self._policy.allow_persistent_write

    def _assert_graph_node_write_allowed(
        self, node, operation: str, *, validate_label: bool = True,
        capability: Any = None,
    ) -> None:
        """Fail closed on a durable graph node write in a volatile mode.

        Two admit tiers, each closing one Terra finding:

        * Content-free structural types (``document`` / ``audit_anchor``) are
          admitted on the ordinary (untrusted) path, but every property is
          validated by its per-field SEMANTIC validator (a ``hash`` must be hex of
          a digest's length, a ``*_at`` must parse as a timestamp, an
          ``entries_count`` must be a non-negative int, a ``type`` must be the
          expected literal, ``document.hash`` must equal the node's own id). A
          short secret is none of those, so it fails closed in every field
          (finding P1) — this replaces the old "any short single-line string is
          content-free" check.
        * The ``agent`` control-plane node carries free-text fields no per-field
          regex can prove content-free. ``capability`` is a same-process
          defense-in-depth marker (see the header note), NOT an authorization
          boundary — it is checked here so an absent/obviously-forged marker is
          refused, but the ACTUAL privacy gate for the ``agent`` node is the
          carried-along free-text boundary applied by the async callers
          (:meth:`_enforce_free_text_carry_along` / the CAS ``expected`` check),
          which refuses a fresh/changed free-text field even to a caller holding a
          genuine marker. Its content-free fields are per-field validated.

        In every case the node must match its type's COMPLETE canonical shape —
        a known ``node_type``, property keys drawn only from that type's key set,
        and (when ``validate_label``) a label matching that type's rule. Unknown
        types, unrecognized keys, and non-canonical labels all raise.

        ``validate_label`` is ``False`` on a compare-and-swap *update*, where the
        primitive writes only ``properties`` and leaves the stored label
        untouched, so ``new_node.label`` is never persisted and must not be
        judged.
        """
        if not self._graph_writes_governed:
            return
        node_type = getattr(node, "node_type", None)
        shape = _STRUCTURAL_NODE_SHAPES.get(node_type)
        if shape is None:
            raise PrivacyViolationError(
                f"Graph write '{operation}' blocked: node_type={node_type!r} is "
                f"not a content-free structural type, and durable graph writes "
                f"are disabled in the current privacy config "
                f"(storage={self._privacy_config.storage}). User-derived and "
                f"unknown graph nodes are default-denied in volatile privacy "
                f"modes (#2672)."
            )
        if shape.requires_capability and not _has_control_plane_capability(capability):
            raise PrivacyViolationError(
                f"Graph write '{operation}' blocked: node_type={node_type!r} is a "
                f"control-plane node (it carries identity / governance state no "
                f"per-field check can prove content-free), so a durable write to it "
                f"in the current privacy config (storage={self._privacy_config.storage}) "
                f"must carry the control-plane capability marker. That marker is "
                f"same-process defense-in-depth; the ACTUAL identity-content gate is "
                f"the carried-along boundary applied by the async caller (#2672)."
            )
        properties = getattr(node, "properties", None) or {}
        if not isinstance(properties, dict):
            raise PrivacyViolationError(
                f"Graph write '{operation}' blocked: {node_type!r} node "
                f"properties must be a mapping of content-free fields, got "
                f"{type(properties).__name__} (#2672)."
            )
        extra_keys = set(properties) - shape.keys
        if extra_keys:
            raise PrivacyViolationError(
                f"Graph write '{operation}' blocked: {node_type!r} node carries "
                f"non-canonical propert{'y' if len(extra_keys) == 1 else 'ies'} "
                f"{sorted(extra_keys)!r}. A structural node may hold only its "
                f"content-free identity/governance fields in the current privacy "
                f"config (storage={self._privacy_config.storage}); any other key "
                f"could carry user content and is default-denied (#2672)."
            )
        # Per-field semantic validation. For content-free types this is the
        # primary guard (finding P1); for control-plane types it is
        # defense-in-depth behind the capability. A field whose value fails its
        # semantic validator fails the whole write closed.
        for key, value in properties.items():
            validator = shape.field_validators.get(key)
            if validator is None or not validator(value):
                raise PrivacyViolationError(
                    f"Graph write '{operation}' blocked: {node_type!r} node "
                    f"property {key!r} is not a valid content-free value for its "
                    f"field (expected a hash / timestamp / count / enum / bounded "
                    f"identity as the field's semantics require). A free-text or "
                    f"otherwise-shaped value could carry user content and is "
                    f"default-denied in the current privacy config "
                    f"(storage={self._privacy_config.storage}) (#2672)."
                )
        if node_type == "agent" and "doctrine_bundle_input_roles" in properties:
            roles = properties["doctrine_bundle_input_roles"]
            files = properties.get("doctrine_bundle_files")
            if not isinstance(files, list) or (
                roles["anchored_files"] + roles["bootstrap_names"] != files
            ):
                raise PrivacyViolationError(
                    f"Graph write '{operation}' blocked: doctrine input roles "
                    "do not partition doctrine_bundle_files."
                )
        if shape.hash_equals_node_id is not None:
            # The hash field must equal the node's own content-hash id, so a
            # caller cannot use an otherwise-valid 64-hex field as a channel for
            # 32 arbitrary bytes — the value is pinned to the id (#2672 P1).
            pinned = shape.hash_equals_node_id
            if properties.get(pinned) != getattr(node, "node_id", None):
                raise PrivacyViolationError(
                    f"Graph write '{operation}' blocked: {node_type!r} node "
                    f"property {pinned!r} must equal the node's own content-hash "
                    f"id; a hash field that is not the node's own id could carry "
                    f"arbitrary bytes and is default-denied (#2672)."
                )
        if validate_label:
            self._assert_structural_label_allowed(
                node_type, getattr(node, "label", None), shape, operation
            )

    def _assert_structural_label_allowed(
        self, node_type, label, shape: "_StructuralNodeShape", operation: str
    ) -> None:
        """Fail closed unless a structural node's label matches its type's rule."""
        if not shape.label_content_free:
            # Identity-derived label (the agent's own name): agent state, not
            # conversation content, but STILL user-derived free-text that no regex
            # can prove content-free. The load-bearing gate for it is the
            # carried-along boundary applied by the async caller
            # (:meth:`_enforce_free_text_carry_along` /
            # :meth:`_governed_compare_and_swap`), which admits it only UNCHANGED
            # from the stored trusted label — the same treatment as the free-text
            # properties (#2672 review P1). Here we only enforce the shape: it must
            # be a plain string, never a structured payload smuggling content.
            if label is not None and not isinstance(label, str):
                raise PrivacyViolationError(
                    f"Graph write '{operation}' blocked: {node_type!r} node label "
                    f"must be a string identity, got {type(label).__name__} "
                    f"(#2672)."
                )
            return
        if isinstance(label, str):
            if shape.label_literals is not None and label in shape.label_literals:
                return
            if shape.label_regex is not None and shape.label_regex.match(label):
                return
        raise PrivacyViolationError(
            f"Graph write '{operation}' blocked: {node_type!r} node label "
            f"{label!r} is not the canonical content-free label for this "
            f"structural type. A non-canonical label could carry user content "
            f"and is default-denied in the current privacy config "
            f"(storage={self._privacy_config.storage}) (#2672)."
        )

    def _free_text_carry_violation(
        self, node_type, new_props, stored_props
    ) -> Optional[str]:
        """First free-text field on a control-plane write that is freshly
        introduced or changed vs. the stored/expected node, or ``None``.

        This is the CONTENT boundary that actually closes the free-text leak
        (#2672 review P1): in a volatile mode a node type's declared free-text
        fields (identity free-text AND governance-receipt blobs) are admitted only
        carried along unchanged, so a fresh/changed value is refused whether or not
        the caller presents the (same-process, defense-in-depth) capability.
        """
        stored_props = stored_props or {}
        for field in _free_text_carry_along_fields(node_type):
            if field in new_props and new_props.get(field) != stored_props.get(field):
                return field
        return None

    def _raise_free_text_carry(self, node_type, field, operation) -> None:
        raise PrivacyViolationError(
            f"Graph write '{operation}' blocked: {node_type!r} node property "
            f"{field!r} is user-derived free-text (identity text or a governance "
            f"receipt) being introduced or changed (its value differs from the "
            f"stored node). In the current privacy config "
            f"(storage={self._privacy_config.storage}) a control-plane node admits "
            f"its free-text fields ONLY carried along UNCHANGED — rename / "
            f"description edits skip their durable writes while volatile, and a "
            f"genuinely-fresh governance receipt is written to the raw store, so a "
            f"fresh/changed value here is user content and is default-denied "
            f"REGARDLESS of any control-plane capability (#2672)."
        )

    @staticmethod
    def _label_is_free_text(node_type) -> bool:
        """Whether a structural type's LABEL is identity-derived free-text.

        ``True`` only for a control-plane node whose label is the agent's own
        name (no literal/regex proves it content-free); such a label is a
        top-level free-text field guarded by carry-along (#2672 review P1).
        """
        shape = _STRUCTURAL_NODE_SHAPES.get(node_type)
        return shape is not None and not shape.label_content_free

    @staticmethod
    def _is_content_free_identity_label(node) -> bool:
        """Whether ``node``'s label is the DID-derived ``Agent {node_id}`` form.

        That form is fully determined by the node's own id, so it carries NO user
        text and is content-free by construction — admitted even on a fresh create
        with no stored label to carry from. This is exactly what the born-agent
        boot path writes when it first materialises the identity node in a volatile
        mode, and it is the ONLY fresh identity label a volatile-mode create admits
        (a real user-authored name is refused) (#2672 review P1)."""
        label = getattr(node, "label", None)
        node_id = getattr(node, "node_id", None)
        return isinstance(node_id, str) and label == f"Agent {node_id}"

    def _label_carry_violation(self, node, stored) -> bool:
        """True when an identity-labeled control-plane node's LABEL would introduce
        or MUTATE durable user text vs. the stored node.

        The top-level label is the agent's name — user-derived free-text exactly
        like ``properties['name']``. ``add_node`` is a whole-row upsert, so on an
        EXISTING node any label other than the stored one is a durable mutation:
        ``None`` would CLEAR the stored name and the DID-derived ``Agent {node_id}``
        form would OVERWRITE a stored user name. So the admitted set depends on
        whether a stored row exists (#2672 review P2):

        * Existing node (``stored is not None``) — carry-along means EXACTLY the
          stored label, nothing else. Require ``new_label == stored_label`` (which
          also permits ``None`` only when the stored label is itself ``None``).
        * Fresh create (``stored is None``) — no trusted label to carry, so admit
          only a label that carries no user text: ``None`` (writes nothing) or the
          content-free DID-derived ``Agent {node_id}`` form. Any other non-null
          label is fresh user content and is refused.
        """
        new_label = getattr(node, "label", None)
        if stored is not None:
            # Carry-along on an existing node = identical to the stored label only.
            return new_label != getattr(stored, "label", None)
        # Fresh create: no stored label to carry from.
        if new_label is None or self._is_content_free_identity_label(node):
            return False
        return True

    def _raise_label_carry(self, node_type, operation) -> None:
        raise PrivacyViolationError(
            f"Graph write '{operation}' blocked: {node_type!r} node label is "
            f"user-derived identity free-text being introduced or changed (it "
            f"differs from the stored node's label). In the current privacy config "
            f"(storage={self._privacy_config.storage}) a control-plane node admits "
            f"its identity label ONLY carried along UNCHANGED — a volatile rename "
            f"updates the live session name but skips the durable node — so a "
            f"fresh/changed label is user content and is default-denied REGARDLESS "
            f"of any control-plane capability, closing the label smuggling channel "
            f"(#2672 review P1)."
        )

    async def _enforce_free_text_carry_along(self, node, store, operation) -> None:
        """Read the stored node and refuse a fresh/changed free-text field — in a
        property OR in the top-level LABEL — on a control-plane write in a volatile
        mode. No-op otherwise.

        The stored read is only reached when the write actually carries one of the
        guarded free-text properties OR targets a free-text-labeled control-plane
        type, so ordinary content-free governance writes on content-free-labeled
        types pay nothing.
        """
        if not self._graph_writes_governed:
            return
        node_type = getattr(node, "node_type", None)
        carry_fields = _free_text_carry_along_fields(node_type)
        props = getattr(node, "properties", None) or {}
        has_prop_carry = bool(carry_fields) and any(f in props for f in carry_fields)
        label_free_text = self._label_is_free_text(node_type)
        if not has_prop_carry and not label_free_text:
            return
        stored = await store.get_node(getattr(node, "node_id", None))
        stored_props = (getattr(stored, "properties", None) or {}) if stored else {}
        field = self._free_text_carry_violation(node_type, props, stored_props)
        if field is not None:
            self._raise_free_text_carry(node_type, field, operation)
        # The label is a top-level free-text field on the identity-labeled agent
        # node — guard it with the same carried-along boundary as the properties,
        # or a forged capability could persist arbitrary durable user text through
        # ``GraphNode.label`` while the property gate looked closed (#2672 P1).
        if label_free_text and self._label_carry_violation(node, stored):
            self._raise_label_carry(node_type, operation)

    def _assert_graph_edge_write_allowed(
        self, label, operation: str, properties: Optional[Dict] = None,
        *, capability: Any = None,
    ) -> None:
        """Fail closed on a durable graph edge write in a volatile mode.

        Allows only the structural governance relationship(s), AND only as a pure
        binding: a structural edge must carry no properties, so user content
        cannot ride in the edge payload. Every content edge, and any structural
        edge with a non-empty payload, raises ``PrivacyViolationError``.
        ``governed_by`` is a content-free binding admitted on the ordinary path;
        ``capability`` is accepted for call-site uniformity but the edge allowlist
        does not depend on it.
        """
        if not self._graph_writes_governed:
            return
        if label not in STRUCTURAL_GRAPH_EDGE_LABELS:
            raise PrivacyViolationError(
                f"Graph write '{operation}' blocked: edge label={label!r} is not "
                f"a content-free structural relationship, and durable graph "
                f"writes are disabled in the current privacy config "
                f"(storage={self._privacy_config.storage}). User-derived and "
                f"unknown graph edges are default-denied in volatile privacy "
                f"modes (#2672)."
            )
        if properties:
            raise PrivacyViolationError(
                f"Graph write '{operation}' blocked: structural edge {label!r} "
                f"must be a pure binding with no properties, but got keys "
                f"{sorted(properties)!r}. An edge payload could carry user "
                f"content and is default-denied in volatile privacy modes "
                f"(#2672)."
            )

    async def _governed_compare_and_swap(
        self, store, node_id, expected, new_node, operation: str,
        *,
        expected_node_type=None,
        expected_label=None,
        capability: Any = None,
    ):
        """Shared, TOCTOU-free CAS governance for the wrapper and the ``.graph``
        proxy.

        In a durable-write mode this is a straight passthrough. In a volatile
        mode it (1) validates ``new_node`` against the structural canonical
        shape — the label only on a compare-and-create, since a swap never
        writes it, and gated by ``capability`` for the control-plane types —
        and (2) pins the operation to that exact node type via the primitive's
        ``allowed_node_types`` predicate. That pin is what stops the
        relabel exploit: a swap ignores ``new_node.node_type`` and writes
        ``properties`` onto whatever row exists, so authorizing on
        ``new_node.node_type`` alone would let a caller rewrite an existing
        user-derived node (e.g. a ``concept``) under a spoofed structural type.
        The storage layer instead refuses the swap unless the STORED row is of
        the validated structural type, atomically, without a wrapper pre-read.
        """
        identity_options = {}
        if expected_node_type is not None or expected_label is not None:
            identity_options = {
                "expected_node_type": expected_node_type,
                "expected_label": expected_label,
            }
        if not self._graph_writes_governed:
            return await store.compare_and_swap_node(
                node_id,
                expected,
                new_node,
                **identity_options,
            )
        self._assert_graph_node_write_allowed(
            new_node, operation, validate_label=(expected is None),
            capability=capability,
        )
        # Carried-along free-text boundary, atomically: compare the new node's
        # free-text fields against the caller's ``expected`` snapshot (no extra
        # read — the atomic CAS itself fails if ``expected`` is a lie). A
        # compare-and-create (``expected is None``) means fresh free-text → refused.
        new_type = getattr(new_node, "node_type", None)
        if _free_text_carry_along_fields(new_type):
            field = self._free_text_carry_violation(
                new_type, getattr(new_node, "properties", None) or {}, expected or {}
            )
            if field is not None:
                self._raise_free_text_carry(new_type, field, operation)
        # A swap NEVER writes ``label`` (the primitive is properties-only), so the
        # label carry-along only bites on a compare-and-CREATE (``expected is
        # None``), where the full node — including a fresh label — WOULD be
        # inserted. With no stored trusted label to carry from, only the
        # content-free ``Agent {node_id}`` form is admitted; a fresh user-authored
        # label is refused, closing the label smuggling channel on the CAS path too
        # (#2672 P1).
        if (
            expected is None
            and self._label_is_free_text(new_type)
            and self._label_carry_violation(new_node, None)
        ):
            self._raise_label_carry(new_type, operation)
        result = await store.compare_and_swap_node(
            node_id,
            expected,
            new_node,
            allowed_node_types=frozenset({getattr(new_node, "node_type", None)}),
            **identity_options,
        )
        if result == NodeSwapResult.TYPE_NOT_ALLOWED:
            node_type = getattr(new_node, "node_type", None)
            raise PrivacyViolationError(
                f"Graph write '{operation}' blocked: the storage layer refuses a "
                f"durable properties swap onto the existing node at {node_id!r} "
                f"as a {node_type!r} write. Either that row is not a "
                f"{node_type!r} structural node — so the swap is a user-derived "
                f"write, default-denied in the current privacy config "
                f"(storage={self._privacy_config.storage}), and CAS cannot "
                f"relabel a user-derived node as structural to smuggle content "
                f"through (#2672) — or it is a fleet-shared content-addressed "
                f"row, which only add_node may update (#2893)."
            )
        return result

    async def add_node(self, node, *, capability: Any = None) -> None:
        """Add a graph node, governed by the volatile-mode write policy.

        In a durable-write mode this is a straight pass-through. In a volatile
        mode it default-denies: only content-free structural nodes (strict
        per-field validation) are admitted, and the ``agent`` control-plane node
        carries the ``capability`` marker. The load-bearing privacy check for the
        ``agent`` node is the
        carried-along free-text boundary applied here after the structural check
        (:meth:`_enforce_free_text_carry_along`), which refuses a fresh/changed
        free-text field regardless of the marker. User-derived (facts, concepts,
        todos, decisions, episodes), unknown types, non-canonical fields, and fresh
        free-text content raise ``PrivacyViolationError`` before any row is
        written.

        ``capability`` is the same-process defense-in-depth marker from
        :func:`acquire_control_plane_capability` (NOT an authorization boundary —
        see the module header note); the privacy guarantee does not depend on it.
        """
        self._assert_graph_node_write_allowed(
            node, "add_node", capability=capability
        )
        await self._enforce_free_text_carry_along(node, self._storage, "add_node")
        await self._storage.add_node(node)

    async def compare_and_swap_node(
        self,
        node_id,
        expected,
        new_node,
        *,
        expected_node_type=None,
        expected_label=None,
        capability: Any = None,
    ):
        """Atomically compare-and-swap a graph node, governed by the policy.

        The write intent is governed *before* delegating — the primitive itself
        stays a single atomic passthrough. The wrapper never decomposes it into
        ``get_node`` + ``add_node``: that would reintroduce exactly the TOCTOU
        race the caller is trying to close. See :meth:`_governed_compare_and_swap`.
        """
        return await self._governed_compare_and_swap(
            self._storage, node_id, expected, new_node, "compare_and_swap_node",
            expected_node_type=expected_node_type,
            expected_label=expected_label,
            capability=capability,
        )

    async def get_node(self, node_id: str):
        """Get a graph node. Read — never privacy-gated."""
        return await self._storage.get_node(node_id)

    async def lock_nodes_for_update(self, node_ids):
        """Forward canonical graph locking without granting write authority."""

        return await self._storage.lock_nodes_for_update(node_ids)

    async def add_edge(self, source_id: str, target_id: str, label: str, properties: Optional[Dict] = None,
                        *, capability: Any = None):
        """Add a graph edge, governed by the volatile-mode write policy.

        In a volatile mode only structural governance edges (``governed_by``),
        carrying no properties, are admitted; content edges and payload-bearing
        edges raise ``PrivacyViolationError``. ``capability`` is accepted for
        call-site uniformity with the node writers.
        """
        self._assert_graph_edge_write_allowed(
            label, "add_edge", properties, capability=capability
        )
        await self._storage.add_edge(source_id, target_id, label, properties)

    async def delete_edge(self, source_id: str, target_id: str, label: str) -> None:
        """Remove a graph edge. Delete — never privacy-gated (removal is not a leak)."""
        await self._storage.delete_edge(source_id, target_id, label)

    @asynccontextmanager
    async def transaction(self, *, immediate: bool = False):
        """Atomic write unit over the underlying storage.

        The transaction scope itself grants no extra write permission —
        every operation inside it still goes through this wrapper's
        privacy checks individually. It only guarantees that the writes
        which ARE permitted commit or roll back together.

        Pass ``immediate=True`` for a SQLite read-then-write composition that
        must own the writer slot before its first read.
        """
        async with self._storage.transaction(immediate=immediate):
            yield

    async def delete_node(self, node_id: str) -> None:
        """Delete a graph node and its edges. Structural operation."""
        await self._storage.delete_node(node_id)

    async def compare_and_delete_node(
        self,
        node_id: str,
        *,
        expected_node_type: str,
        expected_label: str,
    ) -> NodeDeleteResult:
        """Delete only while the visible node's exact identity still matches."""

        return await self._storage.compare_and_delete_node(
            node_id,
            expected_node_type=expected_node_type,
            expected_label=expected_label,
        )

    async def get_edges_from(self, node_id: str) -> List:
        """Get outgoing edges from a node."""
        return await self._storage.get_edges_from(node_id)

    async def get_edges_to(self, node_id: str) -> List:
        """Get incoming edges to a node."""
        return await self._storage.get_edges_to(node_id)

    # === Canonical semantic assertions (explicit privacy-governed surface) ===
    #
    # Assertions are not graph nodes.  In particular, do not add an assertion
    # method to ``_PrivacyGoverningGraphStore``: that proxy intentionally
    # default-denies every unreviewed future graph writer.  These named facade
    # methods are the only route from a privacy wrapper to the normalized
    # assertion authority.

    def _assert_semantic_assertion_write_allowed(self, operation: str) -> None:
        if self._policy.use_session_storage:
            raise PrivacyViolationError(
                f"Canonical assertion operation '{operation}' blocked: ISOLATED "
                "mode has no durable semantic assertion authority. Promotion is "
                "a fresh governed write with fresh provenance."
            )
        if not self._policy.allow_persistent_write:
            raise PrivacyViolationError(
                f"Canonical assertion operation '{operation}' blocked: durable "
                "semantic writes are default-denied in the current privacy config "
                f"(storage={self._privacy_config.storage})."
            )
        if self._privacy_config.requires_anonymization():
            # There is no generic, semantically safe way to redact an IRI or a
            # typed literal while preserving a canonical claim identity.  A
            # future approved redaction pipeline may submit an already-governed
            # replacement; this boundary must not pretend string substitution is
            # equivalent to semantic anonymization.
            raise PrivacyViolationError(
                f"Canonical assertion operation '{operation}' blocked: anonymous "
                "semantic persistence requires an approved redacted assertion "
                "pipeline; this wrapper will not silently rewrite canonical terms."
            )

    async def project_strategy_ledger_assertions(self, snapshot):
        """Project the canonical strategy ledger into canonical assertions (#3051).

        Takes a :class:`LedgerSnapshot` -- a deep copy the ledger captured the
        moment a save was confirmed -- never the live ``StrategyLedger``. The
        live object is shared with every mutating tool, and a mutation whose
        save failed stays in it; reading it here let a failed write authorize a
        terminal retraction (#3320). A snapshot cannot be re-read and cannot
        see anything that is not on disk.

        The producer's awaits live here rather than in the feature, for the same
        reason the explicit-fact lifecycle does: a privacy-transition lease has
        to span the binding, every read and every write. The mapping itself owns
        no storage handle and no policy — see
        :mod:`kestrel_sovereign.features.strategic_memory.ledger_assertions`.

        Best-effort at the boundary: ``STRATEGY_LEDGER.yaml`` is canonical and
        has already persisted, so a semantic write that cannot land must not
        fail the ledger mutation. The report says what happened; the next
        projection reconciles.

        Each source names the sessions its row's current content was attested
        in (#3875, #3990), as :meth:`attest_strategy_ledger_row` recorded them
        in the agent's database before the row reached the file; nothing in
        the file, which the agent can edit, is read for provenance. A row with
        no attestation is marked unattested. The projecting turn's session is
        never used: a row whose first projection failed is projected by
        whichever turn reindexes next.
        """
        from kestrel_sovereign.features.strategic_memory.ledger_assertions import (
            LedgerAssertionReport,
        )

        report = LedgerAssertionReport()
        try:
            binding = self._acquire_ledger_assertion_binding()
        except PrivacyViolationError as error:
            # Not a failure to write — a policy that forbids writing at all.
            # Reported as its own outcome so a caller cannot read it as "the
            # ledger projected cleanly and found nothing to do".
            report.skipped_reason = "privacy_denied"
            logger.debug("strategy ledger assertions not projected: %s", error)
            return report
        # Serialize per ledger. The keep-set is frozen by
        # ``build_proposal_plan`` but acted on after ``_read_ledger_assertions``,
        # so two overlapping passes over the SAME ledger let the later pass add
        # a row inside the earlier pass's window; the earlier pass then finds it
        # in the store, does not find it in its stale keep-set, and reconciles
        # it away. Retraction is terminal for this adapter, so that row is gone
        # for good. Plan and reconcile therefore have to be one critical
        # section. Keyed by ledger identity, not globally: unrelated ledgers do
        # not race each other and should not queue behind one another.
        #
        # The lease is taken ABOVE, before this queue. The release therefore
        # has to wrap the lock acquisition itself, not sit inside it: a pass
        # cancelled while WAITING for the lock never enters the ``async with``
        # body, so a ``finally`` nested inside it never runs and the lease
        # counter stays positive for the life of the process -- permanently
        # refusing every later privacy transition.
        try:
            async with self._ledger_projection_lock(snapshot):
                return await self._project_strategy_ledger_assertions_leased(
                    snapshot, binding, report
                )
        finally:
            self._release_ledger_assertion_lease()

    @staticmethod
    def _ledger_projection_key(snapshot) -> str:
        """The canonical-file key a ledger's lock and ordering share.

        Every pathless ledger shares one key rather than getting a per-object
        one. A pathless ledger has no canonical file, so the pass refuses
        before it writes anything and there is nothing to serialize; keying
        those by ``id()`` would instead grow the map once per snapshot this
        wrapper ever sees, and reuse a freed id for an unrelated one.
        """
        path = getattr(snapshot, "path", None)
        return str(path) if path else "\x00pathless"

    def _ledger_projection_lock(self, snapshot):
        """Return the projection lock for one ledger, creating it on first use.

        Keyed by the ledger's canonical file path. Two snapshots of the same
        file are the same ledger for this purpose -- that is exactly the case
        the P1 describes -- while two genuinely different ledgers keep
        independent locks and never block each other.
        """
        import asyncio

        key = self._ledger_projection_key(snapshot)
        locks = self._ledger_projection_locks
        lock = locks.get(key)
        if lock is None:
            lock = asyncio.Lock()
            locks[key] = lock
        return lock

    async def _project_strategy_ledger_assertions_leased(
        self, snapshot, binding, report
    ):
        """Run one projection pass while the privacy lease is held."""
        from kestrel_sovereign.features.strategic_memory import ledger_assertions
        from kestrel_sovereign.features.strategic_memory.ledger import (
            LedgerSnapshot,
        )
        from kestrel_sovereign.knowledge import AssertionStatus

        # A LedgerSnapshot, never a bare mapping and never the live ledger. A
        # mapping cannot express the difference between "no rows", "could not
        # be read" and "never existed", and both of those distinctions gate an
        # irreversible retraction sweep. The live ledger can express them, but
        # it also carries every in-memory mutation, persisted or not.
        if not isinstance(snapshot, LedgerSnapshot):
            raise TypeError(
                "project_strategy_ledger_assertions requires a LedgerSnapshot "
                "(StrategyLedger.persisted_snapshot), not "
                f"{type(snapshot).__name__}: readability, file presence and "
                "persistence must travel with the rows"
            )
        if not snapshot.readable:
            report.skipped_reason = "ledger_unavailable"
            return report
        if not snapshot.has_canonical_file:
            # A file that was never opened is not a file whose rows were
            # deleted, and here the difference is irreversible: the keep-set
            # would be empty, every assertion would be retracted, and
            # retraction is terminal for this adapter — restoring the file
            # afterwards reports ``blocked_terminal`` forever. The graph index
            # survives the same event because its writes are upserts; this one
            # has to refuse instead.
            report.skipped_reason = "ledger_absent"
            return report
        if not snapshot.confirmed_persisted:
            # The ledger did not vouch that these rows are the file's rows —
            # typically a load whose normalization minted ids that only exist
            # in memory. Assertion identity derives from the row id, so
            # projecting now writes rows under addresses that change on the
            # next load, and this adapter retracts terminally. The ledger is
            # canonical and its own caller persists it; the next confirmed
            # snapshot reconciles.
            report.skipped_reason = "ledger_ids_unpersisted"
            return report
        key = self._ledger_projection_key(snapshot)
        newest = self._ledger_projected_sequences.get(key)
        if newest is not None and snapshot.persisted_sequence < newest:
            # A later confirmed state has already been projected. This one is
            # a subset of history, and reconciling against it would retract
            # whatever the later save added -- terminally.
            report.skipped_reason = "ledger_snapshot_superseded"
            return report
        # Recorded before any await, not on success: a newer pass that failed
        # part-way must still fence an older one out, or the older state would
        # be reconciled after the newer one was acted on.
        self._ledger_projected_sequences[key] = snapshot.persisted_sequence
        ledger_data = snapshot.data

        attestations = await self._read_ledger_row_attestations(report)
        if attestations is None:
            return report
        try:
            plan = ledger_assertions.build_proposal_plan(
                ledger_data,
                tenant_id=binding.tenant_id,
                attestations=attestations,
            )
        except Exception as error:  # noqa: BLE001 - never fail a persisted write
            logger.warning("strategy ledger assertion mapping unavailable: %s", error)
            report.skipped_reason = "mapping_unavailable"
            return report

        report.unmappable = plan.unmappable
        report.skipped = plan.skipped
        report.refused_sections = dict(plan.refused_sections)

        current = await self._read_ledger_assertions(plan, report)
        if current is None:
            return report

        # Seeded with the rows that are present but unassertable, so
        # reconciliation leaves them alone. "The row is gone" and "the row is
        # here but currently says nothing" are different facts.
        keep: set[str] = set(plan.protected)
        for proposal in plan.proposals:
            keep.add(proposal.assertion_id)
            await self._apply_ledger_proposal(
                proposal, current.get(proposal.assertion_id), binding, report
            )

        # Reconcile: an assertion whose row is gone, or retired in place, stops
        # being held. Scoped to this adapter's own predicates, its own
        # provenance grammar, and sections whose canonical state is unambiguous.
        for assertion_id, held in current.items():
            if assertion_id in keep:
                continue
            if held.status is not AssertionStatus.ACTIVE:
                continue
            section_key = plan.predicates.get(held.predicate.value)
            if section_key is None or section_key in plan.refused_sections:
                continue
            await self._retract_ledger_assertion(held, report)
        return report

    async def _read_ledger_row_attestations(self, report):
        """The agent's database record of each ledger row's sessions (#3990).

        Returns ``None`` when it cannot be read, and the pass writes nothing.
        A source is immutable once written, so a row projected without its
        attestation would stay marked unattested even after a read that
        succeeds; the next pass projects it instead.
        """
        from kestrel_sovereign.storage.ledger_row_attestations import (
            row_attestations,
        )

        try:
            return await row_attestations(self._storage.db, agent_id=self.agent_id)
        except Exception as error:  # noqa: BLE001
            if is_execution_control_error(error):
                raise
            logger.warning("strategy ledger row attestations unreadable: %s", error)
            report.skipped_reason = "row_attestations_unreadable"
            return None

    async def attest_strategy_ledger_row(
        self,
        *,
        section_key: str,
        content_digest: str,
        session_id: Optional[str],
    ) -> None:
        """Attest, where the agent cannot write, a ledger row's content and session.

        The strategy-ledger tool calls this before the row reaches
        ``STRATEGY_LEDGER.yaml``, with the session the turn's rows are filed
        under (``None`` for a turn with no session) and the row's content
        digest. The file is in the agent's own data directory, so a row's
        source names only the sessions attested for its content (#3990).

        Append-only: nothing attested is replaced or removed, and an
        attestation for content that never reached the file matches nothing.
        Written in every privacy mode, as the ledger file is. The record holds
        a digest and a session key, never row text, and a row recorded while
        semantic writes are denied is projected once they are allowed again.
        """
        from kestrel_sovereign.storage.ledger_row_attestations import attest_row

        await attest_row(
            self._storage.db,
            agent_id=self.agent_id,
            section=section_key,
            content_digest=content_digest,
            session_id=session_id,
        )

    async def _read_ledger_assertions(self, plan, report):
        """Every current assertion on this adapter's predicates, paged in full.

        Returns ``None`` when the read failed, which is deliberately different
        from an empty mapping: "no assertions" authorizes writes and
        retractions, "could not read" authorizes neither.

        Terminal statuses are read too. Filtering to active would make a
        retracted row indistinguishable from one never written, and the
        difference is load-bearing — the store replays the original accepted
        receipt for a repeated operation, so writing over a retraction reports
        success while nothing becomes active.
        """
        from kestrel_sovereign.features.strategic_memory import ledger_assertions
        from kestrel_sovereign.knowledge import AssertionQuery

        statuses = ledger_assertions.statuses_for_current_read()
        page_size = ledger_assertions.READ_PAGE_SIZE
        current: dict = {}
        for predicate_value in sorted(plan.predicates):
            cursor = None
            while True:
                try:
                    page = await self.query_assertions(
                        AssertionQuery(
                            subject=plan.subject,
                            predicate=IRI(predicate_value),
                            statuses=statuses,
                            limit=page_size,
                            cursor=cursor,
                        )
                    )
                except Exception as error:  # noqa: BLE001
                    if is_execution_control_error(error):
                        raise
                    logger.warning(
                        "strategy ledger assertion read failed: %s", error
                    )
                    report.skipped_reason = "assertion_read_failed"
                    return None
                for assertion in page:
                    current[assertion.assertion_id] = assertion
                if len(page) < page_size:
                    break
                # The store pages on ``revision_id ASC`` with a strict ``>``
                # cursor, so the last row of a full page is the next cursor.
                cursor = page[-1].revision_id
        return current

    async def _apply_ledger_proposal(self, proposal, held, binding, report):
        """Write, revise, or decline one row's assertion."""
        from kestrel_sovereign.features.strategic_memory import ledger_assertions
        from kestrel_sovereign.knowledge import (
            AssertionStatus,
            AssertionValidationError,
        )

        if held is None:
            action = ledger_assertions.ACTION_WRITE
            predecessor = None
        else:
            # Cheap unchanged-check FIRST, and only on the branch that mutates
            # nothing. ``revision_id`` carries the content digest in a parseable
            # position exactly so a steady-state pass costs one paged query
            # rather than a provenance read per row — and reindex runs after
            # every ledger mutation, so on a production-shaped ledger (358
            # patterns) the read-per-row was 358 extra awaits each time.
            #
            # Safe because this branch can only decline to act: every branch
            # below that actually writes still proves ownership from
            # provenance, so P1 "markers are not ownership" holds regardless.
            #
            # Stated plainly rather than implied: an assertion that reproduces
            # our markers AND our revision grammar AND the row's exact content
            # digest is counted ``unchanged`` here without a provenance read,
            # so a foreign writer who managed all three is reported as
            # unchanged rather than foreign. It is still never superseded or
            # retracted. Distinguishing it would cost the per-row read this
            # branch exists to avoid, and by construction it asserts
            # byte-identical content to what we would have written; only its
            # lineage differs. A competing writer with anything to say will
            # differ in content and is reported foreign below.
            if (
                held.status is AssertionStatus.ACTIVE
                and ledger_assertions.declares_adapter_markers(
                    held, proposal.ontology
                )
                and ledger_assertions.content_digest_of(held)
                == proposal.content_digest
            ):
                report.unchanged += 1
                return
            if not await self._ledger_assertion_is_ours(held, proposal):
                report.foreign += 1
                return
            if held.status is not AssertionStatus.ACTIVE:
                # Terminal for this adapter: the canonical store offers
                # restoration only to the save_fact shell and reactivation only
                # to inferred assertions. Calling put_assertion here would
                # replay the original receipt and report a success that left
                # the assertion terminal.
                report.blocked_terminal += 1
                return
            # Reaching here means the cheap check above already established the
            # content differs; re-deciding it would be a second copy of one
            # rule, and a second copy is a rule that eventually disagrees with
            # itself.
            action = ledger_assertions.ACTION_REVISE
            predecessor = held.revision_id

        transition = ledger_assertions.transition_digest(
            content_digest=proposal.content_digest,
            predecessor_revision_id=predecessor,
            action=action,
        )
        try:
            source = ledger_assertions.build_source(
                proposal,
                transition=transition,
                owning_agent_id=binding.owning_agent_id,
            )
        except AssertionValidationError as error:
            # The row's provenance cannot be built, notably because an
            # attested session cannot be named in a locator. Writing the row
            # without that session would escape an exclusion of it, so this
            # row fails and the rest of the pass goes on.
            logger.warning(
                "strategy ledger row %s cannot name its provenance: %s",
                proposal.row_id,
                error,
            )
            report.failed += 1
            return
        assertion = ledger_assertions.build_assertion(
            binding=binding,
            proposal=proposal,
            source=source,
            transition=transition,
            supersedes_revision_id=predecessor,
        )
        operation_id = ledger_assertions.operation_id(
            action=action, transition=transition
        )
        try:
            if action == ledger_assertions.ACTION_WRITE:
                result = await self.put_assertion(
                    assertion,
                    source_occurrences=(source,),
                    operation_id=operation_id,
                )
            else:
                result = await self.supersede_assertion(
                    predecessor,
                    assertion,
                    source_occurrences=(source,),
                    operation_id=operation_id,
                )
        except Exception as error:  # noqa: BLE001 - the YAML write already landed
            if is_execution_control_error(error):
                raise
            logger.warning(
                "strategy ledger assertion %s failed: %s", action, error
            )
            report.failed += 1
            return
        if not getattr(result, "accepted", False):
            report.failed += 1
            return
        if action == ledger_assertions.ACTION_WRITE:
            report.projected += 1
        else:
            report.revised += 1

    async def _retract_ledger_assertion(self, held, report):
        """Retract one adapter assertion whose canonical row no longer holds."""
        from kestrel_sovereign.features.strategic_memory import ledger_assertions

        if not await self._ledger_assertion_is_ours(held):
            report.foreign += 1
            return
        content_digest = ledger_assertions.content_digest_of(held) or ""
        transition = ledger_assertions.transition_digest(
            content_digest=content_digest,
            predecessor_revision_id=held.revision_id,
            action=ledger_assertions.ACTION_RETRACT,
        )
        try:
            await self.retract_assertion(
                held.assertion_id,
                held.revision_id,
                operation_id=ledger_assertions.operation_id(
                    action=ledger_assertions.ACTION_RETRACT,
                    transition=transition,
                ),
            )
        except Exception as error:  # noqa: BLE001
            if is_execution_control_error(error):
                raise
            logger.warning("strategy ledger assertion retraction failed: %s", error)
            report.failed += 1
            return
        report.retracted += 1

    async def _ledger_assertion_is_ours(self, held, proposal=None) -> bool:
        """Whether this adapter may change ``held``.

        Marker fields are necessary and never sufficient: any canonical writer
        can set ``confidence_method`` and ``confidence_basis``, so ownership is
        settled by the bounded provenance grammar the adapter actually wrote.
        An assertion that merely claims our markers is reported foreign and left
        exactly as it is.
        """
        from kestrel_sovereign.features.strategic_memory import ledger_assertions

        ontology_ref = proposal.ontology if proposal is not None else None
        if ontology_ref is None:
            try:
                ontology_ref = ledger_assertions.ontology()
            except Exception as control_error:  # noqa: BLE001
                if is_execution_control_error(control_error):
                    raise
                return False
        if not ledger_assertions.declares_adapter_markers(held, ontology_ref):
            return False
        # Revision-scoped, deliberately. ``list_assertion_sources`` joins
        # ``semantic_assertion_revisions`` across the WHOLE assertion, so a
        # source occurrence this adapter wrote for a superseded revision still
        # answers for the current one: a foreign writer that revises one of our
        # assertions, keeping the marker fields, would be judged ours and
        # retracted -- terminally -- when its ledger row goes away. Ownership
        # has to be asked of the revision actually held.
        try:
            sources = await self.list_assertion_revision_sources(held.revision_id)
        except Exception as error:  # noqa: BLE001
            if is_execution_control_error(error):
                raise
            logger.warning(
                "strategy ledger assertion provenance read failed: %s", error
            )
            return False
        return ledger_assertions.has_adapter_provenance(sources)

    async def save_explicit_fact(
        self,
        *,
        subject: str,
        predicate: str,
        value: str,
        confidence: float,
        confidence_requested: float | None = None,
        invocation_id: object = None,
        session_id: str | None = None,
    ):
        """Run explicit teaching through this wrapper's captured authority.

        ``session_id`` is the calling turn's session, read through the turn
        lifecycle and never from tool arguments; the fact's source names the
        session that turn's rows are filed under.
        """
        return await self.__save_explicit_fact(
            subject=subject,
            predicate=predicate,
            value=value,
            confidence=confidence,
            confidence_requested=confidence_requested,
            invocation_id=invocation_id,
            session_id=session_id,
        )

    async def forget_explicit_fact(
        self,
        *,
        subject: str,
        predicate: str,
        invocation_id: object = None,
    ):
        """Run explicit-fact deletion through the same privacy boundary."""
        return await self.__forget_explicit_fact(
            subject=subject,
            predicate=predicate,
            invocation_id=invocation_id,
        )

    @staticmethod
    def _require_kite_release_operation(operation_id: str, *, prefix: str) -> None:
        """Accept only one server-derived, nonce-bound Kite operation name."""
        import os
        import re

        if os.environ.get("KESTREL_KITE_RELEASE_EVIDENCE", "").strip().lower() not in {
            "1", "true", "yes", "on",
        }:
            raise PrivacyViolationError("Kite release evidence is unavailable")
        if not isinstance(operation_id, str) or not re.fullmatch(
            rf"{re.escape(prefix)}[0-9a-f]{{64}}", operation_id
        ):
            raise PrivacyViolationError("Kite release evidence operation is invalid")

    async def semantic_release_kite_diagnostics(self, *, operation_id: str) -> dict[str, object]:
        """Return fixed, content-free diagnostics from real semantic owners.

        The endpoint owns the operation identity and exposes only the returned
        aggregate.  This is deliberately not a general diagnostic query: it
        cannot select a tenant, source, assertion, migration, or capability.
        """
        self._require_kite_release_operation(
            operation_id, prefix="kite-diagnostics-"
        )
        self._assert_semantic_assertion_read_allowed("Kite release diagnostics")
        from kestrel_sovereign.features.memory_agency.semantic_facts import (
            _is_adapter_source,
            map_legacy_fact,
        )
        from kestrel_sovereign.knowledge import AssertionQuery

        binding = self._storage.semantic_assertion_binding()
        mapping = map_legacy_fact(
            "user",
            "preferred_deploy_region",
            "kite-release-diagnostic",
            tenant_id=binding.tenant_id,
        )
        assertions = await self.query_assertions(
            AssertionQuery(subject=mapping.subject, predicate=mapping.predicate, limit=10)
        )
        provenance_count = 0
        for assertion in assertions:
            sources = await self.list_assertion_sources(assertion.assertion_id)
            provenance_count += sum(1 for source in sources if _is_adapter_source(source))
        migration = await self._storage.legacy_graph_fact_migration().compatibility_metrics()
        migration_count = migration.get("canonical_recorded")
        if type(migration_count) is not int or migration_count < 0:
            raise RuntimeError("Kite migration diagnostics did not return a bounded count")
        capabilities = self._storage.semantic_capabilities
        return {
            "capability_mode": capabilities.mode,
            "active_capability_pins": [
                f"{key}={value}"
                for key, value in sorted(capabilities.capability_versions().items())
            ],
            "canonical_migration_count": migration_count,
            "explicit_fact_provenance_present_count": provenance_count,
        }

    async def semantic_release_kite_invalid_import_quarantine(
        self, *, operation_id: str
    ) -> dict[str, int]:
        """Drive one fixed invalid imported candidate through the real validator.

        A server-owned one-triple budget makes the complete candidate graph
        nonconformant/incomplete before canonical admission.  The production
        imported-source policy persists a tenant-private quarantine report and
        deliberately retains neither canonical assertion nor its identity.
        """
        self._require_kite_release_operation(
            operation_id, prefix="kite-import-quarantine-"
        )
        self._assert_semantic_assertion_write_allowed("Kite invalid import quarantine")
        import hashlib

        from kestrel_sovereign.features.memory_agency.semantic_facts import (
            map_legacy_fact,
        )
        from kestrel_sovereign.knowledge import (
            XSD_STRING,
            Assertion,
            DirectLineage,
            EpistemicState,
            SourceOccurrence,
        )
        from kestrel_sovereign.knowledge.assertion import Literal
        from kestrel_sovereign.knowledge.shacl_validation import (
            ShaclValidationLimits,
            ValidationSource,
            ValidationWriteAction,
        )

        binding = self._storage.semantic_assertion_binding()
        mapping = map_legacy_fact(
            "user",
            "preferred_deploy_region",
            "kite-release-invalid-import",
            tenant_id=binding.tenant_id,
        )
        digest = hashlib.sha256(operation_id.encode("ascii")).hexdigest()
        source_id = f"source:kite-release-invalid-import:{digest}"
        candidate = Assertion(
            tenant_id=binding.tenant_id,
            owning_agent_id=binding.owning_agent_id,
            subject=mapping.subject,
            predicate=mapping.predicate,
            object=Literal("kite-release-invalid-import", XSD_STRING),
            revision_id=f"kite-import-{digest[:24]}",
            confidence="1.0",
            confidence_method="kite-release-import-probe",
            confidence_basis="server-owned-fixed-candidate",
            epistemic_state=EpistemicState.REPORTED,
            asserted_at="2026-07-31T00:00:00Z",
            ontology_version=mapping.ontology,
            lineage=DirectLineage((source_id,)),
            privacy_classification=binding.privacy_classification,
            release_policy_reference=binding.release_policy_reference,
            visibility=binding.visibility,
        )
        source = SourceOccurrence(
            source_occurrence_id=source_id,
            source_kind="kite_release_import_probe",
            locator="internal:kite-release-invalid-import",
            received_at="2026-07-31T00:00:00Z",
            content_digest=f"sha256:{digest}",
            actor=binding.owning_agent_id,
            selector="fixed-server-probe",
        )
        result = await self.semantic_validation_service().put_assertion(
            candidate,
            source_occurrences=(source,),
            source=ValidationSource.IMPORTED,
            limits=ShaclValidationLimits(max_graph_triples=1),
            operation_id=operation_id,
            run_id=f"kite-import-{digest[:24]}",
        )
        if (
            result.accepted
            or result.report.source is not ValidationSource.IMPORTED
            or result.report.action is not ValidationWriteAction.QUARANTINE
            or result.report.assertion_ids
            or await self.get_assertion(candidate.assertion_id) is not None
        ):
            raise RuntimeError("Kite invalid import did not stay in the quarantine boundary")
        return {"invalid_import_quarantine_count": 1}

    async def semantic_release_erasure_drill(
        self, *, capability: object,
    ) -> dict[str, dict[str, int]]:
        """Run the fixed, isolated Kite physical-erasure drill.

        This is intentionally not a public storage primitive: its only caller
        is the loopback Kite evidence endpoint after bootstrap authentication,
        test-instance checks, durable exact-nonce consumption, and Ed25519
        response signing. The endpoint exchanges that nonce receipt for an
        opaque capability bound to this operation and correlation; this method
        consumes it before touching storage. The server owns the
        assertion/revision lineage, local vector profile, consumer key, policy,
        capability pins, checkpoints, deletion callback, and content-free
        final aggregate.
        """
        import os
        from dataclasses import replace
        from datetime import UTC, datetime, timedelta
        from uuid import uuid4

        from cryptography.hazmat.primitives import serialization
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

        from kestrel_sovereign.knowledge import (
            IRI,
            XSD_STRING,
            Assertion,
            DerivedLineage,
            EpistemicState,
            GovernedArtifactConsumerAuthentication,
            GovernedArtifactDeletionOwner,
            GovernedArtifactDeletionProof,
            GovernedCorpusPolicy,
            Literal,
        )
        from kestrel_sovereign.knowledge.kite_erasure_authority import (
            ERASURE_CORE_SNAPSHOT_OPERATION,
            KiteErasureDrillAuthorityError,
            _consume_kite_erasure_drill_capability,
        )
        from kestrel_sovereign.storage.semantic_vector_projection import (
            SemanticVectorProjectionError,
        )

        if os.environ.get("KESTREL_KITE_RELEASE_EVIDENCE", "").strip().lower() not in {"1", "true", "yes", "on"}:
            raise PrivacyViolationError("Kite semantic release drill is unavailable")
        try:
            authority = _consume_kite_erasure_drill_capability(
                capability, expected_operation=ERASURE_CORE_SNAPSHOT_OPERATION,
            )
        except KiteErasureDrillAuthorityError as error:
            raise PrivacyViolationError(
                "Kite semantic release drill requires its endpoint-issued one-shot authority"
            ) from error
        self._assert_semantic_assertion_write_allowed("kite_release_erasure_drill")
        raw = self._storage
        operation_id = authority.operation_id
        correlation = authority.correlation
        fact = await self.save_explicit_fact(
            subject="user",
            predicate="preferred_deploy_region",
            value=f"kite-evidence-{correlation[:24]}",
            confidence=1.0,
            invocation_id=f"{operation_id}:assertion",
        )
        if not fact.saved or not isinstance(fact.assertion_id, str) or not isinstance(fact.revision_id, str):
            raise RuntimeError("Kite erasure drill did not create a governed assertion")
        assertion = await raw.get_assertion(fact.assertion_id)
        if assertion is None or assertion.revision_id != fact.revision_id:
            raise RuntimeError("Kite erasure drill lost its exact canonical revision")
        sources = await raw.list_assertion_revision_sources(fact.revision_id)
        if not sources:
            raise RuntimeError("Kite erasure drill requires exact source lineage")
        derived = Assertion(
            tenant_id=assertion.tenant_id,
            owning_agent_id=assertion.owning_agent_id,
            subject=assertion.subject,
            predicate=IRI("https://kestrel.ai/vocab/kiteReleaseDerived"),
            object=Literal("true", XSD_STRING),
            revision_id=str(uuid4()),
            confidence="1",
            confidence_method="kite-release-erasure-rule",
            confidence_basis=assertion.confidence_basis,
            epistemic_state=EpistemicState.INFERRED,
            asserted_at=assertion.asserted_at,
            ontology_version=assertion.ontology_version,
            lineage=DerivedLineage(
                rule_id="kite-release-erasure-v1",
                engine_version="1",
                profile_version="1",
                input_revision_ids=(fact.revision_id,),
                input_digest=f"sha256:{correlation}",
                run_id=correlation,
                generated_at=assertion.asserted_at,
            ),
            privacy_classification=assertion.privacy_classification,
            release_policy_reference=assertion.release_policy_reference,
        )
        await raw.put_assertion(derived)
        capabilities = await raw.semantic_maintenance_capability_versions(None)
        policy = GovernedCorpusPolicy(
            policy_id="kite-release-erasure-v1",
            policy_version="1",
            accepted_epistemic_states=(assertion.epistemic_state,),
            accepted_visibility=(assertion.visibility,),
            accepted_privacy_classifications=(assertion.privacy_classification,),
            accepted_consent_references=(assertion.release_policy_reference,),
            accepted_grounding_classes=(assertion.confidence_basis,),
            accepted_source_kinds=tuple(sorted({source.source_kind for source in sources})),
            accepted_ontology_pins=(assertion.ontology_version,),
            accepted_semantic_capability_versions=tuple(sorted(capabilities.items())),
        )
        private_key = Ed25519PrivateKey.generate()
        consumer_id = "kite-release-verifier"
        consumer_key_id = "kite-release-verifier-v1"
        public_key = private_key.public_key().public_bytes(
            serialization.Encoding.Raw, serialization.PublicFormat.Raw,
        ).hex()
        consumer = {
            "consumer_id": consumer_id,
            "consumer_key_id": consumer_key_id,
            "consumer_public_key": public_key,
            "retention_seconds": 300.0,
        }
        export_id, corpus_id, future_id = (str(uuid4()) for _ in range(3))
        projection = raw._kite_release_vector_projection()
        checkpoint = await projection.sync()
        vector_before = await projection.erasure_observation()
        if vector_before.candidate_count < 1 or vector_before.generation != checkpoint.generation:
            raise RuntimeError("Kite erasure drill did not project its exact current revision")
        export_checkpoint, exported = await raw.export_assertion_snapshot(artifact_id=export_id, **consumer)
        if export_checkpoint.generation != checkpoint.generation or fact.revision_id not in {
            item.revision_id for item in exported
        }:
            raise RuntimeError("Kite export artifact lacks the drill revision lineage")
        maintenance = await raw.run_semantic_maintenance(None)
        if getattr(getattr(maintenance, "status", None), "value", None) not in {"complete", "no_op"}:
            raise RuntimeError("Kite corpus drill did not reach a durable maintenance checkpoint")
        corpus = await raw.governed_assertion_corpus_snapshot(
            policy=policy, inference_profile=None, artifact_id=corpus_id, **consumer,
        )
        if tuple(example.assertion.revision_id for example in corpus.examples) != (fact.revision_id,):
            raise RuntimeError("Kite corpus artifact lacks the drill revision lineage")
        erased = await raw.erase_assertion(fact.assertion_id, operation_id=f"{operation_id}:physical-erase")
        if (
            fact.assertion_id not in erased.erased_assertion_ids
            or fact.revision_id not in erased.erased_revision_ids
            or derived.revision_id not in erased.erased_revision_ids
        ):
            raise RuntimeError("Kite erasure drill did not physically erase its exact lineage")
        if await raw.get_assertion(fact.assertion_id) is not None:
            raise RuntimeError("Kite physical erasure left its canonical assertion active")
        try:
            await projection.recall((1.0, 1.0, 1.0, 1.0))
        except SemanticVectorProjectionError as error:
            if "checkpoint_stale" not in str(error):
                raise
        else:
            raise RuntimeError("Kite vector projection remained eligible after physical erase")
        await projection.sync()
        vector_after = await projection.erasure_observation()
        if vector_after.candidate_count != 0:
            raise RuntimeError("Kite vector rebuild retained the erased target")
        maintenance = await raw.run_semantic_maintenance(None)
        if getattr(getattr(maintenance, "status", None), "value", None) not in {"complete", "no_op"}:
            raise RuntimeError("Kite future corpus drill did not reach a durable maintenance checkpoint")
        delta = await raw.governed_assertion_corpus_changes_since(
            corpus, policy=policy, inference_profile=None, artifact_id=future_id, **consumer,
        )
        # Physical erasure deliberately emits an opaque tombstone: exposing
        # the just-erased assertion/revision in a later corpus artifact would
        # recreate the very data the drill removed.  Exact lineage was bound
        # before deletion in the registered export/current corpus artifacts;
        # this future corpus surface proves its non-resurrection counterpart.
        if not delta.tombstones or any(
            tombstone.assertion_id is not None or tombstone.revision_id is not None
            for tombstone in delta.tombstones
        ):
            raise RuntimeError("Kite future corpus artifact did not preserve opaque physical-erasure tombstones")
        raw._artifact_clock = lambda: datetime.now(UTC) + timedelta(minutes=10)
        raw._assertion_store()._artifact_clock = raw._artifact_clock
        await raw.sweep_expired_governed_semantic_artifacts(limit=10)

        async def delete_artifact(lease):
            proof = GovernedArtifactDeletionProof(datetime.now(UTC).isoformat(), "0" * 128)
            return replace(proof, signature=private_key.sign(proof.signable_bytes(lease)).hex())

        owner = GovernedArtifactDeletionOwner(consumer_id, consumer_key_id, delete_artifact)
        for _ in range(3):
            authentication = GovernedArtifactConsumerAuthentication(
                consumer_id, consumer_key_id, str(uuid4()),
                datetime.now(UTC).isoformat(), "0" * 128,
            )
            authentication = replace(
                authentication,
                signature=private_key.sign(
                    authentication.signable_bytes(raw._assertion_store().tenant_id)
                ).hex(),
            )
            if await raw.process_governed_semantic_artifact_revocation(authentication, owner) is None:
                raise RuntimeError("Kite artifact revocation did not issue a signed deletion ACK")
        artifacts = await raw.governed_semantic_artifact_erasure_observation(
            expected_generation=erased.generation,
        )
        if (
            artifacts.export_snapshots != 0 or artifacts.governed_corpus != 0
            or artifacts.future_corpus != 0 or artifacts.pending_revocations != 0
            or artifacts.completed_revocations < 3
        ):
            raise RuntimeError("Kite artifact erasure did not reach the signed terminal state")
        return {
            "active_assertions": {"erased_count": 2, "remaining_count": 0},
            "derivations": {"erased_count": 1, "remaining_count": 0},
            "vector_index": {"erased_count": 1, "remaining_count": 0},
            "recall_candidates": {"erased_count": 1, "remaining_count": 0},
            "export_snapshots": {"erased_count": 1, "remaining_count": 0},
            "governed_corpus": {"erased_count": 1, "remaining_count": 0},
            "future_corpus": {"erased_count": 1, "remaining_count": 0},
            "projection_candidates": {"erased_count": 1, "remaining_count": 0},
        }

    async def put_assertion(self, assertion, *, source_occurrences=(), operation_id=None):
        """Govern normal assertion ingestion through the SHACL write boundary.

        ``AsyncStorage.put_assertion`` is governed too.  Private raw mutation
        capabilities exist only for tightly controlled migrations, so an
        agent-facing privacy storage cannot forward ordinary ingestion around
        its required validation report.
        """
        return await self.put_validated_assertion(
            assertion,
            source_occurrences=source_occurrences,
            operation_id=operation_id,
        )

    async def put_validated_assertion(
        self,
        assertion,
        *,
        source_occurrences=(),
        **validation_options,
    ):
        """Validate and persist an assertion through the privacy-governed path."""
        self._assert_semantic_assertion_write_allowed("put_validated_assertion")
        return await self._storage.put_validated_assertion(
            assertion,
            source_occurrences=source_occurrences,
            **validation_options,
        )

    def semantic_validation_service(self):
        """Return a privacy-governed facade for SHACL validation and reports."""
        return _PrivacyGoverningSemanticValidationService(self)

    async def supersede_assertion(
        self,
        expected_predecessor_revision_id,
        replacement,
        *,
        source_occurrences=(),
        **validation_options,
    ):
        """Govern replacements through full tentative-state SHACL validation."""
        self._assert_semantic_assertion_write_allowed("supersede_assertion")
        return await self._storage.supersede_validated_assertion(
            expected_predecessor_revision_id,
            replacement,
            source_occurrences=source_occurrences,
            **validation_options,
        )

    async def append_assertion_source(
        self,
        expected_predecessor_revision_id,
        replacement,
        *,
        source_occurrences=(),
        **validation_options,
    ):
        """Append direct provenance through the privacy-governed writer."""
        self._assert_semantic_assertion_write_allowed("append_assertion_source")
        return await self._storage.append_assertion_source(
            expected_predecessor_revision_id,
            replacement,
            source_occurrences=source_occurrences,
            **validation_options,
        )

    async def _restore_explicit_fact_assertion(
        self,
        expected_terminal_revision_id,
        replacement,
        *,
        source_occurrences=(),
        **validation_options,
    ):
        """Restore a direct terminal shell through the governed writer."""
        self._assert_semantic_assertion_write_allowed(
            "restore_explicit_fact_assertion"
        )
        return await self._storage._restore_explicit_fact_assertion(
            expected_terminal_revision_id,
            replacement,
            source_occurrences=source_occurrences,
            **validation_options,
        )

    async def retract_assertion(self, assertion_id, expected_revision_id, *, operation_id=None):
        # The result contains the retracted assertion and every dependent.
        # Volatile sessions have no local semantic store, so returning that
        # durable content would pierce their read boundary.
        self._assert_semantic_assertion_read_allowed("retractions")
        return await self._storage.retract_assertion(
            assertion_id,
            expected_revision_id,
            operation_id=operation_id,
        )

    async def delete_assertion(
        self,
        assertion_id,
        expected_revision_id,
        *,
        operation_id=None,
    ):
        # A deletion result likewise includes durable dependent content.
        self._assert_semantic_assertion_read_allowed("deletions")
        return await self._storage.delete_assertion(
            assertion_id,
            expected_revision_id,
            operation_id=operation_id,
        )

    async def _delete_explicit_fact_assertion(
        self,
        assertion_id,
        expected_revision_id,
        *,
        operation_id,
        explicit_fact_selector,
    ):
        """Delete one adapter fact through its selector-bound lifecycle."""
        self._assert_semantic_assertion_read_allowed("explicit fact deletion")
        return await self._storage._delete_explicit_fact_assertion(
            assertion_id,
            expected_revision_id,
            operation_id=operation_id,
            explicit_fact_selector=explicit_fact_selector,
        )

    async def invalidate_assertion_eligibility(self, assertion_id, expected_revision_id, *, operation_id=None):
        # The result names inferred dependents, so volatile modes must not use
        # this durable lifecycle surface to observe semantic history.
        self._assert_semantic_assertion_read_allowed("validation invalidation")
        return await self._storage.invalidate_assertion_eligibility(
            assertion_id,
            expected_revision_id,
            operation_id=operation_id,
        )

    async def erase_assertion(self, assertion_id, *, operation_id=None):
        # Physical erasure is never blocked by a privacy mode, a pin, or a
        # derived reference.  The canonical store computes the full transitive
        # closure under its tenant lock and invokes its bound derivative
        # companion before canonical identities can be erased.
        return await self._storage.erase_assertion(
            assertion_id,
            operation_id=operation_id,
        )

    async def consume_governed_semantic_artifact(
        self, artifact_id, *, expected_generation: int,
    ):
        self._assert_semantic_assertion_read_allowed("governed artifact consumption")
        return await self._storage.consume_governed_semantic_artifact(
            artifact_id, expected_generation=expected_generation
        )

    async def claim_governed_semantic_artifact_revocation(
        self, authentication, *, lease_seconds: float = 60.0,
    ):
        # Privacy modes never block cleanup of bytes written in an earlier
        # durable mode. Consumer authentication remains mandatory in storage.
        return await self._storage.claim_governed_semantic_artifact_revocation(
            authentication, lease_seconds=lease_seconds
        )

    async def acknowledge_governed_semantic_artifact_revocation(
        self, lease, proof,
    ):
        return await self._storage.acknowledge_governed_semantic_artifact_revocation(
            lease, proof
        )

    async def process_governed_semantic_artifact_revocation(
        self, authentication, owner, *, lease_seconds: float = 60.0,
    ):
        return await self._storage.process_governed_semantic_artifact_revocation(
            authentication, owner, lease_seconds=lease_seconds
        )

    async def sweep_expired_governed_semantic_artifacts(self, *, limit: int = 100):
        # Retention cleanup is always permitted; it can only remove active
        # controlled artifacts and create authenticated deletion work.
        return await self._storage.sweep_expired_governed_semantic_artifacts(
            limit=limit
        )

    async def governed_semantic_artifact_erasure_observation(
        self, *, expected_generation: int,
    ):
        self._assert_semantic_assertion_read_allowed("governed artifact observations")
        return await self._storage.governed_semantic_artifact_erasure_observation(
            expected_generation=expected_generation
        )

    def _assert_semantic_assertion_read_allowed(self, operation: str) -> None:
        """Keep volatile sessions from observing durable semantic knowledge.

        Canonical assertions have no session-local implementation.  Returning
        durable rows in EPHEMERAL or ISOLATED mode would silently cross the
        privacy boundary, so each explicit read surface fails closed until an
        approved session-local assertion store exists.
        """
        if (
            not self._policy.allow_persistent_read
            or self._privacy_config.is_ephemeral()
            or self._policy.use_session_storage
        ):
            raise PrivacyViolationError(
                f"Canonical assertion {operation} is disabled in volatile privacy modes"
            )

    async def get_assertion(self, assertion_id, *, include_inactive=False):
        self._assert_semantic_assertion_read_allowed("reads")
        return await self._storage.get_assertion(assertion_id, include_inactive=include_inactive)

    async def get_assertion_revision(self, revision_id):
        self._assert_semantic_assertion_read_allowed("revision reads")
        return await self._storage.get_assertion_revision(revision_id)

    async def query_assertions(self, query=None):
        self._assert_semantic_assertion_read_allowed("queries")
        return await self._storage.query_assertions(query)

    async def list_assertion_revisions(self, assertion_id):
        self._assert_semantic_assertion_read_allowed("revision listing")
        return await self._storage.list_assertion_revisions(assertion_id)

    async def list_assertion_sources(self, assertion_id):
        self._assert_semantic_assertion_read_allowed("provenance reads")
        return await self._storage.list_assertion_sources(assertion_id)

    async def list_assertion_revision_sources(self, revision_id):
        self._assert_semantic_assertion_read_allowed("provenance reads")
        return await self._storage.list_assertion_revision_sources(revision_id)

    async def list_assertion_revision_sources_batch(self, revision_ids):
        self._assert_semantic_assertion_read_allowed("provenance reads")
        return await self._storage.list_assertion_revision_sources_batch(revision_ids)

    async def assertion_session_attestations(self, revisions):
        self._assert_semantic_assertion_read_allowed("provenance reads")
        return await self._storage.assertion_session_attestations(revisions)

    async def get_source_occurrence(self, source_occurrence_id):
        self._assert_semantic_assertion_read_allowed("provenance reads")
        return await self._storage.get_source_occurrence(source_occurrence_id)

    async def get_derivation_inputs(self, revision_id):
        self._assert_semantic_assertion_read_allowed("derivation traversal")
        return await self._storage.get_derivation_inputs(revision_id)

    async def reactivate_inferred_assertion(self, assertion, *, operation_id=None):
        self._assert_semantic_assertion_write_allowed("reactivate_inferred_assertion")
        return await self._storage.reactivate_inferred_assertion(
            assertion, operation_id=operation_id,
        )

    def _assert_semantic_assertion_incremental_read_allowed(self, operation: str) -> None:
        """Prevent volatile modes from observing durable semantic progress."""
        self._assert_semantic_assertion_read_allowed(operation)

    async def assertion_checkpoint(self):
        self._assert_semantic_assertion_incremental_read_allowed("checkpoint")
        return await self._storage.assertion_checkpoint()

    async def assertion_event_checkpoint(self):
        self._assert_semantic_assertion_incremental_read_allowed("event checkpoint")
        return await self._storage.assertion_event_checkpoint()

    async def assertion_changes_since(self, generation, *, limit=100):
        self._assert_semantic_assertion_incremental_read_allowed("change reads")
        return await self._storage.assertion_changes_since(generation, limit=limit)

    async def assertion_changes_after(self, checkpoint, *, limit=100):
        self._assert_semantic_assertion_incremental_read_allowed("change reads")
        return await self._storage.assertion_changes_after(checkpoint, limit=limit)

    async def assertion_validation_statuses(self, assertions):
        self._assert_semantic_assertion_read_allowed("validation status")
        return await self._storage.assertion_validation_statuses(assertions)

    async def assertion_inference_inputs(self, query=None):
        self._assert_semantic_assertion_read_allowed("inference inputs")
        return await self._storage.assertion_inference_inputs(query)

    async def semantic_recall_candidates(
        self, *, query, candidate_scan_limit, inference_profile, inference_limits=None, maintenance_limits=None,
    ):
        self._assert_semantic_assertion_read_allowed("semantic recall")
        return await self._storage.semantic_recall_candidates(
            query=query, candidate_scan_limit=candidate_scan_limit,
            inference_profile=inference_profile,
            inference_limits=inference_limits,
            maintenance_limits=maintenance_limits,
        )

    def semantic_assertion_vector_projection(self, profile):
        """Return a retained handle whose every operation rechecks privacy."""
        self._assert_semantic_assertion_read_allowed("semantic vector projection")
        self._assert_semantic_assertion_write_allowed("semantic vector projection")
        projection = self._storage.semantic_assertion_vector_projection(profile)
        return _PrivacyGuardedSemanticVectorProjection(self, projection)

    async def hydrate_semantic_recall_candidates(self, assertion_ids, **kwargs):
        self._assert_semantic_assertion_read_allowed("semantic recall provenance")
        return await self._storage.hydrate_semantic_recall_candidates(assertion_ids, **kwargs)

    async def semantic_inference_state(self, profile):
        self._assert_semantic_assertion_read_allowed("inference status")
        return await self._storage.semantic_inference_state(profile)

    async def explain_semantic_inference(self, assertion_id, profile):
        self._assert_semantic_assertion_read_allowed("inference lineage")
        return await self._storage.explain_semantic_inference(assertion_id, profile)

    async def materialize_semantic_inference(self, profile, *, limits=None, full_rebuild: bool = False):
        self._assert_semantic_assertion_write_allowed("semantic inference")
        return await self._storage.materialize_semantic_inference(
            profile, limits=limits, full_rebuild=full_rebuild,
        )

    async def revoke_semantic_inference(self):
        """Honor an explicit disablement through the governed storage facade.

        Revocation reports only aggregate counts and removes durable derived
        knowledge.  It is therefore always allowed: refusing it in a privacy
        transition would leave a previously approved materialization live.
        """
        return await self._storage.revoke_semantic_inference()

    async def run_semantic_maintenance(
        self,
        inference_profile,
        *,
        inference_limits=None,
        maintenance_limits=None,
        semantic_capabilities=None,
        full_rebuild: bool = False,
    ):
        """Keep sleep maintenance behind the same durable privacy boundary."""
        self._assert_semantic_assertion_read_allowed("semantic maintenance")
        self._assert_semantic_assertion_write_allowed("semantic maintenance")
        return await self._storage.run_semantic_maintenance(
            inference_profile,
            inference_limits=inference_limits,
            maintenance_limits=maintenance_limits,
            semantic_capabilities=semantic_capabilities,
            full_rebuild=full_rebuild,
        )

    async def semantic_maintenance_training_readiness(
        self,
        inference_profile,
        *,
        inference_limits=None,
        maintenance_limits=None,
        semantic_capabilities=None,
        allow_prior_verified_snapshot: bool = False,
        expected_checkpoint=None,
    ):
        """Read the training prerequisite without bypassing privacy policy."""
        self._assert_semantic_assertion_read_allowed("semantic maintenance status")
        return await self._storage.semantic_maintenance_training_readiness(
            inference_profile,
            inference_limits=inference_limits,
            maintenance_limits=maintenance_limits,
            semantic_capabilities=semantic_capabilities,
            allow_prior_verified_snapshot=allow_prior_verified_snapshot,
            expected_checkpoint=expected_checkpoint,
        )

    async def semantic_maintenance_capability_versions(
        self,
        inference_profile,
        *,
        inference_limits=None,
        maintenance_limits=None,
        semantic_capabilities=None,
    ):
        self._assert_semantic_assertion_read_allowed("semantic maintenance status")
        return await self._storage.semantic_maintenance_capability_versions(
            inference_profile,
            inference_limits=inference_limits,
            maintenance_limits=maintenance_limits,
            semantic_capabilities=semantic_capabilities,
        )

    def semantic_rdf_capability_report(self):
        """Expose only the runtime's pinned RDF capability report."""
        self._assert_semantic_assertion_read_allowed("semantic RDF runtime status")
        return self._storage.semantic_rdf_capability_report()

    def semantic_sparql12_read_adapter(self, backend, decode_row, **kwargs):
        """Create a governed SPARQL 1.2 adapter from the bound runtime."""
        self._assert_semantic_assertion_read_allowed("semantic SPARQL 1.2 read")
        return self._storage.semantic_sparql12_read_adapter(
            backend, decode_row, **kwargs
        )

    async def governed_assertion_corpus_snapshot(self, **kwargs):
        """Expose the host corpus service through the normal privacy gate."""
        self._acquire_semantic_artifact_producer_lease()
        try:
            self._assert_semantic_assertion_read_allowed("governed learning corpus")
            self._assert_semantic_assertion_write_allowed(
                "governed learning corpus artifact registration"
            )
            return await self._storage.governed_assertion_corpus_snapshot(**kwargs)
        finally:
            self._release_semantic_artifact_producer_lease()

    async def governed_assertion_corpus_changes_since(self, snapshot, **kwargs):
        self._acquire_semantic_artifact_producer_lease()
        try:
            self._assert_semantic_assertion_incremental_read_allowed(
                "governed learning corpus"
            )
            self._assert_semantic_assertion_write_allowed(
                "future corpus artifact registration"
            )
            return await self._storage.governed_assertion_corpus_changes_since(
                snapshot, **kwargs
            )
        finally:
            self._release_semantic_artifact_producer_lease()

    async def repair_semantic_maintenance(
        self,
        inference_profile,
        *,
        inference_limits=None,
        maintenance_limits=None,
        semantic_capabilities=None,
    ):
        self._assert_semantic_assertion_read_allowed("semantic maintenance repair")
        self._assert_semantic_assertion_write_allowed("semantic maintenance repair")
        return await self._storage.repair_semantic_maintenance(
            inference_profile,
            inference_limits=inference_limits,
            maintenance_limits=maintenance_limits,
            semantic_capabilities=semantic_capabilities,
        )

    async def export_assertion_snapshot(self, query=None, **artifact_governance):
        self._acquire_semantic_artifact_producer_lease()
        try:
            self._assert_semantic_assertion_read_allowed("export")
            self._assert_semantic_assertion_write_allowed(
                "export artifact registration"
            )
            return await self._storage.export_assertion_snapshot(
                query, **artifact_governance
            )
        finally:
            self._release_semantic_artifact_producer_lease()

    # === Private Agent Identity Resources (privacy-governed durable writes) ===
    #
    # A private identity resource (the SOUL body most notably) is user-derived
    # identity content: ``create_version`` writes the encrypted body into
    # ``agent_identity_resources`` AND records a durable ``agent_identity_resource``
    # graph node + ``has_private_identity_resource`` edge on the RAW store (bypassing
    # the graph proxy). So in a volatile privacy mode these writes are a real leak
    # and must default-deny — this is the storage-layer backstop; the SOUL callers
    # (``save_soul_md`` / startup seed promotion / rename) also skip at their source
    # so the raise only fires on an un-gated path (#2672 review P1). Reads pass
    # through unchanged.

    def _assert_private_resource_write_allowed(
        self, operation: str, resource_type: Optional[str]
    ) -> None:
        """Fail closed on a durable private identity-resource write while volatile."""
        if not self._graph_writes_governed:
            return
        raise PrivacyViolationError(
            f"Private identity-resource write '{operation}' "
            f"(resource_type={resource_type!r}) blocked: the encrypted resource "
            f"body and its durable graph reference are user-derived identity "
            f"content, default-denied in the current privacy config "
            f"(storage={self._privacy_config.storage}). The SOUL and other private "
            f"resources are not persisted in volatile privacy modes (#2672)."
        )

    async def create_agent_resource_version(self, *args, **kwargs):
        """Create a private identity-resource version, governed by the write policy."""
        resource_type = kwargs.get("resource_type") or (args[0] if args else None)
        self._assert_private_resource_write_allowed(
            "create_agent_resource_version", resource_type
        )
        return await self._storage.create_agent_resource_version(*args, **kwargs)

    async def get_current_agent_resource(self, *args, **kwargs):
        """Read the current private identity resource."""
        return await self._storage.get_current_agent_resource(*args, **kwargs)

    async def get_agent_resource_public_metadata(self, *args, **kwargs):
        """Read public, body-free identity-resource metadata."""
        return await self._storage.get_agent_resource_public_metadata(*args, **kwargs)

    async def require_current_agent_resource_version(self, *args, **kwargs):
        """Check which identity-resource version is current; writes nothing."""
        return await self._storage.require_current_agent_resource_version(
            *args, **kwargs
        )

    async def promote_soul_seed(self, *args, **kwargs):
        """Promote local SOUL.md seed/cache content into canonical storage."""
        self._assert_private_resource_write_allowed(
            "promote_soul_seed", SOUL_MARKDOWN_RESOURCE_TYPE
        )
        return await self._storage.promote_soul_seed(*args, **kwargs)

    # === RAG Storage ===
    
    def _require_document_import_privacy(self) -> None:
        if not self.allows_persistent_writes():
            raise PrivacyViolationError(
                "Document import requires persistent storage, which the current privacy mode forbids."
            )
        # An anonymizing mode promises stored content has PII removed. An import
        # is stored verbatim and indexed as plaintext chunks under its source's
        # provenance, so redacting it would no longer be the attributed document:
        # refuse instead of storing it unredacted.
        if self._policy.require_anonymization:
            raise PrivacyViolationError(
                "Document import stores the document verbatim, which the current privacy mode forbids: "
                "it requires stored content to be anonymized."
            )

    async def import_document(
        self, content: bytes, original_name: str, *, mime_type: str, provenance: dict,
        persistence_gate: DurablePersistenceGate,
    ) -> Tuple[str, int]:
        """Prepare vectors, then store the file and index under the host's gate."""
        self._require_document_import_privacy()
        prepared = await self._storage.prepare_document_import(
            content, check_privacy=self._require_document_import_privacy,
        )
        async with persistence_gate.shared():
            self._require_document_import_privacy()
            self._storage.validate_document_import_profile(prepared)
            content_hash = await self.store_file(
                content,
                original_name,
                metadata={
                    "type": IMPORTED_DOCUMENT_TYPE,
                    "mime_type": mime_type,
                    "provenance": provenance,
                },
            )
            chunks = await self.chunk_document(content_hash, prepared_index=prepared)
            if not chunks:
                raise DocumentIndexingError("No searchable chunks were stored. Retry the import.")
        return content_hash, chunks

    async def chunk_document(
        self, content_hash: str, *, prepared_index: Optional[PreparedDocumentIndex] = None,
    ) -> int:
        """Chunk a document for RAG. Respects privacy mode."""
        await self._check_write_permission("chunk_document")
        if prepared_index is None:
            return await self._storage.chunk_document(content_hash)
        return await self._storage.chunk_document(
            content_hash, prepared_index=prepared_index,
        )
    
    async def search_chunks(
        self, query: str, limit: int = 5, min_score: float = 0.0,
        *, include_provenance: bool = False,
    ) -> List[Dict]:
        """Search document chunks. Read-only, always allowed.

        ``min_score`` (#1404) forwarded to the underlying RAG store.
        """
        return await self._storage.search_chunks(
            query, limit, min_score=min_score, include_provenance=include_provenance,
        )
    
    # === Backup Operations (Privacy-Sensitive) ===
    
    def allows_backups(self) -> bool:
        """Whether the current privacy mode permits a backup of this agent's data.

        ``False`` in EPHEMERAL / ISOLATED / DEIDENTIFIED. :meth:`create_backup_blob`
        enforces it; a sovereignty export reads it again, under the durable
        persistence gate, immediately before its store
        (:func:`guarded_backup_store`, #2875).
        """
        return bool(self._policy.allow_cloud_backup)

    async def create_backup_blob(self, include_db: bool = True) -> bytes:
        """
        Create a backup blob.

        - EPHEMERAL/ISOLATED: Raises PrivacyViolationError
        - Others: Creates backup
        """
        if not self.allows_backups():
            raise PrivacyViolationError(
                f"Backups are disabled in current privacy config (storage={self._privacy_config.storage})"
            )
        return await self._storage.create_backup_blob(include_db)
    
    async def restore_from_backup_blob(self, backup_blob: bytes) -> Dict:
        """Restore from a backup blob."""
        await self._check_write_permission("restore_from_backup_blob")
        return await self._storage.restore_from_backup_blob(backup_blob)
    
    async def record_backup_artifact(self, agent_id: str, result: Any) -> str:
        """Record a backup artifact in the graph store."""
        await self._check_write_permission("record_backup_artifact")
        return await self._storage.record_backup_artifact(agent_id, result)
    
    async def get_nodes_by_type(self, node_type: str) -> List:
        """Get all nodes of a specific type."""
        return await self._storage.get_nodes_by_type(node_type)
    
    async def get_file_metadata(self, content_hash: str) -> Optional[Dict]:
        """Get file metadata."""
        if self._policy.use_session_storage and content_hash in self._session_files:
            return dict(self._session_file_metadata[content_hash])
        return await self._storage.get_file_metadata(content_hash)
    
    async def search_case_law(self, query: str, top_k: int = 3) -> List[Dict]:
        """Search case law (constitutional RAG)."""
        return await self._storage.search_case_law(query, top_k)
    
    @property
    def encryption_enabled(self) -> bool:
        """Check if conversation encryption at rest is enabled.

        This provides a safe way to check encryption status without
        accessing the conversation store directly.
        """
        conv_store = getattr(self._storage, 'conversation', None)
        if conv_store and hasattr(conv_store, 'encryption_enabled'):
            return conv_store.encryption_enabled
        return False

    # === Privacy-Aware Query Methods ===
    #
    # These methods provide privacy-respecting access to the database for
    # operations that were previously done via direct storage.db access.
    # Use these instead of accessing .db, .conversation, or .files directly.

    async def list_session_page(
        self,
        agent_id: str,
        *,
        limit: int = 50,
        view: str = "active",
        cursor: Optional[str] = None,
    ) -> Dict[str, Any]:
        """One page of the conversation list, respecting privacy mode (#2960).

        Returns ``{"sessions": [...], "next_cursor": str | None}``. The session
        dicts are the shared grouper's shape on every branch, so the endpoint
        decorates one thing.

        Four branches, and each is a different answer to "where do this agent's
        sessions live":

        * **EPHEMERAL** — nowhere. No data is exposed, and no projection is
          maintained either: this returns before the repair that would build
          one. That is #2959's own recommendation rather than a new position.
          A projection kept while EPHEMERAL is in force is state the sweep must
          then erase, and a repair reads history outside its transaction, so a
          pass that began before a purge can publish a pre-purge snapshot after
          it. Not projecting has nothing to erase and nothing to republish.
        * **ISOLATED** — an in-memory buffer, with no database behind it, so the
          grouper stays the derivation for this path (and Phase D keeps it for
          the same reason).
        * **archived** — live rows the user tidied away (#2149). The #2959
          projection describes ``deleted_at IS NULL AND archived_at IS NULL``
          and this membership is disjoint from it, so these are still derived by
          grouping. They are read WITHOUT a row cap: capping them is what put
          34% of the active list out of reach, and reintroducing it here would
          leave the same defect standing behind the archive tab. The cost is
          proportional to what the user chose to archive rather than to history,
          which keeps growing on its own.
        * **anything else** — the projection, paged by key, in SQL.
        """
        if view not in ("active", "archived"):
            view = "active"
        bounded = max(1, int(limit))

        if self._privacy_config.is_ephemeral():
            logger.debug("list_session_page blocked: ephemeral mode returns no data")
            return {"sessions": [], "next_cursor": None}

        if self._policy.use_session_storage:
            # In-memory session storage has no archive concept: the archived
            # view is always empty, the active view is the buffer.
            if view == "archived":
                return {"sessions": [], "next_cursor": None}
            # OLDEST-FIRST, which is what the grouper reads and what the buffer
            # already is. The read this replaces handed these rows to a caller
            # that reversed them, because the SQL branch beside it returns
            # newest-first — so in ISOLATED mode the transcript was grouped
            # backwards, and the "first user message" a card previewed was the
            # last one. Returning grouped sessions rather than raw rows is what
            # removes the chance to get that wrong: the order is decided once,
            # here, next to the rows it describes.
            rows = []
            for index, conv in enumerate(self._session_conversations):
                meta = dict(conv.get("metadata") or {})
                sid = _conv_session_id(conv)
                meta["session_id"] = (
                    sid if sid is not None else _ISOLATED_UNLABELED_SESSION_ID
                )
                rows.append({
                    "id": index,
                    "role": conv.get("role", ""),
                    "content": conv.get("content", ""),
                    "metadata": meta,
                    "created_at": conv.get("created_at", None),
                })
            return _page_grouped_sessions(rows, limit=bounded, cursor=cursor, view=view)

        if view == "archived":
            from .conversation_sessions import (
                archived_history_predicate,
                canonical_order,
            )

            # No LIMIT. See the docstring: a cap here is the same defect this
            # ticket removes from the active list, one tab across.
            raw = await self._storage.db.fetchall(f"""
                SELECT id, role, content, metadata, created_at
                FROM conversation_history
                WHERE agent_id = ? AND {archived_history_predicate()}
                {canonical_order(self._storage.db.backend_type)}
            """, (agent_id,))
            return _page_grouped_sessions(
                [_normalized_history_row(row) for row in raw],
                limit=bounded,
                cursor=cursor,
                view=view,
            )

        # Leased across the await, not merely checked before it. The repair
        # this triggers WRITES the projection, so a mode transition landing
        # mid-await would let it republish pre-EPHEMERAL state after the sweep
        # had cleared it.
        if not self._acquire_session_projection_lease():
            logger.debug("list_session_page blocked: ephemeral mode returns no data")
            return {"sessions": [], "next_cursor": None}
        try:
            return await self._storage.list_session_page(
                agent_id=agent_id, limit=bounded, cursor=cursor
            )
        finally:
            self._release_session_projection_lease()

    async def search_conversations(
        self, agent_id: str, query: str, limit: int = 20, view: str = "active"
    ) -> List[Dict[str, Any]]:
        """
        Full-text search across conversations, respecting privacy mode.

        In EPHEMERAL mode, returns an empty list (no persistent data exposed).
        In ISOLATED mode, searches the in-memory session buffer. In other modes,
        delegates to the conversation store, which decrypts client-side —
        SQL cannot see encrypted content — and answers the active view out of
        the #2959 projection, the archived one by grouping (#2961).

        Returns newest-first session summary dicts decorated with
        ``match_count`` / ``match_role`` / ``match_snippet``.
        """
        bounded_limit = max(1, min(int(limit), 500))
        if view not in ("active", "archived"):
            view = "active"

        if self._privacy_config.is_ephemeral():
            logger.debug("search_conversations blocked: ephemeral mode returns no data")
            return []

        if self._policy.use_session_storage:
            # In-memory session storage has no archive concept.
            if view == "archived":
                return []
            normalized = []
            for i, conv in enumerate(self._session_conversations):
                meta = dict(conv.get("metadata") or {})
                sid = _conv_session_id(conv)
                meta["session_id"] = (
                    sid if sid is not None else _ISOLATED_UNLABELED_SESSION_ID
                )
                normalized.append({
                    "id": i,
                    "role": conv.get("role", ""),
                    "content": conv.get("content", ""),
                    "metadata": meta,
                    "created_at": conv.get("created_at", None),
                })
            # Titles via the wrapper's OWN privacy-aware accessor — reading
            # self._storage directly would surface persisted names against
            # in-memory rows, leaking durable metadata into an isolated
            # session (codex r3 P1).
            try:
                names = await self.get_conversation_names() or {}
            except Exception:
                names = {}
            return search_session_summaries(
                normalized, query, names=names, limit=bounded_limit
            )

        conv_store = getattr(self._storage, "conversation", None)
        if conv_store is None:
            return []
        # Leased for the same reason the list is (#2961): the active view's
        # search walks the #2959 projection and REPAIRS it on its first step, so
        # a mode transition landing mid-await would let that repair republish
        # pre-EPHEMERAL state after the sweep had cleared it. The archived view
        # writes nothing, but it is served by the same call, and a lease taken
        # over both is one rule rather than a branch that has to be kept in step
        # with which view repairs.
        if not self._acquire_session_projection_lease():
            logger.debug(
                "search_conversations blocked: ephemeral mode returns no data"
            )
            return []
        try:
            return await conv_store.search_sessions(
                query, view=view, limit=bounded_limit
            )
        finally:
            self._release_session_projection_lease()

    async def query_conversation_start(
        self, message_id: str, agent_id: str
    ) -> Optional[Tuple]:
        """
        Get the created_at timestamp for a specific message, respecting privacy.

        In EPHEMERAL mode, returns None.
        In ISOLATED mode, returns from session storage.
        Otherwise queries the persistent database.

        Returns a single-element tuple (created_at,) or None.
        """
        if self._privacy_config.is_ephemeral():
            return None

        if self._policy.use_session_storage:
            try:
                idx = int(message_id)
                if 0 <= idx < len(self._session_conversations):
                    return (self._session_conversations[idx].get("created_at"),)
            except (ValueError, IndexError):
                pass
            return None

        row_id = coerce_persistent_message_id(message_id)
        if row_id is None:
            return None

        # Filter out soft-deleted anchors so detail-view requests for
        # trashed sessions return 404 from the higher layer instead of
        # silently loading their content.
        return await self._storage.db.fetchone(
            "SELECT created_at FROM conversation_history "
            "WHERE id = ? AND agent_id = ? AND deleted_at IS NULL",
            (row_id, agent_id)
        )

    async def query_conversation_messages(
        self, agent_id: str, start_time: Any, limit: int = 100
    ) -> List[Tuple]:
        """
        Get conversation messages starting from a given time, respecting privacy.

        Returns rows as tuples:
        (id, role, content, metadata, created_at, model, provider)
        """
        if self._privacy_config.is_ephemeral():
            return []

        if self._policy.use_session_storage:
            rows = []
            for i, conv in enumerate(self._session_conversations):
                rows.append((
                    i,
                    conv.get("role", ""),
                    conv.get("content", ""),
                    json.dumps(conv.get("metadata", {})) if conv.get("metadata") else None,
                    conv.get("created_at", None),
                    conv.get("model"),
                    conv.get("provider"),
                ))
            return rows[:limit]

        return await self._storage.db.fetchall("""
            SELECT id, role, content, metadata, created_at, model, provider
            FROM conversation_history
            WHERE agent_id = ? AND created_at >= ? AND deleted_at IS NULL
            ORDER BY created_at ASC
            LIMIT ?
        """, (agent_id, start_time, limit))

    async def query_session_rows(
        self, session_id: str, limit: int = 100
    ) -> List[Tuple]:
        """Resolve ``session_id``'s most recent ``limit`` messages, respecting privacy.

        Unlike :meth:`query_conversation_messages` (which only time-gap walks
        forward from a row-id anchor), this delegates to the store's canonical
        dual-scheme resolver ``_get_session_messages`` — so it links messages
        both by time-gap clustering AND by explicit ``metadata.session_id``
        (UUID) membership. This is what lets a conversation whose continued
        turns were mis-filed under a different key still load completely on a
        hard refresh (#2012).

        Returns rows as tuples in the same shape the conversation endpoints
        expect: ``(id, role, content, metadata, created_at, model, provider)``,
        in chronological (ASC) order. The store resolver yields an 8-tuple with
        ``rendered_content`` at index 5; we drop it so positional model/provider
        accesses in the endpoint stay at indices 5/6.
        """
        if self._privacy_config.is_ephemeral():
            return []

        if self._policy.use_session_storage:
            # Isolated/temp storage keeps conversations in memory. Scope to the
            # requested session_id with the SAME matcher the delete path uses,
            # so opening one listed isolated session never shows another's
            # messages (#2019).
            rows = []
            for i, conv in enumerate(self._session_conversations):
                if not _in_session(conv, session_id):
                    continue
                rows.append((
                    i,
                    conv.get("role", ""),
                    conv.get("content", ""),
                    json.dumps(conv.get("metadata", {})) if conv.get("metadata") else None,
                    conv.get("created_at", None),
                    conv.get("model"),
                    conv.get("provider"),
                ))
            # The session's most recent ``limit``, as the persistent resolver
            # answers (#3431).
            return rows[-limit:] if limit > 0 else []

        # Preserve the live-anchor guard the previous detail-read path had
        # (via query_conversation_start's `deleted_at IS NULL` filter): for a
        # numeric session_id, _get_session_messages looks up the anchor row
        # IGNORING deleted_at (it needs the trashed anchor's timestamp for
        # restore workflows), so a soft-deleted anchor whose cluster siblings
        # are still live would otherwise leak rows instead of 404ing. UUID ids
        # have no single anchor row — their live filtering is intrinsic.
        row_id = coerce_persistent_message_id(session_id)
        if row_id is not None:
            anchor = await self._storage.db.fetchone(
                "SELECT 1 FROM conversation_history "
                "WHERE id = ? AND agent_id = ? AND deleted_at IS NULL",
                (row_id, self._storage.agent_id),
            )
            if not anchor:
                return []

        raw_rows = await self._storage.get_session_message_rows(session_id, limit)
        # get_session_message_rows returns rows DESC; the endpoint walks ASC.
        normalized = []
        for row in reversed(raw_rows):
            # (id, role, content, metadata, created_at, rendered_content,
            #  model, provider) -> drop rendered_content at index 5.
            normalized.append((
                row[0], row[1], row[2], row[3], row[4],
                row[6] if len(row) > 6 else None,
                row[7] if len(row) > 7 else None,
            ))
        return normalized

    async def session_exists(self, session_id: str) -> bool:
        """Whether a session exists at all, respecting privacy.

        ``query_session_rows`` strips ``session_marker`` rows, so a freshly
        started (marker-only) session resolves to zero rows. Callers use this
        to tell "session exists but has no displayable messages yet" (→ 200
        with an empty list) from "session not found" (→ 404), preserving the
        old ``query_conversation_start`` contract (#2012).

        - numeric session_id: existence is a LIVE anchor row (so a
          soft-deleted anchor still 404s, matching the trash semantics).
        - UUID session_id: any LIVE row carrying it in ``metadata.session_id``
          (the marker alone is enough).
        """
        if self._privacy_config.is_ephemeral():
            return False
        if self._policy.use_session_storage:
            # Scope to the requested session_id (same matcher as the delete and
            # detail-read paths) so existence is per-session, not "any isolated
            # message at all" (#2019).
            return any(
                _in_session(conv, session_id) for conv in self._session_conversations
            )

        row_id = coerce_persistent_message_id(session_id)
        if row_id is not None:
            anchor = await self._storage.db.fetchone(
                "SELECT 1 FROM conversation_history "
                "WHERE id = ? AND agent_id = ? AND deleted_at IS NULL",
                (row_id, self._storage.agent_id),
            )
            return anchor is not None

        esc = _escape_like_session_value(str(session_id))
        row = await self._storage.db.fetchone(
            "SELECT 1 FROM conversation_history "
            "WHERE agent_id = ? AND deleted_at IS NULL "
            "AND (metadata LIKE ? ESCAPE '\\' OR metadata LIKE ? ESCAPE '\\') "
            "LIMIT 1",
            (
                self._storage.agent_id,
                f'%"session_id": "{esc}"%',
                f'%"session_id":"{esc}"%',
            ),
        )
        return row is not None

    async def query_last_conversation_row(
        self, agent_id: str
    ) -> Optional[Tuple]:
        """
        Get the most recent conversation row for an agent, respecting privacy.

        Returns a tuple (id, created_at) or None.
        """
        if self._privacy_config.is_ephemeral():
            return None

        if self._policy.use_session_storage:
            if self._session_conversations:
                idx = len(self._session_conversations) - 1
                return (idx, self._session_conversations[idx].get("created_at"))
            return None

        return await self._storage.db.fetchone("""
            SELECT id, created_at FROM conversation_history
            WHERE agent_id = ? AND deleted_at IS NULL
            ORDER BY id DESC LIMIT 1
        """, (agent_id,))

    async def delete_conversation_message(
        self, message_id: int, agent_id: str
    ) -> bool:
        """
        Soft-delete a conversation message by ID, respecting privacy mode (#763).

        In EPHEMERAL mode, raises PrivacyViolationError (nothing to delete).
        In ISOLATED mode, removes from in-memory session storage (which has
        no soft/hard distinction — the row never persisted).
        Otherwise stamps ``deleted_at`` on the persistent row so it can be
        restored from Trash. The matching memory_pin is hard-deleted to
        preserve the sovereign invariant that pins cannot block, delay, or
        resurrect erased content (#750).

        Returns True if a row was soft-deleted, False if not found or
        already in trash.
        """
        if self._privacy_config.is_ephemeral():
            raise PrivacyViolationError(
                "Cannot delete conversations in ephemeral mode (no persistent data)."
            )

        if self._policy.use_session_storage:
            try:
                idx = int(message_id)
                if 0 <= idx < len(self._session_conversations):
                    self._session_conversations.pop(idx)
                    return True
            except (ValueError, IndexError):
                pass
            return False

        row_id = coerce_persistent_message_id(message_id)
        if row_id is None:
            return False

        await self._check_write_permission("delete_conversation_message")
        deleted = await self._storage.delete_message(row_id)

        # Sovereign override: pins cannot point into Trash. Hard-delete
        # the matching pin so the user can't navigate from a pin into a
        # soft-deleted message. If the user later restores the message,
        # they can re-pin it explicitly.
        if deleted:
            await self._delete_pin_for_message(row_id, agent_id)

        return deleted

    async def _delete_pin_for_message(
        self, row_id: int, agent_id: str
    ) -> None:
        """Best-effort drop of any pin pointing at this message id.

        Tolerates a missing ``memory_pins`` table (see
        ``_delete_orphaned_pins`` for rationale).
        """
        try:
            await self._storage.db.execute_commit(
                "DELETE FROM memory_pins WHERE message_id = ? AND agent_id = ?",
                (row_id, agent_id)
            )
        except Exception as e:
            if is_execution_control_error(e):
                raise
            logger.debug(
                "Pin cleanup skipped (memory_pins likely absent): %s", e
            )

    async def restore_conversation_message(
        self, message_id: int, agent_id: str
    ) -> bool:
        """Clear deleted_at on a soft-deleted message (#763 / #765).

        EPHEMERAL has nothing to restore (raises). ISOLATED has no
        persistent state, so restore is a no-op (returns False).
        Otherwise delegates to the conversation store.
        """
        if self._privacy_config.is_ephemeral():
            raise PrivacyViolationError(
                "Cannot restore conversations in ephemeral mode (no persistent data)."
            )
        if self._policy.use_session_storage:
            return False

        row_id = coerce_persistent_message_id(message_id)
        if row_id is None:
            return False

        await self._check_write_permission("restore_conversation_message")
        return await self._storage.restore_message(row_id)

    async def restore_conversation_session(
        self, session_id: str, agent_id: str
    ) -> int:
        """Clear deleted_at on every soft-deleted message in a session.

        EPHEMERAL raises (no persistent data). ISOLATED returns 0 (the
        in-memory list has no Trash distinction). Otherwise delegates to
        the conversation store.
        """
        if self._privacy_config.is_ephemeral():
            raise PrivacyViolationError(
                "Cannot restore conversations in ephemeral mode (no persistent data)."
            )
        if self._policy.use_session_storage:
            return 0

        await self._check_write_permission("restore_conversation_session")
        return await self._storage.restore_conversation_session(session_id)

    async def archive_conversation_session(
        self, session_id: str, agent_id: str
    ) -> int:
        """Stamp archived_at on every live message in a session (#2149).

        EPHEMERAL raises (no persistent data). ISOLATED returns 0 (the
        in-memory list has no archive distinction). Otherwise delegates to
        the conversation store.
        """
        if self._privacy_config.is_ephemeral():
            raise PrivacyViolationError(
                "Cannot archive conversations in ephemeral mode (no persistent data)."
            )
        if self._policy.use_session_storage:
            return 0

        await self._check_write_permission("archive_conversation_session")
        return await self._storage.archive_conversation_session(session_id)

    async def unarchive_conversation_session(
        self, session_id: str, agent_id: str
    ) -> int:
        """Clear archived_at on every archived message in a session (#2149).

        EPHEMERAL raises (no persistent data). ISOLATED returns 0. Otherwise
        delegates to the conversation store.
        """
        if self._privacy_config.is_ephemeral():
            raise PrivacyViolationError(
                "Cannot unarchive conversations in ephemeral mode (no persistent data)."
            )
        if self._policy.use_session_storage:
            return 0

        await self._check_write_permission("unarchive_conversation_session")
        return await self._storage.unarchive_conversation_session(session_id)

    async def purge_conversation_message(
        self, message_id: int, agent_id: str, reason: str = "user-initiated"
    ) -> bool:
        """Hard-delete a single message (#763).

        Permanent — bypasses Trash. EPHEMERAL raises (nothing to purge).
        ISOLATED falls through to the soft-delete path because the row
        never persisted in the first place.
        """
        if self._privacy_config.is_ephemeral():
            raise PrivacyViolationError(
                "Cannot purge conversations in ephemeral mode (no persistent data)."
            )

        if self._policy.use_session_storage:
            return await self.delete_conversation_message(message_id, agent_id)

        row_id = coerce_persistent_message_id(message_id)
        if row_id is None:
            return False

        await self._check_write_permission("purge_conversation_message")
        purged = await self._storage.purge_message(row_id, reason=reason)

        if purged:
            await self._delete_pin_for_message(row_id, agent_id)

        return purged

    async def purge_conversation_session(
        self, session_id: str, agent_id: str, reason: str = "user-initiated"
    ) -> int:
        """Hard-delete every message in a session (#763).

        Wipes both live and soft-deleted rows. EPHEMERAL raises.
        ISOLATED falls through to the soft-delete equivalent.
        """
        if self._privacy_config.is_ephemeral():
            raise PrivacyViolationError(
                "Cannot purge conversations in ephemeral mode (no persistent data)."
            )

        if self._policy.use_session_storage:
            return await self.delete_conversation_session(session_id, agent_id)

        await self._check_write_permission("purge_conversation_session")
        purged = await self._storage.purge_conversation_session(
            session_id, reason=reason
        )

        if purged:
            await self._delete_orphaned_pins(agent_id)

        return purged

    async def purge_trash_older_than(
        self,
        cutoff_iso: str,
        *,
        max_rows: int = 10_000,
        reason: str = "retention-janitor",
    ) -> int:
        """Retention-janitor primitive — wrapper delegator (#764).

        The privacy wrapper has to expose this method because the cron
        handler reads ``agent.storage.purge_trash_older_than`` and
        ``agent.storage`` is the wrapper, not the raw facade. Smoke
        testing caught the omission — the task skipped silently with
        "storage facade missing purge_trash_older_than" on every tick.

        No privacy gating needed: the rail only purges rows that were
        already soft-deleted (``deleted_at IS NOT NULL``). Live data is
        never touched. Even in EPHEMERAL mode, where the wrapper
        rejects new persistent writes, aging out already-trashed rows
        from a prior NORMAL stint is the right thing to do.
        """
        return await self._storage.purge_trash_older_than(
            cutoff_iso, max_rows=max_rows, reason=reason,
        )

    async def purge_decayed_episodes(
        self,
        *,
        delete_threshold: float,
        grace_days: int,
        max_rows: int = 10_000,
        half_life_days: int = 30,
        reason: str = "forgetting",
    ) -> int:
        """Forgetting primitive — wrapper delegator (#1674).

        Exposed on the wrapper because the consolidation pass reads
        ``agent.storage.purge_decayed_episodes`` and ``agent.storage`` is
        the wrapper, not the raw facade (same reason as
        ``purge_trash_older_than``). No extra privacy gating: the deletion tier
        only removes episodes whose importance-scaled decay has fallen below the
        operator-configured threshold and are past the grace window.
        """
        return await self._storage.purge_decayed_episodes(
            delete_threshold=delete_threshold,
            grace_days=grace_days,
            max_rows=max_rows,
            half_life_days=half_life_days,
            reason=reason,
        )

    async def delete_conversation_session(
        self, session_id: str, agent_id: str
    ) -> int:
        """
        Delete an entire conversation session by ID, respecting privacy mode.

        In EPHEMERAL mode, raises PrivacyViolationError (no persistent data).
        In ISOLATED mode, filters the in-memory session conversations.
        Otherwise delegates to the underlying storage which removes every
        message belonging to the session (metadata-based OR time-gap-based
        resolution — see AsyncConversationStore.delete_conversation_session).

        Returns the number of messages removed (0 when the session didn't
        exist or was already empty).
        """
        if self._privacy_config.is_ephemeral():
            raise PrivacyViolationError(
                "Cannot delete conversations in ephemeral mode (no persistent data)."
            )

        if self._policy.use_session_storage:
            # ISOLATED conversations live in an in-memory list. Scope the delete
            # to the requested session_id so removing one listed isolated
            # conversation never wipes the others (#2019). Use clear_session()
            # to drop the whole buffer.
            before = len(self._session_conversations)
            self._session_conversations = [
                conv
                for conv in self._session_conversations
                if not _in_session(conv, session_id)
            ]
            return before - len(self._session_conversations)

        await self._check_write_permission("delete_conversation_session")
        count = await self._storage.delete_conversation_session(session_id)

        # Sovereign override: clean up any memory pins that pointed at
        # messages we just soft-deleted. Subquery filters on
        # ``deleted_at IS NULL`` so pins on rows that just moved into
        # Trash are caught here — without that filter the subquery
        # would still find the trashed rows and the NOT IN would skip
        # them, leaving dangling pins (#763 regression).
        if count > 0:
            await self._delete_orphaned_pins(agent_id)

        return count

    async def _delete_orphaned_pins(self, agent_id: str) -> None:
        """Drop pins whose message is no longer live (deleted or purged).

        Tolerates a missing ``memory_pins`` table — the table is created
        by the memory_agency feature, which may not be loaded in slim
        startup paths or constrained tests. Production runs always have
        it; the guard exists so pin cleanup never blocks a legitimate
        delete in those edge cases.
        """
        try:
            await self._storage.db.execute_commit(
                "DELETE FROM memory_pins "
                "WHERE agent_id = ? AND message_id NOT IN "
                "(SELECT id FROM conversation_history "
                " WHERE agent_id = ? AND deleted_at IS NULL)",
                (agent_id, agent_id),
            )
        except Exception as e:
            if is_execution_control_error(e):
                raise
            logger.debug(
                "Pin cleanup skipped (memory_pins likely absent): %s", e
            )

    async def list_conversation_sessions(
        self, limit: int = 50, include_trashed: bool = False
    ) -> List[Dict[str, Any]]:
        """List session summaries for navigation, respecting privacy mode (#2019).

        EPHEMERAL exposes no persistent data, so returns ``[]``. ISOLATED
        summarizes the in-memory session buffer (which has no Trash
        distinction, so ``include_trashed`` yields ``[]``). Otherwise delegates
        to the persistent store.
        """
        if self._privacy_config.is_ephemeral():
            return []

        if self._policy.use_session_storage:
            if include_trashed:
                return []
            messages = []
            for i, conv in enumerate(self._session_conversations):
                meta = dict(conv.get("metadata") or {})
                # ISOLATED entries hold session_id at the top level; surface it
                # in metadata so the grouper labels each summary with the real
                # session_id — the same value delete_conversation_session scopes
                # on (#2019).
                # Always assign a resolvable id: the real session_id when
                # present, else the sentinel bucket — never the grouper's
                # synthetic index, which delete can't match (#2019).
                sid = _conv_session_id(conv)
                meta["session_id"] = sid if sid is not None else _ISOLATED_UNLABELED_SESSION_ID
                messages.append({
                    "id": i,
                    "role": conv.get("role"),
                    "content": conv.get("content"),
                    "metadata": meta,
                    "created_at": conv.get("created_at"),
                })
            return summarize_sessions(messages, limit=limit)

        return await self._storage.list_conversation_sessions(
            limit=limit, include_trashed=include_trashed
        )

    async def count_session_messages(
        self, session_id: str, deleted_filter: str = "all"
    ) -> int:
        """Count a session's messages, respecting privacy mode (#2019).

        EPHEMERAL has no persistent data → 0. ISOLATED counts matching in-memory
        rows (which have no Trash, so ``deleted_filter='deleted'`` → 0).
        Otherwise delegates to the resolver-based store count.
        """
        if self._privacy_config.is_ephemeral():
            return 0

        if self._policy.use_session_storage:
            if deleted_filter == "deleted":
                return 0
            return sum(
                1
                for conv in self._session_conversations
                if _in_session(conv, session_id)
            )

        return await self._storage.count_session_messages(
            session_id, deleted_filter=deleted_filter
        )

    async def message_belongs_to_session(
        self, message_id: Any, session_id: str
    ) -> bool:
        """Whether a message resolves within a session, respecting privacy (#2022).

        EPHEMERAL has no persistent data → False. ISOLATED checks the in-memory
        entry at ``message_id`` (its buffer index) against the session. Otherwise
        delegates to the resolver-based store check.
        """
        if self._privacy_config.is_ephemeral():
            return False

        if self._policy.use_session_storage:
            try:
                idx = int(message_id)
            except (TypeError, ValueError):
                return False
            if 0 <= idx < len(self._session_conversations):
                return _in_session(self._session_conversations[idx], session_id)
            return False

        return await self._storage.message_belongs_to_session(
            message_id, session_id
        )

    async def get_conversation_message(
        self, message_id: Any
    ) -> Optional[Dict[str, Any]]:
        """One stored message by its persistent id, respecting privacy (#3655).

        EPHEMERAL keeps nothing, and an ISOLATED buffer's entries have no
        persistent id to address, so both return ``None``. Otherwise the live
        row, decrypted, or ``None`` when no live row has that id.
        """
        if self._privacy_config.is_ephemeral() or self._policy.use_session_storage:
            return None
        row_id = coerce_persistent_message_id(message_id)
        if row_id is None:
            return None
        return await self._storage.get_conversation_message(row_id)

    async def find_signal_wake_reply_id(self, signal_id: str) -> Optional[int]:
        """The stored reply to one signal wake, respecting privacy (#3655).

        ``None`` in the modes :meth:`get_conversation_message` cannot read.
        """
        if self._privacy_config.is_ephemeral() or self._policy.use_session_storage:
            return None
        return await self._storage.find_signal_wake_reply_id(signal_id)

    async def find_messages_matching(
        self, content_pattern: str, session_id: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """Find messages matching a pattern, respecting privacy mode (#2019).

        EPHEMERAL returns ``[]`` (no persistent data). ISOLATED searches the
        in-memory buffer. Otherwise delegates to the persistent store.
        """
        if self._privacy_config.is_ephemeral():
            return []

        if self._policy.use_session_storage:
            pattern_lower = content_pattern.lower()
            return [
                {
                    "id": i,
                    "role": conv.get("role"),
                    "content": conv.get("content"),
                    "metadata": conv.get("metadata") or {},
                }
                for i, conv in enumerate(self._session_conversations)
                if pattern_lower in (conv.get("content") or "").lower()
                and _in_session(conv, session_id)
            ]

        return await self._storage.find_messages_matching(
            content_pattern, session_id=session_id
        )

    async def delete_messages_matching(
        self, content_pattern: str, session_id: Optional[str] = None
    ) -> int:
        """Soft-delete messages matching a pattern, respecting privacy mode (#2019).

        EPHEMERAL raises (no persistent data). ISOLATED removes matches from the
        in-memory buffer. Otherwise delegates to the persistent store.
        """
        if self._privacy_config.is_ephemeral():
            raise PrivacyViolationError(
                "Cannot delete conversations in ephemeral mode (no persistent data)."
            )

        if self._policy.use_session_storage:
            pattern_lower = content_pattern.lower()
            before = len(self._session_conversations)
            # Drop only messages that match the pattern AND (when a session is
            # named) belong to that session — never reach across isolated
            # conversations that happen to share text (#2019).
            self._session_conversations = [
                conv
                for conv in self._session_conversations
                if not (
                    pattern_lower in (conv.get("content") or "").lower()
                    and _in_session(conv, session_id)
                )
            ]
            return before - len(self._session_conversations)

        await self._check_write_permission("delete_messages_matching")
        return await self._storage.delete_messages_matching(
            content_pattern, session_id=session_id
        )

    async def list_trashed_conversations(
        self, limit: int = 200
    ) -> List[Dict[str, Any]]:
        """List soft-deleted messages for the Trash UI (#763 / #765).

        Returns rows where ``deleted_at IS NOT NULL`` for this agent,
        sorted most-recently-trashed first. EPHEMERAL and ISOLATED modes
        return an empty list — neither has a persistent Trash store.

        Structural ``session_marker`` rows are excluded: lifecycle deletes now
        trash a session's marker alongside its content (#2027), but the marker
        is not a displayable message — surfacing it would show a blank system
        row and inflate the deleted-message total.
        """
        if self._privacy_config.is_ephemeral():
            return []
        if self._policy.use_session_storage:
            return []

        history = await self._storage.conversation.get_full_history_with_ids(
            include_excluded=True,
            include_stashed=True,
            only_deleted=True,
        )
        history = [
            m for m in history
            if (m.get("metadata") or {}).get("type") != "session_marker"
        ]
        history.sort(key=lambda m: m.get("deleted_at") or "", reverse=True)
        return history[:limit]

    async def list_archived_conversations(
        self, limit: int = 200
    ) -> List[Dict[str, Any]]:
        """List archived messages for the Archive UI (#2149).

        Mirror image of ``list_trashed_conversations``: returns rows where
        ``archived_at IS NOT NULL`` (and not soft-deleted) for this agent,
        sorted most-recently-archived first. EPHEMERAL and ISOLATED modes
        return an empty list — neither has a persistent archive store.

        Structural ``session_marker`` rows are excluded, matching the Trash
        listing — the marker is not a displayable message.
        """
        if self._privacy_config.is_ephemeral():
            return []
        if self._policy.use_session_storage:
            return []

        history = await self._storage.conversation.get_full_history_with_ids(
            include_excluded=True,
            include_stashed=True,
            only_archived=True,
        )
        history = [
            m for m in history
            if (m.get("metadata") or {}).get("type") != "session_marker"
        ]
        history.sort(key=lambda m: m.get("archived_at") or "", reverse=True)
        return history[:limit]

    async def set_conversation_name(
        self, session_id: str, name: Optional[str]
    ) -> Optional[str]:
        """Upsert a user-chosen display name for a session (issue #716).

        EPHEMERAL raises (no durable data); ISOLATED has no persistent
        store so the wrapper echoes the normalized value without writing;
        NORMAL delegates to the conversation store.
        """
        if self._privacy_config.is_ephemeral():
            raise PrivacyViolationError(
                "Cannot rename conversations in ephemeral mode (no persistent data)."
            )
        if self._policy.use_session_storage:
            if name is None:
                return None
            trimmed = name.strip()
            return trimmed or None

        await self._check_write_permission("set_conversation_name")
        return await self._storage.set_conversation_name(session_id, name)

    async def get_conversation_name(self, session_id: str) -> Optional[str]:
        """Read the user-assigned display name for a session."""
        if self._privacy_config.is_ephemeral():
            return None
        if self._policy.use_session_storage:
            return None
        return await self._storage.get_conversation_name(session_id)

    async def get_conversation_names(self) -> Dict[str, str]:
        """Bulk read of user-assigned conversation names for this agent."""
        if self._privacy_config.is_ephemeral():
            return {}
        if self._policy.use_session_storage:
            return {}
        return await self._storage.get_conversation_names()

    # === Pass-through properties (with deprecation warnings) ===
    #
    # These properties retain selected compatibility surfaces for internal
    # callers.  The database property is a governed view, not the underlying
    # raw handle; callers should still prefer the explicit privacy-aware
    # methods above.

    def _warn_direct_access(self, property_name: str) -> None:
        """Log a deprecation warning when a raw storage property is accessed."""
        warnings.warn(
            f"Direct access to PrivacyEnforcingStorage.{property_name} is deprecated. "
            f"Use privacy-aware methods instead "
            f"(e.g., list_session_page, get_conversation_history).",
            DeprecationWarning,
            stacklevel=3,
        )
        logger.warning(
            f"Deprecated direct access to .{property_name} property "
            f"(current mode: {self._privacy_mode.value})"
        )

    @property
    def db(self):
        """Return a guarded legacy database view, never its raw backend."""
        self._warn_direct_access("db")
        return _PrivacyDatabaseView(self._storage.db)

    @property
    def db_path(self) -> str:
        """Get the database file path from underlying storage."""
        return self._storage.db_path

    @property
    def llm_service(self):
        """Get the agent-scoped LLM service from underlying storage."""
        return getattr(self._storage, "llm_service", None)

    @property
    def native_retirement_owner(self) -> "PrivacyEnforcingStorage | None":
        """Preserve native retirement custody without exposing raw storage."""
        owner = getattr(self._storage, "native_retirement_owner", None)
        return self if owner is self._storage else None

    @property
    def minimum_close_timeout_s(self) -> float:
        """Preserve the underlying storage's optional close-budget contract."""
        return getattr(self._storage, "minimum_close_timeout_s", 0.0)

    @property
    def minimum_sqla_factory_close_timeout_s(self) -> float:
        """Preserve the cached SQLAlchemy pre-close reservation."""
        return getattr(self._storage, "minimum_sqla_factory_close_timeout_s", 0.0)

    @property
    def minimum_potential_sqla_factory_close_timeout_s(self) -> float:
        """Preserve a late-created SQLAlchemy factory's reservation."""
        return getattr(
            self._storage,
            "minimum_potential_sqla_factory_close_timeout_s",
            0.0,
        )

    @property
    def graph_store(self):
        """Privacy-governing view of the graph store (#2672).

        Returns a proxy that applies the SAME volatile-mode graph-write policy
        as this wrapper's own :meth:`add_node` / :meth:`add_edge` /
        :meth:`compare_and_swap_node` — so feature code reaching through
        ``.graph_store`` can no longer bypass privacy enforcement (pre-#2672
        this returned the raw store). Reads, deletes, and ``bind_agent`` forward
        straight through; the raw ``db`` handle and any other un-allowlisted
        attribute fail closed so the proxy cannot be used to reach an ungoverned
        write path (#2672 review P1).
        """
        return _PrivacyGoverningGraphStore(self, self._storage.graph)

    @property
    def graph(self):
        """Privacy-governing view of the graph store (alias for graph_store)."""
        return _PrivacyGoverningGraphStore(self, self._storage.graph)

    @property
    def conversation(self):
        """Access to conversation store. DEPRECATED: bypasses privacy enforcement."""
        self._warn_direct_access("conversation")
        return self._storage.conversation

    @property
    def files(self):
        """Access to file store. DEPRECATED: bypasses privacy enforcement."""
        self._warn_direct_access("files")
        return self._storage.files

    @property
    def rag(self):
        """Access to RAG store."""
        return self._storage.rag
    
    async def close(self):
        """Close the underlying storage, passing on what its close reports."""
        return await self._storage.close()

    async def dispose_cached_sqla_factory(self):
        """Bound SQLAlchemy pre-close without hiding the storage contract."""
        dispose = getattr(self._storage, "dispose_cached_sqla_factory", None)
        if callable(dispose):
            return await dispose()
        return None
    
    async def __aenter__(self):
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        await self.close()


class _PrivacyGoverningSemanticValidationReports:
    """Read-only, privacy-governed view of tenant validation reports."""

    __slots__ = ("_wrapper",)

    def __init__(self, wrapper: PrivacyEnforcingStorage) -> None:
        self._wrapper = wrapper

    def _reports(self):
        return self._wrapper._storage.semantic_validation_service().reports

    async def get(self, report_id: str):
        self._wrapper._assert_semantic_assertion_read_allowed("validation report reads")
        return await self._reports().get(report_id)

    async def list(self, *, assertion_id: str | None = None, limit: int = 100):
        self._wrapper._assert_semantic_assertion_read_allowed("validation report listing")
        return await self._reports().list(assertion_id=assertion_id, limit=limit)

    def __getattr__(self, name):
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        raise PrivacyViolationError(
            f"Validation-report facade refuses to forward {name!r}: reports are "
            "read only through get/list so callers cannot persist private validation "
            "data outside the governed assertion path."
        )


class _PrivacyGoverningSemanticValidationService:
    """Privacy facade that cannot bypass governed SHACL assertion ingestion."""

    __slots__ = ("_wrapper",)

    def __init__(self, wrapper: PrivacyEnforcingStorage) -> None:
        self._wrapper = wrapper

    @property
    def reports(self) -> _PrivacyGoverningSemanticValidationReports:
        return _PrivacyGoverningSemanticValidationReports(self._wrapper)

    async def put_assertion(self, assertion, *, source_occurrences=(), **validation_options):
        return await self._wrapper.put_validated_assertion(
            assertion,
            source_occurrences=source_occurrences,
            **validation_options,
        )

    async def supersede_assertion(
        self,
        expected_predecessor_revision_id,
        replacement,
        *,
        source_occurrences=(),
        **validation_options,
    ):
        """Validate a replacement through the same privacy-governed boundary."""
        return await self._wrapper.supersede_assertion(
            expected_predecessor_revision_id,
            replacement,
            source_occurrences=source_occurrences,
            **validation_options,
        )

    async def append_assertion_source(
        self,
        expected_predecessor_revision_id,
        replacement,
        *,
        source_occurrences=(),
        **validation_options,
    ):
        """Validate a provenance append through the privacy-governed path."""
        return await self._wrapper.append_assertion_source(
            expected_predecessor_revision_id,
            replacement,
            source_occurrences=source_occurrences,
            **validation_options,
        )

    async def validate_current(self, **validation_options):
        self._wrapper._assert_semantic_assertion_read_allowed("validation")
        self._wrapper._assert_semantic_assertion_write_allowed("validate_current")
        return await self._wrapper._storage.semantic_validation_service().validate_current(
            **validation_options,
        )

    async def full_audit_and_repair(self, **validation_options):
        self._wrapper._assert_semantic_assertion_read_allowed("validation")
        self._wrapper._assert_semantic_assertion_write_allowed("full_audit_and_repair")
        return await self._wrapper._storage.semantic_validation_service().full_audit_and_repair(
            **validation_options,
        )

    def __getattr__(self, name):
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        raise PrivacyViolationError(
            f"Semantic-validation facade refuses to forward {name!r}: use the "
            "governed put_assertion, supersede_assertion, "
            "append_assertion_source, validate_current, "
            "full_audit_and_repair, or reports surfaces."
        )



class _PrivacyGoverningGraphStore:
    """Privacy-governing view over the underlying ``AsyncGraphStore`` (#2672).

    Returned by :attr:`PrivacyEnforcingStorage.graph` /
    :attr:`~PrivacyEnforcingStorage.graph_store` so that feature code reaching
    through those surfaces is subject to the SAME default-deny graph-write
    policy as the wrapper's own ``add_node`` / ``add_edge`` /
    ``compare_and_swap_node`` methods — closing the bypass where ``.graph``
    returned the raw store.

    The five write entry points are governed methods ON this proxy. Everything
    else is handled by :meth:`__getattr__`, which forwards ONLY a fixed allowlist
    of non-write surfaces (reads, deletes, ``bind_agent``, read-only metadata) and
    FAILS CLOSED on anything else. In particular it refuses the raw ``db`` handle
    (and any other connection/backend handle) so ``storage.graph.db.execute(...)``
    can no longer smuggle an ungoverned SQL write past the boundary, and a future
    write method added to ``AsyncGraphStore`` is refused by default rather than
    silently forwarded ungoverned (#2672 review P1).
    """

    __slots__ = ("_wrapper", "_store")

    #: Non-write attributes safe to forward to the wrapped ``AsyncGraphStore``.
    #: Reads, removals (a delete is not a durable user-content WRITE — it takes
    #: content away, which volatile modes never forbid), agent-scope binding, and
    #: read-only metadata. The five durable WRITE entry points are governed
    #: methods on this proxy and never reach ``__getattr__``. Any name NOT here —
    #: notably the raw ``db`` handle and any newly-added write method — fails
    #: closed (#2672 review P1). Extending this set REQUIRES confirming the target
    #: cannot perform a durable user-content graph write.
    _FORWARDED_ATTRS = frozenset({
        "get_node",
        "get_nodes_by_type",
        "query_nodes_by_type_and_property",
        "get_edges",
        "query_in_edges",
        "delete_node",
        "compare_and_delete_node",
        "delete_edge",
        "purge_agent_nodes",
        "lock_nodes_for_update",
        "bind_agent",
        "agent_id",
    })

    def __init__(self, wrapper: "PrivacyEnforcingStorage", store) -> None:
        object.__setattr__(self, "_wrapper", wrapper)
        object.__setattr__(self, "_store", store)

    async def add_node(self, node, *, capability: Any = None) -> None:
        self._wrapper._assert_graph_node_write_allowed(
            node, "graph.add_node", capability=capability
        )
        await self._wrapper._enforce_free_text_carry_along(
            node, self._store, "graph.add_node"
        )
        return await self._store.add_node(node)

    async def compare_and_swap_node(
        self,
        node_id,
        expected,
        new_node,
        *,
        expected_node_type=None,
        expected_label=None,
        capability: Any = None,
    ):
        # Govern the write intent without decomposing the atomic primitive: the
        # shared helper validates new_node's structural shape and pins the swap
        # to the stored node's type via the primitive's allowed_node_types
        # predicate, then delegates the single atomic CAS on THIS store.
        return await self._wrapper._governed_compare_and_swap(
            self._store, node_id, expected, new_node,
            "graph.compare_and_swap_node",
            expected_node_type=expected_node_type,
            expected_label=expected_label,
            capability=capability,
        )

    async def add_edge(self, source_id, target_id, label, properties=None,
                       *, capability: Any = None):
        self._wrapper._assert_graph_edge_write_allowed(
            label, "graph.add_edge", properties, capability=capability
        )
        return await self._store.add_edge(source_id, target_id, label, properties)

    async def add_trusted_cross_agent_edge(
        self, source_id, target_id, label, properties=None,
        *, capability: Any = None,
    ):
        self._wrapper._assert_graph_edge_write_allowed(
            label, "graph.add_trusted_cross_agent_edge", properties,
            capability=capability,
        )
        return await self._store.add_trusted_cross_agent_edge(
            source_id, target_id, label, properties
        )

    async def add_external_reference_edge(
        self, source_id, target_id, label, properties=None,
        *, capability: Any = None,
    ):
        self._wrapper._assert_graph_edge_write_allowed(
            label, "graph.add_external_reference_edge", properties,
            capability=capability,
        )
        return await self._store.add_external_reference_edge(
            source_id, target_id, label, properties
        )

    def __getattr__(self, name):
        # Reached for any attribute not defined on this proxy (i.e. anything but
        # the five governed writers). Forward ONLY the allowlisted non-write
        # surface; fail closed on everything else so a caller cannot reach the raw
        # ``db`` handle — or any un-vetted / future write method — and bypass the
        # volatile-mode graph-write policy through the ``.graph`` surface
        # (#2672 review P1).
        if name in _PrivacyGoverningGraphStore._FORWARDED_ATTRS:
            return getattr(self._store, name)
        if name.startswith("__") and name.endswith("__"):
            # Let normal Python attribute/dunder probing (copy, hasattr on
            # dunders, etc.) behave as "absent" rather than raising a privacy
            # error the interpreter would surface in confusing places.
            raise AttributeError(name)
        raise PrivacyViolationError(
            f"Graph proxy refuses to forward {name!r}: the privacy-governing "
            f"graph view exposes only its five governed writers (add_node / "
            f"add_edge / compare_and_swap_node / add_trusted_cross_agent_edge / "
            f"add_external_reference_edge) "
            f"plus a fixed allowlist of reads/deletes/bind_agent. Raw handles "
            f"such as 'db' and any other attribute are refused so a caller cannot "
            f"bypass the volatile-mode graph-write policy through the '.graph' "
            f"surface. Use the raw store deliberately if an ungoverned write is "
            f"truly intended (#2672)."
        )


def wrap_storage_with_privacy(storage, privacy_mode: Union[PrivacyMode, PrivacyConfig, str]) -> PrivacyEnforcingStorage:
    """
    Factory function to wrap a Storage instance with privacy enforcement.
    
    Args:
        storage: The Storage instance to wrap
        privacy_mode: Initial privacy mode (PrivacyMode, PrivacyConfig, or preset name)
        
    Returns:
        PrivacyEnforcingStorage wrapper
    """
    return PrivacyEnforcingStorage(storage, privacy_mode)
