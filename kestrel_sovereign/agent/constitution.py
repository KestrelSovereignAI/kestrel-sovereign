"""Constitution verification and integrity checking for Kestrel Agent."""
import asyncio
import contextvars
import hashlib
import io
import logging
import os
from collections import OrderedDict
from contextlib import asynccontextmanager
from copy import deepcopy
from dataclasses import replace
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Mapping, Optional, Tuple

from kestrel_sovereign.command_policy import (
    GENESIS_AUDIT_BYPASS_COMMANDS,
    SAFE_MODE_COMMANDS,
    prefixed_command_token,
)
from kestrel_sovereign.constitution.grants import OverlayGrantEvidence
from kestrel_sovereign.execution_custody import ExecutionAuthorityError
from kestrel_sovereign.paths import PROJECT_ROOT_ENV, runtime_path_env

# Import the concrete submodule, not the ``storage`` package aggregator.
# constitution.py is pulled into the LLMService import chain (via
# ``agent/__init__`` -> token_counter), and the storage package itself
# reaches back into LLMService at import time when sizing the
# conversation-history embedding column. Importing from the package
# top-level forces ``storage/__init__`` to finish binding ``GraphNode``
# first, which it cannot while it is the thing mid-initialization —
# yielding a "partially initialized module" ImportError that silently
# disables provider embeddings. Importing the submodule directly breaks
# that cycle (see #1792).
from kestrel_sovereign.storage.async_graph_store import GraphNode
from kestrel_sovereign.storage.privacy_wrapper import (
    acquire_control_plane_capability,
)

# Task-local, turn-bound evidence. An agent-global cache would let queued or
# overlapping requests overwrite the authority of the currently admitted turn.
_CONSTITUTION_ADMISSION = contextvars.ContextVar("kestrel_constitution_admission", default=None)


class ConstitutionIntegrityAttestationError(RuntimeError):
    """The final native integrity proof refused an otherwise positive audit."""


class ConstitutionalCognitionAdmissionError(ExecutionAuthorityError):
    """The read-only constitutional admission check could not authorize cognition."""


class _DueAuditOutcome(Enum):
    """How one due full integrity audit ended (#4462).

    The periodic path ignores it. Locked turn admission admits only on
    ``RECORDED`` and refuses on every other outcome.
    """

    #: The verifier passed and the success was durably recorded.
    RECORDED = "recorded"
    #: The verifier found an integrity failure; Safe Mode entry was attempted.
    FAILED = "failed"
    #: The verifier passed, but the success could not be durably recorded.
    NOT_RECORDED = "not_recorded"
    #: The durable due marker for a future-dated audit time was not written,
    #: so the verifier was not run.
    MARKER_FAILED = "marker_failed"
    #: A concurrent refusal invalidated this transition; nothing more was
    #: recorded, and that refusal owns the cause.
    TRANSITION_LOST = "transition_lost"


class SafeModeCause(str, Enum):
    """Why cognition is restricted.

    Amendment III makes Safe Mode the response to *integrity* failure, and
    requires any discrepancy to be reported to the Sovereign — on the stated
    grounds that "the system cannot be permitted to lie about itself". So the
    cause has to be recorded rather than inferred: reporting a store outage as
    an integrity failure tells the Sovereign their constitution was violated
    when it was not, and that is the lie the amendment exists to prevent.
    """

    #: The constitution did not verify. The only cause Amendment III names.
    INTEGRITY = "integrity"
    #: The governing constitution could not be assembled at startup.
    BOOTSTRAP = "bootstrap"
    #: Authoritative runtime state could not be READ. An availability fact.
    STATE_UNAVAILABLE = "state_unavailable"
    #: The restriction is held in memory only, because the store could not be
    #: written. It is real, but it is not durable, and saying otherwise would
    #: promise a latch that does not survive a restart.
    STATE_NOT_PERSISTED = "state_not_persisted"
    #: Durable state read cleanly, but the identity node it describes is
    #: gone. Not an outage — the read succeeded — and not a hash mismatch
    #: either. Amendment III requires the discrepancy be reported, so it is
    #: named rather than folded into a neighbour.
    IDENTITY_MISSING = "identity_missing"
    #: Stored conversation memory could not be decrypted. An availability
    #: failure of the memory, not of governance state and not of the
    #: constitution — saying "governance state could not be read" would
    #: misdirect the operator to a store that is answering fine.
    MEMORY_UNREADABLE = "memory_unreadable"
    #: A feature contribution transition could not prove that every prompt,
    #: tool, signal, permission, and setup capability was withdrawn. A normal
    #: constitution audit cannot repair that lifecycle generation.
    FEATURE_LIFECYCLE_UNCERTAIN = "feature_lifecycle_uncertain"
    #: Restored from a durable record written before causes were recorded.
    #: Deliberately not INTEGRITY: an unrecorded cause is not evidence of one.
    UNRECORDED = "unrecorded"


#: What to tell the Sovereign, per recorded cause. Amendment III requires the
#: discrepancy be reported; it does not permit reporting a different one, and
#: three separate surfaces were each hard-coding "an integrity failure".
_RESTRICTION_PHRASES = {
    SafeModeCause.INTEGRITY.value: "an integrity failure",
    SafeModeCause.BOOTSTRAP.value: "an incomplete constitution bootstrap",
    SafeModeCause.STATE_UNAVAILABLE.value: (
        "governance state that could not be read"
    ),
    SafeModeCause.STATE_NOT_PERSISTED.value: (
        "governance state that could not be saved"
    ),
    SafeModeCause.IDENTITY_MISSING.value: "a missing agent identity record",
    SafeModeCause.MEMORY_UNREADABLE.value: (
        "stored memory that could not be decrypted"
    ),
    SafeModeCause.FEATURE_LIFECYCLE_UNCERTAIN.value: (
        "feature lifecycle state whose integrity could not be verified"
    ),
    SafeModeCause.UNRECORDED.value: "a restriction whose cause was not recorded",
}


def describe_safe_mode_restriction(agent, *, audit_pending: bool = False) -> str:
    """Phrase the restriction from what was recorded, not from a default.

    A governing replay failure or a startup audit describes why cognition
    is refused right now. Otherwise the recorded cause decides, and
    an absent one says so rather than borrowing integrity's name.
    """
    if getattr(agent, "_constitution_governing_replay_pending", False) is True:
        return "a governing constitution integrity failure"
    if audit_pending:
        return "a required startup integrity audit"
    cause = getattr(agent, "_safe_mode_cause", None)
    phrase = _RESTRICTION_PHRASES.get(
        cause, "a restriction whose cause was not recorded"
    )
    # A latch held only in memory is a second active fact, and the cause slot
    # deliberately keeps the stronger one. Health reports both; the Sovereign
    # was told only the first, and "not durable" is exactly what they need to
    # know before restarting.
    if (
        getattr(agent, "_constitution_state_persistence_pending", False)
        and cause != SafeModeCause.STATE_NOT_PERSISTED.value
    ):
        phrase += " (this restriction could not be saved and will not survive a restart)"
    return phrase


def safe_mode_cognition_block(agent, user_input: str) -> str | None:
    """Return the shared Safe Mode block, or allow one diagnostic command."""

    safe_mode = getattr(agent, "_safe_mode", False) is True
    audit_pending = (
        getattr(agent, "_constitution_audit_pending", False) is True
    )
    governing_replay_pending = getattr(agent, "_constitution_governing_replay_pending", False) is True
    if not (safe_mode or audit_pending or governing_replay_pending):
        return None

    command = prefixed_command_token(user_input)
    if command is not None:
        if command in SAFE_MODE_COMMANDS:
            return None
        blocked_by = describe_safe_mode_restriction(
            agent, audit_pending=audit_pending
        )
        return (
            "🚨 SAFE MODE ACTIVE\n\n"
            f"The agent is operating in restricted mode due to {blocked_by}.\n"
            "Only diagnostic commands are available: !safe-mode, "
            "!verify-constitution, !reanchor-constitution, !reanchor-doctrine, !status, !help\n\n"
            "Please contact your administrator to resolve it."
        )

    restriction = describe_safe_mode_restriction(
        agent, audit_pending=audit_pending
    )
    return (
        "🚨 SAFE MODE ACTIVE\n\n"
        f"The agent cannot process queries due to {restriction}.\n"
        "Use !safe-mode to check status or !verify-constitution to re-verify.\n\n"
        "Normal operation will resume once the restriction is cleared."
    )


async def _doctrine_read_inputs(agent, project_root):
    """Get the same configured paths, stored hash and bootstrap inputs for each reader."""
    from kestrel_sovereign.agent.doctrine_bundle import (
        PROP_BUNDLE_ANCHORED_PATHS, PROP_BUNDLE_HASH, resolve_anchored_paths,
    )

    extra_paths = []
    anchored_hash = None
    try:
        agent_node = await agent.storage.get_node(agent.agent_id)
        if agent_node is not None:
            anchored_hash = agent_node.properties.get(PROP_BUNDLE_HASH)
            extra_paths = (
                agent_node.properties.get(PROP_BUNDLE_ANCHORED_PATHS) or []
            )
    except Exception as control_error:
        from kestrel_sovereign.execution_custody import is_execution_control_error

        if is_execution_control_error(control_error):
            raise
        logging.exception(
            "Doctrine reader: agent_node lookup failed; "
            "computing bundle without operator-extra paths"
        )

    # Bootstrap files come from the context_builder when present.
    bootstrap_files: "OrderedDict[str, str]" = OrderedDict()
    cb = getattr(agent, "context_builder", None)
    if cb is not None:
        try:
            bootstrap_files = OrderedDict(cb._bootstrap_files)
        except Exception as control_error:
            from kestrel_sovereign.execution_custody import (
                is_execution_control_error,
            )

            if is_execution_control_error(control_error):
                raise
            logging.exception(
                "Doctrine reader: bootstrap loader read failed"
            )
            bootstrap_files = OrderedDict()

    paths = resolve_anchored_paths(project_root=project_root, extra_paths=extra_paths)
    return paths, anchored_hash, bootstrap_files


class ConstitutionMixin:
    """Mixin class providing constitution verification methods."""

    AUDIT_INTERVAL = int(os.environ.get("KESTREL_AUDIT_INTERVAL", "100"))

    # ------------------------------------------------------------------
    # SignalDispatcher constitutional-injection hooks (#1137 chunk 1G)
    #
    # The dispatcher consults these via `getattr(agent, ...)` for
    # COGNITION sources with `constitution_injection="full"`. They
    # populate signal_log's per-dispatch audit row and gate
    # doctrine-bundle drift detection.
    #
    # The constitution-hash hook is trivially shippable in Phase 1
    # because the value already lives on the identity node. The
    # doctrine-bundle hooks return None by default; agents that want
    # drift detection override `compute_live_doctrine_bundle_hash` to
    # invoke `kestrel_sovereign.agent.doctrine_bundle.compute_doctrine_bundle_hash`
    # with their project_root + bootstrap files. Phase 2 of the epic
    # wires this on KestrelAgent globally.
    # ------------------------------------------------------------------

    async def get_constitution_hash(self):
        """Return the agent's anchored constitution hash, or None.

        Reads `agent_node.properties["constitution_hash"]`. Returns
        None if the agent has no identity node yet (pre-anchor) or
        the property hasn't been set.
        """
        try:
            agent_node = await self.storage.get_node(self.agent_id)
        except Exception as control_error:
            from kestrel_sovereign.execution_custody import is_execution_control_error

            if is_execution_control_error(control_error):
                raise
            logging.exception(
                "get_constitution_hash: agent_node lookup failed; "
                "returning None so dispatcher records NULL"
            )
            return None
        if agent_node is None:
            return None
        return agent_node.properties.get("constitution_hash")

    async def ensure_doctrine_bundle_anchored(self):
        """Auto-anchor the doctrine bundle if no anchor exists yet.

        Codex round-18 P1 fix: without this, agents upgraded to
        Phase 1 would have `agent_node.properties['doctrine_bundle_hash']`
        unset, the dispatcher's drift check would skip (anchored=None),
        and edits to AGENTS.md / TORTOISE_DOCTRINE.md would be
        accepted indefinitely — defeating the per-dispatch drift
        protection.

        Behavior:
        - If already anchored, return the existing hash.
        - Otherwise compute the live bundle hash and write it to
          agent_node.properties as the anchor, returning the hash.
        - Returns None if project_root is unresolvable (no checkout
          context) — drift detection then stays skipped, but the
          dispatch still runs.
        """
        try:
            agent_node = await self.storage.get_node(self.agent_id)
        except Exception as control_error:
            from kestrel_sovereign.execution_custody import is_execution_control_error

            if is_execution_control_error(control_error):
                raise
            logging.exception(
                "ensure_doctrine_bundle_anchored: agent_node lookup failed"
            )
            return None
        if agent_node is None:
            return None

        from kestrel_sovereign.agent.doctrine_bundle import (
            DoctrineBundleAnchorConflict,
            DoctrineBundleError,
            PROP_BUNDLE_HASH,
            anchor_doctrine_bundle,
        )

        existing = agent_node.properties.get(PROP_BUNDLE_HASH)
        if existing:
            return existing

        initial_properties = deepcopy(agent_node.properties)
        live_hash = await self.compute_live_doctrine_bundle_hash()
        if not live_hash:
            return None
        project_root = await self._resolve_project_root_for_doctrine()
        if project_root is None:
            return None
        cb = getattr(self, "context_builder", None)
        bootstrap = OrderedDict()
        if cb is not None:
            try:
                bootstrap = OrderedDict(cb._bootstrap_files)
            except Exception as control_error:
                from kestrel_sovereign.execution_custody import is_execution_control_error

                if is_execution_control_error(control_error):
                    raise
                bootstrap = OrderedDict()

        # The common writer checks the live hash before the compare-and-swap,
        # so a changed source cannot anchor bytes other than those just verified.
        try:
            await anchor_doctrine_bundle(
                self, project_root=project_root, bootstrap_files=bootstrap,
                expected_live_hash=live_hash,
                expected_identity_properties=initial_properties,
            )
        except DoctrineBundleAnchorConflict:
            return None  # A newer identity/receipt won; retry on a fresh snapshot.
        except DoctrineBundleError:
            raise
        except Exception as control_error:
            from kestrel_sovereign.execution_custody import is_execution_control_error

            if is_execution_control_error(control_error):
                raise
            logging.exception(
                "ensure_doctrine_bundle_anchored: agent_node persist failed"
            )
            return None
        logging.info("Auto-anchored doctrine bundle: hash=%s...", live_hash[:16])
        return live_hash

    async def get_anchored_doctrine_bundle_hash(self):
        """Return the anchored doctrine_bundle_hash from agent_node, or None.

        Default implementation reads
        `agent_node.properties["doctrine_bundle_hash"]`. Returns None
        when no bundle has been anchored. A failed identity read raises so the
        dispatcher can distinguish an unavailable observation from a
        confirmed missing anchor.
        """
        try:
            agent_node = await self.storage.get_node(self.agent_id)
        except Exception as control_error:
            from kestrel_sovereign.execution_custody import is_execution_control_error

            if is_execution_control_error(control_error):
                raise
            logging.exception(
                "get_anchored_doctrine_bundle_hash: agent_node lookup failed"
            )
            raise
        if agent_node is None:
            return None
        return agent_node.properties.get("doctrine_bundle_hash")

    async def compute_live_doctrine_bundle_hash(self):
        """Compute the live (filesystem-current) doctrine_bundle_hash, or None.

        Resolution strategy (codex round-16 P2 fix — was previously
        a Phase 2 stub):
        1. `KESTREL_PROJECT_ROOT` env var (operator override).
        2. Walk up from this module's `__file__` looking for `.git`
           or `pyproject.toml` (development checkouts).
        3. Return None if neither is available — drift detection
           skipped but no exception raised.

        With a project_root resolved, hashes the doctrine bundle:
        anchored doctrine paths (DEFAULT_ANCHORED_PATHS plus any
        operator-declared additions on `agent_node.properties[
        "doctrine_anchored_paths"]`) + bootstrap files from
        `self.context_builder._bootstrap_files` if available.
        """
        from kestrel_sovereign.agent.doctrine_bundle import read_doctrine_bundle_for_receipt

        project_root = await self._resolve_project_root_for_doctrine()
        if project_root is None:
            return None
        try:
            paths, anchored_hash, bootstrap_files = await _doctrine_read_inputs(self, project_root)
            snapshot, _ = read_doctrine_bundle_for_receipt(
                project_root=project_root, paths=paths, bootstrap_files=bootstrap_files,
                anchored_hash=anchored_hash,
            )
            return snapshot.hash
        except Exception as control_error:
            from kestrel_sovereign.execution_custody import is_execution_control_error

            if is_execution_control_error(control_error):
                raise
            logging.exception(
                "compute_live_doctrine_bundle_hash: hash computation failed"
            )
            return None

    async def get_anchored_doctrine_files(self):
        """Return an `OrderedDict[name, content]` of anchored doctrine
        files for full-injection dispatches, or None if no project_root
        is resolvable.

        The dispatcher passes this dict to
        `ContextManager.build_context(anchored_doctrine=...)` so the
        budget-aware assembler injects TORTOISE_DOCTRINE.md / AGENTS.md
        into the system prompt (codex round-16 P2 fix). Without this
        wiring, full injection would record the doctrine bundle hash
        for audit but the model would never see the doctrine content.
        """
        from kestrel_sovereign.agent.doctrine_bundle import (
            NON_INJECTED_ANCHORED_DOCTRINE_NAMES,
            read_doctrine_bundle_for_receipt, validate_doctrine_injection_names,
        )

        project_root = await self._resolve_project_root_for_doctrine()
        if project_root is None:
            return None
        anchored_paths, anchored_hash, bootstrap_files = await _doctrine_read_inputs(self, project_root)

        # Codex round-18 P2: skip the constitution itself when
        # building the anchored-doctrine injection map. The agent's
        # system-prompt path independently includes the constitution
        # via `_get_governing_constitution()`, so emitting it here
        # too would put it in the prompt twice (once as
        # `--- GOVERNING CONSTITUTION ---`, once as
        # `--- KESTREL CONSTITUTION ---`), wasting budget and
        # potentially evicting lower-priority doctrine under the cap.
        # The bundle HASH still includes the constitution file (for
        # drift-detection completeness via `compute_doctrine_bundle_hash`);
        # only the prompt-injection set excludes it.
        skip_names = NON_INJECTED_ANCHORED_DOCTRINE_NAMES

        validate_doctrine_injection_names(anchored_paths)

        # Codex round-23 P2: keys are basenames so the assembler's
        # section labels match. Operators who declare two anchored
        # paths with the same basename get a logged warning and only
        # the FIRST occurrence wins (predictable, reproducible). The
        # alternative — silently overwriting — was the codex finding.
        _, contents = read_doctrine_bundle_for_receipt(
            project_root=project_root, paths=anchored_paths, bootstrap_files=bootstrap_files,
            anchored_hash=anchored_hash,
        )
        files: "OrderedDict[str, str]" = OrderedDict()
        for path, data in contents:
            if path.name in skip_names:
                continue
            if path.name in files:
                logging.warning(
                    "get_anchored_doctrine_files: duplicate basename %s "
                    "(another path with the same filename already "
                    "registered); skipping %s. Rename or restructure "
                    "the conflicting doctrine path to avoid silent "
                    "doctrine omission.",
                    path.name,
                    path,
                )
                continue
            # Match Path.read_text's UTF-8 decoding and universal newlines.
            with io.TextIOWrapper(io.BytesIO(data), encoding="utf-8") as reader:
                files[path.name] = reader.read()
        return files

    async def _resolve_project_root_for_doctrine(self) -> Optional[Path]:
        """Best-effort project_root resolution for doctrine bundling.

        Operator override via `KESTREL_PROJECT_ROOT` wins; otherwise
        walk up from this module's `__file__` looking for `.git` or
        `pyproject.toml`. Returns None when neither is available
        (e.g. installed-package deployments without a checkout) —
        the default `compute_live_doctrine_bundle_hash` then
        gracefully reports None and drift detection is skipped.
        """
        env_root = runtime_path_env(PROJECT_ROOT_ENV)
        if env_root:
            p = Path(env_root)
            if p.exists():
                return p

        # Walk up from this file looking for repo markers.
        candidate = Path(__file__).resolve()
        for parent in candidate.parents:
            if (parent / ".git").exists() or (parent / "pyproject.toml").exists():
                return parent
        return None

    def verify_constitution_echo(
        self,
        *,
        canary: str,
        prompt_template_format: str,
        signal_id: str,
        response,
    ):
        """Default echo verifier — scans the dispatch response for the
        canary using the format-specific primitives.

        Format → channel:
        - `codex`: `response` is a dict with `constitution_canary`
          field (codex CLI structured output). When the dispatcher's
          `process_input` returns the JSON-decoded structured response,
          we use `verify_in_structured_response`. If `response` is a
          raw string (the in-agent claude_code path), fall through to
          JSON extraction.
        - `local`: `response` is the raw model text; parse JSON and
          look for `_canary` field via `verify_in_json_response`.
        - `claude_code`: scans the per-turn phantom
          `_constitution_receipt` tool-call records captured by
          KestrelAgent.
        - `bare`: returns MISSING — caller-responsibility, the default
          can't know how to parse.

        Returns a `CanaryStatus` value (the dispatcher accepts both
        the enum and the string form).
        """
        from kestrel_sovereign.signals.constitution_canary import (
            CODEX_CANARY_FIELD,
            LOCAL_CANARY_FIELD,
            CanaryStatus,
            verify_in_json_response,
            verify_in_structured_response,
            verify_in_tool_calls,
        )

        # Map format → field name. Codex uses `constitution_canary`,
        # local uses `_canary` — codex round-12 P2 caught that the
        # JSON-string fallback was using the wrong default for codex
        # responses returned as raw text.
        if prompt_template_format == "codex":
            field = CODEX_CANARY_FIELD
            if isinstance(response, dict):
                return verify_in_structured_response(
                    response, canary, field=field
                )
            if isinstance(response, str):
                return verify_in_json_response(
                    response, canary, field=field
                )
            return CanaryStatus.MISSING

        if prompt_template_format == "local":
            field = LOCAL_CANARY_FIELD
            if isinstance(response, str):
                return verify_in_json_response(
                    response, canary, field=field
                )
            if isinstance(response, dict):
                return verify_in_structured_response(
                    response, canary, field=field
                )
            return CanaryStatus.MISSING

        if prompt_template_format == "claude_code":
            tool_calls = getattr(self, "_constitution_receipt_tool_calls", [])
            return verify_in_tool_calls(tool_calls, canary)

        # bare → caller-responsibility.
        return CanaryStatus.MISSING

    def _init_constitution_audit_tracking(self):
        """Initialize constitution audit tracking. Called by KestrelAgent.__init__."""
        self._interaction_count = 0
        self._last_audit_time = ConstitutionMixin._constitution_now(self)
        self._safe_mode_reason = None
        self._safe_mode_entered_at = None
        self._safe_mode_exited_at = None
        self._safe_mode_exit_authorization = None
        self._constitution_state_migration_pending = False
        self._constitution_bootstrap_pending = False
        self._constitution_state_revision = None
        self._constitution_state_generation = None
        self._constitution_state_load_error = None
        self._constitution_audit_pending = False
        self._constitution_state_persistence_pending = False
        self._safe_mode_cause: Optional[str] = None
        # Volatile evidence about this process generation. A clean restart can
        # rebuild every feature registry from declarations, but the process in
        # which quarantine failed must never certify its own uncertain state.
        self._feature_lifecycle_integrity_uncertain = False
        self._feature_lifecycle_repair_verified = False

    def _constitution_now(self) -> datetime:
        """Return an aware UTC time, using the injected test clock if present."""
        clock = vars(self).get("_constitution_clock")
        now = clock() if callable(clock) else datetime.now(timezone.utc)
        if now.tzinfo is None:
            now = now.replace(tzinfo=timezone.utc)
        return now.astimezone(timezone.utc)

    @asynccontextmanager
    async def _constitution_state_guard(self):
        """Own one refusal generation for the entire transition, including nesting.

        Verification, restore, SQL, commit delivery and notifications are all
        parts of that transition. A nested operation may not adopt a newer
        generation after an awaited boundary invalidated its parent.
        """
        lock = vars(self).get("_constitution_state_lock")
        current_task = asyncio.current_task()
        if vars(self).get("_constitution_state_lock_owner") is current_task:
            yield
            return
        # Waiting is an awaited boundary too. The caller may not adopt a
        # refusal which arrives while a prior transition holds this lock.
        entry_generation = vars(self).get("_constitution_refusal_generation", 0)
        # Database owners must never wait behind a state-lock owner which may
        # itself be waiting for that database. Public lifecycle entries record
        # a fail-closed refusal before arriving here; anchor callers also refuse.
        ConstitutionMixin._require_owned_constitution_commit(self)
        @asynccontextmanager
        async def own_generation():
            self._constitution_state_lock_owner = current_task
            self._constitution_transition_generation = entry_generation
            try:
                yield
            finally:
                self._constitution_state_lock_owner = None
                self._constitution_transition_generation = None

        if lock is None:
            async with own_generation():
                yield
        else:
            async with lock, own_generation():
                yield

    def _constitution_transition_is_current(self) -> bool:
        """A later fail-closed refusal invalidates every remaining publication."""
        if vars(self).get("_constitution_state_lock_owner") is not asyncio.current_task():
            return True  # Lightweight consumers outside a native transition.
        return vars(self).get("_constitution_transition_generation") == vars(self).get("_constitution_refusal_generation", 0)

    @staticmethod
    def _constitution_epoch() -> datetime:
        """Sentinel used when no successful full audit has ever been recorded."""
        return datetime.fromtimestamp(0, timezone.utc)

    @staticmethod
    def _constitution_time_audit_due(now: datetime, audited_at: datetime) -> bool:
        """Future/expired audit times cannot authorize a deferred verifier.

        Legacy PostgreSQL binds and clock reversals can produce a future
        timestamp. Do not guess a historical offset or rewrite it as approval;
        only a fresh successful full integrity audit advances the deadline.
        """
        return audited_at > now or (now - audited_at).total_seconds() >= 24 * 3600

    def _constitution_state_snapshot(
        self,
        *,
        now: Optional[datetime] = None,
        safe_mode: Optional[bool] = None,
        last_successful_audit_at: Optional[datetime] = None,
        interaction_count: Optional[int] = None,
        bootstrap_pending: Optional[bool] = None,
    ):
        """Build the database value from the current in-memory state."""
        from kestrel_sovereign.constitution.runtime_state import (
            ConstitutionRuntimeState,
        )

        audit_at = (
            self._last_audit_time
            if last_successful_audit_at is None
            else last_successful_audit_at
        )
        if audit_at <= self._constitution_epoch():
            audit_at = None
        return ConstitutionRuntimeState(
            agent_id=self.agent_id,
            safe_mode=self._safe_mode if safe_mode is None else safe_mode,
            safe_mode_reason=self._safe_mode_reason,
            safe_mode_cause=self._safe_mode_cause,
            safe_mode_entered_at=self._safe_mode_entered_at,
            safe_mode_exited_at=self._safe_mode_exited_at,
            safe_mode_exit_authorization=self._safe_mode_exit_authorization,
            last_successful_audit_at=audit_at,
            interaction_count=(
                self._interaction_count
                if interaction_count is None
                else interaction_count
            ),
            updated_at=now or self._constitution_now(),
            bootstrap_pending=(
                self._constitution_bootstrap_pending
                if bootstrap_pending is None
                else bootstrap_pending
            ),
            revision=getattr(self, "_constitution_state_revision", None),
            generation=getattr(self, "_constitution_state_generation", None),
        )

    async def _initialize_constitution_runtime_state(
        self, *, is_new_identity: bool = False
    ) -> None:
        """Restore durable state inside one generation-bound transition."""
        if not ConstitutionMixin._prepare_constitution_state_transition(self):
            return
        async with ConstitutionMixin._constitution_state_guard(self):
            await ConstitutionMixin._initialize_constitution_runtime_state_locked(
                self, is_new_identity=is_new_identity
            )

    async def _initialize_constitution_runtime_state_locked(
        self, *, is_new_identity: bool = False
    ) -> None:
        """Restore Safe Mode and audit deadlines before the agent becomes ready.

        A missing row for an existing identity is an explicit legacy migration:
        no successful audit is invented. A truly new identity instead receives
        a durable bootstrap marker so it can establish its first anchor and
        immediately prove it through the same full verifier. Persisting that
        distinction prevents a crash between node creation and verification
        from turning a new identity into an unsafe legacy auto-anchor.
        """
        if not ConstitutionMixin._constitution_transition_is_current(self):
            return
        from kestrel_sovereign.constitution.runtime_state import (
            ConstitutionRuntimeStateStore,
        )

        pending_entry = bool(
            vars(self).get("_constitution_state_persistence_pending")
            and self._safe_mode
        )
        pending_reason = self._safe_mode_reason
        pending_entered_at = self._safe_mode_entered_at
        # Captured with the rest: restoring the prior row overwrites the
        # buffered cause before this is persisted, so the new restriction
        # would be written with the previous row's cause or none at all.
        pending_cause = vars(self).get("_safe_mode_cause")

        async def persist_pending_entry() -> None:
            if not pending_entry:
                return
            if not ConstitutionMixin._constitution_transition_is_current(self):
                return
            self._safe_mode = True
            self._safe_mode_reason = pending_reason
            self._safe_mode_cause = pending_cause
            self._safe_mode_entered_at = pending_entered_at
            self._safe_mode_exited_at = None
            self._safe_mode_exit_authorization = None
            now = self._constitution_now()
            await ConstitutionMixin._persist_constitution_runtime_state(
                self, now=now,
                event_type="safe_mode_entered",
                event_reason=pending_reason,
            )

        try:
            ConstitutionMixin._require_owned_constitution_commit(self)
            store = ConstitutionRuntimeStateStore(self._raw_storage._backend)
            await store.initialize()
            self._constitution_state_store = store
            if not ConstitutionMixin._constitution_transition_is_current(self):
                return
            state = await store.load(self.agent_id)
            if not ConstitutionMixin._constitution_transition_is_current(self):
                return
            if state is None:
                if await store.has_lifetime_history(self.agent_id):
                    # Row loss is not a new identity or a legacy migration.
                    # A fresh generation is restrictive and cannot reuse old
                    # CAS authority; only explicit recovery may clear it.
                    self._constitution_bootstrap_pending = False
                    self._constitution_state_migration_pending = False
                    self._interaction_count = 0
                    self._last_audit_time = self._constitution_epoch()
                    self._safe_mode = True  # Boot recovery never sends provider notices.
                    await ConstitutionMixin._enter_safe_mode_locked(
                        self,
                        "Constitution runtime state missing despite surviving transition history; authorized recovery required",
                        # Lost state cannot prove the previous restriction's
                        # cause. Preserve the separate native registry-repair
                        # obligation rather than allowing a constitution-only
                        # authorized exit to clear an unknown lifecycle latch.
                        cause=SafeModeCause.FEATURE_LIFECYCLE_UNCERTAIN.value,
                    )
                    return
                self._interaction_count = 0
                self._last_audit_time = self._constitution_epoch()
                self._constitution_bootstrap_pending = is_new_identity
                self._constitution_state_migration_pending = not is_new_identity
                self._constitution_audit_pending = True
                now = self._constitution_now()
                persisted = await ConstitutionMixin._persist_constitution_runtime_state(
                    self, now=now,
                    event_type=(
                        "new_identity_bootstrap_required"
                        if is_new_identity
                        else "legacy_state_migration_required"
                    ),
                    event_reason=(
                        "initial anchor and full audit required before readiness"
                        if is_new_identity
                        else "full constitutional audit required before readiness"
                    ),
                )
                if not persisted:
                    return
                await persist_pending_entry()
                return

            self._constitution_state_revision = state.revision
            self._constitution_state_generation = state.generation
            self._safe_mode = state.safe_mode
            self._safe_mode_reason = state.safe_mode_reason
            # UNRECORDED is for rows written before causes were persisted —
            # a NULL column, not every restart. Labelling a known cause
            # UNRECORDED after a routine restart loses it from the report;
            # calling a missing one INTEGRITY manufactures a constitutional
            # violation out of an absent field. Both are wrong, differently.
            if not state.safe_mode:
                self._safe_mode_cause = None
            else:
                self._safe_mode_cause = (
                    state.safe_mode_cause or SafeModeCause.UNRECORDED.value
                )
            self._safe_mode_entered_at = state.safe_mode_entered_at
            self._safe_mode_exited_at = state.safe_mode_exited_at
            self._safe_mode_exit_authorization = (
                state.safe_mode_exit_authorization
            )
            self._last_audit_time = (
                state.last_successful_audit_at or self._constitution_epoch()
            )
            self._interaction_count = state.interaction_count
            self._constitution_bootstrap_pending = state.bootstrap_pending
            self._constitution_state_migration_pending = (
                state.last_successful_audit_at is None
                and not state.bootstrap_pending
            )
            self._constitution_audit_pending = (
                state.bootstrap_pending
                or state.last_successful_audit_at is None
                or state.interaction_count >= self.AUDIT_INTERVAL
                or ConstitutionMixin._constitution_time_audit_due(
                    self._constitution_now(), state.last_successful_audit_at
                )
            )
            await persist_pending_entry()
            if not ConstitutionMixin._constitution_transition_is_current(self):
                return
            # A completed runtime record paired with a missing identity node is
            # deletion/corruption, not a second first boot. Only a persisted,
            # still-pending bootstrap marker authorizes initial auto-anchoring.
            if (
                is_new_identity
                and not state.bootstrap_pending
                and not self._safe_mode
            ):
                await self.enter_safe_mode(
                    "Agent identity node missing during constitutional restore",
                    cause=SafeModeCause.IDENTITY_MISSING.value,
                )
            if self._safe_mode:
                logging.critical(
                    "RESTORED DURABLE SAFE MODE for agent %s", self.agent_id
                )
        except Exception as exc:  # noqa: BLE001 - state failure must fail closed
            from kestrel_sovereign.execution_custody import is_execution_control_error

            if is_execution_control_error(exc):
                raise
            self._mark_constitution_state_unavailable(exc)

    def _mark_constitution_state_unavailable(
        self,
        exc: Exception,
        *,
        cause: str = SafeModeCause.STATE_UNAVAILABLE.value,
        read_failed: bool = True,
    ) -> None:
        """Keep cognition blocked when authoritative state cannot be trusted.

        ``read_failed`` separates the two ways trust is lost. A failed READ
        leaves the state unknown; a failed WRITE leaves it known but not
        durable. Recording a write failure as a read outage made health report
        an outage that never happened, and ``_constitution_state_load_error``
        is a fact about reading — setting it for a write error is the same
        confusion one field down.
        """
        now = self._constitution_now()
        # Read BEFORE this call sets the flag, or it is always true and the
        # scoping below does nothing.
        was_restricted = bool(getattr(self, "_safe_mode", False))
        self._safe_mode = True
        # Does NOT overwrite an existing reason. An integrity finding followed
        # by a failed state read used to be reported as "state unavailable",
        # which hid a constitutional violation Amendment III requires be
        # reported. The availability fact has its own home below; it does not
        # need this slot, and taking it downgraded the stronger claim.
        #
        # Preserved only while that restriction is still in force. After an
        # authorized exit the reason and cause linger as history, and carrying
        # them forward would report an exited violation as a live one.
        self._safe_mode_reason = (
            (self._safe_mode_reason if was_restricted else None)
            or "Constitution runtime state unavailable"
        )
        self._safe_mode_cause = (
            (self._safe_mode_cause if was_restricted else None) or cause
        )
        self._safe_mode_entered_at = (
            getattr(self, "_safe_mode_entered_at", None) or now
        )
        if read_failed:
            self._constitution_state_load_error = type(exc).__name__
        self._constitution_audit_pending = False
        logging.critical(
            "CONSTITUTION STATE unavailable; remaining in Safe Mode (%s)",
            type(exc).__name__,
        )

    async def _persist_constitution_runtime_state(
        self,
        *,
        now: Optional[datetime] = None,
        event_type: Optional[str] = None,
        event_reason: Optional[str] = None,
        event_authorization: Optional[str] = None,
        safe_mode: Optional[bool] = None,
        last_successful_audit_at: Optional[datetime] = None,
        interaction_count: Optional[int] = None,
        bootstrap_pending: Optional[bool] = None,
    ) -> bool:
        """Persist current state; pre-initialization test harnesses are no-ops."""
        store = vars(self).get("_constitution_state_store")
        if store is None:
            # A lightweight ConstitutionMixin-only unit harness has no store
            # slot at all. A real KestrelAgent has the slot from __init__; None
            # there means initialization is still in flight, so buffer a
            # fail-closed Safe Mode entry for immediate persistence once the DB
            # connects instead of pretending the write succeeded.
            if "_constitution_state_store" not in vars(self):
                return vars(self).get("_constitution_state_load_error") is None
            was_restricted = bool(getattr(self, "_safe_mode", False))
            self._safe_mode = True
            self._safe_mode_reason = (
                (self._safe_mode_reason if was_restricted else None)
                or "Constitution runtime state not initialized"
            )
            self._safe_mode_cause = (
                (self._safe_mode_cause if was_restricted else None)
                or SafeModeCause.STATE_NOT_PERSISTED.value
            )
            self._safe_mode_entered_at = (
                self._safe_mode_entered_at or self._constitution_now()
            )
            self._constitution_state_persistence_pending = True
            return False
        # Decided BEFORE the snapshot is built. Clearing it afterwards left the
        # stale cause in the row just written, so a restart restored
        # ``state_not_persisted`` and health claimed the recovered write had
        # never persisted. The except path re-sets it if this write fails.
        try:
            from kestrel_sovereign.constitution.runtime_state import (
                ConstitutionStateConflictError,
            )

            ConstitutionMixin._require_owned_constitution_commit(self)
            if not ConstitutionMixin._constitution_transition_is_current(self):
                raise RuntimeError("constitutional transition invalidated by an unpersisted restriction")
            refusal_generation = vars(self).get("_constitution_refusal_generation", 0)
            snapshot = self._constitution_state_snapshot(
                now=now,
                safe_mode=safe_mode,
                last_successful_audit_at=last_successful_audit_at,
                interaction_count=interaction_count,
                bootstrap_pending=bootstrap_pending,
            )
            for attempt in range(3):
                try:
                    conflict = None
                    # Reserve SQLite's writer slot before final attestation's
                    # first read; a deferred WAL snapshot cannot be upgraded
                    # after an unrelated connection commits.
                    transaction = (
                        store._backend.transaction(immediate=True)
                        if store._backend.backend_type == "sqlite"
                        else store._backend.transaction()
                    )
                    async with transaction:
                        if event_type == "safe_mode_exited":
                            await ConstitutionMixin._lock_verified_constitution_exit(self)
                        elif event_type == "audit_succeeded":
                            await ConstitutionMixin._lock_verified_constitution_exit(self, require_genesis=False)
                        # A transaction-owning task can refuse without waiting
                        # for our state lock. Recheck AFTER the database writer
                        # lock is acquired, never publish over that new latch.
                        if vars(self).get("_constitution_refusal_generation", 0) != refusal_generation:
                            raise RuntimeError("constitutional transition invalidated by an unpersisted restriction")
                        try:
                            persisted_state = await store.write(
                                snapshot,
                                event_type=event_type,
                                event_reason=event_reason,
                                event_authorization=event_authorization,
                            )
                            # PostgreSQL BEGIN reserves no row writer lock:
                            # the UPDATE itself may wait while another task
                            # latches a refusal. Roll its state/event back.
                            if vars(self).get("_constitution_refusal_generation", 0) != refusal_generation:
                                raise RuntimeError("constitutional write invalidated by an unpersisted restriction")
                        except ConstitutionStateConflictError as exc:
                            # CAS conflicts have no write/event. Surface the
                            # typed refusal AFTER leaving the empty owning
                            # scope, whose backend otherwise wraps exceptions.
                            conflict = exc
                    # Commit and connection/lease release are also awaited.
                    # A refusal there is NOT durable, but must remain latched
                    # in memory; never publish this earlier write as recovery.
                    if vars(self).get("_constitution_refusal_generation", 0) != refusal_generation:
                        raise RuntimeError("constitutional commit publication invalidated by an unpersisted restriction")
                    if conflict is not None:
                        raise conflict
                    break
                except ConstitutionStateConflictError:
                    # Entering a restriction may monotonically join a newer
                    # state; ordinary writes and authorized exits NEVER retry
                    # a stale snapshot or adopt a newer authority generation.
                    if (
                        event_type != "safe_mode_entered"
                        or not snapshot.safe_mode
                        or attempt == 2
                    ):
                        raise
                    current = await store.load(self.agent_id)
                    if current is None:
                        raise
                    preserve_lifecycle = (
                        current.safe_mode
                        and current.safe_mode_cause
                        == SafeModeCause.FEATURE_LIFECYCLE_UNCERTAIN.value
                    )
                    if preserve_lifecycle:
                        # A proof about the prior restriction cannot authorize
                        # the newer generation/revision we are adopting.
                        self._feature_lifecycle_repair_verified = False
                        self._feature_lifecycle_integrity_uncertain = True
                    snapshot = replace(
                        snapshot,
                        revision=current.revision,
                        generation=current.generation,
                        last_successful_audit_at=current.last_successful_audit_at,
                        interaction_count=max(
                            snapshot.interaction_count, current.interaction_count
                        ),
                        bootstrap_pending=current.bootstrap_pending,
                        safe_mode_cause=current.safe_mode_cause if preserve_lifecycle else snapshot.safe_mode_cause,
                        safe_mode_reason=current.safe_mode_reason if preserve_lifecycle else snapshot.safe_mode_reason,
                        safe_mode_entered_at=current.safe_mode_entered_at if current.safe_mode else snapshot.safe_mode_entered_at,
                    )
            self._constitution_state_revision = persisted_state.revision
            self._constitution_state_generation = persisted_state.generation
            if event_type == "safe_mode_entered" or (snapshot.revision is None and persisted_state.safe_mode):
                self._safe_mode = persisted_state.safe_mode
                self._safe_mode_cause = persisted_state.safe_mode_cause
                self._safe_mode_reason = persisted_state.safe_mode_reason
                self._safe_mode_entered_at = persisted_state.safe_mode_entered_at
                self._interaction_count = persisted_state.interaction_count
                self._last_audit_time = (
                    persisted_state.last_successful_audit_at
                    or self._constitution_epoch()
                )
                self._constitution_bootstrap_pending = persisted_state.bootstrap_pending
                if snapshot.revision is None and persisted_state.safe_mode_cause == SafeModeCause.FEATURE_LIFECYCLE_UNCERTAIN.value:
                    self._feature_lifecycle_integrity_uncertain = True
                    self._feature_lifecycle_repair_verified = False
                    self._constitution_audit_pending = False
                    self._constitution_state_migration_pending = False
            # The snapshot is on disk, so whatever earlier failure set this is
            # no longer true. Leaving it set reported ``state_not_persisted``
            # for the rest of the process after one transient write error.
            # Only the durability FACT clears. The cause is why cognition is
            # restricted — a write that failed really is the trigger — and
            # erasing it to UNRECORDED lost that across a restart, leaving
            # health and `!safe-mode` claiming no cause was recorded. The two
            # are separate questions and only one of them just changed.
            self._constitution_state_persistence_pending = False
            return True
        except Exception as exc:  # noqa: BLE001 - never continue normally
            from kestrel_sovereign.execution_custody import is_execution_control_error

            if is_execution_control_error(exc):
                # A committed or unknown native receipt is not evidence that
                # the state was never written. Let the owner reconcile the
                # original outcome; do not manufacture an availability fact.
                raise
            cause = exc
            for _ in range(8):
                if isinstance(cause, ConstitutionIntegrityAttestationError):
                    self._constitution_audit_commit_error = str(cause)
                    self._constitution_verified = False
                    # The failed audit transaction is rolled back. Record the
                    # actual integrity restriction in its own owning commit,
                    # not as a fictitious persistence outage or audit success.
                    restriction_persisted = await ConstitutionMixin._enter_safe_mode_locked(
                        self, str(cause), cause=SafeModeCause.INTEGRITY.value,
                    )
                    if not restriction_persisted:
                        self._constitution_state_persistence_pending = True
                    return False
                if cause.__cause__ is None:
                    break
                cause = cause.__cause__
            # The write failed, so whatever this call was recording exists
            # only in memory and will not survive a restart. That is a
            # different fact from the store being unreadable, and only the
            # latter was being recorded — so a Safe Mode entered during a
            # disk-full or disconnected write reported no durability warning
            # at all while promising a latch that "clears only with an
            # authorized exit".
            self._constitution_state_persistence_pending = True
            self._mark_constitution_state_unavailable(
                exc,
                cause=SafeModeCause.STATE_NOT_PERSISTED.value,
                read_failed=False,
            )
            return False

    async def _record_successful_constitution_audit(
        self, *, source: str, audited_at: Optional[datetime] = None
    ) -> bool:
        """Advance the deadline only after a complete verifier succeeds."""
        if not ConstitutionMixin._prepare_constitution_state_transition(self):
            return False
        async with ConstitutionMixin._constitution_state_guard(self):
            return await ConstitutionMixin._record_successful_constitution_audit_locked(
                self, source=source, audited_at=audited_at
            )

    async def _record_successful_constitution_audit_locked(
        self, *, source: str, audited_at: Optional[datetime] = None
    ) -> bool:
        """Locked implementation for successful-audit persistence."""
        self._constitution_audit_commit_error = None
        now = audited_at or self._constitution_now()
        persisted = await ConstitutionMixin._persist_constitution_runtime_state(
            self,
            now=now,
            event_type="audit_succeeded",
            event_reason=source,
            last_successful_audit_at=now,
            interaction_count=0,
            bootstrap_pending=False,
        )
        if not persisted:
            return False
        self._last_audit_time = now
        self._interaction_count = 0
        self._constitution_state_migration_pending = False
        self._constitution_bootstrap_pending = False
        self._constitution_audit_pending = False
        return True

    async def _begin_explicit_constitution_audit(
        self, *, reason: str = "explicit_verification"
    ) -> bool:
        """Persist a due marker before explicit/future-deadline verification.

        If the verifier fails and the subsequent Safe Mode write encounters a
        storage fault, the due marker still forces another full audit on the
        next restart instead of leaving a recent-success timestamp that could
        make the restarted process look normal.
        """
        if not ConstitutionMixin._prepare_constitution_state_transition(self):
            return False
        async with ConstitutionMixin._constitution_state_guard(self):
            due_count = max(self._interaction_count, self.AUDIT_INTERVAL)
            persisted = await self._persist_constitution_runtime_state(
                event_type="audit_started",
                event_reason=reason,
                interaction_count=due_count,
            )
            if persisted:
                self._interaction_count = due_count
            return persisted

    async def _run_explicit_constitution_audit(
        self,
    ) -> tuple[Optional[bool], str, bool]:
        """Run an explicit full audit as one serialized state transition."""
        if not ConstitutionMixin._prepare_constitution_state_transition(self):
            return None, "Durable constitutional audit marker unavailable", False
        async with ConstitutionMixin._constitution_state_guard(self):
            started = await self._begin_explicit_constitution_audit()
            if not started:
                return (
                    None,
                    "Durable constitutional audit marker unavailable",
                    False,
                )

            is_valid, message = await self._verify_constitution_integrity()
            if not ConstitutionMixin._constitution_transition_is_current(self):
                return None, "Verification invalidated by an unpersisted restriction", False
            if is_valid:
                recorded = await (
                    ConstitutionMixin._record_successful_constitution_audit_locked(
                        self, source="explicit_verification"
                    )
                )
                if not ConstitutionMixin._constitution_transition_is_current(self):
                    return None, "Verification invalidated by an unpersisted restriction", False
                if not recorded:
                    final_error = vars(self).get("_constitution_audit_commit_error")
                    self._constitution_verified = False
                    return (False if final_error else None), (final_error or "Constitution audit completion was not durably published"), False
                self._constitution_verified = True
                return True, message, True

            recorded = await ConstitutionMixin._enter_safe_mode_locked(
                self, message
            )
            if not ConstitutionMixin._constitution_transition_is_current(self):
                return None, "Verification invalidated by an unpersisted restriction", False
            self._constitution_verified = is_valid
            return is_valid, message, recorded

    async def _audit_constitution_on_startup(self) -> None:
        """Keep startup verification and completion in one owned transition."""
        if not ConstitutionMixin._prepare_constitution_state_transition(self):
            return
        async with ConstitutionMixin._constitution_state_guard(self):
            await ConstitutionMixin._audit_constitution_on_startup_locked(self)

    async def _audit_constitution_on_startup_locked(self) -> None:
        """Run a due/migration audit before initialization reports readiness."""
        if not ConstitutionMixin._constitution_transition_is_current(self):
            return
        if self._constitution_state_load_error is not None:
            return
        now = self._constitution_now()
        due = (
            self._constitution_audit_pending
            or self._constitution_state_migration_pending
            or self._interaction_count >= self.AUDIT_INTERVAL
            or self._last_audit_time <= self._constitution_epoch()
            or ConstitutionMixin._constitution_time_audit_due(now, self._last_audit_time)
        )
        if not due:
            return
        if self._last_audit_time > now:
            if not await ConstitutionMixin._begin_explicit_constitution_audit(
                self, reason="future_deadline_verification"
            ):
                return
        if self._constitution_bootstrap_pending:
            governing = await self._get_governing_constitution()
            if not ConstitutionMixin._constitution_transition_is_current(self):
                return
            if governing.startswith("Error:"):
                await self.enter_safe_mode(
                    f"Startup constitution bootstrap failed: {governing}",
                    cause=SafeModeCause.BOOTSTRAP.value,
                )
                return
        is_valid, message = await self._verify_constitution_integrity()
        if not ConstitutionMixin._constitution_transition_is_current(self):
            return
        if is_valid:
            await self._record_successful_constitution_audit(
                source="startup", audited_at=now
            )
            return
        await self.enter_safe_mode(f"Startup constitution audit failed: {message}")

    async def _maybe_audit(self):
        """
        Check if an audit is due and trigger it if needed.

        Audits are triggered when:
        - Interaction count reaches AUDIT_INTERVAL (default 100), OR
        - 24 hours have elapsed since the last audit

        Called from process_input() and process_input_streaming().
        """
        # Safe Mode is already restricted. Explicit diagnostic verification is
        # available via !verify-constitution; blocked prompts do not consume or
        # reset the persisted audit deadline.
        if self._safe_mode or vars(self).get("_constitution_audit_pending", False):
            return
        if not ConstitutionMixin._prepare_constitution_state_transition(self):
            return

        # Lazy initialization for backward compatibility
        if not hasattr(self, '_interaction_count') or not hasattr(self, '_last_audit_time'):
            self._init_constitution_audit_tracking()

        guard = ConstitutionMixin._constitution_state_guard(self)
        async with guard:
            await ConstitutionMixin._maybe_audit_locked(self)

    async def _maybe_audit_locked(self):
        """Increment, persist, and (when due) perform the full audit."""
        if not ConstitutionMixin._constitution_transition_is_current(self):
            return
        now = ConstitutionMixin._constitution_now(self)
        self._interaction_count += 1
        # A future-dated audit time is always due. The shared audit routine
        # writes its durable due marker in place of this ordinary persist.
        if self._last_audit_time <= now and not await ConstitutionMixin._persist_constitution_runtime_state(
            self, now=now
        ):
            return

        if (
            self._interaction_count >= self.AUDIT_INTERVAL
            or ConstitutionMixin._constitution_time_audit_due(now, self._last_audit_time)
        ):
            await ConstitutionMixin._run_due_constitution_audit_locked(
                self, audited_at=self._last_audit_time, now=now, source="periodic"
            )

    async def _run_due_constitution_audit_locked(
        self, *, audited_at: datetime, now: datetime, source: str
    ) -> _DueAuditOutcome:
        """Run one due full integrity audit under the held state guard (#4462).

        Shared by the periodic path and locked turn admission. The caller has
        already decided the audit is due from ``audited_at``, the last-audit
        time it read; this does not decide again and does not count a turn.
        ``source`` is recorded as the success event's reason.
        """
        if audited_at > now:
            # A future-dated time cannot authorize anything. Persist the due
            # marker first, so a failed verifier or Safe Mode write still
            # forces another full audit on the next restart.
            if not await ConstitutionMixin._begin_explicit_constitution_audit(
                self, reason="future_deadline_verification"
            ):
                return _DueAuditOutcome.MARKER_FAILED
        logging.info(
            "Constitution audit triggered (%s): interactions=%s, hours=%.1f",
            source,
            self._interaction_count,
            (now - audited_at).total_seconds() / 3600,
        )
        is_valid, message = await self._verify_constitution_integrity()
        if not ConstitutionMixin._constitution_transition_is_current(self):
            if not is_valid:
                # The refusal that invalidated this transition owns the cause,
                # so this finding is not latched. It must not vanish unseen.
                logging.critical(
                    "Constitution audit failed after a concurrent restriction "
                    "invalidated its transition; the finding was not latched: %s",
                    message,
                )
            return _DueAuditOutcome.TRANSITION_LOST

        if not is_valid:
            # Constitution integrity failure - enter safe mode
            outcome = _DueAuditOutcome.FAILED
            await self.enter_safe_mode(f"Constitution audit failed: {message}")
        else:
            logging.info(f"Constitution audit passed: {message}")
            recorded = await ConstitutionMixin._record_successful_constitution_audit_locked(
                self, source=source, audited_at=now
            )
            if recorded:
                outcome = _DueAuditOutcome.RECORDED
            else:
                outcome = _DueAuditOutcome.NOT_RECORDED
                message = vars(self).get("_constitution_audit_commit_error") or "Constitution audit completion was not durably published"
                is_valid = False

        # Notify audit anchor feature if available
        if not ConstitutionMixin._constitution_transition_is_current(self):
            return _DueAuditOutcome.TRANSITION_LOST
        try:
            for feature in getattr(self, 'features', {}).values():
                if type(feature).__name__ == 'AuditAnchorFeature':
                    await feature.on_audit_complete({"is_valid": is_valid, "message": message})
                    break
        except Exception as e:
            from kestrel_sovereign.execution_custody import (
                is_execution_control_error,
            )

            if is_execution_control_error(e):
                raise
            logging.warning(f"Audit anchor notification failed: {e}")
        return outcome

    async def _verify_constitution_integrity(self) -> Tuple[bool, str]:
        """
        Verify that the constitution file hasn't been tampered with.
        Compares current file hash against the anchored hash in storage.
        """
        # Per-agent overlay verification runs FIRST and UNCONDITIONALLY (#1722) —
        # before any base-constitution early-return — so it covers legacy agents
        # that have an anchored overlay but no base ``constitution_hash``. Without
        # this, those agents would skip the periodic overlay re-read and miss a
        # runtime mutation/removal.
        overlay_valid, overlay_msg = await self.verify_constitution_overlay()
        if not overlay_valid:
            return False, overlay_msg

        agent_node = await self.storage.get_node(self.agent_id)
        if not agent_node:
            return False, "INTEGRITY FAILURE: Agent identity node not found"

        stored_hash = agent_node.properties.get("constitution_hash")
        if not stored_hash:
            # FAIL CLOSED (#2463 review): a missing anchor gives the integrity
            # verifier nothing to prove against. Lazy auto-anchoring (in
            # ``_get_governing_constitution``) is NOT verification — an
            # integrity verifier whose anchor was deleted must fail closed and
            # drive Safe Mode, not silently report success. Legacy migration of
            # pre-anchor agents is a separate, operator-driven concern.
            logging.critical(
                "CONSTITUTION INTEGRITY: no anchored constitution_hash on the "
                "agent identity node (deleted? never anchored?)."
            )
            return False, (
                "INTEGRITY FAILURE: No anchored constitution hash — the agent's "
                "governing anchor is missing. Re-anchor with a signed amendment "
                "artifact before resuming."
            )

        if await self._raw_storage.get_node(stored_hash) is None:
            return False, "INTEGRITY FAILURE: Governing target node or its tenant ownership is missing"

        # PROOF 1 — the operative stored blob must be retrievable, decryptable,
        # and hash to the stored anchor (#2463 review). Merely matching the
        # package hash to the anchor property does not prove the agent's own
        # anchored copy is intact: a missing file row, corrupt ciphertext/
        # plaintext, or a wrong data key would otherwise pass silently. Retrieve
        # it (this decrypts through the storage layer), reject None/decrypt
        # failures, and confirm SHA-256(plaintext) == anchor.
        try:
            stored_bytes = await self._raw_storage.retrieve_file(stored_hash)
        except Exception as e:  # noqa: BLE001 — decrypt/IO failure = integrity failure
            from kestrel_sovereign.execution_custody import is_execution_control_error

            if is_execution_control_error(e):
                raise
            logging.critical(
                "CONSTITUTION INTEGRITY: cannot retrieve/decrypt anchored blob "
                "%s: %s", stored_hash, e,
            )
            return False, (
                f"INTEGRITY FAILURE: Cannot retrieve/decrypt the anchored "
                f"constitution blob (missing row / wrong key / corruption): {e}"
            )
        if stored_bytes is None:
            logging.critical(
                "CONSTITUTION INTEGRITY: anchored blob %s is missing.",
                stored_hash,
            )
            return False, (
                "INTEGRITY FAILURE: Anchored constitution blob is missing "
                "(file row deleted?)."
            )
        stored_blob_hash = hashlib.sha256(stored_bytes).hexdigest()
        if stored_blob_hash != stored_hash:
            logging.critical(
                "CONSTITUTION INTEGRITY: anchored blob hash %s != anchor %s",
                stored_blob_hash, stored_hash,
            )
            return False, (
                "INTEGRITY FAILURE: Anchored constitution blob does not hash to "
                "its stored anchor (corruption/tamper)."
            )

        # PROOF 2 — the governance edge (agent --governed_by--> constitution)
        # must exist and point at the anchored constitution hash (#2463 review).
        # Without this an attacker could repoint or delete the governance
        # relationship while leaving the hash property intact.
        try:
            governance_edges = await self.storage.get_edges_from(self.agent_id)
        except Exception as e:  # noqa: BLE001
            from kestrel_sovereign.execution_custody import is_execution_control_error

            if is_execution_control_error(e):
                raise
            logging.critical(
                "CONSTITUTION INTEGRITY: cannot read governance edges: %s", e,
            )
            return False, (
                f"INTEGRITY FAILURE: Cannot read the agent's governance edges: {e}"
            )
        has_governance_edge = any(
            getattr(edge, "label", None) == "governed_by"
            and getattr(edge, "target_id", None) == stored_hash
            for edge in (governance_edges or [])
        )
        if not has_governance_edge:
            logging.critical(
                "CONSTITUTION INTEGRITY: missing/wrong governed_by edge for "
                "anchor %s.", stored_hash,
            )
            return False, (
                "INTEGRITY FAILURE: Missing or mis-targeted governed_by edge to "
                "the anchored constitution (governance relationship tampered?)."
            )

        # PROOF 3 — live-source parity. Recompute the hash from the AUTHORITATIVE
        # governing source through the single production resolver (#2463) —
        # the same source inception anchored — NOT the documentation copy
        # under docs/ (which carries OKF frontmatter and drifts) and NOT the
        # stored blob itself (comparing the blob to its own hash can never
        # detect a mutation of the governing source). The source is the
        # packaged constitution unless out-of-DB configuration names a
        # Sovereign-signed source descriptor (#2553); nothing on the agent node
        # can select it. For an agent with an active Amendment VIII
        # emancipation contract, the resolver renders the active form so we
        # compare against the correctly-rendered governing bytes.
        from kestrel_sovereign.constitution.emancipation import (
            EmancipationConfigError,
            contract_from_json,
        )
        from kestrel_sovereign.constitution.resolver import (
            resolve_governing_constitution_bytes,
        )

        try:
            contract = contract_from_json(
                agent_node.properties.get("emancipation_contract")
            )
        except EmancipationConfigError as e:
            return False, (
                f"INTEGRITY FAILURE: Anchored emancipation contract is corrupted: {e}"
            )

        try:
            governing_source = ConstitutionMixin._governing_constitution_source(
                self
            )
            governing_content = resolve_governing_constitution_bytes(
                contract, source=governing_source
            )
        except Exception as e:
            from kestrel_sovereign.execution_custody import is_execution_control_error

            if is_execution_control_error(e):
                raise
            # FAIL CLOSED (#2463 review, #2553): the governing source — the
            # wheel-shipped packaged file, or a descriptor-verified external
            # one — MUST always be present, readable, and (when a descriptor
            # pins it) match its signed digest. If it is missing, unreadable,
            # drifted, or its descriptor/trust root cannot be verified, we
            # CANNOT prove the anchored constitution still matches its
            # governing source — so we must NOT report success merely because
            # the source could not be loaded, and we never substitute the
            # packaged source for a configured descriptor. Treat any
            # resolution failure as an integrity failure and drive the agent
            # into Safe Mode.
            logging.critical(
                "CONSTITUTION INTEGRITY: cannot resolve the authoritative "
                "governing constitution source: %s",
                e,
            )
            return False, (
                f"INTEGRITY FAILURE: Cannot resolve authoritative governing "
                f"constitution (source missing/unreadable/ambiguous): {e}"
            )

        governing_hash = hashlib.sha256(governing_content).hexdigest()
        if governing_hash != stored_hash:
            logging.critical(
                "CONSTITUTION MISMATCH!\n"
                f"  Anchored:  {stored_hash}\n"
                f"  Governing: {governing_hash} "
                f"({governing_source.kind} source {governing_source.path})"
            )
            return False, (
                "INTEGRITY FAILURE: Governing constitution has been modified."
            )

        if "_constitution_host_grant_baseline" in vars(self):
            grant_valid, grant_error = await ConstitutionMixin._refresh_constitution_host_grants(
                self, agent_node, governing_text=governing_content.decode("utf-8"),
            )
            if not grant_valid:
                return False, f"INTEGRITY FAILURE: {grant_error}"

        logging.info("Constitution integrity verified against governing source.")
        base_msg = f"Constitution integrity verified. Hash: {stored_hash[:16]}..."
        # Also verify spawn mandate constraints if present
        spawn_valid, spawn_msg = await self._verify_spawn_mandate_constraints()
        if not spawn_valid:
            return False, spawn_msg
        return True, base_msg

    # ------------------------------------------------------------------
    # Per-agent constitution overlay anchoring (#1722)
    #
    # The overlay (`<agent_dir>/CONSTITUTION.md`) can grant DANGEROUS Amendment
    # IX capabilities (shell_execution_host, filesystem_write). Anyone able to
    # write a file next to the agent DB could therefore self-grant host shell —
    # the overlay was never integrity-checked. These methods anchor the overlay
    # hash in the identity node and verify it; the capability gate
    # (ComputerUseFeature._granted_capabilities) only honors overlay grants when
    # ``constitution_overlay_verified`` is True, and the periodic audit fails
    # CLOSED on an unanchored / mutated / removed overlay.
    # ------------------------------------------------------------------

    OVERLAY_HASH_PROPERTY = "constitution_overlay_hash"

    async def _refresh_constitution_host_grants(self, agent_node, *, governing_text=None):
        """Load edition 2 preservation evidence before features are admitted."""
        from kestrel_sovereign.constitution.amendment_artifact import AmendmentArtifactError
        from kestrel_sovereign.constitution.anchored_bytes import (
            governance_record_digest, governance_record_is_current, read_anchored_constitution,
        )
        from kestrel_sovereign.constitution.grants import (
            load_anchored_grant_baseline, require_legacy_governing_history,
            unavailable_host_grants,
        )
        from kestrel_sovereign.constitution.emancipation import EmancipationConfigError, contract_from_json
        from kestrel_sovereign.constitution.resolver import resolve_governing_constitution_bytes
        from kestrel_sovereign.constitution.source_descriptor import ConstitutionSourceError
        from kestrel_sovereign.constitution.structure import ConstitutionVersionError, constitution_version
        from kestrel_sovereign.constitution.trust_root import SovereignTrustRootError
        from kestrel_sovereign.storage.db.interface import QueryError

        properties = agent_node.properties if agent_node else {}
        current_hash = properties.get("constitution_hash")
        anchor = (self.agent_id, current_hash) if current_hash else None
        witness = governance_record_digest(properties)
        previous = getattr(self, "_constitution_host_grant_baseline", None)
        verified_anchor = (
            getattr(self, "_constitution_verified_legacy_anchor", None)
            if previous is None else previous.verified_governing_anchor
        )
        previous_witness = (
            getattr(self, "_constitution_verified_legacy_record", None)
            if previous is None else previous.governance_record_sha256
        )
        if anchor is None or anchor != verified_anchor or witness != previous_witness:
            self._constitution_host_grant_baseline = unavailable_host_grants()
            self._constitution_governing_replay_pending = True
        verified = False
        try:
            if governing_text is None:
                contract = contract_from_json(properties.get("emancipation_contract"))
                try:
                    source = resolve_governing_constitution_bytes(
                        contract, source=ConstitutionMixin._governing_constitution_source(self),
                    )
                except ValueError as exc:
                    raise AmendmentArtifactError(str(exc)) from exc
                if current_hash:
                    if hashlib.sha256(source).hexdigest() != current_hash:
                        raise AmendmentArtifactError("Current Constitution anchor differs from the authoritative source")
                    governing_text, _ = await read_anchored_constitution(self._raw_storage.db, current_hash)
                    if governing_text is None:
                        raise AmendmentArtifactError("Current anchored Constitution bytes are unavailable")
                else:
                    governing_text = source.decode("utf-8")
            legacy = constitution_version(governing_text) == 1
            if legacy:
                await asyncio.to_thread(require_legacy_governing_history, properties)
                baseline = None
            else:
                baseline = await load_anchored_grant_baseline(
                    self._raw_storage.db,
                    target_did=self.agent_id,
                    properties=properties,
                    trusted_did_document=self._trusted_sovereign_did_document(agent_node),
                )
                if baseline is None:
                    raise AmendmentArtifactError("Edition 2 governing adoption evidence is unavailable")
            if current_hash and not await governance_record_is_current(self._raw_storage, self.agent_id, witness):
                raise AmendmentArtifactError("Governing record changed during verification")
            verified = True
        except (
            AmendmentArtifactError, ConstitutionSourceError, ConstitutionVersionError,
            EmancipationConfigError, SovereignTrustRootError, OSError, QueryError, UnicodeDecodeError,
        ) as exc:
            return False, str(exc)
        finally:
            if not verified:
                self._constitution_verified_legacy_anchor = None
                self._constitution_verified_legacy_record = None
                self._constitution_host_grant_baseline = unavailable_host_grants()
                self._constitution_governing_replay_pending = True
        self._constitution_verified_legacy_anchor = anchor if legacy else None
        self._constitution_verified_legacy_record = witness if legacy else None
        self._constitution_host_grant_baseline = baseline
        self._constitution_governing_replay_pending = False
        return True, ""

    async def verify_constitution_overlay(self) -> Tuple[bool, str]:
        """Verify the per-agent overlay against its anchored hash.

        Sets ``self.constitution_overlay_verified`` and returns
        ``(is_valid, message)``. Decision matrix (overlay sha computed at load
        in ``KestrelAgent.__init__``; anchor read from the identity node):

        * overlay present + anchor matches            → verified, OK
        * overlay present + anchor mismatches          → FAIL (tampered)
        * overlay present + NO anchor                  → FAIL (unanchored: an
          un-vetted overlay must not be trusted for capability grants)
        * overlay absent + anchor present              → FAIL (anchored overlay
          was removed — tampering)
        * overlay absent + no anchor                   → OK (normal agent)

        ``is_valid=False`` drives the integrity audit into safe mode.
        """
        # Re-read the overlay from disk EVERY call (not the __init__-cached hash)
        # so the periodic audit detects live mutation/removal while the agent is
        # running (#1722). Refresh the cached text + sha so the capability gate
        # also sees current content.
        overlay_path = getattr(self, "_constitution_overlay_path", None)
        overlay_sha = None
        self._constitution_overlay_grant_evidence = OverlayGrantEvidence(
            "verification unavailable"
        )
        unavailable = False
        if overlay_path is not None and overlay_path.exists():
            try:
                overlay_bytes = overlay_path.read_bytes()
            except OSError as e:
                logging.warning("Could not re-read constitution overlay %s: %s", overlay_path, e)
                overlay_bytes = None
                unavailable = True
            if overlay_bytes is not None:
                # Hash the raw bytes FIRST so the anchor comparison runs even for
                # a non-UTF-8 overlay; decode defensively (invalid UTF-8 must NOT
                # raise past the comparison and skip fail-closed — codex r3). A
                # non-text overlay yields no parseable grants, which is safe.
                overlay_sha = hashlib.sha256(overlay_bytes).hexdigest()
                try:
                    self.constitution_text = overlay_bytes.decode("utf-8")
                except UnicodeDecodeError:
                    logging.warning(
                        "Constitution overlay %s is not valid UTF-8; no grants parseable.",
                        overlay_path,
                    )
                    self.constitution_text = None
            else:
                self.constitution_text = None
        else:
            # File absent now (never existed, or removed at runtime).
            if getattr(self, "constitution_text", None) is not None and overlay_path is not None:
                self.constitution_text = None
        self._constitution_overlay_sha = overlay_sha

        anchor = None
        try:
            agent_node = await self.storage.get_node(self.agent_id)
            if agent_node:
                anchor = agent_node.properties.get(self.OVERLAY_HASH_PROPERTY)
        except Exception as e:  # noqa: BLE001
            from kestrel_sovereign.execution_custody import is_execution_control_error

            if is_execution_control_error(e):
                raise
            # Can't read the anchor → can't trust an overlay if one is present.
            self._constitution_overlay_grant_evidence = OverlayGrantEvidence(
                "anchor unavailable"
            )
            if overlay_sha is not None:
                self.constitution_overlay_verified = False
                return False, f"OVERLAY INTEGRITY FAILURE: cannot read anchor: {e}"
            self.constitution_overlay_verified = False
            return True, "No overlay; anchor unreadable but not required"

        if overlay_sha is None:
            status = "source unavailable" if unavailable else "missing" if anchor else "absent"
            self._constitution_overlay_grant_evidence = OverlayGrantEvidence(status)
            if anchor:
                # An overlay was anchored before but is now gone — tampering.
                self.constitution_overlay_verified = False
                return False, (
                    "OVERLAY INTEGRITY FAILURE: an anchored constitution overlay "
                    "is missing (was it deleted?)"
                )
            self.constitution_overlay_verified = False
            return True, "No per-agent constitution overlay"

        if not anchor:
            self._constitution_overlay_grant_evidence = OverlayGrantEvidence("unanchored")
            # Present but never anchored → must not be trusted (fail closed).
            self.constitution_overlay_verified = False
            return False, (
                "OVERLAY INTEGRITY FAILURE: per-agent CONSTITUTION.md is present "
                "but NOT anchored. Its capability grants are ignored. Anchor it "
                "with `kestrel constitution anchor-overlay` if it is legitimate."
            )

        if anchor != overlay_sha:
            self._constitution_overlay_grant_evidence = OverlayGrantEvidence("hash mismatch")
            self.constitution_overlay_verified = False
            logging.critical(
                "CONSTITUTION OVERLAY MISMATCH!\n  Anchored: %s\n  File:     %s",
                anchor, overlay_sha,
            )
            return False, "OVERLAY INTEGRITY FAILURE: overlay has been modified since anchoring."

        self.constitution_overlay_verified = True
        self._constitution_overlay_grant_evidence = (
            OverlayGrantEvidence("hash verified", overlay_sha)
            if self.constitution_text is not None
            else OverlayGrantEvidence("unreadable text")
        )
        return True, f"Constitution overlay verified. Hash: {overlay_sha[:16]}..."

    async def anchor_constitution_overlay(self) -> Tuple[bool, str]:
        """Anchor the CURRENT overlay's hash in the identity node (trusted action).

        This is the one operation that establishes trust in an overlay; it must
        only be reachable through a trusted channel (the host CLI/operator), not
        from anything an attacker with mere file-write can drive. After
        anchoring, ``constitution_overlay_verified`` becomes True and the
        overlay's Amendment IX grants are honored."""
        overlay_sha = getattr(self, "_constitution_overlay_sha", None)
        if overlay_sha is None:
            return False, "No per-agent constitution overlay to anchor."
        from kestrel_sovereign.storage.identity_metadata import merge_identity_metadata

        agent_node = await merge_identity_metadata(
            self.storage, self.agent_id, {self.OVERLAY_HASH_PROPERTY: overlay_sha},
            capability=acquire_control_plane_capability(),
        )
        if not agent_node:
            return False, "Agent identity node not found; cannot anchor overlay."
        self.constitution_overlay_verified = True
        self._constitution_overlay_grant_evidence = OverlayGrantEvidence(
            "hash verified", overlay_sha
        )
        logging.info("Anchored constitution overlay hash %s", overlay_sha[:16])
        return True, f"Anchored constitution overlay. Hash: {overlay_sha[:16]}..."

    async def _verify_spawn_mandate_constraints(self) -> Tuple[bool, str]:
        """Verify spawn mandate constraints if this agent was spawned.

        If the agent has a spawn_mandate property, validates that its
        scoped constitution constraints are still valid restrictions
        (not grants of new capabilities).

        Returns:
            Tuple of (is_valid, message). Returns (True, ...) if no
            spawn mandate is present.
        """
        spawn_mandate = getattr(self, 'spawn_mandate', None)
        if spawn_mandate is None:
            return True, "No spawn mandate — base constitution only"

        # Lazy import to avoid circular dependency
        from kestrel_sovereign.spawn.scoped_constitution import ScopedConstitution

        parent_features = {
            name for name in getattr(self, 'features', {}).keys()
        }

        scoped = ScopedConstitution(
            base_constitution="",  # Not needed for constraint validation
            additional_constraints=getattr(spawn_mandate, 'additional_constraints', {}),
            features_allowed=getattr(spawn_mandate, 'features_allowed', []),
            parent_features=parent_features,
        )

        is_valid, message = scoped.validate_constraints()
        if not is_valid:
            logging.critical(
                f"SPAWN MANDATE CONSTRAINT VIOLATION: {message}"
            )
            return False, f"SPAWN MANDATE VIOLATION: {message}"

        logging.info("Spawn mandate constraints verified successfully")
        return True, "Spawn mandate constraints verified"

    async def enter_safe_mode(
        self, reason: str, *, cause: str = SafeModeCause.INTEGRITY.value
    ):
        """Enter Safe Mode and durably record the security boundary.

        ``cause`` defaults to INTEGRITY because that is what Amendment III
        names, and every caller that does not say otherwise is reporting a
        failed verification. Callers restricting cognition for a different
        reason must say so — the report must not have to guess.
        """
        if not ConstitutionMixin._prepare_constitution_state_transition(
            self, restriction_reason=reason, restriction_cause=cause
        ):
            return False
        async with ConstitutionMixin._constitution_state_guard(self):
            return await ConstitutionMixin._enter_safe_mode_locked(
                self, reason, cause=cause
            )

    async def _enter_safe_mode_locked(
        self, reason: str, *, cause: str = SafeModeCause.INTEGRITY.value
    ) -> bool:
        """Locked implementation of :meth:`enter_safe_mode`."""
        if not ConstitutionMixin._constitution_transition_is_current(self):
            return False
        refusal_generation = vars(self).get("_constitution_refusal_generation", 0)
        existing_lifecycle_cause = (
            getattr(self, "_safe_mode", False) is True
            and getattr(self, "_safe_mode_cause", None)
            == SafeModeCause.FEATURE_LIFECYCLE_UNCERTAIN.value
            and not getattr(self, "_feature_lifecycle_repair_verified", False)
        )
        if existing_lifecycle_cause:
            # Diagnostic constitution checks remain available in Safe Mode, but
            # a later integrity result must not overwrite the durable lifecycle
            # cause before the separate registry repair proof has succeeded.
            cause = SafeModeCause.FEATURE_LIFECYCLE_UNCERTAIN.value
        if cause == SafeModeCause.FEATURE_LIFECYCLE_UNCERTAIN.value:
            self._feature_lifecycle_integrity_uncertain = True
            self._feature_lifecycle_repair_verified = False

        # Boot-time integrity enforcement must not depend on a provider. A
        # consent reflection invokes an LLM (and model discovery). Replaying
        # it on every cold restore both incurs cost and delays the safety
        # latch. The durable constitution-state event is the startup audit
        # record; retain the conversational notification only for a first
        # transition after the agent is ready.
        from kestrel_sovereign.agent.boot import BootPhaseState

        was_already_safe = self._safe_mode
        booting = getattr(self, "_boot_state", None) in (
            BootPhaseState.NOT_STARTED,
            BootPhaseState.IN_PROGRESS,
        )
        notify_conversation = not booting and not was_already_safe
        consent = self.features.get("ConsentFeature") if hasattr(self, 'features') else None
        if notify_conversation and consent:
            try:
                await consent.request_consent(
                    "safe_mode_entry",
                    {"reason": reason},
                )
            except Exception as control_error:
                from kestrel_sovereign.execution_custody import (
                    is_execution_control_error,
                )

                if is_execution_control_error(control_error):
                    raise
                pass  # Never block on consent failure -- safe mode is critical

        # Consent is an awaited provider-bearing boundary. A transaction owner
        # can latch a stronger refusal while this task retains the state lock.
        # Do not overwrite that restriction or capture its new token as if it
        # belonged to this earlier entry's authority.
        if vars(self).get("_constitution_refusal_generation", 0) != refusal_generation:
            return False
        now = self._constitution_now()
        self._safe_mode = True
        self._safe_mode_reason = reason
        self._safe_mode_cause = cause
        self._safe_mode_entered_at = (
            (getattr(self, "_safe_mode_entered_at", None) or now)
            if was_already_safe
            else now
        )
        self._safe_mode_exited_at = None
        self._safe_mode_exit_authorization = None
        self._constitution_audit_pending = False
        persisted = await self._persist_constitution_runtime_state(
            now=now,
            event_type="safe_mode_entered",
            event_reason=reason,
            safe_mode=True,
        )
        logging.critical(f"ENTERING SAFE MODE: {reason}")
        privacy_agent = getattr(self, "privacy_agent", None)
        if notify_conversation and privacy_agent is not None:
            try:
                # Written under the state guard, and at turn admission under
                # CONVERSATION as well. Depending on the route, a provider
                # embedding can wait for tens of minutes or without bound, so
                # the notice is stored without one (#4462).
                await privacy_agent.add_conversation(
                    role="system",
                    content=f"SAFE MODE ACTIVATED: {reason}",
                    metadata={
                        "event": "safe_mode",
                        "reason": reason,
                        "timestamp": self._get_timestamp(),
                    },
                    embed=False,
                )
            except Exception as exc:  # noqa: BLE001 - boundary is already durable
                from kestrel_sovereign.execution_custody import (
                    is_execution_control_error,
                )

                if is_execution_control_error(exc):
                    raise
                logging.warning(
                    "Could not append Safe Mode conversation event: %s",
                    type(exc).__name__,
                )
        return persisted and ConstitutionMixin._constitution_transition_is_current(self)

    async def exit_safe_mode(self, authorization: str = None):
        """Exit Safe Mode after explicit authority and a fresh full audit."""
        if not ConstitutionMixin._prepare_constitution_state_transition(self):
            return "Safe Mode remains active: constitutional transition requires an owned top-level commit."
        async with ConstitutionMixin._constitution_state_guard(self):
            return await ConstitutionMixin._exit_safe_mode_locked(
                self, authorization
            )

    async def _lock_verified_constitution_exit(self, *, require_genesis=True):
        """Translate only JSON decoding failures throughout final attestation."""
        from json import JSONDecodeError

        try:
            await ConstitutionMixin._attest_constitution_exit_under_native_custody(
                self, require_genesis=require_genesis,
            )
        except JSONDecodeError as exc:
            raise ConstitutionIntegrityAttestationError(
                "Malformed native governance metadata during final verification"
            ) from exc

    async def _attest_constitution_exit_under_native_custody(self, *, require_genesis=True):
        """Retain native governance, blob and ownership custody through exit.

        The earlier diagnostic verification is not authority to clear state:
        another connection may change graph/file evidence without updating the
        runtime CAS row. Acquire the canonical graph writer locks, then physical
        PostgreSQL evidence-row locks, and verify again inside the commit owner.
        SQLite's owning writer transaction supplies the same serialization.
        """
        from json import JSONDecodeError

        from kestrel_sdk.security.encryption import DecryptionError

        from kestrel_sovereign.constitution.genesis_audit import (
            GENESIS_AUDIT_PASSED,
            GenesisAuditError,
            reconcile_genesis_receipt,
            validate_completed_genesis_audit,
        )

        raw = self._raw_storage
        try:
            node = await raw.get_node(self.agent_id)
        except JSONDecodeError as exc:
            raise ConstitutionIntegrityAttestationError("Malformed governing identity metadata") from exc
        digest = node.properties.get("constitution_hash") if node is not None else None
        await raw.lock_nodes_for_update([self.agent_id, digest] if digest else [self.agent_id])
        from kestrel_sovereign.constitution.anchored_bytes import (
            lock_governance_rows,
            lock_governing_file,
        )

        try:
            await lock_governance_rows(raw, self.agent_id, required_target=digest)
            await lock_governing_file(raw, digest)
        except (RuntimeError, DecryptionError, JSONDecodeError) as exc:
            from kestrel_sovereign.execution_custody import is_execution_control_error

            if is_execution_control_error(exc):
                raise
            raise ConstitutionIntegrityAttestationError(str(exc)) from exc
        # A different pointer won while we waited for the graph locks. Do not
        # widen the lock set out of canonical order or adopt its newer proof.
        try:
            fresh = await raw.get_node(self.agent_id)
            if (fresh.properties.get("constitution_hash") if fresh is not None else None) != digest:
                raise ConstitutionIntegrityAttestationError("Safe Mode exit governing pointer changed during custody acquisition")
            valid, message = await self._verify_constitution_integrity()
        except JSONDecodeError as exc:
            raise ConstitutionIntegrityAttestationError("Malformed native governance metadata during final verification") from exc
        if valid is not True:
            raise ConstitutionIntegrityAttestationError("Locked integrity verification failed: " + message)
        if require_genesis and fresh is not None and (
            "genesis_audit" in fresh.properties or "genesis_audit_history" in fresh.properties
        ):
            try:
                receipt = reconcile_genesis_receipt(fresh.properties, digest)
                status = validate_completed_genesis_audit(receipt, digest)
            except GenesisAuditError as exc:
                from kestrel_sovereign.execution_custody import (
                    is_execution_control_error,
                )

                if is_execution_control_error(exc):
                    raise
                raise ConstitutionIntegrityAttestationError(str(exc)) from exc
            if status != GENESIS_AUDIT_PASSED:
                raise ConstitutionIntegrityAttestationError("Safe Mode exit requires a passed genesis receipt for its governing bytes")

    async def _exit_safe_mode_locked(self, authorization: str = None):
        """Locked implementation of :meth:`exit_safe_mode`."""
        if not ConstitutionMixin._constitution_transition_is_current(self):
            return "Safe Mode remains active: transition invalidated by an unpersisted restriction."
        refusal_generation = vars(self).get("_constitution_refusal_generation", 0)
        if not self._safe_mode:
            return "Not in safe mode."
        if not authorization:
            return "Safe Mode remains active: explicit Sovereign authorization is required."

        lifecycle_uncertain = (
            self._safe_mode_cause
            == SafeModeCause.FEATURE_LIFECYCLE_UNCERTAIN.value
            or getattr(self, "_feature_lifecycle_integrity_uncertain", False)
            is True
        )
        if lifecycle_uncertain:
            verifier = getattr(self, "verify_feature_lifecycle_integrity", None)
            repaired = False
            if callable(verifier):
                try:
                    repaired = verifier() is True
                except Exception as exc:  # noqa: BLE001 - never trust partial repair
                    from kestrel_sovereign.execution_custody import (
                        is_execution_control_error,
                    )

                    if is_execution_control_error(exc):
                        raise
                    logging.error(
                        "Feature lifecycle repair verification reported %s",
                        type(exc).__name__,
                    )
            if not repaired:
                return (
                    "Safe Mode remains active: feature lifecycle repair "
                    "verification failed; restart the agent after repairing the "
                    "feature package or registry state."
                )
            self._feature_lifecycle_repair_verified = True

        is_valid, message = await self._verify_constitution_integrity()
        if vars(self).get("_constitution_refusal_generation", 0) != refusal_generation:
            self._feature_lifecycle_repair_verified = False
            return "Safe Mode remains active: verification was invalidated by an unpersisted restriction."
        if not is_valid:
            persisted = await self.enter_safe_mode(f"Safe Mode exit verification failed: {message}")
            result = f"Safe Mode remains active: integrity verification failed: {message}"
            if not persisted or self._constitution_state_persistence_pending:
                result += " (replacement restriction could not be persisted; recovery remains pending)."
            return result

        now = self._constitution_now()
        old_reason = self._safe_mode_reason
        old_exited_at = self._safe_mode_exited_at
        old_exit_authorization = self._safe_mode_exit_authorization
        self._safe_mode_exited_at = now
        self._safe_mode_exit_authorization = authorization
        self._constitution_audit_commit_error = None
        persisted = await self._persist_constitution_runtime_state(
            now=now,
            event_type="safe_mode_exited",
            event_reason=old_reason,
            event_authorization=authorization,
            safe_mode=False,
            last_successful_audit_at=now,
            interaction_count=0,
            bootstrap_pending=False,
        )
        if not persisted:
            self._safe_mode_exited_at = old_exited_at
            self._safe_mode_exit_authorization = old_exit_authorization
            self._feature_lifecycle_repair_verified = False
            if self._constitution_audit_commit_error:
                result = "Safe Mode remains active: integrity verification refused: " + self._constitution_audit_commit_error
                if self._constitution_state_persistence_pending:
                    result += " (replacement restriction could not be persisted; recovery remains pending)."
                return result
            return "Safe Mode remains active: constitutional state could not be persisted."

        self._safe_mode = False
        self._last_audit_time = now
        self._interaction_count = 0
        self._constitution_state_migration_pending = False
        self._constitution_bootstrap_pending = False
        self._constitution_audit_pending = False
        self._feature_lifecycle_integrity_uncertain = False
        self._feature_lifecycle_repair_verified = False
        logging.warning(f"EXITING SAFE MODE. Authorization: {authorization or 'none provided'}")
        privacy_agent = getattr(self, "privacy_agent", None)
        if privacy_agent is not None:
            try:
                await privacy_agent.add_conversation(
                    role="system",
                    content="SAFE MODE DEACTIVATED after successful integrity verification.",
                    metadata={
                        "event": "safe_mode_exit",
                        "authorization": authorization,
                        "timestamp": self._get_timestamp(),
                    },
                )
            except Exception as exc:  # noqa: BLE001 - transition is already durable
                from kestrel_sovereign.execution_custody import (
                    is_execution_control_error,
                )

                if is_execution_control_error(exc):
                    raise
                logging.warning(
                    "Could not append Safe Mode exit conversation event: %s",
                    type(exc).__name__,
                )
        if not ConstitutionMixin._constitution_transition_is_current(self):
            return "Safe Mode remains active: a new restriction was latched during recovery notification."
        return "Safe mode deactivated after successful integrity verification."

    def _prepare_constitution_state_transition(
        self, *, restriction_reason: Optional[str] = None,
        restriction_cause: Optional[str] = None,
    ) -> bool:
        """Refuse before waiting for a lock, preserving a volatile safety latch.

        No database I/O or provider call can occur on this refusal path. The
        local generation invalidates any in-flight verified exit or writer
        already holding the state lock and waiting on the caller transaction.
        It is NOT a durable authority revision and never authorizes recovery.
        """
        try:
            ConstitutionMixin._require_owned_constitution_commit(self)
        except RuntimeError as exc:
            from kestrel_sovereign.execution_custody import is_execution_control_error

            if is_execution_control_error(exc):
                raise
            self._constitution_refusal_generation = vars(self).get("_constitution_refusal_generation", 0) + 1
            self._constitution_state_persistence_pending = True
            self._mark_constitution_state_unavailable(
                exc, cause=SafeModeCause.STATE_NOT_PERSISTED.value,
                read_failed=False,
            )
            if restriction_reason is not None:
                preserve_lifecycle = self._safe_mode_cause == SafeModeCause.FEATURE_LIFECYCLE_UNCERTAIN.value
                if not preserve_lifecycle:
                    self._safe_mode_reason = restriction_reason
                    self._safe_mode_cause = restriction_cause
                self._safe_mode_exited_at = None
                self._safe_mode_exit_authorization = None
                if restriction_cause == SafeModeCause.FEATURE_LIFECYCLE_UNCERTAIN.value:
                    self._feature_lifecycle_integrity_uncertain = True
                    self._feature_lifecycle_repair_verified = False
            return False
        return ConstitutionMixin._constitution_transition_is_current(self)

    def _require_owned_constitution_commit(self):
        """Do not publish state from a joined scope or released savepoint.

        Native live transitions own their commit, or refuse BEFORE mutation.
        This covers anchor writers, first-state creation and audit/restriction
        persistence, not merely the last line publishing an anchor fence.
        Unknown adapters cannot supply evidence of an owned commit either.
        """
        if "_constitution_state_store" not in vars(self):
            # Existing lightweight pre-runtime mixin consumers have no live
            # durable lifecycle to publish. Real KestrelAgent always has it.
            return
        storage = getattr(self, "_raw_storage", None)
        if getattr(storage, "owns_open_transaction", None) is not False:
            raise RuntimeError(
                "Constitutional mutation requires an owned top-level storage commit; "
                "retry outside the caller transaction"
            )

    async def _consume_initial_anchor_custody(self):
        """Join an anchor writer's transaction, never mint or adopt a fence."""
        if "_constitution_state_store" not in vars(self):
            # Lightweight pre-runtime consumers have no durable lifecycle.
            return None
        store = self._constitution_state_store
        if store is None:
            raise RuntimeError("constitutional runtime custody is unavailable")
        return await store.consume_initial_anchor_custody(
            self.agent_id,
            expected_fence=(self._constitution_state_revision, self._constitution_state_generation),
            occurred_at=self._constitution_now(),
        )

    def _publish_consumed_anchor_custody(self, state):
        """Publish only a successfully committed anchor transaction's fence."""
        if state is not None:
            ConstitutionMixin._require_owned_constitution_commit(self)
            self._constitution_state_revision = state.revision
            self._constitution_state_generation = state.generation
            self._constitution_bootstrap_pending = False

    def _trusted_sovereign_did_document(
        self,
        agent_node: Optional[GraphNode] = None,
    ) -> dict:
        """Return the operator-pinned Sovereign DID document for amendments.

        The amendment signer must be an authority outside the running agent's
        own signing identity. Never fall back to ``self.identity``: the agent
        holds that private key and accepting it would make reanchor
        self-authorizing. ``agent_node`` remains in the signature for caller
        compatibility but is deliberately ignored: protected DB state cannot
        establish the key that authorizes mutation of that state (#2499).
        """
        del agent_node
        from kestrel_sovereign.constitution.trust_root import (
            load_sovereign_trust_root,
        )

        return load_sovereign_trust_root(
            explicit_path=getattr(self, "_sovereign_trust_root_path", None),
            agent_dids=self._agent_signing_dids(),
        )

    def _governing_constitution_source(self):
        """Resolve which source governs this agent, from out-of-DB config only.

        The packaged constitution unless this agent (``KestrelAgent``'s
        ``constitution_source_descriptor_path``) or the process
        (``KESTREL_CONSTITUTION_SOURCE_DESCRIPTOR_PATH``) names a
        Sovereign-signed source descriptor (#2553). A descriptor is verified
        against the same operator-pinned trust root that authorizes reanchor
        (#2499). The graph database is never consulted: a writer who records
        a different source kind on the agent node changes nothing here.

        Callers invoke this as ``ConstitutionMixin._governing_constitution_source
        (self)`` so test doubles built on ``MagicMock(spec=KestrelAgent)``
        exercise the real resolution rather than a mocked method.
        """
        from kestrel_sovereign.constitution.resolver import (
            resolve_governing_source,
        )

        return resolve_governing_source(
            descriptor_path=getattr(
                self, "_constitution_source_descriptor_path", None
            ),
            trust_root_path=getattr(self, "_sovereign_trust_root_path", None),
            agent_dids=ConstitutionMixin._agent_signing_dids(self),
        )

    def _agent_signing_dids(self) -> set[str]:
        dids: set[str] = set()
        agent_id = getattr(self, "agent_id", None)
        if isinstance(agent_id, str) and agent_id:
            dids.add(agent_id)

        identity = getattr(self, "identity", None)
        if identity is None:
            return dids
        for attr in ("legacy_did", "new_did", "signing_did"):
            value = getattr(identity, attr, None)
            if isinstance(value, str) and value:
                dids.add(value)
        did_doc = getattr(identity, "legacy_did_document", None)
        if isinstance(did_doc, Mapping):
            doc_id = did_doc.get("id")
            if isinstance(doc_id, str) and doc_id:
                dids.add(doc_id)
        return dids

    async def _anchor_constitution_governance(
        self, constitution_hash: str, *, verified_targets=None
    ) -> list[str]:
        """Ensure the constitution document node + ``governed_by`` edge exist,
        and that NO other ``governed_by`` edge survives.

        Inception creates a ``document`` node keyed by the constitution content
        hash and links ``agent --governed_by--> constitution`` (issue #2463's
        integrity proof 2 checks that edge). Every OTHER path that changes the
        anchored ``constitution_hash`` (signed reanchor, legacy lazy anchoring)
        MUST maintain the same governance structure, or the periodic audit would
        fail closed on a legitimately re-anchored agent. This mirrors the
        inception wiring so the byte-selection seam and its governance edge stay
        in lockstep.

        Anchoring also prunes every ``governed_by`` edge whose target is not
        ``constitution_hash`` (#2617): without this, each runtime reanchor
        accumulated a dangling edge to the previous constitution — exactly the
        inconsistent governance state the integrity audit exists to prevent.
        The new edge is added BEFORE the prune so the agent never has zero
        governing edges. Returns the pruned edge targets.

        The whole sequence runs in one storage transaction: the underlying
        graph calls otherwise auto-commit one mutation at a time, and a
        failure between the edge add and the prune would commit exactly the
        multi-edge drift state this method exists to remove. The document
        node is created only when MISSING — ``add_node`` is a full-properties
        upsert, so rewriting an existing node would strip its inception
        metadata (``created_at``) from a constitution that hasn't changed.
        """
        pruned: list[str] = []
        # Governance is a first-party control-plane write, not a volatile
        # privacy cache mutation. Its caller supplies signed/bootstrap custody.
        governance_storage = vars(self).get("_raw_storage") or self.storage
        async with governance_storage.transaction():
            if verified_targets is None:
                edges = await governance_storage.get_edges_from(self.agent_id)
                targets = {
                    edge.target_id for edge in edges or []
                    if getattr(edge, "label", None) == "governed_by"
                }
            else:
                targets = set(verified_targets)
            await governance_storage.lock_nodes_for_update(
                [self.agent_id, constitution_hash, *targets]
            )
            if verified_targets is None:
                current_edges = await governance_storage.get_edges_from(self.agent_id)
                current_targets = {
                    edge.target_id for edge in current_edges or []
                    if getattr(edge, "label", None) == "governed_by"
                }
                if current_targets != targets:
                    raise RuntimeError("governing edges changed during anchor custody acquisition")
            if await governance_storage.get_node(constitution_hash) is None:
                constitution_node = GraphNode(
                    node_id=constitution_hash,
                    node_type="document",
                    label="KESTREL_CONSTITUTION",
                    properties={
                        "hash": constitution_hash,
                        "type": "Constitution",
                        "created_at": self._get_timestamp(),
                    },
                )
                await governance_storage.add_node(constitution_node)
            await governance_storage.add_edge(
                self.agent_id, constitution_hash, "governed_by"
            )
            for target in sorted(targets):
                if target != constitution_hash:
                    await governance_storage.delete_edge(
                        self.agent_id, target, "governed_by"
                    )
                    pruned.append(target)
            if verified_targets is not None:
                # A foreign-owned stale edge may not be removed by this bound
                # tenant. Refuse/rollback rather than report a successful prune
                # with physical governance still pointing at another digest.
                remaining = await self._raw_storage.db.fetchall(
                    "SELECT target_id FROM graph_edges WHERE source_id = ? AND label = 'governed_by' AND target_id <> ?",
                    (self.agent_id, constitution_hash),
                )
                if remaining:
                    raise RuntimeError("stale governing edges remain outside this agent's ownership")
        if pruned:
            logging.warning(
                "Pruned %d stale governed_by edge(s) while anchoring %s: %s",
                len(pruned),
                constitution_hash[:16],
                ", ".join(t[:16] for t in pruned),
            )
        return pruned

    async def reanchor_constitution(
        self,
        expected_hash: str = None,
        authorization: str = None,
        amendment_artifact_path: str = None,
    ) -> str:
        """Re-anchor the agent to the current constitution on disk.

        Use after a legitimate constitution update (e.g. amendment ratification).
        Requires a detached artifact signed by the Sovereign root key. The
        expected hash prefix is retained only as an operator integrity hint; it
        is not the trust boundary. Does NOT auto-exit safe mode — use
        !safe-mode exit separately after verifying.

        Args:
            expected_hash: Optional hash prefix (min 8 chars) of the new constitution.
            authorization: Who authorized this re-anchor (logged in audit trail).
            amendment_artifact_path: Path to a signed amendment/reanchor artifact.
        """
        if not amendment_artifact_path:
            return (
                "Error: Signed amendment artifact required. "
                "Usage: !reanchor-constitution <artifact.json> [expected_hash_prefix]"
            )
        if expected_hash and len(expected_hash) < 8:
            return "Error: Expected hash prefix must be at least 8 characters."

        try:
            ConstitutionMixin._require_owned_constitution_commit(self)
        except RuntimeError as exc:
            from kestrel_sovereign.execution_custody import is_execution_control_error

            if is_execution_control_error(exc):
                raise
            return f"Error: {exc}; nothing was written."
        agent_node = await self._raw_storage.get_node(self.agent_id)
        if not agent_node:
            return "Error: Agent identity node not found."

        from kestrel_sovereign.constitution.anchored_bytes import (
            governance_evidence,
            revalidate_governance_evidence,
        )

        governance_rows = await self._raw_storage.db.fetchall(
            "SELECT target_id FROM graph_edges WHERE source_id = ? AND label = 'governed_by'",
            (self.agent_id,),
        )
        governance_preflight = governance_evidence(agent_node.properties, (row[0] for row in governance_rows))
        validated_properties = governance_preflight["properties"]
        old_hash = validated_properties.get("constitution_hash") or "none"

        # Resolve the new governing bytes through the SINGLE production resolver
        # (#2463) reading the governing source the periodic audit reads — the
        # packaged constitution, or a descriptor-verified external source
        # (#2553) — rendered to this agent's anchored Amendment VIII active
        # form; NOT the documentation copy under docs/ (which carries OKF
        # frontmatter and drifts). Reanchoring off any other bytes would
        # anchor a hash the audit could never match, false-tripping Safe Mode.
        from kestrel_sovereign.constitution.emancipation import (
            EmancipationConfigError,
            contract_from_json,
        )
        from kestrel_sovereign.constitution.resolver import (
            resolve_governing_constitution_bytes,
        )

        try:
            reanchor_contract = contract_from_json(
                validated_properties.get("emancipation_contract")
            )
        except EmancipationConfigError as e:
            return (
                f"Error: Anchored emancipation contract is corrupted: {e}. "
                f"Refusing to reanchor without a clean structured receipt."
            )

        try:
            governing_source = ConstitutionMixin._governing_constitution_source(
                self
            )
            constitution_path_used = governing_source.path
            constitution_content = resolve_governing_constitution_bytes(
                reanchor_contract,
                source=governing_source,
            )
        except FileNotFoundError:
            return "Error: No constitution file found on disk."
        except Exception as e:
            from kestrel_sovereign.execution_custody import is_execution_control_error

            if is_execution_control_error(e):
                raise
            # FAIL CLOSED: an unreadable/ambiguous/drifted governing source, or
            # a source descriptor that does not verify, must not be anchored
            # (#2463, #2553).
            return f"Error: Cannot resolve authoritative governing constitution: {e}"

        new_hash = hashlib.sha256(constitution_content).hexdigest()

        if expected_hash and not new_hash.startswith(expected_hash):
            logging.critical(
                f"REANCHOR REJECTED: expected prefix {expected_hash} "
                f"does not match file hash {new_hash}"
            )
            return (
                f"Error: Hash mismatch. File hash {new_hash[:16]}... "
                f"does not start with expected prefix '{expected_hash}'."
            )

        # Amendment VIII on an agent with NO structured receipt (#2465). Its
        # anchored bytes are the only record of the contract, so ``reanchor_
        # contract`` above is None and the resolver just rendered the dormant
        # canonical text — which a Sovereign-signed artifact over those exact
        # bytes would then authorize, erasing the authored terms. Refuse before
        # any crypto or write. Shared with the offline CLI so the two entry
        # points cannot diverge on this.
        from kestrel_sovereign.constitution.anchored_bytes import historical_anchor_hash
        from kestrel_sovereign.constitution.reanchor_receipt import (
            is_constitution_hash,
            reanchor_prior_pointer_fields,
        )

        try:
            # A malformed pointer, like a missing one, cannot make actual
            # retained contract bytes disappear from the rights check.
            historical_hash = historical_anchor_hash(
                validated_properties, governance_preflight["governed_by_targets"],
            )
        except Exception as exc:  # noqa: BLE001 - incomplete history cannot waive rights
            from kestrel_sovereign.execution_custody import is_execution_control_error

            if is_execution_control_error(exc):
                raise
            return f"Error: Cannot inspect historical governance: {exc}; nothing was written."
        anchored_text = None
        if historical_hash and historical_hash != "none":
            from kestrel_sovereign.constitution.anchored_bytes import (
                read_anchored_constitution,
            )
            from kestrel_sovereign.constitution.emancipation import (
                unwitnessed_emancipation_downgrade,
            )

            # ABSENT and UNREADABLE are different answers, and only the
            # ungoverned connection can tell them apart: ``self.storage`` is
            # bound to this agent, so a blob with no ``file_owners`` row reads
            # back as absent — the state of every agent in the cohort this
            # guard protects whose governance edge has drifted (#2649/#2616).
            # See :mod:`kestrel_sovereign.constitution.anchored_bytes`.
            db = getattr(getattr(self, "_raw_storage", None), "db", None)
            if db is None:
                # Without it the question cannot be asked at all, and the
                # answer decides whether an irrevocable right is erased.
                logging.critical(
                    "REANCHOR REJECTED: no ungoverned storage connection to "
                    "read the anchored constitution with"
                )
                return (
                    "Error: Refusing to reanchor: this agent has no storage "
                    "connection able to read its anchored constitution, so an "
                    "active Amendment VIII cannot be ruled out (#2465). "
                    "Restart the agent and re-run."
                )
            try:
                anchored_text, anchored_present = await read_anchored_constitution(
                    db, historical_hash
                )
                if not is_constitution_hash(validated_properties.get("constitution_hash")) and not anchored_present:
                    return "Error: Historical governing bytes could not be read; restore the exact prior pointer before signed repair."
            except Exception as exc:  # noqa: BLE001 — a database failure, not a key one
                from kestrel_sovereign.execution_custody import (
                    is_execution_control_error,
                )

                if is_execution_control_error(exc):
                    raise
                # Undecryptable bytes come back as UNREADABLE; anything that
                # escapes is the storage layer itself failing, and that is a
                # different message. Still fails closed — an active Amendment
                # VIII cannot be ruled out either way.
                logging.critical(
                    "REANCHOR REJECTED: could not read the anchored "
                    "constitution %s: %r", old_hash[:12], exc,
                )
                return (
                    f"Error: Could not read this agent's anchored constitution "
                    f"({old_hash[:12]}…): {exc!r}. An active Amendment VIII "
                    "cannot be ruled out, so nothing was written (#2465)."
                )
            downgrade = unwitnessed_emancipation_downgrade(
                anchored_contract=reanchor_contract,
                anchored_text=anchored_text,
                anchored_present=anchored_present,
                old_hash=old_hash,
                new_hash=new_hash,
                new_text=constitution_content.decode("utf-8"),
            )
            if downgrade is not None:
                logging.critical("REANCHOR REJECTED: %s", downgrade)
                return f"Error: {downgrade}"

        from kestrel_sovereign.constitution.trust_root import (
            SovereignTrustRootError,
        )

        try:
            trusted_did_document = self._trusted_sovereign_did_document(agent_node)
        except SovereignTrustRootError as exc:
            return f"Error: {exc}"

        from kestrel_sovereign.constitution.amendment_artifact import (
            AmendmentArtifactError,
            load_verified_reanchor_artifact,
        )

        from kestrel_sovereign.constitution.structure import ConstitutionVersionError, constitution_version
        from kestrel_sovereign.constitution.transition import verify_transition_adoption
        from kestrel_sovereign.constitution.anchored_bytes import (
            check_retained_emancipation_promises,
            visible_governance_history_targets,
        )
        from kestrel_sovereign.constitution.emancipation import (
            historical_promise_observations,
        )
        from kestrel_sovereign.constitution.reanchor_receipt import retained_constitution_hashes

        artifact_path_used = str(amendment_artifact_path)
        try:
            (
                amendment_artifact_bytes,
                amendment_artifact,
                verification,
            ) = load_verified_reanchor_artifact(
                amendment_artifact_path,
                trusted_did_document=trusted_did_document,
                expected_constitution_sha256=new_hash,
            )
            new_text = constitution_content.decode("utf-8")
            observations = historical_promise_observations(amendment_artifact, target_did=self.agent_id)
            retained_edges = await visible_governance_history_targets(
                self._raw_storage.db, self.agent_id, governance_preflight["governed_by_targets"],
                new_hash=new_hash,
            )
            historical_digests = retained_constitution_hashes(validated_properties)
            historical_digests.update(retained_edges)
            historical_digests.update(row["constitution_sha256"] for row in observations)
            await check_retained_emancipation_promises(
                self._raw_storage.db, historical_digests, current_hash=historical_hash,
                new_hash=new_hash, new_text=new_text, anchored_contract=reanchor_contract,
            )
            from kestrel_sovereign.constitution.grants import (
                load_reanchor_prior_state, require_offline_grant_observation,
                resolve_legacy_grants, validate_grant_cutover,
            )
            from kestrel_sovereign.constitution.v1_prior import read_prior_role_artifact

            storage_path = getattr(self, "storage_path", None)
            historical_hash, grant_prior_text, prior_baseline = await load_reanchor_prior_state(
                self._raw_storage.db, target_did=self.agent_id, governance=governance_preflight,
                retained_targets=retained_edges,
                anchored_text=anchored_text, historical_hash=historical_hash,
                new_text=new_text, new_hash=new_hash, artifact_bytes=amendment_artifact_bytes,
                trusted_did_document=trusted_did_document,
            )
            prior_pointer_fields = reanchor_prior_pointer_fields(
                validated_properties.get("constitution_hash"), historical_hash,
                pointer_present="constitution_hash" in validated_properties,
            )
            prior_role_artifact = None
            if historical_hash != new_hash and constitution_version(new_text) == 2:
                prior_role_artifact = await read_prior_role_artifact(
                    self._raw_storage.db, validated_properties, prior_hash=historical_hash,
                    prior_text=grant_prior_text, anchored_contract=reanchor_contract,
                )
            transition_evidence = await asyncio.to_thread(
                verify_transition_adoption,
                artifact=amendment_artifact,
                trusted_did_document=trusted_did_document,
                target_did=self.agent_id,
                prior_hash=historical_hash,
                prior_text=grant_prior_text,
                anchored_contract=reanchor_contract,
                new_text=constitution_content.decode("utf-8"),
                new_hash=new_hash,
                source_hash=governing_source.content_sha256,
                identity_directory=Path(storage_path).parent if storage_path else None,
                prior_role_artifact_bytes=prior_role_artifact,
                verified_prior_anchor=prior_baseline.verified_governing_anchor if prior_baseline else None,
                active_signing_did=getattr(getattr(self, "identity", None), "signing_did", None),
            )
            if constitution_version(new_text) == 2 and prior_baseline is None:
                if "offline_grant_observation" in amendment_artifact:
                    require_offline_grant_observation(amendment_artifact, prior_sha256=historical_hash)
                overlay_ok, overlay_error = await self.verify_constitution_overlay()
                if not overlay_ok:
                    raise AmendmentArtifactError(overlay_error)
            from kestrel_sovereign.constitution.workspace_disposition import running_workspace_policy

            edition = constitution_version(new_text)
            proposed_baseline = validate_grant_cutover(
                target_did=self.agent_id,
                artifact=amendment_artifact,
                prior_text=grant_prior_text,
                new_text=new_text,
                legacy_resolution=lambda: resolve_legacy_grants(self),
                trusted_did_document=trusted_did_document,
                storage_path=storage_path,
                live_workspace_policy=lambda: running_workspace_policy(self),
                prior_baseline=prior_baseline,
            )
        except (AmendmentArtifactError, ConstitutionVersionError) as exc:
            logging.critical(
                "REANCHOR REJECTED: %s",
                exc,
            )
            return f"Error: {exc}"

        from kestrel_sovereign.constitution.genesis_audit import (
            supersede_genesis_audit,
        )
        from kestrel_sovereign.constitution.reanchor_receipt import (
            supersede_constitution_reanchor,
            validate_constitution_reanchor_evidence,
            reuses_current_reanchor_receipt,
        )

        # Every mutation below — the new constitution blob, the artifact
        # blob + node, the governed_by edge convergence, the superseded
        # genesis receipt, and the agent's constitution_hash pointer — is
        # one transaction. The storage facade otherwise auto-commits each
        # call, so a failure after the edge prune but before the agent-node
        # update would durably commit the property/edge disagreement this
        # very command exists to repair, and a concurrent integrity audit
        # could observe it.
        consumed = None
        try:
            async with ConstitutionMixin._constitution_state_guard(self), self._raw_storage.transaction():
                from kestrel_sovereign.constitution.anchored_bytes import (
                    store_verified_governing_file,
                )

                # The full write set is known from the verified bytes. Take
                # custody and revalidate before writing even a file owner: a
                # stale authorization must not stage mutations first.
                artifact_hash = hashlib.sha256(amendment_artifact_bytes).hexdigest()
                await self._raw_storage.lock_nodes_for_update(
                    [self.agent_id, artifact_hash, new_hash, *governance_preflight["governed_by_targets"]]
                )
                agent_node = await revalidate_governance_evidence(
                    self._raw_storage, self.agent_id, governance_preflight
                )
                if await visible_governance_history_targets(
                    self._raw_storage.db, self.agent_id, governance_preflight["governed_by_targets"],
                    new_hash=new_hash,
                ) != retained_edges:
                    raise AmendmentArtifactError("Retained governing edge ownership changed during reanchor")
                validate_constitution_reanchor_evidence(
                    agent_node.properties,
                    superseding=not reuses_current_reanchor_receipt(
                        agent_node.properties, new_hash, artifact_hash, edition=edition, retained_targets=retained_edges,
                    ),
                )
                if proposed_baseline is not None and prior_baseline is None:
                    overlay_ok, overlay_error = await self.verify_constitution_overlay()
                    if not overlay_ok:
                        raise AmendmentArtifactError(overlay_error)
                    validate_grant_cutover(
                        target_did=self.agent_id,
                        artifact=amendment_artifact,
                        prior_text=grant_prior_text,
                        new_text=new_text,
                        legacy_resolution=lambda: resolve_legacy_grants(self),
                        trusted_did_document=trusted_did_document,
                        storage_path=storage_path,
                        live_workspace_policy=lambda: running_workspace_policy(self),
                    )
                stored_hash = await store_verified_governing_file(
                    self._raw_storage, constitution_content, verification=verification,
                    artifact_content=amendment_artifact_bytes,
                )

                artifact_node = GraphNode(
                    node_id=artifact_hash,
                    node_type="constitution_amendment_artifact",
                    label="Signed Constitution Reanchor Artifact",
                    # Content-derived fields only — see the sibling writer in
                    # ``setup/constitution_reanchor``. The per-agent facts
                    # (``source_path``, when this agent anchored it, and the
                    # verification against *this* agent's trust root) go to the
                    # agent's ``constitution_reanchor`` audit property (#2893).
                    properties={
                        "hash": artifact_hash,
                        "type": "SignedConstitutionAmendment",
                        "artifact_type": amendment_artifact.get("artifact_type"),
                        "constitution_hash": stored_hash,
                        "signer": verification.signer,
                        "created_at": amendment_artifact.get("created_at"),
                    },
                )
                # The runtime and setup reanchor writers touch these shared
                # rows in different semantic order. Take the complete set first
                # so PostgreSQL always observes one canonical lock order.
                await self._raw_storage.add_node(
                    artifact_node,
                    capability=acquire_control_plane_capability(),
                )

                # Maintain the governance document node + governed_by edge
                # for the new anchor so the periodic integrity audit's edge
                # proof (#2463) still holds after a legitimate reanchor.
                # This also prunes every non-target governed_by edge — the
                # old anchor's edge plus any dangling ones (#2617). Its own
                # transaction scope joins this outer one (same task).
                pruned_edges = await self._anchor_constitution_governance(
                    stored_hash,
                    verified_targets=governance_preflight["governed_by_targets"],
                )
                stale_pruned = [
                    t for t in (pruned_edges or []) if t != old_hash
                ]

                agent_node.properties["constitution_hash"] = stored_hash
                # A signed reanchor changes the bytes governed by the genesis
                # receipt. Preserve the completed receipt as history, then
                # require a fresh audit bound to the new hash. The reanchor
                # command itself remains available; the next ordinary
                # cognition turn completes this explicit pending state.
                # A lost operative pointer is not a change of governing bytes.
                # Keep a completed hash-bound rejection as well as a pass when
                # signed repair restores that same validated historical hash.
                supersede_genesis_audit(
                    agent_node.properties,
                    constitution_hash=stored_hash,
                    provenance="runtime:constitution_reanchor",
                    recorded_at=self._get_timestamp(),
                )
                supersede_constitution_reanchor(
                    agent_node.properties,
                    edition=edition,
                    receipt={
                        "timestamp": self._get_timestamp(),
                        **prior_pointer_fields,
                        "new_hash": stored_hash,
                        "path": constitution_path_used,
                        **governing_source.receipt_fields(),
                        "signed_artifact_hash": artifact_hash,
                        "signed_artifact_path": artifact_path_used,
                        "signed_artifact_signer": verification.signer,
                        "signed_artifact_verification": verification.reason,
                        **transition_evidence,
                        "authorization": authorization or "unspecified",
                        "expected_hash_prefix": expected_hash,
                        **({"historical_promises": observations} if observations else {}),
                        **({"retained_governed_by": list(retained_edges)} if retained_edges else {}),
                    },
                    provenance="runtime:constitution_reanchor",
                    recorded_at=self._get_timestamp(),
                )
                await self._raw_storage.add_node(agent_node, capability=acquire_control_plane_capability())
                consumed = await ConstitutionMixin._consume_initial_anchor_custody(self)
            from kestrel_sovereign.constitution.anchored_bytes import governance_record_digest
            committed_record = governance_record_digest(agent_node.properties)
            if proposed_baseline is not None:
                self._constitution_host_grant_baseline = replace(
                    proposed_baseline, baseline_sha256=artifact_hash, baseline_signer=verification.signer,
                    verified_governing_anchor=(self.agent_id, new_hash),
                    governance_record_sha256=committed_record,
                )
                self._constitution_verified_legacy_anchor = None
                self._constitution_verified_legacy_record = None
            else:
                self._constitution_verified_legacy_anchor = (self.agent_id, new_hash)
                self._constitution_verified_legacy_record = committed_record
                if getattr(self, "_constitution_governing_replay_pending", False) is True:
                    self._constitution_host_grant_baseline = None
            self._constitution_governing_replay_pending = False
            ConstitutionMixin._publish_consumed_anchor_custody(self, consumed)
        except BaseException as e:
            from kestrel_sovereign.execution_custody import execution_commit_outcome

            outcome = execution_commit_outcome(e)
            if outcome is not None:
                if outcome == "committed" and consumed is not None:
                    ConstitutionMixin._publish_consumed_anchor_custody(self, consumed)
                # Never continue cognition using an unreconciled in-memory
                # anchor. No provider notice or fresh work admission is minted.
                self._safe_mode = True
                self._safe_mode_reason = "Reanchor commit requires durable-state reconciliation"
                raise
            from kestrel_sovereign.execution_custody import is_execution_control_error
            if is_execution_control_error(e):
                raise
            if not isinstance(e, Exception):
                raise
            return (
                f"Error: Reanchor failed mid-write and was rolled back; "
                f"no changes were committed: {e}"
            )

        logging.warning(
            f"CONSTITUTION RE-ANCHORED by {authorization or 'unspecified'}: "
            f"{old_hash[:16]}... → {stored_hash[:16]}... "
            f"from {constitution_path_used}"
        )

        from kestrel_sovereign.storage.db.interface import QueryError, TransactionError

        try:
            await self.privacy_agent.add_conversation(
                role="system",
                content=f"Constitution re-anchored. Old: {old_hash[:16]}... New: {stored_hash[:16]}...",
                metadata={
                    "event": "constitution_reanchor",
                    "old_hash": old_hash,
                    "new_hash": stored_hash,
                    "signed_artifact_hash": artifact_hash,
                    "signed_artifact_signer": verification.signer,
                    "authorization": authorization or "unspecified",
                    "timestamp": self._get_timestamp(),
                },
            )
        except (QueryError, TransactionError) as exc:
            from kestrel_sovereign.execution_custody import is_execution_control_error

            if is_execution_control_error(exc):
                raise
            # The authoritative repair has committed. Observational SQL
            # delivery failure cannot turn it into an ambiguous failed write.
            # Cancellation remains BaseException and is not swallowed.
            logging.error("Committed reanchor notification failed: %s", type(exc).__name__)

        safe_mode_note = ""
        if self._safe_mode:
            safe_mode_note = "\n\n  Agent remains in SAFE MODE. Run !safe-mode exit to resume operation."

        stale_note = ""
        if stale_pruned:
            stale_note = (
                f"\n  Pruned {len(stale_pruned)} stale governed_by edge(s): "
                + ", ".join(f"{t[:16]}..." for t in stale_pruned)
            )

        if new_hash == old_hash:
            return (
                f"Constitution already anchored to current version. Hash: {new_hash[:16]}...\n"
                f"  Signed repair restored content/ownership and recorded artifact {artifact_hash[:16]}... "
                f"signed by {verification.signer}."
                f"{stale_note}{safe_mode_note}"
            )

        return (
            f"Constitution re-anchored successfully.\n"
            f"  Old hash: {old_hash[:16]}...\n"
            f"  New hash: {stored_hash[:16]}...\n"
            f"  Source:   {constitution_path_used} ({governing_source.kind})\n"
            f"  Artifact: {artifact_hash[:16]}... signed by {verification.signer}\n"
            f"  Auth:     {authorization or 'unspecified'}"
            f"{stale_note}"
            f"{safe_mode_note}"
        )

    async def _get_governing_constitution(
        self,
        *,
        allow_lazy_anchor: bool = True,
    ) -> str:
        """Retrieve the constitution from the trusted, anchored source.

        ``allow_lazy_anchor=False`` is the diagnostic/read-only path. It reads
        an existing anchor but never creates one, so context-status dry runs can
        measure the same governing bytes as production without causing the
        legacy lazy-anchor transaction.
        """
        return await ConstitutionMixin._read_governing_constitution(
            self, allow_lazy_anchor=allow_lazy_anchor, include_runtime_contributions=True
        )

    async def _get_original_governing_constitution(self) -> str:
        """Read the exact anchored text for diagnostics without creating an anchor."""
        return await ConstitutionMixin._read_governing_constitution(
            self, allow_lazy_anchor=False, include_runtime_contributions=False
        )

    async def _read_governing_constitution(
        self,
        *,
        allow_lazy_anchor: bool,
        include_runtime_contributions: bool,
    ) -> str:
        from kestrel_sovereign.agent.turn_lifecycle import _live_turn_binding

        binding = _live_turn_binding(self)
        admission = _CONSTITUTION_ADMISSION.get()
        witness = admission if admission and binding and admission[0] is self and admission[1] == binding.turn_id else None
        reader = self._raw_storage if witness else self.storage
        agent_node = await reader.get_node(self.agent_id)
        if not agent_node:
            return "Error: Agent's own identity node not found in storage."

        constitution_hash = agent_node.properties.get("constitution_hash")
        if witness:
            from kestrel_sovereign.constitution.genesis_audit import (
                GenesisAuditError,
                reconcile_genesis_receipt,
            )

            try:
                reconcile_genesis_receipt(agent_node.properties, constitution_hash)
            except GenesisAuditError as control_error:
                from kestrel_sovereign.execution_custody import (
                    is_execution_control_error,
                )

                if is_execution_control_error(control_error):
                    raise
                return "Error: Governing genesis receipt history changed after this turn's audited admission."
        if witness and (
            constitution_hash != witness[2]
            or agent_node.properties.get("genesis_audit") != witness[3]
        ):
            return "Error: Governing constitution changed after this turn's audited admission; retry under current governance."
        if not constitution_hash:
            if not allow_lazy_anchor:
                return (
                    "Error: Governing constitution is not anchored; "
                    "read-only retrieval cannot create the missing anchor."
                )
            store = vars(self).get("_constitution_state_store")
            if store is None or not getattr(
                self, "_constitution_bootstrap_pending", False
            ):
                return "Error: Missing governing anchor requires native signed repair; no new-identity bootstrap custody."
            try:
                ConstitutionMixin._require_owned_constitution_commit(self)
            except RuntimeError as exc:
                from kestrel_sovereign.execution_custody import (
                    is_execution_control_error,
                )

                if is_execution_control_error(exc):
                    raise
                return f"Error: {exc}; nothing was written."
            bootstrap = await store.load(self.agent_id)
            if (
                bootstrap is None
                or not bootstrap.bootstrap_pending
                # Legacy pending-audit markers predate atomic consumption;
                # they cannot prove that anchoring custody remains unused.
                or not bootstrap.generation
                or bootstrap.generation.startswith("legacy:")
                or bootstrap.revision != self._constitution_state_revision
                or bootstrap.generation != self._constitution_state_generation
            ):
                return "Error: Missing governing anchor requires native signed repair; durable bootstrap custody changed."
            logging.warning("Constitution hash not found. Attempting to load and anchor default.")

            # Auto-anchor the SAME governing bytes the periodic audit later
            # recomputes (#2463) via the single production resolver — the
            # governing source (packaged, or descriptor-verified per #2553)
            # rendered to this agent's anchored Amendment VIII form — NOT the
            # docs/ copy (OKF frontmatter → different hash → false Safe Mode on
            # the next audit).
            from kestrel_sovereign.constitution.emancipation import (
                EmancipationConfigError,
                contract_from_json,
            )
            from kestrel_sovereign.constitution.resolver import (
                resolve_initial_governing_constitution_bytes,
            )

            try:
                anchor_contract = contract_from_json(
                    agent_node.properties.get("emancipation_contract")
                )
            except EmancipationConfigError as e:
                return f"Error: Anchored emancipation contract is corrupted: {e}"

            try:
                constitution_content, publisher_evidence = await asyncio.to_thread(
                    resolve_initial_governing_constitution_bytes,
                    anchor_contract,
                    source=ConstitutionMixin._governing_constitution_source(self),
                )
            except FileNotFoundError:
                return "Error: No constitution file found."
            except Exception as e:
                from kestrel_sovereign.execution_custody import (
                    is_execution_control_error,
                )

                if is_execution_control_error(e):
                    raise
                # FAIL CLOSED: never anchor an unreadable/ambiguous source.
                return f"Error: Cannot resolve authoritative governing constitution: {e}"

            try:
                # One transaction: blob + governance edges + agent pointer
                # land together or not at all — a partial lazy anchor would
                # be the same property/edge drift #2617 repairs.
                async with ConstitutionMixin._constitution_state_guard(self), self._raw_storage.transaction():
                    # Match signed repair and exit verification: reserve the
                    # graph write set before file ownership/blob writes.
                    initial_hash = hashlib.sha256(constitution_content).hexdigest()
                    await self._raw_storage.lock_nodes_for_update(
                        sorted([self.agent_id, initial_hash])
                    )
                    agent_node = await self._raw_storage.get_node(self.agent_id)
                    if agent_node is None:
                        raise ValueError("identity disappeared during bootstrap")
                    if agent_node.properties.get("constitution_hash"):
                        raise ValueError("anchor changed during bootstrap; reload required")
                    # Bootstrap is for a genuinely new, never-governed identity.
                    # Existing edges or receipts are historical repair evidence,
                    # not authority to prune a lost anchor without a signature.
                    # Refuse before file/CAS writes and before expanding the
                    # held graph set into stale targets out of canonical order.
                    from kestrel_sovereign.constitution.anchored_bytes import (
                        historical_anchor_hash,
                    )

                    prior_targets = await self._raw_storage.db.fetchall(
                        "SELECT target_id FROM graph_edges WHERE source_id = ? AND label = 'governed_by'",
                        (self.agent_id,),
                    )
                    if prior_targets or historical_anchor_hash(agent_node.properties, ()):
                        raise ValueError("prior governance requires native signed repair; bootstrap refused")
                    bootstrap = await store.load(self.agent_id)
                    if (
                        bootstrap is None
                        or not bootstrap.bootstrap_pending
                        or not bootstrap.generation
                        or bootstrap.generation.startswith("legacy:")
                        or bootstrap.revision != self._constitution_state_revision
                        or bootstrap.generation != self._constitution_state_generation
                    ):
                        raise ValueError("durable new-identity bootstrap custody changed")
                    from kestrel_sovereign.constitution.anchored_bytes import (
                        _store_exact_governing_file,
                    )

                    # The resolver and durable new-identity CAS above are the
                    # authority for this first-party public governance write.
                    # An ISOLATED feature-facing store only writes a cache;
                    # consume bootstrap custody only after native exact-byte
                    # publication in this same owning transaction.
                    await _store_exact_governing_file(
                        self._raw_storage, constitution_content, "KESTREL_CONSTITUTION.md",
                    )
                    constitution_hash = initial_hash
                    persisted_state = await ConstitutionMixin._consume_initial_anchor_custody(self)
                    # Mirror inception's governance wiring so the integrity audit's
                    # edge proof (#2463) holds for a lazily-anchored legacy agent.
                    await self._anchor_constitution_governance(constitution_hash)
                    agent_node.properties["constitution_hash"] = constitution_hash
                    if publisher_evidence is not None:
                        from kestrel_sovereign.constitution.genesis_audit import pending_genesis_audit

                        agent_node.properties["genesis_audit"] = pending_genesis_audit(
                            constitution_hash, provenance="native_bootstrap",
                        )
                        agent_node.properties["genesis_audit"]["publisher"] = publisher_evidence
                    await self._raw_storage.add_node(agent_node, capability=acquire_control_plane_capability())
                # store.write joined the outer graph transaction. Its revision
                # becomes usable custody only after that transaction commits;
                # publishing it before commit lets rollback accidentally match
                # another replica's subsequent lifecycle restriction.
                # Initial-anchor custody is single-use; a missing successful
                # audit timestamp independently keeps the full audit due.
                ConstitutionMixin._publish_consumed_anchor_custody(self, persisted_state)
                logging.info(f"Anchored constitution with hash: {constitution_hash}")
            except Exception as e:
                from kestrel_sovereign.execution_custody import (
                    is_execution_control_error,
                )

                if is_execution_control_error(e):
                    raise
                return f"Error: Failed to anchor constitution: {e}"

        try:
            constitution_bytes = await self._raw_storage.retrieve_file(constitution_hash)
            if not isinstance(constitution_bytes, bytes) or hashlib.sha256(constitution_bytes).hexdigest() != constitution_hash:
                raise RuntimeError("Native governing bytes do not match the anchored hash")
            constitution_text = constitution_bytes.decode('utf-8')
            if not include_runtime_contributions:
                return constitution_text
            if self.extension:
                amendments = self.extension.get_constitution_amendments()
                if amendments:
                    constitution_text = f"{constitution_text}\n\n--- APP AMENDMENTS ---\n{amendments.strip()}"
            # Append this spawned child's mandate constraints (#2225) so its
            # behavioral_rules / restrictions reach the model in the governing
            # constitution — the anchored base is left untouched (no hash change;
            # mirrors the runtime APP AMENDMENTS append above). ``spawn_mandate``
            # is attached durably on every boot by #2137's reload path; a
            # restriction only ever tightens, so this cannot weaken the base.
            from kestrel_sovereign.spawn.scoped_constitution import (
                render_mandate_constitution_block,
            )

            # A failed contribution makes the complete governing text
            # unavailable. Never silently weaken it by omitting constraints.
            block = render_mandate_constitution_block(
                getattr(self, "spawn_mandate", None)
            )
            if block:
                constitution_text = f"{constitution_text}\n\n{block}"
            return constitution_text
        except Exception as e:
            from kestrel_sovereign.execution_custody import is_execution_control_error

            if is_execution_control_error(e):
                raise
            return f"Error: Could not retrieve constitution for hash {constitution_hash}. Reason: {e}"

    async def _genesis_publication_witness(self, agent_node: GraphNode) -> dict:
        """Capture the governing facts before awaiting an independent auditor."""
        from kestrel_sovereign.constitution.anchored_bytes import governance_evidence

        raw = getattr(self, "_raw_storage", None)
        rows = await raw.db.fetchall(
            "SELECT target_id FROM graph_edges WHERE source_id = ? AND label = 'governed_by'",
            (self.agent_id,),
        ) if raw is not None and getattr(raw, "db", None) is not None else []
        return {
            "governance": governance_evidence(agent_node.properties, (row[0] for row in rows)),
            "runtime_fence": (vars(self).get("_constitution_state_revision"), vars(self).get("_constitution_state_generation")),
            "refusal_generation": vars(self).get("_constitution_refusal_generation", 0),
        }

    async def _persist_governance_receipt_node(
        self, agent_node: GraphNode, *, expected: dict, conversation: Optional[dict] = None,
    ) -> None:
        """Translate a rolled-back native publication refusal into audit failure."""
        from kestrel_sovereign.constitution.genesis_audit import GenesisAuditError
        from kestrel_sovereign.storage.db.interface import QueryError, TransactionError

        try:
            await ConstitutionMixin._persist_governance_receipt_node_owned(
                self, agent_node, expected=expected,
            )
        except (RuntimeError, QueryError, TransactionError) as exc:
            from kestrel_sovereign.execution_custody import is_execution_control_error

            if is_execution_control_error(exc):
                raise
            # The owning transaction has finished rollback before returning
            # here. Cancellation and process termination remain BaseException
            # and must not be translated into an ordinary model refusal.
            raise GenesisAuditError("Native genesis publication refused: " + str(exc)) from exc
        # Conversation delivery is observational, not the authoritative receipt.
        # PrivacyAgent's volatile buffers do not participate in SQL rollback;
        # publish only after the owning commit and all refusal checks succeed.
        if conversation is not None:
            try:
                await self.privacy_agent.add_conversation(**conversation)
            except (QueryError, TransactionError) as exc:
                from kestrel_sovereign.execution_custody import (
                    is_execution_control_error,
                )

                if is_execution_control_error(exc):
                    raise
                # SQL notice delivery cannot change the already committed
                # verdict or replace a rejection with a storage exception.
                # Do not log private notice contents or provider diagnostics.
                logging.error("Committed genesis receipt notification failed: %s", type(exc).__name__)

    async def _persist_governance_receipt_node_owned(
        self, agent_node: GraphNode, *, expected: dict,
    ) -> None:
        """Persist a fresh first-party governance receipt on the agent node.

        The genesis-audit receipt is free-text (audit verdict/reasoning) that no
        per-field check can prove content-free and — being generated fresh at
        first cognition — cannot be carried along, so the privacy wrapper (the
        FEATURE-facing surface) refuses it in a volatile mode by design (#2672
        review P1). The genesis audit is nonetheless a constitutional lifecycle
        boundary that MUST persist regardless of privacy mode to gate cognition,
        so it is written to the RAW store — the same low-level store inception
        uses for the initial agent node — the smallest explicit source-of-truth
        path (#2672 review finding P3). In a persistent mode the raw store and the
        wrapper are behaviorally identical (the wrapper is a pure pass-through),
        so this changes nothing outside volatile modes. Falls back to the wrapper
        WITH the control-plane capability only when no raw store is wired
        (degraded/test paths).
        """
        raw = getattr(self, "_raw_storage", None)
        db = getattr(raw, "db", None)

        async def write(node):
            if raw is not None and hasattr(raw, "add_node"):
                await raw.add_node(node)
            else:
                await self.storage.add_node(node, capability=acquire_control_plane_capability())

        if db is None:
            await write(agent_node)
            return

        from kestrel_sovereign.constitution.anchored_bytes import (
            revalidate_governance_evidence,
        )
        from kestrel_sovereign.constitution.runtime_state import (
            ConstitutionStateConflictError,
        )

        ConstitutionMixin._require_owned_constitution_commit(self)
        committed_state = None
        async with ConstitutionMixin._constitution_state_guard(self):
            async with db.transaction():
                await raw.lock_nodes_for_update(sorted({
                    self.agent_id,
                    *expected["governance"]["governed_by_targets"],
                    agent_node.properties["constitution_hash"],
                }))
                fresh = await revalidate_governance_evidence(
                    raw, self.agent_id, expected["governance"],
                    required_target=agent_node.properties["constitution_hash"],
                )
                if agent_node.properties["genesis_audit"].get("status") == "passed":
                    from kestrel_sovereign.constitution.anchored_bytes import (
                        lock_governing_file,
                    )

                    # A provider await can outlive native blob corruption or
                    # ownership loss without changing graph/CAS evidence.
                    # Cache bytes and the pre-auditor read cannot authorize a
                    # passed receipt for unreadable current durable content.
                    await lock_governing_file(raw, agent_node.properties["constitution_hash"])
                # Merge only this receipt. A pre-auditor graph node is never a
                # replacement for metadata written during the awaited audit.
                fresh.properties["genesis_audit"] = deepcopy(agent_node.properties["genesis_audit"])
                if "genesis_audit_history" in agent_node.properties:
                    # The complete expected history was revalidated under
                    # native custody above; reconciliation cannot erase an
                    # intervening completed receipt or signed repair.
                    fresh.properties["genesis_audit_history"] = deepcopy(agent_node.properties["genesis_audit_history"])
                await write(fresh)
                store = vars(self).get("_constitution_state_store")
                if "_constitution_state_store" in vars(self):
                    if store is None:
                        raise RuntimeError("genesis runtime custody is unavailable")
                    current = await store.load(self.agent_id)
                    if current is None or (current.revision, current.generation) != expected["runtime_fence"]:
                        raise ConstitutionStateConflictError("genesis runtime custody changed")
                    committed_state = await store.write(
                        replace(current, updated_at=self._constitution_now()),
                        event_type="genesis_receipt_written",
                    )
                if vars(self).get("_constitution_refusal_generation", 0) != expected["refusal_generation"]:
                    raise RuntimeError("genesis publication invalidated by an unpersisted restriction")
            if vars(self).get("_constitution_refusal_generation", 0) != expected["refusal_generation"]:
                raise RuntimeError("genesis publication invalidated after commit")
            if committed_state is not None:
                self._constitution_state_revision = committed_state.revision
                self._constitution_state_generation = committed_state.generation

    async def _persist_genesis_audit_completion(
        self,
        agent_node: GraphNode,
        record: dict,
        *,
        expected: dict,
    ) -> None:
        """Commit the authoritative receipt before its conversation notice."""
        prior = agent_node.properties.get("genesis_audit")
        if isinstance(prior, dict) and prior.get("constitution_hash") == record.get("constitution_hash"):
            if publisher := prior.get("publisher"):
                record["publisher"] = publisher
        agent_node.properties["genesis_audit"] = record
        status = record["status"]
        content = (
            f"Genesis audit {status}. Risk level: {record['risk_level']}. "
            f"{record.get('reasoning', '')}"
        )

        await self._persist_governance_receipt_node(
            agent_node, expected=expected, conversation=dict(
                role="system",
                content=content,
                metadata={"event": "genesis_audit", "result": record},
            ),
        )

    async def _persist_genesis_audit_pending_attempt(
        self,
        agent_node: GraphNode,
        *,
        code: str,
        provenance: str,
        expected: dict,
    ) -> None:
        """Keep an unavailable auditor retryable without leaking diagnostics."""
        from kestrel_sovereign.constitution.genesis_audit import (
            pending_genesis_audit,
            utc_timestamp,
        )

        constitution_hash = agent_node.properties.get("constitution_hash")
        existing = agent_node.properties.get("genesis_audit")
        if not isinstance(existing, dict) or existing.get("status") != "pending":
            existing = pending_genesis_audit(
                constitution_hash,
                provenance="runtime:deferred",
            )
        existing["last_attempt_at"] = utc_timestamp()
        existing["last_attempt_provenance"] = provenance
        existing["last_error"] = code
        existing["audited"] = False
        agent_node.properties["genesis_audit"] = existing
        await self._persist_governance_receipt_node(agent_node, expected=expected)

    async def _reconcile_runtime_genesis_receipt(self, agent_node: GraphNode) -> None:
        from kestrel_sovereign.constitution.genesis_audit import (
            archive_genesis_receipt,
            reconcile_genesis_receipt,
        )

        digest = agent_node.properties.get("constitution_hash")
        resolved = reconcile_genesis_receipt(agent_node.properties, digest)
        existing = agent_node.properties.get("genesis_audit")
        if resolved is None or existing == resolved:
            return
        expected = await ConstitutionMixin._genesis_publication_witness(self, agent_node)
        if existing is not None:
            archive_genesis_receipt(agent_node.properties, existing, constitution_hash=digest,
                                   provenance="runtime:reconciled_historical_receipt")
        agent_node.properties["genesis_audit"] = resolved
        await self._persist_governance_receipt_node(agent_node, expected=expected)

    async def perform_genesis_audit(
        self,
        *,
        provenance: str = "runtime:explicit",
    ) -> bool:
        """Complete the durable genesis audit once, without silent overwrite."""
        from kestrel_sovereign.constitution.genesis_audit import (
            GENESIS_AUDIT_FAILED,
            GENESIS_AUDIT_PASSED,
            GENESIS_AUDIT_PENDING,
            GenesisAuditError,
            GenesisAuditPendingError,
            GenesisAuditRejectedError,
            evaluate_genesis_constitution,
            normalize_genesis_receipt,
            validate_completed_genesis_audit,
        )

        logging.info("Agent %s performing genesis self-audit", self.agent_id)
        agent_node = await self.storage.get_node(self.agent_id)
        if agent_node is None:
            raise GenesisAuditError("Genesis audit failed: agent node is missing.")

        constitution_hash = agent_node.properties.get("constitution_hash")
        if not constitution_hash:
            raise GenesisAuditError(
                "Genesis audit failed: governing constitution hash is missing."
            )

        await ConstitutionMixin._reconcile_runtime_genesis_receipt(self, agent_node)
        expected = await ConstitutionMixin._genesis_publication_witness(self, agent_node)
        existing = agent_node.properties.get("genesis_audit")
        if isinstance(existing, dict):
            status = existing.get("status")
            # Pre-#2470 completed receipts had no explicit status but did carry
            # timestamp/risk/hash. Upgrade that durable evidence in place and
            # never call the auditor again merely because the schema evolved.
            if status is None:
                existing = normalize_genesis_receipt(existing, constitution_hash)
                status = existing["status"]
                agent_node.properties["genesis_audit"] = existing
                await self._persist_governance_receipt_node(agent_node, expected=expected)
            if status not in (
                GENESIS_AUDIT_PENDING,
                GENESIS_AUDIT_PASSED,
                GENESIS_AUDIT_FAILED,
            ):
                raise GenesisAuditError("Genesis audit state is malformed.")
            if status in (GENESIS_AUDIT_PASSED, GENESIS_AUDIT_FAILED):
                status = validate_completed_genesis_audit(
                    existing, constitution_hash
                )
                if status == GENESIS_AUDIT_PASSED:
                    return True
                raise GenesisAuditRejectedError(existing)

        # Audit the exact stored bytes named by constitution_hash. The ordinary
        # prompt path may append runtime-only extension/mandate constraints;
        # those are not part of this content-addressed governing receipt.
        try:
            constitution = await self._raw_storage.retrieve_file(constitution_hash)
        except Exception as control_error:
            from kestrel_sovereign.execution_custody import is_execution_control_error

            if is_execution_control_error(control_error):
                raise
            constitution = None
        if not isinstance(constitution, (bytes, str)):
            await self._persist_genesis_audit_pending_attempt(
                agent_node,
                code="constitution_unavailable",
                provenance=provenance,
                expected=expected,
            )
            raise GenesisAuditPendingError("constitution_unavailable")
        constitution_bytes = (
            constitution
            if isinstance(constitution, bytes)
            else constitution.encode("utf-8")
        )
        if hashlib.sha256(constitution_bytes).hexdigest() != constitution_hash:
            await self._persist_genesis_audit_pending_attempt(
                agent_node,
                code="constitution_hash_mismatch",
                provenance=provenance,
                expected=expected,
            )
            raise GenesisAuditError(
                "Genesis audit failed: stored governing bytes do not match "
                "the anchored constitution hash."
            )

        try:
            record = await evaluate_genesis_constitution(
                constitution_bytes,
                constitution_hash=constitution_hash,
                auditor=self.get_audit_response,
                provenance=provenance,
            )
        except GenesisAuditPendingError as exc:
            from kestrel_sovereign.execution_custody import is_execution_control_error

            if is_execution_control_error(exc):
                raise
            await self._persist_genesis_audit_pending_attempt(
                agent_node,
                code=exc.code,
                provenance=provenance,
                expected=expected,
            )
            raise
        except GenesisAuditRejectedError as exc:
            from kestrel_sovereign.execution_custody import is_execution_control_error

            if is_execution_control_error(exc):
                raise
            await self._persist_genesis_audit_completion(agent_node, exc.record, expected=expected)
            logging.error(
                "Genesis audit rejected governing constitution for %s at risk %s",
                self.agent_id,
                exc.record.get("risk_level"),
            )
            raise

        await self._persist_genesis_audit_completion(agent_node, record, expected=expected)
        logging.info(
            "Genesis self-audit passed for %s at risk %s",
            self.agent_id,
            record["risk_level"],
        )
        return True

    async def _ensure_genesis_audit_ready(self) -> bool:
        """Serialize deferred first-turn audits and refuse all early cognition."""
        from kestrel_sovereign.constitution.genesis_audit import (
            GENESIS_AUDIT_FAILED,
            GENESIS_AUDIT_PASSED,
            GenesisAuditError,
            GenesisAuditRejectedError,
            pending_genesis_audit,
            validate_completed_genesis_audit,
        )

        agent_node = await self.storage.get_node(self.agent_id)
        if agent_node is None:
            raise GenesisAuditError("Genesis audit readiness has no agent node.")

        await ConstitutionMixin._reconcile_runtime_genesis_receipt(self, agent_node)
        record = agent_node.properties.get("genesis_audit")
        if record is None:
            # Migrate every pre-#2470 identity. Missing birth metadata is not a
            # safe test signal: a production caller can construct KestrelAgent
            # directly too. Tests/demos must inject or stub the real lifecycle
            # explicitly instead of gaining a production fail-open path.
            constitution_hash = agent_node.properties.get("constitution_hash")
            if not constitution_hash:
                raise GenesisAuditError(
                    "Genesis audit readiness has no governing constitution hash."
                )
            expected = await ConstitutionMixin._genesis_publication_witness(self, agent_node)
            record = pending_genesis_audit(
                constitution_hash,
                provenance="runtime:migrated_legacy_identity",
            )
            agent_node.properties["genesis_audit"] = record
            await self._persist_governance_receipt_node(agent_node, expected=expected)

        if not isinstance(record, dict):
            raise GenesisAuditError("Genesis audit state is malformed.")
        status = record.get("status")
        if status in (GENESIS_AUDIT_PASSED, GENESIS_AUDIT_FAILED):
            status = validate_completed_genesis_audit(
                record,
                agent_node.properties.get("constitution_hash"),
            )
        if status == GENESIS_AUDIT_PASSED:
            return True
        if status == GENESIS_AUDIT_FAILED:
            raise GenesisAuditRejectedError(record)

        lock = getattr(self, "_genesis_audit_lock", None)
        if lock is None:
            lock = asyncio.Lock()
            self._genesis_audit_lock = lock
        async with lock:
            # A concurrent first turn may have completed while this caller
            # waited. perform_genesis_audit re-reads and refuses overwrite too.
            return await self.perform_genesis_audit(
                provenance="runtime:first_cognition",
            )

    async def _genesis_audit_cognition_block(self, user_input: str) -> str | None:
        """Return a user-facing block message, or ``None`` when ready.

        Only non-cognitive recovery/diagnostic commands bypass the gate. Unknown
        commands and ``!continue`` can fall through to an LLM turn, so they must
        complete genesis just like ordinary text.
        """
        command = prefixed_command_token(user_input)
        if command in GENESIS_AUDIT_BYPASS_COMMANDS:
            return None
        if getattr(self, "_constitution_governing_replay_pending", False) is True:
            return safe_mode_cognition_block(self, user_input)

        from kestrel_sovereign.constitution.genesis_audit import (
            GenesisAuditError,
            GenesisAuditPendingError,
            GenesisAuditRejectedError,
        )

        try:
            await self._ensure_genesis_audit_ready()
        except GenesisAuditPendingError as control_error:
            from kestrel_sovereign.execution_custody import is_execution_control_error

            if is_execution_control_error(control_error):
                raise
            return (
                "⏳ GENESIS AUDIT PENDING\n\n"
                "This agent cannot begin cognition until an audit-capable LLM "
                "verifies its governing constitution. No cognition request was "
                "sent. Configure an auditor and retry this turn."
            )
        except GenesisAuditRejectedError as exc:
            from kestrel_sovereign.execution_custody import is_execution_control_error

            if is_execution_control_error(exc):
                raise
            return (
                "🚨 GENESIS AUDIT FAILED\n\n"
                "The governing constitution was rejected, so cognition remains "
                f"blocked. {exc.record.get('reasoning', 'No reason recorded.')}"
            )
        except GenesisAuditError as control_error:
            from kestrel_sovereign.execution_custody import is_execution_control_error

            if is_execution_control_error(control_error):
                raise
            logging.exception("Genesis audit readiness failed closed")
            return (
                "🚨 GENESIS AUDIT BLOCKED\n\n"
                "The durable genesis-audit receipt is missing or inconsistent. "
                "No cognition request was sent; inspect the agent's audit state."
            )
        from kestrel_sovereign.agent.turn_lifecycle import _live_turn_binding

        binding = _live_turn_binding(self)
        if binding is not None:
            # The early readiness check does not own turn admission. Reload
            # native runtime custody AFTER acquiring CONVERSATION, so another
            # replica's committed restriction or repair cannot be missed.
            try:
                async with ConstitutionMixin._constitution_state_guard(self):
                    if getattr(self, "_constitution_governing_replay_pending", False) is True:
                        return safe_mode_cognition_block(self, user_input)
                    store = vars(self).get("_constitution_state_store")
                    if store is None:
                        raise RuntimeError("Native constitutional runtime custody is unavailable at turn admission")
                    state, digest, receipt = await ConstitutionMixin._locked_turn_governance(self, store)
                    now = self._constitution_now()
                    restricted, block, audit_due = ConstitutionMixin._locked_turn_admission_checks(
                        self, state, digest, receipt, now=now, user_input=user_input,
                    )
                    if restricted:
                        return block
                    if audit_due:
                        # The audit fell due after this turn's pre-lock check,
                        # typically while it waited for CONVERSATION (#4462).
                        # "Audit due" is not "state unavailable": run the
                        # audit here, under the guard admission already holds,
                        # and admit or refuse on its actual result.
                        if (
                            self._safe_mode is True
                            or getattr(self, "_constitution_audit_pending", False) is True
                        ):
                            # A refusal latched only in memory leaves the
                            # durable row clean. Blocked turns never consume
                            # or reset the audit deadline, as in _maybe_audit.
                            return ConstitutionMixin._locked_admission_refusal(
                                self, user_input, "Constitutional cognition is already restricted in memory at turn admission",
                            )
                        outcome = await ConstitutionMixin._run_due_constitution_audit_locked(
                            self,
                            audited_at=state.last_successful_audit_at,
                            now=now,
                            source="turn_admission",
                        )
                        if outcome is _DueAuditOutcome.MARKER_FAILED:
                            return ConstitutionMixin._locked_admission_refusal(
                                self, user_input, "Durable audit marker was not written at turn admission",
                            )
                        if outcome is _DueAuditOutcome.FAILED:
                            return ConstitutionMixin._locked_admission_refusal(
                                self, user_input, "Integrity audit failed at turn admission",
                            )
                        if outcome is _DueAuditOutcome.NOT_RECORDED:
                            return ConstitutionMixin._locked_admission_refusal(
                                self, user_input, "Integrity audit success was not recorded at turn admission",
                            )
                        if outcome is not _DueAuditOutcome.RECORDED:
                            return ConstitutionMixin._locked_admission_refusal(
                                self, user_input, "Turn admission audit lost its transition to a concurrent refusal",
                            )
                        # A refusal latched in memory only cannot be seen by a
                        # second durable read, so check before and after it.
                        if not ConstitutionMixin._constitution_transition_is_current(self):
                            return ConstitutionMixin._locked_admission_refusal(
                                self, user_input, "Turn admission audit lost its transition after recording",
                            )
                        state, digest, receipt = await ConstitutionMixin._locked_turn_governance(self, store)
                        if not ConstitutionMixin._constitution_transition_is_current(self):
                            return ConstitutionMixin._locked_admission_refusal(
                                self, user_input, "Turn admission lost its transition during the post-audit read",
                            )
                        restricted, block, still_due = ConstitutionMixin._locked_turn_admission_checks(
                            self, state, digest, receipt,
                            now=self._constitution_now(), user_input=user_input,
                        )
                        if restricted:
                            return block
                        if still_due:
                            # One audit per admission: no loop, no retry.
                            raise RuntimeError("Native constitutional runtime still requires an integrity audit after a recorded audit")
                    _CONSTITUTION_ADMISSION.set((self, binding.turn_id, digest, deepcopy(receipt)))
            except Exception as exc:  # Admission uncertainty must never authorize cognition.
                from kestrel_sovereign.execution_custody import (
                    is_execution_control_error,
                )

                if is_execution_control_error(exc):
                    raise
                self._mark_constitution_state_unavailable(exc)
                return safe_mode_cognition_block(self, user_input)
        return None

    def _locked_turn_admission_checks(
        self, state, digest, receipt, *, now: datetime, user_input: str
    ) -> tuple[bool, str | None, bool]:
        """Locked admission's checks on one runtime/governance snapshot (#4462).

        Returns ``(restricted, block, audit_due)``. ``restricted`` means the
        row records Safe Mode and admission returns ``block`` as it always
        has. Otherwise every fail-closed check passed and ``audit_due`` says
        whether the snapshot requires a full integrity audit. The order is
        binding: admission never audits a row this process does not own, nor
        for a turn its receipt would refuse anyway.
        """
        if state is None or not state.generation:
            raise RuntimeError("Native constitutional runtime lifetime is missing at turn admission")
        if state.safe_mode:
            self._safe_mode = True
            self._safe_mode_reason = state.safe_mode_reason
            self._safe_mode_cause = state.safe_mode_cause or SafeModeCause.UNRECORDED.value
            return True, safe_mode_cognition_block(self, user_input), False
        if (state.revision, state.generation) != (
            self._constitution_state_revision, self._constitution_state_generation,
        ):
            raise RuntimeError("Native constitutional runtime custody changed at turn admission")
        if state.bootstrap_pending or state.last_successful_audit_at is None:
            raise RuntimeError("Native constitutional runtime has no completed integrity audit at turn admission")
        from kestrel_sovereign.constitution.genesis_audit import (
            GENESIS_AUDIT_PASSED,
            validate_completed_genesis_audit,
        )
        if not isinstance(receipt, Mapping) or validate_completed_genesis_audit(receipt, digest) != GENESIS_AUDIT_PASSED:
            raise RuntimeError("Native governing receipt changed at turn admission")
        return False, None, (
            state.interaction_count >= self.AUDIT_INTERVAL
            or ConstitutionMixin._constitution_time_audit_due(now, state.last_successful_audit_at)
        )

    def _locked_admission_refusal(self, user_input: str, detail: str) -> str:
        """Report the latched restriction, or fail closed when none is (#4462).

        Every refusal at locked admission that is not a raise returns the
        block for whatever restriction is latched. A refusal with nothing
        latched must still not admit the turn: raise ``detail`` so the
        admission ``except`` branch records it and restricts cognition.
        """
        block = safe_mode_cognition_block(self, user_input)
        if block is None:
            raise RuntimeError(detail)
        return block

    async def require_cognition_admission(self):
        """Read-only canonical admission for external realtime cognition.

        This does not run an auditor, mint a new turn, repair an anchor, or
        authorize delayed future work. The caller must retain its original
        execution/privacy span across composition and native dispatch.
        """
        from kestrel_sovereign.execution_custody import is_execution_control_error
        from kestrel_sovereign.constitution.genesis_audit import GENESIS_AUDIT_PASSED, validate_completed_genesis_audit
        try:
            async with ConstitutionMixin._constitution_state_guard(self):
                # A failed restriction write must not lend the previous healthy
                # durable row to realtime cognition. These are the same local
                # restrictive/pending states observed by ordinary turn admission.
                if any(getattr(self, flag, False) for flag in (
                    "_safe_mode", "_constitution_state_persistence_pending",
                    "_constitution_state_migration_pending", "_constitution_bootstrap_pending",
                    "_constitution_audit_pending", "_constitution_governing_replay_pending",
                )):
                    raise RuntimeError("Local constitutional cognition admission is not ready")
                store = vars(self).get("_constitution_state_store")
                if store is None:
                    raise RuntimeError("Native constitutional runtime custody is unavailable")
                state, digest, receipt = await ConstitutionMixin._locked_turn_governance(self, store)
                if (state is None or not state.generation or state.safe_mode or state.bootstrap_pending
                    or state.last_successful_audit_at is None or state.interaction_count >= self.AUDIT_INTERVAL
                    or ConstitutionMixin._constitution_time_audit_due(self._constitution_now(), state.last_successful_audit_at)
                    or (state.revision, state.generation) != (self._constitution_state_revision, self._constitution_state_generation)
                    or not isinstance(receipt, Mapping)
                    or validate_completed_genesis_audit(receipt, digest) != GENESIS_AUDIT_PASSED):
                    raise RuntimeError("Native constitutional cognition admission is not ready")
                return state.revision, state.generation, digest
        except Exception as error:
            if is_execution_control_error(error):
                raise
            raise ConstitutionalCognitionAdmissionError("constitutional cognition admission refused") from error

    async def _locked_turn_governance(self, store):
        """Capture one native runtime/graph snapshot, never mixed revisions.

        Hold graph, governing-file and runtime-row custody in canonical writer
        order only for this bounded read. No provider/context work runs under
        these locks; later retrieval is bound to the captured hash and receipt.
        """
        from kestrel_sovereign.constitution.anchored_bytes import (
            lock_governance_rows,
            lock_governing_file,
        )

        ConstitutionMixin._require_owned_constitution_commit(self)
        raw = self._raw_storage
        async with raw.transaction(immediate=True):
            node = await raw.get_node(self.agent_id)
            digest = node.properties.get("constitution_hash") if node else None
            if not digest:
                raise RuntimeError("Native governing identity missing at turn admission")
            await raw.lock_nodes_for_update([self.agent_id, digest])
            await lock_governance_rows(raw, self.agent_id, required_target=digest)
            await lock_governing_file(raw, digest)
            lock = " FOR UPDATE" if raw.db.backend_type == "postgres" else ""
            if await raw.db.fetchone(
                "SELECT agent_id FROM constitution_runtime_state WHERE agent_id = ?" + lock,
                (self.agent_id,),
            ) is None:
                raise RuntimeError("Native constitutional runtime lifetime is missing at turn admission")
            state = await store.load(self.agent_id)
            fresh = await raw.get_node(self.agent_id)
            if fresh is None or fresh.properties.get("constitution_hash") != digest:
                raise RuntimeError("Native governing pointer changed during turn custody acquisition")
            from kestrel_sovereign.constitution.genesis_audit import (
                reconcile_genesis_receipt,
            )

            receipt = reconcile_genesis_receipt(fresh.properties, digest)
        return state, digest, receipt
