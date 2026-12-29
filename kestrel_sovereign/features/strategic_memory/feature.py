"""
Strategic Memory Feature for Kestrel agents.

Provides persistent strategic context (vision, milestones, stakeholders,
decisions, blockers, patterns) that survives across sessions.

Two canonical files, split by how the content is meant to be read:

* ``STRATEGY.yaml`` -- the standing brief (vision, milestones, stakeholders,
  decisions). Not loaded into the system prompt as its own text since #4418:
  its decision log outgrew the prompt the way the ledger did. The prompt
  carries an index of its decisions instead (:mod:`prompt_index`), one line
  and one id per decision, and the rest is read through the strategy tools
  and ``recall``.
* ``STRATEGY_LEDGER.yaml`` -- the growing logs (patterns learned, blockers).
  Not a bootstrap file. Reached by query through the graph projection in
  :mod:`ledger_index`, because a 175 KB append-only log poured into a 20,000
  character prompt budget does not inform an agent, it truncates at a byte
  offset (#2954).

This feature also provides !strategy commands for querying and updating
strategic context at runtime.

``signal_dispatch`` picks the top issue and starts it. When the host's Talon
policy names another agent as its only dispatcher, this agent keeps selection
and sends that executor a work order instead of launching anything itself
(#3838).
"""

import asyncio
import copy
import logging
from dataclasses import asdict, dataclass
from datetime import date, datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Collection, Dict, List, Mapping, Optional, Tuple
from uuid import uuid4

from kestrel_sdk.tools.base import ToolCategory
from kestrel_sdk.tools.result import ToolResult
from kestrel_sovereign.agent.orchestrator_engine import ToolNotRegisteredError
from kestrel_sovereign.agent.prompt_text import error_line, inert_text
from kestrel_sovereign.execution_custody import is_execution_control_error
from kestrel_sovereign.features.base import Feature, tool
from kestrel_sovereign.logging_config import exception_log_summary, exception_frames
from kestrel_sovereign.features.enum_coerce import normalize_choice as _normalize_choice
from kestrel_sovereign.features.storage_access import hides_persisted_user_content
from kestrel_sovereign.source_identity import read_file_identity, verified_source_target

from .atomic_file import (
    file_digest as _strategy_digest,
    read_file_bytes as _read_strategy_bytes,
    replace_atomically as _replace_atomically,
)
from .backlog_hygiene import is_auto_fix, run_backlog_hygiene
from .blocker_reconcile import (
    AMBIGUOUS_REPO,
    AMBIGUOUS_REPO_NAME,
    CONFLICTING_REPOS,
    INFERRED_REPO_MISMATCH,
    NO_REPOSITORY_REASON_CODE,
    NO_TOKEN_REASON_CODE,
    RECONCILIATION_KEY,
    REPO_FROM_SELF_DEFAULT,
    check_blockers,
    closing_resolution,
    configured_repos,
    reconciliation_summary,
    resolve_blocker_reference,
    split_issue_reference,
)
from .decision_index import (
    SUPERSESSION_FIELDS,
    DecisionSupersession,
    agreed_supersession,
    decision_entries,
    entries_for_decision,
    project_decisions,
    supersede_entries,
    supersession_of,
)
from .github_integration import get_github_self_repo
from .issue_selection import (
    EXCLUDED_TALON_WORKSPACE_UNCONFIRMED,
    describe_exclusion,
    pick_top_issue,
)
from .ledger import (
    BLOCKERS_KEY,
    LEDGER_FILENAME,
    PATTERNS_KEY,
    LedgerChangeConflict,
    LedgerCommit,
    LedgerSnapshot,
    StrategyLedger,
    active_blockers,
    active_patterns,
    has_ledger_sections,
    strip_ledger_sections,
)
from .ledger_assertions import attestation_digest
from .ledger_index import (
    MEMBERSHIP_READ_CAP,
    BLOCKER_SECTION,
    PATTERN_SECTION,
    LedgerSection,
    index_membership,
    project_ledger,
    recalled_row,
    search_rows,
)
from .morning_signal import generate_morning_signal
from .prompt_index import (
    decision_index_config,
    render_decision_index,
)
from .recent_decisions import RecentDecisions, decisions_since
from .run_history import (
    SEND_TASK_TOOL,
    TALON_WAIT_KIND,
    WORK_ORDER_SCHEMA,
    NamedToolCall,
    OutstandingOrder,
    RunHistory,
    RunHistoryUnreadable,
    SettledDispatch,
    read_executor_run_history,
    read_run_history,
    tool_payload,
    tool_succeeded,
)
from .session_log import collect_session_log
from .workflow_runs import assess_workflow_runs
from .workspace_readiness import TalonWorkspaceProviderOutdated, talon_workspaces


@dataclass(frozen=True)
class _WorkOrderWakeFailure:
    detail: str
    unknown: bool = False


logger = logging.getLogger(__name__)


def _read_strategy_source(path: Path) -> tuple[Optional[bytes], Optional[str]]:
    """Read strategy bytes with the target that still names those bytes."""
    try:
        raw, identity = read_file_identity(path)
    except FileNotFoundError:
        return None, None
    target = verified_source_target(path, identity)
    if target is None:
        raise OSError(f"Strategy source changed while reading: {path}")
    return raw, target


# Synonyms LLMs reach for on the strategic-memory enums. severity's canonical
# middle value is ``medium`` here (unlike todo priority's ``normal``), so the
# alias map is local.
_SEVERITY_ALIASES = {
    "moderate": "medium", "med": "medium", "normal": "medium",
    "crit": "critical", "urgent": "critical", "blocker": "critical",
    # NOTE: deliberately no "sevN" aliases — Sev1 means "most critical" in some
    # incident taxonomies and "high" in others; too ambiguous to guess, so they
    # fall through to a value-listing error.
}
# Asymmetric on purpose: ``signal_dispatch`` can start real work, so only
# preview-like synonyms normalize onto the safe ``suggest`` side.  A live
# dispatch still requires the literal ``execute`` value.
_DISPATCH_MODE_ALIASES = {
    "dry-run": "suggest", "dryrun": "suggest", "dry_run": "suggest",
    "preview": "suggest", "plan": "suggest", "simulate": "suggest",
    "suggestion": "suggest", "propose": "suggest",
}

# Strategic Memory knows a stable workflow capability name, never its provider
# class.  An independently installed feature contributes this registration to
# the agent's operator registry; a generic workflow runner exposes
# ``workflow_run``.  Both must be live before execute mode is admitted.
_DEFAULT_DISPATCH_WORKFLOW = "fleet_coding_pipeline"
_WORKFLOW_RUN_TOOL = "workflow_run"
#: The ``source`` every tool ``signal_dispatch`` calls by name is audited as.
_DISPATCH_SOURCE = "strategic_memory.signal_dispatch"
#: kestrel-feature-talon names the one agent on a host that may start Talon
#: runs in its operator policy (``[talon.policy] dispatcher``,
#: kestrel-feature-talon#57) and refuses a launch on any other agent with
#: ``TALON_NOT_DISPATCHER``. Core cannot import that package, so it asks this
#: agent's own Talon for the policy its launches load, through the tool Talon
#: publishes for reading it, and reads this field of the answer.
_TALON_CONFIG_TOOL = "talon_get_config"
_TALON_DISPATCHER_FIELD = "dispatcher"
#: The tool that arms the executor's report as this agent's wake:
#: ``wait("a2a:<dispatch_id>", mode="signal")``.
_WAIT_TOOL = "wait"
#: Every ``reason_code`` a failed ``signal_dispatch`` result can carry. The
#: scheduler admits a code into the dispatch failure (and so into
#: ``signal_log.error``) only by membership here — see
#: ``Feature.tool_reason_codes`` (#3184).
SIGNAL_DISPATCH_REASON_CODES = frozenset(
    {
        "INVALID_DISPATCH_MODE",
        "DISPATCH_CAPABILITY_UNAVAILABLE",
        "GOVERNED_DISPATCH_UNAVAILABLE",
        "WORKFLOW_RUNNER_UNAVAILABLE",
        "WORKFLOW_RUNNER_UNCONFIRMED",
        "WORKFLOW_RUN_REJECTED",
        # Every blocker selection tried to confirm came back unreadable; not
        # the same claim as "nothing is actionable" (#3280).
        "BLOCKERS_UNCONFIRMED",
        # No candidate was selected and at least one milestone/backlog
        # candidate was withheld only because GitHub could not say whether an
        # open PR already works it; not "the backlog is empty" (#3367).
        "CANDIDATES_UNCONFIRMED",
        # Talon's job registry was not read completely (or its provider has
        # no read that says whether it was), so whether the pick's last run
        # already ended with an unanswered question is unknown (#3398).
        "RUN_HISTORY_UNCONFIRMED",
        # Talon could not say whether a candidate's repository has a workspace
        # its dispatch would run in (or its provider has no read that says),
        # and no other candidate was selected; not "nothing to do" (#3548).
        "TALON_WORKSPACE_UNCONFIRMED",
        # This agent's Talon did not say which agent may start its runs, so
        # whether this agent or another one executes is unknown (#3838).
        "DISPATCHER_POLICY_UNCONFIRMED",
        # Another agent executes this agent's dispatches, and no enabled tool
        # here can read its reports or send it a work order (#3838).
        "WORK_ORDER_UNAVAILABLE",
        # The work order was refused before anything left this agent (#3838).
        "WORK_ORDER_REJECTED",
        # The work order may have reached the executor, but its delivery was
        # not confirmed (#3838).
        "WORK_ORDER_UNCONFIRMED",
        # The work order was sent, but the wait that wakes this agent when
        # the executor reports was not armed (#3838).
        "WORK_ORDER_WAKE_UNARMED",
        # The wake may exist; inspect the named watch before another arm.
        "WORK_ORDER_WAKE_UNCONFIRMED",
    }
)
#: The ``reason_code`` a failed ``strategy_reconcile_blockers`` result can
#: carry. It runs unattended every morning (#3537), so a run that could not
#: check anything names why in ``signal_log`` rather than only that it failed.
LEDGER_UNAVAILABLE_REASON_CODE = "LEDGER_UNAVAILABLE"
BLOCKER_RECONCILE_REASON_CODES = frozenset(
    {
        LEDGER_UNAVAILABLE_REASON_CODE,
        NO_REPOSITORY_REASON_CODE,
        NO_TOKEN_REASON_CODE,
    }
)
# Prefixes that the github-backed sub-modules (backlog_hygiene,
# session_log) return when prerequisites (scan_repos config or
# GITHUB_TOKEN) are missing. They look like report bodies but are
# actually skipped runs — the @tool wrappers must turn these into
# ERROR envelopes so callers can't treat a no-op as a successful
# scan/log/apply.
_GITHUB_PREREQ_FAILURE_PREFIXES: tuple = (
    "No scan_repos configured",
    "No GITHUB_TOKEN found",
)


def _is_github_prereq_failure(body: str) -> bool:
    return any(body.startswith(p) for p in _GITHUB_PREREQ_FAILURE_PREFIXES)


#: How many patterns ``strategy_view patterns`` renders before pointing at the
#: query layer. The whole point of moving the log out of the prompt was to stop
#: pouring hundreds of rows into a context window; rendering all of them here
#: would rebuild the same problem inside a tool result. The renderer says how
#: many it withheld — a silently capped list is a lie about the record.
_PATTERN_VIEW_LIMIT = 25

#: How many times a new ledger row is attested before its write gives up
#: (#3990). Each further attempt means the file changed between the
#: attestation and the write, and the row's content (its id) with it.
ROW_ATTESTATION_ATTEMPTS = 3

# Try to import yaml; fall back to a simple parser if not available
try:
    import yaml
    HAS_YAML = True
except ImportError:
    HAS_YAML = False


@dataclass
class _SaveOutcome:
    """Truthful result of a ``_save()`` attempt.

    Distinguishes four states so mutating tools can report honestly
    (F291): the write actually persisted, the feature is not active
    (no strategy path — nothing could be saved), the write was refused
    and the file left untouched (#2273), or the in-memory update happened
    but the write itself failed.
    """

    persisted: bool
    no_path: bool = False
    error: Optional[str] = None
    #: Nothing was written, because writing could erase content this feature
    #: has not read: STRATEGY.yaml changed since it was last loaded or written,
    #: could not be read or parsed, was removed, or has no room for the change.
    refused: bool = False
    #: The file had changed on disk, so it was re-read and only this call's
    #: change was applied to what it now holds.
    reloaded: bool = False


class _Reread(Enum):
    """What re-reading STRATEGY.yaml made of the in-memory copy."""

    #: The file is unchanged since it was last read or written: the copy is it.
    UNCHANGED = "unchanged"
    #: The file had changed, and the copy is now what it holds.
    REREAD = "reread"
    #: The file was removed or could not be read or parsed; the copy is kept.
    UNREADABLE = "unreadable"


class _DispatcherPolicyUnconfirmed(RuntimeError):
    """This agent's Talon did not say which agent may start its runs (#3838)."""


class _StrategyFileConflict(Exception):
    """STRATEGY.yaml cannot take a write without losing what it holds.

    Its contents cannot be read as a mapping, or a change cannot be applied to
    them. The write is refused rather than falling back to the in-memory copy,
    which would overwrite content this feature never read (#2273).
    """


def _parse_strategy(raw: bytes, path: Path) -> Dict[str, Any]:
    """Parse STRATEGY.yaml's bytes, refusing anything that is not a mapping.

    An empty file is an empty brief. Anything else that is not a mapping is
    unreadable: treating it as empty would let the next write replace it.
    """
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as e:
        raise _StrategyFileConflict(f"{path} is not valid UTF-8: {e}") from e
    try:
        parsed = yaml.safe_load(text)
    except Exception as e:  # noqa: BLE001 - see below
        # Not only YAMLError: the safe loader's constructors raise ValueError
        # for an impossible date (``2026-02-30``) or a bad ``!!int``,
        # AttributeError for a malformed ``!!timestamp``, and RecursionError
        # for deep nesting. Each is a hand edit that cannot be read.
        raise _StrategyFileConflict(f"{path} could not be parsed as YAML: {e}") from e
    if parsed is None:
        return {}
    if not isinstance(parsed, dict):
        raise _StrategyFileConflict(
            f"{path} is a YAML {type(parsed).__name__}, not a mapping"
        )
    return parsed


def _pattern_to_supersede(
    ledger: StrategyLedger, pattern_id: str, superseded_by: str
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """The active pattern ``pattern_id`` names, or why it cannot be superseded."""
    key, row = ledger.find(pattern_id)
    if row is None or key != PATTERNS_KEY:
        return None, (
            f"No pattern found with id: {pattern_id}. Use strategy_search "
            "to find a pattern's id."
        )
    if row.get("superseded_at"):
        return None, (
            f"Pattern {pattern_id} was already superseded on "
            f"{row['superseded_at']}."
        )
    if superseded_by:
        replacement_key, replacement = ledger.find(superseded_by)
        if replacement is None or replacement_key != PATTERNS_KEY:
            return None, (
                f"No pattern found with id: {superseded_by} -- refusing to "
                "record a replacement that does not exist."
            )
    return row, None


def _load_yaml_simple(text: str) -> dict:
    """Minimal YAML-like loader for when PyYAML is not installed."""
    # A fallback that holds no decisions: without PyYAML there is no decision
    # index, and the prompt never carries STRATEGY.yaml's own text (#4418).
    return {"_raw": text}


class StrategicMemoryFeature(Feature):
    """
    Feature providing persistent strategic context for Kestrel agents.

    Loads STRATEGY.yaml from the agent's data directory and provides
    tools for querying vision, milestones, stakeholders, decisions,
    blockers, and learned patterns.
    """

    tool_reason_codes = {
        "signal_dispatch": SIGNAL_DISPATCH_REASON_CODES,
        "strategy_reconcile_blockers": BLOCKER_RECONCILE_REASON_CODES,
    }

    STRATEGY_FILENAME = "STRATEGY.yaml"

    # ``patterns`` is deliberately absent. The template used to ship it empty
    # while every reader and writer used ``patterns_learned``, so agents ended
    # up carrying both keys -- one empty, one holding hundreds of rows. Two
    # names for one concept is one name too many; the ledger owns it now.
    _DEFAULT_TEMPLATE = {
        "version": 1,
        "vision": "Define your agent's long-term vision here.",
        "milestones": [],
        "stakeholders": [],
        "decisions": [],
    }

    def __init__(self, agent):
        super().__init__(agent)
        self._data: Dict[str, Any] = {}
        self._strategy_path: Optional[Path] = None
        self._strategy_source_target: Optional[str] = None
        self._strategy_unsaved_changes = False
        #: Digest of STRATEGY.yaml as this feature last loaded or wrote it;
        #: ``None`` while it has seen no file. A write goes ahead only while
        #: the file on disk still matches it (#2273).
        self._disk_digest: Optional[str] = None
        self._ledger = StrategyLedger(None)
        # One per feature, because the ledger is one shared object per feature.
        # Every ledger mutation, its save, and the snapshot of what that save
        # confirmed happen under it, so no snapshot can include another call's
        # in-memory change that never reached disk (#3320). Projection runs
        # AFTER release: it reads only the snapshot, never the live ledger.
        self._ledger_mutation_lock = asyncio.Lock()
        # Held from reading the executor's dispatches to sending it the next
        # work order, so a scheduled dispatch and a turn's cannot both find
        # nothing outstanding and each send one (#3838).
        self._work_order_lock = asyncio.Lock()
        # What each settled dispatch to the executor said, by dispatch id: it
        # cannot change, so it is read from the executor once (#3838).
        self._settled_work_orders: Dict[str, SettledDispatch] = {}
        # The decision entries of the STRATEGY.yaml bytes last read for a
        # turn, keyed by their digest: the file is read at every turn start,
        # and parsed again only when its bytes changed (#3900).
        self._turn_decisions: Optional[Tuple[str, List[Dict[str, Any]]]] = None
        # Held by every decision projection, and by a supersession from its
        # file write through its re-projection. A projection that read the
        # entries before a supersession was written would otherwise land
        # after it, and put the decision back to current (#4154).
        self._decision_index_lock = asyncio.Lock()
        # What the last decision projection reported, and why STRATEGY.yaml
        # could not be read at load: the decision index says when its ids may
        # not resolve, rather than print them as though they do (#4418).
        self._decision_projection: Optional[Dict[str, Any]] = None
        self._decision_projection_digest: Optional[str] = None
        self._load_error: Optional[str] = None

    @property
    def tool_description(self) -> str:
        return (
            "Query and update the agent's strategic memory -- vision, milestones, "
            "stakeholders, decisions, blockers, and learned patterns"
        )

    @property
    def promote_tools_on_startup(self) -> bool:
        # #1578 (B): the decision-log/strategy tools (strategy_add_decision,
        # strategy_open_decisions, etc.) are part of an agent's
        # operational memory loop. Forcing a subagent-dispatch hop
        # before they're advertised means an agent trying to record
        # a strategic decision on turn 1 hits "not advertised" —
        # exactly the failure Emma surfaced. Pinned by
        # _promote_startup_feature_tools so LRU eviction can't
        # silently drop them (#1580 / D).
        return True

    async def initialize(self):
        """Load strategic memory from STRATEGY.yaml."""
        try:
            # Find the strategy file in the agent data directory
            agent_data_dir = getattr(self.agent, 'agent_data_dir', None)
            if not agent_data_dir:
                # Try to derive from storage path
                storage_path = getattr(self.agent, 'storage_path', None)
                if storage_path:
                    agent_data_dir = str(Path(storage_path).parent)

            if agent_data_dir:
                self._strategy_path = Path(agent_data_dir) / self.STRATEGY_FILENAME
                if self._strategy_path.exists():
                    raw, source_target = _read_strategy_source(self._strategy_path)
                    if raw is None:
                        raise OSError(f"Strategy source disappeared: {self._strategy_path}")
                    self._strategy_source_target = source_target
                    if HAS_YAML:
                        self._data = _parse_strategy(raw, self._strategy_path)
                        self._disk_digest = _strategy_digest(raw)
                    else:
                        self._data = _load_yaml_simple(raw.decode("utf-8"))
                    logger.info(
                        f"StrategicMemoryFeature loaded: {len(self._data)} top-level keys"
                    )
                else:
                    # Create default template so the agent can start capturing
                    # strategy. deepcopy, not dict(): a shallow copy shares the
                    # class-level ``milestones``/``stakeholders``/``decisions``
                    # LIST OBJECTS with every other instance in the process, so
                    # ``strategy_add_decision`` appended into the template
                    # itself. On a multi-agent host the next agent created was
                    # then born holding the previous agent's decisions, and
                    # ``_save()`` wrote them into its brand-new STRATEGY.yaml --
                    # one agent's strategic record leaking into another's, on
                    # disk. Noticed while adding the index consumers (#2954);
                    # the bug predates them.
                    self._data = copy.deepcopy(self._DEFAULT_TEMPLATE)
                    outcome = self._save()
                    if outcome.persisted:
                        logger.info(
                            f"Created default {self.STRATEGY_FILENAME} at {self._strategy_path}"
                        )
                    else:
                        logger.info(
                            f"No {self.STRATEGY_FILENAME} at {self._strategy_path} "
                            "and could not create template -- strategic memory not "
                            f"active: {outcome.error}"
                        )
            else:
                logger.debug("No agent_data_dir available -- strategic memory not active")

        except Exception as e:
            self._load_error = str(e)
            logger.error(f"Failed to load strategic memory: {e}")

        # The ledger is loaded even when STRATEGY.yaml failed above: the two
        # files are independent canonical records, and a broken brief must not
        # take the pattern/blocker log down with it.
        snapshot: Optional[LedgerSnapshot] = None
        async with self._ledger_mutation_lock:
            try:
                self._ledger = StrategyLedger(
                    self._strategy_path.parent / LEDGER_FILENAME
                    if self._strategy_path
                    else None
                )
                self._ledger.load()
                self._migrate_ledger_sections()
            except Exception as e:  # noqa: BLE001
                logger.error(f"Failed to load strategy ledger: {e}")
            snapshot = self._ledger.persisted_snapshot

        # Rebuild the graph index from what YAML says (#2851). Doing it at load
        # is what makes the index genuinely derived: an agent whose database was
        # lost, or whose STRATEGY.yaml was edited by hand or pulled from git,
        # gets a correct index on next start with no migration step. It is also
        # how decisions recorded before this existed become reachable at all.
        await self._reindex_decisions()
        await self._reindex_ledger(snapshot)

    # ------------------------------------------------------------------
    # Ledger: migration, persistence, projection
    # ------------------------------------------------------------------

    def _migrate_ledger_sections(self) -> Dict[str, Any]:
        """Move ``patterns_learned``/``blockers`` out of STRATEGY.yaml.

        Ordered so that no ordering can lose a row: the ledger is written
        first, and STRATEGY.yaml only gives the sections up once that write is
        confirmed persisted. An interrupted migration therefore leaves the rows
        duplicated across both files -- recoverable, and converged by the next
        run, because :meth:`StrategyLedger.absorb` skips ids it already holds.

        Mutates and saves the ledger, so the caller holds
        ``_ledger_mutation_lock`` (``initialize`` does).
        """
        report = {"migrated": False, "patterns": 0, "blockers": 0}
        if not self._ledger.readable:
            # The file exists and could not be understood. Migrating into it
            # would write over contents we never read.
            report["error"] = self._ledger.load_error
            return report

        if not has_ledger_sections(self._data):
            # Already migrated (or a fresh agent). Still normalize, so
            # hand-written rows without ids get addressable -- and persist
            # that, because an id minted only in memory is an address that
            # changes on the next restart, orphaning every graph node and
            # every id the agent wrote down.
            if self._ledger.needs_save and self._ledger.active:
                error = self._ledger.save()
                if error:
                    logger.warning(
                        "Strategy ledger ids minted in memory but not "
                        "persisted: %s",
                        error,
                    )
                    report["error"] = error
            return report

        absorbed = self._ledger.absorb(self._data)
        if absorbed.get("error"):
            report["error"] = absorbed["error"]
            return report
        self._ledger.normalize()
        error = self._ledger.save()
        if error:
            logger.error(
                "Strategy ledger migration deferred -- %s. STRATEGY.yaml is "
                "unchanged and still holds the rows.",
                error,
            )
            report["error"] = error
            return report

        if strip_ledger_sections(self._data):
            outcome = self._save()
            if not outcome.persisted:
                # The ledger already has the rows; STRATEGY.yaml keeping its
                # copy for now is a duplicate, not a loss, and the next start
                # migrates it again (absorbing is idempotent). A refused save
                # is not re-applied to a file edited meanwhile: rows that edit
                # added were never absorbed, so stripping them would lose them.
                logger.warning(
                    "Strategy ledger written but STRATEGY.yaml could not be "
                    "trimmed: %s",
                    outcome.error,
                )
                report["error"] = outcome.error
        report["migrated"] = True
        report["patterns"] = absorbed["patterns"]
        report["blockers"] = absorbed["blockers"]
        if absorbed["patterns"] or absorbed["blockers"]:
            logger.info(
                "Strategy ledger migration: %d pattern(s), %d blocker(s) moved "
                "to %s",
                absorbed["patterns"],
                absorbed["blockers"],
                LEDGER_FILENAME,
            )
        return report

    def _strategy_data_view(self) -> Dict[str, Any]:
        """STRATEGY.yaml plus the ledger's *active* rows, for readers.

        The split is a persistence decision, not a behaviour change:
        ``morning_signal``, ``pick_top_issue`` and the section renderers asked
        for ``data["blockers"]`` before and must still get blockers. They see
        the active rows only -- a resolved blocker is history, not a blocker.

        Deliberately a copy. Merging the ledger into ``self._data`` would put
        the ledger's rows back into whatever ``_save()`` writes to
        STRATEGY.yaml, undoing the migration on the next write.
        """
        view = dict(self._data)
        view[BLOCKERS_KEY] = active_blockers(self._ledger.blockers)
        view[PATTERNS_KEY] = active_patterns(self._ledger.patterns)
        return view

    def _normalize_blocker_reference(
        self, issue: str, declared: str
    ) -> Tuple[str, str, Optional[str]]:
        """Bind a new blocker to its repository, in the shape reconcile reads.

        Returns ``(repo, issue, error)``. The repository is read exactly as
        :func:`resolve_blocker_reference` reads it at reconcile time: the
        declared ``repo``, else the one written in the issue, else the lone
        configured ``scan_repos`` entry. ``self`` becomes ``GITHUB_SELF_REPO``
        and a bare name becomes ``owner/name`` (#3537), and an issue written
        as ``self#N`` or ``name#N`` is rewritten ``owner/repo#N`` so every
        reader of the row sees the repository it is bound to.

        When several repositories are configured and the caller named none,
        this refuses rather than assuming -- the caller is here to say which
        one, and a later reconcile would otherwise have to guess. It refuses
        a short name several configured repositories have, and an issue
        written in a repository other than the row's, for the same reason:
        the reconciler would refuse to check such a row (#3540).

        An unqualified issue with *no* configured repos is left unbound: there
        is nothing to be ambiguous between, and refusing would block recording
        a blocker on a host with no GitHub configuration at all.
        """
        declared = str(declared or "").strip()
        configured = configured_repos(self._data)
        self_repo = get_github_self_repo()
        reference = resolve_blocker_reference(
            {"issue": issue, "repo": declared}, configured, self_repo
        )
        written, number = split_issue_reference(issue)
        if reference.problem == AMBIGUOUS_REPO_NAME:
            return "", issue, (
                f"{len(reference.candidates)} configured repositories are "
                f"called {declared or written!r} "
                f"({', '.join(reference.candidates)}), so it does not say which "
                "one. Pass repo='owner/repo', or write the issue as "
                "'owner/repo#123'."
            )
        if reference.problem == CONFLICTING_REPOS:
            return "", issue, (
                f"issue {issue!r} names {reference.conflicting}, but the row's "
                f"repository is {reference.repo}. Name the same repository in "
                "both: repo='owner/repo' and the issue as 'owner/repo#123'."
            )
        if declared and reference.repo is None:
            return "", issue, (
                f"repo {declared!r} is not 'owner/repo', a repository name, "
                "or 'self'."
            )
        if str(issue or "").strip() and (
            reference.problem == AMBIGUOUS_REPO
            or reference.source == REPO_FROM_SELF_DEFAULT
        ):
            return "", issue, (
                f"{len(configured)} repositories are configured "
                f"({', '.join(configured)}), so issue {issue!r} is ambiguous. "
                f"Pass repo='owner/repo' (or repo='self' for {self_repo}), or "
                "write the issue as 'owner/repo#123'."
            )
        repo = reference.repo or ""
        if reference.problem is None and written is not None and written != repo:
            # Not a conflict, so what the issue writes names ``repo``.
            issue = f"{repo}#{number}"
        return repo, issue, None

    def _ledger_unreadable_result(self, data: Dict[str, Any]) -> ToolResult:
        """The refusal every ledger tool returns when the file is unreadable.

        Fail closed, and say so. The alternative -- carrying on with an empty
        in-memory ledger -- reads as "you have no patterns" and, on the first
        write, becomes true.
        """
        return ToolResult.failed(
            f"Strategy ledger is unavailable: {self._ledger.load_error}. "
            "Nothing was read or written; repair or move the file and restart.",
            data={**data, "ledger_unavailable": True},
        )

    def _persisted_ledger_result(
        self,
        commit: LedgerCommit,
        confirmation: str,
        data: Dict[str, Any],
        not_done: Dict[str, Any],
    ) -> Tuple[ToolResult, Optional[LedgerSnapshot]]:
        """Turn a :meth:`StrategyLedger.commit` into an honest ToolResult.

        Also returns the snapshot that save confirmed, or ``None`` when nothing
        was persisted. Must be called under ``_ledger_mutation_lock``, as the
        commit itself is: the snapshot is only this call's state because no
        other mutation can land between the save and the capture. A failed
        save yields no snapshot, and so authorizes no projection at all -- the
        in-memory change it left behind is invisible to the assertion producer.

        - Write refused -> ERROR. The file was left untouched and the change
          undone in memory, so ``not_done`` -- the fields of ``data`` that say
          the change happened, with the values that say it did not -- is
          reported over them (#3636).
        - Write failed -> PARTIAL (in-memory state updated, not on disk).
        - Persisted -> OK, with ``reloaded_from_disk`` when the file had been
          edited and only this change was applied to it.
        """
        if not self._ledger.readable:
            return self._ledger_unreadable_result(
                {**data, "persisted": False}
            ), None
        if not self._ledger.path:
            return ToolResult.failed(
                "No strategy ledger path configured -- strategic memory is "
                "not active, so nothing was persisted.",
                data={**data, "persisted": False},
            ), None
        reloaded = {"reloaded_from_disk": True} if commit.reloaded else {}
        if commit.refused:
            return ToolResult.failed(
                f"{commit.error} Nothing was recorded.",
                data={**data, **not_done, "persisted": False, "conflict": True},
            ), None
        if commit.error:
            return ToolResult.partial(
                confirmation=confirmation,
                error=(
                    f"In-memory update applied but the write failed: {commit.error}"
                ),
                data={**data, "persisted": False, **reloaded},
            ), None
        return ToolResult.ok(
            confirmation=confirmation,
            data={**data, "persisted": True, **reloaded},
        ), self._ledger.persisted_snapshot

    async def _reindex_ledger(
        self, snapshot: Optional[LedgerSnapshot] = None
    ) -> Dict[str, Any]:
        """Project the ledger into the graph AND into canonical assertions.

        ``snapshot`` is the confirmed on-disk state the assertion producer
        reconciles against -- normally the one a mutating tool captured under
        ``_ledger_mutation_lock`` right after its save. Omitted, it is the
        ledger's latest confirmed snapshot, which is equally on disk. The live
        ledger is never handed to the producer: its retraction is terminal,
        and the live ledger can hold another call's unpersisted mutation.

        Never raises and never touches the ledger file: the canonical record is
        already on disk, so a graph failure must not turn into a strategic-
        memory failure. Reconciles rather than merely upserting, for the same
        reason the decision index does -- a row deleted from the canonical file
        must stop being reachable through the index.

        The two projections are siblings, not a chain. They answer different
        questions (structural index vs. canonical semantic claim), they fail
        for different reasons, and the graph's own guards -- notably the
        ``agent_id`` it derives node ids from -- say nothing about whether the
        assertion store can be written. Sequencing the assertion producer
        behind a graph early-return would have made an agent with no readable
        ``agent_id`` silently produce nothing here, which is the shape #3051
        exists to close.
        """
        if not self._ledger.readable:
            # An unreadable ledger is not an empty one. Reconciliation derives
            # its keep-set from the ledger's contents, so projecting a failed
            # parse would present "no rows" as "every row was deleted" and take
            # the whole derived index with it -- a parse error escalated into
            # data loss. Exactly the failure the decision index hit in #2851
            # when its keep-set came from a failed read rather than from
            # canonical membership.
            logger.warning(
                "strategy ledger index skipped: ledger unreadable (%s)",
                self._ledger.load_error,
            )
            return {"projected": 0, "skipped": 0, "failed": 0,
                    "skipped_reason": "ledger_unavailable"}
        if snapshot is None:
            snapshot = self._ledger.persisted_snapshot
        report = await self._project_ledger_graph()
        report["assertions"] = await self._project_ledger_assertions(snapshot)
        return report

    async def _project_ledger_graph(self) -> Dict[str, Any]:
        """Upsert the ledger's rows as typed graph nodes (#2954)."""
        agent_id = self._projection_agent_id()
        if not agent_id:
            logger.warning(
                "strategy ledger index skipped: agent exposes no agent_id/did/id"
            )
            return {"projected": 0, "skipped": 0, "failed": 0,
                    "skipped_reason": "no_agent_identity"}
        try:
            storage = getattr(self.agent, "storage", None)
            graph_store = getattr(storage, "graph", None) if storage else None
            report = await project_ledger(graph_store, agent_id, self._ledger)
        except Exception as e:  # noqa: BLE001 - the index is best-effort
            logger.warning("strategy ledger index projection failed: %s", e)
            return {"projected": 0, "skipped": 0, "failed": 0, "error": str(e)}
        if report.get("failed") or report.get("skipped_reason"):
            logger.info("strategy ledger index: %s", report)
        return report

    async def _project_ledger_assertions(
        self, snapshot: Optional[LedgerSnapshot]
    ) -> Dict[str, Any]:
        """Project a confirmed ledger snapshot as canonical assertions (#3051).

        Delegates every await to the privacy wrapper, which holds a
        privacy-transition lease across the whole pass. The feature deliberately
        holds no binding and makes no policy decision of its own -- a producer
        that classified its own writes would be declaring a privacy mode rather
        than obeying one.

        Best-effort at exactly the same bar as the graph index: the canonical
        YAML has already persisted, so nothing here may fail a ledger mutation.
        """
        storage = getattr(self.agent, "storage", None)
        project = getattr(storage, "project_strategy_ledger_assertions", None)
        if project is None:
            # A storage facade without the governed producer -- notably a raw
            # AsyncStorage, which has no privacy policy to project under.
            return {"skipped_reason": "assertion_producer_unavailable"}
        if snapshot is None:
            # Nothing has ever been confirmed on disk, so there is no state the
            # producer may reconcile against.
            return {"skipped_reason": "ledger_ids_unpersisted"}
        try:
            report = await project(snapshot)
        except Exception as e:  # noqa: BLE001 - the producer is best-effort
            logger.warning("strategy ledger assertion projection failed: %s", e)
            return {"skipped_reason": "assertion_projection_failed"}
        data = report.to_dict() if hasattr(report, "to_dict") else dict(report)
        if getattr(report, "needs_attention", False):
            logger.info("strategy ledger assertions: %s", data)
        return data

    async def _recording_session_id(self) -> Optional[str]:
        """The session this turn's conversation rows are filed under, or None.

        Attested for a row as it is written (#3875, #3990), so the row's
        semantic source names the session it came from even when a later turn,
        in another session or in none, is the one that projects it. Read
        through the turn lifecycle, never from tool arguments, and resolved by
        the privacy wrapper that files the turn's rows. A storage without that
        resolver also has no assertion producer, so nothing projects the row
        through it; the turn's key is attested as given.
        """
        session_id = self._turn_session_id()
        if session_id is None:
            return None
        storage = getattr(self.agent, "storage", None)
        filed_session_id = getattr(storage, "filed_session_id", None)
        if filed_session_id is None:
            return session_id
        return await filed_session_id(session_id)

    async def _commit_attested_row(
        self,
        section_key: str,
        session_id: Optional[str],
        change: Callable[[StrategyLedger], Dict[str, Any]],
    ) -> Tuple[Optional[LedgerCommit], Optional[str]]:
        """Commit ``change``, which adds one row, once that row is attested (#3990).

        ``STRATEGY_LEDGER.yaml`` is in the agent's own data directory, so
        nothing in it says which session a row was recorded in. Host code
        attests the row's exact content with ``session_id`` in the agent's
        database instead, and the row reaches the file only after that
        attestation is written: the commit writes only a row whose content
        digest this call attested. A file edited since it was read is re-read
        (#3636), and the row the change then adds may differ, notably in its
        id; that row is attested in turn, up to ``ROW_ATTESTATION_ATTEMPTS``
        times. An attestation for a row that is never written matches nothing.

        Returns ``(None, why)``, having written nothing, when the attestation
        could not be written or the file kept changing under it; else the
        commit and ``None``. The row is never written unattested in its place.
        A storage without the record has no assertion producer either, so its
        rows are written unattested and nothing projects them.
        """
        storage = getattr(self.agent, "storage", None)
        attest = getattr(storage, "attest_strategy_ledger_row", None)
        if attest is None:
            return self._ledger.commit(change), None
        attested: set = set()

        def admit(row: Dict[str, Any]) -> bool:
            return attestation_digest(section_key, row) in attested

        commit = self._ledger.commit(change, admit=admit)
        for _ in range(ROW_ATTESTATION_ATTEMPTS):
            if not commit.unadmitted:
                return commit, None
            digest = attestation_digest(section_key, commit.value)
            try:
                await attest(
                    section_key=section_key,
                    content_digest=digest,
                    session_id=session_id,
                )
            except Exception as exc:  # noqa: BLE001 - refused, never unattested
                if is_execution_control_error(exc):
                    raise
                logger.warning(
                    "strategy ledger: a new %s row could not be attested: %s",
                    section_key,
                    exception_log_summary(exc),
                )
                return None, (
                    "The agent's database could not attest the session this "
                    f"row is recorded in ({type(exc).__name__})."
                )
            attested.add(digest)
            commit = self._ledger.commit(change, admit=admit)
        if commit.unadmitted:
            return None, (
                f"{LEDGER_FILENAME} kept changing on disk while the new row was "
                "attested."
            )
        return commit, None

    @staticmethod
    def _unattested_row_result(why: Optional[str]) -> ToolResult:
        """The refusal for a row that was not written because it was not attested."""
        return ToolResult.failed(
            f"{why} Nothing was recorded.",
            data={"recorded": False, "persisted": False},
        )

    def _projection_agent_id(self) -> Optional[str]:
        """The identity decisions are indexed under.

        Read off the AGENT. The feature has no ``agent_id`` of its own — this
        previously read ``self.agent_id``, which no feature defines, so every
        projection raised AttributeError into the best-effort handler below and
        the index never populated in production at all. The tests did not catch
        it because they assigned ``feature.agent_id`` by hand, so the mutants
        died against a world that only existed in the tests (#2851).
        """
        for attribute in ("agent_id", "did", "id"):
            value = getattr(self.agent, attribute, None)
            if isinstance(value, str) and value.strip():
                return value
        return None

    def _decision_graph_store(self) -> Any:
        storage = getattr(self.agent, "storage", None)
        return getattr(storage, "graph", None) if storage else None

    async def _reindex_decisions(self) -> Dict[str, Any]:
        """Project STRATEGY.yaml decisions into the graph.

        Never raises and never touches YAML: the canonical record is already on
        disk, so a graph failure must not turn into a strategic-memory failure.

        Reconciles rather than merely upserting. YAML is canonical, so a
        decision removed or edited there must stop being reachable through the
        index — otherwise ``recall_decisions`` returns decisions absent from the
        canonical file, which is the opposite of a derived index.
        """
        async with self._decision_index_lock:
            return await self._project_decision_index()

    async def _project_decision_index(
        self, changed: Collection[str] = ()
    ) -> Dict[str, Any]:
        """The projection :meth:`_reindex_decisions` runs, under its lock.

        ``changed`` names nodes whose entries the caller has just rewritten
        (see :func:`project_decisions`).
        """
        agent_id = self._projection_agent_id()
        if not agent_id:
            logger.warning(
                "decision index skipped: agent exposes no agent_id/did/id"
            )
            report = {"projected": 0, "skipped": 0, "failed": 0,
                      "skipped_reason": "no_agent_identity"}
            self._decision_projection = report
            self._decision_projection_digest = self._disk_digest
            return report
        entries = decision_entries(self._data)
        source_digest = self._disk_digest
        try:
            report = await project_decisions(
                self._decision_graph_store(), agent_id, entries, changed=changed
            )
        except Exception as e:  # noqa: BLE001 - the index is best-effort
            logger.warning("decision index projection failed: %s", e)
            # Even an empty decision list must reconcile stale graph nodes.
            report = {"projected": 0, "skipped": 0, "failed": max(1, len(entries))}
        self._decision_projection = report
        self._decision_projection_digest = source_digest
        if report.get("failed") or report.get("skipped_reason"):
            logger.info("decision index: %s", report)
        return report

    async def supersede_decision(
        self,
        node_id: str,
        superseded_by: str,
        *,
        superseded_at: str,
        seen: Mapping[str, Any],
        reason: Optional[str] = None,
    ) -> DecisionSupersession:
        """Record in STRATEGY.yaml that decision ``node_id`` was superseded.

        The graph path's way in: ``mark_superseded`` calls this for a decision
        projected from this file, because the file is where the decision lives
        and a supersession only the graph held would be undone by the next
        reindex (#4154). The change goes through the same digest-checked,
        atomic write as every other STRATEGY.yaml change, and the node is then
        re-projected from what was written. Not a tool.

        ``seen`` is the decision's node as the caller read it, which this
        supersession was decided on. It is written only when the file gives
        the decision the supersession ``seen`` shows; otherwise the file holds
        an answer the caller has not seen, an operator's edit or an earlier
        supersession, and writing over it would replace that answer with one
        decided without it.

        When the write is refused or fails, nothing is recorded anywhere: the
        in-memory copy is put back as it was, so no later save can carry a
        supersession this one did not write. A disabled feature, and a privacy
        mode that forbids durable writes, refuse it before anything is written.

        A file edited since this feature last read or wrote it is refused, not
        re-read and written again as the other STRATEGY.yaml changes are: the
        edit may answer the same question. On a refusal the file is re-read and
        its decisions re-projected, so the caller can see what it holds and
        supersede again if that still holds; the error says whether the node
        now shows it, read back rather than assumed.
        """
        agent_id = self._projection_agent_id()
        if not agent_id:
            return DecisionSupersession(
                recorded=False,
                error="the agent exposes no agent_id/did/id to find the decision by.",
            )
        seen_supersession = supersession_of(seen)

        def mark(strategy: Dict[str, Any]) -> None:
            decisions = strategy.get("decisions")
            if not isinstance(decisions, list):
                raise _StrategyFileConflict(
                    "its 'decisions' section is "
                    + ("missing" if decisions is None else f"a {type(decisions).__name__}")
                    + ", not a list holding this decision"
                )
            held = entries_for_decision(decisions, agent_id, node_id)
            if not held:
                raise _StrategyFileConflict(
                    f"it holds no decision that projects to {node_id}"
                )
            recorded = agreed_supersession(held)
            if recorded is None:
                raise _StrategyFileConflict(
                    f"its {len(held)} entries for {node_id} record different "
                    "supersessions; reconcile them before superseding it"
                )
            if recorded != seen_supersession:
                raise _StrategyFileConflict(
                    f"it records a supersession of {node_id} other than the one "
                    "this was decided on ("
                    + ", ".join(
                        key for key in SUPERSESSION_FIELDS
                        if recorded.get(key) != seen_supersession.get(key)
                    )
                    + f" differ; file superseded_by={recorded.get('superseded_by')!r}, "
                    "decided on superseded_by="
                    f"{seen_supersession.get('superseded_by')!r})"
                )
            supersede_entries(
                decisions,
                agent_id,
                node_id,
                superseded_by=superseded_by,
                superseded_at=superseded_at,
                reason=reason,
            )

        async with self._decision_index_lock:
            # Both checked after the lock is held and with no await before the
            # write, so a disable or a mode change cannot land between the
            # check and the write. A disabled feature stays registered with
            # enabled=False and its surfaces detached, and it must not write
            # STRATEGY.yaml for a caller that still holds it.
            if getattr(self, "enabled", True) is not True:
                return DecisionSupersession(
                    recorded=False,
                    error="strategic memory is disabled, so it writes nothing.",
                )
            # The graph path this replaces was refused in these modes by the
            # graph wrapper (#2672); writing the file instead must not turn
            # that into a durable record of a volatile session.
            if hides_persisted_user_content(self.agent):
                return DecisionSupersession(
                    recorded=False,
                    error=(
                        "the current privacy mode forbids durable writes, and "
                        "STRATEGY.yaml is a durable file."
                    ),
                )
            data_before = copy.deepcopy(self._data)
            unsaved_before = self._strategy_unsaved_changes
            outcome = self._apply_and_save(mark, reapply=False)
            if not outcome.persisted:
                self._data = data_before
                self._strategy_unsaved_changes = unsaved_before
                error = outcome.error or "STRATEGY.yaml was not written."
                reread = False
                if outcome.refused:
                    state = self._reread_strategy()
                    reread = state is _Reread.REREAD
                    if state is not _Reread.UNREADABLE:
                        error += await self._show_decision_after_refusal(
                            agent_id, node_id, reread=reread
                        )
                return DecisionSupersession(
                    recorded=False,
                    error=error,
                    conflict=outcome.refused,
                    reread=reread,
                )
            await self._project_decision_index(changed={node_id})
            projected = await self._node_follows_file(agent_id, node_id)
        return DecisionSupersession(recorded=True, projected=projected)

    async def _show_decision_after_refusal(
        self, agent_id: str, node_id: str, *, reread: bool
    ) -> str:
        """Re-project the decisions after a refused supersession, and say
        whether the node now shows what the file holds for ``node_id``.

        The in-memory copy is the file here. The file wins: the node follows
        it, whatever it says about this decision, and a disagreement is
        logged. Whether recall now shows it is read back, not assumed, since
        a supersession decided on a node that still trails the file would be
        refused again.
        """
        await self._project_decision_index()
        said = (
            f" {self.STRATEGY_FILENAME} has been re-read." if reread else ""
        )
        held = entries_for_decision(decision_entries(self._data), agent_id, node_id)
        if not held:
            # Nothing to supersede again: the node should be gone with it.
            if await self._node_follows_file(agent_id, node_id):
                return said + (
                    " The file holds no such decision, and the index holds no "
                    "node for it."
                )
            return said + (
                " The file holds no such decision, but its node could not be "
                "removed from the index, so recall_decisions may still show it."
            )
        if agreed_supersession(held) is None:
            # No node can show entries that disagree, so superseding again
            # would be refused again.
            return said + (
                " Its entries for this decision record different supersessions, "
                "so recall_decisions cannot show the file's answer until they "
                "are reconciled in the file."
            )
        if await self._node_follows_file(agent_id, node_id):
            return said + (
                " recall_decisions now shows this decision as the file has it; "
                "supersede again if that still holds."
            )
        return said + (
            " Its decisions could not be re-indexed, so recall_decisions may "
            "not show this decision as the file has it, and a supersession "
            "decided on what it shows will be refused until it does."
        )

    async def _node_follows_file(self, agent_id: str, node_id: str) -> bool:
        """Whether the graph node ``node_id`` shows what the in-memory copy of
        STRATEGY.yaml says about that decision, read back: its supersession
        when the copy holds the decision, and no node when it does not.

        Read back rather than inferred from the projection's counts, which
        cover every decision and so cannot say whether this one landed.
        """
        graph_store = self._decision_graph_store()
        if graph_store is None:
            return False
        held = entries_for_decision(decision_entries(self._data), agent_id, node_id)
        try:
            node = await graph_store.get_node(node_id)
        except Exception as e:  # noqa: BLE001 - the index is best-effort
            if is_execution_control_error(e):
                raise
            logger.warning("could not read back decision %s: %s", node_id, e)
            return False
        if not held:
            return node is None
        if node is None:
            return False
        # Entries sharing a node are projected in file order; the last lands.
        return supersession_of(node.properties or {}) == supersession_of(held[-1])

    def decision_index(self, max_chars: int) -> Optional[str]:
        """This agent's decision index for the bootstrap prompt, in at most
        ``max_chars`` characters, or ``None`` with nothing to index (#4418).

        Rendered from the entries this feature projected into the graph and
        under the identity it projected them by, so every id it prints is the
        id of a node ``recall_get(node_type="strategy_decision")`` reads. Never
        STRATEGY.yaml's own text. When the last projection did not complete,
        the index says its ids may not resolve. A configuration that cannot be
        read, and a STRATEGY.yaml this feature could not read, are each
        reported in one line in place of the index. Raises
        ``RenderedSectionOverBudget`` when there are decisions to index but
        not even the index's header and notes fit. Not a tool.
        """
        if self._strategy_path is None:
            return None
        agent_id = self._projection_agent_id()
        if not agent_id:
            return None
        try:
            config = decision_index_config()
        except ValueError as e:
            logger.warning("decision index not shown: %s", e)
            return (
                "Decision index unavailable: "
                f'"{inert_text(e, 200, mark_truncation=True)}"'
            )
        if self._disk_digest is None:
            reason = error_line(self._load_error, 200)
            why = f': "{reason}"' if reason else ""
            return (
                f"Decision index unavailable: strategic memory holds no copy of "
                f"{self.STRATEGY_FILENAME} it could read{why}"
            )
        report = self._decision_projection or {"skipped_reason": "not_projected"}
        caveat = None
        stale_projection = self._decision_projection_digest != self._disk_digest
        if stale_projection or report.get("failed") or report.get("skipped_reason"):
            caveat = (
                "Caveat: the last projection of these decisions into the graph "
                f"did not complete ({report.get('failed', 0)} failed"
                + (
                    f", {report['skipped_reason']}"
                    if report.get("skipped_reason")
                    else ""
                )
                + (", source version not projected" if stale_projection else "")
                + "), so recall_get may not find some ids below; strategy_view "
                "section=decisions lists every decision from the file."
            )
        return render_decision_index(
            decision_entries(self._data),
            agent_id,
            max_chars=min(max_chars, config.max_chars),
            excerpt_chars=config.excerpt_chars,
            caveat=caveat,
        )

    def decision_index_source_matches_loaded(self) -> bool:
        """Check the canonical strategy bytes without changing the live index."""
        if self._strategy_path is None:
            return True
        if self._strategy_unsaved_changes:
            return False
        try:
            raw, target = _read_strategy_source(self._strategy_path)
        except OSError:
            return False
        if self._disk_digest is None:
            return raw is None
        if self._decision_projection_digest != self._disk_digest:
            return False
        report = self._decision_projection or {"skipped_reason": "not_projected"}
        if report.get("failed") or report.get("skipped_reason"):
            return False
        return (
            raw is not None
            and _strategy_digest(raw) == self._disk_digest
            and target == self._strategy_source_target
        )

    async def recent_decisions(self, earliest: date) -> RecentDecisions:
        """Decisions dated ``earliest`` or later, read from STRATEGY.yaml now.

        For the always-on operational block, which calls this at the start of
        every turn (#3900). It reads the file on disk rather than this
        feature's copy or the bootstrap loader's: those were read at start, so
        a decision recorded since -- in another session, or by hand -- would be
        missing from them. Not a tool, so the block can render plain values.
        Never raises: a file that cannot be read is reported in ``error``.
        """
        path = self._strategy_path
        if path is None:
            return RecentDecisions()
        if not HAS_YAML:
            return RecentDecisions(error="PyYAML is not installed")
        try:
            raw = await asyncio.to_thread(_read_strategy_bytes, path)
        except OSError as e:
            return RecentDecisions(error=f"{path.name} could not be read: {e}")
        if raw is None:
            return RecentDecisions()
        digest = _strategy_digest(raw)
        if self._turn_decisions is not None and self._turn_decisions[0] == digest:
            entries = self._turn_decisions[1]
        else:
            try:
                data = await asyncio.to_thread(_parse_strategy, raw, path)
            except _StrategyFileConflict as e:
                return RecentDecisions(error=str(e))
            entries = decision_entries(data)
            self._turn_decisions = (digest, entries)
        return RecentDecisions(decisions=decisions_since(entries, earliest))

    def _save(self) -> _SaveOutcome:
        """Persist strategic memory back to STRATEGY.yaml.

        Returns a :class:`_SaveOutcome` describing what actually
        happened rather than swallowing failures. Callers must not
        report success without checking it (F291): a missing strategy
        path means the feature is not active and nothing can be saved,
        and a write exception means the in-memory state diverged from
        disk.

        Writes only over the file this feature last loaded or wrote. The
        in-memory copy is read once at start, so a file an operator edited
        since then would otherwise be overwritten with it, silently erasing
        the edit (#2273). A changed file is refused (``refused=True``) and
        left untouched; a caller that can re-apply its own change to the file
        as it now stands does so through :meth:`_reload_and_reapply`.
        """
        if not self._strategy_path:
            return _SaveOutcome(
                persisted=False,
                no_path=True,
                error=(
                    "No strategy path configured -- strategic memory is not "
                    "active, so nothing was persisted."
                ),
            )
        if not HAS_YAML:
            # Without PyYAML we can't safely round-trip.
            msg = "PyYAML not installed -- cannot save strategic memory updates."
            logger.warning(msg)
            return _SaveOutcome(persisted=False, error=msg)
        return self._write_strategy(self._data, expected_digest=self._disk_digest)

    def _refused_save(self, reason: str) -> _SaveOutcome:
        return _SaveOutcome(
            persisted=False,
            refused=True,
            error=(
                f"Refusing to write {self.STRATEGY_FILENAME}: {reason}. The "
                "file was left untouched."
            ),
        )

    def _write_strategy(
        self, data: Dict[str, Any], expected_digest: Optional[str]
    ) -> _SaveOutcome:
        """Write ``data`` if STRATEGY.yaml still has the digest ``expected_digest``.

        On success ``data`` becomes the in-memory copy and its digest the one
        the next write must find. Not a cross-process lock: an edit landing
        between the check and the replace is still lost, a window of one
        small file write rather than the agent's whole uptime.
        """
        path = self._strategy_path
        try:
            on_disk = _read_strategy_bytes(path)
        except OSError as e:
            return self._refused_save(
                f"could not read {path} to check it for external edits: {e}"
            )
        if _strategy_digest(on_disk) != expected_digest:
            return self._refused_save(
                f"{path} changed on disk since it was last read or written, "
                "and writing over it would erase that change"
            )
        try:
            content = yaml.dump(
                data,
                default_flow_style=False,
                allow_unicode=True,
                sort_keys=False,
                width=100,
            )
            written_target = _replace_atomically(path, content)
        except (OSError, UnicodeError, yaml.YAMLError) as e:
            logger.error(f"Failed to save strategic memory: {e}")
            return _SaveOutcome(
                persisted=False,
                error=f"Failed to save strategic memory: {e}",
            )
        self._data = data
        self._disk_digest = _strategy_digest(content.encode("utf-8"))
        self._strategy_source_target = str(written_target)
        self._strategy_unsaved_changes = False
        logger.info("Strategic memory saved")
        return _SaveOutcome(persisted=True)

    def _reload_and_reapply(
        self, mutation: Callable[[Dict[str, Any]], None]
    ) -> _SaveOutcome:
        """Apply this call's change to STRATEGY.yaml as it is now, and write that.

        For when the in-memory copy cannot take the change: :meth:`_save`
        refused because the file changed on disk, or the copy read at start
        has no room for it (a file repaired since then must not need a
        restart). The file is re-read and only ``mutation`` -- this call's own
        change -- is applied to it, so whatever the edit added or changed is
        kept.

        Refuses, leaving the file untouched, when the file is gone, cannot be
        read as a mapping, or no longer has the shape the change needs. None
        of those may fall back to the in-memory copy: writing it is exactly
        the overwrite this exists to prevent.
        """
        path = self._strategy_path
        previous = self._disk_digest
        try:
            raw, source_target = _read_strategy_source(path)
            if raw is None:
                raise _StrategyFileConflict(
                    f"{path} was removed after it was loaded, and recreating "
                    "it from the in-memory copy would undo that"
                )
            fresh = _parse_strategy(raw, path)
            try:
                mutation(fresh)
            except _StrategyFileConflict as e:
                raise _StrategyFileConflict(
                    f"this change does not apply to {path} as it now stands: {e}"
                ) from e
        except OSError as e:
            outcome = self._refused_save(f"could not read {path}: {e}")
            logger.warning(outcome.error)
            return outcome
        except _StrategyFileConflict as e:
            outcome = self._refused_save(str(e))
            logger.warning(outcome.error)
            return outcome

        digest = _strategy_digest(raw)
        if digest != previous:
            logger.info(
                "%s changed on disk since it was last loaded or written "
                "(sha256 %s, now %s); re-read it and applied only this change "
                "rather than overwrite the edit with the in-memory copy",
                path,
                previous[:12] if previous else "none",
                digest[:12],
            )
        outcome = self._write_strategy(fresh, expected_digest=digest)
        if outcome.refused:
            logger.warning(outcome.error)
        elif not outcome.persisted:
            # The write failed after the reload. Keep the in-memory copy as
            # the file now stands plus this change -- the PARTIAL contract --
            # rather than the stale copy the reload replaced.
            self._data = fresh
            self._disk_digest = digest
            self._strategy_source_target = source_target
        outcome.reloaded = True
        return outcome

    def _apply_and_save(
        self,
        mutation: Callable[[Dict[str, Any]], None],
        *,
        reapply: bool = True,
    ) -> _SaveOutcome:
        """Apply ``mutation`` in memory and save; if that is refused, apply it
        to STRATEGY.yaml as it now stands and write that (#2273).

        ``mutation`` must raise :class:`_StrategyFileConflict` rather than
        apply to data that lacks the shape it needs. On a refusal the
        in-memory copy may hold the change; the caller decides what to put
        back.

        ``reapply=False`` keeps the refusal instead, for a change that is only
        right against the copy it was decided on: applied again to a file
        someone else has since edited, it could overwrite that edit's own
        answer to the same question (#4154).
        """
        try:
            mutation(self._data)
        except _StrategyFileConflict as e:
            outcome = self._refused_save(
                "this change does not apply to "
                f"{self._strategy_path or self.STRATEGY_FILENAME}: {e}"
            )
        else:
            outcome = self._save()
        if (
            reapply
            and outcome.refused
            and self._strategy_path is not None
            and HAS_YAML
        ):
            outcome = self._reload_and_reapply(mutation)
        if not outcome.persisted and not outcome.refused and not outcome.no_path:
            self._strategy_unsaved_changes = True
        return outcome

    def _reread_strategy(self) -> _Reread:
        """Make the in-memory copy STRATEGY.yaml as it now stands.

        Says whether the copy is now the file: it already was
        (``UNCHANGED``), it was replaced by what the file now holds
        (``REREAD``), or the file could not be read and the copy is kept
        (``UNREADABLE``). Only a file that still parses as a mapping replaces
        the copy: a removed or unreadable file is left for the next write to
        refuse, as :meth:`_reload_and_reapply` does, rather than read as an
        empty brief. Like every reload, this drops in-memory changes the file
        never received.
        """
        path = self._strategy_path
        if path is None or not HAS_YAML:
            return _Reread.UNREADABLE
        try:
            raw, source_target = _read_strategy_source(path)
            if raw is None:
                logger.warning(
                    "%s was removed after it was loaded; keeping the copy read "
                    "before",
                    path,
                )
                return _Reread.UNREADABLE
            digest = _strategy_digest(raw)
            if digest == self._disk_digest and not self._strategy_unsaved_changes:
                self._strategy_source_target = source_target
                return _Reread.UNCHANGED
            fresh = _parse_strategy(raw, path)
        except OSError as e:
            logger.warning("could not re-read %s: %s", path, e)
            return _Reread.UNREADABLE
        except _StrategyFileConflict as e:
            logger.warning("could not re-read %s: %s", path, e)
            return _Reread.UNREADABLE
        self._data = fresh
        self._disk_digest = digest
        self._strategy_source_target = source_target
        self._strategy_unsaved_changes = False
        return _Reread.REREAD

    def _persisted_result(
        self,
        confirmation: str,
        data: Dict[str, Any],
        mutation: Callable[[Dict[str, Any]], None],
    ) -> ToolResult:
        """Apply ``mutation`` and turn the ``_save()`` outcome into an honest ToolResult (F291).

        ``mutation`` is this call's change to STRATEGY.yaml's data. It must
        raise :class:`_StrategyFileConflict` rather than apply to data that
        lacks the shape it needs. It is applied in memory, then re-applied to
        the file as it stands if the file changed on disk or the in-memory
        copy has no room for it (#2273).

        - No strategy path -> ERROR (nothing could be persisted).
        - Write refused -> ERROR (the file was left untouched and the
          in-memory change is undone, so nothing was recorded anywhere).
        - Write failed -> PARTIAL (in-memory state updated, not on disk).
        - Persisted -> OK.
        """
        before = copy.deepcopy(self._data)
        outcome = self._apply_and_save(mutation)
        reloaded = {"reloaded_from_disk": True} if outcome.reloaded else {}
        if outcome.no_path:
            return ToolResult.failed(
                outcome.error
                or "No strategy path configured; nothing was persisted.",
                data={**data, "persisted": False},
            )
        if outcome.refused:
            self._data = before
            return ToolResult.failed(
                f"{outcome.error} Nothing was recorded.",
                data={
                    **data,
                    "recorded": False,
                    "persisted": False,
                    "conflict": True,
                },
            )
        if not outcome.persisted:
            return ToolResult.partial(
                confirmation=confirmation,
                error=(
                    outcome.error
                    or "In-memory update applied but the write failed; "
                    "changes were not persisted."
                ),
                data={**data, "persisted": False, **reloaded},
            )
        return ToolResult.ok(
            confirmation=confirmation,
            data={**data, "persisted": True, **reloaded},
        )

    # ------------------------------------------------------------------
    # Tools: Strategy CRUD
    # ------------------------------------------------------------------

    @tool(
        name="strategy_view",
        description="View the current strategic context: vision, milestones, stakeholders, decisions, blockers, and patterns.",
        category=ToolCategory.SYSTEM,
        command_prefix="!strategy",
    )
    async def strategy_view(self, section: str = "all") -> ToolResult:
        """
        View a section of the strategic memory.

        Args:
            section: Which section to view -- all, vision, milestones, stakeholders, decisions, blockers, patterns
        """
        if not self._data and not (self._ledger.patterns or self._ledger.blockers):
            return ToolResult.failed(
                "No strategic memory loaded. Create a STRATEGY.yaml in the agent data directory.",
            )

        section_renderers = {
            "all": self._format_all,
            # `or` not `default=` — ``vision: ""`` and ``vision: null``
            # both return empty/None from .get; ToolResult.ok requires
            # a non-empty confirmation, so fall back to the placeholder
            # whenever the value is falsy, not just missing.
            "vision": lambda: self._data.get("vision") or "No vision defined.",
            "milestones": self._format_milestones,
            "stakeholders": self._format_stakeholders,
            "decisions": self._format_decisions,
            "blockers": self._format_blockers,
            "patterns": self._format_patterns,
        }
        normalized_section = section.strip().lower() if isinstance(section, str) else section
        renderer = section_renderers.get(normalized_section)
        if renderer is None:
            return ToolResult.failed(
                f"Unknown section: {section}. Available: "
                + ", ".join(section_renderers.keys()),
                data={"section": section},
            )
        section = normalized_section
        if not self._ledger.readable and section in ("blockers", "patterns"):
            # These two sections are the ledger, entirely. Rendering them from
            # an unread file would print an empty list under a heading that
            # claims to be the record.
            return self._ledger_unreadable_result({"section": section})
        body = renderer()
        if not self._ledger.readable and section == "all":
            # ``all`` still has a genuine brief to show -- vision, milestones,
            # stakeholders and decisions come from STRATEGY.yaml, which is a
            # separate file and is fine. Refusing the whole view would let a
            # broken ledger take down a working brief, the mirror of the rule
            # that a broken brief must not take down the ledger. So it renders,
            # and says plainly which part of it is missing rather than showing
            # an empty Blockers heading and letting the reader assume zero.
            #
            # Only ``all``: the single-section views above draw nothing from
            # the ledger, so caveating ``!strategy vision`` with "patterns and
            # blockers are missing" would report a loss that view never had.
            return ToolResult.partial(
                confirmation=body,
                error=(
                    f"Patterns and blockers are missing from this view: "
                    f"{self._ledger.load_error}. Every other section is "
                    "complete."
                ),
                data={
                    "section": section,
                    "body": body,
                    "ledger_unavailable": True,
                },
            )
        return ToolResult.ok(
            confirmation=body,
            data={"section": section, "body": body},
        )

    @tool(
        name="strategy_add_decision",
        description="Record a new strategic decision to the decision log.",
        category=ToolCategory.SYSTEM,
    )
    async def strategy_add_decision(
        self, decision: str, rationale: str, session: str = "", impact: str = ""
    ) -> ToolResult:
        """
        Add a decision to the strategic memory.

        Args:
            decision: What was decided
            rationale: Why it was decided
            session: Session number when the decision was made
            impact: Expected impact of the decision
        """
        entry = {
            "date": str(date.today()),
            "session": session,
            "decision": decision,
            "rationale": rationale,
            "impact": impact,
        }

        def append_decision(strategy: Dict[str, Any]) -> None:
            decisions = strategy.get("decisions")
            if decisions is None:
                decisions = strategy["decisions"] = []
            elif not isinstance(decisions, list):
                raise _StrategyFileConflict(
                    f"its 'decisions' section is a {type(decisions).__name__}, "
                    "not a list"
                )
            decisions.append(entry)

        result = self._persisted_result(
            confirmation=f"Decision recorded: {decision}",
            data={"recorded": True, "decision": entry},
            mutation=append_decision,
        )
        # Index it so recall_decisions and mark_superseded can see it — but
        # only if it reached canonical YAML. A failed write leaves the entry in
        # ``self._data`` (the PARTIAL contract), so projecting unconditionally
        # would publish a decision through the index that does not exist in the
        # file the index is derived from. The projection still cannot change
        # the outcome: a decision that reached disk was recorded whether or not
        # its index entry landed (#2851).
        if (result.data or {}).get("persisted"):
            await self._reindex_decisions()
        return result

    @tool(
        name="strategy_add_blocker",
        description="Record a new blocker to the strategic memory.",
        category=ToolCategory.SYSTEM,
    )
    async def strategy_add_blocker(
        self,
        issue: str,
        title: str,
        severity: str = "medium",
        owner: str = "unassigned",
        repo: str = "",
        notes: str = "",
    ) -> ToolResult:
        """
        Add a blocker to the strategic memory.

        Args:
            issue: Issue number or identifier
            title: Short description of the blocker
            severity: How severe -- one of low, medium, high, critical (default medium)
            owner: Who owns resolving this blocker
            repo: owner/repo the issue lives in; 'self' and a bare repo name are accepted. Inferred from a qualified issue (owner/repo#N or name#N) or a single configured scan repo; required when several are configured.
            notes: Additional context
        """
        # Normalize + validate so an unrecognized severity isn't persisted
        # verbatim (later sort/format code only understands the four levels).
        severity = _normalize_choice(severity or "", _SEVERITY_ALIASES)
        if severity not in ("low", "medium", "high", "critical"):
            return ToolResult.failed(
                f"Invalid severity '{severity}'. Must be one of: low, medium, high, critical.",
                data={"severity": severity},
            )
        async with self._ledger_mutation_lock:
            if not self._ledger.readable:
                return self._ledger_unreadable_result({"recorded": False})

            # Bind the repository now, while the caller is here to say which
            # one. A row written without it is a row a later reconcile has to
            # guess about, and "#42 is closed" is only true of a specific
            # repository -- binding to the first configured repo that happens
            # to have an issue 42 is how a blocker gets resolved against a
            # different project's ticket.
            resolved_repo, issue, repo_error = self._normalize_blocker_reference(
                issue, repo
            )
            if repo_error:
                return ToolResult.failed(
                    repo_error, data={"recorded": False, "issue": issue}
                )
            session_id = await self._recording_session_id()
            commit, unattested = await self._commit_attested_row(
                BLOCKERS_KEY,
                session_id,
                lambda ledger: ledger.add_blocker(
                    issue=issue,
                    title=title,
                    severity=severity,
                    owner=owner,
                    notes=notes,
                    repo=resolved_repo,
                ),
            )
            if commit is None:
                return self._unattested_row_result(unattested)
            entry = commit.value
            result, snapshot = self._persisted_ledger_result(
                commit,
                confirmation=f"Blocker recorded: {title} (id {entry['id']})",
                data={
                    "recorded": True, "blocker": entry, "blocker_id": entry["id"]
                },
                not_done={"recorded": False},
            )
        # Index only what reached the canonical file, for the same reason
        # ``strategy_add_decision`` does: a derived index must not publish a row
        # its source does not contain.
        if snapshot is not None:
            await self._reindex_ledger(snapshot)
        return result

    @tool(
        name="strategy_add_pattern",
        description="Record a learned pattern or insight to the strategic memory.",
        category=ToolCategory.SYSTEM,
    )
    async def strategy_add_pattern(self, pattern: str, source: str = "", implication: str = "") -> ToolResult:
        """
        Add a learned pattern to the strategic memory.

        Args:
            pattern: The pattern or insight observed
            source: Where this was observed
            implication: What this means for future work
        """
        async with self._ledger_mutation_lock:
            if not self._ledger.readable:
                # Refuse before mutating, not after. ``_persisted_ledger_result``
                # would catch the write, but the row would already be sitting
                # in the in-memory ledger, where ``strategy_search`` and
                # ``strategy_view`` would show it as recorded -- a row that
                # exists nowhere on disk and vanishes on restart.
                return self._ledger_unreadable_result({"recorded": False})
            session_id = await self._recording_session_id()
            commit, unattested = await self._commit_attested_row(
                PATTERNS_KEY,
                session_id,
                lambda ledger: ledger.add_pattern(
                    pattern=pattern,
                    source=source,
                    implication=implication,
                ),
            )
            if commit is None:
                return self._unattested_row_result(unattested)
            entry = commit.value
            result, snapshot = self._persisted_ledger_result(
                commit,
                confirmation=f"Pattern recorded: {pattern} (id {entry['id']})",
                data={
                    "recorded": True, "pattern": entry, "pattern_id": entry["id"]
                },
                not_done={"recorded": False},
            )
        if snapshot is not None:
            await self._reindex_ledger(snapshot)
        return result

    @tool(
        name="strategy_supersede_pattern",
        description=(
            "Retire a learned pattern by its id, optionally naming the pattern "
            "that replaces it. The row is kept as history, not deleted."
        ),
        category=ToolCategory.SYSTEM,
    )
    async def strategy_supersede_pattern(
        self, pattern_id: str, reason: str = "", superseded_by: str = ""
    ) -> ToolResult:
        """
        Mark a learned pattern superseded so it drops out of the active set.

        Args:
            pattern_id: The pattern row id (from strategy_add_pattern / strategy_search)
            reason: Why the pattern no longer holds
            superseded_by: Optional id of the pattern that replaces it
        """
        async with self._ledger_mutation_lock:
            if not self._ledger.readable:
                # Without this the lookup below runs against the empty default
                # ledger and returns "No pattern found with id" -- a false negative
                # that reads as "you never recorded that", when the truth is that
                # the file holding it could not be read.
                return self._ledger_unreadable_result(
                    {"pattern_id": pattern_id, "superseded": False}
                )
            _, problem = _pattern_to_supersede(
                self._ledger, pattern_id, superseded_by
            )
            if problem:
                return ToolResult.failed(
                    problem, data={"pattern_id": pattern_id, "superseded": False}
                )

            def supersede(ledger: StrategyLedger) -> Dict[str, Any]:
                # Found again by id, so a reload supersedes the row as the
                # file now holds it, or refuses if the file no longer has it.
                row, problem = _pattern_to_supersede(
                    ledger, pattern_id, superseded_by
                )
                if problem:
                    raise LedgerChangeConflict(problem)
                return ledger.supersede_pattern(
                    row, reason=reason, superseded_by=superseded_by
                )

            commit = self._ledger.commit(supersede)
            result, snapshot = self._persisted_ledger_result(
                commit,
                confirmation=f"Pattern {pattern_id} superseded.",
                data={
                    "superseded": True,
                    "pattern_id": pattern_id,
                    "pattern": commit.value,
                },
                not_done={"superseded": False, "pattern": None},
            )
        if snapshot is not None:
            await self._reindex_ledger(snapshot)
        return result

    @tool(
        name="strategy_resolve_blocker",
        description=(
            "Resolve one blocker by its row id (preferred) or by a unique issue "
            "identifier. Refuses an issue key that matches several rows -- "
            "resolve those individually by id."
        ),
        category=ToolCategory.SYSTEM,
    )
    async def strategy_resolve_blocker(
        self, issue: str, resolution: str = ""
    ) -> ToolResult:
        """
        Resolve a blocker by its row id or issue identifier.

        Args:
            issue: The blocker row id, or the issue number/identifier
            resolution: Optional note describing how it was resolved
        """
        async with self._ledger_mutation_lock:
            if not self._ledger.readable:
                # Same false negative as strategy_supersede_pattern: an empty
                # in-memory ledger answers "no blocker found with issue X" for a
                # blocker that is sitting in the file, unread.
                return self._ledger_unreadable_result(
                    {"issue": issue, "removed_count": 0}
                )
            matches = self._ledger.blockers_matching(issue)
            if not matches:
                return ToolResult.failed(
                    f"No blocker found with issue: {issue}",
                    data={"issue": issue, "removed_count": 0},
                )
            if len(matches) > 1:
                # The defect this ticket was filed on: matching by issue key alone
                # removed every row that shared it -- one call returned
                # removed_count 10. Ambiguity is now a refusal with the ids needed
                # to be specific, not a bulk delete the caller never asked for.
                ids = [str(m.get("id") or "?") for m in matches]
                return ToolResult.failed(
                    f"{len(matches)} blockers share issue {issue}: "
                    + ", ".join(ids)
                    + ". Resolve them one at a time by id.",
                    data={
                        "issue": issue,
                        "removed_count": 0,
                        "ambiguous": True,
                        "candidate_ids": ids,
                    },
                )

            row_id = matches[0].get("id")

            def resolve(ledger: StrategyLedger) -> Dict[str, Any]:
                # Matched again the way the caller asked, so a reload resolves
                # the row as the file now holds it -- and refuses, rather than
                # guess, if ``issue`` no longer names exactly that one row.
                found = ledger.blockers_matching(issue)
                if not found:
                    raise LedgerChangeConflict(
                        f"no active blocker matches {issue} any more"
                    )
                if len(found) > 1:
                    raise LedgerChangeConflict(
                        f"{len(found)} active blockers now match {issue}"
                    )
                if found[0].get("id") != row_id:
                    raise LedgerChangeConflict(
                        f"{issue} now matches blocker {found[0].get('id')}, "
                        f"not {row_id}"
                    )
                return ledger.resolve_blocker(found[0], resolution=resolution)

            commit = self._ledger.commit(resolve)
            result, snapshot = self._persisted_ledger_result(
                commit,
                confirmation=f"Blocker {row_id} ({issue}) resolved.",
                data={
                    "resolved": True,
                    "issue": issue,
                    "blocker_id": row_id,
                    "removed_count": 1,
                },
                not_done={"resolved": False, "removed_count": 0},
            )
        if snapshot is not None:
            await self._reindex_ledger(snapshot)
        return result

    def _search_matches(self, matches: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Keep live search results, but only address unique, persisted rows.

        A failed save may leave edits in memory. Check the full saved section
        once, since a duplicate ID may live outside the query or its limit.
        """
        snapshot = self._ledger.persisted_snapshot
        saved = dict(snapshot.data) if snapshot and snapshot.confirmed_persisted else {}
        sections = {"pattern": PATTERN_SECTION, "blocker": BLOCKER_SECTION}
        by_id: Dict[Tuple[str, str], Optional[Dict[str, Any]]] = {}
        for kind in {match["kind"] for match in matches}:
            section = sections[kind]
            for row in section.expected_rows(saved, include_retired=True):
                key = (kind, section.row_id(row))
                by_id[key] = None if key in by_id else row

        results = []
        agent_id = self._projection_agent_id()
        for match in matches:
            kind, row = match["kind"], match["row"]
            section = sections[kind]
            key = (kind, section.row_id(row))
            result = {
                "id": match["id"],
                "kind": kind,
                "score": match["score"],
                "row": row,
                "retired": not match["active"],
            }
            if not agent_id:
                reason = "no_agent_identity"
            elif not section.is_projectable(row):
                reason = "empty_text"
            elif key in by_id and by_id[key] is None:
                reason = "ambiguous_id"
            elif not match["id"].strip() or by_id.get(key) != row:
                reason = "unconfirmed_row"
            else:
                result.update(
                    projection_status="unchecked",
                    recall_get={
                        "node_type": section.node_type,
                        "item_id": section.node_id(agent_id, row),
                    },
                )
                results.append(result)
                continue
            result.update(
                recall_get=None, projection_status="unavailable", projection_reason=reason
            )
            results.append(result)
        return results

    @tool(
        name="strategy_search",
        description=(
            "Search the strategy ledger (learned patterns and blockers) by "
            "keyword. A match's recall_get arguments request a scoped read, "
            "subject to projection and permissions. Use its row id for edits. "
            "Retired reads need include_retired."
        ),
        category=ToolCategory.MEMORY,
        command_prefix="!strategy-search",
    )
    async def strategy_search(
        self,
        query: str,
        kind: str = "all",
        limit: int = 10,
        include_retired: bool = False,
    ) -> ToolResult:
        """
        Search learned patterns and blockers.

        Args:
            query: Words to match against the ledger rows
            kind: Which rows to search -- all, patterns, blockers (default all)
            limit: Maximum matches to return (default 10)
            include_retired: Include superseded patterns and resolved blockers
        """
        # search_rows has always taken this; not exposing it made this tool
        # unable to answer for retired rows, while recall_patterns/
        # recall_blockers named it as the canonical fallback when their
        # retired-mode index came back stale (#3064).
        if not isinstance(include_retired, bool):
            return ToolResult.failed(
                "include_retired must be a boolean, got "
                f"{type(include_retired).__name__}={include_retired!r}"
            )
        kind = (kind or "all").strip().lower()
        if kind not in ("all", "patterns", "pattern", "blockers", "blocker"):
            return ToolResult.failed(
                f"Unknown kind: {kind}. Available: all, patterns, blockers.",
                data={"kind": kind},
            )
        try:
            limit = max(1, int(limit))
        except (TypeError, ValueError):
            return ToolResult.failed(
                f"limit must be an integer, got {limit!r}", data={"limit": limit}
            )
        if not str(query or "").strip():
            return ToolResult.failed(
                "strategy_search needs a non-empty query.", data={"query": query}
            )
        if not self._ledger.readable:
            # "No ledger matches" from an unread ledger is the exact shape of
            # the defect this ticket was filed on: a truthful-looking zero for
            # a question whose real answer is non-empty.
            return self._ledger_unreadable_result(
                {"query": query, "kind": kind, "matches": [], "count": 0}
            )

        matches = search_rows(
            self._ledger.data,
            query,
            kind=kind,
            limit=limit,
            include_retired=include_retired,
        )
        if not matches:
            return ToolResult.ok(
                confirmation=f"No ledger matches for {query!r}.",
                data={"query": query, "kind": kind, "matches": [], "count": 0},
            )
        lines = [f"## Ledger matches for {query!r}"]
        for match in matches:
            row = match["row"]
            text = row.get("pattern") if match["kind"] == "pattern" else row.get("title")
            lines.append(f"- [{match['kind']} {match['id']}] {text}")
            detail = (
                row.get("implication")
                if match["kind"] == "pattern"
                else row.get("notes")
            )
            if detail:
                lines.append(f"  {detail}")
        return ToolResult.ok(
            confirmation="\n".join(lines),
            data={
                "query": query,
                "kind": kind,
                "count": len(matches),
                "matches": self._search_matches(matches),
            },
        )

    # ------------------------------------------------------------------
    # Tools: reading the projected index back out of the graph
    # ------------------------------------------------------------------

    @staticmethod
    def _unchecked_recall(
        confirmation: str, data: Dict[str, Any], reason: str, explanation: str
    ) -> ToolResult:
        """A recall whose completeness check could not run.

        PARTIAL, not ok. The rows really were retrieved, so this is not a
        failure -- but ToolResult carries its honesty in ``status`` and
        ``error``, and a caveat parked in ``data`` is narrated to the caller
        as the clean confirmation "Retrieved 0 patterns." That is the same
        shape of quiet degradation this whole ticket is about (#3064).
        """
        data["completeness_checked"] = False
        data["completeness_unchecked_reason"] = reason
        return ToolResult.partial(
            confirmation=confirmation, error=explanation, data=data
        )

    async def _recall_ledger(
        self,
        tool_name: str,
        section: LedgerSection,
        limit: Any,
        include_retired: bool,
        cursor: Any = "",
    ) -> ToolResult:
        """Shared body for :meth:`recall_patterns` / :meth:`recall_blockers`.

        Reads the GRAPH, deliberately, rather than the ledger this feature
        already holds in memory. A derived index nothing queries is a write
        nobody checked: #2851 shipped a decision projection whose only
        consumer was itself, and the gap was invisible because every reader
        went to YAML. Routing these two tools through the index means a
        projection that stops working fails a query instead of going quiet.

        The read is the generic recall read's (#4155): through the privacy
        wrapper, agent-scoped, bounded, and a row only while its canonical
        assertion is in an admitted state. A mode that writes no canonical
        assertions (anonymous) is refused, as ``recall(node_type=...)`` is,
        and a row written in one is withheld as ``canonical_absent`` later.
        """
        # registered_recall imports this package's ledger_index, and the
        # package's __init__ imports this module, so a module-level import
        # would be circular.
        from kestrel_sovereign.features.registered_recall import (
            RecallRefused,
            alias_data,
            alias_limit,
            alias_refused,
            fixed_recall_alias,
            read_page,
            withheld_clause,
            withheld_note,
        )
        from kestrel_sovereign.features.storage_access import resolve_feature_database

        alias = fixed_recall_alias(tool_name)
        noun = section.noun
        if not isinstance(include_retired, bool):
            return ToolResult.failed(
                f"{section.include_flag_name} must be a boolean, got "
                f"{type(include_retired).__name__}={include_retired!r}"
            )
        try:
            limit_val = alias_limit(limit)
        except RecallRefused as e:
            return alias_refused(alias, e, node_type=section.node_type, count=0)

        agent_id = self._projection_agent_id()
        if not agent_id:
            return ToolResult.failed(
                "Agent exposes no agent_id/did/id, so the strategy index "
                "cannot be scoped to this agent -- refusing rather than "
                "returning another agent's rows or a misleading empty list."
            )
        storage = getattr(self.agent, "storage", None)
        graph_store = getattr(storage, "graph", None) if storage else None
        # The page and the membership are two queries, so a reprojection
        # landing between them can leave the page describing the old index and
        # the membership the new one -- and in that interleaving every
        # divergence set comes out empty, so a just-resolved blocker is
        # returned and certified current. Reading membership on BOTH sides of
        # the page and requiring the two to be identical makes the check one
        # observation rather than two, the same fence #2960 puts around its
        # projection reads. A reprojection during the read is not a
        # divergence, so it is reported as a check that did not run.
        fence_before: Optional[Dict[str, Any]] = None
        try:
            # Only the membership matters here; whether THIS read saturated is
            # not carried forward, because a saturated pair that compares equal
            # is caught by the second read's own completeness flag below, and a
            # pair that stopped saturating cannot compare equal.
            fence_before, _ = await index_membership(
                graph_store, agent_id, section.node_type
            )
        except Exception as e:  # noqa: BLE001
            logger.debug(
                "strategy index membership unavailable for %s: %s",
                section.node_type,
                e,
            )
        try:
            page = await read_page(
                storage=storage,
                registry_db=resolve_feature_database(self.agent),
                agent_id=agent_id,
                node_types=alias.node_types,
                limit=limit_val,
                cursor=cursor or None,
                include_retired=include_retired,
            )
        except RecallRefused as e:
            return alias_refused(alias, e, node_type=section.node_type, count=0)
        except Exception as e:  # noqa: BLE001
            if is_execution_control_error(e):
                raise
            # A query failure is not an empty result. Reporting zero here is
            # the precise lie this ticket was filed on.
            logger.error(
                "strategy index recall failed for %s: %s", section.node_type, e
            )
            return ToolResult.failed(
                f"Could not read the strategy index: {e}",
                data={"node_type": section.node_type, "count": 0},
            )
        rows = [
            {
                **recalled_row(row.node),
                "home": row.home(),
                "canonical_status": row.canonical_status,
            }
            for row in page.rows
        ]

        data: Dict[str, Any] = {
            "count": len(rows),
            "limit_requested": limit_val,
            section.include_flag_name: include_retired,
            noun: rows,
            **alias_data(alias, page),
        }
        confirmation = (
            f"Retrieved {len(rows)} {noun[:-1] if len(rows) == 1 else noun} "
            f"from the strategy index (limit requested: {limit_val})"
            f"{withheld_clause(page)}"
        )
        # Rows the index holds that the read withheld: never silent, and named
        # for what they are (an absent assertion is not a hand edit).
        withheld = withheld_note(page)

        def unchecked(reason: str, explanation: str) -> ToolResult:
            if withheld is not None:
                explanation = f"{explanation} {withheld}"
            return self._unchecked_recall(confirmation, data, reason, explanation)

        # The divergence check runs on EVERY result, not only the empty one.
        # #3064: a non-empty answer was taken as proof the index was complete,
        # so one projected row standing in for two canonical ones returned a
        # clean, short list. Non-emptiness answers a narrower question than
        # the caller asked.
        if not self._ledger.readable:
            # An unreadable ledger gives no trustworthy membership to compare
            # against, so the check has nothing to say -- and says so rather
            # than letting silence read as agreement.
            return unchecked(
                "ledger_unreadable",
                f"{LEDGER_FILENAME} could not be read, so whether this list "
                "is the whole of it was not checked.",
            )

        # Membership, not a count: an index holding one row the ledger dropped
        # and missing one it still holds has the right total and the wrong
        # contents. Read from the WHOLE scoped projection rather than from the
        # page, because a divergence that sorts behind every canonical row is
        # invisible to a LIMIT and present in the database -- the page would
        # certify a clean index and a larger limit would then return deleted
        # guidance (#3064).
        try:
            membership, membership_complete = await index_membership(
                graph_store, agent_id, section.node_type
            )
            if fence_before is None:
                # The FIRST read failed, which is not the same as the index
                # moving -- reporting a reprojection that was never observed
                # sends an operator looking for the wrong thing.
                return unchecked(
                    "index_membership_unavailable",
                    "The strategy index could not be read in full, so whether "
                    "this list is the whole of it was not checked.",
                )
            if fence_before != membership:
                # The index moved under the read, so the page and this
                # membership describe different states and comparing them
                # would certify or accuse the wrong one.
                return unchecked(
                    "index_changed_during_read",
                    "The strategy index was reprojected while this list was "
                    "being read, so whether the list is the whole of it was "
                    "not checked. Ask again.",
                )
        except Exception as e:  # noqa: BLE001
            # The rows above are a real answer; only the check failed. Saying
            # nothing here would let a silent failure read as agreement.
            logger.debug(
                "strategy index membership unavailable for %s: %s",
                section.node_type,
                e,
            )
            return unchecked(
                "index_membership_unavailable",
                "The strategy index could not be read in full, so whether "
                "this list is the whole of it was not checked.",
            )

        if not membership_complete:
            return unchecked(
                "index_exceeds_membership_cap",
                f"The strategy index holds at least {MEMBERSHIP_READ_CAP} "
                f"{noun}, which is as far as one membership read can see, so "
                "whether this list is the whole of it was not checked.",
            )

        ledger_data = self._ledger.data
        # Membership is status-agnostic: whether a row is retired decides which
        # PAGE it belongs on, not whether the index should hold a node for it.
        all_ids = section.expected_row_id_list(ledger_data, include_retired=True)
        ledger_all = set(all_ids)
        indexed = set(membership)
        # Rows, not ids: two canonical rows sharing an id are two rows, and
        # counting the set would under-report the ledger to the caller.
        data["canonical_expected"] = len(
            section.expected_rows(ledger_data, include_retired=include_retired)
        )
        data["completeness_checked"] = True

        missing = ledger_all - indexed
        orphaned = indexed - ledger_all
        # Two canonical rows on one id project to one node, so the second
        # overwrites the first and one row is unreachable however healthy the
        # projection is. Counted separately because reprojecting cannot fix it.
        colliding = len(all_ids) - len(ledger_all)
        # Membership is a strictly weaker question than agreement: an
        # id-stable edit leaves the id and the status identical while the
        # indexed row goes stale. What a healthy index would hold is asked of
        # the projection's own carry-over rule rather than reconstructed here.
        canonical_rows = {
            section.row_id(row): row
            for row in section.expected_rows(ledger_data, include_retired=True)
        }
        misfiled = set()
        drifted = set()
        for row_id, indexed in membership.items():
            row = canonical_rows.get(row_id)
            if row is None:
                continue  # an orphan, already counted
            expected = section.expected_properties(agent_id, row)
            if str(expected.get("status") or "") != indexed.status:
                misfiled.add(row_id)
            elif (
                expected != indexed.properties
                or section.expected_label(row) != indexed.label
            ):
                drifted.add(row_id)

        fallback = "strategy_search"
        if include_retired:
            # The advice has to name a path that can actually return the rows
            # it is about: strategy_search excludes retired rows unless told
            # otherwise, so recommending it bare for a retired-mode recall
            # promises a fallback that structurally cannot answer (#3064).
            fallback = "strategy_search(..., include_retired=True)"

        if not (missing or orphaned or misfiled or colliding or drifted):
            if withheld is None:
                return ToolResult.ok(confirmation=confirmation, data=data)
            # The index agrees with the file, but the page left rows of it out:
            # a short or empty page over rows the file holds is not clean.
            return ToolResult.partial(
                confirmation=confirmation,
                error=f"{withheld} Use {fallback} to read the canonical file.",
                data=data,
            )

        data["index_stale"] = True
        divergences = []
        if missing:
            data["missing_count"] = len(missing)
            divergences.append(
                f"{len(missing)} of the {len(ledger_all)} {noun} "
                f"{LEDGER_FILENAME} holds are absent from it"
            )
        if orphaned:
            data["orphaned_count"] = len(orphaned)
            divergences.append(
                f"it holds {len(orphaned)} row(s) {LEDGER_FILENAME} no longer "
                "does"
            )
        if misfiled:
            data["misfiled_count"] = len(misfiled)
            divergences.append(
                f"{len(misfiled)} row(s) whose current/retired state it "
                f"disagrees with {LEDGER_FILENAME} on"
            )
        if drifted:
            data["drifted_count"] = len(drifted)
            divergences.append(
                f"{len(drifted)} row(s) whose indexed content no longer "
                f"matches {LEDGER_FILENAME}"
            )
        if colliding:
            data["colliding_count"] = colliding
            divergences.append(
                f"{colliding} canonical row(s) share an id with another, so "
                "the index can hold only one of each -- reprojecting cannot "
                f"fix that, {LEDGER_FILENAME} needs the duplicate ids resolved"
            )
        if missing or orphaned or misfiled or drifted:
            remedy = (
                "The index is stale or was never built -- restart the agent "
                f"to reproject, and use {fallback} to read the canonical file "
                "meanwhile."
            )
        else:
            # Collisions are the ONLY divergence here, and a restart would
            # reproduce the same overwrite. Telling the operator to reproject
            # after saying reprojection cannot fix it is advice that
            # contradicts itself.
            remedy = (
                f"Resolve the duplicate ids in {LEDGER_FILENAME}; until then "
                f"use {fallback} to read the canonical rows."
            )
        return ToolResult.partial(
            confirmation=confirmation,
            error=(
                f"The strategy index diverges from {LEDGER_FILENAME}: "
                + ", and ".join(divergences)
                + ". "
                + remedy
                + (f" {withheld}" if withheld is not None else "")
            ),
            data=data,
        )

    @tool(
        name="recall_patterns",
        description=(
            "Deprecated alias of recall(node_type='strategy_pattern'), removed "
            "in 0.67.0. "
            "Recall learned patterns from the strategy index (graph nodes of "
            "type 'strategy_pattern'). Superseded patterns are excluded by "
            "default; pass include_superseded=True to see them. Pass the "
            "returned next_cursor as cursor for the next page."
        ),
        category=ToolCategory.MEMORY,
        command_prefix="!patterns",
    )
    async def recall_patterns(
        self, limit: int = 25, include_superseded: bool = False, cursor: str = ""
    ) -> ToolResult:
        """
        Recall learned patterns through the graph index.

        Args:
            limit: Maximum patterns to return (1-200, default 25)
            include_superseded: Include patterns that have been retired
            cursor: The next_cursor of the previous page
        """
        return await self._recall_ledger(
            tool_name="recall_patterns",
            section=PATTERN_SECTION,
            limit=limit,
            include_retired=include_superseded,
            cursor=cursor,
        )

    @tool(
        name="recall_blockers",
        description=(
            "Deprecated alias of recall(node_type='strategy_blocker'), removed "
            "in 0.67.0. "
            "Recall blockers from the strategy index (graph nodes of type "
            "'strategy_blocker'). Resolved blockers are excluded by default; "
            "pass include_resolved=True to see them. Pass the returned "
            "next_cursor as cursor for the next page."
        ),
        category=ToolCategory.MEMORY,
        command_prefix="!blockers",
    )
    async def recall_blockers(
        self, limit: int = 25, include_resolved: bool = False, cursor: str = ""
    ) -> ToolResult:
        """
        Recall blockers through the graph index.

        Args:
            limit: Maximum blockers to return (1-200, default 25)
            include_resolved: Include blockers that have been resolved
            cursor: The next_cursor of the previous page
        """
        return await self._recall_ledger(
            tool_name="recall_blockers",
            section=BLOCKER_SECTION,
            limit=limit,
            include_retired=include_resolved,
            cursor=cursor,
        )

    @tool(
        name="strategy_reconcile_blockers",
        description=(
            "Check each active blocker against live GitHub issue state and "
            "report which reference already-closed issues. Pass apply='yes' to "
            "resolve the stale rows."
        ),
        category=ToolCategory.SYSTEM,
        command_prefix="!strategy-reconcile",
    )
    async def strategy_reconcile_blockers(self, apply: str = "no") -> ToolResult:
        """
        Reconcile the blocker ledger against live GitHub state.

        Args:
            apply: Set to 'yes' to resolve blockers whose issue is closed. Default 'no' (report only).
        """
        if not self._ledger.readable:
            # An unread ledger has no active blockers, so the reconcile would
            # report "no active blockers to check" -- a clean bill of health
            # for a check that never saw the rows.
            return self._ledger_unreadable_result(
                {
                    "applied": False,
                    "checked": 0,
                    "closed_count": 0,
                    "reason_code": LEDGER_UNAVAILABLE_REASON_CODE,
                }
            )
        applying = is_auto_fix(apply)
        report = await check_blockers(self._ledger.data, self._data)
        if not report.get("ran"):
            # The check never ran. Reporting "0 stale blockers" here would be
            # the same shape of lie the ticket was filed about.
            data: Dict[str, Any] = {
                "applied": False,
                "report": report,
                "reason_code": report.get("reason_code"),
            }
            if applying:
                # The morning briefing reports the last applied run. One that
                # could not check anything is recorded as such; leaving the
                # previous run's counts in place would hide the gap.
                data["recorded"] = await self._record_reconciliation(report)
            return ToolResult.failed(
                report.get("reason", "Blocker reconciliation could not run."),
                data=data,
            )

        closed = report.get("closed", [])
        body = self._format_reconcile_report(report)
        data = {
            "applied": False,
            "checked": report.get("checked", 0),
            "closed_count": len(closed),
            "unresolvable_count": len(report.get("unresolvable", [])),
            "report": report,
        }
        if not applying:
            if not closed:
                return ToolResult.ok(confirmation=body, data=data)
            return ToolResult.partial(
                confirmation=body,
                error=(
                    f"apply={apply!r}: this is a report-only reconcile, no "
                    f"blocker was resolved. Re-run with apply='yes' to resolve "
                    f"the {len(closed)} stale row(s)."
                ),
                data=data,
            )

        # The GitHub check above ran without the lock -- it is a network read
        # of live state, not a ledger mutation. The rows are re-found by id
        # under the lock, so a row another call changed meanwhile is resolved
        # against its current state, and one resolved meanwhile is left as it
        # was resolved.
        async with self._ledger_mutation_lock:
            today = date.today()
            reconciled_at = datetime.now(timezone.utc)
            configured = configured_repos(self._data)
            self_repo = get_github_self_repo()

            def resolve_closed(ledger: StrategyLedger) -> List[str]:
                resolved: List[str] = []
                for entry in closed:
                    _, row = ledger.find(str(entry.get("id") or ""))
                    if row is None or row.get("resolved_at"):
                        continue
                    # GitHub's answer is about the issue the check read. The
                    # check read the copy loaded at start, so a row edited on
                    # disk since to name another issue is not resolved by it.
                    reference = resolve_blocker_reference(
                        row, configured, self_repo
                    )
                    if (reference.repo, reference.number) != (
                        entry.get("repo"),
                        entry.get("number"),
                    ):
                        continue
                    ledger.resolve_blocker(
                        row, resolution=closing_resolution(entry, today)
                    )
                    resolved.append(str(row.get("id")))
                ledger.data[RECONCILIATION_KEY] = reconciliation_summary(
                    report, resolved, reconciled_at
                )
                return resolved

            commit = self._ledger.commit(resolve_closed)
            resolved = commit.value
            data["resolved_ids"] = resolved
            outcome = (
                f"Resolved {len(resolved)} stale blocker(s)."
                if resolved
                else "No blocker needed resolving."
            )
            result, snapshot = self._persisted_ledger_result(
                commit,
                confirmation=f"{body}\n\n{outcome}",
                data={**data, "applied": True},
                not_done={"applied": False, "resolved_ids": []},
            )
        if snapshot is not None:
            await self._reindex_ledger(snapshot)
        return result

    async def _record_reconciliation(self, report: Dict[str, Any]) -> bool:
        """Record an applied reconcile that could not run. Returns persisted."""
        async with self._ledger_mutation_lock:
            summary = reconciliation_summary(report, [], datetime.now(timezone.utc))

            def record(ledger: StrategyLedger) -> None:
                ledger.data[RECONCILIATION_KEY] = summary

            result, snapshot = self._persisted_ledger_result(
                self._ledger.commit(record),
                confirmation="Blocker reconciliation recorded.",
                data={},
                not_done={},
            )
        if snapshot is not None:
            await self._reindex_ledger(snapshot)
        persisted = bool((result.data or {}).get("persisted"))
        if not persisted:
            logger.warning(
                "Blocker reconciliation outcome not recorded: %s", result.error
            )
        return persisted

    @staticmethod
    def _format_reconcile_report(report: Dict[str, Any]) -> str:
        lines = ["## Blocker Reconciliation"]
        checked = report.get("checked", 0)
        unchecked = report.get("unresolvable", [])
        if not checked and not unchecked:
            # "Every active blocker still references an open issue" would read
            # as a clean bill of health for a check that had nothing to check.
            return "\n".join(lines + ["No active blockers to check."])
        lines.append(f"Checked {checked} active blocker(s).")
        if unchecked:
            # Say it up front, not only in the section below: a run where every
            # row was skipped must not read like a run where every row passed.
            lines.append(
                f"{len(unchecked)} active blocker(s) could not be checked."
            )
        closed = report.get("closed", [])
        if closed:
            lines.append("")
            lines.append("### Referencing closed issues")
            for entry in closed:
                lines.append(
                    f"- [{entry.get('id')}] {entry.get('repo')}#"
                    f"{entry.get('number')}: {entry.get('title')}"
                )
        if unchecked:
            lines.append("")
            lines.append("### Could not be checked")
            for entry in unchecked:
                line = f"- [{entry.get('id')}] {entry.get('issue')}"
                if entry.get("reason") == AMBIGUOUS_REPO:
                    # Name the actual problem. "Could not be checked" alone
                    # invites the reader to assume a transient GitHub failure,
                    # when the fix is one field on the row.
                    candidates = ", ".join(entry.get("candidate_repos") or [])
                    line += (
                        f" -- names no repository, and {candidates} are all "
                        "configured. Set repo on the row to check it."
                    )
                elif entry.get("reason") == AMBIGUOUS_REPO_NAME:
                    candidates = ", ".join(entry.get("candidate_repos") or [])
                    line += (
                        f" -- its repository name could be any of {candidates}. "
                        "Set repo on the row to owner/repo to check it."
                    )
                elif entry.get("reason") == CONFLICTING_REPOS:
                    line += (
                        f" -- its issue reference names "
                        f"{entry.get('conflicting_repo')}, but the row is read "
                        f"in {entry.get('repo')}. Make repo and issue name the "
                        "same repository to check it."
                    )
                elif entry.get("reason") == INFERRED_REPO_MISMATCH:
                    line += (
                        f" -- names no repository, and {entry.get('repo')}#"
                        f"{entry.get('number')} was {entry.get('detail')}, so "
                        "it is not this row's issue. Set repo on the row to "
                        "check it."
                    )
                elif entry.get("number") is None:
                    line += " -- names no issue number."
                elif not entry.get("repo"):
                    line += " -- names no repository."
                else:
                    line += (
                        f" -- GitHub did not answer for {entry.get('repo')}#"
                        f"{entry.get('number')}."
                    )
                lines.append(line)
        if not closed and not unchecked:
            lines.append("Every active blocker still references an open issue.")
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Tools: GitHub-powered (delegated to sub-modules)
    # ------------------------------------------------------------------

    @tool(
        name="morning_signal",
        description="Generate a morning strategic briefing -- milestone status, blockers, the last 24h of workflow runs (failures and persistently failing workflows), recommended work items. Pulls live data from GitHub when GITHUB_TOKEN is available.",
        category=ToolCategory.SYSTEM,
        command_prefix="!morning",
    )
    async def morning_signal(self) -> ToolResult:
        """Generate the Morning Signal briefing from strategic memory + live GitHub data."""
        # The merged view, not ``self._data``: the briefing has always led with
        # blockers, and the file split must not quietly empty that section.
        data = self._strategy_data_view()
        briefing = await generate_morning_signal(
            data,
            await assess_workflow_runs(self.agent, data),
            blocker_reconciliation=self._ledger.data.get(RECONCILIATION_KEY),
        )
        return ToolResult.ok(
            confirmation=briefing,
            data={"briefing": briefing},
        )

    def _dispatch_workflow_name(self) -> str:
        """Return the stable workflow capability selected by strategy config."""

        config = self._data.get("morning_signal_config", {})
        configured = (
            config.get("dispatch_workflow") if isinstance(config, dict) else None
        )
        name = str(configured or _DEFAULT_DISPATCH_WORKFLOW).strip()
        return name or _DEFAULT_DISPATCH_WORKFLOW

    def _resolve_dispatch_workflow(self, name: str):
        """Resolve one live contributed workflow without importing its owner."""

        registry = getattr(self.agent, "operator_registry", None)
        resolve = getattr(registry, "get_workflow_registration", None)
        if not callable(resolve):
            return None
        try:
            return resolve(name)
        except Exception:  # noqa: BLE001 - capability lookup fails closed
            logger.exception(
                "Strategic Memory could not inspect workflow capability %r", name
            )
            return None

    def _dispatch_session_id(self) -> str:
        """Use the live turn session when present, else a system audit scope."""

        resolve = getattr(self.agent, "get_turn_bound_session_id", None)
        if callable(resolve):
            try:
                session_id = resolve()
            except Exception:  # noqa: BLE001 - audit fallback is deterministic
                session_id = None
            if isinstance(session_id, str) and session_id.strip():
                return session_id.strip()
        return "strategic-memory"

    @tool(
        name="signal_dispatch",
        description=(
            "Pick the highest-priority issue from strategic memory and start "
            "it through a live feature-contributed dispatch workflow. Preview "
            "with mode='suggest'; execute fails closed when no compatible "
            "workflow capability and governed runner are enabled. When Talon "
            "policy names another agent as the host's dispatcher, execute "
            "instead sends that agent a work order (send_a2a_task) and arms "
            "wait('a2a:<dispatch_id>', mode='signal') for its report, one "
            "order at a time."
        ),
        category=ToolCategory.SYSTEM,
        command_prefix="!dispatch",
    )
    async def signal_dispatch(self, mode: str = "execute") -> ToolResult:
        """Preview or execute the top issue, here or through its executor."""

        mode = _normalize_choice(mode or "", _DISPATCH_MODE_ALIASES)
        if mode not in ("execute", "suggest"):
            return ToolResult.failed(
                f"Invalid mode '{mode}'. Must be one of: execute, suggest.",
                data={
                    "mode": mode,
                    "dispatched": False,
                    "reason_code": "INVALID_DISPATCH_MODE",
                },
            )

        workflow_name = self._dispatch_workflow_name()
        call = self._named_tool_call()
        try:
            executor = await self._dispatch_executor(call)
        except _DispatcherPolicyUnconfirmed as exc:
            # Launching here may be refused as TALON_NOT_DISPATCHER every
            # time, and sending the work elsewhere could hand it to an agent
            # Talon does not name (#3838).
            return ToolResult.partial(
                confirmation=(
                    "## Signal Dispatch"
                    + (" (suggest)" if mode == "suggest" else "")
                    + f"\nCould not confirm which agent runs this agent's "
                    f"dispatches: {exc}. Nothing was dispatched. This is not "
                    "the same as having nothing to do."
                ),
                error=f"Talon's dispatcher policy is unconfirmed: {exc}",
                data={
                    "mode": mode,
                    "issue": None,
                    "workflow": workflow_name,
                    "dispatched": False,
                    "skipped": [],
                    "reason_code": "DISPATCHER_POLICY_UNCONFIRMED",
                },
            )
        if executor is not None:
            async with self._work_order_lock:
                return await self._dispatch_to_executor(
                    mode, workflow_name, executor, call
                )

        try:
            run_history = await read_run_history(self.agent)
        except RunHistoryUnreadable as exc:
            return self._run_history_unconfirmed(
                mode,
                workflow_name,
                "Talon's run history",
                exc,
                error=f"Talon's run history is unconfirmed: {exc}",
                extra={},
            )
        try:
            workspaces = talon_workspaces(self.agent)
        except TalonWorkspaceProviderOutdated as exc:
            # Without the read, a candidate in a repository nobody has
            # provisioned a Talon workspace for is started and then fails at
            # talon_run, unattended (#3548).
            return ToolResult.partial(
                confirmation=(
                    "## Signal Dispatch"
                    + (" (suggest)" if mode == "suggest" else "")
                    + f"\nCould not confirm which repositories have a Talon "
                    f"workspace: {exc}. Nothing was dispatched -- without it, "
                    "a run could be started for a repository whose workspace "
                    "Talon then refuses. This is not the same as having "
                    "nothing to do."
                ),
                error=f"Talon workspace readiness is unconfirmed: {exc}",
                data={
                    "mode": mode,
                    "issue": None,
                    "workflow": workflow_name,
                    "dispatched": False,
                    "skipped": [],
                    "reason_code": "TALON_WORKSPACE_UNCONFIRMED",
                    "requirement": exc.requirement,
                },
            )
        selected = await self._select_issue(
            mode,
            workflow_name,
            run_history=run_history,
            workspaces=workspaces,
            extra={},
        )
        if isinstance(selected, ToolResult):
            return selected
        issue, skipped, skipped_text = selected

        if mode == "suggest":
            body = (
                "## Signal Dispatch (suggest)\n"
                f"**Top issue:** {issue['repo']}#{issue['issue_number']}: "
                f"{issue['issue_title']}\n"
                f"**Priority:** {issue['priority']}\n"
                f"**Context:** {issue.get('context', 'N/A')}\n\n"
                f"Execute mode will request the contributed `{workflow_name}` "
                "workflow; no work was started by this preview."
                + skipped_text
            )
            return ToolResult.ok(
                confirmation=body,
                data={
                    "mode": "suggest",
                    "issue": issue,
                    "workflow": workflow_name,
                    "dispatched": False,
                    "skipped": skipped,
                    "body": body,
                },
            )

        registration = self._resolve_dispatch_workflow(workflow_name)
        if registration is None:
            return ToolResult.failed(
                f"Dispatch capability '{workflow_name}' is unavailable. Install "
                "and enable a feature that contributes that workflow, and enable "
                "a workflow runner exposing governed 'workflow_run'; the selected "
                "issue was not dispatched.",
                data={
                    "mode": "execute",
                    "issue": issue,
                    "workflow": workflow_name,
                    "dispatched": False,
                    "skipped": skipped,
                    "reason_code": "DISPATCH_CAPABILITY_UNAVAILABLE",
                },
            )

        execute_named_tool = getattr(self.agent, "execute_named_tool", None)
        if not callable(execute_named_tool):
            return ToolResult.failed(
                "Governed named-tool dispatch is unavailable on this agent "
                "runtime. Upgrade the host before enabling Strategic Memory "
                "dispatch; the selected issue was not dispatched.",
                data={
                    "mode": "execute",
                    "issue": issue,
                    "workflow": workflow_name,
                    "dispatched": False,
                    "skipped": skipped,
                    "reason_code": "GOVERNED_DISPATCH_UNAVAILABLE",
                },
            )

        params = {
            "repo": issue["repo"],
            "issue": issue["issue_number"],
            "issue_title": issue["issue_title"],
            "priority": issue["priority"],
            "context": issue.get("context", ""),
        }
        try:
            runner_result = await execute_named_tool(
                _WORKFLOW_RUN_TOOL,
                {"name": workflow_name, "params": params},
                session_id=self._dispatch_session_id(),
                source=_DISPATCH_SOURCE,
            )
        except ToolNotRegisteredError:
            logger.info(
                "Strategic Memory dispatch workflow %r has no governed runner",
                workflow_name,
            )
            return ToolResult.failed(
                "The dispatch workflow is registered, but no enabled feature "
                "exposes the governed 'workflow_run' runner. Enable the "
                "Workflows feature and retry; the selected issue was not "
                "dispatched.",
                data={
                    "mode": "execute",
                    "issue": issue,
                    "workflow": workflow_name,
                    "dispatched": False,
                    "skipped": skipped,
                    "reason_code": "WORKFLOW_RUNNER_UNAVAILABLE",
                },
            )
        except Exception as exc:  # noqa: BLE001 - existing tool boundary
            if is_execution_control_error(exc):
                raise
            logger.error(
                "Strategic Memory dispatch runner failed for workflow %r: %s\n%s",
                workflow_name, exception_log_summary(exc), exception_frames(exc),
            )
            return ToolResult.failed(
                "The governed workflow runner did not confirm acceptance of "
                "the selected issue; it may have started. Reconcile workflow "
                "state before retrying.",
                data={
                    "mode": "execute",
                    "issue": issue,
                    "workflow": workflow_name,
                    "dispatched": None,
                    "skipped": skipped,
                    "reason_code": "WORKFLOW_RUNNER_UNCONFIRMED",
                },
            )

        runner_payload = tool_payload(runner_result)
        if not tool_succeeded(runner_payload):
            runner_error = (
                runner_payload.get("error")
                or "the workflow runner did not confirm acceptance"
            )
            return ToolResult.failed(
                f"Dispatch workflow '{workflow_name}' did not start: "
                f"{runner_error}",
                data={
                    "mode": "execute",
                    "issue": issue,
                    "workflow": workflow_name,
                    "capability_owner": getattr(registration, "owner", ""),
                    "dispatched": False,
                    "skipped": skipped,
                    "reason_code": "WORKFLOW_RUN_REJECTED",
                    "runner_result": runner_payload,
                },
            )

        result_data = runner_payload.get("data")
        run_id = result_data.get("run_id") if isinstance(result_data, dict) else None
        body = (
            f"Dispatch workflow '{workflow_name}' accepted "
            f"{issue['repo']}#{issue['issue_number']}"
            + (f" as run {run_id}." if run_id else ".")
            + skipped_text
        )
        return ToolResult.ok(
            confirmation=body,
            data={
                "mode": "execute",
                "issue": issue,
                "workflow": workflow_name,
                "workflow_run_id": run_id,
                "capability_owner": getattr(registration, "owner", ""),
                "dispatched": True,
                "skipped": skipped,
                "runner_result": runner_payload,
            },
        )

    def _named_tool_call(self) -> Optional[NamedToolCall]:
        """Call tools by name through governed dispatch, audited as this tool.

        ``None`` when this agent runtime has no governed named-tool dispatch.
        """
        execute_named_tool = getattr(self.agent, "execute_named_tool", None)
        if not callable(execute_named_tool):
            return None
        session_id = self._dispatch_session_id()

        async def call(name: str, args: Dict[str, Any]) -> Any:
            return await execute_named_tool(
                name, args, session_id=session_id, source=_DISPATCH_SOURCE
            )

        return call

    async def _dispatch_executor(self, call: Optional[NamedToolCall]) -> Optional[str]:
        """The agent that runs this agent's dispatches, or ``None`` for this one.

        kestrel-feature-talon lets a host name one agent its only Talon
        dispatcher and refuses a launch on any other (#57). A queue owner that
        is not that agent keeps selection and delegates execution to it
        (#3838). Which agent that is comes from this agent's own Talon: the
        policy ``talon_get_config`` reports is the one its launches load,
        from whatever file Talon was configured with, so this cannot name an
        executor Talon's launch gate does not. An agent with no ``talon`` wait
        provider has no Talon and runs its own dispatches. A policy with no
        ``dispatcher`` lets every agent launch. The agent is matched by its
        public ``agent_name``, as Talon matches it.

        Raises :class:`_DispatcherPolicyUnconfirmed` when Talon cannot be
        asked, does not answer, or reports a dispatcher that names no agent:
        reading any of them as "this agent may dispatch" would launch here
        anyway.
        """
        registry = getattr(self.agent, "wait_registry", None)
        if registry is None or registry.get(TALON_WAIT_KIND) is None:
            return None
        if call is None:
            raise _DispatcherPolicyUnconfirmed(
                "Talon is loaded on this agent, but governed named-tool "
                "dispatch is unavailable on this agent runtime, so Talon "
                "cannot be asked which agent may start its runs"
            )
        try:
            answer = await call(_TALON_CONFIG_TOOL, {})
        except ToolNotRegisteredError as exc:
            raise _DispatcherPolicyUnconfirmed(
                f"Talon is loaded on this agent, but no enabled feature exposes "
                f"'{_TALON_CONFIG_TOOL}' to report its policy"
            ) from exc
        except Exception as exc:  # noqa: BLE001 - sanitize the tool boundary
            if is_execution_control_error(exc):
                raise
            raise _DispatcherPolicyUnconfirmed(
                f"'{_TALON_CONFIG_TOOL}' raised {type(exc).__name__}: {exc}"
            ) from exc
        payload = tool_payload(answer)
        if not tool_succeeded(payload):
            raise _DispatcherPolicyUnconfirmed(
                f"'{_TALON_CONFIG_TOOL}' did not report Talon's policy: "
                f"{payload.get('error') or 'no reason given'}"
            )
        data = payload.get("data")
        policy = data.get("policy") if isinstance(data, dict) else None
        if not isinstance(policy, dict):
            raise _DispatcherPolicyUnconfirmed(
                f"'{_TALON_CONFIG_TOOL}' reported no policy"
            )
        dispatcher = policy.get(_TALON_DISPATCHER_FIELD)
        if dispatcher is None:
            return None
        if not isinstance(dispatcher, str) or not dispatcher.strip():
            raise _DispatcherPolicyUnconfirmed(
                f"talon.policy.{_TALON_DISPATCHER_FIELD} is {dispatcher!r}, "
                "which names no agent"
            )
        dispatcher = dispatcher.strip()
        own = getattr(self.agent, "agent_name", None)
        if isinstance(own, str) and own.strip() == dispatcher:
            return None
        return dispatcher

    @staticmethod
    def _run_history_unconfirmed(
        mode: str,
        workflow_name: str,
        history_name: str,
        exc: RunHistoryUnreadable,
        *,
        error: str,
        extra: Dict[str, Any],
    ) -> ToolResult:
        # The run history is how selection knows an issue's last run asked a
        # question nobody has answered (#3398). Selecting without all of it
        # could dispatch that same run again.
        return ToolResult.partial(
            confirmation=(
                "## Signal Dispatch"
                + (" (suggest)" if mode == "suggest" else "")
                + f"\nCould not confirm {history_name}: {exc}. Nothing "
                "was dispatched -- without it, re-dispatching an issue "
                "whose last run is still waiting on an answer cannot be "
                "ruled out. This is not the same as having nothing to do."
            ),
            error=error,
            data={
                "mode": mode,
                "issue": None,
                "workflow": workflow_name,
                "dispatched": False,
                "skipped": [],
                "reason_code": "RUN_HISTORY_UNCONFIRMED",
                # Set when the provider predates the read (#3446): an
                # upgrade fixes it, where a retry does not.
                "requirement": exc.requirement,
                **extra,
            },
        )

    async def _select_issue(
        self,
        mode: str,
        workflow_name: str,
        *,
        run_history: RunHistory,
        workspaces: Any,
        extra: Dict[str, Any],
    ):
        """Select the top issue, or the result that says why none was.

        Returns ``(issue, skipped, skipped_text)``, or a :class:`ToolResult`
        when nothing was selected. ``extra`` is merged into that result's data.
        """
        selection: Dict[str, Any] = {}
        issue = await pick_top_issue(
            self._strategy_data_view(),
            selection,
            run_history=run_history,
            talon_workspaces=workspaces,
        )
        # Candidates passed over because they are not on the allow-list --
        # closed, not agent-ready, in the wrong repository (#3464), an epic or
        # the Sovereign's (#3468) -- because a pull request already works
        # them (#3317), because their last Talon run asked a question
        # nothing since has answered (#3398), or because Talon has no usable
        # workspace for their repository (#3548). Every outcome carries them:
        # "skipped #3310 -- PR #3311 open" is what an orchestrator reading the
        # run needs, not a silence, and a suggest run that names each refusal
        # is evidence the gates hold.
        skipped = (
            list(selection.get("eligibility_exclusions") or [])
            + list(selection.get("open_pr_exclusions") or [])
            + list(selection.get("run_exclusions") or [])
            + list(selection.get("workspace_exclusions") or [])
        )
        skipped_text = (
            "\n**Skipped:**\n"
            + "\n".join(f"- {describe_exclusion(entry)}" for entry in skipped)
            if skipped
            else ""
        )
        checked = selection.get("blockers_checked", 0)
        candidates_checked = selection.get("candidates_checked", 0)
        candidates_unreadable = selection.get("candidates_unreadable", 0)
        workspaces_unconfirmed = sorted(
            {
                str(entry.get("repo"))
                for entry in selection.get("workspace_exclusions") or []
                if entry.get("reason") == EXCLUDED_TALON_WORKSPACE_UNCONFIRMED
            }
        )
        # Each code stays a literal reason_code dict entry: the declared-code
        # drift test scans the source for those literals (#3184).
        unconfirmed: Optional[Dict[str, str]] = None
        if not issue and checked and selection.get("blockers_unreadable") == checked:
            # Every blocker it tried to confirm came back unreadable. Before
            # #3280 a qualified blocker was dispatched without asking GitHub,
            # so selection could not fail on a network fault; now it asks, and
            # "nothing is actionable" and "GitHub could not be reached" must
            # not render the same. This is not the first answer, it is no answer.
            unconfirmed = {
                "reason_code": "BLOCKERS_UNCONFIRMED",
                "finding": f"Could not confirm any of {checked} blocker issue(s) "
                "with GitHub -- every read was unreadable.",
                "error": "GitHub could not confirm any blocker issue",
            }
        elif not issue and candidates_unreadable:
            # Milestone/backlog candidates withheld because GitHub could not
            # say whether an open PR already works them, or whether anything
            # since their last Talon run authorizes a retry. Withholding is
            # right; reporting the result as an empty backlog is not (#3367).
            # Any one of them may have been the pick.
            unconfirmed = {
                "reason_code": "CANDIDATES_UNCONFIRMED",
                "finding": f"Could not confirm {candidates_unreadable} of "
                f"{candidates_checked} milestone/backlog candidate issue(s) "
                "with GitHub -- their pull-request linkage or post-run "
                "activity was unreadable, so they were withheld.",
                "error": "GitHub could not confirm pull-request linkage or "
                f"post-run activity for {candidates_unreadable} candidate "
                "issue(s)",
            }
        elif not issue and workspaces_unconfirmed:
            # A candidate every other gate passed, withheld because Talon
            # could not say whether its repository has a workspace (#3548).
            # It may have been the pick.
            unconfirmed = {
                "reason_code": "TALON_WORKSPACE_UNCONFIRMED",
                "finding": "Could not confirm that Talon has a workspace for "
                f"{', '.join(workspaces_unconfirmed)} -- its readiness read did "
                "not answer, so the candidate issue(s) there were withheld.",
                "error": "Talon could not confirm a workspace for "
                f"{len(workspaces_unconfirmed)} repository(ies)",
            }
        if unconfirmed is not None:
            return ToolResult.partial(
                confirmation=(
                    "## Signal Dispatch"
                    + (" (suggest)" if mode == "suggest" else "")
                    + f"\n{unconfirmed['finding']} Nothing was dispatched; "
                    "this is not the same as having nothing to do."
                    + skipped_text
                ),
                error=unconfirmed["error"],
                data={
                    "mode": mode,
                    "issue": None,
                    "workflow": workflow_name,
                    "dispatched": False,
                    "skipped": skipped,
                    "reason_code": unconfirmed["reason_code"],
                    "blockers_checked": checked,
                    "candidates_checked": candidates_checked,
                    "candidates_unreadable": candidates_unreadable,
                    "workspaces_unconfirmed": workspaces_unconfirmed,
                    **extra,
                },
            )
        if not issue:
            return ToolResult.ok(
                confirmation=(
                    "## Signal Dispatch"
                    + (" (suggest)" if mode == "suggest" else "")
                    + "\nNo actionable issue found."
                    + skipped_text
                ),
                data={
                    "mode": mode,
                    "issue": None,
                    "workflow": workflow_name,
                    "dispatched": False,
                    "skipped": skipped,
                    **extra,
                },
            )
        return issue, skipped, skipped_text

    async def _dispatch_to_executor(
        self,
        mode: str,
        workflow_name: str,
        executor: str,
        call: NamedToolCall,
    ) -> ToolResult:
        """Select the top issue and send ``executor`` its work order (#3838).

        Selection reads ``executor``'s answers to this agent's work orders, not
        this agent's own Talon, whose registry holds none of its runs and whose
        workspaces are not the ones the work runs in. Nothing is selected or
        sent while any dispatch to ``executor`` is unsettled: it may be an
        order for the very issue selection would pick next. Suggest mode says
        what execute would do now, so it applies the same gate.
        """
        base = {
            "mode": mode,
            "issue": None,
            "workflow": workflow_name,
            "executor": executor,
            "dispatched": False,
            "skipped": [],
        }
        try:
            run_history = await read_executor_run_history(
                executor, call, self._settled_work_orders
            )
        except ToolNotRegisteredError as exc:
            return ToolResult.failed(
                f"{executor} runs this agent's dispatches, but its work reports "
                f"cannot be read: {exc}. Enable the Peers feature and retry; "
                "nothing was dispatched.",
                data={**base, "reason_code": "WORK_ORDER_UNAVAILABLE"},
            )
        except RunHistoryUnreadable as exc:
            return self._run_history_unconfirmed(
                mode,
                workflow_name,
                f"{executor}'s work reports",
                exc,
                error=f"{executor}'s work reports are unconfirmed: {exc}",
                extra={"executor": executor},
            )
        if run_history.unplaced:
            # Answers that would hold back an issue their task does not name:
            # they cannot be applied, so they are reported with every outcome.
            base["unplaced_answers"] = list(run_history.unplaced)
        if run_history.outstanding:
            return self._executor_busy(mode, executor, run_history.outstanding, base)

        # Another agent's Talon is not asked: the executor's refusal of an
        # order stands in for its workspace answer (#3838).
        selected = await self._select_issue(
            mode,
            workflow_name,
            run_history=run_history,
            workspaces=None,
            extra={
                key: base[key]
                for key in ("executor", "unplaced_answers")
                if key in base
            },
        )
        if isinstance(selected, ToolResult):
            return selected
        issue, skipped, skipped_text = selected

        if mode == "suggest":
            body = (
                "## Signal Dispatch (suggest)\n"
                f"**Top issue:** {issue['repo']}#{issue['issue_number']}: "
                f"{issue['issue_title']}\n"
                f"**Priority:** {issue['priority']}\n"
                f"**Context:** {issue.get('context', 'N/A')}\n\n"
                f"Execute mode will send {executor} a `{WORK_ORDER_SCHEMA}` "
                "work order; no work was started by this preview."
                + skipped_text
            )
            return ToolResult.ok(
                confirmation=body,
                data={
                    **base,
                    "issue": issue,
                    "skipped": skipped,
                    "body": body,
                },
            )
        return await self._send_work_order(
            issue, executor, call, skipped, skipped_text, base
        )

    @staticmethod
    def _describe_outstanding(order: OutstandingOrder) -> str:
        """One line naming a dispatch to the executor that is not settled."""
        target = (
            f" on {order.repo}#{order.issue_number}"
            if order.repo is not None and order.issue_number is not None
            else ""
        )
        what = (
            f"work order {order.order_id}{target} (dispatch {order.dispatch_id})"
            if order.order_id
            else f"dispatch {order.dispatch_id}{target}"
        )
        return f"{what}: {order.detail or order.delivery_state}"

    def _executor_busy(
        self,
        mode: str,
        executor: str,
        outstanding: Tuple[OutstandingOrder, ...],
        base: Dict[str, Any],
    ) -> ToolResult:
        first = self._describe_outstanding(outstanding[0])
        more = len(outstanding) - 1
        return ToolResult.ok(
            confirmation=(
                "## Signal Dispatch"
                + (" (suggest)" if mode == "suggest" else "")
                + f"\n{executor} has not settled {first}"
                + (f"; and {more} more dispatch(es)" if more else "")
                + ". Nothing was dispatched: an unsettled dispatch may be an "
                "order for the very issue selection would pick next, so "
                f"signal_dispatch sends {executor} one work order at a time."
            ),
            data={
                **base,
                "outstanding": [asdict(order) for order in outstanding],
            },
        )

    async def _send_work_order(
        self,
        issue: Dict[str, Any],
        executor: str,
        call: NamedToolCall,
        skipped: List[Dict[str, Any]],
        skipped_text: str,
        base: Dict[str, Any],
    ) -> ToolResult:
        """Send ``executor`` the work order for ``issue`` and arm its wake.

        The outcome is the executor's report on the order, not anything
        launched here. The sender of an A2A task gets no wake of its own when
        the recipient answers it (#3755), so ``wait('a2a:<dispatch_id>',
        mode='signal')`` is what wakes this agent then. The order's dispatch
        is recorded by the Peers outbound audit, which is what the next
        selection reads.
        """
        repo, number = issue["repo"], issue["issue_number"]
        order_id = f"wo-{number}-{uuid4().hex[:8]}"
        order = {
            "schema": WORK_ORDER_SCHEMA,
            "order_id": order_id,
            "repo": repo,
            "issue": number,
            "action": "claim",
            "resume_branch": None,
            "talon": {},
            "verify": [],
            "context": " ".join(
                f"{issue['issue_title']} ({issue['priority']} priority), "
                f"selected by signal_dispatch. {issue.get('context') or ''}".split()
            ),
        }
        data = {
            **base,
            "mode": "execute",
            "issue": issue,
            "skipped": skipped,
            "order_id": order_id,
            "work_order": order,
        }
        try:
            sent = await call(
                SEND_TASK_TOOL,
                {
                    "recipient": executor,
                    "message": (
                        f"Work order {order_id}: claim {repo}#{number} "
                        f"({issue['issue_title']}). The order is the "
                        f"{WORK_ORDER_SCHEMA} data part."
                    ),
                    "parts": [{"data": order}],
                },
            )
        except ToolNotRegisteredError:
            return ToolResult.failed(
                f"{executor} runs this agent's dispatches, but no enabled "
                f"feature here exposes '{SEND_TASK_TOOL}'. Enable the Peers "
                "feature and retry; no work order was sent.",
                data={**data, "reason_code": "WORK_ORDER_UNAVAILABLE"},
            )
        except Exception as exc:  # noqa: BLE001 - sanitize the tool boundary
            if is_execution_control_error(exc):
                raise
            logger.error(
                "Strategic Memory could not send work order %s to %s: %s\n%s",
                order_id, executor, exception_log_summary(exc), exception_frames(exc),
            )
            return ToolResult.failed(
                f"Sending work order {order_id} for {repo}#{number} to "
                f"{executor} failed before its delivery was confirmed, so it "
                "may have arrived. The next signal_dispatch waits on any "
                f"dispatch to {executor} it cannot settle; "
                f"list_outbound_a2a_tasks(recipient='{executor}') shows it.",
                data={**data, "dispatched": None, "reason_code": "WORK_ORDER_UNCONFIRMED"},
            )
        payload = tool_payload(sent)
        result = payload.get("data")
        result = result if isinstance(result, dict) else {}
        dispatch_id = result.get("dispatch_id")
        dispatch_id = (
            dispatch_id.strip()
            if isinstance(dispatch_id, str) and dispatch_id.strip()
            else None
        )
        data.update(
            dispatch_id=dispatch_id,
            remote_task_id=result.get("remote_task_id"),
            send_result=payload,
        )
        delivered = tool_succeeded(payload)
        # Peers reports ``sent``: False when nothing was delivered, None when
        # delivery is uncertain, True when the executor acknowledged the order.
        # A refusal before Peers ran (a permission hook) reports neither a
        # ``sent`` nor a dispatch.
        sent_flag = result.get("sent")
        if not delivered and (
            sent_flag is False or ("sent" not in result and dispatch_id is None)
        ):
            return ToolResult.failed(
                f"Work order {order_id} for {repo}#{number} was not sent to "
                f"{executor}: {payload.get('error') or 'the send was refused'}",
                data={**data, "reason_code": "WORK_ORDER_REJECTED"},
            )
        if dispatch_id is None:
            return ToolResult.failed(
                f"'{SEND_TASK_TOOL}' reported work order {order_id} for "
                f"{repo}#{number} to {executor} without naming its dispatch, so "
                "neither its delivery nor its report can be followed. Inspect "
                f"list_outbound_a2a_tasks(recipient='{executor}') before "
                "sending it again; the next signal_dispatch waits on any "
                "dispatch it cannot settle.",
                data={
                    **data,
                    "dispatched": True if delivered or sent_flag is True else None,
                    "reason_code": "WORK_ORDER_UNCONFIRMED",
                },
            )
        # Armed for an uncertain delivery too: its wait reconciles the
        # dispatch, so whatever the executor makes of the order still wakes
        # this agent.
        wake = f"a2a:{dispatch_id}"
        wake_error = await self._arm_work_order_wake(call, wake, executor, order_id)
        data["wake"] = (
            wake if wake_error is None or wake_error.unknown else None
        )
        data["wake_confirmed"] = (
            True if wake_error is None else None if wake_error.unknown else False
        )
        unarmed = (
            ""
            if wake_error is None
            else (
                f" The wait on {wake} that wakes this agent when {executor} reports may "
                f"have been armed ({wake_error.detail}). Reconcile the current "
                "watch before attempting to arm it again."
                if wake_error.unknown else
                f" The wait that wakes this agent when {executor} reports was "
                f"not armed ({wake_error.detail}); arm wait(target='{wake}', "
                "mode='signal'), because nothing else wakes the sender of an A2A "
                "task when it is answered (#3755)."
            )
        )
        if not delivered:
            # ``sent`` is True when the executor acknowledged the order and a
            # later step failed, None when delivery itself is uncertain.
            acknowledged = result.get("sent") is True
            return ToolResult.failed(
                f"Work order {order_id} for {repo}#{number} "
                f"{'reached' if acknowledged else 'may have reached'} {executor}, "
                "but the send did not complete: "
                f"{payload.get('error') or 'no reason given'}. Do not send it "
                f"again; get_peer_task_result('{dispatch_id}') reads it, and "
                "the next signal_dispatch waits on it." + unarmed,
                data={
                    **data,
                    "dispatched": True if acknowledged else None,
                    "reason_code": "WORK_ORDER_UNCONFIRMED",
                },
            )
        logger.info(
            "signal_dispatch sent work order %s for %s#%s to %s as dispatch %s "
            "(remote task %s)",
            order_id, repo, number, executor, dispatch_id,
            data["remote_task_id"],
        )
        body = (
            f"Sent {executor} work order {order_id} for {repo}#{number} as "
            f"dispatch {dispatch_id}."
            + (
                f" {executor}'s report on it wakes this agent ({wake})."
                if wake_error is None
                else unarmed
            )
            + skipped_text
        )
        if wake_error is not None:
            failure_reason = (
                {"reason_code": "WORK_ORDER_WAKE_UNCONFIRMED"}
                if wake_error.unknown else
                {"reason_code": "WORK_ORDER_WAKE_UNARMED"}
            )
            return ToolResult.partial(
                confirmation=body,
                error=(
                    f"The wake {wake} for work order {order_id} may have been armed; "
                    f"reconcile before retrying: {wake_error.detail}"
                    if wake_error.unknown else
                    f"The wake for work order {order_id} was not armed: {wake_error.detail}"
                ),
                data={
                    **data,
                    "dispatched": True,
                    **failure_reason,
                },
            )
        return ToolResult.ok(confirmation=body, data={**data, "dispatched": True})

    @staticmethod
    async def _arm_work_order_wake(
        call: NamedToolCall, wake: str, executor: str, order_id: str
    ) -> Optional[_WorkOrderWakeFailure]:
        """Arm the wake; return refusal/uncertainty evidence, or ``None``.

        Through the ``wait`` tool, so the watch records this turn's session
        exactly as an agent's own call would (#3663).
        """
        try:
            armed = await call(
                _WAIT_TOOL,
                {
                    "target": wake,
                    "mode": "signal",
                    "reason": f"{executor}'s report on work order {order_id}",
                },
            )
        except ToolNotRegisteredError:
            return _WorkOrderWakeFailure(f"no enabled feature exposes '{_WAIT_TOOL}'")
        except Exception as exc:  # noqa: BLE001 - sanitize the tool boundary
            if is_execution_control_error(exc):
                raise
            logger.error(
                "Strategic Memory could not confirm wake %s: %s\n%s",
                wake, exception_log_summary(exc), exception_frames(exc),
            )
            return _WorkOrderWakeFailure("the wait outcome is unconfirmed", unknown=True)
        payload = tool_payload(armed)
        if not tool_succeeded(payload):
            return _WorkOrderWakeFailure(payload.get("error") or "the wait did not confirm the watch")
        return None

    @tool(
        name="backlog_hygiene",
        description="Scan all repos for backlog hygiene issues: missing assignees, milestones, status labels. Reports gaps and flags items needing human review.",
        category=ToolCategory.SYSTEM,
        command_prefix="!hygiene",
    )
    async def backlog_hygiene(self, fix: str = "no") -> ToolResult:
        """Scan repos for backlog hygiene issues and optionally auto-fix.

        Args:
            fix: Set to 'yes' to auto-fix issues where possible (add labels). Default 'no' (report only).
        """
        report = await run_backlog_hygiene(self._data, fix=fix)

        # Prerequisite failures (missing scan_repos / missing
        # GITHUB_TOKEN) come back as success-shaped strings from the
        # helper. Surface them as ERROR — the scan never ran, no fixes
        # could possibly have been applied, and a downstream caller
        # checking status must see failure rather than "applied=True".
        if _is_github_prereq_failure(report):
            return ToolResult.failed(
                report,
                data={"fix": fix, "report": report, "applied": False},
            )

        # Honesty: dry-run mode (anything but the runner's truthy
        # predicate) reports issues but does not change anything.
        # Surface as PARTIAL so the agent must speak that the report
        # is read-only — narrating "fixed N issues" off a dry run
        # would be a lie. Same pattern as model.cleanup_models(dry_run)
        # in PR #1098. Use the shared `is_auto_fix` predicate so this
        # wrapper agrees with the runner on what counts as auto-fix
        # (yes / true / 1, case-insensitive).
        if not is_auto_fix(fix):
            return ToolResult.partial(
                confirmation=report,
                error=(
                    f"fix={fix!r}: this is a report-only scan, no changes "
                    "were made. Re-run with fix='yes' (or 'true' / '1') "
                    "to apply auto-fixes."
                ),
                data={"fix": fix, "report": report, "applied": False},
            )
        return ToolResult.ok(
            confirmation=report,
            data={"fix": fix, "report": report, "applied": True},
        )

    @tool(
        name="session_log",
        description="End-of-day session log collector. Scans all repos for today's activity (issues closed, PRs merged, comments, commits) and generates a structured session summary with outcomes and metrics.",
        category=ToolCategory.SYSTEM,
        command_prefix="!sessionlog",
    )
    async def session_log(self, session_id: str = "", focus: str = "") -> ToolResult:
        """Collect end-of-day session log from GitHub activity.

        Args:
            session_id: Session number (e.g. '020'). Auto-generated if empty.
            focus: Brief description of today's focus area.
        """
        log = await collect_session_log(self._data, session_id=session_id, focus=focus)

        # Same shape as backlog_hygiene: prereq failures (no scan_repos
        # / no GITHUB_TOKEN) come back as text. The session log was not
        # collected; downstream callers branching on status must see
        # ERROR rather than treating the warning as a real log.
        if _is_github_prereq_failure(log):
            return ToolResult.failed(
                log,
                data={"session_id": session_id, "focus": focus, "log": log},
            )

        return ToolResult.ok(
            confirmation=log,
            data={"session_id": session_id, "focus": focus, "log": log},
        )

    # ------------------------------------------------------------------
    # Formatters
    # ------------------------------------------------------------------

    def _format_all(self) -> str:
        sections = []
        vision = self._data.get("vision", "")
        if vision:
            sections.append(f"## Vision\n{vision}")
        sections.append(self._format_milestones())
        sections.append(self._format_stakeholders())
        sections.append(self._format_decisions())
        sections.append(self._format_blockers())
        sections.append(self._format_patterns())
        return "\n\n".join(sections)

    def _format_milestones(self) -> str:
        milestones = self._data.get("milestones", [])
        if not milestones:
            return "## Milestones\nNone defined."
        lines = ["## Milestones"]
        for m in milestones:
            lines.append(f"- **{m.get('name', '?')}** [{m.get('status', '?')}] due: {m.get('due', '?')}, owner: {m.get('owner', '?')}")
            lines.append(f"  {m.get('summary', '')}")
        return "\n".join(lines)

    def _format_stakeholders(self) -> str:
        stakeholders = self._data.get("stakeholders", [])
        if not stakeholders:
            return "## Stakeholders\nNone defined."
        lines = ["## Stakeholders"]
        for s in stakeholders:
            handle = f" (@{s['handle']})" if s.get("handle") else ""
            lines.append(f"- **{s.get('name', '?')}**{handle}: {s.get('role', '?')} -- {s.get('context', '')}")
        return "\n".join(lines)

    def _format_decisions(self) -> str:
        decisions = self._data.get("decisions", [])
        if not decisions:
            return "## Decision Log\nNo decisions recorded."
        lines = ["## Decision Log"]
        for d in decisions:
            lines.append(f"- [{d.get('date', '?')}] {d.get('decision', '?')}")
            lines.append(f"  Rationale: {d.get('rationale', '')}")
        return "\n".join(lines)

    def _format_blockers(self) -> str:
        blockers = self._strategy_data_view().get(BLOCKERS_KEY, [])
        if not blockers:
            return "## Blockers\nNo active blockers."
        lines = ["## Blockers"]
        for b in blockers:
            lines.append(
                f"- [{str(b.get('severity', '?')).upper()}] "
                f"{b.get('issue', '?')}: {b.get('title', '?')} "
                f"(id: {b.get('id', '?')}, owner: {b.get('owner', 'unassigned')})"
            )
        return "\n".join(lines)

    def _format_patterns(self) -> str:
        patterns = self._strategy_data_view().get(PATTERNS_KEY, [])
        if not patterns:
            return "## Patterns Learned\nNone recorded."
        lines = ["## Patterns Learned"]
        for p in patterns[:_PATTERN_VIEW_LIMIT]:
            lines.append(f"- [{p.get('id', '?')}] {p.get('pattern', '?')}")
            impl = p.get("implication")
            if impl:
                lines.append(f"  Implication: {impl}")
        withheld = len(patterns) - _PATTERN_VIEW_LIMIT
        if withheld > 0:
            # Say what was withheld. A capped list that reads like a complete
            # one is the same defect as a prompt truncated at a byte offset,
            # only quieter.
            lines.append(
                f"\n({withheld} more active pattern(s) not shown -- use "
                f"strategy_search to reach them.)"
            )
        return "\n".join(lines)
