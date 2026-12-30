"""ComputerUseFeature: bounded host access wrapped in three gates + policy.

Every tool call runs through the same sequence:

1. **Readiness** — feature enabled in ``kestrel.toml``, backend constructed.
2. **Privacy** — ``PrivacyConfig.computer_access`` must be ``True``.
3. **Constitution** — the operation's capability name must be present in
   the agent's Amendment IX grants. ``shell`` then also needs a backend
   that can execute: ``backend = "none"`` serves the file tools only and
   refuses here, before any path, policy or approval step.
4. **Path safety** — only structural checks (``..`` traversal, NUL bytes).
   Allow-list / deny-list membership is **not** a safety concern; it is
   a policy decision that may legitimately produce ``REQUIRE_APPROVAL``.
5. **Policy** — evaluate the resolved realpath / argv against the
   allow + deny lists. ``DENY`` short-circuits before approval; ``ALLOW``
   skips approval (reads only); ``REQUIRE_APPROVAL`` forwards.
6. **Approval** — per-call human approval through
   :class:`SecurityFeature.approval_queue`.

Privacy and constitution come first because they are call-level and
input-independent — they tell us whether the call is *eligible* at all,
without needing to look at the path or the binary. Path-safety and policy
are input validation; they only matter once the call is eligible.

Every call — allowed, denied at any stage, or errored during execution —
produces exactly one row in the JSONL audit log. The audit row's
``allowed_by`` field accumulates the gates that passed; on a denial it
ends with ``denied:<gate>``. Reading those rows back is the canonical way
to reconstruct what happened. ``shell`` refuses a command it cannot
tokenize, an empty one, or an invalid ``timeout`` or ``capture_output``
before any gate runs; those rows end ``denied:parse_error``,
``denied:empty_command`` or ``denied:invalid_argument``.
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass
from pathlib import Path, PurePath
from typing import Any, Awaitable, Callable, Dict, List, Optional

from kestrel_sovereign._async_ownership import run_blocking_operation
from kestrel_sovereign.constitution.grants import GrantResolution, host_grant_record_is_current, resolve_amendment_ix_grants
from kestrel_sovereign.features.security.approval_queue import classify_denial
from kestrel_sovereign.hooks.decision_gate import ApprovalAuditEvidence, take_host_approval
from kestrel_sovereign.constitution.workspace_disposition import WorkspaceDisposition, WorkspacePathPolicy
from kestrel_sovereign.paths import agent_workspace_path
from kestrel_sovereign.constitution.hierarchy import DANGEROUS_CAPABILITIES
from kestrel_sovereign.execution_custody import is_tool_execution_terminal_error
from kestrel_sovereign.features.base import Feature, tool
from kestrel_sovereign.tools.effect_journal import declares_effect_boundary, mark_tool_effect_boundary
from kestrel_sdk.tools.result import ToolResult, ToolResultStatus
from kestrel_sdk.tools.base import ToolCategory

from . import capture
from .audit import AuditLog, AuditRecord
from kestrel_sovereign.features.base import (
    orchestrator_result_cap,
    serialized_result_len,
)

from .backends import (
    CapabilityBlocked,
    CaptureTarget,
    DockerSandboxBackend,
    FilesystemOnlyBackend,
    LocalSandboxBackend,
    SandboxBackend,
)
from .path_safety import PathSafetyError, resolve_realpath
from .policy import (
    BinaryPolicy,
    Decision,
    PathPolicy,
    SubcommandPolicyError,
    command_word_is_shell_grammar,
    evaluate_argv_paths,
    first_shell_significant_character,
    load_computer_use_config,
    path_policy_from_config,
    quote_words_containing_shell_syntax,
    split_command,
    subcommand_policies_from_config,
)

logger = logging.getLogger(__name__)

# Below this a preview shows nothing worth reading, so the loop stops rather
# than trading a verdict for a fit.
_MIN_PREVIEW_CHARS = 200


# What a shell would have done with the characters callers most often
# reach for, so the refusal names the behaviour they were counting on
# rather than the character they typed. Anything absent gets the
# general phrasing — the rule is an allow-list of inert characters, so
# this map does not have to be complete to be correct.
_SHELL_CHARACTER_MEANINGS = {
    "|": "pipe one command's output into the next",
    "&": "background this command, or join it to another",
    ";": "run a second command after this one",
    "<": "redirect a file into the command's input",
    ">": "redirect the command's output into a file",
    "`": "substitute another command's output",
    "$": "expand a variable, or substitute another command's output",
    "(": "group commands in a subshell",
    ")": "group commands in a subshell",
    "*": "expand to the filenames it matches",
    "?": "expand to the filenames it matches",
    "[": "expand to the filenames it matches",
    "{": "expand into several arguments",
    "~": "expand to a home directory",
    "#": "start a comment hiding the rest of the line",
    "\\": "escape the next character",
    "\n": "run a second command on the next line",
    "\r": "stay inside the word rather than separating it",
}

# A control character with no printable form still has to be nameable
# in an audit row and readable in a refusal.
_UNPRINTABLE_NAMES = {"\n": "newline", "\r": "carriage-return", "\t": "tab"}


def shell_syntax_refusal(
    command: str,
    argv: List[str],
) -> Optional[tuple[str, str]]:
    """Explain why ``command`` cannot run as written, or ``None``.

    Returns ``(audit_rule, message)``.

    ``shell`` tokenizes with ``shlex`` and hands the argv vector to a
    backend — no shell interprets the string, so a control character is
    not a control character, it is an ordinary argument. ``ls | head
    -20`` runs ``ls`` with three extra arguments, prints everything,
    and exits 0: the bound the caller asked for is discarded and
    nothing says so (#3129, measured at 128 live calls).

    "No shell interprets the string" is the tool's contract. Both
    shipped backends now honour it — the local one execs the vector and
    the Docker one hands it to ``docker run`` after the image (#3187) —
    but the refusal is stated here, at the boundary where the contract
    is made, rather than inferred from every backend continuing to keep
    it. That ordering is why the command-position half of this check
    survives the backend fix: without it, a caller who writes
    ``eval 'dd ...'`` learns only that some program called ``eval``
    could not be found, which is a true message about the wrong thing.

    Refusing is the only option that does not execute a different
    command than the one written. Routing the string through ``bash
    -lc`` here instead would make the deny-list's unit (``argv[0]``)
    stop describing what runs, since only ``bash`` would be vetted for
    a line that can invoke anything — and the vetting that would have
    to make up the difference reads ``shlex`` tokens, which is #3130.

    The remedy offered is quoting, and quoting only. It is bounded by
    construction: single-quoted text is inert to bash and to ``shlex``
    alike, so the rewrite's argv is its words, and those words are what
    the gates that ran before this one already vetted.
    """
    # Command position first: a word there may be grammar rather than a
    # program, and every character in it can be inert — so the character
    # rule below cannot see it. `eval 'dd ...'` and `FOO=x dd ...` are
    # requests to run a program the policy was never shown, and they
    # are refused as such rather than dispatched to a backend to fail
    # as a missing executable (#3129, #3187).
    if argv:
        grammar = command_word_is_shell_grammar(argv[0])
        if grammar is not None:
            return (
                f"shell_grammar:{argv[0]}",
                f"shell runs one program with arguments, and {argv[0]!r} is "
                f"not a program — it is {grammar}. Nothing ran. Name the "
                f"program you want to run.",
            )

    found = first_shell_significant_character(command)
    if found is None:
        return None
    char = found.char
    named = _UNPRINTABLE_NAMES.get(char) or repr(char)
    meaning = _SHELL_CHARACTER_MEANINGS.get(char)
    would = f" cannot {meaning}" if meaning else " is not interpreted"
    # When the character IS the first token there is no binary it would
    # have been handed to, so that clause would name the character as
    # its own recipient.
    handed_to = (
        f", and reaches {Path(argv[0]).name!r} as a literal argument"
        if argv and argv[0] != char
        else ""
    )
    quoted = quote_words_containing_shell_syntax(command)
    remedy = (
        f" If you meant it literally, quote it: {quoted}"
        if quoted and quoted != command
        else ""
    )
    return (
        f"shell_syntax:{_UNPRINTABLE_NAMES.get(char, char)}",
        f"shell does not run a shell: the command is tokenized and executed "
        f"directly, so the {named} at position {found.index}{would}"
        f"{handed_to}. Nothing ran.{remedy}",
    )


# The only accepted ``[features.computer_use].backend`` values; anything else
# leaves the feature unready (#3760).
_BACKEND_NAMES = frozenset({"docker", "local", "none"})
# Auto-approved binaries skip the ApprovalQueue (#1694). The default
# list is deliberately narrow: only inert read-only tools where the
# argv shape can't be turned into arbitrary host work via flags or
# args. Interpreters (``python``, ``node``), package managers (``uv``,
# ``gh``) and other rich CLIs are NOT auto-approved by default — they
# still route through the queue so the operator (or a scoped
# auto-approve rule in security.permission_store) decides. Operators
# who want to broaden the default add binaries to
# ``[features.computer_use].auto_approved_binaries`` in kestrel.toml.
#
# The bridge handler additionally downgrades ALLOW to REQUIRE_APPROVAL
# when the raw command string contains shell metacharacters
# (``;``, ``&&``, ``||``, ``|``, backticks, ``$(...)``, redirects,
# newlines) so an allow-listed first token can never bless a piggy-
# backed compound command.
_DEFAULT_AUTO_APPROVED_BINS = ["ls", "cat", "rg"]
# Deny-list = "hard refuse without ever asking the operator." Reserved
# for binaries where even an operator yes-click is dangerous (host
# shutdown, privilege escalation, raw disk writes, remote access,
# filesystem creation). ``rm`` is deliberately NOT here (#1739): under
# the workspace-write sandbox (#1737), in-workspace ``rm`` lands
# silently and out-of-workspace ``rm`` routes through the queue so the
# operator can authorize specific cleanups. Hard-deny on ``rm`` was
# overcautious in an operator-in-the-loop system.
#
# Auto-mode interaction (#1741): destructive-class queue entries can use
# ``PermissionLevel.ALWAYS_ASK`` so they still prompt under global auto-mode
# without forcing the binary into this hard-deny list.
_DEFAULT_DENIED_BINS = ["dd", "mkfs", "shutdown", "sudo", "ssh"]
_APPROVAL_TIMEOUT = 300.0

# Both resolve against the agent's storage dir (``agent_data/<Agent>/``) when
# relative, so two agents on one host never share a file (#3279). An absolute
# path, or one starting with ``~``, is used as written.
_DEFAULT_AUDIT_LOG_PATH = ".kestrel/computer_use_audit.jsonl"
_DEFAULT_CAPTURE_DIR = ".kestrel/computer_use_captures"
# A review artifact is worth keeping for a while and not forever. ``0``
# disables pruning.
_DEFAULT_CAPTURE_RETENTION_DAYS = 14
_SECONDS_PER_DAY = 24 * 60 * 60
# Retention runs at initialize, then at most this often, checked whenever a
# run is captured -- the only thing that adds to the directory.
_CAPTURE_PRUNE_INTERVAL_SECONDS = _SECONDS_PER_DAY


class _RuntimePathError(ValueError):
    """A configured runtime path this agent has no location for."""


@dataclass
class _GateOutcome:
    """Result of running the gate sequence for a single call."""

    allowed: bool
    allowed_by: List[str]
    denied_reason: str = ""
    grant: GrantResolution | None = None

    def __bool__(self) -> bool:  # convenience for ``if outcome:``
        return self.allowed


class _PreApprovalRefusal(Exception):
    """Raised inside a pre-approval hook to refuse a call cleanly.

    The ``reason`` is appended to the audit chain as
    ``denied:input_validation:<reason>`` and surfaced to the caller as
    ``input_validation:<reason>``. Use this for input-dependent checks
    that must run *after* path-safety + policy have authorized the path
    but before the human approver sees the request — e.g. file-decode
    failures, missing match text, parameter validation that depends on
    file contents.
    """

    def __init__(self, reason: str, message: str):
        self.reason = reason
        super().__init__(message)


_PreApprovalHook = Callable[[Path, Dict[str, Any]], Awaitable[Dict[str, Any]]]


def _with_audit_failure(reason: str, unaudited: Optional[str]) -> str:
    """``reason``, saying so when its refusal's audit row was not written."""
    if unaudited is None:
        return reason
    return f"{reason}; the refusal was not audited: {unaudited}"


class ComputerUseFeature(Feature):
    """Bounded host access (filesystem + shell) for the sovereign agent."""

    tool_name = "computer_use"

    def __init__(self, agent=None):
        super().__init__(agent)
        self._cfg: Dict[str, Any] = {}
        self._clear_runtime_state()

    def _clear_runtime_state(self) -> None:
        """Forget everything an initialize built from configuration.

        Every initialize starts here, so what the feature does afterwards
        depends only on the configuration it was given, never on what an
        earlier initialize built (#3476).
        """
        self._backend: Optional[SandboxBackend] = None
        self._path_policy: Optional[PathPolicy] = None
        self._binary_policy: Optional[BinaryPolicy] = None
        self._audit: Optional[AuditLog] = None
        self._max_read_bytes: int = 5_000_000
        self._capture_dir: Optional[Path] = None
        self._capture_retention_days: int = _DEFAULT_CAPTURE_RETENTION_DAYS
        self._last_capture_prune: Optional[float] = None
        # Why the last initialize built no backend, for the readiness refusal.
        self._init_refusal: Optional[str] = None
        self._grant_blocked_backend: tuple[str, frozenset[str]] | None = None

    @property
    def tool_description(self) -> str:
        return (
            "Bounded host access: read/list files, approval-gated writes/edits, "
            "and shell execution. Disabled unless privacy.computer_access, "
            "Amendment IX, and [features.computer_use] are all configured."
        )

    # =========================================================================
    # Lifecycle
    # =========================================================================

    async def initialize(self) -> None:
        # Pre-populated _cfg (e.g. from a test) takes precedence over toml.
        if not self._cfg:
            self._cfg = self._load_config()
        await self._setup_from_config()

    async def _setup_from_config(self) -> None:
        # A re-initialisation that refuses must not leave the previous
        # backend live: it would keep running calls on a host-touching
        # capability whose refusal the operator has just read in the log.
        # Cleared before the old backend is shut down, so a call arriving
        # mid-initialize is refused rather than run on half-built state.
        previous = self._backend
        self._clear_runtime_state()
        if previous is not None:
            await previous.shutdown()

        enabled = bool(self._cfg.get("enabled", False))
        try:
            audit_path = self._resolve_runtime_path(
                "audit_log_path", _DEFAULT_AUDIT_LOG_PATH
            )
            # Opened before anything else can refuse, and even when disabled,
            # so refusals are recorded.
            self._audit = AuditLog(audit_path, agent=self.agent)
            self._note_legacy_audit_log(audit_path)
            # Runtime-owned, deliberately not agent-nameable. See capture.py
            # for why the path is allocated rather than accepted as a
            # parameter.
            self._capture_dir = self._resolve_runtime_path(
                "capture_dir", _DEFAULT_CAPTURE_DIR
            )
        except _RuntimePathError as exc:
            # No backend is built, so every call is refused at readiness.
            # Whatever did resolve stays: an audit log that could be placed
            # still records those refusals.
            self._init_refusal = str(exc)
            logger.log(
                logging.ERROR if enabled else logging.WARNING,
                "ComputerUseFeature: %s. No computer-use call will run.",
                exc,
            )
            return
        self._capture_retention_days = _config_int(
            self._cfg.get("capture_retention_days"),
            default=_DEFAULT_CAPTURE_RETENTION_DAYS,
            name="features.computer_use.capture_retention_days",
            minimum=0,
        )
        # Disabled or not: artifacts written while it was enabled still age
        # out rather than staying forever.
        await self._prune_captures(force=True)

        if not enabled:
            logger.info("ComputerUseFeature: disabled in kestrel.toml")
            return

        self._max_read_bytes = int(self._cfg.get("max_read_bytes", 5_000_000))
        self._path_policy = path_policy_from_config(self._cfg)
        # `auto_approved_binaries` is the canonical key (#1694). The
        # `allowed_binaries` spelling is accepted as a one-release
        # deprecation synonym: if `auto_approved_binaries` is set it
        # wins outright; if only `allowed_binaries` is set we honor it
        # and log a one-time WARNING; if both are set the canonical key
        # wins and we WARN that the legacy one is being ignored.
        cfg_auto = self._cfg.get("auto_approved_binaries")
        cfg_legacy = self._cfg.get("allowed_binaries")
        if cfg_auto is not None:
            auto_bins = list(cfg_auto)
            if cfg_legacy is not None:
                logger.warning(
                    "ComputerUseFeature: both `auto_approved_binaries` and "
                    "legacy `allowed_binaries` set in [features.computer_use]; "
                    "ignoring `allowed_binaries`. Remove it from kestrel.toml."
                )
        elif cfg_legacy is not None:
            logger.warning(
                "ComputerUseFeature: `allowed_binaries` is a deprecated "
                "alias for `auto_approved_binaries`. Rename it in "
                "kestrel.toml. The legacy spelling will be removed in a "
                "future release."
            )
            auto_bins = list(cfg_legacy)
        else:
            auto_bins = list(_DEFAULT_AUTO_APPROVED_BINS)
        try:
            subcommands = subcommand_policies_from_config(
                self._cfg.get("auto_approved_subcommands"), auto_approved=auto_bins,
            )
        except SubcommandPolicyError as exc:
            # No backend is built, so every call is refused at readiness:
            # a policy that failed to load would leave its binary blessing
            # every subcommand.
            self._init_refusal = str(exc)
            logger.error("ComputerUseFeature: %s. No computer-use call will run.", exc)
            return
        self._binary_policy = BinaryPolicy(
            allow=auto_bins,
            deny=list(self._cfg.get("denied_binaries", _DEFAULT_DENIED_BINS)),
            subcommands=subcommands,
        )

        backend_name = self._cfg.get("backend", "docker")
        if not isinstance(backend_name, str) or backend_name not in _BACKEND_NAMES:
            # Never read an unrecognised value as the default: a mistyped
            # "none" would otherwise build a backend that can execute (#3760).
            self._init_refusal = (
                f"backend refused init: unknown backend {backend_name!r}; "
                f"expected one of {', '.join(sorted(_BACKEND_NAMES))}"
            )
            logger.error("ComputerUseFeature: %s", self._init_refusal)
            return
        self._build_backend(backend_name, self._granted_capabilities())

    def _build_backend(self, backend_name: str, granted: frozenset[str]) -> None:
        self._grant_blocked_backend = None
        try:
            if backend_name == "local":
                self._backend = LocalSandboxBackend(granted)
            elif backend_name == "none":
                # File tools only. Needs no shell grant because it cannot
                # execute; see backends/filesystem_only.py.
                self._backend = FilesystemOnlyBackend()
            else:
                # ``max_output_bytes`` bounds the copy of each stream the
                # executor keeps in memory, and with it the inline text of an
                # uncaptured run. It does not bound a capture: the backend
                # streams each pipe to its file as the container writes it
                # (#3277), so raising the ceiling buys memory-resident output,
                # never a longer artifact.
                docker_cfg = self._cfg.get("docker", {})
                self._backend = DockerSandboxBackend(
                    granted_capabilities=granted,
                    memory_limit=docker_cfg.get("memory_limit", "256m"),
                    max_output_bytes=_positive_int(
                        docker_cfg.get("max_output_bytes"),
                        default=1024 * 1024,
                        name="features.computer_use.docker.max_output_bytes",
                    ),
                )
        except CapabilityBlocked as exc:
            refusal = f"backend refused init: {exc}"
            if not granted & {"shell_execution_sandboxed", "shell_execution_host"}:
                # Both shell backends need a shell grant. Without one, the
                # file tools are only reachable through backend = "none".
                refusal += (
                    '; an agent with no shell grant needs backend = "none" '
                    "for the file tools"
                )
            logger.warning("ComputerUseFeature: %s", refusal)
            self._backend = None
            self._init_refusal = refusal
            if exc.gate == "constitution":
                self._grant_blocked_backend = (backend_name, granted)
            return

        self._init_refusal = None
        logger.info(
            "ComputerUseFeature initialized: backend=%s, allowed=%d, "
            "auto_approved_bins=%d, denied_bins=%d",
            self._backend.name,
            len(self._path_policy.allow),
            len(self._binary_policy.allow),
            len(self._binary_policy.deny),
        )

    def _reconcile_backend_grants(self) -> None:
        """Retry only a backend blocked by an older constitutional grant set."""
        blocked = self._grant_blocked_backend
        if blocked is None or getattr(self.agent, "_safe_mode", False) is True:
            return
        backend_name, previous = blocked
        granted = self._granted_capabilities()
        if granted != previous:
            self._build_backend(backend_name, granted)

    async def shutdown(self) -> None:
        # Cleared first: a shut-down backend must not run another call, and a
        # later initialize must not shut it down a second time.
        backend, self._backend = self._backend, None
        self._grant_blocked_backend = None
        if backend is not None:
            await backend.shutdown()

    def _load_config(self) -> Dict[str, Any]:
        return load_computer_use_config(getattr(self.agent, "storage_path", None))

    def _agent_storage_dir(self) -> Optional[Path]:
        """The agent's storage dir: the directory holding its database.

        ``storage_path`` is the database file (``agent_data/<Agent>/
        kestrel_prime.db``). Only a real path counts -- a ``MagicMock``
        agent answers every attribute, and is a ``PathLike`` too.
        """
        storage_path = getattr(self.agent, "storage_path", None) if self.agent else None
        if isinstance(storage_path, (str, PurePath)) and str(storage_path):
            return Path(storage_path).expanduser().absolute().parent
        return None

    def _resolve_runtime_path(self, key: str, default: str) -> Path:
        """Where a configured runtime path lives, for ``audit_log_path`` and ``capture_dir``.

        A relative value resolves against the agent's storage dir, which is
        what the shipped config comment promises. Resolving it against the
        host process's cwd instead put every agent's audit rows into one
        file in the source checkout (#3279). An absolute value, or one
        starting with ``~``, is used as written.

        There is no cwd fallback: a relative value with no storage dir to
        anchor it is refused, since "somewhere shared" is the defect.
        """
        raw = self._cfg.get(key, default)
        if not isinstance(raw, (str, PurePath)) or not str(raw) or "\x00" in str(raw):
            # A NUL byte is legal in a TOML string and refused by every
            # filesystem call, which would raise out of initialize.
            raise _RuntimePathError(
                f"features.computer_use.{key} must be a non-empty path with no "
                f"NUL character, got {raw!r}"
            )
        try:
            path = Path(raw).expanduser()
        except RuntimeError as exc:
            raise _RuntimePathError(
                f"features.computer_use.{key} = {str(raw)!r} names a home "
                f"directory that cannot be determined: {exc}"
            ) from exc
        if path.is_absolute():
            return path
        try:
            storage_dir = self._agent_storage_dir()
        except (OSError, RuntimeError) as exc:
            raise _RuntimePathError(
                f"features.computer_use.{key} = {str(raw)!r} is relative to the "
                f"agent's storage dir, which cannot be determined: {exc}"
            ) from exc
        if storage_dir is None:
            raise _RuntimePathError(
                f"features.computer_use.{key} = {str(raw)!r} is relative to the "
                f"agent's storage dir, and this agent has none; configure an "
                f"absolute path"
            )
        resolved = storage_dir / path
        if "\x00" in str(resolved):
            raise _RuntimePathError(
                f"features.computer_use.{key} resolves to {str(resolved)!r}, "
                f"which contains a NUL character"
            )
        return resolved

    def _note_legacy_audit_log(self, audit_path: Path) -> None:
        """Say where a pre-#3279 audit log is, without touching it.

        The old code resolved ``audit_log_path`` against the host's cwd, so
        that file can hold several agents' rows interleaved. Splitting it is
        an operator's decision, so it is named here and left in place.
        """
        raw = self._cfg.get("audit_log_path", _DEFAULT_AUDIT_LOG_PATH)
        try:
            legacy = Path.cwd() / Path(raw).expanduser()
            if not legacy.is_file() or legacy.resolve() == audit_path.resolve():
                return
        except (OSError, RuntimeError):
            return
        logger.info(
            "ComputerUseFeature: this agent's audit log is %s. A legacy "
            "cwd-relative audit log exists at %s and is left untouched; it may "
            "hold several agents' rows.",
            audit_path,
            legacy,
        )

    async def _prune_captures(self, *, force: bool = False) -> None:
        """Retire capture artifact sets older than ``capture_retention_days``.

        Runs at initialize (``force``) and then at most once per
        ``_CAPTURE_PRUNE_INTERVAL_SECONDS``. Only inside the resolved
        ``capture_dir``, and never the audit log, wherever it is.
        """
        if self._capture_retention_days == 0 or self._capture_dir is None:
            return
        now = time.monotonic()
        if (
            not force
            and self._last_capture_prune is not None
            and now - self._last_capture_prune < _CAPTURE_PRUNE_INTERVAL_SECONDS
        ):
            return
        # Stamped before the prune runs, so concurrent captures do not each
        # start one.
        self._last_capture_prune = now
        wall = time.time()
        max_age = self._capture_retention_days * _SECONDS_PER_DAY
        if max_age >= wall:
            # Longer than the epoch: nothing is old enough, and subtracting
            # an int this large from a float would overflow.
            return
        cutoff = wall - max_age
        protected = (self._audit.path,) if self._audit is not None else ()
        removed = await asyncio.to_thread(
            capture.prune, self._capture_dir, cutoff=cutoff, protected=protected
        )
        if removed:
            logger.info(
                "ComputerUseFeature: pruned %d capture artifact set(s) older "
                "than %d day(s) from %s",
                removed,
                self._capture_retention_days,
                self._capture_dir,
            )

    def _granted_capabilities(self) -> frozenset[str]:
        """Read Amendment IX grants. Empty set means deny-everything default."""
        return resolve_amendment_ix_grants(self.agent).grants

    # =========================================================================
    # The five gate steps
    # =========================================================================

    def _privacy_allows(self) -> bool:
        cfg = getattr(self.agent, "privacy_config", None)
        if cfg is None:
            return False
        getter = getattr(cfg, "allows_computer_access", None)
        return bool(getter()) if callable(getter) else bool(getattr(cfg, "computer_access", False))

    def _constitution_allows(self, capability: str) -> bool:
        if capability not in DANGEROUS_CAPABILITIES:
            return True
        return capability in self._granted_capabilities()

    def _outside_workspace(self, path: Path) -> bool:
        storage_path = getattr(self.agent, "storage_path", None)
        if not storage_path:
            return True
        workspace = agent_workspace_path(storage_path)
        return workspace.is_symlink() or not path.is_relative_to(resolve_realpath(workspace))

    def _workspace_scope(self, path: Path) -> WorkspaceDisposition | None:
        baseline = getattr(self.agent, "_constitution_host_grant_baseline", None)
        if isinstance(baseline, GrantResolution) and self._outside_workspace(path):
            return baseline.workspace_disposition
        return None

    def _missing_constitution_grant(self, capability: str, path: Path | None = None) -> str | None:
        if not self._constitution_allows(capability):
            return capability
        if path is None or not self._uses_structured_host_grants() or not self._outside_workspace(path):
            return None

        outside_grant = "filesystem_outside_workspace"
        if self._constitution_allows(outside_grant):
            return None
        disposition = self._workspace_scope(path)
        if disposition is None or capability not in {"filesystem_read", "filesystem_write"}:
            return outside_grant
        if self._path_policy is None or not disposition.path_policy.permits(
            WorkspacePathPolicy.from_policy(self._path_policy)
        ):
            return "workspace disposition matching the active path policy"
        return None

    def _sandbox_mount_refusal(self, capability: str, cwd: Path | None) -> str | None:
        """A file-only disposition never authorizes a sandbox host mount."""
        if cwd is None or capability != "shell_execution_sandboxed" or not self._uses_structured_host_grants():
            return None
        if resolve_realpath(cwd) != cwd or not cwd.is_dir():
            return "path_safety:resolved sandbox cwd changed during authorization"
        if not self._constitution_allows("filesystem_read"):
            return "constitution:missing grant 'filesystem_read' for sandbox cwd"
        if self._outside_workspace(cwd) and not self._constitution_allows("filesystem_outside_workspace"):
            return "constitution:missing grant 'filesystem_outside_workspace' for sandbox cwd"
        return None

    def _uses_structured_host_grants(self) -> bool:
        return isinstance(getattr(self.agent, "_constitution_host_grant_baseline", None), GrantResolution)

    def _get_security_feature(self):
        if hasattr(self.agent, "get_feature"):
            return self.agent.get_feature("security")
        if hasattr(self.agent, "features"):
            return self.agent.features.get("security")
        return None

    async def _request_approval(
        self, action: str, payload: Dict[str, Any], evidence: ApprovalAuditEvidence | None = None,
    ) -> tuple[bool, str]:
        security = self._get_security_feature()
        queue = getattr(security, "approval_queue", None) if security else None
        if queue is None:
            logger.warning("ComputerUseFeature: SecurityFeature unavailable; refusing %s", action)
            return False, "no_security_feature"
        try:
            approved, scope = await queue.request_approval(
                feature_name="computer_use",
                tool_name=action,
                tool_args=payload,
                timeout=_APPROVAL_TIMEOUT,
                **({"audit_evidence": evidence} if evidence is not None else {}),
            )
            return approved, scope
        except (TimeoutError, asyncio.TimeoutError):
            return False, "timeout"
        except Exception as exc:  # noqa: BLE001
            logger.error("approval request failed: %s", exc, exc_info=True)
            return False, "error"

    async def _run_gates(
        self,
        *,
        tool_name: str,
        capability: str,
        base_payload: Dict[str, Any],
        path_arg: Optional[str] = None,
        write: bool = False,
        argv: Optional[list[str]] = None,
        cwd_arg: Optional[str] = None,
        pre_approval: Optional[_PreApprovalHook] = None,
        exec_required: bool = False,
    ) -> _GateOutcome:
        """Run the full gate sequence and audit on every refusal.

        ``base_payload`` is the audit payload before path/policy resolution;
        any successful step augments it. The outcome's ``allowed_by`` is
        the chain of gates that passed; on denial the chain ends with
        ``denied:<gate>`` and the audit row is written before returning.

        ``pre_approval`` runs after path-safety + policy have authorized
        the path but **before** the approval queue is asked. It receives
        the resolved realpath and the audit payload so far, and returns
        an augmented payload (e.g. with a diff preview computed from the
        file's current contents). Tools that need to touch the file
        before approval — diff previews, occurrence-finding for fs_edit
        — must do that work here, never in the tool body, so that
        constitutionally-unauthorized callers never trigger any I/O.
        Refusals inside the hook are signalled by raising
        :class:`_PreApprovalRefusal`; the audit row records the reason.

        An exception from any step is a refusal too (#4104): it is audited
        as ``denied:gate_error`` with the exception's type and message, and
        the outcome refuses the call. Escaping instead left no audit row,
        and the caller settled the call as an unconfirmed effect. Execution
        control is audited the same way and then re-raised, because it is
        the host's to act on, not a result.

        Each tool marks its effect boundary only once this returns allowed
        (#4096, R11). On a door that passes the tool's boundary to
        ``execute_tool_effect`` (today only the direct-tool door,
        ``_dispatch_direct_tool``), an ordinary error raised before the mark
        is a known failure. Every other door (the named/governed door, the
        feature-subagent leaf, the scheduler) passes no boundary, so the mark
        does nothing there and the original rule holds: an ordinary error
        raised after the handler started is an uncertain effect. Nothing here
        can run the operation later: approving a request whose waiting call
        has gone runs nothing, it only records the decision.
        """
        allowed_by: List[str] = []
        payload = dict(base_payload)
        try:
            return await self._gate_sequence(
                tool_name=tool_name,
                capability=capability,
                payload=payload,
                allowed_by=allowed_by,
                path_arg=path_arg,
                write=write,
                argv=argv,
                cwd_arg=cwd_arg,
                pre_approval=pre_approval,
                exec_required=exec_required,
            )
        except Exception as exc:  # noqa: BLE001 - every gate failure is a refusal
            error = f"{type(exc).__name__}: {exc}"
            logger.error(
                "computer_use: %s gate raised %s; refusing the call",
                tool_name, type(exc).__name__, exc_info=True,
            )
            unaudited = await self._audit_refusal(
                tool_name, payload, allowed_by + ["denied:gate_error"], error
            )
            if is_tool_execution_terminal_error(exc):
                raise
            return _GateOutcome(
                False, allowed_by, _with_audit_failure(f"gate_error:{error}", unaudited)
            )

    async def _audit_refusal(
        self,
        tool_name: str,
        payload: Dict[str, Any],
        chain: List[str],
        error: str,
    ) -> Optional[str]:
        """Audit a refusal recorded with ``error``; describe a failed write.

        ``chain`` ends with the refusal's ``denied:<label>``. The refusal
        stands whether or not its row could be written, so an audit failure
        is returned for the caller to report rather than raised over the
        error it was recording.
        """
        try:
            await self._audit_denied(tool_name, payload, chain, error=error)
        except Exception as audit_exc:  # noqa: BLE001 - reported in the refusal
            if is_tool_execution_terminal_error(audit_exc):
                raise
            logger.error(
                "computer_use: could not audit the %s %s: %s",
                tool_name,
                chain[-1].removeprefix("denied:").replace("_", " "),
                audit_exc,
                exc_info=True,
            )
            return f"{type(audit_exc).__name__}: {audit_exc}"
        return None

    async def _gate_sequence(
        self,
        *,
        tool_name: str,
        capability: str,
        payload: Dict[str, Any],
        allowed_by: List[str],
        path_arg: Optional[str],
        write: bool,
        argv: Optional[list[str]],
        cwd_arg: Optional[str],
        pre_approval: Optional[_PreApprovalHook],
        exec_required: bool,
    ) -> _GateOutcome:
        """The gate steps of :meth:`_run_gates`, which owns their refusal on error.

        ``allowed_by``, and ``payload`` up to the pre-approval hook, are
        updated in place, so an error is audited with what the steps before
        it had resolved.
        """
        # 0. Readiness
        if not self._cfg.get("enabled", False):
            await self._audit_denied(tool_name, payload, ["denied:readiness:disabled"])
            return _GateOutcome(False, allowed_by, "readiness:feature not enabled")
        if self._backend is None:
            self._reconcile_backend_grants()
        if self._backend is None:
            await self._audit_denied(
                tool_name,
                payload,
                ["denied:readiness:backend"],
                error=self._init_refusal,
            )
            reason = "readiness:backend not initialized"
            if self._init_refusal:
                reason = f"{reason}: {self._init_refusal}"
            return _GateOutcome(False, allowed_by, reason)
        gated_backend = self._backend
        if exec_required:
            payload["backend"] = gated_backend.name

        # 1. Privacy
        if not self._privacy_allows():
            await self._audit_denied(tool_name, payload, ["denied:privacy"])
            return _GateOutcome(False, allowed_by, "privacy:computer_access flag is False")
        allowed_by.append("privacy")

        # 2. Constitution
        if self._missing_constitution_grant(capability):
            await self._audit_denied(tool_name, payload, allowed_by + ["denied:constitution"])
            return _GateOutcome(
                False,
                allowed_by,
                f"constitution:Amendment IX missing grant '{capability}'",
            )
        allowed_by.append("constitution")
        grant = resolve_amendment_ix_grants(self.agent)
        grant_record = grant.baseline_sha256
        security = self._get_security_feature()
        outer = take_host_approval(getattr(security, "approval_queue", None), tool_name)
        if outer is not None and outer.grant is not None and not outer.grant.same_governing_record(grant):
            await self._audit_denied(tool_name, payload, allowed_by + ["denied:constitution:grant_changed"])
            return _GateOutcome(False, allowed_by, "constitution:grant record changed during pre-tool authorization")
        if grant_record is not None:
            allowed_by.append(f"constitution_grant:{grant_record}")
            if outer is not None:
                if type(outer.row_id) is not int:
                    await self._audit_denied(tool_name, payload, allowed_by + ["denied:approval:audit_unavailable"])
                    return _GateOutcome(False, allowed_by, "approval:pre-tool decision audit unavailable")
                allowed_by.append(f"approval_record:{outer.row_id}")

        # 2.5 Execution. backend = "none" cannot run a command. Checked after
        # the constitution, so a caller without the grant still learns only
        # that, and before path, policy and approval, so nobody is asked to
        # approve a command that cannot run.
        if exec_required and not gated_backend.supports_exec:
            await self._audit_denied(
                tool_name, payload, allowed_by + ["denied:readiness:no_exec"]
            )
            return _GateOutcome(
                False,
                allowed_by,
                f"readiness:backend '{gated_backend.name}' has no shell execution",
            )

        # 3. Path safety + 4. Policy (filesystem ops)
        resolved = None
        resolved_cwd = None
        workspace_scope = None
        if path_arg is not None:
            try:
                resolved = resolve_realpath(path_arg)
            except PathSafetyError as exc:
                await self._audit_denied(
                    tool_name,
                    {**payload, "raw_path": path_arg},
                    allowed_by + ["denied:path_safety"],
                    error=str(exc),
                )
                return _GateOutcome(False, allowed_by, f"path_safety:{exc}")
            payload["path"] = str(resolved)
            allowed_by.append("path_safety")
            missing = self._missing_constitution_grant(capability, resolved)
            if missing:
                await self._audit_denied(tool_name, payload, allowed_by + ["denied:constitution"])
                return _GateOutcome(False, allowed_by, f"constitution:missing grant '{missing}'")

            workspace_scope = self._workspace_scope(resolved)
            if workspace_scope is not None:
                allowed_by.append(f"constitutional_workspace_scope:{workspace_scope.sha256}")
            decision = self._path_policy.evaluate(resolved, write=write)
            payload["rule"] = decision.rule
            if decision.decision is Decision.DENY:
                await self._audit_denied(tool_name, payload, allowed_by + ["denied:policy"])
                return _GateOutcome(False, allowed_by, f"policy:{decision.rule}")
            allowed_by.append("policy")
            require_approval = decision.decision is Decision.REQUIRE_APPROVAL or write

        # 3. Binary policy (shell)
        elif argv is not None:
            decision = self._binary_policy.evaluate(argv)
            payload["rule"] = decision.rule
            if decision.decision is Decision.DENY:
                await self._audit_denied(tool_name, payload, allowed_by + ["denied:policy"])
                return _GateOutcome(False, allowed_by, f"policy:{decision.rule}")
            allowed_by.append("policy")
            # #1694: honor BinaryPolicy's three-state result instead of
            # hardcoding require_approval=True. Allow-listed binaries
            # (Decision.ALLOW) are pre-approved and bypass the queue —
            # the same contract PathPolicy uses for allow-listed reads
            # under auto_approve_read. Anything not on the allow-list
            # returns REQUIRE_APPROVAL and routes through the queue.
            # #1694 codex review P1: the compound-command guard now
            # lives inside ``BinaryPolicy.evaluate`` itself, so when
            # ``shell`` passes the raw command string the policy
            # already downgrades ALLOW → REQUIRE_APPROVAL on unquoted
            # shell control chars and the rule reads
            # ``compound_command:allow:<bin>``.
            require_approval = decision.decision is Decision.REQUIRE_APPROVAL

            # F137: BinaryPolicy only vets ``argv[0]``. Without this, an
            # auto-approved reader (``cat``/``rg``/``ls``) short-circuits
            # to ALLOW and its file argument is never checked against
            # ``deny_paths`` — so ``cat ~/.aws/credentials`` would read a
            # host secret with no approval, even though the ``fs_*`` tools
            # honor the same deny-list. ``evaluate_argv_paths`` resolves
            # every non-flag argv token to its realpath and runs
            # ``PathPolicy`` so the guarantee is unified across ``fs_*``,
            # the ``shell`` tool, and the codex native-command bridge:
            #   - a ``deny_paths`` hit forces DENY for ALL commands
            #     (universal — the "never, even with approval" contract
            #     the deny-list already has for paths), even approval-
            #     routed binaries like ``vim ~/.aws/credentials``;
            #   - an existing, non-allow-listed path forces
            #     REQUIRE_APPROVAL so an auto-approved binary can't bypass
            #     the queue for an unusual path.
            # Tokens that don't resolve to an existing path (e.g. an ``rg``
            # search pattern) are ignored to avoid spurious prompts; a
            # deny hit is honored regardless of existence since deny
            # patterns match by prefix.
            # 4.3 The working directory, when one was named. It is not an
            # argument to the binary, so ``evaluate_argv_paths`` never sees
            # it, and it is the most consequential path in the call: every
            # relative token in the command resolves against it. Read
            # semantics — running in a directory is not writing to it — but
            # a deny hit is a deny, exactly as it is for a file argument.
            if cwd_arg is not None:
                try:
                    resolved_cwd = resolve_realpath(cwd_arg)
                except PathSafetyError as exc:
                    payload["raw_cwd"] = cwd_arg
                    await self._audit_denied(
                        tool_name,
                        payload,
                        allowed_by + ["denied:path_safety"],
                        error=str(exc),
                    )
                    return _GateOutcome(False, allowed_by, f"path_safety:{exc}")
                payload["cwd"] = str(resolved_cwd)
                # It has to already be a directory. The docker backend mounts
                # it with ``-v <cwd>:/workspace:ro``, and ``-v`` CREATES a
                # missing source on the host — so a cwd that only passed the
                # READ policy would perform a filesystem write, which is the
                # gate it never went through. Refused here rather than in the
                # backend because it is wrong on every backend: the local one
                # merely fails louder.
                if not resolved_cwd.is_dir():
                    await self._audit_denied(
                        tool_name,
                        payload,
                        allowed_by + ["denied:path_safety:cwd_missing"],
                    )
                    return _GateOutcome(
                        False,
                        allowed_by,
                        f"path_safety:cwd is not an existing directory: "
                        f"{resolved_cwd}",
                    )
                mount_refusal = self._sandbox_mount_refusal(capability, resolved_cwd)
                if mount_refusal:
                    await self._audit_denied(tool_name, payload, allowed_by + ["denied:constitution:sandbox_cwd"])
                    return _GateOutcome(False, allowed_by, mount_refusal)
                cwd_decision = self._path_policy.evaluate(resolved_cwd, write=False)
                if cwd_decision.decision is Decision.DENY:
                    payload["rule"] = cwd_decision.rule
                    await self._audit_denied(
                        tool_name, payload, allowed_by + ["denied:policy:cwd"]
                    )
                    return _GateOutcome(False, allowed_by, f"policy:cwd:{cwd_decision.rule}")
                if cwd_decision.decision is Decision.REQUIRE_APPROVAL:
                    require_approval = True

            # Relative argv tokens resolve against the working directory the
            # command will actually run in; vetting them against the process
            # cwd would check paths that are not the ones being opened.
            argv_path = evaluate_argv_paths(
                argv, self._path_policy, cwd=payload.get("cwd")
            )
            if argv_path.decision is Decision.DENY:
                payload["rule"] = argv_path.rule
                payload["denied_path"] = argv_path.path
                await self._audit_denied(
                    tool_name, payload, allowed_by + ["denied:path_policy"]
                )
                return _GateOutcome(
                    False, allowed_by, f"path_policy:{argv_path.rule}"
                )
            if argv_path.decision is Decision.REQUIRE_APPROVAL:
                require_approval = True

            # 4.4 Shell syntax (#3129). The argv vector is what runs, so a
            # control character in a raw command string never becomes one:
            # the command that executes is not the command that was
            # written, and it exits 0 saying nothing. Refuse here rather
            # than at the tool boundary — AFTER the deny-lists have had
            # their say, so a denied path or binary is still reported as
            # the denial it is (and audited as one), and BEFORE the queue,
            # so the operator is never asked to approve a line that is not
            # the line that would run.
            if isinstance(argv, str):
                refusal = shell_syntax_refusal(argv, split_command(argv))
                if refusal is not None:
                    rule, message = refusal
                    payload["rule"] = rule
                    await self._audit_denied(
                        tool_name, payload, allowed_by + ["denied:shell_syntax"]
                    )
                    return _GateOutcome(False, allowed_by, message)
        else:
            require_approval = False

        # 4.5. Pre-approval hook (input-dependent work that must run
        # AFTER privacy/constitution/path-safety/policy authorize the
        # path but BEFORE the human approver sees the request).
        if pre_approval is not None and "path" in payload:
            try:
                payload = await pre_approval(Path(payload["path"]), payload)
            except _PreApprovalRefusal as exc:
                chain = allowed_by + [f"denied:input_validation:{exc.reason}"]
                await self._audit_denied(tool_name, payload, chain, error=str(exc))
                return _GateOutcome(
                    False, allowed_by, f"input_validation:{exc.reason}:{exc}"
                )
            allowed_by.append("input_validation")

        # 5. Approval
        if require_approval:
            # The security hook may already have logged "Auto mode approved"
            # for this tool: that answered the tool's permission. This gate
            # asks about the path or command, which that permission does not
            # cover (#4737 ruling: no computer_use gate takes a tool grant),
            # so say which rule asks before the queue logs its request (#4821).
            logger.info(
                "computer_use %s: policy rule %s requires approval%s; the "
                "tool's permission does not answer this gate",
                tool_name,
                payload.get("rule", "none"),
                " (a write is always approved by a human)" if write else "",
            )
            evidence = ApprovalAuditEvidence() if grant_record is not None else None
            approved, scope = await self._request_approval(tool_name, payload, evidence)
            if approved and evidence is not None:
                if type(evidence.row_id) is not int:
                    await self._audit_denied(tool_name, payload, allowed_by + ["denied:approval:audit_unavailable"])
                    return _GateOutcome(False, allowed_by, "approval:decision audit unavailable")
                allowed_by.append(f"approval_record:{evidence.row_id}")
            if not approved:
                await self._audit_denied(
                    tool_name, payload, allowed_by + [f"denied:approval:{scope}"]
                )
                reason = f"approval:{scope}"
                denial = classify_denial(scope)
                if denial.unanswered:
                    reason = f"{reason}: {denial.refusal(tool_name)}"
                return _GateOutcome(False, allowed_by, reason)
            allowed_by.append(f"approval:{scope}")

        if not await host_grant_record_is_current(self.agent, grant):
            await self._audit_denied(tool_name, payload, allowed_by + ["denied:constitution:grant_changed"])
            return _GateOutcome(False, allowed_by, "constitution:grant record changed during authorization")

        # 6. Still the feature these gates ran against. The approval wait can
        # last minutes, and an initialize in that time either refused, leaving
        # no backend, or built a new one from configuration these gates never
        # evaluated -- possibly a different backend than the capability that
        # was checked. Either way the authorisation no longer applies (#3476).
        if self._backend is not gated_backend:
            await self._audit_denied(
                tool_name,
                payload,
                allowed_by + ["denied:readiness:reinitialized"],
                error=self._init_refusal,
            )
            reason = (
                "readiness:feature was re-initialised while this call was "
                "being authorised"
            )
            if self._init_refusal:
                reason = f"{reason}: {self._init_refusal}"
            return _GateOutcome(False, allowed_by, reason)

        if resolved is not None and self._uses_structured_host_grants() and resolve_realpath(resolved) != resolved:
            await self._audit_denied(tool_name, payload, allowed_by + ["denied:path_safety"])
            return _GateOutcome(False, allowed_by, "path_safety:resolved path changed during authorization")

        mount_refusal = self._sandbox_mount_refusal(capability, resolved_cwd)
        if mount_refusal:
            await self._audit_denied(tool_name, payload, allowed_by + ["denied:constitution:sandbox_cwd"])
            return _GateOutcome(False, allowed_by, mount_refusal)

        # An approval or input preparation can await while an environment-backed
        # grant narrows or governance is replaced. Recheck before the operation.
        missing = self._missing_constitution_grant(capability, resolved)
        if missing:
            await self._audit_denied(tool_name, payload, allowed_by + ["denied:constitution"])
            return _GateOutcome(False, allowed_by, f"constitution:missing grant '{missing}'")

        if resolved is not None and workspace_scope is not None:
            decision = self._path_policy.evaluate(resolved, write=write)
            if (
                self._workspace_scope(resolved) != workspace_scope
                or decision.decision is Decision.DENY
                or (decision.decision is Decision.REQUIRE_APPROVAL and not require_approval)
            ):
                await self._audit_denied(tool_name, payload, allowed_by + ["denied:policy:changed"])
                return _GateOutcome(False, allowed_by, "policy:workspace authority changed during authorization")

        # Stash the resolved values on the outcome via the payload so
        # callers don't have to re-resolve.
        outcome = _GateOutcome(True, allowed_by, grant=grant)
        outcome.payload = payload  # type: ignore[attr-defined]
        return outcome

    async def _audit_denied(
        self,
        tool_name: str,
        payload: Dict[str, Any],
        chain: List[str],
        *,
        error: Optional[str] = None,
    ) -> None:
        if self._audit is None:
            return
        await self._audit.write(
            AuditRecord(
                tool=tool_name,
                backend=self._backend.name if self._backend else "uninitialized",
                args=payload,
                allowed_by=list(chain),
                outcome="denied",
                error=error,
                agent_did=getattr(self.agent, "did", "anonymous"),
            )
        )

    def _shell_audit_args(
        self,
        *,
        command: Any,
        argv: Optional[List[str]],
        timeout: Any,
        capture_output: Any,
    ) -> Dict[str, Any]:
        """The audit ``args`` of a ``shell`` call, as far as it was parsed.

        ``argv`` is ``None`` when ``command`` could not be tokenized, and
        then the row records ``command`` as given. ``binary`` is the first
        word, so an empty ``argv`` records none.
        """
        args: Dict[str, Any] = {"command": command} if argv is None else {"argv": argv}
        if argv:
            args["binary"] = Path(argv[0]).name
        args["backend"] = self._backend.name if self._backend else "uninitialized"
        args["timeout"] = timeout
        args["capture_output"] = capture_output
        return args

    async def _refuse_shell_call(
        self,
        label: str,
        error: str,
        *,
        args: Dict[str, Any],
        reason: Optional[str] = None,
    ) -> ToolResult:
        """Refuse a ``shell`` call before its gates, with its one audit row.

        The row ends ``denied:<label>`` and records ``error``. The caller is
        told ``reason``, which defaults to ``error``, and whether the row
        could not be written.
        """
        unaudited = await self._audit_refusal("shell", args, [f"denied:{label}"], error)
        return ToolResult.failed(error=_with_audit_failure(reason or error, unaudited))

    async def _audit_run(
        self,
        *,
        tool_name: str,
        payload: Dict[str, Any],
        allowed_by: List[str],
        outcome: str,
        duration_ms: int,
        error: Optional[str] = None,
    ) -> None:
        if self._audit is None or self._backend is None:
            return
        await self._audit.write(
            AuditRecord(
                tool=tool_name,
                backend=self._backend.name,
                args=payload,
                allowed_by=allowed_by,
                outcome=outcome,
                duration_ms=duration_ms,
                error=error,
                agent_did=getattr(self.agent, "did", "anonymous"),
            )
        )
        await self._finalize_auto_approve_audit(allowed_by, payload, outcome)

    async def _finalize_auto_approve_audit(
        self,
        allowed_by: List[str],
        payload: Dict[str, Any],
        outcome: str,
    ) -> None:
        """Stamp the real exit code on the auto-approve audit row.

        When a run was auto-approved, ``request_approval`` returned
        ``auto_approve:<id>`` and that id rode the ``approval:<scope>``
        token in ``allowed_by``. Closing the loop here means the audit row
        is the full record the constitution requires — command, agent DID,
        timestamp *and* exit code — for every auto-approved invocation.
        """
        token = next(
            (
                a.split("approval:auto_approve:", 1)[1]
                for a in allowed_by
                if a.startswith("approval:auto_approve:")
            ),
            None,
        )
        if token is None:
            return
        try:
            audit_id = int(token)
        except ValueError:
            return
        rc = payload.get("returncode")
        exit_code = (
            int(rc) if isinstance(rc, int)
            else (0 if outcome == "ok" else 1)
        )
        security = self._get_security_feature()
        store = getattr(security, "permission_store", None) if security else None
        if store is None:
            return
        try:
            await store.finalize_auto_approve(audit_id, exit_code)
        except Exception as exc:  # noqa: BLE001 - audit must not crash a run
            logger.warning(
                "computer_use: failed to finalize auto-approve audit %s: %s",
                audit_id, exc, exc_info=True,
            )

    # =========================================================================
    # Tools
    # =========================================================================

    @tool(
        name="fs_read",
        description="Read a file (allow-list auto-approves; outside list requires human approval).",
        category=ToolCategory.FILE_OPERATIONS,
        command_prefix="!fs-read",
    )
    @declares_effect_boundary
    async def fs_read(self, path: str) -> ToolResult:
        """Read a file the sovereign has authorized.

        Args:
            path: Absolute path or path relative to the current directory.
        """
        outcome = await self._run_gates(
            tool_name="fs-read",
            capability="filesystem_read",
            base_payload={"raw_path": path},
            path_arg=path,
            write=False,
        )
        if not outcome:
            return ToolResult.failed(error=outcome.denied_reason)
        mark_tool_effect_boundary()

        payload = outcome.payload  # type: ignore[attr-defined]
        resolved = Path(payload["path"])
        started = time.monotonic()
        try:
            data = await self._backend.read(resolved, max_bytes=self._max_read_bytes)
            duration_ms = int((time.monotonic() - started) * 1000)
            await self._audit_run(
                tool_name="fs-read",
                payload={**payload, "bytes": len(data)},
                allowed_by=outcome.allowed_by,
                outcome="ok",
                duration_ms=duration_ms,
            )
            content_str = data.decode("utf-8", errors="replace")
            # The content travels once, in ``data.content``; the command
            # surface renders it from there (#4069). A copy here doubles
            # every model-facing read.
            return ToolResult.ok(
                f"Read {len(data)} bytes from {resolved}.",
                data={
                    "path": str(resolved),
                    "bytes": len(data),
                    "content": content_str,
                },
            )
        except Exception as exc:  # noqa: BLE001
            duration_ms = int((time.monotonic() - started) * 1000)
            await self._audit_run(
                tool_name="fs-read",
                payload=payload,
                allowed_by=outcome.allowed_by,
                outcome="error",
                duration_ms=duration_ms,
                error=str(exc),
            )
            return ToolResult.failed(error=str(exc))

    @tool(
        name="fs_list",
        description="List a directory (allow-list auto-approves; outside list requires human approval).",
        category=ToolCategory.FILE_OPERATIONS,
        command_prefix="!fs-list",
    )
    @declares_effect_boundary
    async def fs_list(self, path: str) -> ToolResult:
        """List a directory the sovereign has authorized.

        Args:
            path: Absolute path or path relative to the current directory.
        """
        outcome = await self._run_gates(
            tool_name="fs-list",
            capability="filesystem_read",
            base_payload={"raw_path": path},
            path_arg=path,
            write=False,
        )
        if not outcome:
            return ToolResult.failed(error=outcome.denied_reason)
        mark_tool_effect_boundary()

        payload = outcome.payload  # type: ignore[attr-defined]
        resolved = Path(payload["path"])
        started = time.monotonic()
        try:
            entries = await self._backend.list(resolved)
            duration_ms = int((time.monotonic() - started) * 1000)
            await self._audit_run(
                tool_name="fs-list",
                payload={**payload, "count": len(entries)},
                allowed_by=outcome.allowed_by,
                outcome="ok",
                duration_ms=duration_ms,
            )
            return ToolResult.ok(
                f"Listed {len(entries)} entry(ies) under {resolved}.",
                data={
                    "path": str(resolved),
                    "entries": [e.__dict__ for e in entries],
                },
            )
        except Exception as exc:  # noqa: BLE001
            duration_ms = int((time.monotonic() - started) * 1000)
            await self._audit_run(
                tool_name="fs-list",
                payload=payload,
                allowed_by=outcome.allowed_by,
                outcome="error",
                duration_ms=duration_ms,
                error=str(exc),
            )
            return ToolResult.failed(error=str(exc))

    @tool(
        name="fs_write",
        description="Replace the contents of a file (always approval-gated).",
        category=ToolCategory.FILE_OPERATIONS,
        command_prefix="!fs-write",
    )
    @declares_effect_boundary
    async def fs_write(self, path: str, content: str) -> ToolResult:
        """Write to a file (always approval-gated).

        The diff preview shown to the human approver is computed inside
        the pre-approval hook so the existing file is **only read after**
        privacy/constitution/path-safety/policy have authorized the path.

        Args:
            path: Absolute path or path relative to the current directory.
            content: UTF-8 content that will replace the file's body.
        """
        new_bytes = content.encode("utf-8")

        async def _prepare(resolved: Path, payload: Dict[str, Any]) -> Dict[str, Any]:
            return {
                **payload,
                "diff_preview": _diff_preview(resolved, new_bytes),
            }

        outcome = await self._run_gates(
            tool_name="fs-write",
            capability="filesystem_write",
            base_payload={"raw_path": path, "bytes": len(new_bytes)},
            path_arg=path,
            write=True,
            pre_approval=_prepare,
        )
        if not outcome:
            return ToolResult.failed(error=outcome.denied_reason)
        mark_tool_effect_boundary()

        payload = outcome.payload  # type: ignore[attr-defined]
        resolved = Path(payload["path"])
        started = time.monotonic()
        try:
            written = await self._backend.write(resolved, new_bytes)
            duration_ms = int((time.monotonic() - started) * 1000)
            await self._audit_run(
                tool_name="fs-write",
                payload={"path": str(resolved), "bytes": written, "rule": payload.get("rule")},
                allowed_by=outcome.allowed_by,
                outcome="ok",
                duration_ms=duration_ms,
            )
            return ToolResult.ok(
                f"Wrote {written} bytes to {resolved}.",
                data={"path": str(resolved), "bytes_written": written},
            )
        except Exception as exc:  # noqa: BLE001
            duration_ms = int((time.monotonic() - started) * 1000)
            await self._audit_run(
                tool_name="fs-write",
                payload={"path": str(resolved), "rule": payload.get("rule")},
                allowed_by=outcome.allowed_by,
                outcome="error",
                duration_ms=duration_ms,
                error=str(exc),
            )
            return ToolResult.failed(error=str(exc))

    @tool(
        name="fs_edit",
        description="Replace one occurrence of old_text with new_text in a file (always approval-gated).",
        category=ToolCategory.FILE_OPERATIONS,
        command_prefix="!fs-edit",
    )
    @declares_effect_boundary
    async def fs_edit(
        self, path: str, old_text: str, new_text: str, occurrence: int = 1
    ) -> ToolResult:
        """Targeted in-place edit of a file.

        The tool replaces the ``occurrence``-th instance of ``old_text``
        with ``new_text``. **All file I/O happens inside a pre-approval
        hook that runs only after privacy/constitution/path-safety/policy
        have authorized the path.** Constitutionally-unauthorized callers
        cannot use this tool to probe file existence, readability, UTF-8
        validity, or substring presence.

        Args:
            path: File to edit.
            old_text: Exact text to find (must match exactly).
            new_text: Replacement text.
            occurrence: Which occurrence to replace, 1-indexed (default 1).
        """
        # We carry the computed write payload across the gate boundary
        # via this dict — it's populated inside ``_prepare`` once gates
        # have authorized the file read.
        prepared: Dict[str, Any] = {}

        async def _prepare(resolved: Path, payload: Dict[str, Any]) -> Dict[str, Any]:
            # Parameter validation runs here too: an unauthorized caller
            # mustn't be able to learn that occurrence=0 is rejected.
            if occurrence < 1:
                raise _PreApprovalRefusal(
                    "occurrence", "occurrence must be >= 1"
                )
            try:
                old_bytes = resolved.read_bytes() if resolved.exists() else b""
            except OSError as exc:
                raise _PreApprovalRefusal("read", f"read failed: {exc}")
            try:
                old_str = old_bytes.decode("utf-8")
            except UnicodeDecodeError:
                raise _PreApprovalRefusal(
                    "encoding", "fs_edit only supports UTF-8 files"
                )

            idx = -1
            cursor = 0
            for _ in range(occurrence):
                idx = old_str.find(old_text, cursor)
                if idx < 0:
                    raise _PreApprovalRefusal(
                        "missing_text",
                        f"old_text not found (occurrence {occurrence})",
                    )
                cursor = idx + len(old_text)
            new_str = old_str[:idx] + new_text + old_str[idx + len(old_text):]
            new_bytes = new_str.encode("utf-8")

            prepared["new_bytes"] = new_bytes
            return {
                **payload,
                "old_bytes": len(old_bytes),
                "new_bytes": len(new_bytes),
                "diff_preview": _diff_preview_from_strings(old_str, new_str, str(resolved)),
            }

        outcome = await self._run_gates(
            tool_name="fs-edit",
            capability="filesystem_write",
            base_payload={"raw_path": path, "occurrence": occurrence},
            path_arg=path,
            write=True,
            pre_approval=_prepare,
        )
        if not outcome:
            return ToolResult.failed(error=outcome.denied_reason)
        mark_tool_effect_boundary()

        payload = outcome.payload  # type: ignore[attr-defined]
        resolved = Path(payload["path"])
        new_bytes = prepared["new_bytes"]
        started = time.monotonic()
        try:
            written = await self._backend.write(resolved, new_bytes)
            duration_ms = int((time.monotonic() - started) * 1000)
            await self._audit_run(
                tool_name="fs-edit",
                payload={
                    "path": str(resolved),
                    "bytes": written,
                    "rule": payload.get("rule"),
                    "occurrence": occurrence,
                },
                allowed_by=outcome.allowed_by,
                outcome="ok",
                duration_ms=duration_ms,
            )
            return ToolResult.ok(
                f"Edited {resolved} (occurrence {occurrence}, {written} bytes written).",
                data={
                    "path": str(resolved),
                    "bytes_written": written,
                    "occurrence": occurrence,
                },
            )
        except Exception as exc:  # noqa: BLE001
            duration_ms = int((time.monotonic() - started) * 1000)
            await self._audit_run(
                tool_name="fs-edit",
                payload={"path": str(resolved), "rule": payload.get("rule")},
                allowed_by=outcome.allowed_by,
                outcome="error",
                duration_ms=duration_ms,
                error=str(exc),
            )
            return ToolResult.failed(error=str(exc))

    @tool(
        name="shell",
        description=(
            "Run a command. The command is tokenized and executed "
            "directly — there is NO shell, so a bare character a shell "
            "would interpret (`|`, `;`, `>`, `$`, `*`, `~`, `#`, `{`, "
            "backtick, backslash) is refused rather than passed through "
            "as a literal. Quote it if you meant it literally: "
            "`echo 'price$'`. Deny-listed binaries hard-refuse; "
            "auto-approved binaries run without a prompt; everything "
            "else routes through the ApprovalQueue."
        ),
        category=ToolCategory.SYSTEM,
        command_prefix="!shell",
    )
    @declares_effect_boundary
    async def shell(
        self,
        command: str,
        timeout: int | str = 60,
        cwd: str | None = None,
        capture_output: bool | str = False,
    ) -> ToolResult:
        """Run a command after policy + (conditional) approval.

        Approval semantics (#1694):

        - Deny-listed binary → hard refuse before queueing.
        - Auto-approved binary (allow-list match) → runs without a
          prompt. Same contract as ``auto_approve_read`` for paths.
        - Anything else → routes through ApprovalQueue (operator or
          scoped auto-approve rule decides).

        ``BinaryPolicy``'s compound-command guard downgrades ALLOW to
        REQUIRE_APPROVAL when a raw string carries an unquoted control
        character, so an allow-listed first token cannot bless a
        piggy-backed second command. It no longer decides anything on
        this path — #3129 refuses such a string in the same gate
        sequence, after the deny-lists and before the queue, which is
        the stronger answer where nothing would have executed the
        second command anyway. The guard stays load-bearing for the
        codex bridge, whose flat ``command`` string IS run by a real
        shell.

        Shell syntax is NOT available (#3129). The command is tokenized
        with ``shlex`` and the argv vector is executed directly, so a
        pipe, redirect or command separator would arrive at the binary
        as a literal argument. Rather than run a command the caller did
        not write, one carrying any bare character a shell would read
        is refused — an allow-list of inert characters, because
        enumerating what a shell DOES is writing a shell.

        No shell form is offered back: deciding what bash would run
        needs a shell parser, and the gates here read ``shlex`` tokens
        (#3130). Quoting is offered instead, because a quoted word is
        inert to bash and to ``shlex`` alike.

        ``cwd`` and ``capture_output`` are the two halves of the
        documented merge-gate form that this surface could not execute
        (#3243)::

            cd <worktree> && claude -p --model <opus> "Review..." > review.txt

        Both ``&&`` and ``>`` are shell grammar, refused above; quoting them
        makes them literal arguments to the reviewer rather than a change of
        directory and a redirect. Rather than reintroduce a shell to parse
        two constructs, the runtime performs them: ``cwd`` is passed to the
        backend, and ``capture_output`` has the backend write the run's
        output to runtime-owned files. See :mod:`.capture`.

        Truncation and timeout are never success. A capped review still ends
        in a paragraph that reads like a verdict, and a killed one exits with
        whatever status it had reached, so a caller reading only ``returncode``
        cannot tell a finished review from an interrupted one. Any run that is
        incomplete in either sense returns PARTIAL with the reason in the
        caveat, whatever it exited with.

        Args:
            command: The command to run; tokenized with shlex and
                executed directly, without a shell.
            timeout: Wall-clock seconds before the process is killed. Coerced
                to int at the boundary; a non-numeric value is rejected.
            cwd: Directory to run in. Policy-checked with read semantics,
                and relative argv tokens are resolved against it.
            capture_output: When true, stdout and stderr are written to
                runtime-owned files and the result carries their paths plus a
                manifest recording what ran, how it ended, and the git HEAD
                before and after. The inline output becomes a bounded preview
                of a complete artifact — which is not truncation, and does
                not set ``truncated_stdout``.

        Returns:
            ToolResult.ok when the command exits 0 AND ran to completion
            with nothing clipped; ERROR when the command uses shell syntax
            this tool cannot honour; PARTIAL when the command ran but exited
            non-zero, timed out, or had its output clipped (the LLM should
            NOT claim success — but the shell did run, which matters for
            audit and for follow-up steps that read stdout/stderr); ERROR for
            empty-command, gate denial, or any backend exception.
        """
        # Each refusal before ``_run_gates`` writes its own audit row (#4495).
        # ``timeout`` and ``capture_output`` are read when a refusal is made,
        # so the row records each argument as received until it is validated.
        def refuse(
            label: str, error: str, *, parsed: Optional[List[str]], reason: Optional[str] = None,
        ) -> Awaitable[ToolResult]:
            return self._refuse_shell_call(
                label,
                error,
                reason=reason,
                args=self._shell_audit_args(
                    command=command, argv=parsed, timeout=timeout, capture_output=capture_output,
                ),
            )

        try:
            argv = split_command(command)
        except ValueError as exc:
            error = f"{type(exc).__name__}: {exc}"
            return await refuse("parse_error", error, parsed=None, reason=f"parse_error:{error}")
        if not argv:
            return await refuse("empty_command", "empty command", parsed=argv)

        # The LLM may pass ``timeout`` as a string (e.g. "60"); the backend
        # does numeric comparisons on it (asyncio.wait_for's ``<= 0`` check),
        # so coerce to int at the boundary and reject non-numeric / non-positive
        # values rather than letting a TypeError surface deep in the exec path.
        try:
            parsed_timeout = int(timeout)
        except (TypeError, ValueError):
            return await refuse(
                "invalid_argument",
                f"timeout must be an integer number of seconds, got {timeout!r}",
                parsed=argv,
            )
        if parsed_timeout <= 0:
            return await refuse(
                "invalid_argument",
                f"timeout must be a positive number of seconds, got {parsed_timeout}",
                parsed=argv,
            )
        timeout = parsed_timeout

        # Same boundary discipline as ``timeout``: the LLM may send the
        # string "true". An unrecognised value is rejected rather than read
        # as false, because silently not capturing is how a caller ends up
        # reasoning from a clipped result believing it has a file.
        if isinstance(capture_output, str):
            lowered = capture_output.strip().lower()
            if lowered in ("true", "1", "yes", "on"):
                capture_output = True
            elif lowered in ("false", "0", "no", "off", ""):
                capture_output = False
            else:
                return await refuse(
                    "invalid_argument",
                    f"capture_output must be a boolean, got {capture_output!r}",
                    parsed=argv,
                )
        capture_output = bool(capture_output)

        # Capability depends on which backend is wired up; gate semantics
        # treat the two as distinct constitutional grants.
        backend_name = self._backend.name if self._backend is not None else self._cfg.get("backend")
        capability = (
            "shell_execution_host" if backend_name == "local" else "shell_execution_sandboxed"
        )

        outcome = await self._run_gates(
            tool_name="shell",
            capability=capability,
            base_payload=self._shell_audit_args(
                command=command, argv=argv, timeout=timeout, capture_output=capture_output,
            ),
            cwd_arg=cwd,
            # Pass the RAW command (not the pre-tokenized argv) so
            # ``BinaryPolicy.evaluate`` can apply its compound-command
            # guard (#1694 codex review P1). Argv-list inputs are
            # trusted; raw strings get the metacharacter check.
            argv=command,
            exec_required=True,
        )
        if not outcome:
            return ToolResult.failed(error=outcome.denied_reason)
        mark_tool_effect_boundary()

        payload = outcome.payload  # type: ignore[attr-defined]
        resolved_cwd = Path(payload["cwd"]) if payload.get("cwd") else None
        gated_backend = self._backend
        started_at = capture.utcnow()
        started = time.monotonic()
        bundle: Optional[capture.CaptureBundle] = None
        manifest_path: Optional[str] = None
        try:
            # Inside the try: allocating the capture touches the filesystem
            # and can fail on a read-only or full disk, and a call that has
            # passed every gate must leave an audit row whatever happens
            # after. Outside, that failure escaped unaudited.
            if capture_output:
                await self._prune_captures()
            bundle = capture.allocate(self._capture_dir) if capture_output else None
            # HEAD is only meaningful for a directory on this host. The
            # docker backend with no cwd runs at ``/`` inside a container,
            # where this process's repository is not the tree under review —
            # recording it would put an unrelated SHA in the provenance the
            # manifest exists to make trustworthy.
            head_dir = resolved_cwd
            if head_dir is None and self._backend.name == "local":
                head_dir = Path.cwd()
            head_before = await capture.git_head(head_dir) if bundle else None
            grant_is_current = outcome.grant is not None and await host_grant_record_is_current(self.agent, outcome.grant)
            mount_refusal = self._sandbox_mount_refusal(capability, resolved_cwd)
            if (
                self._backend is not gated_backend or not self._constitution_allows(capability) or mount_refusal
                or not grant_is_current
            ):
                await self._audit_denied("shell", payload, outcome.allowed_by + ["denied:dispatch:authority_changed"])
                return ToolResult.failed(error=mount_refusal or "Shell authorization changed before dispatch")
            result = await gated_backend.exec(
                argv,
                cwd=resolved_cwd,
                env=None,
                timeout=timeout,
                capture=(
                    CaptureTarget(
                        stdout_path=bundle.stdout_path,
                        stderr_path=bundle.stderr_path,
                    )
                    if bundle
                    else None
                ),
            )
            duration_ms = int((time.monotonic() - started) * 1000)

            # Three distinct ways this run can be less than a whole answer.
            # They are collected in one place because a caller who checks
            # only the one they remembered is the #3243 failure repeating.
            clipped = bool(result.truncated_stdout or result.truncated_stderr)
            # Writers that still held the output streams when the backend
            # stopped reading mean output may be missing, captured or not:
            # the uncaptured local path stops at the same drain grace as the
            # capture (#4529), so ``True`` counts either way. ``is not False``
            # only with a capture — an unverifiable capture is not a clean
            # one. Without one there is no file to vouch for, and ``None``
            # (a spawn that never ran) is no claim about writers.
            unverified_writers = (
                result.writers_remaining is not False
                if bundle is not None
                else result.writers_remaining is True
            )
            incomplete = bool(result.timed_out or clipped or unverified_writers)

            if bundle is not None:
                # The directory the backend actually used, which is where
                # HEAD has to be read: a run with no ``cwd`` still ran
                # somewhere, and a manifest that says ``null`` cannot answer
                # the question it exists to answer.
                effective_cwd = Path(result.cwd) if result.cwd else resolved_cwd
                head_after = await capture.git_head(
                    effective_cwd if result.cwd else head_dir
                )
                body = capture.build_manifest(
                    bundle=bundle,
                    argv=argv,
                    cwd=effective_cwd,
                    backend=self._backend.name,
                    started_at=started_at,
                    finished_at=capture.utcnow(),
                    duration_ms=result.duration_ms,
                    returncode=result.returncode,
                    timed_out=result.timed_out,
                    truncated_stdout=result.truncated_stdout,
                    truncated_stderr=result.truncated_stderr,
                    writers_remaining=result.writers_remaining,
                    head_before=head_before,
                    head_after=head_after,
                )
                await capture.write_manifest(bundle, body)
                manifest_path = str(bundle.manifest_path)

            # With a capture, the inline text is a bounded window onto a
            # complete file. That is a preview, not a truncation, so it is
            # read back here rather than being reported as lost output.
            # Sized against the cap the orchestrator applies to the WHOLE
            # serialized envelope: a captured review serialized to 9,147
            # chars, the orchestrator replaced it with its own
            # 2,000-head/500-tail preview, and the verdict was in neither
            # window — the very failure this ticket exists to close, one
            # layer up.
            #
            # Built as a function of the preview budget, because the budget
            # cannot be chosen up front. The orchestrator measures
            # ``json.dumps`` of the serialized envelope, and escaping expands
            # a quote-heavy body several-fold: measured, two 2,750-character
            # previews of quotes serialized to 12,088 chars under an 8,000
            # cap. An arithmetic reserve is a guess about that expansion; the
            # loop below measures the thing itself.
            async def _build(chars: int) -> tuple[ToolResult, bool]:
                if bundle:
                    stdout_text = await capture.preview(
                        bundle.stdout_path, max_chars=chars
                    )
                    stderr_text = await capture.preview(
                        bundle.stderr_path, max_chars=chars
                    )
                else:
                    stdout_text = (result.stdout or "")[:chars]
                    stderr_text = (result.stderr or "")[:chars]
                # Per stream, because the record now tracks them per stream
                # and a clipped stdout reported as a clipped stderr is the
                # same false claim the split was introduced to end — made
                # here, one round later, in the file that introduced it.
                stdout_clipped = not bundle and len(result.stdout or "") > chars
                stderr_clipped = not bundle and len(result.stderr or "") > chars
                clipped_here = stdout_clipped or stderr_clipped

                # A failure to spawn writes its diagnostic to the capture,
                # but if that write could not happen the message is only on
                # the result; an empty preview must not silently replace it.
                if bundle is not None and not stderr_text and result.stderr:
                    stderr_text = result.stderr

                # An uncaptured run that does not fit has genuinely lost
                # output — there is no artifact to point at, so trimming it
                # here IS truncation and must count as one. A captured run
                # has only shown a smaller window onto a whole file.
                run_incomplete = incomplete or clipped_here
                data = {
                    "returncode": result.returncode,
                    "stdout": stdout_text,
                    "stderr": stderr_text,
                    "duration_ms": result.duration_ms,
                    "timed_out": result.timed_out,
                    # Surfaced at last. The backends have computed these
                    # since the feature was written and ``shell`` dropped
                    # both, so a caller could not have honoured them even
                    # intending to.
                    "truncated_stdout": result.truncated_stdout or stdout_clipped,
                    "truncated_stderr": result.truncated_stderr or stderr_clipped,
                    "complete": not run_incomplete,
                    "stdout_path": result.stdout_path,
                    "stderr_path": result.stderr_path,
                    "manifest_path": manifest_path,
                    "writers_remaining": result.writers_remaining,
                    "cwd": result.cwd
                    or (str(resolved_cwd) if resolved_cwd else None),
                }
                # Render stdout/stderr inside the confirmation so the !shell
                # CLI surface keeps showing the command output — the
                # command-handler envelope formatter suppresses scalar-only
                # ``data``. A captured run points at its artifact instead:
                # duplicating the preview doubled the envelope for no gain,
                # since the orchestrator serializes both fields into one blob
                # and measures that.
                if bundle is not None:
                    stdout_block = ""
                    stderr_block = ""
                else:
                    stdout_block = (
                        f"\nstdout:\n{stdout_text}" if stdout_text else ""
                    )
                    stderr_block = (
                        f"\nstderr:\n{stderr_text}" if stderr_text else ""
                    )
                artifact_block = (
                    f"\nartifact: {manifest_path}" if manifest_path else ""
                )
                whole = result.returncode == 0 and not run_incomplete
                if whole:
                    return (
                        ToolResult.ok(
                            f"Command ran successfully "
                            f"(rc=0, {result.duration_ms}ms)."
                            + artifact_block
                            + stdout_block
                            + stderr_block,
                            data=data,
                        ),
                        run_incomplete,
                    )

                # Not a whole success: non-zero exit, a timeout, clipped
                # output, or a capture nothing can vouch for. PARTIAL for all
                # of them — the shell ran, so audit and follow-up steps that
                # read stdout/stderr are meaningful, but the LLM must not
                # claim success. A timed-out or clipped run reaches here even
                # on rc=0, because "the process exited 0" and "the work
                # finished" are different claims and only the second is a
                # verdict.
                reasons = []
                if result.returncode != 0:
                    reasons.append(f"exited rc={result.returncode}")
                if result.timed_out:
                    reasons.append(f"timed out after {timeout}s and was killed")
                # A capture is never clipped at a cap; its flags mean bytes
                # the file does not hold — a failed write, a kill before the
                # pipe was read to its end.
                for stream, lost in (
                    ("stdout", result.truncated_stdout),
                    ("stderr", result.truncated_stderr),
                ):
                    if lost:
                        reasons.append(
                            f"wrote {stream} its capture does not hold"
                            if bundle
                            else f"{stream} was clipped at the output cap"
                        )
                if clipped_here:
                    reasons.append(
                        "produced more output than one tool result can carry "
                        "and has no artifact — re-run with capture_output=true"
                    )
                if result.writers_remaining is True:
                    reasons.append(
                        "left processes still running that inherited its "
                        "output streams, so "
                        + (
                            "the captured file is not final"
                            if bundle
                            else "anything they wrote after the drain grace "
                            "that follows its exit was not collected"
                        )
                    )
                elif unverified_writers:
                    reasons.append(
                        "ran on a platform where remaining writers cannot be "
                        "detected, so the captured file cannot be called final"
                    )
                caveat = "command " + "; ".join(reasons)
                if run_incomplete:
                    caveat += (
                        " — this output is INCOMPLETE and must not be read "
                        "as a finished result"
                    )
                tail = (stderr_text or "")[-200:].strip()
                if tail:
                    caveat += f"; stderr tail: {tail}"
                return (
                    ToolResult.partial(
                        f"Command ran but did not complete cleanly "
                        f"(rc={result.returncode}, {result.duration_ms}ms)."
                        + artifact_block
                        + stdout_block
                        + stderr_block,
                        caveat,
                        data=data,
                    ),
                    run_incomplete,
                )

            # Captured before any minimisation: ``_minimal_envelope``
            # deliberately drops the truncation flags, and auditing the
            # stripped envelope recorded ``truncated: false`` beside
            # ``complete: false`` — the same contradiction fixed in the audit
            # once already, reintroduced by a later shrink step.
            clipped_for_audit = False
            cap = orchestrator_result_cap()

            def _size(res: ToolResult) -> int:
                # ``tool_name`` matters: the wrapper carries it, and this
                # tool's name is part of what has to fit.
                return serialized_result_len(res, tool_name="shell")

            # Uncaptured output starts from its own length, not from the
            # preview default. The loop can only shrink, so a fixed start
            # clipped output that the configured cap would have carried
            # whole: with a 10,000-char cap a 4,001-char stdout lost one
            # character and was reported incomplete. There is no artifact
            # behind an uncaptured run, so that clip is real loss, claimed
            # for no reason.
            chars = capture.PREVIEW_CHARS
            if not bundle:
                chars = max(
                    chars, len(result.stdout or ""), len(result.stderr or "")
                )
            envelope, run_incomplete = await _build(chars)
            # Shrink until it actually fits. Measuring beats reserving: what
            # overflows is the serialized form, and only the serialized form
            # knows how much a body expanded — which is also why there is no
            # reserve constant here any more. A starting budget that the loop
            # is guaranteed to correct cannot be tuned wrong, and a constant
            # implying otherwise is a number to maintain and to believe.
            # Halve until it fits or the preview reaches its floor. A fixed
            # attempt count was fine while the budget started at 4,000, and
            # wrong once it starts at the stream's own length: an uncaptured
            # megabyte still measured ~31,000 characters after five halvings,
            # so the loop gave up and the facts-only fallback threw away a
            # 2-3 KB preview that would have fit.
            while chars > _MIN_PREVIEW_CHARS and _size(envelope) > cap:
                chars = max(_MIN_PREVIEW_CHARS, chars // 2)
                envelope, run_incomplete = await _build(chars)
            clipped_for_audit = _clip_state(envelope)
            if _size(envelope) > cap:
                # Still too big with no preview left: a very small configured
                # cap (KESTREL_MAX_TOOL_RESULT_CHARS is settable, and 1000 is
                # supported) or artifact paths long enough to dominate on
                # their own. Measured at cap=1000: 1,250 chars with the
                # previews already gone, because three absolute paths and the
                # flags do not shrink.
                #
                # Fail closed to the irreducible facts rather than hand the
                # orchestrator something it will replace with a generic
                # preview that hides the completeness flag AND the pointer.
                # The manifest names both streams and everything else about
                # the run, so one path is enough to find the rest — which is
                # the whole premise of having an artifact.
                envelope, run_incomplete = await _build(0)
                # A build with a zero budget is itself a clip: for an
                # uncaptured run it drops every byte of output. Auditing the
                # value taken before this step reported the run as untruncated
                # while the envelope it returned said otherwise.
                clipped_for_audit = _clip_state(envelope)
                if _size(envelope) > cap:
                    envelope = _minimal_envelope(
                        envelope, manifest_path, run_incomplete
                    )
                if _size(envelope) > cap:
                    # Even the path did not fit. A run id is a fixed 32 chars
                    # and the capture directory is configuration, so the two
                    # together still locate the artifact — which is the last
                    # thing worth spending bytes on.
                    envelope = _minimal_envelope(
                        envelope,
                        None,
                        run_incomplete,
                        run_id=bundle.run_id if bundle else None,
                    )

            await self._audit_run(
                tool_name="shell",
                payload={
                    **payload,
                    "returncode": result.returncode,
                    "timed_out": result.timed_out,
                    # The envelope's view as of the LAST build, not the
                    # backend's and not a value captured earlier. See
                    # ``_clip_state``.
                    "truncated": clipped_for_audit,
                    "writers_remaining": result.writers_remaining,
                    "complete": not run_incomplete,
                    "manifest_path": manifest_path,
                },
                allowed_by=outcome.allowed_by,
                outcome="ok" if not run_incomplete and result.returncode == 0 else "error",
                duration_ms=duration_ms,
                # ``exit 0`` was recorded as the error for a run that exited
                # 0 and was incomplete for some other reason, so the audit
                # row contradicted itself and named nothing actionable.
                error=(
                    None
                    if not run_incomplete and result.returncode == 0
                    else (envelope.error or f"exit {result.returncode}")
                ),
            )
            return envelope

        except Exception as exc:  # noqa: BLE001
            duration_ms = int((time.monotonic() - started) * 1000)
            await self._audit_run(
                tool_name="shell",
                payload=payload,
                allowed_by=outcome.allowed_by,
                outcome="error",
                duration_ms=duration_ms,
                error=str(exc),
            )
            return ToolResult.failed(error=str(exc))
        finally:
            if bundle is not None and manifest_path is None:
                # The run ended before it was published -- an error or a
                # cancellation, after the backend returned or while it ran --
                # so nothing names this set and pruning, which keys a set by
                # its manifest, would never retire it (#3512).
                await run_blocking_operation(
                    capture.discard,
                    (bundle.stdout_path, bundle.stderr_path, bundle.manifest_path),
                )


def _positive_int(value: Any, *, default: int, name: str) -> int:
    """A configured byte ceiling, or the default when it is not usable.

    Zero and negatives are rejected: a ceiling of 0 would clip every capture
    to nothing while every flag still reported the run complete.
    """
    return _config_int(value, default=default, name=name, minimum=1)


def _config_int(value: Any, *, default: int, name: str, minimum: int) -> int:
    """A configured integer of at least ``minimum``, or the default.

    ``int()`` straight onto an operator-supplied value is the wrong boundary
    discipline for this file: ``timeout`` and ``capture_output`` a few hundred
    lines up both refuse a value they cannot read rather than guessing. Config
    differs from a tool argument in one way that matters -- there is no caller
    to hand the refusal to, and raising here happens inside ``initialize`` and
    takes the whole feature down over a typo. So it warns and falls back,
    which is what an unreadable setting should cost.
    """
    if value is None:
        return default
    try:
        parsed = int(value)
    except (TypeError, ValueError, OverflowError):
        # OverflowError: TOML admits ``inf``, and ``int(inf)`` raises it.
        logger.warning("%s is not an integer (%r); using %d", name, value, default)
        return default
    if parsed < minimum:
        logger.warning(
            "%s must be at least %d (got %d); using %d", name, minimum, parsed, default
        )
        return default
    return parsed


def _clip_state(envelope: ToolResult) -> bool:
    """Whether this envelope reports either stream clipped.

    Read from the envelope and never from the backend result: an uncaptured
    stream trimmed to fit is truncation too. It has to be re-read after
    EVERY build, because each build sets these flags for the budget it was
    given — capturing it once before the fallback recorded ``truncated:
    false`` beside ``complete: false`` for a run whose returned envelope said
    ``truncated_stdout: true``. That contradiction has now been fixed in
    round 5, reintroduced in round 8, fixed in round 11 and reintroduced by
    the fallback in the same commit, so it lives in one named place.

    It must also be read BEFORE ``_minimal_envelope``, which deliberately
    strips these flags.
    """
    data = envelope.data or {}
    return bool(data.get("truncated_stdout") or data.get("truncated_stderr"))


def _minimal_envelope(
    envelope: ToolResult,
    manifest_path: Optional[str],
    incomplete: bool,
    *,
    run_id: Optional[str] = None,
) -> ToolResult:
    """Strip a result to what a caller cannot act without.

    The exit status, whether the run was whole, and where to read it. Paths
    for the individual streams go too: the manifest carries them, and one
    pointer that survives beats three that do not.

    Status is carried over rather than re-derived. Deciding it here from
    ``incomplete`` alone dropped the exit code on the floor: a command that
    exited non-zero without timing out or clipping is complete, so it came
    back OK, and the wrapper published ``success: true`` for a review that
    failed. Shrinking a result must not change what it says.
    """
    returncode = (envelope.data or {}).get("returncode")
    data = {
        "returncode": returncode,
        "complete": not incomplete,
    }
    if manifest_path is not None:
        data["manifest_path"] = manifest_path
    elif run_id is not None:
        data["run_id"] = run_id
    # The pointer lives in ``data`` only. Repeating it in the confirmation
    # doubled the one part of this envelope that cannot be shortened, and a
    # long-but-valid path was enough to push the fallback back over the cap
    # it exists to get under.
    summary = "Result too large for this agent's tool-result cap; facts only."
    if envelope.status is ToolResultStatus.OK:
        return ToolResult.ok(summary, data=data)
    return ToolResult.partial(
        summary,
        envelope.error or f"run did not complete (rc={returncode})",
        data=data,
    )


def _diff_preview(path: Path, new_bytes: bytes, *, max_chars: int = 4000) -> str:
    """Best-effort textual preview of what a write will change.

    NOTE: this reads ``path`` from disk to compute the diff. Callers that
    are pre-gate (e.g. ``fs_write``'s base_payload construction) MUST be
    okay with that read happening before privacy/constitution refuse the
    call — for ``fs_write`` we accept the trade because the agent already
    supplied the path. ``fs_edit`` uses :func:`_diff_preview_from_strings`
    instead so its read happens inside the pre-approval hook (after the
    gates have authorized the path).
    """
    try:
        old = path.read_bytes() if path.exists() else b""
    except OSError:
        old = b""

    try:
        old_text = old.decode("utf-8")
        new_text = new_bytes.decode("utf-8")
    except UnicodeDecodeError:
        return f"binary write: {len(old)} -> {len(new_bytes)} bytes"

    return _diff_preview_from_strings(old_text, new_text, str(path), max_chars=max_chars)


def _diff_preview_from_strings(
    old_text: str, new_text: str, path: str, *, max_chars: int = 4000
) -> str:
    """Render a unified diff from two already-read strings. No I/O."""
    import difflib

    diff = difflib.unified_diff(
        old_text.splitlines(keepends=True),
        new_text.splitlines(keepends=True),
        fromfile=path + "@old",
        tofile=path + "@new",
        n=2,
    )
    rendered = "".join(diff)
    if len(rendered) > max_chars:
        return rendered[:max_chars] + f"\n... [truncated {len(rendered) - max_chars} chars]"
    return rendered or "(no textual diff)"
