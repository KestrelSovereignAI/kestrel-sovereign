"""
Command Handler for Kestrel Agent.

Extracts command parsing and dispatch logic from the main agent,
making the agent class cleaner and commands easier to test.
"""

import inspect
import logging
import re
import sqlite3
from collections import OrderedDict
from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable, Dict, Optional

from google.protobuf.json_format import MessageToDict

from kestrel_sovereign.command_policy import (
    RECOVERY_COMMANDS as CANONICAL_RECOVERY_COMMANDS,
)
from kestrel_sovereign.command_policy import (
    SOVEREIGN_COMMANDS as CANONICAL_SOVEREIGN_COMMANDS,
)
from kestrel_sovereign.command_policy import (
    TURN_QUEUE_BYPASS_COMMANDS,
    requires_host_authority,
    requires_sovereign_authority,
)
from kestrel_sovereign.bootstrap.soul_durability import inspect_soul_file
from kestrel_sovereign.execution_custody import is_execution_control_error
from kestrel_sovereign.features.storage_access import (
    AgentIdentityUnavailable,
    resolve_scoped_agent_did,
)
from kestrel_sovereign.privacy import PrivacyMode
from kestrel_sovereign.storage.privacy_wrapper import (
    PRIVACY_TRANSITION_RETRY_MESSAGE,
    PrivacyViolationError,
)

logger = logging.getLogger(__name__)


BUILTIN_COMMAND_SPECS = [
    # System
    {"cmd": "!status", "handler": "_cmd_status", "description": "Show agent status", "category": "System"},
    {"cmd": "!help", "handler": "_cmd_help", "description": "Show available commands", "category": "System"},
    {"cmd": "!reload-context", "handler": "_cmd_reload_context", "description": "Hot-reload bootstrap files from disk", "category": "System"},
    {"cmd": "!heartbeat", "handler": "_cmd_heartbeat", "description": "Trigger a manual heartbeat check", "category": "System"},

    # Constitution
    {"cmd": "!verify-constitution", "handler": "_cmd_verify_constitution", "description": "Verify constitution integrity", "category": "Constitution"},
    {
        "cmd": "!reanchor-constitution",
        "handler": "_cmd_reanchor_constitution",
        "description": "Re-anchor to current constitution after legitimate update",
        "args": "<signed_artifact.json> [expected_hash]",
        "category": "Constitution",
    },
    {
        "cmd": "!reanchor-doctrine",
        "handler": "_cmd_reanchor_doctrine",
        "description": "Inspect or ratify the currently loaded doctrine bundle",
        "args": "[exact_candidate_hash source_token]",
        "category": "Constitution",
    },
    {"cmd": "!safe-mode", "handler": "_cmd_safe_mode", "description": "Check or exit safe mode", "args": "[exit]", "category": "Constitution"},

    # Privacy
    {"cmd": "!privacy", "handler": "_cmd_privacy", "description": "Get or set privacy mode", "args": "[mode]", "category": "Privacy"},
    {"cmd": "!set-privacy-mode", "handler": "_cmd_privacy", "description": "Set privacy mode", "args": "<mode>", "category": "Privacy"},
    {"cmd": "!confirm-privacy-mode", "handler": "_cmd_confirm_privacy", "description": "Confirm a pending data-destructive privacy-mode change", "args": "[mode]", "category": "Privacy"},
    {"cmd": "!get-privacy-mode", "handler": "_cmd_get_privacy_mode", "description": "Get current privacy mode", "category": "Privacy"},
    {"cmd": "!privacy-status", "handler": "_cmd_privacy_status", "description": "Detailed privacy status", "category": "Privacy"},
    {"cmd": "!privacy-save", "handler": "_cmd_privacy_save", "description": "Save isolated session", "category": "Privacy"},
    {"cmd": "!privacy-discard", "handler": "_cmd_privacy_discard", "description": "Discard isolated session", "category": "Privacy"},

    # Backup and memory lifecycle
    {"cmd": "!backup", "handler": "_cmd_backup", "description": "Create a backup", "args": "[--tier local|ipfs|filecoin]", "category": "Backup"},
    {"cmd": "!promote-backup", "handler": "_cmd_promote_backup", "description": "Save isolated session and backup", "args": "[--tier ...]", "category": "Backup"},
    {"cmd": "!sleep", "handler": "_cmd_sleep", "description": "Consolidate memories and export sovereignty snapshot", "args": "[--tier ...]", "category": "Memory"},
    {"cmd": "!consolidate", "handler": "_cmd_consolidate", "description": "Consolidate memories only", "category": "Memory"},
    {"cmd": "!compact", "handler": "_cmd_compact", "description": "Compact session context", "args": "[--keep N]", "category": "Memory"},

    # Agent/runtime
    {"cmd": "!create-agent", "handler": "_cmd_create_agent", "description": "Create trusted agent", "args": "<name>", "category": "Agent"},
    {"cmd": "!anchor", "handler": "_cmd_anchor", "description": "Anchor memory state", "category": "Agent"},
    {"cmd": "!revise-soul", "handler": "_cmd_revise_soul", "description": "Make the edited SOUL.md the canonical SOUL so it survives restarts (Sovereign only)", "args": "<reason>", "category": "Agent"},
    {"cmd": "!set-app-context", "handler": "_cmd_set_app_context", "description": "Set app-specific context for the active session", "args": "<context>", "category": "Runtime"},
    {"cmd": "!legacy-echo", "handler": "_cmd_legacy_echo", "description": "Echo through the legacy app-context path", "args": "<text>", "category": "Runtime"},
    {"cmd": "!tasks", "handler": "_cmd_tasks", "description": "List background tasks", "args": "[all|completed|working|failed]", "category": "Tasks"},
    {"cmd": "!continue", "handler": "_cmd_continue", "description": "Continue a stopped request", "category": "Runtime"},
]


# Built-in commands whose handler records who ran it, so ``handle`` passes it
# the caller that passed the authority gate (#3779).
CALLER_ATTRIBUTED_COMMANDS = frozenset({"!revise-soul"})


class CommandCategory(Enum):
    """Categories of commands for organization and permissions."""
    SYSTEM = "system"           # Status, help, audit
    PRIVACY = "privacy"         # Privacy mode controls
    SOVEREIGNTY = "sovereignty" # Export/import sovereignty
    MODEL = "model"             # Model management
    BACKUP = "backup"           # Backup and restore
    EXTENSION = "extension"     # App-specific extensions


@dataclass
class CommandResult:
    """Result of command execution."""
    success: bool
    message: str
    data: Optional[Dict[str, Any]] = None
    
    @staticmethod
    def ok(message: str, data: Dict[str, Any] = None) -> "CommandResult":
        return CommandResult(success=True, message=message, data=data)
    
    @staticmethod
    def error(message: str) -> "CommandResult":
        return CommandResult(success=False, message=f"❌ {message}")
    
    @staticmethod
    def usage(expected: str) -> "CommandResult":
        return CommandResult(success=False, message=f"Usage: {expected}")


class CommandHandler:
    """
    Handles command parsing and dispatch for the Kestrel agent.

    Commands are prefixed with '!' and can be:
    - Built-in commands (handled directly by this class)
    - Feature commands (delegated via A2A TaskManager)
    """

    def __init__(self, agent, task_manager=None):
        """
        Initialize with reference to the agent and optional TaskManager.

        Args:
            agent: The KestrelAgent instance
            task_manager: Optional TaskManager for A2A routing (if None, uses agent.task_manager)
        """
        self.agent = agent
        self._task_manager = task_manager
        self._command_handlers: Dict[str, Callable] = {}
        self._register_builtin_commands()

    @property
    def task_manager(self):
        """Get the TaskManager, preferring the one passed at init."""
        if self._task_manager:
            return self._task_manager
        return getattr(self.agent, 'task_manager', None)
    
    def _register_builtin_commands(self):
        """Register built-in command handlers.

        Only commands that are NOT handled by features should be here.
        Feature-based commands are automatically discovered via A2A TaskManager.
        """
        for spec in BUILTIN_COMMAND_SPECS:
            self._command_handlers[spec["cmd"]] = getattr(self, spec["handler"])
    
    # Compatibility aliases for consumers that enumerate command policy. The
    # immutable module policy remains authoritative for routing and auth.
    RECOVERY_COMMANDS = CANONICAL_RECOVERY_COMMANDS
    SOVEREIGN_COMMANDS = CANONICAL_SOVEREIGN_COMMANDS

    async def handle(self, user_input: str, caller=None) -> Optional[str]:
        """
        Handle a command input.

        Args:
            user_input: The raw user input starting with '!'
            caller: Optional CallerContext with auth identity and role.

        Returns:
            Command result string, or None if command not recognized
        """
        parts = user_input.strip().split()
        if not parts:
            return None

        command = parts[0].lower()

        # Both host and channel turns use this entry point. A built-in can
        # pay a wallet directly (e.g. remote backup), outside the tool journal.
        # Admit only the command policy's pure reads during sponsorship.
        from kestrel_sovereign.services.sponsor_dispatch import DispatchDenied, current_dispatch

        if current_dispatch() is not None and command not in TURN_QUEUE_BYPASS_COMMANDS:
            raise DispatchDenied("Command has no sponsored spending bound")

        from kestrel_sovereign.verified_senders.standing import current_turn_sender, turn_author

        # Whose command this is: the caller, only when it wrote this turn. A
        # key proves who carried the text, never who wrote it, so a turn with
        # another sender (a relayed one, or none) carries no caller's
        # authority into a command (rv-bridge-authority-1).
        author = turn_author(caller, current_turn_sender())

        # Authority gate: sovereign-only commands require API key auth, and a
        # command that reaches past this agent requires the Sovereign's own.
        if requires_sovereign_authority(command):
            if (
                author is None
                or not author.is_sovereign
                or (requires_host_authority(command) and not author.has_host_authority)
            ):
                identity = caller.identity if caller else "unknown"
                logging.warning(
                    f"GOVERNANCE COMMAND REJECTED: {command} by {identity} "
                    f"(role={caller.role.value if caller else 'none'}, "
                    f"wrote_turn={author is not None})"
                )
                return (
                    f"🚨 Unauthorized: {command} requires sovereign authority (API key).\n"
                    f"Caller: {identity} ({caller.role.value if caller else 'no context'})"
                )

        # Check built-in handlers
        if command in self._command_handlers:
            handler = self._command_handlers[command]
            if command in CALLER_ATTRIBUTED_COMMANDS:
                result = handler(user_input, caller=caller)
            else:
                result = handler(user_input)
            # Handle both sync and async handlers
            if inspect.isawaitable(result):
                return await result
            return result

        # Try A2A TaskManager for feature-based commands
        if self.task_manager:
            from kestrel_sovereign.auth import typed_command_scope

            # The caller who typed this command, for a decision only a person
            # may make; the model's tool calls never pass through here. A
            # relayed turn's caller only carried the text, so nobody typed it.
            with typed_command_scope(author):
                task_result = await self.task_manager.execute_command(user_input)
            if task_result:
                # ToolResult envelope detection (#1042 layer 4 / #1061).
                # Migrated @tool methods return a ToolResult; the
                # DynamicTool wrap stores it under
                # task_result["result"] as
                # {"status": "ok"|"error"|"partial", "confirmation": ..., "error": ..., "data": ...}.
                # Format from the envelope before the legacy
                # success-flag path below — without this, the !command
                # CLI prints the raw JSON envelope instead of the
                # human-readable confirmation. Caught in #1078 codex
                # round 4.
                # Unified wire shape (#F025): the ToolResult envelope is spread
                # at the TOP level for BOTH in-tree features (sovereign wrapper)
                # and external SDK-based features (github, reflection). Render
                # from it directly — this is what fixes SDK-based features'
                # !commands printing "❌ Error: Unknown error" on success (#F002).
                # Strict discriminator so a legacy command result that merely
                # carries a ``status`` field isn't misread as an envelope.
                from kestrel_sovereign.features.base import is_flat_toolresult_envelope
                if is_flat_toolresult_envelope(task_result):
                    return self._format_tool_result_envelope(task_result)

                # Defensive: a legacy nested ``{result: {status: ...}}`` envelope
                # (any transitional producer that still nests). Harmless once all
                # producers emit the flat shape.
                inner = task_result.get("result")
                if isinstance(inner, dict) and inner.get("status") in (
                    "ok", "error", "partial",
                ):
                    return self._format_tool_result_envelope(inner)

                if task_result.get("success"):
                    # Prefer 'message' (used by tools like set_model), fallback to 'result', then str(task_result)
                    result = task_result.get("message") or task_result.get("result") or str(task_result)
                    # Ensure result is a string (some tools return lists or dicts)
                    if not isinstance(result, str):
                        result = self._format_result(result)
                    return result
                else:
                    return f"❌ Error: {task_result.get('error', 'Unknown error')}"

        return None  # Command not recognized

    @staticmethod
    def _format_tool_result_envelope(envelope: dict) -> str:
        """Render a ToolResult.to_dict() envelope as CLI text.

        The envelope shape (kestrel_sdk.tools.result.ToolResult):

          {"status": "ok",      "confirmation": str, "data": ...}
          {"status": "error",   "error": str}
          {"status": "partial", "confirmation": str, "error": str, "data": ...}

        OK → confirmation, plus a JSON block of ``data`` when the data
        contains read-payload fields (a list or nested dict) — without
        the trailing block, read-style commands like ``!recall``,
        ``!recall list``, and ``!recall get`` would render only the
        summary line and drop the actual results/content the user
        asked for. Otherwise a string ``data.content`` (the text a read
        such as ``!fs-read`` returned) follows the confirmation as plain
        text. Write-style commands keep their confirmation-only
        rendering because their ``data`` is scalar bookkeeping.
        ERROR → ``❌ Error: <error>``.
        PARTIAL → confirmation + a ``⚠ Caveat: <error>`` line + the
        same data block when applicable, so the user sees BOTH the
        action that completed AND the half that didn't, matching the
        #1042 honesty contract.
        """
        import json

        status = envelope.get("status")
        confirmation = envelope.get("confirmation") or ""
        error = envelope.get("error") or ""
        data = envelope.get("data")

        if status == "error":
            return f"❌ Error: {error}" if error else "❌ Error"

        # Decide whether to append a data JSON block. Only do so when
        # data carries a structural payload (a list or nested dict
        # value) — for scalar-only data (success flags, ids, counts)
        # the confirmation already says everything useful.
        def _has_structural_payload(value) -> bool:
            if not isinstance(value, dict):
                return False
            for v in value.values():
                if isinstance(v, list) and v:
                    return True
                if isinstance(v, dict) and v:
                    return True
            return False

        data_block = ""
        if _has_structural_payload(data):
            data_block = "\n" + json.dumps(data, indent=2, default=str)
        elif isinstance(data, dict) and isinstance(data.get("content"), str):
            # A read's text body (``!fs-read``) is a scalar string, which
            # the heuristic above treats as bookkeeping. The tool returns
            # it once, here, so this is where it is shown (#4069).
            if data["content"]:
                data_block = "\n" + data["content"]

        if status == "ok":
            return (confirmation or "(no confirmation)") + data_block
        if status == "partial":
            parts = [confirmation] if confirmation else []
            if error:
                parts.append(f"⚠ Caveat: {error}")
            rendered = "\n".join(parts) if parts else "(partial result)"
            return rendered + data_block
        # Fallback for an unknown status (defensive)
        return str(envelope)

    def _get_feature_commands(self) -> Dict[str, str]:
        """
        Dynamically discover commands from registered features.

        Returns:
            Dict mapping command prefix to description
        """
        commands = {}
        if not self.task_manager:
            return commands

        return self.task_manager.get_commands()

    def _format_result(self, result) -> str:
        """
        Format a non-string result into a human-readable string.

        Handles:
        - List[ModelInfo] from list_models()
        - Dict results from various tools
        - Other iterables
        """
        import json

        # Handle list of ModelInfo objects
        if isinstance(result, list) and result and hasattr(result[0], 'provider'):
            # Group models by provider
            by_provider = {}
            for m in result:
                provider = getattr(m, 'provider', None) or "unknown"
                if provider not in by_provider:
                    by_provider[provider] = []
                by_provider[provider].append(m)

            # Format output
            lines = ["**Available Models:**\n"]
            for provider, provider_models in sorted(by_provider.items()):
                lines.append(f"\n**{provider.upper()}**")
                for m in sorted(provider_models, key=lambda x: getattr(x, 'display_name', None) or getattr(x, 'id', '')):
                    star = "★ " if getattr(m, 'is_featured', False) else "  "
                    name = getattr(m, 'display_name', None) or getattr(m, 'id', str(m))
                    lines.append(f"{star}{name}")

            lines.append(f"\n\n_Total: {len(result)} models across {len(by_provider)} providers_")
            return "\n".join(lines)

        # Handle dict
        if isinstance(result, dict):
            return json.dumps(result, indent=2, default=str)

        # Handle list of other objects
        if isinstance(result, list):
            return "\n".join(str(item) for item in result)

        # Fallback
        return str(result)

    # === System Commands ===
    
    def _cmd_status(self, user_input: str) -> str:
        """Handle !status command."""
        return f"Agent ID: {self.agent.agent_id}\n{self.agent.privacy_agent.get_status()}"
    
    def _cmd_help(self, user_input: str) -> str:
        """Handle !help command - dynamically generates help from registered features."""
        lines = [
            "Kestrel Agent Commands",
            "======================",
            "",
            "System:",
            "  !status              - Show agent status",
            "  !help                - Show this help",
            "  !reload-context      - Hot-reload bootstrap files from disk",
            "  !heartbeat           - Trigger a manual heartbeat check",
            "",
            "Constitution:",
            "  !verify-constitution      - Verify constitution integrity",
            "  !reanchor-constitution    - Re-anchor after legitimate update [sovereign]",
            "  !reanchor-doctrine        - Preview doctrine candidate [sovereign]",
            "  !reanchor-doctrine <exact_candidate_hash> <source_token>",
            "                          - Ratify the previewed doctrine [sovereign]",
            "  !safe-mode [exit]         - Check or exit safe mode [sovereign for exit]",
            "",
            "Privacy:",
            "  !privacy [mode]      - Get or set privacy mode",
            "  !privacy-status      - Detailed privacy status",
            "  !privacy-save        - Save isolated session",
            "  !privacy-discard     - Discard isolated session",
            "",
            "Memory:",
            "  !compact [--keep N]  - Compact session (summarize older messages, keep N recent)",
            "  !sleep [--tier ...]  - Consolidate memories + export to sovereignty storage",
            "  !consolidate         - Consolidate memories only (create episodes, archive)",
            "",
            "Backup:",
            "  !backup [--tier local|ipfs|filecoin] [--no-encrypt] - Create backup",
            "  !promote-backup [--tier ...] - Save isolated session and backup",
            "",
            "Tasks:",
            "  !tasks               - List recent background tasks",
            "  !tasks all           - List all tasks",
            "",
            "Other:",
            "  !create-agent <name> - Create trusted agent",
            "  !anchor              - Anchor memory state",
            "  !revise-soul <reason> - Make the edited SOUL.md the canonical SOUL [sovereign]",
            "  !send-mail <addr> <file> - Send physical mail",
        ]

        # Dynamically add feature commands from TaskManager
        if self.task_manager:
            feature_commands = self._get_feature_commands()
            if feature_commands:
                lines.append("")
                lines.append("Feature Commands (via registered agents):")
                for cmd, desc in sorted(feature_commands.items()):
                    lines.append(f"  {cmd:<20} - {desc}")

        return "\n".join(lines)

    # !audit / !audit-on / !audit-off are handled by ResponseAuditFeature
    # (command_prefix on its audit_status / audit_enable / audit_disable
    # tools). There is intentionally no built-in audit handler — a legacy
    # stub here would shadow the real feature and report a dead flag the
    # audit hook never consults (#2034).

    # === Constitution Commands ===
    
    async def _cmd_verify_constitution(self, user_input: str) -> str:
        """Handle !verify-constitution command."""
        runner = getattr(
            self.agent, "_run_explicit_constitution_audit", None
        )
        if inspect.ismethod(runner):
            is_valid, message, recorded = await runner()
            if is_valid is None:
                return (
                    "🚨 Constitution verification could not start because its "
                    "durable audit marker was unavailable. Agent remains in "
                    "SAFE MODE."
                )
            if is_valid and not recorded:
                return (
                    "🚨 Constitution verified, but the durable audit state "
                    "could not be recorded. Agent remains in SAFE MODE."
                )
            if is_valid:
                return f"✅ {message}"
            return (
                f"🚨 {message}\n\nAgent has entered SAFE MODE. "
                "Contact administrator."
            )

        # Compatibility path for lightweight command-handler test doubles that
        # expose the older individual methods rather than the real agent's
        # serialized audit runner.
        starter = getattr(
            self.agent, "_begin_explicit_constitution_audit", None
        )
        if starter is not None:
            started = starter()
            if inspect.isawaitable(started):
                started = await started
            if started is False:
                return (
                    "🚨 Constitution verification could not start because its "
                    "durable audit marker was unavailable. Agent remains in "
                    "SAFE MODE."
                )
        is_valid, message = await self.agent._verify_constitution_integrity()
        self.agent._constitution_verified = is_valid
        if is_valid:
            recorder = getattr(
                self.agent, "_record_successful_constitution_audit", None
            )
            if recorder is not None:
                recorded = recorder(source="explicit_verification")
                if inspect.isawaitable(recorded):
                    recorded = await recorded
                if recorded is False:
                    return (
                        "🚨 Constitution verified, but the durable audit state "
                        "could not be recorded. Agent remains in SAFE MODE."
                    )
            return f"✅ {message}"
        else:
            await self.agent.enter_safe_mode(message)
            return f"🚨 {message}\n\nAgent has entered SAFE MODE. Contact administrator."
    
    async def _cmd_reanchor_constitution(self, user_input: str) -> str:
        """Handle !reanchor-constitution <signed_artifact.json> [expected_hash]."""
        parts = user_input.split()
        if len(parts) < 2:
            return (
                "Usage: !reanchor-constitution <signed_artifact.json> [expected_hash_prefix]\n\n"
                "The artifact must be signed by the Sovereign root key."
            )
        amendment_artifact_path = parts[1]
        expected_hash = parts[2] if len(parts) >= 3 else None
        # Caller identity already verified by SOVEREIGN_COMMANDS gate in handle()
        result = await self.agent.reanchor_constitution(
            expected_hash=expected_hash,
            authorization="sovereign_api_key",
            amendment_artifact_path=amendment_artifact_path,
        )
        if result.startswith("Error:"):
            return f"🚨 {result}"
        return f"✅ {result}"

    async def _cmd_reanchor_doctrine(self, user_input: str) -> str:
        """Inspect, then ratify, the live bundle the dispatcher will read.

        The command policy admits only a Sovereign caller. Reusing this
        agent's loaded bootstrap cache is essential: rebuilding it offline
        would omit rendered sections such as the strategic decision index.
        """
        from kestrel_sovereign.agent.doctrine_bundle import (
            DoctrineBundleError, PROP_BUNDLE_ANCHORED_PATHS,
            PROP_BUNDLE_FILES, PROP_BUNDLE_HASH, PROP_BUNDLE_INPUT_ROLES, compute_doctrine_bundle_for_receipt,
            compute_ratifiable_doctrine_bundle,
            ratification_loader_kwargs, reanchor_doctrine_bundle,
            verify_doctrine_bundle, doctrine_input_roles,
            doctrine_candidate_source_token, bootstrap_sources_for_agent,
            bootstrap_source_pairs_for_agent,
            bootstrap_source_display,
            require_canonical_soul_for_reanchor,
            require_current_bootstrap_snapshot,
            ratifiable_bootstrap_snapshot,
        )
        from kestrel_sovereign.storage.db.interface import DatabaseError

        parts = user_input.split()
        if len(parts) > 3:
            return "Usage: !reanchor-doctrine [exact_candidate_hash source_token]"
        project_root = await self.agent._resolve_project_root_for_doctrine()
        if project_root is None:
            return "🚨 Doctrine re-anchor refused: the runtime has no project root."
        builder = getattr(self.agent, "context_builder", None)
        if builder is None:
            return "🚨 Doctrine re-anchor refused: bootstrap context is unavailable."
        bootstrap_files = OrderedDict(builder._bootstrap_files)
        try:
            node = await self.agent.storage.get_node(self.agent.agent_id)
        except (sqlite3.Error, DatabaseError) as exc:
            if is_execution_control_error(exc):
                raise
            return f"🚨 Doctrine re-anchor refused: agent identity could not be read: {exc}"
        if node is None:
            return "🚨 Doctrine re-anchor refused: agent identity node is missing."
        anchored_hash = node.properties.get(PROP_BUNDLE_HASH)
        if not anchored_hash:
            return "🚨 Doctrine re-anchor refused: this agent has no existing doctrine anchor."
        extra_paths = node.properties.get(PROP_BUNDLE_ANCHORED_PATHS) or []
        try:
            receipt_snapshot = compute_doctrine_bundle_for_receipt(
                project_root=project_root, extra_paths=extra_paths,
                bootstrap_files=bootstrap_files, anchored_hash=anchored_hash,
            )
            receipt_status = (
                "verified" if receipt_snapshot.hash == anchored_hash else "drifted"
            )
        except (OSError, ValueError, DoctrineBundleError) as exc:
            receipt_status = f"unavailable ({exc})"
            if len(parts) != 1:
                return f"🚨 Doctrine re-anchor refused: current receipt could not be read: {exc}"
        try:
            live_bootstrap = await ratifiable_bootstrap_snapshot(self.agent)
            if live_bootstrap is not None:
                bootstrap_files = live_bootstrap.files
            else:
                await require_canonical_soul_for_reanchor(self.agent, bootstrap_files)
            if not isinstance(node.properties.get(PROP_BUNDLE_FILES), list):
                raise DoctrineBundleError(
                    "Existing doctrine anchor has no contributing file list; "
                    "recover that receipt evidence before ratification"
                )
            candidate = compute_ratifiable_doctrine_bundle(
                project_root=project_root, extra_paths=extra_paths,
                bootstrap_files=bootstrap_files,
                previously_anchored_files=node.properties.get(PROP_BUNDLE_FILES),
                previous_input_roles=node.properties.get(PROP_BUNDLE_INPUT_ROLES),
                **ratification_loader_kwargs(self.agent, live_bootstrap),
            )
            effective_sources = (
                live_bootstrap.sources if live_bootstrap
                else bootstrap_sources_for_agent(self.agent, bootstrap_files)
            )
            candidate_roles = doctrine_input_roles(
                candidate, bootstrap_files, project_root=project_root,
                extra_paths=extra_paths, bootstrap_sources=effective_sources,
            )
            source_token = doctrine_candidate_source_token(
                candidate, bootstrap_files, project_root=project_root,
                extra_paths=extra_paths, bootstrap_sources=effective_sources,
                bootstrap_source_pairs=(
                    live_bootstrap.source_pairs if live_bootstrap
                    else bootstrap_source_pairs_for_agent(self.agent, bootstrap_files)
                ),
            )
        except (OSError, ValueError, DoctrineBundleError) as exc:
            if len(parts) == 1:
                return (
                    f"Doctrine bundle anchored: {anchored_hash}\n"
                    f"Current receipt: {receipt_status}\n"
                    f"Literal candidate: unavailable ({exc}). Nothing was written."
                )
            return f"🚨 Doctrine candidate could not be read: {exc}"

        if len(parts) == 1:
            return (
                f"Doctrine bundle anchored: {anchored_hash}\n"
                f"Current receipt: {receipt_status}\n"
                f"Literal candidate from this agent's loaded inputs: {candidate.hash}\n"
                f"Files: {', '.join(candidate.files) or '(none)'}\n"
                f"Source targets: {', '.join(candidate_roles['source_targets']) or '(none)'}\n"
                "Bootstrap sources: "
                + (", ".join(f"{name}={bootstrap_source_display(path)}" for name, path in zip(
                    candidate_roles["bootstrap_names"],
                    candidate_roles["bootstrap_sources"],
                )) or "(none)") + "\n"
                f"Source confirmation token: {source_token}\n"
                "To ratify, send !reanchor-doctrine followed by the exact "
                "64-character candidate hash and source confirmation token."
            )

        expected_hash = parts[1]
        if re.fullmatch(r"[0-9a-f]{64}", expected_hash) is None:
            return "🚨 Doctrine re-anchor refused: provide the exact 64-character lowercase candidate hash."
        if expected_hash != candidate.hash:
            return (
                f"🚨 Doctrine re-anchor refused: candidate is {candidate.hash}, "
                "not the supplied hash. Nothing was written."
            )
        if len(parts) != 3:
            return (
                "🚨 Doctrine re-anchor refused: provide the source confirmation "
                "token from a fresh preview. Nothing was written."
            )
        if (
            re.fullmatch(r"[0-9a-f]{64}", parts[2]) is None
            or parts[2] != source_token
        ):
            return (
                "🚨 Doctrine source confirmation token does not match the current "
                "candidate. Request a fresh preview; nothing was written."
            )
        try:
            old_hash, new_hash, wrote_receipt = await reanchor_doctrine_bundle(
                self.agent,
                project_root=project_root,
                bootstrap_files=bootstrap_files,
                expected_hash=expected_hash,
                expected_source_token=source_token,
                authorization="sovereign_api_key (!reanchor-doctrine)",
            )
        except (sqlite3.Error, DatabaseError) as exc:
            if is_execution_control_error(exc):
                raise
            return (
                "⚠️ Doctrine re-anchor database write failed; the write outcome "
                f"is unknown ({exc}). Inspect the current anchor before retrying."
            )
        except (OSError, ValueError, DoctrineBundleError, PrivacyViolationError) as exc:
            return f"🚨 Doctrine re-anchor refused: {exc}"
        write_status = (
            "The anchor was unchanged" if not wrote_receipt
            else (
                f"The anchor was updated from {old_hash} to {new_hash}"
                if old_hash != new_hash
                else f"The doctrine source receipt was updated at {new_hash}"
            )
        )
        try:
            verified = await verify_doctrine_bundle(
                self.agent,
                project_root=project_root,
                bootstrap_files=bootstrap_files,
            )
        except (OSError, ValueError, DoctrineBundleError, sqlite3.Error, DatabaseError) as exc:
            if is_execution_control_error(exc):
                raise
            return (
                f"⚠️ {write_status}, but immediate "
                f"verification failed: {exc}"
            )
        if verified.hash != new_hash:
            return (
                f"⚠️ {write_status}, but a newer doctrine receipt {verified.hash} "
                "was verified before this command completed. Inspect the current "
                "anchor and candidate again."
            )
        try:
            current_live = await ratifiable_bootstrap_snapshot(self.agent)
            current_node = await self.agent.storage.get_node(self.agent.agent_id)
            if current_node is None:
                raise DoctrineBundleError("Agent identity node disappeared")
            if current_live is not None:
                require_current_bootstrap_snapshot(self.agent, current_live)
            current_bootstrap = (
                current_live.files if current_live is not None
                else OrderedDict(self.agent.context_builder._bootstrap_files)
            )
            current_extras = current_node.properties.get(PROP_BUNDLE_ANCHORED_PATHS) or []
            current_snapshot = compute_ratifiable_doctrine_bundle(
                project_root=project_root, extra_paths=current_extras,
                bootstrap_files=current_bootstrap,
                previously_anchored_files=current_node.properties.get(PROP_BUNDLE_FILES),
                previous_input_roles=current_node.properties.get(PROP_BUNDLE_INPUT_ROLES),
                **ratification_loader_kwargs(self.agent, current_live),
            )
            current_token = doctrine_candidate_source_token(
                current_snapshot, current_bootstrap, project_root=project_root,
                extra_paths=current_extras,
                bootstrap_sources=(current_live.sources if current_live else bootstrap_sources_for_agent(self.agent, current_bootstrap)),
                bootstrap_source_pairs=(
                    current_live.source_pairs if current_live
                    else bootstrap_source_pairs_for_agent(self.agent, current_bootstrap)
                ),
            )
        except (OSError, ValueError, DoctrineBundleError, sqlite3.Error, DatabaseError) as exc:
            if is_execution_control_error(exc):
                raise
            return f"⚠️ {write_status}, but source verification failed: {exc}"
        if (
            current_node.properties.get(PROP_BUNDLE_HASH) != new_hash
            or current_node.properties.get(PROP_BUNDLE_FILES) != current_snapshot.files
            or current_token != source_token
            or current_node.properties.get(PROP_BUNDLE_INPUT_ROLES) != candidate_roles
        ):
            return (
                f"⚠️ {write_status}, but the stored receipt or source paths "
                "changed before verification. "
                "Inspect the current anchor and candidate again."
            )
        if not wrote_receipt:
            return f"✅ Doctrine bundle already anchored at {new_hash}; no write needed."
        if old_hash == new_hash:
            return f"✅ Doctrine source receipt re-anchored at {new_hash}."
        return f"✅ Doctrine bundle re-anchored: {old_hash} → {new_hash}."

    async def _cmd_safe_mode(self, user_input: str) -> str:
        """Handle !safe-mode command."""
        parts = user_input.split()
        if len(parts) > 1 and parts[1].lower() == "exit":
            # Caller identity already verified by SOVEREIGN_COMMANDS gate in handle()
            result = self.agent.exit_safe_mode(authorization="sovereign_api_key")
            if inspect.isawaitable(result):
                return await result
            return result
        if self.agent._safe_mode:
            from kestrel_sovereign.agent.constitution import (
                describe_safe_mode_restriction,
            )

            restriction = describe_safe_mode_restriction(self.agent)
            return (
                "🚨 SAFE MODE ACTIVE: Agent functionality restricted due to "
                f"{restriction}."
            )
        if getattr(self.agent, "_constitution_governing_replay_pending", False) is True:
            return "🚨 Governing constitution integrity verification is incomplete. Normal cognition remains restricted."
        if getattr(self.agent, "_constitution_audit_pending", False):
            return "🚨 STARTUP AUDIT PENDING: Normal cognition remains restricted."
        return "✅ Normal operation mode. No integrity issues detected."
    
    # !constitution command now handled by ConstitutionFeature via tool registry
    
    # === Privacy Commands ===
    
    async def _cmd_privacy(self, user_input: str) -> str:
        """Handle !privacy and !set-privacy-mode commands."""
        parts = user_input.split()
        if len(parts) > 1:
            try:
                mode = PrivacyMode(parts[1].lower())
                return await self.agent.set_privacy_mode(mode)
            except ValueError:
                valid_modes = ", ".join([m.value for m in PrivacyMode])
                return f"Invalid privacy mode. Valid modes are: {valid_modes}"
            except PrivacyViolationError:
                return PRIVACY_TRANSITION_RETRY_MESSAGE
        return self.agent.privacy_agent.get_status()
    
    async def _cmd_confirm_privacy(self, user_input: str) -> str:
        """Handle !confirm-privacy-mode — apply a staged data-destructive change.

        Optional argument: the target mode named in the warning
        (``!confirm-privacy-mode ephemeral``). If given, it must match the
        pending transition, else the confirm is refused (guards against
        confirming a different change than the one the user was warned about).
        """
        parts = user_input.split()
        pending = getattr(self.agent, "_pending_privacy_transition", None)
        if pending is None:
            return "No pending privacy-mode change to confirm."
        if len(parts) > 1 and parts[1].lower() != pending.value:
            return (
                f"Pending change is to {pending.value}, not {parts[1].lower()}. "
                f"Use !confirm-privacy-mode {pending.value} to confirm, or "
                f"!privacy {pending.value} is superseded by choosing another mode."
            )
        try:
            result = await self.agent.confirm_privacy_transition()
            return result.message
        except PrivacyViolationError:
            return PRIVACY_TRANSITION_RETRY_MESSAGE

    def _cmd_get_privacy_mode(self, user_input: str) -> str:
        """Handle !get-privacy-mode command. Delegates to PrivacyAgent."""
        return self.agent.privacy_agent.handle_get_privacy_mode()

    def _cmd_privacy_status(self, user_input: str) -> str:
        """Handle !privacy-status command. Delegates to PrivacyAgent."""
        return self.agent.privacy_agent.handle_privacy_status()
    
    async def _cmd_privacy_save(self, user_input: str) -> str:
        """Handle !privacy-save command."""
        return await self.agent.privacy_agent.save_isolated_session()
    
    def _cmd_privacy_discard(self, user_input: str) -> str:
        """Handle !privacy-discard command."""
        return self.agent.privacy_agent.discard_isolated_session()
    
    # === Backup Commands ===
    
    async def _cmd_backup(self, user_input: str) -> str:
        """Handle !backup command."""
        return await self.agent._command_backup(user_input)
    
    async def _cmd_promote_backup(self, user_input: str) -> str:
        """Handle !promote-backup command."""
        return await self.agent._command_promote_backup(user_input)

    # === Sleep/Consolidation Commands ===

    async def _cmd_sleep(self, user_input: str) -> str:
        """
        Handle !sleep command - full memory consolidation + sovereignty export.

        Usage:
            !sleep                    - Full sleep (consolidate + export to IPFS)
            !sleep --tier local       - Export to local only
            !sleep --tier filecoin    - Export to Filecoin for permanent storage
            !sleep --consolidate-only - Only run memory consolidation
            !sleep --export-only      - Only run sovereignty export
        """
        return await self.agent._command_sleep(user_input)

    async def _cmd_consolidate(self, user_input: str) -> str:
        """
        Handle !consolidate command - memory consolidation only.

        This is a shortcut for !sleep --consolidate-only.
        Creates episodes, detects patterns, archives decayed memories.
        """
        return await self.agent._command_sleep(user_input + " --consolidate-only")

    async def _cmd_compact(self, user_input: str) -> str:
        """
        Handle !compact command - in-session context compaction.

        Summarizes older messages to free up context window space
        while preserving recent messages verbatim.

        Usage:
            !compact             - Compact with default settings (keep 10 recent)
            !compact --keep 20   - Keep 20 most recent messages
            !compact --force     - Force compaction even if not needed
            !compact --check     - Check if compaction is recommended
        """
        import re

        # Parse --keep N
        preserve_recent = 10  # default
        keep_match = re.search(r'--keep\s+(\d+)', user_input)
        if keep_match:
            preserve_recent = int(keep_match.group(1))

        force = '--force' in user_input
        check_only = '--check' in user_input

        # Check if context_manager exists
        if not hasattr(self.agent, 'context_manager') or not self.agent.context_manager:
            return "❌ Context manager not available"

        # Check-only mode
        if check_only:
            result = await self.agent.context_manager.check_compaction_needed()
            status = "✅ Recommended" if result["compaction_recommended"] else "ℹ️ Not needed"
            return (
                f"{status}\n"
                f"  Utilization: {result['utilization_percent']:.1f}% (threshold: {result['threshold']}%)\n"
                f"  Messages: {result['message_count']}\n"
                f"  Tokens: {result['total_tokens']:,} / {result['budget_limit']:,}"
            )

        # Check if llm_service exists
        if not hasattr(self.agent, 'llm_service') or not self.agent.llm_service:
            return "❌ LLM service not available for compaction"

        # Perform compaction
        result = await self.agent.context_manager.compact_session(
            llm_service=self.agent.llm_service,
            preserve_recent=preserve_recent,
            force=force
        )

        if result["success"]:
            # Reset context stats after compaction (accumulated data is stale)
            context_stats = getattr(self.agent, 'context_stats', None)
            if context_stats is not None:
                context_stats.reset()

            # #2674 finding 4: ``!compact`` is a memory-MAINTENANCE command, not
            # an assistant turn — its result returns BEFORE the POST_RESPONSE
            # response audit (see ``process_input``: a truthy command result is
            # returned directly, bypassing the audit fire). Compaction summarizes
            # already-seen conversation into an INTERNAL memory marker; that
            # internal LLM computation is correctly outside response-audit scope.
            # But the raw LLM ``summary_preview`` was echoed VERBATIM into this
            # user-visible result, so under a strict audit an unaudited slice of
            # model-generated prose reached the user through the command channel.
            # Surface a DETERMINISTIC status instead — matching the parallel
            # ``!context compact`` tool, which persists the summary internally and
            # returns only a fixed confirmation. The summary itself is preserved
            # (persisted as the compaction marker); it is simply no longer leaked
            # as unaudited assistant prose.
            return (
                f"✅ Session compacted\n"
                f"  Messages compacted: {result['messages_compacted']}\n"
                f"  Messages preserved: {result['messages_preserved']}\n"
                f"  Tokens saved: {result['tokens_saved']:,} "
                f"({result['tokens_before']:,} → {result['tokens_after']:,})\n"
                f"  Summary stored to the compaction marker."
            )
        else:
            return f"ℹ️ {result.get('reason', 'Compaction not performed')}"

    # Sovereignty commands now handled by SovereigntyFeature via tool registry
    # !export-sovereignty, !import-sovereignty, !sovereignty-status, etc.
    
    # === Agent/Memory Commands ===
    
    async def _cmd_create_agent(self, user_input: str) -> str:
        """Handle !create-agent command."""
        parts = user_input.split()
        if len(parts) > 1:
            agent_name = parts[1]
            return await self.agent.create_trusted_agent(agent_name)
        return "Usage: !create-agent <agent_name>"
    
    async def _cmd_anchor(self, user_input: str) -> str:
        """Handle !anchor command."""
        return await self.agent.anchor_memory_state()

    # Model commands (!model, !model-set, !model-list, !model-pull, !model-info)
    # All handled by ModelAgent feature via tool registry

    # === App Context Commands ===
    
    def _cmd_set_app_context(self, user_input: str) -> str:
        """Handle !set-app-context command."""
        parts = user_input.split()
        if len(parts) > 1:
            self.agent.app_context = parts[1]
            return f"Application context set to: {self.agent.app_context}"
        return "Usage: !set-app-context <app_name>"
    
    def _cmd_legacy_echo(self, user_input: str) -> str:
        """Handle !legacy-echo command."""
        if not self.agent.extension:
            return "No application extension loaded."
        return self.agent.extension.handle_legacy_echo()

    # === Task Management Commands ===

    async def _cmd_tasks(self, user_input: str) -> str:
        """
        Handle !tasks command - list background tasks.

        Usage:
            !tasks              - List recent tasks (default: 10)
            !tasks all          - List all tasks
            !tasks completed    - List only completed tasks
            !tasks working      - List only in-progress tasks
            !tasks failed       - List only failed tasks
            !tasks 20           - List 20 most recent tasks
        """
        if not self.task_manager:
            return "❌ Task manager not available"

        parts = user_input.split()
        limit = 10
        status_filter = None

        # Parse arguments
        if len(parts) > 1:
            arg = parts[1].lower()
            if arg == "all":
                limit = 1000
            elif arg.isdigit():
                limit = int(arg)
            else:
                from kestrel_sovereign.a2a.lifecycle import task_state_from_label
                try:
                    task_state_from_label(arg)
                except ValueError:
                    return f"❌ Unknown task status: {arg}"
                status_filter = arg

        try:
            # Get tasks from store
            try:
                recipient_agent_id = resolve_scoped_agent_did(self.agent)
            except AgentIdentityUnavailable:
                return "❌ Task recipient identity unavailable"
            tasks = await self.task_manager.list_task_snapshots(
                recipient_agent_id=recipient_agent_id,
                limit=limit,
            )

            if not tasks:
                return "📋 No tasks found"

            # Filter by status if specified
            if status_filter:
                from kestrel_sovereign.a2a.lifecycle import task_state_from_label
                filter_state = task_state_from_label(status_filter)
                tasks = [snapshot for snapshot in tasks if snapshot.task.status.state == filter_state]

            if not tasks:
                return f"📋 No {status_filter.lower()} tasks found"

            # Format output
            lines = ["📋 Background Tasks", "=" * 40]

            # State emoji mapping
            state_emoji = {
                "COMPLETED": "✅",
                "FAILED": "❌",
                "WORKING": "🔄",
                "SUBMITTED": "📥",
                "CANCELED": "⚫",
                "INPUT_REQUIRED": "❓",
                "AUTH_REQUIRED": "🔑",
                "REJECTED": "⛔",
            }

            for snapshot in tasks:
                task = snapshot.task
                from kestrel_sovereign.a2a.lifecycle import task_state_label
                state = task_state_label(task.status.state)
                emoji = state_emoji.get(state.upper().replace("-", "_"), "❓")
                task_id = task.id[:8]

                # Get description from metadata
                agent_id = snapshot.ownership.creator_agent_id
                skill_id = MessageToDict(task.metadata).get("skill", "") if task.metadata else ""

                # Build task line
                desc = f"{agent_id}/{skill_id}" if skill_id else agent_id
                lines.append(f"{emoji} [{task_id}] {desc} - {state}")

            lines.append(f"\nShowing {len(tasks)} task(s)")
            return "\n".join(lines)

        except Exception as e:
            logger.error(f"Error listing tasks: {e}")
            return f"❌ Error listing tasks: {e}"

    async def _cmd_continue(self, user_input: str) -> str:
        """
        Handle !continue command - continue from where a stopped request left off.

        This sends a continuation prompt to the LLM to resume the previous response.
        """
        # This is a special command - we return None to let the agent handle it
        # by sending a continuation request to the LLM
        return None  # Signal to process_input to continue the conversation

    async def _cmd_reload_context(self, user_input: str) -> str:
        """Handle !reload-context — hot-reload bootstrap files from disk."""
        try:
            builder = getattr(self.agent, 'context_builder', None)
            if builder is None:
                cm = getattr(self.agent, 'context_manager', None)
                if cm:
                    builder = getattr(cm, 'context_builder', None)
            if builder and hasattr(builder, 'reload_bootstrap_files'):
                builder.reload_bootstrap_files()
                loaded = list(builder._bootstrap_files.keys())
                if loaded:
                    message = f"Bootstrap files reloaded: {', '.join(loaded)}"
                else:
                    message = "No bootstrap files found in agent data directory."
                # A reloaded SOUL.md that is not the canonical SOUL reverts at
                # the next restart; say so rather than imply it stuck (#3779).
                soul_status = await inspect_soul_file(
                    getattr(self.agent, "storage", None),
                    getattr(builder, "agent_data_path", None),
                )
                caveat = soul_status.reload_caveat()
                if caveat:
                    message += f"\n⚠ {caveat}"
                return message
            return "Context builder not available."
        except Exception as e:
            if is_execution_control_error(e):
                raise
            return f"Error reloading context: {e}"

    async def _cmd_revise_soul(self, user_input: str, *, caller=None) -> str:
        """Handle !revise-soul <reason> — make the edited SOUL.md canonical.

        ``caller`` already passed the sovereign gate in ``handle``; the
        service checks it again and records it on the new version.
        """
        reason = user_input.strip()[len("!revise-soul"):].strip()
        if not reason:
            return (
                "Usage: !revise-soul <reason>\n\n"
                "Makes the SOUL.md on disk this agent's canonical SOUL, so the "
                "edit survives restarts. The reason is recorded on the new version."
            )
        service = getattr(self.agent, "bootstrap_service", None)
        if service is None:
            return "❌ Bootstrap service not available."
        try:
            outcome = await service.revise_soul(reason=reason, revised_by=caller)
        except PermissionError as e:
            return f"🚨 Unauthorized: {e}"
        if not (outcome.revised or outcome.unchanged):
            return f"❌ {outcome.message}"
        # Unchanged too: the session may still hold a SOUL.md reloaded since,
        # and a revision stored before a failed session load is retried as
        # unchanged. Either way the session must serve what boot serves.
        builder = getattr(self.agent, "context_builder", None)
        if builder is None or not await builder.load_canonical_soul_resource():
            return (
                f"⚠ {outcome.message}\n"
                "The running session did not load the canonical SOUL; it "
                "takes effect at the next restart."
            )
        return f"✅ {outcome.message}"

    async def _cmd_heartbeat(self, user_input: str) -> str:
        """Handle !heartbeat — trigger a manual heartbeat check."""
        runner = getattr(self.agent, 'heartbeat_runner', None)
        if not runner:
            return "Heartbeat not configured. Add [heartbeat] section to kestrel.toml."
        try:
            result = await runner.run_once()
            if result.status == "ok":
                return f"Heartbeat OK ({result.duration_ms}ms)"
            elif result.status == "alert":
                return f"Heartbeat ALERT ({result.duration_ms}ms):\n{result.message}"
            elif result.status == "skipped":
                return f"Heartbeat skipped: {result.reason}"
            else:
                return f"Heartbeat error: {result.reason or result.message}"
        except Exception as e:
            from kestrel_sovereign.execution_custody import is_execution_control_error
            if is_execution_control_error(e):
                raise
            return f"Heartbeat failed: {e}"
