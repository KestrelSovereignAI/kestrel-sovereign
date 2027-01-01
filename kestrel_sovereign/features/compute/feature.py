"""
Kestrel Compute Feature - Main Feature Class.

Execute bash and Python scripts with constitutional security controls.
Implements the "write-sign-review-execute" pattern for safe code execution.
"""

import asyncio
import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional
from uuid import uuid4

from kestrel_sdk.hooks.base import Hook
from kestrel_sdk.tools.base import ToolCategory
from kestrel_sdk.tools.result import ToolResult
from kestrel_sovereign.features.base import Feature, tool
from kestrel_sovereign.kestrel_config.constants import (
    APPROVAL_TIMEOUT_DEFAULT,
    SUBPROCESS_TIMEOUT_SHORT,
)

from .models import (
    ComputePolicy,
    ComputeScript,
    ExecutionRecord,
    ScriptState,
    calculate_risk_score as calculate_risk_score,  # compatibility re-export
)
from .presenters import (
    present_execution_history,
    present_script_detail,
    present_script_list,
)
from .script_store import ScriptStore
from .script_signer import ScriptSigner, accept_legacy_signatures_from_env
from .script_analyzer import ScriptAnalyzer
from .trash_manager import TrashManager, TrashRetentionError
from .executors import BaseExecutor, UvExecutor, DockerExecutor, LocalExecutor
from .security_hook import ComputeSecurityHook, ComputeDebugHook
from kestrel_sovereign.paths import AGENT_DB_PATH_ENV, runtime_path_env

logger = logging.getLogger(__name__)


class ComputeFeature(Feature):
    """
    Compute Feature - Execute bash and Python scripts with security controls.
    
    The agent writes scripts, signs them, and submits for review.
    Scripts are executed only after security review and user approval.
    All `rm` commands are rewritten to move files to trash.
    
    Key Innovation: The agent cannot execute code directly. It can only:
    1. Write scripts to a staging area
    2. Sign them with the agent's cryptographic identity
    3. Submit them for security review
    4. The SecurityAgent reviews and the user approves
    5. Only then does execution happen via uv or Docker sandbox
    
    This is the computational equivalent of "separation of powers" - 
    the agent that writes the code cannot unilaterally execute it.
    
    CLI Commands:
    - !compute-write <name> <language>: Write a new script
    - !compute-list: List all scripts
    - !compute-show <id>: Show script content and status
    - !compute-run <id>: Submit script for execution
    - !compute-cancel <id>: Cancel pending execution
    - !compute-history: Show execution history
    - !compute-trash: List files in trash
    - !compute-restore <path>: Restore file from trash
    - !compute-empty-trash: Permanently delete old trash
    - !compute-caps: Query available capabilities
    """
    
    def __init__(self, agent):
        super().__init__(agent)
        self.script_store: Optional[ScriptStore] = None
        self.signer: Optional[ScriptSigner] = None
        self.analyzer: Optional[ScriptAnalyzer] = None
        self.policy: Optional[ComputePolicy] = None
        self.executors: Dict[str, Optional[BaseExecutor]] = {}
        self.trash_manager: Optional[TrashManager] = None
    
    @property
    def tool_description(self) -> str:
        return (
            "Execute bash and Python scripts with security controls. "
            "Write scripts, sign them with agent identity, submit for review, "
            "and execute in sandboxed environments (uv or Docker). "
            "All destructive operations (rm) are safely rewritten to use trash."
        )
    
    async def initialize(self):
        """Initialize compute feature components."""
        # Get database path from agent
        # For PostgreSQL mode, storage_path is None - features that need local SQLite
        # should use a fallback path in the agent_data directory
        agent_storage_path = getattr(self.agent, "storage_path", None)
        db_path = agent_storage_path
        agent_data_dir = None
        if not db_path:
            # Fallback to agent_data directory for compute scripts
            agent_data_dir = runtime_path_env(AGENT_DB_PATH_ENV, "./agent_data")
            os.makedirs(agent_data_dir, exist_ok=True)
            db_path = os.path.join(agent_data_dir, "compute_scripts.db")
        current_agent_data_path = (
            str(Path(agent_storage_path).parent)
            if agent_storage_path
            else agent_data_dir
        )

        # Get agent DID for signing
        agent_did = getattr(self.agent, "did", None)

        # Initialize components
        self.script_store = ScriptStore(db_path)
        self.signer = ScriptSigner(
            agent_did,
            db_path,
            accept_legacy_signatures=accept_legacy_signatures_from_env(),
        )
        self.analyzer = ScriptAnalyzer()

        # One policy instance, built first and handed to every consumer: the
        # trash manager, each executor, the run_script gates and the status
        # tools all read this object, so status reports what is enforced.
        self.policy = ComputePolicy.from_env()

        self.trash_manager = TrashManager(
            current_agent_data_path=current_agent_data_path,
            policy=self.policy,
        )

        # Ensure trash directory exists
        self.trash_manager.ensure_trash_dir()

        # Initialize executors. A disallowed executor is never built, so it
        # cannot be selected and capabilities report it unavailable.
        self.executors = {
            "uv": UvExecutor(
                current_agent_data_path=current_agent_data_path,
                policy=self.policy,
            ),
            "docker": (
                DockerExecutor(
                    current_agent_data_path=current_agent_data_path,
                    policy=self.policy,
                )
                if self.policy.allow_docker and self._docker_available()
                else None
            ),
        }

        if self.policy.allow_local:
            self.executors["local"] = LocalExecutor(
                current_agent_data_path=current_agent_data_path,
                policy=self.policy,
            )

        # Track initialization state - async init will complete this
        self._initialized = False
        self._init_lock = asyncio.Lock()

        # Complete async initialization directly
        await self._async_initialize()

        logger.info("ComputeFeature initialized")
    
    def get_hooks(self) -> List[Hook]:
        """Return compute security hooks for auto-registration."""
        hooks: List[Hook] = []
        if hasattr(self, 'script_store') and hasattr(self, 'signer'):
            hooks.append(ComputeSecurityHook(
                script_store=self.script_store,
                signer=self.signer,
                priority=5,
            ))
            if os.environ.get("KESTREL_COMPUTE_DEBUG") == "true":
                hooks.append(ComputeDebugHook())
        return hooks

    async def _async_initialize(self):
        """Async initialization tasks."""
        async with self._init_lock:
            if self._initialized:
                return

            # Initialize script store
            await self.script_store.initialize()

            # NOTE: Hook registration is now handled automatically by the
            # Feature lifecycle via get_hooks(). No manual registration needed.

            self._initialized = True
            logger.info("ComputeFeature async initialization complete")

    @staticmethod
    async def _executor_is_available(executor: Optional[BaseExecutor]) -> bool:
        """Probe one executor off-loop and fail closed if its probe breaks."""
        if executor is None:
            return False
        try:
            return bool(
                await asyncio.to_thread(getattr, executor, "is_available")
            )
        except Exception as error:
            # Availability is a plugin boundary: a missing/broken property must
            # degrade to the same structured unavailable result as a negative
            # probe instead of escaping run_script as an implementation error.
            logger.warning(
                "%s availability probe failed: %s",
                type(executor).__name__,
                error,
                exc_info=True,
            )
            return False

    async def _executor_availability(
        self,
        known_statuses: Optional[Dict[str, bool]] = None,
    ) -> Dict[str, bool]:
        """Take one non-blocking availability snapshot for all executors.

        Executor availability is a synchronous interface. Docker's probe can
        wait several seconds for ``docker info``, so every probe belongs on a
        worker thread rather than the shared agent event loop. Callers may
        supply statuses they already probed so no executor is checked twice.
        """
        statuses = dict(known_statuses or {})
        items = tuple(
            (name, executor)
            for name, executor in self.executors.items()
            if name not in statuses
        )
        probed = await asyncio.gather(
            *(self._executor_is_available(executor) for _, executor in items)
        )
        statuses.update(
            {name: status for (name, _), status in zip(items, probed)}
        )
        return {name: statuses[name] for name in self.executors}
    
    async def _ensure_initialized(self):
        """Ensure async initialization is complete before operations."""
        if not self._initialized:
            await self._async_initialize()
    
    def _docker_available(self) -> bool:
        """Check if Docker is available."""
        import shutil
        if not shutil.which("docker"):
            return False
        try:
            import subprocess
            result = subprocess.run(
                ["docker", "info"],
                capture_output=True,
                timeout=SUBPROCESS_TIMEOUT_SHORT,
            )
            return result.returncode == 0
        except subprocess.TimeoutExpired:
            return False
        except (subprocess.SubprocessError, FileNotFoundError, OSError):
            return False
    
    async def shutdown(self):
        """Clean up resources."""
        # Clean up executors
        for executor in self.executors.values():
            if executor:
                await executor.cleanup()
    
    # =========================================================================
    # Script Management Tools
    # =========================================================================
    
    @tool(
        name="write_script",
        description=(
            "Write a new script for later execution. The script is NOT executed "
            "immediately - it will be signed, reviewed, and requires user "
            "approval. language is one of: 'bash', 'python' (case-insensitive)."
        ),
        category=ToolCategory.SYSTEM,
        command_prefix="!compute-write",
    )
    async def write_script(
        self,
        name: str,
        language: str,
        content: str,
        purpose: str,
        requirements: str = "",
    ) -> ToolResult:
        """
        Write a new script to the staging area.

        The script is NOT executed immediately. It will be:
        1. Stored in the script store
        2. Signed with the agent's DID
        3. Queued for security review
        4. Presented to user for approval

        Args:
            name: Human-readable name for the script
            language: "bash" or "python"
            content: The script content
            purpose: Why this script is needed
            requirements: Python packages needed (comma-separated, python only)
        """
        await self._ensure_initialized()

        # Normalize so case/whitespace variants ("Python", " BASH ") resolve.
        # Guard non-string input (e.g. null) so malformed tool args fall
        # through to the controlled unsupported-language error below instead
        # of raising AttributeError on .strip() (codex P2).
        if isinstance(language, str):
            language = language.strip().lower()
        if language not in ("bash", "python"):
            return ToolResult.failed(
                f"Error: Unsupported language '{language}'. Use 'bash' or 'python'.",
                data={"name": name, "language": language},
            )

        reqs = []
        if requirements and language == "python":
            reqs = [r.strip() for r in requirements.split(",") if r.strip()]

        script = ComputeScript(
            id=str(uuid4()),
            name=name,
            language=language,
            content=content,
            purpose=purpose,
            state=ScriptState.DRAFT,
            requirements=reqs,
            created_at=datetime.now(),
            updated_at=datetime.now(),
        )

        await self.script_store.save(script)

        # Sign with agent DID. Sign-or-fail: if keys are unavailable the
        # script stays in DRAFT and is reported back to the caller.
        from .script_signer import ScriptSigningKeysUnavailable
        try:
            await self.signer.sign_and_update(script)
        except ScriptSigningKeysUnavailable as e:
            logger.error(f"Cannot sign script {script.id[:8]}…: {e}")
            msg = (
                f"❌ Script '{name}' saved as DRAFT but could not be signed.\n"
                f"   ID: {script.id[:8]}\n"
                f"   Reason: agent secp256k1 signing keys are not available. "
                f"Cannot produce an unforgeable signature; refusing to mark "
                f"as SIGNED."
            )
            return ToolResult.failed(
                msg,
                data={
                    "name": name,
                    "script_id": script.id,
                    "state": ScriptState.DRAFT.value,
                    "signed": False,
                },
            )
        script.state = ScriptState.SIGNED
        await self.script_store.update(script)

        analysis = self.analyzer.analyze(script)

        response = (
            f"✅ Script '{name}' created (ID: {script.id[:8]})\n"
            f"   Language: {language}\n"
            f"   Status: SIGNED (awaiting security review)\n"
        )

        if analysis.has_critical:
            response += "   ⚠️  CRITICAL issues found - will be blocked\n"
        elif analysis.has_rewritable:
            response += "   ℹ️  Destructive operations will be safely rewritten\n"

        if analysis.findings:
            response += (
                f"   Security findings: {len(analysis.findings)} "
                f"(risk: {analysis.risk_score}/100)\n"
            )

        if reqs:
            response += f"   Requirements: {', '.join(reqs)}\n"

        response += (
            f"\n   Use `!compute-run {script.id[:8]}` to submit for execution."
        )

        data = {
            "name": name,
            "script_id": script.id,
            "language": language,
            "state": ScriptState.SIGNED.value,
            "signed": True,
            "risk_score": analysis.risk_score,
            "findings_count": len(analysis.findings),
            "has_critical": analysis.has_critical,
            "has_rewritable": analysis.has_rewritable,
            "requirements": reqs,
        }

        # Honesty: a script with CRITICAL findings will be blocked at
        # run_script time. The write succeeded but the practical effect
        # is "this can never run as-written". PARTIAL forces the agent
        # to speak that the script will be rejected on execution
        # rather than just narrate "created successfully".
        if analysis.has_critical:
            return ToolResult.partial(
                confirmation=response,
                error=(
                    f"script {script.id[:8]} contains CRITICAL findings; "
                    "run_script will auto-reject it. The write/sign step "
                    "succeeded but the script is not executable as written."
                ),
                data=data,
            )

        return ToolResult.ok(confirmation=response, data=data)
    
    @tool(
        name="run_script",
        description=(
            "Submit a script for execution (requires security review and user "
            "approval). executor is one of: 'uv', 'docker', 'local' "
            "(case-insensitive). 'uv' requires Kestrel to run inside a Python "
            "venv or virtualenv, 'docker' requires a running Docker daemon, and "
            "'local' requires KESTREL_ALLOW_LOCAL_COMPUTE; any may be unavailable "
            "on this host. Call get_compute_capabilities to discover the live "
            "set of available executors."
        ),
        category=ToolCategory.SYSTEM,
        command_prefix="!compute-run",
    )
    async def run_script(
        self,
        script_id: str,
        executor: str = "uv",
        timeout: int = 300,
    ) -> ToolResult:
        """
        Submit a script for execution.

        This triggers the security review and approval flow:
        1. Security hook analyzes the script
        2. If risky patterns found, auto-reject or require approval
        3. User is notified via approval queue
        4. On approval, script executes in sandbox

        Args:
            script_id: ID of the script to run (full or prefix)
            executor: Execution environment ("uv", "docker", or "local",
                case-insensitive). 'uv' requires Kestrel to run inside a Python
                venv/virtualenv; 'docker' and 'local' require a Docker daemon and
                KESTREL_ALLOW_LOCAL_COMPUTE, respectively. Call
                get_compute_capabilities to discover the live set.
            timeout: Maximum execution time in seconds

        Returns:
            Execution result or status message
        """
        # Ensure async initialization is complete
        await self._ensure_initialized()

        # Normalize executor so case/whitespace variants ("UV", " Docker ")
        # resolve to the canonical executor key. Guard non-string input so a
        # malformed value falls through to the "not available" error path
        # instead of raising AttributeError on .strip() (codex P2).
        if isinstance(executor, str):
            executor = executor.strip().lower()

        # Find script
        script = await self.script_store.find_by_id_prefix(script_id)
        if not script:
            return ToolResult.failed(
                f"Error: Script not found with ID starting with '{script_id}'",
                data={"script_id": script_id},
            )

        # Defense-in-depth: re-verify the signature here, independent of the
        # security-hook chain. Wave 0B (#914) — script.state alone is not
        # sufficient; a host that bypasses or misregisters the hook chain
        # would otherwise trust a forgeable legacy 'hmac:' tag.
        #
        # Gate on state, not on a truthy signature (#925 / F127). A manually
        # corrupted DB row with state=SIGNED and signature=None/"" would
        # otherwise skip verify entirely and fall through to the state
        # check that accepts SIGNED. ``signer.verify()`` already rejects
        # null/empty signatures internally; we just have to actually call it.
        # Cover EVERY state that can reach execution (SIGNED, APPROVED,
        # PENDING_REVIEW) so nothing runs without a valid signature.
        if self.signer is not None and script.state in (
            ScriptState.SIGNED, ScriptState.APPROVED, ScriptState.PENDING_REVIEW,
        ):
            is_valid = await self.signer.verify(script)
            if not is_valid:
                script.state = ScriptState.REJECTED
                script.review_notes = (
                    "Invalid signature on execution attempt — "
                    "possible tampering, legacy 'hmac:' tag, or missing signature."
                )
                await self.script_store.update(script)
                return ToolResult.failed(
                    f"Error: Script '{script.name}' has an invalid signature. "
                    f"Re-create or re-sign with current ECDSA keys before retrying.",
                    data={"script_id": script.id, "state": script.state.value},
                )

        # Check state
        if script.state == ScriptState.REJECTED:
            return ToolResult.failed(
                f"Error: Script '{script.name}' was rejected.\n"
                f"Reason: {script.review_notes}\n"
                f"Please create a new script without the blocked patterns.",
                data={"script_id": script.id, "state": script.state.value},
            )

        if script.state not in (ScriptState.SIGNED, ScriptState.APPROVED, ScriptState.PENDING_REVIEW):
            return ToolResult.failed(
                f"Error: Script is in state '{script.state.value}', cannot execute",
                data={"script_id": script.id, "state": script.state.value},
            )

        # Check executor availability
        exec_obj = self.executors.get(executor)
        executor_available = await self._executor_is_available(exec_obj)
        if not executor_available:
            known_statuses = (
                {executor: False} if executor in self.executors else None
            )
            executor_status = await self._executor_availability(known_statuses)
            available = [
                name
                for name, is_available in executor_status.items()
                if is_available
            ]
            return ToolResult.failed(
                f"Error: Executor '{executor}' not available. Available: {available}",
                data={"executor": executor, "available": available},
            )

        # Check language support
        if not exec_obj.supports_language(script.language):
            return ToolResult.failed(
                f"Error: Executor '{executor}' does not support {script.language}",
                data={"executor": executor, "language": script.language},
            )

        # Validate timeout
        if timeout > self.policy.max_timeout_seconds:
            return ToolResult.failed(
                f"Error: Timeout {timeout}s exceeds maximum {self.policy.max_timeout_seconds}s",
                data={"timeout": timeout, "max": self.policy.max_timeout_seconds},
            )
        
        script.timeout_seconds = timeout
        
        # If script hasn't been analyzed yet, analyze it
        if not script.security_findings:
            result = self.analyzer.analyze(script)
            script.security_findings = result.findings
            script.risk_score = result.risk_score
            
            if result.has_critical:
                script.state = ScriptState.REJECTED
                critical = next(f for f in result.findings if f.severity == "critical")
                script.review_notes = f"Auto-rejected: {critical.description}"
                await self.script_store.update(script)
                return ToolResult.failed(
                    f"⛔ Script blocked: {critical.description}\n"
                    f"This pattern is not allowed for security reasons.",
                    data={
                        "script_id": script.id,
                        "state": ScriptState.REJECTED.value,
                        "auto_rejected": True,
                        "critical_finding": critical.description,
                    },
                )
        
        # Request user approval unless the policy auto-approves this script.
        # The policy decides only whether to ask; the approval queue asks.
        if not self._demo_server_skips_approval() and self.policy.requires_approval(
            script.risk_score, script.security_findings
        ):
            # Need user approval - check if SecurityFeature has an approval queue
            security_feature = getattr(self.agent, 'features', {}).get('SecurityFeature')
            if security_feature and hasattr(security_feature, 'approval_queue') and security_feature.approval_queue:
                script.state = ScriptState.PENDING_REVIEW
                await self.script_store.update(script)
                
                # Request approval via the queue
                approved, scope = await security_feature.approval_queue.request_approval(
                    feature_name="ComputeFeature",
                    tool_name="run_script",
                    tool_args={
                        "script_id": script.id,
                        "script_name": script.name,
                        "language": script.language,
                        "risk_score": script.risk_score,
                        "findings_count": len(script.security_findings),
                        "executor": executor,
                        "purpose": script.purpose,
                    },
                    timeout=APPROVAL_TIMEOUT_DEFAULT,  # 5 minutes
                )
                
                if not approved:
                    # Branch on the denial provenance: only an explicit human
                    # deny is a user denial. A policy block, a headless
                    # ``no_approver`` short-circuit (#2029), a timeout, or a
                    # torn-down task must NOT be reported as "denied by user"
                    # (#1542). classify_denial is the shared source of truth so
                    # this consumer can't drift from SecurityHook.
                    from kestrel_sovereign.features.security.approval_queue import (
                        classify_denial,
                    )

                    denial = classify_denial(scope)
                    # Only a refusal somebody decided records REJECTED: a
                    # request nobody answered, one withdrawn because its
                    # turn was stopped, or one cancelled leaves the script
                    # PENDING_REVIEW, to be asked about again (#4821).
                    # REJECTED is not final on the hook path today:
                    # ComputeSecurityHook resets it on the next run (#4845).
                    if not denial.undecided:
                        script.state = ScriptState.REJECTED
                    if denial.is_user_denial:
                        script.review_notes = f"User denied execution (scope: {scope})"
                        message = f"❌ Script execution denied by user ({scope})"
                    else:
                        script.review_notes = (
                            f"Execution not approved: {denial.description} "
                            f"(scope: {scope})"
                        )
                        message = (
                            f"❌ Script execution not approved — "
                            f"{denial.description} ({scope})"
                        )
                    await self.script_store.update(script)
                    return ToolResult.failed(
                        message,
                        data={
                            "script_id": script.id,
                            "state": script.state.value,
                            "denied_by_user": denial.is_user_denial,
                            "denial_reason": denial.reason,
                            "scope": scope,
                        },
                    )
                
                script.state = ScriptState.APPROVED
                script.review_notes = f"User approved with scope: {scope}"
                await self.script_store.update(script)
            else:
                # Fail closed: approval is required (risk >= threshold, not a
                # demo server) but there is no reachable approval queue to ask
                # through. Do NOT fall through to execution — reject.
                script.state = ScriptState.REJECTED
                script.review_notes = (
                    "Approval required but no approval queue is available "
                    "(SecurityFeature not loaded)"
                )
                await self.script_store.update(script)
                return ToolResult.failed(
                    "Script execution blocked: approval required but no "
                    "approval queue is available (SecurityFeature not loaded)",
                    data={
                        "script_id": script.id,
                        "state": ScriptState.REJECTED.value,
                        "approval_required": True,
                        "approval_queue_available": False,
                    },
                )
        else:
            # Auto-approved due to low risk
            script.state = ScriptState.APPROVED
            script.review_notes = f"Auto-approved (risk {script.risk_score} < threshold {self.policy.auto_approve_below_risk})"
            await self.script_store.update(script)
        
        script.state = ScriptState.QUEUED
        await self.script_store.update(script)
        
        # Execute
        try:
            record = await self._execute_script(script, executor)
            
            # Update script state
            script.state = ScriptState.COMPLETED if record.succeeded else ScriptState.FAILED
            script.execution_id = record.id
            await self.script_store.update(script)
            
            # Save execution record
            await self.script_store.save_execution(record)
            
            # Format response
            status = "✅" if record.succeeded else "❌"
            response = (
                f"{status} Script '{script.name}' {script.state.value}\n"
                f"   Exit code: {record.exit_code}\n"
                f"   Duration: {record.duration_seconds:.2f}s\n"
                f"   Executor: {executor}\n"
            )
            
            if record.stdout:
                response += f"\n📤 Output:\n{record.stdout[:2000]}"
                if len(record.stdout) > 2000:
                    response += "\n... [truncated]"

            if record.stderr:
                response += f"\n📥 Stderr:\n{record.stderr[:1000]}"
                if len(record.stderr) > 1000:
                    response += "\n... [truncated]"

            data = {
                "script_id": script.id,
                "state": script.state.value,
                "exit_code": record.exit_code,
                "duration_seconds": record.duration_seconds,
                "executor": executor,
                "succeeded": record.succeeded,
                "stdout_truncated": (record.stdout[:2000] if record.stdout else ""),
                "stderr_truncated": (record.stderr[:1000] if record.stderr else ""),
            }

            # Honesty: a non-zero exit is a real failure of the
            # script, not the orchestration. The script ran but the
            # command failed — agent must speak that the script's
            # work didn't succeed rather than narrate "executed" off
            # an exit_code != 0.
            if not record.succeeded:
                return ToolResult.partial(
                    confirmation=response,
                    error=(
                        f"script {script.id[:8]} executed but exited with "
                        f"code {record.exit_code} (executor={executor}); "
                        "the work it was supposed to do did not succeed."
                    ),
                    data=data,
                )
            return ToolResult.ok(confirmation=response, data=data)

        except (OSError, ValueError, TypeError) as e:
            script.state = ScriptState.FAILED
            await self.script_store.update(script)
            return ToolResult.failed(
                f"❌ Execution failed: {str(e)}",
                data={"script_id": script.id, "state": ScriptState.FAILED.value},
            )
        except Exception as e:
            script.state = ScriptState.FAILED
            await self.script_store.update(script)
            logger.error(f"Unexpected execution failure: {e}", exc_info=True)
            return ToolResult.failed(
                f"❌ Execution failed: {str(e)}",
                data={"script_id": script.id, "state": ScriptState.FAILED.value},
            )
    
    @staticmethod
    def _demo_server_skips_approval() -> bool:
        """Whether this is a demo server, where run_script never asks.

        Demo servers (KESTREL_DEMO_SERVER=1) skip the approval queue entirely:
        Playwright can't click through it, and the demo agent runs in an
        isolated DB so the broader-grants are scoped correctly. Without this
        the modal still pops here even though SecurityFeature defaults to
        ALLOW for demo servers — ComputeFeature reaches into the queue
        directly rather than going through SecurityHook.get_permission().
        """
        return os.environ.get("KESTREL_DEMO_SERVER", "").lower() in (
            "1", "true", "yes",
        )

    async def _execute_script(
        self,
        script: ComputeScript,
        executor_name: str,
    ) -> ExecutionRecord:
        """Execute a script with the specified executor."""
        executor = self.executors[executor_name]
        
        script.state = ScriptState.RUNNING
        await self.script_store.update(script)
        
        record = await executor.execute(script)
        return record
    
    @tool(
        name="list_scripts",
        description=(
            "List all scripts or filter by state. state is one of: 'draft', "
            "'signed', 'pending_review', 'approved', 'rejected', 'queued', "
            "'running', 'completed', 'failed' (case-insensitive), or empty for "
            "all scripts."
        ),
        category=ToolCategory.SYSTEM,
        command_prefix="!compute-list",
    )
    async def list_scripts(
        self,
        state: str = "",
        limit: int = 20,
    ) -> ToolResult:
        """
        List scripts in the store.

        Args:
            state: Filter by state (draft, signed, pending_review, approved,
                rejected, queued, running, completed, failed). Case-insensitive;
                empty lists all scripts.
            limit: Maximum number of results
        """
        if state:
            try:
                # Normalize only strings; a non-string filter falls through to
                # the controlled invalid-state error rather than raising
                # AttributeError on .strip() (codex P3).
                normalized = state.strip().lower() if isinstance(state, str) else state
                script_state = ScriptState(normalized)
                scripts = await self.script_store.list_by_state(script_state, limit)
            except (ValueError, TypeError):
                return ToolResult.failed(
                    f"Error: Invalid state '{state}'. Valid states: {[s.value for s in ScriptState]}",
                    data={"state": state},
                )
        else:
            scripts = await self.script_store.list_recent(limit)

        return present_script_list(scripts)
    
    @tool(
        name="show_script",
        description="Show detailed information about a script",
        category=ToolCategory.SYSTEM,
        command_prefix="!compute-show",
    )
    async def show_script(self, script_id: str) -> ToolResult:
        """
        Show script details including content and security analysis.

        Args:
            script_id: Script ID (full or prefix)
        """
        script = await self.script_store.find_by_id_prefix(script_id)
        if not script:
            return ToolResult.failed(
                f"Error: Script not found with ID starting with '{script_id}'",
                data={"script_id": script_id},
            )
        
        return present_script_detail(script)
    
    @tool(
        name="execution_history",
        description="Show script execution history",
        category=ToolCategory.SYSTEM,
        command_prefix="!compute-history",
    )
    async def execution_history(
        self,
        script_id: str = "",
        limit: int = 10,
    ) -> ToolResult:
        """
        Show execution history.

        Args:
            script_id: Optional script ID to filter by
            limit: Maximum number of results
        """
        if script_id:
            script = await self.script_store.find_by_id_prefix(script_id)
            if not script:
                return ToolResult.failed(
                    f"Error: Script not found with ID starting with '{script_id}'",
                    data={"script_id": script_id},
                )
            executions = await self.script_store.get_executions_for_script(script.id, limit)
        else:
            executions = await self.script_store.list_recent_executions(limit)

        return present_execution_history(executions)
    
    # =========================================================================
    # Trash Management Tools
    # =========================================================================
    
    @tool(
        name="list_trash",
        description="List files in the trash folder",
        category=ToolCategory.SYSTEM,
        command_prefix="!compute-trash",
    )
    async def list_trash(self, days: int = 7) -> ToolResult:
        """
        List recent trash items.

        Args:
            days: Show items from last N days (default: 7)
        """
        items = self.trash_manager.list_items(days=days, limit=50)

        if not items:
            return ToolResult.ok(
                confirmation=f"🗑️ Trash is empty (last {days} days)",
                data={"items": [], "count": 0, "days": days},
            )

        stats = self.trash_manager.get_stats()

        lines = [
            f"🗑️ Trash ({stats['item_count']} items, {self.trash_manager.format_size(stats['total_size_bytes'])})\n"
        ]

        for item in items[:20]:
            icon = "📁" if item.is_dir else "📄"
            age = (datetime.now() - item.deleted_at).days
            size = self.trash_manager.format_size(item.size_bytes)
            lines.append(
                f"  {icon} {item.name[:30]:<30} | {size:>10} | {age}d ago"
            )
            lines.append(f"      Path: {item.path}")

        if len(items) > 20:
            lines.append(f"\n  ... and {len(items) - 20} more items")

        return ToolResult.ok(
            confirmation="\n".join(lines),
            data={
                "count": len(items),
                "days": days,
                "stats": stats,
            },
        )
    
    @tool(
        name="restore_from_trash",
        description="Restore a file from trash to a destination",
        category=ToolCategory.SYSTEM,
        command_prefix="!compute-restore",
    )
    async def restore_from_trash(
        self,
        trash_path: str,
        destination: str = "",
    ) -> ToolResult:
        """
        Restore a file from trash.

        Args:
            trash_path: Path to the item in trash
            destination: Where to restore (default: current directory)
        """
        try:
            restored_path = self.trash_manager.restore(
                Path(trash_path),
                destination or None,
            )
        except FileNotFoundError:
            return ToolResult.failed(
                f"Error: Trash item not found: {trash_path}",
                data={"trash_path": trash_path},
            )
        except FileExistsError as e:
            return ToolResult.failed(
                f"Error: {e}",
                data={"trash_path": trash_path, "destination": destination},
            )
        except (PermissionError, OSError) as e:
            return ToolResult.failed(
                f"Error restoring file: {e}",
                data={"trash_path": trash_path},
            )
        except Exception as e:
            logger.error(f"Unexpected error restoring file: {e}", exc_info=True)
            return ToolResult.failed(
                f"Error restoring file: {e}",
                data={"trash_path": trash_path},
            )

        return ToolResult.ok(
            confirmation=f"✅ Restored to: {restored_path}",
            data={"trash_path": trash_path, "restored_path": str(restored_path)},
        )
    
    @tool(
        name="empty_trash",
        description="Permanently delete old trash items (requires approval)",
        category=ToolCategory.SYSTEM,
        command_prefix="!compute-empty-trash",
    )
    async def empty_trash(
        self,
        older_than_days: int = 30,
        dry_run: bool = True,
    ) -> ToolResult:
        """
        Permanently delete old trash items.

        This is the ONLY way to truly delete files, and it:
        1. Only deletes items older than specified days
        2. Requires explicit user approval
        3. Logs all deletions to audit trail

        Args:
            older_than_days: Delete items older than this (default: 30)
            dry_run: If True, only count what would be deleted
        """
        try:
            count = self.trash_manager.empty(
                older_than_days=older_than_days, dry_run=dry_run
            )
        except TrashRetentionError as error:
            return ToolResult.failed(
                f"❌ {error}",
                data={
                    "dry_run": dry_run,
                    "older_than_days": older_than_days,
                    "retention_days": error.retention_days,
                    "applied": False,
                },
            )

        if dry_run:
            body = (
                f"🗑️ Dry run: Would delete {count} items older than {older_than_days} days.\n"
                f"   Run with dry_run=false to actually delete."
            )
            # Honesty: dry-run mode (the default) didn't actually
            # delete anything. PARTIAL forces the agent to speak the
            # caveat — narrating "deleted N items" off a dry run
            # would be a lie. Same pattern as model.cleanup_models
            # (PR #1098) and strategic_memory.backlog_hygiene (#1104).
            return ToolResult.partial(
                confirmation=body,
                error=(
                    f"dry_run=True: {count} items were counted but NOT "
                    "deleted. Re-run with dry_run=False to apply."
                ),
                data={
                    "dry_run": True,
                    "count": count,
                    "older_than_days": older_than_days,
                    "applied": False,
                },
            )

        return ToolResult.ok(
            confirmation=f"🗑️ Permanently deleted {count} items older than {older_than_days} days.",
            data={
                "dry_run": False,
                "count": count,
                "older_than_days": older_than_days,
                "applied": True,
            },
        )
    
    # =========================================================================
    # Introspection Tools
    # =========================================================================
    
    @tool(
        name="get_compute_capabilities",
        description="Query what compute capabilities are available",
        category=ToolCategory.SYSTEM,
        command_prefix="!compute-caps",
    )
    async def get_compute_capabilities(self) -> ToolResult:
        """
        Returns current compute environment so agent can adapt behavior.
        """
        executor_status = await self._executor_availability()

        data = {
            "version": "1.0",
            "executors": executor_status,
            "policy": self.policy.to_dict() if self.policy else {},
            "trash": {
                "enabled": self.policy.trash_enabled if self.policy else True,
                "location": str(self.trash_manager.trash_dir) if self.trash_manager else None,
            },
            "supported_languages": ["bash", "python"],
        }
        available = [name for name, ok in executor_status.items() if ok]
        return ToolResult.ok(
            confirmation=(
                f"compute capabilities (v{data['version']}); "
                f"available executors: {', '.join(available) if available else '(none)'}"
            ),
            data=data,
        )
    
    @tool(
        name="get_compute_policy",
        description="Query the current security policy for compute",
        category=ToolCategory.SYSTEM,
    )
    async def get_compute_policy(self) -> ToolResult:
        """
        Returns security policy so agent can explain constraints to user.
        """
        if not self.policy:
            return ToolResult.failed("Policy not initialized")

        explanation = {
            "auto_approve_below_risk": (
                "Scripts with risk score below this are auto-approved. "
                f"Current: {self.policy.auto_approve_below_risk} (0 = always ask)"
            ),
            "require_approval_for_network": (
                "Scripts whose analysis finds network access (sockets, "
                "HTTP, downloads) always ask, whatever their risk score."
                if self.policy.require_approval_for_network
                else "Network access counts only toward the risk score."
            ),
            "max_timeout": f"Maximum script execution time: {self.policy.max_timeout_seconds}s",
            "default_timeout": (
                "run_script's timeout defaults to "
                f"{self.policy.default_timeout_seconds}s; this is fixed."
            ),
            "trash": (
                "All rm/delete operations are rewritten to move to trash. "
                f"Retention: {self.policy.trash_retention_days} days "
                "(empty_trash cannot delete younger items)"
            ),
            "deletable_prefixes": (
                "Deletion is real, not a move to trash, only inside the "
                "executor's own workspace, this agent's data, and temp "
                "directories named by these prefixes: "
                f"{', '.join(self.policy.deletable_prefixes) or '(none)'}"
            ),
            "executors": {
                "uv": "Python scripts via project-free ephemeral uv environments",
                "docker": f"Sandboxed containers ({'enabled' if self.policy.allow_docker else 'disabled'})",
                "local": f"Direct execution ({'ENABLED - dangerous!' if self.policy.allow_local else 'disabled'})",
            },
        }
        if self._demo_server_skips_approval():
            explanation["demo_server"] = (
                "KESTREL_DEMO_SERVER is set: run_script never asks for "
                "approval, whatever the approval settings above say."
            )
        data = {"policy": self.policy.to_dict(), "explanation": explanation}
        return ToolResult.ok(
            confirmation=(
                f"compute policy: auto_approve_below_risk="
                f"{self.policy.auto_approve_below_risk}, "
                f"max_timeout={self.policy.max_timeout_seconds}s"
            ),
            data=data,
        )
