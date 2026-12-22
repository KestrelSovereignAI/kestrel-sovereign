"""Isolated, single-writer Core mobile runtime and the canonical owner fence."""

from __future__ import annotations

import asyncio
import json
import os
import ssl
import stat
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Literal
from uuid import UUID, uuid4

from kestrel_sdk.hooks.base import HookEvent
from kestrel_sdk.security.aead import AEADCipher
from kestrel_sdk.security.encryption import get_agent_key
from pydantic import BaseModel, ConfigDict, Field, SecretStr, model_validator

from kestrel_sovereign.agent.orchestrator_engine import LLMCallWatchdog
from kestrel_sovereign.execution_custody import ExecutionAuthorityError
from kestrel_sovereign.hold import require_turn_start_allowed
from kestrel_sovereign.llm.invocation_context import LLMInvocationContext
from kestrel_sovereign.private_storage import exclusive_private_file_lock
from kestrel_sovereign.security.input_guardrails import append_security_addendum
from kestrel_sovereign.storage.db.interface import DatabaseError
from kestrel_sovereign.storage.db.sqlite import SQLiteBackend
from kestrel_sovereign.storage.turn_provenance import turn_opener_metadata

from .mobile_browser import MobileBrowser
from .mobile_credentials import MobileCredentialPolicy, MobileCredentialStore
from .mobile_scope import (
    MobileContinuationScope,
    MobileConversationOperation,
    MobileConversationPermission,
    MobileSubject,
)
from .mobile_session_store import MobileAuthorityUnavailable, MobileSessionStore, MobileSessionUnavailable
from .shared_account_policy import (
    BrowserAccountAdmission,
    BrowserAccountTier,
    SharedAccountPolicy,
)


class _Session(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    id: UUID
    subject: str = Field(min_length=1, max_length=255)
    read: bool = True
    send: bool = False

    @model_validator(mode="after")
    def _continue_requires_history(self):
        if self.send and not self.read:
            raise ValueError("Continuation includes access to conversation history")
        return self


class CoreMobileSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)
    installation_id: UUID
    origin: str
    client_id: str
    redirect_uri: str
    provider_issuer: str
    metadata_url: str
    provider_client: str
    provider_secret: SecretStr
    provider_ca: Path | None = None
    accounts: dict[str, BrowserAccountTier] = Field(min_length=1, max_length=64)
    sessions: tuple[_Session, ...] = Field(default=(), max_length=256)


@dataclass(frozen=True)
class CoreMobileRuntime:
    settings: CoreMobileSettings
    agent: object
    backend: SQLiteBackend
    sessions: MobileSessionStore
    credentials: MobileCredentialStore
    browser: MobileBrowser
    accounts: SharedAccountPolicy
    work: dict[str, asyncio.Task]
    lane: asyncio.Lock
    owner_index: dict[UUID, BrowserAccountTier]
    assert_custody: Callable[[], None]

    def require_owner(self) -> None:
        self.assert_custody()

    async def permissions(self, subject: MobileSubject, operations: frozenset[MobileConversationOperation]
                          ) -> frozenset[MobileConversationPermission]:
        self.require_owner()
        async with self.sessions._transaction():
            if await self.accounts._resolve(subject) is None:
                return frozenset()
            result = set()
            for entry in self.settings.sessions:
                if entry.subject != subject.subject:
                    continue
                for op, enabled in ((MobileConversationOperation.READ, entry.read),
                                    (MobileConversationOperation.CONTINUE, entry.send)):
                    if enabled and op in operations:
                        permission = MobileConversationPermission(self.agent.agent_id, op, entry.id)
                        if self.owner_index[entry.id] is BrowserAccountTier.OWNER:
                            try:
                                await self.sessions.require_existing_canonical(permission)
                            except MobileSessionUnavailable:
                                continue
                        result.add(permission)
            return frozenset(result)

    async def _check(self, scope: MobileContinuationScope) -> BrowserAccountAdmission:
        self.require_owner()
        if scope.credential_expires_at is None:
            raise MobileSessionUnavailable("Mobile session unavailable")
        subject, p = scope.subject, scope.permission
        admission = await self.accounts._resolve(subject)
        if (admission is None or admission.tier is not self.owner_index.get(p.session_id)
                or admission.generation != scope.account_generation
                or p.agent_id != self.agent.agent_id):
            raise MobileSessionUnavailable("Mobile session unavailable")
        await self.sessions._check(scope.grant_id, scope.grant_generation, subject, p, scope)
        if admission.tier is BrowserAccountTier.OWNER:
            await self.sessions.require_existing_canonical(p)
            if (not self.agent.storage._policy.allow_persistent_write
                    or self.agent.storage._policy.use_session_storage):
                raise MobileSessionUnavailable("Mobile session unavailable")
        return admission

    async def check(self, scope: MobileContinuationScope) -> BrowserAccountAdmission:
        async with self.sessions._transaction():
            return await self._check(scope)

    async def scoped_read(self, scope: MobileContinuationScope):
        await self.check(scope)
        if self.owner_index[scope.permission.session_id] is BrowserAccountTier.OWNER:
            return await self.owner_history(scope)
        return [{"id": row.sequence, "role": row.role, "content": row.text}
                for row in await self.sessions.read(scope, max_messages=20)]

    async def web_invitation_history(self, account: BrowserAccountAdmission, permission: MobileConversationPermission):
        async with self.sessions._transaction():
            self.require_owner()
            if (account.tier is not BrowserAccountTier.INVITED or
                    await self.accounts._resolve(account.subject) != account or
                    permission.operation is not MobileConversationOperation.READ or
                    self.owner_index.get(permission.session_id) is not BrowserAccountTier.INVITED or
                    self.agent.agent_id != permission.agent_id):
                raise MobileSessionUnavailable("Mobile session unavailable")
            policy = await self.sessions._session((permission.agent_id, str(permission.session_id)))
            if self.sessions._policy_revision(policy, account.subject, permission.operation) is None:
                raise MobileSessionUnavailable("Mobile session unavailable")
            binding = MobileContinuationScope("", 0, policy[2], account.subject, permission)
            rows = await self.sessions._read_partition(binding, max_messages=20)
            return [{"id": row.sequence, "role": row.role, "content": row.text} for row in rows]

    async def load_context(self, scope: MobileContinuationScope) -> list[dict[str, str]]:
        """Use only the exact live canonical rows, without alias expansion."""
        async with self.sessions._transaction():
            if (await self._check(scope)).tier is not BrowserAccountTier.OWNER:
                raise MobileSessionUnavailable("Mobile session unavailable")
            rows = await self.backend.fetch_all("""SELECT role, content, metadata FROM conversation_history
                WHERE agent_id = ? AND session_id = ? AND deleted_at IS NULL AND archived_at IS NULL
                AND role IN ('user', 'assistant') ORDER BY id DESC LIMIT 20""",
                (scope.permission.agent_id, str(scope.permission.session_id)))
            conversation = self.agent._raw_storage.conversation
            result = []
            for role, content, metadata in reversed(rows):
                meta = json.loads(metadata or "{}")
                if meta.get("excluded_from_context"):
                    continue
                text, _ = conversation._decrypt_with_fallback(content, meta)
                if not isinstance(text, str):
                    raise MobileSessionUnavailable("Mobile session unavailable")
                result.append({"role": role, "content": text})
            return result

    async def canonical_write(self, scope: MobileContinuationScope, *,
                              role: Literal["user", "assistant"], text: str) -> tuple[int, str]:
        """Use the Core writer, with the authorization check in its transaction."""
        if role not in ("user", "assistant") or scope.permission.operation is not MobileConversationOperation.CONTINUE:
            raise MobileSessionUnavailable("Mobile session unavailable")
        async with self.sessions._transaction():
            if (await self._check(scope)).tier is not BrowserAccountTier.OWNER:
                raise MobileSessionUnavailable("Mobile session unavailable")
            storage = self.agent.storage
            conversation = self.agent._raw_storage.conversation
            metadata = turn_opener_metadata(None) if role == "user" else {}
            metadata["privacy_mode"] = storage.privacy_mode.value
            visible = storage._anonymize_if_required(text)
            prepared = await conversation._prepare_conversation_write(role, visible,
                metadata, str(scope.permission.session_id), None, None, None, embed=False, index=False)
            return await conversation._persist_prepared_conversation(prepared), visible

    async def owner_history(self, scope: MobileContinuationScope) -> list[dict]:
        if (await self.check(scope)).tier is not BrowserAccountTier.OWNER:
            raise MobileSessionUnavailable("Mobile session unavailable")
        rows = await self.agent.storage.get_conversation_history(limit=20,
            session_id=str(scope.permission.session_id))
        await self.check(scope)
        return rows

    async def build_owner_messages(self, scope: MobileContinuationScope, doctrine: str,
                                   prompt: str) -> list[dict[str, str]]:
        """Use the ordinary mandatory prompt floor, with no private retrieval."""
        manager = self.agent.context_manager
        if manager is None:
            raise ExecutionAuthorityError("Scoped context unavailable")
        # The read-only plan builds the identity, operator bootstrap policy,
        # State of Mind, and budgeted history. No unscoped episode/recall or
        # pre-provider salvage/derivation can run in this isolated lane.
        plan = await manager.build_context_plan(query=prompt, constitution=doctrine,
            include_briefing=False, include_memories=False, include_rag=False, include_episodes=False,
            privacy_mode=self.agent.storage.privacy_mode.value, conversation_history=await self.load_context(scope),
            tools=[], session_id=str(scope.permission.session_id))
        if plan.degraded_mode or plan.salvage_requirement is not None:
            raise ExecutionAuthorityError("Scoped context unavailable")
        context = manager._render_context_plan(plan)
        system = append_security_addendum(context.system_prompt)
        if not context.system_prompt or context.dynamic_user_context:
            raise ExecutionAuthorityError("Scoped context unavailable")
        messages = [{"role": "system", "content": system}, *context.messages,
                    {"role": "user", "content": prompt}]
        if manager.counter.count_messages(messages) > context.budget_summary["total_budget"]:
            raise ExecutionAuthorityError("Scoped context exceeds its model budget")
        return messages

    async def reply(self, scope: MobileContinuationScope, prompt: str) -> tuple[int, str]:
        """Continue an existing owner session inside Core's governance spans."""
        if scope.permission.operation is not MobileConversationOperation.CONTINUE or prompt.lstrip().startswith("!"):
            raise MobileSessionUnavailable("Mobile session unavailable")
        async with self.lane:
            admission = await self.check(scope)
            if admission.tier is not BrowserAccountTier.OWNER:
                raise MobileSessionUnavailable("Mobile session unavailable")
            agent = self.agent
            await require_turn_start_allowed(agent)
            # Take Core's normal CONVERSATION -> privacy lock ordering. This
            # proof must not run a second lane around a web turn or policy
            # transition. SQL transactions below remain short.
            async with agent._turn_lifecycle(), agent._get_privacy_transition_lock().policy_span():
                await self.check(scope)
                _require_supported_turn_hooks(agent)
                # Do not bootstrap new agents from a scoped continuation.
                if agent.bootstrap_service and await agent.bootstrap_service.is_bootstrap_needed():
                    raise MobileSessionUnavailable("Mobile session unavailable")
                await agent._maybe_audit()
                if await agent._genesis_audit_cognition_block(prompt) is not None:
                    raise ExecutionAuthorityError("Scoped governance unavailable")
                await agent.require_cognition_admission()
                # The live turn's admission binds receipt and anchor to the
                # full text, including extensions and mandate restrictions.
                doctrine = await agent._get_governing_constitution(allow_lazy_anchor=False)
                if not doctrine or doctrine.lstrip().startswith("Error:"):
                    raise MobileSessionUnavailable("Mobile session unavailable")
                messages = await self.build_owner_messages(
                    scope, doctrine, agent.storage._anonymize_if_required(prompt))
                _require_supported_turn_hooks(agent)
                await agent.require_cognition_admission()
                if await agent._get_governing_constitution(allow_lazy_anchor=False) != doctrine:
                    raise ExecutionAuthorityError("Scoped governance changed during planning")
                await self.canonical_write(scope, role="user", text=prompt)
                watchdog = LLMCallWatchdog.for_call(agent.llm_service,
                    model_override=None, force_local_only=True, streaming=False)
                result = await watchdog.call(agent.llm_service.generate_with_messages(
                    messages=messages, tools=[], force_local_only=True, invocation_context=LLMInvocationContext(
                        correlation_id=str(uuid4()), redact_content=True)))
                if (not result or getattr(result, "tool_calls", None)
                        or getattr(result, "executed_tool_calls", None)):
                    raise MobileSessionUnavailable("Mobile session unavailable")
                reply = result if isinstance(result, str) else result.content
                if not isinstance(reply, str) or not reply.strip() or len(reply) > 32768:
                    raise MobileSessionUnavailable("Mobile session unavailable")
                await agent.require_cognition_admission()
                if await agent._get_governing_constitution(allow_lazy_anchor=False) != doctrine:
                    raise MobileSessionUnavailable("Mobile governance changed during turn")
                _require_supported_turn_hooks(agent)
                return await self.canonical_write(scope, role="assistant", text=reply)

    async def drain(self) -> None:
        tasks = tuple(self.work.values())
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)


def _require_supported_turn_hooks(agent) -> None:
    mode = agent.features.get("ResponseAuditFeature")
    if (mode is None or mode.get_hooks() or agent.hooks_manager is None
            or any(agent.hooks_manager.get_enabled_hooks(event) for event in (
                HookEvent.USER_PROMPT_SUBMIT, HookEvent.POST_RESPONSE, HookEvent.STOP))):
        raise MobileSessionUnavailable("Mobile turn hook configuration unsupported")


@asynccontextmanager
async def own_core_mobile(app) -> AsyncIterator[None]:
    raw = os.environ.get("KESTREL_CORE_MOBILE")
    if raw is None:
        yield
        return
    settings = CoreMobileSettings.model_validate_json(raw)
    agent = getattr(app.state, "agent", None)
    if (agent is None or os.environ.get("KESTREL_DEMO_SERVER") != "1"
            or os.environ.get("KESTREL_ENV") != "production"
            or not os.environ.get("KESTREL_SESSION_SECRET")
            or getattr(app.state, "agent_manager", None) is not None
            or not agent.is_demo or not agent.is_test_instance or not agent.agent_id
            or not isinstance((backend := agent._raw_storage.db.backend), SQLiteBackend)
            or backend.db_path == ":memory:"):
        raise RuntimeError("The scoped mobile proof requires an isolated single-agent Core owner and supported audit mode")
    _require_supported_turn_hooks(agent)
    policy = MobileCredentialPolicy(settings.client_id, settings.redirect_uri, settings.provider_issuer)
    canonical_path = Path(backend.db_path).resolve(strict=True)
    if canonical_path.stat().st_nlink != 1:
        raise RuntimeError("The scoped mobile proof requires exclusive canonical database pathname custody")
    lock_path = canonical_path.with_name(canonical_path.name + ".mobile-proof.lock")
    with exclusive_private_file_lock(lock_path, label="Core mobile owner", blocking=False) as descriptor:
        expected = os.fstat(descriptor)
        custody_lost = False

        def assert_custody():
            nonlocal custody_lost
            if not custody_lost:
                try:
                    backend.assert_connected_file_still_valid()
                    named = lock_path.lstat()
                    if (stat.S_ISREG(named.st_mode) and named.st_nlink == 1
                            and (named.st_dev, named.st_ino) == (expected.st_dev, expected.st_ino)
                            and canonical_path.stat().st_nlink == 1
                            and agent._raw_storage.db.backend is backend):
                        return
                except (OSError, DatabaseError):
                    pass
                custody_lost = True
            raise MobileAuthorityUnavailable("Original Core writer custody unavailable")

        work: dict[str, asyncio.Task] = {}

        def wake_revoked(grant: str):
            task = work.get(grant)
            if task is not None:
                task.cancel()

        install = str(settings.installation_id)
        sessions = MobileSessionStore(backend, install, settings.origin, canonical_agent=agent.agent_id,
            require_custody=assert_custody, on_revoked=wake_revoked,
            cipher=AEADCipher(get_agent_key("core-mobile:" + install, "conversations")))
        accounts = SharedAccountPolicy(sessions, provider_issuer=settings.provider_issuer)
        credentials = MobileCredentialStore(sessions, policy, accounts=accounts)
        await credentials.initialize()
        await accounts.initialize()
        await accounts.reconcile(settings.accounts)
        by_id = {}
        entries = {}
        for entry in settings.sessions:
            if entry.id in by_id or entry.subject not in settings.accounts:
                raise ValueError("Invalid Core mobile session registry")
            if settings.accounts[entry.subject] is BrowserAccountTier.INVITED and entry.send:
                raise ValueError("The first scoped proof supports read-only invitations on web and mobile")
            subject = MobileSubject(install, settings.provider_issuer, entry.subject)
            by_id[entry.id] = settings.accounts[entry.subject]
            entries[agent.agent_id, entry.id] = subject, entry.read, entry.send
        await sessions.reconcile_policy(entries)
        browser = MobileBrowser(installation_id=install, origin=settings.origin,
            provider_issuer=settings.provider_issuer, metadata_url=settings.metadata_url,
            provider_client=settings.provider_client, provider_secret=settings.provider_secret.get_secret_value(),
            ca=ssl.create_default_context(cafile=str(settings.provider_ca)) if settings.provider_ca else None)
        owner = CoreMobileRuntime(settings, agent, backend, sessions, credentials, browser, accounts,
            work, asyncio.Lock(), by_id, assert_custody)
        app.state.core_mobile = owner
        try:
            yield
        finally:
            app.state.core_mobile = None
            await owner.drain()
