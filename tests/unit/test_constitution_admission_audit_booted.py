"""#4462 on a booted agent: the audit at locked admission with real features.

The integration file drives the admission matrix on both backends. This one
boots a real agent (real privacy wrapper, real ConsentFeature or
AuditAnchorFeature) and scripts only what its providers answer, to show:

- a failed audit at admission enters Safe Mode with the integrity cause; the
  Safe Mode entry's consent reflection runs once, inside locked admission,
  and its conversation event is stored with no embedding; no cognition
  request is made for the turn and no admission token is installed;
- while that reflection runs, ``!safe-mode`` and ``!verify-constitution``
  wait on the constitution state guard admission holds, and both answer
  once admission ends;
- with every embedding request blocked forever, that Safe Mode entry still
  ends and both recovery commands answer within 10 s;
- the pass path, the anchor hook included, makes no model, provider or
  embedding call and opens no remote connection, below and at the
  auto-anchor threshold.

The clock is driven through ``_constitution_clock``, never by sleeping.
"""

from __future__ import annotations

import asyncio
import json
import socket
import sqlite3
import time
from contextlib import asynccontextmanager, suppress
from datetime import timedelta

import httpx
import pytest

from kestrel_sovereign.agent.constitution import (
    _CONSTITUTION_ADMISSION,
    ConstitutionMixin,
    SafeModeCause,
    _DueAuditOutcome,
)
from kestrel_sovereign.agent.turn_lifecycle import _live_turn_binding
from kestrel_sovereign.auth import CallerContext
from kestrel_sovereign.await_chain import parked_frames, walk_await_chain
from tests.shared.booted_agent import booted_agent
from tests.unit.test_embedding_usage_recording import UsageReportingAdapter, _provider
from tests.unit.test_generation_gate import MODEL, _Daemon, _final, _route

# A hard bound, independent of the event loop: pytest-timeout's signal timer
# fires even if the Safe Mode entry at admission deadlocks or blocks the loop,
# where the ``asyncio.wait_for`` bounds inside the tests would not (rv-4462-3,
# stop rule 4). The value is the unit tier's own per-test timeout in CI.
pytestmark = pytest.mark.timeout(60)

DAY = timedelta(hours=24)
EPSILON = timedelta(seconds=1)
FINDING = "INTEGRITY FAILURE: booted probe finding at admission"
_LOOPBACK = ("127.", "::1", "localhost")
#: ConsentFeature's reflection system prompt; any other chat is cognition.
_REFLECTION = "You are reflecting on a change to your own configuration."


class _Gated(httpx.AsyncByteStream):
    """A complete chat reply, sent once ``gate`` opens."""

    def __init__(self, lines, gate):
        self._lines = lines
        self._gate = gate

    async def __aiter__(self):
        await self._gate.wait()
        for line in self._lines:
            yield line

    async def aclose(self):
        return None


class _Providers:
    """A real Ollama route on an in-process daemon, plus a counted embedding route.

    Nothing in ``LLMService`` is patched for chat: the consent reflection and
    the turn's cognition both reach the daemon through the real service, and
    are told apart by the reflection's system prompt.
    """

    def __init__(self, agent, monkeypatch, *, embedding_adapter=None):
        self.reflection_entered = asyncio.Event()
        self.reflection_gate = asyncio.Event()
        self.reflection_gate.set()
        self.daemon = _Daemon(self._answer)
        service = agent.llm_service
        provider = _route(agent, "local", self.daemon)
        monkeypatch.setattr(service, "providers", [provider])
        monkeypatch.setattr(service, "config", {
            **(service.config or {}), "route_priority": [provider["name"]],
        })
        monkeypatch.setattr(service, "_mandate_preference", {})
        self.adapter = embedding_adapter or UsageReportingAdapter()
        embedding = service._new_embedding_service(_provider(self.adapter))
        monkeypatch.setattr(service, "get_embedding_service", lambda *_a, **_k: embedding)

    @staticmethod
    def _system(body):
        return " ".join(
            str(message.get("content", "")) for message in body.get("messages", [])
            if message.get("role") == "system"
        )

    def _answer(self, body):
        streamed = bool(body.get("stream"))
        if _REFLECTION in self._system(body):
            self.reflection_entered.set()
            reply = "I accept the restriction."
        else:
            reply = "Noted."
        if streamed:
            lines = [
                (json.dumps({"model": MODEL, "message": {"role": "assistant", "content": reply},
                             "done": False}) + "\n").encode(),
                (json.dumps(_final("stop")) + "\n").encode(),
            ]
        else:
            lines = [(json.dumps(_final("stop", reply)) + "\n").encode()]
        gate = self.reflection_gate if _REFLECTION in self._system(body) else _OPEN
        return httpx.Response(
            200, headers={"content-type": "application/x-ndjson"}, stream=_Gated(lines, gate),
        )

    @property
    def reflections(self):
        return sum(1 for body in self.daemon.chats if _REFLECTION in self._system(body))

    @property
    def cognition(self):
        return len(self.daemon.chats) - self.reflections

    @property
    def embeddings(self):
        return list(self.adapter.texts)

    def counts(self):
        return len(self.daemon.chats), len(self.adapter.texts)


class _AlwaysOpen:
    async def wait(self):
        return True


_OPEN = _AlwaysOpen()


@asynccontextmanager
async def _agent(tmp_path, *, name, features):
    """A booted agent past genesis, with finite native cleanup reserved."""
    from kestrel_sovereign.storage.db import sqlite
    from kestrel_sovereign.testing.native_shutdown_budget import reserve_native_shutdown_budget

    with pytest.MonkeyPatch.context() as cleanup:
        cleanup.setattr(sqlite, "AIOSQLITE_WORKER_SHUTDOWN_TIMEOUT_S",
                        max(5.0, sqlite.AIOSQLITE_WORKER_SHUTDOWN_TIMEOUT_S))
        async with booted_agent(
            tmp_path, name=name, provenance=f"test:4462-{name}", features=features,
        ) as agent:
            reserve_native_shutdown_budget(agent, cleanup)
            await agent.llm_service._ensure_db_initialized()
            yield agent


async def _deadline_passes_during_the_wait(agent):
    """Start one second before the deadline; it passes while the turn queues."""
    state = await agent._constitution_state_store.load(agent.agent_id)
    audited = state.last_successful_audit_at
    assert audited is not None and not state.safe_mode
    clock = [audited + DAY - EPSILON]
    agent._constitution_clock = lambda: clock[0]
    lifecycle = agent._turn_lifecycle

    @asynccontextmanager
    async def waits_past_the_deadline():
        clock[0] = max(clock[0], audited + DAY + EPSILON)
        async with lifecycle() as turn:
            yield turn

    agent._turn_lifecycle = waits_past_the_deadline
    return audited


def _fail_audits_outside_the_commit(agent):
    """The admission audit finds a violation; in-commit attestation stays real."""
    native = agent._verify_constitution_integrity
    calls = []

    async def verifier():
        if agent._raw_storage.owns_open_transaction is True:
            return await native()
        calls.append("audit")
        return False, FINDING

    agent._verify_constitution_integrity = verifier
    return calls


def _record_safe_mode_entries(agent):
    entries = []

    async def recorded(reason, *, cause=SafeModeCause.INTEGRITY.value):
        entered = await ConstitutionMixin.enter_safe_mode(agent, reason, cause=cause)
        entries.append(entered)
        return entered

    agent.enter_safe_mode = recorded
    return entries


def _inside_locked_admission(agent):
    """Whether the calling task holds the state guard and the live turn.

    The live turn is the CONVERSATION hold.
    """
    return (
        vars(agent).get("_constitution_state_lock_owner") is asyncio.current_task()
        and _live_turn_binding(agent) is not None
    )


def _record_reflections(agent, monkeypatch):
    """Record each consent reflection: its action, where it ran, its duration."""
    consent = agent.features["ConsentFeature"]
    native = consent.request_consent
    calls = []

    async def recorded(action_type, details):
        inside_admission = _inside_locked_admission(agent)
        start = time.monotonic()
        record = await native(action_type, details)
        calls.append((action_type, inside_admission, time.monotonic() - start, record))
        return record

    monkeypatch.setattr(consent, "request_consent", recorded)
    return calls


def _record_admission_tokens(agent):
    """The admission token after each genesis gate call: pre-lock, then locked."""
    native = agent._genesis_audit_cognition_block
    tokens = []

    async def observed(user_input):
        block = await native(user_input)
        tokens.append(_CONSTITUTION_ADMISSION.get())
        return block

    agent._genesis_audit_cognition_block = observed
    return tokens


def _waits_for_the_state_guard(task):
    """Whether ``task`` is parked acquiring the constitution state lock."""
    frames = [frame.name for node in walk_await_chain(task) for frame in node.frames]
    return (
        "ConstitutionMixin._constitution_state_guard" in frames
        and "Lock.acquire" in {frame.name for frame in parked_frames(task)}
    )


async def _notice_row_vectors(agent):
    """``(embedding_vec, embedding_profile_id)`` of each persisted Safe Mode notice."""
    storage = agent._raw_storage
    rows = await storage.conversation.get_full_history_with_ids()
    vectors = []
    for row in rows:
        if row["role"] == "system" and str(row["content"]).startswith("SAFE MODE ACTIVATED"):
            stored = await storage.db.fetchone(
                "SELECT embedding_vec, embedding_profile_id FROM conversation_history "
                "WHERE id = ?",
                (row["id"],),
            )
            vectors.append(tuple(stored))
    return vectors


class _EmbeddingNeverAnswers(UsageReportingAdapter):
    """An embedding route whose every request waits forever."""

    def __init__(self):
        super().__init__()
        self.never = asyncio.Event()

    async def _respond(self, payload, usage_sink):
        self.texts.append(payload)
        self.started.set()
        await self.never.wait()


def _instant_consent(agent, monkeypatch):
    """A consent reflection that answers at once, recording where it ran."""
    consent = agent.features["ConsentFeature"]
    calls = []
    entered = asyncio.Event()

    async def instant(action_type, details):
        calls.append((action_type, _inside_locked_admission(agent)))
        entered.set()

    monkeypatch.setattr(consent, "request_consent", instant)
    return calls, entered


def _record_embed_requests(agent, monkeypatch):
    """The content of every conversation write that asked for an embedding."""
    store = agent._raw_storage.conversation
    native = store._maybe_embed
    contents = []

    async def recorded(content):
        contents.append(content)
        return await native(content)

    monkeypatch.setattr(store, "_maybe_embed", recorded)
    return contents


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
async def test_a_failed_admission_audit_with_consent_loaded(
    tmp_path, monkeypatch, record_property, streaming,
):
    async with _agent(tmp_path, name="AdmissionConsent", features={"ConsentFeature"}) as agent:
        providers = _Providers(agent, monkeypatch)
        audited = await _deadline_passes_during_the_wait(agent)
        audits = _fail_audits_outside_the_commit(agent)
        entries = _record_safe_mode_entries(agent)
        reflections = _record_reflections(agent, monkeypatch)
        tokens = _record_admission_tokens(agent)
        assert agent._raw_storage.owns_open_transaction is False

        async def turn():
            if streaming:
                return "".join([part async for part in agent.process_input_streaming("hello")])
            return await agent.process_input("hello")

        result = await asyncio.wait_for(turn(), 30)

        assert "SAFE MODE ACTIVE" in result, result
        assert audits == ["audit"] and entries == [True]
        # Exactly one consent reflection, run to completion inside locked
        # admission (rv-4462-3 accepts the model call there).
        [(action, inside_admission, seconds, record)] = reflections
        assert action == "safe_mode_entry" and inside_admission
        assert record is not None and record.timed_out is False
        record_property("consent_reflection_seconds", round(seconds, 4))
        # Neither the pre-lock nor the locked gate installed an admission token.
        assert tokens == [None, None]
        # No cognition request for the turn. The Safe Mode entry made its own
        # chat request, counted apart: the reflection's. Its conversation
        # event is stored without an embedding.
        assert providers.cognition == 0
        assert providers.reflections == 1
        assert providers.embeddings == []
        assert await _notice_row_vectors(agent) == [(None, None)]
        assert agent._safe_mode is True
        assert agent._safe_mode_cause == SafeModeCause.INTEGRITY.value
        assert FINDING in agent._safe_mode_reason
        assert agent._constitution_state_load_error is None
        state = await agent._constitution_state_store.load(agent.agent_id)
        assert state.safe_mode and state.safe_mode_cause == SafeModeCause.INTEGRITY.value
        assert state.last_successful_audit_at == audited
        events = await agent._constitution_state_store.list_events(agent.agent_id)
        assert events[-1]["event_type"] == "safe_mode_entered"


@pytest.mark.asyncio
async def test_recovery_commands_wait_behind_the_admission_safe_mode_entry(tmp_path, monkeypatch):
    """While the consent reflection runs at admission, both recovery commands wait.

    Neither bypasses the turn queue. Each parks on the state guard in its own
    pre-lock audit check, which locked admission holds through the Safe Mode
    entry, and each answers once admission ends.
    """
    async with _agent(tmp_path, name="AdmissionRecovery", features={"ConsentFeature"}) as agent:
        providers = _Providers(agent, monkeypatch)
        providers.reflection_gate.clear()
        await _deadline_passes_during_the_wait(agent)
        _fail_audits_outside_the_commit(agent)
        reflections = _record_reflections(agent, monkeypatch)
        tasks = []
        try:
            tasks.append(asyncio.create_task(agent.process_input("hello")))
            await asyncio.wait_for(providers.reflection_entered.wait(), 30)
            commands = [
                asyncio.create_task(agent.process_input("!safe-mode", caller=CallerContext.sovereign())),
                asyncio.create_task(agent.process_input("!verify-constitution")),
            ]
            tasks.extend(commands)

            async def both_parked():
                while not all(_waits_for_the_state_guard(task) for task in commands):
                    assert not any(task.done() for task in tasks)
                    await asyncio.sleep(0.001)

            # Well inside ConsentFeature's own 5 s reflection timeout, so the
            # reflection is still the one in flight when both are parked.
            await asyncio.wait_for(both_parked(), 3)
            assert reflections == [] and not any(task.done() for task in tasks)
            providers.reflection_gate.set()
            turn, status, verification = await asyncio.wait_for(asyncio.gather(*tasks), 30)
        finally:
            providers.reflection_gate.set()
            for task in tasks:
                if not task.done():
                    task.cancel()
                with suppress(asyncio.CancelledError):
                    await task
        assert "SAFE MODE ACTIVE" in turn
        assert status.startswith("🚨 SAFE MODE ACTIVE"), status
        assert FINDING in verification, verification
        assert providers.cognition == 0
        # Entering an already-active restriction reflects no second time.
        assert providers.reflections == 1
        [(action, inside_admission, _seconds, record)] = reflections
        assert action == "safe_mode_entry" and inside_admission
        assert record is not None and record.timed_out is False


@pytest.mark.asyncio
async def test_recovery_commands_answer_while_every_embedding_hangs(tmp_path, monkeypatch):
    """A hung embedding route cannot hold a Safe Mode entry at turn admission.

    The path under test is turn admission: ``process_input`` → the locked
    ``_genesis_audit_cognition_block`` →
    ``_run_due_constitution_audit_locked(source="turn_admission")`` →
    ``enter_safe_mode`` → ``_enter_safe_mode_locked``. That entry writes the
    ``SAFE MODE ACTIVATED`` notice through ``privacy_agent.add_conversation``
    while it holds the constitution state guard and the turn holds
    CONVERSATION. Here every embedding request waits forever and the consent
    reflection answers at once, so an embedding request from the notice write
    would hold both indefinitely. The write passes ``embed=False``: no
    embedding is requested, the row is stored with no vector, and
    ``!safe-mode`` and ``!verify-constitution``, queued behind that
    admission, each answer within 10 s (rv-4462-4).
    """
    adapter = _EmbeddingNeverAnswers()
    async with _agent(tmp_path, name="AdmissionStall", features={"ConsentFeature"}) as agent:
        providers = _Providers(agent, monkeypatch, embedding_adapter=adapter)
        await _deadline_passes_during_the_wait(agent)
        _fail_audits_outside_the_commit(agent)
        consents, entered = _instant_consent(agent, monkeypatch)
        embed_requests = _record_embed_requests(agent, monkeypatch)
        native_routine = ConstitutionMixin._run_due_constitution_audit_locked
        sources = []

        async def observed_routine(self, **kwargs):
            sources.append(kwargs["source"])
            return await native_routine(self, **kwargs)

        monkeypatch.setattr(ConstitutionMixin, "_run_due_constitution_audit_locked", observed_routine)
        tasks = []
        try:
            turn = asyncio.create_task(agent.process_input("hello"))
            tasks.append(turn)
            await asyncio.wait_for(entered.wait(), 10)
            # The Safe Mode entry at admission is under way and still holds
            # the state guard and CONVERSATION; both commands queue behind it.
            assert not turn.done()
            safe_mode = asyncio.create_task(
                agent.process_input("!safe-mode", caller=CallerContext.sovereign())
            )
            verify = asyncio.create_task(agent.process_input("!verify-constitution"))
            tasks.extend([safe_mode, verify])
            status = await asyncio.wait_for(safe_mode, 10)
            verification = await asyncio.wait_for(verify, 10)
            result = await asyncio.wait_for(turn, 10)
        finally:
            for task in tasks:
                if not task.done():
                    task.cancel()
                with suppress(asyncio.CancelledError):
                    await task
        assert status.startswith("🚨 SAFE MODE ACTIVE"), status
        assert FINDING in verification, verification
        assert "SAFE MODE ACTIVE" in result, result
        assert sources[0] == "turn_admission"
        # One Safe Mode entry notified the conversation, inside locked admission.
        assert consents == [("safe_mode_entry", True)]
        # The notice row never asked for an embedding, so none was awaited.
        assert not any(str(content).startswith("SAFE MODE ACTIVATED") for content in embed_requests)
        assert not any("SAFE MODE ACTIVATED" in str(text) for text in adapter.texts)
        assert await _notice_row_vectors(agent) == [(None, None)]
        assert providers.cognition == 0
        assert agent._safe_mode is True
        assert agent._safe_mode_cause == SafeModeCause.INTEGRITY.value


def _seed_unanchored_entries(agent, count):
    security = next(
        feature for feature in agent.features.values()
        if type(feature).__name__ == "SecurityFeature"
    )
    path = security.permission_store.db_path
    with sqlite3.connect(path) as db:
        db.executemany(
            "INSERT INTO security_audit_log "
            "(feature_name, tool_name, action, decision, created_at) VALUES (?,?,?,?,?)",
            [
                ("AdmissionProbe", "probe", "exec", "allowed", f"2026-12-17T12:{i % 60:02d}:{i // 60:02d}")
                for i in range(count)
            ],
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("anchoring", [False, True])
async def test_the_admission_pass_path_calls_no_provider(tmp_path, monkeypatch, anchoring):
    from kestrel_sovereign.features.audit_anchor.feature import AUTO_ANCHOR_THRESHOLD

    async with _agent(tmp_path, name="AdmissionPass", features={"AuditAnchorFeature"}) as agent:
        providers = _Providers(agent, monkeypatch)
        audited = await _deadline_passes_during_the_wait(agent)
        if anchoring:
            _seed_unanchored_entries(agent, AUTO_ANCHOR_THRESHOLD)
        anchor = next(
            feature for feature in agent.features.values()
            if type(feature).__name__ == "AuditAnchorFeature"
        )
        native_anchor = anchor.anchor_audit
        anchored = []

        async def recorded_anchor():
            result = await native_anchor()
            anchored.append((result.data or {}).get("status"))
            return result

        monkeypatch.setattr(anchor, "anchor_audit", recorded_anchor)

        remote, observing = [], [False]
        native_connect = socket.socket.connect

        def observed_connect(sock, address):
            host = address[0] if isinstance(address, tuple) else str(address)
            if observing[0] and not str(host).startswith(_LOOPBACK):
                remote.append(host)
            return native_connect(sock, address)

        monkeypatch.setattr(socket.socket, "connect", observed_connect)
        native_routine = ConstitutionMixin._run_due_constitution_audit_locked
        windows = []

        async def observed_routine(self, **kwargs):
            before = providers.counts()
            observing[0] = True
            try:
                outcome = await native_routine(self, **kwargs)
            finally:
                observing[0] = False
            windows.append((kwargs["source"], outcome, before, providers.counts()))
            return outcome

        monkeypatch.setattr(ConstitutionMixin, "_run_due_constitution_audit_locked", observed_routine)

        result = await asyncio.wait_for(agent.process_input("hello"), 30)

        assert "SAFE MODE" not in result.upper(), result
        [(source, outcome, before, after)] = windows
        assert source == "turn_admission" and outcome is _DueAuditOutcome.RECORDED
        # No model, provider or embedding request inside the audit, hook
        # included, and no remote connection.
        assert after == before == (0, 0)
        assert remote == []
        assert anchored == (["anchored"] if anchoring else [])
        assert agent._safe_mode is False
        state = await agent._constitution_state_store.load(agent.agent_id)
        assert state.last_successful_audit_at == audited + DAY + EPSILON
        assert state.interaction_count == 0
        # The turn itself then made its cognition request.
        assert providers.cognition == 1
