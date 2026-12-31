"""F126: run_script approval gate must fail CLOSED when no queue is reachable.

When a script requires approval (risk >= threshold, not a demo server) but
``SecurityFeature`` — or its ``approval_queue`` — is absent, ``run_script``
must reject the script instead of falling through to execution.
"""

import asyncio
import os
import tempfile
import threading
from unittest.mock import AsyncMock, MagicMock

import pytest

from kestrel_sdk.tools.result import ToolResultStatus
from kestrel_sovereign.features.compute.feature import ComputeFeature
from kestrel_sovereign.features.compute.models import (
    ComputePolicy,
    ComputeScript,
    ScriptState,
)
from kestrel_sovereign.features.compute.script_analyzer import ScriptAnalyzer
from kestrel_sovereign.features.compute.script_signer import ScriptSigner
from kestrel_sovereign.features.compute.script_store import ScriptStore


@pytest.fixture
def temp_db():
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    yield path
    try:
        os.unlink(path)
    except FileNotFoundError:
        pass


@pytest.fixture
def signer_with_ecdsa_keys(temp_db):
    from cryptography.hazmat.primitives.asymmetric import ec

    signer = ScriptSigner("did:ethr:0xtest", temp_db)
    signer._private_key = ec.generate_private_key(ec.SECP256K1())
    signer._public_key = signer._private_key.public_key()

    async def _mock_load_keys():
        return True

    signer._load_keys = _mock_load_keys
    return signer


async def _make_feature(temp_db, signer):
    """Build a ComputeFeature wired to a store/signer/analyzer/executor but
    an agent with NO SecurityFeature (features={}), bypassing full init."""
    store = ScriptStore(temp_db)
    await store.initialize()

    agent = MagicMock()
    agent.features = {}  # no SecurityFeature → no reachable approval queue

    feature = ComputeFeature(agent)
    feature.script_store = store
    feature.signer = signer
    feature.analyzer = ScriptAnalyzer()
    # Default policy: auto_approve_below_risk = 0 → every script requires
    # approval, so even a benign script exercises the approval gate.
    feature.policy = ComputePolicy()

    executor = MagicMock()
    executor.is_available = True
    executor.supports_language.return_value = True
    executor.execute = AsyncMock(
        side_effect=AssertionError("script must NOT execute when failing closed")
    )
    feature.executors = {"uv": executor}

    feature._initialized = True
    feature._init_lock = asyncio.Lock()
    return feature, store, executor


class _TrackedAvailabilityExecutor:
    """Executor double that proves availability probes leave the event loop."""

    def __init__(self, available, event_loop_thread_id):
        self.available = available
        self.event_loop_thread_id = event_loop_thread_id
        self.calls = 0
        self.probe_thread_ids = []

    @property
    def is_available(self):
        self.calls += 1
        thread_id = threading.get_ident()
        self.probe_thread_ids.append(thread_id)
        assert thread_id != self.event_loop_thread_id
        return self.available

    def supports_language(self, _language):
        if not self.available:
            raise AssertionError(
                "unavailable executor must not reach language dispatch"
            )
        return True

    async def execute(self, *_args, **_kwargs):
        raise AssertionError("unavailable executor must not execute")


class _RaisingAvailabilityExecutor:
    """Executor double whose synchronous availability contract is broken."""

    def __init__(self):
        self.calls = 0

    @property
    def is_available(self):
        self.calls += 1
        raise RuntimeError("availability probe exploded")

    def supports_language(self, _language):
        raise AssertionError("broken executor must not reach language dispatch")

    async def execute(self, *_args, **_kwargs):
        raise AssertionError("broken executor must not execute")


async def _make_signed_script(store, signer):
    script = ComputeScript(
        id="failclosed-001",
        name="benign",
        language="python",
        content='print("hello")',
        purpose="approval fail-closed test",
        state=ScriptState.SIGNED,
    )
    await store.save(script)
    await signer.sign_and_update(script)
    script.state = ScriptState.SIGNED
    await store.update(script)
    return script


@pytest.mark.asyncio
async def test_missing_security_feature_fails_closed(temp_db, signer_with_ecdsa_keys):
    """No SecurityFeature → approval required → REJECTED, never executed."""
    feature, store, executor = await _make_feature(temp_db, signer_with_ecdsa_keys)
    script = await _make_signed_script(store, signer_with_ecdsa_keys)

    result = await feature.run_script(script.id, executor="uv")

    # ToolResult reports failure.
    assert result.status is ToolResultStatus.ERROR
    assert "approval" in result.error.lower()

    # The executor was never invoked.
    executor.execute.assert_not_called()

    # Persisted state is REJECTED — never reached QUEUED/execution.
    refreshed = await store.get(script.id)
    assert refreshed.state == ScriptState.REJECTED


@pytest.mark.asyncio
async def test_missing_approval_queue_fails_closed(temp_db, signer_with_ecdsa_keys):
    """SecurityFeature present but approval_queue is None → still fail closed."""
    feature, store, executor = await _make_feature(temp_db, signer_with_ecdsa_keys)

    security_feature = MagicMock()
    security_feature.approval_queue = None
    feature.agent.features = {"SecurityFeature": security_feature}

    script = await _make_signed_script(store, signer_with_ecdsa_keys)

    result = await feature.run_script(script.id, executor="uv")

    assert result.status is ToolResultStatus.ERROR
    executor.execute.assert_not_called()

    refreshed = await store.get(script.id)
    assert refreshed.state == ScriptState.REJECTED


@pytest.mark.asyncio
async def test_unavailable_executor_returns_structured_failure(
    temp_db,
    signer_with_ecdsa_keys,
):
    """Dispatch takes one off-loop snapshot and reports live alternatives."""
    feature, store, _ = await _make_feature(temp_db, signer_with_ecdsa_keys)
    event_loop_thread_id = threading.get_ident()
    executor = _TrackedAvailabilityExecutor(False, event_loop_thread_id)
    alternative = _TrackedAvailabilityExecutor(True, event_loop_thread_id)
    feature.executors = {"uv": executor, "docker": alternative}
    script = await _make_signed_script(store, signer_with_ecdsa_keys)

    result = await feature.run_script(script.id, executor="uv")

    assert result.status is ToolResultStatus.ERROR
    assert "Executor 'uv' not available" in result.error
    assert result.data == {"executor": "uv", "available": ["docker"]}
    assert executor.calls == 1
    assert alternative.calls == 1
    assert (await store.get(script.id)).state == ScriptState.SIGNED


@pytest.mark.asyncio
async def test_available_executor_does_not_probe_unrequested_alternatives(
    temp_db,
    signer_with_ecdsa_keys,
):
    """A successful uv gate does not pay for Docker's daemon probe."""
    feature, store, _ = await _make_feature(temp_db, signer_with_ecdsa_keys)
    event_loop_thread_id = threading.get_ident()
    executor = _TrackedAvailabilityExecutor(True, event_loop_thread_id)
    alternative = _TrackedAvailabilityExecutor(False, event_loop_thread_id)
    feature.executors = {"uv": executor, "docker": alternative}
    script = await _make_signed_script(store, signer_with_ecdsa_keys)

    result = await feature.run_script(script.id, executor="uv")

    assert result.status is ToolResultStatus.ERROR
    assert "approval" in result.error.lower()
    assert executor.calls == 1
    assert alternative.calls == 0


@pytest.mark.asyncio
async def test_raising_availability_probe_fails_closed_with_structured_result(
    temp_db,
    signer_with_ecdsa_keys,
    caplog,
):
    """A broken executor probe is unavailable, not an unhandled tool error."""
    feature, store, _ = await _make_feature(temp_db, signer_with_ecdsa_keys)
    executor = _RaisingAvailabilityExecutor()
    alternative = _TrackedAvailabilityExecutor(True, threading.get_ident())
    feature.executors = {"uv": executor, "docker": alternative}
    script = await _make_signed_script(store, signer_with_ecdsa_keys)

    with caplog.at_level("WARNING"):
        result = await feature.run_script(script.id, executor="uv")

    assert result.status is ToolResultStatus.ERROR
    assert "Executor 'uv' not available" in result.error
    assert result.data == {"executor": "uv", "available": ["docker"]}
    assert executor.calls == 1
    assert alternative.calls == 1
    assert "availability probe exploded" in caplog.text
    assert (await store.get(script.id)).state == ScriptState.SIGNED


@pytest.mark.asyncio
async def test_compute_capabilities_shares_off_loop_availability_snapshot(
    temp_db,
    signer_with_ecdsa_keys,
):
    """Capability reporting uses the same single-probe availability helper."""
    feature, _, _ = await _make_feature(temp_db, signer_with_ecdsa_keys)
    event_loop_thread_id = threading.get_ident()
    uv = _TrackedAvailabilityExecutor(True, event_loop_thread_id)
    docker = _TrackedAvailabilityExecutor(False, event_loop_thread_id)
    feature.executors = {"uv": uv, "docker": docker, "local": None}

    result = await feature.get_compute_capabilities()

    assert result.status is ToolResultStatus.OK
    assert result.data["executors"] == {
        "uv": True,
        "docker": False,
        "local": False,
    }
    assert uv.calls == 1
    assert docker.calls == 1


def _queue_answering(*scopes):
    """A SecurityFeature whose approval queue refuses with ``scopes`` in turn."""
    security_feature = MagicMock()
    security_feature.approval_queue.request_approval = AsyncMock(
        side_effect=[(False, scope) for scope in scopes]
    )
    return security_feature


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("scope", "state"),
    [
        # #4821 review round 6: nobody decided against these, so the script
        # stays pending rather than rejected for good.
        ("unanswered", ScriptState.PENDING_REVIEW),
        ("stopped", ScriptState.PENDING_REVIEW),
        ("timeout", ScriptState.PENDING_REVIEW),
        # Review round 7: a cancellation is no decision either (a channel
        # prompt that failed or expired, a torn-down task).
        ("cancelled", ScriptState.PENDING_REVIEW),
        ("cancelled_all", ScriptState.PENDING_REVIEW),
        # A decision rejects it, as before.
        ("user_denied", ScriptState.REJECTED),
        ("denied", ScriptState.REJECTED),
        ("no_approver", ScriptState.REJECTED),
    ],
)
async def test_only_a_decided_refusal_rejects_the_script(temp_db, signer_with_ecdsa_keys, scope, state):
    feature, store, executor = await _make_feature(temp_db, signer_with_ecdsa_keys)
    feature.agent.features = {"SecurityFeature": _queue_answering(scope)}
    script = await _make_signed_script(store, signer_with_ecdsa_keys)

    result = await feature.run_script(script.id, executor="uv")

    assert result.status is ToolResultStatus.ERROR
    assert result.data["state"] == state.value
    executor.execute.assert_not_called()
    assert (await store.get(script.id)).state == state


@pytest.mark.asyncio
async def test_a_script_nobody_answered_is_asked_about_again(temp_db, signer_with_ecdsa_keys):
    """The next turn's run reaches the approval queue again instead of being
    refused as rejected "for the blocked patterns" it never had."""
    feature, store, executor = await _make_feature(temp_db, signer_with_ecdsa_keys)
    security_feature = _queue_answering("unanswered", "user_denied")
    feature.agent.features = {"SecurityFeature": security_feature}
    script = await _make_signed_script(store, signer_with_ecdsa_keys)

    await feature.run_script(script.id, executor="uv")
    result = await feature.run_script(script.id, executor="uv")

    assert security_feature.approval_queue.request_approval.await_count == 2
    assert "denied by user" in result.error
    assert (await store.get(script.id)).state == ScriptState.REJECTED
    executor.execute.assert_not_called()
