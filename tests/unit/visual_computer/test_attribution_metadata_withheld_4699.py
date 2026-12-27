"""A visual plan whose model-call row cannot be joined says so (#4699 item 5).

Ruling rv-4699-2 (Meridian, on #4699): in a privacy mode that withholds or
rewrites the row's metadata, the row is written but cannot be found by the
plan's identifiers. The plan keeps its ``attribution`` and reports
``attribution_state: "metadata_withheld"``. The state is decided per row, by
comparing what the store persisted with what was sent, never by mode. A
withheld row is a successful write: it sets no latch and counts no failure.
``not_recorded`` wins when a write failed.

These tests drive the real router and OpenAI transport against the scripted
server, and the real SQLite observability store under each privacy preset.
"""

from __future__ import annotations

import json

import pytest

from kestrel_sovereign.a2a.stores.unified import observability_store
from kestrel_sovereign.a2a.stores.unified.observability_store import (
    LoggedLLMCall,
    ObservabilityStore,
)
from kestrel_sovereign.features.health.checks import check_llm_call_record
from kestrel_sovereign.privacy import PRIVACY_PRESETS, get_privacy_preset
from kestrel_sovereign.storage.db.sqlite import SQLiteBackend
from kestrel_sovereign.visual_computer.inference import VisualRecordRefusedAfterSend
from tests.unit.visual_computer.test_host import AUTH, intent, path
from tests.unit.visual_computer.test_host import (
    visual_host as visual_host,  # noqa: PLC0414 - pytest fixture reexport
)
from tests.unit.visual_computer.test_inference import (
    inference as inference,  # noqa: PLC0414 - explicit pytest fixture reexport
)
from tests.unit.visual_computer.test_inference_attribution import _failing_first_route
from tests.unit.visual_computer.test_step import step
from tests.unit.visual_computer.test_step_host import RecordingService

_ELIDED = ("deidentified", "ephemeral", "isolated")


class _Unreadable:
    """A privacy policy provider that cannot say which mode applies."""

    def __call__(self):
        raise RuntimeError("policy unreadable")


async def _real_store(x, tmp_path, provider):
    """A real SQLite store under ``provider``'s privacy policy."""
    backend = SQLiteBackend(str(tmp_path / "observability.db"))
    await backend.connect()
    store = ObservabilityStore(backend)
    await store.initialize()
    if provider is not None:
        store.set_privacy_config_provider(provider)
    x.service.set_observability_store(store)
    return backend, store


def _mode(x, mode):
    preset = PRIVACY_PRESETS[mode]
    x.service.set_force_local_only_provider(lambda: not preset.allows_cloud_llm())
    return lambda: get_privacy_preset(mode)


async def _plan(x, prompt="Click the screenshot"):
    with x.h.bind(x.ctx):
        return await x.planner.plan(x.ctx, x.session.session_id, prompt)


async def _metadata(backend):
    return [json.loads(metadata) for (metadata,) in
            await backend.fetch_all("SELECT metadata FROM a2a_llm_calls")]


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", _ELIDED)
async def test_an_elided_mode_reports_metadata_withheld_and_the_next_plan_runs(inference, tmp_path, mode):
    x = inference
    backend, store = await _real_store(x, tmp_path, _mode(x, mode))
    try:
        first = await _plan(x)
        second = await _plan(x)
        rows = await _metadata(backend)
    finally:
        await store.close()

    assert first["attribution_state"] == second["attribution_state"] == "metadata_withheld"
    assert first["attribution"]["provider"] == "openai:first"
    assert first["attribution"]["correlation_id"] != second["attribution"]["correlation_id"]
    # Each row was written, without the identifiers that would join it.
    assert len(rows) == 2
    assert all("correlation_id" not in row and "attempt_id" not in row for row in rows)
    # A withheld row is a successful write: no latch, no failure counted.
    assert x.service.attribution_record_refusal() is None
    assert x.service.llm_call_record_health.failures == 0


@pytest.mark.asyncio
async def test_an_unreadable_policy_reports_metadata_withheld(inference, tmp_path):
    x = inference
    backend, store = await _real_store(x, tmp_path, _Unreadable())
    try:
        result = await _plan(x)
        accepted = await _plan(x)
    finally:
        await store.close()

    assert result["attribution_state"] == accepted["attribution_state"] == "metadata_withheld"
    assert result["attribution"]["model"] == "gpt-4o"


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["normal", "public"])
async def test_a_mode_that_keeps_metadata_reports_first_call(inference, tmp_path, mode):
    x = inference
    backend, store = await _real_store(x, tmp_path, _mode(x, mode))
    try:
        result = await _plan(x)
        [row] = await _metadata(backend)
    finally:
        await store.close()

    assert result["attribution_state"] == "first_call"
    assert row["correlation_id"] == result["attribution"]["correlation_id"]


@pytest.mark.asyncio
async def test_anonymous_with_the_identifiers_intact_reports_first_call(inference, tmp_path, monkeypatch):
    # Decided by the row, not the mode: an anonymizer that leaves every
    # identifier as sent keeps the row joinable.
    monkeypatch.setattr(observability_store, "_anonymize_text", lambda text: text)
    x = inference
    backend, store = await _real_store(x, tmp_path, _mode(x, "anonymous"))
    try:
        result = await _plan(x)
        [row] = await _metadata(backend)
    finally:
        await store.close()

    assert result["attribution_state"] == "first_call"
    assert row["correlation_id"] == result["attribution"]["correlation_id"]


@pytest.mark.asyncio
async def test_anonymous_that_alters_an_identifier_reports_metadata_withheld(inference, tmp_path, monkeypatch):
    monkeypatch.setattr(observability_store, "_anonymize_text",
                        lambda text: "[REDACTED]" if text == "local" else text)
    x = inference
    backend, store = await _real_store(x, tmp_path, _mode(x, "anonymous"))
    try:
        result = await _plan(x)
        [row] = await _metadata(backend)
    finally:
        await store.close()

    assert result["attribution_state"] == "metadata_withheld"
    # Only the locality changed; the correlation ID alone does not keep it.
    assert row["correlation_id"] == result["attribution"]["correlation_id"]
    assert row["locality"] == "[REDACTED]"


@pytest.mark.asyncio
async def test_an_anonymizer_failure_reports_metadata_withheld(inference, tmp_path, monkeypatch):
    def failing(text):
        raise RuntimeError("anonymizer down")

    monkeypatch.setattr(observability_store, "_anonymize_text", failing)
    x = inference
    backend, store = await _real_store(x, tmp_path, _mode(x, "anonymous"))
    try:
        result = await _plan(x)
    finally:
        await store.close()

    assert result["attribution_state"] == "metadata_withheld"
    assert x.service.attribution_record_refusal() is None


@pytest.mark.asyncio
async def test_a_withheld_row_does_not_stop_the_fallback_route(inference, tmp_path):
    # Only a failed write refuses the next attempt (rv-4699-1a); a withheld
    # one is a write that landed (rv-4699-2).
    x = inference
    backend, store = await _real_store(x, tmp_path, _mode(x, "ephemeral"))
    client = _failing_first_route(x)
    try:
        result = await _plan(x)
    finally:
        await client.close()
        await store.close()

    assert [host for host, _ in x.posts] == ["first.test", "second.test"]
    assert result["attribution"]["provider"] == "openai:second"
    assert result["attribution_state"] == "metadata_withheld"


@pytest.mark.asyncio
async def test_not_recorded_wins_over_metadata_withheld(inference, tmp_path):
    # The first route's row is written without its identifiers; the
    # answering route's row fails to write.
    x = inference
    backend, store = await _real_store(x, tmp_path, _mode(x, "ephemeral"))
    write = store.log_llm_call
    writes = []

    async def second_write_fails(**row):
        writes.append(row)
        if len(writes) == 2:
            raise RuntimeError("store down")
        return await write(**row)

    store.log_llm_call = second_write_fails
    client = _failing_first_route(x)
    try:
        result = await _plan(x)
    finally:
        await client.close()
        await store.close()

    assert result["attribution_state"] == "not_recorded"
    assert result["attribution"]["provider"] == "openai:second"


@pytest.mark.asyncio
async def test_a_refusal_after_a_withheld_row_reports_it(inference, tmp_path):
    # The first route's row landed without its identifiers; another call's
    # row then failed, so the second route is refused (rv-4699-1a). The
    # refusal's state is the row's.
    x = inference
    backend, store = await _real_store(x, tmp_path, _mode(x, "isolated"))
    ledger = x.service._llm_call_ledger()
    landed = ledger.landed

    def landed_then_another_call_failed():
        landed()
        ledger.failed(RuntimeError("another call's row"))

    ledger.landed = landed_then_another_call_failed
    client = _failing_first_route(x)
    try:
        with pytest.raises(VisualRecordRefusedAfterSend) as refused:
            await _plan(x)
    finally:
        await client.close()
        await store.close()

    assert refused.value.attribution["provider"] == "openai:first"
    assert refused.value.attribution_state == "metadata_withheld"


@pytest.mark.asyncio
async def test_a_store_that_does_not_report_what_it_persisted_proves_nothing(inference):
    class _Silent:
        async def log_llm_call(self, **row):
            return "event-id"

    x = inference
    x.service.set_observability_store(_Silent())
    result = await _plan(x)

    assert result["attribution_state"] == "metadata_withheld"
    assert x.service.attribution_record_refusal() is None


@pytest.mark.asyncio
async def test_a_withheld_row_counts_as_a_landed_write_in_health(inference, tmp_path):
    x = inference
    backend, store = await _real_store(x, tmp_path, _mode(x, "ephemeral"))
    try:
        await _plan(x)
    finally:
        await store.close()

    from types import SimpleNamespace

    check = await check_llm_call_record(SimpleNamespace(llm_service=x.service))
    assert check["status"] == "pass" and check["details"]["visual_planning"] == "available"


@pytest.mark.asyncio
async def test_the_step_passes_metadata_withheld_through(inference, tmp_path):
    x = inference
    backend, store = await _real_store(x, tmp_path, _mode(x, "deidentified"))
    try:
        with x.h.bind(x.ctx):
            result = await step(x, x.ctx, x.session.session_id, identifier="withheld-step")
    finally:
        await store.close()

    assert result["attribution_state"] == "metadata_withheld"
    assert result["attribution"]["provider"] == "openai:first"


@pytest.mark.asyncio
async def test_the_http_plan_passes_metadata_withheld_through(visual_host, monkeypatch):
    from kestrel_sovereign.visual_computer.inference import VisualInference

    async def plan(self, context, session_id, prompt, **kwargs):
        return {"action_request": None, "answer": "Finished",
                "attribution": {"provider": "synthetic", "model": "synthetic",
                                "locality": "local", "correlation_id": "c" * 32},
                "attribution_state": "metadata_withheld"}

    monkeypatch.setattr(VisualInference, "plan", plan)
    client, agents, _ = visual_host
    agents["kite"].llm_service = RecordingService()
    admitted = await client.post(path() + "/requests", headers=AUTH, json=intent())
    sid = admitted.json()["session_id"]
    response = await client.post(path() + f"/sessions/{sid}/plan", headers=AUTH,
                                 json={"prompt": "Read the screen"})
    assert response.status_code == 200, response.text
    assert response.json()["attribution_state"] == "metadata_withheld"


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["normal", "ephemeral"])
async def test_the_store_returns_the_metadata_it_persisted(tmp_path, mode):
    backend = SQLiteBackend(str(tmp_path / "observability.db"))
    await backend.connect()
    store = ObservabilityStore(backend)
    await store.initialize()
    store.set_privacy_config_provider(lambda: get_privacy_preset(mode))
    sent = {"correlation_id": "c" * 32, "locality": "local", "inference_lease_id": "lease-1"}
    try:
        written = await store.log_llm_call(provider="p", model="m", duration_ms=1, metadata=sent)
        [(event_id, metadata)] = await backend.fetch_all("SELECT id, metadata FROM a2a_llm_calls")
    finally:
        await store.close()

    assert type(written) is LoggedLLMCall and written.event_id == event_id
    assert written.metadata == json.loads(metadata)
    if mode == "normal":
        assert written.metadata == sent
    else:
        # The lease ID is re-stamped past the gate; it does not keep the row.
        assert "correlation_id" not in written.metadata
        assert written.metadata["inference_lease_id"] == "lease-1"


def test_not_recorded_is_never_downgraded(inference):
    # Within one walk a failed row refuses the next attempt, so a withheld
    # row cannot follow it there; the service holds the rule regardless.
    service = inference.service
    service._note_correlation("c", state="not_recorded")
    service._note_correlation("c", state="metadata_withheld")
    service._note_correlation("w", state="metadata_withheld")
    service._note_correlation("w", state="not_recorded")

    assert service.correlation_record("c").attribution_state == "not_recorded"
    assert service.correlation_record("w").attribution_state == "not_recorded"
