"""A visual plan on a managed inference lease is refused, by name (#3712).

Rulings rv-3712-3 and rv-3712-3a: a lease whose provider stated nothing about
the served model (#4698) is refused by the strict gate before anything is
sent. The caller
of ``plan`` gets an enumerated reason, the HTTP surface a 422, the lease is
never called, no other route is tried, and the lease keeps serving text.

The real router, lease route, visual runtime and HTTP surface run; only the
model wire is replaced. Nothing here is a live lease or a live model.
"""
from __future__ import annotations

import copy
from datetime import UTC, datetime
from hashlib import sha256
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from kestrel_sdk.computer_use import ScreenFrame, ScreenObservation
from kestrel_sdk.resources import ResourceUnsupported

from kestrel_sovereign.llm.adapter import LLMResponse
from kestrel_sovereign.llm.image_transport import LEASE_MODEL_EVIDENCE, NOT_SENT
from kestrel_sovereign.llm.output_ceiling import attach_stop_reason
from kestrel_sovereign.llm.remote_backend import REMOTE_ROUTE_NAME
from kestrel_sovereign.visual_computer.inference import _VISION_REFUSALS
from tests.unit.test_lease_stream_images_4583 import (
    LEASE_MODEL,
    WITH_VISION,
    _lease,
    _LeaseClient,
    _RecordingLeaseAdapter,
)
from tests.unit.test_lease_stream_images_4583 import (
    _cold_model_cache as _cold_model_cache,  # noqa: PLC0414 - autouse fixture reexport
)
from tests.unit.test_lease_stream_images_4583 import (
    lease_service as lease_service,  # noqa: PLC0414 - fixture reexport
)
from tests.unit.visual_computer.test_host import AUTH, intent, path
from tests.unit.visual_computer.test_host import (
    visual_host as visual_host,  # noqa: PLC0414 - fixture reexport
)
from tests.unit.visual_computer.test_inference import PNG
from tests.unit.visual_computer.test_inference import (
    inference as inference,  # noqa: PLC0414 - explicit pytest fixture reexport
)

# A visual plan asks for structured output, so the lease must offer it to be
# selected at all; the refusal under test is about vision alone.
LEASE_CAPABILITIES = (*WITH_VISION, "structured_output")
LEASE_REFUSAL = _VISION_REFUSALS[LEASE_MODEL_EVIDENCE]


class _AnsweringLeaseAdapter(_RecordingLeaseAdapter):
    async def get_response(self, *, messages, **_kwargs):
        self.sent.append(copy.deepcopy(list(messages)))
        return attach_stop_reason(LLMResponse(content="seen", input_tokens=1, output_tokens=1), "stop")


async def _activate_lease(service, monkeypatch):
    monkeypatch.setattr("kestrel_sovereign.llm.remote_backend.openai.AsyncOpenAI", lambda **_kwargs: _LeaseClient())

    async def touch(_lease_id):
        return service._remote_lease

    await service.activate_inference_lease(_lease(), capabilities=LEASE_CAPABILITIES, touch_lease=touch)
    adapter = _AnsweringLeaseAdapter()
    service._remote_adapter = adapter
    return adapter


def _screen(harness):
    async def screenshot(session):
        return ScreenObservation(frame=ScreenFrame(observation_id=uuid4().hex, session_id=session.session_id,
            control_epoch=session.control_epoch, observed_at=datetime.now(UTC), width=1, height=1,
            image_sha256=sha256(PNG).hexdigest(), media_type="image/png"), image=PNG)
    harness.adapter.observe = screenshot


@pytest.mark.asyncio
async def test_a_lease_plan_is_refused_by_name_and_sends_nothing(inference, monkeypatch):
    x = inference
    adapter = await _activate_lease(x.service, monkeypatch)
    store = AsyncMock()
    x.service.set_observability_store(store)
    try:
        with x.h.bind(x.ctx), pytest.raises(ResourceUnsupported) as excinfo:
            await x.planner.plan(x.ctx, x.session.session_id, "inspect")
        # rv-3712-3 condition 3: the enumerated reason, not a route failure,
        # and no exception chain past the boundary (rv-3712-3a Q2 condition 3).
        assert str(excinfo.value) == LEASE_REFUSAL
        assert "private inference route failed" not in str(excinfo.value)
        assert excinfo.value.__cause__ is None and excinfo.value.__suppress_context__
        # rv-3712-3 condition 4: the lease is never called, nor any route.
        assert adapter.sent == [] and x.posts == []
        # One row naming the refused lease, joined to the step by the same
        # correlation ID and labels any attempt row carries (rv-3712-3a Q1).
        (call,) = store.log_llm_call.await_args_list
        row = call.kwargs
        assert (row["provider"], row["model"], row["success"]) == (REMOTE_ROUTE_NAME, LEASE_MODEL, False)
        metadata = row["metadata"]
        assert (metadata["image_transport"], metadata["refused_check"]) == (NOT_SENT, LEASE_MODEL_EVIDENCE)
        assert "attempt_id" not in metadata
        assert metadata["correlation_id"] and set(metadata["record_labels"]) == {"visual_session_id"}
        # rv-3712-3a Q2 condition 4: the lease still serves text.
        response = await x.service.generate_with_messages(
            messages=[{"role": "user", "content": "hello"}], tools=[])
        assert response.content == "seen" and len(adapter.sent) == 1 and x.posts == []
    finally:
        await x.service.deactivate_inference_lease(x.service._remote_lease.lease_id)


@pytest.mark.asyncio
async def test_a_lease_plan_over_http_is_visual_unsupported(visual_host, harness, lease_service, monkeypatch):
    # rv-3712-3a Q2 condition 5: the HTTP surface returns 422 visual_unsupported.
    client, agents, _ = visual_host
    await lease_service.activate(LEASE_CAPABILITIES)
    adapter = _AnsweringLeaseAdapter()
    lease_service.service._remote_adapter = adapter
    agent = agents["kite"]
    agent.llm_service = lease_service.service
    # Without a model-call store the plan is refused before the gate (rv-4699-1).
    lease_service.service.set_observability_store(AsyncMock())
    agent.privacy_config.processing = "cloud"  # a lease is never selected for a local-only call
    _screen(harness)
    admitted = await client.post(path() + "/requests", headers=AUTH, json=intent())
    assert admitted.status_code == 200, admitted.text
    sid = admitted.json()["session_id"]
    response = await client.post(path() + f"/sessions/{sid}/plan", headers=AUTH, json={"prompt": "Read the screen"})
    assert response.status_code == 422, response.text
    assert response.json() == {"error": {"code": "visual_unsupported"}}
    assert adapter.sent == [] and lease_service.cloud.calls == 0
    # The 422 is the gate's refusal, not some other failure on the lease.
    assert lease_service.service.get_backend_status()["last_remote_error"] == "vision_admission_refused"
