"""A record refusal names a route as having received the screenshot only
when that route's attempt record says the image may have left (#4715).

A Codex attempt runs its own strict checks. When its payload check refuses,
the attempt raises carrying its route's stamp, yet nothing was sent: its
attempt record, which its row is written from, says ``not_sent``. A later
route refused by the model-call store must then say nothing was sent, not
that the screenshot had already gone to the Codex route.
"""

from unittest.mock import AsyncMock

import pytest

from kestrel_sovereign.llm import codex_adapter as codex_module
from kestrel_sovereign.llm.codex_adapter import CodexAdapter
from kestrel_sovereign.llm.codex_app_server import CodexAppServerError
from kestrel_sovereign.llm.image_transport import (
    ATTRIBUTION_STORE_FAILING,
    CODEX_CATALOG,
    CODEX_IMAGE_URL,
    NOT_SENT,
    PAYLOAD_CARRIES_IMAGE,
    VISION_REFUSAL_TEXT,
)
from kestrel_sovereign.visual_computer.inference import VisualRecordRefused, VisualRecordRefusedAfterSend
from tests.unit.test_codex_adapter import _TEXT_TURN, _adapter_with
from tests.unit.test_lease_stream_images_4583 import (
    _cold_model_cache as _cold_model_cache,  # noqa: PLC0414 - autouse fixture reexport
)
from tests.unit.visual_computer.test_attribution_store_4699 import _plan, _Store
from tests.unit.visual_computer.test_inference import (
    inference as inference,  # noqa: PLC0414 - explicit pytest fixture reexport
)
from tests.unit.visual_computer.test_step_failed_4709 import _RouteRaises


class _CodexAttempt(CodexAdapter):
    """A Codex route whose attempt runs its own checks and then fails.

    ``turns`` lists what each turn of the one attempt does: ``"refused"``
    (its payload check refuses, nothing sent), ``"unsent"`` (its payload check
    passes, then the turn fails before ``turn/start`` is written) or
    ``"sent"`` (``turn/start`` was written, then the turn failed). The real
    adapter records the transport at that write, not at the check (#4724,
    rv-4724-1). It never contacts an app-server.
    """

    def __init__(self, *turns):
        self._client = None  # no app-server, so ``aclose`` has nothing to close
        self.turns = turns
        self.calls = 0

    async def get_response(self, *, image_admission=None, **kwargs):
        self.calls += 1
        for turn in self.turns:
            image_admission.begin_attempt()
            image_admission.attempt_passed(CODEX_CATALOG)
            if turn == "refused":
                image_admission.refused(PAYLOAD_CARRIES_IMAGE)
                continue
            image_admission.attempt_passed(PAYLOAD_CARRIES_IMAGE)
            if turn == "sent":
                # The write of ``turn/start``.
                image_admission.sent(CODEX_IMAGE_URL)
        raise CodexAppServerError(VISION_REFUSAL_TEXT if self.turns[-1] == "refused" else "turn failed")


def _codex_first(x, *turns):
    adapter = _CodexAttempt(*turns)
    x.service.providers[0]["adapter"] = adapter
    return adapter


def _real_codex_first(x, monkeypatch):
    """The real Codex adapter on the first route, over the scripted
    app-server the Codex adapter tests use. Its turn input loses the image at
    the materializing seam (as ``test_vision_admission_3712`` induces it), so
    the adapter's own payload check refuses before ``turn/start``."""
    materialize = codex_module._materialize_app_server_data_images

    def drop_images(request_input, **kwargs):
        return materialize([item for item in request_input if item.get("type") != "image"], **kwargs)

    monkeypatch.setattr(codex_module, "_materialize_app_server_data_images", drop_images)
    adapter = _adapter_with(_TEXT_TURN)
    app = adapter._client
    app.aclose = AsyncMock()
    original_request = app.request

    async def request(method, params=None, **kwargs):
        if method == "model/list":
            app.requests.append((method, params))
            return {"data": [{"model": "gpt-4o", "isDefault": True, "inputModalities": ["text", "image"]}]}
        return await original_request(method, params, **kwargs)

    app.request = request
    x.service.providers[0] = {**x.service.providers[0], "adapter": adapter, "client": None}
    return app


def _store_refuses_after_the_first_row(x, rows=1):
    """The first ``rows`` rows land; another call's row then fails, so the
    model-call store refuses the next route before dispatch (#4699)."""
    store = _Store()
    x.service.set_observability_store(store)
    ledger = x.service._llm_call_ledger()
    landed = ledger.landed
    count = [0]

    def landed_then_another_call_failed():
        landed()
        count[0] += 1
        if count[0] == rows:
            ledger.failed(RuntimeError("another call's row"))

    ledger.landed = landed_then_another_call_failed
    return store


@pytest.mark.asyncio
async def test_a_codex_attempt_refused_at_its_payload_check_is_not_named_as_a_send(inference):
    x = inference
    adapter = _codex_first(x, "refused")
    store = _store_refuses_after_the_first_row(x)
    with pytest.raises(VisualRecordRefused) as refused:
        await _plan(x)
    assert type(refused.value) is VisualRecordRefused
    assert refused.value.reason == ATTRIBUTION_STORE_FAILING
    assert "openai:first" not in str(refused.value)
    # Nothing left the host: the Codex attempt refused, the next route was
    # refused before dispatch, and the attempt's row says so.
    assert adapter.calls == 1 and x.posts == []
    [row] = store.rows
    assert row["metadata"]["image_transport"] == NOT_SENT


@pytest.mark.asyncio
async def test_a_codex_attempt_that_failed_before_its_write_is_not_named_as_a_send(inference):
    """Its payload check passed, but ``turn/start`` was never written (#4724):
    nothing left the host, and the row is an unsent failure, not a refusal."""
    x = inference
    adapter = _codex_first(x, "unsent")
    store = _store_refuses_after_the_first_row(x)
    with pytest.raises(VisualRecordRefused) as refused:
        await _plan(x)
    assert type(refused.value) is VisualRecordRefused
    assert "openai:first" not in str(refused.value)
    assert adapter.calls == 1 and x.posts == []
    [row] = store.rows
    assert row["metadata"]["image_transport"] == NOT_SENT
    assert "refused_check" not in row["metadata"]


@pytest.mark.asyncio
@pytest.mark.parametrize("turns", [("sent",), ("sent", "refused"), ("sent", "unsent")],
                         ids=["sent", "sent-then-refused", "sent-then-unsent"])
async def test_a_codex_attempt_that_sent_the_image_is_named(inference, turns):
    """The image left in a turn of the attempt (the record keeps that turn,
    even when a later turn of the same attempt refused), so the refusal
    names the route."""
    x = inference
    _codex_first(x, *turns)
    store = _store_refuses_after_the_first_row(x)
    with pytest.raises(VisualRecordRefusedAfterSend) as refused:
        await _plan(x)
    assert refused.value.attribution["provider"] == "openai:first"
    assert "openai:first" in str(refused.value) and x.posts == []
    [row] = store.rows
    assert row["metadata"]["image_transport"] == CODEX_IMAGE_URL


@pytest.mark.asyncio
async def test_the_real_codex_adapters_payload_refusal_is_not_named_as_a_send(inference, monkeypatch):
    """The same case through the real adapter: its payload check refuses
    before ``turn/start``, so the refusal names no route."""
    x = inference
    app = _real_codex_first(x, monkeypatch)
    store = _store_refuses_after_the_first_row(x)
    with pytest.raises(VisualRecordRefused) as refused:
        await _plan(x)
    assert type(refused.value) is VisualRecordRefused
    assert refused.value.reason == ATTRIBUTION_STORE_FAILING
    assert "openai:first" not in str(refused.value)
    assert all(method != "turn/start" for method, _ in app.requests) and x.posts == []
    [row] = store.rows
    assert row["metadata"]["image_transport"] == NOT_SENT
    assert row["metadata"]["refused_check"] == PAYLOAD_CARRIES_IMAGE


@pytest.mark.asyncio
async def test_a_route_that_sent_before_a_refused_codex_attempt_is_the_one_named(inference):
    """Route A sent the screenshot and failed; Codex route B refused at its
    payload check; the store then refuses route C. The refusal names A, the
    last route the image reached, not B."""
    x = inference
    x.service.providers[0]["adapter"] = _RouteRaises(RuntimeError("route down"))
    x.service.providers.append({**x.service.providers[1], "name": "openai:third", "route": "third"})
    x.service.providers[1] = {**x.service.providers[1], "adapter": _CodexAttempt("refused")}
    store = _store_refuses_after_the_first_row(x, rows=2)
    with pytest.raises(VisualRecordRefusedAfterSend) as refused:
        await _plan(x)
    assert refused.value.attribution["provider"] == "openai:first"
    assert "openai:second" not in str(refused.value) and x.posts == []
    first, second = store.rows
    assert first["metadata"]["image_transport"] != NOT_SENT
    assert second["metadata"]["image_transport"] == NOT_SENT
