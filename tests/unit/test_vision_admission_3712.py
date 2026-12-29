"""The strict visual gate names what it checked and what it refused (#3712).

Rulings rv-3712-2, rv-3712-3 and rv-3712-3a on #3712: every attempt that
carries a visual observation records the checks that admitted it and the image
format its request actually carried; a route the gate refuses before sending
leaves one failed row naming the failed check; a managed inference lease
without its provider's statement about the served model is refused, visibly
(#4698; the admitting statement is tested in test_lease_vision_statement_4698).

These drive the real ``LLMService``, the real lease route, the real adapters'
image formatting and the real Codex adapter against its scripted app-server.
Only the wire is replaced. No network, provider, credentials or host
configuration are involved, and nothing here shows a live model seeing pixels.
"""

from __future__ import annotations

import copy
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from kestrel_sovereign.llm.adapter import LLMResponse
from kestrel_sovereign.llm.codex_adapter import CodexAdapter, CodexAppServerError
from kestrel_sovereign.llm.image_transport import (
    ADAPTER_ATTACH,
    CODEX_CATALOG,
    CODEX_LOCAL_IMAGE,
    LEASE_MODEL_EVIDENCE,
    MODEL_DISCOVERED,
    NOT_SENT,
    OPENAI_IMAGE_URL,
    PAYLOAD_CARRIES_IMAGE,
    ROUTE_DECLARED,
    TRANSPORT_FORMAT,
    VISION_CHECKS,
    VISION_REFUSAL_TEXT,
    VisionAdmission,
)
from kestrel_sovereign.llm.model_cache import get_shared_model_cache
from kestrel_sovereign.llm.model_discovery import ModelInfo
from kestrel_sovereign.llm.openai_adapter import OpenAIAdapter
from kestrel_sovereign.llm.output_ceiling import attach_stop_reason
from kestrel_sovereign.llm.remote_backend import REMOTE_ROUTE_NAME
from kestrel_sovereign.llm.service import LLMServiceError, VisionAdmissionRefused
from tests.unit.test_lease_stream_images_4583 import (
    LEASE_MODEL,
    PNG,
    WITH_VISION,
    _RecordingLeaseAdapter,
)
from tests.unit.test_lease_stream_images_4583 import (
    _cold_model_cache as _cold_model_cache,  # noqa: PLC0414 - autouse fixture reexport
)
from tests.unit.test_lease_stream_images_4583 import (
    lease_service as lease_service,  # noqa: PLC0414 - fixture reexport
)

QUESTION = [{"role": "system", "content": "s"}, {"role": "user", "content": "what is shown?"}]


class _AnsweringLeaseAdapter(_RecordingLeaseAdapter):
    """The lease route's real OpenAI-compatible adapter; only the wire call is replaced."""

    async def get_response(self, *, messages, **_kwargs):
        self.sent.append(copy.deepcopy(list(messages)))
        return _answer()


class _NoAttachAdapter(OpenAIAdapter):
    attach_images_to_last_user_message = None


class _BlindFoldAdapter(OpenAIAdapter):
    """Declares OpenAI images, but its request builder drops them.

    ``attach_images_to_last_user_message`` then returns the messages unchanged,
    so a passed gate would send a text-only request.
    """

    def create_messages(self, user_prompt=None, images=None, **kwargs):
        return [{"role": "system", "content": "no user turn"}]

    async def get_response(self, **_kwargs):
        raise AssertionError("a request without its image reached the provider")


def _answer():
    return attach_stop_reason(LLMResponse(content="seen", input_tokens=1, output_tokens=1), "stop")


def _store(service):
    store = AsyncMock()
    service.set_observability_store(store)
    return store


def _rows(store):
    return [call.kwargs for call in store.log_llm_call.await_args_list]


def _seed(*entries):
    get_shared_model_cache().set([
        ModelInfo(id=model, display_name=model, provider=provider, supports_vision=True)
        for model, provider in entries
    ])


def _refusal(excinfo):
    refusal = excinfo.value
    assert type(refusal) is VisionAdmissionRefused
    assert str(refusal) == VISION_REFUSAL_TEXT
    return refusal


# --- the gate's checks, in order --------------------------------------------


def _gate(service, adapter, *, provider="openai:api", model="vision-model", capabilities=None):
    admission = VisionAdmission()
    messages = service._required_image_messages(
        adapter, copy.deepcopy(QUESTION), [PNG], provider, model, capabilities, admission=admission,
    )
    return admission, messages


@pytest.mark.asyncio
@pytest.mark.parametrize(("capabilities", "checks"), [
    (None, [TRANSPORT_FORMAT, ADAPTER_ATTACH, MODEL_DISCOVERED]),
    ({"supports_vision": True}, [ROUTE_DECLARED, TRANSPORT_FORMAT, ADAPTER_ATTACH, MODEL_DISCOVERED]),
], ids=["route-silent", "route-declares"])
async def test_an_admitted_attempt_lists_only_the_checks_that_ran(lease_service, capabilities, checks):
    # rv-3712-2 condition 1: a route that declares nothing was not checked.
    _seed(("vision-model", "openai"))
    admission, messages = _gate(lease_service.service, OpenAIAdapter(), capabilities=capabilities)
    assert admission.checks == checks and admission.refused_check is None
    assert any(part.get("type") == "image_url" for part in messages[-1]["content"])


@pytest.mark.asyncio
@pytest.mark.parametrize(("case", "failed", "passed"), [
    ("route-says-no", ROUTE_DECLARED, []),
    ("unknown-format", TRANSPORT_FORMAT, [ROUTE_DECLARED]),
    ("no-attach", ADAPTER_ATTACH, [ROUTE_DECLARED, TRANSPORT_FORMAT]),
    ("discovery-silent", MODEL_DISCOVERED, [ROUTE_DECLARED, TRANSPORT_FORMAT, ADAPTER_ATTACH]),
])
async def test_a_refusal_names_the_first_check_that_failed(lease_service, case, failed, passed):
    # rv-3712-3a Q1 condition 4: one value per gate condition, the first
    # failing one in evaluation order, with the checks that passed before it.
    _seed() if case == "discovery-silent" else _seed(("vision-model", "openai"))
    capabilities = {"supports_vision": case != "route-says-no"}
    if case == "unknown-format":
        capabilities["vision_input_mode"] = "a-format-nothing-here-builds"
    adapter = _NoAttachAdapter() if case == "no-attach" else OpenAIAdapter()
    with pytest.raises(VisionAdmissionRefused) as excinfo:
        _gate(lease_service.service, adapter, capabilities=capabilities)
    refusal = _refusal(excinfo)
    assert (refusal.check, list(refusal.passed)) == (failed, passed)


@pytest.mark.asyncio
async def test_a_lease_is_refused_without_reading_the_shared_model_cache(lease_service):
    # rv-3712-3 condition 2: another vendor's entry, or one naming no vendor,
    # for the lease model's id must not admit the lease.
    _seed((LEASE_MODEL, None), (LEASE_MODEL, "openai"))
    service = lease_service.service
    service._discovered_model_supports_vision = Mock(side_effect=AssertionError("cache consulted"))
    with pytest.raises(VisionAdmissionRefused) as excinfo:
        _gate(service, OpenAIAdapter(), provider=REMOTE_ROUTE_NAME, model=LEASE_MODEL,
              capabilities={"supports_vision": True})
    refusal = _refusal(excinfo)
    assert (refusal.check, list(refusal.passed)) == (
        LEASE_MODEL_EVIDENCE, [ROUTE_DECLARED, TRANSPORT_FORMAT, ADAPTER_ATTACH])


@pytest.mark.asyncio
async def test_a_gate_that_runs_again_reports_only_its_last_run(lease_service):
    # A refreshed Codex prompt turn re-renders its attempt through the gate
    # with the same admission record; the checks are not counted twice.
    _seed(("vision-model", "openai"))
    admission = VisionAdmission()
    for _ in range(2):
        lease_service.service._required_image_messages(
            OpenAIAdapter(), copy.deepcopy(QUESTION), [PNG], "openai:api", "vision-model",
            {"supports_vision": True}, admission=admission,
        )
    assert admission.checks == [ROUTE_DECLARED, TRANSPORT_FORMAT, ADAPTER_ATTACH, MODEL_DISCOVERED]


@pytest.mark.asyncio
async def test_codex_leaves_its_model_check_to_its_own_attempt(lease_service):
    # rv-3712-2 condition 4: the gate knows nothing about the model Codex
    # selects, so it records only what it checked.
    admission, messages = _gate(lease_service.service, CodexAdapter(), capabilities={"supports_vision": True})
    assert admission.checks == [ROUTE_DECLARED, TRANSPORT_FORMAT, ADAPTER_ATTACH]
    assert messages == QUESTION


def test_a_refusal_carries_only_enumerated_checks():
    # rv-3712-3a Q2 condition 1: no content in the exception.
    with pytest.raises(ValueError):
        VisionAdmissionRefused("model said no", ())
    with pytest.raises(ValueError):
        VisionAdmissionRefused(ROUTE_DECLARED, ("prompt text",))
    refusal = VisionAdmissionRefused(MODEL_DISCOVERED, (ROUTE_DECLARED,))
    assert vars(refusal) == {"check": MODEL_DISCOVERED, "passed": (ROUTE_DECLARED,)}
    assert refusal.args == (VISION_REFUSAL_TEXT,)


# --- the managed lease route ------------------------------------------------


async def _vision_lease(lease_service):
    await lease_service.activate(WITH_VISION)
    adapter = _AnsweringLeaseAdapter()
    lease_service.service._remote_adapter = adapter
    return adapter


@pytest.mark.asyncio
async def test_a_lease_visual_call_is_refused_by_name_and_sends_nothing(lease_service, caplog):
    # rv-3712-3 conditions 2 to 4 and rv-3712-3a: refused before sending,
    # even with cache entries that would admit the model id elsewhere; the
    # caller gets the typed refusal, not "private inference route failed";
    # the remote client is never called and no other route is tried.
    _seed((LEASE_MODEL, None), (LEASE_MODEL, "openai"))
    service = lease_service.service
    adapter = await _vision_lease(lease_service)
    store = _store(service)
    service._record_model_usage = AsyncMock()
    service._metering_callback = AsyncMock()
    caplog.set_level("INFO", logger="kestrel_sovereign.llm.service")
    with pytest.raises(VisionAdmissionRefused) as excinfo:
        await service.generate_with_messages(messages=copy.deepcopy(QUESTION), images=[PNG])
    refusal = _refusal(excinfo)
    assert refusal.check == LEASE_MODEL_EVIDENCE
    assert adapter.sent == [] and lease_service.cloud.calls == 0
    assert service.get_backend_status()["last_remote_error"] == "vision_admission_refused"
    # rv-3712-3a Q1: one row, through the failed-attempt path, naming the
    # refused route; no dispatch line and no attempt_id; nothing billed.
    (row,) = _rows(store)
    assert (row["provider"], row["model"], row["success"]) == (REMOTE_ROUTE_NAME, LEASE_MODEL, False)
    assert row["error_message"] == VISION_REFUSAL_TEXT
    assert row["error_message"] != service._managed_remote_failure_message
    assert (row["input_tokens"], row["output_tokens"]) == (None, None)
    metadata = row["metadata"]
    assert metadata["image_transport"] == NOT_SENT
    assert metadata["vision_admission"] == [ROUTE_DECLARED, TRANSPORT_FORMAT, ADAPTER_ATTACH]
    assert metadata["refused_check"] == LEASE_MODEL_EVIDENCE
    assert metadata["usage_available"] is False
    assert "attempt_id" not in metadata
    assert not [r for r in caplog.records if r.getMessage().startswith("llm.dispatch: ")]
    assert len([r for r in caplog.records if r.getMessage().startswith("llm.usage: ")]) == 1
    service._record_model_usage.assert_not_awaited()
    service._metering_callback.assert_not_called()


@pytest.mark.asyncio
async def test_a_lease_refusal_leaves_the_lease_serving_text(lease_service):
    # rv-3712-3a Q2 condition 4: a refusal is not a route fault.
    service = lease_service.service
    adapter = await _vision_lease(lease_service)
    with pytest.raises(VisionAdmissionRefused):
        await service.generate_with_messages(messages=copy.deepcopy(QUESTION), images=[PNG])
    assert service.get_backend_status()["remote_active"] is True
    response = await service.generate_with_messages(messages=copy.deepcopy(QUESTION), tools=[])
    assert response.content == "seen" and len(adapter.sent) == 1
    assert lease_service.cloud.calls == 0


@pytest.mark.asyncio
async def test_a_lease_route_failure_still_reads_as_the_route_failing(lease_service):
    # Only the gate's own refusal is raised as itself (rv-3712-3a Q2
    # condition 2). Every other error on the lease stays the generic failure.
    service = lease_service.service
    adapter = await _vision_lease(lease_service)
    adapter.get_response = AsyncMock(side_effect=RuntimeError("upstream text"))
    with pytest.raises(LLMServiceError) as excinfo:
        await service.generate_with_messages(messages=copy.deepcopy(QUESTION))
    assert type(excinfo.value) is LLMServiceError
    assert str(excinfo.value) == service._managed_remote_failure_message
    assert service.get_backend_status()["last_remote_error"] == "RuntimeError"


@pytest.mark.asyncio
async def test_a_prepared_lease_attempt_goes_through_the_same_gate(lease_service, monkeypatch):
    # rv-3712-2 condition 3: the attempt formatter's branch is held to the
    # same gate and the same record as the plain fold.
    from tests.unit.test_lease_stream_images_4583 import _turn_formatter

    prepare_attempt, seen = _turn_formatter(monkeypatch, 1_000_000)
    service = lease_service.service
    adapter = await _vision_lease(lease_service)
    store = _store(service)
    with pytest.raises(VisionAdmissionRefused) as excinfo:
        await service.generate_with_messages(
            messages=copy.deepcopy(QUESTION), images=[PNG], prepare_attempt=prepare_attempt)
    assert _refusal(excinfo).check == LEASE_MODEL_EVIDENCE
    assert [options["attempt"].route for options in seen] == [REMOTE_ROUTE_NAME]
    assert adapter.sent == [] and lease_service.cloud.calls == 0
    (row,) = _rows(store)
    assert row["metadata"]["refused_check"] == LEASE_MODEL_EVIDENCE and "attempt_id" not in row["metadata"]


# --- the provider walk --------------------------------------------------------


def _route(name, adapter, *, model="vision-model"):
    return {"name": name, "vendor": "openai", "route": name.split(":", 1)[1], "model": model,
            "client": AsyncMock(), "adapter": adapter, "is_cloud": True, "is_local": False,
            "base_url": None, "capabilities": {"supports_vision": True}}


@pytest.mark.asyncio
async def test_a_request_that_lost_its_image_is_refused_before_sending(lease_service):
    # rv-3712-2 condition 3: a passed gate is not proof the image went out.
    _seed(("vision-model", "openai"))
    service = lease_service.service
    service.providers = [_route("openai:api", _BlindFoldAdapter())]
    store = _store(service)
    with pytest.raises(LLMServiceError):
        await service.generate_with_messages(messages=copy.deepcopy(QUESTION), images=[PNG])
    (row,) = _rows(store)
    assert (row["provider"], row["success"]) == ("openai:api", False)
    metadata = row["metadata"]
    assert metadata["refused_check"] == PAYLOAD_CARRIES_IMAGE
    assert metadata["vision_admission"] == [ROUTE_DECLARED, TRANSPORT_FORMAT, ADAPTER_ATTACH, MODEL_DISCOVERED]
    assert metadata["image_transport"] == NOT_SENT and "attempt_id" not in metadata


class _AnsweringOpenAIAdapter(OpenAIAdapter):
    def __init__(self):
        super().__init__()
        self.sent = []

    async def get_response(self, *, messages, **_kwargs):
        self.sent.append(copy.deepcopy(list(messages)))
        return _answer()


@pytest.mark.asyncio
async def test_a_refused_route_and_the_route_that_answered_each_leave_their_row(lease_service):
    # rv-3712-2 conditions 1, 2 and 5: the refused route reports not_sent and
    # its failed check; the answering route reports the format its request
    # carried and every check that admitted it, on the row and the response.
    _seed(("vision-model", "openai"))
    service = lease_service.service
    blind = _route("openai:api", _NoAttachAdapter())
    answering = _AnsweringOpenAIAdapter()
    service.providers = [blind, _route("openai:second", answering)]
    service.config["route_priority"] = ["openai:api", "openai:second"]
    store = _store(service)
    response = await service.generate_with_messages(messages=copy.deepcopy(QUESTION), images=[PNG], tools=[])
    refused, answered = _rows(store)
    assert (refused["provider"], refused["success"]) == ("openai:api", False)
    assert refused["metadata"]["refused_check"] == ADAPTER_ATTACH
    assert refused["metadata"]["vision_admission"] == [ROUTE_DECLARED, TRANSPORT_FORMAT]
    assert "attempt_id" not in refused["metadata"]
    assert (answered["provider"], answered["success"]) == ("openai:second", True)
    checks = [ROUTE_DECLARED, TRANSPORT_FORMAT, ADAPTER_ATTACH, MODEL_DISCOVERED, PAYLOAD_CARRIES_IMAGE]
    assert answered["metadata"]["image_transport"] == OPENAI_IMAGE_URL
    assert answered["metadata"]["vision_admission"] == checks
    assert "refused_check" not in answered["metadata"] and "attempt_id" in answered["metadata"]
    assert (response.image_transport, response.vision_admission) == (OPENAI_IMAGE_URL, checks)
    assert any(part.get("type") == "image_url" for part in answering.sent[0][-1]["content"])


@pytest.mark.asyncio
async def test_a_refusal_raised_inside_an_attempt_is_recorded_once(lease_service):
    # A refreshed Codex prompt turn re-runs the gate inside its attempt. That
    # attempt records the refusal with its attempt_id; the walk must not add
    # a second, dispatch-less row for the same refusal.
    _seed(("vision-model", "openai"))
    service = lease_service.service

    class RegatingAdapter(OpenAIAdapter):
        async def get_response(self, *, messages, **_kwargs):
            raise VisionAdmissionRefused(MODEL_DISCOVERED, (ROUTE_DECLARED,))

    service.providers = [_route("openai:api", RegatingAdapter())]
    store = _store(service)
    with pytest.raises(LLMServiceError):
        await service.generate_with_messages(messages=copy.deepcopy(QUESTION), images=[PNG])
    (row,) = _rows(store)
    assert "attempt_id" in row["metadata"]


# --- the Codex attempt --------------------------------------------------------


def _codex_service(llm_service, plan_accepts_images):
    from tests.unit.test_codex_adapter import _TEXT_TURN, _adapter_with

    adapter = _adapter_with(_TEXT_TURN)
    app = adapter._client
    app.aclose = AsyncMock()
    original_request = app.request

    async def request(method, params=None, **kwargs):
        if method == "model/list":
            app.requests.append((method, params))
            return {"data": [{"model": "live-plan-model", "isDefault": True,
                              "inputModalities": ["text", "image"] if plan_accepts_images else ["text"]}]}
        return await original_request(method, params, **kwargs)

    app.request = request
    llm_service.providers = [{
        **llm_service.providers[0], "name": "openai:plan", "route": "plan",
        "model": "auto", "adapter": adapter, "client": None,
        "capabilities": {"supports_vision": True},
    }]
    llm_service._track_model_usage = AsyncMock()
    return app


@pytest.mark.asyncio
@pytest.mark.parametrize("plan_accepts_images", [True, False])
async def test_the_codex_attempt_records_the_model_it_checked_and_what_it_sent(lease_service, plan_accepts_images):
    # rv-3712-2 condition 4 and rv-3712-3a's closing note: Codex checks the
    # model it selected inside its own attempt, which has an attempt_id and
    # leaves exactly one row, refused or not.
    service = lease_service.service
    app = _codex_service(service, plan_accepts_images)
    store = _store(service)
    arguments = {"messages": [{"role": "user", "content": "describe the image"}], "images": [PNG],
                 "model_override": "openai:plan/auto"}
    gate = [ROUTE_DECLARED, TRANSPORT_FORMAT, ADAPTER_ATTACH]
    if plan_accepts_images:
        response = await service.generate_with_messages(**arguments, tools=[])
        checks = [*gate, CODEX_CATALOG, PAYLOAD_CARRIES_IMAGE]
        assert (response.image_transport, response.vision_admission) == (CODEX_LOCAL_IMAGE, checks)
        turn = next(params for method, params in app.requests if method == "turn/start")
        assert any(part["type"] == "localImage" for part in turn["input"])
    else:
        with pytest.raises(LLMServiceError):
            await service.generate_with_messages(**arguments)
        assert all(method != "turn/start" for method, _ in app.requests)
    (row,) = _rows(store)
    metadata = row["metadata"]
    assert "attempt_id" in metadata and row["success"] is plan_accepts_images
    if plan_accepts_images:
        assert (metadata["image_transport"], metadata["vision_admission"]) == (CODEX_LOCAL_IMAGE, checks)
        assert "refused_check" not in metadata
    else:
        assert (metadata["image_transport"], metadata["vision_admission"]) == (NOT_SENT, gate)
        assert metadata["refused_check"] == CODEX_CATALOG


@pytest.mark.asyncio
async def test_a_prepared_codex_turn_is_refused_by_name_before_dispatch(lease_service):
    # With an attempt formatter, the catalog check runs before dispatch, so
    # the walk records it: no attempt_id, nothing sent, the formatter unused.
    service = lease_service.service
    app = _codex_service(service, plan_accepts_images=False)
    store = _store(service)
    prepare_attempt = AsyncMock()
    with pytest.raises(LLMServiceError):
        await service.generate_with_messages(
            messages=[{"role": "user", "content": "describe the image"}], images=[PNG],
            model_override="openai:plan/auto", prepare_attempt=prepare_attempt,
        )
    prepare_attempt.assert_not_awaited()
    assert all(method != "turn/start" for method, _ in app.requests)
    (row,) = _rows(store)
    metadata = row["metadata"]
    assert (metadata["refused_check"], metadata["image_transport"]) == (CODEX_CATALOG, NOT_SENT)
    assert metadata["vision_admission"] == [ROUTE_DECLARED, TRANSPORT_FORMAT, ADAPTER_ATTACH]
    assert "attempt_id" not in metadata


@pytest.mark.asyncio
async def test_a_codex_turn_that_would_drop_its_image_is_refused_before_turn_start(monkeypatch):
    # The app-server input is what reaches the model. Materializing drops a
    # corrupt inline image to save the text turn; a strict attempt refuses
    # instead. The drop is induced at that seam: an image the service hands
    # over is always re-encoded, so no input here can be corrupt by then.
    from kestrel_sovereign.llm import codex_adapter as module
    from tests.unit.test_codex_adapter import _TEXT_TURN, _adapter_with

    materialize = module._materialize_app_server_data_images

    def drop_images(request_input, **kwargs):
        return materialize([item for item in request_input if item.get("type") != "image"], **kwargs)

    monkeypatch.setattr(module, "_materialize_app_server_data_images", drop_images)

    adapter = _adapter_with(_TEXT_TURN)
    app = adapter._client
    original_request = app.request

    async def request(method, params=None, **kwargs):
        if method == "model/list":
            app.requests.append((method, params))
            return {"data": [{"model": "live-plan-model", "isDefault": True, "inputModalities": ["text", "image"]}]}
        return await original_request(method, params, **kwargs)

    app.request = request
    admission = VisionAdmission()
    with pytest.raises(CodexAppServerError, match=VISION_REFUSAL_TEXT):
        await adapter.get_response(
            None, "auto", [{"role": "user", "content": "describe the image"}],
            session_id="vision-3712", eager_images=[PNG],
            require_images=True, image_admission=admission,
        )
    assert all(method != "turn/start" for method, _ in app.requests)
    assert admission.record() == {"image_transport": NOT_SENT, "vision_admission": [CODEX_CATALOG],
                                  "refused_check": PAYLOAD_CARRIES_IMAGE}
    # The thread this turn opened holds none of the session's history.
    assert "vision-3712" not in adapter._session_threads


@pytest.mark.asyncio
async def test_a_retried_codex_turn_reports_only_its_own_findings():
    # The retry wrapper runs the turn again with the same admission record:
    # each run starts from nothing sent and replaces the last run's checks.
    from tests.unit.test_codex_adapter import _TEXT_TURN, _adapter_with

    admission = VisionAdmission()
    admission.start()
    admission.passed(ROUTE_DECLARED)
    for session in ("first-3712", "second-3712"):
        adapter = _adapter_with(_TEXT_TURN)
        app = adapter._client
        original_request = app.request

        async def request(method, params=None, *, app=app, original_request=original_request, **kwargs):
            if method == "model/list":
                app.requests.append((method, params))
                return {"data": [{"model": "live-plan-model", "isDefault": True,
                                  "inputModalities": ["text", "image"]}]}
            return await original_request(method, params, **kwargs)

        app.request = request
        await adapter.get_response(
            None, "auto", [{"role": "user", "content": "describe the image"}], session_id=session,
            eager_images=[PNG], require_images=True, image_admission=admission,
        )
    assert admission.record() == {"image_transport": CODEX_LOCAL_IMAGE,
                                  "vision_admission": [ROUTE_DECLARED, CODEX_CATALOG, PAYLOAD_CARRIES_IMAGE]}


def _pin_plan_turn_cap(monkeypatch, cap=20_480):
    """Give the ``openai:plan`` route a known per-turn cap.

    The Codex adapter retries an idle stall once only when it can tell the
    payload was under that cap; with no cap configured (as in CI) it raises
    the first stall unretried. A test of the retry pins one, so it runs the
    retry wherever it runs.
    """
    from kestrel_sovereign.llm.model_catalog import get_catalog_service

    catalog = get_catalog_service()
    configured = catalog.get_route_context_cap
    monkeypatch.setattr(catalog, "get_route_context_cap",
                        lambda model_id: cap if model_id == "openai:plan" else configured(model_id))


class _StallingAppServer:
    """The scripted app-server, whose first turn stalls after ``turn/start``.

    The stall is the idle timeout under the cap with no events, which the
    retry wrapper retries on a fresh thread. ``second_turn`` then decides how
    the second turn ends before it sends anything.
    """

    def __init__(self, second_turn):
        from tests.unit.test_codex_adapter import _TEXT_TURN, _FakeAppServer

        self.app = _FakeAppServer(_TEXT_TURN)
        self.turns = []
        self.second_turn = second_turn
        self.model_lists = 0
        original_request = self.app.request

        async def request(method, params=None, **kwargs):
            if method == "model/list":
                self.model_lists += 1
                self.app.requests.append((method, params))
                modalities = ["text"] if self.second_turn == "catalog" and self.turns else ["text", "image"]
                return {"data": [{"model": "live-plan-model", "isDefault": True, "inputModalities": modalities}]}
            if method == "thread/start" and self.turns and self.second_turn == "thread":
                from kestrel_sovereign.llm.codex_app_server import CodexAppServerError

                raise CodexAppServerError("thread/start failed on the wedged app-server")
            if method == "turn/start":
                self.turns.append([item["type"] for item in params["input"]])
            return await original_request(method, params, **kwargs)

        async def iter_turn_events(sink, **_kwargs):
            from kestrel_sovereign.llm.codex_app_server import (
                CodexAppServerTransportError,
            )

            error = CodexAppServerTransportError("turn idle for 120s with no completion")
            error.exceeds_cap = False
            raise error
            yield  # pragma: no cover - makes this an async generator

        self.app.request = request
        self.app.iter_turn_events = iter_turn_events


@pytest.mark.asyncio
@pytest.mark.parametrize("second_turn", ["thread", "catalog"])
async def test_a_retried_turn_that_sends_nothing_keeps_what_the_first_turn_sent(monkeypatch, second_turn):
    # Opus review 5 (P2): the first turn sends the screenshot and stalls; the
    # retry fails, or is refused at the catalog, before sending. The attempt
    # did send the image, so its record says so and claims no refusal, which
    # would also have hidden the stall from the health check.
    from kestrel_sovereign.llm import codex_adapter as module
    from kestrel_sovereign.llm.codex_app_server import CodexAppServerError

    monkeypatch.setattr(module, "_codex_retry_wait_seconds", lambda: 0.0)
    _pin_plan_turn_cap(monkeypatch)
    server = _StallingAppServer(second_turn)
    adapter = CodexAdapter()
    adapter._client = server.app
    admission = VisionAdmission()
    admission.start()
    admission.passed(ROUTE_DECLARED)
    with pytest.raises(CodexAppServerError):
        await adapter.get_response(
            None, "auto", [{"role": "user", "content": "describe the image"}], session_id="retry-3712",
            eager_images=[PNG], require_images=True, image_admission=admission,
        )
    assert server.model_lists == 2, "the stalled turn was not retried"
    assert server.turns == [["text", "localImage"]]  # the first turn sent it; the retry sent nothing
    assert admission.record() == {"image_transport": CODEX_LOCAL_IMAGE,
                                  "vision_admission": [ROUTE_DECLARED, CODEX_CATALOG, PAYLOAD_CARRIES_IMAGE]}


def test_an_attempt_that_never_reached_its_payload_reports_not_sent():
    admission = VisionAdmission()
    admission.start()
    assert admission.record()["image_transport"] == "unknown"  # no adapter took the attempt
    admission.begin_attempt()
    assert admission.record()["image_transport"] == NOT_SENT


# --- where the refusal is read ----------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("privacy_mode", ["normal", "ephemeral", "isolated"])
async def test_the_store_keeps_the_refused_check_in_every_privacy_mode(tmp_path, privacy_mode):
    # Health reads it to tell a refusal from a route fault, so it survives
    # the metadata gate as an enumerated value; anything else does not.
    from kestrel_sovereign.a2a.stores.unified.observability_store import (
        ObservabilityStore,
    )
    from kestrel_sovereign.privacy import get_privacy_preset
    from kestrel_sovereign.storage.db.sqlite import SQLiteBackend

    backend = SQLiteBackend(str(tmp_path / "observability.db"))
    await backend.connect()
    store = ObservabilityStore(backend)
    await store.initialize()
    store.set_privacy_config_provider(lambda: get_privacy_preset(privacy_mode))
    try:
        for check in (LEASE_MODEL_EVIDENCE, "REFUSAL-TEXT-SENTINEL"):
            await store.log_llm_call(provider=REMOTE_ROUTE_NAME, model=LEASE_MODEL, duration_ms=0, success=False,
                                     metadata={"refused_check": check, "note": "CONTENT-SENTINEL"})
        (kept, dropped) = [row.metadata for row in reversed(await store.query_llm_calls(limit=10))]
    finally:
        await store.close()
    assert kept["refused_check"] == LEASE_MODEL_EVIDENCE
    if privacy_mode != "normal":
        # Gated: only the enumerated value is carried past the gate.
        assert "CONTENT-SENTINEL" not in str(kept)
        assert "REFUSAL-TEXT-SENTINEL" not in str(dropped)


@pytest.mark.asyncio
async def test_caller_metadata_cannot_claim_a_refusal(lease_service):
    # Health sets a refused row aside, so only the gate may mark one.
    from kestrel_sovereign.llm.invocation_context import LLMInvocationContext

    service = lease_service.service
    store = _store(service)
    forged = {"refused_check": LEASE_MODEL_EVIDENCE, "image_transport": NOT_SENT, "vision_admission": []}
    await service._finalize_failed_invocation(
        "openai:api", "m", path="generate", invocation_context=LLMInvocationContext(),
        duration_ms=1, error=RuntimeError("route down"), metadata=forged,
    )
    (row,) = _rows(store)
    assert not set(forged) & set(row["metadata"])


def _call(event_id, at, success, **metadata):
    return SimpleNamespace(event_id=event_id, model=LEASE_MODEL, success=success, timestamp=at, metadata=metadata)


@pytest.mark.parametrize("lease", [None, "lease-3712"], ids=["provider-route", "lease-route"])
def test_health_does_not_read_a_refusal_as_the_route_failing(lease):
    # rv-3712-3a Q1 condition 7: health is the one reader that judges a route
    # from failed rows; a refusal reached no provider.
    from kestrel_sovereign.features.health.checks import (
        ROUTE_FAILING,
        ROUTE_OK,
        _judge_route_rows,
        _RouteRows,
    )

    now = datetime.now(UTC)
    owner = {"inference_lease_id": lease} if lease else {}
    answered = _call("a", now - timedelta(minutes=2), True, **owner)
    refused = _call("r", now, False, refused_check=LEASE_MODEL_EVIDENCE, **owner)
    assert _judge_route_rows(_RouteRows(rows=(refused, answered), capped=False), lease).state == ROUTE_OK
    # The same failure without an enumerated check is a route fault.
    for metadata in ({}, {"refused_check": "not-a-check"}):
        failed = _call("f", now, False, **metadata, **owner)
        assert _judge_route_rows(_RouteRows(rows=(failed, answered), capped=False), lease).state == ROUTE_FAILING


def test_every_check_has_a_plan_message():
    from kestrel_sovereign.visual_computer.inference import _VISION_REFUSALS

    assert set(_VISION_REFUSALS) == VISION_CHECKS
    assert len(set(_VISION_REFUSALS.values())) == len(VISION_CHECKS)
