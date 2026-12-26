"""The remote-inference visual fixture's checks, driven by recorded usage lines.

The live fixture (``tests/integration/test_visual_computer_remote_inference.py``)
needs a real daemon and a cloud route; these checks decide whether it passed,
so they are proven here against the exact lines the inference router logs.
"""
import json
import logging

import pytest

from kestrel_sovereign.llm import service as llm_module
from tests.integration.visual_remote_checks import (
    REMOTE_ROUTE_ADAPTERS,
    USAGE_LOGGER,
    UsageRecords,
    check_local_only_refusal,
    check_served_by,
    remote_llm_config,
    require_observable,
)

ROUTE = "openai:plan"
MODEL = "gpt-6.2-sol"


def call(provider=ROUTE, model=MODEL, success=True):
    return {"provider": provider, "model": model, "success": success, "duration_ms": 10}


@pytest.fixture
def usage():
    handler = UsageRecords()
    logger = logging.getLogger(USAGE_LOGGER)
    level = logger.level
    logger.setLevel(logging.INFO)
    logger.addHandler(handler)
    try:
        yield handler
    finally:
        logger.removeHandler(handler)
        logger.setLevel(level)


def test_usage_records_parse_the_line_the_router_logs(usage):
    # The router's own logger and format, as LLMService._log_llm_call emits it.
    line = {"provider": ROUTE, "model": MODEL, "duration_ms": 812, "success": True,
            "input_tokens": 1200, "output_tokens": 40, "session_id": None}
    llm_module.logger.info("llm.usage: %s", json.dumps(line, default=str))
    llm_module.logger.info("llm.usage log failed: %s", "unrelated")
    llm_module.logger.info("routing %s", ROUTE)
    assert usage.records == [line]
    assert llm_module.logger.name == USAGE_LOGGER


def test_usage_lines_on_another_logger_are_not_counted(usage):
    logging.getLogger("kestrel_sovereign.llm.other").info("llm.usage: %s", json.dumps(call()))
    assert usage.records == []


def test_router_still_logs_usage_in_the_parsed_format():
    # If the router changed its line, the fixture would observe nothing.
    source = open(llm_module.__file__, encoding="utf-8").read()
    assert 'logger.info("llm.usage: %s", json.dumps(usage_log, default=str))' in source
    assert '"provider": provider,' in source and '"model": model,' in source


def test_require_observable_refuses_a_silenced_logger():
    logger = logging.getLogger("tests.visual_remote_checks.silenced")
    logger.setLevel(logging.WARNING)
    with pytest.raises(AssertionError, match="cannot be observed"):
        require_observable(logger)
    logger.setLevel(logging.INFO)
    require_observable(logger)
    logger.disabled = True
    try:
        with pytest.raises(AssertionError, match="cannot be observed"):
            require_observable(logger)
    finally:
        logger.disabled = False


def test_refusal_passes_on_a_failed_plan_that_called_nothing():
    check_local_only_refusal(500, [], ROUTE)
    check_local_only_refusal(409, [call(provider="ollama:local", success=False)], ROUTE)


def test_refusal_fails_when_planning_succeeded():
    with pytest.raises(AssertionError, match="succeeded while processing was local-only"):
        check_local_only_refusal(200, [], ROUTE)


@pytest.mark.parametrize("success", [True, False])
def test_refusal_fails_when_the_remote_route_was_called(success):
    with pytest.raises(AssertionError, match="called the remote route openai:plan"):
        check_local_only_refusal(500, [call(success=success)], ROUTE)


def test_served_by_passes_when_every_call_names_route_and_model():
    check_served_by([call(success=False), call()], ROUTE, MODEL)


def test_served_by_fails_without_calls():
    with pytest.raises(AssertionError, match="no inference call"):
        check_served_by([], ROUTE, MODEL)


@pytest.mark.parametrize("other", [call(provider="openai:api"), call(provider="ollama:local"),
                                   call(model="gpt-6.3-astra"), {"success": True}])
def test_served_by_fails_when_any_call_went_elsewhere(other):
    with pytest.raises(AssertionError, match="something other than openai:plan/gpt-6.2-sol"):
        check_served_by([call(), other], ROUTE, MODEL)


def test_served_by_fails_when_no_call_succeeded():
    with pytest.raises(AssertionError, match="no planning call"):
        check_served_by([call(success=False), call(success=None), call(success="true")], ROUTE, MODEL)


def test_remote_config_is_one_cloud_route_with_nothing_to_fall_back_to():
    assert remote_llm_config(ROUTE, MODEL) == {"route_priority": [ROUTE], "vendors": {"openai": {
        "is_cloud": True, "routes": {"plan": {"adapter": REMOTE_ROUTE_ADAPTERS[ROUTE], "model": MODEL}}}}}


@pytest.mark.parametrize("route", ["openai:api", "openai", "ollama:local", ""])
def test_remote_config_refuses_an_unsupported_route(route):
    with pytest.raises(ValueError, match="unsupported remote route"):
        remote_llm_config(route, MODEL)


@pytest.mark.parametrize("model", ["", "  ", " gpt-6.2-sol", None])
def test_remote_config_refuses_an_unnamed_model(model):
    with pytest.raises(ValueError, match="must be named exactly"):
        remote_llm_config(ROUTE, model)


# The live fixture's own wiring, with the shared run replaced by one that
# drives its callbacks the way ``run_visual_product`` does.

class FakeResponse:
    def __init__(self, status_code):
        self.status_code, self.text = status_code, ""


class FakeAgent:
    def __init__(self):
        from kestrel_sovereign.privacy import PrivacyConfig
        self.privacy_config = PrivacyConfig()


def fake_run(*, refusal, planning, seen):
    """A run whose refusal POST and plan log the given usage lines."""
    async def run(tmp_path, monkeypatch, *, inference, custody, record, **_):
        agent = FakeAgent()
        inference.configure_agent(agent)

        class Client:
            async def post(self, url, **request):
                seen.append(agent.privacy_config.processing)
                status, calls = refusal
                for line in calls:
                    llm_module.logger.info("llm.usage: %s", json.dumps(line))
                return FakeResponse(status)

        await inference.before_plan(agent, Client(), "/plan", {"prompt": "p"})
        seen.append(agent.privacy_config.processing)
        for line in planning:
            llm_module.logger.info("llm.usage: %s", json.dumps(line))
        inference.after_plan(custody)
        record()
    return run



@pytest.fixture
def remote_opt_in(tmp_path, monkeypatch):
    evidence = tmp_path / "evidence"
    for name, value in {"KESTREL_VISUAL_TEST_REMOTE_ROUTE": ROUTE, "KESTREL_VISUAL_TEST_REMOTE_MODEL": MODEL,
                        "KESTREL_VISUAL_TEST_EVIDENCE": str(evidence),
                        "KESTREL_VISUAL_TEST_DOCKER_SOCKET": "unix:///nonexistent.sock"}.items():
        monkeypatch.setenv(name, value)
    return evidence


async def drive(tmp_path, monkeypatch, *, refusal, planning):
    from tests.integration import test_visual_computer_remote_inference as fixture
    seen = []
    monkeypatch.setattr(fixture, "run_visual_product", fake_run(refusal=refusal, planning=planning, seen=seen))
    await fixture.test_real_remote_inference_visual_product(tmp_path / "run", monkeypatch)
    return seen


@pytest.mark.asyncio
async def test_fixture_refuses_while_local_then_plans_on_cloud(tmp_path, monkeypatch, remote_opt_in):
    (tmp_path / "run").mkdir()
    seen = await drive(tmp_path, monkeypatch, refusal=(500, []), planning=[call()])
    assert seen == ["local", "cloud"]
    custody = json.loads((remote_opt_in / "custody.json").read_text())
    assert custody["local_only_refusal"] == {"status": 500, "calls": []}
    assert custody["inference_calls"] == [call()]
    assert custody["privacy_processing"] == "cloud"


@pytest.mark.asyncio
async def test_fixture_fails_when_local_only_planning_succeeds(tmp_path, monkeypatch, remote_opt_in):
    (tmp_path / "run").mkdir()
    with pytest.raises(AssertionError, match="succeeded while processing was local-only"):
        await drive(tmp_path, monkeypatch, refusal=(200, []), planning=[call()])


@pytest.mark.asyncio
async def test_fixture_fails_when_local_only_planning_reaches_the_route(tmp_path, monkeypatch, remote_opt_in):
    (tmp_path / "run").mkdir()
    with pytest.raises(AssertionError, match="called the remote route"):
        await drive(tmp_path, monkeypatch, refusal=(500, [call(success=False)]), planning=[call()])


@pytest.mark.asyncio
async def test_fixture_judges_only_the_calls_after_the_refusal(tmp_path, monkeypatch, remote_opt_in):
    # A call logged during the refusal must not count toward the plan.
    (tmp_path / "run").mkdir()
    with pytest.raises(AssertionError, match="no inference call"):
        await drive(tmp_path, monkeypatch, refusal=(500, [call(provider="ollama:local")]), planning=[])


@pytest.mark.asyncio
async def test_fixture_fails_when_the_plan_went_to_another_model(tmp_path, monkeypatch, remote_opt_in):
    (tmp_path / "run").mkdir()
    with pytest.raises(AssertionError, match="something other than"):
        await drive(tmp_path, monkeypatch, refusal=(500, []), planning=[call(model="gpt-6.3-astra")])


@pytest.mark.asyncio
async def test_fixture_refuses_an_unsupported_route_before_writing_evidence(tmp_path, monkeypatch, remote_opt_in):
    monkeypatch.setenv("KESTREL_VISUAL_TEST_REMOTE_ROUTE", "openai:api")
    (tmp_path / "run").mkdir()
    with pytest.raises(ValueError, match="unsupported remote route"):
        await drive(tmp_path, monkeypatch, refusal=(500, []), planning=[call()])
    assert not remote_opt_in.exists()
