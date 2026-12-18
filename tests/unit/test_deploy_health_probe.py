"""Contract tests for the shared deployment health probe."""

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from kestrel_sovereign.features.deploy.core import DeployManagerCore
from kestrel_sovereign.features.deploy.models import ReadinessStatus
from kestrel_sovereign.features.deploy.providers._health import (
    STRICT_HEALTH_STATUS,
    build_health_url,
    classify_health_failure,
    probe_http_health,
    strict_readiness_gate,
)
from kestrel_sovereign.features.deploy.providers.azure_container import (
    AzureContainerProvider,
)
from kestrel_sovereign.features.deploy.providers.base import DeployProvider
from kestrel_sovereign.features.deploy.providers.cloudrun import CloudRunProvider


@pytest.mark.parametrize(
    ("service_url", "path", "expected"),
    [
        ("https://agent.example", "/health", "https://agent.example/health"),
        ("https://agent.example/", "health", "https://agent.example/health"),
        ("https://agent.example///", "//ready", "https://agent.example/ready"),
        ("https://agent.example/app/", "", "https://agent.example/app"),
    ],
)
def test_build_health_url_normalizes_boundary_slashes(
    service_url: str, path: str, expected: str
) -> None:
    assert build_health_url(service_url, path) == expected


@pytest.mark.parametrize(
    ("status_code", "healthy"),
    [(200, True), (301, True), (399, True), (400, False), (503, False)],
)
async def test_probe_classifies_status_and_uses_monotonic_elapsed_time(
    status_code: int, healthy: bool
) -> None:
    response = httpx.Response(status_code)

    with (
        patch("httpx.AsyncClient") as client_class,
        patch(
            "kestrel_sovereign.features.deploy.providers._health.monotonic",
            side_effect=[50.0, 50.25],
        ),
    ):
        client_class.return_value.__aenter__.return_value.get = AsyncMock(
            return_value=response
        )

        result = await probe_http_health(
            "https://agent.example/", path="/ready", timeout=3.0
        )

    assert result == {
        "healthy": healthy,
        "status_code": status_code,
        "response_time": 0.25,
    }
    client_class.assert_called_once_with(timeout=3.0)
    client_class.return_value.__aenter__.return_value.get.assert_awaited_once_with(
        "https://agent.example/ready"
    )


async def test_probe_translates_request_error_without_fabricating_timing() -> None:
    with patch("httpx.AsyncClient") as client_class:
        client_class.return_value.__aenter__.return_value.get = AsyncMock(
            side_effect=ValueError("Invalid URL")
        )

        result = await probe_http_health("not a URL")

    assert result == {
        "healthy": False,
        "status_code": None,
        "response_time": None,
        "error": "Invalid URL",
        "error_type": "ValueError",
    }


@pytest.mark.parametrize("slow_phase", ["request", "client_exit"])
async def test_probe_deadline_covers_complete_http_lifecycle(
    slow_phase: str,
) -> None:
    response = MagicMock(status_code=200)

    async def wait_forever(*_args: object) -> None:
        await asyncio.sleep(3600)

    with patch("httpx.AsyncClient") as client_class:
        client = client_class.return_value
        entered_client = client.__aenter__.return_value
        entered_client.get = AsyncMock(return_value=response)
        if slow_phase == "request":
            entered_client.get.side_effect = wait_forever
        else:
            client.__aexit__.side_effect = wait_forever

        result = await probe_http_health("https://agent.example", timeout=0.01)

    assert result == {
        "healthy": False,
        "status_code": None,
        "response_time": None,
        "error": "TimeoutError",
        "error_type": "TimeoutError",
    }


async def test_probe_never_consumes_caller_cancellation() -> None:
    with patch("httpx.AsyncClient") as client_class:
        client_class.return_value.__aenter__.return_value.get = AsyncMock(
            side_effect=asyncio.CancelledError
        )

        with pytest.raises(asyncio.CancelledError):
            await probe_http_health("https://agent.example")


def test_cloud_providers_share_the_default_health_contract() -> None:
    assert CloudRunProvider.health_check is DeployProvider.health_check
    assert AzureContainerProvider.health_check is DeployProvider.health_check


async def test_default_provider_logs_whenever_probe_returns_an_error_key(
    caplog: pytest.LogCaptureFixture,
) -> None:
    provider = CloudRunProvider.__new__(CloudRunProvider)
    probe = AsyncMock(
        return_value={
            "healthy": False,
            "status_code": None,
            "response_time": None,
            "error": "",
        }
    )

    with (
        caplog.at_level(
            "WARNING",
            logger="kestrel_sovereign.features.deploy.providers.base",
        ),
        patch(
            "kestrel_sovereign.features.deploy.providers.base.probe_http_health",
            probe,
        ),
    ):
        result = await provider.health_check("https://agent.example")

    assert result["error"] == ""
    assert "Health check failed:" in caplog.text


async def test_readiness_polling_delegates_custom_path_to_shared_probe() -> None:
    manager = DeployManagerCore.__new__(DeployManagerCore)
    manager.health_check_timeout = 120
    manager.health_check_path = "readyz"
    probe = AsyncMock(
        return_value={
            "healthy": True,
            "status_code": 204,
            "response_time": 0.01,
        }
    )

    with patch("kestrel_sovereign.features.deploy.core.probe_http_health", probe):
        check = await manager._verify_health("https://agent.example/", timeout=5)
        assert check.ready

    probe.assert_awaited_once()
    assert probe.await_args.args == ("https://agent.example/",)
    assert probe.await_args.kwargs["path"] == "readyz"
    assert 0 < probe.await_args.kwargs["timeout"] <= 5


async def test_readiness_rejects_a_healthy_response_received_after_deadline() -> None:
    manager = DeployManagerCore.__new__(DeployManagerCore)
    manager.health_check_timeout = 120
    manager.health_check_path = "/health"
    now = 100.0

    async def late_success(*_args: object, **_kwargs: object) -> dict[str, object]:
        nonlocal now
        now = 106.0
        return {
            "healthy": True,
            "status_code": 200,
            "response_time": 6.0,
        }

    with (
        patch(
            "kestrel_sovereign.features.deploy.core.monotonic",
            side_effect=lambda: now,
        ),
        patch(
            "kestrel_sovereign.features.deploy.core.probe_http_health",
            side_effect=late_success,
        ),
    ):
        check = await manager._verify_health("https://agent.example", timeout=5)
    assert check.status is ReadinessStatus.UNREADY
    assert check.failure == "deadline_exceeded"


async def test_readiness_backoff_cannot_sleep_past_deadline() -> None:
    manager = DeployManagerCore.__new__(DeployManagerCore)
    manager.health_check_timeout = 120
    manager.health_check_path = "/health"
    now = 100.0
    sleeps: list[float] = []

    async def advance_clock(delay: float) -> None:
        nonlocal now
        sleeps.append(delay)
        now += delay

    probe = AsyncMock(
        return_value={
            "healthy": False,
            "status_code": None,
            "response_time": None,
            "error": "not ready",
        }
    )

    with (
        patch(
            "kestrel_sovereign.features.deploy.core.monotonic",
            side_effect=lambda: now,
        ),
        patch("kestrel_sovereign.features.deploy.core.asyncio.sleep", advance_clock),
        patch("kestrel_sovereign.features.deploy.core.probe_http_health", probe),
    ):
        check = await manager._verify_health(
            "https://agent.example", timeout=2, poll_interval=30
        )
    assert check.status is ReadinessStatus.UNREADY

    assert sleeps == [2.0]
    probe.assert_awaited_once_with("https://agent.example", path="/health", timeout=2.0)


async def test_readiness_polling_never_consumes_caller_cancellation() -> None:
    manager = DeployManagerCore.__new__(DeployManagerCore)
    manager.health_check_timeout = 120
    manager.health_check_path = "/health"

    with patch(
        "kestrel_sovereign.features.deploy.core.probe_http_health",
        AsyncMock(side_effect=asyncio.CancelledError),
    ):
        with pytest.raises(asyncio.CancelledError):
            await manager._verify_health("https://agent.example", timeout=5)


# ---------------------------------------------------------------------------
# The release gate (#4412 L5): required body fields and exactly 200
# ---------------------------------------------------------------------------


async def _probe_answering(response: httpx.Response, **kwargs):
    with patch("httpx.AsyncClient") as client_class:
        client_class.return_value.__aenter__.return_value.get = AsyncMock(return_value=response)
        return await probe_http_health("https://rev.example", path="/health", **kwargs)


async def test_a_body_reporting_every_required_field_is_healthy() -> None:
    response = httpx.Response(200, json={"status": "ok", "ready": True, "extra": 1})
    result = await _probe_answering(response, expect_json={"status": "ok", "ready": True})
    assert result["healthy"] is True and "body_mismatch" not in result


@pytest.mark.parametrize(
    ("body", "mismatch"),
    [
        ({"status": "degraded", "ready": True}, ["status"]),
        ({"ready": True}, ["status"]),
        ({"status": "ok", "ready": "true"}, ["ready"]),
        ({"status": "ok", "ready": 1}, ["ready"]),
        ([{"status": "ok"}], ["ready", "status"]),
        ("not json", ["ready", "status"]),
    ],
    ids=["wrong-value", "missing", "string-not-bool", "int-not-bool", "array", "text"],
)
async def test_a_body_that_misses_or_differs_is_unhealthy_naming_only_the_fields(body, mismatch) -> None:
    if body == "not json":
        response = httpx.Response(200, text="<html>secret-ish</html>")
    else:
        response = httpx.Response(200, json=body)
    result = await _probe_answering(response, expect_json={"status": "ok", "ready": True})

    assert result["healthy"] is False
    assert result["body_mismatch"] == mismatch
    failure, detail = classify_health_failure(result)
    assert failure == "body_mismatch"
    assert detail == f"HTTP 200: the health body does not report the required {', '.join(mismatch)}"
    assert "degraded" not in detail and "secret-ish" not in detail


async def test_without_expect_json_the_body_is_not_checked() -> None:
    result = await _probe_answering(httpx.Response(200, text="anything"))
    assert result == {"healthy": True, "status_code": 200, "response_time": result["response_time"]}


class _ScriptedProbe:
    def __init__(self, *answers: dict) -> None:
        self.answers = list(answers)
        self.calls: list[tuple] = []

    async def __call__(self, service_url, *, path, timeout, expect_json=None):
        self.calls.append((service_url, path, timeout, expect_json))
        return self.answers.pop(0)


def _result(status, *, healthy=None, **extra) -> dict:
    if healthy is None:
        healthy = status is not None and 200 <= status < 400
    return {"healthy": healthy, "status_code": status, "response_time": 0.01, **extra}


async def test_the_strict_gate_passes_only_on_exactly_200() -> None:
    probe = _ScriptedProbe(_result(200))
    readiness = await strict_readiness_gate(
        "https://rev.example", path="/health", attempts=3, timeout=2.0, interval=0.0,
        expect_json={"status": "ok"}, probe=probe,
    )
    assert readiness.status is ReadinessStatus.READY and readiness.attempts == 1
    assert readiness.last_status_code == STRICT_HEALTH_STATUS == 200
    assert readiness.gate == (
        "GET https://rev.example/health returns exactly 200 reporting status, "
        "within 3 attempt(s) of 2s"
    )
    assert probe.calls == [("https://rev.example", "/health", 2.0, {"status": "ok"})]


@pytest.mark.parametrize(
    ("answer", "failure"),
    [
        (_result(204), "http_status"),
        (_result(301), "http_status"),
        (_result(302), "http_status"),
        (_result(503), "http_status"),
        (_result(200, healthy=False, body_mismatch=["status"]), "body_mismatch"),
        (_result(200, healthy=False, agent_initialized=False), "agent_not_initialized"),
        (_result(None, healthy=False, error="x", error_type="ConnectError"), "probe_error"),
    ],
    ids=["204", "301", "302", "503", "body", "no-agent", "no-answer"],
)
async def test_the_strict_gate_fails_on_anything_but_200_and_the_body(answer, failure) -> None:
    probe = _ScriptedProbe(answer, answer)
    readiness = await strict_readiness_gate(
        "https://rev.example", path="/health", attempts=2, timeout=1.0, interval=0.0, probe=probe
    )
    assert readiness.status is ReadinessStatus.UNREADY
    assert readiness.attempts == 2 and len(probe.calls) == 2
    category, _detail = classify_health_failure(answer)
    assert readiness.failure == category
    if failure != "probe_error":
        assert readiness.failure == failure


async def test_the_strict_gate_passes_on_a_later_attempt() -> None:
    probe = _ScriptedProbe(_result(503), _result(200))
    readiness = await strict_readiness_gate(
        "https://rev.example", path="/health", attempts=3, timeout=1.0, interval=0.0, probe=probe
    )
    assert readiness.status is ReadinessStatus.READY and readiness.attempts == 2


async def test_the_strict_gate_makes_at_least_one_attempt() -> None:
    with pytest.raises(ValueError):
        await strict_readiness_gate(
            "https://rev.example", path="/health", attempts=0, timeout=1.0, interval=0.0,
            probe=_ScriptedProbe(),
        )

