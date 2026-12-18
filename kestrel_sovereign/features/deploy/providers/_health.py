"""Shared HTTP health probing for deployment providers."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Mapping
from time import monotonic
from typing import NotRequired, TypedDict, Union

from ..models import ReadinessCheck, ReadinessStatus


CLOUD_RUN_REVISION_HEADER = "X-Kestrel-Revision"

#: A value a health body field can be required to equal: a JSON scalar.
HealthBodyValue = Union[str, int, float, bool]


class HealthCheckResult(TypedDict):
    """Stable result returned by deployment health checks."""

    healthy: bool
    status_code: int | None
    response_time: float | None
    error: NotRequired[str]
    # Class name of the transport exception; a stable identifier that is
    # safe to surface where the exception message is not.
    error_type: NotRequired[str]
    # Present only when the body is a JSON object carrying the Kestrel
    # ``/health`` ``agent_initialized`` flag.
    agent_initialized: NotRequired[bool]
    serving_revision: NotRequired[str]
    # Present only when the probe was given ``expect_json``: the names of
    # the required fields the body did not report with the required value.
    # Names only; the body's values are never echoed.
    body_mismatch: NotRequired[list[str]]


def build_health_url(service_url: str, path: str = "/health") -> str:
    """Join a service URL and health path without duplicate separators."""
    base_url = service_url.rstrip("/")
    if path == "":
        return base_url
    return f"{base_url}/{path.lstrip('/')}"


async def probe_http_health(
    service_url: str,
    *,
    path: str = "/health",
    timeout: float = 10.0,
    expect_json: Mapping[str, HealthBodyValue] | None = None,
) -> HealthCheckResult:
    """Perform one HTTP health probe.

    ``2xx`` and ``3xx`` responses mean the service is reachable, unless the
    body reports ``agent_initialized: false`` — a host with no agent is not
    ready whatever its status code. Cancellation is intentionally not
    caught: callers own the lifecycle of the probe.

    ``expect_json`` names top-level fields the body must be a JSON object
    reporting, each with exactly the given value and JSON type (``true``
    is not ``1``). A body that is not such an object, or misses or differs
    in any of them, is unhealthy and lists the fields in ``body_mismatch``.
    """
    import httpx

    health_url = build_health_url(service_url, path)
    started_at = monotonic()

    try:
        # HTTPX's scalar timeout is per network operation/read-idle period,
        # not an end-to-end deadline.  Keep it for phase-specific errors, but
        # also bound the complete client lifecycle so a response that drips
        # bytes forever cannot outlive the caller's timeout.
        async with asyncio.timeout(timeout):
            async with httpx.AsyncClient(timeout=timeout) as client:
                response = await client.get(health_url)
    except Exception as exc:
        error = str(exc)
        if not error.strip():
            error = type(exc).__name__
        return {
            "healthy": False,
            "status_code": None,
            "response_time": None,
            "error": error,
            "error_type": type(exc).__name__,
        }

    result: HealthCheckResult = {
        "healthy": 200 <= response.status_code < 400,
        "status_code": response.status_code,
        "response_time": max(0.0, monotonic() - started_at),
    }
    if revision := response.headers.get(CLOUD_RUN_REVISION_HEADER):
        result["serving_revision"] = revision
    agent_initialized = _reported_agent_initialized(response)
    if agent_initialized is not None:
        result["agent_initialized"] = agent_initialized
        if not agent_initialized:
            result["healthy"] = False
    if expect_json:
        mismatch = _body_mismatch(response, expect_json)
        if mismatch:
            result["body_mismatch"] = mismatch
            result["healthy"] = False
    return result


def _body_mismatch(response, expected: Mapping[str, HealthBodyValue]) -> list[str]:
    """The ``expected`` fields the JSON body does not report exactly, sorted."""
    try:
        body = response.json()
    except ValueError:
        return sorted(expected)
    if not isinstance(body, dict):
        return sorted(expected)
    return sorted(
        name
        for name, value in expected.items()
        if name not in body or type(body[name]) is not type(value) or body[name] != value
    )


def _reported_agent_initialized(response) -> bool | None:
    """Read ``agent_initialized`` from a JSON health body, if it has one."""
    try:
        body = response.json()
    except ValueError:
        return None
    if isinstance(body, dict) and isinstance(body.get("agent_initialized"), bool):
        return body["agent_initialized"]
    return None


def classify_health_failure(result: HealthCheckResult) -> tuple[str, str]:
    """Map an unhealthy probe to a fixed category and a sanitized detail.

    The exception message is never echoed: transport errors can carry
    URLs, headers, or proxy detail. Only the status code, the exception
    class name, and the body's ``agent_initialized`` flag are surfaced.
    """
    status_code = result.get("status_code")
    if result.get("agent_initialized") is False:
        return (
            "agent_not_initialized",
            f"HTTP {status_code}: the health endpoint reports no initialized agent",
        )
    mismatch = result.get("body_mismatch")
    if mismatch and status_code is not None and 200 <= status_code < 400:
        return (
            "body_mismatch",
            f"HTTP {status_code}: the health body does not report the required "
            f"{', '.join(mismatch)}",
        )
    if status_code in (401, 403):
        return (
            "auth_rejected",
            f"HTTP {status_code}: the service rejected the unauthenticated "
            "readiness probe (is the invoker IAM binding in place?)",
        )
    if status_code is not None:
        return "http_status", f"HTTP {status_code} from the health endpoint"
    error_type = result.get("error_type") or "unknown error"
    if "timeout" in error_type.lower():
        return "probe_timeout", f"no response before the probe timeout ({error_type})"
    return "unreachable", f"the health endpoint could not be reached ({error_type})"


#: The status a strict gate accepts, and the only one.
STRICT_HEALTH_STATUS = 200

Probe = Callable[..., Awaitable[HealthCheckResult]]


async def strict_readiness_gate(
    service_url: str,
    *,
    path: str,
    attempts: int,
    timeout: float,
    interval: float,
    expect_json: Mapping[str, HealthBodyValue] | None = None,
    probe: Probe = probe_http_health,
) -> ReadinessCheck:
    """Gate on ``service_url``: ready only on exactly ``200`` and the required body.

    The release gate (#4412 L5, rv-4412-1 item 6). Unlike the lenient
    post-deploy gate, a redirect or any other ``2xx`` fails, as does a body
    that misses or differs in an ``expect_json`` field or reports
    ``agent_initialized: false``. A connection error or a probe that times
    out is a failed attempt. ``attempts`` probes at most, each bounded by
    ``timeout`` seconds, ``interval`` seconds apart; the first that passes
    ends the gate. Each probe is the shared :func:`probe_http_health`.
    """
    if type(attempts) is not int or attempts < 1:
        raise ValueError("a strict gate makes at least one attempt")
    health_url = build_health_url(service_url, path)
    fields = f" reporting {', '.join(sorted(expect_json))}" if expect_json else ""
    gate = (
        f"GET {health_url} returns exactly {STRICT_HEALTH_STATUS}{fields}, "
        f"within {attempts} attempt(s) of {timeout:g}s"
    )
    last: HealthCheckResult | None = None
    for attempt in range(1, attempts + 1):
        last = await probe(service_url, path=path, timeout=timeout, expect_json=expect_json)
        if last["healthy"] and last["status_code"] == STRICT_HEALTH_STATUS:
            return ReadinessCheck(
                status=ReadinessStatus.READY,
                gate=gate,
                health_url=health_url,
                timeout_seconds=timeout,
                attempts=attempt,
                last_status_code=STRICT_HEALTH_STATUS,
            )
        if attempt < attempts:
            await asyncio.sleep(interval)
    failure, detail = classify_health_failure(last)
    return ReadinessCheck(
        status=ReadinessStatus.UNREADY,
        gate=gate,
        health_url=health_url,
        timeout_seconds=timeout,
        attempts=attempts,
        last_status_code=last["status_code"],
        failure=failure,
        detail=detail,
    )
