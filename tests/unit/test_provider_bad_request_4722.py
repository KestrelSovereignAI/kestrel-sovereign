"""A provider's HTTP 400 ends the route walk on every client library
(#4722, rulings rv-4722-1 and rv-4722-2).

``is_provider_bad_request`` is the one predicate: a member library's
bad-request exception whose own ``status_code`` is exactly 400, unless the
existing plan-limit classifier recognises it. Every error here is the
library's real exception, built from an ``httpx`` 400 response.
"""

from unittest.mock import AsyncMock, Mock, patch

import anthropic
import httpx
import httpx2
import openai
import pytest

from kestrel_sovereign.execution_custody import ExecutionAuthorityError, is_execution_control_error
from kestrel_sovereign.llm.adapter import LLMResponse
from kestrel_sovereign.llm.retry import (
    PLAN_LIMIT_MAX_RETRIES,
    is_provider_bad_request,
    mark_request_rejected,
    request_rejected,
    routes_spent,
    with_retry,
)
from kestrel_sovereign.llm.service import LLMServiceError
from tests.unit.test_llm_service import (
    _finished,
    llm_service as llm_service,  # noqa: PLC0414 - explicit pytest fixture reexport
    mock_adapter as mock_adapter,  # noqa: PLC0414 - explicit pytest fixture reexport
    mock_config as mock_config,  # noqa: PLC0414 - explicit pytest fixture reexport
    mock_mandate_config as mock_mandate_config,  # noqa: PLC0414 - explicit pytest fixture reexport
    mock_openai_client as mock_openai_client,  # noqa: PLC0414 - explicit pytest fixture reexport
    mock_provider_registry as mock_provider_registry,  # noqa: PLC0414 - explicit pytest fixture reexport
)

# Anthropic's subscription endpoint's plan-limit window (retry.py,
# PLAN_LIMIT_PATTERNS, measured 2026-09-04).
PLAN_LIMIT = "You're out of extra usage. Add more at claude.ai/settings/usage"
MALFORMED = "messages.0.content: Input should be a valid list"


def _status_error(library, status, message):
    """``library``'s own exception for an HTTP ``status`` response, as its
    client raises it (the ``anthropic`` SDK is built on ``httpx2``)."""
    http = httpx2 if library is anthropic else httpx
    request = http.Request("POST", "https://provider.invalid/v1/messages")
    response = http.Response(status, request=request)
    body = {"type": "error", "error": {"type": "invalid_request_error", "message": message}}
    kind = {
        (anthropic, 400): anthropic.BadRequestError,
        (anthropic, 413): anthropic.APIStatusError,
        (anthropic, 500): anthropic.InternalServerError,
        (openai, 400): openai.BadRequestError,
        (openai, 500): openai.InternalServerError,
    }[(library, status)]
    return kind(message, response=response, body=body)


# --------------------------------------------------------------- the predicate


@pytest.mark.parametrize("library", [anthropic, openai], ids=["anthropic", "openai"])
def test_a_400_from_either_member_library_is_a_provider_bad_request(library):
    assert is_provider_bad_request(_status_error(library, 400, MALFORMED))


@pytest.mark.parametrize("library", [anthropic, openai], ids=["anthropic", "openai"])
def test_a_plan_limit_400_is_not_one(library):
    """rv-4722-2: the request was fine; the plan's window is not a rejection."""
    assert not is_provider_bad_request(_status_error(library, 400, PLAN_LIMIT))


def test_only_exactly_400_counts():
    assert not is_provider_bad_request(_status_error(anthropic, 413, MALFORMED))
    assert not is_provider_bad_request(_status_error(anthropic, 500, MALFORMED))
    error = _status_error(anthropic, 400, MALFORMED)
    error.status_code = 422
    assert not is_provider_bad_request(error)


def test_a_wrapper_or_a_message_is_not_one():
    """Membership is the exception's type and status, never its text."""
    rejected = _status_error(anthropic, 400, MALFORMED)
    try:
        raise LLMServiceError(f"Request rejected by anthropic:api: {rejected}") from rejected
    except LLMServiceError as wrapped:
        assert not is_provider_bad_request(wrapped)
    assert not is_provider_bad_request(RuntimeError(f"Error code: 400 - {MALFORMED}"))
    assert not is_provider_bad_request(mark_request_rejected(LLMServiceError("400")))


# ------------------------------------------------------------ what reaches it


@pytest.mark.asyncio
async def test_with_retry_raises_a_plain_anthropic_400_at_once():
    """Measured for rv-4722-1: a 400 that is not a plan-limit window gets no
    retry, and the walk receives the library's own exception."""
    rejected = _status_error(anthropic, 400, MALFORMED)
    call = AsyncMock(side_effect=rejected)
    with pytest.raises(anthropic.BadRequestError) as raised:
        await with_retry(call)
    assert raised.value is rejected and call.await_count == 1


@pytest.mark.asyncio
async def test_with_retry_rides_a_plan_limit_400_then_raises_it_unchanged():
    """The plan-limit window keeps its retry budget, then reaches the walk as
    the same exception, which the predicate leaves to fall through."""
    window = _status_error(anthropic, 400, PLAN_LIMIT)
    call = AsyncMock(side_effect=window)
    with patch("kestrel_sovereign.llm.retry.asyncio.sleep", AsyncMock()):
        with pytest.raises(anthropic.BadRequestError) as raised:
            await with_retry(call)
    assert raised.value is window and call.await_count == PLAN_LIMIT_MAX_RETRIES
    assert not is_provider_bad_request(raised.value)


# ------------------------------------------------------------------- the walk


def _routes(first_error, *, first="anthropic:api", second="openai:api", second_error=None):
    """Two routes in the service's internal format: the first raises
    ``first_error``, the second answers, or raises ``second_error`` when one
    is given. ``attempted`` lists the adapters called, in order."""
    attempted: list[str] = []

    def adapter(name, error=None):
        ad = Mock()
        ad.create_messages = Mock(return_value=[{"role": "user", "content": "hi"}])

        async def get_response(*args, **kwargs):
            attempted.append(name)
            if error is not None:
                raise error
            return _finished(LLMResponse(content="ok", input_tokens=1, output_tokens=1, total_tokens=2))

        ad.get_response = get_response
        return ad

    def route(name, error=None):
        vendor, route_name = name.split(":", 1)
        return {"name": name, "vendor": vendor, "route": route_name, "client": AsyncMock(),
                "adapter": adapter(name, error), "model": "m", "is_cloud": True,
                "is_local": False, "base_url": None}

    return [route(first, first_error), route(second, second_error)], attempted


def _configure(service, providers, *, allow_paid_fallback=True):
    service.providers = providers
    service.config = {"route_priority": [p["name"] for p in providers],
                      "allow_paid_fallback": allow_paid_fallback}
    service.mandate_config = {"defaults": {}}


async def _walk(service, **kwargs):
    return await service.generate_with_messages(messages=[{"role": "user", "content": "hi"}], **kwargs)


@pytest.mark.asyncio
async def test_an_anthropic_400_on_a_walked_route_ends_the_walk(llm_service):
    """rv-4722-1 (a) and rv-4722-2 (g): the next route never receives the
    request, and the error is the marked rejection."""
    providers, attempted = _routes(_status_error(anthropic, 400, MALFORMED))
    _configure(llm_service, providers)
    with pytest.raises(LLMServiceError) as raised:
        await _walk(llm_service)
    assert attempted == ["anthropic:api"]
    assert str(raised.value).startswith("Request rejected by anthropic:api")
    assert request_rejected(raised.value) and not routes_spent(raised.value)
    assert type(raised.value.__cause__) is anthropic.BadRequestError


@pytest.mark.asyncio
async def test_an_anthropic_400_on_a_pinned_route_is_a_rejection(llm_service):
    """rv-4722-1 (b) at the walk: the pinned route's 400 takes the rejection
    raise, not the selection's ``Selected route ... failed``."""
    providers, attempted = _routes(_status_error(anthropic, 400, MALFORMED))
    _configure(llm_service, providers)
    with pytest.raises(LLMServiceError) as raised:
        await _walk(llm_service, model_override="anthropic:api")
    assert attempted == ["anthropic:api"]
    assert request_rejected(raised.value) and not routes_spent(raised.value)


@pytest.mark.parametrize(
    "error",
    [_status_error(anthropic, 500, "overloaded"), _status_error(anthropic, 400, PLAN_LIMIT),
     _status_error(openai, 400, PLAN_LIMIT)],
    ids=["anthropic-500", "anthropic-plan-limit-400", "openai-plan-limit-400"],
)
@pytest.mark.asyncio
async def test_a_500_or_a_plan_limit_400_still_falls_through(llm_service, error):
    """rv-4722-1 (c) and rv-4722-2 (e): the next route is called."""
    providers, attempted = _routes(error)
    _configure(llm_service, providers)
    result = await _walk(llm_service)
    assert attempted == ["anthropic:api", "openai:api"]
    assert result is not None


@pytest.mark.asyncio
async def test_a_plan_limit_400_on_a_pinned_route_is_the_routes_failure(llm_service):
    """rv-4722-2 (f) at the walk: the selection's own failure, marked spent,
    never the rejection."""
    providers, attempted = _routes(_status_error(anthropic, 400, PLAN_LIMIT))
    _configure(llm_service, providers)
    with pytest.raises(LLMServiceError) as raised:
        await _walk(llm_service, model_override="anthropic:api")
    assert attempted == ["anthropic:api"]
    assert str(raised.value).startswith("Selected route anthropic:api failed")
    assert routes_spent(raised.value) and not request_rejected(raised.value)


@pytest.mark.asyncio
async def test_a_plan_limit_400_does_not_open_a_paid_route(llm_service):
    """rv-4722-2 (h): falling through after the plan's window still refuses
    the silent plan-to-paid downgrade (#2074)."""
    providers, attempted = _routes(_status_error(anthropic, 400, PLAN_LIMIT),
                                   first="anthropic:plan", second="anthropic:api")
    _configure(llm_service, providers, allow_paid_fallback=False)
    with pytest.raises(LLMServiceError) as raised:
        await _walk(llm_service)
    assert attempted == ["anthropic:plan"]
    assert not request_rejected(raised.value)


@pytest.mark.asyncio
async def test_an_openai_400_still_ends_the_walk(llm_service):
    """rv-4722-1 (d): the OpenAI client library's 400 is unchanged."""
    providers, attempted = _routes(_status_error(openai, 400, MALFORMED), first="openai:plan",
                                   second="openai:api")
    _configure(llm_service, providers)
    with pytest.raises(LLMServiceError) as raised:
        await _walk(llm_service)
    assert attempted == ["openai:plan"] and request_rejected(raised.value)


@pytest.mark.asyncio
async def test_a_400_carrying_execution_control_evidence_is_raised_as_itself(llm_service):
    """rv-4722-1 condition 1: ``is_execution_control_error`` is checked before
    the predicate, so a member 400 whose explicit cause is authority evidence
    is raised unchanged, never wrapped or marked as a rejection."""
    rejected = _status_error(anthropic, 400, MALFORMED)
    rejected.__cause__ = ExecutionAuthorityError("original admission expired")
    assert is_provider_bad_request(rejected) and is_execution_control_error(rejected)
    providers, attempted = _routes(rejected)
    _configure(llm_service, providers)
    with pytest.raises(anthropic.BadRequestError) as raised:
        await _walk(llm_service)
    assert raised.value is rejected and attempted == ["anthropic:api"]
    assert not request_rejected(raised.value)
