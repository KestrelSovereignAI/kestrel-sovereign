"""``get_response`` ends its walk on a provider's 400, as
``generate_with_messages`` does (#4726, ruling rv-4726-1).

Every error is the client library's real exception, raised by a route's
adapter inside the real ``_try_single_provider`` and wrapped by the real
``handle_llm_errors``. The loop reads the wrapper's ``original_error``, one
level, with the one predicate ``is_provider_bad_request``.
"""

from unittest.mock import patch

import anthropic
import httpx
import httpx2
import openai
import pytest

from kestrel_sovereign.llm.error_handling import (
    LLMAllProvidersFailedError,
    LLMProviderError,
    LLMProviderQuotaError,
    LLMProviderTimeoutError,
)
from kestrel_sovereign.llm.invocation_context import LLMInvocationContext
from kestrel_sovereign.llm.retry import request_rejected, routes_spent
from kestrel_sovereign.llm.service import LLMServiceError
from tests.unit.test_llm_service import (
    llm_service as llm_service,  # noqa: PLC0414 - explicit pytest fixture reexport
    mock_adapter as mock_adapter,  # noqa: PLC0414 - explicit pytest fixture reexport
    mock_config as mock_config,  # noqa: PLC0414 - explicit pytest fixture reexport
    mock_mandate_config as mock_mandate_config,  # noqa: PLC0414 - explicit pytest fixture reexport
    mock_openai_client as mock_openai_client,  # noqa: PLC0414 - explicit pytest fixture reexport
    mock_provider_registry as mock_provider_registry,  # noqa: PLC0414 - explicit pytest fixture reexport
)
from tests.unit.test_provider_bad_request_4722 import MALFORMED, PLAN_LIMIT, _configure, _routes

TOO_LONG = "prompt is too long: 1200000 tokens > 1000000 maximum"

_KINDS = {
    400: "BadRequestError",
    404: "NotFoundError",
    422: "UnprocessableEntityError",
    429: "RateLimitError",
    500: "InternalServerError",
}


def _error(library, status, message=MALFORMED):
    """``library``'s own exception for an HTTP ``status`` response, as its
    client raises it (the ``anthropic`` SDK is built on ``httpx2``)."""
    http = httpx2 if library is anthropic else httpx
    request = http.Request("POST", "https://provider.invalid/v1/messages")
    body = {"type": "error", "error": {"type": "invalid_request_error", "message": message}}
    kind = getattr(library, _KINDS[status])
    return kind(message, response=http.Response(status, request=request), body=body)


async def _ask(service, **kwargs):
    return await service.get_response(system_prompt="s", user_prompt="hi", **kwargs)


def _ends_the_walk(raised, attempted):
    assert attempted == ["anthropic:api"]
    assert type(raised) is LLMServiceError
    assert request_rejected(raised) and not routes_spent(raised)
    assert str(raised).startswith("Request rejected by anthropic:api: ")


@pytest.mark.parametrize("library", [openai, anthropic], ids=["openai", "anthropic"])
@pytest.mark.asyncio
async def test_a_provider_400_ends_get_responses_walk(llm_service, library):
    """rv-4726-1 tests 9 and 10: the second route is never called."""
    providers, attempted = _routes(_error(library, 400))
    _configure(llm_service, providers)
    with pytest.raises(LLMServiceError) as raised:
        await _ask(llm_service)
    _ends_the_walk(raised.value, attempted)
    assert MALFORMED in str(raised.value)
    assert isinstance(raised.value.__cause__, LLMProviderError)


@pytest.mark.asyncio
async def test_a_prompt_too_long_400_ends_the_walk_with_its_count_under_its_route(llm_service):
    """rv-4726-2 condition 4: Anthropic rejects a prompt for size with a plain
    400, so it ends the walk too. The next route, which may have the larger
    window, is never called (the gap is #4731). The count stays readable
    under the route that rejected it, which the subagent's token ratchet
    learns from (#4068)."""
    from kestrel_sovereign.agent.token_counter import rejected_prompt_samples

    providers, attempted = _routes(_error(anthropic, 400, TOO_LONG))
    _configure(llm_service, providers)
    with pytest.raises(LLMServiceError) as raised:
        await _ask(llm_service)
    _ends_the_walk(raised.value, attempted)
    assert rejected_prompt_samples(raised.value) == [("anthropic:api", 1_200_000)]


@pytest.mark.parametrize(
    ("message", "wrapper"),
    [("upstream timeout while reading the image", LLMProviderTimeoutError),
     ("quota for this field is exceeded", LLMProviderQuotaError)],
    ids=["timeout-wording", "quota-wording"],
)
@pytest.mark.asyncio
async def test_a_400_the_classifier_wraps_by_keyword_still_ends_the_walk(llm_service, message, wrapper):
    """rv-4726-1 test 10 and condition 3: the decorator picks a subclass by
    message keyword; the SDK type and status 400 decide."""
    providers, attempted = _routes(_error(anthropic, 400, message))
    _configure(llm_service, providers)
    with pytest.raises(LLMServiceError) as raised:
        await _ask(llm_service)
    _ends_the_walk(raised.value, attempted)
    assert type(raised.value.__cause__) is wrapper


@pytest.mark.parametrize("library", [openai, anthropic], ids=["openai", "anthropic"])
@pytest.mark.asyncio
async def test_a_plan_limit_400_still_reaches_the_next_route(llm_service, library):
    """rv-4726-1 test 11 (rv-4722-2)."""
    providers, attempted = _routes(_error(library, 400, PLAN_LIMIT))
    _configure(llm_service, providers)
    assert await _ask(llm_service) is not None
    assert attempted == ["anthropic:api", "openai:api"]


def _wrapped_twice():
    inner = LLMProviderError("anthropic:api", "API error", _error(anthropic, 400))
    return LLMProviderError("anthropic:api", "wrapped again", inner)


def _caused_by_a_400():
    """A wrapper with no original error whose ``__cause__`` is a 400: the
    loop reads ``original_error`` only, never the cause chain."""
    error = LLMProviderError("anthropic:api", "no original")
    error.__cause__ = _error(anthropic, 400)
    return error


@pytest.mark.parametrize(
    "error",
    [_error(anthropic, 404), _error(anthropic, 422), _error(anthropic, 429), _error(anthropic, 500),
     _error(openai, 404), _error(openai, 422), _error(openai, 429), _error(openai, 500),
     LLMProviderError("anthropic:api", "no original"), _wrapped_twice(), _caused_by_a_400()],
    ids=["anthropic-404", "anthropic-422", "anthropic-429", "anthropic-500",
         "openai-404", "openai-422", "openai-429", "openai-500",
         "no-original-error", "wrapper-of-a-wrapper-of-a-400", "a-400-cause-but-no-original-error"],
)
@pytest.mark.asyncio
async def test_anything_else_still_reaches_the_next_route(llm_service, error):
    """rv-4726-1 test 12: other statuses, a wrapper with no original error
    (even one whose cause is a 400), and a wrapper whose original is itself
    a wrapper stay route failures."""
    providers, attempted = _routes(error)
    _configure(llm_service, providers)
    assert await _ask(llm_service) is not None
    assert attempted == ["anthropic:api", "openai:api"]


@pytest.mark.asyncio
async def test_the_only_route_failing_otherwise_is_still_the_aggregate(llm_service):
    """A route failure with no second route is the aggregate, not a rejection."""
    providers, attempted = _routes(_error(anthropic, 500))
    _configure(llm_service, providers[:1])
    with pytest.raises(LLMAllProvidersFailedError) as raised:
        await _ask(llm_service)
    assert attempted == ["anthropic:api"] and not request_rejected(raised.value)


@pytest.mark.parametrize("redact", [False, True], ids=["plain", "redacted"])
@pytest.mark.asyncio
async def test_the_attempt_is_recorded_before_the_rejection_and_redaction_holds(llm_service, redact):
    """rv-4726-1 test 13: the failed attempt's telemetry record exists, and
    under redaction the message names the type only."""
    providers, attempted = _routes(_error(anthropic, 400))
    _configure(llm_service, providers)
    recorded = []

    def record(provider_name, error, *, redact_content=False):
        recorded.append((provider_name, type(error), redact_content))

    with patch("kestrel_sovereign.llm.service.telemetry.record_llm_attempt_failure", record):
        with pytest.raises(LLMServiceError) as raised:
            await _ask(llm_service, invocation_context=LLMInvocationContext(redact_content=redact))
    _ends_the_walk(raised.value, attempted)
    assert recorded == [("anthropic:api", LLMProviderError, redact)]
    if redact:
        assert str(raised.value) == "Request rejected by anthropic:api: BadRequestError"
    else:
        assert MALFORMED in str(raised.value)
