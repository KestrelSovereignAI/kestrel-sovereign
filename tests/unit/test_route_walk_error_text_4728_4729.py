"""``get_response``'s route walk names each failed route, and a redacted
walk says nothing of a provider's error text (#4728, #4729).

Every error is the client library's real exception, raised by a route's
adapter inside the real ``_try_single_provider`` and wrapped by the real
``handle_llm_errors``. The provider's message holds a sentinel; under
``redact_content`` it must not reach any log record (message or traceback) or
the error the walk raises. Without redaction it does, which shows the test
can see it.
"""

import logging
from unittest.mock import Mock

import anthropic
import openai
import pytest

from kestrel_sovereign.llm.error_handling import (
    LLMAllProvidersFailedError,
    LLMProviderError,
    handle_llm_errors,
    provider_error_text,
)
from kestrel_sovereign.llm.invocation_context import LLMInvocationContext
from kestrel_sovereign.llm.service import LLMServiceError
from tests.unit.test_llm_service import (
    llm_service as llm_service,  # noqa: PLC0414 - explicit pytest fixture reexport
    mock_adapter as mock_adapter,  # noqa: PLC0414 - explicit pytest fixture reexport
    mock_config as mock_config,  # noqa: PLC0414 - explicit pytest fixture reexport
    mock_mandate_config as mock_mandate_config,  # noqa: PLC0414 - explicit pytest fixture reexport
    mock_openai_client as mock_openai_client,  # noqa: PLC0414 - explicit pytest fixture reexport
    mock_provider_registry as mock_provider_registry,  # noqa: PLC0414 - explicit pytest fixture reexport
)
from tests.unit.test_provider_bad_request_4722 import _configure, _routes, _status_error

SENTINEL = "withheld-prompt-echo-4729"


def _logged(caplog) -> str:
    """Every captured record's message and traceback, as one text."""
    formatter = logging.Formatter()
    parts = []
    for record in caplog.records:
        parts.append(record.getMessage())
        if record.exc_info:
            parts.append(formatter.formatException(record.exc_info))
        if record.exc_text:
            parts.append(record.exc_text)
        if record.stack_info:
            parts.append(record.stack_info)
    return "\n".join(parts)


def _both_routes_fail():
    """The anthropic route takes the decorator's generic branch, the openai
    route its ``openai.APIError`` branch; both messages hold the sentinel."""
    return _routes(_status_error(anthropic, 500, SENTINEL),
                   second_error=_status_error(openai, 500, SENTINEL))


async def _ask(service, *, redact):
    context = LLMInvocationContext(redact_content=True) if redact else None
    return await service.get_response(system_prompt="s", user_prompt="hi", invocation_context=context)


# ------------------------------------------------------------ #4728: the route


@pytest.mark.asyncio
async def test_each_wrapped_error_names_the_route_it_was_sent_to(llm_service):
    providers, attempted = _both_routes_fail()
    _configure(llm_service, providers)
    with pytest.raises(LLMAllProvidersFailedError) as raised:
        await _ask(llm_service, redact=False)
    assert attempted == ["anthropic:api", "openai:api"]
    assert {name: error.provider for name, error in raised.value.errors.items()} == {
        "anthropic:api": "anthropic:api", "openai:api": "openai:api"}
    assert "unknown" not in str(raised.value)


def _attempt(error):
    @handle_llm_errors()
    async def attempt(provider, model=None, *, invocation_context=None):
        raise error
    return attempt


@pytest.mark.parametrize("by_position", [True, False], ids=["positional", "keyword"])
@pytest.mark.asyncio
async def test_the_wrapper_reads_the_route_argument_however_it_is_passed(by_position):
    """``_audit_single_provider`` takes its route by position,
    ``_try_single_provider`` by keyword: one reading serves both."""
    attempt = _attempt(_status_error(anthropic, 500, SENTINEL))
    route = {"name": "anthropic:api"}
    call = attempt(route) if by_position else attempt(provider=route)
    with pytest.raises(LLMProviderError) as raised:
        await call
    assert raised.value.provider == "anthropic:api"


@pytest.mark.asyncio
async def test_without_a_route_argument_the_wrapper_names_the_decoration_name():
    @handle_llm_errors(provider_name="fixed")
    async def named():
        raise _status_error(anthropic, 500, SENTINEL)

    @handle_llm_errors()
    async def unnamed():
        raise _status_error(anthropic, 500, SENTINEL)

    with pytest.raises(LLMProviderError) as fixed:
        await named()
    with pytest.raises(LLMProviderError) as unknown:
        await unnamed()
    assert (fixed.value.provider, unknown.value.provider) == ("fixed", "unknown")


@pytest.mark.asyncio
async def test_arguments_that_do_not_bind_fail_as_the_call_would():
    """No route is invented for a call that never reached one: the binding
    error is the caller's, not a provider failure."""
    with pytest.raises(TypeError):
        await _attempt(_status_error(anthropic, 500, SENTINEL))({"name": "r"}, "m", "extra")


# -------------------------------------------------------- #4729: the redaction


@pytest.mark.parametrize("error", [
    _status_error(anthropic, 500, SENTINEL),
    _status_error(openai, 500, SENTINEL),
], ids=["generic-branch", "api-error-branch"])
@pytest.mark.asyncio
async def test_a_redacted_attempt_logs_and_wraps_only_the_type(caplog, error):
    caplog.set_level(logging.DEBUG)
    with pytest.raises(LLMProviderError) as raised:
        await _attempt(error)({"name": "r:x"}, invocation_context=LLMInvocationContext(redact_content=True))
    assert SENTINEL not in _logged(caplog)
    assert SENTINEL not in str(raised.value)
    assert type(error).__name__ in _logged(caplog)
    assert not any(record.exc_info for record in caplog.records)
    assert raised.value.original_error is error


def _scenario(name, service):
    """Configure ``service`` for one way the walk ends; return the error type
    it raises and the routes it must have tried."""
    if name == "every-route-failed":
        providers, attempted = _both_routes_fail()
        _configure(service, providers)
        return LLMAllProvidersFailedError, attempted, ["anthropic:api", "openai:api"]
    if name == "request-rejected":
        providers, attempted = _routes(_status_error(anthropic, 400, SENTINEL))
        _configure(service, providers)
        return LLMServiceError, attempted, ["anthropic:api"]
    if name == "classified-error-passed-through":
        # An adapter that raises an already-classified provider error: the
        # decorator passes it through unchanged, text and all, so only the
        # walk's own lines can keep its text out.
        original = _status_error(anthropic, 500, SENTINEL)
        providers, attempted = _routes(LLMProviderError("anthropic:api", SENTINEL, original),
                                       second_error=LLMProviderError("openai:api", SENTINEL, original))
        _configure(service, providers)
        return LLMAllProvidersFailedError, attempted, ["anthropic:api", "openai:api"]
    providers, attempted = _both_routes_fail()
    _configure(service, providers)
    service._configured_routes_exhausted = Mock(return_value=True)
    return LLMServiceError, attempted, ["anthropic:api"]


SCENARIOS = ["every-route-failed", "request-rejected", "configured-routes-exhausted",
             "classified-error-passed-through"]


@pytest.mark.parametrize("scenario", SCENARIOS)
@pytest.mark.asyncio
async def test_a_redacted_walk_says_no_provider_text_anywhere(llm_service, caplog, scenario):
    """#4729 acceptance: type name and route only, in every log record and in
    the error the walk raises."""
    caplog.set_level(logging.DEBUG)
    kind, attempted, expected = _scenario(scenario, llm_service)
    with pytest.raises(kind) as raised:
        await _ask(llm_service, redact=True)
    assert attempted == expected
    logged = _logged(caplog)
    assert SENTINEL not in logged
    assert SENTINEL not in str(raised.value)
    assert "anthropic:api" in logged
    assert ("BadRequestError" if scenario == "request-rejected" else "InternalServerError") in logged


@pytest.mark.parametrize("scenario", SCENARIOS)
@pytest.mark.asyncio
async def test_an_unredacted_walk_still_carries_the_provider_text(llm_service, caplog, scenario):
    """The control: the same walk without redaction logs and raises the text,
    so the redacted test is looking where the text goes."""
    caplog.set_level(logging.DEBUG)
    kind, _, _ = _scenario(scenario, llm_service)
    with pytest.raises(kind) as raised:
        await _ask(llm_service, redact=False)
    assert SENTINEL in _logged(caplog)
    assert SENTINEL in str(raised.value)


def test_provider_error_text_names_the_wrapped_type_only_when_redacted():
    original = _status_error(anthropic, 500, SENTINEL)
    wrapper = LLMProviderError("anthropic:api", SENTINEL, original)
    assert provider_error_text(wrapper, redact=True) == "InternalServerError"
    assert provider_error_text(original, redact=True) == "InternalServerError"
    assert provider_error_text(wrapper, redact=False) == str(wrapper)
