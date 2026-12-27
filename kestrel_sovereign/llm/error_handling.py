"""
Error handling decorators and utilities for LLM operations.

This module provides standardized error handling patterns to replace
broad exception catches throughout the LLM service code.
"""
import inspect
import logging
import time
import asyncio
from collections.abc import Mapping
from typing import Callable, Optional, Tuple, Type, Dict
from functools import wraps

import openai
import httpx
from kestrel_sovereign.execution_custody import ExecutionAuthorityError, is_execution_control_error

logger = logging.getLogger(__name__)


class LLMError(Exception):
    """Base class for LLM-related errors."""
    pass


class LLMProviderError(LLMError):
    """Error from a specific LLM provider."""
    def __init__(self, provider: str, message: str, original_error: Optional[Exception] = None):
        self.provider = provider
        self.original_error = original_error
        super().__init__(f"Provider {provider}: {message}")


class LLMProviderTimeoutError(LLMProviderError):
    """Timeout error from an LLM provider."""
    pass


class LLMProviderAuthError(LLMProviderError):
    """Authentication error from an LLM provider."""
    pass


class LLMProviderQuotaError(LLMProviderError):
    """Quota/rate limit error from an LLM provider."""
    pass


class LLMProviderUnavailableError(LLMError):
    """Raised when a preferred provider is not in the initialized providers list.

    This is raised when an agent has an explicit provider preference (e.g.,
    ``claude_plan`` or ``openai_plan``) but that provider was not successfully
    initialized at startup.  Unlike a transient API failure, this indicates a
    configuration or environment problem that the caller should surface
    clearly rather than silently falling back to an unrelated provider.
    """

    def __init__(self, provider: str, available: list[str]):
        self.provider = provider
        self.available = available
        super().__init__(
            f"Preferred provider '{provider}' is not available. "
            f"Initialized providers: {available}"
        )


class LLMAllProvidersFailedError(LLMError):
    """All configured providers have failed.

    ``redact`` is the walk's ``redact_content``: the message then names each
    attempted route's provider error by type only (:func:`provider_error_text`).
    A skipped route's reason is Kestrel's own text and stays. ``errors`` keeps
    the errors themselves either way.
    """
    def __init__(self, errors: Dict[str, Exception], *, redact: bool = False):
        self.errors = errors
        error_summary = "; ".join(
            f"{provider}: "
            f"{provider_error_text(error, redact=redact and isinstance(error, LLMProviderError))}"
            for provider, error in errors.items()
        )
        super().__init__(f"All providers failed: {error_summary}")


def provider_error_text(error: BaseException, *, redact: bool) -> str:
    """What a log line or a raised message may say about a provider's error.

    A provider's error text can echo the prompt or response a turn withheld
    under ``redact_content`` (#2674), so a redacted turn names only the type:
    the provider's own exception's when ``error`` wraps one, so the line still
    says what failed (#4729). Every route-walk site formats an error through
    this one function.
    """
    if not redact:
        return str(error)
    original = getattr(error, "original_error", None)
    return type(original if isinstance(original, BaseException) else error).__name__


#: Runtime attribute on the error one provider attempt raised: the name of the
#: route the attempt was sent to. A route walk raises its own error from one
#: route's error, and that error's text does not say which route counted a
#: ``prompt is too long`` rejection; this does (#4068).
ATTEMPT_ROUTE_ATTR = "attempt_route"


def stamp_attempt_route(error: BaseException, route: str) -> None:
    """Record on ``error`` that the attempt sent to ``route`` raised it.

    The latest attempt to raise an error names it: a fake or a cache that
    raises one instance from several routes is read as the route that raised
    it last. An error that takes no attribute is left as it is, logged, and
    reads as naming no route.
    """
    try:
        setattr(error, ATTEMPT_ROUTE_ATTR, route)
    except AttributeError:
        logger.warning(
            "Could not record route %s on its %s; a size rejection in it names no route",
            route, type(error).__name__,
        )


def attempt_route(error: BaseException) -> Optional[str]:
    """The route whose attempt raised ``error``, if the service recorded one."""
    route = getattr(error, ATTEMPT_ROUTE_ATTR, None)
    return route if isinstance(route, str) and route else None


def _attempt_scope(
    signature: inspect.Signature, provider_name: Optional[str], args: tuple, kwargs: dict,
) -> Tuple[str, bool]:
    """The route one decorated attempt is sent to, and whether its content is
    redacted, read from the attempt's own arguments.

    The route is the ``provider`` argument's ``name``: the route mapping every
    decorated attempt takes, whether passed by position or by keyword (#4728).
    Without one, the name given at decoration, else ``'unknown'``. Redaction is
    the ``invocation_context`` argument's ``redact_content`` (#4729). Arguments
    that do not bind raise here, as the call itself would.
    """
    arguments = signature.bind(*args, **kwargs).arguments
    route = arguments.get("provider")
    name = route.get("name") if isinstance(route, Mapping) else None
    context = arguments.get("invocation_context")
    return (
        name if isinstance(name, str) and name else provider_name or "unknown",
        bool(getattr(context, "redact_content", False)),
    )


def handle_llm_errors(
    provider_name: Optional[str] = None,
    log_errors: bool = True,
    reraise_as: Optional[Type[Exception]] = None
):
    """Decorator to handle LLM-specific errors with proper logging and classification.

    The wrapper names the route the attempt was sent to and, on a redacted
    attempt, logs and wraps only the error's type (:func:`_attempt_scope`,
    :func:`provider_error_text`): no traceback, since it would repeat the text.

    Args:
        provider_name: Name of the provider (if known at decoration time); a
            ``provider`` route argument names the route instead
        log_errors: Whether to log errors (default: True)
        reraise_as: Exception type to reraise as (default: keep original structure)

    Example:
        @handle_llm_errors(provider_name="openai")
        async def call_openai_api(...):
            ...
    """
    def decorator(func: Callable) -> Callable:
        signature = inspect.signature(func)

        @wraps(func)
        async def async_wrapper(*args, **kwargs):
            provider, redact = _attempt_scope(signature, provider_name, args, kwargs)
            try:
                return await func(*args, **kwargs)
            except ExecutionAuthorityError:
                raise
            except asyncio.TimeoutError as e:
                if is_execution_control_error(e):
                    raise
                error = LLMProviderTimeoutError(provider, "Request timeout", e)
                if log_errors:
                    logger.error(f"Timeout in {func.__name__} for provider {provider}: {provider_error_text(e, redact=redact)}")
                if reraise_as:
                    raise reraise_as(str(error)) from e
                raise error from e
            except openai.AuthenticationError as e:
                if is_execution_control_error(e):
                    raise
                error = LLMProviderAuthError(provider, "Authentication failed", e)
                if log_errors:
                    logger.error(f"Auth error in {func.__name__} for provider {provider}: {provider_error_text(e, redact=redact)}", exc_info=not redact)
                if reraise_as:
                    raise reraise_as(str(error)) from e
                raise error from e
            except openai.RateLimitError as e:
                if is_execution_control_error(e):
                    raise
                error = LLMProviderQuotaError(provider, "Quota exceeded", e)
                if log_errors:
                    logger.error(f"Rate limit in {func.__name__} for provider {provider}: {provider_error_text(e, redact=redact)}", exc_info=not redact)
                if reraise_as:
                    raise reraise_as(str(error)) from e
                raise error from e
            except (openai.APIConnectionError, httpx.HTTPError, ConnectionError) as e:
                if is_execution_control_error(e):
                    raise
                error = LLMProviderError(provider, "Connection error", e)
                if log_errors:
                    logger.error(f"Connection error in {func.__name__} for provider {provider}: {provider_error_text(e, redact=redact)}", exc_info=not redact)
                if reraise_as:
                    raise reraise_as(str(error)) from e
                raise error from e
            except openai.APIError as e:
                if is_execution_control_error(e):
                    raise
                error = LLMProviderError(provider, "API error", e)
                if log_errors:
                    logger.error(f"API error in {func.__name__} for provider {provider}: {provider_error_text(e, redact=redact)}", exc_info=not redact)
                if reraise_as:
                    raise reraise_as(str(error)) from e
                raise error from e
            except LLMError as e:
                if is_execution_control_error(e):
                    raise
                # Already a classified LLM error (e.g. ModelNotAvailableForRoute
                # raised to signal the outer fallback loop to skip a route). Do
                # NOT re-wrap it into ``LLMProviderError(provider='unknown', ...)``
                # — that both fabricated the misleading "Provider unknown"
                # wording and hid the concrete error type from callers that catch
                # it specifically (e.g. ``get_response``'s
                # ``except ModelNotAvailableForRoute``). See #2352.
                if log_errors:
                    logger.debug(f"LLM error in {func.__name__} for provider {provider}: {provider_error_text(e, redact=redact)}")
                if reraise_as:
                    raise reraise_as(provider_error_text(e, redact=redact)) from e
                raise
            except Exception as e:
                if is_execution_control_error(e):
                    raise
                # Classify common provider errors from error message
                error_msg = str(e).lower()
                if any(keyword in error_msg for keyword in ['unauthorized', 'invalid key', 'authentication']):
                    error = LLMProviderAuthError(provider, "Authentication failed", e)
                elif any(keyword in error_msg for keyword in ['quota', 'rate limit', 'too many requests']):
                    error = LLMProviderQuotaError(provider, "Quota exceeded", e)
                elif 'timeout' in error_msg:
                    error = LLMProviderTimeoutError(provider, "Provider timeout", e)
                else:
                    error = LLMProviderError(provider, provider_error_text(e, redact=redact), e)

                if log_errors:
                    logger.error(f"Error in {func.__name__} for provider {provider}: {provider_error_text(e, redact=redact)}", exc_info=not redact)

                if reraise_as:
                    raise reraise_as(str(error)) from e
                raise error from e

        @wraps(func)
        def sync_wrapper(*args, **kwargs):
            provider, redact = _attempt_scope(signature, provider_name, args, kwargs)
            try:
                return func(*args, **kwargs)
            except ExecutionAuthorityError:
                raise
            except openai.AuthenticationError as e:
                if is_execution_control_error(e):
                    raise
                error = LLMProviderAuthError(provider, "Authentication failed", e)
                if log_errors:
                    logger.error(f"Auth error in {func.__name__} for provider {provider}: {provider_error_text(e, redact=redact)}", exc_info=not redact)
                if reraise_as:
                    raise reraise_as(str(error)) from e
                raise error from e
            except openai.RateLimitError as e:
                if is_execution_control_error(e):
                    raise
                error = LLMProviderQuotaError(provider, "Quota exceeded", e)
                if log_errors:
                    logger.error(f"Rate limit in {func.__name__} for provider {provider}: {provider_error_text(e, redact=redact)}", exc_info=not redact)
                if reraise_as:
                    raise reraise_as(str(error)) from e
                raise error from e
            except (openai.APIConnectionError, httpx.HTTPError, ConnectionError) as e:
                if is_execution_control_error(e):
                    raise
                error = LLMProviderError(provider, "Connection error", e)
                if log_errors:
                    logger.error(f"Connection error in {func.__name__} for provider {provider}: {provider_error_text(e, redact=redact)}", exc_info=not redact)
                if reraise_as:
                    raise reraise_as(str(error)) from e
                raise error from e
            except openai.APIError as e:
                if is_execution_control_error(e):
                    raise
                error = LLMProviderError(provider, "API error", e)
                if log_errors:
                    logger.error(f"API error in {func.__name__} for provider {provider}: {provider_error_text(e, redact=redact)}", exc_info=not redact)
                if reraise_as:
                    raise reraise_as(str(error)) from e
                raise error from e
            except LLMError as e:
                if is_execution_control_error(e):
                    raise
                # Already-classified LLM error — pass it through unchanged
                # rather than re-wrapping as "Provider unknown" (#2352).
                if log_errors:
                    logger.debug(f"LLM error in {func.__name__} for provider {provider}: {provider_error_text(e, redact=redact)}")
                if reraise_as:
                    raise reraise_as(provider_error_text(e, redact=redact)) from e
                raise
            except Exception as e:
                if is_execution_control_error(e):
                    raise
                # Same error classification as async version
                error_msg = str(e).lower()
                if any(keyword in error_msg for keyword in ['unauthorized', 'invalid key', 'authentication']):
                    error = LLMProviderAuthError(provider, "Authentication failed", e)
                elif any(keyword in error_msg for keyword in ['quota', 'rate limit', 'too many requests']):
                    error = LLMProviderQuotaError(provider, "Quota exceeded", e)
                elif 'timeout' in error_msg:
                    error = LLMProviderTimeoutError(provider, "Provider timeout", e)
                else:
                    error = LLMProviderError(provider, provider_error_text(e, redact=redact), e)

                if log_errors:
                    logger.error(f"Error in {func.__name__} for provider {provider}: {provider_error_text(e, redact=redact)}", exc_info=not redact)

                if reraise_as:
                    raise reraise_as(str(error)) from e
                raise error from e

        # Return appropriate wrapper based on function type
        if asyncio.iscoroutinefunction(func):
            return async_wrapper
        else:
            return sync_wrapper

    return decorator


def handle_observability_errors(func: Callable) -> Callable:
    """Decorator to handle observability-related errors without breaking LLM calls.

    Observability failures should never prevent LLM operations from completing.

    Example:
        @handle_observability_errors
        async def log_llm_call(...):
            ...
    """
    @wraps(func)
    async def async_wrapper(*args, **kwargs):
        try:
            return await func(*args, **kwargs)
        except (ConnectionError, OSError, TimeoutError, asyncio.TimeoutError) as e:
            if is_execution_control_error(e):
                raise
            logger.warning(f"Observability network/storage error in {func.__name__}: {e}", exc_info=True)
            return None  # Return None to indicate failure without raising
        except (ValueError, TypeError, KeyError, AttributeError) as e:
            if is_execution_control_error(e):
                raise
            logger.warning(f"Observability data error in {func.__name__}: {e}", exc_info=True)
            return None
        except Exception as e:
            if is_execution_control_error(e):
                raise
            logger.warning(f"Observability operation failed in {func.__name__}: {e}", exc_info=True)
            return None  # Return None to indicate failure without raising

    @wraps(func)
    def sync_wrapper(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        except (ConnectionError, OSError, TimeoutError) as e:
            if is_execution_control_error(e):
                raise
            logger.warning(f"Observability network/storage error in {func.__name__}: {e}", exc_info=True)
            return None
        except (ValueError, TypeError, KeyError, AttributeError) as e:
            if is_execution_control_error(e):
                raise
            logger.warning(f"Observability data error in {func.__name__}: {e}", exc_info=True)
            return None
        except Exception as e:
            if is_execution_control_error(e):
                raise
            logger.warning(f"Observability operation failed in {func.__name__}: {e}", exc_info=True)
            return None

    # Return appropriate wrapper based on function type
    if asyncio.iscoroutinefunction(func):
        return async_wrapper
    else:
        return sync_wrapper


def handle_storage_errors(operation_name: str = "storage operation"):
    """Decorator to handle storage-related errors with proper logging.

    Args:
        operation_name: Description of the storage operation for logging

    Example:
        @handle_storage_errors("usage tracking")
        async def track_usage(...):
            ...
    """
    def decorator(func: Callable) -> Callable:
        @wraps(func)
        async def async_wrapper(*args, **kwargs):
            try:
                return await func(*args, **kwargs)
            except (ConnectionError, OSError, TimeoutError, asyncio.TimeoutError) as e:
                if is_execution_control_error(e):
                    raise
                logger.error(f"Storage connection error in {operation_name} ({func.__name__}): {e}", exc_info=True)
                # For storage errors, we usually want to continue operation
                # but log the failure for investigation
                return None
            except (KeyError, ValueError, TypeError, AttributeError) as e:
                if is_execution_control_error(e):
                    raise
                logger.error(f"Storage data error in {operation_name} ({func.__name__}): {e}", exc_info=True)
                return None
            except Exception as e:
                if is_execution_control_error(e):
                    raise
                logger.error(f"Storage error in {operation_name} ({func.__name__}): {e}", exc_info=True)
                # For storage errors, we usually want to continue operation
                # but log the failure for investigation
                return None

        @wraps(func)
        def sync_wrapper(*args, **kwargs):
            try:
                return func(*args, **kwargs)
            except (ConnectionError, OSError, TimeoutError) as e:
                if is_execution_control_error(e):
                    raise
                logger.error(f"Storage connection error in {operation_name} ({func.__name__}): {e}", exc_info=True)
                return None
            except (KeyError, ValueError, TypeError, AttributeError) as e:
                if is_execution_control_error(e):
                    raise
                logger.error(f"Storage data error in {operation_name} ({func.__name__}): {e}", exc_info=True)
                return None
            except Exception as e:
                if is_execution_control_error(e):
                    raise
                logger.error(f"Storage error in {operation_name} ({func.__name__}): {e}", exc_info=True)
                return None

        if asyncio.iscoroutinefunction(func):
            return async_wrapper
        else:
            return sync_wrapper

    return decorator


def handle_crypto_errors(func: Callable) -> Callable:
    """Decorator to handle cryptographic errors with proper security logging.

    Crypto errors should be logged with high priority as they may indicate
    security issues or misconfigurations.

    Example:
        @handle_crypto_errors
        def decrypt_api_key(...):
            ...
    """
    @wraps(func)
    async def async_wrapper(*args, **kwargs):
        try:
            return await func(*args, **kwargs)
        except (ValueError, TypeError) as e:
            if is_execution_control_error(e):
                raise
            logger.error(f"Cryptographic parameter error in {func.__name__}: {e}", exc_info=True)
            # Reraise crypto errors as they're usually critical
            raise
        except (OSError, IOError) as e:
            if is_execution_control_error(e):
                raise
            logger.error(f"Cryptographic I/O error in {func.__name__}: {e}", exc_info=True)
            raise
        except Exception as e:
            if is_execution_control_error(e):
                raise
            logger.error(f"Cryptographic operation failed in {func.__name__}: {e}", exc_info=True)
            # Reraise crypto errors as they're usually critical
            raise

    @wraps(func)
    def sync_wrapper(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        except (ValueError, TypeError) as e:
            if is_execution_control_error(e):
                raise
            logger.error(f"Cryptographic parameter error in {func.__name__}: {e}", exc_info=True)
            raise
        except (OSError, IOError) as e:
            if is_execution_control_error(e):
                raise
            logger.error(f"Cryptographic I/O error in {func.__name__}: {e}", exc_info=True)
            raise
        except Exception as e:
            if is_execution_control_error(e):
                raise
            logger.error(f"Cryptographic operation failed in {func.__name__}: {e}", exc_info=True)
            raise

    if asyncio.iscoroutinefunction(func):
        return async_wrapper
    else:
        return sync_wrapper


def with_retry(max_attempts: int = 3, delay: float = 1.0, backoff: float = 2.0):
    """Decorator to retry operations with exponential backoff.

    Args:
        max_attempts: Maximum number of attempts
        delay: Initial delay between attempts in seconds
        backoff: Backoff multiplier for delay

    Example:
        @with_retry(max_attempts=3, delay=1.0)
        async def unreliable_operation():
            ...
    """
    def decorator(func: Callable) -> Callable:
        @wraps(func)
        async def async_wrapper(*args, **kwargs):
            last_error = None
            current_delay = delay

            for attempt in range(max_attempts):
                try:
                    return await func(*args, **kwargs)
                except (openai.APIError, openai.APIConnectionError, httpx.HTTPError, ConnectionError, TimeoutError, asyncio.TimeoutError) as e:
                    if is_execution_control_error(e):
                        raise
                    last_error = e
                    if attempt < max_attempts - 1:  # Don't sleep on the last attempt
                        logger.debug(f"Attempt {attempt + 1} failed in {func.__name__}: {e}. Retrying in {current_delay}s...", exc_info=True)
                        await asyncio.sleep(current_delay)
                        current_delay *= backoff
                    else:
                        logger.error(f"All {max_attempts} attempts failed in {func.__name__}: {e}", exc_info=True)
                except Exception as e:
                    if is_execution_control_error(e):
                        raise
                    last_error = e
                    if attempt < max_attempts - 1:  # Don't sleep on the last attempt
                        logger.debug(f"Attempt {attempt + 1} failed in {func.__name__}: {e}. Retrying in {current_delay}s...", exc_info=True)
                        await asyncio.sleep(current_delay)
                        current_delay *= backoff
                    else:
                        logger.error(f"All {max_attempts} attempts failed in {func.__name__}: {e}", exc_info=True)

            raise last_error

        @wraps(func)
        def sync_wrapper(*args, **kwargs):
            last_error = None
            current_delay = delay

            for attempt in range(max_attempts):
                try:
                    return func(*args, **kwargs)
                except (openai.APIError, openai.APIConnectionError, httpx.HTTPError, ConnectionError, TimeoutError) as e:
                    if is_execution_control_error(e):
                        raise
                    last_error = e
                    if attempt < max_attempts - 1:
                        logger.debug(f"Attempt {attempt + 1} failed in {func.__name__}: {e}. Retrying in {current_delay}s...", exc_info=True)
                        time.sleep(current_delay)
                        current_delay *= backoff
                    else:
                        logger.error(f"All {max_attempts} attempts failed in {func.__name__}: {e}", exc_info=True)
                except Exception as e:
                    if is_execution_control_error(e):
                        raise
                    last_error = e
                    if attempt < max_attempts - 1:
                        logger.debug(f"Attempt {attempt + 1} failed in {func.__name__}: {e}. Retrying in {current_delay}s...", exc_info=True)
                        time.sleep(current_delay)
                        current_delay *= backoff
                    else:
                        logger.error(f"All {max_attempts} attempts failed in {func.__name__}: {e}", exc_info=True)

            raise last_error

        if asyncio.iscoroutinefunction(func):
            return async_wrapper
        else:
            return sync_wrapper

    return decorator


def handle_provider_fallback(providers: list):
    """Decorator to handle provider fallback logic.

    This decorator automatically tries multiple providers in order and collects
    all errors for comprehensive error reporting.

    Args:
        providers: List of provider info objects to try in order

    Example:
        @handle_provider_fallback(available_providers)
        async def try_llm_request(provider_info, ...):
            # This function will be called for each provider until one succeeds
            ...
    """
    def decorator(func: Callable) -> Callable:
        @wraps(func)
        async def async_wrapper(*args, **kwargs):
            errors = {}

            for provider_info in providers:
                try:
                    # Call the function with the current provider
                    return await func(provider_info, *args, **kwargs)
                except (openai.APIError, openai.APIConnectionError, openai.RateLimitError, openai.AuthenticationError) as e:
                    if is_execution_control_error(e):
                        raise
                    provider_name = getattr(provider_info, 'name', str(provider_info))
                    errors[provider_name] = e
                    logger.warning(f"Provider {provider_name} API error: {e}", exc_info=True)
                    continue
                except (httpx.HTTPError, ConnectionError, TimeoutError, asyncio.TimeoutError) as e:
                    if is_execution_control_error(e):
                        raise
                    provider_name = getattr(provider_info, 'name', str(provider_info))
                    errors[provider_name] = e
                    logger.warning(f"Provider {provider_name} network error: {e}", exc_info=True)
                    continue
                except Exception as e:
                    if is_execution_control_error(e):
                        raise
                    provider_name = getattr(provider_info, 'name', str(provider_info))
                    errors[provider_name] = e
                    logger.warning(f"Provider {provider_name} failed: {e}", exc_info=True)
                    continue

            # All providers failed
            raise LLMAllProvidersFailedError(errors)

        @wraps(func)
        def sync_wrapper(*args, **kwargs):
            errors = {}

            for provider_info in providers:
                try:
                    return func(provider_info, *args, **kwargs)
                except (openai.APIError, openai.APIConnectionError, openai.RateLimitError, openai.AuthenticationError) as e:
                    if is_execution_control_error(e):
                        raise
                    provider_name = getattr(provider_info, 'name', str(provider_info))
                    errors[provider_name] = e
                    logger.warning(f"Provider {provider_name} API error: {e}", exc_info=True)
                    continue
                except (httpx.HTTPError, ConnectionError, TimeoutError) as e:
                    if is_execution_control_error(e):
                        raise
                    provider_name = getattr(provider_info, 'name', str(provider_info))
                    errors[provider_name] = e
                    logger.warning(f"Provider {provider_name} network error: {e}", exc_info=True)
                    continue
                except Exception as e:
                    if is_execution_control_error(e):
                        raise
                    provider_name = getattr(provider_info, 'name', str(provider_info))
                    errors[provider_name] = e
                    logger.warning(f"Provider {provider_name} failed: {e}", exc_info=True)
                    continue

            raise LLMAllProvidersFailedError(errors)

        if asyncio.iscoroutinefunction(func):
            return async_wrapper
        else:
            return sync_wrapper

    return decorator
