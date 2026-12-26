"""Request-owned sponsor credentials and wire-level accounting for OpenRouter."""

import json
from decimal import Decimal, InvalidOperation
from typing import Any

import httpx
import openai

from kestrel_sovereign.services.sponsor_dispatch import (
    DispatchDenied,
    SponsoredDispatch,
)


class _SponsoredHTTPTransport(httpx.AsyncHTTPTransport):
    """Run after all HTTP observers and native admission validators."""

    def __init__(self, guard: "SponsorTransport"):
        super().__init__(trust_env=False, retries=0)
        self.guard = guard

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        from kestrel_sovereign.execution_custody import require_execution_work

        require_execution_work()
        await self.guard.verify_endpoints()
        require_execution_work()
        await self.guard.authorize(request)
        return await super().handle_async_request(request)


class SponsorTransport:
    """Bind an immutable policy to a single client. Every attempt passes the transport."""

    def __init__(self, dispatch: SponsoredDispatch):
        self.dispatch = dispatch
        self.endpoint = httpx.URL(dispatch.policy.base_url)

    def require_endpoint(self, base_url: str | httpx.URL) -> None:
        endpoint = httpx.URL(base_url)
        if (
            (
                endpoint.scheme,
                endpoint.host,
                endpoint.port,
                endpoint.raw_path.rstrip(b"/"),
            )
            != ("https", self.endpoint.host, None, b"/api/v1")
            or endpoint.userinfo
            or endpoint.fragment
        ):
            raise DispatchDenied("Unexpected sponsor endpoint")

    def client(self, base_url: str | httpx.URL) -> openai.AsyncOpenAI:
        self.require_endpoint(base_url)
        key = self.dispatch.policy.credential.get_secret_value()
        headers = {"Authorization": f"Bearer {key}"}
        if self.dispatch.policy.region == "us":
            headers["X-OpenRouter-Cache"] = "false"
        return openai.AsyncOpenAI(
            api_key=key,
            default_headers=headers,
            base_url=base_url,
            max_retries=0,
            http_client=httpx.AsyncClient(
                follow_redirects=False,
                trust_env=False,
                transport=_SponsoredHTTPTransport(self),
            ),
        )

    async def verify_endpoints(self) -> None:
        # max_price covers base token and request prices, not separate cache
        # charges. Check every upstream, including alternate service tiers.
        # This public, credential-free lookup carries no messages or headers
        # from the billable request. A failed check stops before its debit.
        from kestrel_sovereign.execution_custody import owned_native_http_client

        model = self.dispatch.policy.model
        async with owned_native_http_client(
            httpx.AsyncClient(trust_env=False, follow_redirects=False)
        ) as client:
            response = await client.get(
                f"{self.endpoint}/models/{model}/endpoints"
            )
            response.raise_for_status()
            self.require_bounded_endpoints(response.json()["data"])

    def require_bounded_endpoints(self, data: dict[str, Any]) -> None:
        policy = self.dispatch.policy
        endpoints = data.get("endpoints")
        if (
            data.get("id") != policy.model
            or not isinstance(endpoints, list)
            or not endpoints
        ):
            raise DispatchDenied("No verified sponsor endpoints")
        # A base slug matches additional variants. The independent provider
        # contract must bound the whole prefix, even if the catalog changes.
        matched = False
        for upstream in endpoints:
            tag = upstream.get("tag")
            if not isinstance(tag, str) or not tag:
                raise DispatchDenied("Unknown sponsor provider")
            if tag != policy.provider_slug and not tag.startswith(
                policy.provider_slug + "/"
            ):
                continue
            matched |= tag == policy.provider_slug
            prices = upstream.get("pricing")
            context = upstream.get("context_length")
            if (
                type(context) is not int
                or not 0 < context <= policy.provider_context_tokens
                or not isinstance(prices, dict)
                or not {"prompt", "completion"} <= prices.keys()
            ):
                raise DispatchDenied("Unverified sponsor endpoint")
            for name, value in prices.items():
                # Native web search is not admitted by this text-only transport.
                if name in {"prompt", "completion", "discount", "web_search"}:
                    continue
                try:
                    rate = Decimal(str(value))
                except InvalidOperation as exc:
                    raise DispatchDenied("Invalid endpoint pricing") from exc
                # Cache reads replace ordinary input. Reject additional writes
                # (all TTLs) and any other separately billed token/effect class.
                cap = (
                    Decimal(policy.tariff.max_input_rate).scaleb(-12)
                    if name == "input_cache_read"
                    else 0
                )
                if not rate.is_finite() or not 0 <= rate <= cap:
                    raise DispatchDenied("Unbounded endpoint surcharge")
        if not matched:
            raise DispatchDenied("Approved sponsor endpoint missing")

    def _provider_preferences(
        self, prompt_price: float | Decimal, completion_price: float | Decimal
    ) -> dict[str, Any]:
        policy = self.dispatch.policy
        routing: dict[str, Any] = {
            "only": [policy.provider_slug],
            "allow_fallbacks": False,
            "require_parameters": True,
            "max_price": {
                "prompt": prompt_price,
                "completion": completion_price,
                "request": 0,
            },
        }
        if policy.region == "us":
            routing.update(zdr=True, data_collection="deny")
        return routing

    def options(self, model: str, options: dict[str, Any]) -> dict[str, Any]:
        policy = self.dispatch.policy
        if model != policy.model:
            raise DispatchDenied("Unapproved sponsor model")
        limit = policy.tariff
        out = dict(options)
        extra = out.get("extra_body") or {}
        if set(extra) - {"usage"} or set(out) - {
            "extra_body",
            "max_completion_tokens",
            "temperature",
            "top_p",
            "frequency_penalty",
            "presence_penalty",
            "response_format",
            "tools",
            "tool_choice",
            "reasoning_effort",
        }:
            raise DispatchDenied("Unpriced sponsor request option")
        requested = out.get("max_completion_tokens", limit.output_tokens)
        if type(requested) is not int or requested <= 0:
            raise DispatchDenied("Invalid sponsored output ceiling")
        out["max_completion_tokens"] = min(requested, limit.output_tokens)
        out["extra_body"] = {
            "usage": {"include": True},
            "session_id": self.dispatch.authority.reference,
            "provider": self._provider_preferences(
                limit.max_input_rate / 1_000_000, limit.max_output_rate / 1_000_000
            ),
        }
        if policy.region == "us":
            out["extra_body"]["service_tier"] = "default"
        return out

    async def authorize(self, request: httpx.Request) -> None:
        # Validate the final wire body, after all SDK option and extra-body merges.
        expected_url = self.endpoint.copy_with(path="/api/v1/chat/completions")
        if request.method != "POST" or request.url != expected_url:
            raise DispatchDenied("Unpriced sponsor endpoint")
        key = self.dispatch.policy.credential.get_secret_value()
        if (
            request.headers.get_list("authorization") != [f"Bearer {key}"]
            or request.headers.get_list("host") != [self.endpoint.host]
            or (
                self.dispatch.policy.region == "us"
                and request.headers.get_list("x-openrouter-cache") != ["false"]
            )
            or "x-api-key" in request.headers
            or "proxy-authorization" in request.headers
        ):
            raise DispatchDenied("Unexpected sponsor authorization")
        body = json.loads(request.content, parse_float=Decimal)
        policy = self.dispatch.policy
        tariff = policy.tariff
        output = body.get("max_completion_tokens")
        routing = body.get("provider") or {}
        regional = policy.region == "us"
        if (
            body.get("model") != policy.model
            or body.get("session_id") != self.dispatch.authority.reference
            or (regional and body.get("service_tier") != "default")
            or (not regional and "service_tier" in body)
            or set(body)
            - {
                "model",
                "messages",
                "session_id",
                "provider",
                "usage",
                "stream",
                "stream_options",
                "max_completion_tokens",
                "tools",
                "tool_choice",
                "response_format",
                "temperature",
                "top_p",
                "frequency_penalty",
                "presence_penalty",
                "reasoning_effort",
                "service_tier",
            }
            or any(tool.get("type") != "function" for tool in body.get("tools", ()))
            or any(
                isinstance(m.get("content"), list)
                and any(part.get("type") != "text" for part in m["content"])
                for m in body["messages"]
            )
            or type(output) is not int
            or not 0 < output <= tariff.output_tokens
            or routing
            != self._provider_preferences(
                Decimal(tariff.max_input_rate).scaleb(-6),
                Decimal(tariff.max_output_rate).scaleb(-6),
            )
        ):
            raise DispatchDenied("Unbounded sponsor request")
        from kestrel_sovereign.execution_custody import (
            require_native_execution_admission,
        )

        # Native checks can wait while consent is withdrawn. Revalidate the
        # binding under lock and commit the debit as the final awaited step.
        await require_native_execution_admission()
        await self.dispatch.authorize(tariff.ceiling(output_tokens=output))
