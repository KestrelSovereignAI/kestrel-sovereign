"""Request-owned sponsor credentials and wire-level accounting for OpenRouter."""

import json
from decimal import Decimal
from typing import Any

import httpx
import openai

from kestrel_sovereign.services.sponsor_dispatch import (
    DispatchDenied,
    SponsoredDispatch,
)


class SponsorTransport:
    """Bind an immutable policy to a single client. Every retry passes the hook."""

    def __init__(self, dispatch: SponsoredDispatch):
        self.dispatch = dispatch

    def client(self, base_url: str) -> openai.AsyncOpenAI:
        endpoint = httpx.URL(base_url)
        if (
            (
                endpoint.scheme,
                endpoint.host,
                endpoint.port,
                endpoint.raw_path.rstrip(b"/"),
            )
            != ("https", "openrouter.ai", None, b"/api/v1")
            or endpoint.userinfo
            or endpoint.fragment
        ):
            raise DispatchDenied("Unexpected sponsor endpoint")
        return openai.AsyncOpenAI(
            api_key=self.dispatch.policy.credential.get_secret_value(),
            base_url=base_url,
            max_retries=0,
            http_client=httpx.AsyncClient(
                follow_redirects=False,
                trust_env=False,
                event_hooks={"request": [self.authorize]},
            ),
        )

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
            "provider": {
                "allow_fallbacks": False,
                "require_parameters": True,
                "max_price": {
                    "prompt": limit.max_input_rate / 1_000_000,
                    "completion": limit.max_output_rate / 1_000_000,
                    "request": 0,
                },
            },
        }
        return out

    async def authorize(self, request: httpx.Request) -> None:
        # Validate the final wire body, after all SDK option and extra-body merges.
        if request.method != "POST" or request.url != httpx.URL(
            "https://openrouter.ai/api/v1/chat/completions"
        ):
            raise DispatchDenied("Unpriced sponsor endpoint")
        body = json.loads(request.content, parse_float=Decimal)
        policy = self.dispatch.policy
        tariff = policy.tariff
        output = body.get("max_completion_tokens")
        routing = body.get("provider") or {}
        if (
            body.get("model") != policy.model
            or body.get("session_id") != self.dispatch.authority.reference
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
            != {
                "allow_fallbacks": False,
                "require_parameters": True,
                "max_price": {
                    "prompt": Decimal(tariff.max_input_rate).scaleb(-6),
                    "completion": Decimal(tariff.max_output_rate).scaleb(-6),
                    "request": 0,
                },
            }
        ):
            raise DispatchDenied("Unbounded sponsor request")
        await self.dispatch.authorize(tariff.ceiling(output_tokens=output))
