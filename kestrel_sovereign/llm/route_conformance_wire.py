"""Bounded wire evidence for one direct Chat Completions adapter call."""

from __future__ import annotations

import json
import re

import httpx
import httpx2


class WireRefusal(ValueError):
    """The adapter did not construct a request inside the probe's contract."""


_REQUEST_FIELDS = frozenset({
    "model", "messages", "max_completion_tokens", "max_tokens", "reasoning_effort",
    "tools", "tool_choice", "stream", "stream_options", "response_format", "n",
})
_MAX_REQUEST_BYTES = 64 * 1024
_MAX_RESPONSE_BYTES = 2 * 1024 * 1024
REASONING_SETTING_PATTERN = r"^[a-z][a-z0-9_-]{0,31}$"


def _count(value):
    return value if type(value) is int and value >= 0 else None


def _sse_objects(body):
    data = []
    for line in body.splitlines():
        if line.startswith(b"data:"):
            data.append(line[5:].removeprefix(b" "))
        elif not line and data:
            event = b"\n".join(data).strip()
            if event and event != b"[DONE]":
                yield json.loads(event)
            data.clear()


class CompletionEvidence(httpx.AsyncBaseTransport, httpx2.AsyncBaseTransport):
    """Forward at most one pinned request via the route's existing HTTP client.

    Even retries inside an adapter reach this same transport. The borrowed
    route client retains its TLS configuration and is never closed here.
    """

    def __init__(self, client, *, model, reasoning_effort, output_cap, streaming):
        self._http = client._client
        self._transport_sdk = httpx2 if isinstance(self._http, httpx2.AsyncClient) else httpx
        base = client.base_url
        self._url = base.copy_with(path=base.path.rstrip("/") + "/chat/completions")
        self.model = model
        self.effort = reasoning_effort
        self.output_cap = output_cap
        self.streaming = streaming
        self.sent = False
        self.request_error = None
        self.response_status = None
        self.body = bytearray()
        self.request = None
        self.request_effort = None

    def scoped_client(self):
        return self._transport_sdk.AsyncClient(transport=self, trust_env=False)

    @property
    def successful_response(self):
        return self.response_status is not None and 200 <= self.response_status < 300

    @property
    def provider_unavailable(self):
        status = self.response_status
        return status is not None and (status == 429 or 500 <= status < 600)

    def refuse(self, reason):
        self.request_error = reason
        raise WireRefusal(reason)

    async def handle_async_request(self, request):
        if self.request_error is not None:
            raise WireRefusal(self.request_error)
        if self.sent:
            self.refuse("extra_request")
        if request.method != "POST" or str(request.url) != str(self._url):
            self.refuse("unexpected_target")
        raw = request.content
        if len(raw) > _MAX_REQUEST_BYTES:
            self.refuse("request_too_large")
        try:
            body = json.loads(raw)
        except ValueError:
            self.refuse("invalid_wire_json")
        if not isinstance(body, dict) or body.keys() - _REQUEST_FIELDS:
            self.refuse("unexpected_request_fields")
        messages = body.get("messages")
        if not isinstance(messages, list) or not messages or any(not isinstance(item, dict) for item in messages):
            self.refuse("invalid_wire_messages")
        if body.get("model") != self.model:
            self.refuse("request_model_mismatch")
        caps = [body[key] for key in ("max_completion_tokens", "max_tokens") if key in body]
        if len(caps) != 1 or _count(caps[0]) != self.output_cap or _count(body.get("n", 1)) != 1:
            self.refuse("output_budget_not_applied")
        effort = body.get("reasoning_effort")
        if isinstance(effort, str) and re.fullmatch(REASONING_SETTING_PATTERN, effort):
            self.request_effort = effort
        if effort != self.effort:
            self.refuse("reasoning_setting_not_applied")
        if body.get("stream", False) is not self.streaming:
            self.refuse("streaming_mode_not_applied")
        self.request = body
        self.sent = True
        response = await self._http.send(request, stream=True, follow_redirects=False)
        self.response_status = response.status_code
        headers = response.headers.copy()
        headers.pop("content-encoding", None)
        headers.pop("content-length", None)
        return self._transport_sdk.Response(
            response.status_code, headers=headers, stream=_ObservedBody(response, self.body),
        )

    def observe(self):
        """Read terminal, usage and identity evidence from the native exchange."""
        if not self.successful_response:
            return None, False, None
        try:
            items = _sse_objects(self.body) if self.streaming else [json.loads(self.body)]
            objects = [item for item in items if isinstance(item, dict)]
        except ValueError:
            return None, False, None
        models = {item["model"] for item in objects
                  if isinstance(item.get("model"), str) and item["model"]}
        reasons = set()
        for item in objects:
            choices = item.get("choices")
            if not isinstance(choices, list):
                continue
            for choice in choices:
                if not isinstance(choice, dict):
                    continue
                reason = choice.get("finish_reason")
                if isinstance(reason, str) and reason:
                    reasons.add(reason)
                message = choice.get("message") or choice.get("delta")
                if isinstance(message, dict) and message.get("refusal"):
                    reasons.add("refusal")
        # Some Chat Completions servers finish with stop and signal refusal
        # separately in a message field.
        if reasons == {"stop", "refusal"}:
            reasons = {"refusal"}
        native_stop = next(iter(reasons)) if len(reasons) == 1 else None
        usage = next(
            (item["usage"] for item in reversed(objects) if isinstance(item.get("usage"), dict)),
            None,
        )
        if len(models) != 1 or usage is None:
            return None, bool(models - {self.model}), native_stop
        model = models.pop()
        prompt = _count(usage.get("prompt_tokens"))
        completion = _count(usage.get("completion_tokens"))
        raw_details = usage.get("completion_tokens_details")
        details = raw_details if isinstance(raw_details, dict) else {}
        if not model or len(model) > 256 or not model.isascii() or not model.isprintable():
            return None, True, native_stop
        return {
            "serving_model": model,
            "input_tokens": prompt,
            "output_tokens": completion,
            "reasoning_tokens": _count(details.get("reasoning_tokens")),
        }, model != self.model, native_stop


class _ObservedBody(httpx.AsyncByteStream, httpx2.AsyncByteStream):
    def __init__(self, response, buffer):
        self._response = response
        self._buffer = buffer

    async def __aiter__(self):
        async for chunk in self._response.aiter_bytes():
            if len(self._buffer) + len(chunk) > _MAX_RESPONSE_BYTES:
                raise WireRefusal("response_too_large")
            self._buffer.extend(chunk)
            yield chunk

    async def aclose(self):
        await self._response.aclose()
