"""A non-streaming request ends when its cancel token fires, on every route (#4842).

``LLMService`` hands each adapter the request's ``cancel_token``, and the
adapter is what polls it: the service does not. A feature subagent's model
request runs inside a tool batch that Stop joins rather than cancels, so a
request whose adapter ignores the token holds a stopped turn open until the
provider answers. The Anthropic, Ollama, Claude CLI and Codex adapters polled
it; the OpenAI (and so OpenRouter), Google and Vertex adapters did not.

Each case stalls the provider call until the test ends and fires the token
while it waits. The call must end with ``CancelledError`` at once, and the
provider call must itself be cancelled, which is what closes its connection.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from kestrel_sovereign.llm.google_adapter import GoogleAdapter
from kestrel_sovereign.llm.openai_adapter import OpenAIAdapter
from kestrel_sovereign.llm.openrouter_adapter import OpenRouterAdapter
from kestrel_sovereign.llm.vertex_adapter import VertexAIAdapter


class _StalledCall:
    """A provider call that answers nothing until ``release`` is set."""

    def __init__(self):
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.cancelled = False

    async def __call__(self, *_args, **_kwargs):
        self.started.set()
        try:
            await self.release.wait()
        except asyncio.CancelledError:
            self.cancelled = True
            raise
        raise RuntimeError("released after the test ended")


async def _model_record(*_args, **_kwargs):
    return SimpleNamespace(output_token_limit=8192)


def _openai_client(stalled):
    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=stalled)))


def _genai_client(*, lookup=_model_record, generate=_model_record):
    return SimpleNamespace(aio=SimpleNamespace(models=SimpleNamespace(
        get=lookup, generate_content=generate,
    )))


CASES = {
    "openai": (OpenAIAdapter, "gpt-4o", lambda stalled: _openai_client(stalled)),
    "openrouter": (OpenRouterAdapter, "openai/gpt-4o", lambda stalled: _openai_client(stalled)),
    "google": (GoogleAdapter, "gemini-2.5-pro", lambda stalled: _genai_client(generate=stalled)),
    "google-model-lookup": (
        GoogleAdapter, "gemini-2.5-flash", lambda stalled: _genai_client(lookup=stalled),
    ),
    "vertex": (VertexAIAdapter, "gemini-2.5-pro", lambda stalled: _genai_client(generate=stalled)),
}


@pytest.mark.asyncio
@pytest.mark.timeout(30)
@pytest.mark.parametrize("case", sorted(CASES))
async def test_a_request_in_flight_ends_when_its_cancel_token_fires(case):
    adapter_type, model, client_for = CASES[case]
    stalled = _StalledCall()
    stop = {"requested": False}
    call = asyncio.create_task(adapter_type().get_response(
        client_for(stalled), model, [{"role": "user", "content": "list the files"}],
        cancel_token=lambda: stop["requested"],
    ))
    started = asyncio.ensure_future(stalled.started.wait())
    try:
        await asyncio.wait({call, started}, timeout=5, return_when=asyncio.FIRST_COMPLETED)
        assert stalled.started.is_set(), (
            f"the provider call never started: {call.exception() if call.done() else call}"
        )
        stop["requested"] = True
        # ``asyncio.wait`` does not cancel ``call``: a call that ignores its
        # token is still running when this returns.
        await asyncio.wait({call}, timeout=2)
        assert call.done(), "the request ran on after its cancel token fired"
        assert call.cancelled(), call
        assert stalled.cancelled, "the provider call was left running"
    finally:
        started.cancel()
        stalled.release.set()
        await asyncio.gather(call, started, return_exceptions=True)
