"""The image format an outgoing payload actually carries (#3712, rv-3712-2).

Each built-in adapter folds the observation into the request with its own
``create_messages``. These tests run that real code and classify what it
built, so the reported transport is the attached format, not a declaration.
No network, provider or configuration is involved.
"""

from __future__ import annotations

import pytest

from kestrel_sovereign.llm.anthropic_adapter import AnthropicAdapter
from kestrel_sovereign.llm.claude_cli_adapter import ClaudeCliAdapter
from kestrel_sovereign.llm.google_adapter import GoogleAdapter
from kestrel_sovereign.llm.image_transport import (
    ANTHROPIC_CONTENT_BLOCK,
    CODEX_IMAGE_URL,
    CODEX_LOCAL_IMAGE,
    GEMINI_INLINE_DATA,
    IMAGE_TRANSPORTS,
    NOT_SENT,
    OLLAMA_IMAGES,
    OPENAI_IMAGE_URL,
    UNKNOWN,
    classify_codex_turn_input,
    classify_image_transport,
)
from kestrel_sovereign.llm.ollama_adapter import OllamaAdapter
from kestrel_sovereign.llm.openai_adapter import OpenAIAdapter
from kestrel_sovereign.llm.openrouter_adapter import OpenRouterAdapter
from tests.unit.visual_computer.test_inference import PNG

TURN = [{"role": "system", "content": "Inspect the screenshot."}, {"role": "user", "content": "What is shown?"}]


@pytest.mark.parametrize(("adapter", "expected"), [
    (OpenAIAdapter(), OPENAI_IMAGE_URL),
    (OpenRouterAdapter(), OPENAI_IMAGE_URL),
    (AnthropicAdapter(), ANTHROPIC_CONTENT_BLOCK),
    (ClaudeCliAdapter(), ANTHROPIC_CONTENT_BLOCK),
    (GoogleAdapter(), GEMINI_INLINE_DATA),
    (OllamaAdapter(), OLLAMA_IMAGES),
], ids=lambda value: type(value).__name__ if not isinstance(value, str) else value)
def test_each_adapter_attaches_the_format_it_declares(adapter, expected):
    attached = adapter.attach_images_to_last_user_message(list(TURN), [PNG])
    assert classify_image_transport(attached) == expected
    # The declaration agrees for every built-in adapter; the classifier, not
    # the declaration, is what an attempt reports.
    assert adapter.provider_capabilities().vision_input_mode.value == expected


def test_a_payload_without_an_image_is_not_sent():
    assert classify_image_transport(TURN) == NOT_SENT
    assert classify_image_transport([]) == NOT_SENT
    # A fold that found no user turn to rebuild returns the list unchanged.
    assert classify_image_transport([{"role": "assistant", "content": [{"type": "text", "text": "x"}]}]) == NOT_SENT


@pytest.mark.parametrize("messages", [
    # Two formats in one payload.
    [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}]},
     {"role": "user", "content": "q", "images": ["AA=="]}],
    # An image part in a shape no adapter here builds.
    [{"role": "user", "content": [{"type": "input_image", "image_url": "data:image/png;base64,AA=="}]}],
    [{"role": "user", "content": [{"type": "image", "source": {"type": "url", "url": "https://x.test/a.png"}}]}],
])
def test_an_ambiguous_or_unfamiliar_image_is_unknown(messages):
    assert classify_image_transport(messages) == UNKNOWN


def test_non_dict_entries_are_ignored():
    assert classify_image_transport([None, "text", 3, {"role": "user", "content": None}]) == NOT_SENT


@pytest.mark.parametrize(("items", "expected"), [
    ([{"type": "text", "text": "q"}, {"type": "localImage", "path": "/tmp/a.png"}], CODEX_LOCAL_IMAGE),
    ([{"type": "text", "text": "q"}, {"type": "image", "url": "data:image/bmp;base64,AA=="}], CODEX_IMAGE_URL),
    ([{"type": "text", "text": "q"}], NOT_SENT),
    ([{"type": "localImage", "path": "/tmp/a.png"}, {"type": "image", "url": "data:x"}], UNKNOWN),
    ([{"type": "remoteImage", "url": "https://x.test/a.png"}], UNKNOWN),
])
def test_codex_turn_input_is_classified_from_the_app_server_items(items, expected):
    assert classify_codex_turn_input(items) == expected


def test_every_reported_value_is_enumerated():
    assert IMAGE_TRANSPORTS == {
        OPENAI_IMAGE_URL, ANTHROPIC_CONTENT_BLOCK, GEMINI_INLINE_DATA, OLLAMA_IMAGES,
        CODEX_LOCAL_IMAGE, CODEX_IMAGE_URL, NOT_SENT, UNKNOWN,
    }
