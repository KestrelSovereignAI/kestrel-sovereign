"""Integration test: Anthropic cache_control works end-to-end (issue #705).

Requires ``ANTHROPIC_API_KEY`` in env (or ``.env`` — auto-loaded via
python-dotenv).  Skipped in CI unless the key is present; useful
locally to confirm the cache hints are actually landing and the server
reports cache_read_input_tokens on turn 2.

The cache-hit tests use a long system prompt that exceeds the cache minimum
for Sonnet 5.5 and Opus 4.8. If overriding the benchmark model, use one with
a cache minimum below the prompt length.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Dict, List

import anthropic
import pytest
from kestrel_sdk.llm import RequestOptions

from kestrel_sovereign.llm.anthropic_adapter import AnthropicAdapter
from scripts.bench_prompt_cache_providers import (
    anthropic_bench_options,
    resolve_anthropic_bench_model,
)

# Auto-load .env so running this file directly picks up ANTHROPIC_API_KEY.
try:
    from dotenv import load_dotenv as _load_dotenv
    _env = Path(__file__).resolve().parents[2] / ".env"
    if _env.exists():
        _load_dotenv(_env, override=False)
except ImportError:
    pass

PADDING = "\n".join(
    f"- Reminder {i}: be helpful and consistent across turns."
    for i in range(200)
)

LARGE_SYSTEM_PROMPT = (
    "You are a benchmark assistant for issue #705.  Reply in one short "
    "sentence, nothing else.  Additional reminders follow so the system "
    "prompt exceeds Anthropic's minimum cacheable prefix length:\n"
    f"{PADDING}"
)


def _api_key() -> str | None:
    return os.environ.get("ANTHROPIC_API_KEY")


@pytest.fixture
def cache_bench_request() -> tuple[str, RequestOptions]:
    model = resolve_anthropic_bench_model()
    return model, RequestOptions(raw=anthropic_bench_options(model))


def _inline_system_model() -> str:
    # Opus 4.8 is the first Anthropic model family that accepts inline
    # mid-conversation system turns on the native Messages API.
    return os.environ.get("ANTHROPIC_INLINE_SYSTEM_MODEL", "claude-opus-4-8")


def _usage_numbers(resp) -> Dict[str, int]:
    usage = getattr(resp.raw, "usage", None)
    return {
        "input": getattr(usage, "input_tokens", 0) or 0,
        "write": getattr(usage, "cache_creation_input_tokens", 0) or 0,
        "read": getattr(usage, "cache_read_input_tokens", 0) or 0,
    }


@pytest.mark.asyncio
async def test_anthropic_cache_read_on_turn_two_real_api(cache_bench_request):
    """Real two-turn conversation against Anthropic.  Asserts the
    end-to-end cache story holds:

      * Cross-turn caching WORKS — turn 2 reads the system prefix from
        cache (non-zero `cache_read_input_tokens`).  This is the whole
        point of this ticket.
      * Uncached ("regular") input on turn 2 is only the new tail
        content: the fresh user question plus the newly-cached previous-
        turn delta.  Specifically, `input_tokens` on turn 2 should be
        much smaller than turn 1's system prompt size.

    Deliberately does NOT assert on turn 1's cache_creation, because
    Anthropic's cache may already hold this system prompt from prior
    runs of this test — in that case turn 1 reads and turn 2 also reads.
    The invariant we care about is "the same prefix hits cache across
    turns", and that's covered by the T2 read assertion.
    """
    key = _api_key()
    if not key:
        pytest.skip("ANTHROPIC_API_KEY not set — skipping real-network test")

    client = anthropic.AsyncAnthropic(api_key=key)
    adapter = AnthropicAdapter()
    model, options = cache_bench_request

    # Turn 1: first message in the conversation.
    messages_t1 = [
        {"role": "system", "content": LARGE_SYSTEM_PROMPT},
        {"role": "user", "content": "What is 2+2?  Numeric answer only."},
    ]
    resp_t1 = await adapter.get_response(
        client=client,
        model=model,
        messages=messages_t1,
        max_tokens=16,
        request_options=options,
    )
    raw_t1 = resp_t1.raw
    usage_t1 = getattr(raw_t1, "usage", None)
    cache_creation_t1 = getattr(usage_t1, "cache_creation_input_tokens", 0) or 0
    cache_read_t1 = getattr(usage_t1, "cache_read_input_tokens", 0) or 0
    input_tokens_t1 = getattr(usage_t1, "input_tokens", 0) or 0

    # Turn 2: same system prompt + a new user question, plus turn 1's
    # exchange in history (penultimate marker caches that exchange for
    # later turns).  The system prefix should hit cache here.
    messages_t2 = messages_t1 + [
        {"role": "assistant", "content": resp_t1.content or ""},
        {"role": "user", "content": "What is 3+3?  Numeric answer only."},
    ]
    resp_t2 = await adapter.get_response(
        client=client,
        model=model,
        messages=messages_t2,
        max_tokens=16,
        request_options=options,
    )
    raw_t2 = resp_t2.raw
    usage_t2 = getattr(raw_t2, "usage", None)
    cache_creation_t2 = getattr(usage_t2, "cache_creation_input_tokens", 0) or 0
    cache_read_t2 = getattr(usage_t2, "cache_read_input_tokens", 0) or 0
    input_tokens_t2 = getattr(usage_t2, "input_tokens", 0) or 0

    try:
        close = getattr(client, "close", None)
        if close is not None:
            await close()
    except Exception:
        pass

    # Report to stderr for local-run visibility.
    print(
        f"\n[{model}] "
        f"T1 input={input_tokens_t1} write={cache_creation_t1} read={cache_read_t1} | "
        f"T2 input={input_tokens_t2} write={cache_creation_t2} read={cache_read_t2}",
        file=sys.stderr,
    )

    # Core invariant: cross-turn caching works.  On turn 2 the system
    # prefix is read from cache.
    assert cache_read_t2 > 0, (
        "Turn 2 should have read from cache (non-zero "
        "cache_read_input_tokens).  If zero, the marker placement is not "
        "producing a stable prefix across turns.\n"
        f"T1 write={cache_creation_t1} read={cache_read_t1} input={input_tokens_t1}\n"
        f"T2 write={cache_creation_t2} read={cache_read_t2} input={input_tokens_t2}"
    )

    # Corollary: uncached tokens on turn 2 should be much smaller than
    # the system prompt (which is now cached).  LARGE_SYSTEM_PROMPT is
    # ~2000 tokens; turn 2's `input_tokens` should be well under that.
    # (It covers only the new user message — the history marker covers
    # turn 1's user/assistant exchange.)
    assert input_tokens_t2 < 200, (
        "Turn 2's uncached input_tokens is larger than expected — the "
        "cache is missing more than the new user message.\n"
        f"input_tokens_t2={input_tokens_t2}"
    )


@pytest.mark.asyncio
async def test_anthropic_cache_compounds_across_three_turns_with_two_history_markers(
    cache_bench_request,
):
    """Three-turn conversation proves compound cache reads: turn 3's
    cache_read must exceed turn 2's, indicating the prior turn's
    history-end entry is being re-read on top of the system prefix.

    **Requires TWO history markers, not one.** Empirically verified:
    with only ``messages[-2]`` marked, T3 cache_read stays flat at the
    system-prefix size — Anthropic's cache is indexed by marker
    position, not arbitrary longest-prefix match, so T3's marker at its
    own [-2] never queries T2's cached entry. Marking ``messages[-4]``
    on T3 (which is the same position that was T2's [-2]) is what asks
    Anthropic to hit that entry.

    Also requires byte-stability between ``messages[-4]`` at T3 and
    ``messages[-2]`` at T2. This test controls for that by constructing
    T3's messages as ``messages_t2 + [assistant_t2, user_t3]`` so the
    shared prefix is literally identical bytes. In the live application,
    that invariant is upheld by the atomic-storage contract
    (``metadata.sent_form=True`` on user rows —
    see ``agent/context_builder.py`` and ``agent/streaming.py``).

    If T3 read == T2 read: either the [-4] marker is missing or the
    bytes at [-4] of T3 don't match [-2] of T2. Investigate prefix
    stability before adding more markers.
    """
    key = _api_key()
    if not key:
        pytest.skip("ANTHROPIC_API_KEY not set — skipping real-network test")

    client = anthropic.AsyncAnthropic(api_key=key)
    adapter = AnthropicAdapter()
    model, options = cache_bench_request

    base = [
        {"role": "system", "content": LARGE_SYSTEM_PROMPT},
        {"role": "user", "content": "What is 2+2? Numeric answer only."},
    ]
    resp_t1 = await adapter.get_response(
        client=client, model=model, messages=base, max_tokens=16,
        request_options=options,
    )

    messages_t2 = base + [
        {"role": "assistant", "content": resp_t1.content or ""},
        {"role": "user", "content": "What is 3+3? Numeric answer only."},
    ]
    resp_t2 = await adapter.get_response(
        client=client, model=model, messages=messages_t2, max_tokens=16,
        request_options=options,
    )
    usage_t2 = getattr(resp_t2.raw, "usage", None)
    cache_read_t2 = getattr(usage_t2, "cache_read_input_tokens", 0) or 0

    messages_t3 = messages_t2 + [
        {"role": "assistant", "content": resp_t2.content or ""},
        {"role": "user", "content": "What is 4+4? Numeric answer only."},
    ]
    resp_t3 = await adapter.get_response(
        client=client, model=model, messages=messages_t3, max_tokens=16,
        request_options=options,
    )
    usage_t3 = getattr(resp_t3.raw, "usage", None)
    cache_read_t3 = getattr(usage_t3, "cache_read_input_tokens", 0) or 0
    cache_creation_t3 = getattr(usage_t3, "cache_creation_input_tokens", 0) or 0
    input_tokens_t3 = getattr(usage_t3, "input_tokens", 0) or 0

    try:
        close = getattr(client, "close", None)
        if close is not None:
            await close()
    except Exception:
        pass

    print(
        f"\n[{model}] T2 read={cache_read_t2} | "
        f"T3 input={input_tokens_t3} write={cache_creation_t3} read={cache_read_t3}",
        file=sys.stderr,
    )

    # T3 must hit cache at all — the system prefix alone should always
    # hit, even without the [-4] marker.
    assert cache_read_t3 > 0, (
        "Turn 3 should have read from cache. If zero, even the system "
        "prefix isn't being cached — something is badly wrong with the "
        "adapter's cache_control wiring."
    )

    # Compounding: T3 must read STRICTLY MORE than T2 because T3's [-4]
    # marker queries the entry T2 wrote at its [-2] position. If equal,
    # the [-4] marker isn't present or isn't hitting — don't add more
    # markers without first checking prefix byte-stability and that
    # _messages_with_penultimate_cache_marker is placing both markers.
    assert cache_read_t3 > cache_read_t2, (
        "Turn 3 cache read did not exceed turn 2 cache read — the "
        "[-4] history marker is not compounding. Verify that:\n"
        "  1. _messages_with_penultimate_cache_marker places markers at "
        "BOTH messages[-2] and messages[-4] when history is long enough.\n"
        "  2. messages[-4] of T3 is byte-identical to messages[-2] of T2 "
        "(atomic-storage contract in agent/context_builder.py).\n"
        f"T2 read={cache_read_t2} T3 read={cache_read_t3}"
    )


@pytest.mark.asyncio
async def test_anthropic_tiny_prompt_silent_no_op_under_threshold(cache_bench_request):
    """A prompt below the model's cache minimum should still succeed —
    Anthropic silently no-ops the cache_control markers rather than
    erroring.  The response reports zero cache_read and zero
    cache_creation.  Confirms the adapter doesn't break on short prompts.
    """
    key = _api_key()
    if not key:
        pytest.skip("ANTHROPIC_API_KEY not set — skipping real-network test")

    client = anthropic.AsyncAnthropic(api_key=key)
    adapter = AnthropicAdapter()
    model, options = cache_bench_request

    # Intentionally tiny so it stays below the model's cache minimum.
    messages = [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "Reply 'ok' only."},
    ]

    resp = await adapter.get_response(
        client=client, model=model, messages=messages, max_tokens=8,
        request_options=options,
    )
    try:
        close = getattr(client, "close", None)
        if close is not None:
            await close()
    except Exception:
        pass

    usage = getattr(resp.raw, "usage", None)
    cache_read = getattr(usage, "cache_read_input_tokens", 0) or 0
    cache_creation = getattr(usage, "cache_creation_input_tokens", 0) or 0

    # Silent no-op: both should be zero (or absent — None).  Non-zero on
    # the first call of a sub-threshold prompt would mean Anthropic
    # started accepting below-threshold caches, which would be a nice
    # upgrade but nothing here depends on.
    assert cache_read == 0, (
        f"Expected zero cache_read on sub-threshold prompt, got {cache_read}"
    )
    # We do NOT assert cache_creation == 0 — Anthropic may decide to
    # cache anyway in the future, and that would be fine.


@pytest.mark.asyncio
async def test_anthropic_mid_conversation_system_message_real_api():
    """Real Opus 4.8 run for issue #1496's inline-system transport path.

    The test proves three things:

      * Turn 2 introduces an inline system turn without collapsing reads
        of the already-cached top-level system prefix.
      * The model obeys the inline system instruction, proving the
        operator-level turn reached the wire as ``role: "system"``.
      * Once the inline system turn is stable history, a later request
        reads the larger compound prefix that includes it. The read is
        necessarily observed on turn 4: by design, the newly introduced
        system turn is not marked on turn 2, becomes part of a marked
        stable prefix on turn 3, then is read from cache on turn 4.
    """
    key = _api_key()
    if not key:
        pytest.skip("ANTHROPIC_API_KEY not set — skipping real-network test")

    client = anthropic.AsyncAnthropic(api_key=key)
    adapter = AnthropicAdapter()
    model = _inline_system_model()
    if not adapter._model_supports_inline_system(model):
        pytest.skip(f"{model!r} does not pass the Opus 4.8 inline-system gate")

    marker = "INLINE-SYSTEM-1496"
    system_prompt = (
        LARGE_SYSTEM_PROMPT
        + "\nIf a later system message asks for an exact marker, obey it."
    )
    messages_t1 = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": "Reply with the word ready."},
    ]

    try:
        resp_t1 = await adapter.get_response(
            client=client,
            model=model,
            messages=messages_t1,
            max_tokens=32,
            keep_trailing_system=True,
        )

        messages_t2 = messages_t1 + [
            {"role": "assistant", "content": resp_t1.content or ""},
            {"role": "user", "content": "Acknowledge the current operator fact."},
            {
                "role": "system",
                "content": (
                    f"For this assistant response, include the exact marker "
                    f"{marker}."
                ),
            },
        ]
        resp_t2 = await adapter.get_response(
            client=client,
            model=model,
            messages=messages_t2,
            max_tokens=64,
            keep_trailing_system=True,
        )
        usage_t2 = _usage_numbers(resp_t2)

        messages_t3 = messages_t2 + [
            {"role": "assistant", "content": resp_t2.content or ""},
            {"role": "user", "content": "Reply with the word stable."},
        ]
        resp_t3 = await adapter.get_response(
            client=client,
            model=model,
            messages=messages_t3,
            max_tokens=32,
            keep_trailing_system=True,
        )
        usage_t3 = _usage_numbers(resp_t3)

        messages_t4 = messages_t3 + [
            {"role": "assistant", "content": resp_t3.content or ""},
            {"role": "user", "content": "Reply with the word cached."},
        ]
        resp_t4 = await adapter.get_response(
            client=client,
            model=model,
            messages=messages_t4,
            max_tokens=32,
            keep_trailing_system=True,
        )
        usage_t4 = _usage_numbers(resp_t4)
    finally:
        try:
            close = getattr(client, "close", None)
            if close is not None:
                await close()
        except Exception:
            pass

    print(
        f"\n[{model}] inline-system "
        f"T2 input={usage_t2['input']} write={usage_t2['write']} read={usage_t2['read']} | "
        f"T3 input={usage_t3['input']} write={usage_t3['write']} read={usage_t3['read']} | "
        f"T4 input={usage_t4['input']} write={usage_t4['write']} read={usage_t4['read']}",
        file=sys.stderr,
    )

    assert usage_t2["read"] > 0, (
        "Turn 2 should preserve and read the cached top-level system prefix "
        "while introducing the inline system turn."
    )
    assert marker in (resp_t2.content or ""), (
        "Turn 2 response did not include the inline-system marker; the "
        "mid-conversation system instruction may not have reached the model."
    )
    assert usage_t4["read"] > usage_t3["read"], (
        "Turn 4 should read the larger compound prefix written on turn 3, "
        "which includes the now-stable inline system turn.\n"
        f"T3={usage_t3} T4={usage_t4}"
    )
