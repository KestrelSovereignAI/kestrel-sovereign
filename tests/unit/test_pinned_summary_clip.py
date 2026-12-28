"""A question that matches the pinned summary still finds it through recall.

The pinned summary has a message of its own, so recall leaves its row out of
the five memories it returns. That message is not always what the model gets:
a reused Codex thread is sent only the live message, and a smaller serving
window can drop it. So recall shows the row as well, as a 200-character clip
in a place on top of the five, when it would have returned the row had it not
been left out.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
import uuid
from types import SimpleNamespace

import pytest
from kestrel_sdk.llm.decisions import DecisionTimeout

from kestrel_sovereign.agent import context_manager as planner
from kestrel_sovereign.agent.context_manager import ContextManager
from kestrel_sovereign.agent.pinned_summary import (
    PINNED_SUMMARY_KEY, PINNED_SUMMARY_SENT_KEY, served_pinned_summary_metadata,
)
from kestrel_sovereign.agent.token_counter import _discovered_context_limits, get_token_counter
from kestrel_sovereign.agent.token_budget import RESPONSE_RESERVE
from kestrel_sovereign.execution_custody import ExecutionAuthorityError
from kestrel_sovereign.llm.streaming import PromptAttempt
from kestrel_sovereign.storage.memory_answerability import (
    MAX_ANSWERABILITY_CANDIDATES, MAX_ANSWERABILITY_CONTENT_CHARS, AnswerabilityDecision,
    DecisionAnswerabilityGate, LLMAnswerabilityGate,
)
from tests.unit.test_codex_adapter import _TEXT_TURN, _adapter_with
from tests.unit.test_continuity_sent_form_follow_ups import asks_for
from tests.unit.test_pinned_summary_slot import (  # noqa: F401 (fixture)
    FACT, FOLLOW_UP, HEAD, add_messages, add_summary, chat, patch_row, recorded_pins,
    serving_turn, words,
)
from tests.unit.test_replay_without_retrieved_context import AGENT_DID, long_summary

CODE = "AMB-4417"
UNRELATED = "Which colour should the garden fence be painted?"
#: One marked clip as the memories block shows it, with the line break before it.
CLIP = re.compile(
    r"\n\[Memory \d+\] \([^)\n]*\) \[clip of pinned summary (\d+)\] (.*?)\n  Importance: [^\n]*",
    re.DOTALL)


def note(n: int) -> str:
    return f"Synthetic vault amber uses code note {n}."


async def add_memory(chat, text: str) -> int:  # noqa: F811
    await chat.privacy_agent.add_conversation("assistant", text, session_id=str(uuid.uuid4()))
    return (await chat.stored_rows())[-1][0]


async def pinned(chat, text: str = FACT, *, notes: int = 6) -> int:  # noqa: F811
    """A session with a pinned summary, and other rows its questions match.

    The summary outranks those rows on importance, whatever second each row
    was stored in.
    """
    pin = await add_summary(chat, text, importance=0.9)
    await chat.turn(asks_for("amber"))
    assert await recorded_pins(chat) == [pin]
    for n in range(notes):
        await add_memory(chat, note(n))
    return pin


def without_clips(monkeypatch) -> None:
    """Recall that leaves the pinned row out and shows no clip of it."""
    monkeypatch.setattr(ContextManager, "_left_out_of_recall", staticmethod(
        lambda _assembly, rows: {"exclude_ids": rows}))


# --- When it shows ----------------------------------------------------------


async def test_a_matching_question_shows_a_marked_clip_beside_the_five_memories(chat):  # noqa: F811
    pin = await pinned(chat, FACT + long_summary() * 5)
    written = next(row for row in await chat.stored_rows() if row[0] == pin)
    stored = (await chat.manager.memory_retriever.load_recallable(pin))["created_at"]

    assembly, sent = await chat.turn(asks_for("amber"))

    (clip,) = CLIP.finditer(sent)
    assert clip[1] == str(pin) and written[0] == pin
    assert f"({str(stored)[:16].replace('T', ' ')})" in clip[0], "the row's own time"
    shown = clip[2].removeprefix("System: ")
    assert shown.startswith((FACT + long_summary())[:200]) and len(shown) < 260
    assert sum(note(n) in sent for n in range(6)) == 5
    assert "[Memory 6]" in clip[0] and chat.built.sections["memories"].items == 6
    slot = assembly.pinned_summary["content"]
    assert CODE in slot and CODE not in CLIP.sub("", sent), "one marked copy, and no other"


@pytest.mark.parametrize("question", [FOLLOW_UP, UNRELATED])
async def test_a_question_that_does_not_match_shows_no_clip(chat, question):  # noqa: F811
    await pinned(chat)
    assembly, sent = await chat.turn(question)
    assert assembly.pinned_summary is not None
    assert CODE not in sent and not CLIP.search(sent)


@pytest.mark.parametrize("change", [
    {"excluded_from_context": True}, {"superseded_by": "a later row"},
    {"operator_signal": True}, {"signal_wake": True}])
async def test_recall_withholds_the_clip_of_a_row_it_withholds(chat, change):  # noqa: F811
    pin = await pinned(chat)
    retriever = chat.manager.memory_retriever
    assert (await retriever.retrieve(
        asks_for("amber"), AGENT_DID, limit=5, read_only=True, extra_id=pin))[-1]["id"] == pin
    await patch_row(chat, pin, **change)
    found = await retriever.retrieve(
        asks_for("amber"), AGENT_DID, limit=5, read_only=True, extra_id=pin)
    assert len(found) == 5 and pin not in {row["id"] for row in found}
    _, sent = await chat.turn(asks_for("amber"))
    assert not CLIP.search(sent)


STRONG, FAIR, WEAK = (
    "Synthetic vault amber uses code {n}.", "The synthetic vault amber was opened on day {n}.",
    "A vault was opened on day {n}.")


@pytest.mark.parametrize("strong", [0, 1, 4, 5, 7])
@pytest.mark.parametrize("fair", [0, 5])
@pytest.mark.parametrize("weak", [0, 6])
async def test_the_extra_place_is_taken_only_by_a_row_recall_would_return(
    chat, strong, fair, weak,  # noqa: F811
):
    """Whatever else recall finds, and the other rows are those it returns without it."""
    for kind, count in ((STRONG, strong), (FAIR, fair), (WEAK, weak)):
        for n in range(count):
            await add_memory(chat, kind.format(n=n))
    taken = {}
    for text, importance in (
        (STRONG, 0.9), (STRONG, 0.0), (FAIR, 0.9), (WEAK, 0.9), (UNRELATED, 0.9)):
        pin = await add_summary(chat, text.format(n=99), importance=importance)

        async def recalled(**options) -> list[tuple[int, str]]:
            found = await chat.manager.memory_retriever.retrieve(
                asks_for("amber"), AGENT_DID, limit=5, read_only=True, **options)
            return [(row["id"], row["content"]) for row in found]

        everything = await recalled()
        ordinary = await recalled(exclude_ids={pin})
        due = [row for row in everything if row[0] == pin]
        assert await recalled(exclude_ids={pin}, extra_id=pin) == ordinary + due, text
        taken[text, importance] = bool(due)
        await patch_row(chat, pin, excluded_from_context=True)
    assert taken[STRONG, 0.9] and not taken[UNRELATED, 0.9]
    if strong >= 5:
        assert not taken[STRONG, 0.0], "five rows outrank it"
    if strong:
        assert not taken[WEAK, 0.9], "it is below the relative floor"


# --- What it costs ----------------------------------------------------------


@pytest.mark.parametrize("messages", [8, 20, 32])
@pytest.mark.parametrize("system_share", [0.0, 0.15, 0.25, 0.3, 0.35, 0.4, 0.5])
async def test_the_ordinary_memories_are_the_same_bytes_with_and_without_the_clip(
    chat, monkeypatch, system_share, messages,  # noqa: F811
):
    """Beside a full slot, over the grid that shows recall keeps its tokens."""
    pin = await pinned(chat, FACT + long_summary() * 5)
    await add_messages(chat, [f"Synthetic filler item {n}." for n in range(messages - 2)])
    chat.constitution = words(chat, system_share)

    beside = await chat.plan(asks_for("amber"))
    assert "[cut:" in beside.pinned_summary["content"], "the slot must be full"
    with_clip = beside.dynamic_user_context
    total = chat.built.total_tokens
    without_clips(monkeypatch)
    alone = await chat.plan(asks_for("amber"))
    assert not CLIP.search(alone.dynamic_user_context)
    clips = CLIP.findall(with_clip)
    assert [int(row_id) for row_id, _ in clips] == [pin] * len(clips) and len(clips) <= 1
    if CLIP.sub("", with_clip).count("[Memory "):
        assert CLIP.sub("", with_clip) == alone.dynamic_user_context
    else:
        assert alone.dynamic_user_context == ""
    assert beside.messages == alone.messages, "the slot and the history are the same too"
    if system_share <= 0.3:
        assert len(clips) == 1 and alone.dynamic_user_context.count("[Memory ") == 5
        assert 0 < total - chat.built.total_tokens < 110


async def test_a_clip_that_does_not_fit_is_left_out_and_no_memory_is(chat):  # noqa: F811
    pin = await pinned(chat, FACT + long_summary())
    count = chat.manager.counter.count

    async def block(max_tokens: int, **options):
        return await chat.manager.memory_manager.retrieve_memories(
            query=asks_for("amber"), max_tokens=max_tokens, counter=chat.manager.counter,
            read_only=True, return_details=True, exclude_ids={pin}, **options)

    alone = await block(10_000)
    full = await block(10_000, pinned_row_id=pin)
    assert CLIP.sub("", full.text) == alone.text and full.text != alone.text
    size = count(full.text)
    assert await block(size, pinned_row_id=pin) == full
    assert await block(size - 1, pinned_row_id=pin) == alone
    assert full.message_ids == (*alone.message_ids, pin)


async def test_the_clip_is_all_recall_shows_when_nothing_else_matches(chat):  # noqa: F811
    pin = await pinned(chat, notes=0)
    # The row of the turn that asked is a question, which recall never returns.
    _, sent = await chat.turn(asks_for("amber"))
    assert [row_id for row_id, _ in CLIP.findall(sent)] == [str(pin)]
    assert sent.count("[Memory ") == 1 and CLIP.sub("", sent).count("RELEVANT MEMORIES") == 1
    assert chat.built.memory_access_ids == (pin,), "a row recall shows is rehearsed"


async def test_the_clip_never_costs_the_turn_the_summary(chat, monkeypatch):  # noqa: F811
    """It spends only recall's own tokens, which the summary's message never draws on.

    So the message is left out at the same size of the latest exchange, to the
    token, as when recall shows no clip.
    """
    await pinned(chat, FACT + long_summary() * 5)
    chat.constitution = words(chat, 0.2)
    tools = [{"name": "synthetic", "description": words(chat, 0.1)}]
    rows = []

    async def stored(**_options):
        return rows

    monkeypatch.setattr(chat.privacy_agent, "get_conversation_history", stored)

    async def planned(size: int) -> tuple[bool, bool]:
        rows[:] = [{"role": "user", "content": "newest question"}, *(
            {"role": "assistant", "content": " a" * part} for part in (size // 2, size - size // 2))]
        assembly = await chat.plan(asks_for("amber"), tools=tools)
        assert len(assembly.formatted_history) == 3, "the latest exchange stays whole"
        assert chat.built.total_tokens <= chat.built.total_budget
        shown = assembly.dynamic_user_context
        assert CODE in str(assembly.messages) + shown, "one of the two always shows it"
        return assembly.pinned_summary is not None, bool(CLIP.search(shown))

    assert await planned(0) == (True, True)
    fits, too_large = 0, chat.built.total_budget - chat.built.total_tokens
    while too_large - fits > 1:
        size = (fits + too_large) // 2
        fits, too_large = (size, too_large) if (await planned(size))[0] else (fits, size)
    assert [await planned(size) for size in (fits, too_large)] == [(True, True), (False, False)]
    without_clips(monkeypatch)
    assert [await planned(size) for size in (fits, too_large)] == [(True, False), (False, False)]


# --- Where the summary's own message is not sent ----------------------------


CODEX = ("openai:plan", "openai", "gpt-5.5")


async def served_by_codex(chat, monkeypatch, adapter, question: str) -> tuple[str, dict]:  # noqa: F811
    """What a turn puts on the Codex thread, and what its reply row records."""
    assembly, sent = await chat.turn(question)
    codex = await adapter.prepare_prompt_turn(CODEX[2])
    context, prompt, messages = serving_turn(
        monkeypatch, PromptAttempt(*CODEX, codex), 50_000, slot=assembly.pinned_summary,
        history=assembly.formatted_history, live=sent)
    prepared = await prompt.prepare(
        PromptAttempt(*CODEX, codex), {"name": CODEX[0], "adapter": adapter}, messages, None)
    await adapter.get_response(
        "x", CODEX[2], prepared.messages, session_id="synthetic", codex_prompt_turn=codex)
    await prepared.accept()
    params = [params for method, params in adapter._client.requests if method == "turn/start"][-1]
    return ("".join(part["text"] for part in params["input"]),
            served_pinned_summary_metadata(context))


@pytest.mark.parametrize("folded", [False, True], ids=["recalled on another route", "folded"])
async def test_a_reused_codex_thread_gets_the_clip_of_a_summary_it_never_held(
    chat, monkeypatch, folded,  # noqa: F811
):
    """The turn that recalled the summary was served elsewhere, or the summary changed since."""
    pin = await add_summary(chat, FACT)
    adapter, code = _adapter_with(_TEXT_TURN), CODE
    await served_by_codex(chat, monkeypatch, adapter, UNRELATED)
    if folded:
        text, _ = await served_by_codex(chat, monkeypatch, adapter, asks_for("amber"))
        assert CODE in text
        code = "AMB-9999"
        later = await add_summary(chat, f"Synthetic vault amber now uses code {code}.")
        await patch_row(chat, pin, excluded_from_context=True, summarized_into=str(later))
        pin = later
    else:
        await chat.turn(asks_for("amber"))

    text, recorded = await served_by_codex(chat, monkeypatch, adapter, asks_for("amber"))

    calls = [method for method, _ in adapter._client.requests]
    assert calls.count("thread/start") == 1, "the thread must be reused"
    assert recorded == {PINNED_SUMMARY_SENT_KEY: False} and HEAD not in text
    assert [(row_id, code in shown) for row_id, shown in CLIP.findall(text)] == [(str(pin), True)]
    assert (await recorded_pins(chat))[-1] == pin

    text, recorded = await served_by_codex(chat, monkeypatch, adapter, UNRELATED)
    assert recorded == {PINNED_SUMMARY_SENT_KEY: False} and code not in text, (
        "a question that does not match gets nothing, as without a pin")


async def test_a_serving_window_that_drops_the_summary_leaves_the_clip(chat, monkeypatch):  # noqa: F811
    pin = await pinned(chat, FACT + long_summary() * 5)
    attempt = PromptAttempt("synthetic:api", "synthetic", "scripted")
    for question, clips in ((asks_for("amber"), [str(pin)]), (UNRELATED, [])):
        assembly, sent = await chat.turn(question)
        context, prompt, messages = serving_turn(
            monkeypatch, attempt, 1, slot=assembly.pinned_summary,
            history=assembly.formatted_history, live=sent)
        size = get_token_counter(attempt.budget_model).count_rendered_messages(messages)
        for spare, slot_sent in ((5_000, True), (-1_500, False)):
            monkeypatch.setitem(
                _discovered_context_limits, attempt.budget_model, size + spare + RESPONSE_RESERVE)
            context.pinned_summary_calls.clear()
            prepared = await prompt.prepare(
                attempt, {"name": attempt.route, "adapter": object()}, messages, None)
            await prepared.accept()
            assert served_pinned_summary_metadata(context) == {PINNED_SUMMARY_SENT_KEY: slot_sent}
            text = "\n".join(message["content"] for message in prepared.messages)
            assert (HEAD in text) is slot_sent
            assert [row_id for row_id, _ in CLIP.findall(text)] == clips


async def test_a_plan_that_drops_the_summary_recalls_its_row_as_any_other(chat, monkeypatch):  # noqa: F811
    """With no message of its own, the row takes one of the five places again."""
    pin = await pinned(chat)
    with monkeypatch.context() as patched:
        patched.setattr(planner, "PINNED_SUMMARY_SHARE", 0.001)
        assembly, sent = await chat.turn(asks_for("amber"))
    assert assembly.pinned_summary is None and not CLIP.search(sent)
    assert CODE in sent and sent.count("[Memory ") == 5
    stored = await chat.privacy_agent.get_conversation_history(limit=10, session_id=chat.session_id)
    turn = [row["metadata"] for row in stored if row["role"] == "user"][-1]
    assert (turn[PINNED_SUMMARY_KEY], turn[PINNED_SUMMARY_SENT_KEY]) == (pin, False)


async def test_a_second_recall_shows_the_clip_again(chat, monkeypatch):  # noqa: F811
    """Recall runs twice when the history it was matched to turns out different."""
    pin = await pinned(chat)
    held = await add_memory(chat, note(7))
    real, asked = chat.manager.memory_manager.retrieve_memories, []

    async def retrieve(**kwargs):
        asked.append((set(kwargs["exclude_ids"]), kwargs.get("pinned_row_id")))
        return await real(**kwargs)

    monkeypatch.setattr(chat.manager.memory_manager, "retrieve_memories", retrieve)
    monkeypatch.setattr(
        chat.manager, "_estimate_sent_rows", lambda *_a, **_k: frozenset({pin, held}))
    _, sent = await chat.turn(asks_for("amber"))
    (first, first_pin), (second, second_pin) = asked
    assert first == {pin, held} and pin in second and held not in second
    assert first_pin == second_pin == pin
    assert [row_id for row_id, _ in CLIP.findall(sent)] == [str(pin)]


async def test_the_clip_is_no_reason_to_recall_again(chat, monkeypatch):  # noqa: F811
    pin = await pinned(chat)
    asked, real = [], chat.manager._recall_again

    async def again(*args, **kwargs):
        asked.append(args)
        return await real(*args, **kwargs)

    monkeypatch.setattr(chat.manager, "_recall_again", again)
    _, sent = await chat.turn(asks_for("amber"))
    assert [row_id for row_id, _ in CLIP.findall(sent)] == [str(pin)] and asked == []


async def test_a_pinned_row_the_history_holds_is_shown_once_and_not_clipped(
    chat, monkeypatch,  # noqa: F811
):
    """Its session was joined to this one, so it needs no message and no clip."""
    pin = await pinned(chat)
    await patch_row(chat, pin, session_id=chat.session_id)
    monkeypatch.setattr(chat.manager, "_estimate_sent_rows", lambda *_a, **_k: frozenset())
    assembly, sent = await chat.turn(asks_for("amber"))
    assert assembly.pinned_summary is None and CODE not in sent
    assert str(assembly.formatted_history).count(CODE) == 1


# --- With a judge of what answers the question ------------------------------


class Judge:
    """Answers per row, and records which rows each call was asked about."""

    def __init__(self, refused=(), completed=True):
        self.refused, self.completed, self.calls = set(map(str, refused)), completed, []

    async def filter(self, _query, candidates, *, session_id=None):
        ids = [candidate.memory_id for candidate in candidates]
        self.calls.append((ids, session_id))
        kept = frozenset(ids[:MAX_ANSWERABILITY_CANDIDATES]) - self.refused
        return AnswerabilityDecision(kept if self.completed else frozenset(), self.completed, 1.0)


async def judged(chat, monkeypatch, judge, pin, **options):  # noqa: F811
    retriever = chat.manager.memory_retriever

    async def embedded(_query):
        return [1.0]

    monkeypatch.setattr(retriever, "_embed_query", embedded)
    monkeypatch.setattr(retriever, "_answerability_required", lambda: True)
    monkeypatch.setattr(retriever, "answerability_gate", judge)
    monkeypatch.setattr(retriever, "answerability_enabled", True)
    found = await retriever.retrieve(
        asks_for("amber"), AGENT_DID, limit=5, read_only=True, session_id="synthetic",
        exclude_ids={pin}, **options)
    return [row["id"] for row in found]


async def test_the_judge_is_asked_about_the_pinned_row_apart(chat, monkeypatch):  # noqa: F811
    """Its presence can neither change the judge's answer on the others nor crowd one out."""
    pin = await pinned(chat)
    alone, beside = Judge(), Judge()
    ordinary = await judged(chat, monkeypatch, alone, pin)
    assert await judged(chat, monkeypatch, beside, pin, extra_id=pin) == [*ordinary, pin]
    assert beside.calls == [*alone.calls, ([str(pin)], "synthetic")]


async def test_the_judge_can_refuse_the_clip(chat, monkeypatch):  # noqa: F811
    pin = await pinned(chat)
    ordinary = await judged(chat, monkeypatch, Judge(), pin)
    assert await judged(chat, monkeypatch, Judge(refused=[pin]), pin, extra_id=pin) == ordinary


async def test_a_row_the_judge_refused_outranks_no_clip(chat, monkeypatch):  # noqa: F811
    """Only rows recall would return compete with the pinned one for a place."""
    pin = await add_summary(chat, FACT, importance=0.0)
    notes = [await add_memory(chat, note(n)) for n in range(6)]
    assert pin not in await judged(chat, monkeypatch, Judge(), pin, extra_id=pin)
    assert await judged(chat, monkeypatch, Judge(refused=notes), pin, extra_id=pin) == [pin]


async def test_a_judge_that_failed_is_not_asked_again(chat, monkeypatch):  # noqa: F811
    """The exact words of the question decide then, for the pinned row too."""
    pin = await pinned(chat, "What code does synthetic vault amber use? It uses AMB-4417.")
    exact = await add_memory(chat, "What code does synthetic vault amber use? Nobody recalls.")
    judge = Judge(completed=False)
    assert await judged(chat, monkeypatch, judge, pin, extra_id=pin) == [exact, pin]
    assert len(judge.calls) == 1
    await patch_row(chat, exact, excluded_from_context=True)


async def test_a_row_past_the_judges_limit_takes_no_extra_place(chat, monkeypatch):  # noqa: F811
    """Recall never returns a row the judge had no room to look at."""
    pin = await add_summary(chat, "Synthetic vault amber has a code.", importance=1.0)
    for n in range(MAX_ANSWERABILITY_CANDIDATES):
        await add_memory(chat, STRONG.format(n=n))
    judge = Judge(refused=[row[0] for row in await chat.stored_rows() if row[0] != pin])
    assert await judged(chat, monkeypatch, Judge(refused=judge.refused), pin) == []
    assert await judged(chat, monkeypatch, judge, pin, extra_id=pin) == []
    assert all(str(pin) not in ids for ids, _ in judge.calls)


# --- With an embedding service, and the real judges over a scripted model ---


class Embeddings:
    """Counts of hashed words, so a row is near a question it shares words with."""

    async def aembed(self, text: str) -> list[float]:
        vector = [0.0] * 64
        for word in re.findall(r"[a-z]+", text.lower()):
            vector[hashlib.sha256(word.encode()).digest()[0] % 64] += 1.0
        return vector

    async def aembed_query(self, text: str, *, instruction: str) -> list[float]:
        return await self.aembed(text)

    def current_profile_id(self) -> str:
        return "synthetic"

    def requires_answerability_gate(self) -> bool:
        return True

    def retrieval_similarity_floor(self) -> float:
        return 0.0


class Model:
    """Says that every row it is shown answers, except on the calls that are to fail."""

    def __init__(self, failure=None, *, on=lambda contents: False):
        self.failure, self.on, self.prompts, self.shown = failure, on, [], []

    async def _fail_if_due(self, contents: list[str]) -> None:
        if self.on(contents):
            if self.failure == "hangs":
                await asyncio.Event().wait()
            if isinstance(self.failure, BaseException):
                raise self.failure

    async def generate(self, *, user_prompt: str, **_options) -> str:
        """The chat judge: every row in one prompt."""
        candidates = json.loads(user_prompt)["candidates"]
        contents = [candidate["content"] for candidate in candidates]
        self.prompts.append(user_prompt)
        self.shown.extend(contents)
        await self._fail_if_due(contents)
        if self.failure == "no verdict" and self.on(contents):
            return "I cannot say."
        return json.dumps({"answerable_ids": [candidate["id"] for candidate in candidates]})

    async def decide(self, request, **_options):
        """The decision judge: one request for each row."""
        self.shown.append(request.state["candidate"])
        await self._fail_if_due([request.state["candidate"]])
        (label,) = request.questions
        return SimpleNamespace(answers={label: SimpleNamespace(p_true=0.9)}, thresholds={label: 0.5})


CHAT, DECISION = LLMAnswerabilityGate, DecisionAnswerabilityGate


def judge_with(chat, monkeypatch, backend, model: Model) -> Model:  # noqa: F811
    monkeypatch.setattr(chat.manager.memory_retriever, "answerability_gate", backend(
        model, timeout_seconds=0.2, force_local_only_provider=lambda: True))
    return model


@pytest.fixture
async def embedded(chat, monkeypatch):  # noqa: F811
    """A session whose rows are stored with their embeddings, and a judge that works."""
    monkeypatch.setattr(
        chat.manager.memory_retriever.conversations, "_lazy_embedding_service", Embeddings)
    judge_with(chat, monkeypatch, CHAT, Model())
    return chat


async def recalled(chat, **options) -> list[int]:  # noqa: F811
    return [row["id"] for row in await chat.manager.memory_retriever.retrieve(
        asks_for("amber"), AGENT_DID, limit=5, read_only=True, **options)]


@pytest.mark.parametrize("backend", [CHAT, DECISION])
async def test_the_judge_reads_the_same_text_of_the_row_as_beside_the_others(
    embedded, monkeypatch, backend,
):
    """The start of the stored row, up to the judge's own limit, and not the clip."""
    text = " ".join(f"Synthetic vault amber uses code SYN-{n:04}." for n in range(60))
    pin = await add_summary(embedded, text, importance=0.9)
    for n in range(3):
        await add_memory(embedded, note(n))
    together = judge_with(embedded, monkeypatch, backend, Model())
    assert pin in await recalled(embedded)
    apart = judge_with(embedded, monkeypatch, backend, Model())
    assert (await recalled(embedded, exclude_ids={pin}, extra_id=pin))[-1] == pin
    assert MAX_ANSWERABILITY_CONTENT_CHARS > 200 and len(text) > MAX_ANSWERABILITY_CONTENT_CHARS
    judged_text = text[:MAX_ANSWERABILITY_CONTENT_CHARS]
    assert together.shown.count(judged_text) == apart.shown.count(judged_text) == 1
    assert sorted(together.shown) == sorted(apart.shown)
    assert apart.shown[-1] == judged_text, "it is asked about last, on its own"


async def test_the_first_judge_call_and_the_five_memories_are_the_same_bytes(
    embedded, monkeypatch,
):
    """With more candidates than the judge reads, where one more would crowd one out."""
    pin = await pinned(embedded, notes=MAX_ANSWERABILITY_CANDIDATES + 2)
    beside = judge_with(embedded, monkeypatch, CHAT, Model())
    with_clip = (await embedded.plan(asks_for("amber"))).dynamic_user_context
    without_clips(monkeypatch)
    alone = judge_with(embedded, monkeypatch, CHAT, Model())
    plain = (await embedded.plan(asks_for("amber"))).dynamic_user_context

    (first,), (again, second) = alone.prompts, beside.prompts
    assert again.encode() == first.encode()
    assert len(json.loads(first)["candidates"]) == MAX_ANSWERABILITY_CANDIDATES
    assert [row["content"] for row in json.loads(second)["candidates"]] == [FACT]
    assert [row_id for row_id, _ in CLIP.findall(with_clip)] == [str(pin)]
    assert CLIP.sub("", with_clip).encode() == plain.encode() and plain.count("[Memory ") == 5


#: A row with every word of the question passes when the judge fails. One without does not.
EXACT = "What code does synthetic vault amber use? It uses AMB-4417."


@pytest.mark.parametrize("text, kept", [(EXACT, True), (FACT, False)], ids=["exact", "not exact"])
@pytest.mark.parametrize("backend, failure", [
    (CHAT, "hangs"), (CHAT, "no verdict"), (CHAT, RuntimeError("synthetic")),
    (DECISION, DecisionTimeout("synthetic")), (DECISION, RuntimeError("synthetic")),
], ids=lambda value: getattr(value, "__name__", None) or repr(value))
async def test_a_failed_second_call_treats_the_row_as_any_row_and_spares_the_five(
    embedded, monkeypatch, backend, failure, text, kept,
):
    pin = await pinned(embedded, text)
    judge_with(embedded, monkeypatch, backend, Model())
    five = await recalled(embedded, exclude_ids={pin})
    assert len(five) == 5

    model = judge_with(
        embedded, monkeypatch, backend, Model(failure, on=lambda contents: contents == [text]))
    failures = embedded.manager.memory_retriever.answerability_stats["failures"]
    assert await recalled(embedded, exclude_ids={pin}, extra_id=pin) == five + [pin] * kept
    assert model.shown[-1] == text, "the second call was made"
    assert embedded.manager.memory_retriever.answerability_stats["failures"] == failures + 1


@pytest.mark.parametrize("text, kept", [(EXACT, True), (FACT, False)], ids=["exact", "not exact"])
@pytest.mark.parametrize("backend, failure", [
    (CHAT, "hangs"), (CHAT, RuntimeError("synthetic")), (DECISION, DecisionTimeout("synthetic"))],
    ids=lambda value: getattr(value, "__name__", None) or repr(value))
async def test_a_failed_first_call_treats_the_row_as_any_row_and_makes_no_second(
    embedded, monkeypatch, backend, failure, text, kept,
):
    """The outcome for the row is what recall gives it among the others when the judge fails."""
    pin = await pinned(embedded, text)
    exact = await add_memory(embedded, "What code does synthetic vault amber use? Nobody recalls.")
    model = judge_with(embedded, monkeypatch, backend, Model(failure, on=lambda _contents: True))
    assert (pin in await recalled(embedded)) is kept
    model.shown.clear()
    assert await recalled(embedded, exclude_ids={pin}, extra_id=pin) == [exact] + [pin] * kept
    assert text not in model.shown


async def test_a_lost_authority_in_the_second_call_ends_the_recall(embedded, monkeypatch):
    """It is no failure of the judge, so no rule for one may hide it."""
    pin = await pinned(embedded)
    judge_with(embedded, monkeypatch, DECISION, Model(
        ExecutionAuthorityError("synthetic"), on=lambda contents: contents == [FACT]))
    with pytest.raises(ExecutionAuthorityError):
        await recalled(embedded, exclude_ids={pin}, extra_id=pin)
