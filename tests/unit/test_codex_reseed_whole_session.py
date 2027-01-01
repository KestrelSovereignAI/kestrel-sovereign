"""#4852: a reset Codex thread's reseed carries the whole session back to its
last compaction summary, bounded by the history allocation in tokens.

#4800 resets a reused ``openai:plan`` thread without compacting when a fresh
seed would hold the whole session history. Before #4852 the history read
stopped at ``CONTEXT_HISTORY_LIMIT`` rows, so every session longer than that
was cut at the load and compacted. Now, with a recorded plan, the pre-turn
estimate and the turn that seeds the fresh thread read through one loader and
one counter (rv-4800-1 Q1.1): back through the whole session, stopping early
only when the rows read spend the recorded plan's history allocation. A read
that stops there is still a cut, and still compacts (rv-4800-1 Q2). Ordinary
turns keep the row window.
"""

from __future__ import annotations

import logging
from unittest.mock import MagicMock

import pytest

from kestrel_sovereign.agent.codex_reseed import CUT_LOAD_ALLOCATION, CUT_SIGNAL_MISSING
from kestrel_sovereign.agent.context_manager import (
    CONTEXT_HISTORY_LIMIT, ContextManager, HistoryTokenBound, load_context_history,
)
from kestrel_sovereign.agent.context_stages import ContextBuildMode
from kestrel_sovereign.agent.token_counter import get_token_counter
from kestrel_sovereign.conversation_speakers import ContextHistory
from kestrel_sovereign.kestrel_agent import KestrelAgent
from kestrel_sovereign.llm.codex_adapter import CodexAdapter
from kestrel_sovereign.prompt_templates import user_prompt_template
from kestrel_sovereign.security.input_guardrails import wrap_user_input
from tests.unit.test_codex_adapter import _adapter_with
from tests.unit.test_codex_reseed_without_compaction import (
    _UNSET, FITS_TOKENS, FITTING_PLAN, FOLLOW_UP, SESSION, SMALL_BUDGET, SYNTHETIC_MODEL,
    CannedSummarizer, Planner, Reader, agent_for, booted, check, codex_at, estimate, lines,
    plan_signal, planner_window, reseed_check, send, store_rows, usage_turn,
)

#: More rows than one history window holds.
LONG_SESSION = CONTEXT_HISTORY_LIMIT + 20
#: Content tokens of a short row, and of a row 50 of which fit the history
#: allocation at SMALL_BUDGET (5,000 tokens from 30 rows) and 70 of which do
#: not, once each is replayed with its speaker and its sent time (#4801).
SHORT_ROW, LONG_ROW = 30, 65
#: A model tiktoken knows (o200k), and text it counts unlike cl100k does.
KNOWN_MODEL = "gpt-4o"
DEPOT_TEXT = "Synthetic depot ledger: crates 12-19 moved to bay 7; über-pallet check ✓ passed. " * 20


def rows_of(count: int) -> list:
    return [{"id": n, "role": "user" if n % 2 == 0 else "assistant", "content": f"row {n}"}
            for n in range(count)]


def one_token_a_row(allocation: int) -> HistoryTokenBound:
    return HistoryTokenBound(allocation=allocation, count=len)


# --- The loader ----------------------------------------------------------------


async def test_without_a_bound_the_read_is_the_row_window():
    """Ordinary turns: the row bound is not loosened."""
    reader = Reader(rows_of(300))
    history = await load_context_history(reader, session_id=SESSION)
    assert len(history) == CONTEXT_HISTORY_LIMIT and history.load_cut
    assert max(limit for limit, _ in reader.calls) == CONTEXT_HISTORY_LIMIT + 1


async def test_a_bounded_read_widens_until_it_holds_the_whole_session():
    reader = Reader(rows_of(300))
    history = await load_context_history(
        reader, session_id=SESSION, bound=one_token_a_row(10**6))
    assert history == rows_of(300) and not history.load_cut
    assert [limit for limit, _ in reader.calls] == [50, 51, 100, 101, 200, 201, 400]


async def test_a_read_that_spends_the_allocation_stops_and_keeps_the_newest_rows_that_fit():
    reader = Reader(rows_of(300))
    history = await load_context_history(reader, session_id=SESSION, bound=one_token_a_row(73))
    assert history == rows_of(300)[-73:] and history.load_cut
    assert max(limit for limit, _ in reader.calls) == 101, "nothing past the spent window"


async def test_a_short_session_over_the_allocation_is_cut_too():
    """The allocation bounds the read, not the window it happened to fit in."""
    history = await load_context_history(
        Reader(rows_of(30)), session_id=SESSION, bound=one_token_a_row(10))
    assert history == rows_of(30)[-10:] and history.load_cut


@pytest.mark.parametrize("allocation", [0, 1, 49, 50, 51, 99])
def test_the_newest_rows_within_are_the_longest_tail_that_fits(allocation):
    window = rows_of(100)
    kept = one_token_a_row(allocation).newest_within(window)
    assert kept == window[len(window) - allocation:]
    assert kept.load_cut


# --- The bound: the recorded plan's allocation, the estimate's counter -------------


async def test_the_bound_is_the_plans_allocation_before_the_pin_counted_for_its_model(tmp_path):
    """The model the plan was sized for, not the active selection (rv-4800-1 Q1.1)."""
    async with booted(tmp_path / "kestrel.db", SESSION) as chat:
        chat.manager.model = SYNTHETIC_MODEL  # tiktoken does not know it: cl100k
        plan = plan_signal(history_allocation=100, pinned_summary_from_history=30,
                           budget_model=KNOWN_MODEL)
        bound = chat.manager.reseed_history_bound(plan)
        rows = [{"id": 1, "role": "user", "content": DEPOT_TEXT},
                {"id": 2, "role": "assistant", "content": DEPOT_TEXT}]
        _, replayed = chat.manager._replay(rows)
        counted = bound.count(rows)
    assert bound.allocation == 130
    assert counted == get_token_counter(KNOWN_MODEL).count_messages(replayed)
    assert counted != get_token_counter(SYNTHETIC_MODEL).count_messages(replayed), (
        "control: the two models count this text differently")


# --- What the issue asks for, on the real planner and storage -------------------


@pytest.mark.parametrize("length, opening", [(LONG_SESSION, "user"),
                                              (LONG_SESSION + 1, "assistant")])
async def test_a_session_longer_than_the_row_window_that_fits_resets_alone(
    tmp_path, monkeypatch, caplog, length, opening,
):
    """More than 50 short rows, no compaction summary, tokens inside the allocation.

    Whatever row the ordinary turn's window opens on: a reply it settles away
    there is where its load was cut, not a row the allocation dropped.
    """
    caplog.set_level(logging.INFO)
    async with booted(tmp_path / "kestrel.db", SESSION) as chat:
        planner_window(monkeypatch, chat, SMALL_BUDGET)
        await store_rows(chat, length, SHORT_ROW)
        window = await load_context_history(
            chat.privacy_agent.get_conversation_history, session_id=SESSION)
        await chat.plan(FOLLOW_UP)
        plan = chat.built.history_plan
        compactions, logged = await reseed_check(chat, plan, caplog)
    assert window[0]["role"] == opening, "control: where the row window opens"
    assert plan.message_count == CONTEXT_HISTORY_LIMIT and plan.load_cut, (
        "control: the ordinary turn read the row window")
    assert plan.kept_every_row
    assert compactions == [], logged
    [line] = [text for text in logged if "reset the thread without compacting" in text]
    assert f"in {length} rows" in line
    assert line.endswith("reason: the reseed fits under the threshold")


async def test_the_same_session_over_the_allocation_is_cut_and_compacts(
    tmp_path, monkeypatch, caplog,
):
    caplog.set_level(logging.INFO)
    async with booted(tmp_path / "kestrel.db", SESSION) as chat:
        planner_window(monkeypatch, chat, SMALL_BUDGET)
        await store_rows(chat, LONG_SESSION, LONG_ROW)
        await chat.plan(FOLLOW_UP)
        plan = chat.built.history_plan
        bound = chat.manager.reseed_history_bound(plan)
        reader = chat.privacy_agent.get_conversation_history
        history = await load_context_history(reader, session_id=SESSION, bound=bound)
        whole = await reader(limit=10_000, session_id=SESSION)
        seed = await chat.manager.estimate_fresh_seed(
            history, session_id=SESSION, query=FOLLOW_UP, plan=plan)
        compactions, logged = await reseed_check(chat, plan, caplog)
    assert plan.kept_every_row, "control: the row window fits the allocation"
    assert len(whole) == LONG_SESSION
    assert history.load_cut and CONTEXT_HISTORY_LIMIT <= len(history) < LONG_SESSION
    assert [row["id"] for row in history] == [row["id"] for row in whole[-len(history):]]
    # One counter: the load stopped where the estimate's count would pass it.
    assert seed.history_tokens == bound.count(history) <= plan.allocation_before_pin
    assert bound.count(whole[-len(history) - 1:]) > plan.allocation_before_pin
    assert compactions == [1]
    [line] = [text for text in logged if "cannot be reset without compacting" in text]
    assert line.endswith(f"history cut: {CUT_LOAD_ALLOCATION}")


async def test_a_compacted_session_loads_from_its_summary_forward_and_is_not_cut(
    tmp_path, monkeypatch, caplog,
):
    """A compaction summary followed by more than 50 short rows."""
    caplog.set_level(logging.INFO)
    async with booted(tmp_path / "kestrel.db", SESSION) as chat:
        planner_window(monkeypatch, chat, SMALL_BUDGET)
        compacted = await store_rows(chat, 40, SHORT_ROW)
        result = await chat.manager.compact_session(
            CannedSummarizer("Synthetic depot summary."), preserve_recent=10, force=True,
            session_id=SESSION)
        assert result["success"], result
        after = await store_rows(chat, LONG_SESSION, SHORT_ROW, start=40)
        await chat.plan(FOLLOW_UP)
        plan = chat.built.history_plan
        history = await load_context_history(
            chat.privacy_agent.get_conversation_history, session_id=SESSION,
            bound=chat.manager.reseed_history_bound(plan))
        compactions, logged = await reseed_check(chat, plan, caplog)
    ids = [row["id"] for row in history]
    [summary] = [row for row in history if row["content"].startswith("[COMPACTED CONTEXT")]
    assert not history.load_cut
    assert ids == compacted[-10:] + [summary["id"]] + after, "the summary, then every row since"
    assert not set(ids) & set(compacted[:-10]), "no compacted row"
    assert compactions == [], logged


# --- The turn that seeds the fresh thread reads the same way ---------------------


async def codex_turn(chat, agent, codex, query: str):
    """One turn as both transports run it: read, plan, hand over the plan, send, store."""
    history = await load_context_history(
        chat.privacy_agent.get_conversation_history, session_id=SESSION,
        bound=KestrelAgent._codex_reseed_history_bound(agent, SESSION))
    built = await chat.manager.build_context_plan(
        query=query, constitution=chat.constitution, include_briefing=True,
        include_memories=True, include_rag=False, privacy_mode="NORMAL",
        conversation_history=history, session_id=SESSION, mode=ContextBuildMode.DRY_RUN)
    agent._note_codex_history_plan(SESSION, ContextManager._render_context_plan(built))
    sent = user_prompt_template().format(
        context=built.assembly.dynamic_user_context, query=wrap_user_input(query))
    await codex.get_response(
        "x", "gpt-5.5", session_id=SESSION,
        messages=[{"role": "system", "content": "Synthetic instructions."},
                  *built.assembly.messages, {"role": "user", "content": sent}])
    await chat.privacy_agent.add_conversation(
        "user", wrap_user_input(query), metadata={"sent_form": True}, session_id=SESSION,
        rendered_content=sent)
    await chat.privacy_agent.add_conversation("assistant", "Noted.", session_id=SESSION)
    _, params = [r for r in codex._client.requests if r[0] == "turn/start"][-1]
    return "".join(part["text"] for part in params["input"]), built.history_plan


async def test_the_turn_that_seeds_the_reset_thread_sends_the_whole_session(
    tmp_path, monkeypatch, caplog,
):
    """Through the real planner, estimate and adapter. Turns before and after it
    read the row window."""
    caplog.set_level(logging.INFO)
    async with booted(tmp_path / "kestrel.db", SESSION) as chat:
        planner_window(monkeypatch, chat, SMALL_BUDGET)
        await store_rows(chat, LONG_SESSION, SHORT_ROW)
        codex = _adapter_with(usage_turn(9_000))
        agent = agent_for(codex, chat.manager)
        agent.privacy_agent = chat.privacy_agent

        first, _ = await codex_turn(chat, agent, codex, "Synthetic depot question one.")
        codex._client._events = usage_turn(85_000)
        await codex_turn(chat, agent, codex, "Synthetic depot question two.")
        rows = await chat.stored_rows()
        await KestrelAgent._maybe_compact_codex_thread(agent, SESSION, FOLLOW_UP)
        assert await chat.stored_rows() == rows, "no row was compacted away"
        assert SESSION not in codex._session_threads
        [line] = lines(caplog, "reset the thread without compacting")
        codex._client._events = usage_turn(20_000)
        fresh, seeded = await codex_turn(chat, agent, codex, FOLLOW_UP)
        state = codex.thread_seed_state(SESSION)
        later = KestrelAgent._codex_reseed_history_bound(agent, SESSION)
        # A Stop after Codex accepted the seeding turn drops that thread (review P1).
        codex._drop_session_thread(SESSION)
        codex._client._events = usage_turn(25_000)
        after_stop, _ = await codex_turn(chat, agent, codex, "Synthetic depot question three.")
        after_state = codex.thread_seed_state(SESSION)
    opening = "\n0: synthetic"  # the oldest stored row, as a fresh thread is sent it
    assert opening in after_stop, "the thread after the Stop is seeded whole too"
    assert after_state.forced_compaction is None and after_state.reseed_history_plan is None
    assert "Synthetic depot question one." in first and opening not in first, (
        "control: an ordinary fresh thread is seeded from the row window")
    assert f"in {LONG_SESSION + 4} rows" in line
    assert opening in fresh and fresh.count("synthetic depot ledger entry") >= LONG_SESSION
    assert seeded.message_count == LONG_SESSION + 4
    assert seeded.kept_every_row and not seeded.load_cut
    assert (state.reseed_turns, state.forced_compaction, state.reseed_history_plan) == (
        1, None, None)
    assert later is None, "the next turn reads the row window again"


def reset_alone() -> CodexAdapter:
    codex = CodexAdapter()
    codex.reset_thread(SESSION, reseeded_estimate=FITS_TOKENS, reseed_plan=FITTING_PLAN)
    return codex


def test_the_seeding_read_is_spent_by_the_next_turn_and_armed_again_by_a_drop():
    codex = reset_alone()
    assert codex.thread_seed_state(SESSION).reseed_history_plan is FITTING_PLAN
    codex.note_history_plan(SESSION, FITTING_PLAN)  # the seeding turn has read
    assert codex.thread_seed_state(SESSION).reseed_history_plan is None
    # Codex refused the turn's first submission: its fresh thread holds nothing.
    codex._session_threads[SESSION] = ("t2", "fp")
    codex._seeds.thread_started(
        SESSION, "t2", instructions_tools_tokens=1, first_input_tokens=1)
    codex._drop_session_thread(SESSION)
    assert codex.thread_seed_state(SESSION).reseed_history_plan is FITTING_PLAN
    seeding_turn(codex, "t3", FITTING_PLAN)
    assert codex.thread_seed_state(SESSION).reseed_history_plan is None


def seeding_turn(codex: CodexAdapter, thread_id: str, plan) -> None:
    """A turn that starts thread ``thread_id`` and that Codex accepts, as the adapter records it."""
    codex.note_history_plan(SESSION, plan)
    codex._session_threads[SESSION] = (thread_id, "fp")
    codex._seeds.thread_started(
        SESSION, thread_id, instructions_tools_tokens=1, first_input_tokens=1)
    codex._seeds.turn_submitted(SESSION, thread_id)


LATER_PLAN = plan_signal(history_allocation=50_000, message_count=74)


def test_a_thread_dropped_after_its_seeding_turn_is_seeded_whole_again():
    """A Stop or an idle timeout after Codex accepted the seeding turn (review P1).

    Nothing was compacted, so the next fresh thread needs the whole session
    too, bounded by the latest plan the session recorded.
    """
    codex = reset_alone()
    seeding_turn(codex, "t2", LATER_PLAN)
    assert codex.thread_seed_state(SESSION).reseed_history_plan is None
    codex._drop_session_thread(SESSION)
    assert codex.thread_seed_state(SESSION).reseed_history_plan is LATER_PLAN


def test_a_turn_served_by_another_provider_spends_the_seeding_read():
    """The route is not predicted, so the turn after the reset reads whole
    whatever serves it, and only that turn (review P2)."""
    codex = reset_alone()
    codex.note_history_plan(SESSION, FITTING_PLAN)  # noted, never sent to Codex
    assert codex.thread_seed_state(SESSION).reseed_history_plan is None
    codex.note_history_plan(SESSION, FITTING_PLAN)
    assert codex.thread_seed_state(SESSION).reseed_history_plan is None


def test_an_ordinary_session_whose_thread_drops_keeps_the_row_window():
    codex = codex_at(50)
    codex._drop_session_thread(SESSION)
    assert codex.thread_seed_state(SESSION).reseed_history_plan is None


def test_a_thread_replaced_during_a_later_turn_compacts_when_its_seed_was_cut(caplog):
    """A changed thread configuration replaces the thread after the turn read
    its history, so that turn seeds it from the row window. Until a compaction,
    a fresh thread that lacks part of the session is caught as the first one is."""
    codex = reset_alone()
    seeding_turn(codex, "t2", FITTING_PLAN)
    codex.note_history_plan(SESSION, plan_signal(load_cut=True))
    codex._seeds.turn_submitted(SESSION, "t2")  # the same thread: it seeds nothing
    assert codex.thread_seed_state(SESSION).forced_compaction is None
    # The next turn reads the row window; then _ensure_thread replaces the thread.
    assert codex.thread_seed_state(SESSION).reseed_history_plan is None
    codex.note_history_plan(SESSION, plan_signal(load_cut=True))
    codex._drop_session_thread(SESSION)
    codex._session_threads[SESSION] = ("t3", "fp2")
    codex._seeds.thread_started(SESSION, "t3", instructions_tools_tokens=1, first_input_tokens=1)
    assert codex.thread_seed_state(SESSION).reseed_history_plan is None, (
        "the thread this turn started is the one it seeds")
    codex._seeds.turn_submitted(SESSION, "t3")
    state = codex.thread_seed_state(SESSION)
    assert state.reseed_turns == 3
    assert state.forced_compaction == "the reseed turn's history load was cut"


def test_a_reset_after_compaction_leaves_the_row_window():
    codex = reset_alone()
    codex.reset_thread(SESSION)
    assert codex.thread_seed_state(SESSION).reseed_history_plan is None
    codex._drop_session_thread(SESSION)
    assert codex.thread_seed_state(SESSION).reseed_history_plan is None


@pytest.mark.parametrize("named", [{"reseeded_estimate": FITS_TOKENS},
                                   {"reseed_plan": FITTING_PLAN}])
def test_a_reset_without_compaction_names_its_estimate_and_its_plan(named):
    codex = codex_at(85)
    with pytest.raises(ValueError, match="both its estimate and the plan"):
        codex.reset_thread(SESSION, **named)
    assert SESSION in codex._session_threads, "a refused reset drops nothing"
    assert codex.thread_seed_state(SESSION).plan_recorded


async def test_the_pre_turn_check_hands_the_adapter_the_plan_it_decided_with():
    codex, planner = codex_at(85), Planner()
    agent = agent_for(codex, planner)
    await check(agent)
    assert planner.compactions == 0
    assert codex.thread_seed_state(SESSION).reseed_history_plan is FITTING_PLAN
    bound = KestrelAgent._codex_reseed_history_bound(agent, SESSION)
    assert planner.bounds == [FITTING_PLAN, FITTING_PLAN]
    assert bound.allocation == FITTING_PLAN.allocation_before_pin


async def test_without_a_recorded_plan_the_estimate_reads_the_row_window(caplog):
    """The row window of a longer session is cut, but the missing plan is named first.

    The estimate reports the cut of the read it was given, as the real planner's
    does, so the reason is decided with both causes present.
    """
    caplog.set_level(logging.INFO)
    codex, planner = codex_at(85, plan=_UNSET), Planner(estimate(load_cut=True))
    agent = agent_for(codex, planner, rows=rows_of(CONTEXT_HISTORY_LIMIT + 5))
    await check(agent)
    reader = agent.privacy_agent.get_conversation_history
    assert [limit for limit, _ in reader.calls] == [CONTEXT_HISTORY_LIMIT, CONTEXT_HISTORY_LIMIT + 1]
    [seen] = planner.estimates
    assert seen.history.load_cut and len(seen.history) == CONTEXT_HISTORY_LIMIT
    assert planner.bounds == [] and planner.compactions == 1
    [line] = lines(caplog, "cannot be reset without compacting")
    assert line.endswith(f"history cut: {CUT_SIGNAL_MISSING} (no turn recorded a plan)")


# --- The backstop: a reseed turn whose load was cut ------------------------------


async def test_a_reseed_turn_whose_load_was_cut_compacts_at_the_next_turn(caplog):
    caplog.set_level(logging.INFO)
    codex = _adapter_with(usage_turn(10_000))  # 10% occupancy
    codex.reset_thread(SESSION, reseeded_estimate=FITS_TOKENS, reseed_plan=FITTING_PLAN)
    codex.note_history_plan(SESSION, plan_signal(load_cut=True))
    await send(codex)
    [warning] = lines(caplog, "compacts at any occupancy")
    assert "the reseed turn's history load was cut" in warning
    planner = Planner()
    await check(agent_for(codex, planner))
    assert planner.estimates == [] and planner.compactions == 1


async def test_an_ordinary_turns_cut_load_forces_nothing(caplog):
    """An ordinary turn reads the row window, so its load is cut in any long session."""
    codex = _adapter_with(usage_turn(10_000))
    codex.note_history_plan(SESSION, plan_signal(load_cut=True))
    await send(codex)
    assert lines(caplog, "compacts at any occupancy") == []
    assert codex.thread_seed_state(SESSION).forced_compaction is None


async def test_the_plan_records_whether_its_load_was_cut(tmp_path, monkeypatch):
    async with booted(tmp_path / "kestrel.db", SESSION) as chat:
        planner_window(monkeypatch, chat, SMALL_BUDGET)
        signals = []
        for cut in (False, True):
            built = await chat.manager.build_context_plan(
                query=FOLLOW_UP, constitution="Synthetic constitution.",
                include_memories=False, include_rag=False, session_id=SESSION,
                conversation_history=ContextHistory(rows_of(6), load_cut=cut))
            signals.append(built.history_plan)
    assert [signal.load_cut for signal in signals] == [False, True]
    assert all(signal.kept_every_row for signal in signals), "a cut load drops no loaded row"


# --- Both transports read the seeding turn through the bound -----------------------


@pytest.mark.parametrize("transport", ["non_streaming", "streaming"])
@pytest.mark.parametrize("bound, loaded", [
    (one_token_a_row(10**6), LONG_SESSION),
    (None, CONTEXT_HISTORY_LIMIT),
])
async def test_both_transports_read_the_turn_through_the_reseed_bound(transport, bound, loaded):
    from tests.unit.test_operator_turn_injection import (
        _StopAfterLLM, _run_until_llm, _turn_agent,
    )

    agent, _llm, planner, privacy, _producer = _turn_agent(
        role=None, fail_operator_persistence=False)
    privacy.get_conversation_history = Reader(rows_of(LONG_SESSION))
    agent._codex_reseed_history_bound = MagicMock(return_value=bound)
    with pytest.raises(_StopAfterLLM):
        await _run_until_llm(transport, agent)
    agent._codex_reseed_history_bound.assert_called_once_with("session-1")
    [call] = planner.calls
    assert len(call["conversation_history"]) == loaded
