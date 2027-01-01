"""#4800: a reused Codex thread at the threshold is reset by reseeding alone
when a fresh seed would hold the whole session history and fit.

Rulings rv-4800-1, rv-4800-2 and rv-4800-3 on #4800. The pre-turn check
(``KestrelAgent._maybe_compact_codex_thread``) estimates the seed from the
turn's own history load; the adapter records the fixed cost, the last plan
and the reseed marker beside its session-to-thread mapping.
"""

from __future__ import annotations

import functools
import json
import logging
import uuid
from types import SimpleNamespace

import pytest

from kestrel_sovereign.agent.codex_reseed import (
    CUT_ALLOCATION, CUT_ALLOCATION_MOVED, CUT_HEADROOM, CUT_LOAD_ALLOCATION, CUT_MESSAGE_CAP,
    CUT_SIGNAL_MISSING,
    DEFAULT_RESEED_FIXED_TOKENS, RESEED_FIXED_TOKENS_ENV, RESEED_GUARD_TURNS,
    FreshSeedEstimate, SeedEstimateUnavailable, decide_reseed, history_cut,
)
from kestrel_sovereign.agent.context_manager import (
    CONTEXT_HISTORY_LIMIT, ContextManager, HistoryTokenBound, load_context_history,
)
from kestrel_sovereign.agent.context_stages import (
    ClippedQuestion, HistoryPlanSignal, ReplayedMessage, history_plan_signal,
)
from kestrel_sovereign.agent.token_budget import RESPONSE_RESERVE, ElasticTokenBudget, create_budget
from kestrel_sovereign.agent.token_counter import (
    _MODEL_FOR_BUDGET, _discovered_context_limits, get_token_counter,
)
from kestrel_sovereign.kestrel_agent import KestrelAgent
from kestrel_sovereign.llm.codex_adapter import CodexAdapter
from kestrel_sovereign.prompt_templates import user_prompt_template
from kestrel_sovereign.security.input_guardrails import wrap_user_input
from tests.unit.test_codex_adapter import _adapter_with

SESSION = "s"
WINDOW = 100_000  # the default 70% threshold is 70,000 tokens
INSTRUCTIONS_TOOLS = 2_000
DEFAULT_FIXED = DEFAULT_RESEED_FIXED_TOKENS + INSTRUCTIONS_TOOLS
INCOMING = "What did we decide about the synthetic depot?"
def plan_signal(**overrides) -> HistoryPlanSignal:
    figures = dict(dropped_rows=0, history_tokens=3_000, history_allocation=40_000,
                   pinned_summary_from_history=0, message_count=20,
                   mandatory_system_tokens=1_000, tools_tokens=500,
                   budget_model="gpt-5.5")
    figures.update(overrides)
    return HistoryPlanSignal(**figures)


FITTING_PLAN = plan_signal()
_UNSET = object()


def estimate(**overrides) -> FreshSeedEstimate:
    figures = dict(rows=20, load_cut=False, history_tokens=3_000, pinned_summary_tokens=500,
                   incoming_tokens=50, retrieval_tokens=10_000, history_allocation_now=40_000,
                   shortened_rows=0)
    figures.update(overrides)
    return FreshSeedEstimate(**figures)


FITS = estimate()
FITS_TOKENS = DEFAULT_FIXED + FITS.tokens  # 24,200


class Planner:
    """The pre-turn check's view of the ContextManager."""

    def __init__(self, result=FITS, *, compact_result=None):
        self.result = result
        self.estimates = []
        self.bounds = []
        self.compactions = 0
        self.compact_result = compact_result or {
            "success": True, "tokens_saved": 1, "messages_compacted": 1}

    async def estimate_fresh_seed(self, history, *, session_id, query, plan):
        self.estimates.append(SimpleNamespace(
            history=history, session_id=session_id, query=query, plan=plan))
        if isinstance(self.result, BaseException):
            raise self.result
        return self.result

    async def compact_session(self, llm_service, **_kwargs):
        self.compactions += 1
        return self.compact_result

    def reseed_history_bound(self, plan):
        """Each row counts one token against the plan's allocation (#4852)."""
        self.bounds.append(plan)
        return HistoryTokenBound(allocation=plan.allocation_before_pin, count=len)


class Reader:
    def __init__(self, rows=()):
        self.rows, self.calls = list(rows), []

    async def __call__(self, *, limit, session_id):
        self.calls.append((limit, session_id))
        return self.rows[-limit:]


def agent_for(codex, planner, rows=()):
    """The unbound KestrelAgent pre-turn helpers on a minimal self."""
    fake = SimpleNamespace(
        llm_service=SimpleNamespace(providers=[{"adapter": codex}]),
        context_manager=planner,
        privacy_agent=SimpleNamespace(get_conversation_history=Reader(rows)),
    )
    for name in ("_codex_adapter", "_codex_compact_threshold_pct", "_decide_codex_reseed",
                 "_compact_codex_session", "_note_codex_history_plan"):
        setattr(fake, name, functools.partial(getattr(KestrelAgent, name), fake))
    return fake


def occupy(codex: CodexAdapter, pct: float) -> None:
    codex._record_thread_occupancy(SESSION, {
        "last": {"inputTokens": int(pct * WINDOW / 100)}, "modelContextWindow": WINDOW})


def codex_at(pct, *, thread="t1", plan=FITTING_PLAN, plan_thread=None,
             instructions_tools=INSTRUCTIONS_TOOLS, measured=None) -> CodexAdapter:
    """A thread at ``pct`` occupancy whose latest turn recorded ``plan``."""
    codex = CodexAdapter()
    codex._session_threads[SESSION] = (thread, "fp")
    codex._seeds.thread_started(
        SESSION, thread, instructions_tools_tokens=instructions_tools, first_input_tokens=500)
    if measured is not None:
        codex._seeds.usage_observed(SESSION, thread, 500 + measured, inline_tools_ran=False)
    if plan is not _UNSET:
        codex.note_history_plan(SESSION, plan)
        codex._seeds.turn_submitted(SESSION, plan_thread or thread)
    occupy(codex, pct)
    return codex


async def check(agent, query=INCOMING):
    await KestrelAgent._maybe_compact_codex_thread(agent, SESSION, query)


def lines(caplog, text):
    return [r.getMessage() for r in caplog.records if text in r.getMessage()]


# --- The reset itself (acceptance 2 and 3) ---------------------------------


async def test_a_seed_that_fits_resets_the_thread_without_compacting(caplog):
    caplog.set_level(logging.INFO)
    codex, planner = codex_at(85), Planner()
    await check(agent_for(codex, planner))
    assert planner.compactions == 0
    assert SESSION not in codex._session_threads, "the next turn starts a fresh thread"
    assert codex.thread_seed_state(SESSION).reseeded_estimate == FITS_TOKENS
    [call] = planner.estimates
    assert (call.session_id, call.query, call.plan) == (SESSION, INCOMING, FITTING_PLAN)
    assert call.history.load_cut is False
    [line] = lines(caplog, "reset the thread without compacting")
    for figure in ("85.0%", "85000 of 100000", f"estimated reseed {FITS_TOKENS}",
                   "threshold of 70000", f"fixed {DEFAULT_FIXED}, default",
                   "reason: the reseed fits under the threshold"):
        assert figure in line, figure


async def test_the_estimate_reads_the_turns_own_history_load():
    """With the turn's loader, past the row window, bounded by the recorded plan (#4852)."""
    codex, planner = codex_at(85), Planner()
    rows = [{"id": n, "role": "user", "content": "x"} for n in range(CONTEXT_HISTORY_LIMIT + 5)]
    agent = agent_for(codex, planner, rows=rows)
    await check(agent)
    reader = agent.privacy_agent.get_conversation_history
    assert [limit for limit, _ in reader.calls] == [
        CONTEXT_HISTORY_LIMIT, CONTEXT_HISTORY_LIMIT + 1, 2 * CONTEXT_HISTORY_LIMIT]
    assert planner.bounds == [FITTING_PLAN]
    [call] = planner.estimates
    assert call.history == rows and call.history.load_cut is False


async def test_a_seed_over_the_threshold_compacts(caplog):
    caplog.set_level(logging.INFO)
    codex = codex_at(85, plan=plan_signal(history_allocation=70_000))
    planner = Planner(estimate(history_tokens=60_000, history_allocation_now=70_000))
    await check(agent_for(codex, planner))
    assert planner.compactions == 1
    [line] = lines(caplog, "cannot be reset without compacting")
    assert "reason: the reseed does not fit under the threshold" in line


async def test_nothing_happens_under_the_threshold():
    codex, planner = codex_at(40), Planner()
    await check(agent_for(codex, planner))
    assert (planner.estimates, planner.compactions) == ([], 0)
    assert SESSION in codex._session_threads


# --- rv-4800-1 Q2: a cut history load does not fit ---------------------------


async def test_a_cut_load_compacts_even_when_the_tokens_fit(caplog):
    caplog.set_level(logging.INFO)
    codex, planner = codex_at(85), Planner(estimate(load_cut=True))
    await check(agent_for(codex, planner))
    assert planner.compactions == 1
    [line] = lines(caplog, "cannot be reset without compacting")
    assert f"history cut: {CUT_LOAD_ALLOCATION}" in line


async def test_a_row_over_the_per_message_cap_compacts_even_when_the_tokens_fit(caplog):
    """A row the cap shortens is not sent whole, whatever the recorded plan kept."""
    caplog.set_level(logging.INFO)
    codex, planner = codex_at(85), Planner(estimate(shortened_rows=1))
    await check(agent_for(codex, planner))
    assert planner.compactions == 1
    [line] = lines(caplog, "cannot be reset without compacting")
    assert f"history cut: {CUT_MESSAGE_CAP}" in line


# --- rv-4800-1 Q3 and rv-4800-3 item 3: the fixed cost ------------------------


@pytest.mark.parametrize("measured, fixed, source", [
    (None, DEFAULT_FIXED, "default"),
    (DEFAULT_FIXED - 300, DEFAULT_FIXED, f"default, over a measured {DEFAULT_FIXED - 300}"),
    (DEFAULT_FIXED + 300, DEFAULT_FIXED + 300, "measured"),
])
async def test_the_fixed_cost_is_measured_or_the_default_and_never_under_it(
    caplog, measured, fixed, source,
):
    caplog.set_level(logging.INFO)
    codex, planner = codex_at(85, measured=measured), Planner()
    await check(agent_for(codex, planner))
    [line] = lines(caplog, "reset the thread without compacting")
    assert f"fixed {fixed}, {source};" in line
    assert codex.thread_seed_state(SESSION).reseeded_estimate == fixed + FITS.tokens


async def test_the_configured_base_sets_the_default(monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    monkeypatch.setenv(RESEED_FIXED_TOKENS_ENV, "12000")
    codex, planner = codex_at(85), Planner()
    await check(agent_for(codex, planner))
    [line] = lines(caplog, "reset the thread without compacting")
    assert f"fixed {12_000 + INSTRUCTIONS_TOOLS}, default;" in line


# --- rv-4800-1 Q1: an estimate that cannot be computed compacts --------------


@pytest.mark.parametrize("failure, reason", [
    (SeedEstimateUnavailable("Pinned summary unavailable: synthetic"), "Pinned summary unavailable"),
    (RuntimeError("synthetic estimate failure"), "synthetic estimate failure"),
])
async def test_an_estimate_that_raises_compacts_and_logs_why(caplog, failure, reason):
    codex, planner = codex_at(85), Planner(failure)
    await check(agent_for(codex, planner))
    assert planner.compactions == 1
    [line] = lines(caplog, "reseed estimate could not be computed")
    assert reason in line and "compacting as before" in line


@pytest.mark.parametrize("setup, reason", [
    ("uncounted", "instructions and tools could not be counted"),
    ("bad base", f"{RESEED_FIXED_TOKENS_ENV}='many' is not a whole number"),
    ("zero base", "must be a positive number"),
])
async def test_a_missing_figure_compacts_and_logs_why(monkeypatch, caplog, setup, reason):
    if setup == "bad base":
        monkeypatch.setenv(RESEED_FIXED_TOKENS_ENV, "many")
    if setup == "zero base":
        monkeypatch.setenv(RESEED_FIXED_TOKENS_ENV, "0")
    codex = codex_at(85, instructions_tools=None if setup == "uncounted" else INSTRUCTIONS_TOOLS)
    planner = Planner()
    await check(agent_for(codex, planner))
    assert planner.compactions == 1
    [line] = lines(caplog, "reseed estimate could not be computed")
    assert reason in line


# --- rv-4800-1 Q4: the loop guard -------------------------------------------


def reseeded(turns: int, pct: float) -> CodexAdapter:
    """A thread started by a reset without compaction, ``turns`` turns ago."""
    codex = CodexAdapter()
    codex.reset_thread(SESSION, reseeded_estimate=FITS_TOKENS, reseed_plan=FITTING_PLAN)
    codex._session_threads[SESSION] = ("t2", "fp")
    codex._seeds.thread_started(
        SESSION, "t2", instructions_tools_tokens=INSTRUCTIONS_TOOLS, first_input_tokens=500)
    for _ in range(turns):
        codex.note_history_plan(SESSION, FITTING_PLAN)
        codex._seeds.turn_submitted(SESSION, "t2")
    occupy(codex, pct)
    return codex


@pytest.mark.parametrize("turns", range(1, RESEED_GUARD_TURNS + 1))
async def test_back_at_the_threshold_within_k_turns_compacts_without_an_estimate(caplog, turns):
    codex, planner = reseeded(turns, 85), Planner()
    await check(agent_for(codex, planner))
    assert planner.estimates == [], "the guard compacts without a new estimate"
    assert planner.compactions == 1
    [line] = lines(caplog, "reset without compaction is at")
    assert "85.0%" in line and f"estimated at {FITS_TOKENS} tokens" in line
    assert f"within {turns} of its turns" in line
    state = codex.thread_seed_state(SESSION)
    assert state.reseeded_estimate is None, "compaction clears the marker"


async def test_after_k_turns_the_thread_is_estimated_again():
    codex, planner = reseeded(RESEED_GUARD_TURNS + 1, 85), Planner()
    await check(agent_for(codex, planner))
    assert len(planner.estimates) == 1 and planner.compactions == 0


async def test_a_thread_the_adapter_replaces_keeps_the_marker():
    """A changed configuration or a poisoned turn is not a compaction."""
    codex = reseeded(1, 85)
    codex._drop_session_thread(SESSION)
    state = codex.thread_seed_state(SESSION)
    assert (state.reseeded_estimate, state.reseed_turns) == (FITS_TOKENS, 1)
    assert state.thread_id is None and state.plan_thread_id == "t2"


# --- rv-4800-2: the planner's recorded plan ----------------------------------


async def test_a_previous_plan_that_dropped_rows_compacts_under_the_row_limit(caplog):
    caplog.set_level(logging.INFO)
    dropped = plan_signal(dropped_rows=3, history_tokens=39_000)
    codex, planner = codex_at(85, plan=dropped), Planner(estimate(rows=30))
    await check(agent_for(codex, planner))
    assert planner.compactions == 1
    [line] = lines(caplog, "cannot be reset without compacting")
    assert f"history cut: {CUT_ALLOCATION}" in line


NEED = 3_000 + 500 + 50  # the history, the pinned summary and the incoming message


@pytest.mark.parametrize("recorded, now, cut", [
    (NEED, NEED, None),
    (NEED - 1, NEED, CUT_HEADROOM),
    (NEED, NEED - 1, CUT_ALLOCATION_MOVED),
    (NEED - 1, NEED - 1, CUT_HEADROOM),
])
async def test_the_history_must_fit_the_smaller_of_the_recorded_and_this_turns_allocation(
    caplog, recorded, now, cut,
):
    """rv-4800-4: the reseed turn plans with this turn's allocation, which can be smaller."""
    caplog.set_level(logging.INFO)
    codex = codex_at(85, plan=plan_signal(history_allocation=recorded))
    planner = Planner(estimate(history_allocation_now=now))
    await check(agent_for(codex, planner))
    assert planner.compactions == (0 if cut is None else 1)
    if cut is not None:
        [line] = lines(caplog, "cannot be reset without compacting")
        assert line.endswith(f"history cut: {cut}")
        assert f"history allocation {recorded} at the recorded plan's 20 rows, {now} at" in line


@pytest.mark.parametrize("from_history, fits", [(500, True), (499, False), (0, False)])
async def test_the_pinned_summary_counts_once(caplog, from_history, fits):
    """The recorded allocation is taken from before the pin paid its part (rv-4800-4 item 3).

    The plan had 3,050 tokens left after the pin took ``from_history``. History
    and the incoming message fill them, so the 500-token pin fits only if it
    paid all of it from there; with none, the history fits only without it.
    """
    caplog.set_level(logging.INFO)
    plan = plan_signal(history_allocation=3_050, pinned_summary_from_history=from_history)
    codex, planner = codex_at(85, plan=plan), Planner(estimate(history_allocation_now=NEED))
    await check(agent_for(codex, planner))
    assert planner.compactions == (0 if fits else 1)
    if not fits:
        [line] = lines(caplog, "cannot be reset without compacting")
        assert line.endswith(f"history cut: {CUT_HEADROOM}")


def test_without_a_boundary_or_a_restored_row_the_check_decides_as_before():
    """#4856 as built: headroom (allocation - planned history) >= rows since + incoming.

    With no pin, no restored row and the same share, the current history is the
    planned one plus the rows since, and both checks decide alike.
    """
    planned = 3_000
    for since in range(0, 400, 7):
        for allocation in range(3_000, 3_450, 11):
            old = allocation - planned >= since + 50
            seed = estimate(history_tokens=planned + since, pinned_summary_tokens=0,
                            history_allocation_now=allocation)
            new = decide_reseed(
                used_tokens=85_000, window_tokens=WINDOW, occupancy_percent=85.0,
                threshold_pct=70, estimate=seed,
                plan=plan_signal(history_tokens=planned, history_allocation=allocation),
                plan_missing=None, measured_fixed_tokens=None,
                instructions_tools_tokens=INSTRUCTIONS_TOOLS,
            )
            assert new.fits is old, (since, allocation)


async def test_an_allocation_that_was_not_sized_compacts(caplog):
    caplog.set_level(logging.INFO)
    codex, planner = codex_at(85), Planner(estimate(history_allocation_now=None))
    await check(agent_for(codex, planner))
    assert planner.compactions == 1
    [line] = lines(caplog, "cannot be reset without compacting")
    assert "this turn's history allocation was not sized" in line


@pytest.mark.parametrize("plan, plan_thread, detail", [
    (_UNSET, None, "no turn recorded a plan"),
    (FITTING_PLAN, "t0", "the recorded plan is for thread t0, not the current thread t1"),
    (None, None, "the planner recorded no signal for the latest turn"),
])
async def test_a_missing_or_foreign_plan_compacts_and_logs(caplog, plan, plan_thread, detail):
    caplog.set_level(logging.INFO)
    codex, planner = codex_at(85, plan=plan, plan_thread=plan_thread), Planner()
    await check(agent_for(codex, planner))
    assert planner.compactions == 1
    [line] = lines(caplog, "cannot be reset without compacting")
    assert f"history cut: {CUT_SIGNAL_MISSING} ({detail})" in line


# --- rv-4800-2 condition 5, rv-4800-3 item 4: the reseed turn's own plan -----


def usage_turn(input_tokens: int, window: int = WINDOW) -> list:
    return [
        {"method": "item/agentMessage/delta", "params": {"delta": "Noted."}},
        {"method": "thread/tokenUsage/updated", "params": {"tokenUsage": {
            "last": {"inputTokens": input_tokens, "outputTokens": 3},
            "modelContextWindow": window}}},
        {"method": "turn/completed", "params": {"turn": {"status": "completed"}}},
    ]


MESSAGES = [{"role": "system", "content": "Synthetic instructions."},
            {"role": "user", "content": INCOMING}]


async def send(codex, messages=MESSAGES, **kwargs):
    return await codex.get_response("x", "gpt-5.5", messages, session_id=SESSION, **kwargs)


@pytest.mark.parametrize("plan", [
    plan_signal(dropped_rows=2),
    None,
])
async def test_a_reseed_turn_that_lost_rows_compacts_on_the_next_pass_under_the_threshold(
    caplog, plan,
):
    caplog.set_level(logging.INFO)
    codex = _adapter_with(usage_turn(10_000))  # 10% occupancy
    codex.reset_thread(SESSION, reseeded_estimate=FITS_TOKENS, reseed_plan=FITTING_PLAN)
    codex.note_history_plan(SESSION, plan)
    await send(codex)
    [warning] = lines(caplog, "compacts at any occupancy")
    assert ("dropped 2 loaded row(s)" if plan else "recorded no history signal") in warning
    planner = Planner()
    await check(agent_for(codex, planner))
    assert planner.estimates == [] and planner.compactions == 1
    state = codex.thread_seed_state(SESSION)
    assert (state.reseeded_estimate, state.forced_compaction) == (None, None)


async def test_a_reseed_turn_that_kept_every_row_carries_on():
    codex = _adapter_with(usage_turn(10_000))
    codex.reset_thread(SESSION, reseeded_estimate=FITS_TOKENS, reseed_plan=FITTING_PLAN)
    codex.note_history_plan(SESSION, FITTING_PLAN)
    await send(codex)
    planner = Planner()
    await check(agent_for(codex, planner))
    assert (planner.estimates, planner.compactions) == ([], 0)
    assert codex.thread_seed_state(SESSION).reseed_turns == 1


async def test_a_forced_compaction_that_is_not_applied_stays_set():
    codex = _adapter_with(usage_turn(10_000))
    codex.reset_thread(SESSION, reseeded_estimate=FITS_TOKENS, reseed_plan=FITTING_PLAN)
    codex.note_history_plan(SESSION, None)
    await send(codex)
    planner = Planner(compact_result={"success": False, "reason": "synthetic"})
    await check(agent_for(codex, planner))
    assert planner.compactions == 1
    assert codex.thread_seed_state(SESSION).forced_compaction is not None


# --- The adapter's record (rv-4800-1 Q1.3, Q3, Q4.1; rv-4800-2 Q2.1) ----------


async def test_a_turn_records_its_plan_with_the_thread_it_reached():
    codex = _adapter_with(usage_turn(10_000))
    codex.note_history_plan(SESSION, FITTING_PLAN)
    await send(codex)
    state = codex.thread_seed_state(SESSION)
    assert (state.plan_recorded, state.plan_thread_id, state.history_plan) == (
        True, "thr-1", FITTING_PLAN)
    assert state.reseed_turns == 0, "no marker without a reset without compaction"


async def test_a_turn_with_no_plan_noted_records_none():
    codex = _adapter_with(usage_turn(10_000))
    await send(codex)
    assert codex.thread_seed_state(SESSION).plan_recorded is False


async def test_a_fresh_threads_first_request_measures_the_fixed_cost():
    codex = _adapter_with(usage_turn(20_000))
    await send(codex)
    state = codex.thread_seed_state(SESSION)
    counter = get_token_counter("openai:plan/gpt-5.5")
    instructions, inputs, developer = codex._format_turn_prompt(
        "gpt-5.5", MESSAGES, keep_trailing_system=False)
    from kestrel_sovereign.llm.codex_adapter import _build_turn_input
    turn_input = _build_turn_input(inputs, fresh_thread=True)
    first = counter.count_rendered_messages(codex._turn_budget_messages(None, turn_input, developer))
    whole = counter.count_rendered_messages(
        codex._turn_budget_messages(instructions, turn_input, developer))
    assert state.measured_fixed_tokens == 20_000 - first
    assert state.instructions_tools_tokens == whole - first


async def test_a_first_request_after_a_tool_ran_is_not_a_measurement():
    """The reported request may hold the tool's output."""
    codex = _adapter_with([])
    app = codex._client

    async def events(*_args, **_kwargs):
        handle = app.registered_handlers["item/tool/call", "thr-1"]
        await handle({"threadId": "thr-1", "callId": "c1", "tool": "lookup", "arguments": {}})
        for event in usage_turn(20_000):
            yield event

    async def executor(_name, _args):
        return {"success": True, "result": "synthetic"}

    app.iter_turn_events = events
    tools = [{"type": "function", "function": {
        "name": "lookup", "description": "Synthetic lookup",
        "parameters": {"type": "object", "properties": {}}}}]
    await send(codex, tools=tools, tool_executor=executor)
    state = codex.thread_seed_state(SESSION)
    assert state.instructions_tools_tokens is not None
    assert state.measured_fixed_tokens is None


async def test_a_reused_thread_does_not_measure_again():
    codex = _adapter_with(usage_turn(20_000))
    await send(codex)
    measured = codex.thread_seed_state(SESSION).measured_fixed_tokens
    codex._client._events = usage_turn(90_000)
    await send(codex)
    assert codex.thread_seed_state(SESSION).measured_fixed_tokens == measured


async def test_the_reseeds_first_request_is_logged_beside_its_estimate(caplog):
    caplog.set_level(logging.INFO)
    codex = _adapter_with(usage_turn(23_456))
    codex.reset_thread(SESSION, reseeded_estimate=FITS_TOKENS, reseed_plan=FITTING_PLAN)
    codex.note_history_plan(SESSION, FITTING_PLAN)
    await send(codex)
    [line] = lines(caplog, "on its first request")
    assert "took 23456 input tokens" in line and f"estimate was {FITS_TOKENS}" in line
    codex._client._events = usage_turn(30_000)
    codex.note_history_plan(SESSION, FITTING_PLAN)
    await send(codex)
    assert len(lines(caplog, "on its first request")) == 1


async def test_a_compaction_reset_clears_the_record():
    codex = reseeded(2, 85)
    codex.reset_thread(SESSION)
    state = codex.thread_seed_state(SESSION)
    assert (state.reseeded_estimate, state.reseed_turns, state.plan_recorded) == (None, 0, False)


# --- What a plan records (rv-4800-2 Q2.1) --------------------------------------


def stored(n: int) -> dict:
    return {"id": n, "role": "user" if n % 2 else "assistant", "content": f"row {n}"}


def sent(row: dict, *, whole: bool = True, cls=ReplayedMessage) -> ReplayedMessage:
    message = cls(role=row["role"], content=row["content"])
    message.row_id = row["id"] if whole else None
    return message


BUDGET_FIGURES = dict(pinned_summary_from_history=30, message_count=6,
                      mandatory_system_tokens=40, tools_tokens=20, budget_model="gpt-5.5")


def test_a_plan_that_sends_every_row_whole_keeps_them_all():
    loaded = [stored(n) for n in range(1, 7)]
    signal = history_plan_signal(loaded, [sent(r) for r in loaded], load_cut=False,
                                 history_tokens=60, history_allocation=100, **BUDGET_FIGURES)
    assert signal == HistoryPlanSignal(0, 60, 100, 30, 6, 40, 20, "gpt-5.5")
    assert signal.kept_every_row and signal.allocation_before_pin == 130


@pytest.mark.parametrize("case, dropped", [
    ("older rows left out", 2), ("a row shortened", 1), ("the opening question clipped", 1),
])
def test_a_plan_that_leaves_out_or_cuts_rows_records_how_many(case, dropped):
    """Rows the load's cut settled away are its ``load_cut``, not dropped rows (#4852)."""
    loaded = [stored(n) for n in range(1, 7)]
    formatted = [sent(r) for r in loaded]
    if case == "older rows left out":
        formatted = formatted[2:]
    elif case == "a row shortened":
        formatted[3] = sent(loaded[3], whole=False)
    else:
        formatted[0] = sent(loaded[0], cls=ClippedQuestion)
    signal = history_plan_signal(loaded, formatted, load_cut=False,
                                 history_tokens=50, history_allocation=100, **BUDGET_FIGURES)
    assert signal.dropped_rows == dropped and not signal.kept_every_row


def test_a_tool_result_cleared_on_every_thread_is_not_a_dropped_row():
    loaded = [stored(1), {"id": 2, "role": "tool", "content": '{"cleared": true}'}, stored(3)]
    formatted = [sent(loaded[0]), sent(loaded[1], whole=False), sent(loaded[2])]
    signal = history_plan_signal(loaded, formatted, load_cut=False,
                                 history_tokens=10, history_allocation=100, **BUDGET_FIGURES)
    assert signal.kept_every_row


# --- decide_reseed directly ------------------------------------------------------


def test_the_decision_states_every_figure():
    decision = decide_reseed(
        used_tokens=85_000, window_tokens=WINDOW, occupancy_percent=85.0, threshold_pct=70,
        estimate=FITS, plan=FITTING_PLAN, plan_missing=None, measured_fixed_tokens=None,
        instructions_tools_tokens=INSTRUCTIONS_TOOLS,
    )
    assert decision.fits and decision.estimate_tokens == FITS_TOKENS
    text = decision.describe()
    for figure in ("history 3000 in 20 rows", "pinned summary 500", "incoming message 50",
                   "retrieval ceiling 10000"):
        assert figure in text


@pytest.mark.parametrize("used, window", [(None, WINDOW), (85_000, None), (85_000, 0)])
def test_an_unknown_occupancy_or_window_cannot_be_decided(used, window):
    with pytest.raises(SeedEstimateUnavailable):
        decide_reseed(
            used_tokens=used, window_tokens=window, occupancy_percent=85.0, threshold_pct=70,
            estimate=FITS, plan=FITTING_PLAN, plan_missing=None, measured_fixed_tokens=None,
            instructions_tools_tokens=INSTRUCTIONS_TOOLS,
        )


def test_a_seed_at_the_threshold_does_not_fit():
    at = estimate(history_tokens=3_000 + 70_000 - FITS_TOKENS, history_allocation_now=60_000)
    decision = decide_reseed(
        used_tokens=85_000, window_tokens=WINDOW, occupancy_percent=85.0, threshold_pct=70,
        estimate=at, plan=plan_signal(history_allocation=60_000), plan_missing=None,
        measured_fixed_tokens=None, instructions_tools_tokens=INSTRUCTIONS_TOOLS,
    )
    assert decision.estimate_tokens == 70_000 and not decision.fits
    assert decision.reason == "the reseed does not fit under the threshold"


# --- Wiring: both transports --------------------------------------------------


@pytest.mark.parametrize("transport", ["non_streaming", "streaming"])
async def test_both_transports_check_before_the_turn_and_hand_over_its_plan(transport):
    from tests.unit.test_operator_turn_injection import (
        _StopAfterLLM, _run_until_llm, _turn_agent,
    )

    agent, _llm, planner, _privacy, _producer = _turn_agent(
        role=None, fail_operator_persistence=False)
    planned = []
    build = planner.build_context

    async def recording_build(**kwargs):
        planned.append(await build(**kwargs))
        return planned[-1]

    planner.build_context = recording_build
    with pytest.raises(_StopAfterLLM):
        await _run_until_llm(transport, agent)
    agent._maybe_compact_codex_thread.assert_awaited_once_with("session-1", "current question")
    agent._note_codex_history_plan.assert_called_once_with("session-1", planned[0])


# --- What the serving attempt sends (Opus review of #4856, P2) -----------------


from kestrel_sovereign.llm.model_catalog import get_catalog_service  # noqa: E402
from kestrel_sovereign.llm.streaming import PromptAttempt  # noqa: E402
from tests.unit.test_pinned_summary_slot import serving_turn, slot_and_history  # noqa: E402

CODEX_ATTEMPT = PromptAttempt("openai:plan", "openai", "gpt-5.5")


async def prepared_for(monkeypatch, codex, window, *, budget_model=CODEX_ATTEMPT.budget_model):
    """Prepare a planned turn for a fresh Codex thread with ``window`` tokens of room."""
    # A route cap an earlier Codex turn reported would outrank the window set here.
    monkeypatch.setattr(get_catalog_service(), "_discovered_route_context_caps", {})
    _, history = slot_and_history(2_000)
    context, prompt, messages = serving_turn(
        monkeypatch, CODEX_ATTEMPT, window, slot=None, history=history, session_id=SESSION)
    context.budget_model, context.history_plan = budget_model, FITTING_PLAN
    codex.note_history_plan(SESSION, FITTING_PLAN)
    prepared = await prompt.prepare(
        CODEX_ATTEMPT, {"name": CODEX_ATTEMPT.route, "adapter": codex}, messages, None)
    unsent = sum(1 for message in history if message not in prepared.messages)
    return prepared, unsent


@pytest.mark.parametrize("window, budget_model, recorded", [
    (50_000, CODEX_ATTEMPT.budget_model, "the plan"),
    (700, CODEX_ATTEMPT.budget_model, "rows left out"),
    (50_000, "synthetic:api/scripted", None),
])
async def test_a_turn_records_the_plan_as_its_prompt_was_sent(
    monkeypatch, window, budget_model, recorded,
):
    codex = CodexAdapter()
    _, unsent = await prepared_for(monkeypatch, codex, window, budget_model=budget_model)
    codex._seeds.turn_submitted(SESSION, "t1")
    plan = codex.thread_seed_state(SESSION).history_plan
    if recorded == "the plan":
        assert unsent == 0 and plan is FITTING_PLAN
    elif recorded == "rows left out":
        assert unsent > 0 and plan == plan_signal(dropped_rows=unsent)
    else:
        assert plan is None, "a prompt prepared for another model's plan"


async def test_a_reseed_turn_whose_prompt_left_out_rows_compacts_at_the_next_turn(
    monkeypatch, caplog,
):
    """The plan kept every row; the prepared prompt did not (rv-4800-2 condition 5)."""
    caplog.set_level(logging.INFO)
    codex = CodexAdapter()
    codex.reset_thread(SESSION, reseeded_estimate=FITS_TOKENS, reseed_plan=FITTING_PLAN)
    _, unsent = await prepared_for(monkeypatch, codex, 700)
    # The reset dropped the thread, so the adapter starts a fresh one for this turn.
    codex._seeds.thread_started(SESSION, "t1", instructions_tools_tokens=1, first_input_tokens=1)
    codex._seeds.turn_submitted(SESSION, "t1")
    assert unsent > 0
    [warning] = lines(caplog, "compacts at any occupancy")
    assert f"the reseed turn dropped {unsent} loaded row(s)" in warning
    planner = Planner()
    await check(agent_for(codex, planner))
    assert planner.compactions == 1


async def test_a_prompt_prepared_after_codex_took_the_turn_changes_nothing(monkeypatch):
    """A later call in the same turn goes to a thread that already holds it."""
    codex = CodexAdapter()
    codex.note_history_plan(SESSION, FITTING_PLAN)
    codex._seeds.turn_submitted(SESSION, "t1")
    codex.note_history_plan(SESSION, None, served=True)
    codex._seeds.turn_submitted(SESSION, "t1")
    assert codex.thread_seed_state(SESSION).history_plan is FITTING_PLAN


async def test_a_pinned_summary_the_estimate_cannot_fund_is_not_counted_as_nothing(
    tmp_path, monkeypatch,
):
    async with booted(tmp_path / "kestrel.db", str(uuid.uuid4())) as chat:
        planner_window(monkeypatch, chat)
        await add_summary(chat, FACT)
        await chat.turn(asks_for("amber"))
        history = await load_context_history(
            chat.privacy_agent.get_conversation_history, session_id=chat.session_id)
        seed = await chat.manager.estimate_fresh_seed(
            history, session_id=chat.session_id, query=FOLLOW_UP, plan=None)
        assert seed.pinned_summary_tokens > 0, "control: the pin is counted"
        monkeypatch.setattr(ElasticTokenBudget, "fund", lambda *_a, **_k: None)
        with pytest.raises(SeedEstimateUnavailable, match="pinned summary could not be counted"):
            await chat.manager.estimate_fresh_seed(
                history, session_id=chat.session_id, query=FOLLOW_UP, plan=None)


# --- On a real planner and real storage ------------------------------------------


from tests.unit.test_continuity_sent_form_follow_ups import (  # noqa: E402
    CannedSummarizer, asks_for, booted,
)
from tests.unit.test_pinned_summary_slot import FACT, FOLLOW_UP, HEAD, add_summary  # noqa: E402

LONG_WINDOW = 475_000  # measurement 1's window; the threshold is 332,500


#: A model whose window the tests below set. The planner records no history
#: signal for a window it does not know. At SMALL_BUDGET the history share's
#: steps (60% under 10 rows, 40% under 30, 25% from 30) fall at a few thousand
#: tokens.
SYNTHETIC_MODEL = "synthetic:plan/reseed"
SMALL_BUDGET = 20_000


def planner_window(monkeypatch, chat, budget: int = LONG_WINDOW - RESPONSE_RESERVE) -> None:
    monkeypatch.setitem(_discovered_context_limits, SYNTHETIC_MODEL, budget + RESPONSE_RESERVE)
    chat.manager.model = SYNTHETIC_MODEL


async def test_the_estimate_counts_the_history_and_the_slot_as_the_plan_does(tmp_path, monkeypatch):
    """rv-4800-1 Q1.1: one loader and one counter for the turn and the estimate."""
    async with booted(tmp_path / "kestrel.db", str(uuid.uuid4())) as chat:
        planner_window(monkeypatch, chat)
        await add_summary(chat, FACT)
        for query in (asks_for("amber"), "Synthetic depot one.", "Synthetic depot two."):
            await chat.turn(query)
        assembly = await chat.plan(FOLLOW_UP)
        signal = chat.built.history_plan
        assert signal is not None and signal.kept_every_row
        assert assembly.pinned_summary is not None, "the session has a pin"
        history = await load_context_history(
            chat.privacy_agent.get_conversation_history, session_id=chat.session_id)
        seed = await chat.manager.estimate_fresh_seed(
            history, session_id=chat.session_id, query=FOLLOW_UP, plan=signal)
    assert seed.history_tokens == signal.history_tokens
    assert seed.rows == len(assembly.formatted_history) == 6
    assert seed.pinned_summary_tokens == chat.manager.counter.count_messages(
        [assembly.pinned_summary])
    assert not seed.load_cut and seed.shortened_rows == 0
    # The same row count, floor and tool reserve: the planner's own budget
    # gives the allocation the plan had before the pin paid its part.
    assert seed.history_allocation_now == signal.allocation_before_pin
    live = user_prompt_template().format(context="", query=wrap_user_input(FOLLOW_UP))
    assert seed.incoming_tokens == chat.manager.counter.count_messages(
        [{"role": "user", "content": live}])
    assert seed.retrieval_tokens > 0


async def store_rows(chat, count: int, tokens: int, *, start: int = 0) -> list[int]:
    """``count`` rows of about ``tokens`` tokens, a user row first; their ids."""
    line, measure = "synthetic depot ledger entry ", chat.manager.counter.count
    repeats = max(1, tokens // measure(line))
    while measure(line * repeats) < tokens:
        repeats = repeats * tokens // measure(line * repeats) + 1
    text = line * repeats
    ids = []
    for n in range(start, start + count):
        ids.append(await chat.privacy_agent.add_conversation(
            "user" if n % 2 == 0 else "assistant", f"{n}: {text}", session_id=chat.session_id))
    return ids


async def reseed_check(chat, plan, caplog):
    """The pre-turn check at 85% occupancy, on the real planner and storage."""
    compactions = []

    async def compact_session(*_args, **_kwargs):
        compactions.append(1)
        return {"success": True, "tokens_saved": 1, "messages_compacted": 1}

    codex = codex_at(85, plan=plan)
    agent = agent_for(codex, chat.manager)
    agent.privacy_agent = chat.privacy_agent
    chat.manager.compact_session = compact_session
    caplog.clear()
    await KestrelAgent._maybe_compact_codex_thread(agent, SESSION, FOLLOW_UP)
    return compactions, [r.getMessage() for r in caplog.records if "(#4800)" in r.getMessage()]


async def test_a_window_the_planner_does_not_know_gives_no_signal_and_no_estimate(
    tmp_path, monkeypatch,
):
    """A plan or an allocation sized on a guessed window says nothing (rv-4800-1 Q1)."""
    async with booted(tmp_path / "kestrel.db", SESSION) as chat:
        await store_rows(chat, 4, 200)
        history = await load_context_history(
            chat.privacy_agent.get_conversation_history, session_id=SESSION)
        assert chat.manager.counter.resolved_context_limit() is None, "the default model"
        await chat.plan(FOLLOW_UP)
        assert chat.built.history_plan is None
        with pytest.raises(SeedEstimateUnavailable, match="context window of auto is unknown"):
            await chat.manager.estimate_fresh_seed(
                history, session_id=SESSION, query=FOLLOW_UP,
                plan=plan_signal(budget_model=chat.manager.model))
        planner_window(monkeypatch, chat, SMALL_BUDGET)
        await chat.plan(FOLLOW_UP)
        assert chat.built.history_plan is not None, "control: a known window"
        with pytest.raises(SeedEstimateUnavailable, match="this turn's history allocation"):
            await chat.manager.estimate_fresh_seed(
                history, session_id=SESSION, query=FOLLOW_UP,
                plan=plan_signal(tools_tokens=SMALL_BUDGET + 1,
                                 budget_model=chat.built.history_plan.budget_model))


#: The active selection when a pin names a vendor and no route, for the same
#: model as SYNTHETIC_MODEL, with a window of its own.
BARE_MODEL = "synthetic/reseed"


@pytest.mark.parametrize("selection_window", [None, 400_000])
async def test_the_estimate_is_sized_for_the_model_the_plan_was_sized_for(
    tmp_path, monkeypatch, selection_window,
):
    """The turn plans under its attempt's route model, not the active selection (Opus review)."""
    async with booted(tmp_path / "kestrel.db", SESSION) as chat:
        monkeypatch.setitem(
            _discovered_context_limits, SYNTHETIC_MODEL, SMALL_BUDGET + RESPONSE_RESERVE)
        if selection_window is not None:
            monkeypatch.setitem(_discovered_context_limits, BARE_MODEL, selection_window)
        chat.manager.model = BARE_MODEL
        await store_rows(chat, 4, 200)
        token = _MODEL_FOR_BUDGET.set(SYNTHETIC_MODEL)  # as build_context sets it per attempt
        try:
            await chat.plan(FOLLOW_UP)
        finally:
            _MODEL_FOR_BUDGET.reset(token)
        plan = chat.built.history_plan
        history = await load_context_history(
            chat.privacy_agent.get_conversation_history, session_id=SESSION)
        seed = await chat.manager.estimate_fresh_seed(
            history, session_id=SESSION, query=FOLLOW_UP, plan=plan)
    planned = create_budget(SYNTHETIC_MODEL, seed.rows, elastic=True)
    assert plan.budget_model == SYNTHETIC_MODEL
    assert seed.history_allocation_now == plan.allocation_before_pin
    assert seed.retrieval_tokens == planned.memories + planned.rag


SYNTHETIC_TOOLS = [{"type": "function", "function": {
    "name": "synthetic_lookup", "description": "Look up a synthetic depot record. " * 1_500,
    "parameters": {"type": "object", "properties": {}}}}]


async def test_this_turns_allocation_is_the_plans_at_the_same_count(tmp_path, monkeypatch):
    """rv-4800-4 items 1 and 3: the planner's own budget, its floor and tool reserve, and
    the allocation from before the pin paid its part."""
    async with booted(tmp_path / "kestrel.db", SESSION) as chat:
        planner_window(monkeypatch, chat, SMALL_BUDGET)
        # A system prompt that uses its share leaves little slack, so the
        # pinned summary pays part of its cost from the history allocation.
        chat.constitution = "Synthetic constitution clause on depot records. " * 300
        await add_summary(chat, FACT + " " + "Synthetic depot summary detail. " * 400)
        await chat.turn(asks_for("amber"))
        await chat.plan(FOLLOW_UP, tools=SYNTHETIC_TOOLS)
        plan = chat.built.history_plan
        history = await load_context_history(
            chat.privacy_agent.get_conversation_history, session_id=SESSION)
        seed = await chat.manager.estimate_fresh_seed(
            history, session_id=SESSION, query=FOLLOW_UP, plan=plan)
        unreserved = create_budget(SYNTHETIC_MODEL, plan.message_count, elastic=True).history
    assert plan.pinned_summary_from_history > 0, "the pin paid part of its cost from history"
    assert plan.tools_tokens > 0 and plan.mandatory_system_tokens > 0
    assert plan.allocation_before_pin < unreserved, "the tool reserve reached the history"
    assert seed.rows == plan.message_count
    assert seed.history_allocation_now == plan.allocation_before_pin


@pytest.mark.parametrize("before, after, rows_of", [(8, 10, 1_000), (28, 30, 220)])
async def test_crossing_a_share_step_after_the_plan_compacts_as_allocation_moved(
    tmp_path, monkeypatch, caplog, before, after, rows_of,
):
    """rv-4800-4: the history fits the plan's share, not the one the reseed turn plans with."""
    caplog.set_level(logging.INFO)
    async with booted(tmp_path / "kestrel.db", SESSION) as chat:
        planner_window(monkeypatch, chat, SMALL_BUDGET)
        await store_rows(chat, before, rows_of)
        await chat.plan(FOLLOW_UP)
        plan = chat.built.history_plan
        assert plan.kept_every_row and plan.message_count == before
        await store_rows(chat, after - before, rows_of, start=before)
        history = await load_context_history(
            chat.privacy_agent.get_conversation_history, session_id=SESSION)
        seed = await chat.manager.estimate_fresh_seed(
            history, session_id=SESSION, query=FOLLOW_UP, plan=plan)
        compactions, logged = await reseed_check(chat, plan, caplog)
    need = seed.history_tokens + seed.pinned_summary_tokens + seed.incoming_tokens
    assert seed.rows == after
    assert seed.history_allocation_now < need <= plan.allocation_before_pin
    assert compactions == [1]
    [line] = [text for text in logged if "cannot be reset without compacting" in text]
    assert line.endswith(f"history cut: {CUT_ALLOCATION_MOVED}")


async def test_without_a_step_the_same_history_resets_alone(tmp_path, monkeypatch, caplog):
    """Control for the test above: the same rows, planned at the count they are now."""
    caplog.set_level(logging.INFO)
    async with booted(tmp_path / "kestrel.db", SESSION) as chat:
        planner_window(monkeypatch, chat, SMALL_BUDGET)
        await store_rows(chat, 12, 500)
        await chat.plan(FOLLOW_UP)
        plan = chat.built.history_plan
        await store_rows(chat, 2, 500, start=12)
        compactions, logged = await reseed_check(chat, plan, caplog)
    assert plan.kept_every_row and plan.message_count == 12
    assert compactions == []
    assert any("reset the thread without compacting" in text for text in logged), logged


@pytest.mark.parametrize("restored", [False, True])
async def test_a_row_restored_with_an_old_id_is_counted(tmp_path, monkeypatch, caplog, restored):
    """rv-4800-4: the whole history is counted, not only the rows newer than the plan.

    The restored row takes the history past the recorded allocation, so the
    reseed's read stops there and is cut (#4852); before #4852 the check
    reported it as insufficient headroom.
    """
    caplog.set_level(logging.INFO)
    async with booted(tmp_path / "kestrel.db", SESSION) as chat:
        planner_window(monkeypatch, chat, SMALL_BUDGET)
        await store_rows(chat, 2, 1_000)
        [old] = await store_rows(chat, 1, 6_500, start=3)
        await store_rows(chat, 4, 1_000, start=4)
        await chat.raw.delete_message(old)
        await chat.plan(FOLLOW_UP)
        plan = chat.built.history_plan
        if restored:
            assert await chat.raw.restore_message(old)
        compactions, logged = await reseed_check(chat, plan, caplog)
    assert plan.kept_every_row and plan.message_count == 6
    if restored:
        assert compactions == [1]
        [line] = [text for text in logged if "cannot be reset without compacting" in text]
        assert line.endswith(f"history cut: {CUT_LOAD_ALLOCATION}")
    else:
        assert compactions == []


async def test_a_row_over_the_per_message_cap_stored_after_a_plan_is_counted_as_cut(
    tmp_path, monkeypatch,
):
    """The plan kept every row; the row stored after it is shortened on any thread."""
    async with booted(tmp_path / "kestrel.db", str(uuid.uuid4())) as chat:
        planner_window(monkeypatch, chat)
        for query in ("Synthetic depot one.", "Synthetic depot two."):
            await chat.turn(query)
        await chat.plan(FOLLOW_UP)
        signal = chat.built.history_plan

        async def seed():
            history = await load_context_history(
                chat.privacy_agent.get_conversation_history, session_id=chat.session_id)
            return await chat.manager.estimate_fresh_seed(
                history, session_id=chat.session_id, query=FOLLOW_UP, plan=signal)

        assert signal.kept_every_row and (await seed()).shortened_rows == 0, "control"
        oversized = "synthetic depot manifest line " * 6_000
        cap = chat.manager.context_builder.MAX_MESSAGE_TOKENS
        assert chat.manager.counter.count(oversized) > cap
        await chat.privacy_agent.add_conversation(
            "assistant", oversized, session_id=chat.session_id)
        after = await seed()
    assert after.shortened_rows == 1
    assert history_cut(after, signal, None) == CUT_MESSAGE_CAP


def tool_session(steps: int = 8) -> list:
    rows = []
    for step in range(steps):
        base = 3 * step + 1
        rows += [{"id": base, "role": "user", "content": f"Synthetic step {step}."},
                 {"id": base + 1, "role": "tool", "content": "synthetic tool output " * 40},
                 {"id": base + 2, "role": "assistant", "content": f"Step {step} done."}]
    return rows


async def test_the_estimate_clears_stale_tool_results_as_the_plan_does(tmp_path, monkeypatch):
    async with booted(tmp_path / "kestrel.db", str(uuid.uuid4())) as chat:
        planner_window(monkeypatch, chat)
        rows = tool_session()
        plan = await chat.manager.build_context_plan(
            query=FOLLOW_UP, constitution="Synthetic constitution.", include_memories=False,
            include_rag=False, conversation_history=rows, session_id=chat.session_id)
        seed = await chat.manager.estimate_fresh_seed(
            rows, session_id=chat.session_id, query=FOLLOW_UP, plan=plan.history_plan)
    assert plan.microcompacted_tool_results > 0 and plan.history_plan.kept_every_row
    assert seed.history_tokens == plan.history_plan.history_tokens
    assert "synthetic tool output" in rows[1]["content"], "the caller's rows are untouched"


async def test_a_session_that_loads_whole_from_its_compaction_summary_is_not_cut(tmp_path):
    """rv-4800-1 Q2.2, with a control: the same session before its compaction is cut."""
    async with booted(tmp_path / "kestrel.db", str(uuid.uuid4())) as chat:
        for n in range(CONTEXT_HISTORY_LIMIT // 2 + 5):
            await chat.privacy_agent.add_conversation(
                "user", f"Synthetic depot item {n}.", session_id=chat.session_id)
            await chat.privacy_agent.add_conversation(
                "assistant", f"Noted item {n}.", session_id=chat.session_id)

        async def seed():
            history = await load_context_history(
                chat.privacy_agent.get_conversation_history, session_id=chat.session_id)
            return await chat.manager.estimate_fresh_seed(
                history, session_id=chat.session_id, query=FOLLOW_UP, plan=None)

        assert (await seed()).load_cut, "control: more rows than the load takes"
        result = await chat.manager.compact_session(
            CannedSummarizer("Synthetic depot summary."), preserve_recent=10, force=True,
            session_id=chat.session_id)
        assert result["success"], result
        after = await seed()
    assert not after.load_cut and after.rows == 11


async def test_a_reset_without_compaction_keeps_every_row_and_reseeds_the_pinned_summary(
    tmp_path, caplog, monkeypatch,
):
    """Acceptance 2 and 4, through the real planner, estimate and adapter."""
    caplog.set_level(logging.INFO)
    async with booted(tmp_path / "kestrel.db", str(uuid.uuid4())) as chat:
        planner_window(monkeypatch, chat)
        await add_summary(chat, FACT)
        codex = _adapter_with(usage_turn(9_000, window=LONG_WINDOW))
        agent = agent_for(codex, chat.manager)
        agent.privacy_agent = chat.privacy_agent
        session = chat.session_id

        async def turn(query: str) -> str:
            assembly, sent = await chat.turn(query)
            KestrelAgent._note_codex_history_plan(
                agent, session, ContextManager._render_context_plan(chat.built))
            await codex.get_response(
                "x", "gpt-5.5", session_id=session,
                messages=[{"role": "system", "content": "Synthetic instructions."},
                          *assembly.messages, {"role": "user", "content": sent}])
            _, params = [r for r in codex._client.requests if r[0] == "turn/start"][-1]
            return "".join(part["text"] for part in params["input"])

        await turn(asks_for("amber"))
        codex._client._events = usage_turn(340_000, window=LONG_WINDOW)  # 71.6%
        assert "AMB-4417" not in await turn(FOLLOW_UP), "a reused thread gets the live message"
        rows = await chat.stored_rows()
        await KestrelAgent._maybe_compact_codex_thread(agent, session, FOLLOW_UP)
        assert await chat.stored_rows() == rows, "no row was compacted away"
        assert session not in codex._session_threads
        assert codex.thread_seed_state(session).reseeded_estimate is not None
        [line] = lines(caplog, "reset the thread without compacting")
        assert "71.6%" in line and "reason: the reseed fits under the threshold" in line
        codex._client._events = usage_turn(9_500, window=LONG_WINDOW)
        fresh = await turn(FOLLOW_UP)
    assert fresh.count("AMB-4417") == fresh.count(HEAD) == 1
    assert fresh.index(HEAD) < fresh.index(asks_for("amber"))
    assert len(lines(caplog, "on its first request")) == 1


# --- rv-4800-3 item 3.2: the default and a measurement cover the same things -----

#: Codex's base measured live in #4800 measurement 1 (run N's fresh thread:
#: 8,650 tokens beyond the turn text, less the 54 Kestrel counts for its
#: system prompt), which the configured default (8,650) exceeds by that prompt.
MEASURED_BASE = 8_596
#: The default and a measured fixed cost of the same thread may differ by the
#: base's own error and Kestrel's per-message overhead: 1% of the default.
AGREEMENT = 0.01


async def no_tool_calls(*_args, **_kwargs):
    raise AssertionError("the scripted turn calls no tool")


async def test_the_default_and_a_measured_fixed_cost_agree_for_a_real_prompt_and_tools(tmp_path):
    """A real agent's constitution and tool schemas, sent to a scripted app-server
    whose first request reports the measured base plus what Kestrel counts on the
    wire: the thread's instructions, its tool schemas and the turn text. If either
    figure dropped the instructions or tools, or counted them twice, they would
    differ by thousands of tokens."""
    from tests.shared.booted_agent import booted_agent

    async with booted_agent(
        tmp_path, name="Kite", provenance="test:4800-fixed-cost", features=frozenset(),
    ) as agent:
        constitution = await agent._get_governing_constitution()
        tools = agent._build_all_tools()
    messages = [{"role": "system", "content": constitution},
                {"role": "user", "content": INCOMING}]

    async def first_request(codex):
        await codex.get_response("x", "gpt-5.5", messages, session_id=SESSION, tools=tools,
                                 tool_executor=no_tool_calls)
        return {method: params for method, params in codex._client.requests}

    wire = await first_request(_adapter_with(usage_turn(1)))
    counter = get_token_counter("openai:plan/gpt-5.5")
    sent = (counter.count(wire["thread/start"]["developerInstructions"])
            + counter.count(json.dumps(wire["thread/start"]["dynamicTools"],
                                       sort_keys=True, separators=(",", ":")))
            + counter.count("".join(part["text"] for part in wire["turn/start"]["input"])))
    codex = _adapter_with(usage_turn(MEASURED_BASE + sent))
    await first_request(codex)
    state = codex.thread_seed_state(SESSION)
    default = DEFAULT_RESEED_FIXED_TOKENS + state.instructions_tools_tokens
    assert state.instructions_tools_tokens > DEFAULT_RESEED_FIXED_TOKENS / 2, "a real agent's size"
    assert abs(state.measured_fixed_tokens - default) <= AGREEMENT * default, (
        state.measured_fixed_tokens, default)
