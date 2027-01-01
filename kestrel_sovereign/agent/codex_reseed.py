"""Reset a reused Codex thread without compacting, when a fresh seed fits (#4800).

On ``openai:plan`` the Codex app-server keeps every turn a thread was sent,
including the memories and documents that turn retrieved. Kestrel replays past
turns without them (#4795), so a fresh thread seeded from Kestrel's own history
can be far smaller than the thread it replaces. When a thread crosses the
occupancy threshold, the pre-turn check estimates that seed. When the seed fits
under the threshold and would hold the whole session history, only the thread
is reset; otherwise the session is compacted as before.

The estimate counts what the fresh thread will carry: the history the turn will
load, the pinned summary (#4797), the incoming message, the ceiling of the
turn's retrieval budget, and the thread's fixed cost (its instructions, tool
schemas and Codex's own prompt). The fixed cost is measured on each fresh
thread's first request. Without a measurement, and as its floor, it is the
configured Codex base plus Kestrel's count of the thread's instructions and
tools: the measurement subtracts only the turn text, so both cover the same
three things.

The history "fits" only when no row would be left out or cut: not by the
load, not by the per-message cap, and not by the history allocation. The
allocation is the planner's to apply, so the planner records what its last
plan did (:class:`~.context_stages.HistoryPlanSignal`) beside the Codex
thread, and the check reads it here: that plan kept every row, and the whole
history, the pinned summary and the incoming message fit the smaller of that
plan's allocation and the one the reseed turn will plan with. The second is
sized by the planner's own budget at this turn's row count, with the recorded
plan's system floor and tool reserve, because the history share steps down as
a session grows (rv-4800-4).

The load is the whole session back to its last compaction summary, or to its
start, bounded by the recorded plan's history allocation in tokens, not by a
row count (#4852, ``ContextManager.reseed_history_bound``). A load that stops
at the allocation is cut (``ContextHistory.load_cut``), and a cut load
compacts. The turn that seeds the fresh thread reads through the same bound,
which the adapter keeps with the reseed marker until a turn reaches that
thread. Without a recorded plan there is no allocation to read by, and the
check compacts whatever the load.

The adapter keeps the facts only it sees (the fixed cost, the recorded plan,
the reseed marker) in ``kestrel_sovereign.llm.codex_thread_seed``.

Design rulings: rv-4800-1 to rv-4800-4 on #4800.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Optional, Tuple

from .context_stages import HistoryPlanSignal

#: A thread started by a reset without compaction that is back at the
#: threshold within this many of its turns compacts without a new estimate.
RESEED_GUARD_TURNS = 4

#: Operator override for Codex's own prompt on a fresh thread, in tokens.
RESEED_FIXED_TOKENS_ENV = "KESTREL_OPENAI_PLAN_RESEED_FIXED_TOKENS"

#: Codex's own prompt on a fresh thread, beside Kestrel's instructions and
#: tools (rv-4800-3 item 3.1). #4800 measurement 1 (2026-12-31, codex-cli
#: 0.180.0-alpha.5.1, gpt-6.2-sol): a fresh thread's first request cost 8,636
#: to 8,650 input tokens beyond the turn text, with a system prompt Kestrel
#: counts at 54 tokens and no tools. The base alone is so about 8,580 to 8,600,
#: and this default errs high by about that prompt. A changed base shows in
#: the log line that sets each reseed's measured cost beside its estimate.
DEFAULT_RESEED_FIXED_TOKENS = 8650

#: Why a fresh thread would not hold the whole session history.
CUT_LOAD_ALLOCATION = "allocation spent at load"
CUT_MESSAGE_CAP = "a row over the per-message cap"
CUT_ALLOCATION = "allocation (previous plan dropped rows)"
CUT_HEADROOM = "insufficient headroom"
CUT_ALLOCATION_MOVED = "allocation moved"
CUT_SIGNAL_MISSING = "signal missing"


class SeedEstimateUnavailable(RuntimeError):
    """A figure the estimate needs is missing."""


def reseed_fixed_allowance() -> int:
    """The configured Codex base of a fresh thread, in tokens."""
    raw = os.environ.get(RESEED_FIXED_TOKENS_ENV, "").strip()
    if not raw:
        return DEFAULT_RESEED_FIXED_TOKENS
    try:
        value = int(raw)
    except ValueError:
        raise SeedEstimateUnavailable(
            f"{RESEED_FIXED_TOKENS_ENV}={raw!r} is not a whole number of tokens"
        ) from None
    if value <= 0:
        raise SeedEstimateUnavailable(
            f"{RESEED_FIXED_TOKENS_ENV}={raw!r} must be a positive number of tokens"
        )
    return value


@dataclass(frozen=True)
class FreshSeedEstimate:
    """The tokens a fresh thread would be seeded with, less its fixed cost."""

    rows: int
    load_cut: bool
    history_tokens: int
    pinned_summary_tokens: int
    incoming_tokens: int
    retrieval_tokens: int
    #: The history allocation the reseed turn will plan with, before the
    #: pinned summary takes its part: the planner's budget at ``rows``, with
    #: the recorded plan's system floor and tool reserve. None without a plan.
    history_allocation_now: Optional[int]
    #: Loaded rows a fresh thread would not be sent whole (the per-message
    #: cap shortens a row on any plan, so the recorded plan cannot vouch for
    #: one stored after it).
    shortened_rows: int

    @property
    def tokens(self) -> int:
        return (
            self.history_tokens + self.pinned_summary_tokens
            + self.incoming_tokens + self.retrieval_tokens
        )


def recorded_history_plan(seed: Any) -> Tuple[Optional[HistoryPlanSignal], Optional[str]]:
    """The plan recorded for the session's current thread, or why there is none.

    ``seed`` is the adapter's ``CodexSeedState``. A plan recorded for another
    thread does not describe this one (rv-4800-2 condition 4).
    """
    if not seed.plan_recorded:
        return None, "no turn recorded a plan"
    if seed.plan_thread_id != seed.thread_id:
        return None, (
            f"the recorded plan is for thread {seed.plan_thread_id}, "
            f"not the current thread {seed.thread_id}"
        )
    if seed.history_plan is None:
        return None, "the planner recorded no signal for the latest turn"
    return seed.history_plan, None


def history_cut(
    estimate: FreshSeedEstimate,
    plan: Optional[HistoryPlanSignal],
    missing: Optional[str],
) -> Optional[str]:
    """Why a fresh thread would leave out stored history, or None when it would not.

    ``missing`` says why ``plan`` is None (see :func:`recorded_history_plan`).
    Without a plan there is no allocation to read the session by, so that is
    named first. The pinned summary counts once: the recorded allocation is
    taken from before it paid its part, and this turn's is sized without it.
    """
    if plan is None:
        return f"{CUT_SIGNAL_MISSING} ({missing})"
    if estimate.load_cut:
        return CUT_LOAD_ALLOCATION
    if estimate.shortened_rows:
        return CUT_MESSAGE_CAP
    if not plan.kept_every_row:
        return CUT_ALLOCATION
    if estimate.history_allocation_now is None:
        return f"{CUT_SIGNAL_MISSING} (this turn's history allocation was not sized)"
    need = estimate.history_tokens + estimate.pinned_summary_tokens + estimate.incoming_tokens
    if need > plan.allocation_before_pin:
        return CUT_HEADROOM
    if need > estimate.history_allocation_now:
        return CUT_ALLOCATION_MOVED
    return None


@dataclass(frozen=True)
class ReseedDecision:
    """Whether to reset the thread alone, with every figure the log line states."""

    fits: bool
    reason: str
    occupancy_percent: float
    used_tokens: int
    window_tokens: int
    threshold_tokens: int
    fixed_tokens: int
    fixed_source: str
    estimate: FreshSeedEstimate
    plan: Optional[HistoryPlanSignal]

    @property
    def estimate_tokens(self) -> int:
        return self.fixed_tokens + self.estimate.tokens

    def describe(self) -> str:
        seed = self.estimate
        return (
            f"occupancy {self.occupancy_percent:.1f}% ({self.used_tokens} of "
            f"{self.window_tokens} tokens); estimated reseed {self.estimate_tokens} "
            f"tokens against a threshold of {self.threshold_tokens} (fixed "
            f"{self.fixed_tokens}, {self.fixed_source}; history "
            f"{seed.history_tokens} in {seed.rows} rows; pinned summary "
            f"{seed.pinned_summary_tokens}; incoming message {seed.incoming_tokens}; "
            f"retrieval ceiling {seed.retrieval_tokens}){self._allocations()}; "
            f"reason: {self.reason}"
        )

    def _allocations(self) -> str:
        if self.plan is None or self.estimate.history_allocation_now is None:
            return ""
        return (
            f"; history allocation {self.plan.allocation_before_pin} at the recorded "
            f"plan's {self.plan.message_count} rows, "
            f"{self.estimate.history_allocation_now} at this turn's {self.estimate.rows}"
        )


def decide_reseed(
    *,
    used_tokens: Optional[int],
    window_tokens: Optional[int],
    occupancy_percent: float,
    threshold_pct: float,
    estimate: FreshSeedEstimate,
    plan: Optional[HistoryPlanSignal],
    plan_missing: Optional[str],
    measured_fixed_tokens: Optional[int],
    instructions_tools_tokens: Optional[int],
) -> ReseedDecision:
    """Reset alone only when the whole history reaches the new thread and fits.

    ``measured_fixed_tokens`` is the thread's first request less its turn
    text; ``instructions_tools_tokens`` is Kestrel's count of the thread's
    instructions and tool schemas, which the default adds to the Codex base.
    """
    if not isinstance(window_tokens, int) or window_tokens <= 0:
        raise SeedEstimateUnavailable("the thread's context window is unknown")
    if not isinstance(used_tokens, int):
        raise SeedEstimateUnavailable("the thread's occupancy is unknown")
    if not isinstance(instructions_tools_tokens, int):
        raise SeedEstimateUnavailable("the thread's instructions and tools could not be counted")
    default = reseed_fixed_allowance() + instructions_tools_tokens
    if measured_fixed_tokens is None:
        fixed, source = default, "default"
    elif measured_fixed_tokens < default:
        fixed, source = default, f"default, over a measured {measured_fixed_tokens}"
    else:
        fixed, source = measured_fixed_tokens, "measured"
    threshold_tokens = int(window_tokens * threshold_pct / 100)
    cut = history_cut(estimate, plan, plan_missing)
    if cut is not None:
        fits, reason = False, f"history cut: {cut}"
    elif fixed + estimate.tokens >= threshold_tokens:
        fits, reason = False, "the reseed does not fit under the threshold"
    else:
        fits, reason = True, "the reseed fits under the threshold"
    return ReseedDecision(
        fits=fits,
        reason=reason,
        occupancy_percent=occupancy_percent,
        used_tokens=used_tokens,
        window_tokens=window_tokens,
        threshold_tokens=threshold_tokens,
        fixed_tokens=fixed,
        fixed_source=source,
        estimate=estimate,
        plan=plan,
    )
