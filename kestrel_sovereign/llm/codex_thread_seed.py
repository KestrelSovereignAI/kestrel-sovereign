"""What the Codex adapter knows about how each session's thread was seeded (#4800).

Before a turn, ``KestrelAgent._maybe_compact_codex_thread`` decides whether a
thread at the compaction threshold can be reset by reseeding alone. Some of
the facts it needs are seen only by the adapter, so the adapter keeps them per
session, beside its session-to-thread mapping:

* the fixed cost of a fresh thread: the input tokens of its first request,
  less Kestrel's count of that request's turn text (rv-4800-1 Q3), and
  Kestrel's count of the thread's instructions and tool schemas, which the
  default fixed cost adds to the configured Codex base (rv-4800-3 item 3);
* the history plan of the latest turn that reached Codex, with the thread it
  reached (rv-4800-2 Q2.1), as the attempt Codex was sent: a prepared prompt
  that left out rows the plan kept counts them as dropped;
* the reseed marker: the estimate a reset without compaction was decided on,
  and how many turns have reached Codex since (rv-4800-1 Q4);
* whether the next turn reads the whole session, bounded by the history
  allocation of the session's latest plan, as the estimate did (#4852). A
  reset without compaction arms that read, and so does a drop of the
  session's thread while that reset stands, since nothing was compacted and
  the next thread is seeded from stored history. The next turn that records
  its plan spends it, whichever provider serves that turn, since the route
  is not predicted; a thread starting spends it too;
* a forced compaction, set when a turn that seeds a fresh thread while such a
  reset stands did not keep every loaded row, or its load was cut, and acted
  on at the next turn at any occupancy (rv-4800-2 condition 5, rv-4800-3
  item 4). The first such turn is the reseed turn; a later one seeds a thread
  the adapter replaced.

A thread the adapter drops for its own reasons (a Stop, a poisoned,
refused or unsubmitted turn, a changed thread configuration) is not a
compaction, so the marker and a forced compaction stay. A drop between turns
arms the whole-session read for the next one. A changed configuration drops
the thread during a turn that has already read the row window, and the
fresh thread that turn seeds is checked like any other. A recorded plan stays
too, naming the thread it reached, so the pre-turn check can see it belongs
to another thread. Only ``reset`` (the pre-turn check's own reset, after a
compaction or in its place) replaces them.

Design rulings: rv-4800-1, rv-4800-2 and rv-4800-3 on #4800; the reseed's
whole-session read is #4852.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

_NOT_NOTED = object()


@dataclass(frozen=True)
class CodexSeedState:
    """One session's seed record, read against its current thread."""

    #: The session's current Codex thread, or None when it has none.
    thread_id: Optional[str]
    #: Kestrel's count of the current thread's instructions and tool schemas.
    instructions_tools_tokens: Optional[int]
    #: The current thread's first request less its counted turn text.
    measured_fixed_tokens: Optional[int]
    #: Whether a turn has recorded a history plan since the last reset.
    plan_recorded: bool
    #: The thread the recorded plan's turn reached.
    plan_thread_id: Optional[str]
    #: The recorded plan; None also when the planner recorded none.
    history_plan: Any
    #: The estimate of the reset without compaction this session is in.
    reseeded_estimate: Optional[int]
    #: Turns that reached Codex since that reset.
    reseed_turns: int
    #: Why the next pre-turn check must compact, at any occupancy.
    forced_compaction: Optional[str]
    #: While the whole-session read is armed, the plan that bounds it: the
    #: session's latest recorded plan, or before any the plan the reset was
    #: decided with (#4852). None when the next turn reads the row window.
    reseed_history_plan: Any


@dataclass
class _SessionSeed:
    thread_id: Optional[str] = None
    instructions_tools_tokens: Optional[int] = None
    first_input_tokens: Optional[int] = None
    measured_fixed_tokens: Optional[int] = None
    awaiting_first_usage: bool = False
    pending_plan: Any = _NOT_NOTED
    plan_recorded: bool = False
    plan_thread_id: Optional[str] = None
    history_plan: Any = None
    reseeded_estimate: Optional[int] = None
    reseed_plan: Any = None
    reseed_turns: int = 0
    forced_compaction: Optional[str] = None
    #: The next turn reads the whole session (#4852).
    seed_whole_session: bool = False
    #: The current thread has accepted no turn yet: the next turn it accepts seeds it.
    thread_unseeded: bool = False


class CodexSeedLedger:
    """Per-session seed records for one adapter."""

    def __init__(self) -> None:
        self._sessions: Dict[str, _SessionSeed] = {}

    def _record(self, session_id: str) -> _SessionSeed:
        return self._sessions.setdefault(session_id, _SessionSeed())

    def note_plan(self, session_id: Optional[str], plan: Any, *, served: bool = False) -> None:
        """Hold the plan of the turn about to be sent, until Codex accepts it.

        ``served`` marks the plan as the attempt being prepared renders it. It
        replaces the turn's plan only while that is still held: a later call
        in the same turn goes to a thread that already has the turn.
        """
        if not session_id:
            return
        record = self._record(session_id)
        if not served:
            record.seed_whole_session = False
        if not served or record.pending_plan is not _NOT_NOTED:
            record.pending_plan = plan

    def thread_started(
        self,
        session_id: Optional[str],
        thread_id: str,
        *,
        instructions_tools_tokens: Optional[int],
        first_input_tokens: Optional[int],
    ) -> None:
        """A fresh thread will be sent its first request."""
        if not session_id:
            return
        record = self._record(session_id)
        record.thread_id = thread_id
        record.instructions_tools_tokens = instructions_tools_tokens
        record.first_input_tokens = first_input_tokens
        record.measured_fixed_tokens = None
        record.awaiting_first_usage = True
        record.seed_whole_session = False
        record.thread_unseeded = True

    def turn_submitted(self, session_id: Optional[str], thread_id: str) -> None:
        """Codex accepted a turn: bind the plan noted for it to ``thread_id``."""
        if not session_id:
            return
        record = self._sessions.get(session_id)
        if record is None:
            return
        seeds_thread, record.thread_unseeded = record.thread_unseeded, False
        if record.pending_plan is _NOT_NOTED:
            return
        plan, record.pending_plan = record.pending_plan, _NOT_NOTED
        record.plan_recorded = True
        record.plan_thread_id = thread_id
        record.history_plan = plan
        if record.reseeded_estimate is None:
            return
        record.reseed_turns += 1
        if not seeds_thread:
            return
        if plan is None:
            reason = "the reseed turn's plan recorded no history signal"
        elif plan.dropped_rows > 0:
            reason = f"the reseed turn dropped {plan.dropped_rows} loaded row(s)"
        elif plan.load_cut:
            reason = "the reseed turn's history load was cut"
        else:
            return
        record.forced_compaction = reason
        logger.warning(
            "openai:plan: %s for session %s on thread %s; the fresh thread lacks "
            "part of the stored history, so the next turn compacts at any "
            "occupancy (#4800)", reason, session_id, thread_id,
        )

    def usage_observed(
        self,
        session_id: Optional[str],
        thread_id: str,
        used_tokens: Optional[int],
        *,
        inline_tools_ran: bool,
    ) -> None:
        """Read a fresh thread's fixed cost off its first request's input tokens."""
        if not session_id or used_tokens is None:
            return
        record = self._sessions.get(session_id)
        if record is None or record.thread_id != thread_id or not record.awaiting_first_usage:
            return
        record.awaiting_first_usage = False
        # Once a tool has run, the reported request may hold its output.
        if not inline_tools_ran and record.first_input_tokens is not None:
            fixed = used_tokens - record.first_input_tokens
            record.measured_fixed_tokens = fixed if fixed > 0 else None
        if record.reseeded_estimate is not None and record.reseed_turns == 1:
            logger.info(
                "openai:plan: reseeded thread %s of session %s took %d input "
                "tokens on its first request; the pre-turn estimate was %d "
                "(measured fixed cost %s) (#4800)",
                thread_id, session_id, used_tokens, record.reseeded_estimate,
                record.measured_fixed_tokens,
            )

    def thread_dropped(self, session_id: Optional[str]) -> None:
        """The adapter dropped the session's thread without a compaction.

        While a reset without compaction stands, the next thread is seeded from
        stored history that was never compacted, so the next turn reads all of
        it (#4852).
        """
        record = self._sessions.get(session_id) if session_id else None
        if record is None:
            return
        record.thread_id = None
        record.instructions_tools_tokens = None
        record.first_input_tokens = None
        record.measured_fixed_tokens = None
        record.awaiting_first_usage = False
        if record.reseeded_estimate is not None:
            record.seed_whole_session = True

    def reset(
        self, session_id: Optional[str], *, reseeded_estimate: Optional[int],
        reseed_plan: Any = None,
    ) -> None:
        """The pre-turn check reset the thread: compacted, or reseeded alone.

        A reset without compaction names its estimate and the plan it was
        decided with; a reset after a compaction names neither.
        """
        if (reseeded_estimate is None) != (reseed_plan is None):
            raise ValueError(
                "a reset without compaction needs both its estimate and the plan "
                "it was decided with, and a reset after a compaction neither")
        if not session_id:
            return
        self._sessions.pop(session_id, None)
        if reseeded_estimate is not None:
            self._sessions[session_id] = _SessionSeed(
                reseeded_estimate=reseeded_estimate, reseed_plan=reseed_plan,
                seed_whole_session=True)

    def state(self, session_id: str, thread_id: Optional[str]) -> CodexSeedState:
        record = self._sessions.get(session_id) or _SessionSeed()
        current = thread_id is not None and record.thread_id == thread_id
        return CodexSeedState(
            thread_id=thread_id,
            instructions_tools_tokens=record.instructions_tools_tokens if current else None,
            measured_fixed_tokens=record.measured_fixed_tokens if current else None,
            plan_recorded=record.plan_recorded,
            plan_thread_id=record.plan_thread_id,
            history_plan=record.history_plan,
            reseeded_estimate=record.reseeded_estimate,
            reseed_turns=record.reseed_turns,
            forced_compaction=record.forced_compaction,
            reseed_history_plan=(
                (record.history_plan if record.plan_recorded else record.reseed_plan)
                if record.seed_whole_session else None),
        )
