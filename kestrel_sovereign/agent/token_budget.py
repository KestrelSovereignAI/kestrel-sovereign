"""
Token budget allocation for context management.

Manages token allocation across different context sources:
- System prompt (constitution, instructions)
- Conversation history
- Episode summaries (for long conversations)
- Memory retrieval (emotionally-weighted past)
- RAG documents

Two shapes are available:

- ``TokenBudget`` / ``AdaptiveTokenBudget`` — legacy static-percentage
  allocation (15 / 40 / 20 / 10 / 15). Kept for back-compat with all
  existing callers.
- ``ElasticTokenBudget`` — the #1309 contract Emma signed off on in
  PR #1306. Mandatory governance content is a **non-borrowable
  measured floor**; idle section budget flows to any over-demanded
  eligible section by turn-intent priority (default: history-first,
  then episodes, memories, rag); if the mandatory floor cannot fit
  for this model, the budget raises ``DegradedModeError`` — never
  silently drops governance content to make the call appear "normal"
  (Emma's 2026-05-20 hardening invariant).
"""

import logging
from dataclasses import dataclass, field
from typing import List, Optional

from .token_counter import TokenCounter, get_token_counter

logger = logging.getLogger(__name__)


# Default allocation percentages
DEFAULT_ALLOCATION = {
    "system": 0.15,     # Constitution, instructions, briefing
    "history": 0.40,    # Recent conversation messages
    "episodes": 0.20,   # Consolidated narrative summaries
    "memories": 0.10,   # Emotionally-weighted past memories
    "rag": 0.15,        # Document chunks from RAG
}

# Reserve tokens for response generation
RESPONSE_RESERVE = 1024

# Default turn-intent priority for elastic slack distribution. History
# is the default beneficiary because that is where the silent-prune
# correctness hole hurts most (Emma's 2026-05-20 review, addressed by
# C/#1311); RAG-heavy or memory-recall turns can legitimately deserve
# slack too, so callers can override.
DEFAULT_ELASTIC_PRIORITY: List[str] = ["history", "episodes", "memories", "rag"]


class DegradedModeError(Exception):
    """Raised when the mandatory governance floor cannot fit the
    model's context window.

    Emma's 2026-05-20 hardening invariant (PR #1306): mandatory
    governance content is **non-borrowable**. If the measured floor
    exceeds the available budget for an agent/model, that is a
    hard-failure / degraded-mode condition — never silently absorbed
    by crowding out history, RAG, memories, etc. Production callers
    must surface this loudly (UI, telemetry, structured warning)
    instead of pretending the call is "normal."
    """

    def __init__(
        self,
        mandatory_system_tokens: int,
        total_budget: int,
        model: str,
        *,
        detail: Optional[str] = None,
    ):
        self.mandatory_system_tokens = mandatory_system_tokens
        self.total_budget = total_budget
        self.model = model
        msg = (
            f"degraded-mode: mandatory governance floor "
            f"({mandatory_system_tokens} tokens) does not fit context "
            f"budget ({total_budget} tokens) for model {model!r}"
        )
        if detail:
            msg = f"{msg} ({detail})"
        super().__init__(msg)


@dataclass
class TokenAllocation:
    """Token allocation for a specific context source."""
    name: str
    budget: int
    used: int = 0
    items: int = 0

    @property
    def remaining(self) -> int:
        """Tokens remaining in this allocation."""
        return max(0, self.budget - self.used)

    @property
    def utilization(self) -> float:
        """Percentage of budget used."""
        if self.budget == 0:
            return 0.0
        return self.used / self.budget


@dataclass
class TokenBudget:
    """
    Manages token budget allocation across context sources.

    Ensures total context never exceeds model's limit while
    distributing tokens according to configured percentages.
    """

    model: str
    counter: TokenCounter = field(init=False)
    context_limit: int = field(init=False)
    response_reserve: int = RESPONSE_RESERVE
    allocations: dict = field(default_factory=dict)

    def __post_init__(self):
        """Initialize counter and compute allocations."""
        self.counter = get_token_counter(self.model)
        self.context_limit = self.counter.get_context_limit()
        self._compute_allocations()

    def _compute_allocations(self):
        """Compute token allocations based on percentages."""
        available = self.context_limit - self.response_reserve

        for name, percentage in DEFAULT_ALLOCATION.items():
            budget = int(available * percentage)
            self.allocations[name] = TokenAllocation(name=name, budget=budget)

        logger.debug(
            f"Token budget for {self.model}: {available} available "
            f"({self.context_limit} limit - {self.response_reserve} reserve)"
        )

    @property
    def system(self) -> int:
        """Budget for system prompt."""
        return self.allocations["system"].budget

    @property
    def history(self) -> int:
        """Budget for conversation history."""
        return self.allocations["history"].budget

    @property
    def episodes(self) -> int:
        """Budget for episode summaries."""
        return self.allocations["episodes"].budget

    @property
    def memories(self) -> int:
        """Budget for memory retrieval."""
        return self.allocations["memories"].budget

    @property
    def rag(self) -> int:
        """Budget for RAG documents."""
        return self.allocations["rag"].budget

    @property
    def total_budget(self) -> int:
        """Total available budget (excluding reserve)."""
        return self.context_limit - self.response_reserve

    @property
    def total_used(self) -> int:
        """Total tokens used across all allocations."""
        return sum(a.used for a in self.allocations.values())

    @property
    def total_remaining(self) -> int:
        """Total tokens remaining."""
        return self.total_budget - self.total_used

    def use(self, source: str, tokens: int, items: int = 1) -> bool:
        """
        Record token usage for a source.

        Args:
            source: Source name (system, history, episodes, memories, rag)
            tokens: Number of tokens used
            items: Number of items included

        Returns:
            True if usage was within budget, False if exceeded

        Raises:
            ValueError: If ``tokens`` or ``items`` is negative. Negative
                input is a caller bug, not a budget outcome — ``False`` is
                reserved to mean strictly "did not fit". Zero is accepted.
        """
        if tokens < 0 or items < 0:
            raise ValueError(
                f"tokens and items must be non-negative "
                f"(got tokens={tokens}, items={items})"
            )
        if source not in self.allocations:
            logger.warning(f"Unknown source: {source}")
            return False

        allocation = self.allocations[source]
        allocation.used += tokens
        allocation.items += items

        if allocation.used > allocation.budget:
            logger.warning(
                f"{source} exceeded budget: {allocation.used}/{allocation.budget}"
            )
            return False

        return True

    def can_fit(self, source: str, tokens: int) -> bool:
        """
        Check if tokens can fit in a source's budget.

        Args:
            source: Source name
            tokens: Number of tokens to check

        Returns:
            True if tokens fit within remaining budget

        Raises:
            ValueError: If ``tokens`` is negative. A negative request is a
                caller bug, not a "did not fit" outcome. Zero is accepted.
        """
        if tokens < 0:
            raise ValueError(f"tokens must be non-negative (got {tokens})")
        if source not in self.allocations:
            return False
        return tokens <= self.allocations[source].remaining

    def get_remaining(self, source: str) -> int:
        """
        Get remaining tokens for a source.

        Args:
            source: Source name

        Returns:
            Remaining token budget
        """
        if source not in self.allocations:
            return 0
        return self.allocations[source].remaining

    def get_summary(self) -> dict:
        """
        Get summary of all allocations.

        Returns:
            Dict with allocation details
        """
        return {
            "model": self.model,
            "context_limit": self.context_limit,
            "response_reserve": self.response_reserve,
            "total_budget": self.total_budget,
            "total_used": self.total_used,
            "allocations": {
                name: {
                    "budget": a.budget,
                    "used": a.used,
                    "remaining": a.remaining,
                    "items": a.items,
                    "utilization": f"{a.utilization:.1%}",
                }
                for name, a in self.allocations.items()
            },
        }

    def __repr__(self) -> str:
        return (
            f"TokenBudget(model={self.model}, "
            f"used={self.total_used}/{self.total_budget})"
        )


class AdaptiveTokenBudget(TokenBudget):
    """
    Adaptive token budget that adjusts based on conversation length.

    - Short conversations (<10 msgs): Simple allocation (more history)
    - Medium conversations (10-30 msgs): Standard allocation
    - Long conversations (>30 msgs): More episodes, less raw history
    """

    def __init__(self, model: str, message_count: int = 0):
        """
        Initialize adaptive budget.

        Args:
            model: Model name
            message_count: Number of messages in conversation
        """
        self.message_count = message_count
        super().__init__(model)

    def _compute_allocations(self):
        """Compute allocations based on conversation length."""
        available = self.context_limit - self.response_reserve

        if self.message_count < 10:
            # Short conversation: more history, minimal episodes
            allocation = {
                "system": 0.15,
                "history": 0.60,  # More history
                "episodes": 0.05,  # Minimal episodes
                "memories": 0.05,
                "rag": 0.15,
            }
        elif self.message_count < 30:
            # Medium: standard allocation
            allocation = DEFAULT_ALLOCATION
        else:
            # Long conversation: rely on episodes, trim history
            allocation = {
                "system": 0.15,
                "history": 0.25,  # Less raw history
                "episodes": 0.35,  # More episodes
                "memories": 0.10,
                "rag": 0.15,
            }

        for name, percentage in allocation.items():
            budget = int(available * percentage)
            self.allocations[name] = TokenAllocation(name=name, budget=budget)

        logger.debug(
            f"Adaptive budget for {self.message_count} messages: "
            f"history={allocation['history']:.0%}, "
            f"episodes={allocation['episodes']:.0%}"
        )


class ElasticTokenBudget(AdaptiveTokenBudget):
    """Elastic budget per #1309 (epic #1307).

    Two contracts that distinguish this from the legacy adaptive shape:

    1. **Mandatory governance floor is non-borrowable.** The caller
       passes ``mandatory_system_tokens`` (measured per-agent /
       per-model — typically constitution + identity + state-of-mind +
       any AGENTS.md operator policy the agent must obey). That floor
       carves a hard quota out of the available budget before any
       section is allocated. ``can_fit("system", n)`` always allows up
       to the mandatory floor regardless of consumption elsewhere; the
       slack/elastic pool can never pull below the floor. If the floor
       exceeds the total budget, the constructor raises
       ``DegradedModeError`` — fail closed, never silently absorbed.
    2. **Idle section budget flows to over-demanded eligible
       sections.** As production assembly progresses through sections,
       ``mark_section_finalized(name)`` releases any unused budget into
       the elastic pool. Subsequent sections whose own remaining budget
       is short can borrow from the pool transparently via the normal
       ``can_fit`` / ``use`` API. The order in which sections borrow is
       the constructor's ``demand_priority`` (default
       ``DEFAULT_ELASTIC_PRIORITY`` — history first, then episodes,
       memories, rag). Operators can override per turn-intent (e.g. a
       RAG-heavy turn can pass ``["rag", "history", ...]``).
    """

    # Names that may not be trimmed to fund the mandatory floor and
    # may not appear in the elastic priority — the floor lives in
    # ``system``, so trimming ``system`` to fund itself is a bug.
    _NON_TRIMMABLE_SOURCES = frozenset({"system"})

    def __init__(
        self,
        model: str,
        message_count: int = 0,
        *,
        mandatory_system_tokens: int = 0,
        demand_priority: Optional[List[str]] = None,
        estimated_payload_floor: int = 0,
    ):
        if mandatory_system_tokens < 0:
            raise ValueError("mandatory_system_tokens must be non-negative")
        self._mandatory_system_tokens = mandatory_system_tokens
        self._estimated_payload_floor = estimated_payload_floor
        self._external_reserved_tokens: int = 0
        self._elastic_pool: int = 0
        self._finalized: set = set()
        # Validate priority: dedupe, strip non-trimmable / unknown
        # sources, then extend with any missing borrowable sources so
        # floor funding can always fall back to the full set (codex
        # round 1 #3). A caller passing ``["rag"]`` should not cause a
        # spurious DegradedModeError when the floor could fit by
        # trimming history/episodes/memories.
        raw = list(demand_priority) if demand_priority else list(DEFAULT_ELASTIC_PRIORITY)
        seen: set = set()
        cleaned: List[str] = []
        for name in raw:
            if (
                name in self._NON_TRIMMABLE_SOURCES
                or name in seen
                or name not in DEFAULT_ALLOCATION
            ):
                continue
            seen.add(name)
            cleaned.append(name)
        # Extend with any borrowable sections the caller omitted so
        # trim-for-floor has the full toolkit. Order is stable —
        # caller-specified sections retain priority.
        for name in DEFAULT_ELASTIC_PRIORITY:
            if name not in seen and name in DEFAULT_ALLOCATION:
                cleaned.append(name)
                seen.add(name)
        self._priority: List[str] = cleaned
        super().__init__(model, message_count)

    @property
    def mandatory_system_tokens(self) -> int:
        return self._mandatory_system_tokens

    @property
    def elastic_pool(self) -> int:
        return self._elastic_pool

    def _compute_allocations(self):
        """Adaptive allocation + non-borrowable mandatory system floor.

        After the adaptive percentages produce per-section budgets, the
        system slice is raised to ``max(system, mandatory_system_tokens)``.
        The bump (if any) is funded by trimming proportionally from
        eligible sections in the elastic priority list, in reverse
        order (so the lowest-priority section gives up budget first
        before history is asked to). If even after trimming every
        elastic source the mandatory floor still doesn't fit, raise
        ``DegradedModeError``.
        """
        if self._estimated_payload_floor:
            self.context_limit = max(self.context_limit, self._estimated_payload_floor + self.response_reserve)
        super()._compute_allocations()
        # Each section's share before the floor and the external reserve
        # trim it. ``restore_share`` gives a section back what they took.
        self._shares = {name: alloc.budget for name, alloc in self.allocations.items()}
        available = self.total_budget
        if self._mandatory_system_tokens > available:
            raise DegradedModeError(
                self._mandatory_system_tokens,
                available,
                self.model,
                detail="mandatory floor exceeds the entire post-reserve budget",
            )
        system_alloc = self.allocations["system"]
        if self._mandatory_system_tokens > system_alloc.budget:
            shortfall = self._mandatory_system_tokens - system_alloc.budget
            unassigned = max(0, available - sum(alloc.budget for alloc in self.allocations.values()))
            shortfall -= min(shortfall, unassigned)
            # Trim from lowest priority first (last entries of
            # ``self._priority``). The default order is
            # ["history", "episodes", "memories", "rag"]; trimming
            # reverse-order means rag → memories → episodes → history.
            for source in reversed(self._priority):
                if shortfall <= 0:
                    break
                if source not in self.allocations:
                    continue
                give = min(shortfall, self.allocations[source].budget)
                self.allocations[source].budget -= give
                shortfall -= give
            if shortfall > 0:
                raise DegradedModeError(
                    self._mandatory_system_tokens,
                    available,
                    self.model,
                    detail=(
                        f"after trimming elastic sections, {shortfall} tokens "
                        "still short of the mandatory floor"
                    ),
                )
            system_alloc.budget = self._mandatory_system_tokens

    def reserve_external(self, tokens: int) -> None:
        """Remove an LLM payload component from every allocatable slice.

        Tool schemas are not a context section, but they occupy the same model
        window. Reserving them only from ``system`` leaves history/RAG/memory
        allocations and the later elastic pool free to spend the same tokens.
        This pre-use operation reduces the complete allocation set while
        preserving the mandatory system floor.
        """

        if tokens < 0:
            raise ValueError("external reserved tokens must be non-negative")
        if tokens == 0:
            return
        if self.total_used or self._finalized or self._elastic_pool:
            raise RuntimeError(
                "external payload tokens must be reserved before section use"
            )
        total_reserved = self._external_reserved_tokens + tokens
        if self._mandatory_system_tokens + total_reserved > self.total_budget:
            raise DegradedModeError(
                self._mandatory_system_tokens,
                self.total_budget,
                self.model,
                detail=(
                    "mandatory floor plus external payload reserve "
                    f"({total_reserved} tokens) exceeds the post-response budget"
                ),
            )

        # Integer percentage allocations can leave a few tokens unassigned.
        # Consume that gap first, then trim real slices only by the remainder.
        reduction = max(
            0,
            sum(allocation.budget for allocation in self.allocations.values())
            + total_reserved
            - self.total_budget,
        )
        for source in reversed(self._priority):
            if reduction <= 0:
                break
            allocation = self.allocations[source]
            give = min(reduction, allocation.budget)
            allocation.budget -= give
            reduction -= give

        if reduction > 0:
            system = self.allocations["system"]
            give = min(
                reduction,
                max(0, system.budget - self._mandatory_system_tokens),
            )
            system.budget -= give
            reduction -= give

        if reduction > 0:  # Defensive: the floor+reserve check proves this false.
            raise DegradedModeError(
                self._mandatory_system_tokens,
                self.total_budget,
                self.model,
                detail=f"external payload reservation remains {reduction} tokens short",
            )
        self._external_reserved_tokens = total_reserved

    def can_fit(self, source: str, tokens: int) -> bool:
        """Allow borrowing from the elastic pool when the source's own
        remaining is short.

        The system slice never borrows below the mandatory floor: any
        ``use("system", …)`` past ``mandatory_system_tokens`` will be
        treated as borrowable but the floor itself stays protected.

        Raises:
            ValueError: If ``tokens`` is negative (caller bug, not a
                "did not fit" outcome). Zero is accepted.
        """
        if tokens < 0:
            raise ValueError(f"tokens must be non-negative (got {tokens})")
        if source not in self.allocations:
            return False
        local = self.allocations[source].remaining
        if tokens <= local:
            return True
        deficit = tokens - local
        # The pool is the sum of (1) explicitly-released slack from
        # finalized sections and (2) currently-unused budget from
        # sections we haven't entered yet (those not in finalized AND
        # not in `source` and below their priority). The simpler model:
        # we only let sections borrow from the explicitly-released pool.
        # That's predictable and matches the "mark_section_finalized"
        # API. Sections that haven't been entered yet keep their full
        # quota for themselves.
        return deficit <= self._elastic_pool

    def use(self, source: str, tokens: int, items: int = 1) -> bool:
        """Record usage; auto-borrow from the elastic pool when needed.

        Returns True when the tokens were accepted (either from the
        section's own quota or from the elastic pool). Returns False
        only when neither the section quota nor the elastic pool can
        cover the request — that's the signal to caller code that the
        section must be skipped (matches the legacy ``TokenBudget.use``
        return semantics).

        Raises:
            ValueError: If ``tokens`` or ``items`` is negative. Negative
                input is a caller bug — ``False`` is reserved to mean
                strictly "did not fit". Zero is accepted, and the elastic
                pool is never mutated on rejection.
        """
        if tokens < 0 or items < 0:
            raise ValueError(
                f"tokens and items must be non-negative "
                f"(got tokens={tokens}, items={items})"
            )
        if source not in self.allocations:
            logger.warning(f"Unknown source: {source}")
            return False
        allocation = self.allocations[source]
        local = allocation.remaining
        if tokens <= local:
            allocation.used += tokens
            allocation.items += items
            return True
        # Need to borrow from the pool
        deficit = tokens - local
        if deficit > self._elastic_pool:
            logger.warning(
                f"{source} cannot fit {tokens}: local remaining {local}, "
                f"elastic pool {self._elastic_pool}"
            )
            return False
        # Take the deficit from the pool — bump the section's budget so
        # used / remaining math stays consistent for callers.
        self._elastic_pool -= deficit
        allocation.budget += deficit
        allocation.used += tokens
        allocation.items += items
        logger.debug(
            f"{source} borrowed {deficit} tokens from elastic pool "
            f"(pool now {self._elastic_pool})"
        )
        return True

    def mark_section_finalized(self, source: str) -> int:
        """Release ``source``'s unused budget into the elastic pool.

        Production assembly calls this when it moves past a section so
        later sections can borrow the slack. The system section
        specifically respects the mandatory floor: slack released is
        ``budget - max(used, mandatory_system_tokens)`` — the floor's
        bytes are never returned to the pool, even when system used
        less than the floor (which can happen on agents with very
        small constitutions; the floor is still a guarantee, not a
        consumption record).

        ``allocation.budget`` is **not** mutated by this call — the
        original adaptive allocation stays visible in the summary so
        operators can see what was planned vs what was spent
        (``used``) vs what was redistributed (``elastic_pool_remaining``).

        Returns the number of tokens released into the pool.
        """
        if source not in self.allocations:
            return 0
        if source in self._finalized:
            return 0
        self._finalized.add(source)
        allocation = self.allocations[source]
        if source == "system":
            protected = max(allocation.used, self._mandatory_system_tokens)
        else:
            protected = allocation.used
        slack = max(0, allocation.budget - protected)
        if slack > 0:
            self._elastic_pool += slack
            logger.debug(
                f"{source} released {slack} tokens into elastic pool "
                f"(pool now {self._elastic_pool})"
            )
        return slack

    def fund(self, target: str, tokens: int, *, source: str, slack: bool = True) -> Optional[int]:
        """Give ``target`` more budget: released slack first, then ``source``'s.

        For a cost that must not come out of what ``target`` already has.
        Returns the part ``source`` paid, which :meth:`refund` needs. Returns
        None, and moves nothing, when slack and the unused budget of
        ``source`` cannot cover ``tokens`` together. With ``slack`` false,
        ``source`` pays it all and the released slack stays where it is.

        Raises:
            ValueError: If ``tokens`` is negative (caller bug).
        """
        if tokens < 0:
            raise ValueError(f"tokens must be non-negative (got {tokens})")
        from_pool = min(tokens, self._elastic_pool) if slack else 0
        from_source = tokens - from_pool
        if from_source > self.allocations[source].remaining:
            return None
        self._elastic_pool -= from_pool
        self.allocations[source].budget -= from_source
        self.allocations[target].budget += tokens
        return from_source

    def refund(self, target: str, tokens: int, *, source: str, from_source: int) -> None:
        """Undo :meth:`fund` for ``tokens`` that ``target`` did not use."""
        self.allocations[target].budget -= tokens
        self.allocations[source].budget += from_source
        self._elastic_pool += tokens - from_source

    def share_deficit(self, target: str) -> int:
        """How far the section's remaining budget is below its starting share."""
        return max(0, self._shares[target] - self.allocations[target].remaining)

    def restore_share(self, target: str, spare: int, *, source: str) -> int:
        """Give ``target`` back what the floor and the external reserve took from its share.

        The mandatory floor and the tool reserve trim the lowest-priority
        sections first, whatever the higher ones need (#4802). ``spare`` is
        what the caller measured that ``source`` will not use of its own
        budget. Only ``source`` pays: released slack stays for the sections
        that draw on it later. ``target`` never gets more than its share.

        Returns what ``source`` paid, which a record of ``source``'s
        allocation before the loan needs.

        Raises:
            ValueError: If the part of ``spare`` that ``target`` takes is
                more than ``source``'s remaining budget (caller bug).
        """
        tokens = min(self.share_deficit(target), max(0, spare))
        if not tokens:
            return 0
        if self.fund(target, tokens, source=source, slack=False) is None:
            raise ValueError(
                f"{spare} spare tokens exceed {source}'s remaining budget "
                f"({self.allocations[source].remaining})"
            )
        logger.debug("%s restored %d tokens of its share from %s", target, tokens, source)
        return tokens

    def effective_budget(self, source: str) -> int:
        """Spend-ceiling for ``source`` including the elastic pool.

        Callers that size a downstream operation against the budget
        (for example, ``format_conversation_history(max_tokens=…)``)
        should pass this instead of ``budget.<source>`` so the section
        can actually grow into the slack released by earlier
        finalized sections.

        Without this method the legacy
        ``format_conversation_history(max_tokens=budget.history)`` call
        would never *ask* for more messages than the static history
        slice, so released slack would sit unused — defeating the
        whole #1309 contract. Codex round 1 #2 caught this.
        """
        if source not in self.allocations:
            return 0
        return self.allocations[source].remaining + self._elastic_pool

    def get_summary(self) -> dict:
        summary = super().get_summary()
        summary["mandatory_system_tokens"] = self._mandatory_system_tokens
        summary["external_reserved_tokens"] = self._external_reserved_tokens
        summary["elastic_pool_remaining"] = self._elastic_pool
        summary["elastic_priority"] = list(self._priority)
        summary["finalized_sections"] = sorted(self._finalized)
        return summary


def create_budget(
    model: str,
    message_count: int = 0,
    adaptive: bool = True,
    *,
    elastic: bool = False,
    mandatory_system_tokens: int = 0,
    demand_priority: Optional[List[str]] = None,
    estimated_payload_floor: int = 0,
) -> TokenBudget:
    """
    Factory function to create appropriate token budget.

    Args:
        model: Model name
        message_count: Current message count in conversation
        adaptive: Whether to use adaptive allocation (legacy contract)
        elastic: When True, return an ``ElasticTokenBudget`` honoring
            the non-borrowable mandatory floor and slack redistribution
            described in #1309. Implies ``adaptive=True`` (mandatory
            content needs the conversation-length-aware splits).
        mandatory_system_tokens: Measured non-borrowable floor for
            mandatory governance content. Ignored when ``elastic`` is
            False.
        demand_priority: Override the elastic slack-distribution order.
            Ignored when ``elastic`` is False.
        estimated_payload_floor: Minimum planning estimate for required payload
            if the caller has no known model limit. Used only for elastic budgets.

    Returns:
        TokenBudget instance
    """
    if elastic:
        return ElasticTokenBudget(
            model,
            message_count,
            mandatory_system_tokens=mandatory_system_tokens,
            demand_priority=demand_priority,
            estimated_payload_floor=estimated_payload_floor,
        )
    if adaptive:
        return AdaptiveTokenBudget(model, message_count)
    return TokenBudget(model)
