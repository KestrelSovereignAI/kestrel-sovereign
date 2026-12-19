"""System-prompt assembler — priority-ordered clause composition.

Produces the full in-agent system prompt by combining:

1. Anchored constitution (priority 1; never dropped)
2. Anchored doctrine files — TORTOISE_DOCTRINE.md, AGENTS.md, and any
   operator-declared additions (priorities 2-3)
3. SOUL.md identity (priority 4)
4. Prompt-adaptation preamble + state-of-mind block (priority 5)
5. Other BootstrapLoader files (priority 6)
6. Style reminder (priority 7)
7. Caller-supplied additional context (priority 7)
8. Lifecycle-resolved feature context (priority 8+)

When the assembled prompt exceeds a configured byte or token budget, optional
clauses are dropped highest-priority-number first (within a priority, in
reverse emission order) until the prompt fits. Mandatory governance clauses
(constitution, identity, operator policy, and state of mind) stay intact; if
their floor exceeds budget, the caller must fail closed during preflight.

Both the kept and dropped clause lists are returned for forensic
recording on `signal_log` (`injected_clauses_json`,
`dropped_clauses_json`).

This module is the pure-function core. `ContextBuilder.build_system_prompt`
delegates to it; `ContextBuilder.build_system_prompt_with_tracking`
returns the structured `SystemPromptResult` for dispatcher integration
(kestrel-sovereign#1137 chunk 1G).

See `docs/architecture/CONSTITUTION_INJECTION.md` §7 for the priority
table this implements.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, List, NamedTuple, Optional, Sequence


# Priority ladder. Lower number = higher priority = kept first.
# Drop algorithm walks priorities in DESCENDING order, removing the
# most-recently-emitted clause at the highest priority number until
# the total fits the budget.
PRIORITY_CONSTITUTION = 1
PRIORITY_TORTOISE_DOCTRINE = 2
PRIORITY_ANCHORED_DOCTRINE = 3  # AGENTS.md + operator-declared additions
PRIORITY_SOUL = 4
PRIORITY_STATE_OF_MIND = 5
PRIORITY_OTHER_BOOTSTRAP = 6
PRIORITY_STYLE_REMINDER = 7
PRIORITY_CONTRIBUTED_CONTEXT = 8

# Canonical clause names. Used in `signal_log.injected_clauses_json`
# and `dropped_clauses_json`. Filenames stay literal (e.g. "AGENTS.md")
# so an auditor querying signal_log knows exactly which file
# contributed; synthetic blocks (constitution, state of mind, style
# reminder) get UPPER_SNAKE_CASE names.
CLAUSE_KESTREL_CONSTITUTION = "KESTREL_CONSTITUTION"
CLAUSE_STATE_OF_MIND = "STATE_OF_MIND"
CLAUSE_PROMPT_ADAPTATION = "PROMPT_ADAPTATION"
LEGACY_PROMPT_ADAPTATION = "prompt_adaptation"
CLAUSE_STYLE_REMINDER = "STYLE_REMINDER"
CLAUSE_ADDITIONAL_CONTEXT = "ADDITIONAL_CONTEXT"
CLAUSE_SESSION_BRIEFING = "SESSION_BRIEFING"

# Synthetic host-owned audit names can never be filenames or feature clause
# names. Keep the namespace in this pure assembly module so every preflight
# boundary consumes the same source of truth.
SYNTHETIC_HOST_AUDIT_NAMES = frozenset(
    {
        CLAUSE_ADDITIONAL_CONTEXT,
        CLAUSE_KESTREL_CONSTITUTION,
        CLAUSE_PROMPT_ADAPTATION,
        CLAUSE_SESSION_BRIEFING,
        CLAUSE_STATE_OF_MIND,
        CLAUSE_STYLE_REMINDER,
    }
)

# The compatibility renderer and context-plan consumer publish these lowercase
# subsection identities.  They are just as host-owned as the canonical tracked
# names above: a feature using one would either impersonate mandatory content or
# create an indistinguishable duplicate audit row.
LEGACY_MANDATORY_SYSTEM_SUBSECTIONS = frozenset(
    {"constitution", "soul", "bootstrap_agents", "state_of_mind"}
)
LEGACY_HOST_AUDIT_NAMES = frozenset(
    {
        *LEGACY_MANDATORY_SYSTEM_SUBSECTIONS,
        "additional_context",
        LEGACY_PROMPT_ADAPTATION,
        "reflection_guidance",
        "session_briefing",
        "style_reminder",
        "system_prompt_addendum",
    }
)
HOST_OWNED_AUDIT_NAMES = frozenset(
    SYNTHETIC_HOST_AUDIT_NAMES | LEGACY_HOST_AUDIT_NAMES
)

# The Tortoise Doctrine file is a special-cased anchored doctrine
# entry that gets priority 2 (between constitution and AGENTS.md).
# Other anchored files default to priority 3.
TORTOISE_DOCTRINE_FILENAME = "TORTOISE_DOCTRINE.md"
AGENTS_FILENAME = "AGENTS.md"


_JOINER = "\n\n"


def legacy_bootstrap_audit_name(filename: str) -> str | None:
    """Return the compatibility renderer's audit identity for one filename."""

    if filename == "HEARTBEAT.md":
        return None
    if filename == "SOUL.md":
        return "soul"
    return f"bootstrap_{filename.replace('.md', '').lower()}"


class SystemPromptNamespaceError(ValueError):
    """A host-owned prompt source claims another reserved audit identity."""


class MandatorySystemPromptBudgetError(ValueError):
    """The non-droppable prompt floor exceeds an explicit ceiling."""

    def __init__(
        self,
        *,
        actual_bytes: int,
        budget_bytes: Optional[int],
        actual_tokens: Optional[int],
        budget_tokens: Optional[int],
    ) -> None:
        self.actual_bytes = actual_bytes
        self.budget_bytes = budget_bytes
        self.actual_tokens = actual_tokens
        self.budget_tokens = budget_tokens
        overruns = []
        if budget_bytes is not None and actual_bytes > budget_bytes:
            overruns.append(f"byte budget ({actual_bytes} > {budget_bytes})")
        if (
            budget_tokens is not None
            and actual_tokens is not None
            and actual_tokens > budget_tokens
        ):
            overruns.append(f"token budget ({actual_tokens} > {budget_tokens})")
        super().__init__(
            "mandatory system prompt exceeds " + " and ".join(overruns)
        )


def validate_anchored_doctrine_names(names: Iterable[str]) -> tuple[str, ...]:
    """Reject anchors that impersonate any host-owned audit identity."""

    values = tuple(names)
    conflict = next(
        (name for name in values if name in HOST_OWNED_AUDIT_NAMES),
        None,
    )
    if conflict is not None:
        raise SystemPromptNamespaceError(
            f"anchored doctrine name {conflict!r} is a reserved host audit name"
        )
    return values


def _legacy_clause_priority(name: str) -> int:
    if name == LEGACY_PROMPT_ADAPTATION:
        return PRIORITY_STATE_OF_MIND
    if name in {"style_reminder", "additional_context"}:
        return PRIORITY_STYLE_REMINDER
    return PRIORITY_OTHER_BOOTSTRAP


class RenderedAttemptPrompt(NamedTuple):
    prompt: str
    injected_clauses: list[str]
    dropped_clauses: list[str]


@dataclass(frozen=True)
class PromptPreamble:
    """Selected clauses and the framework-owned preamble slot for this turn."""

    clauses: tuple[_Clause, ...]
    index: int
    assembled_length: int
    budget_bytes: Optional[int] = None

    @classmethod
    def from_sections(
        cls, prompt: str, subsections: Sequence[tuple[str, str]],
    ) -> "PromptPreamble":
        index = next(
            (i for i, (name, _) in enumerate(subsections)
             if name in {LEGACY_PROMPT_ADAPTATION, "constitution"}),
            len(subsections),
        )
        clauses = tuple(
            _Clause(
                name, _legacy_clause_priority(name), body,
                mandatory=name in LEGACY_MANDATORY_SYSTEM_SUBSECTIONS
                or name == "system_prompt_addendum",
                emit_index=i,
            )
            for i, (name, body) in enumerate(subsections)
        )
        return cls(clauses, index, len(prompt))

    def append_section(self, name: str, body: str, *, mandatory: bool) -> "PromptPreamble":
        clause = _Clause(
            name, PRIORITY_STYLE_REMINDER, body, mandatory,
            emit_index=self.clauses[-1].emit_index + 1 if self.clauses else 0,
        )
        separator_length = len(_JOINER) if self.assembled_length else 0
        return PromptPreamble(
            (*self.clauses, clause), self.index, self.assembled_length + separator_length + len(body),
            self.budget_bytes,
        )

    def render(
        self, original: str, preamble: Optional[str], *, same_attempt: bool = True,
        budget_tokens: Optional[int] = None,
        count_tokens: Optional[Callable[[str], int]] = None,
        defer_token_refusal: bool = False,
    ) -> RenderedAttemptPrompt:
        clauses = list(self.clauses)
        if not same_attempt:
            name = CLAUSE_PROMPT_ADAPTATION
            emit_index = clauses[self.index].emit_index if self.index < len(clauses) else len(clauses)
            if self.index < len(clauses) and clauses[self.index].name in {
                LEGACY_PROMPT_ADAPTATION, CLAUSE_PROMPT_ADAPTATION,
            }:
                name = clauses.pop(self.index).name
            if preamble and preamble.strip():
                clauses.insert(self.index, _Clause(
                    name, PRIORITY_STATE_OF_MIND, preamble.strip(), emit_index=emit_index,
                ))
        if same_attempt and budget_tokens is None:
            return RenderedAttemptPrompt(original, [clause.name for clause in clauses], [])

        suffix = original[self.assembled_length:]
        kept, dropped = _drop_to_fit(
            clauses, self.budget_bytes - len(suffix.encode("utf-8"))
            if self.budget_bytes is not None else None,
            budget_tokens=budget_tokens,
            defer_token_refusal=defer_token_refusal,
            count_tokens=(lambda prompt: count_tokens(prompt + suffix))
            if count_tokens is not None else None,
        )
        return RenderedAttemptPrompt(
            _JOINER.join(clause.body for clause in kept) + suffix,
            [clause.name for clause in kept],
            [clause.name for clause in dropped],
        )


@dataclass(frozen=True)
class SystemPromptResult:
    """Structured output of priority-aware system-prompt assembly.

    `prompt` is the joined string passed to the LLM. `injected_clauses`
    and `dropped_clauses` are the canonical names (see CLAUSE_* and
    file-basename conventions above) used by the dispatcher to write
    to `signal_log.injected_clauses_json` / `dropped_clauses_json`.

    `injected_clauses` is in legacy emission order (the order the
    clauses appear in `prompt`). `dropped_clauses` starts with contributed
    clauses displaced by same-name per-turn anchors, followed by the order the
    budget-fit loop removed remaining optional clauses. This lets an auditor
    reconstruct authority and what would fit under a larger budget.
    """

    prompt: str
    injected_clauses: List[str]
    dropped_clauses: List[str]
    subsections: List[tuple[str, str]] = field(default_factory=list)
    preamble: Optional[PromptPreamble] = None


@dataclass(frozen=True)
class _Clause:
    """Internal — one section of the assembled system prompt.

    `body` is the FULL fenced block including the `--- BEGIN X ---`
    and `--- END X ---` lines. `priority` decides drop order;
    `emit_index` preserves the legacy emission order so kept clauses
    re-render in the same sequence they were appended.
    """

    name: str
    priority: int
    body: str
    mandatory: bool = False
    emit_index: int = 0


def section_name_for_anchored_file(filename: str) -> str:
    """Derive the fence label for an anchored doctrine file.

    `TORTOISE_DOCTRINE.md` → `TORTOISE DOCTRINE`
    `AGENTS.md` → `AGENTS`

    Underscores become spaces so the fence line reads naturally;
    the .md extension is stripped. Matches the existing
    `--- TORTOISE DOCTRINE ---` convention.
    """
    stem = Path(filename).stem  # strips ".md"
    return stem.replace("_", " ").upper()


def _wrap(label: str, content: str) -> str:
    """Render a `--- LABEL ---\\n<content>\\n--- END LABEL ---` block."""
    return f"--- {label} ---\n{content}\n--- END {label} ---"


def assemble_system_prompt(
    *,
    constitution: str,
    bootstrap_files: "OrderedDict[str, str]",
    anchored_doctrine: Optional["OrderedDict[str, str]"] = None,
    session_briefing: Optional[str] = None,
    prompt_adaptation_preamble: Optional[str] = None,
    state_of_mind_block: Optional[str] = None,
    style_reminder: Optional[str] = None,
    additional_context: Optional[str] = None,
    context_clauses: Iterable[tuple[str, str, int, str]] = (),
    budget_bytes: Optional[int] = None,
    budget_tokens: Optional[int] = None,
    count_tokens: Optional[Callable[[str], int]] = None,
    required_suffix: Optional[str] = None,
) -> SystemPromptResult:
    """Assemble the system prompt with priority-ordered truncation.

    Inputs are pre-rendered strings — the caller (ContextBuilder) is
    responsible for building each block's contents (briefing text,
    state-of-mind body, etc.). This function only handles fence-
    wrapping, priority assignment, and budget enforcement.

    `bootstrap_files` is the full `BootstrapLoader.load()` cache —
    SOUL.md is special-cased; HEARTBEAT.md is skipped (loaded
    separately by the heartbeat runner); any filename also supplied by
    `anchored_doctrine` is skipped so the anchored copy takes precedence.

    `anchored_doctrine` is an OrderedDict of `filename → content` for
    constitutional-injection bundle members. Order is the caller's
    responsibility (typically: TORTOISE_DOCTRINE.md, AGENTS.md, then
    operator-declared additions). All entries get priority
    `PRIORITY_ANCHORED_DOCTRINE` except `TORTOISE_DOCTRINE.md` which
    gets `PRIORITY_TORTOISE_DOCTRINE` per the design's two-tier rule.

    Byte and token budgets are independent optional ceilings. Clauses are
    dropped highest-priority-number first until both supplied ceilings fit.
    ``required_suffix`` participates in both measurements but is returned to
    the caller separately; this lets a non-droppable canary/addendum reserve
    its exact joined cost. Mandatory governance clauses are never droppable.
    """
    clauses: List[_Clause] = []
    emit_counter = 0
    emitted_names: set[str] = set()

    def add(
        name: str,
        priority: int,
        body: str,
        *,
        mandatory: bool = False,
    ) -> None:
        nonlocal emit_counter
        if name in emitted_names:
            raise ValueError(
                f"system prompt clause name {name!r} is not globally unique"
            )
        clauses.append(
            _Clause(
                name=name,
                priority=priority,
                body=body,
                mandatory=mandatory,
                emit_index=emit_counter,
            )
        )
        emitted_names.add(name)
        emit_counter += 1

    # --------------------------------------------------------------
    # Emit clauses in legacy textual order. Priority is independent
    # of emission order; only used for drop decisions.
    # --------------------------------------------------------------

    # Bootstrap files (priorities 4 / 6) — SOUL.md is priority 4 with
    # its identity wrapper; HEARTBEAT.md is loaded by the heartbeat
    # runner separately and must NOT appear here. Any bootstrap file is
    # excluded if anchored_doctrine already supplies the same audit name;
    # the anchored copy has higher authority and priority.
    anchored = anchored_doctrine or OrderedDict()
    validate_anchored_doctrine_names(anchored)

    for filename, content in bootstrap_files.items():
        if filename == "HEARTBEAT.md":
            continue
        if filename in anchored:
            continue
        if filename == "SOUL.md":
            add(
                name="SOUL.md",
                priority=PRIORITY_SOUL,
                body=_wrap("YOUR IDENTITY", content),
                mandatory=True,
            )
        else:
            label = filename.replace(".md", "").upper()
            add(
                name=filename,
                priority=PRIORITY_OTHER_BOOTSTRAP,
                body=_wrap(label, content),
                mandatory=filename == AGENTS_FILENAME,
            )

    # Session briefing (priority 6 — non-critical, droppable before
    # bootstrap files only because it has higher emit_index in the
    # same priority bucket; design doesn't mandate a slot for it).
    if session_briefing:
        add(
            name=CLAUSE_SESSION_BRIEFING,
            priority=PRIORITY_OTHER_BOOTSTRAP,
            body=session_briefing.strip(),
        )

    # Prompt-adaptation preamble (priority 5).
    preamble_position = emit_counter
    if prompt_adaptation_preamble:
        add(
            name=CLAUSE_PROMPT_ADAPTATION,
            priority=PRIORITY_STATE_OF_MIND,
            body=prompt_adaptation_preamble.strip(),
        )

    # Anchored doctrine (priorities 2 / 3) — emitted BEFORE the
    # constitution because conventionally the constitution is the
    # final authoritative voice; doctrine prefaces it. (Priority
    # affects drop order only, not text order.)
    for filename, content in anchored.items():
        priority = (
            PRIORITY_TORTOISE_DOCTRINE
            if filename == TORTOISE_DOCTRINE_FILENAME
            else PRIORITY_ANCHORED_DOCTRINE
        )
        label = section_name_for_anchored_file(filename)
        add(
            name=filename,
            priority=priority,
            body=_wrap(label, content),
            mandatory=filename in {"SOUL.md", AGENTS_FILENAME},
        )

    # Constitution (priority 1 — never droppable).
    add(
        name=CLAUSE_KESTREL_CONSTITUTION,
        priority=PRIORITY_CONSTITUTION,
        body=_wrap("GOVERNING CONSTITUTION", constitution),
        mandatory=True,
    )

    # State of mind (priority 5) — pre-rendered by the caller.
    if state_of_mind_block:
        add(
            name=CLAUSE_STATE_OF_MIND,
            priority=PRIORITY_STATE_OF_MIND,
            body=state_of_mind_block.strip(),
            mandatory=True,
        )

    # Style reminder (priority 7).
    if style_reminder:
        add(
            name=CLAUSE_STYLE_REMINDER,
            priority=PRIORITY_STYLE_REMINDER,
            body=style_reminder.strip(),
        )

    # Additional context (priority 7) — caller-supplied free-form.
    if additional_context:
        add(
            name=CLAUSE_ADDITIONAL_CONTEXT,
            priority=PRIORITY_STYLE_REMINDER,
            body=_wrap("ADDITIONAL CONTEXT", additional_context),
        )

    # Feature context is already rendered and cached by the contribution
    # runtime. Sort by the SDK contract, never entry-point load order. Map the
    # feature's arbitrary integer priorities into a host band strictly below
    # STYLE_REMINDER while preserving their relative drop order.
    ordered_context = sorted(
        context_clauses,
        key=lambda clause: (clause[2], clause[1], clause[0]),
    )
    priority_ranks = {
        priority: rank
        for rank, priority in enumerate(
            sorted({clause[2] for clause in ordered_context})
        )
    }
    shadowed_context_names: List[str] = []
    for _owner, name, priority, body in ordered_context:
        if not body:
            continue
        if name in anchored:
            # Per-turn anchored doctrine has higher authority than lifecycle
            # feature context. Keep the displaced contribution in the drop
            # audit even though the authoritative anchor with the same stable
            # audit name is injected.
            shadowed_context_names.append(name)
            continue
        add(
            name=name,
            priority=PRIORITY_CONTRIBUTED_CONTEXT + priority_ranks[priority],
            body=body,
        )

    # --------------------------------------------------------------
    # Truncation.
    # --------------------------------------------------------------
    kept, dropped_in_drop_order = _drop_to_fit(
        clauses,
        budget_bytes,
        budget_tokens=budget_tokens,
        count_tokens=count_tokens,
        required_suffix=required_suffix,
    )

    # Re-emit kept clauses in original emission order.
    kept_sorted = sorted(kept, key=lambda c: c.emit_index)
    prompt = _JOINER.join(c.body for c in kept_sorted)

    return SystemPromptResult(
        prompt=prompt,
        injected_clauses=[c.name for c in kept_sorted],
        dropped_clauses=shadowed_context_names
        + [c.name for c in dropped_in_drop_order],
        subsections=[(c.name, c.body) for c in kept_sorted],
        preamble=PromptPreamble(
            tuple(kept_sorted),
            sum(c.emit_index < preamble_position for c in kept_sorted),
            len(prompt),
            budget_bytes,
        ),
    )


def _drop_to_fit(
    clauses: List[_Clause],
    budget_bytes: Optional[int],
    *,
    budget_tokens: Optional[int] = None,
    count_tokens: Optional[Callable[[str], int]] = None,
    required_suffix: Optional[str] = None,
    defer_token_refusal: bool = False,
) -> tuple[List[_Clause], List[_Clause]]:
    """Walk clauses by descending priority, dropping until all budgets fit.

    Returns `(kept, dropped)`. `kept` retains original list order;
    `dropped` is in the order they were removed (drop-time order, not
    emission order — useful for forensics).

    A missing byte/token budget disables only that measurement. Mandatory host
    clauses (constitution, identity, operator policy, and state of mind) are
    never dropped even when their combined size alone exceeds budget — the
    design treats governance integrity as the load-bearing invariant; an
    oversized mandatory floor is an operator-config problem, not something the
    assembler should hide. Mandatory status is source metadata on ``_Clause``;
    a contributed clause cannot promote itself by copying a host audit name.
    """
    kept = list(clauses)
    dropped: List[_Clause] = []

    if (budget_tokens is None) is not (count_tokens is None):
        raise ValueError("budget_tokens and count_tokens must be supplied together")
    if budget_bytes is None and budget_tokens is None:
        return kept, dropped

    def joined(items: List[_Clause]) -> str:
        prompt = _JOINER.join(c.body for c in items)
        if required_suffix:
            return f"{prompt}{_JOINER if prompt else ''}{required_suffix}"
        return prompt

    def over_budget(items: List[_Clause]) -> bool:
        rendered = joined(items)
        return bool(
            (
                budget_bytes is not None
                and len(rendered.encode("utf-8")) > budget_bytes
            )
            or (
                budget_tokens is not None
                and count_tokens is not None
                and count_tokens(rendered) > budget_tokens
            )
        )

    while over_budget(kept):
        # Candidates: non-mandatory clauses, sorted
        # so the highest-priority-number-and-latest-emit_index goes
        # first. Same priority → drop later-emitted first.
        droppable = [c for c in kept if not c.mandatory]
        if not droppable:
            # A provider attempt can still shrink the conversation around
            # this mandatory prompt. The caller must recheck the whole payload.
            rendered = joined(kept)
            actual_bytes = len(rendered.encode("utf-8"))
            if defer_token_refusal and (budget_bytes is None or actual_bytes <= budget_bytes):
                break
            actual_tokens = (
                count_tokens(rendered) if count_tokens is not None else None
            )
            raise MandatorySystemPromptBudgetError(
                actual_bytes=actual_bytes,
                budget_bytes=budget_bytes,
                actual_tokens=actual_tokens,
                budget_tokens=budget_tokens,
            )
        droppable.sort(key=lambda c: (-c.priority, -c.emit_index))
        victim = droppable[0]
        kept.remove(victim)
        dropped.append(victim)

    return kept, dropped
