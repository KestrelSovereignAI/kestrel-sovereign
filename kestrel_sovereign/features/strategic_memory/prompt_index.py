"""The decision index the system prompt carries in STRATEGY.yaml's place (#4418).

STRATEGY.yaml was a bootstrap file, read whole into the system prompt and cut
to the loader's 20,000-character per-file cap by keeping its first 70% and
last 20%. Its decision log is append-only: by 2026-12-09 Emma's held 386
decisions in 520,339 characters and Meridian's 186 in 401,761, so the prompt
held the oldest few, the newest few, and nothing in between, cut mid-entry
(#4416 A1).

The prompt now carries an index instead: one line per current decision,
newest first, each naming its decision id and an excerpt, within a budget of
its own (``[bootstrap.decision_index]``). The index never cuts a line. It says
how many decisions it left out and how to page through all of them, and that
the superseded ones are left out. STRATEGY.yaml stays canonical (#2851); only
how it reaches the prompt changed.

Every id is the node id :func:`decision_index.strategy_decision_node_id`
gives the entry, the id the decision projection wrote it under. The index is
rendered by the agent's :class:`StrategicMemoryFeature` from the entries it
projected, so ``recall_get(item_id=<id>, node_type="strategy_decision")``
reads the full decision by the id as printed. A superseded decision is left
out because that read withholds it unless asked for retired records.

The bootstrap loader renders the index into its cache when it loads, as it
read the file before, so a decision recorded since appears at the next reload.
The always-on operational block shows the decisions recorded in its window at
every turn start (#3900).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, fields
from typing import Any, Dict, Iterable, Optional

from kestrel_sovereign.agent.prompt_text import bounded_lines, inert_text
from kestrel_sovereign.features.bootstrap.loader import (
    RenderedSection,
    RenderedSectionOverBudget,
)

from .decision_index import strategy_decision_node_id, supersession_of
from .recent_decisions import newest_first

logger = logging.getLogger(__name__)

#: The index's name in the bootstrap order, the prompt and its audit trail.
DECISION_INDEX_SECTION = "STRATEGY_DECISION_INDEX"

#: The registered node type the index's ids are read back as.
_NODE_TYPE = "strategy_decision"

#: The fetch the index names for one decision, as an agent would call it.
FETCH_ONE = f'recall_get(item_id="<decision id>", node_type="{_NODE_TYPE}")'

#: Room ``max_chars`` must leave beside ``excerpt_chars``. It holds the header,
#: the caveat and both notes, so a configured index always has room to say
#: what it left out and how to read it. It does not promise room for a
#: decision line as well: a line carries a decision id, which embeds the
#: agent's DID, and is about 230 characters at a 120-character excerpt.
_OVERHEAD_CHARS = 1000


@dataclass(frozen=True)
class DecisionIndexConfig:
    """``[bootstrap.decision_index]`` in kestrel.toml (#4418).

    ``max_chars`` bounds the whole section and must leave 1,000 beside
    ``excerpt_chars``. The default is about 2,700 tokens (cl100k estimate),
    not the ~1,500 its characters suggest: a decision id is hex and a DID,
    and the ids are over 40% of the section's tokens. The loader's room for the section
    bounds it too: it is never more than ``[bootstrap] max_chars_per_file``
    nor more than the total budget has left. ``excerpt_chars`` bounds each
    decision's excerpt, which ends in ``…`` when cut.
    """

    max_chars: int = 6000
    excerpt_chars: int = 120


def decision_index_config() -> DecisionIndexConfig:
    """Read ``[bootstrap.decision_index]``; ``ValueError`` if invalid.

    An unknown key is refused rather than ignored, so a misspelt
    ``max_char`` does not silently leave the default in force.
    """
    from kestrel_sovereign.config import load_section

    where = "[bootstrap.decision_index]"
    section = load_section("bootstrap")
    if not isinstance(section, dict):
        raise ValueError("[bootstrap] must be a table")
    table = section.get("decision_index", {})
    if not isinstance(table, dict):
        raise ValueError(f"{where} must be a table, got {table!r}")
    known = {f.name for f in fields(DecisionIndexConfig)}
    unknown = sorted(set(table) - known)
    if unknown:
        raise ValueError(
            f"{where} has unknown key(s) {', '.join(unknown)}; "
            f"known: {', '.join(sorted(known))}"
        )
    values: Dict[str, int] = {}
    for key in sorted(known):
        value = table.get(key, getattr(DecisionIndexConfig, key))
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{where} {key} must be a positive integer, got {value!r}")
        values[key] = value
    floor = values["excerpt_chars"] + _OVERHEAD_CHARS
    if values["max_chars"] < floor:
        raise ValueError(
            f"{where} max_chars must be at least excerpt_chars + "
            f"{_OVERHEAD_CHARS} ({floor}), got {values['max_chars']}"
        )
    return DecisionIndexConfig(**values)


def is_superseded(entry: Dict[str, Any]) -> bool:
    """Whether a STRATEGY.yaml entry records what superseded it.

    The same test the recall read makes of the entry's node, whose
    ``superseded_by`` the projection copies from the entry
    (:func:`decision_index.supersession_of`).
    """
    return "superseded_by" in supersession_of(entry)


def render_decision_index(
    entries: Iterable[Any],
    agent_id: str,
    *,
    max_chars: int,
    excerpt_chars: int,
    caveat: Optional[str] = None,
) -> Optional[str]:
    """The decision index of ``entries`` in at most ``max_chars`` characters.

    One line per current decision, newest first: its day, its decision id and
    an excerpt of at most ``excerpt_chars``. Entries sharing an id are one
    decision, shown as the projection shows it, from the later entry. Lines
    are dropped from the oldest end, whole, and a note counts them and says
    how to page through every decision; another counts the superseded ones,
    which are left out. ``caveat`` is a line put under the header.

    ``None`` when there is no decision. Raises
    :class:`RenderedSectionOverBudget` when there is one but the header and
    notes alone do not fit, so the loader reports the index as skipped for
    budget, not as absent.
    """
    from kestrel_sovereign.features.registered_recall import MAX_PAGE_SIZE

    lines = []
    seen = set()
    superseded = 0
    for day, entry in newest_first(entries):
        node_id = strategy_decision_node_id(agent_id, entry)
        if node_id in seen:
            continue
        seen.add(node_id)
        if is_superseded(entry):
            superseded += 1
            continue
        excerpt = inert_text(entry.get("decision"), excerpt_chars, mark_truncation=True)
        when = day.isoformat() if day is not None else "undated"
        lines.append(f'- {when} {node_id} "{excerpt}"')
    if not lines and not superseded:
        return None

    head = (
        f"Decisions recorded in STRATEGY.yaml: {len(lines)} current, newest "
        "first, one line each: date, decision id, excerpt. This is an index: "
        "STRATEGY.yaml is canonical and its text is not in this prompt. Read a "
        f"decision in full with {FETCH_ONE}."
    )
    if caveat:
        head = f"{head}\n{caveat}"

    def omitted(count: int) -> str:
        return (
            f"(+{count} older decision(s) not listed here: this index is at most "
            f'{max_chars} characters. recall(node_type="{_NODE_TYPE}", '
            f"limit={MAX_PAGE_SIZE}) lists every current decision newest first; "
            "pass its next_cursor back as cursor for each further page.)"
        )

    tail = []
    if superseded:
        tail.append(
            f"({superseded} superseded decision(s) not listed; "
            f'recall(node_type="{_NODE_TYPE}", include_retired=True) includes them.)'
        )
    text = bounded_lines(head, lines, omitted, max_chars=max_chars, tail=tail)
    if text is None:
        raise RenderedSectionOverBudget(
            f"{len(lines)} current and {superseded} superseded decision(s) to "
            f"index, but its header and notes alone exceed {max_chars} chars"
        )
    return text


def _active(feature: Any) -> bool:
    return feature is not None and bool(getattr(feature, "enabled", True))


def decision_index_section(agent: Any) -> RenderedSection:
    """STRATEGY.yaml's place in the agent's bootstrap order, as its index.

    Rendered when the loader loads, by the agent's StrategicMemoryFeature from
    the entries it projected. Nothing is rendered while that feature is not
    loaded or is disabled, nor while no SaveFeature serves ``recall_get``: an
    id no tool resolves is not an index.
    """
    from .feature import StrategicMemoryFeature

    def render(max_chars: int) -> Optional[str]:
        strategic = agent.get_feature("StrategicMemoryFeature")
        if not _active(strategic):
            return None
        if not _active(agent.get_feature("SaveFeature")):
            logger.info(
                "%s not rendered: no SaveFeature serves recall_get, so its "
                "decision ids would resolve through no tool",
                DECISION_INDEX_SECTION,
            )
            return None
        return strategic.decision_index(max_chars)

    def source_path() -> Optional[str]:
        strategic = agent.get_feature("StrategicMemoryFeature")
        path = getattr(strategic, "_strategy_path", None)
        return str(path) if path is not None else None

    def source_failed(text: str) -> bool:
        strategic = agent.get_feature("StrategicMemoryFeature")
        return text.startswith("Decision index unavailable:") or bool(
            getattr(strategic, "_strategy_unsaved_changes", False)
        )

    def source_matches_loaded() -> bool:
        strategic = agent.get_feature("StrategicMemoryFeature")
        if not _active(strategic) or not _active(agent.get_feature("SaveFeature")):
            return True
        return (
            isinstance(strategic, StrategicMemoryFeature)
            and strategic.decision_index_source_matches_loaded()
        )

    async def ratification_ready() -> bool:
        policy = getattr(agent, "_restart_feature_policy", None)
        if policy is None:
            return all(_active(agent.get_feature(name)) for name in (
                "StrategicMemoryFeature", "SaveFeature",
            ))
        allowed, disabled = await policy(strict=True)
        for name in ("StrategicMemoryFeature", "SaveFeature"):
            expected = (allowed is None or name in allowed) and name not in disabled
            if _active(agent.get_feature(name)) != expected:
                return False
        return True

    return RenderedSection(
        name=DECISION_INDEX_SECTION,
        source=StrategicMemoryFeature.STRATEGY_FILENAME,
        render=render,
        is_failure=source_failed,
        source_path=source_path,
        source_target=lambda: getattr(
            agent.get_feature("StrategicMemoryFeature"),
            "_strategy_source_target", None,
        ),
        source_matches_loaded=source_matches_loaded,
        ratification_ready=ratification_ready,
    )
