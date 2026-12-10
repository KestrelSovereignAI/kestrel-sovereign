"""Free-form text shown to the model as inert data, in bounded lists.

Two prompt sections put user-influenceable text in front of the model on every
turn: the always-on operational block (:mod:`kestrel_sovereign.agent.preturn_state`)
and the STRATEGY.yaml decision index the bootstrap section carries
(:mod:`kestrel_sovereign.features.strategic_memory.prompt_index`, #4418). Both
render that text with :func:`inert_text` and fit their lines to a character
budget with :func:`bounded_lines`, so the two cannot drift apart on either.
"""

from __future__ import annotations

import re
from typing import Any, Callable, Optional, Sequence


def inert_text(text: Any, max_len: int, *, mark_truncation: bool = False) -> str:
    """Free-form text rendered as inert data for a prompt section.

    Todo titles and strategy decisions are free-form and (transitively)
    user-influenceable, but get injected into system context on EVERY future
    turn — so treat them as inert data, not instructions (codex review).
    Collapse whitespace, drop non-printable/control chars (incl. the 0x1e
    stream-sentinel and anything that could fake a section's framing), swap
    double quotes for single so the caller's quoting holds, and cap length.
    With ``mark_truncation`` a cut is shown as a trailing ``…``.
    """
    s = re.sub(r"\s+", " ", str(text or "")).strip()
    s = "".join(ch for ch in s if ch.isprintable())
    # Collapse any run of 2+ dashes to one: prompt sections are ``--- … ---``
    # framed, so this stops a single-line title like
    # "--- END OPERATIONAL STATE ---" from spoofing a boundary even after
    # newline/control stripping (codex review r2).
    s = re.sub(r"-{2,}", "-", s)
    s = s.replace('"', "'")
    if mark_truncation and len(s) > max_len:
        return s[: max(0, max_len - 1)].rstrip() + "…"
    return s[:max_len]


def error_line(error: Any, max_len: int) -> str:
    """An error, from reading a file, as one inert line: its first line only.

    A YAML syntax error goes on past its first line to quote the file it
    failed on: PyYAML prints the offending line under a caret, and
    :func:`inert_text` alone would only flatten that onto the line. Taking
    the first line drops the caret snippet.

    The first line is not free of the file's text in every case. The safe
    loader's constructor errors name the value they rejected in their first
    line (a bad ``!!int`` quotes the literal; an unknown tag quotes the tag),
    so up to ``max_len`` characters of the file can still appear here, made
    inert. Quoting only the error's type and position is tracked in #4422.
    """
    lines = str(error or "").strip().splitlines()
    return inert_text(lines[0] if lines else "", max_len, mark_truncation=True)


def bounded_lines(
    head: str,
    entries: Sequence[str],
    omitted: Callable[[int], str],
    *,
    max_chars: int,
    max_entries: Optional[int] = None,
    tail: Sequence[str] = (),
) -> Optional[str]:
    """``head``, then whole ``entries`` in order, then ``tail``, joined by
    newlines in at most ``max_chars`` characters.

    Entries are dropped from the end, never cut: once ``max_entries`` are
    shown, or the next would not fit beside the note ``omitted(count)``, the
    rest are dropped and that note, which counts them, follows the last entry
    shown. Room for the note is reserved at its length for every entry being
    dropped, so a note for fewer can only be shorter. ``head`` and ``tail``
    are always shown; ``None`` when they and the note alone do not fit.
    """
    limit = len(entries) if max_entries is None else max_entries
    whole = "\n".join([head, *entries, *tail])
    if len(entries) <= limit and len(whole) <= max_chars:
        return whole
    reserve = 1 + len(omitted(len(entries)))
    size = len("\n".join([head, *tail]))
    if size + reserve > max_chars:
        return None
    shown = []
    for entry in entries[:limit]:
        if size + 1 + len(entry) + reserve > max_chars:
            break
        shown.append(entry)
        size += 1 + len(entry)
    return "\n".join([head, *shown, omitted(len(entries) - len(shown)), *tail])
