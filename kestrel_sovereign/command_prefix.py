"""The one resolver for ``!command`` prefixes in core.

INTERIM (#4308): ``kestrel_sdk.tools.resolve_command_prefix`` is the home of
this function, but it is unreleased and core's SDK floor (0.55.0) does not
carry it. When the floor is bumped past the release that does, delete this
body and re-export the SDK's function from here.

A command prefix may be several words (``!context stash``), and several
registered prefixes may open the same line. Every surface that maps a line to
the thing registered for it resolves through :func:`resolve_command_prefix`,
so they cannot disagree about which prefix a line belongs to.
"""

from __future__ import annotations

from typing import Iterable, Optional, Tuple, TypeVar

T = TypeVar("T")


def resolve_command_prefix(
    command: str, prefixes: Iterable[Tuple[Optional[str], T]]
) -> Optional[T]:
    """Return the target of the longest prefix whose whole words open ``command``.

    ``prefixes`` is ``(prefix, target)`` pairs, e.g. ``mapping.items()``.

    * **Whole words.** ``!recall`` opens ``!recall types`` but never
      ``!recall-types`` or ``!recalls``. Words are whitespace-separated, the
      way ``AgentTool.parse_command_args`` strips a prefix.
    * **Longest wins.** ``!context stash pop`` reaches ``!context stash``
      rather than ``!context``, whatever order the pairs arrive in.
    * Case and the amount of whitespace between words are ignored.
    * An empty or ``None`` prefix is skipped. When two pairs carry the same
      prefix, the first one wins.

    Returns ``None`` when no prefix opens the command.
    """
    table: dict[tuple[str, ...], T] = {}
    for prefix, target in prefixes:
        words = tuple(prefix.lower().split()) if prefix else ()
        if words:
            table.setdefault(words, target)
    words = tuple(command.lower().split())
    longest = max(map(len, table), default=0)
    for length in range(min(len(words), longest), 0, -1):
        opening = words[:length]
        if opening in table:
            return table[opening]
    return None


__all__ = ["resolve_command_prefix"]
