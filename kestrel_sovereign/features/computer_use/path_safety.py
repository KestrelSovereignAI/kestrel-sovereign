"""Path-safety guards for the computer-use feature.

Built on ``pathlib`` and ``os.path.realpath``. Matching also opens existing
directories (never files) to read the spelling their volume stores.

This module's only job is to canonicalize a candidate path:

- reject ``..`` traversal segments and embedded NULs (always unsafe),
- expand ``~`` and resolve symlinks,
- return the absolute realpath.

Whether the resulting realpath is **allowed** is a policy decision, not a
safety decision — see :mod:`policy`. Conflating the two (the v0 design)
made it impossible for a path "outside the allow-list" to ever reach the
approval queue, because the path-safety guard rejected it first. That
is a real threat-model bug — the realpath is exactly what the human
approver needs to see in the prompt, even (especially) for unusual paths.
"""

from __future__ import annotations

import fnmatch
import os
import sys
import unicodedata
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from glob import escape as escape_glob
from pathlib import Path, PurePosixPath

from kestrel_sovereign.security.path_identity import stored_spelling


class PathSafetyError(Exception):
    """Raised when a candidate path is *intrinsically* unsafe.

    Reserved for unsafe-by-construction inputs: traversal segments and
    embedded NUL bytes. Allow-list / deny-list decisions belong to
    policy, not here.
    """


def assert_no_traversal(candidate: str | os.PathLike) -> None:
    """Reject any path containing ``..`` segments after normalization."""
    text = str(candidate)
    if "\x00" in text:
        raise PathSafetyError(f"path contains NUL byte: {candidate!r}")
    parts = PurePosixPath(text.replace(os.sep, "/")).parts
    if any(p == ".." for p in parts):
        raise PathSafetyError(f"path contains traversal segment: {candidate!r}")


def resolve_realpath(
    candidate: str | os.PathLike, base: str | os.PathLike | None = None
) -> Path:
    """Canonicalize ``candidate`` to an absolute realpath.

    Steps:

    1. :func:`assert_no_traversal` — reject ``..`` segments and NUL bytes.
    2. Expand ``~`` to the user's home directory.
    3. If relative, treat as relative to ``base`` (defaults to the current
       working directory). The codex bridge passes the request's ``cwd``
       here so relative argv tokens resolve the way codex would run them;
       the direct shell path leaves it unset and uses the process cwd.
    4. Walk symlinks with ``os.path.realpath`` so the returned path is
       what would actually be opened.

    The returned path is what the policy layer should match against the
    allow/deny lists, and what the approval payload should display to the
    human. Symlink targets are resolved before the human sees them, so
    a "safe-looking" path inside an allowed root that points to
    ``/etc/passwd`` will appear as ``/etc/passwd`` in the approval prompt.
    """
    assert_no_traversal(candidate)
    cand = Path(candidate).expanduser()
    if not cand.is_absolute():
        cand = (Path(base) if base is not None else Path.cwd()) / cand
    return Path(_best_effort_realpath(cand))


def _best_effort_realpath(path: Path) -> str:
    """Return the realpath even when the leaf doesn't exist yet.

    ``os.path.realpath`` handles non-existent leaves correctly on modern
    Python by walking up to the deepest existing ancestor. We rely on
    that and return the result as a plain string.
    """
    return os.path.realpath(str(path))


@dataclass(frozen=True)
class MatchResult:
    """Outcome of an allow/deny match."""

    allowed: bool
    reason: str  # "deny:<pat>", "allow:<pat>", or "no_match"


def match_allow_list(
    candidate: Path,
    allow: Iterable[str | Path],
    deny: Iterable[str | Path],
    *,
    allow_possible_aliases: bool = False,
) -> MatchResult:
    """Match ``candidate`` against allow + deny lists. Deny wins.

    Patterns may be:
    - absolute paths (must be a prefix of the candidate)
    - tilde-prefixed paths (expanded)
    - glob patterns (``fnmatch`` semantics)

    Entries match files, not spellings. The caller picks the spelling, and a
    case- or normalization-insensitive volume (the macOS and Windows defaults)
    or a firmlink gives one file many. So the candidate, every absolute prefix
    entry and every glob's literal directory prefix are compared in the
    volume's stored spelling (:func:`stored_spelling`), as well as in the
    spelling given.

    Names below the deepest existing directory have no stored spelling. A deny
    entry matches regardless of case and Unicode form, so it covers every
    spelling that may name a file it covers; on a case-sensitive volume it can
    also cover a differently cased sibling, so denials err wide. An allow
    entry matches only as spelled, so an unproven alias falls to approval.
    ``allow_possible_aliases=True`` compares allow entries the deny way, for
    callers asking whether *some* spelling could be allowed.

    Returns :class:`MatchResult`. ``allowed=False`` on no_match — callers
    decide whether to require approval or hard-reject.
    """
    given = str(candidate)
    stored = str(stored_spelling(candidate))
    if _names_a_file_by_inode(given) or _names_a_file_by_inode(stored):
        return MatchResult(False, f"deny:{_VOLFS_ROOT} (names a file by inode)")
    for pat in deny:
        if _matches(given, stored, pat, caseless=True):
            return MatchResult(False, f"deny:{pat}")
    for pat in allow:
        if _matches(given, stored, pat, caseless=allow_possible_aliases):
            return MatchResult(True, f"allow:{pat}")
    return MatchResult(False, "no_match")


def path_pattern_identity(pattern: str | Path) -> tuple[str, str]:
    """Use the same canonical selector identity for enforcement and signing."""
    expanded = os.path.expanduser(str(pattern))
    if any(c in expanded for c in "*?["):
        return "glob", expanded
    resolved = os.path.realpath(expanded) if os.path.exists(expanded) else expanded
    return "prefix", resolved.rstrip("/")


def _matches(given: str, stored: str, pattern: str | Path, *, caseless: bool) -> bool:
    kind, expanded = path_pattern_identity(pattern)
    if kind == "glob":
        if _fnmatch_entry(given, expanded):
            return True
        glob = _stored_glob(expanded)
        if not caseless:
            return _fnmatch_entry(stored, glob)
        return any(_fnmatch_entry(fold(stored), fold(glob)) for fold in _GLOB_FOLDS)
    if given == expanded or given.startswith(expanded + "/"):
        return True
    root_text = expanded or "/"
    if not os.path.isabs(root_text):
        return False  # a relative entry names no location; it stays inert
    root = stored_spelling(root_text).parts
    # A shorter candidate (a parent of the entry) yields a shorter head, which
    # never equals ``root``: a parent is not within its child.
    head = Path(stored).parts[: len(root)]
    if not caseless:
        return head == root
    return [_caseless(part) for part in head] == [_caseless(part) for part in root]


# macOS volfs: ``/.vol/<device>/<inode>`` opens a file by inode number, so no
# name-based entry can tell what it names. Such a path is refused outright.
_VOLFS_ROOT = "/.vol"


def _names_a_file_by_inode(path: str) -> bool:
    parts = Path(path).parts
    return (
        sys.platform == "darwin"
        and len(parts) > 1
        and parts[0] == "/"
        and _caseless(parts[1]) == ".vol"
    )


def _fnmatch_entry(candidate: str, pattern: str) -> bool:
    return fnmatch.fnmatchcase(candidate, pattern) or fnmatch.fnmatchcase(
        candidate, pattern.rstrip("/") + "/*"
    )


def _stored_glob(pattern: str) -> str:
    """Re-spell a glob's literal leading directories as the volume stores them."""
    if not os.path.isabs(pattern):
        return pattern
    parts = Path(pattern).parts
    literal = next(
        (index for index, part in enumerate(parts) if any(c in part for c in "*?[")),
        len(parts),
    )
    if literal <= 1:
        return pattern
    # The stored prefix is a literal location: a ``[``, ``*`` or ``?`` in a
    # symlink target's name must not become a wildcard.
    prefix = escape_glob(str(stored_spelling(Path(*parts[:literal]))))
    respelled = str(Path(prefix, *parts[literal:]))
    return respelled + "/" if pattern.endswith("/") else respelled


def _caseless(text: str) -> str:
    """Unicode caseless form: equal for every case and normalization alias."""
    return unicodedata.normalize("NFD", unicodedata.normalize("NFD", text).casefold())


def _glob_fold(normal_form: str, case: Callable[[str], str]) -> Callable[[str], str]:
    def fold(text: str) -> str:
        return unicodedata.normalize(
            normal_form, case(unicodedata.normalize(normal_form, text))
        )

    return fold


# A glob's ``?`` and ``[...]`` count code points, and NFD, NFC and case
# folding (``ß`` -> ``ss``) change the count. Each fold is applied to both
# the path and the pattern; a deny matches if any one of them does.
_GLOB_FOLDS: tuple[Callable[[str], str], ...] = tuple(
    _glob_fold(normal_form, case)
    for normal_form in ("NFC", "NFD")
    for case in (str, str.lower, str.casefold)
)
