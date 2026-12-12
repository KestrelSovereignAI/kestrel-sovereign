"""
Bootstrap file loader for Kestrel agents.

Scans configured directories for known bootstrap filenames (SOUL.md, AGENTS.md,
MEMORY.md, etc.) and loads them into an ordered dict for injection into the
agent's system prompt.

Features:
- Per-file size limits (default 10KB, configurable)
- Total content budget (default 50KB)
- Priority ordering: agent-specific > project-level > global
- Head+tail truncation to preserve context at both ends
- Hot-reload support via reload()
- Database-backed custom file configuration
- Rendered sections: text derived from a file rather than the file itself
  (the STRATEGY.yaml decision index, #4418)
"""

import logging
from os.path import realpath
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from stat import S_ISLNK
from typing import Any, Awaitable, Callable, Dict, Iterable, List, Optional, Sequence

from kestrel_sovereign.bootstrap.soul_durability import SOUL_FILENAME
from kestrel_sovereign.execution_custody import is_execution_control_error
from kestrel_sovereign.source_identity import read_file_identity, verified_source_target

logger = logging.getLogger(__name__)

# Default bootstrap files loaded in this order (all optional).
# SOUL.md gets special treatment in the system prompt wrapper.
DEFAULT_BOOTSTRAP_FILES = [
    "AGENTS.md",
    SOUL_FILENAME,
    "TOOLS.md",
    "IDENTITY.md",
    "USER.md",
    "HEARTBEAT.md",
    "BOOTSTRAP.md",
    "MEMORY.md",
    "CAPABILITIES.md",
    "GOALS.md",
]

#: Files whose own text never enters the prompt, whatever names them: the
#: default order, a caller's ``file_order``, :meth:`BootstrapLoader.add_file`
#: or a ``bootstrap_config`` row. STRATEGY.yaml was a default bootstrap file
#: until #4418. Its decision log grew past 500,000 characters, and the
#: per-file cap kept the oldest 70% and newest 20% of 20,000 of them, cut
#: mid-entry. It reaches the prompt only as the decision index a
#: :class:`RenderedSection` renders from it; the file stays canonical.
INDEX_ONLY_FILES = frozenset({"STRATEGY.yaml"})

_INDEX_ONLY_FOLDED = frozenset(name.casefold() for name in INDEX_ONLY_FILES)


def names_index_only_file(filename: str) -> bool:
    """Whether ``filename`` names a file of :data:`INDEX_ONLY_FILES`: in any
    case, and behind any directory part. An agent's data volume may be case
    insensitive, where ``strategy.yaml`` and ``./STRATEGY.yaml`` both open
    STRATEGY.yaml. A name can still reach the file as a link, which
    :meth:`BootstrapLoader.is_index_only` also catches."""
    return Path(filename).name.casefold() in _INDEX_ONLY_FOLDED


class IndexOnlyFileError(ValueError):
    """A bootstrap file was named that is never loaded as its own text."""

    def __init__(self, filename: str) -> None:
        self.filename = filename
        super().__init__(
            f"{filename} is never loaded into the prompt as its own text: it "
            "reaches the prompt only as the index rendered from it (#4418)"
        )


@dataclass(frozen=True)
class _SourceInspection:
    """The selected path and the first unusable SOUL seed passed on the way."""

    path: Optional[Path] = None
    error: Optional[OSError] = None


class RenderedSectionOverBudget(Exception):
    """A rendered section has something to show, but even its smallest whole
    form is longer than the room it was offered."""


@dataclass(frozen=True)
class RenderedSection:
    """A bootstrap section rendered from a file instead of read from one.

    ``name`` is its place in the file order and its name in the prompt and
    its audit trail. ``render(max_chars)`` returns the whole section in at
    most ``max_chars`` characters, returns ``None`` when there is nothing to
    show, and raises :class:`RenderedSectionOverBudget` when there is
    something to show that does not fit. The loader never cuts a rendered
    section, so a renderer owns its own budget and says itself what it left
    out; and it reports a section the budget or a failed render left out as
    skipped, never as absent. ``source`` is the file it is rendered from,
    reported as its path. ``source_matches_loaded`` lets ratification confirm
    a renderer's source is still the version held by the running feature.
    ``ratification_ready`` rejects a configured renderer whose current
    runtime state cannot establish the state a fresh process would render.
    """

    name: str
    source: str
    render: Callable[[int], Optional[str]]
    is_failure: Optional[Callable[[str], bool]] = None
    source_path: Optional[Callable[[], Optional[str]]] = None
    source_target: Optional[Callable[[], Optional[str]]] = None
    source_matches_loaded: Optional[Callable[[], bool]] = None
    ratification_ready: Optional[Callable[[], Awaitable[bool]]] = None

DEFAULT_MAX_BYTES_PER_FILE = 10_240      # 10 KB
DEFAULT_MAX_TOTAL_BYTES = 51_200         # 50 KB
DEFAULT_MAX_CHARS_PER_FILE = 20_000      # Backward compat with context_builder
DEFAULT_MAX_TOTAL_CHARS = 150_000        # Backward compat with context_builder


def configured_bootstrap_budgets(*, strict: bool = False) -> tuple[int, int]:
    """Read the character limits that a new ContextBuilder will use."""
    max_per_file = DEFAULT_MAX_CHARS_PER_FILE
    max_total = DEFAULT_MAX_TOTAL_CHARS
    from kestrel_sovereign.config import load_section

    if strict:
        config = load_section("bootstrap", strict=True)
    else:
        try:
            config = load_section("bootstrap")
        except (OSError, ValueError, TypeError):
            config = {}  # Preserve ContextBuilder's boot-time default policy.
        if not isinstance(config, dict):
            config = {}  # A malformed section must not prevent startup.
    if config:
        max_per_file = config.get("max_chars_per_file", max_per_file)
        max_total = config.get("max_total_chars", max_total)
    if strict and (
        type(max_per_file) is not int or max_per_file <= 0
        or type(max_total) is not int or max_total <= 0
    ):
        raise ValueError("Bootstrap character limits must be positive integers")
    return max_per_file, max_total

# Minimum remaining budget to bother truncating into (otherwise skip the file)
_MIN_USEFUL_CHARS = 100

# Why a rendered section was left out, as list_files reports it:
# "skipped (budget)" / "skipped (render failed)".
_SKIPPED_BUDGET = "budget"
_SKIPPED_RENDER_FAILED = "render failed"


def truncate_content(content: str, max_chars: int) -> str:
    """Truncate content keeping head (70%) and tail (20%) with a marker.

    This preserves context at both ends of the file, which is important
    because bootstrap files often have structure at the top (headers,
    identity) and actionable items at the bottom (rules, reminders).

    Args:
        content: The raw file content.
        max_chars: Maximum characters to keep.

    Returns:
        The original content if under limit, otherwise a truncated version
        with a ``[...truncated...]`` marker.
    """
    if len(content) <= max_chars:
        return content
    head_chars = int(max_chars * 0.7)
    tail_chars = int(max_chars * 0.2)
    head = content[:head_chars]
    tail = content[-tail_chars:] if tail_chars > 0 else ""
    return f"{head}\n[...truncated...]\n{tail}"


class BootstrapLoader:
    """Loads and caches bootstrap files for an agent.

    The loader scans one or more directories for recognised filenames,
    reads them subject to per-file and total size budgets, and caches
    the results.  The cache is invalidated explicitly via ``reload()``.

    The file list can be extended at runtime via ``add_file()`` and
    ``remove_file()``.  These changes are ephemeral unless persisted
    to the ``bootstrap_config`` database table by the caller.

    Args:
        agent_data_path: Primary directory to scan for bootstrap files.
            Typically ``agent_data/<agent_id>/``.
        extra_paths: Additional directories to scan, in decreasing
            priority order.  Files found in earlier paths shadow later
            ones with the same filename.
        max_chars_per_file: Per-file character limit before truncation.
        max_total_chars: Total character budget across all loaded files.
        file_order: Ordered list of filenames to look for.  Defaults
            to ``DEFAULT_BOOTSTRAP_FILES``.
        db: Optional async database handle.  If provided, the loader
            will read/write the ``bootstrap_config`` table.
        agent_id: Agent DID, required when *db* is provided.
        audit_name_validator: Optional pre-mutation validator for the complete
            prospective file-name order.
        rendered_sections: Sections rendered rather than read. Each is placed
            after the files of ``file_order`` unless that already names it,
            and so before any file a ``bootstrap_config`` row adds.
    """

    def __init__(
        self,
        agent_data_path: Optional[str] = None,
        extra_paths: Optional[List[str]] = None,
        max_chars_per_file: int = DEFAULT_MAX_CHARS_PER_FILE,
        max_total_chars: int = DEFAULT_MAX_TOTAL_CHARS,
        file_order: Optional[List[str]] = None,
        db=None,
        agent_id: Optional[str] = None,
        audit_name_validator: Optional[Callable[[Iterable[str]], object]] = None,
        rendered_sections: Sequence[RenderedSection] = (),
        budget_resolver: Optional[Callable[[], tuple[int, int]]] = None,
        strict_source_lookup: bool = False,
    ):
        self._agent_data_path = Path(agent_data_path) if agent_data_path else None
        self._extra_paths: List[Path] = [
            Path(p) for p in (extra_paths or [])
        ]
        self._max_chars_per_file = max_chars_per_file
        self._max_total_chars = max_total_chars
        self._budget_resolver = budget_resolver
        self._strict_source_lookup = strict_source_lookup
        self._sections: Dict[str, RenderedSection] = {}
        for section in rendered_sections:
            if section.name in self._sections or section.name in INDEX_ONLY_FILES:
                raise ValueError(f"rendered section name {section.name!r} is taken")
            self._sections[section.name] = section
        self._rejected_names: set[str] = set()
        order = list(file_order or DEFAULT_BOOTSTRAP_FILES)
        order.extend(name for name in self._sections if name not in order)
        self._initial_file_order = list(order)
        self._declared_file_order = list(order)
        self._file_order: List[str] = [
            filename for filename in order
            if self._admissible(filename, "the file order", existing=True)
        ]
        self._db = db
        self._agent_id = agent_id
        self._db_config_loaded = not (db is not None and agent_id is not None)
        self._audit_name_validator = audit_name_validator

        # Cached content: filename -> content (ordered)
        self._cache: OrderedDict[str, str] = OrderedDict()
        # Track resolved paths for reporting
        self._resolved_paths: Dict[str, str] = {}
        self._resolved_targets: Dict[str, str] = {}
        # Track files that were included in the prompt only partially.
        # Value is the number of source characters omitted after all
        # per-file and total-budget truncation has been applied.
        self._truncated_chars: Dict[str, int] = {}
        self._source_chars: Dict[str, int] = {}
        # Rendered sections left out, by reason (the budget or a failed
        # render), which list_files reports as skipped, not as missing.
        self._sections_skipped: Dict[str, str] = {}
        # A rendered section may intentionally return no content when its
        # supplying feature is disabled. Keep that distinct from a failed
        # render or an unreadable file for doctrine ratification.
        self._intentional_omissions: set[str] = set()
        self._render_failures: set[str] = set()
        self._load_failures: set[str] = set()
        # Files left unread because they are an index-only file under
        # another name (a link made after the name was admitted).
        self._refused: set = set()
        self._loaded = False

    def is_index_only(self, filename: str, *, require_access: bool = True) -> bool:
        """Whether ``filename`` names, or opens, a file of
        :data:`INDEX_ONLY_FILES`: by its name in any case, or as the same
        file under another name (a link) in the search paths."""
        if names_index_only_file(filename):
            return True
        # Registration needs an inspectable source even when there is no
        # index-only file to compare against.
        source = self._inspect_source(filename)
        if require_access and source.error is not None:
            raise source.error
        return source.path is not None and self._is_index_only_path(source.path)

    def _is_index_only_path(self, path: Path) -> bool:
        """Whether ``path`` is the same file as a file of
        :data:`INDEX_ONLY_FILES` in any search path."""
        for directory in self._search_paths():
            for name in INDEX_ONLY_FILES:
                original = directory / name
                if original.exists() and path.samefile(original):
                    return True
        return False

    def _admissible(self, filename: str, named_by: str, *, existing: bool = False) -> bool:
        """Whether ``filename`` may enter the file order.

        The gate every way into the order passes: a file of
        :data:`INDEX_ONLY_FILES` never does, under any name. Loading checks
        each file's identity again before reading it, for a link made after
        the name was admitted.
        """
        try:
            index_only = self.is_index_only(filename, require_access=not existing)
        except OSError as exc:
            if filename != SOUL_FILENAME or not existing:
                raise
            # Seed lookup errors are carried by the inspection. An error here
            # means the selected file's index-only identity could not be checked.
            self._rejected_names.add(filename)
            logger.warning("Bootstrap: cannot check %s for an index-only alias: %s", filename, exc)
            return False
        if index_only:
            self._rejected_names.add(filename)
            logger.warning(
                "Bootstrap: %s names %s, which is never loaded as its own "
                "text; it reaches the prompt only as its index (#4418)",
                named_by,
                filename,
            )
            return False
        return True

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def load(self) -> OrderedDict[str, str]:
        """Load (or return cached) bootstrap files.

        Returns:
            Ordered dict mapping filename to content string.
        """
        if not self._loaded:
            self._do_load()
        return self._cache

    def reload(self) -> OrderedDict[str, str]:
        """Force re-read of all bootstrap files from disk.

        Returns:
            Ordered dict mapping filename to content string.
        """
        self._loaded = False
        self._cache.clear()
        self._resolved_paths.clear()
        self._resolved_targets.clear()
        self._truncated_chars.clear()
        self._source_chars.clear()
        self._sections_skipped.clear()
        self._intentional_omissions.clear()
        self._render_failures.clear()
        self._refused.clear()
        return self.load()

    def get_bootstrap_content(self) -> Dict[str, str]:
        """Return a plain dict of filename -> content.

        Convenience wrapper around :meth:`load`.
        """
        return dict(self.load())

    def get_file(self, filename: str) -> Optional[str]:
        """Get the content of a specific bootstrap file, or None."""
        return self.load().get(filename)

    def set_effective_file(
        self, filename: str, content: Optional[str], *, source: Optional[str] = None,
    ) -> None:
        """Replace a loaded value with an authoritative runtime resource."""
        cache = self.load()
        if content is None:
            cache.pop(filename, None)
            self._resolved_paths.pop(filename, None)
            self._resolved_targets.pop(filename, None)
        else:
            cache[filename] = content
            self._resolved_paths[filename] = source or f"in-memory:{filename}"
            self._resolved_targets[filename] = source or f"in-memory:{filename}"
            if source is not None and filename not in self._refused:
                self._load_failures.discard(filename)

    def list_files(self) -> List[Dict[str, Any]]:
        """List all loaded bootstrap files with metadata.

        Returns:
            List of dicts with keys: name, path, chars, status.
        """
        self.load()  # Ensure loaded
        result = []

        # Show all configured files, whether loaded or not
        for filename in self._file_order:
            path = self._resolved_paths.get(filename)
            content = self._cache.get(filename)
            section = self._sections.get(filename)
            if content is not None:
                entry = {
                    "name": filename,
                    "path": path or "unknown",
                    "chars": len(content),
                    "status": (
                        "partial"
                        if filename in self._truncated_chars
                        else "loaded"
                    ),
                }
                if section is not None:
                    entry["rendered_from"] = section.source
                if filename in self._truncated_chars:
                    entry["truncated_chars"] = self._truncated_chars[filename]
                    entry["original_chars"] = self._source_chars.get(filename, len(content))
                result.append(entry)
            elif section is not None:
                # Rendered, not read: nothing to show is "not found"; a
                # section the budget or a failed render left out is
                # "skipped (...)", which bootstrap_reload reports as dropped.
                found_path = self._inspect_source(section.source).path
                skipped = self._sections_skipped.get(filename)
                result.append({
                    "name": filename,
                    "path": str(found_path) if found_path else "not found",
                    "chars": 0,
                    "status": f"skipped ({skipped})" if skipped else "not found",
                    "rendered_from": section.source,
                })
            else:
                # Try to find the file path even if not loaded
                found_path = self._inspect_source(filename).path
                if filename in self._refused:
                    status = "refused (index-only file)"
                elif found_path:
                    status = "skipped (budget)"
                else:
                    status = "not found"
                result.append({
                    "name": filename,
                    "path": str(found_path) if found_path else "not found",
                    "chars": 0,
                    "status": status,
                })

        return result

    def add_file(self, filename: str, path: Optional[str] = None) -> bool:
        """Add a new bootstrap file to the loading order.

        If *path* is provided, it is used directly instead of scanning
        directories.  The file is appended at the end of the load order.

        Args:
            filename: Name of the file (e.g. ``"NOTES.md"``).
            path: Optional absolute path to the file.

        Returns:
            True if the file was added (not already present).

        Raises:
            IndexOnlyFileError: ``filename`` is one of :data:`INDEX_ONLY_FILES`.
        """
        if filename in self._file_order:
            return False
        if not self._admissible(filename, "add_file"):
            if filename not in self._declared_file_order:
                self._rejected_names.discard(filename)
            raise IndexOnlyFileError(filename)
        if self._audit_name_validator is not None:
            self._audit_name_validator((*self._file_order, filename))
        self._file_order.append(filename)
        if filename in self._declared_file_order:
            self._declared_file_order.remove(filename)
        self._declared_file_order.append(filename)
        self._rejected_names.discard(filename)
        # Force reload to pick up the new file
        self._loaded = False
        return True

    def remove_file(self, filename: str) -> bool:
        """Remove a bootstrap file from the loading order.

        Args:
            filename: Name of the file to remove.

        Returns:
            True if the file was present and removed.
        """
        if filename not in self._file_order:
            if filename in self._rejected_names:
                self._rejected_names.remove(filename)
                if filename in self._declared_file_order:
                    self._declared_file_order.remove(filename)
                return True
            return False
        self._file_order.remove(filename)
        self._declared_file_order.remove(filename)
        self._cache.pop(filename, None)
        self._resolved_paths.pop(filename, None)
        self._resolved_targets.pop(filename, None)
        self._truncated_chars.pop(filename, None)
        self._source_chars.pop(filename, None)
        self._sections_skipped.pop(filename, None)
        self._refused.discard(filename)
        return True

    @property
    def total_chars(self) -> int:
        """Total characters across all loaded bootstrap files."""
        return sum(len(c) for c in self._cache.values())

    @property
    def file_count(self) -> int:
        """Number of loaded bootstrap files."""
        return len(self._cache)

    @property
    def file_order(self) -> List[str]:
        """Current file loading order."""
        return list(self._file_order)

    @property
    def intentional_omissions(self) -> set[str]:
        """Rendered sections that deliberately returned no content on load."""
        self.load()
        return set(self._intentional_omissions)

    @property
    def rejected_names(self) -> set[str]:
        """Configured names refused before they could enter file_order."""
        return set(self._rejected_names)

    @property
    def db_config_loaded(self) -> bool:
        """Whether the configured bootstrap-file query completed successfully."""
        return self._db_config_loaded

    async def loaded_from_durable_config(self) -> Optional["BootstrapLoader"]:
        """Rebuild and load the bootstrap context a new process would see."""
        if self._budget_resolver is configured_bootstrap_budgets:
            max_per_file, max_total = configured_bootstrap_budgets(strict=True)
        elif self._budget_resolver is not None:
            max_per_file, max_total = self._budget_resolver()
        else:
            max_per_file, max_total = self._max_chars_per_file, self._max_total_chars
        restarted = BootstrapLoader(
            agent_data_path=str(self._agent_data_path) if self._agent_data_path else None,
            extra_paths=[str(path) for path in self._extra_paths],
            max_chars_per_file=max_per_file,
            max_total_chars=max_total,
            file_order=self._initial_file_order,
            db=self._db,
            agent_id=self._agent_id,
            audit_name_validator=self._audit_name_validator,
            rendered_sections=tuple(self._sections.values()),
            budget_resolver=self._budget_resolver,
            strict_source_lookup=True,
        )
        await restarted.load_db_config()
        if not restarted.db_config_loaded:
            return None
        restarted.load()
        return restarted

    @property
    def render_failures(self) -> set[str]:
        """Rendered sections whose diagnostic text reports a failed source."""
        self.load()
        return set(self._render_failures)

    @property
    def load_failures(self) -> set[str]:
        """Configured files present but omitted after a load failure."""
        self.load()
        return set(self._load_failures)

    # ------------------------------------------------------------------
    # Database persistence (bootstrap_config table)
    # ------------------------------------------------------------------

    async def load_db_config(self) -> None:
        """Load additional file configuration from the bootstrap_config table.

        Merges database-stored entries into the file order.  Files marked
        as ``enabled=0`` are removed from the order.
        """
        if not self._db or not self._agent_id:
            return

        from kestrel_sovereign.features.contribution_runtime import (
            FeatureContributionRuntimeError,
        )

        self._db_config_loaded = False
        try:
            rows = await self._db.fetchall(
                """
                SELECT file_name, file_path, enabled, priority
                FROM bootstrap_config
                WHERE agent_id = ?
                ORDER BY priority ASC
                """,
                (self._agent_id,),
            )
            if not rows:
                self._db_config_loaded = True
                return

            original_order = list(self._file_order)
            original_declared_order = list(self._declared_file_order)
            original_rejected = set(self._rejected_names)
            for row in rows:
                file_name = row[0]
                enabled = row[2]

                if not enabled:
                    # Disabled in DB -- remove from order if present
                    if file_name in self._file_order:
                        self._file_order.remove(file_name)
                    if file_name in self._declared_file_order:
                        self._declared_file_order.remove(file_name)
                    self._rejected_names.discard(file_name)
                    continue

                # Add to order if not already present
                if file_name not in self._declared_file_order:
                    self._declared_file_order.append(file_name)
                if file_name not in self._file_order and self._admissible(
                    file_name, f"a bootstrap_config row of {self._agent_id}", existing=True,
                ):
                    self._insert_in_declared_order(file_name, validate_audit=False)

            # Rows are ordered by priority, but a disabling row may follow an
            # enabling row. Validate the resulting configuration once, after
            # every row has had its effect.
            if self._audit_name_validator is not None:
                try:
                    self._audit_name_validator(tuple(self._file_order))
                except (FeatureContributionRuntimeError, ValueError):
                    self._file_order = original_order
                    self._declared_file_order = original_declared_order
                    self._rejected_names = original_rejected
                    raise

            # Invalidate cache so next load() picks up changes
            self._loaded = False
            self._db_config_loaded = True

        except (FeatureContributionRuntimeError, ValueError):
            raise
        except Exception as e:
            if is_execution_control_error(e):
                raise
            logger.debug(f"bootstrap_config table not available: {e}")

    async def save_db_entry(
        self,
        file_name: str,
        file_path: str = "",
        enabled: bool = True,
        priority: int = 100,
        max_size_bytes: int = DEFAULT_MAX_BYTES_PER_FILE,
    ) -> None:
        """Persist a bootstrap file configuration entry to the database.

        Args:
            file_name: The bootstrap filename.
            file_path: Optional explicit path override.
            enabled: Whether the file should be loaded.
            priority: Sort priority (lower = earlier).
            max_size_bytes: Per-file size limit.
        """
        if not self._db or not self._agent_id:
            return

        import uuid
        from datetime import datetime, timezone

        now = datetime.now(timezone.utc)
        row_id = str(uuid.uuid4())

        await self._db.execute(
            """
            INSERT OR REPLACE INTO bootstrap_config
                (id, agent_id, file_name, file_path, enabled, priority, max_size_bytes, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (row_id, self._agent_id, file_name, file_path, int(enabled), priority, max_size_bytes, now),
        )

    async def delete_db_entry(self, file_name: str) -> None:
        """Remove a bootstrap file configuration entry from the database."""
        if not self._db or not self._agent_id:
            return

        await self._db.execute(
            "DELETE FROM bootstrap_config WHERE agent_id = ? AND file_name = ?",
            (self._agent_id, file_name),
        )

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _insert_in_declared_order(self, filename: str, *, validate_audit: bool = True) -> bool:
        """Admit a repaired/configured name without changing prompt order."""
        from kestrel_sovereign.features.contribution_runtime import (
            FeatureContributionRuntimeError,
        )

        positions = {
            name: index for index, name in enumerate(self._declared_file_order)
        }
        position = positions.get(filename, len(positions))
        insert_at = next(
            (
                index for index, existing in enumerate(self._file_order)
                if positions.get(existing, len(positions)) > position
            ),
            len(self._file_order),
        )
        prospective = list(self._file_order)
        prospective.insert(insert_at, filename)
        if validate_audit and self._audit_name_validator is not None:
            try:
                self._audit_name_validator(tuple(prospective))
            except (FeatureContributionRuntimeError, ValueError) as exc:
                self._rejected_names.add(filename)
                logger.warning(
                    "Bootstrap: repaired file %s still conflicts with an audit name: %s",
                    filename, exc,
                )
                return False
        self._file_order = prospective
        self._rejected_names.discard(filename)
        return True

    def _do_load(self) -> None:
        """Scan directories and load bootstrap files into cache."""
        declared_positions = {
            name: index for index, name in enumerate(self._declared_file_order)
        }
        for filename in sorted(
            self._rejected_names,
            key=lambda name: declared_positions.get(name, len(declared_positions)),
        ):
            if self._admissible(filename, "reload", existing=True):
                self._insert_in_declared_order(filename)
        self._cache.clear()
        self._resolved_paths.clear()
        self._resolved_targets.clear()
        self._truncated_chars.clear()
        self._source_chars.clear()
        self._sections_skipped.clear()
        self._intentional_omissions.clear()
        self._render_failures.clear()
        self._load_failures.clear()
        self._refused.clear()

        if not self._agent_data_path and not self._extra_paths:
            self._loaded = True
            return

        total_chars = 0
        missing: List[str] = []

        # A budget break before SOUL must not turn a failed inspection into
        # an optional absence. Only a successful read or canonical SOUL can
        # supersede the failed seed.
        soul = _SourceInspection()
        if SOUL_FILENAME in self._file_order and SOUL_FILENAME not in self._sections:
            soul = self._inspect_source(SOUL_FILENAME)
            if soul.error is not None:
                self._load_failures.add(SOUL_FILENAME)

        for filename in self._file_order:
            section = self._sections.get(filename)
            if section is not None:
                room = min(
                    self._max_chars_per_file, self._max_total_chars - total_chars
                )
                if room <= _MIN_USEFUL_CHARS:
                    self._sections_skipped[filename] = _SKIPPED_BUDGET
                    logger.warning(
                        f"Bootstrap budget exhausted, skipping {filename}"
                    )
                    break
                try:
                    content = section.render(room)
                except RenderedSectionOverBudget as e:
                    self._sections_skipped[filename] = _SKIPPED_BUDGET
                    logger.warning(
                        f"Bootstrap section {filename} does not fit the "
                        f"{room} chars left for it, skipping it: {e}"
                    )
                    continue
                except Exception as e:
                    # As a file that fails to read is left out below: one
                    # section must not take the whole prompt down. A renderer
                    # handles what it expects, so this is a defect: loudly.
                    if is_execution_control_error(e):
                        raise
                    self._sections_skipped[filename] = _SKIPPED_RENDER_FAILED
                    self._load_failures.add(filename)
                    logger.error(
                        f"Failed to render bootstrap section {filename}: {e}",
                        exc_info=True,
                    )
                    continue
                if content is None or not content.strip():
                    self._intentional_omissions.add(filename)
                    missing.append(filename)
                    continue
                if section.is_failure is not None and section.is_failure(content):
                    self._render_failures.add(filename)
                if len(content) > room:
                    # Never cut: a rendered section states its own omissions,
                    # and a cut would drop that statement or split an entry.
                    # A renderer that overruns its room is a defect: loudly.
                    self._sections_skipped[filename] = _SKIPPED_BUDGET
                    logger.error(
                        f"Bootstrap section {filename} rendered {len(content)} "
                        f"chars into {room}; leaving it out rather than "
                        "cutting it"
                    )
                    continue
                source_path = (
                    section.source_path()
                    if section.source_path is not None
                    else self._inspect_source(section.source).path
                )
                self._cache[filename] = content
                self._resolved_paths[filename] = (
                    str(source_path) if source_path else section.source
                )
                captured_target = (
                    section.source_target()
                    if section.source_target is not None
                    else (realpath(source_path) if source_path else section.source)
                )
                self._resolved_targets[filename] = captured_target or f"unknown:{section.source}"
                self._source_chars[filename] = len(content)
                total_chars += len(content)
                logger.info(
                    f"Rendered bootstrap section: {filename} ({len(content)} chars)"
                )
                continue

            source = soul if filename == SOUL_FILENAME else self._inspect_source(filename)
            filepath = source.path
            if filepath is None:
                if source.error is not None:
                    logger.warning("Failed to inspect bootstrap file %s: %s", filename, source.error)
                    continue
                # All entries in DEFAULT_BOOTSTRAP_FILES are explicitly
                # optional (see the module docstring). A fresh agent has
                # none of them, so logging a WARNING per missing file
                # produces a wall of red on first-run — #659. Emit at
                # DEBUG here; the per-load summary below reports the
                # aggregate count at INFO so ops still sees what was
                # found vs. missing without the noise.
                missing.append(filename)
                logger.debug(
                    f"Bootstrap file '{filename}' not found in any search path "
                    "(optional — agent will start without this context)"
                )
                continue

            try:
                # Checked again here, as the file is opened: a link to an
                # index-only file made after its name was admitted is still
                # that file (#4418).
                if self._is_index_only_path(filepath):
                    self._refused.add(filename)
                    self._load_failures.add(filename)
                    logger.warning(
                        "Bootstrap: %s is the same file as an index-only "
                        "file (%s); its own text is never loaded (#4418)",
                        filename,
                        ", ".join(sorted(INDEX_ONLY_FILES)),
                    )
                    continue
                raw, opened_identity = read_file_identity(filepath)
                source_target = verified_source_target(filepath, opened_identity)
                if source_target is None:
                    raise OSError(
                        f"Bootstrap source changed while reading: {filepath}"
                    )
                # Path.read_text used universal newlines. Preserve those
                # exact prompt bytes and budgets when moving to descriptor reads.
                raw_content = raw.decode("utf-8").replace("\r\n", "\n").replace("\r", "\n")
                if source.error is not None:
                    self._load_failures.discard(filename)
                source_chars = len(raw_content)
                content = raw_content
                if not content.strip():
                    continue

                # Per-file truncation
                if len(content) > self._max_chars_per_file:
                    content = truncate_content(content, self._max_chars_per_file)

                # Total budget check
                if total_chars + len(content) > self._max_total_chars:
                    remaining = self._max_total_chars - total_chars
                    if remaining > _MIN_USEFUL_CHARS:
                        content = truncate_content(content, remaining)
                    else:
                        logger.warning(
                            f"Bootstrap budget exhausted, skipping {filename}"
                        )
                        break

                self._cache[filename] = content
                self._resolved_paths[filename] = str(filepath)
                self._resolved_targets[filename] = source_target
                self._source_chars[filename] = source_chars
                truncated_chars = max(source_chars - len(content), 0)
                if truncated_chars > 0:
                    self._truncated_chars[filename] = truncated_chars
                total_chars += len(content)
                logger.info(
                    f"Loaded bootstrap file: {filename} ({len(content)} chars)"
                )
            except Exception as e:
                self._load_failures.add(filename)
                logger.warning(f"Failed to load bootstrap file {filename}: {e}")

        # Single summary line so a fresh agent produces one INFO instead
        # of 10 WARNINGs. Missing-count is informational; callers who
        # want the per-file breakdown can use ``list_files()``.
        if self._cache or missing:
            loaded_names = ", ".join(self._cache.keys()) or "(none)"
            missing_count = len(missing)
            suffix = (
                f" · {missing_count} optional file{'s' if missing_count != 1 else ''} not present"
                if missing_count else ""
            )
            logger.info(
                f"Bootstrap: {self.file_count} loaded [{loaded_names}] · "
                f"{total_chars} chars{suffix}"
            )

        self._loaded = True

    def _inspect_source(self, filename: str) -> _SourceInspection:
        """Select in search order, retaining errors separately from the path."""
        first_error = None
        for directory in self._search_paths():
            candidate = directory / filename
            if filename == SOUL_FILENAME:
                try:
                    try:
                        entry = candidate.lstat()
                    except (FileNotFoundError, NotADirectoryError):
                        continue
                    if S_ISLNK(entry.st_mode):
                        candidate.stat()
                except OSError as exc:
                    if first_error is None:
                        first_error = exc
                    continue
            elif self._strict_source_lookup:
                try:
                    candidate.lstat()
                except FileNotFoundError:
                    continue
                except OSError as exc:
                    raise ValueError(f"Cannot inspect bootstrap source {candidate}: {exc}") from exc
            elif not candidate.exists():
                continue
            return _SourceInspection(candidate, first_error)

        return _SourceInspection(error=first_error)

    def _search_paths(self) -> List[Path]:
        """The directories searched, agent-specific first."""
        search_paths: List[Path] = []
        if self._agent_data_path:
            search_paths.append(self._agent_data_path)
        search_paths.extend(self._extra_paths)
        return search_paths
