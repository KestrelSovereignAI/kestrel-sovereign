"""
Kestrel Security - Hierarchical Permission Storage.

This module provides Owner-bound storage for tool permissions with:
- Feature → Tool hierarchy
- Session-scoped overrides
- Rollup state calculation for UI
- Audit logging
"""

import asyncio
import json
import logging
import re
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from enum import Enum
from itertools import count
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from kestrel_sovereign.audit_time import normalize_audit_timestamp, utc_now_iso
from kestrel_sovereign.features.security.args_summary import (
    _MAX_REPAIR_TRIM,
    APPROVAL_PREVIEW_LIMIT,
    PEER_PERMISSION_ACTION,
    mask_sensitive,
    remask_summary,
    repair_unparseable_summary,
    summarize_args,
)
from kestrel_sovereign.features.security.permission_storage import (
    PermissionChangeRefused,
    PermissionDatabase,
    PermissionTransaction,
    requires_host_scope,
)
from kestrel_sovereign.security.access_log import private_capability_tool_name

#: The audit-search tool's own name. Its rows are excluded from every search
#: (see ``_match_predicate``) because the security hook records the call, query
#: and all, BEFORE the tool body runs. Defined here rather than in the feature
#: so the exclusion and the ``@tool(name=...)`` cannot drift apart.
SEARCH_TOOL_NAME = "security_audit_search"

#: ``action`` value for a feature-as-subagent DISPATCH row, as opposed to the
#: ``tool_execution`` rows its inner tool calls write. ``SecurityHook`` runs on
#: PRE_SUBAGENT_CALL as well as PRE_TOOL_USE, and until #3107 both wrote
#: "tool_execution", so a dispatch envelope was indistinguishable from the work
#: it requested. The distinction is what lets a read-back exclude requests and
#: keep actions.
SUBAGENT_DISPATCH_ACTION = "subagent_dispatch"


def fold_query(text):
    """Canonicalise a QUERY for matching: decode escapes, casefold. No masking.

    Split from :func:`fold_stored_summary` because the two answer different
    questions and sharing one function was a defect (#3107 review round 8):
    the stored side is parsed, masked and flattened (a JSON-shaped row folds
    to its keys and values, decoded), while a query is the literal text a
    human typed. A query containing a literal ``\\u00e9`` must match the
    stored row's decoded ``é``, and a JSON-shaped query must match its own
    literal text rather than being flattened into ``repo o/r``. The
    round-8 shape (the stored rule emptying a query such as ``password
    reset`` into the LIKE pattern ``%%``) went with the text scanner in
    round 17; these two are the divergences that remain, and both are
    pinned.
    """
    if not text:
        return text
    # The needle crosses into SQLite as a bound parameter exactly as the
    # stored side's fold does; a lone surrogate in it (a cut emoji in
    # model-emitted text) raised a codec error and failed the whole search
    # (round 29 review). Same replacement, same reason.
    return _decode_unicode_escapes(text).casefold().encode("utf-8", "replace").decode("utf-8")


def fold_stored_summary(text):
    """Decode JSON escaping and casefold, so a query and a stored summary can
    be compared as the text a human wrote (#3107).

    ``args_summary`` holds ``json.dumps`` output with the default
    ``ensure_ascii=True``, so "Échec" is persisted as ``\\u00c9chec``. Neither
    a literal comparison nor SQLite's ASCII-only ``LOWER`` can match that
    against a query of "échec". Decoding first makes both sides the same kind
    of thing before either is folded.

    A truncated summary is not valid JSON — ``summarize_args`` cuts at 500
    characters mid-structure — and those are exactly the long issue bodies the
    motivating case searches. Folding the raw text there would leave every
    escape undecoded and reintroduce the bug one row-shape over, so the
    fallback repairs the cut JSON and parses it, which decodes the escapes
    inside it the same way the parseable branch does; a prose-only row (no
    JSON at all) is folded as written. Returning nothing for every unparseable
    row is not an option either: it would silently shrink the corpus the
    caller believes it searched — only a row whose JSON cannot be repaired is
    withheld, because it cannot be masked.
    """
    if not isinstance(text, str):
        # A BLOB (the column has TEXT affinity, but bytes are stored as
        # bytes) would raise inside the registered scalar function, and a
        # raised scalar fails the WHOLE query — one such row and every search
        # errors permanently, the same hazard round 5 closed for a lone
        # surrogate. Nothing here can read it, so it matches nothing.
        return ""
    if not text:
        return text
    try:
        return _fold_text(text)
    except RecursionError:
        # A row nested past the interpreter's limit cannot be walked or
        # masked; inside the registered scalar function a raise fails the
        # WHOLE query, so it matches nothing instead (round 23 review).
        return ""


def _fold_text(text: str) -> str:
    try:
        parsed = json.loads(text)
    except (ValueError, TypeError):
        # Truncated past parsing. Repair the cut JSON and mask it structurally
        # — the same masker and the same walk the parseable branch below
        # applies — rather than scan the raw text: a scanner has to know every
        # value shape (a container, an escaped nested string, a quoted key in
        # prose) and rounds 13–16 each found one it did not. A row whose JSON
        # cannot be repaired cannot be masked, so it is not searchable; a
        # prose-only row has no key position and folds as it is (#3107).
        prefix, masked, _altered = repair_unparseable_summary(text)
        folded = prefix if masked is None else prefix + " " + _flatten_json(masked)
        return folded.casefold().encode("utf-8", "replace").decode("utf-8")

    if isinstance(parsed, (dict, list)):
        # MASK BEFORE FOLDING. Masking only on the way out closes the display
        # and leaves the MATCH open: a caller could compare the query against a
        # raw legacy secret and read it back one character at a time from
        # hit/no-hit, while every returned row dutifully showed ***MASKED***
        # (#3107 review round 7). The searchable projection has to be the
        # masked one, so matching and display are the same text.
        # READ path: a nested payload cut inside a row that parses needs the
        # repair slack the unparseable branch already has, or its secret
        # stays in the searchable projection (round 20 review).
        parsed = mask_sensitive(parsed, repair_slack=_MAX_REPAIR_TRIM)
        # Walk the VALUES rather than re-serializing: json.dumps would put back
        # the standard escapes (\", \n, doubled backslashes) that summarize_args
        # introduced, so `say "hello"`, multiline text and Windows paths would
        # not match their own stored form. ensure_ascii=False happens to fix
        # \uXXXX and nothing else.
        # Same hazard round 5 closed on the unparseable branch: json.dumps
        # happily stores a lone surrogate (a cut emoji in model-emitted
        # arguments), and handing one back to SQLite from inside the scalar
        # function raises — which fails the WHOLE query, so one poisoned row
        # made every search return an error, permanently. Replace here, at
        # the one place the value crosses back into SQLite.
        return _flatten_json(parsed).casefold().encode("utf-8", "replace").decode("utf-8")
    if isinstance(parsed, str):
        # A row that is itself a JSON string may carry a JSON-encoded payload
        # one level up from where the walker sees it (round 21 review); the
        # same masker, the same read-path slack.
        parsed = mask_sensitive(parsed, repair_slack=_MAX_REPAIR_TRIM)
        # Decode its escapes as the leaf walk does (round 22): a row that is
        # itself a JSON string keeps ``\\u2014``/``\\u00e9`` past the outer
        # decode, and the query side is decoded — neither spelling matched
        # (round 26 review).
        return _decode_unicode_escapes(parsed).casefold().encode("utf-8", "replace").decode("utf-8")
    return str(parsed).casefold()


def _flatten_json(value):
    """Concatenate every key and string value, decoded, for matching."""
    parts = []

    def walk(node):
        if isinstance(node, dict):
            for k, v in node.items():
                parts.append(str(k))
                walk(v)
        elif isinstance(node, list):
            for item in node:
                walk(item)
        else:
            # A string value that is itself a JSON document serialized by the
            # caller (an args_json, an HTTP payload) still carries literal
            # ``\\u2014``/``\\u00c9`` after the OUTER row is decoded, while
            # fold_query decodes the query side — neither spelling matched
            # (round 22 review). Decode the leaf so both sides are the same
            # kind of thing; only ``\\uXXXX``, so the round-10 ``\\b`` bug
            # stays closed.
            parts.append(_decode_unicode_escapes(node) if isinstance(node, str) else str(node))

    walk(value)
    return " ".join(parts)


_UNICODE_ESCAPE = re.compile(r"\\u([0-9a-fA-F]{4})")
_SURROGATE_PAIR = re.compile(
    r"\\u(d[89ab][0-9a-fA-F]{2})\\u(d[c-f][0-9a-fA-F]{2})", re.IGNORECASE
)


def _decode_unicode_escapes(text):
    """Decode only ``\\uXXXX`` (and surrogate pairs) in a QUERY.

    The stored side of a parseable row comes out of ``json.loads`` already
    decoded, so a query must be treated the same way — decoding the standard
    escapes too turned ``\\b`` in a grep the agent just ran into a backspace,
    and the search for that exact command reported a false absence, with a
    message telling the caller absence is weak evidence (#3107 round 10).
    The stored side of a TRUNCATED row is now repaired and parsed too, so the
    same decoding applies to both sides of every comparison.
    """
    def _one(match):
        code = int(match.group(1), 16)
        if 0xD800 <= code <= 0xDFFF:
            return match.group(0)
        return chr(code)

    paired = _SURROGATE_PAIR.sub(
        lambda m: chr(
            0x10000
            + ((int(m.group(1), 16) - 0xD800) << 10)
            + (int(m.group(2), 16) - 0xDC00)
        ),
        text,
    )
    return _UNICODE_ESCAPE.sub(_one, paired)


logger = logging.getLogger(__name__)
_LEGACY_PROXY_PERMISSION_GROUPS = ("ProxyFeature", "proxy_feature")


class RetiredPermissionGroupError(ValueError):
    """Raised when a write targets the retired shared proxy group."""


def _is_retired_permission_group(variants: set[str]) -> bool:
    return not variants.isdisjoint(_LEGACY_PROXY_PERMISSION_GROUPS)


def _require_editable_permission_group(variants: set[str]) -> None:
    if _is_retired_permission_group(variants):
        raise RetiredPermissionGroupError(
            "Legacy proxy permissions are read-only. Edit the named feature's permission group."
        )


class UnknownFeatureError(ValueError):
    """Raised when a permission write targets a feature with no registered
    permission-tree group under any casing/alias variant.

    Surfacing this (instead of logging a false success) is what stops
    ``set_feature_permission`` from silently no-oping on an alias spelling
    that resolves to no tree group (F253).
    """


class PermissionLevel(Enum):
    """
    Permission levels for tools.

    - ALLOW: Always allow the tool to execute
    - AUTO: Auto-approve after earlier constitutional/honesty/security hooks
      have not blocked the call
    - DENY: Always deny the tool execution
    - ALWAYS_ASK: Ask every time, even when global Auto mode is enabled
    - ASK: Ask for user approval each time (default for new tools)
    - SESSION: Allow for the current session only (not persisted)
    """
    ALLOW = "allow"
    AUTO = "auto"
    DENY = "deny"
    ALWAYS_ASK = "always_ask"
    ASK = "ask"
    SESSION = "session"


def assert_sdk_permission_level_parity() -> None:
    """Fail closed unless SDK declarations match Sovereign enforcement.

    Feature packages declare defaults with the SDK enum while this module owns
    persistence and enforcement.  Comparing both names *and* values prevents a
    newly-added or renamed SDK value from being accepted by only part of the
    security stack.
    """
    from kestrel_sdk.features import PermissionLevel as SDKPermissionLevel

    sovereign = {level.name: level.value for level in PermissionLevel}
    sdk = {level.name: level.value for level in SDKPermissionLevel}
    enforcement = set(_LEVEL_RANK)
    composition = set(_CONTRIBUTED_TIGHTENING)
    hardening = set(_HARDENED_PRESERVED_LEVELS)
    auto_mode = set(_GLOBAL_AUTO_MODE_RESOLUTION)
    if (
        sdk != sovereign
        or enforcement != set(PermissionLevel)
        or composition != set(PermissionLevel)
        or hardening != set(PermissionLevel)
        or auto_mode != set(PermissionLevel)
    ):
        raise RuntimeError(
            "SDK/Sovereign permission vocabulary mismatch; refusing feature "
            "permission defaults "
            f"(sdk={sdk!r}, sovereign={sovereign!r}, "
            f"enforced={sorted(level.value for level in enforcement)!r}, "
            f"composed={sorted(level.value for level in composition)!r}, "
            f"hardened={sorted(level.value for level in hardening)!r}, "
            f"auto_mode={sorted(level.value for level in auto_mode)!r})"
        )


@dataclass
class ToolPermission:
    """Permission configuration for a single tool."""
    feature_name: str
    tool_name: str
    level: PermissionLevel
    reason: Optional[str] = None
    created_at: Optional[datetime] = None
    updated_at: Optional[datetime] = None


@dataclass
class FeaturePermissions:
    """
    Aggregated permissions for a feature with rollup state.

    The rollup_state property calculates the aggregate state of all
    tools in this feature, used for UI display.
    """
    feature_name: str
    tools: List[ToolPermission]

    @property
    def read_only(self) -> bool:
        return _is_retired_permission_group(_name_variants(self.feature_name))

    @property
    def rollup_state(self) -> str:
        """
        Calculate rollup state from children.

        Returns:
            - "allow_all": All tools are ALLOW
            - "auto_all": All tools are AUTO
            - "deny_all": All tools are DENY
            - "ask_all": All tools are ASK
            - "session_all": All tools are SESSION
            - "mixed": Tools have different settings
        """
        if not self.tools:
            return "ask_all"  # Default

        levels = {t.level for t in self.tools}

        if len(levels) == 1:
            level = list(levels)[0]
            return f"{level.value}_all"

        return "mixed"


def _snake_case(name: str) -> str:
    """Convert PascalCase to snake_case the same way `Feature.tool_name` does.
    Used at the storage boundary to look up legacy rows under both casings.
    """
    return re.sub(r"(?<!^)(?=[A-Z])", "_", name).lower()


def _pascal_case(name: str) -> str:
    """Best-effort inverse of ``_snake_case`` for the common snake form
    ``word_word_word``: capitalize each underscored part and concatenate.

    Lossy: e.g. ``m_c_p_agent`` → ``MCPAgent`` (correct round-trip) and
    ``mcp_agent`` → ``McpAgent`` (NOT the original class name, but still
    fine — that class name doesn't exist in the codebase anyway). Used
    only for the lookup-time variant search; we don't write under this
    form, so any oddness stays at read-time only."""
    if "_" not in name:
        return name
    parts = [p for p in name.split("_") if p]
    if not parts:
        return name
    return "".join(part[:1].upper() + part[1:] for part in parts)


def _name_variants(name: str) -> set[str]:
    """Return the set of feature_name strings to try at lookup time:
    the input, its snake form, and a candidate PascalCase form. See the
    detailed rationale on `_lookup_rows` for why we accept both."""
    return {name, _snake_case(name), _pascal_case(name)}


# DENY-wins ordering for casing-variant resolution. An explicit DENY anywhere
# in the row set is treated as the operator's last word — a stale ALLOW under
# a legacy casing must not silently re-enable a tool the operator has since
# blocked under the canonical casing. ALWAYS_ASK similarly survives stale
# grants because it is the "prompt before irreversible work" tier; ALLOW/AUTO
# outrank ASK/SESSION; SESSION outranks ASK because SESSION is a deliberate
# per-session grant whereas ASK is the "no row at all" default. See codex
# review #1427 P1 — without the DENY priority, security regressions sneak in
# via the mixed-case DB state this normalization layer was added to handle.
_LEVEL_RANK = {
    PermissionLevel.DENY: 100,
    PermissionLevel.ALWAYS_ASK: 90,
    PermissionLevel.ALLOW: 4,
    PermissionLevel.AUTO: 3,
    PermissionLevel.SESSION: 2,
    PermissionLevel.ASK: 1,
}

# Static-rail composition is a separate concern from the legacy-row winner
# policy above. ALLOW/AUTO/SESSION/ASK are operational modes, not a general
# restrictiveness order: global auto mode promotes ASK and SESSION, while
# static ALLOW entries intentionally migrate selected unattended tools. Only
# ALWAYS_ASK and DENY are hard rails with a strict ordering. Listing every
# declaration keeps the vocabulary closed when the SDK enum grows.
_CONTRIBUTED_TIGHTENING = {
    PermissionLevel.ALLOW: None,
    PermissionLevel.AUTO: None,
    PermissionLevel.SESSION: None,
    PermissionLevel.ASK: None,
    PermissionLevel.ALWAYS_ASK: PermissionLevel.ALWAYS_ASK,
    PermissionLevel.DENY: PermissionLevel.DENY,
}


def compose_restrictive_permission(
    sovereign_level: PermissionLevel,
    declared_level: PermissionLevel,
) -> PermissionLevel:
    """Compose a Sovereign baseline or rail with a declaration, fail closed.

    Ordinary declaration modes cannot replace a Sovereign-owned feature
    baseline or per-tool override. A contributed ALWAYS_ASK or DENY may tighten
    it, and DENY remains the strongest rail. This policy is intentionally not a
    numeric ordering: the operational modes have different migration and
    auto-mode semantics.
    """

    if set(_CONTRIBUTED_TIGHTENING) != set(PermissionLevel):
        raise RuntimeError(
            "Permission restrictiveness vocabulary is incomplete; refusing "
            "to compose static and contributed defaults"
        )
    tightening = _CONTRIBUTED_TIGHTENING[declared_level]
    if sovereign_level is PermissionLevel.DENY or tightening is None:
        return sovereign_level
    if tightening is PermissionLevel.DENY:
        return PermissionLevel.DENY
    if sovereign_level is PermissionLevel.ALWAYS_ASK:
        return PermissionLevel.ALWAYS_ASK
    return tightening


# Hardened registration normally preserves levels at least as restrictive as
# its target.  Static ALLOW entries are deliberate migrations for unattended
# reconciliation, so they retain their historic behavior: stale ASK/AUTO/
# SESSION defaults are upgraded while explicit ALWAYS_ASK and DENY operator
# rails survive.  Listing every target fails closed if the enum grows.
_HARDENED_PRESERVED_LEVELS = {
    PermissionLevel.ALLOW: frozenset({
        PermissionLevel.ALLOW,
        PermissionLevel.ALWAYS_ASK,
        PermissionLevel.DENY,
    }),
    PermissionLevel.AUTO: frozenset({
        PermissionLevel.AUTO,
        PermissionLevel.SESSION,
        PermissionLevel.ASK,
        PermissionLevel.ALWAYS_ASK,
        PermissionLevel.DENY,
    }),
    PermissionLevel.SESSION: frozenset({
        PermissionLevel.SESSION,
        PermissionLevel.ASK,
        PermissionLevel.ALWAYS_ASK,
        PermissionLevel.DENY,
    }),
    PermissionLevel.ASK: frozenset({
        PermissionLevel.ASK,
        PermissionLevel.ALWAYS_ASK,
        PermissionLevel.DENY,
    }),
    PermissionLevel.ALWAYS_ASK: frozenset({
        PermissionLevel.ALWAYS_ASK,
        PermissionLevel.DENY,
    }),
    PermissionLevel.DENY: frozenset({PermissionLevel.DENY}),
}

# Global auto mode stands in for the human approver, so it rewrites only the
# levels that would otherwise wait for one: ASK, SESSION, and the no-row
# default (ASK). ALLOW and AUTO already run without an approver; an explicit
# operator ALLOW must still read as ALLOW, because consumers ask whether a tool
# is *explicitly* allowed and auto mode is not that grant (#3503). DENY and
# ALWAYS_ASK are hard rails auto mode never crosses. Listing every level keeps
# the vocabulary closed when the SDK enum grows.
_GLOBAL_AUTO_MODE_RESOLUTION = {
    PermissionLevel.ALLOW: PermissionLevel.ALLOW,
    PermissionLevel.AUTO: PermissionLevel.AUTO,
    PermissionLevel.SESSION: PermissionLevel.AUTO,
    PermissionLevel.ASK: PermissionLevel.AUTO,
    PermissionLevel.ALWAYS_ASK: PermissionLevel.ALWAYS_ASK,
    PermissionLevel.DENY: PermissionLevel.DENY,
}


def _resolve_levels(levels: List["PermissionLevel"]) -> "PermissionLevel":
    """Resolve a list of (feature_name casing-variant) row levels for the same
    logical (feature, tool) pair. DENY is a hard stop; otherwise pick the
    most permissive grant."""
    return max(levels, key=lambda level: _LEVEL_RANK.get(level, 0))


# Kept as a public alias for the test suite — the previous name read more
# naturally for the non-DENY case. Use ``_resolve_levels`` for new callers
# so the DENY-wins behavior is unambiguous from the name.
_most_permissive = _resolve_levels


@dataclass(frozen=True)
class PermissionEdit:
    tool: str
    rows: tuple[tuple[str, PermissionLevel], ...]
    proposed: PermissionLevel
    enforced_default: PermissionLevel | None
    effective: PermissionLevel
    effective_after: PermissionLevel
    # A same-level operator edit changes the authority of a stored row.
    # Compare the exact origins in the same alias order as rows.
    origins: tuple[str | None, ...]


@dataclass(frozen=True)
class PermissionPlan:
    feature: str
    aliases: tuple[str, ...]
    global_auto: str
    edits: tuple[PermissionEdit, ...]
    owner_scope: str | None

    def preview(self) -> list[dict[str, str]]:
        return [
            {
                "tool": edit.tool,
                "current": dict(edit.rows)[self.feature].value,
                "effective": edit.effective.value,
                "proposed": edit.proposed.value,
                "effective_after": edit.effective_after.value,
            }
            for edit in self.edits
        ]


class PermissionOrigin(Enum):
    """Who wrote a stored permission row (#4737, rv-4737-2 objection 2).

    Every write to ``security_permissions`` sets ``origin``, and a write that is
    none of these sets NULL. Only ``OPERATOR_EDIT`` is a grant at a declared
    inner gate: ``set_permission(operator_edit=True)`` alone writes it, and its
    callers are the Sovereign-only permission routes and the ``set_permission``
    tool behind a one-time Sovereign approval.
    """
    OPERATOR_EDIT = "operator_edit"
    APPROVAL_PROMPT = "approval_prompt"
    REGISTERED_DEFAULT = "registered_default"


#: ``PermissionSetting.source`` values.
SESSION_OVERRIDE = "session_override"
STORED_ROW = "stored_row"

@dataclass(frozen=True)
class PermissionSetting:
    """One place a level is set for a key: a session override or a stored row, spelled as it is there.

    ``level`` is None for a stored value no current level names. ``origin`` is
    None for a row whose writer was not recorded (written before the column
    existed, or by a write with no origin), and always None for a session
    override: only a stored row records who wrote it, so a session override is
    never an ``operator_edit`` grant (#4737, rv-4737-2 objection 2).
    """
    feature_name: str
    tool_name: str
    level: Optional[PermissionLevel]
    source: str
    origin: Optional[PermissionOrigin]

    def __post_init__(self) -> None:
        if self.source not in (SESSION_OVERRIDE, STORED_ROW):
            raise ValueError(
                f"A permission setting is a session override or a stored row, not {self.source!r}"
            )
        if self.source == SESSION_OVERRIDE and self.origin is not None:
            raise ValueError(
                f"A session override records no origin; {self.key} was given {self.origin.value!r}"
            )

    @property
    def key(self) -> str:
        return f"{self.feature_name}.{self.tool_name}"


@dataclass(frozen=True)
class ToolGrant:
    """The stored row that resolved a declared inner gate, as its audit row records it (#4737).

    ``key`` is the row's key as stored, ``level`` its level and ``source`` its
    origin. An audit row records all three or none.
    """
    key: str
    level: str
    source: str

    def __post_init__(self) -> None:
        for name in ("key", "level", "source"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value:
                raise ValueError(
                    f"A tool grant records its key, level and source together; {name} is {value!r}"
                )


def _grant_fields(row: Any) -> Dict[str, Optional[str]]:
    """An audit row's three grant fields, as both audit readers return them (NULL for most rows)."""
    return {
        "grant_key": row["grant_key"],
        "grant_level": row["grant_level"],
        "grant_source": row["grant_source"],
    }


def _stored_level(raw: Any) -> Optional[PermissionLevel]:
    try:
        return PermissionLevel(raw)
    except ValueError:
        return None


def _stored_origin(raw: Any) -> Optional[PermissionOrigin]:
    try:
        return PermissionOrigin(raw)
    except ValueError:
        return None


class PermissionStore:
    """
    Owner-bound hierarchical permission storage.

    Features:
    - Persistent storage of permission settings
    - Session-scoped overrides (not persisted)
    - Audit logging of permission decisions
    - Hierarchical tree retrieval for UI

    Example:
        store = PermissionStore("kestrel_prime.db")
        await store.initialize()

        # Set permission
        await store.set_permission("ModelAgent", "list_models", PermissionLevel.ALLOW)

        # Get permission (checks session overrides first)
        level = await store.get_permission("WalletAgent", "send_payment")
        # Returns: PermissionLevel.ASK (default)

        # Get full tree for UI
        tree = await store.get_permission_tree()
    """

    requires_host_scope = staticmethod(requires_host_scope)

    @classmethod
    def for_agent(cls, agent: Any) -> "PermissionStore":
        return cls(PermissionDatabase.for_agent(agent))

    def require_owner(self, agent: Any) -> None:
        self._database.require_owner(agent)

    @property
    def owner_scope(self) -> str | None:
        return self._database.scope

    @property
    def db_path(self) -> str | None:
        return self._database.path

    def __init__(self, db_path: str | Path | PermissionDatabase):
        self._database = db_path if isinstance(db_path, PermissionDatabase) else PermissionDatabase(db_path)
        self._session_overrides: Dict[str, PermissionLevel] = {}
        # Registration already composes static and SDK defaults. Keep the
        # result for this activation, including None for insert-only tools.
        self._registered_defaults: dict[tuple[str, str], PermissionLevel | None] = {}
        # Defaults that live in code and are never written as a row, so any
        # stored row, a DENY included, still wins: see :meth:`declare_code_default`.
        self._code_defaults: dict[tuple[str, str], PermissionLevel] = {}
        # Tool names that are feature-as-subagent DISPATCH entries — see
        # :meth:`mark_dispatch_entry`. The in-memory set is the union of what
        # this boot's feature registration marked and the durable
        # ``security_dispatch_entries`` table (``sync_dispatch_entries``), so
        # a feature removed or renamed since still filters its historical
        # envelope rows.
        self._dispatch_entries: set = set()
        # Marked this boot but not yet persisted — a flush task writes them to
        # the durable table as soon as a loop is running, and the next read
        # flushes anything still pending, so registration itself stays
        # synchronous and cheap.
        self._dispatch_entries_dirty: set = set()
        # Flush tasks are held here so a running flush is never garbage
        # collected mid-await (asyncio keeps only weak references).
        self._dispatch_flush_tasks: set = set()
        # Global Auto has two tiers backing one effective state:
        #   - _global_auto_session: in-memory, cleared on session reset.
        #   - _global_auto_always:  persisted in security_global_settings,
        #     rehydrated on initialize(), and survives session resets and
        #     server restarts until the operator explicitly turns it off.
        # ``_global_auto_mode`` (the property below) is the effective OR of the
        # two, so all existing read sites keep working unchanged.
        self._global_auto_session = False
        self._global_auto_always = False
        # A native read can return after a newer policy refresh or commit.
        # Sequence observations locally without taking a mutex around DB I/O.
        self._auto_sequence = count(1)
        self._auto_published = 0
        self._auto_committed = 0
        self._initialized = False
        # Bidirectional alias map populated by ``migrate_legacy_feature_aliases``.
        # Used by ``_lookup_rows`` to translate between the snake-case alias an
        # operator/integration might use (``computer_use``) and the canonical
        # class name (``ComputerUseFeature``) — covers the non-derived aliases
        # that ``_snake_case``/``_pascal_case`` can't recover (codex review
        # #1427 P2).
        self._feature_alias_to_class: Dict[str, str] = {}
        self._feature_class_to_alias: Dict[str, str] = {}

    @property
    def _global_auto_mode(self) -> bool:
        """Effective global Auto: enabled if either tier is active."""
        return self._global_auto_session or self._global_auto_always

    async def initialize(self) -> None:
        """Create database tables if they don't exist."""
        if self._initialized:
            return

        async with self._database.transaction(write=True, schema=True) as db:
            await db.create_schema()

        await self._load_global_auto_always()

        self._initialized = True
        logger.info("PermissionStore initialized")

    async def migrate_legacy_feature_aliases(
        self,
        aliases: Dict[str, str],
    ) -> int:
        """One-time consolidation of legacy snake_case/alias rows into
        ``feature.name`` (PascalCase) rows.

        Different code paths historically wrote ``security_permissions``
        under different feature_name conventions: the subagent path used
        ``feature.name`` (class name, e.g. ``ComputerUseFeature``); the
        direct-tool path used ``feature.tool_name`` (snake-case alias,
        e.g. ``computer_use``); the operator's ``!security-set`` call used
        whatever the user typed. The orchestrator now normalizes to
        PascalCase (#1427), but agents already in operation have months of
        snake-rowed grants the operator intended to keep.

        This migration copies the more permissive of any (alias, tool)
        row pair into the (PascalCase, tool) row, preserving operator
        intent. The alias rows themselves are kept (audit trail) so a
        rollback can re-read them; lookups now resolve via the canonical
        PascalCase row.

        Args:
            aliases: Mapping of ``feature.tool_name`` → ``feature.name``,
                built from the loaded feature registry. The caller (agent
                init) supplies this — the store has no knowledge of which
                Feature classes are loaded.

        Returns:
            Number of (feature, tool) pairs whose canonical row was
            upserted from a more-permissive alias row.
        """
        if not aliases:
            return 0
        # Persist for runtime lookup so a post-startup write under the alias
        # (``set_permission("computer_use", ...)`` from an operator or
        # integration) still resolves on canonical-name reads.
        for alias, canonical in aliases.items():
            if alias and canonical and alias != canonical:
                self._feature_alias_to_class[alias] = canonical
                self._feature_class_to_alias[canonical] = alias
        upserts = 0
        async with self._database.transaction(write=True) as db:
            for alias, canonical in aliases.items():
                if alias == canonical:
                    continue
                alias_rows = await db.select(
                    "security_permissions", "tool_name, level", "feature_name = ?", (alias,),
                )
                if not alias_rows:
                    continue
                for tool_name, raw_level in alias_rows:
                    try:
                        alias_level = PermissionLevel(raw_level)
                    except ValueError:
                        continue
                    existing_rows = await db.select(
                        "security_permissions", "level", "feature_name = ? AND tool_name = ?",
                        (canonical, tool_name),
                    )
                    if existing_rows:
                        row = existing_rows[0]
                        try:
                            existing = PermissionLevel(row[0])
                        except ValueError:
                            existing = PermissionLevel.ASK
                        winner = _most_permissive([existing, alias_level])
                        if winner == existing:
                            continue
                        await db.update(
                            "security_permissions", "level = ?, origin = NULL, updated_at = CURRENT_TIMESTAMP",
                            (winner.value,), "feature_name = ? AND tool_name = ?", (canonical, tool_name),
                        )
                    else:
                        await db.insert(
                            "security_permissions", "feature_name, tool_name, level, reason, origin",
                            (
                                canonical,
                                tool_name,
                                alias_level.value,
                                f"Migrated from legacy alias '{alias}' (#1427)",
                                None,
                            ),
                        )
                    upserts += 1

        if upserts:
            logger.info(
                "Permission alias migration: %d row(s) consolidated into "
                "canonical PascalCase rows.", upserts,
            )
        return upserts

    async def reconcile_isolated_proxy_permissions(
        self, feature_name: str, tool_names: set[str],
    ) -> None:
        """Reconcile restrictions previously stored under the shared proxy name.

        The old rows identify a tool, with no record of its owning feature.
        Retain them for rollback and operator review. An isolated feature's
        existing permission may reflect an explicit Console decision, so a
        legacy grant never raises that level. A hard restriction is applied
        once per observed revision to each matching owner.
        """
        variants = sorted(self.feature_name_variants(feature_name))
        placeholders = ",".join("?" for _ in variants)
        async with self._database.transaction(write=True) as db:
            applied = set(await db.select(
                "security_proxy_permission_reconciliations",
                "tool_name, legacy_feature_name, legacy_level, legacy_updated_at",
                "feature_name = ?", (feature_name,),
            ))
            restrictions: Dict[str, List[PermissionLevel]] = {}
            for tool, legacy, level, revision in await self._legacy_restrictions(db):
                if tool in tool_names and (tool, legacy, level, revision) not in applied:
                    restrictions.setdefault(tool, []).append(PermissionLevel(level))

            for tool, levels in restrictions.items():
                legacy_level = _resolve_levels(levels)
                stored = await db.select(
                    "security_permissions", "feature_name, level",
                    f"feature_name IN ({placeholders}) AND tool_name = ?", (*variants, tool),
                )
                if (not any(value == PermissionLevel.DENY.value for _, value in stored)
                        and dict(stored).get(feature_name) != legacy_level.value):
                    await self._write_permission(
                        db, feature_name, tool, legacy_level, "Migrated isolated tool permission", [], None,
                    )
                await self._record_legacy_proxy_revisions(db, [feature_name], tool)

    @staticmethod
    async def _legacy_restrictions(db: PermissionTransaction) -> list[tuple]:
        return await db.select(
            "security_permissions", "tool_name, feature_name, level, updated_at",
            "feature_name IN (?, ?) AND level IN (?, ?)",
            (*_LEGACY_PROXY_PERMISSION_GROUPS, PermissionLevel.DENY.value,
             PermissionLevel.ALWAYS_ASK.value),
        )

    async def _record_legacy_proxy_revisions(
        self, db: PermissionTransaction, feature_names: list[str], tool_name: str,
    ) -> None:
        """Record the old decisions applied or superseded in this transaction."""
        for tool, legacy, level, revision in await self._legacy_restrictions(db):
            if tool == tool_name:
                for name in feature_names:
                    await db.insert(
                        "security_proxy_permission_reconciliations",
                        "feature_name, tool_name, legacy_feature_name, legacy_level, legacy_updated_at",
                        (name, tool, legacy, level, revision),
                        conflict="feature_name, tool_name, legacy_feature_name",
                        assignments="legacy_level = excluded.legacy_level, "
                                    "legacy_updated_at = excluded.legacy_updated_at",
                    )

    async def get_permission(
        self,
        feature_name: str,
        tool_name: str
    ) -> PermissionLevel:
        """
        Get permission level for a tool.

        Checks in order:
        1. Session overrides (in-memory)
        2. Persistent storage
        3. Default (ASK)

        Args:
            feature_name: Name of the feature
            tool_name: Name of the tool

        Returns:
            PermissionLevel for the tool
        """
        key = f"{feature_name}.{tool_name}"

        self._database.validate()
        # Validate current native authority even before using in-memory grants.
        if self.owner_scope is not None:
            await self._load_global_auto_always()
        # Session override takes priority.
        if key in self._session_overrides:
            return self._apply_global_auto_mode(self._session_overrides[key])

        # Check persistent storage.
        #
        # The DB has historically accumulated a mix of casings for the same
        # logical feature: PascalCase (`TaskFeature.respond_to_a2a_task`,
        # written from the subagent-dispatch path and the operator
        # ``!security-set`` tool) and snake_case (`task_feature.…`, written
        # from the older direct-tool dispatch path before #1427's
        # normalization). Either form may be the source of truth on a given
        # row, so look up BOTH variants and resolve any tie by preferring
        # the more permissive level — that matches the operator's intent:
        # if they ever granted ALLOW under either name, the tool is allowed
        # (rather than re-asking just because the bookkeeping shifted).
        # The orchestrator's new lookup canonicalizes to PascalCase, so
        # future writes converge on the class-name form; this fallback
        # exists for backward compatibility with the mixed-case state on
        # already-running agents (#1427 sibling).
        rows = await self._lookup_rows(feature_name, tool_name)
        if rows:
            return self._apply_global_auto_mode(_most_permissive(rows))

        code_default = self._code_default(feature_name, tool_name)
        if code_default is not None:
            return self._apply_global_auto_mode(code_default)

        # Default for unregistered tools.
        # Demo servers (KESTREL_DEMO_SERVER=1) auto-allow — _register_all_tools
        # only catches sub-tools (web_search), not feature-as-subagent
        # invocations (web_search_feature, the snake-cased class name from
        # Feature.tool_name). Without this, the modal still pops for
        # subagent-level calls even though every sub-tool is ALLOW. Demo
        # subjects that aren't security shouldn't have to chase that.
        import os as _os
        if _os.environ.get("KESTREL_DEMO_SERVER", "").lower() in ("1", "true", "yes"):
            return PermissionLevel.ALLOW
        return self._apply_global_auto_mode(PermissionLevel.ASK)

    def _apply_global_auto_mode(self, level: PermissionLevel) -> PermissionLevel:
        """Resolve ``level`` under global auto mode, when it is enabled.

        The single place the promotion rule lives: see
        ``_GLOBAL_AUTO_MODE_RESOLUTION``.
        """
        if not self._global_auto_mode:
            return level
        return _GLOBAL_AUTO_MODE_RESOLUTION[level]

    async def _lookup_rows(
        self,
        feature_name: str,
        tool_name: str,
    ) -> List[PermissionLevel]:
        """Look up `security_permissions` rows for both PascalCase and
        snake_case forms of ``feature_name`` (e.g. ``TaskFeature`` and
        ``task_feature``) and return all matching `PermissionLevel` values.

        See ``get_permission`` for the rationale — the DB has accumulated
        rows under both casings over time and we want operator grants to
        survive the orchestrator-side normalization to PascalCase (#1427).
        Also queries any registered feature alias for the canonical name
        (and vice versa) so non-derived pairs like ``computer_use`` ↔
        ``ComputerUseFeature`` resolve symmetrically (codex review #1427 P2).
        """
        # Snake/Pascal casing plus registered cross-form aliases (covers
        # non-derived pairs that _name_variants can't reproduce, e.g.
        # ``computer_use`` ↔ ``ComputerUseFeature``).
        names = self.feature_name_variants(feature_name)
        placeholders = ",".join(["?"] * len(names))
        async with self._database.transaction() as db:
            rows = await db.select(
                "security_permissions", "level",
                f"feature_name IN ({placeholders}) AND tool_name = ?", (*names, tool_name),
            )
        levels: List[PermissionLevel] = []
        for row in rows:
            try:
                levels.append(PermissionLevel(row[0]))
            except ValueError:
                # Stale level value from a removed enum variant — ignore.
                continue
        return levels

    async def permission_settings(
        self,
        feature_name: str,
        tool_name: str,
    ) -> List[PermissionSetting]:
        """Every session override and every stored row for one key, under every recognised spelling.

        Nothing is resolved here, unlike :meth:`get_permission`: no override
        hides a row, no code default or demo default is added, and global auto
        mode is not applied. A declared inner gate reads this (#4737,
        rv-4737-2 objection 3), so a fence set anywhere on the key holds and a
        grant is told apart from a row anything else left.
        """
        names = sorted(self.feature_name_variants(feature_name))
        settings = [
            PermissionSetting(name, tool_name, self._session_overrides[f"{name}.{tool_name}"],
                              SESSION_OVERRIDE, None)
            for name in names
            if f"{name}.{tool_name}" in self._session_overrides
        ]
        placeholders = ",".join("?" for _ in names)
        async with self._database.transaction(readonly=True) as db:
            rows = await db.select(
                "security_permissions", "feature_name, level, origin",
                f"feature_name IN ({placeholders}) AND tool_name = ?",
                (*names, tool_name), tail="ORDER BY feature_name",
            )
        settings.extend(
            PermissionSetting(name, tool_name, _stored_level(level), STORED_ROW, _stored_origin(origin))
            for name, level, origin in rows
        )
        return settings

    def declare_code_default(
        self,
        feature_name: str,
        tool_name: str,
        level: PermissionLevel,
    ) -> None:
        """Default ``feature_name.tool_name`` to ``level`` without storing it.

        For a tool whose default is part of its own contract rather than a
        starting policy: no row is written, so the permission tree does not
        list it, and any row the Sovereign stores for it, under any casing,
        overrides it. A stored DENY is how such a tool is contained.
        """
        self._code_defaults[feature_name, tool_name] = level

    def _code_default(
        self, feature_name: str, tool_name: str,
    ) -> Optional[PermissionLevel]:
        for name in self.feature_name_variants(feature_name):
            level = self._code_defaults.get((name, tool_name))
            if level is not None:
                return level
        return None

    def feature_name_variants(self, feature_name: str) -> set[str]:
        """Return every feature_name casing/alias variant that resolves to the
        same logical feature as ``feature_name``.

        This is the same resolution ``_lookup_rows`` applies at read time —
        snake/Pascal casing plus registered cross-form aliases (e.g.
        ``computer_use`` <-> ``ComputerUseFeature``). Exposed so callers that
        need to validate a feature_name against the registered permission tree
        (e.g. ``SecurityFeature.set_permission``) accept the same names the
        store itself honors, rather than only the exact canonical spelling.
        """
        names = _name_variants(feature_name)
        canonical = self._feature_alias_to_class.get(feature_name)
        if canonical:
            names.add(canonical)
        alias = self._feature_class_to_alias.get(feature_name)
        if alias:
            names.add(alias)
        return names

    async def set_permission(
        self,
        feature_name: str,
        tool_name: str,
        level: PermissionLevel,
        scope: str = "always",
        reason: Optional[str] = None,
        *,
        operator_edit: bool = False,
        approval_prompt: bool = False,
    ) -> None:
        """
        Set permission for a tool.

        Args:
            feature_name: Name of the feature
            tool_name: Name of the tool
            level: Permission level to set
            scope: "always" (persistent), "session" (in-memory only), "once" (no storage)
            reason: Optional reason for the permission change
            operator_edit: The Sovereign's own edit. Replace the prior policy
                for all aliases and supersede old shared proxy rules in the
                same transaction, and record the rows' origin as
                ``operator_edit``: the only origin a declared inner gate
                accepts as a grant (#4737). Pass it only from a caller the
                Sovereign authenticated or approved.
            approval_prompt: The write records a choice made at an approval
                prompt; its origin is ``approval_prompt``.

        A stored write that is neither records no origin.
        """
        if operator_edit and approval_prompt:
            raise ValueError(
                "A permission write has one origin: operator_edit and approval_prompt are exclusive"
            )
        origin = (
            PermissionOrigin.OPERATOR_EDIT if operator_edit
            else PermissionOrigin.APPROVAL_PROMPT if approval_prompt
            else None
        )
        variants = self.feature_name_variants(feature_name)
        _require_editable_permission_group(variants)
        key = f"{feature_name}.{tool_name}"

        if scope == "session":
            if self.owner_scope is not None:
                await self._load_global_auto_always()
            self._session_overrides[key] = level
            logger.info(f"Set session permission: {key} = {level.value}")

        elif scope == "always":
            aliases = sorted(variants) if operator_edit else []
            async with self._database.transaction(write=True) as db:
                await self._write_permission(db, feature_name, tool_name, level, reason, aliases, origin)


            for name in aliases:
                self._session_overrides.pop(f"{name}.{tool_name}", None)
            logger.info(f"Set persistent permission: {key} = {level.value}")

        # scope == "once" - no storage, just allow this execution

    async def _write_permission(
        self, db: PermissionTransaction, feature_name: str, tool_name: str,
        level: PermissionLevel, reason: str | None, aliases: list[str],
        origin: Optional[PermissionOrigin],
    ) -> None:
        """Replace both decision and origin on the caller's scoped transaction."""
        origin_value = origin.value if origin is not None else None
        await db.insert(
            "security_permissions", "feature_name, tool_name, level, reason, origin",
            (feature_name, tool_name, level.value, reason, origin_value), conflict="feature_name, tool_name",
            assignments=(
                "level = excluded.level, reason = excluded.reason, origin = excluded.origin, "
                "updated_at = CURRENT_TIMESTAMP"
            ),
        )
        if aliases:
            placeholders = ",".join("?" for _ in aliases)
            await db.update(
                "security_permissions", "level = ?, reason = ?, origin = ?, updated_at = CURRENT_TIMESTAMP",
                (level.value, reason, origin_value), f"feature_name IN ({placeholders}) AND tool_name = ?",
                (*aliases, tool_name),
            )
            await self._record_legacy_proxy_revisions(db, aliases, tool_name)

    async def preview_permission_changes(
        self, feature: str, changes: dict[str, str],
    ) -> PermissionPlan:
        """Freeze registered rows and effective levels without holding a lock over chat."""
        if not isinstance(changes, dict) or not changes or len(changes) > 32:
            raise PermissionChangeRefused("Supply 1 to 32 explicit tool permissions.")
        proposed = {}
        for name, level in changes.items():
            if not isinstance(name, str) or not name or not isinstance(level, str):
                raise PermissionChangeRefused("Use exact tool names and permission levels.")
            try:
                proposed[name] = PermissionLevel(level)
            except ValueError:
                raise PermissionChangeRefused("Unknown permission level.") from None
            if proposed[name] is PermissionLevel.SESSION:
                raise PermissionChangeRefused("Choose a persistent permission level.")
        async with self._database.transaction() as db:
            return await self._permission_plan(db, feature, proposed)

    async def _permission_plan(
        self, db: PermissionTransaction, feature: str, proposed: dict[str, PermissionLevel],
    ) -> PermissionPlan:
        if db.hosted:
            revision = next(self._auto_sequence)
            self._publish_global_auto_always(revision, await self._read_global_auto_always(db))
        variants = self.feature_name_variants(feature)
        try:
            _require_editable_permission_group(variants)
        except RetiredPermissionGroupError as error:
            raise PermissionChangeRefused(str(error)) from error
        aliases = tuple(sorted(variants))
        groups = ",".join("?" for _ in aliases)
        tools = ",".join("?" for _ in proposed)
        stored = await db.select(
            "security_permissions", "feature_name, tool_name, level, origin",
            f"feature_name IN ({groups}) AND tool_name IN ({tools})",
            (*aliases, *proposed), tail="ORDER BY feature_name",
        )
        rows = {name: {} for name in proposed}
        origins = {name: [] for name in proposed}
        for owner, name, level, origin in stored:
            origins[name].append(origin)
            try:
                rows[name][owner] = PermissionLevel(level)
            except ValueError:
                raise PermissionChangeRefused("A stored permission level is invalid.") from None
        edits = []
        for name, level in proposed.items():
            levels = rows[name]
            if feature not in levels or (feature, name) not in self._registered_defaults:
                raise PermissionChangeRefused("Choose registered tools on the named feature.")
            enforced = self._registered_defaults[feature, name]
            if enforced is not None and level not in _HARDENED_PRESERVED_LEVELS[enforced]:
                raise PermissionChangeRefused(
                    f"{name} cannot persist that level under its {enforced.value} registration policy."
                )
            edits.append(PermissionEdit(
                name, tuple(levels.items()), level, enforced,
                self._apply_global_auto_mode(_resolve_levels(list(levels.values()))),
                self._apply_global_auto_mode(level),
                tuple(origins[name]),
            ))
        plan = PermissionPlan(feature, aliases, self.get_global_auto_mode_scope(), tuple(edits), self.owner_scope)
        self._check_permission_context(plan)
        return plan

    def _check_permission_context(self, plan: PermissionPlan) -> None:
        if self.get_global_auto_mode_scope() != plan.global_auto or (
            tuple(sorted(self.feature_name_variants(plan.feature))) != plan.aliases
        ) or any(
            self._registered_defaults.get((plan.feature, edit.tool)) != edit.enforced_default
            for edit in plan.edits
        ):
            raise PermissionChangeRefused("The permission policy changed. Ask again.")
        if any(f"{owner}.{edit.tool}" in self._session_overrides
               for owner in plan.aliases for edit in plan.edits):
            raise PermissionChangeRefused(
                "A temporary permission is active. Resolve the session override first."
            )

    async def apply_permission_changes(
        self, plan: PermissionPlan, context: dict, *, validate: Callable[[], None],
    ) -> None:
        """Compare and commit a reviewed batch with its target audit in one transaction."""
        proposed = {edit.tool: edit.proposed for edit in plan.edits}
        async with self._audit_writer() as db:
            observed = await self._permission_plan(db, plan.feature, proposed)
            if observed != plan:
                raise PermissionChangeRefused("Permissions changed during review. Ask again.")
            validate()
            for edit in plan.edits:
                await self._write_permission(
                    db, plan.feature, edit.tool, edit.proposed,
                    "Sovereign-approved peer permission change", list(plan.aliases), None,
                )
            applied = await self._permission_plan(db, plan.feature, proposed)
            for original, edit in zip(plan.edits, applied.edits, strict=True):
                if (
                    tuple(owner for owner, _ in original.rows) != tuple(owner for owner, _ in edit.rows)
                    or any(level != edit.proposed for _, level in edit.rows)
                    or any(origin is not None for origin in edit.origins)
                    or edit.effective != original.effective_after
                ):
                    raise PermissionChangeRefused("The permission change could not be verified.")
            await self._insert_decision(
                db, plan.feature, "kestrel_admin_set_permissions", PEER_PERMISSION_ACTION,
                "applied", "once",
                summarize_args({**context, "changes": plan.preview()}, max_length=APPROVAL_PREVIEW_LIMIT),
            )
            # The host may replace a peer or change in-memory policy during database I/O.
            self._check_permission_context(plan)
            validate()


    async def set_feature_permission(
        self,
        feature_name: str,
        level: PermissionLevel,
        reason: Optional[str] = None,
    ) -> None:
        """
        Set all tools in a feature to the same level (bulk update).

        Args:
            feature_name: Name of the feature
            level: Permission level to set for all tools
            reason: Optional reason for the permission change

        Raises:
            UnknownFeatureError: If no permission-tree group matches
                ``feature_name`` under any casing/alias variant. Previously
                this path silently no-oped on an alias spelling (e.g.
                ``task_feature`` for ``TaskFeature``) yet still logged success,
                leaving the operator's intended control absent (F253).
        """
        # Resolve the target group with the SAME casing/alias resolution the
        # read path uses, so an alias spelling (``task_feature``) matches the
        # canonical tree group (``TaskFeature``) instead of finding nothing.
        variants = self.feature_name_variants(feature_name)
        _require_editable_permission_group(variants)
        tree = await self.get_permission_tree()
        feature = next((f for f in tree if f.feature_name in variants), None)

        if feature is None:
            # No group matched — refuse loudly rather than confirm a control
            # that was never written.
            raise UnknownFeatureError(
                f"Unknown feature '{feature_name}': no registered permission "
                "group matches under any casing/alias variant. Nothing was "
                "persisted."
            )

        # Write rows under the CANONICAL spelling the tree exposes, not the
        # (possibly aliased) spelling the caller passed.
        canonical_name = feature.feature_name
        for tool in feature.tools:
            await self.set_permission(
                canonical_name,
                tool.tool_name,
                level,
                scope="always",
                reason=reason,
                operator_edit=True,
            )

        logger.info(f"Set feature permission: {canonical_name} = {level.value}")

    async def get_permission_tree(self) -> List[FeaturePermissions]:
        """
        Get full hierarchical permission tree for UI.

        Returns all features and their tools with current permission levels,
        including rollup states for display.

        Returns:
            List of FeaturePermissions with tools and rollup states
        """
        async with self._database.transaction() as db:
            rows = await db.records(
                "security_permissions", "feature_name, tool_name, level, reason, created_at, updated_at",
                tail="ORDER BY feature_name, tool_name",
            )

        # Group by feature
        features_dict: Dict[str, List[ToolPermission]] = {}

        for row in rows:
            feature_name = row["feature_name"]
            tool = ToolPermission(
                feature_name=feature_name,
                tool_name=row["tool_name"],
                level=PermissionLevel(row["level"]),
                reason=row["reason"],
                created_at=row["created_at"],
                updated_at=row["updated_at"],
            )

            # Apply session override if present
            key = f"{feature_name}.{tool.tool_name}"
            if key in self._session_overrides:
                tool.level = self._session_overrides[key]

            if feature_name not in features_dict:
                features_dict[feature_name] = []
            features_dict[feature_name].append(tool)

        return [
            FeaturePermissions(feature_name=name, tools=tools)
            for name, tools in features_dict.items()
        ]

    def mark_dispatch_entry(self, tool_name: str) -> None:
        """Record that ``tool_name`` is a feature-as-subagent DISPATCH entry.

        The audit table cannot tell a dispatch envelope from a tool call by
        inspection, and it needs to: an envelope records what a task ASKED FOR,
        the inner rows record what was DONE, and a read-back that confuses them
        reports a request as prior work (#3107).

        Labelling by hook event was not enough. ``orchestrator_engine`` fires
        PRE_SUBAGENT_CALL for the dispatch AND a second PRE_TOOL_USE around
        ``execute_as_subagent`` with the same arguments — deliberately, so
        PRE_TOOL_USE-only hooks see chat-path and inline-path dispatches alike
        (PR #1385). Only the first carries the dispatch event, so a rule keyed
        on the event misses the second by construction.

        This is keyed on the NAME instead, which both rows share and which the
        feature itself declares at registration. The name goes into the
        in-memory set for this boot AND, durably, into the
        ``security_dispatch_entries`` table (flushed eagerly here, and on the
        next read): the audit log outlives the feature list, so a name that
        ever denoted a dispatch entry must keep filtering after its feature is
        removed or renamed — the in-memory set alone lost that (round 28
        review corrected the earlier claim that no durable record was needed).
        """
        if tool_name:
            self._dispatch_entries.add(tool_name)
            self._dispatch_entries_dirty.add(tool_name)
            # Durability cannot wait for the first search. A feature that
            # writes envelope rows, is then removed, and whose process restarts
            # before anyone searches would lose the name entirely — and its
            # historical REQUESTS would start reading as prior actions, which
            # is the failure this table exists to prevent. Flushed on a task so
            # registration stays synchronous; the read path still syncs, so a
            # lost task degrades to the old behaviour rather than an error.
            try:
                task = asyncio.get_running_loop().create_task(
                    self.sync_dispatch_entries()
                )
                self._dispatch_flush_tasks.add(task)
                task.add_done_callback(self._dispatch_flush_tasks.discard)
            except RuntimeError:
                # No loop (sync construction in a test): the read path flushes.
                pass

    @property
    def dispatch_entries(self) -> frozenset:
        """Tool names registered as feature-as-subagent dispatch entries."""
        return frozenset(self._dispatch_entries)

    async def sync_dispatch_entries(self) -> frozenset:
        """Persist names marked this boot, then return the FULL durable set.

        The union matters, not this boot's list: a feature removed or renamed
        since the rows were written is absent from the live feature map but its
        envelope rows are still in the audit log, and an exclusion built only
        from what is loaded now would stop covering them.
        """
        # Only retire names from this snapshot after a successful commit.
        pending = sorted(self._dispatch_entries_dirty)
        async with self._database.transaction(write=bool(pending)) as db:
            await db.register_dispatch_entries(pending)
            rows = await db.select("security_dispatch_entries", "tool_name")
        self._dispatch_entries_dirty.difference_update(pending)
        self._dispatch_entries.update(r[0] for r in rows)
        return frozenset(self._dispatch_entries)

    async def register_tool(
        self,
        feature_name: str,
        tool_name: str,
        default_level: PermissionLevel = PermissionLevel.ASK,
        *,
        hardened: bool = False,
    ) -> None:
        """
        Register a tool with default permission (if not already registered).

        Called when features are loaded to ensure all tools are in the tree.

        Args:
            feature_name: Name of the feature
            tool_name: Name of the tool
            default_level: Default permission level (default: ASK)
            hardened: When True, ``default_level`` is an enforced static or
                contributed rail rather than a first-registration default. In
                addition to the usual insert-if-missing, incompatible existing
                rows for this tool (across every casing/alias variant) are
                migrated to it. Explicit harder operator rails are preserved;
                static ALLOW migrations retain their reviewed upgrade policy.
                This is what closes the
                F203 upgrade gap (#2093): an agent that already persisted a
                permissive ``ALLOW`` row for a destructive memory tool under
                the old feature-level default would otherwise keep bypassing
                approval forever, because plain registration is INSERT-OR-IGNORE
                and ``get_permission`` returns persisted rows before defaults.
        """
        async with self._database.transaction(write=True) as db:
            if hardened:
                # Force-upgrade incompatible pre-existing rows (any casing /
                # alias variant) while preserving the reviewed harder choices
                # for this target. The explicit table avoids reusing the
                # unrelated legacy-alias winner ranking.
                try:
                    preserved = [
                        level.value
                        for level in _HARDENED_PRESERVED_LEVELS[default_level]
                    ]
                except KeyError as exc:
                    raise RuntimeError(
                        "Permission hardening vocabulary is incomplete; "
                        f"cannot register {default_level!r}"
                    ) from exc
                names = sorted(self.feature_name_variants(feature_name))
                name_placeholders = ",".join(["?"] * len(names))
                preserved_placeholders = ",".join(["?"] * len(preserved))
                await db.update(
                    "security_permissions", "level = ?, origin = ?, updated_at = CURRENT_TIMESTAMP",
                    (default_level.value, PermissionOrigin.REGISTERED_DEFAULT.value),
                    f"feature_name IN ({name_placeholders}) AND tool_name = ? "
                    f"AND level NOT IN ({preserved_placeholders})", (*names, tool_name, *preserved),
                )
            await db.insert(
                "security_permissions", "feature_name, tool_name, level, origin",
                (feature_name, tool_name, default_level.value, PermissionOrigin.REGISTERED_DEFAULT.value),
                ignore=True,
            )
        self._registered_defaults[feature_name, tool_name] = default_level if hardened else None

    async def log_decision(
        self,
        feature_name: str,
        tool_name: str,
        action: str,
        decision: str,
        user_choice: Optional[str] = None,
        args_summary: Optional[str] = None,
        *,
        grant: Optional[ToolGrant] = None,
    ) -> int:
        """
        Log a permission decision to the audit log.

        Args:
            feature_name: Name of the feature
            tool_name: Name of the tool
            action: Action type (e.g., "tool_execution", "permission_change")
            decision: Decision made (e.g., "allowed", "denied", "user_approved")
            user_choice: User's choice if they were asked (once/session/always)
            args_summary: Summary of tool arguments (truncated for privacy)
            grant: The stored row that resolved a declared inner gate (#4737),
                written to the row's ``grant_key``, ``grant_level`` and
                ``grant_source``. None leaves all three NULL.
        """
        async with self._audit_writer() as db:
            row_id = await self._insert_decision(
                db, feature_name, tool_name, action, decision, user_choice, args_summary, grant,
            )

            return row_id

    def allows_raw_audit(self) -> bool:
        """Resolve the active policy on every use, including after a mode change."""
        return self._database.allows_raw_audit()

    @asynccontextmanager
    async def _audit_writer(self) -> AsyncIterator[PermissionTransaction]:
        # Acquire the shared gate before opening the storage transaction.
        async with self._database.audit_gate(), self._database.transaction(write=True) as db:
            yield db

    @asynccontextmanager
    async def _audit_reader(self) -> AsyncIterator[PermissionTransaction]:
        self._database.require_raw_audit()
        async with self._database.audit_gate(), self._database.transaction(readonly=True) as db:
            self._database.require_raw_audit()
            yield db
        self._database.require_raw_audit()

    async def _insert_decision(
        self, db: PermissionTransaction, feature_name: str, tool_name: str, action: str,
        decision: str, user_choice: str | None, args_summary: str | None,
        grant: Optional[ToolGrant] = None,
    ) -> int:
        db.raw_audit = self.allows_raw_audit()
        if not db.raw_audit:
            args_summary = user_choice = None
        elif private_capability_tool_name(tool_name):
            args_summary = '{"_private_capability": true}'
        # Write an explicit canonical UTC ISO-8601 stamp rather than relying
        # on the column's CURRENT_TIMESTAMP default (which is space-separated,
        # offset-less, and sorts incorrectly against the ISO timestamps other
        # audit sources emit — F092).
        fields = self._DECISION_FIELDS
        values = (feature_name, tool_name, action, decision, user_choice, args_summary, utc_now_iso())
        values += (grant.key, grant.level, grant.source) if grant is not None else (None, None, None)
        if db.hosted:
            # Same masked projection as the SQLite scalar. Never fold unredacted input.
            fields += ", folded_args, folded_tool"
            values += (fold_stored_summary(args_summary), fold_stored_summary(tool_name))
        return await db.insert("security_audit_log", fields, values, returning=True)

    _DECISION_FIELDS = (
        "feature_name, tool_name, action, decision, user_choice, args_summary, created_at, "
        "grant_key, grant_level, grant_source"
    )
    _AUDIT_FIELDS = "id, " + _DECISION_FIELDS

    async def audit_row_count(self, since: str | None = None) -> int:
        """Count entries after the cursor without fetching any user content."""
        async with self._database.transaction(readonly=True) as db:
            if not since:
                return (await db.select("security_audit_log", "COUNT(*)"))[0][0]
            boundary = normalize_audit_timestamp(since)
            if not db.hosted:
                stamps = await db.select("security_audit_log", "created_at")
                return sum(normalize_audit_timestamp(stamp) > boundary for (stamp,) in stamps)
            rows = await db.select("security_audit_log", "COUNT(*)", "created_at > ?", (boundary,))
            return rows[0][0]

    async def audit_rows_for_anchor(self) -> list[dict]:
        """Raw, ordered input for the internal anchor. Preserve existing timestamp bytes."""
        async with self._audit_reader() as db:
            rows = await db.records("security_audit_log", self._AUDIT_FIELDS, tail="ORDER BY id")
        # Pre-grant anchors covered the original field set. Include all three
        # fields if any is populated so partial evidence cannot disappear.
        for row in rows:
            grant = _grant_fields(row)
            if all(value is None for value in grant.values()):
                for key in grant:
                    del row[key]
        return rows

    async def audit_decisions_since(self, cutoff: str) -> list[str]:
        """Expose decisions alone to the wellness checkpoint."""
        async with self._database.transaction(readonly=True) as db:
            boundary = normalize_audit_timestamp(cutoff)
            if not db.hosted:
                rows = await db.select("security_audit_log", "decision, created_at")
                return [decision for decision, stamp in rows if normalize_audit_timestamp(stamp) >= boundary]
            rows = await db.select("security_audit_log", "decision", "created_at >= ?", (boundary,))
        return [row[0] for row in rows]

    async def get_audit_log(self, limit: int = 50) -> List[Dict]:
        """
        Get recent audit log entries.

        Args:
            limit: Maximum number of entries to return

        Returns:
            List of audit log entries (most recent first)
        """
        async with self._audit_reader() as db:
            # Stable for legacy rows with mixed timestamp formats (F092).
            rows = await db.records(
                "security_audit_log", self._AUDIT_FIELDS, params=(limit,), tail="ORDER BY id DESC LIMIT ?",
            )

        return [
            {
                "id": row["id"],
                "feature": row["feature_name"],
                "tool": row["tool_name"],
                "action": row["action"],
                "decision": row["decision"],
                "user_choice": row["user_choice"],
                # Re-masked here too: this is the store's OTHER read path over
                # the same column (/api/security/audit), and "one door in the
                # store" is only true if both doors mask (round 17 review).
                "args_summary": remask_summary(row["args_summary"]),
                "timestamp": row["created_at"],
                **_grant_fields(row),
            }
            for row in rows
        ]

    def _match_predicate(
        self,
        needle: str,
        *,
        tool_name: Optional[str],
        days: Optional[int],
    ) -> Tuple[str, List[Any]]:
        """Build the WHERE clause for a match, and its parameters.

        One builder, so the page and its headroom row (the breadth signal
        ``search_audit_log`` reads instead of a count query) come from the
        same predicate and cannot disagree.
        """
        def _escape_like(text: str) -> str:
            """Neutralise LIKE metacharacters in a literal."""
            return (
                text.replace("\\", "\\\\")
                .replace("%", "\\%")
                .replace("_", "\\_")
            )

        def _like_prefix(text: str) -> str:
            """Match ``text`` and anything suffixed to it, e.g. ``.outcome``."""
            return _escape_like(text) + "%"

        def _like(text: str) -> str:
            # LIKE wildcards in the needle would silently widen the match — a
            # caller searching for a literal "%" must not get everything.
            return "%" + _escape_like(text) + "%"

        # Two problems with matching this column, and one answer to both.
        #
        # ``summarize_args`` persists ``json.dumps(...)`` output, and json.dumps
        # defaults to ensure_ascii=True — so a title stored from "Échec — café"
        # is on disk as "\u00c9chec \u2014 caf\u00e9". A LIKE built from the
        # literal query finds nothing for exactly the natural-language
        # fragments a caller reaches for; both real filings behind #3107
        # carried an em dash. And SQLite's built-in LOWER folds ASCII only, so
        # matching the ESCAPED form case-insensitively does not work either:
        # "É" and "é" escape to \u00c9 and \u00e9, which differ in a
        # character LOWER will not touch.
        #
        # So neither side is compared raw. ``py_fold`` (registered on the
        # connection) decodes the JSON escaping and casefolds, and both the
        # column and the needle go through it. Measured 2026-09-03 at about
        # 0.7 s for a full scan of 86,000 rows with an eighth of them
        # truncated (repair costs more than a parse), and under 2 s if every
        # row is — this table has no index for LIKE anyway.
        args, tool = (
            ("folded_args", "folded_tool") if self.owner_scope is not None
            else ("py_fold(args_summary)", "py_fold(tool_name)")
        )
        clauses = [
            f"({args} LIKE ? ESCAPE '\\' OR {tool} LIKE ? ESCAPE '\\')",
            # A dispatch is a REQUEST, not an action. ``SecurityHook`` also
            # runs on PRE_SUBAGENT_CALL, so a feature-as-subagent dispatch
            # writes a row carrying the whole task text — including, when the
            # dispatch is what reached this very tool, the search phrase
            # itself. Left in, the enclosing call returns as prior work and a
            # novel search reads as already done. Excluding dispatch envelopes
            # generally is the honest rule rather than a special case: what a
            # task ASKED for is not evidence of what was DONE, and the inner
            # tool rows are what record that.
            # COALESCE on every exclusion: the schema declares action and
            # tool_name without NOT NULL, and under three-valued logic
            # `NULL <> x`, `NULL NOT LIKE x` and `NULL NOT IN (...)` are all
            # NULL — the row silently leaves the corpus the caller believes it
            # searched (round 21 review). A NULL is "not the excluded value".
            "COALESCE(action, '') <> ?",
            # A search must never return its own act of searching. The security
            # hook writes its PRE_TOOL_USE row — carrying this very query inside
            # ``args_summary`` — BEFORE the tool body runs, so without this the
            # current invocation always matches itself: the no-match branch is
            # unreachable in production and a brand-new search reads as prior
            # work. That is exactly the failure this tool exists to prevent,
            # manufactured by the tool. Prefix match takes the paired
            # ``.outcome`` row with it.
            # ESCAPE is not optional here: the pattern escapes the literal
            # underscores in the tool name, and without declaring the escape
            # character SQLite reads "\\_" as backslash-then-wildcard and the
            # exclusion silently matches nothing.
            "COALESCE(tool_name, '') NOT LIKE ? ESCAPE '\\'",
        ]
        folded = _like(fold_query(needle))
        params: List[Any] = [
            folded, folded, SUBAGENT_DISPATCH_ACTION,
            # Escaped: SEARCH_TOOL_NAME contains underscores, and an unescaped
            # LIKE would treat each as "any character" — excluding unrelated
            # tools such as `security-audit-search-index` and making them
            # unfindable even with an exact tool_name filter. Same wildcard bug
            # already fixed for the query, still present in the exclusion.
            _like_prefix(SEARCH_TOOL_NAME),
        ]

        # ...and by NAME, which is what actually covers the case. The
        # orchestrator fires PRE_SUBAGENT_CALL for a dispatch AND a second
        # PRE_TOOL_USE around ``execute_as_subagent`` carrying the same
        # arguments, so only the first row gets the dispatch ACTION. Both name
        # the feature's dispatch entry, and that is the fact both share.
        dispatch_names = sorted(self._dispatch_entries)
        if dispatch_names:
            placeholders = ", ".join("?" for _ in dispatch_names)
            clauses.append(f"COALESCE(tool_name, '') NOT IN ({placeholders})")
            params.extend(dispatch_names)

        if tool_name:
            clauses.append("tool_name = ?")
            params.append(tool_name.encode("utf-8", "replace").decode("utf-8"))

        if days is not None:
            cutoff = datetime.now(timezone.utc) - timedelta(days=int(days))
            # created_at is ISO ("...T...+00:00") today, but legacy rows are
            # space-separated and offset-less (F092). Comparing the two forms as
            # text is wrong in a way that silently DROPS rows: " " (32) sorts
            # below "T" (84), so EVERY legacy row on the cutoff's own date
            # compares below an ISO cutoff regardless of the time it carries.
            # Normalize both to "YYYY-MM-DD HH:MM:SS" first.
            # An undated row (NULL or '' created_at — a documented real shape,
            # #2146/P9) cannot be proven out of the window; it stays in the
            # corpus like the two COALESCE'd exclusions above, rather than
            # silently leaving it (round 30 review).
            clauses.append(
                "(created_at IS NULL OR created_at = '' "
                "OR substr(replace(created_at, 'T', ' '), 1, 19) >= ?)"
            )
            params.append(cutoff.strftime("%Y-%m-%d %H:%M:%S"))

        return " AND ".join(clauses), params

    async def search_audit_log(
        self,
        query: str,
        *,
        tool_name: Optional[str] = None,
        days: Optional[int] = None,
        limit: int = 20,
    ) -> Tuple[List[Dict], bool]:
        """Return audit rows whose recorded call matches ``query`` (#3107).

        The sibling of :meth:`get_audit_log`, and deliberately not a variant of
        it. ``get_audit_log`` answers "what happened recently" and is what the
        operator's ``/api/security/audit`` page renders. This answers a
        different question — *"have I already done this?"* — which a listing
        cannot answer at all: the write that matters may be a hundred rows back,
        and the only handle the caller has on it is a description of the thing
        itself.

        That difference is what makes returning ``args_summary`` here
        defensible where returning it from an unbounded listing was not, and it
        holds only while the query is a description. ``limit`` is therefore
        fetched with ONE row of headroom and the caller is told whether that
        row existed. A separate COUNT could pass at the bound while the page
        query — on its own connection, so its own SQLite snapshot — saw more
        rows and returned their arguments anyway. One statement cannot
        disagree with itself.

        **A row is an AUTHORIZATION, not a completion.** The security hook logs
        at ``PRE_TOOL_USE``, so a row records that the call was allowed to run —
        including ``auto_denied`` and timed-out attempts. Callers must read
        ``decision`` rather than treating presence as proof the work happened.

        Args:
            query: Substring to look for. Must be non-empty after stripping.
            tool_name: Restrict to one tool (exact match).
            days: Only rows from the last N days.
            limit: Maximum rows returned, newest first.
        """
        self._database.require_raw_audit()
        needle = (query or "").strip()
        if not needle:
            return [], False

        # Durable union, not this boot's registrations: an envelope written by
        # a feature since removed must still be excluded.
        await self.sync_dispatch_entries()

        where, params = self._match_predicate(
            needle, tool_name=tool_name, days=days,
        )
        # One row of headroom: whether it came back IS the "too broad"
        # signal, read from the same statement rather than a racing COUNT.
        params.append(int(limit) + 1)

        async with self._audit_reader() as db:
            await db.enable_search(fold_stored_summary)
            rows = await db.records(
                "security_audit_log",
                self._DECISION_FIELDS,
                where, tuple(params), tail="ORDER BY id DESC LIMIT ?",
            )

        has_more = len(rows) > int(limit)
        rows = rows[: int(limit)]

        return [
            {
                "feature": row["feature_name"],
                "tool": row["tool_name"],
                "action": row["action"],
                "decision": row["decision"],
                "user_choice": row["user_choice"],
                # Re-masked HERE, in the store's own read path: the searchable
                # projection is masked (fold_stored_summary), and the row that
                # comes back must be the same text, whoever calls this. A
                # re-mask that lived only in the tool left the store
                # disagreeing with itself about its own rows, and the next
                # caller (an endpoint, another feature) would have leaked a
                # legacy row the tool had been hiding (round 14 review).
                # get_audit_log applies the same re-mask.
                "args_summary": remask_summary(row["args_summary"]),
                "timestamp": row["created_at"],
                **_grant_fields(row),
            }
            for row in rows
        ], has_more

    # ------------------------------------------------------------------
    # Auto-approve allowlist (Sovereign-curated, revocable)
    # ------------------------------------------------------------------

    async def list_auto_approve_rules(self) -> List[Dict]:
        """Return the dynamic (DB-backed) auto-approve rules."""
        async with self._database.transaction() as db:
            return await db.records(
                "auto_approve_rules", "id, agent, pattern, repo_scope, added_by, created_at",
                tail="ORDER BY created_at DESC, id DESC",
            )

    async def add_auto_approve_rule(
        self,
        *,
        pattern: str,
        repo_scope: str = "",
        agent: Optional[str] = None,
        added_by: Optional[str] = None,
    ) -> None:
        """Add (or no-op if duplicate) a Sovereign-curated allowlist rule.

        This is what the Mews "Approve-and-remember" button calls. Revoke
        by deleting the row (:meth:`remove_auto_approve_rule`).
        """
        async with self._database.transaction(write=True) as db:
            await db.insert(
                "auto_approve_rules", "agent, pattern, repo_scope, added_by",
                (agent, pattern, repo_scope, added_by), ignore=True,
            )
        logger.info(
            "auto_approve: remembered rule (agent=%s, repo=%s) added_by=%s",
            agent or "*", repo_scope or "*", added_by or "?",
        )

    async def remove_auto_approve_rule(self, rule_id: int) -> bool:
        """Revoke a dynamic rule. Returns True if a row was deleted."""
        async with self._database.transaction(write=True) as db:
            return await db.delete("auto_approve_rules", "id = ?", (rule_id,)) > 0

    async def log_auto_approve(
        self,
        *,
        agent_did: Optional[str],
        agent_name: Optional[str],
        feature_name: str,
        tool_name: str,
        command: str,
        pattern: str,
        repo_scope: str,
        rule_source: str,
    ) -> int:
        """Insert the phase-1 audit row; return its id for finalization.

        The row is written *before* the tool runs so an auto-approved
        invocation can never execute without an audit trail. ``exit_code``
        is filled in by :meth:`finalize_auto_approve` once the tool exits.
        """
        async with self._audit_writer() as db:
            db.raw_audit = self.allows_raw_audit()
            details = (agent_did, agent_name, command, pattern, repo_scope, rule_source)
            if not db.raw_audit:
                details = (None,) * len(details)
            return await db.insert(
                "auto_approve_audit",
                "feature_name, tool_name, agent_did, agent_name, command, pattern, repo_scope, rule_source",
                (feature_name, tool_name, *details),
                returning=True,
            )

    async def finalize_auto_approve(
        self, audit_id: int, exit_code: int
    ) -> None:
        """Stamp the real exit code + completion time on a phase-1 row."""
        async with self._database.transaction(write=True) as db:
            await db.update(
                "auto_approve_audit", "exit_code = ?, completed_at = CURRENT_TIMESTAMP", (exit_code,),
                "id = ? AND completed_at IS NULL", (audit_id,),
            )

    async def get_auto_approve_audit(self, limit: int = 50) -> List[Dict]:
        """Recent auto-approve audit rows (most recent first)."""
        async with self._audit_reader() as db:
            return await db.records(
                "auto_approve_audit", "id, agent_did, agent_name, feature_name, tool_name, command, "
                "pattern, repo_scope, rule_source, decision, exit_code, created_at, completed_at",
                params=(limit,), tail="ORDER BY created_at DESC, id DESC LIMIT ?",
            )

    def clear_session_overrides(self) -> None:
        """Clear session-scoped overrides and the session tier of global Auto.

        The persistent ("always") tier deliberately survives a session reset —
        that is the whole point of Always Auto. After this call the effective
        global Auto state falls back to whatever was persisted.
        """
        count = len(self._session_overrides)
        self._session_overrides.clear()
        self._global_auto_session = False
        logger.info(
            "Cleared %d session overrides; session-tier global Auto disabled "
            "(persistent Auto=%s)",
            count,
            self._global_auto_always,
        )

    def set_global_auto_mode(self, enabled: bool) -> None:
        """Enable or disable the *session* tier of global Auto mode.

        In-memory only; cleared on session reset. For the persistent tier use
        :meth:`set_global_auto_mode_scope`.
        """
        self._global_auto_session = bool(enabled)
        logger.warning(
            "Session-tier global security Auto mode %s",
            "enabled" if self._global_auto_session else "disabled",
        )

    async def set_global_auto_mode_scope(self, scope: str) -> None:
        """Set the effective global Auto tier.

        ``off``     — disable both tiers and clear the persisted flag.
        ``session`` — enable the in-memory tier; clear any persisted flag
                      (an explicit choice of "this session" downgrades Always).
        ``always``  — persist the flag so it survives session resets and
                      server restarts until explicitly turned off.
        """
        if scope not in ("off", "session", "always"):
            raise ValueError(
                f"Invalid global Auto scope '{scope}'. Use: off, session, always"
            )

        if scope == "off":
            # Withdraw local authority before waiting for storage. Neither
            # an older observation nor a late writer return may resurrect it.
            # A failed delete still raises and needs a persistent retry.
            self._global_auto_session = False
            self._auto_committed = next(self._auto_sequence)
            self._publish_global_auto_always(self._auto_committed, False)

        async with self._database.transaction(write=True) as db:
            if scope == "always":
                await db.insert(
                    "security_global_settings", "key, value", ("global_auto_always", "1"),
                    conflict="key", assignments="value = excluded.value, updated_at = CURRENT_TIMESTAMP",
                )
            else:
                await db.delete("security_global_settings", "key = ?", ("global_auto_always",))
            # Capture writer order while the DB still holds the owner lock.
            # Pool release can return in a different order than commit.
            revision = next(self._auto_sequence)
        if revision < self._auto_committed:
            return
        self._auto_committed = revision
        self._global_auto_session = scope == "session"
        enabled = scope == "always"
        # An intervening refresh may have seen the pre-commit value or a
        # newer write from another runtime. Resolve disagreement from storage
        # after releasing the writer lock. Never grant Auto while uncertain.
        conflict = self._auto_published > revision and self._global_auto_always != enabled
        self._publish_global_auto_always(next(self._auto_sequence), enabled and not conflict)
        if conflict:
            await self._load_global_auto_always()

        logger.warning("Global security Auto mode set to scope=%s", scope)

    def get_global_auto_mode(self) -> bool:
        """Return whether global Auto mode is effectively enabled (either tier)."""
        return self._global_auto_mode

    async def read_global_auto_mode_scope(self) -> str:
        """Read current persisted policy before presenting an effective tier."""
        await self._load_global_auto_always()
        return self.get_global_auto_mode_scope()

    def get_global_auto_mode_scope(self) -> str:
        """Return the effective global Auto tier: 'always', 'session', or 'off'."""
        if self._global_auto_always:
            return "always"
        if self._global_auto_session:
            return "session"
        return "off"

    @staticmethod
    async def _read_global_auto_always(db: PermissionTransaction) -> bool:
        rows = await db.select("security_global_settings", "value", "key = ?", ("global_auto_always",))
        return bool(rows) and rows[0][0] == "1"

    async def _load_global_auto_always(self) -> None:
        """Rehydrate the persistent global Auto tier from storage."""
        async with self._database.transaction() as db:
            revision = next(self._auto_sequence)
            enabled = await self._read_global_auto_always(db)
        self._publish_global_auto_always(revision, enabled)

    def _publish_global_auto_always(self, revision: int, enabled: bool) -> None:
        if revision <= self._auto_published:
            return
        self._auto_published = revision
        self._global_auto_always = enabled
        if self._global_auto_always and not self._initialized:
            logger.warning("Persistent global security Auto mode rehydrated (always)")

    def __repr__(self) -> str:
        return (
            f"PermissionStore(db={self.db_path}, "
            f"session_overrides={len(self._session_overrides)}, "
            f"global_auto_mode={self._global_auto_mode})"
        )
