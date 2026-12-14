"""Doctrine bundle hashing, anchoring, and verification.

The doctrine bundle is the operative-doctrine companion to the
constitution. Where the constitution is a single anchored document
covering identity-level rules, the doctrine bundle covers the
broader corpus the agent operates under at every COGNITION turn:

  - The Tortoise Doctrine (``docs/TORTOISE_DOCTRINE.md``) — engineering
    doctrine governing how work happens (one source of truth, fix root
    causes, etc.).
  - ``AGENTS.md`` (repo root) — project conventions and agent-facing
    instructions.
  - Any additional file the operator declares in
    ``agent_node.properties["doctrine_anchored_paths"]`` (extensibility
    hook).
  - ``BootstrapLoader.load()`` files (AGENTS.md, SOUL.md, TOOLS.md, etc.)
    that the existing system-prompt assembly already injects.

Today the constitution has an anchored hash and a periodic audit catches
filesystem tampering. The bundle does NOT — a hostile filesystem write to
``AGENTS.md`` changes operative doctrine without tripping safe mode.
``docs/TORTOISE_DOCTRINE.md`` isn't even in the in-agent system prompt
today, only standalone-Talon pulls it in. This module fixes both gaps.

Design source: ``docs/architecture/CONSTITUTION_INJECTION.md`` v1.4 §2.

Key invariants:

* The bundle hash is deterministic given the same files in the same
  order. ``compute_doctrine_bundle_hash`` orders anchored files in
  caller-specified order (the function is total: garbage-in → hash-out;
  semantic ordering is the caller's responsibility) and BootstrapLoader
  files in ``OrderedDict`` insertion order (matches how
  ``BootstrapLoader.load()`` returns them).

* Verification compares a freshly-computed hash against the agent's
  anchored hash. Mismatch → ``DoctrineBundleDriftError`` with
  diagnostic information. The dispatcher (chunk 1G) catches and emits
  ``Status.DROPPED_VALIDATION`` with ``error="doctrine_bundle_drift"``;
  the periodic audit cycle (existing ``ConstitutionMixin._maybe_audit``)
  is unchanged — this is per-dispatch granularity, not replacement.

* Re-anchoring is an explicit ratification path (``reanchor_doctrine_bundle``)
  parallel to ``ConstitutionMixin.reanchor_constitution`` — the caller
  must provide the expected hash prefix proving they know what they are
  blessing. No silent re-anchor.

This module is sovereign-only (uses ``self.storage``, requires an
``agent_node`` shape). The shared loader that Talon will eventually
consume (epic Phase 3) extracts a subset into the SDK; that's a separate
chunk.
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections import OrderedDict
from dataclasses import dataclass
from dataclasses import field
from dataclasses import replace
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from os.path import realpath
from typing import Any, List, Optional, Tuple

from kestrel_sovereign.storage.privacy_wrapper import (
    PrivacyViolationError,
    _resolve_durable_persistence_gate,
    acquire_control_plane_capability,
    is_valid_doctrine_input_roles,
    optional_durable_persistence_gate,
)
from kestrel_sovereign.storage.async_graph_store import NodeSwapResult
from kestrel_sovereign.storage.db.interface import TransactionError
from kestrel_sovereign.execution_custody import is_execution_control_error
from kestrel_sovereign.source_identity import (
    read_file_identity as _read_doctrine_identity,
    read_regular_file_identity as _read_ratifiable_identity,
    verified_source_target as _verified_doctrine_target,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class DoctrineBundleError(Exception):
    """Base class for doctrine-bundle errors."""


class DoctrineBundleAnchorConflict(DoctrineBundleError):
    """The first anchor lost a compare-and-swap race."""


class DoctrineBundleDriftError(DoctrineBundleError):
    """The freshly-computed bundle hash does not match the anchored hash.

    The dispatcher catches this and emits ``Status.DROPPED_VALIDATION``
    with ``error="doctrine_bundle_drift"`` rather than entering safe
    mode (safe mode is reserved for constitution-level tampering, which
    is a deeper attack and is handled by ``ConstitutionMixin``).
    """

    def __init__(
        self,
        *,
        anchored_hash: str,
        live_hash: str,
        anchored_files: List[str],
        diagnostic: str = "",
    ):
        self.anchored_hash = anchored_hash
        self.live_hash = live_hash
        self.anchored_files = anchored_files
        self.diagnostic = diagnostic
        super().__init__(
            f"Doctrine bundle drift: anchored={anchored_hash[:16]}... "
            f"live={live_hash[:16]}... "
            f"({len(anchored_files)} files; {diagnostic})"
        )


class DoctrineBundleNotAnchoredError(DoctrineBundleError):
    """No bundle has been anchored yet for this agent.

    Raised by ``verify_doctrine_bundle`` when there is no anchored hash
    on the agent identity node. The first call to
    ``anchor_doctrine_bundle`` resolves this; the dispatcher MAY treat
    a missing anchor as a non-blocking warning during agent bootstrap.
    """


# ---------------------------------------------------------------------------
# Hashing
# ---------------------------------------------------------------------------


# Property keys on the agent identity node. Kept central so refactors
# update one place.
PROP_BUNDLE_HASH = "doctrine_bundle_hash"
PROP_BUNDLE_FILES = "doctrine_bundle_files"
PROP_BUNDLE_INPUT_ROLES = "doctrine_bundle_input_roles"
PROP_BUNDLE_ANCHORED_AT = "doctrine_bundle_anchored_at"
PROP_BUNDLE_ANCHORED_PATHS = "doctrine_anchored_paths"
PROP_BUNDLE_REANCHOR = "doctrine_bundle_reanchor"
PROP_BUNDLE_REANCHOR_HISTORY = "doctrine_bundle_reanchor_history"

# Default anchored doctrine files. Each path is repo-relative; the
# caller resolves to absolute via ``project_root``. The order MATTERS
# for the bundle hash — keeping it explicit so future appends don't
# silently shift hashes for existing agents.
LEGACY_CONSTITUTION_MIRROR_PATH = "docs/principles/KESTREL_CONSTITUTION.md"
HISTORICAL_CONSTITUTION_MIRROR_PATH = "doctrine/constitutions/v1/KESTREL_CONSTITUTION.md"
# Independent pin of the complete #4220 navigation wrapper, not its runtime hash.
# Only an existing receipt matching the entire historical bundle permits its alias.
LEGACY_READER_WRAPPER_SHA256 = "b539c29f8950c1ed41a8f300ffce90e71b8ed09bf39f3e756e0e2ab07f787a0d"
LEGACY_READER_WRAPPER_SHA256_FORMS = frozenset({
    LEGACY_READER_WRAPPER_SHA256,
    "2dfc0fd4607339a42b304cd5d42535916a7f56d6b274091b7b70eeb87816db00",  # Git core.autocrlf checkout
})

DEFAULT_ANCHORED_PATHS: List[str] = [
    HISTORICAL_CONSTITUTION_MIRROR_PATH,
    "docs/TORTOISE_DOCTRINE.md",
    "AGENTS.md",
]
NON_INJECTED_ANCHORED_DOCTRINE_NAMES = frozenset({"KESTREL_CONSTITUTION.md"})


@dataclass(frozen=True)
class DoctrineBundleSnapshot:
    """The output of ``compute_doctrine_bundle_hash``.

    A snapshot binds a hash to the exact list of files that contributed
    to it, in order. Anchoring stores the hash + file list; verification
    resolves current defaults and operator extras and compares hashes. Stored
    file paths remain the original audit evidence, not a replay instruction.
    """

    hash: str
    files: List[str]  # ordered, exactly what went into the hash
    total_bytes: int
    source_targets: List[str] = field(default_factory=list, compare=False)


def _file_section(path: Path, name: str, content: bytes) -> bytes:
    """Compute a single file's contribution to the bundle, with explicit
    fences so the bundle is robust against file-content collision.

    Each section is::

        --- BEGIN <name> (sha256=<file-hash>) ---\\n
        <content bytes>
        \\n--- END <name> ---\\n

    Including the per-file sha256 in the BEGIN line means an attacker
    cannot make two different file contents produce the same bundle by
    inserting fence-mimicking strings inside them.
    """
    file_sha = hashlib.sha256(content).hexdigest()
    header = f"--- BEGIN {name} (sha256={file_sha}) ---\n".encode("utf-8")
    footer = f"\n--- END {name} ---\n".encode("utf-8")
    return header + content + footer


def compute_doctrine_bundle_hash(
    *,
    anchored_files: List[Path],
    bootstrap_files: OrderedDict[str, str],
) -> DoctrineBundleSnapshot:
    """Compute the deterministic hash of the doctrine bundle.

    Args:
        anchored_files: List of absolute paths to anchored-doctrine
            files in caller-determined order. Files that don't exist on
            disk are SKIPPED (not an error) — this matches the existing
            ``ConstitutionMixin`` pattern of trying multiple paths and
            using the first that resolves. The skipped path is NOT
            included in the snapshot's ``files`` list.
        bootstrap_files: ``OrderedDict[name, content]`` as returned by
            ``BootstrapLoader.load()``. The order is preserved (the
            loader's insertion order is what gets hashed).

    Returns:
        DoctrineBundleSnapshot with the hash, the ordered list of files
        that actually contributed, and total byte size.
    """
    contents, targets = _read_anchored_files(anchored_files)
    return _hash_doctrine_contents(
        contents, bootstrap_files, source_targets=targets,
    )


def doctrine_input_roles(
    snapshot: DoctrineBundleSnapshot,
    bootstrap_files: OrderedDict[str, str],
    *,
    project_root: Path,
    extra_paths: Optional[List[str]],
    bootstrap_sources: Optional[dict[str, str]] = None,
    resolved_paths: Optional[List[Path]] = None,
) -> dict[str, Any]:
    """Record the checkout root and exact source of each receipt entry.

    ``resolved_paths`` is the checkout selection already resolved from
    ``project_root`` and ``extra_paths``; without it they are resolved here.
    """
    names = list(bootstrap_files)
    if names and snapshot.files[-len(names):] != names:
        raise DoctrineBundleError("Doctrine snapshot does not match loaded bootstrap inputs")
    checkout = list(snapshot.files[:len(snapshot.files) - len(names)])
    paths = (
        resolved_paths if resolved_paths is not None
        else resolve_anchored_paths(project_root=project_root, extra_paths=extra_paths)
    )
    defaults: List[str] = []
    extras: List[str] = []
    cursor = 0
    for position, path in enumerate(paths):
        if cursor < len(checkout) and checkout[cursor] == str(path):
            (defaults if position < len(DEFAULT_ANCHORED_PATHS) else extras).append(str(path))
            cursor += 1
    if cursor != len(checkout):
        raise DoctrineBundleError("Doctrine snapshot does not match resolved checkout inputs")
    targets = snapshot.source_targets
    if targets and len(targets) != len(checkout):
        raise DoctrineBundleError("Doctrine source targets do not match checkout inputs")
    sources = bootstrap_sources or {name: f"in-memory:{name}" for name in names}
    if set(sources) != set(names) or any(not sources[name] for name in names):
        raise DoctrineBundleError("Doctrine bootstrap sources do not match loaded inputs")
    roles = {
        "anchored_files": checkout,
        "bootstrap_names": names,
        "checkout_root": str(_absolute_doctrine_path(project_root)),
        "default_files": defaults,
        "extra_files": extras,
        "bootstrap_sources": [sources[name] for name in names],
        **({"source_targets": list(targets)} if targets else {}),
    }
    if not is_valid_doctrine_input_roles(roles):
        raise DoctrineBundleError(
            "Doctrine input provenance is not valid for durable identity storage"
        )
    return roles


def doctrine_candidate_source_token(
    snapshot: DoctrineBundleSnapshot,
    bootstrap_files: OrderedDict[str, str],
    *,
    project_root: Path,
    extra_paths: Optional[List[str]],
    bootstrap_sources: Optional[dict[str, str]] = None,
    bootstrap_source_pairs: Optional[dict[str, tuple[str, Optional[str]]]] = None,
    resolved_paths: Optional[List[Path]] = None,
) -> str:
    """Bind a candidate hash to the exact paths shown in its preview."""
    source_pairs = (
        bootstrap_source_pairs
        if bootstrap_source_pairs is not None
        else {
            name: ((bootstrap_sources or {}).get(name, f"in-memory:{name}"), None)
            for name in bootstrap_files
        }
    )
    if set(source_pairs) != set(bootstrap_files):
        raise DoctrineBundleError("Bootstrap source pairs do not match loaded inputs")
    payload = {
        "hash": snapshot.hash,
        "files": snapshot.files,
        "roles": doctrine_input_roles(
            snapshot, bootstrap_files, project_root=project_root,
            extra_paths=extra_paths, bootstrap_sources=bootstrap_sources,
            resolved_paths=resolved_paths,
        ),
        "configured_extras": list(extra_paths or []),
        "bootstrap_source_pairs": [[name, *source_pairs[name]] for name in bootstrap_files],
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def bootstrap_sources_for_agent(
    agent: Any, bootstrap_files: OrderedDict[str, str],
) -> dict[str, str]:
    """Describe where each effective cached bootstrap input came from."""
    loader = _runtime_bootstrap_loader(agent)
    return _bootstrap_sources_for_loader(loader, bootstrap_files)


def bootstrap_source_pairs_for_agent(
    agent: Any, bootstrap_files: OrderedDict[str, str],
) -> dict[str, tuple[str, Optional[str]]]:
    """Capture paths and targets as separate values for token hashing."""
    return _bootstrap_source_pairs_for_loader(
        _runtime_bootstrap_loader(agent), bootstrap_files,
    )


def _bootstrap_source_pairs_for_loader(
    loader: Any, bootstrap_files: OrderedDict[str, str],
) -> dict[str, tuple[str, Optional[str]]]:
    resolved = loader._resolved_paths if loader is not None else {}
    targets = loader._resolved_targets if loader is not None else {}
    pairs = {
        name: (
            str(resolved.get(name) or f"in-memory:{name}"),
            str(targets[name]) if name in targets else None,
        )
        for name in bootstrap_files
    }
    if any(
        "\n" in value or "\r" in value
        for path, target in pairs.values()
        for value in (path, target)
        if value is not None
    ):
        raise DoctrineBundleError("Bootstrap source provenance is not valid")
    return pairs


def _bootstrap_sources_for_loader(
    loader: Any, bootstrap_files: OrderedDict[str, str],
) -> dict[str, str]:
    """Describe the source paths and targets captured by a loader."""
    sources: dict[str, str] = {}
    for name, (path, target) in _bootstrap_source_pairs_for_loader(
        loader, bootstrap_files,
    ).items():
        sources[name] = json.dumps([path, target], separators=(",", ":"))
    return sources


def bootstrap_source_display(encoded: str) -> str:
    """Show a structured source as a readable path and optional target."""
    try:
        path, target = json.loads(encoded)
    except (TypeError, ValueError):
        return encoded
    return f"{path} -> {target}" if target and target != path else path


@dataclass(frozen=True)
class RatifiableBootstrapSnapshot:
    """One effective loader state after checking its restart-time order."""

    files: OrderedDict[str, str]
    sources: dict[str, str]
    source_pairs: dict[str, tuple[str, Optional[str]]]
    intentional_omissions: set[str]
    rejected_names: set[str]
    render_failures: set[str]
    load_failures: set[str]
    config_loaded: bool
    canonical_soul_read_failed: bool
    file_order: List[str]
    durable_file_order: Optional[List[str]] = None


def _bootstrap_snapshot_now(agent: Any) -> RatifiableBootstrapSnapshot:
    """Copy content, source evidence and failure state without an await gap."""
    loader = _runtime_bootstrap_loader(agent)
    files = OrderedDict(loader.load())
    return RatifiableBootstrapSnapshot(
        files=files,
        sources=bootstrap_sources_for_agent(agent, files),
        source_pairs=bootstrap_source_pairs_for_agent(agent, files),
        intentional_omissions=loader.intentional_omissions,
        rejected_names=loader.rejected_names,
        render_failures=loader.render_failures,
        load_failures=loader.load_failures,
        config_loaded=loader.db_config_loaded,
        canonical_soul_read_failed=canonical_soul_read_failed_for_reanchor(agent),
        file_order=loader.file_order,
    )


async def ratifiable_bootstrap_snapshot(
    agent: Any,
) -> Optional[RatifiableBootstrapSnapshot]:
    """Read live inputs only when their order will survive a restart."""
    loader = _runtime_bootstrap_loader(agent)
    if loader is None:
        return None
    if not loader.db_config_loaded:
        raise DoctrineBundleError("Bootstrap configuration did not load; ratification refused")
    from kestrel_sovereign.features.contribution_runtime import (
        FeatureContributionRuntimeError,
    )

    first = _bootstrap_snapshot_now(agent)
    canonical_soul = await require_canonical_soul_for_reanchor(agent, first.files)
    try:
        durable_loader = await loader.loaded_from_durable_config()
    except (FeatureContributionRuntimeError, ValueError) as exc:
        raise DoctrineBundleError(
            f"Durable bootstrap configuration is invalid: {exc}"
        ) from exc
    if durable_loader is None:
        raise DoctrineBundleError("Durable bootstrap configuration could not be read")
    if first.file_order != durable_loader.file_order and not (
        first.rejected_names or first.load_failures or first.render_failures
    ):
        raise DoctrineBundleError(
            "Live bootstrap order differs from restart-time configuration; "
            "persist or undo the bootstrap change before ratification"
        )
    if canonical_soul is not None:
        content, source = canonical_soul
        durable_loader.set_effective_file("SOUL.md", content, source=source)
    async def require_renderers_ready(candidate_loader: Any) -> None:
        for name, section in loader._sections.items():
            if (
                name not in first.file_order
                or name not in candidate_loader.file_order
                or section.ratification_ready is None
            ):
                continue
            try:
                ready = await section.ratification_ready()
            except ValueError as exc:
                raise DoctrineBundleError(
                    f"Rendered bootstrap restart policy cannot be read: {name}: {exc}"
                ) from exc
            if not ready:
                raise DoctrineBundleError(
                    f"Rendered bootstrap state cannot be verified for restart: {name}; "
                    "restore its feature or disable the section durably before ratification"
                )

    await require_renderers_ready(durable_loader)
    try:
        refreshed_loader = await loader.loaded_from_durable_config()
    except (FeatureContributionRuntimeError, ValueError) as exc:
        raise DoctrineBundleError(
            f"Durable bootstrap configuration changed during ratification: {exc}"
        ) from exc
    if refreshed_loader is None:
        raise DoctrineBundleError("Durable bootstrap configuration could not be reread")
    if canonical_soul is not None:
        content, source = canonical_soul
        refreshed_loader.set_effective_file("SOUL.md", content, source=source)
    original_files = OrderedDict(durable_loader.load())
    refreshed_files = OrderedDict(refreshed_loader.load())
    if (
        durable_loader.file_order != refreshed_loader.file_order
        or original_files != refreshed_files
        or _bootstrap_source_pairs_for_loader(durable_loader, original_files)
        != _bootstrap_source_pairs_for_loader(refreshed_loader, refreshed_files)
        or durable_loader.rejected_names != refreshed_loader.rejected_names
        or durable_loader.load_failures != refreshed_loader.load_failures
        or durable_loader.render_failures != refreshed_loader.render_failures
    ):
        raise DoctrineBundleError(
            "Durable bootstrap inputs changed during ratification; request a fresh preview"
        )
    durable_loader = refreshed_loader
    await require_renderers_ready(durable_loader)
    for name, section in loader._sections.items():
        if (
            name in first.file_order
            and name in durable_loader.file_order
            and name not in first.render_failures
            and name not in first.load_failures
            and section.source_matches_loaded is not None
            and not section.source_matches_loaded()
        ):
            raise DoctrineBundleError(
                f"Rendered bootstrap source or projection is not current: {name}; "
                "repair and reload it before ratification"
            )
    fresh_rejected = durable_loader.rejected_names - first.rejected_names
    if fresh_rejected:
        raise DoctrineBundleError(
            "Fresh bootstrap load rejected a configured input: "
            + ", ".join(sorted(fresh_rejected))
        )
    fresh_failed = (
        durable_loader.load_failures | durable_loader.render_failures
    ) - (first.load_failures | first.render_failures)
    if fresh_failed:
        raise DoctrineBundleError(
            "Fresh bootstrap load failed for a configured input: "
            + ", ".join(sorted(fresh_failed))
        )
    durable_files = OrderedDict(durable_loader.load())
    durable_sources = _bootstrap_sources_for_loader(durable_loader, durable_files)
    durable_pairs = _bootstrap_source_pairs_for_loader(durable_loader, durable_files)
    if (
        first.files != durable_files
        or first.sources != durable_sources
        or first.source_pairs != durable_pairs
    ):
        raise DoctrineBundleError(
            "Loaded bootstrap inputs differ from a fresh durable load; "
            "reload or repair the bootstrap sources before ratification"
        )
    if first != _bootstrap_snapshot_now(agent):
        raise DoctrineBundleError(
            "Bootstrap inputs changed while preparing ratification; request a fresh preview"
        )
    return replace(first, durable_file_order=durable_loader.file_order)


def require_current_bootstrap_snapshot(
    agent: Any, snapshot: RatifiableBootstrapSnapshot,
) -> None:
    """Check that the live loader's cache still serves the validated inputs.

    Callers hold receipt-write locks or are about to report a write, so this
    never reads bootstrap sources: an invalidated cache is a change.
    """
    loader = _runtime_bootstrap_loader(agent)
    if (
        loader is None
        or not loader._loaded
        or _bootstrap_snapshot_now(agent) != replace(snapshot, durable_file_order=None)
    ):
        raise DoctrineBundleError(
            "Live bootstrap inputs or source paths changed after validation; "
            "request a fresh preview"
        )


def ratification_loader_kwargs(
    agent: Any, snapshot: Optional[RatifiableBootstrapSnapshot],
) -> dict[str, Any]:
    """Pass one captured loader state to candidate validation."""
    if snapshot is None:
        return {
            "intentionally_omitted_bootstrap_names": intentionally_omitted_bootstrap_names_for_reanchor(agent),
            "rejected_bootstrap_names": rejected_bootstrap_names_for_reanchor(agent),
            "failed_rendered_bootstrap_names": failed_rendered_bootstrap_names_for_reanchor(agent),
            "failed_bootstrap_names": failed_bootstrap_names_for_reanchor(agent),
            "bootstrap_config_loaded": bootstrap_config_loaded_for_reanchor(agent),
            "canonical_soul_read_failed": canonical_soul_read_failed_for_reanchor(agent),
            "durably_configured_bootstrap_names": None,
        }
    return {
        "intentionally_omitted_bootstrap_names": snapshot.intentional_omissions,
        "rejected_bootstrap_names": snapshot.rejected_names,
        "failed_rendered_bootstrap_names": snapshot.render_failures,
        "failed_bootstrap_names": snapshot.load_failures,
        "bootstrap_config_loaded": snapshot.config_loaded,
        "canonical_soul_read_failed": snapshot.canonical_soul_read_failed,
        "durably_configured_bootstrap_names": set(snapshot.durable_file_order or []),
    }


def _recorded_path_matches_expected(recorded: str, expected: Path) -> bool:
    """Match current absolute receipts and older cwd-relative receipts."""
    old = Path(recorded)
    target = _absolute_doctrine_path(expected)
    if old.is_absolute():
        return old == target
    return target.parts[-len(old.parts):] == old.parts


def _absolute_doctrine_path(path: Path) -> Path:
    """Anchor relative paths to cwd without erasing symlink traversal."""
    return path if path.is_absolute() else Path.cwd() / path


def compute_ratifiable_doctrine_bundle(
    *,
    project_root: Path,
    extra_paths: Optional[List[str]],
    bootstrap_files: OrderedDict[str, str],
    previously_anchored_files: Optional[List[str]] = None,
    previous_input_roles: Optional[dict[str, Any]] = None,
    intentionally_omitted_bootstrap_names: Optional[set[str]] = None,
    rejected_bootstrap_names: Optional[set[str]] = None,
    failed_rendered_bootstrap_names: Optional[set[str]] = None,
    failed_bootstrap_names: Optional[set[str]] = None,
    bootstrap_config_loaded: bool = True,
    canonical_soul_read_failed: bool = False,
    durably_configured_bootstrap_names: Optional[set[str]] = None,
    resolved_paths: Optional[List[Path]] = None,
) -> DoctrineBundleSnapshot:
    """Measure a candidate only when all required inputs can enter prompts.

    The ordinary reader tolerates missing or unreadable paths for historical
    receipts. Ratification must be stricter: it must never bless a digest made
    by silently omitting a required checkout file or an unreadable extra, and
    it reads each source as a regular file without blocking, so a FIFO or
    other special file is refused rather than awaited.
    ``resolved_paths`` is the selection already resolved from ``project_root``
    and ``extra_paths``; without it they are resolved here.
    """
    paths = (
        list(resolved_paths) if resolved_paths is not None
        else resolve_anchored_paths(project_root=project_root, extra_paths=extra_paths)
    )
    validate_doctrine_injection_names(paths)
    if not bootstrap_config_loaded:
        raise DoctrineBundleError("Bootstrap configuration did not load; ratification refused")
    if canonical_soul_read_failed:
        raise DoctrineBundleError(
            "Canonical SOUL resource could not be read; ratification refused"
        )
    if previously_anchored_files is not None and (
        not isinstance(previously_anchored_files, list)
        or any(not isinstance(path, str) for path in previously_anchored_files)
    ):
        raise DoctrineBundleError("Previously anchored doctrine file list is unreadable")
    previous_list = previously_anchored_files or []
    previously_anchored = set(previous_list)
    complete_roles = False
    if previous_input_roles is not None:
        role_keys = set(previous_input_roles) if isinstance(previous_input_roles, dict) else set()
        complete_roles = role_keys in ({
            "anchored_files", "bootstrap_names", "checkout_root",
            "default_files", "extra_files",
        }, {
            "anchored_files", "bootstrap_names", "checkout_root",
            "default_files", "extra_files", "bootstrap_sources",
        }, {
            "anchored_files", "bootstrap_names", "checkout_root",
            "default_files", "extra_files", "bootstrap_sources",
            "source_targets",
        })
        if (
            not isinstance(previous_input_roles, dict)
            or not (role_keys == {"anchored_files", "bootstrap_names"} or complete_roles)
            or any(
                not isinstance(previous_input_roles[key], list)
                or any(not isinstance(value, str) for value in previous_input_roles[key])
                for key in ("anchored_files", "bootstrap_names")
            )
            or previous_input_roles["anchored_files"]
            + previous_input_roles["bootstrap_names"] != previous_list
            or (complete_roles and (
                not isinstance(previous_input_roles["checkout_root"], str)
                or not previous_input_roles["checkout_root"]
                or any(
                    not isinstance(previous_input_roles[key], list)
                    or any(not isinstance(value, str) for value in previous_input_roles[key])
                    for key in ("default_files", "extra_files")
                )
                or previous_input_roles["default_files"]
                + previous_input_roles["extra_files"]
                != previous_input_roles["anchored_files"]
                or ("bootstrap_sources" in role_keys and (
                    not isinstance(previous_input_roles["bootstrap_sources"], list)
                    or len(previous_input_roles["bootstrap_sources"])
                    != len(previous_input_roles["bootstrap_names"])
                    or any(not isinstance(source, str) or not source
                           for source in previous_input_roles["bootstrap_sources"])
                ))
                or ("source_targets" in role_keys and (
                    not isinstance(previous_input_roles["source_targets"], list)
                    or len(previous_input_roles["source_targets"])
                    != len(previous_input_roles["anchored_files"])
                    or any(not isinstance(target, str) or not target
                           for target in previous_input_roles["source_targets"])
                ))
            ))
        ):
            raise DoctrineBundleError("Previous doctrine input roles do not match the anchor receipt")
        if complete_roles:
            old_root = Path(previous_input_roles["checkout_root"])
            if any(
                not any(_recorded_path_matches_expected(path, old_root / default)
                        for default in DEFAULT_ANCHORED_PATHS + [LEGACY_CONSTITUTION_MIRROR_PATH])
                for path in previous_input_roles["default_files"]
            ):
                raise DoctrineBundleError("Previous doctrine default source roles are unreadable")
        checkout_list = previous_input_roles["anchored_files"]
    else:
        checkout_list = previous_list
    # Receipt file order is defaults, configured extras, then bootstrap keys.
    # Consume the defaults that actually contributed: older receipts may be
    # partial, and a relative project root can record a checkout as AGENTS.md.
    cursor = 0
    previous_root = None
    matched_defaults = 0
    previous_archive_is_default = False
    ambiguous_archive_source = False

    def matches_configured_extra(recorded: Path, configured: str) -> bool:
        rel = Path(configured)
        if rel.is_absolute():
            return recorded == rel or (
                not recorded.is_absolute()
                and rel.parts[-len(recorded.parts):] == recorded.parts
            )
        return recorded.parts[-len(rel.parts):] == rel.parts

    def same_missing_leaf(left: Path, right: Path) -> bool:
        """Compare logical paths while preserving symlink traversal in parents."""
        return left == right or (
            left.parent.resolve(strict=False) / left.name
            == right.parent.resolve(strict=False) / right.name
        )

    def moved_extra_source(recorded: str) -> Path:
        """Rebase a recorded checkout source after the checkout root moves."""
        old = old_extra_source(recorded)
        if previous_root is None:
            return old
        try:
            relative = old.relative_to(previous_root)
        except ValueError:
            if complete_roles and previous_input_roles is not None:
                logical_root = Path(previous_input_roles["checkout_root"])
                targets = previous_input_roles.get("source_targets", [])
                for default, target in zip(
                    previous_input_roles["default_files"], targets,
                ):
                    try:
                        default_relative = Path(default).relative_to(logical_root)
                    except ValueError:
                        continue
                    physical = Path(target)
                    if physical.parts[-len(default_relative.parts):] != default_relative.parts:
                        continue
                    physical_root = physical.parents[len(default_relative.parts) - 1]
                    try:
                        relative = old.relative_to(physical_root)
                    except ValueError:
                        continue
                    break
                else:
                    return old
            else:
                return old
        return _absolute_doctrine_path(project_root) / relative

    def old_extra_source(recorded: str) -> Path:
        """A relative receipt may already include its relative checkout root."""
        old = Path(recorded)
        if old.is_absolute() or previous_root is None:
            return old
        try:
            old.relative_to(previous_root)
        except ValueError:
            return previous_root / old
        return old

    def matches_recorded_target(path: Path, recorded: str) -> bool:
        """Match both the original target and its moved-checkout equivalent."""
        for target in (Path(recorded), moved_extra_source(recorded)):
            if same_missing_leaf(path, target) or realpath(path) == realpath(target):
                return True
        return False

    for default in DEFAULT_ANCHORED_PATHS:
        if cursor >= len(checkout_list):
            break
        recorded = Path(checkout_list[cursor])
        suffixes = [Path(default).parts]
        if default == HISTORICAL_CONSTITUTION_MIRROR_PATH:
            suffixes.append(Path(LEGACY_CONSTITUTION_MIRROR_PATH).parts)
        matched_suffix = next(
            (suffix for suffix in suffixes if recorded.parts[-len(suffix):] == suffix),
            None,
        )
        if matched_suffix is None:
            continue
        if any(
            matches_configured_extra(recorded, extra)
            for extra in (extra_paths or [])
        ) and checkout_list.count(str(recorded)) == 1:
            # A partial receipt can begin with an extra whose basename is
            # AGENTS.md. It cannot establish the previous checkout root.
            if default == HISTORICAL_CONSTITUTION_MIRROR_PATH and (
                matched_suffix == Path(HISTORICAL_CONSTITUTION_MIRROR_PATH).parts
            ):
                ambiguous_archive_source = True
            continue
        if previous_root is not None and recorded != previous_root / default:
            continue
        cursor += 1
        matched_defaults += 1
        if default == HISTORICAL_CONSTITUTION_MIRROR_PATH and (
            matched_suffix == Path(HISTORICAL_CONSTITUTION_MIRROR_PATH).parts
        ):
            previous_archive_is_default = True
        if default == "AGENTS.md":
            previous_root = recorded.parent
        elif previous_root is None and default == "docs/TORTOISE_DOCTRINE.md":
            previous_root = recorded.parent.parent
        elif previous_root is None and default == HISTORICAL_CONSTITUTION_MIRROR_PATH:
            previous_root = recorded.parents[len(matched_suffix) - 1]
    for extra in extra_paths or []:
        if cursor >= len(checkout_list):
            break
        rel = Path(extra)
        recorded = Path(checkout_list[cursor])
        expected = rel if rel.is_absolute() else (
            previous_root / rel if previous_root is not None else None
        )
        if (
            previous_input_roles is None
            and len(recorded.parts) == 1
            and matches_configured_extra(recorded, extra)
        ):
            raise DoctrineBundleError(
                "Legacy doctrine receipt has an ambiguous bare checkout or "
                "bootstrap input; establish provenance before ratification"
            )
        if expected is not None and (
            recorded == expected
            or same_missing_leaf(expected, recorded)
            or (
                previous_root is not None
                and same_missing_leaf(expected, moved_extra_source(str(recorded)))
            )
        ):
            cursor += 1
    # Only a coherent full default prefix establishes the old checkout root.
    # Any one default-shaped path in a partial receipt may instead be an
    # extra that was later removed from configuration.
    previous_root_trusted = matched_defaults == len(DEFAULT_ANCHORED_PATHS)
    if previous_input_roles is None and "AGENTS.md" in previous_list[:cursor]:
        raise DoctrineBundleError(
            "Legacy doctrine receipt has an ambiguous AGENTS.md source; "
            "establish checkout versus bootstrap provenance before migrating the receipt"
        )
    prior_bootstrap = (
        previous_input_roles["bootstrap_names"]
        if previous_input_roles is not None else previous_list[cursor:]
    )
    recorded_checkout_extras = checkout_list
    if complete_roles:
        previous_root = Path(previous_input_roles["checkout_root"])
        previous_root_trusted = True
        recorded_checkout_extras = previous_input_roles["extra_files"]
        previous_archive_is_default = any(
            _recorded_path_matches_expected(
                path, previous_root / HISTORICAL_CONSTITUTION_MIRROR_PATH,
            ) for path in previous_input_roles["default_files"]
        )
        ambiguous_archive_source = False
    if (
        (previous_archive_is_default or ambiguous_archive_source)
        and Path(paths[0]).parts[-3:]
        == Path(LEGACY_CONSTITUTION_MIRROR_PATH).parts
    ):
        raise DoctrineBundleError(
            "Previously anchored archived first-edition Constitution is missing; "
            "the legacy mirror cannot replace it"
        )
    loaded_bootstrap = set(bootstrap_files)
    failed_rendered = failed_rendered_bootstrap_names or set()
    if failed_rendered:
        raise DoctrineBundleError(
            "Bootstrap section rendered a source failure: "
            + ", ".join(sorted(failed_rendered))
        )
    missing_bootstrap = [
        name for name in prior_bootstrap
        if name not in loaded_bootstrap
        and name not in (intentionally_omitted_bootstrap_names or set())
        and (
            durably_configured_bootstrap_names is None
            or name in durably_configured_bootstrap_names
            or name in (rejected_bootstrap_names or set())
            or name in (failed_bootstrap_names or set())
        )
    ]
    if missing_bootstrap:
        raise DoctrineBundleError(
            "Previously anchored bootstrap input did not load: "
            + ", ".join(sorted(missing_bootstrap))
        )
    if rejected_bootstrap_names:
        raise DoctrineBundleError(
            "Configured bootstrap input was rejected: "
            + ", ".join(sorted(rejected_bootstrap_names))
        )
    if failed_bootstrap_names:
        raise DoctrineBundleError(
            "Configured bootstrap input failed to load: "
            + ", ".join(sorted(failed_bootstrap_names))
        )
    contents: List[Tuple[Path, bytes]] = []
    source_targets: List[str] = []
    for position, path in enumerate(paths):
        try:
            content, opened_identity = _read_ratifiable_identity(path)
        except FileNotFoundError as exc:
            if position < len(DEFAULT_ANCHORED_PATHS):
                raise DoctrineBundleError(
                    f"Required checkout doctrine file is missing: {path}"
                ) from exc
            rel = Path((extra_paths or [])[position - len(DEFAULT_ANCHORED_PATHS)])
            if complete_roles:
                prior_targets = previous_input_roles.get("source_targets")
                target_offset = len(previous_input_roles["default_files"])
                recorded_extra = any(
                    same_missing_leaf(path, moved_extra_source(recorded))
                    or same_missing_leaf(
                        path, old_extra_source(recorded),
                    )
                    or (
                        prior_targets is not None
                        and matches_recorded_target(
                            path, prior_targets[target_offset + index],
                        )
                    )
                    or (
                        prior_targets is None
                        and matches_recorded_target(
                            path, realpath(old_extra_source(recorded)),
                        )
                    )
                    for index, recorded in enumerate(recorded_checkout_extras)
                )
            elif previous_root_trusted and previous_root is not None:
                recorded_extra = any(
                    same_missing_leaf(path, moved_extra_source(recorded))
                    or same_missing_leaf(
                        path, old_extra_source(recorded),
                    )
                    or matches_recorded_target(
                        path, realpath(old_extra_source(recorded)),
                    )
                    for recorded in checkout_list[len(DEFAULT_ANCHORED_PATHS):]
                )
            else:
                recorded_extra = any(
                    matches_configured_extra(Path(recorded), str(rel))
                    for recorded in recorded_checkout_extras
                )
            if recorded_extra:
                raise DoctrineBundleError(
                    f"Previously anchored doctrine file is missing: {path}"
                ) from exc
            if previously_anchored and previous_input_roles is None and previous_root is None:
                raise DoctrineBundleError(
                    f"Cannot reconcile missing configured doctrine file with prior receipt: {path}"
                ) from exc
            continue
        except OSError as exc:
            raise DoctrineBundleError(
                f"Doctrine file cannot be read: {path}: {exc}"
            ) from exc
        target = _verified_doctrine_target(path, opened_identity)
        if target is None:
            raise DoctrineBundleError(
                f"Doctrine source target could not be verified while reading: {path}"
            )
        if (
            position == 0
            and (
                hashlib.sha256(content).hexdigest() in LEGACY_READER_WRAPPER_SHA256_FORMS
                or b"This bookmark formerly displayed" in content
                or (b"status: superseded" in content[:2048] and b"canonical: false" in content[:2048])
            )
        ):
            raise DoctrineBundleError(
                "Archived first-edition Constitution is missing; the legacy "
                f"navigation page cannot replace it: {path}"
            )
        try:
            content.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise DoctrineBundleError(
                f"Doctrine file is not UTF-8 and cannot enter prompts: {path}"
            ) from exc
        contents.append((path, content))
        source_targets.append(target)

    validate_doctrine_injection_names(
        [path for path, _ in contents], require_unique=True,
    )
    reject_shadowed_bootstrap_extras(
        paths, [str(path) for path, _ in contents], bootstrap_files,
    )
    return _hash_doctrine_contents(
        contents, bootstrap_files, source_targets=source_targets,
    )


def _remeasure_selected_doctrine(
    paths: List[Path], bootstrap_files: OrderedDict[str, str],
) -> DoctrineBundleSnapshot:
    """Read an already validated candidate's selected sources again.

    Ratification calls this while it holds the receipt-write locks, so it
    selects nothing anew: each selected path is read as a regular file
    without blocking and its target is verified again, and a path that is
    missing stays omitted. The caller compares the result with the candidate
    it validated before taking the locks.
    """
    contents: List[Tuple[Path, bytes]] = []
    source_targets: List[str] = []
    for path in paths:
        try:
            content, opened_identity = _read_ratifiable_identity(path)
        except FileNotFoundError:
            continue
        except OSError as exc:
            raise DoctrineBundleError(
                f"Doctrine file cannot be read: {path}: {exc}"
            ) from exc
        target = _verified_doctrine_target(path, opened_identity)
        if target is None:
            raise DoctrineBundleError(
                f"Doctrine source target could not be verified while reading: {path}"
            )
        contents.append((path, content))
        source_targets.append(target)
    return _hash_doctrine_contents(
        contents, bootstrap_files, source_targets=source_targets,
    )


def _runtime_bootstrap_loader(agent: Any) -> Any | None:
    """Accept the real loader, not a mock's invented attributes."""
    from kestrel_sovereign.features.bootstrap.loader import BootstrapLoader

    builder = getattr(agent, "context_builder", None)
    loader = getattr(builder, "_bootstrap_loader", None)
    return loader if isinstance(loader, BootstrapLoader) else None


def intentionally_omitted_bootstrap_names_for_reanchor(agent: Any) -> Optional[set[str]]:
    """Return deliberate empty rendered sections from the live loader."""
    loader = _runtime_bootstrap_loader(agent)
    return loader.intentional_omissions if loader is not None else None


def rejected_bootstrap_names_for_reanchor(agent: Any) -> Optional[set[str]]:
    """Return names the loader refused before admitting them to its order."""
    loader = _runtime_bootstrap_loader(agent)
    return loader.rejected_names if loader is not None else None


def failed_rendered_bootstrap_names_for_reanchor(agent: Any) -> Optional[set[str]]:
    """Return cached rendered sections that contain source diagnostics."""
    loader = _runtime_bootstrap_loader(agent)
    return loader.render_failures if loader is not None else None


def failed_bootstrap_names_for_reanchor(agent: Any) -> Optional[set[str]]:
    """Return configured present files omitted after a load failure."""
    loader = _runtime_bootstrap_loader(agent)
    return loader.load_failures if loader is not None else None


def bootstrap_config_loaded_for_reanchor(agent: Any) -> bool:
    """Require a successful persisted bootstrap configuration read."""
    loader = _runtime_bootstrap_loader(agent)
    return loader.db_config_loaded if loader is not None else True


def canonical_soul_read_failed_for_reanchor(agent: Any) -> bool:
    """Keep a failed authoritative SOUL read out of ratification."""
    builder = getattr(agent, "context_builder", None)
    return getattr(builder, "_canonical_soul_read_failed", False) is True


async def require_canonical_soul_for_reanchor(
    agent: Any, bootstrap_files: OrderedDict[str, str],
) -> Optional[tuple[str, str]]:
    """Refuse a session-only SOUL when boot serves a canonical resource."""
    builder = getattr(agent, "context_builder", None)
    loader = _runtime_bootstrap_loader(agent)
    getter = getattr(getattr(builder, "storage", None), "get_current_agent_resource", None)
    if loader is None or getter is None:
        return
    try:
        resource = await getter()
    except Exception as exc:
        if is_execution_control_error(exc):
            raise
        raise DoctrineBundleError(
            f"Canonical SOUL resource could not be read: {exc}"
        ) from exc
    if resource is None or not getattr(resource, "content", None):
        if loader._agent_data_path is not None:
            seed = loader._agent_data_path / "SOUL.md"
            try:
                raw, opened_identity = _read_ratifiable_identity(seed)
            except FileNotFoundError:
                return None
            except OSError as exc:
                raise DoctrineBundleError(
                    f"SOUL.md seed could not be read before promotion: {exc}"
                ) from exc
            if _verified_doctrine_target(seed, opened_identity) is None:
                raise DoctrineBundleError(
                    "SOUL.md seed source changed before promotion"
                )
            try:
                content = raw.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise DoctrineBundleError(
                    "SOUL.md seed is not UTF-8 and cannot be promoted"
                ) from exc
            if content.strip():
                raise DoctrineBundleError(
                    "SOUL.md seed awaits canonical promotion; restart or promote "
                    "the seed before ratification"
                )
        return
    expected_source = f"agent-resource:{resource.resource_id}:v{resource.version}"
    actual_source = bootstrap_source_pairs_for_agent(agent, bootstrap_files).get("SOUL.md")
    if (
        bootstrap_files.get("SOUL.md") != resource.content
        or actual_source != (expected_source, expected_source)
    ):
        raise DoctrineBundleError(
            "Loaded SOUL.md is not the canonical SOUL resource; load the "
            "canonical resource before ratification"
        )
    return resource.content, expected_source


def validate_doctrine_injection_names(
    paths: List[Path], *, require_unique: bool = False,
) -> None:
    """Apply the prompt reader's basename and namespace rules."""
    from kestrel_sovereign.agent.system_prompt_assembler import (
        validate_anchored_doctrine_names,
    )

    names = [
        path.name for path in paths
        if path.name not in NON_INJECTED_ANCHORED_DOCTRINE_NAMES
    ]
    validate_anchored_doctrine_names(names)
    if require_unique:
        seen: set[str] = set()
        for name in names:
            if name in seen:
                raise DoctrineBundleError(
                    f"Anchored doctrine files share injection basename {name!r}; "
                    "one would be omitted from the prompt"
                )
            seen.add(name)


def reject_shadowed_bootstrap_extras(
    paths: List[Path], contributing_files: List[str],
    bootstrap_files: OrderedDict[str, str],
) -> None:
    """The prompt assembler would hide bootstrap input behind this extra."""
    from kestrel_sovereign.agent.system_prompt_assembler import (
        legacy_bootstrap_audit_name,
    )

    contributing = set(contributing_files)
    shadowed = {
        path.name for path in paths[len(DEFAULT_ANCHORED_PATHS):]
        if str(path) in contributing
        and path.name not in NON_INJECTED_ANCHORED_DOCTRINE_NAMES
    } & {
        name for name in bootstrap_files
        if legacy_bootstrap_audit_name(name) is not None
    }
    if shadowed:
        raise DoctrineBundleError(
            "Checkout doctrine extra shadows a bootstrap input in the prompt: "
            + ", ".join(sorted(shadowed))
        )


def _read_anchored_files(
    paths: List[Path],
) -> Tuple[List[Tuple[Path, bytes]], List[str]]:
    contents: List[Tuple[Path, bytes]] = []
    targets: List[str] = []
    targets_verified = True
    for path in paths:
        try:
            content, opened_identity = _read_doctrine_identity(path)
        except FileNotFoundError:
            logger.debug(f"Doctrine bundle: anchored file not found, skipping: {path}")
            continue
        except OSError as e:
            logger.warning(f"Doctrine bundle: cannot read {path}: {e}")
            continue
        contents.append((path, content))
        target = _verified_doctrine_target(path, opened_identity)
        if target is not None:
            targets.append(target)
        else:
            targets_verified = False
    return contents, targets if targets_verified else []


def _hash_doctrine_contents(
    anchored_contents: List[Tuple[Path, bytes]],
    bootstrap_files: OrderedDict[str, str],
    *,
    source_targets: Optional[List[str]] = None,
) -> DoctrineBundleSnapshot:
    parts: List[bytes] = []
    contributing_files: List[str] = []
    total_bytes = 0
    for path, content in anchored_contents:
        section = _file_section(path, path.name, content)
        parts.append(section)
        contributing_files.append(str(path))
        total_bytes += len(content)

    # BootstrapLoader files in their already-ordered form.
    for name, text in bootstrap_files.items():
        content = text.encode("utf-8")
        section = _file_section(Path(name), name, content)
        parts.append(section)
        contributing_files.append(name)
        total_bytes += len(content)

    bundle_hash = hashlib.sha256(b"".join(parts)).hexdigest()
    return DoctrineBundleSnapshot(
        hash=bundle_hash,
        files=contributing_files,
        total_bytes=total_bytes,
        source_targets=list(source_targets or []),
    )


# ---------------------------------------------------------------------------
# Anchoring & verification (uses agent.storage + agent identity node)
# ---------------------------------------------------------------------------


def resolve_anchored_paths(
    *,
    project_root: Path,
    extra_paths: Optional[List[str]] = None,
) -> List[Path]:
    """Resolve the operator-declared anchored-doctrine paths.

    The defaults (``DEFAULT_ANCHORED_PATHS``) are always tried first;
    operator-extras follow in declaration order. All paths are repo-
    relative against ``project_root``; absolute paths in
    ``extra_paths`` are honored as-is. The historical default uses the old
    location only in checkouts without the relocated mirror. Operator extras,
    including the old reader path, are never redirected or deduplicated.

    Args:
        project_root: The repo root the paths are relative to.
        extra_paths: Optional list from
            ``agent_node.properties["doctrine_anchored_paths"]``.

    Returns:
        Absolute Path objects in the order they should be hashed.
    """
    paths: List[Path] = []
    for rel in DEFAULT_ANCHORED_PATHS:
        path = project_root / rel
        # Older/custom checkouts still keep their own mirror at the old path.
        # Select one default in the same slot: basename and full bytes are hashed.
        if rel == HISTORICAL_CONSTITUTION_MIRROR_PATH:
            try:
                path.lstat()
            except FileNotFoundError:
                path = project_root / LEGACY_CONSTITUTION_MIRROR_PATH
            except OSError:
                # Only absence identifies an older checkout. Keep an unreadable
                # archive selected so the normal reader measures what is available.
                logger.warning("Cannot inspect historical doctrine archive %s", path, exc_info=True)
        paths.append(_absolute_doctrine_path(path))
    for rel in extra_paths or []:
        rel_path = Path(rel)
        if rel_path.is_absolute():
            paths.append(_absolute_doctrine_path(rel_path))
        else:
            paths.append(_absolute_doctrine_path(project_root / rel_path))
    return paths


def compute_doctrine_bundle_for_receipt(
    *,
    project_root: Path,
    extra_paths: List[str],
    bootstrap_files: OrderedDict[str, str],
    anchored_hash: Optional[str],
) -> DoctrineBundleSnapshot:
    """Compute the snapshot for the same contents available to native readers."""
    paths = resolve_anchored_paths(project_root=project_root, extra_paths=extra_paths)
    snapshot, _ = read_doctrine_bundle_for_receipt(
        project_root=project_root, paths=paths, bootstrap_files=bootstrap_files,
        anchored_hash=anchored_hash,
    )
    return snapshot


def read_doctrine_bundle_for_receipt(
    *,
    project_root: Path,
    paths: List[Path],
    bootstrap_files: OrderedDict[str, str],
    anchored_hash: Optional[str],
) -> Tuple[DoctrineBundleSnapshot, List[Tuple[Path, bytes]]]:
    """Hash literal selections, then at most one receipt-proven historical view.

    A selected alias must have both the pinned wrapper bytes and the stock
    bookmark's descriptor identity. A copy has no historical interpretation.
    Logical names, positions, duplicates, skips and recorded paths stay literal;
    only the byte source changes. The whole prior digest must prove the view.
    """
    selections = []
    identity_available = True
    literal_targets: List[str] = []
    targets_verified = True
    for position, path in enumerate(paths):
        try:
            data, identity = _read_doctrine_identity(path)
        except FileNotFoundError:
            # Missing selections retain the literal hasher's skip behavior.
            continue
        except OSError as error:
            logger.debug("Doctrine bundle: cannot read %s: %s", path, error)
            identity_available = False
            continue
        selections.append((position, path, data, identity))
        identity_available = identity_available and identity is not None
        target = _verified_doctrine_target(path, identity)
        if target is not None:
            literal_targets.append(target)
        else:
            targets_verified = False
    contents = [(path, data) for _, path, data, _ in selections]
    literal = _hash_doctrine_contents(
        contents, bootstrap_files,
        source_targets=literal_targets if targets_verified else [],
    )
    if not anchored_hash or literal.hash == anchored_hash:
        return literal, contents

    # Candidate failures must retain the literal mismatch for the dispatcher.
    try:
        if not identity_available:
            return literal, contents
        bookmark = project_root / LEGACY_CONSTITUTION_MIRROR_PATH
        archive = project_root / HISTORICAL_CONSTITUTION_MIRROR_PATH
        bookmark_data, bookmark_identity = _read_doctrine_identity(bookmark)
        if bookmark_identity is None:
            return literal, contents
        candidate_contents = []
        mappings = []
        archive_data = None
        for position, path, data, identity in selections:
            source = path
            if position == 0:
                # The receipt-era default was the bookmark slot. A customized
                # old checkout remains provable even after the archive arrives.
                data, identity = bookmark_data, bookmark_identity
                source = bookmark
            if hashlib.sha256(data).hexdigest() in LEGACY_READER_WRAPPER_SHA256_FORMS:
                if identity != bookmark_identity:
                    return literal, contents
                if archive_data is None:
                    archive_data = archive.read_bytes()
                data = archive_data
                source = archive
            candidate_contents.append((path, data))
            mappings.append((path.name, str(path), str(source)))
        candidate = _hash_doctrine_contents(candidate_contents, bootstrap_files)
        if candidate.hash == anchored_hash:
            logger.warning(
                "Doctrine bundle historical reader mapping v1 verified: "
                "hash=%s selections=(logical name, configured path, physical source) %s",
                candidate.hash, mappings,
            )
            return candidate, candidate_contents
    except (OSError, ValueError):
        # Unavailable filesystem evidence leaves the measured literal hash intact.
        logger.debug("Doctrine historical reader evidence unavailable", exc_info=True)
    return literal, contents


async def anchor_doctrine_bundle(
    agent: Any,
    *,
    project_root: Path,
    bootstrap_files: OrderedDict[str, str],
    expected_live_hash: Optional[str] = None,
    expected_identity_properties: Optional[dict[str, Any]] = None,
) -> DoctrineBundleSnapshot:
    """Compute and anchor the doctrine bundle on the agent identity node.

    Idempotent: if the freshly-computed bundle matches the existing
    anchored hash, the function returns the snapshot without writing.
    First-call (no prior anchor) writes the snapshot to
    ``agent_node.properties``. Hash CHANGE requires the explicit
    ``reanchor_doctrine_bundle`` ratification path.
    The dispatcher may pass its earlier live hash and identity properties so
    this writer refuses sources or identity state changed during first wake.

    Raises:
        DoctrineBundleError: if the hash already anchored differs from
            the freshly-computed one (i.e. drift detected at anchor
            time). Caller must use ``reanchor_doctrine_bundle`` for
            legitimate updates.
    """
    loader = _runtime_bootstrap_loader(agent)
    if loader is not None:
        captured_files = OrderedDict(loader.load())
        if captured_files != bootstrap_files:
            raise DoctrineBundleError(
                "Bootstrap inputs changed before first anchor; retry from current inputs"
            )
        captured_sources = _bootstrap_sources_for_loader(loader, captured_files)
    else:
        captured_sources = bootstrap_sources_for_agent(agent, bootstrap_files)

    agent_node = await agent.storage.get_node(agent.agent_id)
    if agent_node is None:
        raise DoctrineBundleError(
            "Cannot anchor doctrine bundle: agent identity node not found"
        )
    expected_properties = deepcopy(
        expected_identity_properties
        if expected_identity_properties is not None else agent_node.properties
    )

    extra_paths = agent_node.properties.get(PROP_BUNDLE_ANCHORED_PATHS) or []
    existing = agent_node.properties.get(PROP_BUNDLE_HASH)
    snapshot = compute_doctrine_bundle_for_receipt(
        project_root=project_root, extra_paths=extra_paths,
        bootstrap_files=bootstrap_files, anchored_hash=existing,
    )
    if existing is None:
        reject_shadowed_bootstrap_extras(
            resolve_anchored_paths(project_root=project_root, extra_paths=extra_paths),
            snapshot.files, bootstrap_files,
        )
    if expected_live_hash is not None and snapshot.hash != expected_live_hash:
        raise DoctrineBundleError("Doctrine source changed during first anchor")

    if existing == snapshot.hash:
        # Matching bytes do not prove the historical source or symlink target.
        # Only explicit ratification may add provenance to a legacy receipt.
        logger.debug(f"Doctrine bundle already anchored: {snapshot.hash[:16]}...")
        return snapshot

    if existing is not None:
        raise DoctrineBundleError(
            f"Doctrine bundle drift detected at anchor-time. "
            f"Existing anchor: {existing[:16]}..., live: {snapshot.hash[:16]}.... "
            "Use reanchor_doctrine_bundle(expected_hash, authorization) "
            "for legitimate updates."
        )

    from kestrel_sovereign.features.storage_access import hides_persisted_user_content

    async with optional_durable_persistence_gate(_resolve_durable_persistence_gate(agent)):
        if loader is not None:
            current_files = OrderedDict(loader.load())
            if (
                current_files != captured_files
                or _bootstrap_sources_for_loader(loader, current_files) != captured_sources
            ):
                raise DoctrineBundleError(
                    "Bootstrap inputs changed during first anchor; retry from current inputs"
                )
        fresh_snapshot = compute_doctrine_bundle_for_receipt(
            project_root=project_root, extra_paths=extra_paths,
            bootstrap_files=bootstrap_files, anchored_hash=None,
        )
        if (
            fresh_snapshot.hash != snapshot.hash
            or fresh_snapshot.files != snapshot.files
            or fresh_snapshot.source_targets != snapshot.source_targets
        ):
            raise DoctrineBundleError(
                "Doctrine source changed during first anchor; retry from current inputs"
            )
        agent_node.properties[PROP_BUNDLE_HASH] = snapshot.hash
        agent_node.properties[PROP_BUNDLE_FILES] = list(snapshot.files)
        if not hides_persisted_user_content(agent):
            agent_node.properties[PROP_BUNDLE_INPUT_ROLES] = doctrine_input_roles(
                snapshot, bootstrap_files, project_root=project_root,
                extra_paths=extra_paths, bootstrap_sources=captured_sources,
            )
        agent_node.properties[PROP_BUNDLE_ANCHORED_AT] = datetime.now(
            timezone.utc
        ).isoformat()
        result = await agent.storage.compare_and_swap_node(
            agent.agent_id, expected_properties, agent_node,
            capability=acquire_control_plane_capability(),
        )
    if result != NodeSwapResult.SWAPPED:
        raise DoctrineBundleAnchorConflict(
            "Doctrine anchor snapshot changed; retry from current identity"
        )
    logger.info(
        f"Doctrine bundle anchored: hash={snapshot.hash[:16]}... "
        f"files={len(snapshot.files)} bytes={snapshot.total_bytes}"
    )
    return snapshot


async def verify_doctrine_bundle(
    agent: Any,
    *,
    project_root: Path,
    bootstrap_files: OrderedDict[str, str],
) -> DoctrineBundleSnapshot:
    """Verify the live bundle hash against the anchored value.

    Returns the live snapshot on match; raises on mismatch.

    Raises:
        DoctrineBundleNotAnchoredError: no anchored bundle exists yet.
            The dispatcher SHOULD treat this as a non-blocking warning
            during the agent's first turn after upgrade — the next call
            to ``anchor_doctrine_bundle`` resolves it.
        DoctrineBundleDriftError: live hash differs from anchored.
            The dispatcher emits ``Status.DROPPED_VALIDATION`` with
            ``error="doctrine_bundle_drift"`` and refuses the dispatch.
    """
    agent_node = await agent.storage.get_node(agent.agent_id)
    if agent_node is None:
        raise DoctrineBundleError(
            "Cannot verify doctrine bundle: agent identity node not found"
        )

    anchored_hash = agent_node.properties.get(PROP_BUNDLE_HASH)
    if not anchored_hash:
        raise DoctrineBundleNotAnchoredError(
            "No doctrine bundle has been anchored for this agent yet. "
            "Call anchor_doctrine_bundle() during agent initialization."
        )

    extra_paths = agent_node.properties.get(PROP_BUNDLE_ANCHORED_PATHS) or []
    snapshot = compute_doctrine_bundle_for_receipt(
        project_root=project_root, extra_paths=extra_paths,
        bootstrap_files=bootstrap_files, anchored_hash=anchored_hash,
    )

    if snapshot.hash != anchored_hash:
        raise DoctrineBundleDriftError(
            anchored_hash=anchored_hash,
            live_hash=snapshot.hash,
            anchored_files=list(
                agent_node.properties.get(PROP_BUNDLE_FILES) or []
            ),
            diagnostic=(
                f"contributing files at verify time: {snapshot.files}"
            ),
        )

    return snapshot


async def reanchor_doctrine_bundle(
    agent: Any,
    *,
    project_root: Path,
    bootstrap_files: OrderedDict[str, str],
    expected_hash: str,
    authorization: str,
    expected_source_token: Optional[str] = None,
) -> Tuple[str, str, bool]:
    """Re-anchor the doctrine bundle to the current bundle on disk.

    Use after a legitimate doctrine update (Tortoise Doctrine
    amendment, AGENTS.md edit, etc.). Caller MUST provide the expected
    hash prefix (>=8 hex chars) of the new bundle, proving they know
    what they're blessing. Parallel to
    ``ConstitutionMixin.reanchor_constitution``.

    The candidate is rechecked under the receipt-write locks. The check is
    point-in-time because external edits do not take those locks.

    Returns:
        Tuple of (old_hash, new_hash, wrote_receipt).

    Raises:
        ValueError: ``expected_hash`` shorter than 8 chars or doesn't
            match the new bundle's hash prefix.
    """
    if not expected_hash or len(expected_hash) < 8:
        raise ValueError(
            "expected_hash required (min 8 hex characters); compute via "
            "compute_doctrine_bundle_hash and pass the prefix you intend to bless."
        )

    agent_node = await agent.storage.get_node(agent.agent_id)
    if agent_node is None:
        raise DoctrineBundleError(
            "Cannot re-anchor doctrine bundle: agent identity node not found"
        )
    expected_properties = deepcopy(agent_node.properties)
    if agent_node.properties.get(PROP_BUNDLE_HASH) and not isinstance(
        agent_node.properties.get(PROP_BUNDLE_FILES), list
    ):
        raise DoctrineBundleError(
            "Existing doctrine anchor has no contributing file list; "
            "recover that receipt evidence before ratification"
        )

    live_bootstrap = await ratifiable_bootstrap_snapshot(agent)
    if live_bootstrap is not None:
        if live_bootstrap.files != bootstrap_files:
            raise DoctrineBundleError(
                "Bootstrap inputs changed after preview; request a fresh candidate"
            )
    else:
        await require_canonical_soul_for_reanchor(agent, bootstrap_files)

    extra_paths = expected_properties.get(PROP_BUNDLE_ANCHORED_PATHS) or []
    # Select the checkout inputs once. The recheck under the receipt-write
    # locks reads these same paths rather than selecting inputs again.
    selected_paths = resolve_anchored_paths(
        project_root=project_root, extra_paths=extra_paths,
    )
    bootstrap_sources = (
        live_bootstrap.sources if live_bootstrap is not None
        else bootstrap_sources_for_agent(agent, bootstrap_files)
    )
    bootstrap_source_pairs = (
        live_bootstrap.source_pairs if live_bootstrap is not None
        else bootstrap_source_pairs_for_agent(agent, bootstrap_files)
    )

    def source_token_for(candidate: DoctrineBundleSnapshot) -> str:
        return doctrine_candidate_source_token(
            candidate, bootstrap_files, project_root=project_root,
            extra_paths=extra_paths, bootstrap_sources=bootstrap_sources,
            bootstrap_source_pairs=bootstrap_source_pairs,
            resolved_paths=selected_paths,
        )

    snapshot = compute_ratifiable_doctrine_bundle(
        project_root=project_root, extra_paths=extra_paths,
        bootstrap_files=bootstrap_files,
        previously_anchored_files=expected_properties.get(PROP_BUNDLE_FILES),
        previous_input_roles=expected_properties.get(PROP_BUNDLE_INPUT_ROLES),
        resolved_paths=selected_paths,
        **ratification_loader_kwargs(agent, live_bootstrap),
    )
    source_token = source_token_for(snapshot)
    if expected_source_token is not None and expected_source_token != source_token:
        raise DoctrineBundleError(
            "Doctrine source paths changed after preview; request a new candidate"
        )

    if not snapshot.hash.startswith(expected_hash):
        raise ValueError(
            f"expected_hash prefix {expected_hash} does not match the "
            f"new bundle hash {snapshot.hash[:16]}..."
        )

    old_hash = agent_node.properties.get(PROP_BUNDLE_HASH) or ""
    new_roles = doctrine_input_roles(
        snapshot, bootstrap_files, project_root=project_root,
        extra_paths=extra_paths,
        bootstrap_sources=bootstrap_sources,
        resolved_paths=selected_paths,
    )
    previous_roles = agent_node.properties.get(PROP_BUNDLE_INPUT_ROLES)
    source_changed = (
        agent_node.properties.get(PROP_BUNDLE_FILES) != snapshot.files
        or (previous_roles is not None and previous_roles != new_roles)
    )
    if (
        old_hash == snapshot.hash
        and agent_node.properties.get(PROP_BUNDLE_FILES) == snapshot.files
        and previous_roles == new_roles
    ):
        return (old_hash, snapshot.hash, False)

    history = agent_node.properties.get(PROP_BUNDLE_REANCHOR_HISTORY, [])
    prior_receipt = agent_node.properties.get(PROP_BUNDLE_REANCHOR)
    if not isinstance(history, list):
        raise DoctrineBundleError("Doctrine reanchor history is unreadable; nothing was written")
    if any(
        not isinstance(entry, dict)
        or not (
            isinstance(entry.get("receipt"), dict)
            or isinstance(entry.get("anchor"), dict)
        )
        for entry in history
    ):
        raise DoctrineBundleError("Doctrine reanchor history is unreadable; nothing was written")
    if prior_receipt is not None and not isinstance(prior_receipt, dict):
        raise DoctrineBundleError("Previous doctrine reanchor receipt is unreadable; nothing was written")
    prior_files = agent_node.properties.get(PROP_BUNDLE_FILES, [])
    if not isinstance(prior_files, list) or any(not isinstance(path, str) for path in prior_files):
        raise DoctrineBundleError("Previous doctrine anchor file list is unreadable; nothing was written")

    now = datetime.now(timezone.utc).isoformat()
    if old_hash:
        history = deepcopy(history)
        history.append({
            "anchor": {
                "hash": old_hash,
                "files": deepcopy(prior_files),
                **({"input_roles": deepcopy(agent_node.properties[PROP_BUNDLE_INPUT_ROLES])}
                   if PROP_BUNDLE_INPUT_ROLES in agent_node.properties else {}),
                "anchored_at": agent_node.properties.get(PROP_BUNDLE_ANCHORED_AT),
            },
            "receipt": deepcopy(prior_receipt) if prior_receipt is not None else None,
            "superseded_at": now,
            "superseded_by_doctrine_bundle_hash": snapshot.hash,
        })
        agent_node.properties[PROP_BUNDLE_REANCHOR_HISTORY] = history
    agent_node.properties[PROP_BUNDLE_HASH] = snapshot.hash
    agent_node.properties[PROP_BUNDLE_FILES] = list(snapshot.files)
    agent_node.properties[PROP_BUNDLE_INPUT_ROLES] = new_roles
    agent_node.properties[PROP_BUNDLE_ANCHORED_AT] = now
    agent_node.properties[PROP_BUNDLE_REANCHOR] = {
        "timestamp": now,
        "old_hash": old_hash,
        "new_hash": snapshot.hash,
        "authorization": authorization,
        "expected_hash_prefix": expected_hash,
        "file_count": len(snapshot.files),
        "source_changed": source_changed,
    }
    canonical_getter = getattr(
        getattr(getattr(agent, "context_builder", None), "storage", None),
        "get_current_agent_resource", None,
    )
    check_canonical_soul = live_bootstrap is not None and callable(canonical_getter)
    write_nodes = [agent.agent_id]
    if check_canonical_soul:
        # SOUL publication locks this same graph write set, so another process
        # cannot publish a new SOUL between the check and the receipt swap.
        write_nodes.append(f"{agent.agent_id}#soul")
    try:
        async with agent.storage.transaction(immediate=True):
            await agent.storage.lock_nodes_for_update(write_nodes)
            if check_canonical_soul:
                await require_canonical_soul_for_reanchor(agent, bootstrap_files)
            try:
                if live_bootstrap is not None:
                    require_current_bootstrap_snapshot(agent, live_bootstrap)
                locked_candidate = _remeasure_selected_doctrine(
                    selected_paths, bootstrap_files,
                )
                locked_source_token = source_token_for(locked_candidate)
            except (OSError, ValueError) as exc:
                raise DoctrineBundleError(f"Doctrine candidate could not be rechecked: {exc}") from exc
            if locked_candidate.hash != snapshot.hash or locked_source_token != source_token:
                raise DoctrineBundleError(
                    "Doctrine candidate hash or source paths changed before the receipt write; "
                    "request a fresh preview"
                )
            result = await agent.storage.compare_and_swap_node(
                agent.agent_id, expected_properties, agent_node,
                capability=acquire_control_plane_capability(),
            )
    except TransactionError as exc:
        # SQLite wraps refusals after rolling back. Preserve their types and
        # leave transaction and execution-control failures visible to callers.
        cause = exc.__cause__
        if isinstance(cause, (DoctrineBundleError, PrivacyViolationError)) and not is_execution_control_error(exc):
            raise cause from cause.__cause__
        raise
    if result != NodeSwapResult.SWAPPED:
        raise DoctrineBundleError("Doctrine reanchor snapshot changed; retry from current identity")
    logger.warning(
        f"Doctrine bundle re-anchored by {authorization or 'unspecified'}: "
        f"{old_hash[:16] if old_hash else 'none'}... -> {snapshot.hash[:16]}..."
    )
    return (old_hash, snapshot.hash, True)
