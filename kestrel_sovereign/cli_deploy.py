"""
``kestrel deploy`` CLI commands — epic #1050 (bash-to-Python port).

Exposes the existing :class:`DeployManager` Python implementation as a
first-class CLI subcommand so Kestrel can be deployed to Cloud Run from
Windows hosts that don't have bash. Sub-PR 1.4 retired the bash scripts
that previously lived under ``scripts/cloudrun/``; this CLI is the only
host-side path now (``.github/workflows/deploy.yml`` calls into it for
CI deploys).

This module is a thin shell around
:class:`kestrel_sovereign.features.deploy.manager.DeployManager`. The
manager itself owns provider dispatch, session state, and health
verification; the CLI just bridges argparse → ``asyncio.run`` →
human-readable output.

Subcommands
-----------

``kestrel deploy <profile> --tag TAG``
    Deploy a profile. ``--tag`` is required: the concrete tag the image
    was built with (``latest``/``current`` are refused). The image is
    deployed by the digest its registry reports for that tag.

``kestrel deploy status``
    Show every active deployment session in this manager instance.

``kestrel deploy teardown <profile>``
    Delete the deployed service for a profile.

``kestrel deploy logs <profile>``
    Print the most recent log lines (default 100, override with
    ``--lines``).

``kestrel deploy list``
    List every deployment across every provider configured in profiles.

``kestrel deploy health <profile>``
    Health-check the deployed service for a profile.

``kestrel deploy secrets sync``
    Add a GCP Secret Manager version from ``.env`` for every Cloud Run
    ``[profiles.*.secrets]`` entry in ``deploy_config.toml``, and report the
    pinned version each sync added. Replaces
    ``scripts/cloudrun/setup_secrets.sh``. Azure Key Vault values are set
    with Azure's own tools; this command refuses an Azure profile.

``kestrel deploy build --tag TAG``
    Build the docker images and push each to its backend registry,
    reporting the digest the registry reads back. Replaces
    ``scripts/cloudrun/build.sh`` (multi-arch buildx) and
    ``scripts/cloudrun/build_multi_agent.sh`` (single-arch fallback).

``kestrel deploy release <profile> --tag TAG``
    Release a profile that sets ``strategy = "stop_the_world"`` (#4412 L5):
    under the profile's deploy lock, quiesce the app, run its migration job
    once, and promote a new revision that passed a strict health gate.
    Prints the release id, image digest, the phase it ended at and its
    outcome; exits 0 only when the release succeeded.

``kestrel deploy lock status <profile>``
    Print the profile's deploy lock record and its latest release record.

``kestrel deploy lock clear-hold <profile> --token N --note TEXT``
    Clear a ``failed_hold`` at token ``N`` after an operator has looked,
    acknowledging the release that left it.

Each subcommand returns process exit code 0 if the operation reports
``success=True``, 1 otherwise. For ``kestrel deploy <profile>`` that
means the new revision passed the post-deploy readiness gate; a revision
the control plane created but that is not ready exits 1. Initialization
failures (e.g. no ``GCP_PROJECT_ID``) print a friendly error and return 1;
we do not propagate the traceback past the CLI boundary.
"""

from __future__ import annotations

import argparse
import asyncio
import getpass
import json
import logging
import os
import socket
import sys
from pathlib import Path
from typing import Any, Dict, Optional

from kestrel_sovereign.features.deploy.manager import DeployManager
from kestrel_sovereign.features.deploy.secrets import secret_ref_text
from kestrel_sovereign.features.deploy.models import (
    DeployManagerError,
    DeployProviderType,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Argparse subcommand wiring
# ---------------------------------------------------------------------------

def add_deploy_subcommands(subparsers: "argparse._SubParsersAction") -> None:
    """Register ``kestrel deploy {<profile>,status,teardown,logs,list,health}``.

    Called from :func:`kestrel_sovereign.cli.build_parser`. The dispatch
    is positional-first (``kestrel deploy dev``), with named subcommands
    (``status``, ``list``, etc.) handled by checking the first positional
    argument inside :func:`cmd_deploy`. Argparse's nested-subparsers
    flow would force ``kestrel deploy deploy dev`` which is awkward —
    we keep the ergonomic shape and dispatch by hand.
    """
    deploy_p = subparsers.add_parser(
        "deploy",
        help="Deploy and manage Kestrel on Cloud Run / Azure Container Apps",
    )
    # ``target`` is either a profile name (e.g. ``dev``) or a literal
    # subcommand (``status``, ``list``, ``teardown``, ``logs``, ``health``).
    # We disambiguate at handler time. nargs='?' lets ``kestrel deploy``
    # alone print help.
    deploy_p.add_argument(
        "target",
        nargs="?",
        default=None,
        help=(
            "Profile name (deploys it) OR one of: status, teardown, logs, "
            "list, health, secrets, build, release, lock"
        ),
    )
    deploy_p.add_argument(
        "profile",
        nargs="?",
        default=None,
        help=(
            "Profile name when ``target`` is a subcommand "
            "(e.g. ``kestrel deploy teardown dev``); subverb when "
            "``target`` is ``secrets`` (currently only ``sync``) or "
            "``lock`` (``status`` or ``clear-hold``). "
            "Ignored when ``target`` is itself a profile name or "
            "``build``."
        ),
    )
    deploy_p.add_argument(
        "lock_profile",
        nargs="?",
        default=None,
        help="Profile name for ``kestrel deploy lock <status|clear-hold> <profile>``.",
    )
    deploy_p.add_argument(
        "--tag",
        type=str,
        default=None,
        help=(
            "Image tag to build or deploy; required. A concrete tag such "
            "as ``v0.15.1`` or ``dev-abc1234``: ``latest`` and ``current`` "
            "are refused for every provider (#1441, #4412). A deploy "
            "pins the digest the registry reports for the tag."
        ),
    )
    deploy_p.add_argument(
        "--lines",
        type=int,
        default=100,
        help="Number of log lines for `kestrel deploy logs <profile>` (default: 100)",
    )
    deploy_p.add_argument(
        "--json",
        action="store_true",
        help="Print the raw result dict as JSON instead of a pretty summary",
    )

    # ---- ``kestrel deploy secrets sync`` flags --------------------------
    # We share one parser for all subcommands (rather than nested
    # subparsers) to keep ``kestrel deploy <profile>`` ergonomic. The
    # secrets-only flags below are inert when ``target`` isn't
    # ``secrets``. ``--profile`` would collide with the positional
    # ``profile``, so its dest is ``secrets_profile``.
    deploy_p.add_argument(
        "--profile",
        dest="secrets_profile",
        type=str,
        default=None,
        help=(
            "[secrets sync] Limit secrets sync to one profile's "
            "[profiles.<name>.secrets] section. Default: all Cloud Run "
            "profiles, deduped. [build] Build the one image this profile "
            "deploys, from its `dockerfile`, under the name its release "
            "reads back, and push it to the profile's backend registry."
        ),
    )
    deploy_p.add_argument(
        "--env-file",
        dest="env_file",
        type=str,
        default=None,
        help=(
            "[secrets sync] Path to the .env file with secret values "
            "(default: ./.env, relative to the directory you ran kestrel from)."
        ),
    )
    deploy_p.add_argument(
        "--dry-run",
        dest="dry_run",
        action="store_true",
        help=(
            "[secrets sync] Print what would happen without mutating "
            "Secret Manager. With every secret skipped (e.g. an empty "
            ".env), no GCP client is constructed at all."
        ),
    )

    # ---- ``kestrel deploy lock clear-hold`` flags ------------------------
    deploy_p.add_argument(
        "--token",
        dest="lock_token",
        type=int,
        default=None,
        help=(
            "[lock clear-hold] The fencing token of the failed_hold to clear, as "
            "`kestrel deploy lock status <profile>` reports it."
        ),
    )
    deploy_p.add_argument(
        "--note",
        dest="lock_note",
        type=str,
        default=None,
        help=(
            "[lock clear-hold] What the operator checked (and restored, if "
            "anything); recorded on the lock and the release it acknowledges."
        ),
    )

    # ---- ``kestrel deploy build`` flags ---------------------------------
    # These flags share the same parser (rather than nested subparsers)
    # for the same ergonomic reason as the secrets flags above. They
    # are inert when ``target`` isn't ``build``.
    deploy_p.add_argument(
        "--target",
        dest="build_target",
        type=str,
        default=None,
        help=(
            "[build] Build only one image by name "
            "(e.g. ``kestrel`` or ``kestrel-multi_agent``). Default: "
            "build all DEFAULT_TARGETS."
        ),
    )
    deploy_p.add_argument(
        "--no-push",
        dest="no_push",
        action="store_true",
        help=(
            "[build] Skip the docker push step — produces local-only "
            "images. Default: push to the backend registry after building."
        ),
    )
    deploy_p.add_argument(
        "--no-multi-arch",
        dest="no_multi_arch",
        action="store_true",
        help=(
            "[build] Use plain ``docker build`` instead of "
            "``docker buildx build`` (single-arch local). Mirrors the "
            "legacy ``build_multi_agent.sh`` flow for operators who "
            "can't run buildx."
        ),
    )
    deploy_p.add_argument(
        "--platforms",
        dest="build_platforms",
        type=str,
        default=None,
        help=(
            "[build] Comma-separated buildx platforms (e.g. "
            "``linux/amd64,linux/arm64``). Default: "
            "``linux/amd64,linux/arm64`` matching scripts/cloudrun/build.sh."
        ),
    )


# ---------------------------------------------------------------------------
# Pretty printers
# ---------------------------------------------------------------------------

# Subcommand keywords. Anything else in the ``target`` slot is treated as
# a profile name and triggers a deploy.
_SUBCOMMANDS = {
    "status", "teardown", "logs", "list", "health", "secrets", "build", "release", "lock",
}
#: ``kestrel deploy lock <verb>`` verbs.
_LOCK_VERBS = ("status", "clear-hold")


def _print_kv(result: Dict[str, Any], skip: Optional[set] = None) -> None:
    """Pretty-print a result dict as ``key: value`` lines.

    Nested dicts (like ``session``) get expanded one level. Skip keys
    listed in ``skip`` (used by ``logs`` to avoid dumping the log blob
    twice).
    """
    skip = skip or set()
    for key, value in result.items():
        if key in skip:
            continue
        if isinstance(value, dict):
            print(f"{key}:")
            for sub_key, sub_value in value.items():
                print(f"  {sub_key}: {sub_value}")
        elif isinstance(value, list):
            print(f"{key}: ({len(value)} item(s))")
            for item in value:
                print(f"  - {item}")
        else:
            print(f"{key}: {value}")


def _print_list(result: Dict[str, Any]) -> None:
    """Pretty-print ``list_all_deployments`` output as a simple table."""
    deployments = result.get("deployments", [])
    if not deployments:
        print("No deployments found.")
        return

    # Provider list_deployments outputs are heterogeneous: CloudRunProvider
    # emits {name, status, url, created}; AzureContainerProvider emits a
    # similar shape with `name`. Older callers (and tests) used `service`,
    # so accept either. Fall back across the same field family.
    headers = ["service", "provider", "status", "url"]
    print("  ".join(h.upper().ljust(20) for h in headers))
    print("  ".join("-" * 20 for _ in headers))
    for dep in deployments:
        row_values = [
            dep.get("name") or dep.get("service") or "-",
            dep.get("provider", "-"),
            dep.get("status", "-"),
            dep.get("url", "-"),
        ]
        row = [str(v)[:20].ljust(20) for v in row_values]
        print("  ".join(row))


# ---------------------------------------------------------------------------
# Manager bootstrap
# ---------------------------------------------------------------------------

def _build_manager() -> Optional[DeployManager]:
    """Construct a :class:`DeployManager`, returning None on init failure.

    Init failures (missing config, missing ``GCP_PROJECT_ID``, etc.)
    print a friendly message and return None so the caller can return
    exit code 1 without a traceback.
    """
    try:
        return DeployManager()
    except DeployManagerError as e:
        print(f"error: {e}", file=sys.stderr)
        return None
    except Exception as e:
        # Anything else (FileNotFoundError on deploy_config.toml,
        # malformed TOML, etc.) — surface as a friendly error too.
        # We don't want to swallow programming bugs forever, but the
        # CLI boundary is the place where traceback noise hurts most.
        print(f"error: failed to initialize deploy manager: {e}", file=sys.stderr)
        return None


# ---------------------------------------------------------------------------
# Subcommand handlers
# ---------------------------------------------------------------------------

def _resolve_profile_name(args, *, subcommand: str) -> Optional[str]:
    """For ``kestrel deploy <subcommand> <profile>``, the profile lands
    in ``args.profile`` (because ``target`` ate the subcommand). Return
    it or print a usage error and yield None.
    """
    profile = args.profile
    if not profile:
        print(
            f"error: ``kestrel deploy {subcommand}`` requires a profile name "
            f"(e.g. ``kestrel deploy {subcommand} dev``)",
            file=sys.stderr,
        )
        return None
    return profile


def _cmd_deploy_profile(args, profile_name: str) -> int:
    """Dispatch a profile deploy."""
    manager = _build_manager()
    if manager is None:
        return 1

    # Preflight: reject the example placeholder ``"your-gcp-project-id"``
    # so the deploy fails fast with an actionable error rather than
    # building Cloud Run image refs against ``gcr.io/your-gcp-project-id/``
    # and crashing inside the GCP SDK. Mirrors the build / secrets-sync
    # paths' placeholder rejection. Codex review on the final epic→main
    # PR caught the omission.
    #
    # Scope: Cloud Run profiles only. Azure profiles have no
    # ``gcp_project_id`` requirement; we route them straight through to
    # AzureContainerProvider. The profile-scoped value (preferred when
    # a profile sets its own ``gcp_project_id``) wins over the manager
    # default — DeployManagerCore._load_profiles already picks the
    # right value when constructing DeploymentProfile.
    try:
        profile = manager.get_profile(profile_name)
    except DeployManagerError as e:
        # Unknown profile / config error — surface immediately.
        print(f"error: {e}", file=sys.stderr)
        return 1

    if profile.provider == DeployProviderType.CLOUD_RUN:
        effective_project = (
            profile.gcp_project_id or getattr(manager, "gcp_project_id", None)
        )
        if not _is_real_project_id(effective_project):
            print(
                f"error: GCP project ID is not configured for `kestrel deploy "
                f"{profile_name}`. Either export GCP_PROJECT_ID, set "
                f"[manager].gcp_project_id in deploy_config.toml, or set "
                f"[profiles.{profile_name}].gcp_project_id. Got: "
                f"{effective_project!r}.",
                file=sys.stderr,
            )
            return 1

    if not args.tag:
        print(
            f"error: `kestrel deploy {profile_name}` requires --tag: the concrete tag "
            "the image was built with (e.g. --tag v1.2.3 or --tag dev-abc1234)",
            file=sys.stderr,
        )
        return 1

    try:
        result = asyncio.run(manager.deploy_profile(profile_name, args.tag))
    except DeployManagerError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(result, indent=2, default=str))
    else:
        _print_deploy_outcome(result)

    return 0 if result.get("success") else 1


def _print_deploy_outcome(result: Dict[str, Any]) -> None:
    """Print a deploy headline, then the full result.

    The headline follows ``success``, which the manager sets only when the
    revision passed the readiness gate. A revision the control plane
    created but that failed readiness is reported as a failure naming the
    revision, URL, and gate (#2473) — never as a successful deploy.
    """
    session = result.get("session") or {}
    service = result.get("service") or session.get("service_name") or "(unknown service)"
    revision = result.get("revision") or session.get("revision") or "(unknown revision)"
    url = result.get("service_url") or session.get("service_url") or "(no URL)"

    if result.get("success"):
        print(f"Deployment ready: {service} revision {revision} at {url}")
    elif result.get("control_plane_status") == "succeeded":
        readiness = result.get("readiness") or {}
        print(
            f"error: deployment NOT ready — revision {revision} of {service} "
            f"at {url} failed the readiness gate",
            file=sys.stderr,
        )
        print(f"  gate: {readiness.get('gate')}", file=sys.stderr)
        print(
            f"  readiness: {result.get('readiness_status')} "
            f"({readiness.get('failure')}): {readiness.get('detail')}",
            file=sys.stderr,
        )
        print(
            "  the revision was left in place for inspection",
            file=sys.stderr,
        )
    else:
        print(f"error: {result.get('error', 'deploy failed')}", file=sys.stderr)
    _print_kv(result)


def _cmd_deploy_status(args) -> int:
    """``kestrel deploy status`` — show what is actually deployed.

    The agent path tracks deployments via in-memory ``_sessions`` for the
    lifetime of the agent process. CLI invocations are short-lived and
    sessionless, so we query the providers directly via
    ``list_all_deployments`` — that is the persistent source of truth.
    """
    manager = _build_manager()
    if manager is None:
        return 1

    result = asyncio.run(manager.list_all_deployments())

    if args.json:
        print(json.dumps(result, indent=2, default=str))
        return 0 if result.get("success") else 1

    if not result.get("success"):
        print(f"error: {result.get('error', 'list_all_deployments failed')}")
        return 1

    deployments = result.get("deployments", [])
    if not deployments:
        print("No active deployments.")
        return 0

    print(f"active_deployments: {len(deployments)}")
    _print_list(result)
    return 0


def _cmd_deploy_teardown(args) -> int:
    profile_name = _resolve_profile_name(args, subcommand="teardown")
    if profile_name is None:
        return 1

    manager = _build_manager()
    if manager is None:
        return 1

    result = asyncio.run(manager.teardown_profile(profile_name))

    if args.json:
        print(json.dumps(result, indent=2, default=str))
    else:
        _print_kv(result)

    return 0 if result.get("success") else 1


def _cmd_deploy_logs(args) -> int:
    profile_name = _resolve_profile_name(args, subcommand="logs")
    if profile_name is None:
        return 1

    manager = _build_manager()
    if manager is None:
        return 1

    result = asyncio.run(manager.get_profile_logs(profile_name, lines=args.lines))

    if args.json:
        print(json.dumps(result, indent=2, default=str))
        return 0 if result.get("success") else 1

    if not result.get("success"):
        _print_kv(result)
        return 1

    # Print the actual log payload last so it's easy to redirect.
    _print_kv(result, skip={"logs"})
    print()
    print(result.get("logs", ""))
    return 0


def _cmd_deploy_list(args) -> int:
    manager = _build_manager()
    if manager is None:
        return 1

    result = asyncio.run(manager.list_all_deployments())

    if args.json:
        print(json.dumps(result, indent=2, default=str))
    elif not result.get("success"):
        _print_kv(result)
    else:
        _print_list(result)

    return 0 if result.get("success") else 1


def _cmd_deploy_health(args) -> int:
    profile_name = _resolve_profile_name(args, subcommand="health")
    if profile_name is None:
        return 1

    manager = _build_manager()
    if manager is None:
        return 1

    result = asyncio.run(manager.health_check_profile(profile_name))

    if args.json:
        print(json.dumps(result, indent=2, default=str))
    else:
        _print_kv(result)

    return 0 if result.get("success") else 1


# ---------------------------------------------------------------------------
# ``kestrel deploy secrets sync`` — port of scripts/cloudrun/setup_secrets.sh
# ---------------------------------------------------------------------------

# Pretty rendering for one SecretSyncResult line.
_SECRETS_ACTION_PADDING = len("dry-run-update")


def _render_secret_result(result) -> str:
    """``"created   kestrel-openai-key <- OPENAI_API_KEY"``."""
    action = result.action.ljust(_SECRETS_ACTION_PADDING)
    line = f"{action} {result.secret_name} <- {result.env_var or '(unknown)'}"
    if result.ref is not None:
        line += f"  -> {secret_ref_text(result.ref)}"
    if result.detail:
        line += f"  ({result.detail})"
    return line


def _load_deploy_config_for_secrets() -> Optional[Dict[str, Any]]:
    """Load deploy_config.toml for the secrets path.

    Returns None and prints a friendly error if the file is missing or
    malformed. We intentionally don't reuse ``DeployManager`` here —
    secrets sync is independent of provider/session machinery, and
    constructing a DeployManager would force the operator to have a
    valid GCP_PROJECT_ID set even if they only want a dry-run preview.
    """
    import toml

    # Resolve from the operator's CWD — same semantics as
    # ``kestrel_sovereign.config.load_config``, which is what the agent
    # ``!deploy`` tool already uses. An installed/global ``kestrel`` CLI
    # invoked from the operator's project directory works; running from
    # an unrelated CWD errors clearly. Codex round 3 flagged the
    # in-repo-subdirectory case; round 9 flagged that resolving to
    # ``_get_project_dir()`` broke the installed-CLI case. CWD matches
    # the existing convention and works for both via the same rule.
    config_path = Path("deploy_config.toml")
    if not config_path.exists():
        print(
            f"error: deploy_config.toml not found at {config_path.resolve()}. "
            f"Run from the project directory containing deploy_config.toml, "
            f"or copy deploy_config.toml.example and configure it.",
            file=sys.stderr,
        )
        return None

    try:
        with config_path.open("r", encoding="utf-8") as f:
            return toml.load(f)
    except Exception as e:
        print(f"error: failed to parse {config_path}: {e}", file=sys.stderr)
        return None


_PLACEHOLDER_PROJECT = "your-gcp-project-id"


def _is_real_project_id(value: Optional[str]) -> bool:
    """Filter out unset / example placeholder values."""
    return bool(value) and value != _PLACEHOLDER_PROJECT


def _resolve_project_id(
    config: Optional[Dict[str, Any]] = None,
    profile: Optional[str] = None,
) -> Optional[str]:
    """Find the GCP project ID for the secrets sync.

    Order of precedence:

    1. ``GCP_PROJECT_ID`` env var (matches the bash script).
    2. ``[profiles.<profile>].gcp_project_id`` from ``deploy_config.toml``
       — only consulted when ``--profile`` was given. Cloud Run profiles
       can override the manager value (DeployManagerCore._load_profiles).
       Codex review on PR #1057 caught that we ignored this earlier.
    3. ``[manager].gcp_project_id``.

    With ``profile=None`` (the default all-profiles scan), if any Cloud
    Run profile sets a ``gcp_project_id`` that disagrees with the
    manager's, refuse to pick a winner — print an error pointing the
    operator at ``--profile``.

    Returns None on error (the caller should propagate exit 1).
    """
    env_value = os.getenv("GCP_PROJECT_ID")
    if env_value and _is_real_project_id(env_value):
        return env_value
    if env_value:
        # Env was set but to the example placeholder. Build's resolver
        # rejects this same shape; secrets-sync now mirrors. Codex
        # review on the final epic→main PR caught the inconsistency.
        print(
            f"error: GCP_PROJECT_ID is set to the example placeholder "
            f"'{env_value}'. Set it to your real GCP project ID.",
            file=sys.stderr,
        )
        return None

    if config is None:
        config = _load_deploy_config_for_secrets()
        if config is None:
            return None

    manager_section = config.get("manager", {}) or {}
    manager_value = manager_section.get("gcp_project_id")

    profiles = config.get("profiles", {}) or {}

    if profile is not None:
        prof_data = profiles.get(profile, {}) or {}
        prof_value = prof_data.get("gcp_project_id")
        if _is_real_project_id(prof_value):
            return prof_value
        if _is_real_project_id(manager_value):
            return manager_value
        print(
            f"error: GCP project ID not set for profile '{profile}'. "
            f"Either export GCP_PROJECT_ID, set [manager].gcp_project_id, "
            f"or set [profiles.{profile}].gcp_project_id in "
            f"deploy_config.toml.",
            file=sys.stderr,
        )
        return None

    # Default scan: only Cloud Run profiles that *actually contribute* a
    # Secret Manager ref need a project ID. A profile with no [secrets]
    # section won't drive any sync work and shouldn't be able to fail the
    # preflight (codex review on PR #1057 v7 → v8). Every entry of a Cloud
    # Run [secrets] section is a reference (derive_secret_mapping refuses
    # anything else), so any entry counts.
    def _has_syncable_secret(prof_data: Optional[Dict[str, Any]]) -> bool:
        return bool((prof_data or {}).get("secrets"))

    cloudrun_profiles = [
        (name, data) for name, data in profiles.items()
        if (data or {}).get("provider", "cloudrun").lower() in {"cloudrun", "cloud_run"}
        and _has_syncable_secret(data)
    ]

    effective: Dict[str, Optional[str]] = {}
    for name, data in cloudrun_profiles:
        prof_value = (data or {}).get("gcp_project_id")
        if _is_real_project_id(prof_value):
            effective[name] = prof_value
        elif _is_real_project_id(manager_value):
            effective[name] = manager_value
        else:
            effective[name] = None

    if cloudrun_profiles:
        unset = sorted(n for n, v in effective.items() if v is None)
        if unset:
            print(
                "error: Cloud Run profile(s) have no GCP project ID "
                f"({', '.join(unset)}). Either set [manager].gcp_project_id, "
                f"set [profiles.<name>.gcp_project_id] for those profiles, "
                f"export GCP_PROJECT_ID, or use `--profile <name>` to sync a "
                f"single configured profile.",
                file=sys.stderr,
            )
            return None

        distinct = sorted({v for v in effective.values() if v is not None})
        if len(distinct) > 1:
            print(
                "error: Cloud Run profiles target different GCP projects "
                f"({', '.join(distinct)}). Use `--profile <name>` to sync "
                "one profile's secrets, or align gcp_project_id across "
                "profiles.",
                file=sys.stderr,
            )
            return None

        return distinct[0]

    if _is_real_project_id(manager_value):
        return manager_value

    print(
        "error: GCP project ID not set. Either export GCP_PROJECT_ID or "
        "set [manager].gcp_project_id in deploy_config.toml.",
        file=sys.stderr,
    )
    return None


def _cmd_deploy_secrets(args) -> int:
    """``kestrel deploy secrets <subverb>`` dispatcher.

    Currently only ``sync`` is implemented — future verbs (``list``,
    ``rotate``) would land here. The subverb is in ``args.profile``
    because the existing CLI shape uses ``profile`` as the second
    positional slot regardless of what the first slot means.
    """
    subverb = args.profile  # second positional = secrets subverb

    if subverb is None:
        print(
            "Usage: kestrel deploy secrets sync [--profile NAME] "
            "[--env-file PATH] [--dry-run] [--json]",
            file=sys.stderr,
        )
        return 1

    if subverb != "sync":
        print(
            f"error: unknown secrets subverb '{subverb}'. "
            f"Available: sync.",
            file=sys.stderr,
        )
        return 1

    return _cmd_deploy_secrets_sync(args)


def _cmd_deploy_secrets_sync(args) -> int:
    """Run the actual sync — port of scripts/cloudrun/setup_secrets.sh.

    Always prints a per-secret result line and a summary footer so the
    operator can see exactly what happened. Exit code is 0 unless any
    result has ``action == "error"``.
    """
    # Lazy import keeps test_cli_deploy.py's existing tests independent
    # of the secrets module surface.
    from kestrel_sovereign.features.deploy.secrets import (
        ACTION_CREATED,
        ACTION_DRY_RUN_CREATE,
        ACTION_DRY_RUN_UPDATE,
        ACTION_ERROR,
        ACTION_SKIPPED,
        ACTION_UPDATED,
        sync_all_secrets,
    )
    from kestrel_sovereign.features.deploy.contract import (
        ContractOperation,
        require_capabilities,
    )
    from kestrel_sovereign.features.deploy.providers.azure_container import (
        AzureContainerProvider,
    )
    from kestrel_sovereign.features.deploy.providers.cloudrun import CloudRunProvider

    config = _load_deploy_config_for_secrets()
    if config is None:
        return 1

    # ``--profile`` (dest=secrets_profile) is the secrets-namespace flag —
    # the second positional ``profile`` is the subverb name (``sync``).
    profile = args.secrets_profile

    # The sync runs through a backend that declares SYNC_SECRETS (X1). An
    # Azure profile's store does not: Key Vault values are set with Azure's
    # own tools, and this command never writes one.
    profile_data = ((config.get("profiles") or {}).get(profile) or {}) if profile else {}
    if str(profile_data.get("provider", "cloudrun")).lower() in {
        "azure",
        "azure_container_apps",
    }:
        try:
            require_capabilities(
                AzureContainerProvider,
                {ContractOperation.SYNC_SECRETS},
                needed_by=f"kestrel deploy secrets sync --profile {profile}",
            )
        except DeployManagerError as e:
            print(f"error: {e}", file=sys.stderr)
            return 1

    project_id = _resolve_project_id(config=config, profile=profile)
    if project_id is None:
        return 1
    try:
        store = CloudRunProvider(project_id=project_id)
        require_capabilities(
            store, {ContractOperation.SYNC_SECRETS}, needed_by="kestrel deploy secrets sync"
        )
    except DeployManagerError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1

    # Default ``.env`` resolves to CWD (same convention as
    # ``deploy_config.toml`` above — see _load_deploy_config_for_secrets
    # for the rationale). An explicit ``--env-file`` value is used as-
    # given (caller-CWD relative).
    env_path = Path(args.env_file) if args.env_file else Path(".env")

    try:
        results = sync_all_secrets(
            config,
            env_path,
            store,
            profile=profile,
            dry_run=args.dry_run,
        )
    except FileNotFoundError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    except KeyError as e:
        # derive_secret_mapping raises KeyError for unknown profile name.
        print(f"error: {e.args[0] if e.args else e}", file=sys.stderr)
        return 1
    except ValueError as e:
        # Conflicting secret name across profiles.
        print(f"error: {e}", file=sys.stderr)
        return 1
    except Exception as e:  # noqa: BLE001
        # SDK construction failure (e.g. no ADC creds) shows up here. We
        # surface the message rather than a traceback because operators
        # care about "fix your auth" not "look at line 412".
        print(f"error: secrets sync failed: {e}", file=sys.stderr)
        return 1

    if args.json:
        # Render dataclasses as plain dicts for stable JSON.
        payload = {
            "success": all(r.action != ACTION_ERROR for r in results),
            "project_id": project_id,
            "profile": profile,
            "dry_run": args.dry_run,
            "results": [
                {
                    "secret_name": r.secret_name,
                    "env_var": r.env_var,
                    "action": r.action,
                    "detail": r.detail,
                    "ref": secret_ref_text(r.ref) if r.ref is not None else None,
                }
                for r in results
            ],
        }
        print(json.dumps(payload, indent=2))
        return 0 if payload["success"] else 1

    # Pretty output.
    if not results:
        print(
            "no Secret Manager refs found in deploy_config "
            f"(profile={profile or 'all'}); nothing to sync."
        )
        return 0

    for r in results:
        print(_render_secret_result(r))

    counts = {
        ACTION_CREATED: 0,
        ACTION_UPDATED: 0,
        ACTION_SKIPPED: 0,
        ACTION_ERROR: 0,
        ACTION_DRY_RUN_CREATE: 0,
        ACTION_DRY_RUN_UPDATE: 0,
    }
    for r in results:
        counts[r.action] = counts.get(r.action, 0) + 1

    summary_parts = []
    if counts[ACTION_CREATED]:
        summary_parts.append(f"{counts[ACTION_CREATED]} created")
    if counts[ACTION_UPDATED]:
        summary_parts.append(f"{counts[ACTION_UPDATED]} updated")
    if counts[ACTION_DRY_RUN_CREATE]:
        summary_parts.append(f"{counts[ACTION_DRY_RUN_CREATE]} would-create")
    if counts[ACTION_DRY_RUN_UPDATE]:
        summary_parts.append(f"{counts[ACTION_DRY_RUN_UPDATE]} would-update")
    summary_parts.append(f"{counts[ACTION_SKIPPED]} skipped")
    summary_parts.append(f"{counts[ACTION_ERROR]} errors")
    print(", ".join(summary_parts))

    return 0 if counts[ACTION_ERROR] == 0 else 1


# ---------------------------------------------------------------------------
# ``kestrel deploy build`` — port of scripts/cloudrun/build.sh
# ---------------------------------------------------------------------------

def _cmd_deploy_build(args) -> int:
    """Build the canonical images and push each to its backend registry.

    Builds (and, by default, pushes) :data:`DEFAULT_TARGETS`. ``--target
    NAME`` narrows to one image; ``--no-push`` keeps the build local;
    ``--no-multi-arch`` falls back to plain ``docker build``;
    ``--platforms`` overrides the buildx platform list.

    ``--tag`` is required and concrete (``latest``/``current`` refused).
    A pushed image is reported with the digest its registry reads back
    for that tag; ``kestrel deploy <profile> --tag`` deploys that digest.

    Without ``--profile`` the images push to the Cloud Run registry of the
    project ``GCP_PROJECT_ID`` or ``[manager].gcp_project_id`` names (the
    CI path). ``--profile NAME`` builds the one image that profile deploys
    (:meth:`DeployManager.build_target_for`: named by ``image_name_for``,
    the name its release reads back, from the profile's ``dockerfile``) and
    pushes it to that profile's backend registry (``registry`` in the
    profile; an Azure profile must set it). Only the hooks naming that
    image run.

    No credential is passed into a build. ``[[build.pre_build]]`` hooks in
    ``deploy_config.toml`` stage private inputs on this machine first.
    """
    from kestrel_sovereign.features.deploy.build import (
        DEFAULT_TARGETS,
        BuildError,
        build_all,
        load_pre_build_hooks,
    )
    from kestrel_sovereign.features.deploy.contract import (
        ContractOperation,
        require_capabilities,
        require_release_tag,
    )
    from kestrel_sovereign.features.deploy.providers.cloudrun import CloudRunProvider

    def refuse(message: str) -> int:
        if args.json:
            print(json.dumps({"success": False, "error": message}, indent=2))
        else:
            print(f"error: {message}", file=sys.stderr)
        return 1

    config = _load_deploy_config_for_secrets()
    if config is None:
        # _load_deploy_config_for_secrets already printed the error.
        return 1

    # The tag comes from ``--tag`` or, as with the retired build.sh, the
    # positional slot (``kestrel deploy build v1.2.3``). It is required:
    # there is no default tag, because a default would be a moving alias.
    tag = args.tag or getattr(args, "profile", None)
    if not tag:
        return refuse(
            "kestrel deploy build requires --tag (e.g. --tag v1.2.3 or --tag dev-abc1234)"
        )
    try:
        tag = require_release_tag(tag)
        hooks = load_pre_build_hooks(config)
    except DeployManagerError as e:
        return refuse(str(e))

    profile_name = args.secrets_profile
    profile = None
    targets = list(DEFAULT_TARGETS)
    if profile_name:
        if args.build_target:
            return refuse(
                "--profile builds the one image that profile deploys; "
                "drop --target, or drop --profile to choose an image"
            )
        try:
            manager = DeployManager(config)
            profile = manager.get_profile(profile_name)
            registry = manager.get_provider(profile_name)
            # The image this profile deploys, named as its release reads it
            # back, built from the profile's own Dockerfile (#4412 L2c).
            targets = [manager.build_target_for(profile_name)]
        except DeployManagerError as e:
            return refuse(str(e))
    else:
        # The unscoped build pushes to the Cloud Run registry of one
        # project: env wins outright, else ``[manager].gcp_project_id``.
        # Deliberately NOT the secrets-sync resolver, which refuses configs
        # whose Cloud Run profiles target different projects: right for
        # syncing secrets, wrong for one build (codex review on PR #1060).
        env_project = os.getenv("GCP_PROJECT_ID")
        if env_project and not _is_real_project_id(env_project):
            return refuse(
                f"GCP_PROJECT_ID is set to the example placeholder '{env_project}'. "
                "Set it to your real GCP project ID."
            )
        project_id = env_project or (config.get("manager", {}) or {}).get("gcp_project_id")
        if not _is_real_project_id(project_id):
            return refuse(
                "GCP project ID not set. Either export GCP_PROJECT_ID or set "
                "[manager].gcp_project_id in deploy_config.toml, or build for a "
                "profile with --profile NAME."
            )
        try:
            registry = CloudRunProvider(project_id=project_id)
        except DeployManagerError as e:
            return refuse(str(e))
        if args.build_target:
            matching = [t for t in targets if t.image_name == args.build_target]
            if not matching:
                available = ", ".join(t.image_name for t in DEFAULT_TARGETS)
                return refuse(
                    f"unknown build target '{args.build_target}'. Available: {available}."
                )
            targets = matching

    push = not args.no_push
    multi_arch = not args.no_multi_arch
    if push:
        try:
            require_capabilities(
                registry, {ContractOperation.PUSH_IMAGE}, needed_by="kestrel deploy build"
            )
        except DeployManagerError as e:
            return refuse(str(e))

    # Platforms: comma-split if provided. ``--push`` defaults to
    # multi-arch; ``--no-push`` defaults to single-arch (linux/amd64)
    # because buildx ``--load`` doesn't support multi-arch (codex review
    # on PR #1060).
    if args.build_platforms:
        platforms = tuple(
            p.strip() for p in args.build_platforms.split(",") if p.strip()
        )
        if not platforms:
            return refuse(
                "--platforms must be a non-empty comma-separated list "
                "(e.g. linux/amd64,linux/arm64)."
            )
    elif push or not multi_arch:
        platforms = ("linux/amd64", "linux/arm64")
    else:
        platforms = ("linux/amd64",)

    try:
        if not args.json:
            # Pre-build banner so the operator sees what's about to happen
            # before docker buildx prints its own (long) progress lines.
            for tgt in targets:
                repository = registry.image_repository(profile, tgt.image_name)
                print(f"building {tgt.image_name}: {tgt.dockerfile} -> {repository}:{tag}")
        results = build_all(
            registry=registry,
            tag=tag,
            profile=profile,
            targets=targets,
            platforms=platforms,
            push=push,
            multi_arch=multi_arch,
            pre_build_hooks=hooks,
        )
    except BuildError as e:
        # ``build_all`` attaches partial successes; render them so the
        # operator sees what got built before the failure.
        if args.json:
            payload = {
                "success": False,
                "tag": tag,
                "error": {
                    "step": e.step,
                    "image_ref": e.image_ref,
                    "command": e.command,
                    "stderr": e.stderr,
                },
                "results": [_build_result_json(r) for r in e.partial_results],
            }
            print(json.dumps(payload, indent=2))
        else:
            for r in e.partial_results:
                print(_render_build_result(r))
            print(f"error: {e.step} failed for {e.image_ref}", file=sys.stderr)
            if e.stderr:
                print(e.stderr, file=sys.stderr)
        return 1
    except (DeployManagerError, ValueError, OSError) as e:
        # A refused tag, registry, Dockerfile or hook declaration; the
        # single-platform ``--load`` rule; docker not on PATH.
        return refuse(f"build failed: {e}")

    if args.json:
        payload = {
            "success": True,
            "tag": tag,
            "results": [_build_result_json(r) for r in results],
        }
        print(json.dumps(payload, indent=2))
        return 0

    for r in results:
        print(_render_build_result(r))
    print(f"{len(results)} built, 0 errors")
    return 0


def _build_result_json(result) -> Dict[str, Any]:
    return {
        "image_name": result.target.image_name,
        "image_refs": result.image_refs,
        "image": str(result.image) if result.image is not None else None,
        "pushed": result.pushed,
        "duration_seconds": result.duration_seconds,
    }


def _render_build_result(result) -> str:
    duration = (
        f"{result.duration_seconds:.1f}s" if result.duration_seconds is not None else "?s"
    )
    state = f"pushed as {result.image}" if result.image is not None else "local only"
    return f"built {result.target.image_name} in {duration} ({state})"


# ---------------------------------------------------------------------------
# stop_the_world releases and their lock (#4412 L5)
# ---------------------------------------------------------------------------

def _operator_identity() -> Optional[str]:
    """``user@host`` for the lock record, or None (printed) if it cannot be read."""
    try:
        user = getpass.getuser()
    except (OSError, KeyError) as e:
        print(f"error: cannot tell which operator is running this: {e}", file=sys.stderr)
        return None
    return f"{user}@{socket.gethostname()}"


def _cmd_deploy_release(args) -> int:
    """``kestrel deploy release <profile> --tag TAG``."""
    profile_name = _resolve_profile_name(args, subcommand="release")
    if profile_name is None:
        return 1
    if not args.tag:
        print(
            f"error: `kestrel deploy release {profile_name}` requires --tag: the concrete "
            "tag the image was built with (e.g. --tag v1.2.3)",
            file=sys.stderr,
        )
        return 1
    holder = _operator_identity()
    if holder is None:
        return 1
    manager = _build_manager()
    if manager is None:
        return 1
    result = asyncio.run(manager.release_profile(profile_name, args.tag, holder=holder))
    if args.json:
        print(json.dumps(result.to_dict(), indent=2, default=str))
    else:
        _print_release_outcome(result.to_dict())
    return 0 if result.succeeded else 1


def _print_release_outcome(result: Dict[str, Any]) -> None:
    """The release id, digest, phase and outcome first; then everything else."""
    out = sys.stdout if result["success"] else sys.stderr
    verdict = "succeeded" if result["success"] else "did NOT succeed"
    print(
        f"release {result['release_id']} of {result['profile']} {verdict}: "
        f"outcome {result['outcome']} at phase {result['phase']}",
        file=out,
    )
    print(f"  image: {result['image']}", file=out)
    failure = result.get("failure")
    if failure:
        print(f"  error at {failure['phase']}: {failure['error']}", file=out)
    for key in ("lock_error", "record_error"):
        if result.get(key):
            print(f"  {key}: {result[key]}", file=out)
    if result["outcome"] == "failed_hold":
        print(
            "  the deploy lock is in failed_hold: no release can run until an operator "
            "checks the database against the restore point and runs "
            f"`kestrel deploy lock clear-hold {result['profile']} --token "
            f"{result.get('lock_token')} --note ...`",
            file=out,
        )
    _print_kv(result)


def _cmd_deploy_lock(args) -> int:
    """``kestrel deploy lock status|clear-hold <profile>``."""
    verb = args.profile
    if verb not in _LOCK_VERBS:
        print(
            "error: `kestrel deploy lock` takes one of: "
            f"{', '.join(_LOCK_VERBS)} (e.g. `kestrel deploy lock status prod`)",
            file=sys.stderr,
        )
        return 1
    profile_name = args.lock_profile
    if not profile_name:
        print(f"error: `kestrel deploy lock {verb}` requires a profile name", file=sys.stderr)
        return 1
    if verb == "status":
        manager = _build_manager()
        if manager is None:
            return 1
        result = asyncio.run(manager.deploy_lock_status(profile_name))
    else:
        if args.lock_token is None or not args.lock_note:
            print(
                f"error: `kestrel deploy lock clear-hold {profile_name}` requires --token "
                "(from `kestrel deploy lock status`) and --note (what was checked)",
                file=sys.stderr,
            )
            return 1
        operator = _operator_identity()
        if operator is None:
            return 1
        manager = _build_manager()
        if manager is None:
            return 1
        result = asyncio.run(
            manager.clear_deploy_hold(
                profile_name, token=args.lock_token, operator=operator, note=args.lock_note
            )
        )
    if args.json:
        print(json.dumps(result, indent=2, default=str))
    elif result.get("success"):
        _print_kv(result)
    else:
        print(f"error: {result.get('error')}", file=sys.stderr)
    return 0 if result.get("success") else 1


# ---------------------------------------------------------------------------
# Top-level dispatcher
# ---------------------------------------------------------------------------

def cmd_deploy(args) -> int:
    """Top-level dispatcher for ``kestrel deploy ...``.

    Disambiguates positional ``target``: if it matches a known subcommand
    keyword (``status``, ``teardown``, ``logs``, ``list``, ``health``,
    ``secrets``) we route to that handler; otherwise we treat it as a
    profile name to deploy.
    """
    target = args.target

    if target is None:
        print(
            "Usage: kestrel deploy <profile> --tag TAG\n"
            "       kestrel deploy status\n"
            "       kestrel deploy teardown <profile>\n"
            "       kestrel deploy logs <profile> [--lines N]\n"
            "       kestrel deploy list\n"
            "       kestrel deploy health <profile>\n"
            "       kestrel deploy secrets sync [--profile NAME] [--env-file PATH] [--dry-run]\n"
            "       kestrel deploy build --tag TAG [--profile NAME | --target NAME] "
            "[--no-push] [--no-multi-arch] [--platforms LIST]\n"
            "       kestrel deploy release <profile> --tag TAG\n"
            "       kestrel deploy lock status <profile>\n"
            "       kestrel deploy lock clear-hold <profile> --token N --note TEXT",
            file=sys.stderr,
        )
        return 1

    if target == "status":
        return _cmd_deploy_status(args)
    if target == "teardown":
        return _cmd_deploy_teardown(args)
    if target == "logs":
        return _cmd_deploy_logs(args)
    if target == "list":
        return _cmd_deploy_list(args)
    if target == "health":
        return _cmd_deploy_health(args)
    if target == "secrets":
        return _cmd_deploy_secrets(args)
    if target == "build":
        return _cmd_deploy_build(args)
    if target == "release":
        return _cmd_deploy_release(args)
    if target == "lock":
        return _cmd_deploy_lock(args)

    # Anything else: treat as a profile name to deploy.
    return _cmd_deploy_profile(args, target)


__all__ = [
    "add_deploy_subcommands",
    "cmd_deploy",
]
