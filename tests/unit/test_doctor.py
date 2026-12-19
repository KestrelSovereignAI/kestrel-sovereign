"""Unit tests for kestrel_sovereign.doctor."""

from __future__ import annotations

from contextlib import closing
from pathlib import Path
from uuid import uuid4

import toml
from cryptography.fernet import Fernet

from kestrel_sovereign.doctor import (
    diagnose,
    format_report,
)
from kestrel_sovereign.hold import HoldAuthority
from kestrel_sovereign.hold.state import _HistoryAnchorFormat
from kestrel_sovereign.multi_agent.config import (
    MULTI_AGENT_CONFIG_FILENAME,
    HostConfig,
    LocalAgentConfig,
    MultiAgentConfig,
)
from kestrel_sovereign.setup.env_file import write_env
from kestrel_sovereign.setup.toml_file import write_toml


def _seed_ready(tmp_path: Path) -> None:
    """Build a fully-ready project tree."""
    write_env(
        tmp_path / ".env",
        {
            "KESTREL_DATA_KEY": Fernet.generate_key().decode("ascii"),
            "OPENAI_API_KEY": "sk-x",
        },
    )
    write_toml(
        tmp_path / "kestrel.toml",
        {
            "llm": {
                "route_priority": ["openai:api"],
                "vendors": {
                    "openai": {
                        "is_cloud": True,
                        "routes": {
                            "api": {
                                "adapter": "OpenAIAdapter",
                                "api_key_env": "OPENAI_API_KEY",
                            }
                        },
                    }
                },
            }
        },
    )
    multi_agent = MultiAgentConfig(
        host=HostConfig(),
        agents={
            "Test": LocalAgentConfig(
                data_dir=Path("agent_data/test"), port=8801, autostart=True
            )
        },
    )
    multi_agent.save(tmp_path / MULTI_AGENT_CONFIG_FILENAME)
    db_dir = tmp_path / "agent_data" / "test"
    db_dir.mkdir(parents=True)
    (db_dir / "kestrel_prime.db").write_bytes(b"")


def test_doctor_reports_ready_when_everything_set(tmp_path):
    _seed_ready(tmp_path)
    report = diagnose(tmp_path)
    assert report.ready, f"fail={report.fail}"
    assert report.fail == []


def test_doctor_blocks_on_missing_data_key(tmp_path):
    _seed_ready(tmp_path)
    # Wipe .env
    (tmp_path / ".env").unlink()
    report = diagnose(tmp_path)
    assert not report.ready
    assert any("KESTREL_DATA_KEY" in m for m in report.fail)


def test_doctor_blocks_on_empty_route_priority(tmp_path):
    _seed_ready(tmp_path)
    write_toml(
        tmp_path / "kestrel.toml",
        {"llm": {"route_priority": []}},
        deep_merge=False,
    )
    report = diagnose(tmp_path)
    assert not report.ready
    assert any("route_priority" in m for m in report.fail)


def test_doctor_blocks_on_missing_api_key_env(tmp_path):
    _seed_ready(tmp_path)
    # Remove OPENAI_API_KEY but keep route
    p = tmp_path / ".env"
    text = p.read_text()
    p.write_text(
        "\n".join(
            line for line in text.splitlines() if not line.startswith("OPENAI_API_KEY=")
        )
        + "\n"
    )
    report = diagnose(tmp_path)
    assert not report.ready
    assert any("OPENAI_API_KEY" in m for m in report.fail)


def test_doctor_accepts_openrouter_management_key_only_undeclared_env(tmp_path):
    """Management-key-only OpenRouter passes doctor even when the route
    TOML omits ``management_api_key_env`` (#2245).

    setup --check accepts this shape via the vendor default fallback;
    doctor must agree or a valid setup fails ``kestrel doctor``.
    """
    _seed_ready(tmp_path)
    write_env(
        tmp_path / ".env",
        {
            "KESTREL_DATA_KEY": Fernet.generate_key().decode("ascii"),
            "OPENROUTER_MANAGEMENT_API_KEY": "sk-mgmt-x",
        },
    )
    write_toml(
        tmp_path / "kestrel.toml",
        {
            "llm": {
                "route_priority": ["openrouter:api"],
                "vendors": {
                    "openrouter": {
                        "is_cloud": True,
                        "routes": {
                            "api": {
                                "adapter": "OpenRouterAdapter",
                                # NOTE: no management_api_key_env declared —
                                # doctor must fall back to the vendor alt key.
                                "api_key_env": "OPENROUTER_API_KEY",
                            }
                        },
                    }
                },
            }
        },
        deep_merge=False,
    )
    report = diagnose(tmp_path)
    assert report.ready, f"fail={report.fail}"
    assert not any("OPENROUTER_API_KEY not set" in m for m in report.fail)


def test_doctor_blocks_when_no_agents(tmp_path):
    _seed_ready(tmp_path)
    (tmp_path / "multi_agent.toml").unlink()
    report = diagnose(tmp_path)
    assert not report.ready
    assert any("agent" in m.lower() for m in report.fail)


def test_doctor_blocks_when_agent_db_missing(tmp_path):
    _seed_ready(tmp_path)
    (tmp_path / "agent_data" / "test" / "kestrel_prime.db").unlink()
    report = diagnose(tmp_path)
    assert not report.ready
    assert any("kestrel_prime.db" in m for m in report.fail)


def test_doctor_reports_host_custody_overlap_without_reloading_config(
    tmp_path,
    monkeypatch,
):
    """An invalid custody graph is one finding, not an escaping traceback."""

    _seed_ready(tmp_path)
    write_env(
        tmp_path / ".env",
        {
            "KESTREL_DATA_KEY": Fernet.generate_key().decode("ascii"),
            "OPENAI_API_KEY": "sk-x",
            "KESTREL_HOST_DB_PATH": str(
                tmp_path / "agent_data" / "test" / "host-features.db"
            ),
        },
    )
    original_load = MultiAgentConfig.load.__func__
    calls = 0

    def counted_load(cls, *args, **kwargs):
        nonlocal calls
        calls += 1
        return original_load(cls, *args, **kwargs)

    monkeypatch.setattr(MultiAgentConfig, "load", classmethod(counted_load))

    report = diagnose(tmp_path)

    assert not report.ready
    assert any(
        "multi-agent configuration is invalid" in item
        and "overlaps host Hold custody" in item
        for item in report.fail
    )
    assert calls == 1


def test_format_report_renders_lines(tmp_path):
    _seed_ready(tmp_path)
    report = diagnose(tmp_path)
    text = format_report(report)
    assert "✅" in text
    assert "Ready" in text


def test_format_report_says_not_ready_when_blocked(tmp_path):
    """Empty project should produce a not-ready message."""
    report = diagnose(tmp_path)
    text = format_report(report)
    assert "Not ready" in text
    assert "❌" in text


def test_doctor_reports_legacy_identity_export_permissions_without_reading(tmp_path):
    _seed_ready(tmp_path)
    export_root = tmp_path / "agent_data"
    legacy = export_root / "identity_legacy.json"
    secret = "doctor-must-not-echo-or-parse-this-secret"
    legacy.write_text(secret, encoding="utf-8")
    legacy.chmod(0o644)

    report = diagnose(tmp_path)

    warning = next(message for message in report.warn if "identity-export" in message)
    assert "metadata-only" in warning
    assert "harden-exports" in warning
    assert secret not in warning
    assert legacy.read_text(encoding="utf-8") == secret


def test_doctor_accepts_private_identity_export_metadata(tmp_path):
    _seed_ready(tmp_path)
    export_root = tmp_path / "agent_data"
    export_root.chmod(0o700)
    private = export_root / "identity_private.json"
    private.write_text("private", encoding="utf-8")
    private.chmod(0o600)

    report = diagnose(tmp_path)

    assert not any("identity-export" in message for message in report.warn)


# ---------------------------------------------------------------------------
# Constitution drift detection
#
# Strategy: build a real SQLite DB with the schema the inception service
# produces, plus a real KESTREL_CONSTITUTION.md, and let the doctor read
# it. We synthesize the DB directly so these tests don't need to spin
# up the heavy async inception path.
# ---------------------------------------------------------------------------


import hashlib
import json
import os
import sqlite3

import pytest

from kestrel_sovereign.doctor import (
    _anchored_constitution_hash,
    _anchored_emancipation_contract,
    _GovernanceSource,
    _NoAgentNode,
    _NoHashProperty,
    _UnreadableDB,
)

_TEST_DID = "did:test:Test"


def _anchor(
    db_path, agent_did: str = _TEST_DID, *, ownership_settled: bool = True
) -> _GovernanceSource:
    """A source that reads the local anchor — the SQLite host's shape.

    The readers take a :class:`_GovernanceSource` rather than a path, because
    on a PostgreSQL host the anchor holds the *birth record* and the live
    governance is elsewhere (#2892). These helper-level tests are about the
    SQLite reading itself, so they say which database they mean rather than
    relying on a default.

    ``agent_did`` is required on both backends: the runtime's store is bound to
    it everywhere, so every governance read carries an ownership predicate.

    ``ownership_settled`` defaults to True — a database the runtime has already
    booted against, which is what these reader tests are about. It is what
    selects the scoped SQL; before #2649 is recorded complete the legacy reads
    are the faithful ones, because boot is about to assign the witnesses a
    scoped read would hide.
    """
    return _GovernanceSource(
        anchor_path=db_path,
        agent_did=agent_did,
        ownership_settled=ownership_settled,
    )


# Sentinel default: "make the governed_by edge target the stored hash",
# distinguishable from an explicit None (= no edge at all).
_EDGE_MATCHES_ANCHOR = object()


def _seed_with_anchored_constitution(
    tmp_path: Path,
    *,
    constitution_text: bytes,
    stored_hash: str | None,
    governed_by_target: object = _EDGE_MATCHES_ANCHOR,
    overlay_anchor: object = None,
    create_edges_table: bool = True,
    witness_node: bool = True,
    witness_edge: bool = True,
) -> None:
    """Build a project tree where the agent's anchored hash is exactly ``stored_hash``.

    Pass ``stored_hash=None`` to omit the constitution_hash property
    entirely (older-agent scenario).

    By default the DB carries the realistic inception governance wiring:
    a ``graph_edges`` table with an ``agent --governed_by--> stored_hash``
    edge. ``governed_by_target`` overrides the edge target (a stale-anchor
    DB) or, when ``None``, omits the edge. ``create_edges_table=False``
    synthesizes a legacy DB with no ``graph_edges`` table at all.
    ``overlay_anchor`` sets ``constitution_overlay_hash`` on the agent node.

    Always writes to ``tmp_path / "agent_data" / "test"`` to match the
    lowercase data_dir produced by ``_seed_ready``. On case-sensitive
    filesystems (Linux) ``"test"`` and ``"Test"`` are different
    directories, and the multi_agent's ``data_dir=Path("agent_data/test")``
    is what doctor reads — anchoring elsewhere would silently
    write into the wrong location.
    """
    _seed_ready(tmp_path)

    # Match the path _seed_ready uses (multi_agent says data_dir is
    # "agent_data/test" — lowercase, regardless of the agent's name).
    db_path = tmp_path / "agent_data" / "test" / "kestrel_prime.db"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()

    properties: dict = {"name": "Test"}
    if stored_hash is not None:
        properties["constitution_hash"] = stored_hash
    if overlay_anchor is not None:
        properties["constitution_overlay_hash"] = overlay_anchor

    if governed_by_target is _EDGE_MATCHES_ANCHOR:
        governed_by_target = stored_hash

    with closing(sqlite3.connect(str(db_path))) as conn, conn:
        conn.executescript(
            """
            CREATE TABLE graph_nodes (
                node_id TEXT PRIMARY KEY,
                node_type TEXT NOT NULL,
                label TEXT,
                properties TEXT
            );
            CREATE TABLE graph_node_owners (
                node_id TEXT NOT NULL,
                agent_id TEXT NOT NULL
            );
            CREATE TABLE graph_edge_owners (
                source_id TEXT NOT NULL,
                target_id TEXT NOT NULL,
                label TEXT NOT NULL,
                agent_id TEXT NOT NULL
            );
            CREATE TABLE schema_backfills (
                name TEXT PRIMARY KEY,
                completed_at TIMESTAMP
            );
            """
        )
        if create_edges_table:
            conn.executescript(
                """
                CREATE TABLE graph_edges (
                    source_id TEXT NOT NULL,
                    target_id TEXT NOT NULL,
                    label TEXT NOT NULL,
                    properties TEXT
                );
                """
            )
        conn.execute(
            "INSERT INTO graph_nodes(node_id, node_type, label, properties) "
            "VALUES (?, 'agent', ?, ?)",
            ("did:test:Test", "Test", json.dumps(properties)),
        )
        # The ownership witness a real write always lays down beside the row
        # (``AsyncGraphStore.add_node`` -> ``record_graph_node_owner``). It is
        # what the bound runtime store actually matches on, so a seed without
        # it is not a healthy agent — it is the invisible-row case.
        conn.execute("INSERT INTO schema_backfills VALUES ('ownership_2649', NULL)")
        conn.execute(
            "INSERT INTO schema_backfills VALUES ('ownership_4257_repair', NULL)"
        )
        if witness_node:
            conn.execute(
                "INSERT INTO graph_node_owners(node_id, agent_id) VALUES (?, ?)",
                ("did:test:Test", "did:test:Test"),
            )
        if create_edges_table and governed_by_target is not None:
            conn.execute(
                "INSERT INTO graph_edges(source_id, target_id, label, properties) "
                "VALUES (?, ?, 'governed_by', NULL)",
                ("did:test:Test", governed_by_target),
            )
            if witness_edge:
                conn.execute(
                    "INSERT INTO graph_edge_owners"
                    "(source_id, target_id, label, agent_id) "
                    "VALUES (?, ?, 'governed_by', ?)",
                    ("did:test:Test", governed_by_target, "did:test:Test"),
                )
        conn.commit()


def _patch_canonical(tmp_path: Path, content: bytes) -> Path:
    """Write a fake canonical constitution and return its path.

    Returns the path so callers can monkeypatch
    ``kestrel_sovereign.config.CONSTITUTION_PATH`` to point at it.
    """
    p = tmp_path / "FAKE_CONSTITUTION.md"
    p.write_bytes(content)
    return p


def test_constitution_drift_passes_when_hashes_match(tmp_path, monkeypatch):
    text = b"# Kestrel Constitution\nv1\n"
    canonical = _patch_canonical(tmp_path, text)
    monkeypatch.setattr("kestrel_sovereign.config.CONSTITUTION_PATH", str(canonical))
    _seed_with_anchored_constitution(
        tmp_path,
        constitution_text=text,
        stored_hash=hashlib.sha256(text).hexdigest(),
    )
    report = diagnose(tmp_path)
    assert any("constitution anchored to current file" in m for m in report.ok)
    # No drift fails generated.
    assert not any("constitution drift" in m for m in report.fail)


def test_constitution_drift_fails_when_file_changed(tmp_path, monkeypatch):
    """The bug we're catching: file edited, agent never reanchored."""
    original = b"# Kestrel Constitution\nv1\n"
    edited = b"# Kestrel Constitution\nv2 - amended\n"

    canonical = _patch_canonical(tmp_path, edited)
    monkeypatch.setattr("kestrel_sovereign.config.CONSTITUTION_PATH", str(canonical))
    _seed_with_anchored_constitution(
        tmp_path,
        constitution_text=original,
        stored_hash=hashlib.sha256(original).hexdigest(),
    )
    report = diagnose(tmp_path)
    drift_msgs = [m for m in report.fail if "constitution drift" in m]
    assert len(drift_msgs) == 1
    msg = drift_msgs[0]
    # The message must include both hashes (truncated) and a remediation
    # hint that points at the actual CLI command. The "Test" agent name
    # must appear in the suggested command, parameterised so users can
    # copy-paste.
    assert hashlib.sha256(original).hexdigest()[:12] in msg
    assert hashlib.sha256(edited).hexdigest()[:12] in msg
    assert "kestrel constitution reanchor --agent-name Test --force" in msg
    assert "DB is backed up first" in msg


def _signed_source_descriptor(
    tmp_path: Path, source: Path, *, source_kind: str = "external"
) -> tuple[Path, Path]:
    """An operator trust root and a descriptor selecting ``source`` (#2553).

    A ``package`` descriptor pins ``source``'s bytes and names no path."""
    from kestrel_sovereign.constitution.amendment_artifact import (
        did_document_from_legacy_public_key,
    )
    from kestrel_sovereign.constitution.source_descriptor import (
        build_legacy_signed_source_descriptor,
    )
    from kestrel_sovereign.security.crypto_suite import Secp256k1Suite

    keypair = Secp256k1Suite().generate_keypair()
    did = "did:pkh:eip155:1:0x0000000000000000000000000000000000d02553"
    root = tmp_path / "operator-root.did.json"
    root.write_text(
        json.dumps(did_document_from_legacy_public_key(did, keypair.public_key))
    )
    descriptor = tmp_path / "constitution-source.signed.json"
    descriptor.write_text(
        json.dumps(
            build_legacy_signed_source_descriptor(
                signer_did=did,
                source_kind=source_kind,
                source_path=str(source) if source_kind == "external" else None,
                content_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                private_key=keypair.private_key,
            )
        )
    )
    return root, descriptor


def test_constitution_drift_follows_a_signed_source_descriptor(tmp_path, monkeypatch):
    """An externally governed agent is checked against its external source."""
    package = _patch_canonical(tmp_path, b"# Kestrel Constitution\npackage\n")
    monkeypatch.setattr("kestrel_sovereign.config.CONSTITUTION_PATH", str(package))
    external = tmp_path / "CUSTOM.md"
    external.write_bytes(b"# Custom Constitution\nexternal\n")
    root, descriptor = _signed_source_descriptor(tmp_path, external)
    monkeypatch.setenv("KESTREL_SOVEREIGN_TRUST_ROOT_PATH", str(root))
    monkeypatch.setenv("KESTREL_CONSTITUTION_SOURCE_DESCRIPTOR_PATH", str(descriptor))
    _seed_with_anchored_constitution(
        tmp_path,
        constitution_text=external.read_bytes(),
        stored_hash=hashlib.sha256(external.read_bytes()).hexdigest(),
    )

    report = diagnose(tmp_path)

    assert any("constitution anchored to current file" in m for m in report.ok)
    assert not any("constitution drift" in m for m in report.fail)

    # Editing the external source after signing is a failure, not a skip.
    external.write_bytes(b"# Custom Constitution\nedited\n")
    report = diagnose(tmp_path)
    assert any(
        "cannot be trusted" in m and "changed after" in m for m in report.fail
    ), report.fail


def test_an_unverifiable_source_descriptor_fails_doctor(tmp_path, monkeypatch):
    """No trust root means the agent will Safe-Mode; doctor must say so."""
    text = b"# Kestrel Constitution\nv1\n"
    canonical = _patch_canonical(tmp_path, text)
    monkeypatch.setattr("kestrel_sovereign.config.CONSTITUTION_PATH", str(canonical))
    _, descriptor = _signed_source_descriptor(tmp_path, canonical)
    monkeypatch.delenv("KESTREL_SOVEREIGN_TRUST_ROOT_PATH", raising=False)
    monkeypatch.setenv("KESTREL_CONSTITUTION_SOURCE_DESCRIPTOR_PATH", str(descriptor))
    _seed_with_anchored_constitution(
        tmp_path,
        constitution_text=text,
        stored_hash=hashlib.sha256(text).hexdigest(),
    )

    report = diagnose(tmp_path)

    assert any(
        "governing constitution source cannot be trusted" in m for m in report.fail
    ), report.fail
    assert not any("constitution anchored to current file" in m for m in report.ok)


def _externally_governed(tmp_path: Path, monkeypatch) -> Path:
    """An agent anchored to, and governed by, a descriptor-selected external
    source. Returns that source."""
    package = _patch_canonical(tmp_path, b"# Kestrel Constitution\npackage\n")
    monkeypatch.setattr("kestrel_sovereign.config.CONSTITUTION_PATH", str(package))
    external = tmp_path / "CUSTOM.md"
    external.write_bytes(b"# Custom Constitution\nexternal\n")
    root, descriptor = _signed_source_descriptor(tmp_path, external)
    monkeypatch.setenv("KESTREL_SOVEREIGN_TRUST_ROOT_PATH", str(root))
    monkeypatch.setenv("KESTREL_CONSTITUTION_SOURCE_DESCRIPTOR_PATH", str(descriptor))
    _seed_with_anchored_constitution(
        tmp_path,
        constitution_text=external.read_bytes(),
        stored_hash=hashlib.sha256(external.read_bytes()).hexdigest(),
    )
    return external


def _make_unreadable(path: Path, how: str) -> None:
    if how == "deleted":
        path.unlink()
    elif how == "empty":
        path.write_bytes(b"")
    else:
        if os.geteuid() == 0:
            pytest.skip("root reads a mode-000 file")
        path.chmod(0)


def _drift_messages(report) -> list[str]:
    return [
        m
        for m in (*report.warn, *report.fail)
        if "constitution" in m.lower() and "skipped" in m
    ]


@pytest.mark.parametrize("how", ["deleted", "unreadable", "empty"])
def test_an_unreadable_descriptor_selected_source_fails_doctor(
    tmp_path, monkeypatch, how
):
    """A selected source never falls back to the package, so the runtime
    audit Safe-Modes the agent; doctor must not call that a skipped check
    and report Ready (#3451)."""
    external = _externally_governed(tmp_path, monkeypatch)
    _make_unreadable(external, how)
    try:
        report = diagnose(tmp_path)
    finally:
        if external.exists():
            external.chmod(0o600)

    assert not report.ready
    failures = [m for m in report.fail if str(external) in m]
    assert len(failures) == 1, report.fail
    assert "Test:" in failures[0]
    assert "Safe Mode" in failures[0]
    assert _drift_messages(report) == [], report.warn
    assert not any("constitution anchored to current file" in m for m in report.ok)


def test_an_unreadable_package_pinned_by_a_descriptor_fails_doctor(
    tmp_path, monkeypatch
):
    """A ``package`` descriptor selects the package too: once a descriptor
    chose it, an unreadable package is the agent's audit failure."""
    text = b"# Kestrel Constitution\nv1\n"
    package = _patch_canonical(tmp_path, text)
    monkeypatch.setattr("kestrel_sovereign.config.CONSTITUTION_PATH", str(package))
    root, descriptor = _signed_source_descriptor(
        tmp_path, package, source_kind="package"
    )
    monkeypatch.setenv("KESTREL_SOVEREIGN_TRUST_ROOT_PATH", str(root))
    monkeypatch.setenv("KESTREL_CONSTITUTION_SOURCE_DESCRIPTOR_PATH", str(descriptor))
    _seed_with_anchored_constitution(
        tmp_path,
        constitution_text=text,
        stored_hash=hashlib.sha256(text).hexdigest(),
    )
    assert any("constitution anchored to current file" in m for m in diagnose(tmp_path).ok)

    package.unlink()
    report = diagnose(tmp_path)

    assert not report.ready
    assert any(str(package) in m and "Safe Mode" in m for m in report.fail), report.fail
    assert _drift_messages(report) == [], report.warn


def test_an_unreadable_package_does_not_hide_an_external_source(
    tmp_path, monkeypatch
):
    """The package is not this agent's source, so it is not this agent's
    readability question (#3451): the external source is still checked."""
    external = _externally_governed(tmp_path, monkeypatch)
    monkeypatch.setattr(
        "kestrel_sovereign.config.CONSTITUTION_PATH",
        str(tmp_path / "does_not_exist.md"),
    )

    report = diagnose(tmp_path)

    assert any("constitution anchored to current file" in m for m in report.ok)
    assert _drift_messages(report) == [], report.warn
    assert not any("constitution" in m for m in report.fail), report.fail

    # ...including its failures: a tampered source is not hidden either.
    external.write_bytes(b"# Custom Constitution\ntampered\n")
    report = diagnose(tmp_path)

    assert not report.ready
    assert any(
        "cannot be trusted" in m and "changed after" in m for m in report.fail
    ), report.fail
    assert _drift_messages(report) == [], report.warn


def test_an_unreadable_package_is_reported_once_for_the_fleet(
    tmp_path, monkeypatch
):
    """With no descriptor the package governs every agent, and its being
    unreadable is one fact, not one per agent. It is a failure, not a
    skipped check: every one of those agents Safe-Modes at boot (#4519)."""
    monkeypatch.setattr(
        "kestrel_sovereign.config.CONSTITUTION_PATH",
        str(tmp_path / "does_not_exist.md"),
    )
    _seed_ready(tmp_path)
    multi_agent = MultiAgentConfig.load(tmp_path / MULTI_AGENT_CONFIG_FILENAME)
    multi_agent.agents["Other"] = LocalAgentConfig(
        data_dir=Path("agent_data/other"), port=8802, autostart=True
    )
    multi_agent.save(tmp_path / MULTI_AGENT_CONFIG_FILENAME)
    (tmp_path / "agent_data" / "other").mkdir(parents=True)
    (tmp_path / "agent_data" / "other" / "kestrel_prime.db").write_bytes(b"")

    report = diagnose(tmp_path)

    assert not report.ready
    failures = [
        m for m in report.fail if "Packaged governing constitution" in m
    ]
    assert len(failures) == 1, report.fail
    assert not any("cannot read canonical" in m for m in report.warn), report.warn


def test_constitution_drift_warns_on_missing_hash_property(tmp_path, monkeypatch):
    """Older agent that never anchored. Surfaced as a warning, not a fail —
    blocking would prevent users from upgrading to a hash-anchored agent."""
    text = b"# constitution\n"
    canonical = _patch_canonical(tmp_path, text)
    monkeypatch.setattr("kestrel_sovereign.config.CONSTITUTION_PATH", str(canonical))
    _seed_with_anchored_constitution(
        tmp_path,
        constitution_text=text,
        stored_hash=None,
    )
    report = diagnose(tmp_path)
    assert any("missing constitution_hash property" in m for m in report.warn)
    assert not any("constitution drift" in m for m in report.fail)


def test_constitution_drift_warns_on_unreadable_db(tmp_path, monkeypatch):
    """Sqlcipher-encrypted DB looks like 'file is not a database' to stock
    sqlite3 — must skip, not crash, not fail the whole doctor run."""
    text = b"# constitution\n"
    canonical = _patch_canonical(tmp_path, text)
    monkeypatch.setattr("kestrel_sovereign.config.CONSTITUTION_PATH", str(canonical))
    _seed_ready(tmp_path)
    # Replace the empty-bytes DB with garbage that will fail to parse.
    db_path = tmp_path / "agent_data" / "test" / "kestrel_prime.db"
    db_path.write_bytes(b"this is not a sqlite database, deliberately")
    report = diagnose(tmp_path)
    assert any(
        "constitution drift check skipped" in m and "DB unreadable" in m
        for m in report.warn
    )
    # And no fails introduced.
    assert not any("constitution drift" in m for m in report.fail)


@pytest.mark.parametrize("how", ["deleted", "unreadable"])
def test_an_unusable_packaged_constitution_fails_doctor(tmp_path, monkeypatch, how):
    """The unpinned packaged default has no fallback either (#4519).

    (An empty package already failed: the resolver raises
    ``ConstitutionSourceError`` for it, which #3451 made a failure.)

    The runtime audit resolves it through the same resolver and Safe-Modes
    the agent when it cannot (``agent/constitution.py``). Doctor used to call
    this a skipped check, a warning, and so reported Ready. #3451 fixed the
    descriptor-selected sources only.
    """
    text = b"# Kestrel Constitution\nv1\n"
    package = _patch_canonical(tmp_path, text)
    monkeypatch.setattr("kestrel_sovereign.config.CONSTITUTION_PATH", str(package))
    monkeypatch.delenv("KESTREL_CONSTITUTION_SOURCE_DESCRIPTOR_PATH", raising=False)
    _seed_with_anchored_constitution(
        tmp_path,
        constitution_text=text,
        stored_hash=hashlib.sha256(text).hexdigest(),
    )
    assert diagnose(tmp_path).ready

    _make_unreadable(package, how)
    try:
        report = diagnose(tmp_path)
    finally:
        if package.exists():
            package.chmod(0o600)

    assert not report.ready
    failures = [m for m in report.fail if str(package) in m]
    assert len(failures) == 1, report.fail
    assert "Packaged governing constitution" in failures[0]
    assert "Safe Mode" in failures[0]
    assert _drift_messages(report) == [], report.warn
    assert not any("constitution anchored to current file" in m for m in report.ok)


def test_a_package_an_agent_cannot_be_rendered_from_fails_doctor(
    tmp_path, monkeypatch
):
    """Readable, but this agent's anchored contract cannot be rendered from
    it: the runtime audit fails closed on that too, so it is the agent's
    failure rather than a skipped check. This goes beyond #4519, which is
    about a package that cannot be read at all."""
    from kestrel_sovereign.constitution import resolver

    text = b"# Kestrel Constitution\nv1\n"
    package = _patch_canonical(tmp_path, text)
    monkeypatch.setattr("kestrel_sovereign.config.CONSTITUTION_PATH", str(package))
    _seed_with_anchored_constitution(
        tmp_path,
        constitution_text=text,
        stored_hash=hashlib.sha256(text).hexdigest(),
    )
    readable = resolver.resolve_governing_constitution_bytes

    def render(*args, **kwargs):
        if args:  # the per-agent render; the readability probe passes none
            raise ValueError("cannot render this agent's contract")
        return readable(**kwargs)

    monkeypatch.setattr(resolver, "resolve_governing_constitution_bytes", render)

    report = diagnose(tmp_path)

    assert not report.ready
    failures = [m for m in report.fail if "cannot render this agent" in m]
    assert len(failures) == 1, report.fail
    assert failures[0].startswith("Test:")
    assert "Safe Mode" in failures[0]
    assert _drift_messages(report) == [], report.warn


def test_constitution_drift_silent_when_no_agents(tmp_path, monkeypatch):
    """No registered agents → no per-agent drift checks. The empty
    multi_agent is already failing the check_multi_agent step elsewhere; we
    should not pile on additional drift noise."""
    text = b"# constitution\n"
    canonical = _patch_canonical(tmp_path, text)
    monkeypatch.setattr("kestrel_sovereign.config.CONSTITUTION_PATH", str(canonical))
    # No multi_agent written → no agents.
    report = diagnose(tmp_path)
    # Match only the exact phrases the drift check itself emits, NOT
    # substrings — pytest's tmp_path names include the test function
    # name (which contains "constitution" and "drift"), so a substring
    # match against arbitrary report messages would catch path strings.
    drift_phrases = (
        "constitution drift",
        "constitution anchored to current file",
        "constitution drift check skipped",
        "Constitution drift check skipped",
    )

    def _is_drift_msg(m: str) -> bool:
        return any(p in m for p in drift_phrases)

    drift_msgs = [
        m for m in (*report.warn, *report.fail, *report.ok) if _is_drift_msg(m)
    ]
    assert drift_msgs == []


def test_constitution_drift_skips_when_db_missing(tmp_path, monkeypatch):
    """Missing DB is already a fail in check_multi_agent; drift check should
    not pile on a duplicate message."""
    text = b"# constitution\n"
    canonical = _patch_canonical(tmp_path, text)
    monkeypatch.setattr("kestrel_sovereign.config.CONSTITUTION_PATH", str(canonical))
    _seed_ready(tmp_path)
    (tmp_path / "agent_data" / "test" / "kestrel_prime.db").unlink()
    report = diagnose(tmp_path)
    drift_phrases = (
        "constitution drift",
        "constitution anchored to current file",
        "constitution drift check skipped",
        "Constitution drift check skipped",
    )
    drift_msgs = [
        m
        for m in (*report.warn, *report.fail, *report.ok)
        if any(p in m for p in drift_phrases)
    ]
    # Only the no-db fail remains; nothing added by drift check itself.
    assert drift_msgs == []


# ---------------------------------------------------------------------------
# Helper-level tests for _read_anchored_constitution_hash
# ---------------------------------------------------------------------------


def test_reads_the_hash_off_the_properties_it_was_given():
    assert _anchored_constitution_hash({"constitution_hash": "abc123"}) == "abc123"


@pytest.mark.parametrize(
    "properties",
    [
        None,  # corrupt/absent properties column
        {},  # older agent, never anchored
        {"constitution_hash": ""},  # present but empty
        {"constitution_hash": 12345},  # present but not a string
        "not a dict",  # properties parsed to a scalar
    ],
)
def test_no_usable_hash_is_its_own_verdict(properties):
    """``_NoHashProperty`` is distinct from "unreadable" on purpose: doctor
    tells an older agent to re-incept, and tells an unreadable database
    nothing at all."""
    assert isinstance(_anchored_constitution_hash(properties), _NoHashProperty)


def test_the_emancipation_contract_comes_from_the_same_row():
    """No second query, so no second failure to mistake for "no contract".

    Reading it separately meant one transient PostgreSQL error made doctor
    render the dormant constitution for an emancipated agent and report drift
    that was not there — a governance failure manufactured from a hiccup.
    """
    properties = {
        "constitution_hash": "abc123",
        "emancipation_contract": '{"enabled": true}',
    }
    assert _anchored_constitution_hash(properties) == "abc123"
    assert _anchored_emancipation_contract(properties) == '{"enabled": true}'


@pytest.mark.parametrize("properties", [None, {}, "not a dict"])
def test_an_agent_without_a_contract_reads_as_dormant(properties):
    """``None`` is the right answer *for an absent contract* — it resolves to
    the canonical bytes, which is what a non-emancipated agent should hash
    against. It is only wrong as the answer to a failed read."""
    assert _anchored_emancipation_contract(properties) is None


# ---------------------------------------------------------------------------
# Anchor consistency (#2616): governed_by edge + overlay anchoring
#
# The fail-closed integrity audit safe-modes agents at boot on a
# mis-targeted/missing governed_by edge (proof 2) or an unanchored/
# drifted/removed overlay. Doctor must surface these BEFORE an upgrade
# into that enforcement — the 2026-07-18 incident shape.
# ---------------------------------------------------------------------------


from kestrel_sovereign.doctor import (
    _read_agent_node,
    _read_governed_by_targets,
)


def _seed_matching_anchor(tmp_path, monkeypatch, **kwargs) -> str:
    """Seed a project whose base anchor matches the canonical file.

    Keeps the base drift check green so anchor-consistency asserts are
    isolated. Returns the stored hash.
    """
    text = b"# Kestrel Constitution\nv1\n"
    canonical = _patch_canonical(tmp_path, text)
    monkeypatch.setattr("kestrel_sovereign.config.CONSTITUTION_PATH", str(canonical))
    stored = hashlib.sha256(text).hexdigest()
    _seed_with_anchored_constitution(
        tmp_path, constitution_text=text, stored_hash=stored, **kwargs
    )
    return stored


def test_governed_by_edge_match_passes(tmp_path, monkeypatch):
    stored = _seed_matching_anchor(tmp_path, monkeypatch)
    report = diagnose(tmp_path)
    assert any(
        "governed_by edge targets the anchored constitution" in m and stored[:12] in m
        for m in report.ok
    )
    assert not any("anchor drift" in m for m in report.fail)


def test_governed_by_edge_mistargeted_fails(tmp_path, monkeypatch):
    """The 2026-07-18 incident: property + blob reanchored, edge still on
    the ancient anchor → proof 2 fails closed at boot."""
    ancient = hashlib.sha256(b"ancient constitution").hexdigest()
    stored = _seed_matching_anchor(tmp_path, monkeypatch, governed_by_target=ancient)
    report = diagnose(tmp_path)
    drift = [m for m in report.fail if "anchor drift" in m]
    assert len(drift) == 1
    msg = drift[0]
    assert ancient[:12] in msg
    assert stored[:12] in msg
    assert "safe-mode" in msg
    assert "kestrel constitution reanchor --agent-name Test --force" in msg
    # The base hash check must still pass — this drift is edge-only.
    assert any("constitution anchored to current file" in m for m in report.ok)


def test_governed_by_edge_missing_fails(tmp_path, monkeypatch):
    stored = _seed_matching_anchor(tmp_path, monkeypatch, governed_by_target=None)
    report = diagnose(tmp_path)
    drift = [m for m in report.fail if "anchor drift" in m]
    assert len(drift) == 1
    assert "no governed_by edge" in drift[0]
    assert stored[:12] in drift[0]
    assert "kestrel constitution reanchor --agent-name Test --force" in drift[0]


def test_governed_by_check_fails_without_edges_table(tmp_path, monkeypatch):
    """A DB whose graph_edges cannot be read (missing table/corruption)
    while the agent node CAN be read is not a skip — the runtime fails
    closed either way (an edge-read error is an integrity failure, and a
    missing table is auto-created empty, leaving proof 2 with no edge).
    Doctor must not report Ready and upgrade the operator into safe mode."""
    _seed_matching_anchor(tmp_path, monkeypatch, create_edges_table=False)
    report = diagnose(tmp_path)
    unverifiable = [
        m for m in report.fail if "cannot verify the governed_by governance edge" in m
    ]
    assert len(unverifiable) == 1
    assert "safe-mode" in unverifiable[0]
    assert "kestrel constitution reanchor --agent-name Test --force" in unverifiable[0]
    assert not report.ready


@pytest.mark.parametrize("phase", ["scoped", "physical"])
@pytest.mark.parametrize(
    "failure",
    ["diagnostic_timeout", "diagnostic_tooling", "diagnostic_setup", "connection"],
)
def test_edge_probe_failures_report_unexamined_governance_without_reanchor(
    tmp_path, monkeypatch, phase, failure
):
    from kestrel_sovereign.doctor import (
        DoctorReport,
        _check_governance_edge,
        _GovernanceSource,
        _UnreadableDB,
    )

    source = _GovernanceSource(
        anchor_path=tmp_path / "k.db",
        agent_did="did:test:Test",
        dsn="postgresql://u@h/db?connect_timeout=2",
    )
    unreadable = _UnreadableDB(
        reason="edge diagnostic stopped before returning a result",
        postgres_failure=failure,
    )
    results = iter([unreadable] if phase == "scoped" else [(), unreadable])
    monkeypatch.setattr(
        "kestrel_sovereign.doctor._read_governed_by_targets",
        lambda *_args, **_kwargs: next(results),
    )
    report = DoctorReport()

    _check_governance_edge(
        "Test", source, "did:test:Test", {"constitution_hash": "a" * 64}, report
    )

    assert len(report.fail) == 1
    assert "governance NOT verified" in report.fail[0]
    assert (
        "database connection succeeded while reading the agent node" in report.fail[0]
    )
    assert "reachability was not established" not in report.fail[0]
    assert "reanchor" not in report.fail[0]
    assert "safe-mode" not in report.fail[0]


def test_edge_query_failure_retains_integrity_remediation(tmp_path, monkeypatch):
    from kestrel_sovereign.doctor import (
        DoctorReport,
        _check_governance_edge,
        _GovernanceSource,
        _UnreadableDB,
    )

    source = _GovernanceSource(
        anchor_path=tmp_path / "k.db",
        agent_did="did:test:Test",
        dsn="postgresql://u@h/db?connect_timeout=2",
    )
    monkeypatch.setattr(
        "kestrel_sovereign.doctor._read_governed_by_targets",
        lambda *_args, **_kwargs: _UnreadableDB(
            reason="the graph_edges query failed",
            postgres_failure="runtime_database",
        ),
    )
    report = DoctorReport()

    _check_governance_edge(
        "Test", source, "did:test:Test", {"constitution_hash": "a" * 64}, report
    )

    assert len(report.fail) == 1
    assert "cannot verify the governed_by governance edge" in report.fail[0]
    assert "reanchor --agent-name Test --force" in report.fail[0]


def test_governed_by_stale_extra_edge_warns_but_passes(tmp_path, monkeypatch):
    """Correct edge present + a stale extra target: proof 2 passes (it only
    requires one edge at the anchor), so boot succeeds — ok + warn, not fail."""
    stored = _seed_matching_anchor(tmp_path, monkeypatch)
    ancient = hashlib.sha256(b"ancient constitution").hexdigest()
    db_path = tmp_path / "agent_data" / "test" / "kestrel_prime.db"
    with closing(sqlite3.connect(str(db_path))) as conn, conn:
        conn.execute(
            "INSERT INTO graph_edges(source_id, target_id, label, properties) "
            "VALUES (?, ?, 'governed_by', NULL)",
            ("did:test:Test", ancient),
        )
        # With its witness: this is a dangling edge a *real* reanchor left
        # behind, so the agent genuinely owns it and genuinely sees it. An
        # unwitnessed edge is a different case, covered separately — and it
        # would make this test pass for the wrong reason, by being invisible.
        conn.execute(
            "INSERT INTO graph_edge_owners"
            "(source_id, target_id, label, agent_id) "
            "VALUES (?, ?, 'governed_by', ?)",
            ("did:test:Test", ancient, "did:test:Test"),
        )
        conn.commit()
    report = diagnose(tmp_path)
    assert any(
        "governed_by edge targets the anchored constitution" in m and stored[:12] in m
        for m in report.ok
    )
    stale = [m for m in report.warn if "stale extra governed_by edge" in m]
    assert len(stale) == 1
    assert ancient[:12] in stale[0]
    assert "kestrel constitution reanchor --agent-name Test --force" in stale[0]
    assert not any("anchor drift" in m for m in report.fail)


def test_governed_by_check_silent_without_base_anchor(tmp_path, monkeypatch):
    """No constitution_hash property → nothing for the edge to agree with.
    The base check already warns; the edge check must stay silent."""
    text = b"# constitution\n"
    canonical = _patch_canonical(tmp_path, text)
    monkeypatch.setattr("kestrel_sovereign.config.CONSTITUTION_PATH", str(canonical))
    _seed_with_anchored_constitution(
        tmp_path,
        constitution_text=text,
        stored_hash=None,
    )
    report = diagnose(tmp_path)
    assert not any(
        "governed_by" in m or "governance-edge" in m
        for m in (*report.ok, *report.warn, *report.fail)
    )


def test_overlay_unanchored_fails(tmp_path, monkeypatch):
    """Present-but-unanchored overlay (the incident's Emma shape) fails
    with the anchor-overlay remediation."""
    _seed_matching_anchor(tmp_path, monkeypatch)
    overlay = tmp_path / "agent_data" / "test" / "CONSTITUTION.md"
    overlay.write_bytes(b"# Overlay\ngrant: nothing\n")
    report = diagnose(tmp_path)
    unanchored = [m for m in report.fail if "NOT anchored" in m]
    assert len(unanchored) == 1
    assert "safe-mode" in unanchored[0]
    assert "kestrel constitution anchor-overlay --agent-name Test" in unanchored[0]


def test_overlay_anchored_matching_passes(tmp_path, monkeypatch):
    overlay_text = b"# Overlay\ngrant: nothing\n"
    overlay_hash = hashlib.sha256(overlay_text).hexdigest()
    _seed_matching_anchor(tmp_path, monkeypatch, overlay_anchor=overlay_hash)
    overlay = tmp_path / "agent_data" / "test" / "CONSTITUTION.md"
    overlay.write_bytes(overlay_text)
    report = diagnose(tmp_path)
    assert any(
        "constitution overlay anchored" in m and overlay_hash[:12] in m
        for m in report.ok
    )
    assert report.ready, f"fail={report.fail}"


def test_overlay_modified_fails(tmp_path, monkeypatch):
    anchored_text = b"# Overlay\nv1\n"
    anchored_hash = hashlib.sha256(anchored_text).hexdigest()
    _seed_matching_anchor(tmp_path, monkeypatch, overlay_anchor=anchored_hash)
    overlay = tmp_path / "agent_data" / "test" / "CONSTITUTION.md"
    modified = b"# Overlay\nv2 - edited\n"
    overlay.write_bytes(modified)
    report = diagnose(tmp_path)
    drift = [m for m in report.fail if "constitution overlay drift" in m]
    assert len(drift) == 1
    assert anchored_hash[:12] in drift[0]
    assert hashlib.sha256(modified).hexdigest()[:12] in drift[0]
    assert "kestrel constitution anchor-overlay --agent-name Test" in drift[0]


def test_overlay_anchor_missing_file_fails(tmp_path, monkeypatch):
    anchored_hash = hashlib.sha256(b"# Overlay\n").hexdigest()
    _seed_matching_anchor(tmp_path, monkeypatch, overlay_anchor=anchored_hash)
    # No overlay file written.
    report = diagnose(tmp_path)
    missing = [
        m
        for m in report.fail
        if "anchored constitution overlay is missing from disk" in m
    ]
    assert len(missing) == 1
    assert anchored_hash[:12] in missing[0]


def test_overlay_malformed_anchor_with_overlay_present_fails(tmp_path, monkeypatch):
    """A truthy non-string anchor counts as anchored at runtime (truthiness,
    not isinstance) and can never equal the overlay sha → drift fail, not
    'present but NOT anchored', and definitely not silence."""
    _seed_matching_anchor(
        tmp_path, monkeypatch, overlay_anchor={"hash": "not-a-string"}
    )
    overlay = tmp_path / "agent_data" / "test" / "CONSTITUTION.md"
    overlay.write_bytes(b"# Overlay\n")
    report = diagnose(tmp_path)
    drift = [m for m in report.fail if "constitution overlay drift" in m]
    assert len(drift) == 1
    assert "malformed non-string value" in drift[0]
    assert "kestrel constitution anchor-overlay --agent-name Test" in drift[0]
    assert not report.ready


def test_overlay_malformed_anchor_without_overlay_fails(tmp_path, monkeypatch):
    """Overlay file absent + truthy non-string anchor: the runtime treats
    the anchor as present → 'anchored overlay missing' tampering failure.
    Doctor must not silently coerce the malformed anchor to absent."""
    _seed_matching_anchor(
        tmp_path, monkeypatch, overlay_anchor={"hash": "not-a-string"}
    )
    report = diagnose(tmp_path)
    missing = [
        m
        for m in report.fail
        if "anchored constitution overlay is missing from disk" in m
    ]
    assert len(missing) == 1
    assert "malformed non-string value" in missing[0]
    assert not report.ready


def test_overlay_unreadable_with_anchor_fails(tmp_path, monkeypatch):
    """An overlay that exists but cannot be read is treated as ABSENT by the
    runtime; with an anchor set that is the tampering failure → safe mode.
    Doctor must fail, not warn. (A directory named CONSTITUTION.md exists()
    but raises OSError on read_bytes — cross-platform unreadability.)"""
    anchored_hash = hashlib.sha256(b"# Overlay\n").hexdigest()
    _seed_matching_anchor(tmp_path, monkeypatch, overlay_anchor=anchored_hash)
    (tmp_path / "agent_data" / "test" / "CONSTITUTION.md").mkdir()
    report = diagnose(tmp_path)
    unreadable = [m for m in report.fail if "cannot be read" in m]
    assert len(unreadable) == 1
    assert "safe-mode" in unreadable[0]
    assert anchored_hash[:12] in unreadable[0]
    assert not report.ready


def test_overlay_unreadable_without_anchor_warns(tmp_path, monkeypatch):
    """Unreadable overlay + no anchor: the runtime treats it as 'no overlay'
    and boots fine — doctor warns that verification was incomplete but must
    not block readiness (matrix-exact with verify_constitution_overlay)."""
    _seed_matching_anchor(tmp_path, monkeypatch)
    (tmp_path / "agent_data" / "test" / "CONSTITUTION.md").mkdir()
    report = diagnose(tmp_path)
    incomplete = [m for m in report.warn if "overlay anchor check incomplete" in m]
    assert len(incomplete) == 1
    assert not any("overlay" in m.lower() for m in report.fail)
    assert report.ready, f"fail={report.fail}"


def test_overlay_silent_when_absent_and_unanchored(tmp_path, monkeypatch):
    """Normal agent: no overlay file, no anchor → zero overlay messages."""
    _seed_matching_anchor(tmp_path, monkeypatch)
    report = diagnose(tmp_path)
    assert not any("overlay" in m for m in (*report.ok, *report.warn, *report.fail))


def test_overlay_checked_for_legacy_agent_without_base_anchor(tmp_path, monkeypatch):
    """#1722 legacy shape: anchored overlay but NO base constitution_hash.
    The overlay check must still run (the runtime audits it first and
    unconditionally)."""
    text = b"# constitution\n"
    canonical = _patch_canonical(tmp_path, text)
    monkeypatch.setattr("kestrel_sovereign.config.CONSTITUTION_PATH", str(canonical))
    overlay_text = b"# Overlay\n"
    overlay_hash = hashlib.sha256(overlay_text).hexdigest()
    _seed_with_anchored_constitution(
        tmp_path,
        constitution_text=text,
        stored_hash=None,
        overlay_anchor=overlay_hash,
    )
    (tmp_path / "agent_data" / "test" / "CONSTITUTION.md").write_bytes(overlay_text)
    report = diagnose(tmp_path)
    assert any("constitution overlay anchored" in m for m in report.ok)


# Helper-level tests for the new readers.

_GRAPH_SCHEMA = """
CREATE TABLE graph_nodes (
    node_id TEXT, node_type TEXT, label TEXT, properties TEXT
);
CREATE TABLE graph_edges (
    source_id TEXT, target_id TEXT, label TEXT, properties TEXT
);
CREATE TABLE graph_node_owners (node_id TEXT, agent_id TEXT);
CREATE TABLE graph_edge_owners (
    source_id TEXT, target_id TEXT, label TEXT, agent_id TEXT
);
CREATE TABLE schema_backfills (
    name TEXT PRIMARY KEY, completed_at TIMESTAMP
);
"""


def _graph_db(
    path,
    *,
    nodes=(),
    edges=(),
    node_owners=(),
    edge_owners=(),
    ownership_settled=True,
):
    """A Kestrel graph with the ownership ledgers a real write maintains.

    Seeding rows without their witnesses is what an earlier version of these
    tests did, and it made every reader look correct while the bound runtime
    saw nothing — so the ledgers are part of the schema here, and a test that
    wants an unwitnessed row has to say so.
    """
    with closing(sqlite3.connect(str(path))) as conn, conn:
        conn.executescript(_GRAPH_SCHEMA)
        conn.executemany("INSERT INTO graph_nodes VALUES (?, ?, ?, ?)", nodes)
        conn.executemany("INSERT INTO graph_edges VALUES (?, ?, ?, NULL)", edges)
        conn.executemany("INSERT INTO graph_node_owners VALUES (?, ?)", node_owners)
        conn.executemany(
            "INSERT INTO graph_edge_owners VALUES (?, ?, ?, ?)", edge_owners
        )
        if ownership_settled:
            # A database the runtime has opened has #2649 recorded. Without the
            # marker a missing witness is *pending*, not permanent — boot
            # backfills it — so tests about permanence must say which they mean.
            conn.execute("INSERT INTO schema_backfills VALUES ('ownership_2649', NULL)")
            conn.execute(
                "INSERT INTO schema_backfills VALUES ('ownership_4257_repair', NULL)"
            )
        conn.commit()
    return path


def test_read_agent_node_returns_id_and_properties(tmp_path):
    db = _graph_db(
        tmp_path / "k.db",
        nodes=[("did:x", "agent", "x", json.dumps({"constitution_hash": "abc123"}))],
        node_owners=[("did:x", "did:x")],
    )
    node_id, _label, properties = _read_agent_node(_anchor(db, "did:x"))
    assert node_id == "did:x"
    assert properties == {"constitution_hash": "abc123"}


def test_read_agent_node_none_properties_on_corrupt_json(tmp_path):
    db = _graph_db(
        tmp_path / "k.db",
        nodes=[("did:x", "agent", "x", "{not valid json")],
        node_owners=[("did:x", "did:x")],
    )
    node_id, _label, properties = _read_agent_node(_anchor(db, "did:x"))
    assert node_id == "did:x"
    assert properties is None


def test_read_agent_node_sentinels(tmp_path):
    empty = tmp_path / "empty.db"
    sqlite3.connect(str(empty)).close()
    assert isinstance(_read_agent_node(_anchor(empty, "did:x")), _UnreadableDB)

    no_agent = _graph_db(tmp_path / "noagent.db")
    assert isinstance(_read_agent_node(_anchor(no_agent, "did:x")), _NoAgentNode)


def test_an_agent_node_without_its_ownership_witness_is_invisible(tmp_path):
    """The runtime's bound store matches on the ledger, not on ``node_id``.

    ``AsyncGraphStore._node_scope`` requires a ``graph_node_owners`` row for
    the bound DID, and the boot integrity audit reads through it
    (``storage.get_node``). A raw row without that witness is a row the agent
    cannot see, so doctor must not see it either — otherwise it certifies an
    agent healthy and the agent safe-modes at its next boot.
    """
    db = _graph_db(
        tmp_path / "k.db",
        nodes=[("did:x", "agent", "x", json.dumps({"constitution_hash": "abc"}))],
        node_owners=[],  # the row exists; nobody witnesses owning it
    )
    assert isinstance(_read_agent_node(_anchor(db, "did:x")), _NoAgentNode)


def test_an_agent_node_owned_by_someone_else_is_invisible(tmp_path):
    """One PostgreSQL holds every local agent; a neighbour's witness is not
    this agent's capability."""
    db = _graph_db(
        tmp_path / "k.db",
        nodes=[("did:x", "agent", "x", json.dumps({"constitution_hash": "abc"}))],
        node_owners=[("did:x", "did:neighbour")],
    )
    assert isinstance(_read_agent_node(_anchor(db, "did:x")), _NoAgentNode)


def test_read_governed_by_targets_filters_by_source_and_label(tmp_path):
    db = _graph_db(
        tmp_path / "k.db",
        edges=[
            ("did:x", "hash-a", "governed_by"),
            ("did:x", "hash-b", "knows"),
            ("did:other", "hash-c", "governed_by"),
        ],
        edge_owners=[
            ("did:x", "hash-a", "governed_by", "did:x"),
            ("did:x", "hash-b", "knows", "did:x"),
            ("did:other", "hash-c", "governed_by", "did:other"),
        ],
    )
    assert _read_governed_by_targets(_anchor(db, "did:x"), "did:x") == ("hash-a",)


def test_a_governed_by_edge_without_its_witness_is_invisible(tmp_path):
    """The proof-2 counterpart: ``_edge_scope`` joins ``graph_edge_owners``,
    and the audit reads ``storage.get_edges_from``. An unwitnessed edge cannot
    satisfy proof 2, so reporting it as satisfying proof 2 is the failure
    mode — doctor says Ready, boot safe-modes."""
    db = _graph_db(
        tmp_path / "k.db",
        edges=[("did:x", "hash-a", "governed_by")],
        edge_owners=[],
    )
    assert _read_governed_by_targets(_anchor(db, "did:x"), "did:x") == ()


def test_read_governed_by_targets_unreadable_without_table(tmp_path):
    db = tmp_path / "k.db"
    sqlite3.connect(str(db)).close()
    assert isinstance(
        _read_governed_by_targets(_anchor(db, "did:x"), "did:x"), _UnreadableDB
    )


@pytest.mark.parametrize(
    "reader",
    [
        lambda source: _read_agent_node(source),
        lambda source: _read_governed_by_targets(source, "did:x"),
    ],
)
def test_unexpected_sqlite_read_failures_do_not_gain_postgres_provenance(
    tmp_path,
    monkeypatch,
    reader,
):
    source = _anchor(tmp_path / "k.db", "did:x")
    monkeypatch.setattr(
        "kestrel_sovereign.doctor._fetch_rows",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("unexpected")),
    )

    result = reader(source)

    assert isinstance(result, _UnreadableDB)
    assert result.postgres_failure is None


# ---------------------------------------------------------------------------
# A database from before the ownership migration (#2649) has no ledgers at all.
# Doctor is *meant* to run before boot (#2616), which is exactly when it meets
# one — and boot is what creates and backfills them.
# ---------------------------------------------------------------------------


def _legacy_graph_db(path, *, nodes=(), edges=()):
    """A pre-#2649 database: graph tables, no ownership ledgers."""
    with closing(sqlite3.connect(str(path))) as conn, conn:
        conn.executescript(
            """
            CREATE TABLE graph_nodes (
                node_id TEXT, node_type TEXT, label TEXT, properties TEXT
            );
            CREATE TABLE graph_edges (
                source_id TEXT, target_id TEXT, label TEXT, properties TEXT
            );
            """
        )
        conn.executemany("INSERT INTO graph_nodes VALUES (?, ?, ?, ?)", nodes)
        conn.executemany("INSERT INTO graph_edges VALUES (?, ?, ?, NULL)", edges)
        conn.commit()
    return path


def test_a_pre_migration_database_is_still_read(tmp_path, monkeypatch):
    """Absent ledger ≠ unwitnessed row.

    Scoping unconditionally made the query raise ``no such table``, which
    became a warning, which skipped the hash and edge checks — and warnings
    leave ``ready`` true, so doctor certified governance it had not looked at.
    Every row in a per-agent file belongs to that agent; the backfill at boot
    is what will shortly say so.
    """
    from kestrel_sovereign.doctor import _resolve_governance_source

    db = _legacy_graph_db(
        tmp_path / "k.db",
        nodes=[("did:x", "agent", "x", json.dumps({"constitution_hash": "abc"}))],
        edges=[("did:x", "abc", "governed_by")],
    )
    source = _resolve_governance_source(db, {}, tmp_path)

    assert source.ownership_ledger is False
    node_id, _label, properties = _read_agent_node(source)
    assert node_id == "did:x"
    assert properties == {"constitution_hash": "abc"}
    assert _read_governed_by_targets(source, "did:x") == ("abc",)


def test_a_migrated_database_is_detected_as_such(tmp_path):
    from kestrel_sovereign.doctor import _resolve_governance_source

    db = _graph_db(
        tmp_path / "k.db",
        nodes=[("did:x", "agent", "x", "{}")],
        node_owners=[("did:x", "did:x")],
    )
    assert _resolve_governance_source(db, {}, tmp_path).ownership_ledger is True


# ---------------------------------------------------------------------------
# Driver errors reach the operator's terminal and CI archives, so every
# connection identity remains inside the redaction boundary.
# ---------------------------------------------------------------------------


def test_an_unreachable_postgres_is_not_ready(tmp_path, monkeypatch):
    """ "I did not check" must not print as "Ready".

    ``ready`` is ``not report.fail``, so warning here made ``kestrel doctor``
    exit 0 and print Ready having inspected no governance at all — on a host
    whose database is down, misconfigured, or refusing this account, which is
    the state an operator most needs told about. The runtime cannot reach that
    database either, so readiness really is false.
    """
    _seed_matching_anchor(tmp_path, monkeypatch)

    _postgres_host(
        monkeypatch,
        _FakePostgres({}, connect_error=OSError("connection timed out")),
    )

    report = diagnose(tmp_path)

    assert not report.ready, f"ok={report.ok} warn={report.warn}"
    assert any("governance NOT verified" in m for m in report.fail), report.fail
    assert any("connection timed out" in m for m in report.fail), report.fail
    assert any("own asyncpg connection failed" in m for m in report.fail)
    assert not any(
        "Runtime database reachability was not established" in m for m in report.fail
    )
    # Not phrased as drift: the remedy is access, not a reanchor.
    assert not any("reanchor" in m for m in report.fail)


def test_an_unreadable_sqlite_anchor_still_only_warns(tmp_path, monkeypatch):
    """``KESTREL_DB_KEY`` at inception makes a whole-DB sqlcipher file.

    Stock ``sqlite3`` cannot open it and the agent reads it perfectly well — a
    supported configuration in which doctor alone is blind. Failing would mark
    every sqlcipher host permanently not-ready for a problem that is not there.
    """
    _seed_ready(tmp_path)
    db_path = tmp_path / "agent_data" / "test" / "kestrel_prime.db"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    db_path.write_bytes(b"SQLite format 3\x00" + b"\xde\xad\xbe\xef" * 64)

    report = diagnose(tmp_path)

    assert any("drift check skipped" in m for m in report.warn), report.warn
    assert not any("governance NOT verified" in m for m in report.fail)


def test_one_probe_serves_a_whole_postgres_fleet(tmp_path, monkeypatch):
    """Every local agent shares the database; the schema question is about it.

    Probing per agent meant a black-holed endpoint cost the connection timeout
    once per agent — a ten-agent fleet waiting fifty seconds under a
    five-second bound.
    """
    _seed_matching_anchor(tmp_path, monkeypatch)
    # A second agent pointed at the same anchor directory: one shared DSN.
    multi_agent_path = tmp_path / MULTI_AGENT_CONFIG_FILENAME
    raw = toml.load(multi_agent_path)
    raw["agents"]["Second"] = dict(raw["agents"]["Test"], port=8802)
    multi_agent_path.write_text(toml.dumps(raw))

    fake = _FakePostgres({}, connect_error=OSError("connection timed out"))
    _postgres_host(monkeypatch, fake)

    diagnose(tmp_path)

    assert fake.connect_count == 1, f"probed {fake.connect_count}× for one shared DSN"


def test_an_anchor_with_two_agent_roots_is_refused(tmp_path):
    """The refusal boot already makes.

    ``identity.local_anchor.read_anchor_agent_did`` rejects an anchor holding
    more than one agent root rather than choosing by row order, and boot goes
    through it. Choosing here would let doctor scope its checks to an arbitrary
    tenant, find that one healthy, and report Ready for an agent the runtime
    will not start.
    """
    from kestrel_sovereign.doctor import _resolve_governance_source

    db = _graph_db(
        tmp_path / "k.db",
        nodes=[
            ("did:one", "agent", "One", "{}"),
            ("did:two", "agent", "Two", "{}"),
        ],
        node_owners=[("did:one", "did:one"), ("did:two", "did:two")],
    )

    result = _resolve_governance_source(db, {}, tmp_path)

    assert isinstance(result, _UnreadableDB)
    assert "more than one agent root" in result.reason


def test_an_unreachable_database_is_probed_once(tmp_path, monkeypatch):
    """The ledger probe must not spend a connection timeout and throw it away.

    It returned ``True`` on failure, so the node read opened the same DSN and
    waited again — putting back, one function earlier, the doubled timeout that
    sharing a per-agent reading had just removed.
    """
    from kestrel_sovereign.doctor import _resolve_governance_source

    _seed_matching_anchor(tmp_path, monkeypatch)
    fake = _FakePostgres({}, connect_error=OSError("connection timed out"))
    _postgres_host(monkeypatch, fake)
    db_path = tmp_path / "agent_data" / "test" / "kestrel_prime.db"

    result = _resolve_governance_source(
        db_path,
        {
            "KESTREL_DB_BACKEND": "postgres",
            "KESTREL_DATABASE_URL": "postgresql://durable.example/kestrel",
        },
        tmp_path,
    )

    assert isinstance(result, _UnreadableDB)
    assert fake.connect_count == 1


def test_postgres_repairs_do_not_promise_a_backup(tmp_path, monkeypatch):
    """PostgreSQL reanchor takes no backup — there is no file to copy.

    Repeating the SQLite promise would send an operator to mutate live
    governance believing a rollback copy exists.
    """
    stored = _seed_matching_anchor(tmp_path, monkeypatch)
    drifted = hashlib.sha256(b"what postgres holds").hexdigest()
    properties = json.dumps({"name": "Test", "constitution_hash": drifted})
    fake = _FakePostgres(
        {
            # Three columns, as the real probe asks: graph schema, ledger,
            # then whether #2649 is recorded complete.
            "SELECT to_regclass": [(True, True, True)],
            "SELECT node_id, label, properties FROM graph_nodes": [
                ("did:test:Test", "Test", properties)
            ],
            "FROM graph_edges": [(drifted,)],
        }
    )
    _postgres_host(monkeypatch, fake)

    report = diagnose(tmp_path)

    drift = [m for m in report.fail if "constitution drift" in m]
    assert drift, f"ok={report.ok} warn={report.warn} fail={report.fail}"
    assert "DB is backed up first" not in drift[0]
    assert "snapshot that database first" in drift[0]
    # PostgreSQL's hash is the anchored one; the canonical file's is what it
    # failed to match. Both belong in the message.
    assert drifted[:12] in drift[0]
    assert stored[:12] in drift[0]


def test_sqlite_repairs_still_promise_the_backup(tmp_path, monkeypatch):
    """It is true there: the reanchor copies the anchor aside before writing."""
    text = b"# Kestrel Constitution\nv1\n"
    canonical = _patch_canonical(tmp_path, text)
    monkeypatch.setattr("kestrel_sovereign.config.CONSTITUTION_PATH", str(canonical))
    _seed_with_anchored_constitution(
        tmp_path, constitution_text=text, stored_hash="f" * 64
    )

    report = diagnose(tmp_path)

    drift = [m for m in report.fail if "constitution drift" in m]
    assert drift, f"fail={report.fail}"
    assert "DB is backed up first" in drift[0]


def test_a_driver_error_never_carries_the_dsn(tmp_path):
    """A driver may quote a malformed connection string back in full."""
    from kestrel_sovereign.doctor import _GovernanceSource, _read_agent_node

    dsn = "postgresql://kestrel:hunter2@[bad/kestrel"
    source = _GovernanceSource(
        anchor_path=tmp_path / "k.db",
        agent_did="did:x",
        dsn=dsn,
        postgres_env=dict(os.environ),
        postgres_cwd=str(tmp_path),
    )

    result = _read_agent_node(source)

    assert isinstance(result, _UnreadableDB)
    assert "hunter2" not in result.reason
    assert dsn not in result.reason


@pytest.mark.parametrize(
    "message, leaked",
    [
        ('could not translate host name "db.internal" to address', "db.internal"),
        (
            'FATAL:  password authentication failed for user "kestrel_prod"',
            "kestrel_prod",
        ),
        ('FATAL:  database "governance_prod" does not exist', "governance_prod"),
    ],
)
def test_routine_failures_do_not_leak_the_database_estate(
    tmp_path,
    message,
    leaked,
):
    """The common case, and the one a whole-DSN replace never catches.

    A driver may quote the connection string back only for a malformed URI.
    Ordinary DNS, authentication, or missing-database failures name the fields
    individually instead — so a redaction that handled only the verbatim echo
    left hostnames and account names in every routine outage message doctor
    prints to a terminal and CI archives.
    """
    from kestrel_sovereign.doctor import _GovernanceSource, _safe

    source = _GovernanceSource(
        anchor_path=tmp_path / "k.db",
        agent_did="did:x",
        dsn=("postgresql://kestrel_prod:hunter2@db.internal:5432/governance_prod"),
    )

    redacted = _safe(message, source)

    assert leaked not in redacted
    # Still a usable message: the failure itself survives redaction.
    assert "FATAL" in redacted or "could not translate" in redacted


def test_redaction_leaves_short_values_alone(tmp_path):
    """A one- or two-character host or user is an ordinary English fragment.

    Replacing it would corrupt the very message redaction exists to keep
    readable.
    """
    from kestrel_sovereign.doctor import _GovernanceSource, _safe

    source = _GovernanceSource(
        anchor_path=tmp_path / "k.db",
        agent_did="did:x",
        dsn="postgresql://a:p@db/x",
    )

    assert _safe("could not connect: a database is required", source) == (
        "could not connect: a database is required"
    )


def test_the_password_is_redacted_even_if_the_dsn_is_not_quoted_whole(tmp_path):
    """The whole-string replace only catches a byte-identical echo, and a driver
    may truncate or normalize what it quotes. The password is redacted
    on its own for that reason."""
    from kestrel_sovereign.doctor import _GovernanceSource, _safe

    source = _GovernanceSource(
        anchor_path=tmp_path / "k.db",
        agent_did="did:x",
        dsn="postgresql://kestrel:hunter2@db.internal:5432/kestrel",
    )

    truncated = 'invalid dsn: ... in URI: "postgresql://kestrel:hunter2@db.int'
    assert "hunter2" not in _safe(truncated, source)


def test_every_repeated_query_password_is_redacted(tmp_path):
    from kestrel_sovereign.doctor import _GovernanceSource, _safe

    source = _GovernanceSource(
        anchor_path=tmp_path / "k.db",
        agent_did="did:x",
        dsn=(
            "postgresql://kestrel@db.internal/kestrel"
            "?password=first%20secret&password=second-secret"
        ),
    )

    redacted = _safe("first%20secret / first secret / second-secret", source)

    assert "first%20secret" not in redacted
    assert "first secret" not in redacted
    assert "second-secret" not in redacted


@pytest.mark.parametrize(
    "message",
    [
        'FATAL: role "app-s3cr3t-role" does not exist',
        'could not open file "/etc/keys/prefix-s3cr3t-suffix.pem"',
    ],
)
def test_password_is_redacted_inside_larger_diagnostic_tokens(tmp_path, message):
    from kestrel_sovereign.doctor import _GovernanceSource, _safe

    source = _GovernanceSource(
        anchor_path=tmp_path / "k.db",
        agent_did="did:x",
        dsn="postgresql://kestrel:s3cr3t@db.internal/kestrel",
    )

    redacted = _safe(message, source)

    assert "s3cr3t" not in redacted
    assert "<redacted>" in redacted


def test_doctor_accepts_openrouter_management_key_only(tmp_path):
    """#2245: a management-key-only OpenRouter route (api_key_env unset in .env,
    but management_api_key_env present) must NOT be flagged — doctor must agree
    with `kestrel setup --check`, which now accepts this shape."""
    _seed_ready(tmp_path)
    write_toml(
        tmp_path / "kestrel.toml",
        {
            "llm": {
                "route_priority": ["openrouter:api"],
                "vendors": {
                    "openrouter": {
                        "routes": {
                            "api": {
                                "adapter": "OpenRouterAdapter",
                                "api_key_env": "OPENROUTER_API_KEY",
                                "management_api_key_env": "OPENROUTER_MANAGEMENT_API_KEY",
                                "model": "auto",
                            }
                        }
                    }
                },
            }
        },
        deep_merge=False,
    )
    # Only the management key is present in .env (no OPENROUTER_API_KEY).
    p = tmp_path / ".env"
    p.write_text(p.read_text() + "\nOPENROUTER_MANAGEMENT_API_KEY=sk-or-mgmt-xyz\n")
    report = diagnose(tmp_path)
    assert report.ready, f"fail={report.fail}"
    assert not any("OPENROUTER_API_KEY" in m for m in report.fail)


def test_the_backend_rule_is_the_runtimes_rule():
    """Copied from ``agent_manager._initialize_agent``, and copied *exactly*.

    `KESTREL_DB_BACKEND=postgres` with no DSN is a host whose agents really do
    run on SQLite, so treating it as PostgreSQL would send doctor to a database
    the agent never opens — the same defect with the two exchanged.
    """
    from kestrel_sovereign.doctor import _anchor_is_the_runtime_database

    assert _anchor_is_the_runtime_database({}) is True
    assert (
        _anchor_is_the_runtime_database({"KESTREL_DB_BACKEND": "postgres"}) is True
    ), "no DSN -> the runtime is SQLite"
    assert (
        _anchor_is_the_runtime_database(
            {
                "KESTREL_DB_BACKEND": "postgres",
                "KESTREL_DATABASE_URL": "postgresql://h/db",
            }
        )
        is False
    )


def test_the_database_settings_are_read_from_the_project_env(tmp_path, monkeypatch):
    """The standard install keeps them in the project ``.env``, nowhere else.

    ``kestrel doctor`` and ``setup --check`` call ``diagnose(project_dir)``
    without loading that file, so a doctor that consulted only ``os.environ``
    saw an unset backend, concluded SQLite, and went on reporting the birth
    record as current governance — on precisely the hosts #2892 is about. The
    fix would have been invisible in production while every test that exported
    the variables stayed green.
    """
    from kestrel_sovereign.doctor import runtime_env

    monkeypatch.delenv("KESTREL_DB_BACKEND", raising=False)
    monkeypatch.delenv("KESTREL_DATABASE_URL", raising=False)
    (tmp_path / ".env").write_text(
        "KESTREL_DB_BACKEND=postgres\n"
        "KESTREL_DATABASE_URL=postgresql://durable.example/kestrel\n"
    )

    resolved = runtime_env(tmp_path)

    assert resolved["KESTREL_DB_BACKEND"] == "postgres"
    assert resolved["KESTREL_DATABASE_URL"] == "postgresql://durable.example/kestrel"


def test_the_project_env_outranks_an_exported_setting(tmp_path, monkeypatch):
    """The launcher's precedence, which is what the agents actually get.

    ``ProcessManager._load_env`` copies ``os.environ`` and then lets ``.env``
    overwrite it, so the file wins. This is the **opposite** of
    ``paths.load_project_env``'s ``setdefault``, and an earlier version of this
    test asserted that other direction — which would have doctor inspect the
    exported database while the agents it is diagnosing open the file's one.
    Diagnosing the wrong database is this issue's whole defect; getting there
    by copying the wrong precedence would just be a longer route to it.
    """
    from kestrel_sovereign.doctor import runtime_env

    (tmp_path / ".env").write_text("KESTREL_DATABASE_URL=postgresql://from-file/db\n")
    monkeypatch.setenv("KESTREL_DATABASE_URL", "postgresql://exported/db")

    assert runtime_env(tmp_path)["KESTREL_DATABASE_URL"] == "postgresql://from-file/db"


def test_doctor_and_the_launcher_resolve_identically(tmp_path, monkeypatch):
    """Not "the same rule" — the same function.

    Two copies of a precedence is how they drift, and a drift here means
    doctor certifies one database while ``kestrel start`` opens another.
    """
    from kestrel_sovereign.doctor import runtime_env
    from kestrel_sovereign.multi_agent.process_manager import ProcessManager

    (tmp_path / ".env").write_text(
        "KESTREL_DB_BACKEND=postgres\nKESTREL_DATABASE_URL=postgresql://from-file/db\n"
    )
    monkeypatch.setenv("KESTREL_DATABASE_URL", "postgresql://exported/db")

    launcher = ProcessManager.__new__(ProcessManager)
    launcher.project_dir = tmp_path

    assert runtime_env(tmp_path) == launcher._load_env()


def test_diagnose_does_not_export_the_project_env(tmp_path, monkeypatch):
    """A diagnostic reports on the process; it does not become it.

    Loading ``.env`` into ``os.environ`` would leave every later command in the
    same process — ``setup``'s remaining steps, a test, an embedding CLI —
    running under settings the operator never exported.
    """
    _seed_ready(tmp_path)
    monkeypatch.delenv("KESTREL_DB_BACKEND", raising=False)
    (tmp_path / ".env").write_text(
        (tmp_path / ".env").read_text() + "\nKESTREL_DB_BACKEND=postgres\n"
    )

    diagnose(tmp_path)

    assert "KESTREL_DB_BACKEND" not in os.environ


def test_postgres_probe_env_is_the_launcher_environment_unchanged():
    from kestrel_sovereign.doctor import _postgres_probe_env

    resolved = {
        "PGPASSWORD": "project-secret",
        "PGSERVICE": "fleet",
        "PYTHONPATH": "/agent/imports",
        "KRB5CCNAME": "relative-cache",
    }

    child = _postgres_probe_env(resolved)

    assert child == {**resolved, "PYTHONUNBUFFERED": "1"}
    assert child is not resolved


def test_postgres_probe_env_refuses_a_missing_launcher_environment(monkeypatch):
    """Doctor's own environment is not the launcher's (#2932), so no stand-in."""
    from kestrel_sovereign.doctor import (
        _postgres_probe_env,
        _PostgresProbeContextMissingError,
    )

    monkeypatch.setenv("KESTREL_DATABASE_URL", "postgresql://ambient-sentinel/db")

    with pytest.raises(_PostgresProbeContextMissingError, match="context missing"):
        _postgres_probe_env(None)


@pytest.mark.parametrize("missing", ["postgres_env", "postgres_cwd"])
def test_isolated_probe_without_spawned_context_starts_no_worker(
    tmp_path, monkeypatch, missing
):
    import subprocess

    from kestrel_sovereign.doctor import (
        _fetch_postgres_rows_isolated,
        _PostgresProbeContextMissingError,
    )

    launched = []
    monkeypatch.setattr(
        subprocess, "Popen", lambda *args, **kwargs: launched.append(kwargs)
    )
    context = {"postgres_env": {}, "postgres_cwd": str(tmp_path)}
    context[missing] = None

    with pytest.raises(_PostgresProbeContextMissingError, match="context missing"):
        _fetch_postgres_rows_isolated(
            "postgresql://user@host/database", "SELECT 1", **context
        )

    assert launched == []


def test_missing_probe_context_is_a_finding_not_the_ambient_environment(
    tmp_path, monkeypatch
):
    """A PostgreSQL source with no launcher environment fails closed (#2992).

    Before, the worker silently ran under doctor's own ``os.environ`` — the
    wrong-environment failure #2932 fixed, recreated for any caller that
    forgot the context. The fake worker below would succeed, so a fallback
    shows up as a launch, not as a quieter failure.
    """
    import subprocess

    from kestrel_sovereign.doctor import (
        DoctorReport,
        _AgentGovernance,
        _check_constitution_drift,
        _GovernanceSource,
        _read_agent_node,
    )

    ambient = {
        "KESTREL_DATABASE_URL": "postgresql://ambient-user@ambient-host/ambient",
        "PGPASSWORD": "ambient-sentinel-password",
        "PGHOST": "ambient-sentinel-host",
    }
    for name, value in ambient.items():
        monkeypatch.setenv(name, value)

    launched = []

    class _Process:
        returncode = 0

        def communicate(self, payload, timeout):
            row = ["did:test:agent", "agent", json.dumps({"constitution_hash": "a"})]
            return json.dumps({"ok": True, "rows": [row]}), ""

    def popen(command, **kwargs):
        launched.append(kwargs.get("env"))
        return _Process()

    monkeypatch.setattr(subprocess, "Popen", popen)
    source = _GovernanceSource(
        anchor_path=tmp_path / "k.db",
        agent_did="did:test:agent",
        dsn="postgresql://explicit-user@explicit-host/runtime",
        postgres_cwd=str(tmp_path),
    )

    node = _read_agent_node(source)

    assert launched == []
    assert isinstance(node, _UnreadableDB)
    assert node.postgres_failure == "diagnostic_tooling"
    assert "probe context missing" in node.reason

    report = DoctorReport()
    _check_constitution_drift(
        [_AgentGovernance(name="Test", agent_dir=tmp_path, source=source, node=node)],
        report,
        {},
    )

    assert launched == []
    findings = [m for m in report.fail if "governance NOT verified" in m]
    assert len(findings) == 1
    assert "probe context missing" in findings[0]
    rendered = "\n".join(report.fail + report.warn + report.ok)
    for value in ambient.values():
        assert value not in rendered


def test_governance_source_repr_never_carries_connection_secrets(tmp_path):
    """The spawned environment holds API tokens and ``KESTREL_DATA_KEY``."""
    import logging

    from kestrel_sovereign.doctor import _AgentGovernance, _GovernanceSource

    environment = {
        "KESTREL_DATA_KEY": "data-key-sentinel-0123456789",
        "ANTHROPIC_API_KEY": "sk-ant-api-token-sentinel",
        "PGPASSWORD": "pg-password-sentinel",
    }
    dsn = "postgresql://kestrel:dsn-password-sentinel@db-sentinel.internal/kestrel"
    source = _GovernanceSource(
        anchor_path=tmp_path / "k.db",
        agent_did="did:test:agent",
        dsn=dsn,
        dsn_identity=(("host", "db-sentinel.internal"),),
        postgres_home="/home/operator-sentinel",
        postgres_env=dict(environment),
        postgres_cwd=str(tmp_path),
    )
    reading = _AgentGovernance(
        name="Test", agent_dir=tmp_path, source=source, node=None
    )

    renderings = [
        repr(source),
        str(source),
        f"{source}",
        logging.LogRecord(
            "doctor", logging.INFO, __file__, 0, "source=%r", (source,), None
        ).getMessage(),
        repr(reading),
        str(reading),
    ]
    secrets = [
        *environment.values(),
        "dsn-password-sentinel",
        "db-sentinel.internal",
        "/home/operator-sentinel",
    ]
    for rendered in renderings:
        for secret in secrets:
            assert secret not in rendered
    assert "did:test:agent" in repr(source)
    # Hidden from rendering, not from the probe that needs it.
    assert source.postgres_env == environment
    assert source.dsn == dsn


def test_dsn_identity_always_covers_every_host():
    from kestrel_sovereign.doctor import _dsn_identity

    identity = set(
        _dsn_identity(
            "postgresql://runtime-user@db-primary/runtime"
            "?host=db-replica-one,db-replica-two"
        )
    )

    assert {
        ("user", "runtime-user"),
        ("dbname", "runtime"),
        ("host", "db-primary"),
        ("host", "db-replica-one"),
        ("host", "db-replica-two"),
    } <= identity


def test_isolated_asyncpg_probe_uses_exact_runtime_context(tmp_path, monkeypatch):
    import subprocess
    import sys

    from kestrel_sovereign.doctor import _fetch_postgres_rows_isolated

    captured = {}

    class _Process:
        returncode = 0

        def communicate(self, payload, timeout):
            captured["payload"] = json.loads(payload)
            captured["timeout"] = timeout
            return json.dumps({"ok": True, "rows": [[1]]}), ""

    def popen(command, **kwargs):
        captured["command"] = command
        captured.update(kwargs)
        return _Process()

    monkeypatch.setattr(subprocess, "Popen", popen)
    environment = {
        "PGPASSWORD": "project-secret",
        "PGSERVICE": "fleet",
        "PYTHONPATH": "/agent/imports",
        "KRB5CCNAME": "relative-cache",
        "KESTREL_DOCTOR_POSTGRES_TIMEOUT_SECONDS": "7",
    }
    expected_environment = {**environment, "PYTHONUNBUFFERED": "1"}
    dsn = "postgresql://dsn-user@dsn-host/database?sslmode=disable"

    rows = _fetch_postgres_rows_isolated(
        dsn,
        "SELECT $1::int",
        (1,),
        postgres_env=environment,
        postgres_cwd=str(tmp_path),
    )

    assert rows == [(1,)]
    assert captured["command"] == [
        sys.executable,
        "-m",
        "kestrel_sovereign._doctor_postgres_probe",
    ]
    assert captured["env"] == expected_environment
    assert captured["cwd"] == str(tmp_path)
    assert captured["payload"] == {
        "dsn": dsn,
        "sql": "SELECT $1::int",
        "params": [1],
        # #4530: the server cancels the query at the probe deadline.
        "statement_timeout_ms": 7000,
    }
    assert captured["timeout"] == 12


def test_real_worker_preserves_pg_service_pythonpath_and_cwd(tmp_path):
    import sys

    from kestrel_sovereign.doctor import _fetch_postgres_rows_isolated

    module_dir = tmp_path / "runtime-imports"
    module_dir.mkdir()
    (module_dir / "asyncpg.py").write_text(
        """
import os
import sys


class _Transaction:
    async def start(self):
        return None

    async def commit(self):
        return None


class Connection:
    def __init__(self, dsn):
        self.dsn = dsn

    def transaction(self):
        return _Transaction()

    async def execute(self, sql):
        return "SET"

    async def fetchval(self, sql, *params):
        return None

    async def fetch(self, sql, *params):
        return [[
            self.dsn,
            os.environ.get("PGPASSWORD"),
            os.environ.get("PGSERVICE"),
            os.environ.get("PGSERVICEFILE"),
            os.environ.get("KRB5CCNAME"),
            os.getcwd(),
            sys.executable,
        ]]

    async def close(self):
        return None


async def connect(dsn):
    return Connection(dsn)
"""
    )
    environment = dict(os.environ)
    environment.update(
        {
            "PYTHONPATH": str(module_dir),
            "PGPASSWORD": "project-only-password",
            "PGSERVICE": "runtime-service",
            "PGSERVICEFILE": "relative-service.conf",
            "KRB5CCNAME": "relative-credential-cache",
        }
    )
    dsn = "postgresql://explicit-user@explicit-host/runtime"

    rows = _fetch_postgres_rows_isolated(
        dsn,
        "SELECT 1",
        postgres_env=environment,
        postgres_cwd=str(tmp_path),
    )

    assert rows == [
        (
            dsn,
            "project-only-password",
            "runtime-service",
            "relative-service.conf",
            "relative-credential-cache",
            str(tmp_path),
            sys.executable,
        )
    ]


def test_asyncpg_worker_uses_only_the_public_connection_surface():
    from kestrel_sovereign.doctor import _postgres_fetch_rows_in_process

    calls = []

    class _Connection:
        async def fetch(self, sql, *params):
            calls.append((sql, params))
            return [(42,)]

        async def close(self):
            calls.append(("close", ()))

    async def connect(dsn):
        calls.append(("connect", dsn))
        return _Connection()

    rows = _postgres_fetch_rows_in_process(
        "postgresql://runtime/database",
        "SELECT $1::int",
        (42,),
        connect=connect,
    )

    assert rows == [[42]]
    assert calls == [
        ("connect", "postgresql://runtime/database"),
        ("SELECT $1::int", (42,)),
        ("close", ()),
    ]


def test_asyncpg_worker_binds_query_to_expected_cluster_connection():
    """Identity and state are read through the same asyncpg connection."""

    from kestrel_sovereign.doctor import _postgres_fetch_rows_in_process

    calls = []

    class _Connection:
        async def fetchval(self, sql):
            calls.append(("identity", sql))
            return "cluster-a"

        async def fetch(self, sql, *params):
            calls.append(("query", sql, params))
            return [(42,)]

        async def close(self):
            calls.append(("close",))

    connection = _Connection()

    async def connect(_dsn):
        calls.append(("connect",))
        return connection

    rows = _postgres_fetch_rows_in_process(
        "postgresql://runtime/database",
        "SELECT $1::int",
        (42,),
        connect=connect,
        expected_cluster_identity="cluster-a",
    )

    assert rows == [[42]]
    assert [call[0] for call in calls] == [
        "connect",
        "identity",
        "query",
        "close",
    ]


class _SqlStateError(Exception):
    """Stand-in for an asyncpg ``PostgresError``: only ``sqlstate`` matters."""

    def __init__(self, message: str, sqlstate: str) -> None:
        super().__init__(message)
        self.sqlstate = sqlstate


def _failing_query_connect(error: BaseException):
    class _Connection:
        async def fetchval(self, _sql):
            return "cluster-a"

        async def fetch(self, _sql, *_params):
            raise error

        async def close(self):
            pass

    async def connect(_dsn):
        return _Connection()

    return connect


@pytest.mark.parametrize("sqlstate", ["42501", "42P01", "57014"])
def test_asyncpg_worker_carries_the_query_sqlstate(sqlstate):
    """#4531: the parent can only classify what the worker reports."""

    from kestrel_sovereign.doctor import (
        _postgres_fetch_rows_in_process,
        _PostgresProbeQueryError,
    )

    with pytest.raises(_PostgresProbeQueryError) as raised:
        _postgres_fetch_rows_in_process(
            "postgresql://runtime/database",
            "SELECT 1",
            (),
            connect=_failing_query_connect(_SqlStateError("boom", sqlstate)),
        )

    assert raised.value.sqlstate == sqlstate


def test_asyncpg_worker_finds_the_sqlstate_under_a_wrapper():
    from kestrel_sovereign.doctor import (
        _postgres_fetch_rows_in_process,
        _PostgresProbeQueryError,
    )

    try:
        raise _SqlStateError("permission denied", "42501")
    except _SqlStateError as inner:
        wrapped = RuntimeError("query failed")
        wrapped.__cause__ = inner

    with pytest.raises(_PostgresProbeQueryError) as raised:
        _postgres_fetch_rows_in_process(
            "postgresql://runtime/database",
            "SELECT 1",
            (),
            connect=_failing_query_connect(wrapped),
        )

    assert raised.value.sqlstate == "42501"


def test_asyncpg_worker_reports_a_dropped_socket_as_a_connection_failure():
    """A socket error under an open connection is not a query or grant fault."""

    from kestrel_sovereign.doctor import (
        _postgres_fetch_rows_in_process,
        _postgres_probe_failure_kind,
        _PostgresProbeConnectionError,
    )

    with pytest.raises(_PostgresProbeConnectionError) as raised:
        _postgres_fetch_rows_in_process(
            "postgresql://runtime/database",
            "SELECT 1",
            (),
            connect=_failing_query_connect(ConnectionResetError("reset")),
        )

    assert _postgres_probe_failure_kind(raised.value) == "connection"


@pytest.mark.parametrize(
    ("sqlstate", "kind"),
    [
        ("42501", "runtime_database"),
        ("42P01", "runtime_database"),
        (None, "runtime_database"),
        ("08006", "connection"),
        ("57P01", "connection"),
    ],
)
def test_query_failures_are_classified_by_sqlstate(sqlstate, kind):
    from kestrel_sovereign.doctor import (
        _postgres_probe_failure_kind,
        _PostgresProbeQueryError,
    )

    error = _PostgresProbeQueryError("failed", sqlstate=sqlstate)

    assert _postgres_probe_failure_kind(error) == kind


@pytest.mark.parametrize(
    ("reported", "expected"),
    [("42501", "42501"), ("not-a-code", None), (42501, None), (None, None)],
)
def test_isolated_probe_transports_only_a_well_formed_sqlstate(
    tmp_path,
    monkeypatch,
    reported,
    expected,
):
    import subprocess

    from kestrel_sovereign.doctor import (
        _fetch_postgres_rows_isolated,
        _PostgresProbeQueryError,
    )

    response = {"ok": False, "kind": "query", "error": "permission denied"}
    if reported is not None:
        response["sqlstate"] = reported

    class _Process:
        returncode = 0

        def communicate(self, _payload, timeout):
            return json.dumps(response), ""

    monkeypatch.setattr(subprocess, "Popen", lambda *_a, **_k: _Process())

    with pytest.raises(_PostgresProbeQueryError) as raised:
        _fetch_postgres_rows_isolated(
            "postgresql://runtime/database",
            "SELECT 1",
            postgres_env={},
            postgres_cwd=str(tmp_path),
        )

    assert raised.value.sqlstate == expected


def test_asyncpg_worker_rejects_query_connection_on_another_cluster():
    """A load-balancer reselection cannot be labelled with an earlier identity."""

    from kestrel_sovereign.doctor import (
        _postgres_fetch_rows_in_process,
        _PostgresProbeQueryError,
    )

    queried = False
    closed = False

    class _Connection:
        async def fetchval(self, _sql):
            return "cluster-b"

        async def fetch(self, _sql, *_params):
            nonlocal queried
            queried = True
            return []

        async def close(self):
            nonlocal closed
            closed = True

    async def connect(_dsn):
        return _Connection()

    with pytest.raises(_PostgresProbeQueryError, match="expected PostgreSQL cluster"):
        _postgres_fetch_rows_in_process(
            "postgresql://runtime/database",
            "SELECT 1",
            (),
            connect=connect,
            expected_cluster_identity="cluster-a",
        )

    assert not queried
    assert closed


def test_asyncpg_cleanup_failure_is_diagnostic_not_a_query_integrity_failure():
    from kestrel_sovereign.doctor import (
        _postgres_fetch_rows_in_process,
        _PostgresProbeError,
        _PostgresProbeQueryError,
    )

    class _Connection:
        async def fetch(self, sql, *params):
            return [(1,)]

        async def close(self):
            raise RuntimeError("cleanup failed")

    async def connect(dsn):
        return _Connection()

    with pytest.raises(_PostgresProbeError) as raised:
        _postgres_fetch_rows_in_process(
            "postgresql://runtime/database",
            "SELECT 1",
            (),
            connect=connect,
        )

    assert not isinstance(raised.value, _PostgresProbeQueryError)


def test_asyncpg_cleanup_failure_surfaces_inside_an_unrelated_exception_handler():
    from kestrel_sovereign.doctor import (
        _postgres_fetch_rows_in_process,
        _PostgresProbeError,
    )

    class _Connection:
        async def fetch(self, sql, *params):
            return [[1]]

        async def close(self):
            raise RuntimeError("cleanup failed")

    async def connect(dsn):
        return _Connection()

    try:
        raise ValueError("unrelated")
    except ValueError:
        with pytest.raises(_PostgresProbeError, match="could not close"):
            _postgres_fetch_rows_in_process(
                "postgresql://runtime/database",
                "SELECT 1",
                (),
                connect=connect,
            )


def test_asyncpg_cleanup_failure_does_not_replace_a_query_failure():
    from kestrel_sovereign.doctor import (
        _postgres_fetch_rows_in_process,
        _PostgresProbeQueryError,
    )

    class _Connection:
        async def fetch(self, sql, *params):
            raise RuntimeError("query failed")

        async def close(self):
            raise RuntimeError("cleanup failed")

    async def connect(dsn):
        return _Connection()

    with pytest.raises(_PostgresProbeQueryError, match="query failed") as raised:
        _postgres_fetch_rows_in_process(
            "postgresql://runtime/database",
            "SELECT 1",
            (),
            connect=connect,
        )

    assert "cleanup failed" not in str(raised.value)


@pytest.mark.parametrize(
    ("failure_kind", "expected_exception", "message"),
    [
        ("connection", "_PostgresProbeConnectionError", "connection sentinel"),
        ("query", "_PostgresProbeQueryError", "query sentinel"),
        # #4530 review: doctor's own setup failing is not the query failing.
        (
            "setup",
            "_PostgresProbeSetupError",
            "doctor could not set its statement_timeout: setup sentinel",
        ),
        ("diagnostic", "_PostgresProbeError", "diagnostic sentinel"),
    ],
)
def test_real_worker_error_kinds_decode_across_json_boundary(
    tmp_path,
    failure_kind,
    expected_exception,
    message,
):
    import os

    from kestrel_sovereign import doctor

    module_dir = tmp_path / "runtime-imports"
    module_dir.mkdir()
    (module_dir / "asyncpg.py").write_text(
        """
import os


if os.environ["KESTREL_TEST_PROBE_FAILURE"] == "diagnostic":
    raise RuntimeError("diagnostic sentinel")


class InsufficientPrivilegeError(Exception):
    sqlstate = "42501"


class _Transaction:
    async def start(self):
        return None

    async def commit(self):
        return None


class Connection:
    def transaction(self):
        return _Transaction()

    async def execute(self, sql):
        if os.environ["KESTREL_TEST_PROBE_FAILURE"] == "setup":
            raise InsufficientPrivilegeError("setup sentinel")
        return "SET"

    async def fetchval(self, sql, *params):
        return None

    async def fetch(self, sql, *params):
        if os.environ["KESTREL_TEST_PROBE_FAILURE"] == "query":
            raise RuntimeError("query sentinel")
        return [[1]]

    async def close(self):
        return None


async def connect(dsn):
    if os.environ["KESTREL_TEST_PROBE_FAILURE"] == "connection":
        raise RuntimeError("connection sentinel")
    return Connection()
"""
    )
    environment = dict(os.environ)
    environment.update(
        {
            # The stand-in asyncpg first, then the checkout under test, so
            # the worker is this code and not another installed copy.
            "PYTHONPATH": os.pathsep.join(
                (str(module_dir), str(Path(doctor.__file__).parents[1]))
            ),
            "KESTREL_TEST_PROBE_FAILURE": failure_kind,
        }
    )

    exception_type = getattr(doctor, expected_exception)
    with pytest.raises(exception_type, match=message) as raised:
        doctor._fetch_postgres_rows_isolated(
            "postgresql://runtime/database",
            "SELECT 1",
            postgres_env=environment,
            postgres_cwd=str(tmp_path),
        )

    assert type(raised.value) is exception_type
    if failure_kind == "setup":
        assert raised.value.sqlstate == "42501"
        assert doctor._postgres_probe_failure_kind(raised.value) == "diagnostic_setup"


def test_project_environment_password_is_redacted_from_worker_errors(tmp_path):
    from kestrel_sovereign.doctor import _GovernanceSource, _safe

    source = _GovernanceSource(
        anchor_path=tmp_path / "anchor.db",
        agent_did="did:test",
        dsn="postgresql://project-user@db.internal/runtime",
        postgres_env={
            "PGPASSWORD": "project-only-password",
            "PGSSLKEY": "/private/runtime/client.key",
        },
    )
    message = (
        "authentication used project-only-password from "
        "/private/runtime/client.key"
    )

    redacted = _safe(message, source)

    assert "project-only-password" not in redacted
    assert "/private/runtime/client.key" not in redacted
    assert "<redacted>" in redacted
    assert "<sslkey>" in redacted


def test_probe_redacts_raw_text_before_whitespace_normalization(tmp_path):
    from kestrel_sovereign.doctor import _redacted_probe_output_tail

    secret = "line-one\nline-two"
    output = f"driver copied {secret} into its error"

    redacted = _redacted_probe_output_tail(
        output,
        "postgresql://user@host/database",
        None,
        (),
        {"PGPASSWORD": secret},
    )

    assert "line-one" not in redacted
    assert "line-two" not in redacted
    assert "<redacted>" in redacted


def test_timeout_diagnostics_ignore_the_governance_json_channel():
    import subprocess

    from kestrel_sovereign.doctor import _partial_probe_diagnostic

    secret_row = '{"ok":true,"rows":[["private governance"]]}'
    exc = subprocess.TimeoutExpired(
        ["python"],
        5,
        output=secret_row,
        stderr="PostgreSQL diagnostic phase: connected; querying\n",
    )

    diagnostic = _partial_probe_diagnostic(exc, exc.stderr)

    assert "private governance" not in diagnostic
    assert "connected; querying" in diagnostic


def test_isolated_probe_kills_and_reaps_a_timed_out_worker(tmp_path, monkeypatch):
    import subprocess

    from kestrel_sovereign.doctor import (
        _fetch_postgres_rows_isolated,
        _PostgresProbeTimeoutError,
    )

    class _Process:
        returncode = None
        killed = False
        calls = 0

        def communicate(self, payload=None, timeout=None):
            self.calls += 1
            if self.calls == 1:
                raise subprocess.TimeoutExpired(
                    ["python"],
                    timeout,
                    output='{"ok":true,"rows":[["private governance"]]}',
                    stderr="PostgreSQL diagnostic phase: connecting\n",
                )
            self.returncode = -9
            return "", "PostgreSQL diagnostic phase: connecting\n"

        def kill(self):
            self.killed = True

    process = _Process()
    monkeypatch.setattr(subprocess, "Popen", lambda *args, **kwargs: process)

    with pytest.raises(_PostgresProbeTimeoutError) as raised:
        _fetch_postgres_rows_isolated(
            "postgresql://user@host/database",
            "SELECT 1",
            postgres_env={},
            postgres_cwd=str(tmp_path),
        )

    assert process.killed
    assert process.calls == 2
    assert "private governance" not in str(raised.value)
    assert "connecting" in str(raised.value)


@pytest.mark.parametrize(
    "value",
    ["0", "-1", "not-an-integer", "2147483647"],
)
def test_invalid_doctor_postgres_timeout_is_bounded(value):
    from kestrel_sovereign.doctor import _doctor_postgres_timeout_seconds

    with pytest.raises(ValueError, match="KESTREL_DOCTOR_POSTGRES_TIMEOUT_SECONDS"):
        _doctor_postgres_timeout_seconds(
            {"KESTREL_DOCTOR_POSTGRES_TIMEOUT_SECONDS": value}
        )


def test_postgres_queries_use_asyncpg_placeholders():
    from kestrel_sovereign import doctor

    assert "$1" in doctor._AGENT_NODE_PG
    assert "$2" in doctor._AGENT_NODE_PG
    assert "%s" not in doctor._AGENT_NODE_PG
    assert "$1" in doctor._GOVERNED_BY_PG
    assert "$2" in doctor._GOVERNED_BY_PG


# ---------------------------------------------------------------------------
# On a PostgreSQL host the anchor is the birth record, not the governance
# (#2892). Doctor has to read the database the agent is actually governed by,
# or it reports birth-time state as current — permanently flagging drift after
# any legitimate reanchor, and prescribing a repair that correctly answers
# "nothing to do". Two governance tools contradicting each other is how
# operators learn to ignore the one that cries wolf.
# ---------------------------------------------------------------------------


class _FakePostgres:
    """Small asyncpg connection double for governance-query unit tests."""

    def __init__(self, rows_by_prefix: dict, *, connect_error: Exception | None = None):
        self._rows_by_prefix = rows_by_prefix
        self.connect_error = connect_error
        self.executed: list[tuple[str, tuple]] = []
        self.closed = False
        self.dsn = None
        self.connect_count = 0

    async def connect(self, dsn):
        self.connect_count += 1
        self.dsn = dsn
        if self.connect_error is not None:
            raise self.connect_error
        return self

    async def fetch(self, sql, *params):
        normalized = " ".join(sql.split())
        self.executed.append((normalized, tuple(params)))
        return next(
            (
                rows
                for prefix, rows in self._rows_by_prefix.items()
                if prefix in normalized
            ),
            [],
        )

    async def close(self):
        self.closed = True


def _postgres_host(monkeypatch, fake):
    from kestrel_sovereign import doctor as doctor_module

    runtime_dsn = "postgresql://durable.example/kestrel"
    evidence_dsn = "postgresql://evidence.example/kestrel"
    monkeypatch.setenv("KESTREL_DB_BACKEND", "postgres")
    monkeypatch.setenv("KESTREL_DATABASE_URL", runtime_dsn)
    monkeypatch.setenv("KESTREL_HOLD_EVIDENCE_DATABASE_URL", evidence_dsn)

    def _fetch(dsn, sql, params=(), **_kwargs):
        if "pg_control_system" in sql:
            identity = (
                "primary-cluster" if dsn == runtime_dsn else "evidence-cluster"
            )
            return [(identity,)]
        if "has_schema_privilege" in sql:
            return [("public", True, True, True, False)]
        if sql == doctor_module._POSTGRES_HOLD_METADATA_TABLE_SQL:
            return [(None,)]
        return doctor_module._postgres_fetch_rows_in_process(
            dsn,
            sql,
            params,
            connect=fake.connect,
        )

    monkeypatch.setattr(
        doctor_module,
        "_fetch_postgres_rows_isolated",
        _fetch,
    )


def _permit_postgres_hold_write_privileges(monkeypatch, doctor):
    monkeypatch.setattr(
        doctor,
        "_check_postgres_hold_write_privileges",
        lambda *_args, **_kwargs: True,
    )


def _postgres_hold_schema_catalog_rows(doctor, sql):
    from kestrel_sovereign.hold.state import _HOLD_REQUIRED_UNIQUE_INDEXES

    if sql == doctor._POSTGRES_HOLD_NAMED_SCHEMA_OBJECTS_SQL:
        return [
            (name,) for name, _table, _columns in _HOLD_REQUIRED_UNIQUE_INDEXES
        ]
    if sql == doctor._POSTGRES_HOLD_UNIQUE_KEYS_SQL:
        return [
            (table, columns.replace(" ", ""))
            for _name, table, columns in _HOLD_REQUIRED_UNIQUE_INDEXES
        ]
    return None


def test_postgres_doctor_requires_hold_evidence_database(tmp_path, monkeypatch):
    """Doctor cannot report ready when server boot lacks mandatory custody."""

    _seed_matching_anchor(tmp_path, monkeypatch)
    _postgres_host(monkeypatch, _FakePostgres({}))
    monkeypatch.delenv("KESTREL_HOLD_EVIDENCE_DATABASE_URL", raising=False)

    report = diagnose(tmp_path)

    assert not report.ready
    assert any(
        "KESTREL_HOLD_EVIDENCE_DATABASE_URL" in message
        for message in report.fail
    ), report.fail


def test_postgres_doctor_does_not_reprobe_failed_primary_for_hold(
    tmp_path,
    monkeypatch,
):
    """A governance outage already proves the primary is not ready."""

    from kestrel_sovereign import doctor

    _seed_matching_anchor(tmp_path, monkeypatch)
    _postgres_host(
        monkeypatch,
        _FakePostgres({}, connect_error=OSError("connection timed out")),
    )
    original_fetch = doctor._fetch_postgres_rows_isolated
    cluster_probes: list[str] = []

    def _track_cluster_probes(dsn, sql, params=(), **kwargs):
        if "pg_control_system" in sql:
            cluster_probes.append(dsn)
        return original_fetch(dsn, sql, params, **kwargs)

    monkeypatch.setattr(
        doctor,
        "_fetch_postgres_rows_isolated",
        _track_cluster_probes,
    )

    report = diagnose(tmp_path)

    assert not report.ready
    assert cluster_probes == ["postgresql://evidence.example/kestrel"]
    assert any(
        "runtime database reachability was not established" in message
        for message in report.fail
    ), report.fail


def test_postgres_doctor_rejects_same_cluster_hold_evidence(tmp_path, monkeypatch):
    """Different connection strings cannot disguise one restore domain."""

    from kestrel_sovereign import doctor

    _seed_matching_anchor(tmp_path, monkeypatch)
    _postgres_host(monkeypatch, _FakePostgres({}))
    original_fetch = doctor._fetch_postgres_rows_isolated

    def _same_cluster(dsn, sql, params=(), **kwargs):
        if "pg_control_system" in sql:
            return [("same-cluster",)]
        return original_fetch(dsn, sql, params, **kwargs)

    monkeypatch.setattr(doctor, "_fetch_postgres_rows_isolated", _same_cluster)

    report = diagnose(tmp_path)

    assert not report.ready
    assert any("independent PostgreSQL cluster" in message for message in report.fail)


@pytest.mark.parametrize(
    ("restricted", "privileges", "required"),
    (
        ("evidence", ("public", True, False, True, False), "CREATE"),
        (
            "primary",
            ("public", True, True, False, False),
            "SELECT/INSERT/UPDATE/DELETE",
        ),
        ("evidence", ("public", True, True, True, True), "read-write"),
    ),
)
def test_postgres_doctor_rejects_hold_role_without_write_privilege(
    tmp_path,
    monkeypatch,
    restricted,
    privileges,
    required,
):
    """Read-only probes cannot bless a role that Hold boot cannot initialize."""

    from kestrel_sovereign import doctor
    from kestrel_sovereign.doctor import DoctorReport

    primary_dsn = "postgresql://primary.example/kestrel"
    evidence_dsn = "postgresql://evidence.example/kestrel"
    monkeypatch.setattr(
        doctor,
        "_read_postgres_cluster_identity",
        lambda _dsn, *, label, **_kwargs: f"{label}-cluster",
    )

    def _privileges(dsn, sql, *_args, **_kwargs):
        assert "has_schema_privilege" in sql
        label = "primary" if dsn == primary_dsn else "evidence"
        return [
            privileges
            if label == restricted
            else ("public", True, True, True, False)
        ]

    monkeypatch.setattr(doctor, "_fetch_postgres_rows_isolated", _privileges)
    monkeypatch.setattr(
        doctor,
        "_read_postgres_hold_custody_snapshot",
        lambda *_args, **_kwargs: pytest.fail(
            "custody inspection ran after write privilege refusal"
        ),
    )
    report = DoctorReport()

    doctor._check_postgres_hold_readiness(
        {
            "KESTREL_DB_BACKEND": "postgres",
            "KESTREL_DATABASE_URL": primary_dsn,
            "KESTREL_HOLD_EVIDENCE_DATABASE_URL": evidence_dsn,
        },
        tmp_path,
        [],
        report,
    )

    assert not report.ready
    assert any(
        restricted in item and required in item for item in report.fail
    ), report.fail


def test_postgres_hold_privilege_probe_does_not_require_metadata_ownership():
    """Provisioned metadata needs DML grants, not membership in its owner role."""

    from kestrel_sovereign import doctor

    ownership_clause = "NOT pg_has_role(current_user, c.relowner, 'USAGE')"
    assert (
        "c.relname <> 'agent_metadata' AND " + ownership_clause
        in doctor._POSTGRES_HOLD_PRIMARY_WRITE_PRIVILEGES_SQL
    )


def test_postgres_hold_privilege_probe_requires_metadata_delete_only_on_evidence(
    tmp_path,
    monkeypatch,
):
    """Primary metadata is never deleted; rollback evidence candidates are."""

    from kestrel_sovereign import doctor
    from kestrel_sovereign.doctor import DoctorReport

    queries: dict[str, str] = {}

    def _privileges(dsn, sql, *_args, **_kwargs):
        queries[dsn] = sql
        return [("public", True, True, True, False)]

    monkeypatch.setattr(doctor, "_fetch_postgres_rows_isolated", _privileges)
    monkeypatch.setattr(
        doctor,
        "_read_postgres_cluster_identity",
        lambda _dsn, *, label, **_kwargs: f"{label}-cluster",
    )
    monkeypatch.setattr(
        doctor,
        "_read_postgres_hold_custody_snapshot",
        lambda *_args, **_kwargs: None,
    )
    doctor._check_postgres_hold_readiness(
        {
            "KESTREL_DB_BACKEND": "postgres",
            "KESTREL_DATABASE_URL": "postgresql://primary.example/kestrel",
            "KESTREL_HOLD_EVIDENCE_DATABASE_URL": (
                "postgresql://evidence.example/kestrel"
            ),
        },
        tmp_path,
        [],
        DoctorReport(),
    )

    metadata_delete_exception = (
        "c.relname <> 'agent_metadata' AND "
        "NOT has_table_privilege(current_user, c.oid, 'DELETE')"
    )
    assert metadata_delete_exception in queries[
        "postgresql://primary.example/kestrel"
    ]
    assert metadata_delete_exception not in queries[
        "postgresql://evidence.example/kestrel"
    ]


def test_sqlite_hold_path_expands_tilde_with_spawned_runtime_home(tmp_path):
    """Doctor resolves an env-file tilde as the spawned server will."""

    from kestrel_sovereign.doctor import _sqlite_hold_database_path

    child_home = tmp_path / "child-home"
    assert _sqlite_hold_database_path(
        {
            "HOME": str(child_home),
            "KESTREL_HOST_DB_PATH": "~/custody/hold.db",
        },
        tmp_path,
    ) == child_home / "custody" / "hold.db"


def test_sqlite_hold_path_follows_spawned_agent_data_root(tmp_path):
    """Doctor mirrors the runtime's coupled Docker custody default."""

    from kestrel_sovereign.doctor import _sqlite_hold_database_path

    assert _sqlite_hold_database_path(
        {"KESTREL_DB_PATH": "mounted-agent-data"},
        tmp_path,
    ) == tmp_path / "mounted-agent-data" / "host-data" / "host-features.db"


def test_postgres_doctor_still_validates_mandatory_host_sqlite(
    tmp_path,
    monkeypatch,
):
    """PostgreSQL Hold checks only generic local host SQLite readiness."""

    from kestrel_sovereign import doctor
    from kestrel_sovereign.hold import state

    database = tmp_path / "host-data" / "host-features.db"
    database.parent.mkdir(mode=0o700)
    live = sqlite3.connect(database)
    live.execute("PRAGMA journal_mode = WAL")
    live.execute("CREATE TABLE ordinary_host_state(value TEXT)")
    live.commit()
    if os.name != "nt":
        for member in (
            database,
            Path(f"{database}-wal"),
            Path(f"{database}-shm"),
        ):
            member.chmod(0o600)

    def reject_sqlite_hold(*_args, **_kwargs):
        pytest.fail("PostgreSQL Hold must not demand local SQLite Hold evidence")

    monkeypatch.setattr(state, "validate_sqlite_hold_readiness", reject_sqlite_hold)
    report = doctor.DoctorReport()
    try:
        doctor._check_sqlite_hold_readiness(
            {
                "KESTREL_DB_BACKEND": "postgres",
                "KESTREL_DATABASE_URL": "postgresql://primary.example/kestrel",
                "KESTREL_HOLD_BACKEND": "postgres",
                "KESTREL_HOST_DB_PATH": str(database),
            },
            tmp_path,
            report,
        )
    finally:
        live.close()

    assert report.ready, report.fail
    assert report.ok == [f"SQLite host state verified at {database}"]


def test_postgres_doctor_rejects_incomplete_wal_before_sqlite_open(
    tmp_path,
    monkeypatch,
):
    """A read-only diagnostic cannot create the missing SHM sidecar."""

    from kestrel_sovereign import doctor
    from kestrel_sovereign.storage import async_database

    database = tmp_path / "host-data" / "host-features.db"
    database.parent.mkdir(mode=0o700)
    database.write_bytes(b"stopped host state")
    wal = Path(f"{database}-wal")
    shm = Path(f"{database}-shm")
    wal.write_bytes(b"possibly live")
    if os.name != "nt":
        database.chmod(0o600)
        wal.chmod(0o600)
    opened = False

    def reject_open(*_args, **_kwargs):
        nonlocal opened
        opened = True
        shm.write_bytes(b"diagnostic mutation")
        raise AssertionError("SQLite must not be opened for an incomplete WAL pair")

    monkeypatch.setattr(async_database.sqlite3, "connect", reject_open)
    report = doctor.DoctorReport()

    doctor._check_sqlite_hold_readiness(
        {
            "KESTREL_DB_BACKEND": "postgres",
            "KESTREL_DATABASE_URL": "postgresql://primary.example/kestrel",
            "KESTREL_HOLD_BACKEND": "postgres",
            "KESTREL_HOST_DB_PATH": str(database),
        },
        tmp_path,
        report,
    )

    assert not report.ready
    assert any("incomplete WAL sidecar pair" in item for item in report.fail)
    assert opened is False
    assert not shm.exists()


def test_postgres_doctor_skips_external_evidence_for_sqlite_hold(
    tmp_path,
    monkeypatch,
):
    """Doctor follows the same explicit local Hold backend as startup."""

    from kestrel_sovereign import doctor

    monkeypatch.setattr(
        doctor,
        "_read_postgres_cluster_identity",
        lambda *_args, **_kwargs: pytest.fail("PostgreSQL Hold probe was used"),
    )
    report = doctor.DoctorReport()

    doctor._check_postgres_hold_readiness(
        {
            "KESTREL_DB_BACKEND": "postgres",
            "KESTREL_DATABASE_URL": "postgresql://primary.example/kestrel",
            "KESTREL_HOLD_BACKEND": "sqlite",
            "KESTREL_KITE_RELEASE_EVIDENCE": "1",
            "KESTREL_DEMO_SERVER": "1",
        },
        tmp_path,
        [],
        report,
    )

    assert report.ready


@pytest.mark.parametrize(
    ("claimed_backend", "selected_backend"),
    (("sqlite", "postgres"), ("postgres", "sqlite")),
)
def test_doctor_rejects_hold_backend_switch_before_readiness_probe(
    tmp_path,
    claimed_backend,
    selected_backend,
):
    """Doctor predicts the runtime's immutable backend custody gate."""

    from kestrel_sovereign import doctor
    from kestrel_sovereign.hold.state import claim_hold_backend_custody

    database = tmp_path / "host-data" / "host-features.db"
    claim_hold_backend_custody(
        database,
        claimed_backend,
        postgres_pair_id=uuid4() if claimed_backend == "postgres" else None,
        postgres_primary_cluster_identity=(
            "primary-cluster" if claimed_backend == "postgres" else None
        ),
        postgres_evidence_cluster_identity=(
            "evidence-cluster" if claimed_backend == "postgres" else None
        ),
    )
    env = {
        "KESTREL_HOST_DB_PATH": str(database),
        "KESTREL_DB_BACKEND": selected_backend,
        "KESTREL_HOLD_BACKEND": selected_backend,
    }
    report = doctor.DoctorReport()

    doctor._check_postgres_hold_readiness(env, tmp_path, [], report)

    assert not report.ready
    assert "backend switch" in report.fail[0]
    assert "verified migration" in report.fail[0]


@pytest.mark.parametrize(
    "unsafe_environment",
    (
        {"KESTREL_ENV": "production", "KESTREL_DEMO_SERVER": "1"},
        {
            "KESTREL_DEPLOYMENT_PERSISTENCE": "durable_sovereign",
            "KESTREL_DEMO_SERVER": "1",
        },
        {},
    ),
)
def test_postgres_doctor_rejects_stale_kite_sqlite_override(
    tmp_path,
    unsafe_environment,
):
    """A provenance marker alone cannot downgrade Doctor's Hold contract."""

    from kestrel_sovereign import doctor

    report = doctor.DoctorReport()
    doctor._check_postgres_hold_readiness(
        {
            "KESTREL_DB_BACKEND": "postgres",
            "KESTREL_DATABASE_URL": "postgresql://primary.example/kestrel",
            "KESTREL_HOLD_BACKEND": "sqlite",
            "KESTREL_KITE_RELEASE_EVIDENCE": "1",
            **unsafe_environment,
        },
        tmp_path,
        [],
        report,
    )

    assert not report.ready
    assert "isolated non-production Kite" in report.fail[0]


def test_postgres_doctor_rejects_sqlite_hold_outside_kite(tmp_path):
    """Doctor does not certify a local Hold downgrade in production."""

    from kestrel_sovereign import doctor

    report = doctor.DoctorReport()
    doctor._check_postgres_hold_readiness(
        {
            "KESTREL_DB_BACKEND": "postgres",
            "KESTREL_DATABASE_URL": "postgresql://primary.example/kestrel",
            "KESTREL_HOLD_BACKEND": "sqlite",
        },
        tmp_path,
        [],
        report,
    )

    assert not report.ready
    assert "only inside isolated Kite" in report.fail[0]


def test_durable_postgres_doctor_requires_external_pair_identity(tmp_path):
    """Doctor predicts the cold-start witness required by host startup."""

    from kestrel_sovereign import doctor

    report = doctor.DoctorReport()
    doctor._check_postgres_hold_readiness(
        {
            "KESTREL_DB_BACKEND": "postgres",
            "KESTREL_DATABASE_URL": "postgresql://primary.example/kestrel",
            "KESTREL_HOLD_EVIDENCE_DATABASE_URL": (
                "postgresql://evidence.example/kestrel"
            ),
            "KESTREL_DEPLOYMENT_PERSISTENCE": "durable_sovereign",
        },
        tmp_path,
        [],
        report,
    )

    assert not report.ready
    assert any("KESTREL_HOLD_PAIR_ID" in item for item in report.fail), report.fail


def test_postgres_doctor_rejects_unknown_hold_backend(tmp_path):
    """An invalid explicit control-plane selector cannot silently downgrade."""

    from kestrel_sovereign import doctor

    report = doctor.DoctorReport()
    doctor._check_postgres_hold_readiness(
        {"KESTREL_HOLD_BACKEND": "memory"},
        tmp_path,
        [],
        report,
    )

    assert not report.ready
    assert report.fail == ["KESTREL_HOLD_BACKEND must be 'postgres' or 'sqlite'"]


def test_postgres_metadata_probe_matches_runtime_current_schema_lookup():
    """Doctor and Hold startup must inspect the same metadata relation."""

    from kestrel_sovereign import doctor
    from kestrel_sovereign.hold import state

    assert (
        doctor._POSTGRES_HOLD_METADATA_TABLE_SQL
        == state._POSTGRES_HOLD_METADATA_TABLE_SQL
    )
    assert (
        doctor._POSTGRES_HOLD_METADATA_UPSERT_PROBE_SQL
        == state._POSTGRES_HOLD_METADATA_UPSERT_PROBE_SQL
    )
    assert (
        doctor._POSTGRES_HOLD_METADATA_UPSERT_PROBE_PARAMS
        == state._POSTGRES_HOLD_METADATA_UPSERT_PROBE_PARAMS
    )
    assert "$1" in doctor._POSTGRES_HOLD_METADATA_UPSERT_PROBE_SQL
    assert "?" not in doctor._POSTGRES_HOLD_METADATA_UPSERT_PROBE_SQL
    assert "current_schema()" in doctor._POSTGRES_HOLD_METADATA_TABLE_SQL


def test_postgres_unique_key_probe_ignores_unusable_indexes():
    """Doctor recognizes only indexes PostgreSQL can use as arbiters."""

    from kestrel_sovereign import doctor

    for predicate in ("idx.indisvalid", "idx.indisready", "idx.indimmediate"):
        assert predicate in doctor._POSTGRES_HOLD_UNIQUE_KEYS_SQL


def test_postgres_doctor_rejects_metadata_without_upsert_arbiter(
    tmp_path,
    monkeypatch,
):
    """Doctor must run the same metadata planner proof as Hold startup."""

    from kestrel_sovereign import doctor

    planner_probes = []

    def fetch(_dsn, sql, _params=(), **_kwargs):
        if sql == doctor._POSTGRES_HOLD_METADATA_TABLE_SQL:
            return [("agent_metadata",)]
        if sql.startswith("EXPLAIN INSERT INTO agent_metadata"):
            planner_probes.append(sql)
            raise RuntimeError("metadata has no upsert arbiter")
        if sql == doctor._POSTGRES_HOLD_CUSTODY_SQL:
            return []
        raise AssertionError(f"unexpected query: {sql}")

    monkeypatch.setattr(doctor, "_fetch_postgres_rows_isolated", fetch)
    report = doctor.DoctorReport()

    snapshot = doctor._read_postgres_hold_custody_snapshot(
        "postgresql://primary.example/kestrel",
        cluster_identity="primary-cluster",
        label="primary",
        env={},
        project_dir=tmp_path,
        report=report,
    )

    assert planner_probes
    assert snapshot is None
    assert any("metadata has no upsert arbiter" in item for item in report.fail)


def test_postgres_doctor_custody_queries_bind_expected_cluster(
    tmp_path,
    monkeypatch,
):
    """Each worker verifies identity on the connection returning custody rows."""

    from kestrel_sovereign import doctor
    from kestrel_sovereign.hold.state import PostgresHoldCustodySnapshot

    def fetch(_dsn, sql, _params=(), **kwargs):
        assert kwargs["expected_cluster_identity"] == "cluster-a"
        if sql == doctor._POSTGRES_HOLD_METADATA_TABLE_SQL:
            return [(None,)]
        raise AssertionError(f"unexpected query: {sql}")

    monkeypatch.setattr(doctor, "_fetch_postgres_rows_isolated", fetch)
    report = doctor.DoctorReport()

    result = doctor._read_postgres_hold_custody_snapshot(
        "postgresql://primary.example/kestrel",
        cluster_identity="cluster-a",
        label="primary",
        env={},
        project_dir=tmp_path,
        report=report,
    )

    assert result == (
        PostgresHoldCustodySnapshot(cluster_identity="cluster-a"),
        False,
    )
    assert report.ready


def test_postgres_hold_snapshot_records_duplicate_unindexed_repair_key(
    tmp_path,
    monkeypatch,
):
    """Doctor asks PostgreSQL whether a missing unique arbiter can be built."""

    from kestrel_sovereign import doctor
    from kestrel_sovereign.hold.state import (
        _WITNESS_BACKFILL,
        validate_hold_readiness_snapshot,
    )

    duplicate_probe_seen = False

    def fetch(_dsn, sql, _params=(), **_kwargs):
        nonlocal duplicate_probe_seen
        if sql == doctor._POSTGRES_HOLD_SCHEMA_SQL:
            return [("hold_schema_migrations",)]
        if sql == doctor._POSTGRES_HOLD_NAMED_SCHEMA_OBJECTS_SQL:
            return []
        if sql == doctor._POSTGRES_HOLD_UNIQUE_KEYS_SQL:
            return []
        if sql.startswith("SELECT 1 FROM hold_schema_migrations"):
            duplicate_probe_seen = True
            return [(1,)]
        if sql == doctor._bounded_hold_read_sql(
            doctor._POSTGRES_HOLD_MIGRATIONS_SQL
        ):
            return [(_WITNESS_BACKFILL,), (_WITNESS_BACKFILL,)]
        raise AssertionError(f"unexpected query: {sql}")

    monkeypatch.setattr(doctor, "_fetch_postgres_rows_isolated", fetch)
    snapshot = doctor._read_postgres_hold_primary_state(
        "postgresql://primary.example/kestrel",
        cluster_identity="primary-cluster",
        env={},
        project_dir=tmp_path,
    )

    assert duplicate_probe_seen
    with pytest.raises(
        RuntimeError,
        match="cannot enforce its required name unique key",
    ):
        validate_hold_readiness_snapshot(
            snapshot=snapshot,
            initialization_witness=None,
            history_anchor=None,
            history_candidate=None,
            bootstrap_intent=None,
        )


def test_postgres_doctor_preserves_unique_index_column_arity(
    tmp_path,
    monkeypatch,
):
    """A repeated index column cannot impersonate the runtime upsert arbiter."""

    from kestrel_sovereign import doctor
    from kestrel_sovereign.hold.state import validate_hold_readiness_snapshot

    def fetch(_dsn, sql, _params=(), **_kwargs):
        if sql == doctor._POSTGRES_HOLD_SCHEMA_SQL:
            return [("hold_latches",)]
        if sql == doctor._POSTGRES_HOLD_NAMED_SCHEMA_OBJECTS_SQL:
            return [("idx_hold_latches_scope_target_unique",)]
        if sql == doctor._POSTGRES_HOLD_UNIQUE_KEYS_SQL:
            return [("hold_latches", "scope,target_id,target_id")]
        if sql.startswith("SELECT 1 FROM hold_latches"):
            return []
        if sql == doctor._bounded_hold_read_sql(doctor._POSTGRES_HOLD_LATCHES_SQL):
            return []
        raise AssertionError(f"unexpected query: {sql}")

    monkeypatch.setattr(doctor, "_fetch_postgres_rows_isolated", fetch)
    snapshot = doctor._read_postgres_hold_primary_state(
        "postgresql://primary.example/kestrel",
        cluster_identity="primary-cluster",
        env={},
        project_dir=tmp_path,
    )

    with pytest.raises(RuntimeError, match="scope/target conflict key"):
        validate_hold_readiness_snapshot(
            snapshot=snapshot,
            initialization_witness=None,
            history_anchor=None,
            history_candidate=None,
            bootstrap_intent=None,
        )


def test_postgres_doctor_rejects_swapped_persisted_custody_roles(
    tmp_path,
    monkeypatch,
):
    """Readiness cannot approve a pair that runtime refuses before mutation."""

    from kestrel_sovereign import doctor

    _seed_matching_anchor(tmp_path, monkeypatch)
    _postgres_host(monkeypatch, _FakePostgres({}))
    original_fetch = doctor._fetch_postgres_rows_isolated
    primary_dsn = "postgresql://durable.example/kestrel"

    def _persisted_roles(dsn, sql, params=(), **kwargs):
        if sql == doctor._POSTGRES_HOLD_METADATA_TABLE_SQL:
            return [("agent_metadata",)]
        if sql == doctor._POSTGRES_HOLD_CUSTODY_SQL:
            wrong_key = (
                "hold_evidence_custody_binding_v1"
                if dsn == primary_dsn
                else "hold_primary_custody_binding_v1"
            )
            return [(wrong_key, "persisted-role")]
        return original_fetch(dsn, sql, params, **kwargs)

    monkeypatch.setattr(
        doctor,
        "_fetch_postgres_rows_isolated",
        _persisted_roles,
    )

    report = diagnose(tmp_path)

    assert not report.ready
    assert any("wrong durable custody role" in message for message in report.fail)
    assert not any("custody roles verified" in message for message in report.ok)


def test_postgres_doctor_rejects_primary_receipt_history_rollback(
    tmp_path,
    monkeypatch,
):
    """Doctor must predict the same external-anchor refusal as server boot."""

    from uuid import UUID

    from kestrel_sovereign import doctor
    from kestrel_sovereign.hold.state import (
        _HOLD_SCHEMA_TABLES,
        _INITIALIZATION_WITNESS_PAYLOAD,
        _POSTGRES_EVIDENCE_BINDING_KEY,
        _POSTGRES_HISTORY_ANCHOR_KEY,
        _POSTGRES_PRIMARY_BINDING_KEY,
        _POSTGRES_ROLLBACK_DOMAIN_KEY,
        _POSTGRES_ROLLBACK_DOMAIN_PREFIX,
        _POSTGRES_WITNESS_KEY,
        HoldStore,
        postgres_hold_custody_binding_payload,
    )

    _seed_matching_anchor(tmp_path, monkeypatch)
    _postgres_host(monkeypatch, _FakePostgres({}))
    original_fetch = doctor._fetch_postgres_rows_isolated
    primary_dsn = "postgresql://durable.example/kestrel"
    primary_domain = _POSTGRES_ROLLBACK_DOMAIN_PREFIX + str(
        UUID("11111111-1111-4111-8111-111111111111")
    )
    evidence_domain = _POSTGRES_ROLLBACK_DOMAIN_PREFIX + str(
        UUID("22222222-2222-4222-8222-222222222222")
    )
    binding = postgres_hold_custody_binding_payload(
        UUID("33333333-3333-4333-8333-333333333333"),
        primary_domain,
        evidence_domain,
    )
    first_receipt = (
        "receipt-one",
        "operation-one",
        "hold",
        "applied",
        "agent",
        "did:agent:kite",
        "first hold",
        "did:operator:sovereign",
        "2026-09-04T12:00:00+00:00",
        "",
        "",
        "receipt-one",
    )
    second_receipt = (
        "receipt-two",
        "operation-two",
        "hold",
        "applied",
        "agent",
        "did:agent:kite",
        "replacement hold",
        "did:operator:sovereign",
        "2026-09-04T12:01:00+00:00",
        "",
        "receipt-one",
        "receipt-two",
    )
    newer_anchor = HoldStore._history_anchor_payload_from_rows(
        (first_receipt, second_receipt),
        anchor_format=_HistoryAnchorFormat.V1,
    ).decode("ascii")

    def _rolled_back_primary(dsn, sql, params=(), **kwargs):
        catalog_rows = _postgres_hold_schema_catalog_rows(doctor, sql)
        if catalog_rows is not None:
            return catalog_rows
        if sql == doctor._POSTGRES_HOLD_METADATA_TABLE_SQL:
            return [("agent_metadata",)]
        if sql == doctor._POSTGRES_HOLD_CUSTODY_SQL:
            if dsn == primary_dsn:
                return [
                    (_POSTGRES_ROLLBACK_DOMAIN_KEY, primary_domain),
                    (_POSTGRES_PRIMARY_BINDING_KEY, binding),
                ]
            return [
                (_POSTGRES_ROLLBACK_DOMAIN_KEY, evidence_domain),
                (_POSTGRES_EVIDENCE_BINDING_KEY, binding),
            ]
        if "information_schema.tables" in sql and "hold_latches" in sql:
            return [(table,) for table in sorted(_HOLD_SCHEMA_TABLES)]
        if sql.lstrip().startswith("SELECT receipt_id, operation_id"):
            # The primary was restored to the first receipt while independent
            # evidence still binds the deployment to the two-receipt history.
            return [first_receipt]
        if sql == doctor._POSTGRES_HOLD_PROTOCOL_SQL:
            return [
                (
                    _POSTGRES_WITNESS_KEY,
                    _INITIALIZATION_WITNESS_PAYLOAD.decode("ascii"),
                ),
                (_POSTGRES_HISTORY_ANCHOR_KEY, newer_anchor),
            ]
        return original_fetch(dsn, sql, params, **kwargs)

    monkeypatch.setattr(
        doctor,
        "_fetch_postgres_rows_isolated",
        _rolled_back_primary,
    )

    report = diagnose(tmp_path)

    assert not report.ready, f"ok={report.ok} fail={report.fail}"
    assert any("history anchor" in message for message in report.fail), report.fail
    assert not any("custody roles verified" in message for message in report.ok)


def test_postgres_doctor_rejects_protocol_changed_during_snapshot(
    tmp_path,
    monkeypatch,
):
    """A Hold publication racing Doctor cannot become a stitched clean read."""

    from kestrel_sovereign import doctor
    from kestrel_sovereign.doctor import DoctorReport
    from kestrel_sovereign.hold.state import (
        _HOLD_SCHEMA_TABLES,
        _INITIALIZATION_WITNESS_PAYLOAD,
        _POSTGRES_HISTORY_ANCHOR_KEY,
        _POSTGRES_WITNESS_KEY,
        HoldDatabaseSnapshot,
        HoldStore,
        PostgresHoldCustodySnapshot,
    )

    monkeypatch.setattr(
        doctor,
        "_read_postgres_cluster_identity",
        lambda _dsn, *, label, **_kwargs: f"{label}-cluster",
    )
    _permit_postgres_hold_write_privileges(monkeypatch, doctor)
    monkeypatch.setattr(
        doctor,
        "_read_postgres_hold_custody_snapshot",
        lambda _dsn, *, cluster_identity, **_kwargs: (
            PostgresHoldCustodySnapshot(cluster_identity=cluster_identity),
            True,
        ),
    )
    monkeypatch.setattr(
        doctor,
        "_read_postgres_hold_primary_state",
        lambda *_args, **_kwargs: HoldDatabaseSnapshot(
            existing_tables=frozenset(_HOLD_SCHEMA_TABLES),
            migration_rows=(("hold_state_witness_ledgers_v1",),),
        ),
    )
    empty_anchor = HoldStore._history_anchor_payload_from_rows(
        (), anchor_format=_HistoryAnchorFormat.V1
    ).decode("ascii")
    protocol_reads = iter(
        (
            [],
            [
                (
                    _POSTGRES_WITNESS_KEY,
                    _INITIALIZATION_WITNESS_PAYLOAD.decode("ascii"),
                ),
                (_POSTGRES_HISTORY_ANCHOR_KEY, empty_anchor),
            ],
        )
    )
    monkeypatch.setattr(
        doctor,
        "_read_postgres_hold_protocol_rows",
        lambda *_args, **_kwargs: next(protocol_reads),
    )
    report = DoctorReport()

    doctor._check_postgres_hold_readiness(
        {
            "KESTREL_DB_BACKEND": "postgres",
            "KESTREL_DATABASE_URL": "postgresql://primary.example/kestrel",
            "KESTREL_HOLD_EVIDENCE_DATABASE_URL": (
                "postgresql://evidence.example/kestrel"
            ),
        },
        tmp_path,
        [],
        report,
    )

    assert not report.ready
    assert any("changed during the diagnostic snapshot" in item for item in report.fail)


def test_postgres_doctor_rejects_missing_hold_content_witness(
    tmp_path,
    monkeypatch,
):
    """Doctor must reject initialized state that runtime boot rejects."""

    from kestrel_sovereign import doctor
    from kestrel_sovereign.doctor import DoctorReport
    from kestrel_sovereign.hold.state import (
        _HOLD_SCHEMA_TABLES,
        _INITIALIZATION_WITNESS_PAYLOAD,
        _POSTGRES_HISTORY_ANCHOR_KEY,
        _POSTGRES_WITNESS_KEY,
        HoldStore,
        PostgresHoldCustodySnapshot,
    )

    receipt = (
        "receipt-one",
        "operation-one",
        "hold",
        "applied",
        "agent",
        "did:agent:kite",
        "operator pause",
        "did:operator:sovereign",
        "2026-09-04T12:00:00+00:00",
        "",
        "",
        "receipt-one",
    )
    anchor = HoldStore._history_anchor_payload_from_rows(
        (receipt,), anchor_format=_HistoryAnchorFormat.V1
    ).decode("ascii")
    monkeypatch.setattr(
        doctor,
        "_read_postgres_cluster_identity",
        lambda _dsn, *, label, **_kwargs: f"{label}-cluster",
    )
    _permit_postgres_hold_write_privileges(monkeypatch, doctor)
    monkeypatch.setattr(
        doctor,
        "_read_postgres_hold_custody_snapshot",
        lambda _dsn, *, cluster_identity, **_kwargs: (
            PostgresHoldCustodySnapshot(cluster_identity=cluster_identity),
            True,
        ),
    )
    latch = (
        "agent",
        "did:agent:kite",
        1,
        "receipt-one",
        "operator pause",
        "did:operator:sovereign",
        "2026-09-04T12:00:00+00:00",
        1,
    )
    queried: list[str] = []

    def _primary_rows(_dsn, sql, *_args, **_kwargs):
        queried.append(sql)
        catalog_rows = _postgres_hold_schema_catalog_rows(doctor, sql)
        if catalog_rows is not None:
            return catalog_rows
        if sql == doctor._POSTGRES_HOLD_SCHEMA_SQL:
            return [(table,) for table in sorted(_HOLD_SCHEMA_TABLES)]
        return {
            doctor._bounded_hold_read_sql(unbounded): rows
            for unbounded, rows in {
            doctor._POSTGRES_HOLD_LATCHES_SQL: [latch],
            _HistoryAnchorFormat.V1.receipt_history_sql: [receipt],
            doctor._POSTGRES_HOLD_RECEIPT_COUNTS_SQL: [
                ("agent", "did:agent:kite", 1)
            ],
            doctor._POSTGRES_HOLD_CONTENT_WITNESSES_SQL: [],
            doctor._POSTGRES_HOLD_OPERATION_WITNESSES_SQL: [
                ("operation-one", "receipt-one")
            ],
            doctor._POSTGRES_HOLD_MIGRATIONS_SQL: [
                ("hold_state_witness_ledgers_v1",)
            ],
            }.items()
        }[sql]

    monkeypatch.setattr(doctor, "_fetch_postgres_rows_isolated", _primary_rows)
    monkeypatch.setattr(
        doctor,
        "_read_postgres_hold_protocol_rows",
        lambda *_args, **_kwargs: [
            (
                _POSTGRES_WITNESS_KEY,
                _INITIALIZATION_WITNESS_PAYLOAD.decode("ascii"),
            ),
            (_POSTGRES_HISTORY_ANCHOR_KEY, anchor),
        ],
    )
    report = DoctorReport()

    doctor._check_postgres_hold_readiness(
        {
            "KESTREL_DB_BACKEND": "postgres",
            "KESTREL_DATABASE_URL": "postgresql://primary.example/kestrel",
            "KESTREL_HOLD_EVIDENCE_DATABASE_URL": (
                "postgresql://evidence.example/kestrel"
            ),
        },
        tmp_path,
        [],
        report,
    )

    assert not report.ready
    assert any("content witness" in item for item in report.fail), report.fail
    assert (
        doctor._bounded_hold_read_sql(doctor._POSTGRES_HOLD_CONTENT_WITNESSES_SQL)
        in queried
    )


def test_postgres_doctor_rejects_custody_roles_changed_during_snapshot(
    tmp_path,
    monkeypatch,
):
    """A concurrent first boot cannot reverse roles behind Doctor's read."""

    from kestrel_sovereign import doctor
    from kestrel_sovereign.doctor import DoctorReport
    from kestrel_sovereign.hold.state import (
        HoldDatabaseSnapshot,
        PostgresHoldCustodySnapshot,
    )

    monkeypatch.setattr(
        doctor,
        "_read_postgres_cluster_identity",
        lambda _dsn, *, label, **_kwargs: f"{label}-cluster",
    )
    _permit_postgres_hold_write_privileges(monkeypatch, doctor)
    custody_reads = iter(
        (
            (PostgresHoldCustodySnapshot(cluster_identity="primary-cluster"), False),
            (PostgresHoldCustodySnapshot(cluster_identity="evidence-cluster"), False),
            (
                PostgresHoldCustodySnapshot(
                    cluster_identity="primary-cluster",
                    evidence_binding="wrong-role",
                ),
                True,
            ),
            (
                PostgresHoldCustodySnapshot(
                    cluster_identity="evidence-cluster",
                    primary_binding="wrong-role",
                ),
                True,
            ),
        )
    )
    monkeypatch.setattr(
        doctor,
        "_read_postgres_hold_custody_snapshot",
        lambda *_args, **_kwargs: next(custody_reads),
    )
    monkeypatch.setattr(
        doctor,
        "_read_postgres_hold_primary_state",
        lambda *_args, **_kwargs: HoldDatabaseSnapshot(existing_tables=frozenset()),
    )
    monkeypatch.setattr(
        doctor,
        "_read_postgres_hold_protocol_rows",
        lambda *_args, **_kwargs: [],
    )
    report = DoctorReport()

    doctor._check_postgres_hold_readiness(
        {
            "KESTREL_DB_BACKEND": "postgres",
            "KESTREL_DATABASE_URL": "postgresql://primary.example/kestrel",
            "KESTREL_HOLD_EVIDENCE_DATABASE_URL": (
                "postgresql://evidence.example/kestrel"
            ),
        },
        tmp_path,
        [],
        report,
    )

    assert not report.ready
    assert any("custody" in item.lower() for item in report.fail), report.fail


def test_postgres_doctor_rejects_cluster_targets_changed_during_snapshot(
    tmp_path,
    monkeypatch,
):
    """Endpoint failover cannot leave stale identities on fresh custody rows."""

    from kestrel_sovereign import doctor
    from kestrel_sovereign.doctor import DoctorReport
    from kestrel_sovereign.hold.state import (
        HoldDatabaseSnapshot,
        PostgresHoldCustodySnapshot,
    )

    identity_reads = iter(
        (
            "primary-cluster",
            "evidence-cluster",
            "shared-cluster",
            "shared-cluster",
        )
    )
    monkeypatch.setattr(
        doctor,
        "_read_postgres_cluster_identity",
        lambda *_args, **_kwargs: next(identity_reads),
    )
    _permit_postgres_hold_write_privileges(monkeypatch, doctor)
    monkeypatch.setattr(
        doctor,
        "_read_postgres_hold_custody_snapshot",
        lambda _dsn, *, cluster_identity, **_kwargs: (
            PostgresHoldCustodySnapshot(cluster_identity=cluster_identity),
            False,
        ),
    )
    monkeypatch.setattr(
        doctor,
        "_read_postgres_hold_primary_state",
        lambda *_args, **_kwargs: HoldDatabaseSnapshot(existing_tables=frozenset()),
    )
    monkeypatch.setattr(
        doctor,
        "_read_postgres_hold_protocol_rows",
        lambda *_args, **_kwargs: [],
    )
    report = DoctorReport()

    doctor._check_postgres_hold_readiness(
        {
            "KESTREL_DB_BACKEND": "postgres",
            "KESTREL_DATABASE_URL": "postgresql://primary.example/kestrel",
            "KESTREL_HOLD_EVIDENCE_DATABASE_URL": (
                "postgresql://evidence.example/kestrel"
            ),
        },
        tmp_path,
        [],
        report,
    )

    assert not report.ready
    assert any("cluster" in item.lower() for item in report.fail), report.fail


@pytest.mark.asyncio
async def test_sqlite_doctor_rejects_missing_hold_history_anchor(
    tmp_path,
):
    """Doctor must inspect the mandatory SQLite Hold sidecars read at boot."""

    from kestrel_sovereign.hold.state import hold_history_anchor_path
    from kestrel_sovereign.host_features.context import (
        build_host_context,
        close_host_context_resources,
    )

    _seed_ready(tmp_path)
    host_dir = tmp_path / "host-data"
    host_dir.mkdir(mode=0o700)
    host_db = host_dir / "host-features.db"
    context = await build_host_context(db_path=str(host_db))
    assert context.hold_store is not None, context.backend_error
    await context.hold_store.set_hold(
        authority=HoldAuthority.SOVEREIGN,
        scope="agent",
        target_id="did:agent:kite",
        actor_id="did:operator:sovereign",
        reason="verify Doctor boot parity",
        operation_id="doctor-sqlite-hold",
    )
    await close_host_context_resources(context)
    with (tmp_path / ".env").open("a", encoding="utf-8") as env_file:
        env_file.write(f"KESTREL_HOST_DB_PATH={host_db}\n")

    before = {
        str(path.relative_to(host_dir)): (path.read_bytes(), path.stat().st_mtime_ns)
        for path in host_dir.rglob("*")
        if path.is_file()
    }
    ready = diagnose(tmp_path)
    assert ready.ready, ready.fail
    after = {
        str(path.relative_to(host_dir)): (path.read_bytes(), path.stat().st_mtime_ns)
        for path in host_dir.rglob("*")
        if path.is_file()
    }
    assert after == before

    hold_history_anchor_path(host_db).unlink()

    report = diagnose(tmp_path)

    assert not report.ready
    assert any("Hold history anchor" in item for item in report.fail), report.fail


@pytest.mark.asyncio
async def test_4341_an_incomplete_wal_pair_on_the_host_database_is_reported_once(
    tmp_path,
):
    """An incomplete WAL sidecar pair on the host-features database fails host
    readiness, and that failure is the fault's one report: the #4257
    ownership-repair check reads the same database and defers to it. Before
    #4341 it also warned that the repair "could not be checked". With the
    host state verified, the same check still reads the database and reports
    its pending repair."""

    from kestrel_sovereign.host_features.context import (
        build_host_context,
        close_host_context_resources,
    )
    from kestrel_sovereign.storage.async_database import OWNERSHIP_4257_REPAIR

    _seed_ready(tmp_path)
    host_dir = tmp_path / "host-data"
    host_dir.mkdir(mode=0o700)
    host_db = host_dir / "host-features.db"
    context = await build_host_context(db_path=str(host_db))
    assert context.hold_store is not None, context.backend_error
    await close_host_context_resources(context)
    with (tmp_path / ".env").open("a", encoding="utf-8") as env_file:
        env_file.write(f"KESTREL_HOST_DB_PATH={host_db}\n")
    with closing(sqlite3.connect(str(host_db))) as conn, conn:
        conn.execute(
            "DELETE FROM schema_backfills WHERE name = ?", (OWNERSHIP_4257_REPAIR,)
        )
    wal = Path(f"{host_db}-wal")
    shm = Path(f"{host_db}-shm")
    assert not wal.exists() and not shm.exists()
    naming_the_host_database = f"host-features database {host_db}:"

    verified = diagnose(tmp_path)
    assert verified.ready, verified.fail
    (pending,) = [
        item for item in verified.warn if item.startswith(naming_the_host_database)
    ]
    assert "has not completed" in pending, pending

    wal.write_bytes(b"")
    if os.name != "nt":
        wal.chmod(0o600)
    report = diagnose(tmp_path)

    assert not report.ready
    reports = [
        item for item in report.fail + report.warn if "WAL sidecar pair" in item
    ]
    assert len(reports) == 1, reports
    assert reports[0] in report.fail, reports
    assert reports[0].startswith("SQLite host readiness NOT verified"), reports
    assert not [
        item for item in report.warn if item.startswith(naming_the_host_database)
    ], report.warn
    assert not shm.exists(), "doctor created the missing SHM sidecar"


def test_sqlite_doctor_rejects_fresh_explicit_target_in_nonprivate_parent(
    tmp_path,
):
    """Doctor must predict runtime custody refusal before the first boot."""

    from kestrel_sovereign import doctor
    from kestrel_sovereign.doctor import DoctorReport
    from kestrel_sovereign.host_features.storage import (
        HostStorageError,
        prepare_host_database,
    )

    parent = tmp_path / "shared"
    parent.mkdir(mode=0o755)
    if os.name != "nt":
        parent.chmod(0o755)
    database = parent / "host-features.db"
    report = DoctorReport()

    doctor._check_sqlite_hold_readiness(
        {
            "KESTREL_DB_BACKEND": "sqlite",
            "KESTREL_HOST_DB_PATH": str(database),
        },
        tmp_path,
        report,
    )

    if os.name == "nt":
        assert report.ready
    else:
        assert not report.ready
        assert any("mode 0700" in item for item in report.fail), report.fail
        with pytest.raises(HostStorageError, match="must have mode 0700"):
            prepare_host_database(str(database))
    assert not database.exists()


def test_postgres_hold_doctor_rejects_local_store_in_nonprivate_parent(
    tmp_path,
):
    """PostgreSQL Hold does not remove the mandatory local host store."""

    from kestrel_sovereign import doctor
    from kestrel_sovereign.doctor import DoctorReport

    parent = tmp_path / "shared"
    parent.mkdir(mode=0o755)
    if os.name != "nt":
        parent.chmod(0o755)
    database = parent / "host-features.db"
    report = DoctorReport()

    doctor._check_sqlite_hold_readiness(
        {
            "KESTREL_DB_BACKEND": "postgres",
            "KESTREL_HOLD_BACKEND": "postgres",
            "KESTREL_HOST_DB_PATH": str(database),
        },
        tmp_path,
        report,
    )

    if os.name == "nt":
        assert report.ready
    else:
        assert not report.ready
        assert any("mode 0700" in item for item in report.fail), report.fail
    assert not database.exists()


def test_sqlite_doctor_rejects_core_schema_startup_incompatibility(tmp_path):
    """Readiness cannot approve a database mandatory host startup cannot open."""
    import os
    import sqlite3

    from kestrel_sovereign import doctor
    from kestrel_sovereign.doctor import DoctorReport

    parent = tmp_path / "host-data"
    parent.mkdir(mode=0o700)
    database = parent / "host-features.db"
    with closing(sqlite3.connect(database)) as connection, connection:
        connection.execute("CREATE TABLE agent_metadata(foo TEXT)")
    if os.name != "nt":
        database.chmod(0o600)
    report = DoctorReport()

    doctor._check_sqlite_hold_readiness(
        {"KESTREL_HOST_DB_PATH": str(database)},
        tmp_path,
        report,
    )

    assert not report.ready
    assert any(
        "core host schema cannot initialize" in item for item in report.fail
    ), report.fail


def test_sqlite_doctor_rejects_incompatible_selected_migration_source(tmp_path):
    """Doctor validates the database startup will move, not an absent target."""

    import os
    import sqlite3

    from kestrel_sovereign import doctor
    from kestrel_sovereign.doctor import DoctorReport

    home = tmp_path / "runtime-home"
    previous = home / "host-data" / "host-features.db"
    previous.parent.mkdir(parents=True, mode=0o700)
    with closing(sqlite3.connect(previous)) as connection, connection:
        connection.execute("CREATE TABLE graph_nodes(wrong TEXT)")
    data_root = tmp_path / "mounted-data"
    (data_root / "host-data").mkdir(parents=True, mode=0o700)
    if os.name != "nt":
        previous.chmod(0o600)
    report = DoctorReport()

    doctor._check_sqlite_hold_readiness(
        {
            "KESTREL_HOME": str(home),
            "KESTREL_DB_PATH": str(data_root),
            "HOME": str(tmp_path),
        },
        tmp_path,
        report,
    )

    assert not report.ready
    assert any(
        "core host schema cannot initialize" in item for item in report.fail
    ), report.fail


def test_sqlite_doctor_rejects_corrupt_hold_selected_migration_source(tmp_path):
    """A selected legacy source cannot carry an unverified partial Hold schema."""

    import os
    import sqlite3

    from kestrel_sovereign import doctor
    from kestrel_sovereign.doctor import DoctorReport

    home = tmp_path / "runtime-home"
    previous = home / "host-data" / "host-features.db"
    previous.parent.mkdir(parents=True, mode=0o700)
    with closing(sqlite3.connect(previous)) as connection, connection:
        connection.execute("CREATE TABLE hold_latches(wrong TEXT)")
    data_root = tmp_path / "mounted-data"
    (data_root / "host-data").mkdir(parents=True, mode=0o700)
    if os.name != "nt":
        previous.chmod(0o600)
    report = DoctorReport()

    doctor._check_sqlite_hold_readiness(
        {
            "KESTREL_HOME": str(home),
            "KESTREL_DB_PATH": str(data_root),
            "HOME": str(tmp_path),
        },
        tmp_path,
        report,
    )

    assert not report.ready
    assert any("Hold" in item for item in report.fail), report.fail


@pytest.mark.asyncio
async def test_sqlite_doctor_rejects_existing_store_in_nonprivate_parent(
    tmp_path,
):
    """Existing Hold state still passes through runtime parent custody."""

    from kestrel_sovereign import doctor
    from kestrel_sovereign.doctor import DoctorReport
    from kestrel_sovereign.host_features.context import (
        build_host_context,
        close_host_context_resources,
    )
    from kestrel_sovereign.host_features.storage import (
        HostStorageError,
        prepare_host_database,
    )

    parent = tmp_path / "shared"
    parent.mkdir(mode=0o700)
    database = parent / "host-features.db"
    context = await build_host_context(db_path=str(database))
    assert context.hold_store is not None, context.backend_error
    await close_host_context_resources(context)
    if os.name != "nt":
        parent.chmod(0o755)
    report = DoctorReport()

    doctor._check_sqlite_hold_readiness(
        {
            "KESTREL_DB_BACKEND": "sqlite",
            "KESTREL_HOST_DB_PATH": str(database),
        },
        tmp_path,
        report,
    )

    if os.name == "nt":
        assert report.ready
    else:
        assert not report.ready
        assert any("mode 0700" in item for item in report.fail), report.fail
        with pytest.raises(HostStorageError, match="must have mode 0700"):
            prepare_host_database(str(database))


def test_sqlite_doctor_rejects_legacy_and_destination_histories(tmp_path):
    """Readiness must fail when runtime would refuse to choose a migration source."""

    from kestrel_sovereign import doctor
    from kestrel_sovereign.doctor import DoctorReport

    home = tmp_path / "runtime-home"
    destination = home / "host-data" / "host-features.db"
    legacy = tmp_path / "kestrel_host.db"
    destination.parent.mkdir(parents=True, mode=0o700)
    for path in (legacy, destination):
        with closing(sqlite3.connect(path)) as connection, connection:
            connection.execute("CREATE TABLE existing_state (value TEXT)")
        if os.name != "nt":
            path.chmod(0o600)
    report = DoctorReport()

    doctor._check_sqlite_hold_readiness(
        {"KESTREL_HOME": str(home), "HOME": str(tmp_path)},
        tmp_path,
        report,
    )

    assert not report.ready
    assert any("both legacy host database" in item for item in report.fail)


def test_sqlite_doctor_rejects_live_legacy_migration_source(tmp_path):
    """Readiness observes the same stopped-database migration guard as boot."""

    from kestrel_sovereign import doctor
    from kestrel_sovereign.doctor import DoctorReport

    home = tmp_path / "runtime-home"
    legacy = tmp_path / "kestrel_host.db"
    with closing(sqlite3.connect(legacy)) as connection, connection:
        connection.execute("CREATE TABLE existing_state (value TEXT)")
    sidecar = Path(f"{legacy}-wal")
    sidecar.write_bytes(b"possibly live")
    if os.name != "nt":
        legacy.chmod(0o600)
        sidecar.chmod(0o600)
    report = DoctorReport()

    doctor._check_sqlite_hold_readiness(
        {"KESTREL_HOME": str(home), "HOME": str(tmp_path)},
        tmp_path,
        report,
    )

    assert not report.ready
    assert any("another Kestrel process" in item for item in report.fail)


def test_sqlite_doctor_rejects_previous_default_and_agent_root_histories(
    tmp_path,
):
    """Data-root upgrades cannot be certified while two stores exist."""

    from kestrel_sovereign import doctor
    from kestrel_sovereign.doctor import DoctorReport

    home = tmp_path / "runtime-home"
    previous = home / "host-data" / "host-features.db"
    data_root = tmp_path / "mounted-data"
    destination = data_root / "host-data" / "host-features.db"
    previous.parent.mkdir(parents=True, mode=0o700)
    destination.parent.mkdir(parents=True, mode=0o700)
    for path in (previous, destination):
        with closing(sqlite3.connect(path)) as connection, connection:
            connection.execute("CREATE TABLE existing_state (value TEXT)")
        if os.name != "nt":
            path.chmod(0o600)
    report = DoctorReport()

    doctor._check_sqlite_hold_readiness(
        {
            "KESTREL_HOME": str(home),
            "KESTREL_DB_PATH": str(data_root),
            "HOME": str(tmp_path),
        },
        tmp_path,
        report,
    )

    assert not report.ready
    assert any("both previous default" in item for item in report.fail)


def test_sqlite_doctor_checks_launcher_derived_host_path_migration(
    tmp_path,
    monkeypatch,
):
    """A launcher marker preserves implicit migration checks in Doctor."""

    from kestrel_sovereign import doctor
    from kestrel_sovereign.doctor import DoctorReport
    from kestrel_sovereign.host_features.storage import (
        HostStorageError,
        prepare_host_database,
    )

    home = tmp_path / "runtime-home"
    previous = home / "host-data" / "host-features.db"
    data_root = tmp_path / "mounted-data"
    destination = data_root / "host-data" / "host-features.db"
    previous.parent.mkdir(parents=True, mode=0o700)
    destination.parent.mkdir(parents=True, mode=0o700)
    with closing(sqlite3.connect(previous)) as connection, connection:
        connection.execute("CREATE TABLE existing_state (value TEXT)")
    Path(f"{previous}.hold-initialized-v1").write_text("custody")
    if os.name != "nt":
        previous.chmod(0o600)
    runtime_env = {
        "KESTREL_HOME": str(home),
        "KESTREL_DB_PATH": str(data_root),
        "KESTREL_HOST_DB_PATH": str(destination),
        "KESTREL_DERIVED_HOST_DB_PATH": str(destination),
        "HOME": str(tmp_path),
    }
    report = DoctorReport()

    doctor._check_sqlite_hold_readiness(runtime_env, tmp_path, report)

    assert not report.ready
    assert any("Hold custody evidence" in item for item in report.fail)
    for key, value in runtime_env.items():
        monkeypatch.setenv(key, value)
    with pytest.raises(HostStorageError, match="Hold custody evidence"):
        prepare_host_database()


@pytest.mark.asyncio
async def test_sqlite_doctor_rejects_named_index_with_wrong_conflict_key(
    tmp_path,
):
    """Doctor cannot approve a schema whose first runtime upsert will reject."""

    import sqlite3

    from kestrel_sovereign import doctor
    from kestrel_sovereign.doctor import DoctorReport
    from kestrel_sovereign.host_features.context import (
        build_host_context,
        close_host_context_resources,
    )

    parent = tmp_path / "host-data"
    parent.mkdir(mode=0o700)
    database = parent / "host-features.db"
    context = await build_host_context(db_path=str(database))
    assert context.hold_store is not None, context.backend_error
    await close_host_context_resources(context)

    connection = sqlite3.connect(database)
    try:
        connection.executescript(
            "DROP INDEX idx_hold_latches_scope_target_unique; "
            "DROP TABLE hold_latches; "
            "CREATE TABLE hold_latches ("
            "scope TEXT NOT NULL, target_id TEXT NOT NULL, "
            "active INTEGER NOT NULL DEFAULT 0, "
            "hold_receipt_id TEXT NOT NULL DEFAULT '', "
            "reason TEXT NOT NULL DEFAULT '', actor_id TEXT NOT NULL DEFAULT '', "
            "set_at TEXT NOT NULL DEFAULT '', revision INTEGER NOT NULL DEFAULT 0); "
            "CREATE UNIQUE INDEX idx_hold_latches_scope_target_unique "
            "ON hold_latches(scope);"
        )
        connection.commit()
    finally:
        connection.close()

    report = DoctorReport()
    doctor._check_sqlite_hold_readiness(
        {
            "KESTREL_DB_BACKEND": "sqlite",
            "KESTREL_HOST_DB_PATH": str(database),
        },
        tmp_path,
        report,
    )
    runtime = await build_host_context(db_path=str(database))

    assert runtime.hold_store is None
    assert "scope/target conflict key" in runtime.backend_error
    assert not report.ready
    assert any("scope/target conflict key" in item for item in report.fail)


@pytest.mark.asyncio
@pytest.mark.parametrize("lock_present", [True, False])
async def test_sqlite_doctor_accepts_recoverable_absent_database_bootstrap(
    tmp_path,
    lock_present,
):
    """A durable pre-DDL intent remains the same recovery authority at check time."""

    from kestrel_sovereign import doctor
    from kestrel_sovereign.doctor import DoctorReport
    from kestrel_sovereign.hold.state import (
        _BOOTSTRAP_INTENT_PAYLOAD,
        HoldStore,
        hold_history_anchor_path,
    )
    from kestrel_sovereign.host_features.context import (
        build_host_context,
        close_host_context_resources,
    )

    parent = tmp_path / "host-data"
    parent.mkdir(mode=0o700)
    database = parent / "host-features.db"
    history = hold_history_anchor_path(database)
    bootstrap = Path(f"{history}.bootstrap")
    lock = Path(f"{history}.lock")
    bootstrap.write_bytes(
        _BOOTSTRAP_INTENT_PAYLOAD
        + HoldStore._history_anchor_payload_from_rows(
            (), anchor_format=_HistoryAnchorFormat.V1
        )
    )
    if lock_present:
        lock.write_bytes(b"\0")
    if os.name != "nt":
        bootstrap.chmod(0o600)
        if lock_present:
            lock.chmod(0o600)

    report = DoctorReport()
    doctor._check_sqlite_hold_readiness(
        {
            "KESTREL_DB_BACKEND": "sqlite",
            "KESTREL_HOST_DB_PATH": str(database),
        },
        tmp_path,
        report,
    )

    assert report.ready, report.fail
    runtime = await build_host_context(db_path=str(database))
    assert runtime.hold_store is not None, runtime.backend_error
    await close_host_context_resources(runtime)


def test_postgres_doctor_rejects_same_hold_evidence_url_without_probing(
    tmp_path,
    monkeypatch,
):
    """The obvious same-service configuration fails before any connection."""

    from kestrel_sovereign import doctor

    _seed_matching_anchor(tmp_path, monkeypatch)
    _postgres_host(monkeypatch, _FakePostgres({}))
    runtime_dsn = "postgresql://durable.example/kestrel"
    monkeypatch.setenv("KESTREL_HOLD_EVIDENCE_DATABASE_URL", runtime_dsn)

    original_fetch = doctor._fetch_postgres_rows_isolated

    def _unexpected_probe(dsn, sql, params=(), **kwargs):
        if "pg_control_system" in sql:
            pytest.fail("identical Hold DSNs reached the cluster probe")
        return original_fetch(dsn, sql, params, **kwargs)

    monkeypatch.setattr(doctor, "_fetch_postgres_rows_isolated", _unexpected_probe)

    report = diagnose(tmp_path)

    assert not report.ready
    assert any("independent PostgreSQL cluster" in message for message in report.fail)


@pytest.mark.parametrize(
    ("target", "failure", "message", "forbidden"),
    [
        ("primary", "connection", "primary database is unreachable", ""),
        ("evidence", "connection", "evidence database is unreachable", ""),
        (
            "primary",
            "query-42501",
            "requires EXECUTE on pg_catalog.pg_control_system",
            "",
        ),
        (
            "evidence",
            "query-42501",
            "requires EXECUTE on pg_catalog.pg_control_system",
            "",
        ),
        # #4531: only insufficient_privilege is a missing grant.
        (
            "primary",
            "query",
            "cluster identity NOT verified: the identity query failed",
            "requires EXECUTE",
        ),
        (
            "evidence",
            "query-42P01",
            "the identity query failed with SQLSTATE 42P01",
            "requires EXECUTE",
        ),
        (
            "evidence",
            "query-57P01",
            "evidence database is unreachable",
            "requires EXECUTE",
        ),
        (
            "primary",
            "query-08006",
            "primary database is unreachable",
            "requires EXECUTE",
        ),
        (
            "primary",
            "timeout",
            "bounded diagnostic timed out",
            "requires EXECUTE",
        ),
        (
            "evidence",
            "tooling",
            "diagnostic tooling failed",
            "requires EXECUTE",
        ),
        # #4530 review: doctor's own statement_timeout setup failing, even
        # with 42501, says nothing about the pg_control_system() grant.
        (
            "primary",
            "setup-42501",
            "the identity query did not run because doctor's own probe setup "
            "failed with SQLSTATE 42501",
            "pg_control_system",
        ),
        (
            "evidence",
            "setup-08006",
            "evidence database is unreachable",
            "requires EXECUTE",
        ),
    ],
)
def test_postgres_doctor_probes_hold_database_connectivity_and_privilege(
    tmp_path,
    monkeypatch,
    target,
    failure,
    message,
    forbidden,
):
    """Both custody services require connection and cluster-identity access."""

    from kestrel_sovereign import doctor

    _seed_matching_anchor(tmp_path, monkeypatch)
    _postgres_host(monkeypatch, _FakePostgres({}))
    original_fetch = doctor._fetch_postgres_rows_isolated
    primary_dsn = "postgresql://durable.example/kestrel"
    evidence_dsn = "postgresql://evidence.example/kestrel"
    failed_dsn = primary_dsn if target == "primary" else evidence_dsn

    def _fail_cluster_probe(dsn, sql, params=(), **kwargs):
        if dsn == failed_dsn and "pg_control_system" in sql:
            if failure.startswith(("query", "setup")):
                kind, _, sqlstate = failure.partition("-")
                error_type = {
                    "query": doctor._PostgresProbeQueryError,
                    "setup": doctor._PostgresProbeSetupError,
                }[kind]
                error = error_type("injected evidence probe failure")
                error.sqlstate = sqlstate or None
                raise error
            error_type = {
                "connection": doctor._PostgresProbeConnectionError,
                "timeout": doctor._PostgresProbeTimeoutError,
                "tooling": doctor._PostgresProbeError,
            }[failure]
            raise error_type("injected evidence probe failure")
        return original_fetch(dsn, sql, params, **kwargs)

    monkeypatch.setattr(
        doctor,
        "_fetch_postgres_rows_isolated",
        _fail_cluster_probe,
    )

    report = diagnose(tmp_path)

    assert not report.ready
    assert any(message in item for item in report.fail), report.fail
    if forbidden:
        assert not any(forbidden in item for item in report.fail), report.fail


def test_postgres_doctor_rejects_invalid_cluster_identity(tmp_path, monkeypatch):
    """A successful query must still return one canonical non-empty identity."""

    from kestrel_sovereign import doctor

    _seed_matching_anchor(tmp_path, monkeypatch)
    _postgres_host(monkeypatch, _FakePostgres({}))
    original_fetch = doctor._fetch_postgres_rows_isolated
    evidence_dsn = "postgresql://evidence.example/kestrel"

    def _invalid_identity(dsn, sql, params=(), **kwargs):
        if dsn == evidence_dsn and "pg_control_system" in sql:
            return [("",)]
        return original_fetch(dsn, sql, params, **kwargs)

    monkeypatch.setattr(doctor, "_fetch_postgres_rows_isolated", _invalid_identity)

    report = diagnose(tmp_path)

    assert not report.ready
    assert any("returned invalid data" in item for item in report.fail), report.fail


def test_on_postgres_the_drift_verdict_comes_from_the_runtime_database(
    tmp_path, monkeypatch
):
    """The anchor matches the canonical file; PostgreSQL does not.

    Reading the anchor reports "anchored to current file" — a clean bill of
    health for an agent that is governed by something else entirely.
    """
    stored = _seed_matching_anchor(tmp_path, monkeypatch)
    drifted = hashlib.sha256(b"what postgres actually holds").hexdigest()
    properties = json.dumps({"name": "Test", "constitution_hash": drifted})
    fake = _FakePostgres(
        {
            # Column lists differ between the two node reads; a double that
            # answers both with the same shape hands `properties` back where a
            # `node_id` belongs and the check silently degrades to "older
            # agent, no anchor". Keyed on the full projection for that reason.
            "SELECT properties FROM graph_nodes": [(properties,)],
            "SELECT node_id, label, properties FROM graph_nodes": [
                ("did:web:test", "Test", properties)
            ],
            "FROM graph_edges": [(drifted,)],
        }
    )
    _postgres_host(monkeypatch, fake)

    report = diagnose(tmp_path)

    assert any("constitution drift" in m and drifted[:12] in m for m in report.fail), (
        f"expected drift against the PostgreSQL hash; got {report.fail} / {report.ok}"
    )
    assert not any(stored[:12] in m for m in report.ok)


def test_the_runtime_read_is_scoped_to_this_agent(tmp_path, monkeypatch):
    """One PostgreSQL holds every local agent, so the ``LIMIT 1`` that is
    correct on a per-agent file would pick a neighbour by row order. The DID to
    scope by comes from the anchor, which is where identity is born on every
    backend (#2871, #2894)."""
    _seed_matching_anchor(tmp_path, monkeypatch)
    fake = _FakePostgres(
        {
            "SELECT properties FROM graph_nodes": [],
            "SELECT node_id, label, properties FROM graph_nodes": [],
            "FROM graph_edges": [],
        }
    )
    _postgres_host(monkeypatch, fake)

    diagnose(tmp_path)

    node_reads = [
        (sql, params) for sql, params in fake.executed if "FROM graph_nodes" in sql
    ]
    assert node_reads, "doctor never asked PostgreSQL anything"
    for sql, params in node_reads:
        assert "node_id = $1" in sql, sql
        assert "LIMIT 1" not in sql, sql
        assert params and params[0].startswith("did:"), params


def test_the_diagnostic_connection_is_bounded(tmp_path, monkeypatch):
    """Doctor is what an operator runs *when the database is unavailable*.

    The parent deadline bounds the exact runtime connection without injecting
    a different timeout into its DSN.
    """
    from kestrel_sovereign.doctor import _postgres_probe_timeout_seconds

    _seed_matching_anchor(tmp_path, monkeypatch)
    fake = _FakePostgres({"SELECT node_id, label, properties FROM graph_nodes": []})
    _postgres_host(monkeypatch, fake)

    diagnose(tmp_path)

    assert fake.dsn == "postgresql://durable.example/kestrel"
    assert _postgres_probe_timeout_seconds({}) == 10


def test_agent_node_read_is_memoized_across_governance_checks(tmp_path, monkeypatch):
    """The drift and ownership checks share one agent-node read result."""
    _seed_matching_anchor(tmp_path, monkeypatch)
    properties = json.dumps({"name": "Test", "constitution_hash": "a" * 64})
    fake = _FakePostgres(
        {
            "SELECT node_id, label, properties FROM graph_nodes": [
                ("did:test:Test", "Test", properties)
            ],
            "FROM graph_edges": [("a" * 64,)],
        }
    )
    _postgres_host(monkeypatch, fake)

    diagnose(tmp_path)

    # "FROM graph_nodes", not "graph_nodes": the schema probe names the
    # table inside a to_regclass() literal and is not a read of the row.
    node_reads = [sql for sql, _ in fake.executed if "FROM graph_nodes" in sql]
    assert len(node_reads) == 1, f"agent node read {len(node_reads)}× : {node_reads}"


def test_asyncpg_connection_options_reach_asyncpg_unchanged(
    tmp_path,
    monkeypatch,
):
    """The installed runtime decides every DSN option's public behavior."""

    _seed_matching_anchor(tmp_path, monkeypatch)
    fake = _FakePostgres({"SELECT node_id, label, properties FROM graph_nodes": []})
    _postgres_host(monkeypatch, fake)
    monkeypatch.setenv(
        "KESTREL_DATABASE_URL",
        "postgresql://durable.example/kestrel?connect_timeout=30",
    )

    diagnose(tmp_path)

    assert fake.dsn == (
        "postgresql://durable.example/kestrel?connect_timeout=30"
    )


def test_a_postgres_host_whose_anchor_names_no_agent_is_skipped_not_guessed(
    tmp_path, monkeypatch
):
    """Without a DID there is no tenant to scope to, and an unscoped read of a
    shared database would answer about someone else. Skipping says so; guessing
    would not."""
    _seed_with_anchored_constitution(
        tmp_path, constitution_text=b"# C\n", stored_hash=None
    )
    db_path = tmp_path / "agent_data" / "test" / "kestrel_prime.db"
    with closing(sqlite3.connect(db_path)) as conn, conn:
        conn.execute("DELETE FROM graph_nodes")
    fake = _FakePostgres({})
    _postgres_host(monkeypatch, fake)

    report = diagnose(tmp_path)

    assert any("names no agent" in m for m in report.warn), report.warn
    tenant_reads = [
        sql
        for sql, _params in fake.executed
        if "FROM graph_nodes" in sql or "FROM graph_edges" in sql
    ]
    assert not tenant_reads, "doctor queried PostgreSQL governance without a tenant"


def test_sqlite_hosts_never_reach_for_postgres(tmp_path, monkeypatch):
    """The control. Without it, a test suite that only ever runs on SQLite
    would pass with the dispatch wired backwards."""
    monkeypatch.delenv("KESTREL_DB_BACKEND", raising=False)
    monkeypatch.delenv("KESTREL_DATABASE_URL", raising=False)
    stored = _seed_matching_anchor(tmp_path, monkeypatch)
    from kestrel_sovereign import doctor

    def fail_if_postgres_is_probed(*_args, **_kwargs):
        pytest.fail("SQLite host reached for PostgreSQL")

    monkeypatch.setattr(
        doctor,
        "_fetch_postgres_rows_isolated",
        fail_if_postgres_is_probed,
    )
    report = diagnose(tmp_path)

    assert any(stored[:12] in m for m in report.ok)


def test_an_unowned_row_in_the_anchor_is_not_ready(tmp_path, monkeypatch):
    """The SQLite mirror of the PostgreSQL case, and it is not pending anything.

    DID discovery reads the anchor unscoped, so a DID means the row is there.
    The ledger exists, so this is not a database awaiting the #2649 backfill.
    The witness is therefore missing or foreign — and the agent's own bound
    store cannot see its agent node either, so startup fails and ``add_node``
    will not overwrite a foreign-owned row to repair it. Warning let doctor
    exit Ready, having also skipped the edge and overlay checks.
    """
    _seed_matching_anchor(tmp_path, monkeypatch, witness_node=False)

    report = diagnose(tmp_path)

    assert not report.ready, f"ok={report.ok} warn={report.warn}"
    assert any("is not owned by" in m for m in report.fail), report.fail
    # Named as what it is: reanchoring cannot fix an ownership ledger.
    assert any("not constitution drift" in m for m in report.fail)


def test_a_pre_migration_anchor_still_only_warns(tmp_path, monkeypatch):
    """Without the ledger there is nothing to be unowned by — that database is
    simply older than #2649, and boot backfills it."""
    from kestrel_sovereign.doctor import _resolve_governance_source

    db = _legacy_graph_db(
        tmp_path / "k.db",
        nodes=[("did:x", "agent", "x", json.dumps({"constitution_hash": "abc"}))],
    )
    source = _resolve_governance_source(db, {}, tmp_path)

    assert source.ownership_ledger is False
    assert not isinstance(_read_agent_node(source), _NoAgentNode)


def test_a_missing_witness_before_the_backfill_is_pending_not_broken(
    tmp_path,
    monkeypatch,
):
    """Table existence is not the same fact as backfill completion.

    Schema init creates ``graph_node_owners``; the #2649 backfill that fills
    it is recorded separately, and boot runs it exactly once. Before that
    marker exists, a row with no witness is repaired at the next start — so
    using "the tables exist" as the proxy turned a database awaiting its
    migration into a readiness failure.
    """
    from kestrel_sovereign.doctor import _resolve_governance_source

    db = _graph_db(
        tmp_path / "k.db",
        nodes=[("did:x", "agent", "x", json.dumps({"constitution_hash": "abc"}))],
        node_owners=[],
        ownership_settled=False,
    )
    source = _resolve_governance_source(db, {}, tmp_path)

    assert source.ownership_ledger is True
    assert source.ownership_settled is False


def test_a_missing_witness_after_the_backfill_is_permanent(tmp_path):
    from kestrel_sovereign.doctor import _resolve_governance_source

    db = _graph_db(
        tmp_path / "k.db",
        nodes=[("did:x", "agent", "x", json.dumps({"constitution_hash": "abc"}))],
        node_owners=[],
        ownership_settled=True,
    )
    source = _resolve_governance_source(db, {}, tmp_path)

    assert source.ownership_settled is True


# ---------------------------------------------------------------------------
# Fail-closed paths. Each of these swallows an error by design, so each one is
# a place a wrong verdict can be manufactured silently — the failure mode this
# whole issue is about. They are asserted rather than assumed.
# ---------------------------------------------------------------------------


def test_a_failed_existence_probe_never_claims_the_runtime_is_empty(tmp_path):
    """ "Something is there, do not call this empty" is the safe direction.

    ``_row_physically_exists`` decides whether a bound read that found nothing
    means *absent* (replication repairs it) or *unowned* (it cannot). A probe
    that cannot run must not vote for the first, or a database it never
    inspected gets judged against the anchor.
    """
    from kestrel_sovereign.doctor import _GovernanceSource, _row_physically_exists

    missing = _GovernanceSource(
        anchor_path=tmp_path / "does-not-exist.db", agent_did="did:x"
    )

    assert _row_physically_exists(missing) is True


def test_runtime_dsn_is_not_rewritten_before_asyncpg(tmp_path, monkeypatch):
    """DSN precedence and option classification belong to installed asyncpg."""
    _seed_matching_anchor(tmp_path, monkeypatch)
    dsn = (
        "postgresql://explicit-user@explicit-host/database"
        "?search_path=tenant&sslmode=prefer"
    )
    fake = _FakePostgres({})
    _postgres_host(monkeypatch, fake)
    monkeypatch.setenv("KESTREL_DATABASE_URL", dsn)
    monkeypatch.setenv("PGHOST", "environment-host")
    monkeypatch.setenv("PGUSER", "environment-user")
    monkeypatch.setenv("PGPASSWORD", "environment-password")

    diagnose(tmp_path)

    assert fake.dsn == dsn


@pytest.mark.parametrize("value", ["", " ", "\t \n"])
def test_blank_doctor_postgres_timeout_uses_the_default(value):
    from kestrel_sovereign.doctor import (
        _CONNECT_TIMEOUT_SECONDS,
        _doctor_postgres_timeout_seconds,
    )

    assert _doctor_postgres_timeout_seconds(
        {"KESTREL_DOCTOR_POSTGRES_TIMEOUT_SECONDS": value}
    ) == _CONNECT_TIMEOUT_SECONDS


def test_blank_project_timeout_reaches_diagnose_as_the_default(tmp_path, monkeypatch):
    _seed_matching_anchor(tmp_path, monkeypatch)
    fake = _FakePostgres({})
    _postgres_host(monkeypatch, fake)
    env_path = tmp_path / ".env"
    env_path.write_text(
        env_path.read_text() + "\nKESTREL_DOCTOR_POSTGRES_TIMEOUT_SECONDS=   \n"
    )

    report = diagnose(tmp_path)

    assert report.ready, f"ok={report.ok} warn={report.warn} fail={report.fail}"
    assert fake.dsn == "postgresql://durable.example/kestrel"


@pytest.mark.parametrize("value", ["not-an-integer", "2147483647"])
def test_invalid_project_timeout_is_not_reported_as_a_database_outage(
    tmp_path, monkeypatch, value
):
    _seed_matching_anchor(tmp_path, monkeypatch)
    fake = _FakePostgres({})
    _postgres_host(monkeypatch, fake)
    env_path = tmp_path / ".env"
    env_path.write_text(
        env_path.read_text() + f"\nKESTREL_DOCTOR_POSTGRES_TIMEOUT_SECONDS={value}\n"
    )

    report = diagnose(tmp_path)

    findings = " ".join(report.fail)
    assert not report.ready
    assert not fake.executed
    assert "PostgreSQL doctor configuration is invalid" in findings
    assert "Runtime database reachability was not established" in findings
    assert "runtime database access with those settings will fail" not in findings


def test_the_emancipation_contract_survives_a_falsy_but_real_value():
    """``None`` means "no contract"; an empty string is a *corrupt* one.

    Collapsing them would render the canonical constitution for an agent whose
    receipt is damaged, and report it correctly anchored.
    """
    from kestrel_sovereign.doctor import _anchored_emancipation_contract

    assert _anchored_emancipation_contract({"emancipation_contract": ""}) == ""
    assert _anchored_emancipation_contract({}) is None


def test_postgres_failure_provenance_does_not_depend_on_reason_text():
    """Resolution can fail before a ``_GovernanceSource`` is built at all.

    The structured connection kind, not the word ``PostgreSQL``, makes this a
    runtime-impacting failure. Conversely, PostgreSQL-looking prose without
    provenance must not manufacture a reachability claim.
    """
    from kestrel_sovereign.doctor import DoctorReport, _report_unexamined, _UnreadableDB

    report = DoctorReport()
    sentinel = _UnreadableDB(
        reason="connection refused",
        postgres_failure="connection",
    )
    _report_unexamined("Test", sentinel.reason, sentinel, report)

    assert report.fail and not report.warn, (report.fail, report.warn)
    assert not report.ready
    assert "own asyncpg connection failed" in report.fail[0]

    unknown = DoctorReport()
    unclassified = _UnreadableDB(reason="cannot read PostgreSQL")
    _report_unexamined("Test", unclassified.reason, unclassified, unknown)

    assert not unknown.fail
    assert unknown.warn


def test_timeout_remediation_mentions_partial_diagnostic_only_when_present():
    from kestrel_sovereign.doctor import (
        DoctorReport,
        _postgres_unreadable,
        _PostgresProbeTimeoutError,
        _report_unexamined,
    )

    without_partial = _postgres_unreadable(
        _PostgresProbeTimeoutError("diagnostic timed out"),
        reason="diagnostic timed out",
    )
    without_report = DoctorReport()
    _report_unexamined("Test", without_partial.reason, without_partial, without_report)

    with_partial = _postgres_unreadable(
        _PostgresProbeTimeoutError(
            "diagnostic timed out; partial diagnostic: phase",
            partial_diagnostic="stderr: phase",
        ),
        reason="diagnostic timed out; partial diagnostic: phase",
    )
    with_report = DoctorReport()
    _report_unexamined("Test", with_partial.reason, with_partial, with_report)

    assert "inspect the preserved partial diagnostic" not in without_report.fail[0]
    assert "fix connectivity or adjust the doctor timeout" in without_report.fail[0]
    assert "inspect the preserved partial diagnostic" in with_report.fail[0]


def test_an_edge_the_agent_does_not_own_is_reported_as_a_ledger_problem(
    tmp_path,
    monkeypatch,
):
    """ "No edge" and "an edge I cannot use" are different findings.

    The writer deletes an *ownerless* correct edge and re-creates it, so a
    forced reanchor really does repair that one. An edge witnessed by another
    tenant is refused outright by ``add_edge``. Reporting either as a missing
    edge promises a repair, and for the second the promise is false.
    """
    stored = _seed_matching_anchor(tmp_path, monkeypatch, witness_edge=False)

    report = diagnose(tmp_path)

    assert not report.ready, f"ok={report.ok} warn={report.warn}"
    edge = [m for m in report.fail if "does not own it" in m]
    assert edge, f"fail={report.fail}"
    assert stored[:12] in edge[0]
    assert "safe-modes" in edge[0]
    # Not phrased as drift, which would send them to a plain reanchor.
    assert "anchor drift" not in edge[0]


def test_doctor_catches_a_crlf_smudged_semantic_checkout_before_boot(
    tmp_path,
    monkeypatch,
):
    """The registry mismatch that bricks agent boot must be a doctor failure.

    Redirect only *where* the audit reads; the classifier, the manifest, and
    the resource bytes are the real ones, so this fails if the diagnosis
    regresses.
    """
    import shutil
    from importlib import resources

    from kestrel_sovereign.doctor import DoctorReport, _check_semantic_registry
    from kestrel_sovereign.knowledge import registry as registry_module

    package_root = tmp_path / "kestrel_sovereign"
    semantic_root = package_root / "data" / "semantic"
    shutil.copytree(
        resources.files("kestrel_sovereign").joinpath("data", "semantic"),
        semantic_root,
    )
    audit = registry_module.audit_semantic_resources
    manifest = semantic_root / "registry.toml"
    monkeypatch.setattr(
        registry_module, "audit_semantic_resources", lambda: audit(manifest)
    )

    clean = DoctorReport()
    _check_semantic_registry(clean)
    assert clean.ready, f"fail={clean.fail}"
    assert any("all pinned resources verified" in m for m in clean.ok)

    pinned = registry_module.load_knowledge_registry(manifest).resources
    for path in {
        package_root.joinpath(*Path(resource.package_resource).parts)
        for resource in pinned
    }:
        content = path.read_bytes()
        path.write_bytes(content.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))

    report = DoctorReport()
    _check_semantic_registry(report)

    assert not report.ready, f"ok={report.ok}"
    assert len(report.fail) == 1, report.fail
    assert f"{len(pinned)} semantic resource(s) fail their pin" in report.fail[0]
    assert "line-ending mismatch, not a corrupted resource" in report.fail[0]

    # Every affected path is named, not one example: 29 pins fail together and
    # a report that shows one leaves the operator repairing a single file while
    # the fleet stays unbootable.
    for resource in pinned:
        assert resource.package_resource in report.fail[0]
    # And the remedy it carries repairs all of them at once — the whole
    # directory, executed as commands proven in test_knowledge_registry.py.
    for command in registry_module.crlf_checkout_repair_commands():
        assert f"`{command}`" in report.fail[0]


def test_doctor_reports_an_unparseable_semantic_manifest_instead_of_crashing(
    tmp_path,
    monkeypatch,
):
    """A malformed manifest must be a readiness failure, not a traceback.

    ``kestrel doctor`` and ``setup --check`` are what an operator reaches for
    when the registry is broken; dying inside the TOML decoder is the one
    outcome that leaves them with nothing.
    """
    from kestrel_sovereign.doctor import DoctorReport, _check_semantic_registry
    from kestrel_sovereign.knowledge import registry as registry_module

    manifest = tmp_path / "kestrel_sovereign" / "data" / "semantic" / "registry.toml"
    manifest.parent.mkdir(parents=True)
    manifest.write_text("version = 1\n[resource.truncated\n", encoding="utf-8")
    audit = registry_module.audit_semantic_resources
    monkeypatch.setattr(
        registry_module, "audit_semantic_resources", lambda: audit(manifest)
    )

    report = DoctorReport()
    _check_semantic_registry(report)

    assert not report.ready, f"ok={report.ok}"
    assert len(report.fail) == 1, report.fail
    assert "semantic registry is unusable" in report.fail[0]
    assert "not valid TOML" in report.fail[0]


# --- #4530: bounded PostgreSQL probes -------------------------------------


class _ServerClosedError(Exception):
    """Stand-in for asyncpg's ``InterfaceError`` on a closed connection."""


class _ProbeTransaction:
    """asyncpg's ``Transaction`` surface, recording what the worker drives.

    ``__aexit__`` after an error behaves as asyncpg's does once the server
    has closed the session: it raises a new error, which replaces the one in
    flight and its reason with it (#4530 review).
    """

    def __init__(self, connection):
        self.connection = connection

    async def start(self):
        self.connection.step("begin")

    async def commit(self):
        self.connection.step("commit")

    async def __aenter__(self):
        await self.start()
        return self

    async def __aexit__(self, exc_type, _exc, _tb):
        if exc_type is None:
            await self.commit()
            return False
        if self.connection.server_closed:
            raise _ServerClosedError(
                "cannot call Transaction.__aexit__(): the underlying "
                "connection is closed"
            )
        self.connection.calls.append(("rollback",))
        return False


class _ProbeConnection:
    """asyncpg's connection surface as the probe worker uses it.

    ``failures`` maps a step (``begin``, ``timeout``, ``identity``,
    ``query``, ``commit``) to the error that step raises.
    """

    def __init__(self, *, failures=None, server_closed=False):
        self.calls = []
        self.failures = failures or {}
        self.server_closed = server_closed

    def step(self, name, *detail):
        self.calls.append((name, *detail))
        if name in self.failures:
            raise self.failures[name]

    def transaction(self):
        return _ProbeTransaction(self)

    async def execute(self, sql):
        self.step("timeout", sql)
        return "SET"

    async def fetchval(self, sql, *params):
        self.step("identity")
        return "cluster-a"

    async def fetch(self, sql, *params):
        self.step("query")
        return [(1,)]

    async def close(self):
        self.calls.append(("close",))

    async def connect(self, _dsn):
        self.calls.append(("connect",))
        return self


def test_asyncpg_worker_sets_a_local_statement_timeout_before_any_query():
    """The server cancels the identity check and the query at the deadline."""

    from kestrel_sovereign.doctor import _postgres_fetch_rows_in_process

    connection = _ProbeConnection()

    rows = _postgres_fetch_rows_in_process(
        "postgresql://runtime/database",
        "SELECT 1",
        (),
        connect=connection.connect,
        expected_cluster_identity="cluster-a",
        statement_timeout_ms=2500,
    )

    assert rows == [[1]]
    # SET LOCAL, not set_config(): it needs no EXECUTE grant (#4530 review)
    # and, being transaction-local, nothing outlives the probe.
    assert connection.calls == [
        ("connect",),
        ("begin",),
        ("timeout", "SET LOCAL statement_timeout = 2500"),
        ("identity",),
        ("query",),
        ("commit",),
        ("close",),
    ]


@pytest.mark.parametrize(
    "value",
    [0, -1, True, False, "5000", 1.5, 5000.0, None, 3_600_001, 10**30],
)
def test_asyncpg_worker_refuses_a_malformed_statement_timeout(value):
    """The value is formatted into SQL, so only a bounded plain int passes."""

    from kestrel_sovereign._doctor_postgres_probe import (
        ProbeError,
        set_statement_timeout_sql,
    )

    with pytest.raises(ProbeError, match="statement_timeout_ms must be"):
        set_statement_timeout_sql(value)


@pytest.mark.parametrize("value", [1, 3_600_000])
def test_asyncpg_worker_accepts_a_statement_timeout_within_bounds(value):
    from kestrel_sovereign._doctor_postgres_probe import set_statement_timeout_sql

    assert set_statement_timeout_sql(value) == (
        f"SET LOCAL statement_timeout = {value}"
    )


def test_asyncpg_worker_refuses_a_malformed_timeout_before_connecting():
    from kestrel_sovereign.doctor import (
        _postgres_fetch_rows_in_process,
        _PostgresProbeError,
        _PostgresProbeStatementError,
    )

    connection = _ProbeConnection()

    with pytest.raises(_PostgresProbeError, match="statement_timeout_ms") as raised:
        _postgres_fetch_rows_in_process(
            "postgresql://runtime/database",
            "SELECT 1",
            (),
            connect=connection.connect,
            statement_timeout_ms=True,
        )

    assert not isinstance(raised.value, _PostgresProbeStatementError)
    assert connection.calls == []


def test_the_largest_doctor_timeout_is_one_the_worker_accepts(tmp_path, monkeypatch):
    """Doctor's setting is bounded by what the worker will format into SQL."""

    import subprocess

    from kestrel_sovereign import doctor
    from kestrel_sovereign._doctor_postgres_probe import set_statement_timeout_sql

    sent = []

    class _Process:
        returncode = 0

        def communicate(self, payload, timeout):
            sent.append(json.loads(payload)["statement_timeout_ms"])
            return json.dumps({"ok": True, "rows": []}), ""

    monkeypatch.setattr(subprocess, "Popen", lambda *_a, **_k: _Process())

    doctor._fetch_postgres_rows_isolated(
        "postgresql://runtime/database",
        "SELECT 1",
        postgres_env={
            "KESTREL_DOCTOR_POSTGRES_TIMEOUT_SECONDS": str(
                doctor._MAX_POSTGRES_TIMEOUT_SECONDS
            )
        },
        postgres_cwd=str(tmp_path),
    )

    assert sent == [doctor._MAX_POSTGRES_TIMEOUT_SECONDS * 1000]
    set_statement_timeout_sql(sent[0])
    with pytest.raises(doctor._DoctorPostgresConfigurationError):
        doctor._doctor_postgres_timeout_seconds(
            {
                "KESTREL_DOCTOR_POSTGRES_TIMEOUT_SECONDS": str(
                    doctor._MAX_POSTGRES_TIMEOUT_SECONDS + 1
                )
            }
        )


@pytest.mark.parametrize("step", ["begin", "timeout"])
def test_a_failed_timeout_setup_is_not_reported_as_the_query_failing(step):
    """#4530 review: a 42501 while bounding the probe is not a missing grant.

    The query never ran, so the failure must not reach the classification
    that blames EXECUTE on pg_control_system(), or that says the runtime
    cannot use the database.
    """

    from kestrel_sovereign.doctor import (
        _postgres_fetch_rows_in_process,
        _postgres_probe_failure_kind,
        _PostgresProbeSetupError,
    )

    connection = _ProbeConnection(
        failures={step: _SqlStateError("permission denied", "42501")}
    )

    with pytest.raises(_PostgresProbeSetupError) as raised:
        _postgres_fetch_rows_in_process(
            "postgresql://runtime/database",
            "SELECT 1",
            (),
            connect=connection.connect,
            expected_cluster_identity="cluster-a",
            statement_timeout_ms=2500,
        )

    assert str(raised.value) == (
        "doctor could not set its statement_timeout: permission denied"
    )
    assert raised.value.sqlstate == "42501"
    assert _postgres_probe_failure_kind(raised.value) == "diagnostic_setup"
    steps = [call[0] for call in connection.calls]
    assert "identity" not in steps and "query" not in steps
    assert steps[-1] == "close"


@pytest.mark.parametrize("step", ["identity", "query"])
def test_a_failure_after_the_timeout_is_set_is_the_querys(step):
    """Once the setup is done, a failure is the probe's own again."""

    from kestrel_sovereign.doctor import (
        _postgres_fetch_rows_in_process,
        _postgres_probe_failure_kind,
        _PostgresProbeQueryError,
    )

    connection = _ProbeConnection(
        failures={step: _SqlStateError("permission denied", "42501")}
    )

    with pytest.raises(_PostgresProbeQueryError) as raised:
        _postgres_fetch_rows_in_process(
            "postgresql://runtime/database",
            "SELECT 1",
            (),
            connect=connection.connect,
            expected_cluster_identity="cluster-a",
            statement_timeout_ms=2500,
        )

    assert str(raised.value) == "permission denied"
    assert raised.value.sqlstate == "42501"
    assert _postgres_probe_failure_kind(raised.value) == "runtime_database"


@pytest.mark.parametrize(
    ("sqlstate", "kind"),
    [
        ("42501", "diagnostic_setup"),
        (None, "diagnostic_setup"),
        ("08006", "connection"),
        ("57P01", "connection"),
    ],
)
def test_setup_failures_are_classified_by_sqlstate(sqlstate, kind):
    from kestrel_sovereign.doctor import (
        _postgres_probe_failure_kind,
        _PostgresProbeSetupError,
    )

    error = _PostgresProbeSetupError("failed", sqlstate=sqlstate)

    assert _postgres_probe_failure_kind(error) == kind


def test_a_failed_timeout_setup_leaves_governance_unverified_not_unusable():
    """The governance read never ran: readiness fails, with no access claim."""

    from kestrel_sovereign.doctor import (
        DoctorReport,
        _edge_probe_left_governance_unexamined,
        _postgres_unreadable,
        _PostgresProbeSetupError,
        _report_unexamined,
    )

    unreadable = _postgres_unreadable(
        _PostgresProbeSetupError(
            "doctor could not set its statement_timeout: permission denied",
            sqlstate="42501",
        ),
        reason="cannot read PostgreSQL",
    )
    report = DoctorReport()

    _report_unexamined("Test", unreadable.reason, unreadable, report)

    assert not report.ready
    assert not report.warn, report.warn
    assert len(report.fail) == 1, report.fail
    assert "doctor's own probe setup" in report.fail[0]
    assert "cannot use this database" not in report.fail[0]
    assert "pg_control_system" not in report.fail[0]
    assert _edge_probe_left_governance_unexamined(unreadable)


def test_a_session_the_server_closed_keeps_the_servers_reason():
    """#4530 review: the transaction wrapper must not replace why it failed.

    asyncpg's ``Transaction.__aexit__`` raises a new error on a connection
    the server closed, and its text hid the original reason.
    """

    from kestrel_sovereign.doctor import (
        _postgres_fetch_rows_in_process,
        _postgres_probe_failure_kind,
        _PostgresProbeQueryError,
    )

    reason = (
        "connection was closed in the middle of operation: terminating "
        "connection due to administrator command"
    )
    connection = _ProbeConnection(
        failures={"query": _SqlStateError(reason, "08003")},
        server_closed=True,
    )

    with pytest.raises(_PostgresProbeQueryError) as raised:
        _postgres_fetch_rows_in_process(
            "postgresql://runtime/database",
            "SELECT pg_sleep(30)",
            (),
            connect=connection.connect,
            statement_timeout_ms=2500,
        )

    assert str(raised.value) == reason
    assert raised.value.sqlstate == "08003"
    assert _postgres_probe_failure_kind(raised.value) == "connection"


@pytest.mark.parametrize(
    ("kind", "expected"),
    [
        ("query", "_PostgresProbeQueryError"),
        ("setup", "_PostgresProbeSetupError"),
        ("connection", "_PostgresProbeConnectionError"),
        ("diagnostic", "_PostgresProbeError"),
        ("unknown", "_PostgresProbeError"),
        (["query"], "_PostgresProbeError"),
        (None, "_PostgresProbeError"),
    ],
)
def test_isolated_probe_decodes_each_reported_kind(
    tmp_path, monkeypatch, kind, expected
):
    import subprocess

    from kestrel_sovereign import doctor

    response = {"ok": False, "kind": kind, "error": "failed", "sqlstate": "42501"}

    class _Process:
        returncode = 0

        def communicate(self, _payload, timeout):
            return json.dumps(response), ""

    monkeypatch.setattr(subprocess, "Popen", lambda *_a, **_k: _Process())
    expected_type = getattr(doctor, expected)

    with pytest.raises(expected_type) as raised:
        doctor._fetch_postgres_rows_isolated(
            "postgresql://runtime/database",
            "SELECT 1",
            postgres_env={},
            postgres_cwd=str(tmp_path),
        )

    assert type(raised.value) is expected_type


def test_a_cancelled_statement_is_doctors_timeout_not_a_database_fault():
    """57014 is doctor's own deadline firing: no integrity or grant claim."""

    from kestrel_sovereign.doctor import (
        _edge_probe_left_governance_unexamined,
        _postgres_probe_failure_kind,
        _postgres_unreadable,
        _PostgresProbeQueryError,
    )

    error = _PostgresProbeQueryError(
        "canceling statement due to statement timeout", sqlstate="57014"
    )

    assert _postgres_probe_failure_kind(error) == "diagnostic_timeout"
    assert _edge_probe_left_governance_unexamined(
        _postgres_unreadable(error, reason="edge read cancelled")
    )


class _ClockedProcess:
    """A worker on a wedged database: it uses its whole wait every time."""

    returncode = None

    def __init__(self, clock, waits):
        self.clock = clock
        self.waits = waits

    def communicate(self, payload=None, timeout=None):
        import subprocess

        if payload is None:
            return "", ""
        self.waits.append((timeout, json.loads(payload)["statement_timeout_ms"]))
        self.clock[0] += timeout
        raise subprocess.TimeoutExpired("probe", timeout)

    def kill(self):
        pass


def test_a_run_spends_at_most_its_postgres_budget(tmp_path, monkeypatch):
    """Probes stop starting once the run's budget is used, however many ask."""

    import subprocess

    from kestrel_sovereign import doctor

    clock = [1000.0]
    waits: list[tuple[float, int]] = []
    started = []

    def popen(*_args, **_kwargs):
        started.append(1)
        return _ClockedProcess(clock, waits)

    monkeypatch.setattr(subprocess, "Popen", popen)
    monkeypatch.setattr(doctor.time, "monotonic", lambda: clock[0])

    @doctor._bounded_postgres_time
    def thirty_probes():
        outcomes = []
        for _ in range(30):
            try:
                doctor._fetch_postgres_rows_isolated(
                    "postgresql://wedged/database",
                    "SELECT 1",
                    postgres_env={},
                    postgres_cwd=str(tmp_path),
                )
            except doctor._PostgresProbeTimeoutError as exc:
                outcomes.append(str(exc))
        return outcomes

    outcomes = thirty_probes()

    cap = doctor._PostgresBudget.cap(5)
    assert cap == 60
    assert clock[0] - 1000.0 <= cap
    assert len(started) == 6
    assert len(outcomes) == 30
    assert all("budget of 60 s" in item for item in outcomes[6:])
    # Every started probe asked the server to cancel before doctor gives up.
    assert all(statement_ms <= wait * 1000 for wait, statement_ms in waits)
    assert doctor._POSTGRES_BUDGET.get() is None


def test_the_last_probe_gets_only_what_is_left_of_the_budget(tmp_path, monkeypatch):
    import subprocess

    from kestrel_sovereign import doctor

    clock = [0.0]
    waits: list[tuple[float, int]] = []
    monkeypatch.setattr(
        subprocess, "Popen", lambda *_a, **_k: _ClockedProcess(clock, waits)
    )
    monkeypatch.setattr(doctor.time, "monotonic", lambda: clock[0])
    budget = doctor._PostgresBudget()
    budget.spent = 52.0
    token = doctor._POSTGRES_BUDGET.set(budget)
    try:
        with pytest.raises(doctor._PostgresProbeTimeoutError):
            doctor._fetch_postgres_rows_isolated(
                "postgresql://wedged/database",
                "SELECT 1",
                postgres_env={},
                postgres_cwd=str(tmp_path),
            )
    finally:
        doctor._POSTGRES_BUDGET.reset(token)

    assert waits == [(8.0, 3000)]
    assert budget.spent == 60.0


def test_diagnose_runs_under_a_postgres_budget(tmp_path, monkeypatch):
    from kestrel_sovereign import doctor

    seen = []
    monkeypatch.setattr(
        doctor,
        "_check_postgres_hold_readiness",
        lambda *_args: seen.append(doctor._POSTGRES_BUDGET.get()),
    )

    diagnose(tmp_path)

    assert len(seen) == 1
    assert isinstance(seen[0], doctor._PostgresBudget)
    assert doctor._POSTGRES_BUDGET.get() is None


def test_hold_table_reads_are_bounded(tmp_path, monkeypatch):
    """A Hold table is read with LIMIT, and one past the limit is refused."""

    from kestrel_sovereign import doctor

    monkeypatch.setattr(doctor, "_POSTGRES_HOLD_ROW_LIMIT", 2)
    latch_rows = [("agent", "a"), ("agent", "b"), ("agent", "c")]
    queried = []

    def fetch(_dsn, sql, _params=(), **_kwargs):
        queried.append(sql)
        if sql == doctor._POSTGRES_HOLD_SCHEMA_SQL:
            return [("hold_latches",)]
        if sql in (
            doctor._POSTGRES_HOLD_NAMED_SCHEMA_OBJECTS_SQL,
            doctor._POSTGRES_HOLD_UNIQUE_KEYS_SQL,
        ):
            return []
        if sql.startswith("SELECT 1 FROM hold_latches"):
            return []
        if sql.startswith(doctor._POSTGRES_HOLD_LATCHES_SQL):
            return latch_rows
        raise AssertionError(f"unexpected query: {sql}")

    monkeypatch.setattr(doctor, "_fetch_postgres_rows_isolated", fetch)

    with pytest.raises(ValueError, match="hold_latches holds more than 2 rows"):
        doctor._read_postgres_hold_primary_state(
            "postgresql://primary.example/kestrel",
            cluster_identity="primary-cluster",
            env={},
            project_dir=tmp_path,
        )
    assert f"{doctor._POSTGRES_HOLD_LATCHES_SQL} LIMIT 3" in queried

    del latch_rows[2]
    snapshot = doctor._read_postgres_hold_primary_state(
        "postgresql://primary.example/kestrel",
        cluster_identity="primary-cluster",
        env={},
        project_dir=tmp_path,
    )
    assert snapshot.latch_rows == (("agent", "a"), ("agent", "b"))


def _environment_running_this_checkout() -> dict[str, str]:
    """The test process environment, with this checkout first on PYTHONPATH.

    The probe worker is a child process started from another directory, so
    without this it imports whichever copy of the worker the interpreter has
    installed, which need not be the code under test.
    """
    environment = dict(os.environ)
    from kestrel_sovereign import doctor

    checkout = str(Path(doctor.__file__).parents[1])
    inherited = environment.get("PYTHONPATH")
    environment["PYTHONPATH"] = (
        os.pathsep.join((checkout, inherited)) if inherited else checkout
    )
    return environment


@pytest.mark.parametrize("backend", ["postgres"])
def test_a_probe_query_is_cancelled_on_the_server_at_its_deadline(
    tmp_path, backend
):
    """#4530 against real PostgreSQL: no orphaned query after the deadline."""

    import asyncio
    import time as _time

    from kestrel_sovereign import doctor
    from tests.utils.postgres_schema import postgres_test_url

    url = postgres_test_url()
    if not url:
        pytest.skip("TEST_POSTGRES_URL is required for the PostgreSQL case")
    marker = f"kestrel-4530-{os.getpid()}-{_time.monotonic_ns()}"
    environment = _environment_running_this_checkout()
    environment["KESTREL_DOCTOR_POSTGRES_TIMEOUT_SECONDS"] = "1"

    started = _time.monotonic()
    with pytest.raises(doctor._PostgresProbeQueryError) as raised:
        doctor._fetch_postgres_rows_isolated(
            url,
            f"SELECT pg_sleep(30), '{marker}'",
            postgres_env=environment,
            postgres_cwd=str(tmp_path),
        )
    elapsed = _time.monotonic() - started

    assert raised.value.sqlstate == "57014"
    assert doctor._postgres_probe_failure_kind(raised.value) == "diagnostic_timeout"
    assert elapsed < 6

    async def still_running() -> int:
        import asyncpg

        connection = await asyncpg.connect(url)
        try:
            return await connection.fetchval(
                "SELECT count(*) FROM pg_stat_activity "
                "WHERE state = 'active' AND query LIKE $1 "
                "AND pid <> pg_backend_pid()",
                f"%{marker}%",
            )
        finally:
            await connection.close()

    assert asyncio.run(still_running()) == 0


@pytest.mark.parametrize("backend", ["postgres"])
def test_a_role_without_set_config_reads_its_cluster_identity(tmp_path, backend):
    """#4530 review against real PostgreSQL: a hardened database.

    An operator may revoke EXECUTE on ``set_config()`` from PUBLIC. The
    runtime never calls it, so doctor's own statement_timeout must not need
    it either; when it did, the cluster-identity check blamed a missing
    EXECUTE grant on ``pg_control_system()`` that the role held.
    """

    import asyncio
    import uuid
    from urllib.parse import urlsplit, urlunsplit

    import asyncpg

    from kestrel_sovereign import doctor
    from tests.utils.postgres_schema import database_url, postgres_test_url

    url = postgres_test_url()
    if not url:
        pytest.skip("TEST_POSTGRES_URL is required for the PostgreSQL case")
    suffix = uuid.uuid4().hex[:12]
    database, role, password = (
        f"kestrel_4530_{suffix}",
        f"kestrel_4530_{suffix}",
        uuid.uuid4().hex,
    )
    hardened_url = database_url(url, database)
    parts = urlsplit(hardened_url)
    role_url = urlunsplit(
        parts._replace(
            netloc=f"{role}:{password}@{parts.netloc.rpartition('@')[2]}"
        )
    )

    async def provision() -> None:
        admin = await asyncpg.connect(url)
        try:
            await admin.execute(f'CREATE DATABASE "{database}"')
            await admin.execute(
                f"CREATE ROLE \"{role}\" LOGIN PASSWORD '{password}'"
            )
        finally:
            await admin.close()
        owner = await asyncpg.connect(hardened_url)
        try:
            await owner.execute(
                "REVOKE EXECUTE ON FUNCTION "
                "pg_catalog.set_config(text, text, boolean) FROM PUBLIC"
            )
            await owner.execute(
                "GRANT EXECUTE ON FUNCTION pg_catalog.pg_control_system() "
                f'TO "{role}"'
            )
        finally:
            await owner.close()

    async def set_config_is_denied() -> bool:
        connection = await asyncpg.connect(role_url)
        try:
            await connection.fetchval(
                "SELECT pg_catalog.set_config('statement_timeout', '1000', true)"
            )
        except asyncpg.InsufficientPrivilegeError:
            return True
        finally:
            await connection.close()
        return False

    async def release() -> None:
        admin = await asyncpg.connect(url)
        try:
            await admin.execute(f'DROP DATABASE IF EXISTS "{database}" WITH (FORCE)')
            await admin.execute(f'DROP ROLE IF EXISTS "{role}"')
        finally:
            await admin.close()

    asyncio.run(provision())
    try:
        # The hardening is real, or this case proves nothing.
        assert asyncio.run(set_config_is_denied())
        report = doctor.DoctorReport()

        identity = doctor._read_postgres_cluster_identity(
            role_url,
            label="primary",
            env=_environment_running_this_checkout(),
            project_dir=tmp_path,
            report=report,
        )
    finally:
        asyncio.run(release())

    assert report.fail == []
    assert isinstance(identity, str) and identity.isdigit()
