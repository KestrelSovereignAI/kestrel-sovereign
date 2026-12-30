"""Unit tests for the ``kestrel constitution reanchor`` CLI surface.

These tests mock out the async reanchor helper — they assert on the
*CLI behaviour* (argument parsing, exit codes, messaging, refusal
gates). The real governance rewrite and authorization record are exercised in
``tests/integration/test_constitution_reanchor_e2e.py``.
"""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import toml

from kestrel_sovereign.cli import build_parser, cmd_constitution
from kestrel_sovereign.setup.constitution_reanchor import (
    ConstitutionRagIndex,
    ReanchorResult,
)


@pytest.fixture
def restore_environ():
    """Restore ``os.environ`` wholesale.

    ``load_project_env`` mutates it with ``os.environ.setdefault``, which
    ``monkeypatch`` does not track — a leaked ``KESTREL_DB_BACKEND`` would
    redirect every later test's storage.
    """
    saved = dict(os.environ)
    try:
        yield
    finally:
        os.environ.clear()
        os.environ.update(saved)


@pytest.fixture(autouse=True)
def _no_ambient_backend(monkeypatch):
    monkeypatch.delenv("KESTREL_DB_BACKEND", raising=False)
    monkeypatch.delenv("KESTREL_DATABASE_URL", raising=False)
    monkeypatch.delenv("KESTREL_CONSTITUTION_SOURCE_DESCRIPTOR_PATH", raising=False)
    monkeypatch.delenv("KESTREL_SOVEREIGN_TRUST_ROOT_PATH", raising=False)


AGENT_DID = "did:pkh:eip155:1:0x0000000000000000000000000000000000002890"


@pytest.fixture
def reanchor_env(tmp_path):
    """Project tree with one multi_agent agent + a readable kestrel_prime.db.

    The anchor holds a real agent root because the reanchor path reads this
    agent's DID out of it — a directory that cannot name its tenant is refused
    on every backend, so an opaque stub would make every test a refusal test.
    """
    import sqlite3

    agent_dir = tmp_path / "agent_data" / "Test"
    agent_dir.mkdir(parents=True)
    with sqlite3.connect(str(agent_dir / "kestrel_prime.db")) as conn:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS graph_nodes "
            "(node_id TEXT PRIMARY KEY, node_type TEXT, label TEXT, properties TEXT)"
        )
        conn.execute(
            "INSERT OR REPLACE INTO graph_nodes VALUES (?, 'agent', 'Test', '{}')",
            (AGENT_DID,),
        )
        conn.commit()

    multi_agent = {
        "host": {"port": 8888, "bind": "0.0.0.0"},
        "agents": {
            "Test": {
                "data_dir": "agent_data/Test",
                "port": 8801,
                "autostart": True,
            }
        },
    }
    (tmp_path / "multi_agent.toml").write_text(toml.dumps(multi_agent))
    return tmp_path


def _parse(argv: list[str]):
    return build_parser().parse_args(argv)


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def test_reanchor_requires_agent_name():
    """argparse must reject a call with no --agent-name."""
    with pytest.raises(SystemExit):
        _parse(["constitution", "reanchor"])


def test_reanchor_parses_force_flag():
    args = _parse(["constitution", "reanchor", "--agent-name", "Test", "--force"])
    assert args.force is True
    assert args.agent_name == "Test"


def test_reanchor_force_default_false():
    args = _parse(["constitution", "reanchor", "--agent-name", "Test"])
    assert args.force is False


def test_reanchor_accepts_constitution_path_override():
    args = _parse([
        "constitution", "reanchor", "--agent-name", "Test",
        "--constitution-path", "/tmp/custom.md",
    ])
    assert args.constitution_path == "/tmp/custom.md"


def test_reanchor_parses_external_authority_paths():
    args = _parse([
        "constitution", "reanchor", "--agent-name", "Test", "--force",
        "--signed-artifact", "/secure/reanchor.signed.json",
        "--trust-root", "/secure/sovereign-root.did.json",
    ])
    assert args.signed_artifact == "/secure/reanchor.signed.json"
    assert args.trust_root == "/secure/sovereign-root.did.json"


# ---------------------------------------------------------------------------
# Refusal gates (must NOT touch the helper)
# ---------------------------------------------------------------------------

def test_reanchor_rejects_unknown_agent(reanchor_env, capsys):
    args = _parse(["constitution", "reanchor", "--agent-name", "NotInMultiAgent"])
    with patch(
        "kestrel_sovereign.cli._get_project_dir", return_value=reanchor_env,
    ), patch(
        "kestrel_sovereign.setup.constitution_reanchor.reanchor_constitution"
    ) as mock_reanchor:
        rc = cmd_constitution(args)
    assert rc == 2
    assert "not in multi_agent" in capsys.readouterr().err.lower()
    mock_reanchor.assert_not_called()


def test_reanchor_refuses_when_agent_appears_running(reanchor_env, capsys):
    """SQLite WAL locking would corrupt the DB if the agent is running.
    The CLI must refuse before invoking the helper."""
    from kestrel_sovereign.multi_agent.process_manager import ProcessManager

    # A real PID record naming a live process, rather than a patched guard.
    # The guard was patched by name here, and when the call site moved to a
    # helper that also consults the host record, the patch quietly stopped
    # applying — the test kept asserting a refusal that no longer happened.
    ProcessManager.write_pid(
        ProcessManager.agent_pid_file(reanchor_env / "agent_data" / "Test"),
        os.getpid(),
        port=8801,
    )

    args = _parse(["constitution", "reanchor", "--agent-name", "Test", "--force"])
    with patch(
        "kestrel_sovereign.cli._get_project_dir", return_value=reanchor_env,
    ), patch(
        "kestrel_sovereign.setup.constitution_reanchor.reanchor_constitution"
    ) as mock_reanchor:
        rc = cmd_constitution(args)
    assert rc == 2
    err = capsys.readouterr().err.lower()
    assert "appears to be running" in err
    assert "kestrel terminate test" in err
    mock_reanchor.assert_not_called()


# ---------------------------------------------------------------------------
# Result dispatch
# ---------------------------------------------------------------------------

def _stubbed_helper(result: ReanchorResult):
    """Build an async stub that returns the given result."""
    async def _stub(**_kwargs):
        return result

    return _stub


def test_reanchor_targets_the_database_doctor_reads(reanchor_env, monkeypatch):
    """The repair and the finding must mean the same database (#2892).

    ``kestrel doctor`` resolves the target through ``spawned_agent_env`` — the
    launcher's precedence, where the project ``.env`` outranks an export,
    because that is what a spawned agent actually gets. This command loads its
    environment through ``load_project_env``, whose ``setdefault`` is the
    opposite. Left to the ambient environment, a stale exported DSN would have
    doctor report drift in database A while the repair it prescribes rewrote
    database B: the finding survives, and a database nobody reads is modified.
    """
    from kestrel_sovereign.doctor import runtime_env

    (reanchor_env / ".env").write_text(
        "KESTREL_DB_BACKEND=postgres\n"
        "KESTREL_DATABASE_URL=postgresql://from-file/db\n"
    )
    monkeypatch.setenv("KESTREL_DATABASE_URL", "postgresql://stale-export/db")
    monkeypatch.setenv("KESTREL_DB_BACKEND", "postgres")

    args = _parse(["constitution", "reanchor", "--agent-name", "Test", "--force"])
    seen: dict = {}

    async def _capture(**kwargs):
        seen.update(kwargs)
        return ReanchorResult(
            agent_name="Test",
            db_path=reanchor_env / "agent_data" / "Test" / "kestrel_prime.db",
            canonical_path=Path("/fake/canonical.md"),
            old_hash="a" * 64,
            new_hash="a" * 64,
            backup_path=None,
            unchanged=True,
        )

    with patch("kestrel_sovereign.cli._get_project_dir", return_value=reanchor_env), \
         patch("kestrel_sovereign.cli._agent_appears_running", return_value=False), \
         patch(
             "kestrel_sovereign.setup.constitution_reanchor.reanchor_constitution",
             side_effect=_capture,
         ):
        assert cmd_constitution(args) == 0

    doctors_view = runtime_env(reanchor_env)
    assert seen["runtime_dsn"] == doctors_view["KESTREL_DATABASE_URL"]
    assert seen["runtime_backend"] == doctors_view["KESTREL_DB_BACKEND"]
    assert seen["runtime_dsn"] == "postgresql://from-file/db"


def test_reanchor_unchanged_returns_zero(reanchor_env, capsys):
    args = _parse(["constitution", "reanchor", "--agent-name", "Test", "--force"])
    result = ReanchorResult(
        agent_name="Test",
        db_path=reanchor_env / "agent_data" / "Test" / "kestrel_prime.db",
        canonical_path=Path("/fake/canonical.md"),
        old_hash="a" * 64,
        new_hash="a" * 64,
        backup_path=None,
        unchanged=True,
    )
    with patch("kestrel_sovereign.cli._get_project_dir", return_value=reanchor_env), \
         patch("kestrel_sovereign.cli._agent_appears_running", return_value=False), \
         patch(
             "kestrel_sovereign.setup.constitution_reanchor.reanchor_constitution",
             side_effect=_stubbed_helper(result),
         ):
        rc = cmd_constitution(args)
    assert rc == 0
    out = capsys.readouterr().out
    assert "already anchored" in out


@pytest.mark.parametrize("forced", [False, True])
def test_reanchor_cli_reports_missing_prior_anchor_without_traceback(reanchor_env, capsys, forced):
    argv = ["constitution", "reanchor", "--agent-name", "Test"]
    if forced:
        argv.append("--force")
    result = ReanchorResult(
        agent_name="Test", db_path=reanchor_env / "agent_data" / "Test" / "kestrel_prime.db",
        canonical_path=Path("/fake/canonical.md"), old_hash=None,
        new_hash="a" * 64, backup_path=None, drift_unforced=not forced,
        reanchored=forced,
    )
    with patch("kestrel_sovereign.cli._get_project_dir", return_value=reanchor_env), \
         patch("kestrel_sovereign.cli._agent_appears_running", return_value=False), \
         patch("kestrel_sovereign.setup.constitution_reanchor.reanchor_constitution", side_effect=_stubbed_helper(result)):
        rc = cmd_constitution(_parse(argv))
    assert rc == (0 if forced else 1)
    assert "(none)" in capsys.readouterr().out


def test_reanchor_cli_reports_same_hash_pending_custody(reanchor_env, capsys):
    result = ReanchorResult(
        agent_name="Test", db_path=reanchor_env / "agent_data" / "Test" / "kestrel_prime.db",
        canonical_path=Path("/fake/canonical.md"), old_hash="a" * 64,
        new_hash="a" * 64, backup_path=None, drift_unforced=True,
        bootstrap_custody_pending=True,
    )
    with patch("kestrel_sovereign.cli._get_project_dir", return_value=reanchor_env), \
         patch("kestrel_sovereign.cli._agent_appears_running", return_value=False), \
         patch("kestrel_sovereign.setup.constitution_reanchor.reanchor_constitution", side_effect=_stubbed_helper(result)):
        rc = cmd_constitution(_parse(["constitution", "reanchor", "--agent-name", "Test"]))
    assert rc == 1
    text = capsys.readouterr().out
    assert "custody remains pending" in text and "Sovereign-signed artifact" in text


def test_reanchor_same_hash_edge_repair_reports_removed(
    reanchor_env, capsys,
):
    """#2617 cleanup shape: unchanged anchor, stale edge repaired (#2616 flow)."""
    args = _parse(["constitution", "reanchor", "--agent-name", "Test", "--force"])
    backup_path = (
        reanchor_env / "agent_data" / "Test"
        / "kestrel_prime.db.backup-20260719-120000"
    )
    stale = "5" * 64
    result = ReanchorResult(
        agent_name="Test",
        db_path=reanchor_env / "agent_data" / "Test" / "kestrel_prime.db",
        canonical_path=Path("/fake/canonical.md"),
        old_hash="a" * 64,
        new_hash="a" * 64,
        backup_path=backup_path,
        reanchored=True,
        governance_edge_drift=True,
        stale_edge_targets=(stale,),
    )
    with patch("kestrel_sovereign.cli._get_project_dir", return_value=reanchor_env), \
         patch("kestrel_sovereign.cli._agent_appears_running", return_value=False), \
         patch(
             "kestrel_sovereign.setup.constitution_reanchor.reanchor_constitution",
             side_effect=_stubbed_helper(result),
         ):
        rc = cmd_constitution(args)
    assert rc == 0
    out = capsys.readouterr().out
    assert "governance edge repaired" in out.lower()
    assert stale[:12] in out  # which edge was removed
    assert str(backup_path) in out


def test_reanchor_stale_edge_drift_unforced_returns_one(reanchor_env, capsys):
    """Current anchor + dangling governed_by edges, no --force → drift report."""
    args = _parse(["constitution", "reanchor", "--agent-name", "Test"])
    stale = "5" * 64
    result = ReanchorResult(
        agent_name="Test",
        db_path=reanchor_env / "agent_data" / "Test" / "kestrel_prime.db",
        canonical_path=Path("/fake/canonical.md"),
        old_hash="a" * 64,
        new_hash="a" * 64,
        backup_path=None,
        drift_unforced=True,
        governance_edge_drift=True,
        stale_edge_targets=(stale,),
    )
    with patch("kestrel_sovereign.cli._get_project_dir", return_value=reanchor_env), \
         patch("kestrel_sovereign.cli._agent_appears_running", return_value=False), \
         patch(
             "kestrel_sovereign.setup.constitution_reanchor.reanchor_constitution",
             side_effect=_stubbed_helper(result),
         ):
        rc = cmd_constitution(args)
    assert rc == 1
    out = capsys.readouterr().out
    assert "governance-edge drift detected" in out.lower()
    assert stale[:12] in out
    assert "--force" in out
    assert "backup" in out.lower()


def test_reanchor_success_with_stale_edges_reports_reanchored(
    reanchor_env, capsys,
):
    """A full reanchor over a drifted edge set still reports cleanly."""
    args = _parse(["constitution", "reanchor", "--agent-name", "Test", "--force"])
    stale = "5" * 64
    result = ReanchorResult(
        agent_name="Test",
        db_path=reanchor_env / "agent_data" / "Test" / "kestrel_prime.db",
        canonical_path=Path("/fake/canonical.md"),
        old_hash="a" * 64,
        new_hash="b" * 64,
        backup_path=reanchor_env / "agent_data" / "Test" / "kestrel_prime.db.backup-x",
        reanchored=True,
        governance_edge_drift=True,
        stale_edge_targets=(stale,),
    )
    with patch("kestrel_sovereign.cli._get_project_dir", return_value=reanchor_env), \
         patch("kestrel_sovereign.cli._agent_appears_running", return_value=False), \
         patch(
             "kestrel_sovereign.setup.constitution_reanchor.reanchor_constitution",
             side_effect=_stubbed_helper(result),
         ):
        rc = cmd_constitution(args)
    assert rc == 0
    out = capsys.readouterr().out
    assert "reanchored" in out.lower()
    assert ("a" * 64)[:12] in out
    assert ("b" * 64)[:12] in out


def test_reanchor_drift_unforced_returns_one(reanchor_env, capsys):
    """Drift detected, --force absent → CLI prints diagnosis and exits 1."""
    args = _parse(["constitution", "reanchor", "--agent-name", "Test"])
    result = ReanchorResult(
        agent_name="Test",
        db_path=reanchor_env / "agent_data" / "Test" / "kestrel_prime.db",
        canonical_path=Path("/fake/canonical.md"),
        old_hash="a" * 64,
        new_hash="b" * 64,
        backup_path=None,
        drift_unforced=True,
    )
    with patch("kestrel_sovereign.cli._get_project_dir", return_value=reanchor_env), \
         patch("kestrel_sovereign.cli._agent_appears_running", return_value=False), \
         patch(
             "kestrel_sovereign.setup.constitution_reanchor.reanchor_constitution",
             side_effect=_stubbed_helper(result),
         ):
        rc = cmd_constitution(args)
    assert rc == 1
    out = capsys.readouterr().out
    assert "drift detected" in out.lower()
    assert "--force" in out  # Tells the user how to actually do it
    assert "backup" in out.lower()  # And that a backup will happen


def test_reanchor_success_prints_old_new_and_backup(reanchor_env, capsys):
    args = _parse(["constitution", "reanchor", "--agent-name", "Test", "--force"])
    backup_path = reanchor_env / "agent_data" / "Test" / "kestrel_prime.db.backup-20260504-120000"
    result = ReanchorResult(
        agent_name="Test",
        db_path=reanchor_env / "agent_data" / "Test" / "kestrel_prime.db",
        canonical_path=Path("/fake/canonical.md"),
        old_hash="aaaaaaaaaaaaaaaa" * 4,
        new_hash="bbbbbbbbbbbbbbbb" * 4,
        backup_path=backup_path,
        reanchored=True,
    )
    with patch("kestrel_sovereign.cli._get_project_dir", return_value=reanchor_env), \
         patch("kestrel_sovereign.cli._agent_appears_running", return_value=False), \
         patch(
             "kestrel_sovereign.setup.constitution_reanchor.reanchor_constitution",
             side_effect=_stubbed_helper(result),
         ):
        rc = cmd_constitution(args)
    assert rc == 0
    out = capsys.readouterr().out
    assert "reanchored" in out.lower()
    assert "aaaaaaaaaaaa" in out  # truncated old hash
    assert "bbbbbbbbbbbb" in out  # truncated new hash
    assert str(backup_path) in out  # full backup path visible


def _reanchored_with_rag(reanchor_env, rag_index) -> ReanchorResult:
    return ReanchorResult(
        agent_name="Test",
        db_path=reanchor_env / "agent_data" / "Test" / "kestrel_prime.db",
        canonical_path=Path("/fake/canonical.md"),
        old_hash="a" * 64,
        new_hash="b" * 64,
        backup_path=None,
        reanchored=True,
        rag_index=rag_index,
    )


def _run_forced(reanchor_env, result):
    args = _parse(["constitution", "reanchor", "--agent-name", "Test", "--force"])
    with patch("kestrel_sovereign.cli._get_project_dir", return_value=reanchor_env), \
         patch("kestrel_sovereign.cli._agent_appears_running", return_value=False), \
         patch(
             "kestrel_sovereign.setup.constitution_reanchor.reanchor_constitution",
             side_effect=_stubbed_helper(result),
         ):
        return cmd_constitution(args)


def test_reanchor_warns_visibly_about_chunks_stored_without_a_vector(
    reanchor_env, capsys,
):
    """#3418: a reanchor that could not embed says so, with the count and remedy.

    The governance write landed, so the exit is still 0. The only signal
    before #3418 was an INFO line the CLI does not print.
    """
    reason = (
        "47 stored without a vector (no embedding-capable provider resolves "
        "for the active configuration)"
    )
    rc = _run_forced(
        reanchor_env,
        _reanchored_with_rag(
            reanchor_env,
            ConstitutionRagIndex(
                agent_did=AGENT_DID,
                chunks=47,
                unembedded=47,
                reason=reason,
            ),
        ),
    )
    assert rc == 0
    captured = capsys.readouterr()
    assert "reanchored" in captured.out.lower()
    err = captured.err
    assert (
        "warning: 47 of 47 constitution chunks cannot be found by vector search"
        in err
    )
    assert reason in err
    assert (
        f"kestrel embeddings reindex --agent-name Test --agent-id {AGENT_DID} --yes"
        in err
    )


def test_reanchor_says_nothing_about_fully_embedded_chunks(reanchor_env, capsys):
    rc = _run_forced(
        reanchor_env,
        _reanchored_with_rag(
            reanchor_env,
            ConstitutionRagIndex(agent_did=AGENT_DID, chunks=47, unembedded=0),
        ),
    )
    assert rc == 0
    assert "vector search" not in capsys.readouterr().err


def test_reanchor_warns_about_vectors_stamped_with_the_wrong_profile(
    reanchor_env, capsys,
):
    """A vector whose profile the agent does not search counts too (#3418)."""
    reason = (
        "5 stored with a vector not stamped with the agent's profile P, which "
        "profile-filtered vector search skips"
    )
    rc = _run_forced(
        reanchor_env,
        _reanchored_with_rag(
            reanchor_env,
            ConstitutionRagIndex(
                agent_did=AGENT_DID,
                chunks=47,
                unembedded=0,
                misprofiled=5,
                reason=reason,
            ),
        ),
    )
    assert rc == 0
    err = capsys.readouterr().err
    assert (
        "warning: 5 of 47 constitution chunks cannot be found by vector search"
        in err
    )
    assert reason in err
    assert (
        f"kestrel embeddings reindex --agent-name Test --agent-id {AGENT_DID} --yes"
        in err
    )


def test_reanchor_helper_error_propagates(reanchor_env, capsys):
    args = _parse(["constitution", "reanchor", "--agent-name", "Test", "--force"])
    result = ReanchorResult(
        agent_name="Test",
        db_path=reanchor_env / "agent_data" / "Test" / "kestrel_prime.db",
        canonical_path=Path("/fake/canonical.md"),
        old_hash=None,
        new_hash=None,
        backup_path=None,
        error="Cannot read canonical constitution at /fake/canonical.md: [Errno 2]",
    )
    with patch("kestrel_sovereign.cli._get_project_dir", return_value=reanchor_env), \
         patch("kestrel_sovereign.cli._agent_appears_running", return_value=False), \
         patch(
             "kestrel_sovereign.setup.constitution_reanchor.reanchor_constitution",
             side_effect=_stubbed_helper(result),
         ):
        rc = cmd_constitution(args)
    assert rc == 1
    err = capsys.readouterr().err
    assert "Cannot read canonical constitution" in err


def test_reanchor_passes_authority_paths_to_shared_helper(reanchor_env):
    args = _parse([
        "constitution", "reanchor", "--agent-name", "Test", "--force",
        "--signed-artifact", "/secure/reanchor.signed.json",
        "--trust-root", "/secure/sovereign-root.did.json",
    ])
    result = ReanchorResult(
        agent_name="Test",
        db_path=reanchor_env / "agent_data" / "Test" / "kestrel_prime.db",
        canonical_path=Path("/fake/canonical.md"),
        old_hash="a" * 64,
        new_hash="a" * 64,
        backup_path=None,
        unchanged=True,
    )
    captured = {}

    async def _capture(**kwargs):
        captured.update(kwargs)
        return result

    with patch("kestrel_sovereign.cli._get_project_dir", return_value=reanchor_env), \
         patch("kestrel_sovereign.cli._agent_appears_running", return_value=False), \
         patch(
             "kestrel_sovereign.setup.constitution_reanchor.reanchor_constitution",
             side_effect=_capture,
         ):
        assert cmd_constitution(args) == 0

    assert captured["amendment_artifact_path"] == Path(
        "/secure/reanchor.signed.json"
    )
    assert captured["sovereign_trust_root_path"] == Path(
        "/secure/sovereign-root.did.json"
    )


# ---------------------------------------------------------------------------
# Which database (#2890)
# ---------------------------------------------------------------------------

def test_reanchor_reads_the_agent_homes_env_not_the_operators_shell(
    reanchor_env, restore_environ, capsys,
):
    """The decisive case. The agent's ``.env`` says its runtime is PostgreSQL;
    nothing is exported. Before this was fixed the CLI never read that file,
    resolved ``agent_dir / "kestrel_prime.db"``, wrote it, and reported
    success — against a database the running agent never opens.

    The DSN here points at a closed port, so "it tried PostgreSQL" is provable
    from the failure. A run that had ignored the ``.env`` would have read the
    local anchor and reported drift instead.
    """
    (reanchor_env / ".env").write_text(
        "KESTREL_DB_BACKEND=postgres\n"
        "KESTREL_DATABASE_URL=postgresql://u:p@127.0.0.1:1/none\n"
    )
    anchor = reanchor_env / "agent_data" / "Test" / "kestrel_prime.db"
    before = anchor.read_bytes()
    args = _parse([
        "constitution", "reanchor", "--agent-name", "Test", "--force",
        "--signed-artifact", "/secure/reanchor.signed.json",
    ])

    with patch("kestrel_sovereign.cli._get_project_dir", return_value=reanchor_env), \
         patch("kestrel_sovereign.cli._agent_appears_running", return_value=False):
        rc = cmd_constitution(args)

    assert rc == 1
    err = capsys.readouterr().err
    # The label's own shape, not the bare word: ``target.describe()`` renders a
    # PostgreSQL target as ``postgres:postgresql://…``, whereas a bare
    # "postgres" could just as well have come out of the tmp_path this message
    # embeds — one test rename away from asserting nothing (round 10).
    assert "postgres:postgresql://" in err
    assert "Nothing was written" in err
    assert "u:p@" not in err
    # And it did not quietly rewrite the anchor on the way past.
    assert anchor.read_bytes() == before
    assert not list(anchor.parent.glob("*.backup-*"))


def test_reanchor_env_does_not_override_an_exported_value(
    reanchor_env, restore_environ, monkeypatch,
):
    """``.env`` is a default, not an override — the same ``setdefault``
    semantics every other target-aware CLI path uses. An operator who exports
    a value deliberately keeps it."""
    (reanchor_env / ".env").write_text("KESTREL_DB_BACKEND=postgres\n")
    monkeypatch.setenv("KESTREL_DB_BACKEND", "sqlite")
    args = _parse(["constitution", "reanchor", "--agent-name", "Test"])
    result = ReanchorResult(
        agent_name="Test",
        db_path=reanchor_env / "agent_data" / "Test" / "kestrel_prime.db",
        canonical_path=Path("/fake/canonical.md"),
        old_hash="a" * 64,
        new_hash="a" * 64,
        backup_path=None,
        unchanged=True,
        target_backend="sqlite",
        target_label="sqlite:/fake/kestrel_prime.db",
    )

    with patch("kestrel_sovereign.cli._get_project_dir", return_value=reanchor_env), \
         patch("kestrel_sovereign.cli._agent_appears_running", return_value=False), \
         patch(
             "kestrel_sovereign.setup.constitution_reanchor.reanchor_constitution",
             side_effect=_stubbed_helper(result),
         ):
        assert cmd_constitution(args) == 0

    assert os.environ["KESTREL_DB_BACKEND"] == "sqlite"


def test_reanchor_output_names_the_database_it_wrote(reanchor_env, capsys):
    result = ReanchorResult(
        agent_name="Test",
        db_path=reanchor_env / "agent_data" / "Test" / "kestrel_prime.db",
        canonical_path=Path("/fake/canonical.md"),
        old_hash="a" * 64,
        new_hash="b" * 64,
        backup_path=None,
        reanchored=True,
        target_backend="postgres",
        target_label="postgresql://db.internal:5432/kestrel",
        backup_unavailable_reason="no file-level backup: governance lives in PostgreSQL",
    )
    args = _parse(["constitution", "reanchor", "--agent-name", "Test", "--force"])

    with patch("kestrel_sovereign.cli._get_project_dir", return_value=reanchor_env), \
         patch("kestrel_sovereign.cli._agent_appears_running", return_value=False), \
         patch(
             "kestrel_sovereign.setup.constitution_reanchor.reanchor_constitution",
             side_effect=_stubbed_helper(result),
         ):
        assert cmd_constitution(args) == 0

    out = capsys.readouterr().out
    assert "postgresql://db.internal:5432/kestrel" in out
    assert "no file-level backup" in out
    # The stale claim: a backup file named after the local anchor.
    assert "kestrel_prime.db.backup-" not in out


def test_unforced_drift_on_postgres_does_not_promise_a_file_backup(
    reanchor_env, capsys,
):
    result = ReanchorResult(
        agent_name="Test",
        db_path=reanchor_env / "agent_data" / "Test" / "kestrel_prime.db",
        canonical_path=Path("/fake/canonical.md"),
        old_hash="a" * 64,
        new_hash="b" * 64,
        backup_path=None,
        drift_unforced=True,
        target_backend="postgres",
        target_label="postgresql://db.internal:5432/kestrel",
    )
    args = _parse(["constitution", "reanchor", "--agent-name", "Test"])

    with patch("kestrel_sovereign.cli._get_project_dir", return_value=reanchor_env), \
         patch("kestrel_sovereign.cli._agent_appears_running", return_value=False), \
         patch(
             "kestrel_sovereign.setup.constitution_reanchor.reanchor_constitution",
             side_effect=_stubbed_helper(result),
         ):
        assert cmd_constitution(args) == 1

    out = capsys.readouterr().out
    assert "backed up to" not in out
    assert "Snapshot that database first" in out


def test_anchor_overlay_reads_the_agent_homes_env_too(
    reanchor_env, restore_environ, capsys,
):
    """``anchor-overlay`` shares the target rule, so it must share the env
    load. The overlay hash authorizes DANGEROUS Amendment IX grants; writing
    it to the local file on a PostgreSQL host leaves every grant denied while
    reporting success."""
    (reanchor_env / ".env").write_text(
        "KESTREL_DB_BACKEND=postgres\n"
        "KESTREL_DATABASE_URL=postgresql://u:p@127.0.0.1:1/none\n"
    )
    agent_dir = reanchor_env / "agent_data" / "Test"
    (agent_dir / "CONSTITUTION.md").write_bytes(b"# Overlay\n")
    before = (agent_dir / "kestrel_prime.db").read_bytes()
    args = _parse(["constitution", "anchor-overlay", "--agent-name", "Test"])

    with patch("kestrel_sovereign.cli._get_project_dir", return_value=reanchor_env), \
         patch("kestrel_sovereign.cli._agent_appears_running", return_value=False):
        rc = cmd_constitution(args)

    assert rc == 1
    err = capsys.readouterr().err
    # The label's own shape, not the bare word: ``target.describe()`` renders a
    # PostgreSQL target as ``postgres:postgresql://…``, whereas a bare
    # "postgres" could just as well have come out of the tmp_path this message
    # embeds — one test rename away from asserting nothing (round 10).
    assert "postgres:postgresql://" in err
    assert "Nothing was written" in err
    assert "u:p@" not in err
    assert (agent_dir / "kestrel_prime.db").read_bytes() == before


# ---------------------------------------------------------------------------
# Subcommand dispatch
# ---------------------------------------------------------------------------

def test_constitution_with_no_subcommand_prints_usage(reanchor_env, capsys):
    args = _parse(["constitution"])
    with patch("kestrel_sovereign.cli._get_project_dir", return_value=reanchor_env):
        rc = cmd_constitution(args)
    assert rc == 1
    assert "Usage" in capsys.readouterr().out


def test_reanchor_refuses_a_data_key_that_will_not_open_the_target(
    reanchor_env, monkeypatch, capsys,
):
    """The database and the key that opens it must come from one place.

    The target is resolved with the launcher's precedence (file wins) while
    ``load_project_env`` leaves an exported ``KESTREL_DATA_KEY`` authoritative.
    A shell still holding another home's credentials would therefore encrypt
    the new constitution and its artifact into database A under key B — and the
    agent, opening A with A's key, fails decryption at its next integrity
    audit. That is not a visible wrong answer; it is a governance record nobody
    can read again.
    """
    # The test settings file ``tests/conftest.py`` loads may carry a
    # ``KESTREL_DATA_KEY_TEST``, and a per-agent key legitimately outranks the
    # fleet one — so this test, which is about the fleet key, has to clear it.
    # Ambient environment leaking into a test is what #2896 was.
    monkeypatch.delenv("KESTREL_DATA_KEY_TEST", raising=False)
    (reanchor_env / ".env").write_text("KESTREL_DATA_KEY=the-projects-key\n")
    monkeypatch.setenv("KESTREL_DATA_KEY", "a-stale-exported-key")

    args = _parse(["constitution", "reanchor", "--agent-name", "Test", "--force"])
    called = False

    async def _must_not_run(**_kwargs):
        nonlocal called
        called = True

    with patch("kestrel_sovereign.cli._get_project_dir", return_value=reanchor_env), \
         patch("kestrel_sovereign.cli._agent_appears_running", return_value=False), \
         patch(
             "kestrel_sovereign.setup.constitution_reanchor.reanchor_constitution",
             side_effect=_must_not_run,
         ):
        rc = cmd_constitution(args)

    assert rc == 2
    assert not called, "refused runs must not reach the writer"
    err = capsys.readouterr().err
    assert "KESTREL_DATA_KEY" in err
    assert "cannot decrypt" in err
    # It refuses rather than choosing: the conflict is the operator's to settle.
    assert "Unset" in err


def test_reanchor_proceeds_when_the_keys_agree(reanchor_env, monkeypatch):
    """An exported key identical to the file's is not a conflict."""
    monkeypatch.delenv("KESTREL_DATA_KEY_TEST", raising=False)
    (reanchor_env / ".env").write_text("KESTREL_DATA_KEY=the-projects-key\n")
    monkeypatch.setenv("KESTREL_DATA_KEY", "the-projects-key")

    args = _parse(["constitution", "reanchor", "--agent-name", "Test", "--force"])
    reached = False

    async def _capture(**_kwargs):
        nonlocal reached
        reached = True
        return ReanchorResult(
            agent_name="Test",
            db_path=reanchor_env / "agent_data" / "Test" / "kestrel_prime.db",
            canonical_path=Path("/fake/canonical.md"),
            old_hash="a" * 64,
            new_hash="a" * 64,
            backup_path=None,
            unchanged=True,
        )

    with patch("kestrel_sovereign.cli._get_project_dir", return_value=reanchor_env), \
         patch("kestrel_sovereign.cli._agent_appears_running", return_value=False), \
         patch(
             "kestrel_sovereign.setup.constitution_reanchor.reanchor_constitution",
             side_effect=_capture,
         ):
        assert cmd_constitution(args) == 0

    assert reached


def test_reanchor_refuses_a_blank_project_key_against_an_exported_one(
    reanchor_env, monkeypatch, capsys,
):
    """Empty is an answer, not an absence.

    A project ``.env`` that sets ``KESTREL_DATA_KEY=`` explicitly gives the
    spawned agent an empty key. Requiring both sides to be truthy let the
    exported key survive here, so the reanchor would encrypt blobs the agent
    cannot read — the same lesson the DSN resolution learned, in a place it had
    not been carried to.
    """
    monkeypatch.delenv("KESTREL_DATA_KEY_TEST", raising=False)
    (reanchor_env / ".env").write_text("KESTREL_DATA_KEY=\n")
    monkeypatch.setenv("KESTREL_DATA_KEY", "a-stale-exported-key")

    args = _parse(["constitution", "reanchor", "--agent-name", "Test", "--force"])
    with patch("kestrel_sovereign.cli._get_project_dir", return_value=reanchor_env), \
         patch("kestrel_sovereign.cli._agent_appears_running", return_value=False):
        rc = cmd_constitution(args)

    assert rc == 2
    assert "KESTREL_DATA_KEY" in capsys.readouterr().err


def test_a_key_only_in_the_environment_is_not_a_conflict(
    reanchor_env, monkeypatch, restore_environ,
):
    """The file saying nothing means the export reaches the agent too.

    ``spawned_agent_env`` starts from ``os.environ``, so with no key in the
    file the agent gets the exported one — the same key this command uses.
    Refusing there would block a legitimate setup.
    """
    monkeypatch.delenv("KESTREL_DATA_KEY_TEST", raising=False)
    (reanchor_env / ".env").write_text("OPENAI_API_KEY=sk-x\n")
    monkeypatch.setenv("KESTREL_DATA_KEY", "the-only-key")

    args = _parse(["constitution", "reanchor", "--agent-name", "Test", "--force"])
    reached = False

    async def _capture(**_kwargs):
        nonlocal reached
        reached = True
        return ReanchorResult(
            agent_name="Test",
            db_path=reanchor_env / "agent_data" / "Test" / "kestrel_prime.db",
            canonical_path=Path("/fake/canonical.md"),
            old_hash="a" * 64, new_hash="a" * 64,
            backup_path=None, unchanged=True,
        )

    with patch("kestrel_sovereign.cli._get_project_dir", return_value=reanchor_env), \
         patch("kestrel_sovereign.cli._agent_appears_running", return_value=False), \
         patch(
             "kestrel_sovereign.setup.constitution_reanchor.reanchor_constitution",
             side_effect=_capture,
         ):
        assert cmd_constitution(args) == 0

    assert reached


def test_a_per_agent_key_outranks_a_mismatched_fleet_key(
    reanchor_env, monkeypatch,
):
    """``KESTREL_DATA_KEY_<NAME>`` is what the agent is actually started with.

    ``ProcessManager.start_agent`` applies it over the fleet-wide key *after*
    building the environment, so comparing the fleet key would refuse a
    perfectly good per-agent setup — and, in the mirror case, wave through a
    mismatch that matters.
    """
    monkeypatch.setenv("KESTREL_DATA_KEY_TEST", "the-agents-own-key")
    monkeypatch.setenv("KESTREL_DATA_KEY", "some-other-fleet-key")
    (reanchor_env / ".env").write_text(
        "KESTREL_DATA_KEY=a-different-fleet-key\n"
        "KESTREL_DATA_KEY_TEST=the-agents-own-key\n"
    )

    args = _parse(["constitution", "reanchor", "--agent-name", "Test", "--force"])
    reached = False

    async def _capture(**_kwargs):
        nonlocal reached
        reached = True
        return ReanchorResult(
            agent_name="Test",
            db_path=reanchor_env / "agent_data" / "Test" / "kestrel_prime.db",
            canonical_path=Path("/fake/canonical.md"),
            old_hash="a" * 64, new_hash="a" * 64,
            backup_path=None, unchanged=True,
        )

    with patch("kestrel_sovereign.cli._get_project_dir", return_value=reanchor_env), \
         patch("kestrel_sovereign.cli._agent_appears_running", return_value=False), \
         patch(
             "kestrel_sovereign.setup.constitution_reanchor.reanchor_constitution",
             side_effect=_capture,
         ):
        assert cmd_constitution(args) == 0, "a matching per-agent key is not a conflict"

    assert reached


def test_a_mismatched_per_agent_key_is_still_refused(
    reanchor_env, monkeypatch, capsys,
):
    """And the override does not become a way to smuggle a wrong key past."""
    monkeypatch.setenv("KESTREL_DATA_KEY_TEST", "a-stale-per-agent-key")
    (reanchor_env / ".env").write_text(
        "KESTREL_DATA_KEY_TEST=the-agents-real-key\n"
    )

    args = _parse(["constitution", "reanchor", "--agent-name", "Test", "--force"])
    with patch("kestrel_sovereign.cli._get_project_dir", return_value=reanchor_env), \
         patch("kestrel_sovereign.cli._agent_appears_running", return_value=False):
        assert cmd_constitution(args) == 2

    assert "KESTREL_DATA_KEY" in capsys.readouterr().err


def test_anchor_overlay_targets_the_database_doctor_reads(
    reanchor_env, monkeypatch,
):
    """The third tool has to name the same database as the other two (#2892).

    ``kestrel doctor`` resolves through the launcher, where the project ``.env``
    outranks an export. With a stale DSN exported, an overlay repair left to
    the ambient environment would write SQLite and report success while doctor
    reported the problem in PostgreSQL — a finding and its prescribed remedy
    naming different databases, which is this issue's whole subject.
    """
    from kestrel_sovereign.doctor import runtime_env

    (reanchor_env / ".env").write_text(
        "KESTREL_DB_BACKEND=postgres\n"
        "KESTREL_DATABASE_URL=postgresql://from-file/db\n"
    )
    monkeypatch.setenv("KESTREL_DATABASE_URL", "postgresql://stale-export/db")
    monkeypatch.setenv("KESTREL_DB_BACKEND", "postgres")
    agent_dir = reanchor_env / "agent_data" / "Test"
    (agent_dir / "CONSTITUTION.md").write_bytes(b"# Overlay\n")

    args = _parse(["constitution", "anchor-overlay", "--agent-name", "Test"])
    seen: dict = {}

    async def _capture(**kwargs):
        seen.update(kwargs)
        from kestrel_sovereign.setup.overlay_anchor import OverlayAnchorResult

        return OverlayAnchorResult(agent_name="Test", unchanged=True, new_hash="a" * 64)

    with patch("kestrel_sovereign.cli._get_project_dir", return_value=reanchor_env), \
         patch("kestrel_sovereign.cli._agent_appears_running", return_value=False), \
         patch(
             "kestrel_sovereign.setup.overlay_anchor.anchor_overlay",
             side_effect=_capture,
         ):
        assert cmd_constitution(args) == 0

    doctors_view = runtime_env(reanchor_env)
    assert seen["runtime_dsn"] == doctors_view["KESTREL_DATABASE_URL"]
    assert seen["runtime_backend"] == doctors_view["KESTREL_DB_BACKEND"]
    assert seen["runtime_dsn"] == "postgresql://from-file/db"


def test_the_guard_sees_an_agent_served_by_the_in_process_host(tmp_path, monkeypatch):
    """In default mode only ``logs/.host.pid`` exists — no per-agent file.

    Every agent runs inside that one host, so a per-agent check finds nothing
    and reports the agent stopped while the host is serving its SQLite. That
    is the #2920 guard failure, measured on a live host: four agents up 22h
    under one shared PID, all four reported "not running".
    """
    import os

    from kestrel_sovereign.cli import _agent_holder
    from kestrel_sovereign.multi_agent.process_manager import ProcessManager

    agent_dir = tmp_path / "agent_data" / "Claw"
    agent_dir.mkdir(parents=True)
    cfg = SimpleNamespace(data_dir=Path("agent_data/Claw"))

    # Nothing is holding it yet.
    assert _agent_holder(tmp_path, "Claw", cfg) is None

    # The in-process host starts: one PID file, no per-agent file.
    host_pid = tmp_path / "logs" / ".host.pid"
    ProcessManager.write_pid(host_pid, os.getpid(), port=8888)
    assert not (agent_dir / "agent.pid").exists()

    holder = _agent_holder(tmp_path, "Claw", cfg)
    assert holder.command == "kestrel terminate", (
        "the guard must see the shared host, and must prescribe a command "
        "that can actually terminate it — `kestrel terminate Claw` cannot terminate an "
        "agent with no process of its own, so every retry would refuse again"
    )


def test_the_guard_prescribes_the_per_agent_stop_in_subprocess_mode(tmp_path):
    """With its own process, the agent-scoped stop is the one that works."""
    import os

    from kestrel_sovereign.cli import _agent_holder
    from kestrel_sovereign.multi_agent.process_manager import ProcessManager

    agent_dir = tmp_path / "agent_data" / "Claw"
    agent_dir.mkdir(parents=True)
    cfg = SimpleNamespace(data_dir=Path("agent_data/Claw"))

    ProcessManager.write_pid(
        ProcessManager.agent_pid_file(agent_dir), os.getpid(), port=8801
    )
    assert _agent_holder(tmp_path, "Claw", cfg).command == "kestrel terminate Claw"


def _capture_reanchor_kwargs(reanchor_env, argv):
    args = _parse(argv)
    result = ReanchorResult(
        agent_name="Test",
        db_path=reanchor_env / "agent_data" / "Test" / "kestrel_prime.db",
        canonical_path=Path("/fake/canonical.md"),
        old_hash="a" * 64,
        new_hash="a" * 64,
        backup_path=None,
        unchanged=True,
    )
    captured = {}

    async def _capture(**kwargs):
        captured.update(kwargs)
        return result

    with patch("kestrel_sovereign.cli._get_project_dir", return_value=reanchor_env), \
         patch("kestrel_sovereign.cli._agent_appears_running", return_value=False), \
         patch(
             "kestrel_sovereign.setup.constitution_reanchor.reanchor_constitution",
             side_effect=_capture,
         ):
        assert cmd_constitution(args) == 0
    return captured


def test_reanchor_without_a_path_lets_the_governing_source_decide(reanchor_env):
    """No --constitution-path: the helper resolves the governing source
    (packaged, or a verified descriptor's) instead of being handed the package
    path, which would refuse every descriptor-governed agent (#2553)."""
    captured = _capture_reanchor_kwargs(
        reanchor_env, ["constitution", "reanchor", "--agent-name", "Test"]
    )
    assert captured["canonical_path"] is None
    assert captured["source_descriptor_path"] is None


def _configure_agent_descriptor(reanchor_env, descriptor) -> None:
    config_path = reanchor_env / "multi_agent.toml"
    config = toml.loads(config_path.read_text())
    config["agents"]["Test"]["constitution_source_descriptor"] = str(descriptor)
    config_path.write_text(toml.dumps(config))


def _refused_without_writing(reanchor_env, argv, capsys) -> str:
    called = False

    async def _must_not_run(**_kwargs):
        nonlocal called
        called = True

    with patch("kestrel_sovereign.cli._get_project_dir", return_value=reanchor_env), \
         patch("kestrel_sovereign.cli._agent_appears_running", return_value=False), \
         patch(
             "kestrel_sovereign.setup.constitution_reanchor.reanchor_constitution",
             side_effect=_must_not_run,
         ):
        rc = cmd_constitution(_parse(argv))

    assert rc == 2
    assert not called, "refused runs must not reach the writer"
    return capsys.readouterr().err


def test_the_source_descriptor_flag_confirms_the_agents_selection(reanchor_env):
    """--source-descriptor may confirm the agent's own descriptor; the writer
    is handed the agent's configuration, not the flag."""
    descriptor = reanchor_env / "secure" / "source.signed.json"
    descriptor.parent.mkdir()
    descriptor.write_text("{}")
    _configure_agent_descriptor(reanchor_env, descriptor)

    captured = _capture_reanchor_kwargs(
        reanchor_env,
        [
            "constitution", "reanchor", "--agent-name", "Test",
            "--source-descriptor", str(descriptor),
        ],
    )
    assert captured["source_descriptor_path"] == descriptor


def test_a_source_descriptor_the_agent_does_not_use_is_refused(
    reanchor_env, capsys
):
    """Anchoring a descriptor's source the agent will not audit against would
    Safe-Mode it at its next boot (#2553 review)."""
    err = _refused_without_writing(
        reanchor_env,
        [
            "constitution", "reanchor", "--agent-name", "Test", "--force",
            "--source-descriptor", "/secure/source.signed.json",
        ],
        capsys,
    )
    assert "is not the descriptor 'Test' audits against" in err
    assert "packaged constitution governs" in err


def test_a_source_descriptor_other_than_the_configured_one_is_refused(
    reanchor_env, capsys
):
    secure = reanchor_env / "secure"
    secure.mkdir()
    configured = secure / "configured.signed.json"
    other = secure / "other.signed.json"
    configured.write_text("{}")
    other.write_text("{}")
    _configure_agent_descriptor(reanchor_env, configured)

    err = _refused_without_writing(
        reanchor_env,
        [
            "constitution", "reanchor", "--agent-name", "Test", "--force",
            "--source-descriptor", str(other),
        ],
        capsys,
    )
    assert str(configured) in err


@pytest.mark.parametrize(
    "variable",
    [
        "KESTREL_CONSTITUTION_SOURCE_DESCRIPTOR_PATH",
        "KESTREL_SOVEREIGN_TRUST_ROOT_PATH",
    ],
)
def test_an_exported_governing_source_setting_the_agent_does_not_get_is_refused(
    reanchor_env, restore_environ, capsys, variable, monkeypatch
):
    """The shell exports A, the project .env says B. The agent and doctor
    resolve B; reanchoring with A would anchor bytes the agent then rejects.
    It refuses rather than choosing, as for the data key (#2553 review)."""
    (reanchor_env / ".env").write_text(f"{variable}=/secure/from-the-file.json\n")
    monkeypatch.setenv(variable, "/secure/from-the-shell.json")

    err = _refused_without_writing(
        reanchor_env,
        ["constitution", "reanchor", "--agent-name", "Test", "--force"],
        capsys,
    )
    assert variable in err
    assert "/secure/from-the-shell.json" in err
    assert "/secure/from-the-file.json" in err


def test_a_blank_project_descriptor_against_an_exported_one_is_refused(
    reanchor_env, restore_environ, capsys, monkeypatch
):
    """Blank in the file is an answer: the agent then has no descriptor."""
    (reanchor_env / ".env").write_text(
        "KESTREL_CONSTITUTION_SOURCE_DESCRIPTOR_PATH=\n"
    )
    monkeypatch.setenv("KESTREL_CONSTITUTION_SOURCE_DESCRIPTOR_PATH", "/secure/a.json")

    err = _refused_without_writing(
        reanchor_env,
        ["constitution", "reanchor", "--agent-name", "Test", "--force"],
        capsys,
    )
    assert "unset" in err


def test_reanchor_resolves_the_source_from_the_agents_launch_environment(
    reanchor_env, restore_environ
):
    """The writer reads the descriptor and trust root from the environment the
    agent is launched with, the one doctor reads too."""
    (reanchor_env / ".env").write_text(
        "KESTREL_CONSTITUTION_SOURCE_DESCRIPTOR_PATH=/secure/file.json\n"
        "KESTREL_SOVEREIGN_TRUST_ROOT_PATH=/secure/root.json\n"
    )

    captured = _capture_reanchor_kwargs(
        reanchor_env, ["constitution", "reanchor", "--agent-name", "Test"]
    )

    environ = captured["environ"]
    assert environ["KESTREL_CONSTITUTION_SOURCE_DESCRIPTOR_PATH"] == "/secure/file.json"
    assert environ["KESTREL_SOVEREIGN_TRUST_ROOT_PATH"] == "/secure/root.json"


def test_a_trust_root_flag_the_agent_cannot_use_is_refused(
    reanchor_env, capsys
):
    """--trust-root would verify a descriptor the agent itself has no trust
    root to verify; whatever is anchored, the agent Safe-Modes."""
    _configure_agent_descriptor(reanchor_env, "/secure/source.signed.json")

    err = _refused_without_writing(
        reanchor_env,
        [
            "constitution", "reanchor", "--agent-name", "Test", "--force",
            "--trust-root", "/secure/sovereign-root.did.json",
        ],
        capsys,
    )
    assert "KESTREL_SOVEREIGN_TRUST_ROOT_PATH" in err
    assert "Safe Mode" in err


def test_a_trust_root_flag_without_a_descriptor_is_only_for_the_artifact(
    reanchor_env,
):
    """No descriptor: the flag verifies the reanchor artifact (#2499) only."""
    captured = _capture_reanchor_kwargs(
        reanchor_env,
        [
            "constitution", "reanchor", "--agent-name", "Test",
            "--trust-root", "/secure/sovereign-root.did.json",
        ],
    )
    assert captured["sovereign_trust_root_path"] == Path(
        "/secure/sovereign-root.did.json"
    )


def test_reanchor_defaults_to_the_agents_configured_descriptor(reanchor_env):
    """The per-agent multi_agent.toml descriptor is what the running agent
    audits against, so the offline writer must use the same one."""
    config_path = reanchor_env / "multi_agent.toml"
    config = toml.loads(config_path.read_text())
    config["agents"]["Test"]["constitution_source_descriptor"] = (
        "/secure/test-source.signed.json"
    )
    config_path.write_text(toml.dumps(config))

    captured = _capture_reanchor_kwargs(
        reanchor_env, ["constitution", "reanchor", "--agent-name", "Test"]
    )
    assert captured["source_descriptor_path"] == Path(
        "/secure/test-source.signed.json"
    )


# ---------------------------------------------------------------------------
# Where the backup goes (#3785)
# ---------------------------------------------------------------------------

def test_reanchor_backs_up_under_the_projects_backup_root(reanchor_env, capsys):
    """Copies no longer pile up beside the agent database: the CLI hands the
    helper the project's backup root, and names it before any write."""
    args = _parse(["constitution", "reanchor", "--agent-name", "Test"])
    result = ReanchorResult(
        agent_name="Test",
        db_path=reanchor_env / "agent_data" / "Test" / "kestrel_prime.db",
        canonical_path=Path("/fake/canonical.md"),
        old_hash="a" * 64,
        new_hash="b" * 64,
        backup_path=None,
        drift_unforced=True,
    )
    seen: dict = {}

    async def _capture(**kwargs):
        seen.update(kwargs)
        return result

    with patch("kestrel_sovereign.cli._get_project_dir", return_value=reanchor_env), \
         patch("kestrel_sovereign.cli._agent_appears_running", return_value=False), \
         patch(
             "kestrel_sovereign.setup.constitution_reanchor.reanchor_constitution",
             side_effect=_capture,
         ):
        assert cmd_constitution(args) == 1

    assert seen["backup_root"] == reanchor_env / "backups"
    out = capsys.readouterr().out
    assert f"backed up under {reanchor_env / 'backups'}" in out
    assert "-reanchor/Test/kestrel_prime.db.backup-<timestamp>" in out


def test_reanchor_reads_the_backup_root_from_the_agent_homes_env(
    reanchor_env, restore_environ,
):
    (reanchor_env / ".env").write_text("KESTREL_BACKUP_DIR=offsite/kestrel\n")

    captured = _capture_reanchor_kwargs(
        reanchor_env, ["constitution", "reanchor", "--agent-name", "Test"]
    )

    assert captured["backup_root"] == reanchor_env / "offsite" / "kestrel"


def test_reanchor_refuses_a_blank_backup_root(reanchor_env, restore_environ, capsys):
    (reanchor_env / ".env").write_text("KESTREL_BACKUP_DIR=\n")
    args = _parse(["constitution", "reanchor", "--agent-name", "Test", "--force"])

    async def _must_not_run(**_kwargs):
        raise AssertionError("nothing is read or written with a blank backup root")

    with patch("kestrel_sovereign.cli._get_project_dir", return_value=reanchor_env), \
         patch("kestrel_sovereign.cli._agent_appears_running", return_value=False), \
         patch(
             "kestrel_sovereign.setup.constitution_reanchor.reanchor_constitution",
             side_effect=_must_not_run,
         ):
        assert cmd_constitution(args) == 2

    assert "KESTREL_BACKUP_DIR is set but empty" in capsys.readouterr().err
