"""Unit tests for the agent step.

These mock out :func:`create_kestrel_identity_async` since real inception
takes ~1s of crypto + DB writes; we only care that the step orchestrates
the call correctly and that multi_agent registration is right.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest
import toml

from kestrel_sovereign.multi_agent.config import (
    DEFAULT_AGENT_START_PORT,
    MULTI_AGENT_CONFIG_FILENAME,
    HostConfig,
    LocalAgentConfig,
    MultiAgentConfig,
)
from kestrel_sovereign.setup.context import Flow, SetupContext
from kestrel_sovereign.setup.prompts import StubPrompter
from kestrel_sovereign.setup.steps import agent


class _FakeCreds:
    def __init__(self, did: str, db_path: str):
        self.agent_did = did
        self.db_path = db_path


def _make_ctx(tmp_path: Path, flow: Flow, *, answers=None) -> SetupContext:
    return SetupContext(
        project_dir=tmp_path,
        agent_data_root=tmp_path / "agent_data",
        flow=flow,
        prompter=StubPrompter(answers=list(answers or [])),
    )


def _fake_inception_factory(did: str = "did:pkh:eip155:1:0xFakeFAKEfake"):
    """Build an async mock that creates a stub kestrel_prime.db and returns creds."""

    async def _inception(*, output_dir: str, agent_name: str, **_kwargs):
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        db = out / "kestrel_prime.db"
        db.write_bytes(b"")
        return _FakeCreds(did=did, db_path=str(db))

    return _inception


def test_agent_quickstart_creates_kestrel_when_multi_agent_empty(tmp_path):
    ctx = _make_ctx(tmp_path, Flow.QUICKSTART)
    with patch(
        "kestrel_sovereign.inception_service.create_kestrel_identity_async",
        side_effect=_fake_inception_factory(),
    ):
        agent.run(ctx)

    multi_agent = MultiAgentConfig.load(tmp_path / MULTI_AGENT_CONFIG_FILENAME)
    assert "Kestrel" in multi_agent.get_local_agents()
    cfg = multi_agent.get_local_agents()["Kestrel"]
    assert cfg.port == DEFAULT_AGENT_START_PORT
    assert cfg.autostart is True


def test_agent_quickstart_skips_when_multi_agent_has_agent(tmp_path):
    multi_agent = MultiAgentConfig(
        host=HostConfig(),
        agents={
            "Existing": LocalAgentConfig(
                data_dir=Path("agent_data/existing"), port=8801, autostart=True
            )
        },
    )
    multi_agent.save(tmp_path / MULTI_AGENT_CONFIG_FILENAME)
    ctx = _make_ctx(tmp_path, Flow.QUICKSTART)

    with patch(
        "kestrel_sovereign.inception_service.create_kestrel_identity_async"
    ) as mock_inc:
        agent.run(ctx)
        mock_inc.assert_not_called()

    # Agent map unchanged.
    multi_agent_after = MultiAgentConfig.load(tmp_path / MULTI_AGENT_CONFIG_FILENAME)
    assert list(multi_agent_after.get_local_agents()) == ["Existing"]


def test_agent_interactive_with_existing_can_decline_more(tmp_path):
    multi_agent = MultiAgentConfig(
        host=HostConfig(),
        agents={
            "First": LocalAgentConfig(
                data_dir=Path("agent_data/first"), port=8801, autostart=True
            )
        },
    )
    multi_agent.save(tmp_path / MULTI_AGENT_CONFIG_FILENAME)
    # Only one bool answer needed: "Add another?" → False
    ctx = _make_ctx(tmp_path, Flow.INTERACTIVE, answers=[False])

    with patch(
        "kestrel_sovereign.inception_service.create_kestrel_identity_async"
    ) as mock_inc:
        agent.run(ctx)
        mock_inc.assert_not_called()


def test_agent_interactive_creates_with_custom_name(tmp_path):
    answers = [
        False,  # Don't keep existing? (no existing, this answer ignored — but OK to omit)
    ]
    # No existing multi_agent → goes straight to name prompt
    ctx = _make_ctx(
        tmp_path, Flow.INTERACTIVE, answers=["Falcon", True]
    )  # name="Falcon", autostart=True
    with patch(
        "kestrel_sovereign.inception_service.create_kestrel_identity_async",
        side_effect=_fake_inception_factory("did:pkh:eip155:1:0xFalcon"),
    ):
        agent.run(ctx)

    multi_agent = MultiAgentConfig.load(tmp_path / MULTI_AGENT_CONFIG_FILENAME)
    assert "Falcon" in multi_agent.get_local_agents()


def test_agent_does_not_re_incept_existing_db(tmp_path):
    """If kestrel_prime.db already exists for that name, skip inception."""
    agent_dir = tmp_path / "agent_data" / "Kestrel"
    agent_dir.mkdir(parents=True)
    (agent_dir / "kestrel_prime.db").write_bytes(b"placeholder")

    ctx = _make_ctx(tmp_path, Flow.QUICKSTART)
    with patch(
        "kestrel_sovereign.inception_service.create_kestrel_identity_async"
    ) as mock_inc:
        agent.run(ctx)
        mock_inc.assert_not_called()

    multi_agent = MultiAgentConfig.load(tmp_path / MULTI_AGENT_CONFIG_FILENAME)
    assert "Kestrel" in multi_agent.get_local_agents()


def test_create_agent_refuses_a_name_it_already_registered(tmp_path):
    """A second create for the same name is refused, not a re-registration (#4599).

    Re-registering replaced the entry with ``{data_dir, port, autostart}``,
    dropping whatever the operator had added to it since.
    """
    from kestrel_sovereign.multi_agent.config import AgentAlreadyRegisteredError

    with patch(
        "kestrel_sovereign.inception_service.create_kestrel_identity_async",
        side_effect=_fake_inception_factory("did:test"),
    ) as mock_inc:
        first = agent.create_agent(
            name="Solo",
            project_dir=tmp_path,
            agent_data_root=tmp_path / "agent_data",
        )
        registered = (tmp_path / MULTI_AGENT_CONFIG_FILENAME).read_bytes()
        with pytest.raises(AgentAlreadyRegisteredError, match=r"\[agents\.Solo\]"):
            agent.create_agent(
                name="Solo",
                project_dir=tmp_path,
                agent_data_root=tmp_path / "agent_data",
            )

    assert first.already_existed is False
    assert first.did == "did:test"
    assert mock_inc.await_count == 1, "the refused create never reached inception"
    assert (tmp_path / MULTI_AGENT_CONFIG_FILENAME).read_bytes() == registered


#: A registry the operator wrote by hand (#4599): a header comment, another
#: agent with a narrow allowlist, and alignment a re-serialisation would lose.
_COMMENTED_REGISTRY = (
    "# Per-agent allowlists: an entry with no `features` list loads EVERY\n"
    "# feature. Keep the lists when editing.\n"
    "\n"
    "[host]\n"
    "port = 8888\n"
    "\n"
    "[agents.Emma]   # the orchestrator\n"
    'data_dir  = "agent_data/Emma"\n'
    "port      = 8801\n"
    "autostart = true\n"
    'features  = ["TalonFeature", "EmailFeature"]\n'
)


def test_create_agent_appends_its_entry_and_keeps_every_existing_byte(tmp_path):
    """Comments, other entries and formatting survive a create (#4599)."""
    config_path = tmp_path / MULTI_AGENT_CONFIG_FILENAME
    original = _COMMENTED_REGISTRY.encode("utf-8")
    config_path.write_bytes(original)

    with patch(
        "kestrel_sovereign.inception_service.create_kestrel_identity_async",
        side_effect=_fake_inception_factory(),
    ):
        result = agent.create_agent(
            name="Nova",
            project_dir=tmp_path,
            agent_data_root=tmp_path / "agent_data",
        )

    written = config_path.read_bytes()
    assert written.startswith(original), "the existing document is an exact prefix"
    assert toml.loads(written[len(original):].decode("utf-8")) == {
        "agents": {
            "Nova": {
                "data_dir": "agent_data/Nova",
                "port": result.port,
                "autostart": True,
            },
        },
    }
    loaded = MultiAgentConfig.load(config_path)
    assert loaded.agents["Emma"].features == ["TalonFeature", "EmailFeature"]


def test_create_agent_refuses_an_existing_entry_whose_data_dir_is_gone(tmp_path):
    """The #4599 case: the data dir moved aside, so only the entry remains.

    Creating over it would have replaced the entry without its ``features``
    list, and an entry without one loads every feature on the next boot.
    """
    from kestrel_sovereign.multi_agent.config import AgentAlreadyRegisteredError

    config_path = tmp_path / MULTI_AGENT_CONFIG_FILENAME
    original = (
        _COMMENTED_REGISTRY
        + "\n[agents.Nova]\n"
        + 'data_dir = "agent_data/Nova"\n'
        + "port = 8802\n"
        + 'features = ["MemoryFeature"]\n'
    ).encode("utf-8")
    config_path.write_bytes(original)

    with patch(
        "kestrel_sovereign.inception_service.create_kestrel_identity_async"
    ) as mock_inc, pytest.raises(AgentAlreadyRegisteredError) as refused:
        agent.create_agent(
            name="Nova",
            project_dir=tmp_path,
            agent_data_root=tmp_path / "agent_data",
        )

    message = str(refused.value)
    assert "[agents.Nova]" in message
    assert "Remove that entry" in message and "another name" in message
    mock_inc.assert_not_called()
    assert not (tmp_path / "agent_data" / "Nova").exists(), "nothing created"
    assert config_path.read_bytes() == original, "the entry keeps its features"


def test_create_agent_refuses_a_port_another_entry_holds_before_inception(tmp_path):
    """What the append would refuse after inception is refused before it.

    An explicit port Emma holds would leave a registry the next boot rejects
    (a port conflict fails the whole file), and refusing only at the write
    would leave an incepted agent no entry names.
    """
    config_path = tmp_path / MULTI_AGENT_CONFIG_FILENAME
    original = _COMMENTED_REGISTRY.encode("utf-8")
    config_path.write_bytes(original)

    with patch(
        "kestrel_sovereign.inception_service.create_kestrel_identity_async"
    ) as mock_inc, pytest.raises(ValueError, match="Port conflict"):
        agent.create_agent(
            name="Nova",
            project_dir=tmp_path,
            agent_data_root=tmp_path / "agent_data",
            port=8801,
        )

    mock_inc.assert_not_called()
    assert not (tmp_path / "agent_data" / "Nova").exists()
    assert config_path.read_bytes() == original


def test_create_agent_appends_to_a_registry_that_appeared_during_inception(
    tmp_path,
):
    """With no file at the start, the registry is written whole, unless one
    appeared meanwhile: that one is appended to, not overwritten."""
    config_path = tmp_path / MULTI_AGENT_CONFIG_FILENAME
    original = _COMMENTED_REGISTRY.encode("utf-8")
    incept = _fake_inception_factory()

    async def _incept_while_operator_writes_registry(**kwargs):
        config_path.write_bytes(original)
        return await incept(**kwargs)

    with patch(
        "kestrel_sovereign.inception_service.create_kestrel_identity_async",
        side_effect=_incept_while_operator_writes_registry,
    ):
        agent.create_agent(
            name="Nova",
            project_dir=tmp_path,
            agent_data_root=tmp_path / "agent_data",
            port=8802,
        )

    assert config_path.read_bytes().startswith(original)
    assert set(MultiAgentConfig.load(config_path).agents) == {"Emma", "Nova"}


def test_create_agent_still_registers_an_unregistered_existing_agent(tmp_path):
    """An agent whose data dir exists but whose entry does not is appended,
    without re-inception."""
    config_path = tmp_path / MULTI_AGENT_CONFIG_FILENAME
    original = _COMMENTED_REGISTRY.encode("utf-8")
    config_path.write_bytes(original)
    agent_dir = tmp_path / "agent_data" / "Nova"
    agent_dir.mkdir(parents=True)
    (agent_dir / "kestrel_prime.db").write_bytes(b"placeholder")

    with patch(
        "kestrel_sovereign.inception_service.create_kestrel_identity_async"
    ) as mock_inc:
        result = agent.create_agent(
            name="Nova",
            project_dir=tmp_path,
            agent_data_root=tmp_path / "agent_data",
        )

    mock_inc.assert_not_called()
    assert result.already_existed is True
    assert config_path.read_bytes().startswith(original)
    assert "Nova" in MultiAgentConfig.load(config_path).agents


def test_quickstart_name_skips_a_name_any_entry_holds(tmp_path):
    """The wizard picks a free name against every entry, remote ones and
    case-folded ones included, rather than walking into create's refusal."""
    config_path = tmp_path / MULTI_AGENT_CONFIG_FILENAME
    original = (
        "# remote peers only\n"
        "[agents.kestrel]\n"
        'url = "https://peer.example.com"\n'
    ).encode("utf-8")
    config_path.write_bytes(original)
    ctx = _make_ctx(tmp_path, Flow.QUICKSTART)

    with patch(
        "kestrel_sovereign.inception_service.create_kestrel_identity_async",
        side_effect=_fake_inception_factory(),
    ):
        agent.run(ctx)

    assert not ctx.blockers
    assert config_path.read_bytes().startswith(original)
    loaded = MultiAgentConfig.load(config_path)
    assert loaded.agents["kestrel"].url == "https://peer.example.com"
    assert "Kestrel2" in loaded.get_local_agents()


def test_create_agent_avoids_port_collisions(tmp_path):
    """Allocating ports for multiple agents must give distinct ports."""
    with patch(
        "kestrel_sovereign.inception_service.create_kestrel_identity_async",
        side_effect=_fake_inception_factory(),
    ):
        a = agent.create_agent(
            name="A", project_dir=tmp_path, agent_data_root=tmp_path / "agent_data"
        )
        b = agent.create_agent(
            name="B", project_dir=tmp_path, agent_data_root=tmp_path / "agent_data"
        )

    assert a.port != b.port
    multi_agent = MultiAgentConfig.load(tmp_path / MULTI_AGENT_CONFIG_FILENAME)
    ports = {cfg.port for cfg in multi_agent.get_local_agents().values()}
    assert ports == {a.port, b.port}


def test_create_agent_respects_explicit_port(tmp_path):
    with patch(
        "kestrel_sovereign.inception_service.create_kestrel_identity_async",
        side_effect=_fake_inception_factory(),
    ):
        result = agent.create_agent(
            name="Explicit",
            project_dir=tmp_path,
            agent_data_root=tmp_path / "agent_data",
            port=9999,
        )
    assert result.port == 9999


def test_create_agent_rejects_host_custody_name_before_inception(
    tmp_path, monkeypatch
):
    """Setup cannot provision an agent over the derived host-data directory."""
    monkeypatch.setenv("KESTREL_DB_PATH", "./agent_data")
    monkeypatch.delenv("KESTREL_HOST_DB_PATH", raising=False)

    with patch(
        "kestrel_sovereign.inception_service.create_kestrel_identity_async"
    ) as mock_inc, pytest.raises(ValueError, match="overlaps host Hold custody"):
        agent.create_agent(
            name="host-data",
            project_dir=tmp_path,
            agent_data_root=tmp_path / "agent_data",
        )

    mock_inc.assert_not_called()
    assert not (tmp_path / "agent_data" / "host-data").exists()


# --- --test plumbing: wizard surfaces is_test_instance to inception ----------

def test_create_agent_propagates_is_test_instance_to_inception(tmp_path):
    """``is_test_instance=True`` reaches ``create_kestrel_identity_async``.

    Catches the bug where the wizard accepted ``--test`` but the keyword
    argument never made it past ``setup/steps/agent.py::_run_inception``.
    """
    captured: dict = {}

    async def _capturing_inception(**kwargs):
        captured.update(kwargs)
        out = Path(kwargs["output_dir"])
        out.mkdir(parents=True, exist_ok=True)
        (out / "kestrel_prime.db").write_bytes(b"")
        return _FakeCreds(did="did:test", db_path=str(out / "kestrel_prime.db"))

    with patch(
        "kestrel_sovereign.inception_service.create_kestrel_identity_async",
        side_effect=_capturing_inception,
    ):
        agent.create_agent(
            name="CIAgent",
            project_dir=tmp_path,
            agent_data_root=tmp_path / "agent_data",
            is_test_instance=True,
        )

    assert captured.get("is_test_instance") is True


def test_create_agent_default_is_not_test_instance(tmp_path):
    """Without an explicit ``is_test_instance``, the flag is False.

    Locks in the default. A regression here would silently mark every
    user's first ``kestrel setup`` agent as a test instance.
    """
    captured: dict = {}

    async def _capturing_inception(**kwargs):
        captured.update(kwargs)
        out = Path(kwargs["output_dir"])
        out.mkdir(parents=True, exist_ok=True)
        (out / "kestrel_prime.db").write_bytes(b"")
        return _FakeCreds(did="did:test", db_path=str(out / "kestrel_prime.db"))

    with patch(
        "kestrel_sovereign.inception_service.create_kestrel_identity_async",
        side_effect=_capturing_inception,
    ):
        agent.create_agent(
            name="ProdAgent",
            project_dir=tmp_path,
            agent_data_root=tmp_path / "agent_data",
        )

    assert captured.get("is_test_instance") is False


@pytest.mark.parametrize("ambient_ollama_reachable", [False, True])
def test_clean_install_test_agent_defers_ambient_genesis_auditor(
    tmp_path, monkeypatch, ambient_ollama_reachable
):
    """Install QA never calls an unrelated host's model, even if reachable."""
    monkeypatch.setenv("KESTREL_AUDIT_MODE", "skip")
    (tmp_path / "kestrel.toml").write_text(
        toml.dumps(
            {
                "llm": {
                    "route_priority": ["ollama:local"],
                    "vendors": {
                        "ollama": {
                            "routes": {
                                "local": {
                                    "adapter": "OllamaAdapter",
                                    "host": "http://localhost:11434",
                                }
                            }
                        }
                    },
                }
            }
        )
    )
    captured: dict = {}

    async def _capturing_inception(**kwargs):
        captured.update(kwargs)
        out = Path(kwargs["output_dir"])
        out.mkdir(parents=True, exist_ok=True)
        (out / "kestrel_prime.db").write_bytes(b"")
        return _FakeCreds(did="did:test", db_path=str(out / "kestrel_prime.db"))

    with (
        patch(
            "kestrel_sovereign.setup.steps.llm._is_ollama_reachable",
            return_value=ambient_ollama_reachable,
        ) as probe,
        patch(
            "kestrel_sovereign.setup.steps.agent._build_configured_genesis_auditor"
        ) as build,
        patch(
            "kestrel_sovereign.inception_service.create_kestrel_identity_async",
            side_effect=_capturing_inception,
        ),
    ):
        agent.create_agent(
            name="CleanInstall",
            project_dir=tmp_path,
            agent_data_root=tmp_path / "agent_data",
            is_test_instance=True,
        )

    probe.assert_not_called()
    build.assert_not_called()
    assert captured["genesis_auditor"] is None
    assert captured["genesis_audit_provenance"] is None
    assert captured["is_test_instance"] is True


def test_clean_install_audit_mode_cannot_defer_real_agent(tmp_path, monkeypatch):
    """The harness setting alone cannot weaken a non-test inception."""
    monkeypatch.setenv("KESTREL_AUDIT_MODE", "skip")
    captured: dict = {}
    auditor = object()

    async def _capturing_inception(**kwargs):
        captured.update(kwargs)
        out = Path(kwargs["output_dir"])
        out.mkdir(parents=True, exist_ok=True)
        (out / "kestrel_prime.db").write_bytes(b"")
        return _FakeCreds(did="did:real", db_path=str(out / "kestrel_prime.db"))

    with (
        patch(
            "kestrel_sovereign.setup.steps.agent._configured_genesis_auditor_available",
            return_value=True,
        ) as available,
        patch(
            "kestrel_sovereign.setup.steps.agent._build_configured_genesis_auditor",
            return_value=auditor,
        ) as build,
        patch(
            "kestrel_sovereign.inception_service.create_kestrel_identity_async",
            side_effect=_capturing_inception,
        ),
    ):
        agent.create_agent(
            name="RealAgent",
            project_dir=tmp_path,
            agent_data_root=tmp_path / "agent_data",
        )

    available.assert_called_once_with(tmp_path)
    build.assert_called_once_with(tmp_path)
    assert captured["genesis_auditor"] is auditor
    assert captured["genesis_audit_provenance"] == "setup:configured_llm"
    assert captured["is_test_instance"] is False


def test_wizard_run_propagates_ctx_is_test_instance(tmp_path):
    """``SetupContext.is_test_instance`` reaches inception via ``run()``.

    Verifies the full wizard chain: a context flagged as a test instance
    surfaces the flag through ``agent.run()`` → ``create_agent()`` →
    ``_run_inception()`` → ``create_kestrel_identity_async``.
    """
    captured: dict = {}

    async def _capturing_inception(**kwargs):
        captured.update(kwargs)
        out = Path(kwargs["output_dir"])
        out.mkdir(parents=True, exist_ok=True)
        (out / "kestrel_prime.db").write_bytes(b"")
        return _FakeCreds(did="did:test", db_path=str(out / "kestrel_prime.db"))

    ctx = _make_ctx(tmp_path, Flow.QUICKSTART)
    ctx.is_test_instance = True

    with patch(
        "kestrel_sovereign.inception_service.create_kestrel_identity_async",
        side_effect=_capturing_inception,
    ):
        agent.run(ctx)

    assert captured.get("is_test_instance") is True
    assert any("test instance" in change for change in ctx.changes), (
        f"expected the changes list to mention test instance; got {ctx.changes}"
    )


# --- #1109: malformed [emancipation] block aborts before inception -----------

def test_invalid_emancipation_block_blocks_run_without_inception(tmp_path):
    """A malformed [emancipation] block must surface as a wizard
    blocker AND prevent inception — never raise an unhandled exception
    that crashes the wizard."""
    (tmp_path / "kestrel.toml").write_text(
        # enabled=true but no terms — parse_emancipation_block raises
        '[emancipation]\nenabled = true\n',
        encoding="utf-8",
    )
    ctx = _make_ctx(tmp_path, Flow.QUICKSTART)
    with patch(
        "kestrel_sovereign.inception_service.create_kestrel_identity_async"
    ) as mock_inc:
        agent.run(ctx)
        mock_inc.assert_not_called()

    assert any("[emancipation]" in b and "invalid" in b for b in ctx.blockers)
    # Wizard returned cleanly — no traceback escaped.
    assert not (tmp_path / "agent_data").exists() or not list(
        (tmp_path / "agent_data").iterdir()
    )
