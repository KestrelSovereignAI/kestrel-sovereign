"""
Unit tests for MultiAgent configuration.

Tests config parsing, validation, and auto-discovery.
"""

import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest
import toml
from pydantic import ValidationError

from kestrel_sovereign.multi_agent import (
    HostConfig,
    LocalAgentConfig,
    MultiAgentConfig,
    RemoteAgentConfig,
)
from kestrel_sovereign.multi_agent.config import TEST_SESSION_HOST_PORT_ENV
from tests.shared.environment_guard import unset_environment


@pytest.fixture
def temp_agent_dir(tmp_path):
    """Create a temporary agent directory with kestrel_prime.db"""
    agent_dir = tmp_path / "test_agent"
    agent_dir.mkdir()
    (agent_dir / "kestrel_prime.db").touch()
    return agent_dir


@pytest.fixture
def temp_multi_agent_config(tmp_path):
    """Create a temporary multi_agent.toml file"""
    config_path = tmp_path / "multi_agent.toml"

    def _create_config(content: dict):
        with open(config_path, "w") as f:
            toml.dump(content, f)
        return config_path

    return _create_config


class TestHostConfig:
    """Tests for HostConfig model."""

    def test_default_values(self, monkeypatch):
        """Test default host config values.

        The production default: the suite moves it off :8888 (#4605).
        """
        unset_environment(monkeypatch, TEST_SESSION_HOST_PORT_ENV)
        config = HostConfig()
        assert config.port == 8888
        assert config.bind == "0.0.0.0"

    def test_custom_values(self):
        """Test custom host config values."""
        config = HostConfig(port=9999, bind="127.0.0.1")
        assert config.port == 9999
        assert config.bind == "127.0.0.1"

    def test_host_feature_configuration_is_typed_and_preserved(self):
        """Host extensions receive only explicitly selected config mappings."""

        config = HostConfig(
            features={
                "talon": {
                    "operator_state_path": "/srv/kestrel/talon-state",
                    "runtime": {"project_parent": "/srv/kestrel/projects"},
                }
            }
        )

        assert config.features["talon"]["operator_state_path"] == (
            "/srv/kestrel/talon-state"
        )

    @pytest.mark.parametrize(
        "reserved",
        ["agents", "host_bind", "host_port", "observability_tenant_resolver"],
    )
    def test_host_feature_configuration_rejects_platform_keys(self, reserved):
        """Extensions cannot shadow metadata injected by the host runtime."""

        with pytest.raises(ValueError, match="reserved key"):
            HostConfig(features={reserved: {}})

    def test_port_validation_below_range(self):
        """Test port validation rejects ports below 1024."""
        with pytest.raises(ValidationError) as exc_info:
            HostConfig(port=80)
        assert "greater than or equal to 1024" in str(exc_info.value)

    def test_port_validation_above_range(self):
        """Test port validation rejects ports above 65535."""
        with pytest.raises(ValidationError) as exc_info:
            HostConfig(port=70000)
        assert "less than or equal to 65535" in str(exc_info.value)


class TestLocalAgentConfig:
    """Tests for LocalAgentConfig model."""

    def test_valid_local_agent(self, temp_agent_dir):
        """Test creating a valid local agent config."""
        config = LocalAgentConfig(
            data_dir=temp_agent_dir,
            port=8801,
            autostart=True,
        )
        assert config.data_dir == temp_agent_dir
        assert config.port == 8801
        assert config.autostart is True

    def test_default_autostart(self, temp_agent_dir):
        """Test autostart defaults to True."""
        config = LocalAgentConfig(
            data_dir=temp_agent_dir,
            port=8801,
        )
        assert config.autostart is True

    def test_relative_path_preserved(self):
        """Test that relative paths are preserved (not resolved to absolute)."""
        config = LocalAgentConfig(
            data_dir="agent_data/claw",
            port=8801,
        )
        assert config.data_dir == Path("agent_data/claw")
        assert not config.data_dir.is_absolute()

    def test_relative_identity_export_dir_resolves_below_agent_root(self, tmp_path):
        config = LocalAgentConfig(
            data_dir="agent_data/claw",
            identity_export_dir="exports",
            port=8801,
        )

        assert config.identity_export_dir == Path("exports")
        assert config.resolve_identity_export_dir(tmp_path) == (
            tmp_path / "agent_data" / "claw" / "exports"
        ).resolve()

    def test_absolute_identity_export_dir_is_preserved(self, tmp_path):
        override = tmp_path / "custody" / "claw"
        config = LocalAgentConfig(
            data_dir="agent_data/claw",
            identity_export_dir=override,
            port=8801,
        )

        assert config.resolve_identity_export_dir(tmp_path) == override.resolve()

    def test_validate_runtime_missing_dir(self, tmp_path):
        """Test runtime validation catches non-existent data_dir."""
        config = LocalAgentConfig(
            data_dir=tmp_path / "does_not_exist",
            port=8801,
        )
        errors = config.validate_runtime()
        assert len(errors) == 1
        assert "does not exist" in errors[0]

    def test_validate_runtime_missing_database(self, tmp_path):
        """Test runtime validation catches missing kestrel_prime.db."""
        agent_dir = tmp_path / "no_db"
        agent_dir.mkdir()

        config = LocalAgentConfig(
            data_dir=agent_dir,
            port=8801,
        )
        errors = config.validate_runtime()
        assert len(errors) == 1
        assert "kestrel_prime.db" in errors[0]

    def test_validate_runtime_valid(self, temp_agent_dir):
        """Test runtime validation passes for valid agent dir."""
        config = LocalAgentConfig(
            data_dir=temp_agent_dir,
            port=8801,
        )
        errors = config.validate_runtime()
        assert len(errors) == 0

    def test_port_validation(self, temp_agent_dir):
        """Test port validation."""
        with pytest.raises(ValidationError):
            LocalAgentConfig(data_dir=temp_agent_dir, port=80)

        with pytest.raises(ValidationError):
            LocalAgentConfig(data_dir=temp_agent_dir, port=70000)

    def test_features_default_none(self, temp_agent_dir):
        """Test that features defaults to None (load all)."""
        config = LocalAgentConfig(data_dir=temp_agent_dir, port=8801)
        assert config.features is None

    def test_features_explicit_list(self, temp_agent_dir):
        """Test setting an explicit feature allowlist."""
        features = ["BootstrapFeature", "MemoryFeature", "GitHubFeature"]
        config = LocalAgentConfig(
            data_dir=temp_agent_dir,
            port=8801,
            features=features,
        )
        assert config.features == features

    def test_features_empty_list(self, temp_agent_dir):
        """Test that empty list is valid (only mandatory features will load)."""
        config = LocalAgentConfig(
            data_dir=temp_agent_dir,
            port=8801,
            features=[],
        )
        assert config.features == []


class TestMandatoryFeatures:
    """Tests for mandatory features constant."""

    def test_mandatory_features_contains_required(self):
        """Test that mandatory features include sovereignty guarantees."""
        from kestrel_sovereign.multi_agent.config import MANDATORY_FEATURES
        assert "IdentityFeature" in MANDATORY_FEATURES
        assert "SecurityFeature" in MANDATORY_FEATURES
        assert "PeersFeature" in MANDATORY_FEATURES
        assert "ConstitutionFeature" in MANDATORY_FEATURES

    def test_mandatory_features_is_frozenset(self):
        """Test that mandatory features cannot be accidentally modified."""
        from kestrel_sovereign.multi_agent.config import MANDATORY_FEATURES
        assert isinstance(MANDATORY_FEATURES, frozenset)


class TestRemoteAgentConfig:
    """Tests for RemoteAgentConfig model."""

    def test_valid_http_url(self):
        """Test valid HTTP URL."""
        config = RemoteAgentConfig(url="http://example.com")
        assert config.url == "http://example.com"

    def test_valid_https_url(self):
        """Test valid HTTPS URL."""
        config = RemoteAgentConfig(url="https://example.com:8888")
        assert config.url == "https://example.com:8888"

    def test_invalid_url_no_scheme(self):
        """Test validation fails for URL without http:// or https://."""
        with pytest.raises(ValidationError) as exc_info:
            RemoteAgentConfig(url="example.com")
        assert "must start with http://" in str(exc_info.value)

    def test_invalid_url_wrong_scheme(self):
        """Test validation fails for non-http schemes."""
        with pytest.raises(ValidationError) as exc_info:
            RemoteAgentConfig(url="ftp://example.com")
        assert "must start with http://" in str(exc_info.value)


class TestMultiAgentConfig:
    """Tests for MultiAgentConfig model."""

    def test_empty_config(self, monkeypatch):
        """Test creating an empty multi_agent config.

        The production default: the suite moves it off :8888 (#4605).
        """
        unset_environment(monkeypatch, TEST_SESSION_HOST_PORT_ENV)
        config = MultiAgentConfig()
        assert config.host.port == 8888
        assert config.host.bind == "0.0.0.0"
        assert len(config.agents) == 0

    def test_config_with_local_agent(self, temp_agent_dir):
        """Test config with a local agent."""
        config = MultiAgentConfig(
            agents={
                "test_agent": LocalAgentConfig(
                    data_dir=temp_agent_dir,
                    port=8801,
                )
            }
        )
        assert "test_agent" in config.agents
        assert isinstance(config.agents["test_agent"], LocalAgentConfig)

    def test_config_with_remote_agent(self):
        """Test config with a remote agent."""
        config = MultiAgentConfig(
            agents={
                "remote": RemoteAgentConfig(url="https://example.com")
            }
        )
        assert "remote" in config.agents
        assert isinstance(config.agents["remote"], RemoteAgentConfig)

    def test_config_with_mixed_agents(self, temp_agent_dir):
        """Test config with both local and remote agents."""
        config = MultiAgentConfig(
            agents={
                "local": LocalAgentConfig(
                    data_dir=temp_agent_dir,
                    port=8801,
                ),
                "remote": RemoteAgentConfig(url="https://example.com"),
            }
        )
        assert len(config.agents) == 2
        assert isinstance(config.agents["local"], LocalAgentConfig)
        assert isinstance(config.agents["remote"], RemoteAgentConfig)

    def test_port_conflict_detection(self, temp_agent_dir, tmp_path):
        """Test that port conflicts are detected."""
        agent_dir2 = tmp_path / "agent2"
        agent_dir2.mkdir()
        (agent_dir2 / "kestrel_prime.db").touch()

        with pytest.raises(ValidationError) as exc_info:
            MultiAgentConfig(
                agents={
                    "agent1": LocalAgentConfig(
                        data_dir=temp_agent_dir,
                        port=8801,
                    ),
                    "agent2": LocalAgentConfig(
                        data_dir=agent_dir2,
                        port=8801,  # Same port!
                    ),
                }
            )
        assert "Port conflict" in str(exc_info.value)

    def test_host_port_conflict(self, temp_agent_dir):
        """Test that host port conflicts with agent ports are detected."""
        with pytest.raises(ValidationError) as exc_info:
            MultiAgentConfig(
                host=HostConfig(port=8801),
                agents={
                    "agent": LocalAgentConfig(
                        data_dir=temp_agent_dir,
                        port=8801,  # Same as host!
                    ),
                }
            )
        assert "Port conflict" in str(exc_info.value)


class TestMultiAgentConfigLoading:
    """Tests for loading multi_agent config from files."""

    def test_load_from_file(self, temp_multi_agent_config, temp_agent_dir):
        """Test loading config from a TOML file."""
        config_data = {
            "host": {"port": 9999, "bind": "127.0.0.1"},
            "agents": {
                "test_agent": {
                    "data_dir": str(temp_agent_dir),
                    "port": 8801,
                    "autostart": True,
                }
            },
        }
        config_path = temp_multi_agent_config(config_data)

        config = MultiAgentConfig.from_file(config_path)
        assert config.host.port == 9999
        assert config.host.bind == "127.0.0.1"
        assert "test_agent" in config.agents
        assert config.agents["test_agent"].port == 8801

    def test_load_host_feature_configuration(
        self, temp_multi_agent_config, temp_agent_dir
    ):
        """Nested host feature mappings survive the TOML parse boundary."""

        config_path = temp_multi_agent_config(
            {
                "host": {
                    "features": {
                        "talon": {
                            "operator_state_path": "/srv/kestrel/talon-state",
                            "runtime": {
                                "project_parent": "/srv/kestrel/projects"
                            },
                        }
                    }
                },
                "agents": {
                    "test_agent": {
                        "data_dir": str(temp_agent_dir),
                        "port": 8801,
                    }
                },
            }
        )

        config = MultiAgentConfig.from_file(config_path)

        assert config.host.features["talon"]["runtime"] == {
            "project_parent": "/srv/kestrel/projects"
        }

    def test_load_from_file_with_features(self, temp_multi_agent_config, temp_agent_dir):
        """Test loading config with per-agent feature profiles."""
        config_data = {
            "agents": {
                "full_agent": {
                    "data_dir": str(temp_agent_dir),
                    "port": 8801,
                    # No features key = load all
                },
                "minimal_agent": {
                    "data_dir": str(temp_agent_dir),
                    "port": 8802,
                    "features": [
                        "BootstrapFeature",
                        "MemoryFeature",
                        "HealthFeature",
                    ],
                },
            },
        }
        config_path = temp_multi_agent_config(config_data)
        config = MultiAgentConfig.from_file(config_path)

        full = config.agents["full_agent"]
        minimal = config.agents["minimal_agent"]

        assert full.features is None
        assert minimal.features == ["BootstrapFeature", "MemoryFeature", "HealthFeature"]

    def test_load_missing_file(self, tmp_path):
        """Test loading from a non-existent file raises error."""
        config_path = tmp_path / "does_not_exist.toml"
        with pytest.raises(FileNotFoundError):
            MultiAgentConfig.from_file(config_path)

    def test_load_invalid_toml(self, tmp_path):
        """Test loading invalid TOML raises error."""
        config_path = tmp_path / "invalid.toml"
        config_path.write_text("invalid toml content {{{")

        with pytest.raises(ValueError) as exc_info:
            MultiAgentConfig.from_file(config_path)
        assert "Invalid TOML" in str(exc_info.value)

    @pytest.mark.parametrize("contents, expected", [
        ("agents = []", "Invalid agents table"),
        ("[agents]\nEmma = []", "Invalid agent 'Emma'"),
        ("host = []", "Invalid host table"),
    ])
    def test_load_wrong_shaped_roster_tables(self, tmp_path, contents, expected):
        config_path = tmp_path / "malformed-roster.toml"
        config_path.write_text(contents)

        with pytest.raises(ValueError, match=expected):
            MultiAgentConfig.from_file(config_path)

    def test_load_remote_agent(self, temp_multi_agent_config):
        """Test loading config with remote agents."""
        config_data = {
            "agents": {
                "remote": {
                    "url": "https://example.com"
                }
            }
        }
        config_path = temp_multi_agent_config(config_data)

        config = MultiAgentConfig.from_file(config_path)
        assert "remote" in config.agents
        assert isinstance(config.agents["remote"], RemoteAgentConfig)
        assert config.agents["remote"].url == "https://example.com"

    def test_load_agent_without_required_fields(self, temp_multi_agent_config):
        """Test that agents without url or data_dir raise error."""
        config_data = {
            "agents": {
                "invalid": {
                    "port": 8801  # Missing data_dir
                }
            }
        }
        config_path = temp_multi_agent_config(config_data)

        with pytest.raises(ValueError) as exc_info:
            MultiAgentConfig.from_file(config_path)
        assert "must have either 'url'" in str(exc_info.value)

    @pytest.mark.parametrize("relation", ("same", "host-child", "agent-child"))
    def test_explicit_local_agent_cannot_overlap_host_custody(
        self,
        tmp_path,
        monkeypatch,
        relation,
    ):
        """Existing multi_agent.toml gets the same custody guard as discovery."""

        root = tmp_path / "roots"
        if relation == "same":
            agent_dir = host_dir = root
        elif relation == "host-child":
            agent_dir = root
            host_dir = root / "host-control"
        else:
            host_dir = root
            agent_dir = root / "alice"
        monkeypatch.setenv(
            "KESTREL_HOST_DB_PATH",
            str(host_dir / "host-features.db"),
        )
        config_path = tmp_path / "multi_agent.toml"
        config_path.write_text(
            "[agents.alice]\n"
            f'data_dir = "{agent_dir}"\n'
            "port = 8801\n",
            encoding="utf-8",
        )

        with pytest.raises(ValueError, match="overlaps host Hold custody"):
            MultiAgentConfig.from_file(config_path)

    def test_uncreated_case_alias_cannot_overlap_host_custody(
        self,
        tmp_path,
        monkeypatch,
    ):
        """Admission predicts aliases before either leaf is created."""

        from kestrel_sovereign.security import path_identity

        root = tmp_path / "agent_data"
        root.mkdir()
        host_dir = root / "host-data"
        agent_dir = root / "HOST-DATA" / "alice"
        monkeypatch.setattr(
            path_identity,
            "_filesystem_is_case_insensitive",
            lambda _path: True,
        )
        config_path = tmp_path / "multi_agent.toml"
        config_path.write_text(
            "[agents.alice]\n"
            f'data_dir = "{agent_dir}"\n'
            "port = 8801\n",
            encoding="utf-8",
        )
        runtime_env = {
            "KESTREL_HOST_DB_PATH": str(host_dir / "host-features.db"),
        }

        with pytest.raises(ValueError, match="overlaps host Hold custody"):
            MultiAgentConfig.from_file(config_path, runtime_env=runtime_env)

    def test_from_file_uses_target_project_env_over_ambient_shell(
        self,
        tmp_path,
        monkeypatch,
    ):
        """Offline validation describes the launch target, not the caller."""

        project = tmp_path / "target-project"
        agent_dir = project / "agent_data" / "alice"
        agent_dir.mkdir(parents=True)
        config_path = project / "multi_agent.toml"
        config_path.write_text(
            f'[agents.alice]\ndata_dir = "{agent_dir}"\nport = 8801\n',
            encoding="utf-8",
        )
        target_host = project / "fleet-control" / "host-features.db"
        (project / ".env").write_text(
            f"KESTREL_HOST_DB_PATH={target_host}\n",
            encoding="utf-8",
        )
        monkeypatch.setenv(
            "KESTREL_HOST_DB_PATH",
            str(agent_dir / "ambient-shell.db"),
        )

        config = MultiAgentConfig.from_file(config_path)

        assert list(config.agents) == ["alice"]

    def test_from_file_resolves_relative_target_custody_from_project(
        self,
        tmp_path,
        monkeypatch,
    ):
        """Target-relative custody cannot be resolved from an unrelated CWD."""

        project = tmp_path / "target-project"
        agent_dir = project / "agent_data" / "alice"
        agent_dir.mkdir(parents=True)
        config_path = project / "multi_agent.toml"
        config_path.write_text(
            f'[agents.alice]\ndata_dir = "{agent_dir}"\nport = 8801\n',
            encoding="utf-8",
        )
        (project / ".env").write_text(
            "KESTREL_HOST_DB_PATH=agent_data/alice/host-features.db\n",
            encoding="utf-8",
        )
        unrelated = tmp_path / "unrelated-cwd"
        unrelated.mkdir()
        monkeypatch.chdir(unrelated)
        monkeypatch.setenv(
            "KESTREL_HOST_DB_PATH",
            str(tmp_path / "ambient-safe" / "host-features.db"),
        )

        with pytest.raises(ValueError, match="overlaps host Hold custody"):
            MultiAgentConfig.from_file(config_path)

    def test_external_config_validates_relative_agents_from_runtime_base(
        self,
        tmp_path,
    ):
        """Server validation resolves agents from the same base as AgentManager."""

        runtime_base = tmp_path / "runtime-project"
        runtime_base.mkdir()
        config_dir = tmp_path / "external-config"
        config_dir.mkdir()
        config_path = config_dir / "multi_agent.toml"
        config_path.write_text(
            '[agents.alice]\ndata_dir = "agent_data/alice"\nport = 8801\n',
            encoding="utf-8",
        )
        host_dir = runtime_base / "agent_data" / "alice"
        runtime_env = {
            "KESTREL_HOST_DB_PATH": str(host_dir / "host-features.db"),
        }

        with pytest.raises(ValueError, match="overlaps host Hold custody"):
            MultiAgentConfig.from_file(
                config_path,
                runtime_env=runtime_env,
                runtime_base=runtime_base,
            )

    @pytest.mark.parametrize(
        "relation",
        ("same", "host-child", "export-child"),
    )
    def test_identity_export_dir_cannot_overlap_host_custody(
        self,
        tmp_path,
        relation,
    ):
        """Agent-writable export roots cannot contain or enter host custody."""

        project = tmp_path / "project"
        project.mkdir()
        root = tmp_path / "roots"
        if relation == "same":
            export_dir = host_dir = root
        elif relation == "host-child":
            export_dir = root
            host_dir = root / "host-control"
        else:
            host_dir = root
            export_dir = root / "agent-exports"
        config_path = project / "multi_agent.toml"
        config_path.write_text(
            "[agents.alice]\n"
            'data_dir = "agent_data/alice"\n'
            f'identity_export_dir = "{export_dir}"\n'
            "port = 8801\n",
            encoding="utf-8",
        )
        runtime_env = {
            "KESTREL_HOST_DB_PATH": str(host_dir / "host-features.db"),
        }

        with pytest.raises(
            ValueError,
            match="identity export directory .* overlaps host Hold custody",
        ):
            MultiAgentConfig.from_file(config_path, runtime_env=runtime_env)


class TestAutoDiscovery:
    """Tests for auto-discovery of agents."""

    def test_auto_discover_empty_dir(self, tmp_path):
        """Test auto-discovery with no agents."""
        agent_data = tmp_path / "agent_data"
        agent_data.mkdir()

        config = MultiAgentConfig.auto_discover(agent_data)
        assert len(config.agents) == 0

    def test_auto_discover_single_agent(self, tmp_path):
        """Test auto-discovery with one agent."""
        agent_data = tmp_path / "agent_data"
        agent_data.mkdir()

        agent1 = agent_data / "agent1"
        agent1.mkdir()
        (agent1 / "kestrel_prime.db").touch()

        config = MultiAgentConfig.auto_discover(agent_data)
        assert len(config.agents) == 1
        assert "agent1" in config.agents
        assert config.agents["agent1"].port == 8801
        assert config.agents["agent1"].autostart is True

    def test_auto_discover_skips_durably_retired_spawn(self, tmp_path):
        """A retained child database must not resurrect after TTL retirement."""

        agent_data = tmp_path / "agent_data"
        retired = agent_data / "retired-child"
        retired.mkdir(parents=True)
        with sqlite3.connect(retired / "kestrel_prime.db") as connection:
            connection.execute(
                "CREATE TABLE graph_nodes (node_id TEXT, node_type TEXT)"
            )
            connection.execute(
                "INSERT INTO graph_nodes (node_id, node_type) VALUES (?, ?)",
                ("did:test:retired", "agent"),
            )
        (retired / ".kestrel-spawn-retired").write_text("did:test:retired\n")

        config = MultiAgentConfig.auto_discover(agent_data)

        assert "retired-child" not in config.agents

    def test_auto_discover_ignores_retirement_for_replaced_identity(self, tmp_path):
        """A tombstone for an old DID cannot retire a replacement identity."""

        agent_data = tmp_path / "agent_data"
        replacement = agent_data / "replacement-child"
        replacement.mkdir(parents=True)
        with sqlite3.connect(replacement / "kestrel_prime.db") as connection:
            connection.execute(
                "CREATE TABLE graph_nodes (node_id TEXT, node_type TEXT)"
            )
            connection.execute(
                "INSERT INTO graph_nodes (node_id, node_type) VALUES (?, ?)",
                ("did:test:replacement", "agent"),
            )
        (replacement / ".kestrel-spawn-retired").write_text(
            "did:test:retired\n"
        )

        config = MultiAgentConfig.auto_discover(agent_data)

        assert "replacement-child" in config.agents

    def test_auto_discover_reads_replacement_identity_from_wal(self, tmp_path):
        """A stale marker cannot hide a replacement whose DID is still in WAL."""

        agent_data = tmp_path / "agent_data"
        replacement = agent_data / "wal-replacement-child"
        replacement.mkdir(parents=True)
        database = replacement / "kestrel_prime.db"
        script = """
import os
import sqlite3
import sys

connection = sqlite3.connect(sys.argv[1])
connection.execute("PRAGMA journal_mode=WAL")
connection.execute("CREATE TABLE graph_nodes (node_id TEXT, node_type TEXT)")
connection.execute(
    "INSERT INTO graph_nodes (node_id, node_type) VALUES (?, ?)",
    ("did:test:wal-replacement", "agent"),
)
connection.commit()
os._exit(0)
"""
        subprocess.run(
            [sys.executable, "-c", script, str(database)],
            check=True,
        )
        assert database.with_name(f"{database.name}-wal").is_file()
        (replacement / ".kestrel-spawn-retired").write_text(
            "did:test:retired\n"
        )

        config = MultiAgentConfig.auto_discover(agent_data)

        assert "wal-replacement-child" in config.agents

    def test_auto_discover_fails_closed_on_unverifiable_retirement(self, tmp_path):
        """Corrupt marker bindings cannot reactivate a retired directory."""

        agent_data = tmp_path / "agent_data"
        ambiguous = agent_data / "ambiguous-child"
        ambiguous.mkdir(parents=True)
        with sqlite3.connect(ambiguous / "kestrel_prime.db") as connection:
            connection.execute(
                "CREATE TABLE graph_nodes (node_id TEXT, node_type TEXT)"
            )
            connection.execute(
                "INSERT INTO graph_nodes (node_id, node_type) VALUES (?, ?)",
                ("did:test:current", "agent"),
            )
        (ambiguous / ".kestrel-spawn-retired").write_text("not-a-did\n")

        config = MultiAgentConfig.auto_discover(agent_data)

        assert "ambiguous-child" not in config.agents

    def test_auto_discover_multiple_agents(self, tmp_path):
        """Test auto-discovery with multiple agents."""
        agent_data = tmp_path / "agent_data"
        agent_data.mkdir()

        # Create 3 agents
        for i in range(1, 4):
            agent_dir = agent_data / f"agent{i}"
            agent_dir.mkdir()
            (agent_dir / "kestrel_prime.db").touch()

        config = MultiAgentConfig.auto_discover(agent_data)
        assert len(config.agents) == 3

        # Check sequential port assignment
        assert config.agents["agent1"].port == 8801
        assert config.agents["agent2"].port == 8802
        assert config.agents["agent3"].port == 8803

    def test_auto_discover_excludes_configured_host_control_directory(
        self, tmp_path, monkeypatch
    ):
        """Persistent Hold custody must never become an auto-started agent."""

        agent_data = tmp_path / "agent_data"
        agent_dir = agent_data / "real-agent"
        host_dir = agent_data / "host-data"
        agent_dir.mkdir(parents=True)
        host_dir.mkdir()
        (agent_dir / "kestrel_prime.db").touch()
        # Reproduce a restart after the host has created its own SQLite file.
        (host_dir / "kestrel_host.db").touch()
        monkeypatch.setenv(
            "KESTREL_HOST_DB_PATH", str(host_dir / "kestrel_host.db")
        )

        config = MultiAgentConfig.auto_discover(agent_data, include_empty=True)

        assert list(config.agents) == ["real-agent"]

    def test_auto_discover_refuses_nonexact_nested_host_control_subtree(
        self, tmp_path, monkeypatch
    ):
        """An ancestor candidate cannot be silently discarded as control data."""

        agent_data = tmp_path / "agent_data"
        agent_dir = agent_data / "real-agent"
        host_dir = agent_data / "host-data" / "control"
        agent_dir.mkdir(parents=True)
        host_dir.mkdir(parents=True)
        monkeypatch.setenv(
            "KESTREL_HOST_DB_PATH", str(host_dir / "kestrel_host.db")
        )

        with pytest.raises(ValueError, match="not its exact dedicated"):
            MultiAgentConfig.auto_discover(agent_data, include_empty=True)

    def test_auto_discover_refuses_control_directory_above_candidates(
        self, tmp_path, monkeypatch
    ):
        """A broad host path cannot silently suppress every empty agent."""

        agent_data = tmp_path / "agent_data"
        (agent_data / "alice").mkdir(parents=True)
        (agent_data / "bob").mkdir()
        monkeypatch.setenv(
            "KESTREL_HOST_DB_PATH",
            str(agent_data / "host-features.db"),
        )

        with pytest.raises(ValueError, match="not its exact dedicated"):
            MultiAgentConfig.auto_discover(agent_data, include_empty=True)

    def test_auto_discover_refuses_existing_agent_at_host_control_root(
        self, tmp_path, monkeypatch
    ):
        """An upgrade may not silently reclassify a valid agent as host state."""

        agent_data = tmp_path / "agent_data"
        host_named_agent = agent_data / "host-data"
        host_named_agent.mkdir(parents=True)
        (host_named_agent / "kestrel_prime.db").touch()
        monkeypatch.setenv(
            "KESTREL_HOST_DB_PATH",
            str(host_named_agent / "host-features.db"),
        )

        with pytest.raises(ValueError, match="collides with an existing agent"):
            MultiAgentConfig.auto_discover(agent_data, include_empty=True)

    def test_auto_discover_excludes_symlink_alias_to_external_host_custody(
        self, tmp_path, monkeypatch
    ):
        """A direct child symlink cannot disguise the host-control directory."""

        agent_data = tmp_path / "agent_data"
        host_dir = tmp_path / "external-host-data"
        agent_data.mkdir()
        host_dir.mkdir()
        (agent_data / "custody-alias").symlink_to(
            host_dir,
            target_is_directory=True,
        )
        monkeypatch.setenv(
            "KESTREL_HOST_DB_PATH",
            str(host_dir / "host-features.db"),
        )

        config = MultiAgentConfig.auto_discover(agent_data, include_empty=True)

        assert config.agents == {}

    def test_auto_discover_skips_invalid_dirs(self, tmp_path):
        """Test that auto-discovery skips directories without kestrel_prime.db."""
        agent_data = tmp_path / "agent_data"
        agent_data.mkdir()

        # Valid agent
        valid = agent_data / "valid"
        valid.mkdir()
        (valid / "kestrel_prime.db").touch()

        # Invalid - no database
        invalid = agent_data / "invalid"
        invalid.mkdir()

        # File, not directory
        (agent_data / "file.txt").touch()

        config = MultiAgentConfig.auto_discover(agent_data)
        assert len(config.agents) == 1
        assert "valid" in config.agents

    def test_auto_discover_nonexistent_dir(self, tmp_path):
        """Test auto-discovery with non-existent directory."""
        nonexistent = tmp_path / "does_not_exist"

        config = MultiAgentConfig.auto_discover(nonexistent)
        assert len(config.agents) == 0


class TestMultiAgentConfigLoad:
    """Tests for the load() method with fallback."""

    def test_load_existing_config(self, temp_multi_agent_config, temp_agent_dir, tmp_path):
        """Test load() uses existing config file."""
        config_data = {
            "agents": {
                "test": {
                    "data_dir": str(temp_agent_dir),
                    "port": 8801,
                }
            }
        }
        config_path = temp_multi_agent_config(config_data)

        config = MultiAgentConfig.load(config_path)
        assert "test" in config.agents

    def test_load_auto_discover_fallback(self, tmp_path):
        """Test load() falls back to auto-discovery when config doesn't exist."""
        agent_data = tmp_path / "agent_data"
        agent_data.mkdir()

        agent = agent_data / "discovered"
        agent.mkdir()
        (agent / "kestrel_prime.db").touch()

        # Try to load non-existent config — auto_discover scans relative to config parent
        config_path = tmp_path / "multi_agent.toml"
        config = MultiAgentConfig.load(config_path, auto_discover_fallback=True)

        assert "discovered" in config.agents

    def test_load_no_fallback(self, tmp_path):
        """Test load() without auto-discovery fallback."""
        config_path = tmp_path / "multi_agent.toml"
        config = MultiAgentConfig.load(config_path, auto_discover_fallback=False)
        assert len(config.agents) == 0


class TestMultiAgentConfigSave:
    """Tests for saving multi_agent config."""

    def test_save_to_file(self, tmp_path, temp_agent_dir):
        """Test saving config to a TOML file."""
        config = MultiAgentConfig(
            host=HostConfig(port=9999),
            agents={
                "test": LocalAgentConfig(
                    data_dir=temp_agent_dir,
                    port=8801,
                    autostart=False,
                )
            },
        )

        config_path = tmp_path / "multi_agent.toml"
        config.save(config_path)

        # Load and verify
        loaded = MultiAgentConfig.from_file(config_path)
        assert loaded.host.port == 9999
        assert "test" in loaded.agents
        assert loaded.agents["test"].port == 8801
        assert loaded.agents["test"].autostart is False

    def test_save_preserves_host_feature_configuration(
        self, tmp_path, temp_agent_dir
    ):
        """A fleet rewrite cannot silently disable host extensions."""

        config = MultiAgentConfig(
            host=HostConfig(
                features={
                    "talon": {
                        "operator_state_path": "/srv/kestrel/talon-state",
                        "runtime": {
                            "project_parent": "/srv/kestrel/projects",
                            "running_agent_source_root": "/srv/kestrel/source",
                        },
                    }
                }
            ),
            agents={
                "test": LocalAgentConfig(
                    data_dir=temp_agent_dir,
                    port=8801,
                )
            },
        )
        config_path = tmp_path / "multi_agent.toml"

        config.save(config_path)
        loaded = MultiAgentConfig.from_file(config_path)

        assert loaded.host.features == config.host.features

    def test_save_preserves_per_agent_identity_export_override(
        self,
        tmp_path,
        temp_agent_dir,
    ):
        config = MultiAgentConfig(
            agents={
                "test": LocalAgentConfig(
                    data_dir=temp_agent_dir,
                    identity_export_dir=Path("continuity"),
                    port=8801,
                )
            }
        )

        config_path = tmp_path / "multi_agent.toml"
        config.save(config_path)
        loaded = MultiAgentConfig.from_file(config_path)

        assert loaded.agents["test"].identity_export_dir == Path("continuity")

    def test_save_preserves_per_agent_semantic_inference_profile(
        self,
        tmp_path,
        temp_agent_dir,
    ):
        profile = {
            "enabled": True,
            "rdfs_version": "1.0.0",
            "ontology": {
                "namespace": "kestrel-test",
                "version": "1",
                "content_digest": "sha256:test",
                "compatibility_profile": "semantic-kb-v1",
            },
        }
        config = MultiAgentConfig(
            agents={
                "test": LocalAgentConfig(
                    data_dir=temp_agent_dir,
                    port=8801,
                    semantic_inference=profile,
                )
            }
        )

        config_path = tmp_path / "multi_agent.toml"
        config.save(config_path)
        loaded = MultiAgentConfig.from_file(config_path)

        assert loaded.agents["test"].semantic_inference == profile

    def test_save_preserves_per_agent_semantic_capability_selection(
        self,
        tmp_path,
        temp_agent_dir,
    ):
        selection = {
            "mode": "stable",
        }
        config = MultiAgentConfig(
            agents={
                "test": LocalAgentConfig(
                    data_dir=temp_agent_dir,
                    port=8801,
                    semantic_capabilities=selection,
                )
            }
        )

        config_path = tmp_path / "multi_agent.toml"
        config.save(config_path)
        loaded = MultiAgentConfig.from_file(config_path)

        assert loaded.agents["test"].semantic_capabilities == selection

    def test_save_with_remote_agents(self, tmp_path):
        """Test saving config with remote agents."""
        config = MultiAgentConfig(
            agents={
                "remote": RemoteAgentConfig(url="https://example.com")
            }
        )

        config_path = tmp_path / "multi_agent.toml"
        config.save(config_path)

        # Verify TOML structure
        data = toml.load(config_path)
        assert data["agents"]["remote"]["url"] == "https://example.com"


#: An operator-written registry: comments, hand alignment and a narrow
#: allowlist, none of which a re-serialisation of the model keeps (#4599).
_HAND_WRITTEN_REGISTRY = (
    "# Fleet registry. Each agent's `features` list is its allowlist:\n"
    "# an entry WITHOUT one loads every feature, so never drop it.\n"
    "\n"
    "[host]\n"
    "port = 8888        # the console\n"
    'bind = "127.0.0.1"\n'
    "\n"
    "[agents.Emma]\n"
    'data_dir = "agent_data/Emma"\n'
    "port     = 8801\n"
    "autostart = true\n"
    "# Emma stays narrow.\n"
    'features = ["TalonFeature",   "EmailFeature"]   # hand-aligned\n'
)


class TestMultiAgentConfigAppendAgent:
    """append_agent adds one entry and leaves every other byte alone (#4599)."""

    @staticmethod
    def _nova(port: int = 8802) -> LocalAgentConfig:
        return LocalAgentConfig(data_dir=Path("agent_data/Nova"), port=port)

    def test_original_bytes_are_an_exact_prefix_of_the_result(self, tmp_path):
        config_path = tmp_path / "multi_agent.toml"
        config_path.write_bytes(_HAND_WRITTEN_REGISTRY.encode("utf-8"))

        MultiAgentConfig.append_agent(config_path, "Nova", self._nova())

        written = config_path.read_bytes()
        original = _HAND_WRITTEN_REGISTRY.encode("utf-8")
        assert written.startswith(original), "comments and formatting survive"
        appended = toml.loads(written[len(original):].decode("utf-8"))
        assert appended == {
            "agents": {
                "Nova": {"data_dir": "agent_data/Nova", "port": 8802, "autostart": True},
            },
        }, "the only addition is the new entry"
        loaded = MultiAgentConfig.from_file(config_path)
        assert loaded.agents["Emma"].features == ["TalonFeature", "EmailFeature"]
        assert loaded.agents["Nova"].port == 8802

    def test_a_file_without_a_final_newline_is_still_a_prefix(self, tmp_path):
        config_path = tmp_path / "multi_agent.toml"
        original = _HAND_WRITTEN_REGISTRY.rstrip("\n").encode("utf-8")
        config_path.write_bytes(original)

        MultiAgentConfig.append_agent(config_path, "Nova", self._nova())

        assert config_path.read_bytes().startswith(original)
        loaded = MultiAgentConfig.from_file(config_path)
        assert set(loaded.agents) == {"Emma", "Nova"}

    def test_crlf_line_endings_are_kept(self, tmp_path):
        config_path = tmp_path / "multi_agent.toml"
        original = _HAND_WRITTEN_REGISTRY.replace("\n", "\r\n").encode("utf-8")
        config_path.write_bytes(original)

        MultiAgentConfig.append_agent(config_path, "Nova", self._nova())

        written = config_path.read_bytes()
        assert written.startswith(original)
        assert b"\n" not in written.replace(b"\r\n", b""), "no bare LF appended"
        assert "Nova" in MultiAgentConfig.from_file(config_path).agents

    @pytest.mark.parametrize("name", ["Emma", "emma"])
    def test_a_registered_name_is_refused_and_the_file_is_untouched(
        self, tmp_path, name
    ):
        from kestrel_sovereign.multi_agent.config import AgentAlreadyRegisteredError

        config_path = tmp_path / "multi_agent.toml"
        original = _HAND_WRITTEN_REGISTRY.encode("utf-8")
        config_path.write_bytes(original)

        with pytest.raises(AgentAlreadyRegisteredError, match=r"\[agents\.Emma\]"):
            MultiAgentConfig.append_agent(
                config_path,
                name,
                LocalAgentConfig(data_dir=Path(f"agent_data/{name}"), port=8802),
            )
        assert config_path.read_bytes() == original

    def test_a_result_standard_toml_rejects_is_refused(self, tmp_path):
        """The host's parser accepts a table header extending an inline table;
        TOML 1.0 does not, so the append must not produce one."""
        config_path = tmp_path / "multi_agent.toml"
        original = (
            'agents = { Emma = { data_dir = "agent_data/Emma", port = 8801 } }\n'
        ).encode("utf-8")
        config_path.write_bytes(original)

        with pytest.raises(ValueError, match="multi_agent.toml"):
            MultiAgentConfig.append_agent(config_path, "Nova", self._nova())
        assert config_path.read_bytes() == original

    def test_an_entry_toml_cannot_hold_is_refused(self, tmp_path):
        """TOML has no null, and the renderer drops a None value without a
        word: the written entry would not be the one asked for."""
        config_path = tmp_path / "multi_agent.toml"
        original = _HAND_WRITTEN_REGISTRY.encode("utf-8")
        config_path.write_bytes(original)
        nova = LocalAgentConfig(
            data_dir=Path("agent_data/Nova"),
            port=8802,
            semantic_inference={"enabled": True, "ontology": None},
        )

        with pytest.raises(ValueError, match="as the file plus that one entry"):
            MultiAgentConfig.append_agent(config_path, "Nova", nova)
        assert config_path.read_bytes() == original

    def test_a_result_the_loader_rejects_is_refused(self, tmp_path):
        """A port another agent holds would brick the next boot."""
        config_path = tmp_path / "multi_agent.toml"
        original = _HAND_WRITTEN_REGISTRY.encode("utf-8")
        config_path.write_bytes(original)

        with pytest.raises(ValueError, match="Port conflict"):
            MultiAgentConfig.append_agent(config_path, "Nova", self._nova(port=8801))
        assert config_path.read_bytes() == original

    def test_the_append_writes_through_a_symlink(self, tmp_path):
        real = tmp_path / "real-config.toml"
        real.write_bytes(_HAND_WRITTEN_REGISTRY.encode("utf-8"))
        link = tmp_path / "multi_agent.toml"
        link.symlink_to(real)

        MultiAgentConfig.append_agent(link, "Nova", self._nova())

        assert link.is_symlink(), "the operator's link survives"
        assert "Nova" in MultiAgentConfig.from_file(real).agents


class TestMultiAgentConfigHelpers:
    """Tests for helper methods."""

    def test_get_local_agents(self, temp_agent_dir):
        """Test get_local_agents() filters correctly."""
        config = MultiAgentConfig(
            agents={
                "local": LocalAgentConfig(
                    data_dir=temp_agent_dir,
                    port=8801,
                ),
                "remote": RemoteAgentConfig(url="https://example.com"),
            }
        )

        local = config.get_local_agents()
        assert len(local) == 1
        assert "local" in local

    def test_get_remote_agents(self, temp_agent_dir):
        """Test get_remote_agents() filters correctly."""
        config = MultiAgentConfig(
            agents={
                "local": LocalAgentConfig(
                    data_dir=temp_agent_dir,
                    port=8801,
                ),
                "remote": RemoteAgentConfig(url="https://example.com"),
            }
        )

        remote = config.get_remote_agents()
        assert len(remote) == 1
        assert "remote" in remote

    def test_get_autostart_agents(self, temp_agent_dir, tmp_path):
        """Test get_autostart_agents() filters correctly."""
        agent2 = tmp_path / "agent2"
        agent2.mkdir()
        (agent2 / "kestrel_prime.db").touch()

        config = MultiAgentConfig(
            agents={
                "auto": LocalAgentConfig(
                    data_dir=temp_agent_dir,
                    port=8801,
                    autostart=True,
                ),
                "manual": LocalAgentConfig(
                    data_dir=agent2,
                    port=8802,
                    autostart=False,
                ),
                "remote": RemoteAgentConfig(url="https://example.com"),
            }
        )

        autostart = config.get_autostart_agents()
        assert len(autostart) == 1
        assert "auto" in autostart
