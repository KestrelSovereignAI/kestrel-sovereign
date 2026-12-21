"""
MultiAgent Configuration - Registry of agents managed by a Kestrel Host.

Each agent is self-contained in its own directory with:
- DID (Decentralized Identifier)
- Database (kestrel_prime.db)
- Keys (agent-signing-key.pem, agent-encryption-key.pem)
- Config (kestrel.toml)

The multi_agent.toml file defines which agents exist and how to reach them.
"""

import json
import logging
import os
import re
import tempfile
import tomllib
from pathlib import Path
from typing import Any, Callable, List, Mapping, Optional, TextIO, Union

import toml
from pydantic import BaseModel, Field, field_validator, model_validator

from kestrel_sovereign.host_features.storage import host_database_path
from kestrel_sovereign.identity.local_anchor import (
    AgentDIDLookupMode,
    read_anchor_agent_did_sync,
)
from kestrel_sovereign.paths import (
    MULTI_AGENT_CONFIG_ENV,
    guard_storage_path,
    runtime_path_env,
    spawned_agent_env,
)
from kestrel_sovereign.security.path_identity import (
    paths_equal_by_filesystem_identity,
    paths_overlap_by_filesystem_identity,
)
from kestrel_sovereign.security.tenant_resolver import HOST_CONFIG_KEY

logger = logging.getLogger(__name__)

DEFAULT_HOST_BIND = "0.0.0.0"
DEFAULT_HOST_PORT = 8888
#: The range ``HostConfig.port`` accepts.
MIN_HOST_PORT = 1024
MAX_HOST_PORT = 65535
#: Test-harness seam (#4605): the host port a registry that names none gets.
#: Unset in production, where it is :data:`DEFAULT_HOST_PORT`.
#: ``tests/conftest.py`` sets it to a port that was free when the session
#: started, and spawned children inherit it. A test's temporary project has no
#: ``multi_agent.toml``, and the lifecycle commands find the host by its port,
#: so without this a test that reached ``kestrel terminate`` probed :8888 and
#: reaped whatever listened there: on a developer machine, the live host.
TEST_SESSION_HOST_PORT_ENV = "KESTREL_TEST_SESSION_HOST_PORT"
DEFAULT_AGENT_START_PORT = 8801
MULTI_AGENT_CONFIG_FILENAME = "multi_agent.toml"
AGENT_DATA_DIR = "agent_data"
RETIRED_SPAWN_MARKER = ".kestrel-spawn-retired"


def spawn_retirement_denies_startup(data_dir: Path) -> bool:
    """Return whether an identity-bound retirement marker denies this boot."""

    marker = data_dir / RETIRED_SPAWN_MARKER
    if not marker.is_file():
        return False
    try:
        retired_did = marker.read_text(encoding="utf-8").strip()
        if not retired_did.startswith("did:"):
            raise ValueError("retirement marker has no valid DID")
        current_did = read_anchor_agent_did_sync(
            str(data_dir),
            mode=AgentDIDLookupMode.INSPECTION,
        )
    except (OSError, ValueError) as exc:
        # A marker is an authority denial. If its identity binding cannot be
        # checked safely, keep denying rather than resurrecting ambiguous disk.
        logger.warning(
            "Skipping spawned agent with unverifiable retirement marker %s: %s",
            data_dir,
            exc,
        )
        return True
    if retired_did == current_did:
        logger.info("Skipping durably retired spawned agent: %s", data_dir)
        return True
    logger.info(
        "Ignoring stale retirement marker for replaced identity %s "
        "(retired %s, current %s)",
        data_dir,
        retired_did,
        current_did,
    )
    return False


def _host_control_directory(
    *,
    env: Mapping[str, str],
    base_dir: Path,
) -> Path:
    """Resolve host custody for the target runtime, not this Python process."""

    database_path, _uses_default = host_database_path(env=env, base_dir=base_dir)
    return database_path.parent.resolve(strict=False)


def _paths_overlap(first: Path, second: Path) -> bool:
    """Return whether either custody root contains the other on its volume."""

    return paths_overlap_by_filesystem_identity(first, second)

# Canonical modules for the features that form every agent's sovereignty
# foundation. Discovery imports these modules explicitly and fails closed, so
# an import/constructor failure cannot be mistaken for an optional capability
# degrading gracefully. Derive the public name set from this mapping: keeping
# two independent lists is exactly how a new mandatory feature could become
# documented but unenforced.
MANDATORY_FEATURE_MODULES = {
    "IdentityFeature": "kestrel_sovereign.features.identity.feature",
    "SecurityFeature": "kestrel_sovereign.features.security.feature",
    "PeersFeature": "kestrel_sovereign.features.peers.feature",
    "ConstitutionFeature": "kestrel_sovereign.features.constitution",
    # The single generic `wait` tool lives in its own mandatory feature so it
    # is always present — independent of optional features like Tasks/Talon
    # that register waitable providers (#1860 clean cutover).
    "WaitFeature": "kestrel_sovereign.features.wait.feature",
}
MANDATORY_FEATURES = frozenset(MANDATORY_FEATURE_MODULES)


def default_host_port(*, environ: Optional[Mapping[str, str]] = None) -> int:
    """The host port when nothing names one.

    :data:`DEFAULT_HOST_PORT`, unless :data:`TEST_SESSION_HOST_PORT_ENV` is set
    in ``environ`` (this process's environment by default): then the test
    session's port.

    Raises:
        ValueError: The variable is set to something that is not a host port,
            or to the production default. Falling back would put the test
            session back on :8888, which is what the seam exists to prevent.
    """
    source = os.environ if environ is None else environ
    configured = source.get(TEST_SESSION_HOST_PORT_ENV)
    if configured is None:
        return DEFAULT_HOST_PORT
    try:
        port = int(configured)
    except ValueError:
        port = None
    if (
        port is None
        or not MIN_HOST_PORT <= port <= MAX_HOST_PORT
        or port == DEFAULT_HOST_PORT
    ):
        raise ValueError(
            f"{TEST_SESSION_HOST_PORT_ENV}={configured!r} must name a port in "
            f"{MIN_HOST_PORT}-{MAX_HOST_PORT} other than the production "
            f"default {DEFAULT_HOST_PORT} (#4605)"
        )
    return port


class HostConfig(BaseModel):
    """Configuration for the Kestrel Host."""

    port: int = Field(
        default_factory=default_host_port,
        description="Port for the host UI/API",
        ge=MIN_HOST_PORT,
        le=MAX_HOST_PORT,
    )
    bind: str = Field(
        default=DEFAULT_HOST_BIND,
        description="Interface to bind to (0.0.0.0 for all interfaces)",
    )
    features: dict[str, dict[str, Any]] = Field(
        default_factory=dict,
        description=(
            "Host-scoped feature configuration keyed by feature name. Each "
            "mapping is forwarded through the public HostContext config seam."
        ),
    )

    @field_validator("features")
    @classmethod
    def validate_feature_config_names(
        cls, value: dict[str, dict[str, Any]]
    ) -> dict[str, dict[str, Any]]:
        """Keep extension keys distinct from Sovereign's host metadata seam."""

        reserved = {
            "agents",
            "host_bind",
            "host_port",
            HOST_CONFIG_KEY,
        }
        conflicts = sorted(set(value) & reserved)
        if conflicts:
            raise ValueError(
                "host feature configuration uses reserved key(s): "
                + ", ".join(conflicts)
            )
        return value


class LocalAgentConfig(BaseModel):
    """Configuration for a local agent managed by this host."""

    data_dir: Path = Field(
        description="Path to agent's data directory (contains kestrel_prime.db)"
    )
    port: int = Field(
        description="Port for this agent's API",
        ge=1024,
        le=65535,
    )
    autostart: bool = Field(
        default=True,
        description="Start this agent when the host starts",
    )
    identity_export_dir: Optional[Path] = Field(
        default=None,
        description=(
            "Optional per-agent identity export directory. Relative paths "
            "are resolved below this agent's data_dir."
        ),
    )
    constitution_source_descriptor: Optional[Path] = Field(
        default=None,
        description=(
            "Optional absolute path of a Sovereign-signed governing "
            "constitution source descriptor (#2553). When omitted, "
            "KESTREL_CONSTITUTION_SOURCE_DESCRIPTOR_PATH applies; when "
            "neither is set, the packaged constitution governs."
        ),
    )
    features: Optional[List[str]] = Field(
        default=None,
        description=(
            "Allowed feature class names for this agent. "
            "Sovereign-approved runtime enablement can add features to this startup list. "
            "If None, discovered features that do not require explicit selection are loaded. "
            "Mandatory features (Identity, Security, Peers, Constitution, Wait) "
            "are always loaded regardless of this list."
        ),
    )
    semantic_inference: Optional[dict[str, Any]] = Field(
        default=None,
        description=(
            "Optional exact RDFS/OWL 2 RL materialization profile for this "
            "agent. The profile is parsed at agent initialization, where "
            "invalid operator approval fails startup."
        ),
    )
    semantic_maintenance: Optional[dict[str, Any]] = Field(
        default=None,
        description=(
            "Optional bounded validation/audit budget for this agent's "
            "post-consolidation semantic maintenance."
        ),
    )
    semantic_capabilities: Optional[dict[str, Any]] = Field(
        default=None,
        description=(
            "Optional exact stable or all-or-nothing experimental RDF 1.2, "
            "SPARQL 1.2, and SHACL 1.2 selection for this agent. Invalid, "
            "partial, or unavailable draft pins fail startup."
        ),
    )

    @field_validator("data_dir", mode="before")
    @classmethod
    def coerce_data_dir(cls, v: Union[str, Path]) -> Path:
        """Convert string to Path (preserves relative paths)."""
        return Path(v)

    @field_validator("identity_export_dir", mode="before")
    @classmethod
    def coerce_identity_export_dir(
        cls,
        value: Optional[Union[str, Path]],
    ) -> Optional[Path]:
        """Convert an optional export override while preserving relativity."""

        return None if value is None else Path(value)

    @field_validator("constitution_source_descriptor", mode="before")
    @classmethod
    def coerce_constitution_source_descriptor(
        cls,
        value: Optional[Union[str, Path]],
    ) -> Optional[Path]:
        """Require an absolute descriptor path.

        The descriptor is operator configuration that decides which bytes
        govern the agent. Resolving a relative path against the process CWD
        (or the agent's own writable data directory) would let the launch
        location, or the agent itself, choose it.
        """

        if value is None:
            return None
        path = Path(value).expanduser()
        if not path.is_absolute():
            raise ValueError(
                "constitution_source_descriptor must be an absolute path to "
                "an operator-owned, Sovereign-signed descriptor file"
            )
        return path

    def resolve_data_dir(self, base_dir: Optional[Path] = None) -> Path:
        """Resolve this agent's data root using the runtime project base."""

        if base_dir is None:
            resolved = self.data_dir.expanduser().resolve()
        else:
            resolved = (base_dir / self.data_dir.expanduser()).resolve()
        return guard_storage_path(resolved, source="agent data_dir")

    def resolve_identity_export_dir(
        self,
        base_dir: Optional[Path] = None,
    ) -> Optional[Path]:
        """Resolve the optional override, relative to this agent's data root."""

        if self.identity_export_dir is None:
            return None
        configured = self.identity_export_dir.expanduser()
        if configured.is_absolute():
            resolved = configured.resolve()
        else:
            resolved = (self.resolve_data_dir(base_dir) / configured).resolve()
        return guard_storage_path(resolved, source="agent identity_export_dir")

    def resolve_effective_identity_export_dir(
        self,
        base_dir: Optional[Path] = None,
    ) -> Path:
        """The identity export directory this agent actually runs with.

        The configured override, or the agent's data directory when there is
        none. The in-process manager, the process launcher (which hands it to
        the child as ``KESTREL_IDENTITY_EXPORT_DIR``) and configuration
        validation all use this one resolution.
        """

        return self.resolve_identity_export_dir(base_dir) or self.resolve_data_dir(base_dir)

    def validate_runtime(self, base_dir: Optional[Path] = None) -> list[str]:
        """Validate that data_dir exists and contains a database.

        Called by the process manager before starting an agent,
        NOT at config parse time (so you can pre-configure agents
        before running inception).

        Args:
            base_dir: Base directory to resolve relative data_dir against.
                      If None, resolves against CWD (for backward compat).

        Returns:
            List of error messages (empty if valid).
        """
        errors = []
        resolved = self.resolve_data_dir(base_dir)
        if not resolved.exists():
            errors.append(f"Agent data directory does not exist: {resolved}")
        elif not resolved.is_dir():
            errors.append(f"Agent data_dir must be a directory: {resolved}")
        elif not (resolved / "kestrel_prime.db").exists():
            errors.append(
                f"Agent data directory missing kestrel_prime.db: {resolved}\n"
                f"Create an agent first with: kestrel create {self.data_dir.name}"
            )
        return errors


class RemoteAgentConfig(BaseModel):
    """Configuration for a remote agent (not managed by this host)."""

    url: str = Field(
        description="URL of the remote agent's API endpoint"
    )

    @field_validator("url")
    @classmethod
    def validate_url(cls, v: str) -> str:
        """Validate URL format."""
        if not v.startswith(("http://", "https://")):
            raise ValueError(f"Remote agent URL must start with http:// or https://: {v}")
        return v


def registered_agent_name(agents: Mapping[str, Any], name: str) -> Optional[str]:
    """The entry in ``agents`` that names the same agent as ``name``, or None.

    Compared without case, as the host's roster checks compare names: the
    registry is the routing namespace, and on a case-insensitive filesystem
    ``agent_data/Emma`` and ``agent_data/emma`` are one directory.
    """
    folded = name.casefold()
    return next((existing for existing in agents if existing.casefold() == folded), None)


#: A TOML key that needs no quotes.
_BARE_TOML_KEY = re.compile(r"[A-Za-z0-9_-]+")


def _agents_table_header(name: str) -> str:
    """The ``[agents.<name>]`` header naming an entry, quoted when TOML needs it."""
    key = name if _BARE_TOML_KEY.fullmatch(name) else json.dumps(name, ensure_ascii=False)
    return f"[agents.{key}]"


class AgentAlreadyRegisteredError(ValueError):
    """The registry already has an entry for the agent being added (#4599).

    Adding over it would replace the entry with one built from scratch, which
    drops the operator's settings in it. Losing its ``features`` list is the
    dangerous part: an entry without one loads every feature.
    """

    def __init__(self, name: str, existing: str, path: Path):
        self.name = name
        self.existing = existing
        self.path = path
        same_agent = (
            ""
            if existing == name
            else f", which names the same agent as {name!r} (agent names ignore case)"
        )
        super().__init__(
            f"{path} already has an entry {_agents_table_header(existing)}{same_agent}. "
            "Remove that entry, or choose another name. Creating the agent would "
            "replace the entry with one that drops its settings, and an entry "
            "without a `features` list loads every feature."
        )


def _registry_entry(agent: Union["LocalAgentConfig", "RemoteAgentConfig"]) -> dict:
    """One agent's table in ``multi_agent.toml``, as every writer renders it."""
    if isinstance(agent, RemoteAgentConfig):
        return {"url": agent.url}
    if not isinstance(agent, LocalAgentConfig):
        raise TypeError(f"not an agent configuration: {type(agent).__name__}")
    entry: dict[str, Any] = {
        "data_dir": str(agent.data_dir),
        "port": agent.port,
        "autostart": agent.autostart,
    }
    # A missing features key means "all features" on reload — dropping a
    # configured allowlist here would silently LIFT an agent's feature
    # restriction on the next boot (codex P1 on #2358: the create-agent
    # endpoint rewrites the whole file).
    if agent.features is not None:
        entry["features"] = list(agent.features)
    if agent.identity_export_dir is not None:
        entry["identity_export_dir"] = str(agent.identity_export_dir)
    # Dropping the descriptor on a rewrite would silently move the agent back
    # to the packaged source and Safe-Mode it (#2553).
    if agent.constitution_source_descriptor is not None:
        entry["constitution_source_descriptor"] = str(agent.constitution_source_descriptor)
    # Preserve an explicit disabled profile too: its presence is an operator
    # decision and must not fall back to a legacy per-agent TOML profile after
    # this config is rewritten.
    if agent.semantic_inference is not None:
        entry["semantic_inference"] = agent.semantic_inference
    if agent.semantic_maintenance is not None:
        entry["semantic_maintenance"] = agent.semantic_maintenance
    if agent.semantic_capabilities is not None:
        entry["semantic_capabilities"] = agent.semantic_capabilities
    return entry


def _write_registry(
    path: Path,
    write: Callable[[TextIO], None],
    *,
    newline: Optional[str] = None,
) -> None:
    """Replace the registry at ``path`` with what ``write`` puts in a text handle.

    Every writer of ``multi_agent.toml`` goes through here, so the file's
    link, owner, group and mode are kept however it is changed. ``newline``
    is the handle's (``""`` writes the text's line endings as they are).
    """
    # Save ATOMICALLY (codex P2 on #2358): writing the target in place
    # truncates it first — a failure mid-write (full disk, kill) leaves
    # multi_agent.toml empty/partial and the whole fleet unregistered on
    # the next boot. Write a sibling temp file and os.replace() it in.
    #
    # Write THROUGH symlinks (codex P2 round 9): os.replace on the link
    # path would swap the SYMLINK for a regular file, silently severing an
    # operator-managed config link — the in-place open('w') this replaced
    # followed the link. Resolve to the real target and replace that.
    if path.exists():
        path = path.resolve()
    # Ownership (codex P2 rounds 8-11): os.replace transfers the temp
    # file's owner onto the target, and uid can't be preserved without
    # root. When the file exists but ISN'T ours, write IN PLACE — that
    # keeps the inode, so owner/group/mode/ACLs all survive untouched;
    # the atomic strategy is reserved for files we own.
    try:
        if path.exists() and hasattr(os, "getuid") and path.stat().st_uid != os.getuid():
            with open(path, "w", encoding="utf-8", newline=newline) as f:
                write(f)
            logger.info(f"Saved multi_agent config to {path} (in-place: preserving foreign ownership)")
            return
    except OSError:
        pass  # stat/uid unavailable — fall through to the atomic path
    try:
        fd, tmp_path = tempfile.mkstemp(
            dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp"
        )
    except OSError:
        # The parent directory isn't writable but the FILE may be (a
        # group-writable config under an operator-owned directory) — the
        # in-place write this strategy replaced handled that fine. Fall
        # back to it: non-atomic, but strictly better than refusing to
        # persist at all (codex P2 round 10).
        with open(path, "w", encoding="utf-8", newline=newline) as f:
            write(f)
        logger.info(f"Saved multi_agent config to {path} (in-place: parent dir not writable)")
        return
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline=newline) as f:
            write(f)
        # mkstemp minted 0600 owned by this process — carrying that onto
        # the target would strip metadata an operator deliberately set
        # (codex P2 rounds 7-8):
        #   - EXISTING file: preserve its mode AND its group (another
        #     service account may read the config via group access);
        #     chown is best-effort — group changes need membership.
        #   - NEW file: derive from the process umask exactly like the
        #     plain open(..., 'w') this replaced (0666 & ~umask) — a
        #     hardcoded 0644 would bypass restrictive umasks and expose
        #     fleet topology / remote-agent URLs to other local users.
        try:
            if path.exists():
                st = path.stat()
                os.chmod(tmp_path, st.st_mode & 0o7777)
                try:
                    # uid preservation only works as root; gid works with
                    # membership — try both, degrade per-field (round 10).
                    os.chown(tmp_path, st.st_uid, st.st_gid)
                except (OSError, AttributeError):
                    try:
                        os.chown(tmp_path, -1, st.st_gid)
                    except (OSError, AttributeError):
                        pass  # non-POSIX or not a member of the group
            else:
                current_umask = os.umask(0)
                os.umask(current_umask)
                os.chmod(tmp_path, 0o666 & ~current_umask)
        except OSError:
            pass  # never fail the save over metadata
        os.replace(tmp_path, path)
    except BaseException:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise

    logger.info(f"Saved multi_agent config to {path}")


class MultiAgentConfig(BaseModel):
    """
    MultiAgent configuration - registry of agents managed by a Kestrel Host.

    Example multi_agent.toml:
    ```toml
    [host]
    port = 8888
    bind = "0.0.0.0"

    [agents.claw]
    data_dir = "agent_data/claw"
    port = 8801
    autostart = true

    [agents.testbot]
    data_dir = "agent_data/testbot"
    port = 8802
    autostart = false

    [agents.remote-agent]
    url = "https://remote-kestrel.example.com"
    ```
    """

    host: HostConfig = Field(
        default_factory=HostConfig,
        description="Host configuration",
    )
    agents: dict[str, Union[LocalAgentConfig, RemoteAgentConfig]] = Field(
        default_factory=dict,
        description="Agent configurations keyed by agent name",
    )

    @model_validator(mode="after")
    def validate_port_conflicts(self) -> "MultiAgentConfig":
        """Validate that no two local agents use the same port."""
        used_ports: dict[int, str] = {}

        # Check host port
        used_ports[self.host.port] = "host"

        # Check agent ports
        for name, config in self.agents.items():
            if isinstance(config, LocalAgentConfig):
                port = config.port
                if port in used_ports:
                    raise ValueError(
                        f"Port conflict: agent '{name}' and '{used_ports[port]}' "
                        f"both use port {port}"
                    )
                used_ports[port] = name

        return self

    @classmethod
    def from_file(
        cls,
        config_path: Union[str, Path],
        *,
        runtime_env: Optional[Mapping[str, str]] = None,
        runtime_base: Optional[Path] = None,
    ) -> "MultiAgentConfig":
        """
        Load multi_agent config from a TOML file.

        Args:
            config_path: Path to multi_agent.toml
            runtime_env: Environment used by the target runtime.
            runtime_base: Project base used by the target runtime to resolve
                relative agent paths. Defaults to the config file's parent.

        Returns:
            MultiAgentConfig instance

        Raises:
            FileNotFoundError: If config file doesn't exist
            ValueError: If config is invalid
        """
        path = Path(config_path)
        if not path.exists():
            raise FileNotFoundError(f"MultiAgent config not found: {path}")

        return cls.from_toml(
            path.read_text(encoding="utf-8"), source=path,
            runtime_env=runtime_env, runtime_base=runtime_base,
        )

    @classmethod
    def from_toml(
        cls,
        contents: str,
        *,
        source: Path,
        runtime_env: Optional[Mapping[str, str]] = None,
        runtime_base: Optional[Path] = None,
    ) -> "MultiAgentConfig":
        """Validate a captured TOML snapshot against its target runtime."""
        try:
            data = toml.loads(contents)
        except toml.TomlDecodeError as e:
            raise ValueError(f"Invalid TOML in {source}: {e}") from e

        # Parse host config
        host_data = data.get("host", {})
        if not isinstance(host_data, dict):
            raise ValueError(f"Invalid host table in {source}: expected a TOML table")
        host = HostConfig(**host_data)

        # Parse agent configs
        agents: dict[str, Union[LocalAgentConfig, RemoteAgentConfig]] = {}
        agents_data = data.get("agents", {})
        if not isinstance(agents_data, dict):
            raise ValueError(f"Invalid agents table in {source}: expected a TOML table")

        for name, agent_data in agents_data.items():
            if not isinstance(agent_data, dict):
                raise ValueError(
                    f"Invalid agent {name!r} in {source}: expected a TOML table"
                )
            if "url" in agent_data:
                # Remote agent
                agents[name] = RemoteAgentConfig(**agent_data)
            elif "data_dir" in agent_data:
                # Local agent
                agents[name] = LocalAgentConfig(**agent_data)
            else:
                raise ValueError(
                    f"Agent '{name}' must have either 'url' (remote) or "
                    f"'data_dir' + 'port' (local)"
                )

        config = cls(host=host, agents=agents)
        target_base = (
            source.parent.resolve(strict=False)
            if runtime_base is None
            else runtime_base.resolve(strict=False)
        )
        target_env = (
            spawned_agent_env(target_base)
            if runtime_env is None
            else runtime_env
        )
        config.validate_host_custody_paths(
            base_dir=target_base,
            runtime_env=target_env,
        )
        return config

    def validate_host_custody_paths(
        self,
        *,
        base_dir: Path,
        runtime_env: Optional[Mapping[str, str]] = None,
    ) -> None:
        """Reject agent-owned writable roots overlapping host-owned Hold state."""

        target_base = base_dir.resolve(strict=False)
        target_env = (
            spawned_agent_env(target_base)
            if runtime_env is None
            else runtime_env
        )
        host_control_dir = _host_control_directory(
            env=target_env,
            base_dir=target_base,
        )
        for name, agent in self.agents.items():
            if not isinstance(agent, LocalAgentConfig):
                continue
            self.validate_local_agent_host_custody(
                name,
                agent,
                base_dir=target_base,
                runtime_env=target_env,
            )

    @staticmethod
    def validate_local_agent_host_custody(
        name: str,
        agent: LocalAgentConfig,
        *,
        base_dir: Path,
        runtime_env: Optional[Mapping[str, str]] = None,
    ) -> None:
        """Reject one candidate before an agent-owned path can be created.

        Full configuration loading uses this same boundary, but dynamic and
        setup creation must invoke it *before* inception creates the candidate
        directory. Pydantic field validation alone has no target-runtime path
        context and therefore cannot enforce this custody relation.
        """

        target_base = base_dir.resolve(strict=False)
        target_env = (
            spawned_agent_env(target_base)
            if runtime_env is None
            else runtime_env
        )
        host_control_dir = _host_control_directory(
            env=target_env,
            base_dir=target_base,
        )
        agent_owned_paths = [
            ("data directory", agent.resolve_data_dir(target_base)),
        ]
        identity_export_dir = agent.resolve_identity_export_dir(target_base)
        if identity_export_dir is not None:
            agent_owned_paths.append(
                ("identity export directory", identity_export_dir)
            )
        for label, agent_owned_path in agent_owned_paths:
            if _paths_overlap(agent_owned_path, host_control_dir):
                raise ValueError(
                    f"Agent '{name}' {label} {agent_owned_path} overlaps host "
                    f"Hold custody at {host_control_dir}. Move the agent or set "
                    "KESTREL_HOST_DB_PATH to a dedicated non-overlapping path"
                )
        # The Sovereign identity record decides who the Sovereign is (#4586), so
        # no turn of this agent may be able to write it.
        from kestrel_sovereign.features.computer_use.policy import (
            load_computer_use_config,
            path_policy_from_config,
        )
        from kestrel_sovereign.verified_senders import (
            agent_owned_record_roots,
            configured_sender_identities_path,
            refuse_agent_owned_record_path,
        )

        computer_use = path_policy_from_config(
            load_computer_use_config(
                agent.resolve_data_dir(target_base) / "kestrel_prime.db"
            )
        )
        # The same roots the runtime check refuses, resolved under the
        # environment the agent will run with.
        refuse_agent_owned_record_path(
            configured_sender_identities_path(environ=target_env),
            agent=name,
            agent_owned=agent_owned_record_roots(
                data_dir=agent.resolve_data_dir(target_base),
                identity_export_override=agent.resolve_effective_identity_export_dir(
                    target_base
                ),
                env=target_env,
            ),
            computer_use_allow=computer_use.allow,
            computer_use_deny=computer_use.deny,
        )

    @classmethod
    def auto_discover(
        cls,
        base_dir: Union[str, Path] = AGENT_DATA_DIR,
        include_empty: bool = False,
        *,
        runtime_env: Optional[Mapping[str, str]] = None,
        project_base: Optional[Path] = None,
    ) -> "MultiAgentConfig":
        """
        Auto-discover agents from agent_data/* subdirectories.

        This is used as a fallback when no multi_agent.toml exists.
        Scans for directories containing kestrel_prime.db (or any subdirectory
        when include_empty=True) and assigns ports sequentially starting from 8801.

        Args:
            base_dir: Directory to scan for agents (default: agent_data/)
            include_empty: If True, include empty subdirectories (for fresh provisioning)

        Returns:
            MultiAgentConfig with auto-discovered agents
        """
        # The scan root is read before any agent path is resolved (and
        # guarded), so it is itself a storage path: the default is
        # cwd-relative and names whichever checkout launched the host.
        base_path = guard_storage_path(
            Path(base_dir), source="multi-agent auto-discovery root"
        )
        target_base = (
            project_base.resolve(strict=False)
            if project_base is not None
            else base_path.parent.resolve(strict=False)
        )
        target_env = (
            spawned_agent_env(target_base)
            if runtime_env is None
            else runtime_env
        )
        host_control_dir = _host_control_directory(
            env=target_env,
            base_dir=target_base,
        )
        agents: dict[str, LocalAgentConfig] = {}
        next_port = DEFAULT_AGENT_START_PORT

        if not base_path.is_dir():
            logger.warning(f"Agent data directory not found: {base_path}")
            return cls(host=HostConfig(), agents={})

        from kestrel_sovereign.spawn.authority_registry import (
            SpawnAuthorityRegistry,
        )

        registry = SpawnAuthorityRegistry(base_path.parent)
        # Scan subdirectories
        for subdir in sorted(base_path.iterdir()):
            if not subdir.is_dir():
                continue
            db_path = subdir / "kestrel_prime.db"
            # The supported multi-agent image keeps the host-owned Hold store
            # below the persistent agent-data volume. That directory is host
            # infrastructure, never an agent, even when include_empty=True is
            # selecting freshly provisioned agent directories.
            resolved_subdir = subdir.resolve(strict=False)
            collides_with_host_control = _paths_overlap(
                resolved_subdir,
                host_control_dir,
            )
            if collides_with_host_control:
                if db_path.exists():
                    raise ValueError(
                        f"Host control directory {subdir} collides with an "
                        f"existing agent database at {db_path}. Move that "
                        "agent directory or set KESTREL_HOST_DB_PATH to a "
                        "dedicated path outside agent_data before restarting"
                    )
                if paths_equal_by_filesystem_identity(
                    resolved_subdir,
                    host_control_dir,
                ):
                    continue
                raise ValueError(
                    f"Auto-discovered agent directory {subdir} overlaps host "
                    f"Hold custody at {host_control_dir}, but is not its exact "
                    "dedicated control directory. Move the agent or set "
                    "KESTREL_HOST_DB_PATH to a dedicated non-overlapping path"
                )
            if not db_path.exists() and not include_empty:
                continue
            candidate = LocalAgentConfig(
                data_dir=subdir,
                port=next_port,
                autostart=True,
            )
            # A spawned identity can reach disk before its final DID exists and
            # therefore before a signed authority witness can be written. The
            # host records that slot as pending before inception; auto-discovery
            # must honor the denial instead of treating its unsigned proposal as
            # a new root after a crash.
            if registry.pending_for_slot(child_name=subdir.name, config=candidate):
                continue
            if spawn_retirement_denies_startup(subdir):
                continue

            # Found an agent directory
            name = subdir.name
            agents[name] = candidate
            logger.info(f"Auto-discovered agent: {name} at {subdir} (port {next_port})")
            next_port += 1

        return cls(host=HostConfig(), agents=agents)

    @classmethod
    def load(
        cls,
        config_path: Optional[Union[str, Path]] = None,
        auto_discover_fallback: bool = True,
        *,
        runtime_env: Optional[Mapping[str, str]] = None,
        runtime_base: Optional[Path] = None,
    ) -> "MultiAgentConfig":
        """
        Load multi_agent config with auto-discovery fallback.

        Args:
            config_path: Path to multi_agent.toml (default: ./multi_agent.toml)
            auto_discover_fallback: If True and config doesn't exist, auto-discover agents
            runtime_env: Environment used by the target runtime.
            runtime_base: Project base used by the target runtime to resolve
                relative agent paths. Defaults to the config file's parent.

        Returns:
            MultiAgentConfig instance
        """
        if config_path is None:
            # The ambient default: a registry in whatever directory the
            # process runs from, which in an operator's checkout names the
            # operator's agents. An explicit path is the caller's choice.
            config_path = guard_storage_path(
                Path.cwd() / MULTI_AGENT_CONFIG_FILENAME,
                source=f"{MULTI_AGENT_CONFIG_FILENAME} in the current directory",
            )

        path = Path(config_path)

        if path.exists():
            logger.info(f"Loading multi_agent config from {path}")
            return cls.from_file(
                path,
                runtime_env=runtime_env,
                runtime_base=runtime_base,
            )

        if auto_discover_fallback:
            # Scan for agents relative to the config file's parent directory
            project_base = (
                path.parent if runtime_base is None else runtime_base
            ).resolve(strict=False)
            base_dir = project_base / AGENT_DATA_DIR
            logger.info(f"No multi_agent config found at {path}, auto-discovering agents in {base_dir}...")
            return cls.auto_discover(
                base_dir,
                runtime_env=runtime_env,
                project_base=project_base,
            )

        # No config and no auto-discovery
        logger.warning(f"No multi_agent config found at {path}")
        return cls(host=HostConfig(), agents={})

    def save(self, config_path: Optional[Union[str, Path]] = None) -> None:
        """
        Save multi_agent config to a TOML file.

        Writes the whole model, so the file's comments and formatting are not
        kept. To add one agent to an existing file, use :meth:`append_agent`.

        Args:
            config_path: Path to save to (default: ./multi_agent.toml)
        """
        if config_path is None:
            config_path = Path.cwd() / MULTI_AGENT_CONFIG_FILENAME

        path = Path(config_path)

        # Build TOML structure
        data = {
            "host": {
                "port": self.host.port,
                "bind": self.host.bind,
            },
            "agents": {
                name: _registry_entry(agent) for name, agent in self.agents.items()
            },
        }
        # Host-feature configuration is operator policy. Dropping it during a
        # create-agent rewrite would silently disable external host features on
        # the next restart, so preserve the complete validated mapping.
        if self.host.features:
            data["host"]["features"] = self.host.features

        _write_registry(path, lambda handle: toml.dump(data, handle))

    @classmethod
    def append_agent(
        cls,
        config_path: Union[str, Path],
        name: str,
        agent: Union[LocalAgentConfig, RemoteAgentConfig],
    ) -> None:
        """Add ``[agents.<name>]`` to the end of an existing registry file (#4599).

        :meth:`save` writes the whole model, which loses every comment, the
        operator's formatting, and any key the model does not carry. This
        appends the one new table instead: the file's current bytes are an
        exact prefix of what is written, in the file's own line endings.

        Checked as :meth:`check_append_agent` checks, against the file as it
        is when this runs, and written as :meth:`save` writes.

        Raises:
            FileNotFoundError: There is no file to append to.
            AgentAlreadyRegisteredError: The file already has an entry for
                the name.
            ValueError: As :meth:`check_append_agent`.
        """
        path = Path(config_path)
        text = cls._registry_text_with_agent(path, name, agent)
        _write_registry(path, lambda handle: handle.write(text), newline="")

    @classmethod
    def check_append_agent(
        cls,
        config_path: Union[str, Path],
        name: str,
        agent: Union[LocalAgentConfig, RemoteAgentConfig],
    ) -> None:
        """Raise what :meth:`append_agent` would raise now, writing nothing.

        For a caller that must refuse before work it cannot undo (inception)
        rather than after it.

        The file must not already have an entry for the name, compared
        without case (:func:`registered_agent_name`). The result is held to
        the file's readers: the host's parser and the TOML 1.0 standard must
        each read it as the current file plus exactly this entry, and
        :meth:`from_toml` must accept it. So the append can neither change
        what an existing entry means nor leave a file the next boot rejects.

        Raises:
            FileNotFoundError: There is no file to append to.
            AgentAlreadyRegisteredError: The file already has an entry for
                the name.
            ValueError: The file does not parse, or the result would not
                read as the file plus this entry, or would not load.
        """
        cls._registry_text_with_agent(Path(config_path), name, agent)

    @classmethod
    def _registry_text_with_agent(
        cls,
        path: Path,
        name: str,
        agent: Union[LocalAgentConfig, RemoteAgentConfig],
    ) -> str:
        """The registry at ``path`` with ``agent``'s table appended, checked."""
        # Bytes, decoded as they are: reading as text would translate CRLF.
        current = path.read_bytes().decode("utf-8")
        entry = _registry_entry(agent)
        newline = "\r\n" if "\r\n" in current else "\n"
        table = toml.dumps({"agents": {name: entry}}).replace("\n", newline)
        separator = newline if current and not current.endswith("\n") else ""
        text = current + separator + newline + table

        def not_the_file_plus_entry(reader: str) -> ValueError:
            return ValueError(
                f"Appending {_agents_table_header(name)} to {path} would not "
                f"read, under {reader}, as the file plus that one entry. Add "
                f"the entry by hand:\n{table}"
            )

        # The host reads the file with `toml`, which accepts documents TOML
        # 1.0 forbids (a table header extending an inline `agents = {...}`
        # table). Hold the result to both, so neither reads it differently.
        for parser, reader in ((toml, "the host's TOML parser"), (tomllib, "TOML 1.0")):
            try:
                expected = parser.loads(current)
            except ValueError as exc:  # TomlDecodeError / TOMLDecodeError
                raise ValueError(
                    f"{path} does not parse under {reader}: {exc}. Fix the file "
                    "before adding an agent to it."
                ) from exc
            agents = expected.setdefault("agents", {})
            if not isinstance(agents, dict):
                raise ValueError(f"Invalid agents table in {path}: expected a TOML table")
            existing = registered_agent_name(agents, name)
            if existing is not None:
                raise AgentAlreadyRegisteredError(name, existing, path)
            agents[name] = entry
            try:
                appended = parser.loads(text)
            except ValueError as exc:
                raise not_the_file_plus_entry(reader) from exc
            if appended != expected:
                raise not_the_file_plus_entry(reader)
        cls.from_toml(text, source=path)
        return text

    def get_local_agents(self) -> dict[str, LocalAgentConfig]:
        """Get only local agents."""
        return {
            name: config
            for name, config in self.agents.items()
            if isinstance(config, LocalAgentConfig)
        }

    def get_remote_agents(self) -> dict[str, RemoteAgentConfig]:
        """Get only remote agents."""
        return {
            name: config
            for name, config in self.agents.items()
            if isinstance(config, RemoteAgentConfig)
        }

    def get_autostart_agents(self) -> dict[str, LocalAgentConfig]:
        """Get local agents with autostart=True."""
        return {
            name: config
            for name, config in self.get_local_agents().items()
            if config.autostart
        }


def resolve_multi_agent_path(
    env: Mapping[str, str], *, base: Optional[Path] = None
) -> Path:
    """Compute the multi_agent.toml path a host should load (#868).

    The host's own decision (the server lifespan calls it), shared so that a
    caller reasoning about what a host loads asks this function instead of
    reimplementing it: the bug class it guards against (a demo run silently
    mounting live agents, a deploy gate judging agents the host does not
    load) is exactly where test-and-prod drift is dangerous.

    Decision matrix:

    ============================  =====================================
     Inputs                        Result
    ============================  =====================================
     KESTREL_MULTI_AGENT_CONFIG    Honour it verbatim (operator opted in
       set                          to a specific path)
     KESTREL_DEMO_SERVER=1 + no    Refuse to auto-mount the project-root
       explicit config + the       ``multi_agent.toml``.  Returns a path that
       default ``multi_agent.toml``    does not exist so the lifespan skips
       exists at the project       multi-agent setup.  This is the
       root                        guard that would have stopped the
                                   #867 wipe.
     anything else                 Use the default path (the lifespan's
                                   ``.exists()`` check handles missing
                                   files; production behaviour preserved).
    ============================  =====================================

    Args:
        env: Mapping of environment variables.  Pass ``os.environ`` in
            production; tests pass a plain ``dict``.
        base: The directory the host runs in. None (the server's own call)
            means this process's working directory, and a relative result
            stays relative to it. Otherwise a relative result is joined to
            ``base``, where a host launched there would read it.

    Returns:
        :class:`pathlib.Path` the lifespan should attempt to load.  The
        caller still uses ``.exists()`` to decide whether to enter
        multi-agent mode.
    """
    configured = runtime_path_env(
        MULTI_AGENT_CONFIG_ENV, MULTI_AGENT_CONFIG_FILENAME, environ=env, base=base
    )
    multi_agent_path = Path(configured) if base is None else Path(base) / configured
    demo_server_env = env.get("KESTREL_DEMO_SERVER", "").lower() in (
        "1", "true", "yes",
    )
    multi_agent_explicit = MULTI_AGENT_CONFIG_ENV in env
    if demo_server_env and not multi_agent_explicit and multi_agent_path.exists():
        logger.warning(
            "[demo-server] KESTREL_DEMO_SERVER=1 with no explicit "
            "KESTREL_MULTI_AGENT_CONFIG — refusing to auto-mount %s.  "
            "A demo server must not silently load live agents.  Pass "
            "KESTREL_MULTI_AGENT_CONFIG=<path> explicitly to opt in.",
            multi_agent_path,
        )
        return Path("/dev/null/multi_agent-disabled")
    return multi_agent_path


def host_registry_path(
    env: Mapping[str, str], base: Path, *, selected_path: Optional[Path] = None,
) -> Path:
    """The registry file a multi-agent host running in ``base`` with ``env`` reads.

    The file :func:`resolve_multi_agent_path` selects when it exists, else
    ``multi_agent.toml`` in ``base``. Either may be absent, in which case
    :func:`load_host_registry` auto-discovers agents below ``base``.
    ``selected_path`` reuses a path the server already resolved for this
    startup, so roster selection does not depend on a second environment read.
    """
    base = Path(base)
    selected = (
        resolve_multi_agent_path(env, base=base)
        if selected_path is None else Path(selected_path)
    )
    if not selected.is_absolute():
        selected = base / selected
    if not selected.exists():
        # The server asks ``load`` for its default here: ``multi_agent.toml``
        # in its working directory, which is ``base``.
        selected = guard_storage_path(
            base / MULTI_AGENT_CONFIG_FILENAME,
            source=f"{MULTI_AGENT_CONFIG_FILENAME} in the host's directory",
        )
    return selected


def load_host_registry(env: Mapping[str, str], base: Path) -> MultiAgentConfig:
    """The registry a multi-agent host running in ``base`` with ``env`` loads.

    The server lifespan's load, for a host whose working directory is
    ``base`` (``kestrel start`` launches it in the project directory): the
    file :func:`host_registry_path` selects, else the agents auto-discovered
    below ``base``. Relative agent paths resolve against ``base`` whichever
    file names them, so a registry kept outside the project
    (``KESTREL_MULTI_AGENT_CONFIG``) still places agent data in the project.

    For a caller that must judge the agents a restarted host would load (a
    deploy gate, its liveness check), not whatever the project's default file
    names.

    Raises:
        OSError, ValueError: As :meth:`MultiAgentConfig.load`.
    """
    base = Path(base)
    return MultiAgentConfig.load(
        host_registry_path(env, base),
        auto_discover_fallback=True,
        runtime_env=env,
        runtime_base=base,
    )


def launched_host_registry(
    project_dir: Path, *, env: Optional[Mapping[str, str]] = None
) -> MultiAgentConfig:
    """The registry the host ``kestrel start`` launches in ``project_dir`` loads.

    The one registry every lifecycle path names its agents from (#3832):
    ``kestrel start`` and ``kestrel terminate`` find an agent in it, and the
    deploy gates and their liveness checks judge the databases its agents
    open. Two registries would let a named restart stop and start an agent
    whose database no gate read. ``kestrel start`` launches the host with the
    project as its working directory and
    :func:`~kestrel_sovereign.paths.spawned_agent_env` as its environment, so
    this is :func:`load_host_registry` with both. ``env`` is that environment
    when the caller has already built it.

    Raises:
        OSError, ValueError: As :meth:`MultiAgentConfig.load`.
    """
    project_dir = Path(project_dir)
    return load_host_registry(
        spawned_agent_env(project_dir) if env is None else env, project_dir
    )
