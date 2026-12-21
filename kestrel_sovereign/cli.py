"""
Unified Kestrel CLI for host and agent management.

This is the single entry point for managing the Kestrel Host and all agents.
It subsumes main.py's interactive chat into `kestrel shell <name>`.

Commands:
    kestrel start                  # start all agents in-process (default)
    kestrel start <name>           # start just one agent (standalone process)
    kestrel stop <name>            # cooperatively stop one agent's work
    kestrel stop --all             # cooperatively stop all in-flight work
    kestrel terminate              # terminate everything (agents first, then host)
    kestrel terminate <name>       # terminate one agent process
    kestrel status                 # table: host + all agents with ports, PIDs, status
    kestrel logs <name>            # tail agent logs (or "host" for host logs)
    kestrel list                   # list multi_agent agents, ports, data dirs
    kestrel create <name>          # inception: generate DID, create agent folder, add to multi_agent.toml
    kestrel shell <name>           # interactive CLI chat (what main.py does today)
    kestrel health                 # run health check
    kestrel identity harden-exports  # privatize eligible legacy identity exports
    kestrel config <agent_dir>     # show/edit agent config
    kestrel deploy <profile>       # deploy agent to Cloud Run / Azure Container Apps
    kestrel verify-install [TESTS...]  # run the 5-test clean-install matrix in throwaway venvs
    kestrel demo run <name>        # run a demo against an isolated demo agent
    kestrel agent docker create    # create a Docker-isolated agent (KESTREL_DATA_KEY rail)
    kestrel agent docker chat      # interactive chat with a Docker-isolated agent
    kestrel agent docker retire    # retire a Docker-isolated agent
    kestrel docker remote build    # build the lightweight remote-LLM image
    kestrel docker remote run      # run the lightweight remote-LLM container
    kestrel docker build <preset>  # build a Cloud-Build / GCR specialty image
    kestrel ipfs {build,deploy,pin}    # self-hosted IPFS node lifecycle (Kubo + GCS)
    kestrel runpod {deploy,status,stop,kill}   # RunPod GPU pod lifecycle (LoRA training)
"""

import argparse
import asyncio
import json
import os
import subprocess
import sys
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Dict, Optional

from kestrel_sovereign import __version__
from kestrel_sovereign.hold import HoldTurnRefusal
from kestrel_sovereign.paths import load_project_env, spawned_agent_env
from kestrel_sovereign.multi_agent.config import (
    MultiAgentConfig,
    LocalAgentConfig,
    MULTI_AGENT_CONFIG_FILENAME,
    DEFAULT_AGENT_START_PORT,
)
from kestrel_sovereign.multi_agent.process_manager import ProcessManager


# Tokens that terminate an interactive `kestrel shell` session. Matched
# case-insensitively against the *trimmed* input — typing "  EXIT  " is
# the same as typing "/exit". Both ``_run_shell`` (local in-process) and
# ``_run_http_shell`` (HTTP-routed) honor this same list so users don't
# have to remember which mode they're in. #658.
_SHELL_EXIT_TOKENS = frozenset({"!quit", "/exit", "exit", "quit", "q", ":q"})
_SHELL_EXIT_HINT = (
    "Type !quit, /exit, exit, quit, or q to leave the shell."
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _get_project_dir() -> Path:
    """Get the project root directory.

    Delegates to :func:`kestrel_sovereign.paths.project_dir`, which honours
    ``KESTREL_HOME``, walks up from CWD looking for marker files
    (``multi_agent.toml``, ``kestrel.toml``, ``.env``), and falls back to
    ``~/.kestrel`` for pip-installed users with no project in CWD. Crucially,
    this no longer returns ``site-packages/`` when the package is pip-installed
    — that was silent data loss on ``pip install --upgrade``.
    """
    from kestrel_sovereign.paths import project_dir

    return project_dir()


def _apply_target_data_key_custody(project_dir: Path) -> Optional[str]:
    """Resolve the single effective ``KESTREL_DATA_KEY`` for this target home
    and make it authoritative in the process, mirroring the wizard ``keys`` step
    (#2468).

    Used by the CLI paths that can reach inception **without** running the keys
    step — chiefly ``kestrel create`` (never runs it). It previously relied on
    the import-time ``load_dotenv()`` in ``inception_service``; with that removed
    it lost all ``.env`` awareness, so inception could fail or encrypt with the
    wrong key.

    Loads the target home's non-key environment first (so an existing
    ``KESTREL_DID_WEB_DOMAIN`` etc. is honored, not overwritten) — but *excludes*
    the data key from that pre-load so a stale persisted value can't mask an
    exported⇄persisted conflict — then funnels the data key through the shared
    ``ensure_effective_data_key`` primitive: it persists (round-trip-verified)
    and exports the one effective key, generating a fresh one if the home has
    none. Returns an error message to refuse on (conflict / invalid / non
    round-trippable material) — the same custody block the keys step raises — or
    ``None`` on success, at which point ``os.environ[KESTREL_DATA_KEY]`` holds
    exactly the key persisted in the target ``.env`` (encrypt-key == persist-key).
    """
    from kestrel_sovereign.setup.steps.keys import (
        DATA_KEY_ENV,
        ensure_effective_data_key,
    )

    load_project_env(project_dir, exclude=(DATA_KEY_ENV,))
    _, conflict, _, _ = ensure_effective_data_key(
        project_dir / ".env", generate_if_missing=True
    )
    return conflict


def cmd_list(args) -> int:
    """List all agents in multi_agent."""
    project_dir = _get_project_dir()
    multi_agent = MultiAgentConfig.load(project_dir / MULTI_AGENT_CONFIG_FILENAME)

    local_agents = multi_agent.get_local_agents()
    remote_agents = multi_agent.get_remote_agents()

    if not local_agents and not remote_agents:
        print("No agents configured")
        print("Create one: kestrel create <name>")
        return 0

    if local_agents:
        print(f"  {'NAME':12} {'PORT':>6}   {'DATA DIR':30} {'AUTOSTART'}")
        for name, cfg in local_agents.items():
            autostart_str = "autostart" if cfg.autostart else "manual"
            print(f"  {name:12} {cfg.port:>6}   {str(cfg.data_dir):30} {autostart_str}")

    if remote_agents:
        print(f"\n  {'NAME':12} {'URL'}")
        for name, cfg in remote_agents.items():
            print(f"  {name:12} {cfg.url}")

    return 0


def cmd_create(args) -> int:
    """Create a new agent via inception (thin wrapper over the agent step)."""
    from kestrel_sovereign.constitution.emancipation import (
        EmancipationConfigError,
        parse_emancipation_block,
    )
    from kestrel_sovereign.setup.steps.agent import create_agent, plan_registration
    from kestrel_sovereign.setup.toml_file import read_toml

    project_dir = _get_project_dir()

    name = args.name
    agent_data_dir = project_dir / "agent_data" / name

    if (agent_data_dir / "kestrel_prime.db").exists():
        print(f"Agent '{name}' already exists at {agent_data_dir}")
        return 1

    # The data dir is not the only record of an agent: its multi_agent.toml
    # entry is the operator's, and may outlive a data dir moved aside (#4599).
    # Refuse a name the file already has an entry for HERE, before the data
    # key below is resolved and persisted, so a refused create writes nothing.
    # create_agent checks again before inception.
    # RuntimeError: with no multi_agent.toml the registry is auto-discovered,
    # and the spawn witness refuses a slot it cannot name (ambiguous pending
    # reservations, spawn/authority_registry.py).
    try:
        plan_registration(
            name=name, project_dir=project_dir, port=args.port, autostart=True,
        )
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"Cannot create agent '{name}': {exc}", file=sys.stderr)
        return 1

    # inception_service no longer loads .env at import time (that leaked the
    # current-directory key into os.environ and could encrypt with the wrong
    # KESTREL_DATA_KEY — #2468). Resolve the *resolved target home's* effective
    # data key deliberately, mirroring the wizard keys step: refuse a split
    # brain (exported key A ⇄ persisted key B) before inception rather than
    # encrypt with one key while the home persists another. This runs only
    # after the already-exists guard — an existing agent aborts before any
    # key resolution, since no inception (and no encryption) will occur.
    custody_error = _apply_target_data_key_custody(project_dir)
    if custody_error:
        print(custody_error, file=sys.stderr)
        return 1

    # Pick up any [emancipation] block authored in kestrel.toml so the
    # CLI path anchors the same contract the wizard would. Without this
    # an authored contract is silently ignored at inception.
    contract = None
    kestrel_toml = project_dir / "kestrel.toml"
    if kestrel_toml.exists():
        try:
            contract = parse_emancipation_block(read_toml(kestrel_toml))
        except EmancipationConfigError as exc:
            print(f"[emancipation] block in kestrel.toml is invalid: {exc}")
            print("Inception aborted to avoid anchoring an unsigned contract.")
            return 1

    is_test_instance = bool(getattr(args, "test", False))
    suffix = " (test instance)" if is_test_instance else ""
    print(f"\U0001F985 Creating new Kestrel agent: {name}{suffix}")
    if contract is not None and contract.enabled:
        print("   Amendment VIII active \u2014 Sovereign-authored contract will be anchored.")

    try:
        result = create_agent(
            name=name,
            project_dir=project_dir,
            agent_data_root=project_dir / "agent_data",
            autostart=True,
            port=args.port,
            emancipation_contract=contract,
            is_test_instance=is_test_instance,
        )
    except Exception as exc:  # noqa: BLE001 \u2014 surface inception failure verbatim
        print(f"Inception failed: {exc}")
        return 1

    print(f"   DID: {result.did or '(unknown)'}")
    print(f"   Data dir: agent_data/{name}/")
    print(f"   Port: {result.port} (next available)")
    print(f"   Added to {MULTI_AGENT_CONFIG_FILENAME}")
    print(f"\u2705 Agent created. Start with: kestrel start {name}")
    return 0


def _detect_running_agent_server(
    agent_name: str,
    agent_cfg: LocalAgentConfig,
    multi_agent: MultiAgentConfig,
    *,
    operator_api_key: str = "",
    operator_api_keys: tuple[str, ...] = (),
    ask_api_key: str | None = None,
) -> Optional[tuple[str, str]]:
    """Probe for a running server that hosts this agent.

    Returns ``(base_url, api_key)`` if found — where ``base_url`` is what
    the shell should POST ``/api/agent/invoke`` against — or ``None`` if no
    server is up for this agent. Caller uses ``None`` to fall back to
    the local in-process shell.

    Tries two candidates in order, matching the two modes ``kestrel start``
    supports:

    1. **Standalone / subprocess mode** — agent runs on its own port
       (``agent_cfg.port``). Base URL is that port's root; no path prefix.
    2. **In-process multi-agent mode** — all agents share the host port
       (``multi_agent.host.port``) under ``/api/agents/{name}/``. Base URL is
       host:port + that prefix.

    Health probes use ``GET /health`` (public, no auth). A standalone process
    may still expose its localhost bootstrap endpoint, but an in-process fleet
    host must be probed with the operator key resolved locally from the same
    project environment used to launch it. A managed peer can also reach
    loopback, so fetching the fleet host's sovereign key over HTTP would erase
    the transport/authority boundary.
    """
    import httpx

    fleet_api_keys = tuple(
        dict.fromkeys(
            key
            for key in (*operator_api_keys, operator_api_key)
            if isinstance(key, str) and key
        )
    )
    candidates = [
        (f"http://localhost:{agent_cfg.port}", ""),
        (
            f"http://localhost:{multi_agent.host.port}",
            f"/api/agents/{agent_name}",
        ),
    ]
    for origin, prefix in candidates:
        try:
            health = httpx.get(f"{origin}/health", timeout=1.0)
        except httpx.RequestError:
            continue
        if health.status_code != 200:
            continue
        if ask_api_key is not None:
            # The explicit ask credential owns both discovery and invocation.
            # A public health response cannot attest that this key works.
            try:
                info = httpx.get(
                    f"{origin}{prefix}/api/agent/info",
                    timeout=2.0,
                    headers={"X-API-Key": ask_api_key},
                )
            except httpx.RequestError:
                continue
            if info.status_code == 200:
                return (f"{origin}{prefix}", ask_api_key)
            continue
        api_key = ""
        if not prefix:
            try:
                key_resp = httpx.get(f"{origin}/api/auth/key", timeout=2.0)
            except httpx.RequestError:
                continue
            if key_resp.status_code != 200:
                # A ProcessManager child is intentionally transport-only: its
                # public health endpoint can answer on the configured agent
                # port, but it cannot bootstrap an operator credential. Keep
                # probing so the fleet host remains discoverable.
                continue
            try:
                api_key = key_resp.json().get("key", "") or ""
            except ValueError:
                api_key = ""
            if not api_key:
                continue
            return (origin, api_key)

        # Fleet bootstrap is deliberately disabled. The CLI is an operator
        # process and must arrive with an out-of-band project credential. Try
        # both supported launch precedences: direct server startup keeps an
        # exported value, while ``kestrel start`` lets the project file win.
        for candidate_key in fleet_api_keys:
            try:
                scoped = httpx.get(
                    f"{origin}{prefix}/health",
                    timeout=1.0,
                    headers={"X-API-Key": candidate_key},
                )
            except httpx.RequestError:
                continue
            if scoped.status_code == 200:
                return (f"{origin}{prefix}", candidate_key)
    return None


def _operator_api_keys(project_dir: Path) -> tuple[str, ...]:
    """Resolve credentials for both supported fleet-host launch paths."""
    from kestrel_sovereign.auth import normalize_api_key

    candidates: list[str] = []
    # server.py loads the project file with ``override=False`` when launched
    # directly, so the exported credential is the first candidate.
    if "KESTREL_API_KEY" in os.environ:
        exported = normalize_api_key(os.environ.get("KESTREL_API_KEY")) or ""
        if exported:
            candidates.append(exported)
    # ProcessManager deliberately applies the opposite precedence. Retain the
    # file-selected key as a fallback and let the authenticated health probe
    # identify which launch path owns the live host.
    launched = normalize_api_key(
        spawned_agent_env(project_dir).get("KESTREL_API_KEY")
    ) or ""
    if launched and launched not in candidates:
        candidates.append(launched)
    return tuple(candidates)


# Default read timeout (seconds) for talking to a running agent. An agentic
# turn can fan out into several provider round-trips + tool executions (a
# Codex/openai:plan turn alone carries a ~300s server-side watchdog), so the
# old hardcoded 600s flat timeout would abort a legitimately-long turn. The
# read timeout is configurable via ``KESTREL_ASK_TIMEOUT_SECONDS``; connect /
# write / pool stay short so a dead server still fails fast.
_DEFAULT_ASK_READ_TIMEOUT = 1800.0


def _agent_http_timeout(read_override: Optional[float] = None):
    """``httpx.Timeout`` for agent calls: fast connect, long (configurable) read.

    Precedence for the read timeout: explicit ``read_override`` (e.g. the
    ``--timeout`` flag) > ``KESTREL_ASK_TIMEOUT_SECONDS`` env > default. A
    value <= 0 disables the read timeout (wait indefinitely) for very long
    batch turns.
    """
    import httpx

    read = read_override
    if read is None:
        env = os.environ.get("KESTREL_ASK_TIMEOUT_SECONDS", "").strip()
        try:
            read = float(env) if env else _DEFAULT_ASK_READ_TIMEOUT
        except ValueError:
            read = _DEFAULT_ASK_READ_TIMEOUT
    read_timeout = None if read is not None and read <= 0 else read
    return httpx.Timeout(read_timeout, connect=10.0, write=30.0, pool=10.0)


def _run_http_shell(
    agent_name: str,
    base_url: str,
    api_key: str,
) -> int:
    """Interactive chat loop that POSTs to a running agent's HTTP API.

    Used when ``_detect_running_agent_server`` finds a live server for
    the named agent. The in-process shell (``_run_shell``) is only used
    as a fallback when no server is running — see #654.
    """
    import httpx

    print(f"✅ Connected to running agent at {base_url}")
    print(f"   Agent: {agent_name}")
    print(f"   {_SHELL_EXIT_HINT}")

    headers = {"X-API-Key": api_key} if api_key else {}
    with httpx.Client(base_url=base_url, headers=headers,
                      timeout=_agent_http_timeout()) as client:
        while True:
            try:
                user_input = input("\n> ")
            except (EOFError, KeyboardInterrupt):
                print()
                break
            stripped = user_input.strip()
            if not stripped:
                continue
            if stripped.lower() in _SHELL_EXIT_TOKENS:
                break
            try:
                resp = client.post("/api/agent/invoke", json={"input": user_input})
            except httpx.RequestError as e:
                print(f"\nConnection error: {e}")
                continue
            if resp.status_code != 200:
                print(f"\nHTTP {resp.status_code}: {resp.text[:200]}")
                continue
            try:
                body = resp.json()
            except ValueError:
                print(f"\nKestrel returned non-JSON response: {resp.text[:200]}")
                continue
            print(f"\nKestrel: {body.get('response', '')}")
    return 0


def cmd_shell(args) -> int:
    """Interactive CLI chat. Routes to a running server when one is up
    for this agent; falls back to an in-process agent instance if not.
    """
    project_dir = _get_project_dir()
    # The in-process fallback builds a whole agent here — its own LLMService,
    # its own storage — so this command needs the home's environment, and it
    # used to get it as a side effect of constructing that LLMService. That is
    # exactly the accident #2896 removed. Without it `KESTREL_DATA_KEY` is
    # absent (the key hierarchy has no `.env` fallback), the first encrypted
    # read raises, and the shell reports a decryption problem for what is an
    # env-loading regression.
    load_project_env(project_dir)
    multi_agent = MultiAgentConfig.load(project_dir / MULTI_AGENT_CONFIG_FILENAME)
    local_agents = multi_agent.get_local_agents()

    if args.name not in local_agents:
        print(f"Agent '{args.name}' not found in multi_agent config")
        print(f"Available agents: {', '.join(local_agents.keys()) or '(none)'}")
        return 1

    agent_cfg = local_agents[args.name]
    agent_dir = (project_dir / agent_cfg.data_dir).resolve()

    if not (agent_dir / "kestrel_prime.db").exists():
        print(f"Agent database not found at {agent_dir}")
        print(f"Create the agent first: kestrel create {args.name}")
        return 1

    # Extension loading (e.g., ElderlyExtension) is only supported in the
    # local-process shell because it mutates the live agent object. Skip
    # HTTP routing when the user passed --app so extensions still work.
    use_extension = bool(getattr(args, "app", None))
    if not use_extension:
        server = _detect_running_agent_server(
            args.name,
            agent_cfg,
            multi_agent,
            operator_api_keys=_operator_api_keys(project_dir),
        )
        if server is not None:
            base_url, api_key = server
            return _run_http_shell(args.name, base_url, api_key)

    # Fall back to in-process agent when no server is running (or when
    # an extension is requested — see comment above).
    from kestrel_sovereign.host_features.storage import (
        resolve_host_database_launch_context,
    )

    launch_env = spawned_agent_env(project_dir)
    # The in-process agent resolves its governing constitution source (#2553)
    # from this process's environment, where ``load_project_env`` above left an
    # exported value authoritative. The launcher and doctor resolve it from
    # ``launch_env``, where the project ``.env`` wins. A shell exporting
    # descriptor B while the file names A would audit B, or refuse the
    # per-agent/environment conflict, and put a healthy agent in Safe Mode.
    # Refuse before building the agent, as ``constitution reanchor`` does
    # (#3451): which setting governs is the operator's to settle.
    governance_conflict = _governance_env_conflict(launch_env)
    if governance_conflict is not None:
        print(
            _governance_env_conflict_error(
                governance_conflict,
                project_dir,
                "an in-process shell now would audit a source the agent does "
                "not, and could put a healthy agent in Safe Mode.",
            ),
            file=sys.stderr,
        )
        return 1

    # Resolve fleet custody from the same pre-agent launch environment used by
    # ProcessManager. Applying the selected agent root first would partition an
    # offline shell away from a Hold set through the normal host.
    hold_launch_context = resolve_host_database_launch_context(
        env=launch_env,
        base_dir=project_dir,
        project_root=project_dir,
    )
    return asyncio.run(
        _run_shell(
            agent_dir,
            args,
            host_database_launch_context=hold_launch_context,
            constitution_source_descriptor=agent_cfg.constitution_source_descriptor,
        )
    )


def _run_http_ask(
    agent_name: str,
    base_url: str,
    api_key: str,
    message: str,
    session_id: Optional[str],
    as_json: bool,
    timeout_seconds: Optional[float] = None,
) -> int:
    """One-shot POST to a running agent's HTTP API; print the reply.

    Non-interactive sibling of ``_run_http_shell`` — same endpoint, same
    auth, no REPL. Deliberately does NOT boot an in-process agent: the
    point of ``kestrel ask`` is talking to the *warm running* agent for
    scripting/validation; a cold in-process boot is the multi-minute trap
    this command exists to avoid (see #1287).
    """
    import httpx

    payload = {"input": message}
    if session_id:
        payload["session_id"] = session_id
    headers = {"X-API-Key": api_key} if api_key else {}
    try:
        with httpx.Client(base_url=base_url, headers=headers,
                          timeout=_agent_http_timeout(timeout_seconds)) as client:
            resp = client.post("/api/agent/invoke", json=payload)
    except httpx.RequestError as e:
        print(f"Connection error talking to '{agent_name}' at {base_url}: {e}",
              file=sys.stderr)
        return 1
    if resp.status_code != 200:
        print(f"HTTP {resp.status_code}: {resp.text[:300]}", file=sys.stderr)
        return 1
    try:
        body = resp.json()
    except ValueError:
        print(f"Non-JSON response: {resp.text[:300]}", file=sys.stderr)
        return 1
    if as_json:
        print(json.dumps(body))
    else:
        print(body.get("response", ""))
    return 0


def cmd_ask(args) -> int:
    """Send ONE message to an already-running agent and print its reply.

    Non-interactive, scriptable counterpart of ``kestrel shell``. Reuses
    the same server detection + ``/api/agent/invoke`` path. If no server
    hosts the agent it errors (non-zero) rather than cold-booting an
    in-process instance — that fallback is the latency trap ``ask`` is
    built to sidestep (#1287).
    """
    from kestrel_sovereign.auth import ASK_API_KEY_ENV, normalize_api_key

    ask_api_key = normalize_api_key(os.environ.get(ASK_API_KEY_ENV))
    if ASK_API_KEY_ENV in os.environ and ask_api_key is None:
        # Blank means withheld (withhold_ask_api_key) or a secret that failed
        # to load. Either way this process was meant to ask as a delegated
        # principal; falling back to the operator key would file its turn as
        # the Sovereign's (#4631).
        print(
            f"{ASK_API_KEY_ENV} is set but blank. A kestrel command or server "
            "withholds it from what it starts, or the secret did not load. "
            "Run `kestrel ask` from the session that holds the key, or unset "
            "the variable to ask with the operator key.",
            file=sys.stderr,
        )
        return 1

    project_dir = _get_project_dir()
    multi_agent = MultiAgentConfig.load(project_dir / MULTI_AGENT_CONFIG_FILENAME)
    local_agents = multi_agent.get_local_agents()

    if args.name not in local_agents:
        print(f"Agent '{args.name}' not found in multi_agent config", file=sys.stderr)
        print(f"Available agents: {', '.join(local_agents.keys()) or '(none)'}",
              file=sys.stderr)
        return 1

    agent_cfg = local_agents[args.name]
    server = _detect_running_agent_server(
        args.name,
        agent_cfg,
        multi_agent,
        operator_api_keys=_operator_api_keys(project_dir) if ask_api_key is None else (),
        ask_api_key=ask_api_key,
    )
    if server is None:
        if ask_api_key is not None:
            print(
                f"No running server accepted KESTREL_ASK_API_KEY for agent '{args.name}'.",
                file=sys.stderr,
            )
            return 1
        print(
            f"No running server hosts agent '{args.name}'. "
            f"`kestrel ask` only talks to a live agent — start it first "
            f"(`kestrel start {args.name}` or `kestrel start host`). "
            f"For an offline in-process session use `kestrel shell {args.name}`.",
            file=sys.stderr,
        )
        return 1

    base_url, api_key = server
    return _run_http_ask(
        args.name,
        base_url,
        api_key,
        args.message,
        getattr(args, "session", None),
        bool(getattr(args, "json", False)),
        getattr(args, "timeout", None),
    )


async def _run_shell(
    agent_dir: Path,
    args,
    *,
    host_database_launch_context=None,
    constitution_source_descriptor: Optional[Path] = None,
) -> int:
    """Run the interactive chat shell for an agent."""
    from kestrel_sovereign.storage import AsyncStorage
    from kestrel_sovereign.security.encryption import DecryptionError
    from kestrel_sovereign.kestrel_agent import (
        KestrelAgent,
    )
    from kestrel_sovereign.llm.service import LLMService
    from kestrel_sovereign.kestrel_config.constants import SHUTDOWN_TIMEOUT
    import logging

    logger = logging.getLogger(__name__)

    # Load agent DID
    db_path = agent_dir / "kestrel_prime.db"
    storage = AsyncStorage(str(db_path))
    await storage.initialize()
    try:
        agent_nodes = await storage.get_nodes_by_type("agent")
        if not agent_nodes:
            print("No agent found in the database. Run inception service first.")
            return 1
        agent_did = agent_nodes[0].node_id
    finally:
        await storage.close()

    # Initialize agent
    llm_service = LLMService()
    agent = KestrelAgent(
        did=agent_did,
        storage_path=str(db_path),
        llm_service=llm_service,
        # The same governing source the fleet host gives this agent (#2553);
        # without it the shell audits the packaged constitution.
        constitution_source_descriptor_path=constitution_source_descriptor,
    )
    from kestrel_sovereign.hold import (
        complete_bound_agent_shutdown,
        initialize_with_bound_hold_context,
    )

    hold_binding_kwargs = {}
    if host_database_launch_context is not None:
        hold_binding_kwargs["host_database_launch_context"] = (
            host_database_launch_context
        )
    hold_context = await initialize_with_bound_hold_context(
        agent,
        agent_data_root=agent_dir,
        **hold_binding_kwargs,
    )

    body_failure = None
    try:
        # Load extension if requested
        if hasattr(args, 'app') and args.app:
            if args.app == 'elderly':
                from kestrel_sovereign.extensions.elderly_extension import ElderlyExtension
                agent.extension = ElderlyExtension(agent)
                agent.app_context = args.app
                print(f"   Extension Loaded: {args.app}")

        print("\u2705 Kestrel Agent Initialized.")
        print(f"   DID: {agent.agent_id}")
        print(f"   Memory: {agent_dir}")
        print(f"   {_SHELL_EXIT_HINT}")

        decryption_error_count = 0
        MAX_DECRYPTION_ERRORS = 3

        while True:
            user_input = input("\n> ")
            if user_input.strip().lower() in _SHELL_EXIT_TOKENS:
                break
            try:
                response = await agent.process_input(user_input)
                decryption_error_count = 0
                print(f"\nKestrel: {response}")
            except HoldTurnRefusal as exc:
                print(f"\n{exc.wire_json()}")
            except DecryptionError:
                decryption_error_count += 1
                print(f"\n\U0001f510 DECRYPTION ERROR: Cannot read encrypted data.")
                print(f"   This usually means KESTREL_DATA_KEY is incorrect or missing.")
                print(f"   Error count: {decryption_error_count}/{MAX_DECRYPTION_ERRORS}")

                if decryption_error_count >= MAX_DECRYPTION_ERRORS:
                    print("\n\u26a0\ufe0f  Too many decryption errors. Entering safe mode.")
                    print("   The agent cannot access encrypted memories.")
                    print("   Please verify KESTREL_DATA_KEY and restart.")
                    print("   Use !quit to exit.")
                    if hasattr(agent, 'enter_safe_mode'):
                        # An availability failure of stored MEMORY — not a
                        # failed verification, and not governance state
                        # either. The constitution was never read, so nothing
                        # about it was found wrong, and the runtime-state
                        # store is answering fine; pointing the operator at
                        # either would send them to the wrong place (#2920).
                        from kestrel_sovereign.agent.constitution import (
                            SafeModeCause,
                        )

                        await agent.enter_safe_mode(
                            "Repeated encrypted-state decryption failures",
                            cause=SafeModeCause.MEMORY_UNREADABLE.value,
                        )

    except KeyboardInterrupt:
        print("\nDeactivating agent...")
    except BaseException as error:
        body_failure = error
        raise
    finally:
        failures = [body_failure] if body_failure is not None else []
        try:
            try:
                await asyncio.wait_for(agent.shutdown(), timeout=SHUTDOWN_TIMEOUT)
                print("Agent deactivated.")
            except asyncio.TimeoutError:
                print(
                    f"Agent shutdown timed out ({SHUTDOWN_TIMEOUT}s); "
                    "waiting for durable cleanup."
                )
            except asyncio.CancelledError as error:
                failures.append(error)
                print("Agent shutdown cancelled.")
            except BaseException as error:
                failures.append(error)
                print("Agent deactivated (with errors).")
        except BaseException as reporting_failure:
            failures.append(reporting_failure)
            raise
        finally:
            not_yet_released = await complete_bound_agent_shutdown(
                agent, hold_context, prior_errors=failures,
            )
            if not_yet_released is not None:
                print(not_yet_released)

    return 0


def cmd_health(args) -> int:
    """Deprecated alias for ``kestrel doctor``. Removed in a future release."""
    print("(`kestrel health` is deprecated — use `kestrel doctor`)")
    return cmd_doctor(args)


def cmd_doctor(args) -> int:
    """Diagnose readiness without making any changes."""
    from kestrel_sovereign.doctor import diagnose, format_report

    project_dir = _get_project_dir()
    report = diagnose(project_dir)
    print(format_report(report))
    return 0 if report.ready else 1


def cmd_identity(args) -> int:
    """Dispatch local identity-custody maintenance commands."""

    if args.identity_command != "harden-exports":
        print("Usage: kestrel identity harden-exports")
        return 1

    from kestrel_sovereign.identity.protected_export import (
        IdentityExportSecurityError,
        effective_identity_export_roots,
        harden_legacy_identity_exports,
    )

    project_dir = _get_project_dir()
    roots = effective_identity_export_roots(project_dir)
    try:
        result = harden_legacy_identity_exports(roots)
    except IdentityExportSecurityError as exc:
        print(f"Identity export permission hardening refused: {exc}")
        return 1
    print(
        "Identity export permission hardening: "
        f"hardened={result.hardened}, "
        f"already_private={result.already_private}, "
        f"refused={result.refused}, "
        f"missing_roots={result.missing_roots}. "
        "Package contents were not read."
    )
    return 1 if result.refused else 0


def cmd_storage(args) -> int:
    """Dispatch ``kestrel storage`` subcommands."""
    storage_commands = {
        "health": cmd_storage_health,
        "stamp-sessions": cmd_storage_stamp_sessions,
    }
    handler = storage_commands.get(args.storage_command)
    if handler is None:
        print("Usage: kestrel storage {health,stamp-sessions}")
        return 1
    return handler(args)


def cmd_storage_stamp_sessions(args) -> int:
    """Write down which session each legacy conversation row is in (#3120).

    Idempotent: a row that names its session is not a candidate, and a row this
    refuses is refused again for the same reason. Run it as often as you like.
    """
    import asyncio

    from kestrel_sovereign.storage.async_database import AsyncDatabase
    from kestrel_sovereign.storage.legacy_session_stamp import (
        stamp_legacy_sessions,
    )

    if bool(args.db) == bool(args.dsn):
        print(
            "error: give exactly one of --db (SQLite path) or --dsn "
            "(PostgreSQL connection string).",
            file=sys.stderr,
        )
        return 2
    if args.db and not os.path.exists(args.db):
        # Opening a path that is not there CREATES it, initialises a schema and
        # reports zero rows stamped — a misspelling would look like success
        # while the database meant stayed untouched.
        print(f"error: no database at {args.db}", file=sys.stderr)
        return 2

    async def run() -> Optional[Dict[str, int]]:
        # Looked at BEFORE it is opened. Both constructors run `_init_schema`,
        # which CREATES `conversation_history` and the rest of the core schema
        # — so a check made after opening always passes, and a mistyped path or
        # a DSN naming somebody else's database would be initialised and
        # reported as a zero-row success.
        if not await _holds_conversation_history(args.db, args.dsn):
            print(
                f"error: {_target_label(args.db, args.dsn)} is not a Kestrel "
                "conversation database",
                file=sys.stderr,
            )
            return None
        db = (
            await AsyncDatabase.postgres(args.dsn)
            if args.dsn
            else await AsyncDatabase.sqlite(args.db)
        )
        try:
            return await stamp_legacy_sessions(db, args.agent_id)
        finally:
            await db.close()

    result = asyncio.run(run())
    if result is None:
        return 2
    if args.json:
        print(json.dumps(result))
    else:
        print(
            f"{result['stamped']} legacy rows now name their session; "
            f"{result['refused']} left as they stand because their own claim "
            "names a different live session, and which is right is not this "
            f"pass's to decide; {result['skipped']} left for another reason "
            "(an unreadable document, a key the column may not hold). See the "
            "log for each refusal."
        )
        if result["incomplete"]:
            print(
                f"{result['incomplete']} agent(s) had rows move under the "
                "pass, so it did not finish them. Run it again.",
                file=sys.stderr,
            )
    # A pass that lost a race is not a failure and is not a completion either.
    # Saying so in the exit status is what lets a script notice.
    return 1 if result["incomplete"] else 0


def _target_label(db_path, dsn) -> str:
    """A DSN without its credentials, or the path as given.

    An error message goes to stderr, into terminal history and CI logs, and a
    connection string carries a username and password.
    """
    if not dsn:
        return str(db_path)
    from urllib.parse import urlsplit

    parsed = urlsplit(dsn)
    host = parsed.hostname or "?"
    port = f":{parsed.port}" if parsed.port else ""
    return f"{host}{port}{parsed.path or ''}"


async def _holds_conversation_history(db_path, dsn) -> bool:
    """Whether the target already IS a Kestrel conversation database.

    Asked through a connection that creates nothing: ``AsyncDatabase``'s
    constructors initialise a schema on the way in, which would make the
    question answer itself.
    """
    if dsn:
        from kestrel_sovereign.storage.db.postgres import PostgresBackend

        backend = PostgresBackend(dsn=dsn)
        await backend.connect()
        try:
            # Through ``to_regclass`` and ``pg_attribute``, which resolve the
            # relation an unqualified statement will actually reach.
            # ``information_schema.columns`` aggregates every schema on the
            # search path and beyond it, so a same-named table elsewhere can
            # make a wrong target pass or a right one fail.
            found = await backend.fetch_one(
                "SELECT count(*) FROM pg_attribute "
                "WHERE attrelid = to_regclass('conversation_history') "
                "AND attname IN ('agent_id', 'metadata', 'created_at') "
                "AND NOT attisdropped",
                (),
            )
            # Three named columns, not merely a table of that name: a
            # `conversation_history` belonging to something else would
            # otherwise be opened, and opening runs `_init_schema`.
            return bool(found and int(found[0]) == 3)
        finally:
            await backend.close()

    import sqlite3

    try:
        connection = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    except sqlite3.OperationalError:
        return False
    try:
        columns = {
            row[1]
            for row in connection.execute(
                "PRAGMA table_info(conversation_history)"
            )
        }
        # Three named columns, not merely a table of that name: a
        # `conversation_history` belonging to something else would otherwise be
        # opened, and opening runs `_init_schema`.
        return {"agent_id", "metadata", "created_at"} <= columns
    finally:
        connection.close()


async def _run_auth_login(args) -> int:
    """Verify the ChatGPT login used by the Plan route, with SIGINT cancellation."""
    route = (args.route or "").strip().lower()
    if route != "openai:plan":
        print(
            "error: only `--route openai:plan` has an interactive login "
            "flow in this release.",
            file=sys.stderr,
        )
        return 2

    import signal

    from kestrel_sovereign.llm.cancellation import AuthCancellationToken
    from kestrel_sovereign.llm.codex_app_server import (
        CodexAppServerCancelled,
        CodexAppServerClient,
        CodexChatGPTAccountRequired,
    )

    token = AuthCancellationToken()
    loop = asyncio.get_running_loop()
    old_handler = None
    used_loop_signal_handler = False

    def _cancel_login() -> None:
        token.cancel()

    try:
        try:
            loop.add_signal_handler(signal.SIGINT, _cancel_login)
            used_loop_signal_handler = True
        except (NotImplementedError, RuntimeError):
            old_handler = signal.getsignal(signal.SIGINT)
            signal.signal(signal.SIGINT, lambda _signum, _frame: _cancel_login())

        client = CodexAppServerClient(require_chatgpt_account=True)
        try:
            await client.ensure_started(cancellation_token=token)
        except CodexAppServerCancelled:
            print(f"{route} login cancelled.")
            return 130
        except CodexChatGPTAccountRequired as exc:
            print(str(exc), file=sys.stderr)
            return 1
        finally:
            await client.aclose()
    finally:
        if used_loop_signal_handler:
            try:
                loop.remove_signal_handler(signal.SIGINT)
            except (NotImplementedError, RuntimeError):
                pass
        elif old_handler is not None:
            signal.signal(signal.SIGINT, old_handler)

    print(f"{route} login ready.")
    return 0


def cmd_auth(args) -> int:
    """Dispatch auth subcommands."""
    if args.auth_command == "login":
        return asyncio.run(_run_auth_login(args))
    print("Usage: kestrel auth login --route openai:plan")
    return 1


def cmd_tool_log(args) -> int:
    """Query structured tool dispatch logs."""
    subcommands = {
        "failure-rate": cmd_tool_log_failure_rate,
        "recent-failures": cmd_tool_log_recent_failures,
    }
    handler = subcommands.get(args.tool_log_command)
    if handler is None:
        print("Usage: kestrel tool-dispatches {failure-rate,recent-failures} ...")
        return 1
    return handler(args)


def _resolve_agent_db_path(agent: str, db_path: Optional[str] = None) -> Path:
    if db_path:
        return Path(db_path).expanduser().resolve()

    project_dir = _get_project_dir()
    multi_agent = MultiAgentConfig.load(project_dir / MULTI_AGENT_CONFIG_FILENAME)
    local_agents = multi_agent.get_local_agents()
    if agent not in local_agents:
        available = ", ".join(sorted(local_agents)) or "(none)"
        raise ValueError(f"Agent '{agent}' not found. Available agents: {available}")
    return (project_dir / local_agents[agent].data_dir / "kestrel_prime.db").resolve()


async def _query_tool_dispatches(args, query_name: str):
    from kestrel_sovereign.a2a.stores.observability_store import (
        SQLiteObservabilityStore,
    )

    db_path = _resolve_agent_db_path(args.agent, getattr(args, "db_path", None))
    store = SQLiteObservabilityStore(str(db_path))
    await store.initialize()
    try:
        agent_did = args.agent_did or await _resolve_agent_did_from_db(
            store.backend, args.agent
        )
        if query_name == "failure-rate":
            return await store.tool_failure_rate(agent_did, args.last_n_turns)
        return await store.recent_failures(agent_did, args.limit)
    finally:
        await store.close()


async def _resolve_agent_did_from_db(backend, agent_name: str) -> str:
    row = await backend.fetch_one(
        """
        SELECT node_id
        FROM graph_nodes
        WHERE node_type = 'agent'
          AND (label = ? OR json_extract(properties, '$.agent_name') = ?)
        ORDER BY node_id
        LIMIT 1
        """,
        (agent_name, agent_name),
    )
    if row and row[0]:
        return row[0]
    raise ValueError(
        f"Could not resolve DID for agent '{agent_name}'. "
        "Pass --agent-did explicitly."
    )


def cmd_tool_log_failure_rate(args) -> int:
    try:
        result = asyncio.run(_query_tool_dispatches(args, "failure-rate"))
    except Exception as exc:
        print(f"Error querying tool dispatches: {exc}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(result, indent=2, sort_keys=True))
    else:
        print(
            f"Agent {result['agent_did']}: {result['failure_calls']}/"
            f"{result['total_calls']} non-success calls over "
            f"{result['turns_observed']} turns "
            f"({result['failure_rate']:.1%})"
        )
        for row in result["dominant_failures"]:
            print(
                f"{row['count']:4d} {row['rate']:.1%} "
                f"{row['tool_name']} / {row['error_class']}"
            )
    return 0


def cmd_tool_log_recent_failures(args) -> int:
    try:
        result = asyncio.run(_query_tool_dispatches(args, "recent-failures"))
    except Exception as exc:
        print(f"Error querying tool dispatches: {exc}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(result, indent=2, sort_keys=True))
    else:
        for row in result:
            # A feature subagent's call names the dispatch that made it (#3778).
            parent = row.get("parent_dispatch_id")
            print(
                f"#{row['id']} {row['ts']} {row['tool_name']} "
                f"{row['result_status']} {row['error_class'] or ''}: "
                f"{row['error_message'] or ''}"
                + (f" [inside dispatch {parent}]" if parent else "")
            )
    return 0


class _StorageHealthTargetError(Exception):
    """The agent or credential ``kestrel storage health`` needs cannot be resolved."""


class _ProcessEnvironment:
    """``os.environ`` as another process holds it, for the length of a block.

    The Lighthouse credential resolver reads the process environment: the
    ``LIGHTHOUSE_API_KEY`` fallback, the data key that decrypts an
    agent-scoped key, and ``KESTREL_DB_PATH``, where an agent-level
    ``kestrel.toml`` is found. Resolving in the agent's environment is what
    makes the result the agent's. The previous values are restored after.
    """

    def __init__(self, environment: Mapping[str, str]):
        self._environment = dict(environment)
        self._saved: Dict[str, str] = {}

    def __enter__(self):
        self._saved = dict(os.environ)
        os.environ.clear()
        os.environ.update(self._environment)
        return self

    def __exit__(self, *exc_info):
        os.environ.clear()
        os.environ.update(self._saved)
        return False


async def _local_agent_with_did(
    project_dir: Path, agents: Mapping, did: str
) -> Optional[str]:
    """The local agent whose database names ``did``, or None.

    Read without disturbing a running agent; an agent whose database names
    no DID, or cannot be read, names none."""
    from kestrel_sovereign.identity.local_anchor import (
        AgentDIDLookupMode,
        read_anchor_agent_did,
    )

    for name, config in agents.items():
        agent_dir = (project_dir / config.data_dir).resolve()
        try:
            anchor_did = await read_anchor_agent_did(
                str(agent_dir), mode=AgentDIDLookupMode.INSPECTION
            )
        except (OSError, ValueError):
            continue
        if anchor_did == did:
            return name
    return None


class _StorageHealthCredential:
    """The agent a storage health report is for, and its Lighthouse key.

    ``error`` says why the key could not be resolved; the report then shows
    it as the Lighthouse tier's error. ``with_agent_database`` says whether
    the agent's own database took part, without which a key the agent holds
    itself is not visible.
    """

    def __init__(
        self,
        agent_id: str,
        api_key: Optional[str],
        *,
        error: Optional[str],
        with_agent_database: bool,
    ):
        self.agent_id = agent_id
        self.api_key = api_key
        self.error = error
        self.with_agent_database = with_agent_database


async def _storage_health_lighthouse_key(
    project_dir: Path,
    launch_env: Mapping[str, str],
    *,
    agent_name: Optional[str],
    agent_id: Optional[str],
) -> _StorageHealthCredential:
    """The agent a storage health report is for, and its Lighthouse key.

    The key is the one the agent publishes its sovereignty exports with:
    ``resolve_lighthouse_storage``, the resolution boot builds the agent's
    Lighthouse provider from, run in ``launch_env`` (``spawned_agent_env``,
    the environment ``kestrel start`` hands its agents: the project ``.env``
    over the exported one) with the agent's data directory as
    ``KESTREL_DB_PATH`` and its own data key. Its state snapshots are not
    read with this key: they go to the host's ``LIGHTHOUSE_API_KEY`` account,
    which the report reads from that same ``launch_env``. The agent is
    ``agent_name``, or the local agent whose DID is
    ``agent_id``; its database supplies its DID and any key it holds itself
    (``!add-key``, a SELF_WALLET mint). With no local agent there is no agent
    database, and only a host-level key resolves (#2874). Both databases are
    opened read-only; nothing is written or minted.

    Raises:
        _StorageHealthTargetError: The registry cannot be read, the agent is
            unknown or its database cannot be read or name it, or
            ``agent_id`` names another agent. A PayerPolicy that cannot be
            resolved, or a key the agent holds that cannot be read, is not
            raised: it is the credential's ``error``.
    """
    from kestrel_sdk.payer_policy import PayerPolicyError, UnsupportedCombinationError
    from kestrel_sovereign.paths import spawned_agent_data_key
    from kestrel_sovereign.services.key_resolution import KeyUnreadableError
    from kestrel_sovereign.services.payer_resolver import (
        load_policy_from_toml,
        open_host_db,
    )
    from kestrel_sovereign.setup.constitution_reanchor import (
        ReanchorTargetError,
        resolve_reanchor_target,
    )
    from kestrel_sovereign.storage.db.interface import DatabaseError
    from kestrel_sovereign.storage.providers.lighthouse_provider import (
        lighthouse_api_key_for,
        resolve_lighthouse_storage,
    )

    # A key the agent holds but cannot read is an error here, never a reason
    # to check the host key's account instead (#2874).
    resolution_errors = (
        PayerPolicyError,
        UnsupportedCombinationError,
        NotImplementedError,
        DatabaseError,
        OSError,
        ValueError,
        KeyUnreadableError,
    )

    async def resolve(
        did: str, *, db, storage_path: Optional[Path], with_agent_database: bool
    ) -> _StorageHealthCredential:
        host_db = None
        try:
            host_db = await open_host_db(
                storage_path=storage_path,
                project_dir=project_dir,
                cold_read=True,
            )
            resolved = await resolve_lighthouse_storage(
                did, policy=load_policy_from_toml(), db=db, host_db=host_db
            )
            api_key, error = await lighthouse_api_key_for(resolved), None
        except resolution_errors as exc:
            api_key = None
            error = f"the Lighthouse credential of {did} cannot be resolved: {exc}"
        finally:
            if host_db is not None:
                await host_db.close()
        return _StorageHealthCredential(
            did, api_key, error=error, with_agent_database=with_agent_database
        )

    try:
        agents = MultiAgentConfig.load(
            project_dir / MULTI_AGENT_CONFIG_FILENAME, auto_discover_fallback=False,
        ).get_local_agents()
    except (OSError, ValueError) as exc:
        raise _StorageHealthTargetError(
            f"{MULTI_AGENT_CONFIG_FILENAME} cannot be read: {exc}"
        ) from exc
    if agent_name is None and agent_id is not None:
        agent_name = await _local_agent_with_did(project_dir, agents, agent_id)
    if agent_name is None:
        did = agent_id or "default"
        with _ProcessEnvironment(launch_env):
            return await resolve(
                did, db=None, storage_path=None, with_agent_database=False
            )

    if agent_name not in agents:
        raise _StorageHealthTargetError(
            f"'{agent_name}' not in multi_agent. "
            f"Available: {', '.join(agents.keys()) or '(none)'}"
        )
    agent_dir = (project_dir / agents[agent_name].data_dir).resolve()
    # The database the runtime opens for this agent, and the DID it binds,
    # read without disturbing a running agent.
    try:
        target = await resolve_reanchor_target(
            agent_dir,
            backend=launch_env.get("KESTREL_DB_BACKEND"),
            dsn=launch_env.get("KESTREL_DATABASE_URL"),
            cold=True,
        )
    except ReanchorTargetError as exc:
        raise _StorageHealthTargetError(str(exc)) from exc
    if agent_id is not None and agent_id != target.agent_did:
        raise _StorageHealthTargetError(
            f"--agent-id {agent_id} is not '{agent_name}', whose DID is "
            f"{target.agent_did}"
        )
    agent_env = {**launch_env, "KESTREL_DB_PATH": str(agent_dir)}
    data_key = spawned_agent_data_key(launch_env, agent_name)
    if data_key is not None:
        agent_env["KESTREL_DATA_KEY"] = data_key
    with _ProcessEnvironment(agent_env):
        try:
            async with target.open_storage(cold_read=True) as storage:
                return await resolve(
                    target.agent_did,
                    db=storage.db,
                    storage_path=agent_dir / "kestrel_prime.db",
                    with_agent_database=True,
                )
        except (DatabaseError, OSError) as exc:
            raise _StorageHealthTargetError(
                f"the database of '{agent_name}' cannot be read: {exc}"
            ) from exc


def cmd_storage_health(args) -> int:
    """Show backup tier health with honest tier labels."""
    from datetime import timedelta

    from kestrel_sovereign.storage.sync.health import build_storage_health_report

    project_dir = _get_project_dir()
    # Every tier is read in the environment the agent runs in, where the
    # project ``.env`` wins over an exported value: a shell exporting another
    # ``LIGHTHOUSE_API_KEY`` than the file's must not send the snapshot check
    # to an account the agent never uploads to (#2874).
    launch_env = spawned_agent_env(project_dir)
    try:
        credential = asyncio.run(
            _storage_health_lighthouse_key(
                project_dir,
                launch_env,
                agent_name=args.agent,
                agent_id=args.agent_id,
            )
        )
    except _StorageHealthTargetError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if not credential.with_agent_database:
        named = (
            f"no local agent is {args.agent_id}"
            if args.agent_id
            else "no agent was named"
        )
        print(
            f"note: {named}, so a Lighthouse key an agent holds itself is not "
            "visible here; the check uses the host-level credential. Name a "
            "local agent with --agent.",
            file=sys.stderr,
        )
    report = asyncio.run(
        build_storage_health_report(
            agent_id=credential.agent_id,
            export_api_key=credential.api_key,
            export_key_error=credential.error,
            env=launch_env,
            lighthouse_grace=timedelta(hours=args.lighthouse_grace_hours),
            gcs_prefix=args.gcs_prefix,
        )
    )
    data = report.to_dict()
    if args.json:
        print(json.dumps(data, indent=2))
    else:
        print(f"Storage health: {report.status}")
        for target in (report.sovereign_ipfs, report.lighthouse, report.gcs):
            configured = "configured" if target.configured else "not configured"
            print(
                f"  {target.name:15} {target.status:14} "
                f"{configured} [{target.label}]"
            )
            print(f"    {target.message}")
            if target.details:
                cid = target.details.get("cid")
                if cid:
                    print(f"    cid: {cid}")
                if target.name == "sovereign_ipfs":
                    api_url = target.details.get("api_url")
                    if api_url:
                        print(f"    api: {api_url}")
                if target.name == "lighthouse":
                    deal_count = target.details.get("deal_count")
                    age_seconds = target.details.get("age_seconds")
                    if age_seconds is not None:
                        print(f"    age: {age_seconds // 3600}h")
                    if deal_count is not None:
                        print(f"    deals: {deal_count}")
                    export = target.details.get("sovereignty_export")
                    if export:
                        print(
                            f"    sovereignty export: {export['cid']} "
                            f"({export['status']}, deals: {export['deal_count']})"
                        )
                if target.name == "gcs":
                    print(f"    bucket: {target.details.get('bucket')}")
                    print(f"    latest: {target.details.get('latest_blob')}")
    return 1 if report.status == "warning" else 0


def cmd_constitution(args) -> int:
    """Dispatch ``kestrel constitution`` subcommands."""
    constitution_commands = {
        "reanchor": cmd_constitution_reanchor,
        "anchor-overlay": cmd_constitution_anchor_overlay,
    }
    handler = constitution_commands.get(args.constitution_command)
    if handler is None:
        print("Usage: kestrel constitution {reanchor|anchor-overlay}")
        return 1
    return handler(args)


def _governance_env_conflict(
    launch_env: Mapping[str, str],
) -> tuple[str, str, str] | None:
    """Name a governing-source setting this shell and the launcher disagree on.

    Returns ``(variable, exported, launched)`` for the first of the source
    descriptor and its trust root whose value in ``os.environ`` differs from
    the one the launched agent receives, or None. Blank is a value: a ``.env``
    that sets a variable empty gives the agent no descriptor.
    """
    from kestrel_sovereign.constitution.source_descriptor import (
        CONSTITUTION_SOURCE_DESCRIPTOR_ENV,
    )
    from kestrel_sovereign.constitution.trust_root import SOVEREIGN_TRUST_ROOT_ENV

    for key in (CONSTITUTION_SOURCE_DESCRIPTOR_ENV, SOVEREIGN_TRUST_ROOT_ENV):
        exported = os.environ.get(key, "").strip()
        launched = launch_env.get(key, "").strip()
        if exported != launched:
            return key, exported, launched
    return None


def _governance_env_conflict_error(
    conflict: tuple[str, str, str],
    project_dir: Path,
    consequence: str,
) -> str:
    """The refusal for a :func:`_governance_env_conflict`, naming both values.

    ``consequence`` says what this command would get wrong by using the
    exported value.
    """
    key, exported, launched = conflict
    return (
        f"error: {key} in the environment ({exported or 'unset'}) does not "
        f"match the one in {project_dir / '.env'} ({launched or 'unset'}).\n"
        f"  The agent resolves its governing constitution source with the "
        f"file's value; {consequence}\n"
        f"  Unset {key} to use the project's value, or correct the file, "
        f"then re-run."
    )


def _reanchor_source_refusal(
    agent_name: str,
    *,
    requested_descriptor: str | None,
    agent_descriptor: Path | None,
    launch_env: Mapping[str, str],
    trust_root_flag: str | None,
) -> str | None:
    """Refuse a reanchor whose governing source the agent would not reproduce.

    The offline writer must anchor what the running agent audits (#2553). Two
    inputs on the command line could make them differ:

    * ``--source-descriptor`` naming a file other than the agent's own
      selection (its multi_agent.toml entry, then the launch environment);
    * ``--trust-root`` verifying a descriptor the agent has no trust root to
      verify, so the agent Safe-Modes whatever is anchored.
    """
    from kestrel_sovereign.constitution.source_descriptor import (
        CONSTITUTION_SOURCE_DESCRIPTOR_ENV,
        ConstitutionSourceError,
        configured_source_descriptor_path,
    )
    from kestrel_sovereign.constitution.trust_root import SOVEREIGN_TRUST_ROOT_ENV

    if requested_descriptor:
        try:
            selected = configured_source_descriptor_path(
                explicit_path=agent_descriptor, environ=launch_env
            )
        except ConstitutionSourceError as exc:
            return f"cannot confirm --source-descriptor for '{agent_name}': {exc}"
        requested = Path(requested_descriptor).expanduser().resolve()
        if requested != selected:
            current = (
                selected
                if selected is not None
                else "none, so the packaged constitution governs"
            )
            return (
                f"--source-descriptor {requested} is not the descriptor "
                f"'{agent_name}' audits against ({current}). Configure it as "
                f"the agent's constitution_source_descriptor in "
                f"multi_agent.toml (or {CONSTITUTION_SOURCE_DESCRIPTOR_ENV} in "
                f"the project .env), then re-run."
            )

    descriptor_selected = agent_descriptor is not None or bool(
        launch_env.get(CONSTITUTION_SOURCE_DESCRIPTOR_ENV, "").strip()
    )
    if (
        descriptor_selected
        and trust_root_flag
        and not launch_env.get(SOVEREIGN_TRUST_ROOT_ENV, "").strip()
    ):
        return (
            f"'{agent_name}' is governed through a constitution source "
            f"descriptor, but its runtime environment sets no "
            f"{SOVEREIGN_TRUST_ROOT_ENV}: the agent could not verify that "
            f"descriptor and would enter Safe Mode whatever this run anchors. "
            f"Set {SOVEREIGN_TRUST_ROOT_ENV} in the project .env, then re-run."
        )
    return None


def cmd_constitution_reanchor(args) -> int:
    """Reanchor an agent to the current canonical constitution."""
    import asyncio

    from kestrel_sovereign.multi_agent.config import (
        MULTI_AGENT_CONFIG_FILENAME, MultiAgentConfig,
    )
    from kestrel_sovereign.setup.constitution_reanchor import (
        reanchor_constitution,
    )

    project_dir = _get_project_dir()

    # Load the *target home's* environment before anything resolves a
    # database. The agent's backend, its DSN, and its data key all live in
    # that .env; without this the reanchor target is decided by whatever the
    # operator happens to have exported, so the same command against the same
    # agent could write PostgreSQL from one shell and the local anchor from
    # another — and on a PostgreSQL host the anchor is a database the runtime
    # never reads (#2890). ``setdefault`` semantics keep a genuinely-exported
    # value authoritative.
    #
    # NOT ``_apply_target_data_key_custody``: that generates a data key when
    # the home has none, which is an inception concern and wrong for a repair.
    # The trade-off is real — this seeds a persisted ``KESTREL_DATA_KEY``
    # without detecting an exported⇄persisted conflict (#2468), so an operator
    # with a stale exported key can still write a constitution blob the agent
    # cannot decrypt. That hazard predates this change; what changes is that
    # the key now gets loaded at all.
    load_project_env(project_dir)

    # ...but the *database target* is resolved separately, with the launcher's
    # precedence, where the project ``.env`` outranks a conflicting export.
    # ``load_project_env``'s ``setdefault`` is the opposite, and the two
    # disagreeing is not academic: ``kestrel doctor`` reads the database the
    # agents will actually open (``paths.spawned_agent_env``, the body of
    # ``ProcessManager._load_env``). With a stale DSN exported in the shell,
    # doctor would report drift in database A while the repair it prescribes
    # rewrote database B — leaving the finding standing and modifying a copy
    # nobody reads. A finding and its remedy have to mean the same database.
    #
    # Targeting somewhere else deliberately is still possible; it just has to
    # be deliberate, which is what these explicit arguments are.
    launch_env = spawned_agent_env(project_dir)
    runtime_backend = launch_env.get("KESTREL_DB_BACKEND")
    runtime_dsn = launch_env.get("KESTREL_DATABASE_URL")

    # The database and the key that opens it must come from the same place.
    # ``load_project_env`` above leaves an exported ``KESTREL_DATA_KEY``
    # authoritative while the target above is the file's — so a shell still
    # holding another home's credentials would encrypt the new constitution and
    # its artifact into database A under key B, and the agent, opening A with
    # A's key, would fail decryption at its next integrity audit. That is not a
    # wrong answer an operator can see; it is a governance record nobody can
    # read again.
    #
    # This refuses rather than picking a side, for the reason #2468 excludes
    # the data key from the general load: a key conflict is the operator's to
    # resolve, and a tool that silently chooses one has destroyed the evidence
    # that there was a choice.
    from kestrel_sovereign.setup.steps.keys import DATA_KEY_ENV

    # A plain inequality, deliberately: ``spawned_agent_env`` starts from
    # ``os.environ`` and lets the file overwrite it, so ``launch_key`` already
    # *is* the key the agent will get, and the two differ only where the file
    # has its own say. Requiring both to be truthy missed the case where the
    # file sets ``KESTREL_DATA_KEY=`` explicitly: the agent then gets an empty
    # key while this command keeps the exported one and writes blobs the agent
    # cannot read. Empty is an answer, not an absence — the same lesson the
    # DSN resolution learned two rounds earlier, in a place it had not been
    # carried to.
    # The *effective* key for this named agent, not the fleet-wide one:
    # ``ProcessManager`` applies ``KESTREL_DATA_KEY_<NAME>`` over it when it
    # starts the agent, so comparing the fleet key would reject a correct
    # per-agent setup — and, worse, accept a wrong one.
    from kestrel_sovereign.paths import spawned_agent_data_key

    exported_key = spawned_agent_data_key(os.environ, args.agent_name)
    launch_key = spawned_agent_data_key(launch_env, args.agent_name)
    if exported_key != launch_key:
        print(
            f"error: {DATA_KEY_ENV} in the environment does not match the one "
            f"in {project_dir / '.env'}.\n"
            f"  The agent opens its database with the file's key; a reanchor "
            f"run now would write governance the agent cannot decrypt.\n"
            f"  Unset {DATA_KEY_ENV} to use the project's key, or correct the "
            f"file, then re-run.",
            file=sys.stderr,
        )
        return 2

    # The governing-constitution source (#2553) has the same shape of hazard.
    # The agent and ``kestrel doctor`` resolve the source descriptor and the
    # trust root that verifies it from ``launch_env``; ``load_project_env``
    # left an exported value authoritative here. A shell exporting descriptor
    # A while the file names B would anchor A's bytes into a database whose
    # agent audits against B and Safe-Modes on boot. Refuse, as for the key:
    # which one governs is the operator's to settle.
    governance_conflict = _governance_env_conflict(launch_env)
    if governance_conflict is not None:
        print(
            _governance_env_conflict_error(
                governance_conflict,
                project_dir,
                "a reanchor run now could anchor a source the agent will not "
                "audit against.",
            ),
            file=sys.stderr,
        )
        return 2

    multi_agent = MultiAgentConfig.load(
        project_dir / MULTI_AGENT_CONFIG_FILENAME, auto_discover_fallback=False,
    )
    agents = multi_agent.get_local_agents()

    if args.agent_name not in agents:
        print(
            f"error: '{args.agent_name}' not in multi_agent. "
            f"Available: {', '.join(agents.keys()) or '(none)'}",
            file=sys.stderr,
        )
        return 2

    agent_dir = (project_dir / agents[args.agent_name].data_dir).resolve()
    # Without --constitution-path the governing source decides which file is
    # anchored: the packaged constitution, or the one a Sovereign-signed
    # source descriptor names (#2553).
    canonical = Path(args.constitution_path) if args.constitution_path else None
    # The descriptor is the one the agent itself audits against: its
    # multi_agent.toml entry, then the launch environment. --source-descriptor
    # may only confirm that selection; anchoring any other descriptor's source
    # would Safe-Mode the agent at its next audit.
    source_descriptor = agents[args.agent_name].constitution_source_descriptor
    source_refusal = _reanchor_source_refusal(
        args.agent_name,
        requested_descriptor=args.source_descriptor,
        agent_descriptor=source_descriptor,
        launch_env=launch_env,
        trust_root_flag=args.trust_root,
    )
    if source_refusal is not None:
        print(f"error: {source_refusal}", file=sys.stderr)
        return 2

    # A forced write to a SQLite file copies it under the backup root first,
    # never beside the database (#3785). Resolved from the launch environment,
    # like everything else this command reads.
    from kestrel_sovereign.paths import backup_dir

    try:
        backup_root = backup_dir(project_dir, environ=launch_env)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    # Pre-flight check: agent must not be running. SQLite WAL locking
    # would corrupt mid-write. We check the launcher's PID files and the
    # serving record the agent's own process writes rather than probing the
    # network — the launcher records are `kestrel terminate`'s source of truth.
    holder = _agent_holder(project_dir, args.agent_name, agents[args.agent_name])
    if holder:
        _report_agent_running(args.agent_name, holder)
        return 2

    result = asyncio.run(
        reanchor_constitution(
            agent_name=args.agent_name,
            agent_dir=agent_dir,
            canonical_path=canonical,
            force=args.force,
            authorization=f"kestrel constitution reanchor (cli, {args.agent_name})",
            kestrel_toml_path=project_dir / "kestrel.toml",
            amendment_artifact_path=(
                Path(args.signed_artifact) if args.signed_artifact else None
            ),
            sovereign_trust_root_path=(
                Path(args.trust_root) if args.trust_root else None
            ),
            source_descriptor_path=source_descriptor,
            environ=launch_env,
            runtime_backend=runtime_backend,
            runtime_dsn=runtime_dsn,
            backup_root=backup_root,
        )
    )

    # Every outcome names the database it describes. A reanchor that does not
    # say where it read or wrote is the ambiguity #2890 is about.
    target = f"  Target:  {result.target_label}"
    if result.backup_path is not None:
        backup_line = f"  Backup:  {result.backup_path}"
    else:
        backup_line = f"  Backup:  {result.backup_unavailable_reason or '(none)'}"
    if result.target_backend == "sqlite":
        planned_backup = (
            f"The DB will be backed up under {backup_root} "
            f"(<date>-reanchor/{result.db_path.parent.name}/"
            f"{result.db_path.name}.backup-<timestamp>) before any write."
        )
    else:
        planned_backup = (
            f"Governance for this agent lives in {result.target_label}; there "
            f"is no local file to back up. Snapshot that database first if you "
            f"want to be able to undo a successful reanchor."
        )

    if result.error:
        print(f"error: {result.error}", file=sys.stderr)
        return 1
    if result.unchanged:
        print(
            f"{result.agent_name}: already anchored to current constitution "
            f"({result.new_hash[:12]}…) — nothing to do.\n"
            f"{target}"
        )
        return 0
    if result.drift_unforced:
        if result.bootstrap_custody_pending:
            print(
                f"{result.agent_name}: initial-anchor custody remains pending.\n"
                f"  Anchor: {result.new_hash[:12]}… (current)\n"
                f"{target}\n"
                f"Re-run with --force and a Sovereign-signed artifact to consume "
                f"custody atomically. Full integrity verification remains required. {planned_backup}"
            )
            return 1
        if result.governance_edge_drift and result.old_hash == result.new_hash:
            # Edge-only drift (#2616): the hash is current but the
            # governed_by edge set is inconsistent — integrity proof 2
            # will safe-mode the agent at boot.
            stale = ", ".join(f"{t[:12]}…" for t in result.stale_edge_targets)
            print(
                f"{result.agent_name}: governance-edge drift detected.\n"
                f"  Anchor: {result.new_hash[:12]}… (current)\n"
                f"  governed_by edge(s): {stale or '(none)'}\n"
                f"{target}\n"
                f"\n"
                f"The fail-closed integrity audit (proof 2) will safe-mode "
                f"this agent at next boot. Re-run with --force to repair the "
                f"governance edge. {planned_backup}"
            )
            return 1
        print(
            f"{result.agent_name}: constitution drift detected.\n"
            f"  Stored: {(result.old_hash[:12] + '…') if result.old_hash else '(none)'}\n"
            f"  File:   {result.new_hash[:12]}… ({result.canonical_path})\n"
            f"{target}\n"
            f"\n"
            f"Re-run with --force to update the agent's anchor. {planned_backup}"
        )
        return 1
    # Reanchored (or same-hash governance repair).
    if result.governance_edge_drift and result.old_hash == result.new_hash:
        print(
            f"{result.agent_name}: governance edge repaired.\n"
            f"  Anchor:  {result.new_hash[:12]}… (unchanged)\n"
            f"  Removed: {', '.join(f'{t[:12]}…' for t in result.stale_edge_targets) or '(none)'}\n"
            f"  Source:  {result.canonical_path}\n"
            f"{target}\n"
            f"{backup_line}"
        )
        return 0
    print(
        f"{result.agent_name}: reanchored.\n"
        f"  Old: {(result.old_hash[:12] + '…') if result.old_hash else '(none)'}\n"
        f"  New: {result.new_hash[:12]}…\n"
        f"  Source:  {result.canonical_path}\n"
        f"{target}\n"
        f"{backup_line}"
    )
    rag = result.rag_index
    if rag is not None and rag.needs_reindex:
        # The governance write landed, so this is not a failure exit. But a
        # chunk with no vector, or one stamped with the wrong profile, is
        # invisible to vector search, and until #3418 47 of them per agent
        # were stored with nothing said above INFO.
        print(
            f"warning: {rag.needs_reindex} of {rag.chunks} constitution chunks "
            f"cannot be found by vector search: {rag.reason}\n"
            f"  Keyword search finds them; vector search cannot until they "
            f"are re-embedded. Once an embedding route resolves for this "
            f"agent, run:\n"
            f"  kestrel embeddings reindex --agent-name {result.agent_name} "
            f"--agent-id {rag.agent_did} --yes",
            file=sys.stderr,
        )
    return 0


def cmd_constitution_anchor_overlay(args) -> int:
    """Anchor an agent's per-agent CONSTITUTION.md overlay (#1722).

    Establishes trust in the overlay so ComputerUseFeature honors its
    Amendment IX grants. Refuses to run against a live agent (SQLite WAL safety),
    same as ``reanchor``."""
    import asyncio

    from kestrel_sovereign.multi_agent.config import (
        MULTI_AGENT_CONFIG_FILENAME, MultiAgentConfig,
    )
    from kestrel_sovereign.setup.overlay_anchor import anchor_overlay

    project_dir = _get_project_dir()
    # Same rule as reanchor (#2890): the agent's own .env decides which
    # database this anchor lands in. The overlay hash is read by the runtime,
    # so writing the local file on a PostgreSQL host leaves every Amendment IX
    # grant in the overlay permanently denied while reporting success.
    load_project_env(project_dir)

    # ...and the database target comes from the launcher's precedence, exactly
    # as it does for `constitution reanchor`. Without this, `kestrel doctor`
    # could report an overlay problem in the PostgreSQL the agents open while
    # this command wrote the local SQLite file and reported success — a
    # finding and its prescribed remedy naming different databases (#2892).
    launch_env = spawned_agent_env(project_dir)
    runtime_backend = launch_env.get("KESTREL_DB_BACKEND")
    runtime_dsn = launch_env.get("KESTREL_DATABASE_URL")

    multi_agent = MultiAgentConfig.load(
        project_dir / MULTI_AGENT_CONFIG_FILENAME, auto_discover_fallback=False,
    )
    agents = multi_agent.get_local_agents()

    if args.agent_name not in agents:
        print(
            f"error: '{args.agent_name}' not in multi_agent. "
            f"Available: {', '.join(agents.keys()) or '(none)'}",
            file=sys.stderr,
        )
        return 2

    holder = _agent_holder(project_dir, args.agent_name, agents[args.agent_name])
    if holder:
        _report_agent_running(args.agent_name, holder)
        return 2

    agent_dir = (project_dir / agents[args.agent_name].data_dir).resolve()
    result = asyncio.run(
        anchor_overlay(
            agent_name=args.agent_name,
            agent_dir=agent_dir,
            runtime_backend=runtime_backend,
            runtime_dsn=runtime_dsn,
        )
    )

    if result.error:
        print(f"error: {result.error}", file=sys.stderr)
        return 1
    if result.unchanged:
        print(
            f"{result.agent_name}: overlay already anchored "
            f"({result.new_hash[:12]}…) — nothing to do.\n"
            f"  Target:  {result.target_label}"
        )
        return 0
    print(
        f"{result.agent_name}: constitution overlay anchored.\n"
        f"  Old: {(result.old_hash[:12] + '…') if result.old_hash else '(none)'}\n"
        f"  New: {result.new_hash[:12]}…\n"
        f"  Overlay: {result.overlay_path}\n"
        f"  Target:  {result.target_label}"
    )
    return 0


def cmd_migrate_llm_config(args) -> int:
    """One-shot: merge legacy ``llm_config.toml`` into ``kestrel.toml [llm]``."""
    from kestrel_sovereign.setup.migrate_llm_config import migrate_llm_config

    project_dir = (
        Path(args.project_dir).resolve()
        if args.project_dir
        else _get_project_dir()
    )

    result = migrate_llm_config(project_dir, force=args.force)

    if result.action == "no_source":
        print(
            f"Nothing to migrate: {result.source_path} does not exist.\n"
            f"Configure LLM providers in {result.kestrel_toml_path} under "
            f"the [llm] section instead."
        )
        return 0

    if result.action == "parse_error":
        print(
            f"error: {result.source_path.name} is not valid TOML.\n"
            f"  {result.error}\n"
            f"\n"
            f"The source file has NOT been touched. Fix the syntax error "
            f"and re-run `kestrel migrate-llm-config`.",
            file=sys.stderr,
        )
        return 1

    if result.action == "diverged":
        print(
            f"error: kestrel.toml [llm] differs from {result.source_path.name}.\n"
            f"\n{result.diff}\n"
            f"Re-run with --force to let llm_config.toml win, or hand-edit "
            f"kestrel.toml first.",
            file=sys.stderr,
        )
        return 1

    if result.action == "already_clean":
        print(
            f"{result.kestrel_toml_path.name} [llm] already matches "
            f"{result.source_path.name}. Renamed source to "
            f"{result.bak_path.name}; nothing else to do."
        )
        return 0

    # action == "migrated"
    backup_msg = (
        f"  Backup of prior kestrel.toml: {result.backup_path.name}\n"
        if result.backup_path
        else "  (no prior kestrel.toml; created fresh)\n"
    )
    print(
        f"Migrated {result.source_path.name} -> {result.kestrel_toml_path.name} [llm].\n"
        f"  Source renamed to: {result.bak_path.name}\n"
        f"{backup_msg}"
        f"You can now remove {result.bak_path.name} once you've confirmed "
        f"the agent loads correctly."
    )
    return 0


def cmd_migrate_config(args) -> int:
    """Merge legacy model config files into unified ``kestrel.toml``."""
    from kestrel_sovereign.setup.migrate_config import migrate_config

    project_dir = (
        Path(args.project_dir).resolve()
        if args.project_dir
        else _get_project_dir()
    )

    result = migrate_config(project_dir)

    if result.action == "parse_error":
        errors = [
            (
                f"  {source.source_path.name}: {source.error}"
                if source.section_path == "destination"
                else (
                    f"  {source.source_path.name} -> "
                    f"[{source.section_path}]: {source.error}"
                )
            )
            for source in result.sources
            if source.action == "parse_error"
        ]
        print(
            "error: one or more model config files are not valid TOML.\n"
            + "\n".join(errors)
            + "\n\nNo files were changed. Fix the syntax error and re-run "
            "`kestrel migrate-config`.",
            file=sys.stderr,
        )
        return 1

    migrated = [
        source for source in result.sources if source.action == "migrated"
    ]
    already_clean = [
        source for source in result.sources if source.action == "already_clean"
    ]
    missing = [
        source for source in result.sources if source.action == "no_source"
    ]

    if result.action == "migrated":
        lines = [
            f"Migrated legacy model config into {result.kestrel_toml_path.name}:"
        ]
        lines.extend(
            f"  {source.source_path.name} -> [{source.section_path}]"
            for source in migrated
        )
        lines.extend(
            f"  skipped [{source.section_path}] (already present)"
            for source in already_clean
        )
        lines.extend(
            f"  skipped {source.source_path.name} (not found)"
            for source in missing
        )
        lines.append(
            f"  Backup of prior kestrel.toml: {result.backup_path.name}"
            if result.backup_path
            else "  (no prior kestrel.toml; created fresh)"
        )
        print("\n".join(lines))
        return 0

    if result.action == "already_clean":
        print(
            f"{result.kestrel_toml_path.name} already has the unified model "
            "config sections; nothing to migrate."
        )
        return 0

    print(
        "Nothing to migrate: model_mandate.toml and model_catalog.toml were "
        f"not found. Configure them in {result.kestrel_toml_path.name} under "
        "[llm.mandate] and [llm.catalog]."
    )
    return 0


def cmd_migrate_a2a(args) -> int:
    """Preview or apply the offline native A2A data cutover."""
    from kestrel_sovereign.cli_migrate_a2a import run
    return run(args)


def cmd_migrate_encryption(args) -> int:
    """One-shot: encrypt pre-migration plaintext rows at rest (#1401).

    Thin wrapper — the real logic lives in
    ``kestrel_sovereign.security.encryption_backfill.cli_run`` so the
    test suite can drive it without paying the full ``cli.py`` import
    cost (which transitively pulls KestrelAgent + LLM stack and trips
    on in-flight sibling work like ``ProviderCapabilities``).
    """
    from kestrel_sovereign.security.encryption_backfill import cli_run
    return cli_run(args)


def _agent_holder(project_dir, agent_name, agent_cfg):
    """Which process is serving this agent, or may be; None when none is.

    Returns a :class:`~kestrel_sovereign.multi_agent.liveness.AgentHolder`:
    the evidence, and the remedy the caller should print.

    Two launcher records can name an agent's process, and only one of them is
    per agent. In the default in-process mode ``kestrel start`` writes ONLY
    ``logs/.host.pid``: every agent runs inside that one host, so a per-agent
    check finds no file and reports the agent stopped while the host is
    actively serving its SQLite. That is the #2920 guard failure, measured on
    a live host — four agents up 22h under one shared PID, all four reported
    "not running". A server started without ``kestrel start`` writes neither,
    and is found by the serving record it writes itself (#3522).

    The remedy differs by mode, which is why this returns it rather than a
    bool: ``kestrel terminate <agent>`` cannot terminate an agent that has no
    process of its own, so prescribing it in in-process mode gives an
    operator advice that can never work, and every retry refuses again.

    Liveness that cannot be established counts as running: a guard that
    waves through a database another process may be holding costs more than
    a refusal the operator can clear.
    """
    from kestrel_sovereign.multi_agent.liveness import agent_holder

    return agent_holder(
        project_dir, agent_name, (project_dir / agent_cfg.data_dir).resolve()
    )


def _report_agent_running(agent_name, holder) -> None:
    """Refuse to write an agent's database while a process may serve it."""
    print(
        f"error: agent '{agent_name}' appears to be running ({holder.evidence}). "
        f"Stop it first to avoid DB corruption: {holder.remedy}.",
        file=sys.stderr,
    )


def _agent_appears_running(project_dir, agent_name, agent_cfg) -> bool:
    """Whether anything is holding this agent's database."""
    return _agent_holder(project_dir, agent_name, agent_cfg) is not None


def cmd_setup(args) -> int:
    """Run the setup wizard."""
    from kestrel_sovereign.setup.context import Flow
    from kestrel_sovereign.setup.wizard import build_context, run_wizard

    if args.check and args.reset:
        # --check is read-only by contract; --reset writes (moves files
        # aside). Combining them silently moved .env / kestrel.toml to
        # backups before the check phase ever ran. Reject the combo
        # rather than picking a winner.
        print(
            "error: --check and --reset are mutually exclusive. "
            "--check is read-only; --reset moves files to backups.",
            file=sys.stderr,
        )
        return 2

    project_dir = _get_project_dir()

    if args.check:
        flow = Flow.CHECK
    elif args.quickstart:
        flow = Flow.QUICKSTART
    else:
        flow = Flow.INTERACTIVE

    is_test_instance = bool(args.test) or os.environ.get(
        "KESTREL_TEST_INSTANCE", ""
    ).lower() in ("1", "true", "yes")

    ctx = build_context(
        project_dir,
        flow=flow,
        reset=args.reset,
        is_test_instance=is_test_instance,
    )

    # Load the target home's *non-key* environment before the wizard runs so an
    # existing home's config (e.g. KESTREL_DID_WEB_DOMAIN=agents.example.com) is
    # honored instead of being ignored and defaulted to localhost (#2468).
    # Deliberately excludes KESTREL_DATA_KEY — its custody is resolved by the
    # keys/agent step so an exported⇄persisted conflict is still detected — and
    # is skipped entirely under --reset (which regenerates config from scratch)
    # and CHECK (read-only). Inception itself no longer loads .env at import
    # time, so this is the sole target-aware load for the wizard path.
    if not args.reset and flow is not Flow.CHECK:
        from kestrel_sovereign.setup.steps.keys import DATA_KEY_ENV

        load_project_env(project_dir, exclude=(DATA_KEY_ENV,))

    return run_wizard(
        ctx,
        only_step=args.step,
        core_only=getattr(args, "core_only", False),
    )


def _maybe_first_run_setup(project_dir: Path) -> Optional[int]:
    """If this looks like a truly fresh checkout, offer to run setup.

    Fires only when **all** of these are true:

      1. We are NOT inside a git worktree (worktrees never carry the
         user's gitignored state — ``.env``, ``multi_agent.toml`` — and the
         hook would always misfire there). Detected by ``.git`` being a
         FILE (gitdir pointer) rather than a directory.
      2. ``.env`` is absent, AND
      3. There are no agents registered in the multi_agent.

    A user who has already inceptioned an agent (``kestrel create``) has
    done deliberate setup; we must not block ``kestrel start`` for them
    even if their ``.env`` is missing — inception falls back to plaintext
    key storage when ``KESTREL_DATA_KEY`` is unset, and the CI clean-
    install workflow exercises exactly that path.

    Returns:
        ``None`` to proceed with start as normal.
        ``0`` if the user just finished setup successfully — caller should
            re-read multi_agent and continue starting.
        Non-zero if the user declined / setup failed — caller exits.

    Honors ``KESTREL_SKIP_FIRST_RUN=1`` to bypass entirely.
    """
    if os.environ.get("KESTREL_SKIP_FIRST_RUN", "").lower() in ("1", "true", "yes"):
        return None

    # Worktree detection: the user's deliberate state (.env, multi_agent.toml)
    # lives in the main checkout, not here. A worktree's .git is a file
    # containing a `gitdir:` pointer; a main checkout's .git is a directory.
    # Without this guard, running any `kestrel` command from inside a
    # worktree (a normal dev workflow) misfires the wizard on real users
    # who already have a valid setup at the main checkout.
    git_marker = project_dir / ".git"
    if git_marker.is_file():
        return None

    env_path = project_dir / ".env"
    if env_path.exists():
        return None

    # Only treat a missing .env as "fresh checkout" if no agents exist.
    multi_agent_path = project_dir / MULTI_AGENT_CONFIG_FILENAME
    if multi_agent_path.exists():
        try:
            existing_multi_agent = MultiAgentConfig.load(
                multi_agent_path, auto_discover_fallback=False
            )
            if existing_multi_agent.get_local_agents():
                return None
        except Exception:
            # If multi_agent parsing fails, fall through to the prompt path.
            pass

    from kestrel_sovereign.setup.prompts import is_tty

    if not is_tty():
        print("No .env found. Run: kestrel setup --quickstart")
        return 1

    print("No .env found — looks like a fresh checkout.")
    try:
        answer = input("Run `kestrel setup` now? [Y/n] ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        print()
        return 1
    if answer in ("", "y", "yes"):
        from kestrel_sovereign.setup.context import Flow
        from kestrel_sovereign.setup.wizard import build_context, run_wizard

        ctx = build_context(project_dir, flow=Flow.INTERACTIVE, reset=False)
        rc = run_wizard(ctx)
        if rc != 0:
            return rc
        return None  # Proceed with start
    print("Skipped. Re-run later with: kestrel setup")
    return 1


# ---------------------------------------------------------------------------
# Feature CLI commands
# ---------------------------------------------------------------------------

def _load_kestrel_toml(project_dir: Path) -> dict:
    """Load kestrel.toml from project dir. Returns empty dict if not found."""
    import toml
    toml_path = project_dir / "kestrel.toml"
    if not toml_path.exists():
        return {}
    try:
        return toml.load(toml_path)
    except Exception:
        return {}


def _save_kestrel_toml(project_dir: Path, data: dict) -> None:
    """Save data to kestrel.toml in project dir, preserving existing content."""
    import toml
    toml_path = project_dir / "kestrel.toml"

    # Load existing content and merge
    existing = _load_kestrel_toml(project_dir)
    existing.update(data)

    with open(toml_path, "w", encoding="utf-8") as f:
        toml.dump(existing, f)


def _get_toml_disabled_features(project_dir: Path) -> list:
    """Read disabled features list from kestrel.toml [features] section."""
    data = _load_kestrel_toml(project_dir)
    return data.get("features", {}).get("disabled", [])


def _set_toml_disabled_features(project_dir: Path, disabled: list) -> None:
    """Write disabled features list to kestrel.toml [features] section."""
    data = _load_kestrel_toml(project_dir)
    if "features" not in data:
        data["features"] = {}
    data["features"]["disabled"] = sorted(set(disabled))
    _save_kestrel_toml(project_dir, data)


def cmd_skills(args) -> int:
    """Dispatch skills subcommands."""
    skills_commands = {
        "search": cmd_skills_search,
    }

    handler = skills_commands.get(args.skills_command)
    if handler is None:
        print("Usage: kestrel skills {search}")
        return 1
    return handler(args)


def cmd_skills_search(args) -> int:
    """Search all skills by name or tag."""
    from kestrel_sovereign.feature_registry import load_registry

    query = args.query.lower()
    registry = load_registry()

    matches = []
    for pkg_name, info in registry.items():
        for skill in info.skills:
            if (query in skill.name.lower()
                    or query in skill.description.lower()
                    or query in skill.category.lower()
                    or any(query in t.lower() for t in skill.tags)):
                matches.append((pkg_name, skill))

    if not matches:
        print(f"No skills matching '{args.query}'")
        return 0

    print()
    print(f"  {'SKILL':<24} {'PACKAGE':<16} {'DESCRIPTION'}")
    print(f"  {'─' * 60}")
    for pkg_name, skill in matches:
        print(f"  {skill.name:<24} {pkg_name:<16} {skill.description}")
    print()
    return 0


def cmd_config(args) -> int:
    """Show or edit agent config."""
    from kestrel_sovereign.agent_config import AgentConfig, find_agent_dir

    agent_dir = find_agent_dir(args.agent_dir)
    if not agent_dir:
        print("No agent directory found")
        return 1

    config = AgentConfig.from_directory(agent_dir)

    if args.set_port:
        config.port = args.set_port
        config.save()
        print(f"Port set to {args.set_port}")

    if args.set_name:
        config.name = args.set_name
        config.save()
        print(f"Name set to {args.set_name}")

    if args.init:
        config.save()
        print(f"Config created: {config.config_file}")

    # Show current config
    print(f"\n{config.name}")
    print(f"   Directory: {config.agent_dir}")
    print(f"   Port:      {config.port}")
    print(f"   Host:      {config.host}")
    print(f"   Config:    {config.config_file}")
    print(f"   Exists:    {'Yes' if config.config_file.exists() else 'No'}")

    return 0


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

# Lifecycle commands live in cli_lifecycle.py (#1678); re-export the public
# handlers + helpers the dispatch table and test suite resolve via
# `kestrel_sovereign.cli.<name>` (patched git/uv update helpers included).
from kestrel_sovereign.cli_lifecycle import (  # noqa: E402
    cmd_start,
    cmd_terminate,
    cmd_restart,
    cmd_update,
    cmd_status,
    cmd_logs,
    _format_uptime,
    _host_pid_file,
    _host_log_file,
    _query_agents_api,
    _reap_orphans_on_port,
    _start_inprocess_mode,
    _resolve_source_checkout,
    _project_dir_is_git,
    _git_working_tree_dirty,
    _run_git_pull,
    _run_git_fetch,
    _run_git_fast_forward,
    _git_head,
    _git_resolve_commit,
    _pull_target_revision,
    _resolve_pull_target,
    _git_reattach_if_safely_detached,
    _run_uv_sync,
    _uv_sync_removals,
    _run_uv_pip_install_editable,
    _run_sync_preflight,
    _run_update_continuation,
    _GitFailedError,
)
from kestrel_sovereign.cli_stop import cmd_stop  # noqa: E402


# Feature commands live in cli_features.py (#1678); re-export the public
# handlers + _resolve_feature_name so `from kestrel_sovereign.cli import ...`
# call sites (the dispatch table below and the test suite) keep resolving.
from kestrel_sovereign.cli_features import (  # noqa: E402
    cmd_feature,
    cmd_feature_list,
    cmd_feature_install,
    cmd_feature_upgrade,
    cmd_feature_sync,
    cmd_feature_status,
    cmd_feature_enable,
    cmd_feature_disable,
    cmd_feature_info,
    cmd_feature_scaffold,
    cmd_feature_skills,
    _resolve_feature_name,
    # Feature-domain helpers exercised directly (or patched) by the test
    # suite via ``kestrel_sovereign.cli.<name>`` — re-exported so those seams
    # keep resolving. The two patched-and-invoked-in-command helpers
    # (_extension_install_run, _query_agent_feature_catalog) are called back
    # through the ``cli`` module inside cli_features so the patch takes effect.
    _extension_install_run,
    _install_backend_argv,
    _install_commands,
    _render_command,
    _render_commands,
    _render_shell,
    _query_agent_feature_catalog,
    _editable_install_path,
    _direct_url_provenance,
    _from_index,
    _file_url_to_path,
    _core_install_shape,
    _core_lock,
    core_lock_check,
    sync_lock_findings,
    CoreInstallGuard,
    _installed_extension_distributions,
    _registry_info_for,
    _load_host_manifest,
    _host_manifest_path,
    _installed_version,
    _installed_requirements,
    _installed_distribution_names,
    _pip_spec,
    _toml_basic_string,
)


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser for the unified CLI."""
    parser = argparse.ArgumentParser(
        prog="kestrel",
        description="Kestrel Sovereign Agent Manager",
    )
    parser.add_argument(
        "--version", action="version", version=f"kestrel {__version__}",
    )

    subparsers = parser.add_subparsers(dest="command")

    # kestrel embeddings audit | reindex  (#1477)
    from kestrel_sovereign.cli_embeddings import add_embeddings_subparser
    add_embeddings_subparser(subparsers)

    # kestrel serve list|up|down|switch|status  (local model servers)
    from kestrel_sovereign.cli_serve import add_serve_subparser
    add_serve_subparser(subparsers)

    # kestrel decisions models|eval  (decision models, #3424)
    from kestrel_sovereign.cli_decisions import add_decisions_subparser
    add_decisions_subparser(subparsers)

    # kestrel corpus exclusions check  (corpus exclusion manifest, #3893)
    from kestrel_sovereign.cli_corpus import add_corpus_subparser
    add_corpus_subparser(subparsers)

    # kestrel start|terminate|restart|update|status|logs
    from kestrel_sovereign.cli_lifecycle import add_lifecycle_subparsers
    add_lifecycle_subparsers(subparsers)

    # Cooperative Stop is intentionally outside process lifecycle.
    from kestrel_sovereign.cli_stop import add_stop_subparser
    add_stop_subparser(subparsers)

    # kestrel list
    subparsers.add_parser("list", help="List all agents in multi_agent")

    # kestrel create <name>
    create_p = subparsers.add_parser("create", help="Create a new agent")
    create_p.add_argument("name", help="Agent name")
    create_p.add_argument("--port", type=int, help="Override port assignment")
    create_p.add_argument(
        "--test",
        action="store_true",
        help="Tag the inceptioned agent as a test instance "
        "(is_test_instance=True + auto test_cycle_id), so it can be "
        "graduated/retired later. Ignored if the agent already exists.",
    )

    # kestrel shell <name>
    shell_p = subparsers.add_parser("shell", help="Interactive CLI chat")
    shell_p.add_argument("name", help="Agent name")
    shell_p.add_argument(
        "--app", type=str, default=None, choices=["elderly"],
        help="Load an application extension",
    )

    # kestrel ask <name> "<message>" — non-interactive one-shot to a
    # RUNNING agent (no in-process boot; scriptable). See #1287.
    ask_p = subparsers.add_parser(
        "ask",
        help="Send one message to a running agent and print its reply "
             "(non-interactive)",
        epilog="Set KESTREL_ASK_API_KEY in this process to use a delegated operator key.",
    )
    ask_p.add_argument("name", help="Agent name")
    ask_p.add_argument("message", help="Message to send")
    ask_p.add_argument(
        "--session", type=str, default=None,
        help="Session id to thread continuity across calls",
    )
    ask_p.add_argument(
        "--json", action="store_true",
        help="Emit the full {response, session_id} envelope as JSON",
    )
    ask_p.add_argument(
        "--timeout", type=float, default=None, metavar="SECONDS",
        help="Read timeout for the agent's reply (default 1800, or "
             "KESTREL_ASK_TIMEOUT_SECONDS); <=0 waits indefinitely. "
             "Connect stays fast so a dead server fails immediately.",
    )

    # kestrel health (deprecated alias for doctor)
    subparsers.add_parser("health", help="(deprecated) alias for `kestrel doctor`")

    # kestrel doctor
    subparsers.add_parser("doctor", help="Diagnose readiness; no changes")

    # kestrel identity harden-exports
    identity_p = subparsers.add_parser(
        "identity",
        help="Maintain private local identity-export custody",
    )
    identity_sub = identity_p.add_subparsers(dest="identity_command")
    identity_sub.add_parser(
        "harden-exports",
        help="Set eligible legacy identity export directories/files to 0700/0600",
    )

    # kestrel storage {health}
    storage_p = subparsers.add_parser(
        "storage", help="Storage health and operations"
    )
    storage_sub = storage_p.add_subparsers(dest="storage_command")
    storage_health_p = storage_sub.add_parser(
        "health",
        help="Check Lighthouse deal lag and GCS fallback readiness",
    )
    storage_health_p.add_argument(
        "--agent",
        default=None,
        help=(
            "Local agent (multi_agent.toml name) whose backups are checked. Its "
            "database supplies its DID and its own Lighthouse credential, so "
            "the check reads the account the agent publishes to"
        ),
    )
    storage_health_p.add_argument(
        "--agent-id",
        default=None,
        help=(
            "Agent identifier used by sync targets (default: the --agent's "
            "DID, else 'default')"
        ),
    )
    storage_health_p.add_argument(
        "--lighthouse-grace-hours",
        type=float,
        default=24.0,
        help="Hours before no-deal Lighthouse snapshots warn (default: 24)",
    )
    storage_health_p.add_argument(
        "--gcs-prefix",
        default="kestrel/",
        help="GCS prefix used by GCSTarget (default: kestrel/)",
    )
    storage_health_p.add_argument(
        "--json", action="store_true", help="Print machine-readable JSON"
    )
    stamp_p = storage_sub.add_parser(
        "stamp-sessions",
        help="Write down which session each legacy conversation row is in",
    )
    stamp_p.add_argument("--db", help="Path to an existing SQLite database")
    stamp_p.add_argument("--dsn", help="PostgreSQL connection string")
    stamp_p.add_argument(
        "--agent-id",
        default=None,
        help="Only this agent (default: every agent in the database)",
    )
    stamp_p.add_argument(
        "--json", action="store_true", help="Print machine-readable JSON"
    )

    # kestrel auth login --route openai:plan
    auth_p = subparsers.add_parser(
        "auth", help="Interactive authentication helpers"
    )
    auth_sub = auth_p.add_subparsers(dest="auth_command")
    auth_login_p = auth_sub.add_parser(
        "login", help="Run an interactive provider login flow"
    )
    auth_login_p.add_argument(
        "--route",
        required=True,
        help="Provider route to authenticate (currently: openai:plan)",
    )

    # kestrel tool-dispatches {failure-rate,recent-failures}
    tool_log_p = subparsers.add_parser(
        "tool-dispatches",
        aliases=["tool-log"],
        help="Query structured tool/subagent dispatch logs",
    )
    tool_log_sub = tool_log_p.add_subparsers(dest="tool_log_command")
    failure_rate_p = tool_log_sub.add_parser(
        "failure-rate",
        help="Summarize per-tool failure rates over the last N turns",
    )
    failure_rate_p.add_argument("agent", help="Agent name from multi_agent.toml")
    failure_rate_p.add_argument(
        "--agent-did",
        help="Agent DID stored in a2a_tool_dispatches.agent_did",
    )
    failure_rate_p.add_argument(
        "--last-n-turns", type=int, default=100, help="Turn window (default: 100)"
    )
    failure_rate_p.add_argument("--db-path", default=None, help="Override DB path")
    failure_rate_p.add_argument("--json", action="store_true")

    recent_failures_p = tool_log_sub.add_parser(
        "recent-failures", help="Show recent non-success tool call rows"
    )
    recent_failures_p.add_argument("agent", help="Agent name from multi_agent.toml")
    recent_failures_p.add_argument(
        "--agent-did",
        help="Agent DID stored in a2a_tool_dispatches.agent_did",
    )
    recent_failures_p.add_argument(
        "--limit", type=int, default=20, help="Maximum rows (default: 20)"
    )
    recent_failures_p.add_argument("--db-path", default=None, help="Override DB path")
    recent_failures_p.add_argument("--json", action="store_true")

    # kestrel setup [step]
    setup_p = subparsers.add_parser(
        "setup", help="Run the setup wizard (idempotent, re-runnable)"
    )
    setup_p.add_argument(
        "step", nargs="?",
        help="Run only this step (default: run all in order). "
             "Installed feature steps and optional steps only run when named "
             "explicitly.",
    )
    setup_p.add_argument(
        "--quickstart", action="store_true",
        help="Accept defaults; only prompt for missing secrets",
    )
    setup_p.add_argument(
        "--check", action="store_true",
        help="Report readiness only, never write or prompt",
    )
    setup_p.add_argument(
        "--core-only", action="store_true",
        help="Run only built-in setup/recovery steps without loading providers",
    )
    setup_p.add_argument(
        "--reset", action="store_true",
        help="Move existing .env and kestrel.toml aside before regenerating",
    )
    setup_p.add_argument(
        "--test", action="store_true",
        help="Mark the inceptioned agent as a test instance "
             "(is_test_instance=True on the agent's properties node, "
             "auto-generated test_cycle_id). Honoured automatically when "
             "KESTREL_TEST_INSTANCE=1 is set in the environment — useful for "
             "CI runners that want every agent they incept tagged as a test.",
    )

    from kestrel_sovereign.cli_migrate_a2a import add_migrate_a2a_subcommand
    add_migrate_a2a_subcommand(subparsers)

    # kestrel migrate-encryption — backfill plaintext rows at rest (#1401)
    migrate_enc_p = subparsers.add_parser(
        "migrate-encryption",
        help="One-shot: encrypt pre-migration plaintext rows at rest "
             "in conversation_history + files (#1401)",
    )
    migrate_enc_p.add_argument(
        "--data-dir", required=True,
        help="Agent data directory containing kestrel_prime.db "
             "(e.g. agent_data/meridian).",
    )
    migrate_enc_p.add_argument(
        "--agent-id", default=None,
        help="Agent DID to scope conversation_history backfill. "
             "Defaults to the DID stored in graph_nodes.",
    )
    migrate_enc_p.add_argument(
        "--dry-run", action="store_true",
        help="Report counts without writing. Safe to run on a live DB.",
    )

    # kestrel migrate-llm-config
    migrate_llm_p = subparsers.add_parser(
        "migrate-llm-config",
        help="One-shot: merge legacy llm_config.toml into kestrel.toml [llm]",
    )
    migrate_llm_p.add_argument(
        "--force", action="store_true",
        help="Overwrite kestrel.toml [llm] when it differs from llm_config.toml. "
             "Without --force, divergent content is reported and the file is left alone.",
    )
    migrate_llm_p.add_argument(
        "--project-dir", default=None,
        help="Project root containing llm_config.toml and kestrel.toml "
             "(defaults to the Kestrel repo root).",
    )

    # kestrel migrate-config
    migrate_config_p = subparsers.add_parser(
        "migrate-config",
        help="One-shot: merge legacy model_mandate.toml/model_catalog.toml "
             "into kestrel.toml [llm.mandate]/[llm.catalog]",
    )
    migrate_config_p.add_argument(
        "--project-dir", default=None,
        help="Project root containing legacy model config files and "
             "kestrel.toml (defaults to the Kestrel repo root).",
    )

    # kestrel constitution {reanchor}
    constitution_p = subparsers.add_parser(
        "constitution",
        help="Constitution lifecycle (reanchor an agent to the current file)",
    )
    constitution_sub = constitution_p.add_subparsers(dest="constitution_command")

    reanchor_p = constitution_sub.add_parser(
        "reanchor",
        help="Reanchor agent to the current canonical KESTREL_CONSTITUTION.md",
    )
    reanchor_p.add_argument(
        "--agent-name", required=True,
        help="Name of the agent (must be in multi_agent.toml)",
    )
    reanchor_p.add_argument(
        "--force", action="store_true",
        help="Required to actually write. Without --force, drift is reported but the DB is untouched.",
    )
    reanchor_p.add_argument(
        "--constitution-path", default=None,
        help=(
            "Constitution file you expect to anchor. Must be the governing "
            "source (the package's KESTREL_CONSTITUTION.md, or the file the "
            "agent's verified source descriptor names); any other path is "
            "refused."
        ),
    )
    reanchor_p.add_argument(
        "--source-descriptor", default=None,
        help=(
            "Descriptor you expect the agent to be governed by (#2553). The "
            "agent's own selection always applies: its "
            "constitution_source_descriptor in multi_agent.toml, then "
            "KESTREL_CONSTITUTION_SOURCE_DESCRIPTOR_PATH from the project "
            ".env. Any other file is refused."
        ),
    )
    reanchor_p.add_argument(
        "--signed-artifact", default=None,
        help=(
            "Detached Sovereign-signed reanchor artifact. Required with "
            "--force; drift-only inspection does not require it."
        ),
    )
    reanchor_p.add_argument(
        "--trust-root", default=None,
        help=(
            "Operator-owned JSON DID document used to verify the artifact. "
            "Defaults to KESTREL_SOVEREIGN_TRUST_ROOT_PATH; conflicting "
            "sources fail closed."
        ),
    )

    anchor_overlay_p = constitution_sub.add_parser(
        "anchor-overlay",
        help="Anchor an agent's per-agent CONSTITUTION.md overlay so its Amendment IX grants are trusted",
    )
    anchor_overlay_p.add_argument(
        "--agent-name", required=True,
        help="Name of the agent (must be in multi_agent.toml)",
    )

    # kestrel config <agent_dir>
    config_p = subparsers.add_parser("config", help="Show/edit agent config")
    config_p.add_argument("agent_dir", nargs="?", help="Agent directory")
    config_p.add_argument("--init", action="store_true", help="Create kestrel.toml")
    config_p.add_argument("--set-port", type=int, help="Set port")
    config_p.add_argument("--set-name", type=str, help="Set name")

    # kestrel feature {list|install|upgrade|sync|status|enable|disable|info|scaffold|skills}
    from kestrel_sovereign.cli_features import add_feature_subparser
    add_feature_subparser(subparsers)

    # kestrel skills {search}
    skills_p = subparsers.add_parser("skills", help="Search and manage skills")
    skills_sub = skills_p.add_subparsers(dest="skills_command")

    skills_search = skills_sub.add_parser("search", help="Search skills by name/tag")
    skills_search.add_argument("query", help="Search query")

    # kestrel release {sign,verify} — Wave 5 of Quantum Hardening (#920).
    # Self-contained module; the import is local so an operator who never
    # touches release commands doesn't pay for the SLH-DSA suite import.
    from kestrel_sovereign.cli_release import add_release_subcommands
    add_release_subcommands(subparsers)

    # kestrel deploy <profile> — sub-PR 1.1 of epic #1050 (bash-to-Python
    # port). Same locality reason: keeps cloud SDK imports out of the
    # hot path for operators who just run `kestrel start`.
    from kestrel_sovereign.cli_deploy import add_deploy_subcommands
    add_deploy_subcommands(subparsers)

    # kestrel verify-install [TESTS...] — sub-PR 2.2 of epic #1050.
    # Local import for the same reason: tempdir/venv/uvicorn machinery
    # is dead weight for operators who never run install verification.
    from kestrel_sovereign.cli_verify_install import (
        add_verify_install_subcommand,
    )
    add_verify_install_subcommand(subparsers)

    # kestrel demo run <name> — sub-PR 3.1 of epic #1050 (port of
    # demos/run.sh). Local import — playwright/uvicorn machinery is
    # dead weight for operators who never run demos.
    from kestrel_sovereign.cli_demo import add_demo_subcommand
    add_demo_subcommand(subparsers)

    # kestrel agent docker {create,chat,retire} — sub-PR 3.2 of epic
    # #1050 (port of scripts/sovereign-agent.sh). Local import — docker
    # subprocess shell-out is dead weight for operators who never use
    # the Docker-isolated lifecycle.
    from kestrel_sovereign.cli_agent_docker import (
        add_agent_docker_subcommand,
    )
    add_agent_docker_subcommand(subparsers)

    # kestrel docker remote {build,run} — sub-PR 3.3 of epic #1050
    # (port of scripts/{build,run}_docker_remote.sh). Local import for
    # the same reason.
    from kestrel_sovereign.cli_docker_remote import add_docker_subcommand
    add_docker_subcommand(subparsers)

    # kestrel docker build <preset> — sub-PR 4 of epic #1050 (port of
    # scripts/docker/build_*.sh). Hangs under the same ``kestrel
    # docker`` parent as ``remote`` via the shared
    # ``get_or_create_docker_subparsers`` helper.
    from kestrel_sovereign.cli_docker_build import (
        add_docker_build_subcommand,
    )
    add_docker_build_subcommand(subparsers)

    # kestrel ipfs {build,deploy,pin} — sub-PR 4 of epic #1050 (port of
    # scripts/ipfs/{build,deploy,pin_agents}.sh). Local import — gcloud
    # / urllib / sqlite machinery is dead weight for operators who
    # never run a self-hosted IPFS node.
    from kestrel_sovereign.cli_ipfs import add_ipfs_subcommand
    add_ipfs_subcommand(subparsers)

    # kestrel runpod {deploy,status,stop,kill} — sub-PR 4 of epic #1050
    # (port of scripts/runpod/deploy_lora_trainer.sh). Local import —
    # the kestrel-cloud-runpod package may not be installed.
    from kestrel_sovereign.cli_runpod import add_runpod_subcommand
    add_runpod_subcommand(subparsers)

    # Feature-contributed CLI groups — discovered via the
    # ``kestrel_sovereign.cli`` entry-point group so a feature package can add
    # a `kestrel <feature> ...` subcommand with zero edits here (#2046). Runs
    # last so the core groups above are reserved and win any name collision.
    from kestrel_sovereign.cli_extensions import register_cli_extensions
    register_cli_extensions(subparsers)

    # kestrel help [command] — a real command, not just a flag, so users
    # aren't required to already know `-h`/`--help` syntax to ask for help.
    help_p = subparsers.add_parser("help", help="Show help for kestrel or a specific command")
    help_p.add_argument(
        "topic", nargs="?", help="Command to show help for (e.g. `kestrel help feature`)",
    )

    # Stashed so `kestrel help <topic>` can look up the topic's own parser
    # without re-walking the registration above.
    parser._kestrel_subparsers = subparsers  # type: ignore[attr-defined]

    return parser


def _ensure_utf8_stdio() -> None:
    """Reconfigure stdout/stderr to UTF-8 so emoji output doesn't crash on
    Windows consoles that default to cp1252.

    Without this, ``kestrel create`` and other commands that print emoji
    raise ``UnicodeEncodeError: 'charmap' codec can't encode character ...``
    on stock Windows PowerShell / cmd. Safe no-op on Linux/macOS.
    """
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
        except (AttributeError, ValueError):
            # Older Python or already-detached stream — nothing to do.
            pass


def main() -> int:
    """Main entry point for the kestrel CLI."""
    _ensure_utf8_stdio()
    # Only ``ask`` reads a delegated operator key. Withhold it before anything
    # else runs, extension registration included: every other command may
    # start servers, agents or tools, and none of them may inherit it.
    from kestrel_sovereign.auth import ASK_API_KEY_ENV, withhold_ask_api_key

    ask_api_key = os.environ.get(ASK_API_KEY_ENV)
    withhold_ask_api_key(os.environ)
    parser = build_parser()
    args = parser.parse_args()
    if args.command == "ask":
        if ask_api_key is None:
            os.environ.pop(ASK_API_KEY_ENV, None)
        else:
            os.environ[ASK_API_KEY_ENV] = ask_api_key

    if not args.command:
        parser.print_help()
        return 1

    if args.command == "help":
        topic = getattr(args, "topic", None)
        subparsers = getattr(parser, "_kestrel_subparsers", None)
        topic_parser = subparsers.choices.get(topic) if subparsers and topic else None
        if topic and topic_parser is None:
            print(f"kestrel help: no such command '{topic}'\n")
            parser.print_help()
            return 1
        (topic_parser or parser).print_help()
        return 0

    from kestrel_sovereign.cli_release import cmd_release
    from kestrel_sovereign.cli_deploy import cmd_deploy
    from kestrel_sovereign.cli_verify_install import cmd_verify_install
    from kestrel_sovereign.cli_demo import cmd_demo
    from kestrel_sovereign.cli_agent_docker import cmd_agent
    from kestrel_sovereign.cli_docker_remote import cmd_docker
    from kestrel_sovereign.cli_ipfs import cmd_ipfs
    from kestrel_sovereign.cli_runpod import cmd_runpod
    from kestrel_sovereign.cli_embeddings import run as cmd_embeddings
    from kestrel_sovereign.cli_serve import run as cmd_serve
    from kestrel_sovereign.cli_decisions import run as cmd_decisions
    from kestrel_sovereign.cli_corpus import run as cmd_corpus

    commands = {
        "start": cmd_start,
        "stop": cmd_stop,
        "terminate": cmd_terminate,
        "restart": cmd_restart,
        "update": cmd_update,
        "status": cmd_status,
        "logs": cmd_logs,
        "list": cmd_list,
        "create": cmd_create,
        "shell": cmd_shell,
        "ask": cmd_ask,
        "health": cmd_health,
        "doctor": cmd_doctor,
        "identity": cmd_identity,
        "storage": cmd_storage,
        "auth": cmd_auth,
        "tool-dispatches": cmd_tool_log,
        "tool-log": cmd_tool_log,
        "setup": cmd_setup,
        "constitution": cmd_constitution,
        "migrate-llm-config": cmd_migrate_llm_config,
        "migrate-config": cmd_migrate_config,
        "migrate-encryption": cmd_migrate_encryption,
        "migrate-a2a": cmd_migrate_a2a,
        "config": cmd_config,
        "feature": cmd_feature,
        "skills": cmd_skills,
        "release": cmd_release,
        "deploy": cmd_deploy,
        "verify-install": cmd_verify_install,
        "demo": cmd_demo,
        "agent": cmd_agent,
        "docker": cmd_docker,
        "ipfs": cmd_ipfs,
        "runpod": cmd_runpod,
        "embeddings": cmd_embeddings,
        "serve": cmd_serve,
        "decisions": cmd_decisions,
        "corpus": cmd_corpus,
    }

    # Core dispatch dict first; then the extension registry. Feature-contributed
    # CLI groups (discovered via the ``kestrel_sovereign.cli`` entry-point group)
    # register their handler through argparse's ``set_defaults(_handler=...)`` —
    # the same convention cli_serve / cli_embeddings use — which we drain here
    # for any command core doesn't own (#2046).
    handler = commands.get(args.command)
    if handler is None:
        handler = getattr(args, "_handler", None)
    if handler is None:
        parser.print_help()
        return 1

    return handler(args)


if __name__ == "__main__":
    sys.exit(main())
