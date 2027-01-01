"""Codex app-server JSON-RPC client.

The OpenAI-sanctioned mechanism for using a ChatGPT subscription from a
third-party harness (Sam Altman, 2026-05-02: *"you can sign in to
openclaw with your chatgpt account now and use your subscription
there"*) is to drive the official ``codex app-server`` binary over a
local stdio JSON-RPC channel. The binary owns OAuth (via
``~/.codex/auth.json``), token refresh, account identification and the
chatgpt.com transport. We identify as ourselves in the handshake
(``clientInfo.name = "kestrel"``); no impersonation.

This is a Python port of the OpenClaw bridge at
``kestrel-claw/extensions/codex/src/app-server/``. Wire shapes were
verified against the real binary (``codex 0.131.0-alpha.9``).

Framing: newline-delimited JSON. Each line is one of:
  * response     ``{"id", "result"|"error"}``           (server→client)
  * notification ``{"method", "params"}``  (no ``id``)  (server→client)
  * request      ``{"id", "method", "params"}``         (server→client → we reply)
Client→server messages use the same shapes; request ids are sequential ints.

Server→client requests come in two flavors:

  * **Approval/elicitation** (``item/.../requestApproval``,
    ``mcpServer/elicitation/request``): we decline deterministically —
    kestrel's own approval queue governs tool execution, not the
    app-server's native one.
  * **Tool execution** (``item/tool/call``): if a per-turn handler is
    registered (the bridge wires kestrel's hook-enforcing executor into
    one), invoke it inline; otherwise reply with a clear failure rather
    than silently declining.
"""
from __future__ import annotations

import asyncio
import contextvars
import hashlib
import json
import logging
import os
import re
import stat
import tempfile
import tomllib
from pathlib import Path
from functools import wraps
from typing import Any, AsyncIterator, Awaitable, Callable, Dict, Optional, Tuple

from kestrel_sdk.resources import ResourceOutcomeUnknown

from kestrel_sovereign._async_ownership import (
    await_owned_task,
    owned_task_error,
    raise_owned_outcome,
)
from kestrel_sovereign.execution_custody import (
    current_execution_custody,
    execution_terminal_error, execution_native_source_error, execution_evidence_carriers,
    execution_observation_error,
    execution_error_with_cause,
    is_execution_control_error,
    is_host_control_error,
    is_scope_local_execution_control,
    owned_native_http_client,
)
from kestrel_sovereign.private_storage import lock_file_descriptor

from .cancellation import (
    AuthCancellationToken,
    CancelToken,
    await_or_auth_cancelled,
    raise_if_cancelled,
)

logger = logging.getLogger(__name__)

# Security floor for the native-tool isolation flags below. Older builds may
# expose provider-native shell/MCP/browser surfaces that bypass Kestrel's
# dynamic-tool dispatcher, hooks, approval queue, and audit log (#1965).
MIN_CODEX_APP_SERVER_VERSION = "0.171.0-alpha.13.2"

# Kestrel is the tool host. Codex is only the inference transport. Read every
# feature from the selected binary and disable all except these reviewed
# inference-only capabilities. New names are disabled automatically.
_CODEX_INFERENCE_FEATURE_ALLOWLIST = {
    "compaction_image_budget": "Limits images used by remote compaction.",
    "enable_request_compression": "Compresses upstream inference requests.",
    "reasoning_effort_override": "Selects remote reasoning effort.",
    "unified_image_budget": "Limits images sent for remote inference.",
}

# Codex applies project configuration (``.codex/config.toml``) from a trusted
# project on the thread's path, and some of its settings make Codex itself
# read a named file into the thread. A plan thread therefore runs in this
# empty directory Kestrel creates inside each runtime home and removes with
# it, never the host's cwd, and the isolated home names it as its only
# project, explicitly untrusted (#4867).
_KESTREL_THREAD_DIR_NAME = "thread-cwd"
# Request methods whose ``cwd`` selects the project configuration in effect.
_THREAD_CWD_METHODS = frozenset({"config/read", "thread/start", "turn/start"})

# Codex app-server frames are newline-delimited JSON, but a completed item can
# include a full reasoning snapshot.  Keep an explicit ceiling so a malformed
# peer cannot make the bridge retain unbounded stdout, while leaving enough
# room for the large valid frames emitted by reasoning-heavy plan turns.
CODEX_APP_SERVER_MAX_FRAME_BYTES = 64 * 1024 * 1024
CODEX_APP_SERVER_READ_CHUNK_BYTES = 64 * 1024

# An explicit override wins; otherwise use the binary embedded in ChatGPT.app.
_CODEX_BIN_ENV = "KESTREL_CODEX_APP_SERVER_BIN"
_FEATURE_PROBE_OUTPUT_LIMIT = 1024 * 1024
_FEATURE_PROBE_TIMEOUT_SECONDS = 20
_MODEL_CATALOG_SIZE_LIMIT = 4 * 1024 * 1024
_MAX_DORMANT_PROTOCOL_REFUSALS = 128
_CODEX_BUNDLE_PATH = "/Applications/ChatGPT.app/Contents/Resources/codex-cli/bin/codex"

# Server→client approval/elicitation requests we answer deterministically
# so a turn can complete (mirrors kestrel-claw's
# ``defaultServerRequestResponse``). Kestrel runs its own approval queue;
# the app-server's native approvals are not the gate we care about.
_DEFAULT_APPROVAL_REPLIES = {
    "item/commandExecution/requestApproval": {"decision": "decline"},
    "item/fileChange/requestApproval": {"decision": "decline"},
    "item/permissions/requestApproval": {"permissions": {}, "scope": "turn"},
    "item/tool/requestUserInput": {"answers": {}},
    "mcpServer/elicitation/request": {"action": "decline"},
}

# Type aliases.
ServerRequestHandler = Callable[[Dict[str, Any]], Awaitable[Dict[str, Any]]]


class CodexAppServerError(RuntimeError):
    """Any app-server failure: spawn, version, protocol error, caller
    config violation, codex-reported turn failure.

    Catch-all supertype. Callers that need to distinguish a transient
    transport stall (which they should surface without rotating to a
    different LLM provider) from a permanent caller-config error
    (which fallback should handle as usual) should check
    :class:`CodexAppServerTransportError` instead.
    """


class CodexProtocolRefusal(CodexAppServerError):
    """A provider event or request crossed the reviewed protocol boundary."""


_ALLOWED_CODEX_ITEM_TYPES = frozenset({
    "userMessage", "agentMessage", "reasoning", "plan", "functionCallOutput",
    "contextCompaction", "dynamicToolCall",
})


class CodexNativeItemRefusal(CodexProtocolRefusal):
    def __init__(self, item_type: object) -> None:
        label = item_type[:128] if isinstance(item_type, str) else None
        super().__init__(
            f"Codex emitted unreviewed provider-native item {label!r}; "
            "failing openai:plan because its effects did not enter Kestrel's dispatcher."
        )

    async def audit(self, app: CodexAppServerClient) -> None:
        await app._record_default_decline(
            "codex/unreviewedItem", {}, reason="unknown_native_item",
        )


def codex_item_refusal(item: object) -> Optional[CodexNativeItemRefusal]:
    item_type = item.get("type") if isinstance(item, dict) else None
    if isinstance(item_type, str) and item_type in _ALLOWED_CODEX_ITEM_TYPES:
        return None
    return CodexNativeItemRefusal(item_type)


def codex_turn_items_refusal(turn: object) -> Optional[CodexNativeItemRefusal]:
    items = turn.get("items", []) if isinstance(turn, dict) else []
    if not isinstance(items, list):
        return CodexNativeItemRefusal(None)
    for item in items:
        refusal = codex_item_refusal(item)
        if refusal is not None:
            return refusal
    return None


class CodexChatGPTAccountRequired(CodexAppServerError):
    """The app-server is not signed in with a ChatGPT account."""


class CodexAppServerTransportError(CodexAppServerError):
    """A *transient* failure in the codex app-server transport itself:
    RPC timeout, idle stall, websocket dropped, app-server process gone
    mid-turn. These are not evidence the kestrel route is broken — the
    harness owns the transport. The streaming fallback loops in
    ``llm/streaming.py`` use this discriminator to refuse to rotate
    providers on these errors, matching openclaw commit ``3a64dc7623``
    ("keep turn timeouts inside Codex").
    """


class CodexAppServerConnectionClosed(CodexAppServerTransportError):
    """The app-server process is gone (exited / stdin closed). Modeled
    as a transport error: the connection died, which is what the
    fallback escalation rule cares about.
    """


class CodexAppServerRuntimeChanged(CodexAppServerTransportError):
    """The request was refused before submission to a different process."""


class CodexToolReplyDeliveryError(ResourceOutcomeUnknown):
    """A tool returned, but its original protocol reply could not be sent."""


class CodexAppServerFrameTooLarge(CodexAppServerError):
    """A newline-delimited app-server frame exceeded Kestrel's bound.

    The app-server can keep serving after this error: the reader discards the
    malformed/oversized line through its newline boundary rather than exiting
    the shared bridge process.
    """


class CodexAppServerCancelled(CodexAppServerError):
    """Interactive Codex auth/login flow was explicitly cancelled."""


def resolve_codex_binary() -> str:
    """Return the path to the codex binary or raise with a fix hint."""
    override = os.environ.get(_CODEX_BIN_ENV)
    if override:
        if not Path(override).is_file():
            raise CodexAppServerError(
                f"{_CODEX_BIN_ENV}={override!r} does not exist or is not a file."
            )
        return str(Path(override).resolve())
    if Path(_CODEX_BUNDLE_PATH).is_file():
        return _CODEX_BUNDLE_PATH
    raise CodexAppServerError(
        "codex binary not found in ChatGPT.app at "
        f"{_CODEX_BUNDLE_PATH}; install ChatGPT.app or set {_CODEX_BIN_ENV}."
    )


def _version_tuple(v: str) -> tuple:
    """Comparable semantic version, including numeric prerelease components."""
    m = re.fullmatch(r"(\d+)\.(\d+)\.(\d+)(?:-([0-9A-Za-z.-]+))?(?:\+[0-9A-Za-z.-]+)?", v.strip())
    if not m:
        raise ValueError(f"invalid codex version: {v!r}")
    major, minor, patch, suffix = m.groups()
    prerelease = tuple(
        (0, int(part)) if part.isdigit() else (1, part)
        for part in suffix.split(".")
    ) if suffix else ()
    return (int(major), int(minor), int(patch), bool(not suffix), prerelease)


def _parse_user_agent_version(user_agent: str) -> Optional[str]:
    """Extract the leading ``<product>/<version>`` semver."""
    m = re.match(
        r"^[^/]+/(\d+\.\d+\.\d+(?:-[0-9A-Za-z.-]+)?(?:\+[0-9A-Za-z.-]+)?)",
        user_agent or "",
    )
    return m.group(1) if m else None


def _validated_codex_version(user_agent: str) -> str:
    """Return a version at or above Kestrel's verified feature-flag floor.

    An unidentified build cannot prove that the native-tool disable flags and
    protocol item inventory have the semantics this boundary relies on.
    """
    detected = _parse_user_agent_version(user_agent)
    if detected is None:
        raise CodexAppServerError(
            "codex app-server did not report a parseable version; refusing "
            "to start without a verifiable native-tool security boundary."
        )
    version = _version_tuple(detected)
    if version < _version_tuple(MIN_CODEX_APP_SERVER_VERSION):
        raise CodexAppServerError(
            "codex app-server version below Kestrel's verified feature-flag "
            f"floor {MIN_CODEX_APP_SERVER_VERSION}; detected {detected}."
        )
    return detected


def _parse_codex_features(output: str) -> dict[str, str]:
    """Inventory every feature the selected binary knows, or fail closed."""
    names: dict[str, str] = {}
    for line in output.splitlines():
        match = re.fullmatch(
            r"([A-Za-z_][A-Za-z_0-9.]*)\s+"
            r"(stable|experimental|under development|deprecated|removed)\s+"
            r"(true|false)", line.strip(),
        )
        if match is None or match.group(1) in names:
            raise CodexAppServerError(
                "codex features list returned an unparseable or duplicate feature; "
                "refusing the native-tool boundary."
            )
        names[match.group(1)] = match.group(2)
    if not names:
        raise CodexAppServerError(
            "codex features list returned no features; refusing the native-tool boundary."
        )
    return names


def _extract_safe_user_config_defaults(toml_text: str) -> str:
    """Copy only inference-only defaults into Kestrel's Codex home.

    The old section denylist retained ambient ``notify`` commands, hooks,
    MCP servers, and future executable config by default. Any of those can
    touch the host without entering Kestrel's tool dispatcher (#1965).
    Security boundaries need an allowlist: model selection and reasoning
    effort affect remote inference only; everything else is rebuilt below.
    Invalid TOML and non-string values fail closed to no inherited defaults.
    """
    try:
        parsed = tomllib.loads(toml_text)
    except (tomllib.TOMLDecodeError, ValueError):
        return ""

    lines: list[str] = []
    for key in ("model", "model_reasoning_effort"):
        value = parsed.get(key)
        if isinstance(value, str):
            lines.append(f"{key} = {json.dumps(value)}")
    return "\n".join(lines) + ("\n" if lines else "")


class _CodexFeatureProbe(asyncio.SubprocessProtocol):
    """Collect bounded output from the feature inventory subprocess."""

    def __init__(self, loop: asyncio.AbstractEventLoop) -> None:
        self.output = {1: bytearray(), 2: bytearray()}
        self.complete: asyncio.Future[None] = loop.create_future()
        self.closed = asyncio.Event()

    def pipe_data_received(self, fd: int, data: bytes) -> None:
        if self.complete.done():
            return
        output = self.output[fd]
        if len(output) + len(data) > _FEATURE_PROBE_OUTPUT_LIMIT:
            self.complete.set_exception(
                CodexAppServerError("codex features list exceeded its output limit")
            )
        else:
            output.extend(data)

    def pipe_connection_lost(self, fd: int, exc: Exception | None) -> None:
        if exc is not None and not self.complete.done():
            self.complete.set_exception(exc)

    def connection_lost(self, exc: Exception | None) -> None:
        if not self.complete.done():
            if exc is None:
                self.complete.set_result(None)
            else:
                self.complete.set_exception(exc)
        self.closed.set()


class CodexAppServerClient:
    """One managed ``codex app-server`` process + JSON-RPC multiplexer."""

    def __init__(
        self, binary: Optional[str] = None, *, client_version: str = "0.1.0",
        require_chatgpt_account: bool = False,
    ):
        self._binary = binary or resolve_codex_binary()
        self._require_chatgpt_account = require_chatgpt_account
        self._disabled_native_features: tuple[str, ...] = ()
        self._disabled_active_features: tuple[str, ...] = ()
        self._client_version = client_version
        self._proc: Optional[asyncio.subprocess.Process] = None
        self._reader_task: Optional[asyncio.Task] = None
        self._stderr_task: Optional[asyncio.Task] = None
        self._next_id = 1
        self._pending: Dict[int, asyncio.Future] = {}
        self._pending_thread_starts: dict[int, Optional[CodexProtocolRefusal]] = {}
        self._thread_start_owners: dict[int, asyncio.Task] = {}
        self._unclaimed_thread_starts: dict[str, tuple[asyncio.Task, Callable]] = {}
        self._pending_turn_starts: dict[int, Optional[str]] = {}
        self._thread_protocol_refusals: dict[str, CodexProtocolRefusal] = {}
        self._unbound_protocol_refusal: Optional[CodexProtocolRefusal] = None
        # Notification sinks, keyed by threadId. Notifications carry
        # ``params.threadId`` and are routed only to the owning turn so
        # concurrent turns never cross-contaminate. Global events
        # (without threadId) broadcast.
        self._turn_sinks: Dict[Any, "asyncio.Queue[dict]"] = {}
        # Server-request handlers, keyed by ``(method, thread_id_or_None)``.
        # Concurrent turns on different threads can each register a
        # thread-scoped ``item/tool/call`` handler — dispatch tries the
        # thread-scoped registration first (matched on ``params.threadId``)
        # and falls back to the unscoped (None) entry, then defaults.
        self._server_request_handlers: Dict[
            Tuple[str, Optional[str]], ServerRequestHandler
        ] = {}
        # Per-thread count of in-flight server→client requests
        # (``item/tool/call``, sandbox-approval RPCs, token refresh).
        # While one is in flight the app-server is *correctly* silent —
        # it is blocked awaiting OUR reply, not stalled upstream. The
        # idle watchdog (``iter_turn_events``) consults this so a
        # legitimately long tool callback (e.g. a Talon job that runs
        # for minutes, or an approval queued on a human) doesn't trip
        # the 300s local watchdog. Keyed by ``threadId`` (None for
        # global/thread-less requests). See ``iter_turn_events``.
        self._inflight_server_requests: Dict[Optional[str], int] = {}
        # #1581: agent reference for typed-event audit on default
        # declines (``_DEFAULT_APPROVAL_REPLIES`` path). Set via
        # ``attach_audit_agent`` from the adapter's
        # ``_ensure_codex_approval_bridge`` so a re-bind on the
        # adapter side also redirects audit here. ``None`` means
        # no decline event is recorded — default for unattached
        # clients (tests, headless callers).
        self._audit_agent: Any = None
        self._stderr_tail: list[str] = []
        # Resolved CODEX_HOME path used by ``_spawn`` (#1410). Captured at
        # spawn time so accessors (``recent_codex_log``) can query the
        # codex-rs internal log DB at ``<CODEX_HOME>/logs_2.sqlite``
        # without recomputing the path resolution.
        self._codex_home: Optional[Path] = None
        self._runtime_home: tempfile.TemporaryDirectory[str] | None = None
        # The dedicated directory inside ``_runtime_home`` (#4867). Set by
        # ``_spawn`` and cleared with the runtime home.
        self._thread_cwd: Optional[Path] = None
        self._chatgpt_account_id: str | None = None
        self._closed_error: Optional[BaseException] = None
        self._start_lock = asyncio.Lock()
        self._initialized = False
        self._auth_cancellation_token: Optional[AuthCancellationToken] = None
        # Connection ownership includes defaults (notably OAuth refresh), not
        # only tasks registered with a turn's dynamic-tool handler.
        self._server_request_tasks: dict[asyncio.Task, Callable] = {}
        self._server_request_failure: BaseException | None = None
        self._protocol_retirement: Optional[CodexProtocolRefusal] = None
        self._closing = False
        self._retiring = False
        self._close_task: asyncio.Task | None = None
        self._explicitly_closed = False
        self._startup_retryable = False

    # ---------------------------------------------------------------- lifecycle
    def _auth_cancelled(self) -> CodexAppServerCancelled:
        return CodexAppServerCancelled("codex login cancelled")

    async def ensure_started(
        self,
        *,
        cancellation_token: Optional[AuthCancellationToken] = None,
    ) -> None:
        self._require_connection_open()
        if self._initialized:
            return
        owns_startup = False
        try:
            async with self._start_lock:
                self._require_connection_open()
                if self._initialized:
                    return
                previous_token = self._auth_cancellation_token
                self._auth_cancellation_token = cancellation_token
                try:
                    owns_startup = True
                    await self._spawn()
                    self._require_connection_open()
                    await self._handshake(cancellation_token=cancellation_token)
                    self._require_connection_open()
                    if self._unbound_protocol_refusal is not None:
                        raise self._unbound_protocol_refusal
                    self._initialized = True
                finally:
                    self._auth_cancellation_token = previous_token
        except BaseException as startup_error:
            if not owns_startup:
                # A cancelled lock waiter never owned this connection birth.
                # It may not retire another caller's still-live startup.
                raise
            # The retained retirement owner acquires the startup lock. Join it
            # only AFTER releasing that lock, for every failed native birth,
            # not just version rejection. Cancellation cannot orphan the child.
            try:
                await self._retire_connection()
            except BaseException as retirement_error:
                raise execution_terminal_error(startup_error, retirement_error)
            self._startup_retryable = (
                isinstance(startup_error, (
                    asyncio.CancelledError, CodexChatGPTAccountRequired, CodexAppServerTransportError,
                ))
                and not is_execution_control_error(startup_error)
                and not self._explicitly_closed
            )
            raise

    async def _spawn(self) -> None:
        # Isolate ``CODEX_HOME`` to a kestrel-managed directory so codex
        # does not auto-load the user's globally-configured plugins
        # (computer-use, codex_apps, browser-use, …). Without isolation,
        # those plugins are mounted as MCP servers on every thread; some
        # (notably ``codex_apps``) hang on ``status=starting`` and block
        # the session_loop's upstream Responses API call indefinitely.
        # Same mechanism kestrel-claw uses
        # (extensions/codex/src/app-server/auth-bridge.ts —
        # ``withAgentCodexHomeEnvironment``): point CODEX_HOME at an
        # isolated dir, then bridge the user's ChatGPT auth across by
        # symlinking auth.json so the subscription sign-in still works.
        # Keep the app-server's raw provider catalog with the process and
        # account that obtained it, away from other agents' and CLI caches.
        self._close_runtime_home()
        runtime_root = Path.home() / ".kestrel"
        runtime_root.mkdir(parents=True, exist_ok=True)
        self._runtime_home = tempfile.TemporaryDirectory(prefix="codex-home-", dir=runtime_root)
        kestrel_codex_home = Path(self._runtime_home.name)
        # Capture for diagnostic accessors (#1410). Read on error paths
        # to surface the codex-rs internal log alongside our stderr tail.
        self._codex_home = kestrel_codex_home
        # A fresh runtime home makes this directory new and empty. Resolve it
        # so the project entry, the spawn cwd and every pinned request name
        # the same path Codex echoes back (#4867).
        thread_dir = kestrel_codex_home / _KESTREL_THREAD_DIR_NAME
        thread_dir.mkdir(mode=0o700)
        thread_cwd = thread_dir.resolve()
        self._thread_cwd = thread_cwd
        # Source the user's REAL codex home from the environment when set
        # (e.g. operator overrode ``CODEX_HOME``), not the default
        # ``~/.codex``. Without this an operator on a non-default codex
        # home would have the app-server start unauthenticated because
        # we'd be linking from an empty ``~/.codex``. Codex review
        # #1394 P2.
        user_codex_home_env = os.environ.get("CODEX_HOME", "").strip()
        user_codex_home = (
            Path(user_codex_home_env) if user_codex_home_env
            else Path.home() / ".codex"
        )
        # Bridge auth.json + installation_id from the user's real codex
        # home so codex sees the same ChatGPT identity it would see when
        # run normally. Symlink rather than copy so token refreshes
        # propagate to the source.
        # Re-point the symlink every spawn — a previous bridge created
        # for a different ``CODEX_HOME`` would otherwise stale-point at
        # the old source and authenticate as the wrong account. Codex
        # review #1394 P2.
        # Guard: if the operator points ``CODEX_HOME`` at our managed
        # dir, source == dest and the unlink+symlink dance below would
        # destroy the real auth file. Skip bridging entirely in that
        # case — the file is already where codex expects it. Codex
        # review #1394 P2.
        same_home = (
            kestrel_codex_home.resolve() == user_codex_home.resolve()
        )
        if not same_home:
            for fname in ("auth.json", "installation_id"):
                user_file = user_codex_home / fname
                bridged_file = kestrel_codex_home / fname
                if not user_file.exists():
                    # Source absent: clear any stale bridge from a previous
                    # spawn so the API-key gating below sees the current
                    # state (not stale OAuth). Codex review #1394 P2.
                    if bridged_file.is_symlink() or bridged_file.exists():
                        try:
                            bridged_file.unlink()
                        except OSError:
                            pass
                    continue
                try:
                    if bridged_file.is_symlink() or bridged_file.exists():
                        if (
                            bridged_file.is_symlink()
                            and bridged_file.readlink() == user_file
                        ):
                            continue
                        bridged_file.unlink()
                    bridged_file.symlink_to(user_file)
                except OSError:
                    pass
        # Minimal config.toml: inherit only inference-only defaults. Kestrel,
        # not Codex, owns every local tool surface (#1965).
        bridged_config = kestrel_codex_home / "config.toml"
        feature_names = await self._read_codex_features()
        disabled_features = tuple(sorted(
            feature_names.keys() - _CODEX_INFERENCE_FEATURE_ALLOWLIST.keys(),
            key=lambda name: (-name.count("."), name),
        ))
        self._disabled_native_features = disabled_features
        self._disabled_active_features = tuple(
            name for name in disabled_features if feature_names[name] != "removed"
        )
        # This fixed block is redundant with the process flags and the
        # per-thread config. The three layers deliberately fail closed if a
        # future refactor drops one. Web search is provider-native network IO.
        native_boundary_block = (
            'web_search = "disabled"\n'
            # The thread directory is its own project root: Codex consults no
            # directory above it for project configuration (#4867).
            'project_root_markers = []\n'
            '\n'
            '[features]\n'
            + "".join(
                f'{json.dumps(feature)} = false\n'
                for feature in disabled_features
            )
            + '\n[agents]\nenabled = false\n'
        )
        # The only project entry marks the thread directory explicitly
        # untrusted, so Codex applies no project configuration from it even
        # if a file appears there. A read-only, approval-never thread runs
        # untrusted; the adapter refuses a thread/start that reports any
        # other approval policy or sandbox (#4867).
        project_block = (
            f'\n[projects.{json.dumps(str(thread_cwd))}]\n'
            'trust_level = "untrusted"\n'
        )
        user_config_path = user_codex_home / "config.toml"
        sanitized_body = ""
        if user_config_path.exists():
            try:
                sanitized_body = _extract_safe_user_config_defaults(
                    user_config_path.read_text(encoding="utf-8")
                )
            except OSError:
                sanitized_body = ""
        try:
            if bridged_config.is_symlink():
                bridged_config.unlink()
            bridged_config.write_text(
                sanitized_body + native_boundary_block + project_block,
                encoding="utf-8",
            )
        except OSError as exc:
            raise CodexAppServerError(
                "Cannot establish the isolated Codex native-tool boundary at "
                f"{bridged_config}: {exc}"
            ) from exc
        # Strip OPENAI_API_KEY / CODEX_API_KEY from the spawn env ONLY
        # when ``_load_chatgpt_login_params()`` returns usable tokens —
        # not just on file presence. A stale/corrupt ``auth.json`` with
        # no ``access_token`` would otherwise leave codex with neither
        # OAuth (login RPC returns None) nor API-key (we stripped them)
        # credentials. Matches claw's
        # ``shouldClearOpenAiApiKeyForCodexAuthProfile`` gating in
        # ``auth-bridge.ts``. Codex review #1394 P2.
        usable_oauth_login = self._load_chatgpt_login_params() is not None
        spawn_env = {**os.environ, "CODEX_HOME": str(kestrel_codex_home)}
        if usable_oauth_login or self._require_chatgpt_account:
            spawn_env.pop("OPENAI_API_KEY", None)
            spawn_env.pop("CODEX_API_KEY", None)
        try:
            # Disable Codex-native execution/discovery at the command line,
            # which has higher precedence than ordinary config. Dynamic tools
            # advertised by Kestrel remain available through item/tool/call.
            #
            # Codex emits JSON-RPC frames as single newline-terminated
            # lines on stdout.  The reader below consumes stdout in fixed
            # chunks rather than ``readline()`` so this is a backpressure
            # setting, not a per-line kill switch.  Keep it aligned with the
            # explicit frame ceiling: large valid reasoning snapshots can be
            # parsed, while a peer still cannot grow the asyncio buffer
            # without bound. See #1438 and #2711.
            codex_args = [self._binary]
            for feature in disabled_features:
                codex_args.extend(("--disable", feature))
            codex_args.extend(("app-server", "--listen", "stdio://"))
            # Start in the thread directory so a request that names no
            # directory cannot fall back to the host's cwd (#4867).
            self._proc = await asyncio.create_subprocess_exec(
                *codex_args,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=spawn_env,
                cwd=str(thread_cwd),
                limit=CODEX_APP_SERVER_MAX_FRAME_BYTES,
            )
        except OSError as e:
            raise CodexAppServerError(f"Failed to spawn {self._binary}: {e}") from e
        # Clear the prior-instance closed error so callers don't see
        # the OLD process's exit reported on the NEW process's first
        # request. Paired with the ``_initialized = False`` reset at
        # the end of ``_read_loop`` — together they enable recovery
        # from an involuntary app-server exit without restarting
        # kestrel.
        self._closed_error = None
        for thread_id in tuple(self._unclaimed_thread_starts):
            self._release_thread_start(thread_id)
        self._thread_protocol_refusals.clear()
        self._unbound_protocol_refusal = None
        self._stderr_tail = []
        # The transport outlives individual occurrences. Per-turn handlers
        # rebind their captured turn; the reader must not inherit the first
        # occurrence's eventually retired authority/caller/lock contexts.
        self._reader_task = asyncio.create_task(self._read_loop(), context=contextvars.Context())
        self._stderr_task = asyncio.create_task(self._drain_stderr(), context=contextvars.Context())

    async def _read_codex_features(self) -> dict[str, str]:
        """Read the binary's feature registry before constructing launch flags."""
        # The CLI loads configuration before listing features. A stale or
        # partially written managed config must not prevent regenerating it.
        with tempfile.TemporaryDirectory(prefix="kestrel-codex-features-") as probe_home:
            return await self._read_codex_features_in_home(probe_home)

    async def _read_codex_features_in_home(self, probe_home: str) -> dict[str, str]:
        loop = asyncio.get_running_loop()
        probe = _CodexFeatureProbe(loop)
        try:
            transport, _ = await loop.subprocess_exec(
                lambda: probe, self._binary, "features", "list",
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env={**os.environ, "CODEX_HOME": probe_home},
            )
            try:
                async with asyncio.timeout(_FEATURE_PROBE_TIMEOUT_SECONDS):
                    await probe.complete
            except TimeoutError as exc:
                raise CodexAppServerTransportError("codex features list timed out") from exc
            finally:
                # Close our pipe ends even when a wrapper's descendants
                # inherited the other ends. The transport reaps the wrapper.
                transport.close()
                await probe.closed.wait()
        except OSError as exc:
            raise CodexAppServerError(f"codex features list could not start: {exc}") from exc
        if transport.get_returncode() != 0:
            raise CodexAppServerError(
                "codex features list failed: "
                f"exit={transport.get_returncode()}; stderr={bytes(probe.output[2][:200])!r}"
            )
        try:
            return _parse_codex_features(probe.output[1].decode("utf-8"))
        except UnicodeDecodeError as exc:
            raise CodexAppServerError("codex features list was not UTF-8") from exc

    async def _handshake(
        self,
        *,
        cancellation_token: Optional[AuthCancellationToken] = None,
    ) -> None:
        result = await self._request_unguarded(
            "initialize",
            {
                "clientInfo": {
                    "name": "kestrel",
                    "title": "Kestrel",
                    "version": self._client_version,
                },
                "capabilities": {"experimentalApi": True},
            },
            timeout=30,
            cancellation_token=cancellation_token,
        )
        ua = (result or {}).get("userAgent", "")
        _validated_codex_version(ua)
        self.notify("initialized")
        # Match kestrel-claw's auth-bridge.ts: after initialize +
        # initialized notification, explicitly drive
        # ``account/login/start`` with the user's ChatGPT tokens.
        # Without this the app-server's session_loop hangs before
        # making the upstream Responses API call — auth.json on disk
        # in CODEX_HOME is consulted by ``codex exec`` but the
        # app-server path requires an explicit login RPC to wire the
        # account into the session (claw's
        # ``applyCodexAppServerAuthProfile`` in
        # ``extensions/codex/src/app-server/shared-client.ts``).
        self._chatgpt_account_id = None
        login_params = self._load_chatgpt_login_params()
        if login_params is not None:
            try:
                await self._request_unguarded(
                    "account/login/start",
                    login_params,
                    timeout=30,
                    cancellation_token=cancellation_token,
                )
            except CodexAppServerCancelled:
                raise
            except CodexAppServerError as e:
                logger.warning(
                    "codex account/login/start failed (continuing — auth "
                    "may still resolve from auth.json): %s", e,
                )
            else:
                self._chatgpt_account_id = login_params.get("chatgptAccountId")
        if self._require_chatgpt_account:
            reply = await self._request_unguarded(
                "account/read", {"refreshToken": False}, timeout=15,
                cancellation_token=cancellation_token,
            )
            account = reply.get("account") if isinstance(reply, dict) else None
            if not isinstance(account, dict) or account.get("type") != "chatgpt":
                raise CodexChatGPTAccountRequired(
                    "openai:plan requires a signed-in ChatGPT account. "
                    "Sign in to Codex with ChatGPT and retry."
                )

    def _load_chatgpt_login_params(self) -> Optional[dict]:
        """Read the user's codex auth.json and shape it as the
        ``account/login/start`` RPC param for the ChatGPT subscription
        path. Returns ``None`` when no chatgpt OAuth tokens are present
        (e.g. an API-key-only setup) — the caller proceeds without the
        login RPC in that case."""
        # Source from the user's real codex home — ``CODEX_HOME`` env var
        # overrides ``~/.codex`` when set. Matches the same resolution in
        # ``_spawn``; without this, an operator on a non-default codex
        # home gets an unauthenticated app-server.
        user_codex_home_env = os.environ.get("CODEX_HOME", "").strip()
        user_codex_home = (
            Path(user_codex_home_env) if user_codex_home_env
            else Path.home() / ".codex"
        )
        auth_path = user_codex_home / "auth.json"
        if not auth_path.exists():
            return None
        try:
            import json
            data = json.loads(auth_path.read_text())
        except (OSError, ValueError):
            return None
        # Respect the operator's recorded auth mode. An auth.json with
        # ``auth_mode: "apikey"`` means the user explicitly chose the
        # API-key lane — old ChatGPT tokens may still be present in
        # the file from a prior session but they should not be used.
        # Without this gate, my code would route through OAuth with
        # stale tokens AND strip the API-key env vars in _spawn,
        # silently breaking the operator's selected lane. Codex
        # review #1394 P2.
        auth_mode = (data.get("auth_mode") or "").strip().lower()
        if auth_mode and auth_mode != "chatgpt":
            return None
        tokens = data.get("tokens") or {}
        access = (tokens.get("access_token") or "").strip()
        account_id = (tokens.get("account_id") or "").strip()
        if not access:
            return None
        # Plan type lives inside the id_token JWT claims under the
        # OpenAI ``auth.chatgpt_plan_type`` namespace. Decode the
        # payload portion only (signature unchecked — we trust the
        # local file). Falls back to ``None`` when absent; codex
        # accepts a null plan_type.
        plan_type: Optional[str] = None
        id_token = (tokens.get("id_token") or "").strip()
        if id_token:
            try:
                import base64
                parts = id_token.split(".")
                if len(parts) >= 2:
                    payload_b64 = parts[1]
                    payload_b64 += "=" * (-len(payload_b64) % 4)
                    claims = json.loads(base64.urlsafe_b64decode(payload_b64))
                    auth_claim = claims.get(
                        "https://api.openai.com/auth"
                    ) or {}
                    plan_type = (
                        auth_claim.get("chatgpt_plan_type")
                        or claims.get("chatgpt_plan_type")
                        or None
                    )
            except (ValueError, OSError, KeyError):
                plan_type = None
        # ``chatgptAccountId`` is REQUIRED by the schema for
        # ``account/login/start`` (LoginAccountParams::chatgptAuthTokens).
        # If auth.json is missing it, treat this as unusable OAuth
        # state — falling through here without it would cause codex
        # to reject login AND leave us having stripped the API-key
        # env-var fallback. Codex review #1394 P2.
        if not account_id:
            return None
        params: Dict[str, Any] = {
            "type": "chatgptAuthTokens",
            "accessToken": access,
            "chatgptAccountId": account_id,
        }
        if plan_type:
            params["chatgptPlanType"] = plan_type
        return params

    async def _refresh_chatgpt_tokens(
        self,
        *,
        cancellation_token: Optional[AuthCancellationToken] = None,
        expected_account_id: str | None = None,
    ) -> Optional[dict]:
        """Drive the OAuth refresh-token flow against the OpenAI auth
        endpoint, persist the new tokens back to ``auth.json``, and
        return the same shape as :meth:`_load_chatgpt_login_params`.

        Codex CLI runs this same refresh on its own schedule when it
        is the active process. In a long-running kestrel host that is
        the only app-server client, nobody is refreshing for us — so
        re-reading ``auth.json`` from
        ``account/chatgptAuthTokens/refresh`` would return the same
        expired token and codex would 401 again. This method runs the
        OAuth grant_type=refresh_token exchange so we can hand codex
        a real fresh token. Codex review #1394 P1.

        Returns ``None`` when there are no usable OAuth credentials on
        disk or the refresh exchange fails — the caller should error
        out cleanly in that case rather than send an empty token.
        """
        self._require_connection_open()
        if cancellation_token is not None:
            cancellation_token.raise_if_cancelled(self._auth_cancelled)
        user_codex_home_env = os.environ.get("CODEX_HOME", "").strip()
        user_codex_home = (
            Path(user_codex_home_env) if user_codex_home_env
            else Path.home() / ".codex"
        )
        auth_path = user_codex_home / "auth.json"
        if not auth_path.exists():
            return None
        try:
            auth_target = auth_path.resolve(strict=True)
            original_auth = auth_target.read_text(encoding="utf-8")
            data = json.loads(original_auth)
        except (OSError, ValueError):
            return None
        tokens = data.get("tokens") or {}
        account_id = (tokens.get("account_id") or "").strip()
        if not account_id or (expected_account_id is not None and account_id != expected_account_id):
            return None
        if (data.get("auth_mode") or "chatgpt").strip().lower() != "chatgpt":
            return None
        refresh_token = (tokens.get("refresh_token") or "").strip()
        if not refresh_token:
            return None
        token_url = os.environ.get(
            "CODEX_REFRESH_TOKEN_URL_OVERRIDE",
            "https://auth.openai.com/oauth/token",
        )
        # Codex's own client_id — visible as an unredacted string in
        # the codex binary. Required by OpenAI's OAuth endpoint to
        # accept the refresh; using kestrel's own client_id would be
        # rejected as that client isn't registered with OpenAI auth.
        client_id = "app_EMoamEEZ73f0CkXaXp7hrann"
        try:
            import httpx
            async with owned_native_http_client(httpx.AsyncClient(timeout=20)) as client:
                self._require_connection_open()
                if cancellation_token is not None:
                    cancellation_token.raise_if_cancelled(self._auth_cancelled)
                # OAuth token endpoints (including OpenAI's) require
                # ``application/x-www-form-urlencoded``, not JSON. Use
                # httpx's ``data=`` so the body is form-encoded with
                # the right Content-Type. Codex review #1394 P1.
                resp = await await_or_auth_cancelled(
                    client.post(
                        token_url,
                        data={
                            "grant_type": "refresh_token",
                            "refresh_token": refresh_token,
                            "client_id": client_id,
                            "scope": "openid profile email offline_access",
                        },
                    ),
                    cancellation_token,
                    self._auth_cancelled,
                )
                if resp.status_code != 200:
                    logger.warning(
                        "codex token refresh failed: %s %s",
                        resp.status_code, resp.text[:200],
                    )
                    return None
                body = resp.json()
        except (httpx.HTTPError, ValueError, OSError) as e:
            if is_execution_control_error(e):
                raise
            logger.warning("codex token refresh exception: %s", e)
            return None
        new_access = (body.get("access_token") or "").strip()
        new_id_token = (body.get("id_token") or "").strip()
        new_refresh = (body.get("refresh_token") or refresh_token).strip()
        if not new_access:
            return None
        # Persist the rotated tokens back to auth.json so future
        # spawns (including codex's own CLI) see the same state. Mirror
        # the on-disk shape codex writes: top-level ``tokens`` object
        # with ``access_token`` / ``id_token`` / ``refresh_token`` /
        # ``account_id`` (the account_id stays put — refresh doesn't
        # rotate the workspace identifier).
        tokens["access_token"] = new_access
        if new_id_token:
            tokens["id_token"] = new_id_token
        tokens["refresh_token"] = new_refresh
        data["tokens"] = tokens
        data["last_refresh"] = (
            __import__("datetime").datetime.now(
                __import__("datetime").timezone.utc
            ).isoformat()
        )
        try:
            # A cancellation-resistant HTTP/transport close can finish after
            # shutdown began. It must not publish rotated credentials then.
            self._require_connection_open()
            if not self._commit_chatgpt_refresh(auth_path, auth_target, original_auth, data):
                return None
        except OSError as e:
            if is_execution_control_error(e):
                raise
            logger.warning(
                "codex token refresh could not commit to the selected credential generation: %s", e,
            )
            return None
        # Derive the plan type from the refreshed id_token claims using
        # the same fields as ``_load_chatgpt_login_params``.
        plan_type: Optional[str] = None
        if new_id_token:
            try:
                import base64
                parts = new_id_token.split(".")
                if len(parts) >= 2:
                    payload_b64 = parts[1]
                    payload_b64 += "=" * (-len(payload_b64) % 4)
                    claims = json.loads(base64.urlsafe_b64decode(payload_b64))
                    auth_claim = claims.get(
                        "https://api.openai.com/auth"
                    ) or {}
                    plan_type = (
                        auth_claim.get("chatgpt_plan_type")
                        or claims.get("chatgpt_plan_type")
                        or None
                    )
            except (ValueError, OSError, KeyError):
                plan_type = None
        out: Dict[str, Any] = {
            "type": "chatgptAuthTokens",
            "accessToken": new_access,
            "chatgptAccountId": account_id,
        }
        if plan_type:
            out["chatgptPlanType"] = plan_type
        return out

    @staticmethod
    def _commit_chatgpt_refresh(auth_path: Path, target: Path, original_auth: str, updated_auth: dict) -> bool:
        """Use a refreshed token only if its selected credential file is still current."""
        # Match Codex's storage_commit.rs, including through symlinked homes.
        # Compare and replace under the credential target's commit lock.
        lock = os.open(target.with_suffix(".json.lock"), os.O_RDWR | os.O_CREAT, 0o600)
        try:
            lock_file_descriptor(lock, blocking=False)
            if auth_path.resolve(strict=True) != target or target.read_text(encoding="utf-8") != original_auth:
                return False
            metadata = target.stat()
            if not stat.S_ISREG(metadata.st_mode) or metadata.st_nlink != 1:
                raise PermissionError("Codex credentials must be in a singly linked regular file")
            try:
                write_bits = stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH
                if not metadata.st_mode & write_bits:
                    raise PermissionError("Codex credential file is read-only")
                # A writable directory alone does not authorize replacing the file.
                os.close(os.open(target, os.O_WRONLY))
                with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=target.parent, delete=False) as replacement:
                    temporary = Path(replacement.name)
                    try:
                        json.dump(updated_auth, replacement)
                        replacement.flush()
                        os.fsync(replacement.fileno())
                        replacement.close()
                        temporary.replace(target)
                    finally:
                        temporary.unlink(missing_ok=True)
            except OSError as exc:
                # The same credential document was verified under its lock.
                # Keep the new token in memory if this store cannot be written.
                logger.warning("Codex token refresh could not persist the rotated credentials: %s", exc)
            return True
        finally:
            os.close(lock)

    def _require_connection_open(self) -> None:
        failure = getattr(self, "_server_request_failure", None) or self._protocol_retirement
        if failure is not None:
            raise failure
        if getattr(self, "_closing", False) or getattr(self, "_retiring", False):
            raise CodexAppServerConnectionClosed("codex app-server is retiring")

    def _retain_request_failure(self, error: BaseException, *, caller_scopes: tuple = ()) -> None:
        if is_execution_control_error(error):
            if is_scope_local_execution_control(error, caller_scopes):
                # Original typed callback refusal stays on its owning turn's
                # bridge receipt. It does not authorize that turn to continue
                # or imply failure of the shared native connection. Reader,
                # lifecycle, unscoped, commit and native-close failures remain
                # connection-wide control, never inferred from a thread ID.
                return
            self._server_request_failure = execution_native_source_error(
                getattr(self, "_server_request_failure", None), error,
            )
            self._fail_all(self._server_request_failure)

    def _server_request_done(self, task: asyncio.Task | None, *, thread_id=None,
                             error=None, caller_scopes=()) -> None:
        # The canonical native wrapper reports after settling its body and
        # before returning from its final synchronous step. A completed Task
        # can also be harvested by connection retirement before its first step.
        if error is None and task is not None and task.done():
            error = owned_task_error(task)
        if error is not None:
            # A failed native start gate never enters the RPC handler. Its
            # original turn must still observe completion failure promptly.
            # An ordinary scoped opening cannot poison an unrelated turn.
            sinks = (self._turn_sinks.values() if thread_id is None else
                     (self._turn_sinks.get(thread_id),))
            for sink in sinks:
                if sink is not None:
                    sink.put_nowait({"__bridge_error__": error})
            self._retain_request_failure(error,
                caller_scopes=caller_scopes)
        if task is not None:
            self._server_request_tasks.pop(task, None)

    async def _join_server_requests(self) -> None:
        requests = tuple(self._server_request_tasks.items())
        if not self._protocol_retirement:
            for task, _ in requests:
                if not task.done():
                    task.cancel()
        for task, completion in requests:
            outcome = await await_owned_task(task)
            # Cancellation before the original Task's first step cannot run
            # its finally. The same original completion owner harvests it here;
            # it retains its original caller scopes and publishes only once.
            completion(task, outcome.error)
        failure = getattr(self, "_server_request_failure", None)
        if failure is not None:
            raise failure

    async def aclose(self) -> None:
        self._explicitly_closed = True
        self._startup_retryable = False
        await self._retire_connection()

    def _close_runtime_home(self) -> None:
        if self._runtime_home is not None:
            try:
                self._runtime_home.cleanup()
            except OSError:
                logger.warning("Could not remove the isolated Codex runtime home", exc_info=True)
            self._runtime_home = None
            self._codex_home = None
            self._thread_cwd = None

    @property
    def replaceable_after_failed_startup(self) -> bool:
        """Replace a cleanly retired startup after cancellation or a recoverable failure."""
        task = self._close_task
        return (
            self._startup_retryable
            and not self._explicitly_closed
            and self._proc is None
            and task is not None
            and task.done()
            and not task.cancelled()
            and task.exception() is None
        )

    async def _retire_connection(self) -> None:
        # Fence admissions before scheduling the one retained retirement owner.
        self._closing = True
        if getattr(self, "_close_task", None) is None:
            self._close_task = asyncio.create_task(self._close_connection())
        outcome = await await_owned_task(self._close_task)
        raise_owned_outcome(outcome, operation="codex app-server retirement")

    async def _close_connection(self) -> None:
        error: BaseException | None = None
        async with self._start_lock:
            try:
                await self._join_server_requests()
            except BaseException as exc:
                error = execution_terminal_error(error, exc)
            proc = self._proc
            if proc is not None:
                try:
                    if proc.stdin and not proc.stdin.is_closing():
                        proc.stdin.close()
                except BaseException as exc:
                    error = execution_terminal_error(error, exc)
                try:
                    try:
                        await asyncio.wait_for(proc.wait(), timeout=5)
                    except asyncio.TimeoutError:
                        try:
                            proc.kill()
                        except ProcessLookupError:
                            pass
                        await proc.wait()
                except BaseException as exc:
                    error = execution_terminal_error(error, exc)
            for task in (self._reader_task, self._stderr_task):
                if task is not None:
                    if not task.done():
                        task.cancel()
                    outcome = await await_owned_task(task)
                    if outcome.error is not None and (
                        not isinstance(outcome.error, asyncio.CancelledError)
                        or is_execution_control_error(outcome.error)
                    ):
                        error = execution_terminal_error(error, outcome.error)
            self._fail_all(error or self._protocol_retirement or CodexAppServerConnectionClosed("codex app-server closed"))
            self._initialized = False
            self._proc = None
            self._close_runtime_home()
        if error is not None:
            raise error

    # ----------------------------------------------------------------- io loops
    async def _drain_stderr(self) -> None:
        assert self._proc and self._proc.stderr
        try:
            async for raw in self._proc.stderr:
                line = raw.decode("utf-8", "replace").rstrip()
                if line:
                    self._stderr_tail.append(line)
                    del self._stderr_tail[:-40]
                    logger.debug("codex app-server stderr: %s", line[:500])
        except asyncio.CancelledError as exc:
            if is_execution_control_error(exc):
                self._retain_request_failure(exc)
                raise
        except Exception as exc:
            if is_execution_control_error(exc):
                self._retain_request_failure(exc)
                raise

    def _fail_active_bridge_work(self, exc: BaseException) -> None:
        """Fail in-flight RPCs/turns without declaring the process dead.

        An oversized frame cannot be attributed safely before it is parsed,
        so every active bridge operation gets the same bounded protocol
        error.  Unlike :meth:`_fail_all`, this deliberately leaves
        ``_closed_error`` unset: after discarding the rest of that line, the
        same app-server process can serve a later request.
        """
        for fut in self._pending.values():
            if not fut.done():
                fut.set_exception(exc)
        self._pending.clear()
        for q in self._turn_sinks.values():
            q.put_nowait({"__bridge_error__": exc})

    async def _iter_stdout_frames(self) -> AsyncIterator[bytes]:
        """Yield bounded newline-delimited stdout frames incrementally.

        ``StreamReader.readline`` and async iteration apply the reader's
        ``limit`` to one line.  A legitimate large Codex event therefore used
        to raise ``ValueError`` and kill the only shared reader task.  Reading
        fixed chunks lets us enforce the protocol's own explicit frame bound
        and, on overflow, discard exactly one line before resynchronizing.
        """
        assert self._proc and self._proc.stdout
        frame = bytearray()
        discarding_oversized_frame = False

        while raw := await self._proc.stdout.read(CODEX_APP_SERVER_READ_CHUNK_BYTES):
            remaining = raw
            while remaining:
                newline = remaining.find(b"\n")
                if newline < 0:
                    segment = remaining
                    remaining = b""
                else:
                    segment = remaining[:newline]
                    remaining = remaining[newline + 1:]

                if discarding_oversized_frame:
                    if newline >= 0:
                        discarding_oversized_frame = False
                    continue

                if len(frame) + len(segment) > CODEX_APP_SERVER_MAX_FRAME_BYTES:
                    exc = CodexAppServerFrameTooLarge(
                        "codex app-server JSON-RPC frame exceeded the "
                        f"{CODEX_APP_SERVER_MAX_FRAME_BYTES // (1024 * 1024)} MiB "
                        "bridge limit"
                    )
                    logger.error(
                        "codex app-server discarded an oversized JSON-RPC "
                        "frame (over %d MiB); failed active bridge work but "
                        "the reader remains available",
                        CODEX_APP_SERVER_MAX_FRAME_BYTES // (1024 * 1024),
                    )
                    self._fail_active_bridge_work(exc)
                    frame.clear()
                    discarding_oversized_frame = newline < 0
                    continue

                frame.extend(segment)
                if newline >= 0:
                    yield bytes(frame)
                    frame.clear()

        # ``readline`` yielded a final unterminated line at EOF. Preserve that
        # behavior for a clean final response while still rejecting an
        # unfinished oversized line above.
        if frame and not discarding_oversized_frame:
            yield bytes(frame)

    @staticmethod
    async def _discard_stdout(stdout: asyncio.StreamReader) -> None:
        while await stdout.read(CODEX_APP_SERVER_READ_CHUNK_BYTES):
            pass

    async def _read_loop(self) -> None:
        assert self._proc and self._proc.stdout
        proc = self._proc
        try:
            async for raw in self._iter_stdout_frames():
                line = raw.decode("utf-8", "replace").strip()
                if not line:
                    continue
                try:
                    import json

                    msg = json.loads(line)
                except ValueError:
                    logger.warning("codex app-server: non-JSON line: %s", line[:200])
                    continue
                self._dispatch(msg)
                if self._protocol_retirement:
                    break
        except asyncio.CancelledError as exc:
            if is_execution_control_error(exc):
                self._retain_request_failure(exc)
                raise
        except ValueError as e:
            if is_execution_control_error(e):
                self._retain_request_failure(e)
                raise
            # ``read()`` does not impose a delimiter-length limit. This is
            # retained as a diagnostic for a future reader implementation so
            # an accidental return to ``readline()`` does not masquerade as
            # a process exit. The no-separator variant means the frame truly
            # exceeded the reader cap; the other variant found a delimiter
            # after exceeding it.
            detail = (
                "no newline before the reader cap (frame genuinely exceeds it)"
                if "Separator is not found" in str(e)
                else "newline found only after the reader cap"
            )
            logger.error(
                "codex app-server read_loop hit asyncio StreamReader limit "
                "(%s): %s", detail, e,
            )
        except Exception as e:
            if is_execution_control_error(e):
                self._retain_request_failure(e)
                raise
            # Don't let an unexpected reader exception look like a clean
            # exit — log the actual error so it survives the
            # ``CodexAppServerConnectionClosed`` thrown in the finally
            # block. The pre-#1438 implementation buried these inside
            # asyncio's "Task exception was never retrieved" warning and
            # operators chasing 500s had nothing to grep for.
            logger.error(
                "codex app-server _read_loop crashed: %s: %s",
                type(e).__name__, e,
                exc_info=True,
            )
        finally:
            # No old default/turn handler may survive into a replacement
            # process. Keep restart fenced until physical request retirement.
            self._retiring = True
            # The parser is finished, but the process can still fill its pipe
            # while callbacks settle. Drain bytes without dispatching frames.
            stdout_drain = (
                asyncio.create_task(self._discard_stdout(proc.stdout))
                if self._protocol_retirement else None
            )
            request_error: BaseException | None = None
            try:
                await self._join_server_requests()
            except BaseException as exc:
                request_error = exc
            # Wait briefly for the OS to report the real returncode.
            # Without this, ``returncode`` would be None when stdout
            # closes BEFORE the process is reaped — the error message
            # would hide whether codex was killed (signal) vs exited
            # normally vs crashed. Critical for diagnosing
            # CodexAppServerConnectionClosed reports (#1399).
            rc_value: Any = "?"
            try:
                if proc is not None:
                    try:
                        rc_value = await asyncio.wait_for(proc.wait(), timeout=1.0)
                    except asyncio.TimeoutError:
                        # EOF can precede retirement of the native worker.
                        try:
                            proc.kill()
                        except ProcessLookupError:
                            pass
                        rc_value = await proc.wait()
                    except ProcessLookupError:
                        rc_value = proc.returncode
            finally:
                if stdout_drain is not None:
                    if not stdout_drain.done():
                        stdout_drain.cancel()
                    drain_outcome = await await_owned_task(stdout_drain)
                    if drain_outcome.error is not None and not isinstance(drain_outcome.error, asyncio.CancelledError):
                        request_error = execution_terminal_error(request_error, drain_outcome.error)
            # Diagnostic tail goes to server logs only (#1412). Mirrors
            # the leak boundary established for the idle-timeout path in
            # #1410: ``CodexAppServerConnectionClosed`` propagates to
            # chat callers via ``endpoints/agent.py`` and
            # ``_fail_all`` -> pending futures, so the stderr buffer can
            # carry content from prior turns / other agents sharing
            # CODEX_HOME and must not leak into the user-visible
            # exception text.
            tail = "\n".join(self._stderr_tail[-10:])
            if tail:
                logger.error(
                    "codex app-server exit stderr tail (rc=%s):\n%s",
                    rc_value, tail,
                )
            self._fail_all(
                request_error or self._protocol_retirement or CodexAppServerConnectionClosed(
                    f"codex app-server exited (rc={rc_value})"
                )
            )
            # Reset connection state so the NEXT request can spawn a
            # fresh process. Without this, an unexpected app-server
            # exit (e.g. duplicate-tool-handler panic, segfault,
            # OOM-kill) left ``_initialized`` stuck at True with a
            # dead ``_proc``; ``ensure_started`` short-circuited and
            # every subsequent request raised CONNECTION_CLOSED until
            # kestrel itself was restarted. ``aclose()`` does this
            # same reset for the explicit-shutdown path; mirror it for
            # the involuntary-exit path.
            self._initialized = False
            self._proc = None
            self._retiring = False
            if request_error is not None:
                raise request_error

    def _dispatch(self, msg: dict) -> None:
        mid = msg.get("id")
        method = msg.get("method")
        if mid is not None and method is None:
            # Response to one of our requests.
            fut = self._pending.pop(mid, None)
            result = msg.get("result")
            if mid in self._pending_turn_starts:
                owner = self._pending_turn_starts.pop(mid)
                if isinstance(result, dict):
                    turn_refusal = codex_turn_items_refusal(result.get("turn"))
                    if turn_refusal is not None:
                        # Preserve the reply's turn ID for interruption while
                        # immediately fencing tool callbacks in the reader.
                        self._latch_protocol_refusal(turn_refusal, owner)
            is_thread_start = mid in self._pending_thread_starts
            refusal = self._pending_thread_starts.pop(mid, None)
            owner = self._thread_start_owners.pop(mid, None)
            if is_thread_start and isinstance(result, dict):
                thread = result.get("thread")
                if isinstance(thread, dict) and isinstance(thread.get("id"), str):
                    thread_id = thread["id"]
                    refusal = self._thread_protocol_refusals.pop(thread_id, None) or refusal
                    if refusal is None and owner is not None and fut and not fut.done():
                        refusal = self._retain_thread_start(thread_id, owner)
            if fut and not fut.done():
                if refusal is not None:
                    fut.set_exception(refusal)
                elif "error" in msg and msg["error"] is not None:
                    err = msg["error"]
                    fut.set_exception(
                        CodexAppServerError(
                            f"{err.get('message','rpc error')}"
                            f" (code={err.get('code')})"
                        )
                    )
                else:
                    fut.set_result(result)
            return
        if mid is not None and method is not None:
            if (
                getattr(self, "_closing", False)
                or getattr(self, "_retiring", False)
                or getattr(self, "_server_request_failure", None) is not None
                or self._protocol_retirement is not None
            ):
                return
            # Server→client request. Dispatch in a task so the read loop
            # keeps pumping concurrent notifications/requests while a
            # long-running tool handler is running.
            params = msg.get("params") or {}
            tid = params.get("threadId")
            handler = self._server_request_handlers.get((method, tid))
            if handler is None:
                handler = self._server_request_handlers.get((method, None))
            refusal = None
            if method == "item/tool/call":
                refusal = self._tool_callback_refusal(tid)
                if refusal is not None:
                    handler = None
            if (
                handler is None
                and method not in _DEFAULT_APPROVAL_REPLIES
                and method not in ("account/chatgptAuthTokens/refresh", "item/tool/call")
            ):
                # Publish before the reader dispatches any following
                # turn/completed frame. The request task owns the audit and reply.
                refusal = self._publish_protocol_refusal(method, tid)
            callback_scope = getattr(handler, "_codex_native_callback_scope", None)
            active_tasks = getattr(handler, "_codex_active_tasks", None)
            caller_scopes = getattr(handler, "_codex_caller_scopes", ())
            reply_failed = getattr(handler, "_codex_reply_delivery_failed", None)
            published = asyncio.get_running_loop().create_future()
            reported = False

            def completed(finished, error):
                nonlocal reported
                if reported:
                    return
                reported = True
                try:
                    try:
                        if reply_failed is not None and any(
                                isinstance(item, CodexToolReplyDeliveryError)
                                for item in execution_evidence_carriers(error)):
                            try:
                                error = reply_failed(error)
                            except BaseException as publication:
                                error = execution_observation_error(error, publication)
                                raise error
                    finally:
                        self._server_request_done(finished, thread_id=tid,
                            error=error, caller_scopes=caller_scopes)
                finally:
                    if isinstance(active_tasks, set):
                        active_tasks.discard(finished)

            async def run_request():
                opening = await published
                if opening is not None:
                    raise opening
                await self._handle_server_request(mid, method, params,
                    selected_handler=handler, handler_selected=True,
                    protocol_refusal=refusal)

            try:
                if callback_scope is not None:
                    task = callback_scope.start(run_request, name="codex-inline-tool-callback",
                        on_completion=completed)
                else:
                    from kestrel_sovereign._async_ownership import create_owned_task
                    task = create_owned_task(run_request(), name="codex-server-request",
                        retain_originals=True, on_completion=completed)
            except BaseException as error:
                completed(None, error)
                return
            try:
                # One inventory owns the exact Task and its original completion
                # context. Fallible Task metadata is not a second source of truth.
                self._server_request_tasks[task] = completed
                if isinstance(active_tasks, set):
                    active_tasks.add(task)
            except BaseException as error:
                published.set_result(error)
            else:
                published.set_result(None)
            return
        # Notification — route to the OWNING turn by threadId so
        # concurrent turns never cross-contaminate. Thread-less global
        # events broadcast (iter_turn_events ignores methods it doesn't
        # act on).
        params = msg.get("params") or {}
        tid = params.get("threadId")
        refusal = None
        if method in {"item/started", "item/completed"}:
            refusal = codex_item_refusal(params.get("item"))
        elif method in {"turn/started", "turn/completed", "turn/failed"}:
            refusal = codex_turn_items_refusal(params.get("turn"))
        if refusal is not None:
            self._latch_protocol_refusal(refusal, tid)
            return
        if tid is not None:
            q = self._turn_sinks.get(tid)
            if q is not None:
                q.put_nowait(msg)
            # else: belongs to a turn this client isn't tracking — drop.
        else:
            for q in list(self._turn_sinks.values()):
                q.put_nowait(msg)

    def _publish_protocol_refusal(self, method: str, thread_id: Optional[str]) -> CodexProtocolRefusal:
        error = CodexProtocolRefusal(
            f"codex app-server requested unsupported server method {str(method)[:128]!r}; "
            "failing openai:plan before any unreviewed action."
        )
        self._latch_protocol_refusal(error, thread_id)
        return error

    def _latch_protocol_refusal(
        self, error: CodexProtocolRefusal, thread_id: Optional[str],
    ) -> None:
        if self._server_request_failure is not None or self._protocol_retirement is not None:
            return
        logger.error("codex protocol refusal: %s", error)
        if thread_id is not None:
            if (
                thread_id not in self._turn_sinks
                and thread_id not in self._thread_protocol_refusals
                and sum(key not in self._turn_sinks for key in self._thread_protocol_refusals)
                >= _MAX_DORMANT_PROTOCOL_REFUSALS
            ):
                self._refuse_connection("Codex exceeded the dormant protocol-refusal limit.")
                return
            self._thread_protocol_refusals[thread_id] = error
            sink = self._turn_sinks.get(thread_id)
            if sink is not None:
                sink.put_nowait({"__bridge_error__": error})
        else:
            if not (self._pending_thread_starts or self._unclaimed_thread_starts or self._turn_sinks):
                self._unbound_protocol_refusal = error
            for request_id in self._pending_thread_starts:
                self._pending_thread_starts[request_id] = error
            for thread_id in self._unclaimed_thread_starts:
                self._thread_protocol_refusals[thread_id] = error
            for key, sink in self._turn_sinks.items():
                self._thread_protocol_refusals[key] = error
                sink.put_nowait({"__bridge_error__": error})

    def _refuse_connection(self, message: str) -> CodexProtocolRefusal:
        """Fence admission while already-started, governed callbacks settle."""
        refusal = CodexProtocolRefusal(message)
        self._protocol_retirement = refusal
        self._fail_all(refusal)
        return refusal

    def _tool_callback_refusal(self, thread_id: Optional[str]) -> Optional[CodexProtocolRefusal]:
        if self._server_request_failure is not None or self._protocol_retirement is not None:
            return CodexProtocolRefusal("Codex connection refused further tool callbacks.")
        refusal = self._thread_protocol_refusals.get(thread_id) or self._unbound_protocol_refusal
        if thread_id is None and refusal is None:
            return next(iter(self._thread_protocol_refusals.values()), None)
        return refusal

    async def _handle_server_request(
        self,
        mid: Any,
        method: str,
        params: dict,
        *,
        cancellation_token: Optional[AuthCancellationToken] = None,
        selected_handler: Optional[ServerRequestHandler] = None,
        handler_selected: bool = False,
        protocol_refusal: Optional[CodexProtocolRefusal] = None,
    ) -> None:
        tid = (params or {}).get("threadId")
        if cancellation_token is None:
            cancellation_token = getattr(self, "_auth_cancellation_token", None)
        # Mark this thread as awaiting our reply for the whole lifetime
        # of the handler. The idle watchdog treats a positive count as
        # "not an upstream stall" and keeps waiting rather than tripping
        # at 300s. Decremented in the ``finally`` so a raised handler,
        # an unknown-method default, or a send failure all release it.
        self._inflight_server_requests[tid] = (
            self._inflight_server_requests.get(tid, 0) + 1
        )
        reply_ready = False
        try:
            # Prefer a handler scoped to the owning thread; fall back to
            # a global (None) registration; then to safe defaults.
            handler = selected_handler
            if not handler_selected:
                handler = self._server_request_handlers.get((method, tid))
                if handler is None:
                    handler = self._server_request_handlers.get((method, None))
            if method == "item/tool/call":
                # The reader may have latched a refusal while this callback
                # was queued. Admission ends immediately before handler entry.
                protocol_refusal = protocol_refusal or self._tool_callback_refusal(tid)
                if protocol_refusal is not None:
                    handler = None
            if handler is not None:
                result = await handler(params)
            elif method == "account/chatgptAuthTokens/refresh":
                # Codex enters external-token mode when we drove
                # ``account/login/start`` with ``type=chatgptAuthTokens``.
                # Once the access token expires it asks us (the client)
                # for fresh tokens via this server→client RPC. Drive
                # the actual OAuth refresh against OpenAI's token
                # endpoint and persist the rotated tokens back to
                # ``auth.json`` — otherwise long-running sessions would
                # 401 again immediately because nothing else is
                # refreshing the file. Codex review #1394 P1.
                previous = params.get("previousAccountId")
                expected = self._chatgpt_account_id or previous
                refreshed = None
                if (not self._require_chatgpt_account or isinstance(expected, str) and expected) and (
                    previous is None or previous == expected
                ):
                    refreshed = await self._refresh_chatgpt_tokens(
                        cancellation_token=cancellation_token, expected_account_id=expected,
                    )
                if refreshed is not None and (expected is None or refreshed.get("chatgptAccountId") == expected):
                    result = {
                        "accessToken": refreshed["accessToken"],
                        "chatgptAccountId": refreshed.get(
                            "chatgptAccountId", ""
                        ),
                        "chatgptPlanType": refreshed.get("chatgptPlanType"),
                    }
                else:
                    # Refresh failed — surface a structured error so
                    # codex stops and a higher layer can prompt the
                    # operator to re-authenticate, rather than
                    # silently replaying an expired token.
                    self._send({
                        "id": mid,
                        "error": {
                            "code": -32603,
                            "message": (
                                "kestrel could not refresh chatgpt auth "
                                "tokens (run `codex login` to "
                                "re-authenticate)"
                            ),
                        },
                    })
                    return
            elif method in _DEFAULT_APPROVAL_REPLIES:
                result = _DEFAULT_APPROVAL_REPLIES[method]
                # #1581: surface the auto-default decline as a typed
                # event in the agent's next-turn operational state
                # block. Without this, declines via the hardcoded
                # default table (the elicitation/permissions/userInput
                # RPCs that #1575's bridge intentionally doesn't cover)
                # are completely invisible to the agent. Best-effort —
                # never breaks dispatch on an audit-store failure.
                #
                # Two reply shapes carry a decline today:
                #   {"decision": "decline"}  — commandExecution, fileChange
                #   {"action":   "decline"}  — mcpServer/elicitation/request
                # Codex review #1581 round 1 caught that the second
                # shape was being silently dropped from the audit.
                if isinstance(result, dict):
                    decline_value = (
                        result.get("decision")
                        or result.get("action")
                    )
                    if str(decline_value or "").lower() == "decline":
                        await self._record_default_decline(method, params or {})
            elif method == "item/tool/call":
                # No bridge registered (e.g. text-only turn). Reply with
                # an explicit failure rather than silently saying ok.
                result = {
                    "contentItems": [{"type": "inputText", "text": (
                        str(protocol_refusal) if protocol_refusal is not None
                        else "Kestrel did not register an item/tool/call handler for this turn."
                    )}],
                    "success": False,
                }
            else:
                error = protocol_refusal or self._publish_protocol_refusal(method, tid)
                try:
                    self._send({
                        "id": mid,
                        "error": {"code": -32601, "message": str(error)},
                    })
                finally:
                    await self._record_default_decline(
                        "codex/unsupportedServerRequest", {}, reason="unknown_server_request"
                    )
                return
            reply_ready = True
            self._send({"id": mid, "result": result})
        except CodexAppServerCancelled:
            raise
        except Exception as e:
            if reply_ready and method == "item/tool/call" and handler is not None:
                # The original tool has already returned. Sending another RPC
                # error cannot acknowledge its lost result or authorize a new
                # effect. The physical completion owner publishes this failure
                # to the captured journal and handler, outside the reader context.
                raise execution_error_with_cause(
                    CodexToolReplyDeliveryError("codex tool reply delivery unconfirmed"), e)
            if is_host_control_error(e):
                sink = self._turn_sinks.get(tid)
                if sink is not None:
                    sink.put_nowait({"__bridge_error__": e})
                self._retain_request_failure(e, caller_scopes=getattr(handler, "_codex_caller_scopes", ()))
                message = ('execution requires authority/commit reconciliation' if is_execution_control_error(e)
                    else 'tool execution suspended for operator input')
                self._send({"id": mid, "error": {"message": message}})
                return
            logger.warning("codex server-request %s failed: %s", method, e)
            try:
                self._send({"id": mid, "error": {"message": str(e)}})
            except Exception:
                pass
        finally:
            n = self._inflight_server_requests.get(tid, 0) - 1
            if n > 0:
                self._inflight_server_requests[tid] = n
            else:
                # Drop the key at zero so the map doesn't accumulate one
                # entry per finished thread over a long-lived connection.
                self._inflight_server_requests.pop(tid, None)
            # Wake any idle watchdog so the app-server gets a fresh full
            # idle budget for its NEXT event now that we've replied — a
            # callback that finished late in its window must not raise at
            # the next boundary (see ``iter_turn_events``). Thread-scoped
            # request → that turn's sink; thread-less (approvals omit
            # threadId) → broadcast to every turn, same as notifications.
            marker = {"__inflight_done__": True}
            if tid is not None:
                q = self._turn_sinks.get(tid)
                if q is not None:
                    q.put_nowait(marker)
            else:
                for q in list(self._turn_sinks.values()):
                    q.put_nowait(marker)

    def attach_audit_agent(self, agent: Any) -> None:
        """Bind the agent so default-decline RPCs (the
        ``_DEFAULT_APPROVAL_REPLIES`` path) can write typed events
        into the agent's audit store (#1581). Idempotent; passing
        ``None`` detaches.

        Called from the adapter's
        ``_ensure_codex_approval_bridge`` so a rebind on the adapter
        side also redirects audit here.
        """
        self._audit_agent = agent

    async def _record_default_decline(
        self, method: str, params: Dict[str, Any], *, reason: str = "auto_default",
    ) -> None:
        """Persist an auto-default decline as a typed event for the
        attached agent's next-turn operational state block. No-op
        when no agent is attached or the audit store isn't reachable
        (tests, headless callers, transient DB failure)."""
        # getattr — older fixtures construct the client without going
        # through __init__, so the attr may not exist.
        agent = getattr(self, "_audit_agent", None)
        if agent is None:
            return
        try:
            from kestrel_sovereign.features.storage_access import (
                resolve_feature_database,
            )
            db = resolve_feature_database(agent)
            if db is None:
                return
            from kestrel_sovereign.llm.codex_decline_events import (
                ensure_codex_decline_events_table,
                record_decline,
            )
            await ensure_codex_decline_events_table(db)
            agent_id = (
                getattr(agent, "did", None)
                or getattr(agent, "_agent_name", None)
                or "anonymous"
            )
            # Surface SOMETHING for ``tool`` so the operational block
            # can render it. The default-decline RPCs (elicitation /
            # permissions / requestUserInput) don't carry a single
            # canonical "tool" field, so use the method as a label.
            await record_decline(
                db,
                agent_id=str(agent_id),
                request=method,
                tool=method.rsplit("/", 1)[0],
                reason=reason,
            )
        except Exception as exc:  # noqa: BLE001
            if is_execution_control_error(exc):
                raise
            logger.debug(
                "codex_decline_events: default-decline record failed "
                "(%s) — %s", method, exc,
            )

    def register_server_request_handler(
        self, method: str, handler: ServerRequestHandler,
        *, thread_id: Optional[str] = None,
    ) -> Callable[[], None]:
        """Register an async handler for a server→client request method.

        Scope the registration to ``thread_id`` when the handler is
        meaningful only for one turn (the codex tool-execution bridge
        does this — concurrent turns each get their own
        ``item/tool/call`` handler keyed by their thread). An unscoped
        (``thread_id=None``) registration acts as a fallback for any
        thread without a specific handler.

        Returns an ``unregister`` callable; safe to call once.
        """
        key = (method, thread_id)
        # This is a classification snapshot, not a new work admission. Reader
        # Tasks inherit the shared reader's context, which cannot establish
        # ownership of a callback's later denial. Keep each registration's
        # actual typed scopes; neither a thread ID nor "handler exists" proves
        # that foreign/mixed native control is local to this turn.
        @wraps(handler)
        async def registered(params):
            return await handler(params)

        registered._codex_caller_scopes = current_execution_custody()
        if method == "item/tool/call":
            from kestrel_sovereign.tools.effect_journal import capture_tool_effect_completion_failure
            journal_failure = capture_tool_effect_completion_failure()
            handler_failure = getattr(handler, "_codex_reply_delivery_failed", None)

            def reply_delivery_failed(error):
                if journal_failure is not None:
                    error = journal_failure(error)
                if handler_failure is not None:
                    error = handler_failure(error)
                return error

            registered._codex_reply_delivery_failed = reply_delivery_failed
        self._server_request_handlers[key] = registered

        def _unregister() -> None:
            if self._server_request_handlers.get(key) is registered:
                self._server_request_handlers.pop(key, None)

        return _unregister

    def _fail_all(self, exc: BaseException) -> None:
        self._closed_error = exc
        for fut in self._pending.values():
            if not fut.done():
                fut.set_exception(exc)
        self._pending.clear()
        for q in self._turn_sinks.values():
            q.put_nowait({"__closed__": True})

    # ------------------------------------------------------------------- rpc io
    def _send(self, obj: dict, *, on_write: Optional[Callable[[], None]] = None) -> None:
        """Write one frame to the app-server's stdin.

        ``on_write`` is the one positive signal that this frame's bytes may
        have left the host (#4724, rv-4724-1). It fires after the closed-stdin
        guard passes and the frame is encoded, immediately before the write,
        with nothing between the two that can raise or yield: no state exists
        in which the bytes may have left while the caller's record says they
        did not. A ``write`` that itself raises leaves the record claiming the
        send, the direction the ruling accepts.
        """
        proc = self._proc
        if proc is None or proc.stdin is None or proc.stdin.is_closing():
            raise CodexAppServerConnectionClosed("codex app-server stdin closed")
        import json

        frame = (json.dumps(obj) + "\n").encode()
        if on_write is not None:
            on_write()
        proc.stdin.write(frame)

    async def request(
        self, method: str, params: Optional[dict] = None, *, timeout: float = 120,
        expected_runtime: str | None = None,
        on_write: Optional[Callable[[], None]] = None,
    ) -> Any:
        await_started = method != "initialize"
        if await_started:
            await self.ensure_started()
        # After this check an eligible thread/turn request reaches _send
        # without yielding. A respawn during ensure_started cannot inherit it.
        if expected_runtime is not None and self.thread_runtime != expected_runtime:
            raise CodexAppServerRuntimeChanged("Codex process restarted before request admission")
        if self._closed_error and method != "initialize":
            raise self._closed_error
        if self._require_chatgpt_account and method == "model/list":
            params = {**(params or {}), "modelProvider": "openai"}
        if not self._require_chatgpt_account or method not in _THREAD_CWD_METHODS:
            return await self._request_unguarded(method, params, timeout=timeout, on_write=on_write)
        # The directory decides which project configuration is in effect, so
        # no caller chooses it: read the configuration, start the thread and
        # run every turn in this runtime's dedicated directory (#4867).
        # Nothing between ensure_started and the send yields, so a respawn
        # cannot separate a request from its runtime's directory.
        thread_cwd = self.thread_cwd
        pinned = {**(params or {}), "cwd": thread_cwd}
        if method == "config/read":
            return await self._request_unguarded(method, pinned, timeout=timeout, on_write=on_write)
        # A turn-level cwd can select the default environment again. Pin the
        # empty selection on every turn, including reused threads.
        isolated = {**pinned, "environments": []}
        if method == "turn/start":
            return await self._request_unguarded(method, isolated, timeout=timeout, on_write=on_write)
        isolated["modelProvider"] = "openai"
        if isolated.get("dynamicTools"):
            catalog_file = self._direct_tool_catalog_file(isolated.get("model"))
            isolated["config"] = {**isolated.get("config", {}), "model_catalog_json": str(catalog_file)}
        result = await self._request_unguarded(method, isolated, timeout=timeout, on_write=on_write)
        thread = result.get("thread") if isinstance(result, dict) else None
        if not isinstance(thread, dict) or thread.get("environments") != []:
            if isinstance(thread, dict) and isinstance(thread.get("id"), str):
                self._release_thread_start(thread["id"])
            raise CodexAppServerError("Codex did not confirm an environment-free thread")
        if result.get("modelProvider") != "openai" or (
            isolated.get("model") and result.get("model") != isolated["model"]
        ):
            if isinstance(thread.get("id"), str):
                self._release_thread_start(thread["id"])
            raise CodexAppServerError("Codex did not confirm the requested OpenAI Plan provider and model")
        # The protocol defaults ``instructionSources`` to empty: a thread that
        # loaded an instruction file from disk is not one Kestrel configured.
        if result.get("cwd") != thread_cwd or result.get("instructionSources", []) != []:
            if isinstance(thread.get("id"), str):
                self._release_thread_start(thread["id"])
            raise CodexAppServerError(
                "Codex did not confirm a thread in the dedicated Kestrel thread "
                "directory with no instruction files loaded from disk"
            )
        return result

    @property
    def thread_cwd(self) -> str:
        """The dedicated, empty directory every plan request runs in (#4867).

        Created inside the current runtime home and removed with it. It is
        never the host's cwd or a directory the caller chooses.
        """
        if self._thread_cwd is None:
            raise CodexAppServerError(
                "Codex has no Kestrel thread directory; refusing to run a plan "
                "request anywhere else."
            )
        return str(self._thread_cwd)

    @property
    def thread_runtime(self) -> str | None:
        if self._initialized and not self._closing and not self._retiring and self._runtime_home is not None:
            return self._runtime_home.name
        return None

    def _direct_tool_catalog_file(self, model: object) -> Path:
        if self._codex_home is None or not isinstance(model, str) or not model:
            raise CodexAppServerError("A live Codex Plan model must be selected for direct tools")
        # The app-server's authenticated Model List has already run. Its
        # private raw catalog contains the full descriptors that Model List
        # does not expose. Never use a persisted or unrelated CLI catalog.
        try:
            with (self._codex_home / "models_cache.json").open("rb") as cache:
                raw = cache.read(_MODEL_CATALOG_SIZE_LIMIT + 1)
            if len(raw) > _MODEL_CATALOG_SIZE_LIMIT:
                raise CodexAppServerError("Codex Plan provider catalog exceeded its size limit")
            catalog = json.loads(raw)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise CodexAppServerError("Codex did not supply usable authenticated Plan model metadata") from exc
        rows = catalog.get("models") if isinstance(catalog, dict) else None
        matches = [
            row for row in (rows if isinstance(rows, list) else [])
            if isinstance(row, dict) and row.get("slug") == model
        ]
        if len(matches) != 1:
            raise CodexAppServerError("No unique authenticated direct-tool metadata for the selected live Plan model")
        # Model metadata can enable native registrations independent of
        # runtime feature flags. Keep only Kestrel-owned tool dispatch.
        direct = {
            **matches[0], "tool_mode": "direct", "shell_type": "disabled",
            "apply_patch_tool_type": None, "experimental_supported_tools": [],
            "supports_search_tool": False,
        }
        # Codex rereads the file when resolving per-turn workspace requirements.
        # Pin its bytes and keep it until this app-server closes.
        contents = json.dumps({"models": [direct]}, sort_keys=True).encode("utf-8")
        digest = hashlib.sha256(contents).hexdigest()
        path = self._codex_home / f"direct-model-{digest}.json"
        try:
            if not path.exists():
                path.write_bytes(contents)
        except OSError as exc:
            raise CodexAppServerError("Cannot write the Codex direct-tool catalog") from exc
        return path

    async def _request_unguarded(
        self,
        method: str,
        params: Optional[dict] = None,
        *,
        timeout: float = 120,
        cancellation_token: Optional[AuthCancellationToken] = None,
        on_write: Optional[Callable[[], None]] = None,
    ) -> Any:
        """Send a request without going through ``ensure_started``.
        For use from inside ``_handshake`` where the start lock is
        already held — calling ``request`` from there would deadlock.
        ``on_write`` reaches ``_send`` and fires only when this request's
        frame is written.
        """
        if cancellation_token is not None:
            cancellation_token.raise_if_cancelled(self._auth_cancelled)
        if method in {"turn/start", "thread/start"}:
            from kestrel_sovereign.execution_custody import require_execution_work
            require_execution_work()
            refusal = self._unbound_protocol_refusal
            self._unbound_protocol_refusal = None
            if method == "turn/start":
                thread_id = (params or {}).get("threadId")
                refusal = self._thread_protocol_refusals.get(thread_id) or refusal
                if refusal is not None and isinstance(thread_id, str):
                    self._thread_protocol_refusals[thread_id] = refusal
            if refusal is not None:
                if method == "thread/start" and isinstance(refusal, CodexNativeItemRefusal):
                    await refusal.audit(self)
                raise refusal
        mid = self._next_id
        self._next_id += 1
        fut: asyncio.Future = asyncio.get_event_loop().create_future()
        self._pending[mid] = fut
        if method == "thread/start":
            self._pending_thread_starts[mid] = None
            if (owner := asyncio.current_task()) is not None:
                self._thread_start_owners[mid] = owner
        elif method == "turn/start":
            self._pending_turn_starts[mid] = (params or {}).get("threadId")
        try:
            self._send({"id": mid, "method": method, "params": params or {}}, on_write=on_write)
            return await asyncio.wait_for(
                await_or_auth_cancelled(
                    fut,
                    cancellation_token,
                    self._auth_cancelled,
                ),
                timeout=timeout,
            )
        except CodexNativeItemRefusal as exc:
            if method == "thread/start":
                await exc.audit(self)
            raise
        except CodexAppServerCancelled:
            self._pending.pop(mid, None)
            raise
        except asyncio.TimeoutError as e:
            self._pending.pop(mid, None)
            raise CodexAppServerTransportError(
                f"{method} timed out after {timeout}s"
            ) from e
        except asyncio.CancelledError:
            # Ctrl-C / outer task cancel (including ``asyncio.timeout``
            # firing on the agent turn) during a pending RPC. Drop the
            # mid from ``_pending`` so a late-arriving response from
            # the app-server doesn't try to resolve a dead future and
            # so the dict doesn't grow for the life of the process.
            # Re-raise the original ``CancelledError`` to preserve
            # cooperative cancellation — converting to a typed error
            # here would prevent ``asyncio.timeout`` from rewriting
            # the cancel into ``TimeoutError``. The user-facing
            # "openai:plan login cancelled" message is the outer
            # agent-error formatter's job, not this layer's. See #1421.
            self._pending.pop(mid, None)
            raise
        finally:
            self._pending.pop(mid, None)
            self._pending_thread_starts.pop(mid, None)
            self._thread_start_owners.pop(mid, None)
            self._pending_turn_starts.pop(mid, None)

    def notify(self, method: str, params: Optional[dict] = None) -> None:
        self._send({"method": method, "params": params or {}})

    # ------------------------------------------------------- turn event streaming
    def _retain_thread_start(self, thread_id: str, owner: asyncio.Task) -> Optional[CodexProtocolRefusal]:
        self._release_thread_start(thread_id)
        if len(self._unclaimed_thread_starts) >= _MAX_DORMANT_PROTOCOL_REFUSALS:
            return self._refuse_connection("Codex exceeded the unclaimed thread-start limit.")

        def abandon(_finished: asyncio.Task) -> None:
            # Validation, cancellation, or lock withdrawal may stop this
            # owner before it registers a sink.
            if self._unclaimed_thread_starts.get(thread_id) == (owner, abandon):
                self._unclaimed_thread_starts.pop(thread_id)
                self._thread_protocol_refusals.pop(thread_id, None)

        self._unclaimed_thread_starts[thread_id] = (owner, abandon)
        owner.add_done_callback(abandon, context=contextvars.Context())
        return None

    def _release_thread_start(self, thread_id: str) -> None:
        start = self._unclaimed_thread_starts.pop(thread_id, None)
        if start is not None:
            owner, abandon = start
            owner.remove_done_callback(abandon)

    def open_turn_sink(self, key: Any) -> "asyncio.Queue[dict]":
        q: "asyncio.Queue[dict]" = asyncio.Queue()
        self._turn_sinks[key] = q
        self._release_thread_start(key)
        return q

    def turn_protocol_refusal(self, thread_id: Optional[str]) -> Optional[CodexProtocolRefusal]:
        """Read the reader's refusal without consuming events or closing the sink."""
        return self._thread_protocol_refusals.get(thread_id) or self._protocol_retirement

    def close_turn_sink(self, key: Any) -> None:
        self._release_thread_start(key)
        self._turn_sinks.pop(key, None)
        self._thread_protocol_refusals.pop(key, None)

    # ------------------------------------------------------- diagnostics (#1410)
    def recent_stderr(self, n: int = 10) -> list[str]:
        """Return the last ``n`` lines of captured codex-rs stderr.

        Drained live into a 40-line ring buffer by ``_drain_stderr``;
        this accessor exposes a snapshot for error-path callers (e.g.
        the idle-timeout branch of ``iter_turn_events``). Returns an
        empty list when nothing has been captured.
        """
        if not self._stderr_tail:
            return []
        return list(self._stderr_tail[-n:])

    def recent_codex_log(self, n: int = 30) -> list[str]:
        """Tail the last ``n`` rows of codex-rs's internal log DB (#1410).

        codex-rs writes structured logs to ``<CODEX_HOME>/logs_2.sqlite``
        via sqlx — schema: ``logs(id, ts, ts_nanos, level, target,
        feedback_log_body, module_path, file, line, thread_id)``. On
        any ``CodexAppServerError`` this is the most reliable place to
        find the codex-side root cause (upstream RPC error, auth
        refresh failure, websocket close, etc.) — our stderr tail only
        sees what codex-rs explicitly prints, not what it logs.

        Defensive on every failure mode: missing CODEX_HOME, missing
        DB file, schema drift, locked DB, oversize DB, anything else
        — returns ``[]`` rather than raising. This is an error-path
        helper; it must never compound the failure it's reporting on.
        """
        if not self._codex_home:
            return []
        db_path = self._codex_home / "logs_2.sqlite"
        if not db_path.is_file():
            return []
        try:
            import sqlite3
            # Open read-only with a 1s busy timeout so we never block the
            # error path on a long-held codex-rs writer lock. URI mode
            # gives us ``mode=ro`` which won't create the DB if missing.
            conn = sqlite3.connect(
                f"file:{db_path}?mode=ro", uri=True, timeout=1.0,
            )
            try:
                cur = conn.execute(
                    "SELECT ts, level, target, feedback_log_body "
                    "FROM logs ORDER BY id DESC LIMIT ?",
                    (max(1, n),),
                )
                rows = cur.fetchall()
            finally:
                conn.close()
        except Exception as e:
            logger.debug("recent_codex_log query failed: %s", e)
            return []
        # Restore chronological order (oldest → newest) for human
        # readability and format compactly. Body may be NULL.
        lines: list[str] = []
        for ts, level, target, body in reversed(rows):
            piece = (body or "").strip().replace("\n", " ")
            lines.append(f"[{ts} {level} {target}] {piece}"[:500])
        return lines

    async def iter_turn_events(
        self,
        sink: "asyncio.Queue[dict]",
        *,
        idle_timeout: float = 300,
        thread_id: Optional[str] = None,
        cancel_token: Optional[CancelToken] = None,
    ) -> "asyncio.AsyncIterator[dict]":
        """Yield notifications until ``turn/completed`` / failure / close.

        ``idle_timeout`` (default 300s) bounds how long we wait for the
        app-server to produce the NEXT event. It exists to catch an
        upstream codex / ChatGPT stall — the app-server opened the
        websocket but nothing comes back.

        It must NOT fire while the app-server is legitimately blocked
        awaiting a reply to a server→client request it sent us
        (``item/tool/call``, a sandbox-approval RPC, a token refresh).
        During such a call the app-server is *supposed* to be silent,
        and the callback may run far longer than 300s — e.g. a Talon
        coordinator job that dispatches a feature-workspace build and
        waits minutes for the terminal result, or an approval parked on
        a human. ``thread_id`` lets us consult
        ``_inflight_server_requests``: while a request is in flight for
        this turn's thread — or any thread-less (``None``-keyed) request,
        e.g. a sandbox approval whose params omit ``threadId`` — the
        watchdog re-arms instead of raising, deferring the "tool took
        too long" decision to the app-server's own server-request
        timeout (the correct owner of that bound).
        Callers that don't pass ``thread_id`` keep the legacy
        unconditional-watchdog behavior (tests, thread-less turns).

        On idle-timeout (#1410) codex-rs stderr + the internal sqlite
        log tail are logged at ERROR level for server-side diagnosis,
        but DELIBERATELY KEPT OUT of the raised ``CodexAppServerError``
        message. The exception text propagates to chat callers (e.g.
        ``endpoints/agent.py`` yields ``Error: {e}`` to the streaming
        response), and codex-rs's structured log carries content from
        prior turns / other agents on the same CODEX_HOME — surfacing
        it to whichever user triggers the timeout would be a
        cross-session data leak (codex round-1 P1).
        """
        while True:
            try:
                started = asyncio.get_running_loop().time()
                while True:
                    raise_if_cancelled(cancel_token)
                    elapsed = asyncio.get_running_loop().time() - started
                    remaining = idle_timeout - elapsed
                    if remaining <= 0:
                        raise asyncio.TimeoutError
                    try:
                        msg = await asyncio.wait_for(
                            sink.get(), timeout=min(remaining, 0.1)
                        )
                        break
                    except asyncio.TimeoutError:
                        if (
                            asyncio.get_running_loop().time() - started
                            >= idle_timeout
                        ):
                            raise
            except asyncio.TimeoutError as e:
                # Not a stall if the app-server is blocked awaiting our
                # reply to a server-request it sent (long tool callback,
                # approval, token refresh). Re-arm and keep waiting; the
                # app-server's own server-request timeout bounds a truly
                # stuck callback.
                #
                # Count thread-less (``None``-keyed) requests too:
                # sandbox-approval RPCs don't carry ``threadId`` (see
                # ``_make_codex_approval_handler``), so a long human
                # approval would otherwise still trip the watchdog. A
                # global request can't be attributed to a specific turn,
                # so every active turn re-arms on it — re-arming is the
                # safe direction (worst case we wait for codex's own
                # server-request timeout instead of raising falsely).
                if thread_id is not None and (
                    self._inflight_server_requests.get(thread_id, 0) > 0
                    or self._inflight_server_requests.get(None, 0) > 0
                ):
                    logger.debug(
                        "codex idle %ss elapsed but a server-request is "
                        "in flight for thread %s — re-arming watchdog",
                        idle_timeout, thread_id,
                    )
                    continue
                base = f"codex turn idle for {idle_timeout}s with no completion"
                # Log diagnostic tails server-side so operators can see
                # codex-side root cause via ``kestrel logs``; do not
                # attach to the user-visible exception.
                stderr_tail = self.recent_stderr(10)
                if stderr_tail:
                    logger.error(
                        "codex app-server idle-timeout: codex stderr (last lines): %s",
                        " | ".join(stderr_tail),
                    )
                log_tail = self.recent_codex_log(30)
                if log_tail:
                    logger.error(
                        "codex app-server idle-timeout: codex-rs log (last entries): %s",
                        " | ".join(log_tail),
                    )
                raise CodexAppServerTransportError(base) from e
            if msg.get("__inflight_done__"):
                # A server-request just finished and woke us (pushed by
                # ``_handle_server_request``). The ``get()`` returning
                # restarts the idle budget for the next iteration, so the
                # app-server gets a FULL fresh window to emit its next
                # event after our reply — not just whatever was left of
                # the in-flight interval. Without this, a callback that
                # finishes late in a window (t=599 under a 300s budget)
                # would raise almost immediately at the next boundary
                # even though the app-server only just regained control.
                continue
            if msg.get("__closed__"):
                raise self._closed_error or CodexAppServerConnectionClosed(
                    "codex app-server closed mid-turn"
                )
            bridge_error = self.turn_protocol_refusal(thread_id) or msg.get("__bridge_error__")
            if bridge_error is not None:
                raise bridge_error
            yield msg
            if msg.get("method") in ("turn/completed", "turn/failed"):
                return
