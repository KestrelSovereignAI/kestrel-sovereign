"""Tests for the codex app-server JSON-RPC client.

Pure-logic tests run everywhere; the live test spawns the real
``codex app-server`` binary and is skipped when it (or auth) is absent.
"""
import json
import os
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from kestrel_sovereign.llm.codex_app_server import (
    MIN_CODEX_APP_SERVER_VERSION,
    CodexAppServerClient,
    CodexAppServerConnectionClosed,
    CodexAppServerError,
    CodexAppServerFrameTooLarge,
    CodexAppServerTransportError,
    CodexChatGPTAccountRequired,
    CodexProtocolRefusal,
    _CODEX_INFERENCE_FEATURE_ALLOWLIST,
    _parse_codex_features,
    _extract_safe_user_config_defaults,
    _parse_user_agent_version,
    _validated_codex_version,
    _version_tuple,
    resolve_codex_binary,
)


class TestVersionGate:
    def test_user_agent_parse(self):
        assert _parse_user_agent_version(
            "kestrel/0.131.0-alpha.9 (Mac OS 26.1.0; arm64) unknown"
        ) == "0.131.0-alpha.9"
        assert _parse_user_agent_version("codex/0.130.0") == "0.130.0"
        assert _parse_user_agent_version("garbage") is None

    def test_numeric_dominates(self):
        assert _version_tuple("0.131.0") > _version_tuple("0.125.0")
        assert _version_tuple("0.124.9") < _version_tuple("0.125.0")

    def test_prerelease_ranks_below_same_numeric_stable(self):
        assert _version_tuple("0.131.0-alpha.9") < _version_tuple("0.131.0")
        assert _version_tuple("0.171.0-alpha.13.1") < _version_tuple(MIN_CODEX_APP_SERVER_VERSION)

    def test_alpha_still_clears_lower_floor(self):
        assert _version_tuple("0.171.0-alpha.13.2") >= _version_tuple(
            MIN_CODEX_APP_SERVER_VERSION
        )

    @pytest.mark.parametrize("user_agent", ["", "garbage", "codex/unknown"])
    def test_unparseable_version_fails_closed(self, user_agent):
        with pytest.raises(CodexAppServerError, match="parseable version"):
            _validated_codex_version(user_agent)

    @pytest.mark.parametrize(
        "user_agent",
        ["codex/0.170.9", "codex/0.171.0-alpha.13.1"],
    )
    def test_version_below_verified_floor_fails_closed(self, user_agent):
        with pytest.raises(CodexAppServerError, match="verified feature-flag floor"):
            _validated_codex_version(user_agent)

    def test_current_reviewed_build_is_accepted(self):
        assert _validated_codex_version(
            "codex/0.171.0-alpha.13.2 (Mac OS; arm64)"
        ) == "0.171.0-alpha.13.2"
        assert _validated_codex_version("codex/0.172.0") == "0.172.0"


class TestIsolatedConfigBoundary:
    def test_inherits_only_inference_defaults(self):
        source = """
model = "gpt-5.6-sol"
model_reasoning_effort = "xhigh"
notify = ["/tmp/native-side-effect"]

[hooks.PreToolUse]
matcher = "Bash"

[mcp_servers.host]
command = "/tmp/host-server"

[features]
shell_tool = true
"""
        assert _extract_safe_user_config_defaults(source) == (
            'model = "gpt-5.6-sol"\n'
            'model_reasoning_effort = "xhigh"\n'
        )

    def test_invalid_or_mistyped_defaults_fail_closed(self):
        assert _extract_safe_user_config_defaults("not = [valid") == ""
        assert _extract_safe_user_config_defaults(
            "model = 123\nmodel_reasoning_effort = true\n"
        ) == ""


class TestBinaryResolution:
    def test_env_override_wins(self, tmp_path):
        fake = tmp_path / "codex"
        fake.write_text("#!/bin/sh\n")
        with patch.dict(os.environ, {"KESTREL_CODEX_APP_SERVER_BIN": str(fake)}):
            assert resolve_codex_binary() == str(fake)

    def test_relative_override_is_resolved_to_the_checked_file(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        fake = tmp_path / "relative-codex"
        fake.write_text("#!/bin/sh\n")
        monkeypatch.setenv("KESTREL_CODEX_APP_SERVER_BIN", fake.name)
        assert resolve_codex_binary() == str(fake.resolve())

    def test_env_override_missing_path_raises(self):
        with patch.dict(
            os.environ, {"KESTREL_CODEX_APP_SERVER_BIN": "/no/such/codex"}
        ):
            with pytest.raises(CodexAppServerError, match="does not exist"):
                resolve_codex_binary()

    def test_env_override_directory_raises(self, tmp_path):
        with patch.dict(os.environ, {"KESTREL_CODEX_APP_SERVER_BIN": str(tmp_path)}):
            with pytest.raises(CodexAppServerError, match="not a file"):
                resolve_codex_binary()

    def test_chatgpt_embedded_binary_resolves(self):
        with patch.dict(os.environ, {}, clear=True), \
             patch("kestrel_sovereign.llm.codex_app_server.Path.is_file",
                   autospec=True, side_effect=lambda self: True):
            assert resolve_codex_binary() == (
                "/Applications/ChatGPT.app/Contents/Resources/codex-cli/bin/codex"
            )

    def test_legacy_paths_and_path_are_not_consulted(self):
        with patch.dict(os.environ, {}, clear=True), \
             patch("kestrel_sovereign.llm.codex_app_server.Path.is_file",
                   return_value=False), \
             patch("shutil.which", side_effect=AssertionError("PATH consulted")):
            with pytest.raises(CodexAppServerError, match="codex-cli/bin/codex"):
                resolve_codex_binary()


class TestFeatureInventory:
    def test_new_feature_is_in_disabled_set_by_default(self):
        names = _parse_codex_features(
            "reasoning_effort_override stable true\n"
            "new_local_executor under development false\n"
        )
        assert "new_local_executor" in names.keys() - _CODEX_INFERENCE_FEATURE_ALLOWLIST.keys()

    @pytest.mark.parametrize("output", ["", "broken line", "shell_tool stable true\nshell_tool stable false"])
    def test_malformed_inventory_refused(self, output):
        with pytest.raises(CodexAppServerError, match="features list"):
            _parse_codex_features(output)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("stream", ["stdout", "stderr"])
    async def test_feature_inventory_bounds_both_streams(self, tmp_path, stream):
        import asyncio

        binary = tmp_path / "probe"
        redirect = " 1>&2" if stream == "stderr" else ""
        binary.write_text(f"#!/bin/sh\ndd if=/dev/zero bs=65536 count=32{redirect} 2>/dev/null\n")
        binary.chmod(0o755)
        client = CodexAppServerClient(binary=str(binary))
        with pytest.raises(CodexAppServerError, match="output limit"):
            await asyncio.wait_for(client._read_codex_features(), 4)

    @pytest.mark.asyncio
    async def test_feature_inventory_cancel_ignores_inherited_pipe_writers(self, tmp_path, monkeypatch):
        import asyncio

        marker = tmp_path / "started"
        monkeypatch.setenv("KESTREL_FEATURE_PROBE_TEST_MARKER", str(marker))
        binary = tmp_path / "probe"
        binary.write_text(
            '#!/bin/sh\n[ -z "$(ls -A "$CODEX_HOME")" ] || exit 1\n'
            'sleep 3 &\n: > "$KESTREL_FEATURE_PROBE_TEST_MARKER"\nwait\n'
        )
        binary.chmod(0o755)
        client = CodexAppServerClient(binary=str(binary))
        task = asyncio.create_task(client._read_codex_features())
        try:
            async with asyncio.timeout(2):
                while not marker.exists():
                    await asyncio.sleep(0.01)
            started = asyncio.get_running_loop().time()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert asyncio.get_running_loop().time() - started < 1
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    @pytest.mark.asyncio
    async def test_feature_inventory_timeout_is_retryable_transport_failure(self, tmp_path, monkeypatch):
        binary = tmp_path / "probe"
        binary.write_text("#!/bin/sh\nexec sleep 2\n")
        binary.chmod(0o755)
        monkeypatch.setattr(
            "kestrel_sovereign.llm.codex_app_server._FEATURE_PROBE_TIMEOUT_SECONDS", 0.05,
            raising=False,
        )
        client = CodexAppServerClient(binary=str(binary))
        with pytest.raises(CodexAppServerTransportError, match="features list timed out"):
            await client._read_codex_features()


class TestDirectToolCatalog:
    @pytest.mark.asyncio
    async def test_tool_thread_uses_fresh_direct_metadata_and_disables_environments(self, tmp_path, monkeypatch):
        raw_catalog = {"models": [{
            "slug": "gpt-6.2-sol", "tool_mode": "code_mode_only", "context_window": 500000,
            "apply_patch_tool_type": "freeform", "shell_type": "unified_exec",
            "experimental_supported_tools": ["clock"], "supports_search_tool": True,
        }]}
        client = CodexAppServerClient(binary="test-codex", require_chatgpt_account=True)
        client._runtime_home = tempfile.TemporaryDirectory(dir=tmp_path)
        client._codex_home = Path(client._runtime_home.name)
        client._thread_cwd = client._codex_home / "thread-cwd"
        client._initialized = True
        thread_cwd = str(client._thread_cwd)
        requests = []
        catalogs = []
        environments = []
        provider = "openai"
        acknowledged_model = "gpt-6.2-sol"

        async def record_request(method, params, *, timeout, on_write=None):
            assert on_write is None, "thread/start never carries on_write"
            requests.append((method, params))
            if catalog_path := params.get("config", {}).get("model_catalog_json"):
                catalogs.append(json.loads(Path(catalog_path).read_text(encoding="utf-8")))
            return {
                "thread": {"id": "thread", "environments": environments},
                "model": acknowledged_model, "modelProvider": provider, "cwd": thread_cwd,
            }

        monkeypatch.setattr(client, "_request_unguarded", record_request)
        try:
            text_params = {"model": "gpt-6.2-sol"}
            await client.request("thread/start", text_params)
            assert requests[-1] == ("thread/start", {
                **text_params, "cwd": thread_cwd, "environments": [], "modelProvider": "openai",
            })
            assert not catalogs

            params = {**text_params, "config": {"features.code_mode_host": False},
                      "dynamicTools": [{"name": "receipt"}]}
            with pytest.raises(CodexAppServerError, match="usable authenticated Plan model metadata"):
                await client.request("thread/start", params)
            assert len(requests) == 1
            (client._codex_home / "models_cache.json").write_text(json.dumps(raw_catalog), encoding="utf-8")
            await client.request("thread/start", params)
            outgoing = requests[-1][1]
            config = outgoing["config"]
            catalog_path = Path(config["model_catalog_json"])
            assert outgoing["environments"] == []
            assert outgoing["modelProvider"] == "openai"
            assert config["features.code_mode_host"] is False
            assert "model_catalog_json" not in params["config"]
            assert catalogs[-1] == {"models": [
                {"slug": "gpt-6.2-sol", "tool_mode": "direct", "context_window": 500000,
                 "apply_patch_tool_type": None, "shell_type": "disabled",
                 "experimental_supported_tools": [], "supports_search_tool": False},
            ]}
            for _ in range(2):
                turn = {"threadId": "thread", "cwd": str(tmp_path)}
                await client.request("turn/start", turn)
                assert requests[-1] == ("turn/start", {**turn, "cwd": thread_cwd, "environments": []})
                assert catalog_path.is_file()
            with pytest.raises(CodexAppServerError, match="No unique authenticated direct-tool metadata"):
                await client.request("thread/start", {**params, "model": "unknown-model"})
            environments = [{"environmentId": "local"}]
            with pytest.raises(CodexAppServerError, match="environment-free thread"):
                await client.request("thread/start", params)
            environments = []
            provider = "other-provider"
            with pytest.raises(CodexAppServerError, match="requested OpenAI Plan provider and model"):
                await client.request("thread/start", params)
            provider = "openai"
            acknowledged_model = "other-model"
            with pytest.raises(CodexAppServerError, match="requested OpenAI Plan provider and model"):
                await client.request("thread/start", params)
            await client.request("model/list", {"modelProvider": "other-provider"})
            assert requests[-1] == ("model/list", {"modelProvider": "openai"})
        finally:
            await client.aclose()
        assert not catalog_path.exists()


class TestPlanAccount:
    def test_refresh_commit_uses_codex_lock_and_compares_under_it(self, tmp_path):
        from kestrel_sovereign.private_storage import exclusive_private_file_lock

        auth = tmp_path / "auth.json"
        target = auth
        if os.name != "nt":
            target = tmp_path / "store" / "credentials.json"
            target.parent.mkdir()
            auth.symlink_to(target)
        original = json.dumps({"tokens": {"account_id": "first"}})
        newer_login = json.dumps({"tokens": {"account_id": "second"}})
        updated = {"tokens": {"account_id": "first", "refresh_token": "rotated-fixture"}}
        target.write_text(original, encoding="utf-8")
        with exclusive_private_file_lock(target.with_suffix(".json.lock")):
            with pytest.raises(OSError):
                CodexAppServerClient._commit_chatgpt_refresh(auth, target, original, updated)
            assert auth.read_text(encoding="utf-8") == original
            auth.write_text(newer_login, encoding="utf-8")

        assert not CodexAppServerClient._commit_chatgpt_refresh(auth, target, original, updated)
        assert auth.read_text(encoding="utf-8") == newer_login
        auth.write_text(original, encoding="utf-8")
        assert CodexAppServerClient._commit_chatgpt_refresh(auth, target, original, updated)
        assert json.loads(auth.read_text(encoding="utf-8")) == updated
        assert auth.resolve() == target

    @pytest.mark.asyncio
    async def test_refresh_keeps_same_workspace_token_in_memory_with_read_only_file(self, tmp_path, monkeypatch):
        import httpx

        monkeypatch.setenv("CODEX_HOME", str(tmp_path))
        auth = tmp_path / "auth.json"
        contents = json.dumps({"auth_mode": "chatgpt", "tokens": {
            "account_id": "fixture-workspace", "refresh_token": "fixture-refresh",
        }})
        auth.write_text(contents, encoding="utf-8")
        auth.chmod(0o400)
        async_client = httpx.AsyncClient
        exchange = httpx.MockTransport(lambda _request: httpx.Response(200, json={"access_token": "rotated-access"}))
        monkeypatch.setattr(httpx, "AsyncClient", lambda **kwargs: async_client(transport=exchange, **kwargs))
        client = CodexAppServerClient(binary="test-codex", require_chatgpt_account=True)
        try:
            result = await client._refresh_chatgpt_tokens(expected_account_id="fixture-workspace")
            assert result is not None and result["accessToken"] == "rotated-access"
            assert result["chatgptAccountId"] == "fixture-workspace"
            assert auth.read_text(encoding="utf-8") == contents
            if os.name != "nt":
                assert auth.stat().st_mode & 0o777 == 0o400
        finally:
            auth.chmod(0o600)

    @pytest.mark.asyncio
    async def test_refresh_refuses_credentials_for_a_different_workspace(self, tmp_path, monkeypatch):
        import httpx

        monkeypatch.setenv("CODEX_HOME", str(tmp_path))
        path = tmp_path / "auth.json"
        contents = json.dumps({"auth_mode": "chatgpt", "tokens": {
            "account_id": "other-workspace", "refresh_token": "fixture-token",
        }})
        path.write_text(contents, encoding="utf-8")
        client = CodexAppServerClient(binary="test-codex", require_chatgpt_account=True)
        client._chatgpt_account_id = "serving-workspace"
        replies = []
        refresh_attempts = []

        def rejected_exchange(*args, **kwargs):
            refresh_attempts.append(True)
            raise AssertionError("Refresh must not contact OAuth for a different workspace")

        monkeypatch.setattr(httpx, "AsyncClient", rejected_exchange)
        monkeypatch.setattr(client, "_send", replies.append)
        for request_id, workspace in enumerate(("serving-workspace", "other-workspace"), start=1):
            await client._handle_server_request(
                request_id, "account/chatgptAuthTokens/refresh", {"previousAccountId": workspace},
            )
        assert not refresh_attempts
        assert len(replies) == 2 and all("error" in reply for reply in replies)
        assert path.read_text(encoding="utf-8") == contents

    @pytest.mark.asyncio
    @pytest.mark.parametrize("signed_in", [False, True])
    async def test_auth_login_reports_ready_only_for_a_chatgpt_account(self, monkeypatch, capsys, signed_in):
        from types import SimpleNamespace
        from unittest.mock import AsyncMock

        from kestrel_sovereign.cli import _run_auth_login

        async def ensure_started(client, **_kwargs):
            if not signed_in and client._require_chatgpt_account:
                raise CodexChatGPTAccountRequired("Sign in to Codex with ChatGPT and retry.")

        close = AsyncMock()
        monkeypatch.setattr("kestrel_sovereign.llm.codex_app_server.resolve_codex_binary", lambda: "/offline/codex")
        monkeypatch.setattr(CodexAppServerClient, "ensure_started", ensure_started)
        monkeypatch.setattr(CodexAppServerClient, "aclose", close)
        status = await _run_auth_login(SimpleNamespace(route="openai:plan"))
        captured = capsys.readouterr()
        assert status == (0 if signed_in else 1)
        assert ("login ready" in captured.out) is signed_in
        assert ("Sign in to Codex with ChatGPT" in captured.err) is not signed_in
        close.assert_awaited_once()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("account_type", [None, "apiKey", "chatgpt"])
    async def test_adapter_client_requires_chatgpt_sign_in(self, monkeypatch, account_type):
        from kestrel_sovereign.llm.codex_adapter import CodexAdapter
        from kestrel_sovereign.llm.codex_app_server import CodexChatGPTAccountRequired

        monkeypatch.setattr(
            "kestrel_sovereign.llm.codex_app_server.resolve_codex_binary",
            lambda: "/offline/codex",
        )
        client = CodexAdapter()._app_server()
        calls = []

        async def rpc(method, params, **_kwargs):
            calls.append(method)
            if method == "initialize":
                return {"userAgent": f"codex/{MIN_CODEX_APP_SERVER_VERSION}"}
            assert method == "account/read"
            return {"account": {"type": account_type} if account_type else None}

        monkeypatch.setattr(client, "_request_unguarded", rpc)
        monkeypatch.setattr(client, "_load_chatgpt_login_params", lambda: None)
        monkeypatch.setattr(client, "notify", lambda *_args: None)
        if account_type == "chatgpt":
            await client._handshake()
        else:
            with pytest.raises(CodexChatGPTAccountRequired, match="signed-in ChatGPT"):
                await client._handshake()
        assert calls == ["initialize", "account/read"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("failure", [CodexChatGPTAccountRequired, CodexAppServerTransportError])
    async def test_route_recovers_with_a_new_client_after_startup_failure(self, monkeypatch, failure):
        from kestrel_sovereign.llm.codex_adapter import CodexAdapter

        monkeypatch.setattr(
            "kestrel_sovereign.llm.codex_app_server.resolve_codex_binary",
            lambda: "/offline/codex",
        )
        signed_in = False

        async def spawn(_client):
            pass

        async def handshake(_client, **kwargs):
            if not signed_in:
                raise failure("account/read failed")

        monkeypatch.setattr(CodexAppServerClient, "_spawn", spawn)
        monkeypatch.setattr(CodexAppServerClient, "_handshake", handshake)
        adapter = CodexAdapter()
        first = adapter._app_server()
        with pytest.raises(failure):
            await first.ensure_started()
        signed_in = True
        replacement = adapter._app_server()
        try:
            assert replacement is not first
            await replacement.ensure_started()
        finally:
            await adapter.aclose()


class TestDispatchLogic:
    """_dispatch routing without a real subprocess."""

    def _client(self):
        c = CodexAppServerClient(binary="unused-offline-codex")
        # This transport-only fixture has never started or retired a process.
        # Keep the production failed-startup cache fence in its initial state.
        c._close_task = None
        c._startup_retryable = False
        c._explicitly_closed = False
        c._proc = None
        c._pending = {}
        c._turn_sinks = {}
        c._server_request_handlers = {}
        c._inflight_server_requests = {}
        c._closed_error = None
        c._sent = []
        c._send = lambda obj, on_write=None: c._sent.append(obj)
        return c

    @pytest.mark.asyncio
    async def test_response_resolves_pending_future(self):
        import asyncio

        c = self._client()
        fut = asyncio.get_running_loop().create_future()
        c._pending[5] = fut
        c._dispatch({"id": 5, "result": {"ok": True}})
        assert await fut == {"ok": True}

    @pytest.mark.asyncio
    async def test_error_response_raises_on_future(self):
        import asyncio

        c = self._client()
        fut = asyncio.get_running_loop().create_future()
        c._pending[6] = fut
        c._dispatch({"id": 6, "error": {"message": "nope", "code": 42}})
        with pytest.raises(CodexAppServerError, match="nope"):
            await fut

    @pytest.mark.asyncio
    async def test_threaded_notification_routes_only_to_owning_sink(self):
        """Concurrent turns must not cross-contaminate."""
        import asyncio

        c = self._client()
        qa: asyncio.Queue = asyncio.Queue()
        qb: asyncio.Queue = asyncio.Queue()
        c._turn_sinks["thrA"] = qa
        c._turn_sinks["thrB"] = qb
        c._dispatch({"method": "item/agentMessage/delta",
                     "params": {"threadId": "thrA", "delta": "for-A"}})
        c._dispatch({"method": "turn/completed",
                     "params": {"threadId": "thrB"}})
        assert qa.get_nowait()["params"]["delta"] == "for-A"
        assert qa.empty(), "turn B's completion leaked into turn A"
        assert qb.get_nowait()["method"] == "turn/completed"
        assert qb.empty(), "turn A's delta leaked into turn B"

    @pytest.mark.asyncio
    async def test_threadless_global_notification_broadcasts(self):
        import asyncio

        c = self._client()
        qa: asyncio.Queue = asyncio.Queue()
        c._turn_sinks["thrA"] = qa
        c._dispatch({"method": "remoteControl/status/changed",
                     "params": {"status": "disabled"}})
        assert qa.get_nowait()["method"] == "remoteControl/status/changed"


class TestServerRequestHandlerRegistration:
    """Per-method async handlers + default fallbacks."""

    def _client(self):
        c = CodexAppServerClient(binary="unused-offline-codex")
        c._pending = {}
        c._turn_sinks = {}
        c._server_request_handlers = {}
        c._inflight_server_requests = {}
        c._closed_error = None
        c._sent = []
        c._send = lambda obj, on_write=None: c._sent.append(obj)
        return c

    @pytest.mark.asyncio
    async def test_input_suspension_reaches_owning_turn_before_provider_completion(self):
        import asyncio
        from kestrel_sovereign.llm.codex_adapter import CodexAdapter
        from kestrel_sovereign.tools.effect_journal import ToolInputSuspended

        client = self._client()
        owning, unrelated = asyncio.Queue(), asyncio.Queue()
        client._turn_sinks = {'owned-input': owning, 'unrelated': unrelated}
        signal = ToolInputSuspended(None, [], None)
        terminals = []

        async def execute(name, arguments):
            raise signal

        handler = CodexAdapter()._make_tool_call_handler(execute, 'owned-input',
            frozenset({'owned_tool'}), terminal_errors=terminals)
        client.register_server_request_handler('item/tool/call', handler, thread_id='owned-input')
        await client._handle_server_request(17, 'item/tool/call',
            dict(threadId='owned-input', callId='owned-call', tool='owned_tool', arguments={}))
        events = []
        while not owning.empty():
            events.append(owning.get_nowait())
        assert any(event.get('__bridge_error__') is signal for event in events), (
            'Codex input suspension waited for provider completion instead of terminating its owning turn')
        assert unrelated.empty() and getattr(client, '_server_request_failure', None) is None
        assert terminals == [signal]
        for event in events:
            owning.put_nowait(event)
        with pytest.raises(ToolInputSuspended) as raised:
            _ = [event async for event in client.iter_turn_events(owning, idle_timeout=5,
                thread_id='owned-input')]
        assert raised.value is signal

    @pytest.mark.asyncio
    async def test_unscoped_handler_invoked_for_any_thread(self):
        c = self._client()
        seen = []

        async def handler(params):
            seen.append(params)
            return {"ok": True}

        c.register_server_request_handler("item/tool/call", handler)
        await c._handle_server_request(7, "item/tool/call",
                                       {"threadId": "anything", "tool": "t"})
        assert seen and seen[0]["tool"] == "t"
        assert c._sent == [{"id": 7, "result": {"ok": True}}]

    @pytest.mark.asyncio
    async def test_thread_scoped_handler_only_fires_for_matching_thread(self):
        """Concurrent turns must each get their own handler."""
        c = self._client()
        seen_A, seen_B = [], []

        async def hA(params):
            seen_A.append(params)
            return {"thread": "A"}

        async def hB(params):
            seen_B.append(params)
            return {"thread": "B"}

        c.register_server_request_handler("item/tool/call", hA, thread_id="thrA")
        c.register_server_request_handler("item/tool/call", hB, thread_id="thrB")

        await c._handle_server_request(11, "item/tool/call",
                                       {"threadId": "thrA"})
        await c._handle_server_request(12, "item/tool/call",
                                       {"threadId": "thrB"})

        assert seen_A and seen_A[0]["threadId"] == "thrA"
        assert seen_B and seen_B[0]["threadId"] == "thrB"
        assert c._sent[0]["result"] == {"thread": "A"}
        assert c._sent[1]["result"] == {"thread": "B"}

    @pytest.mark.asyncio
    async def test_thread_scoped_unregister_does_not_remove_others(self):
        c = self._client()

        async def hA(p):
            return {"thread": "A"}

        async def hB(p):
            return {"thread": "B"}

        unA = c.register_server_request_handler(
            "item/tool/call", hA, thread_id="thrA",
        )
        c.register_server_request_handler(
            "item/tool/call", hB, thread_id="thrB",
        )
        unA()
        await c._handle_server_request(20, "item/tool/call",
                                       {"threadId": "thrA"})
        await c._handle_server_request(21, "item/tool/call",
                                       {"threadId": "thrB"})
        # thrA fell back to the explicit-failure default; thrB still handled.
        assert c._sent[0]["result"]["success"] is False
        assert c._sent[1]["result"] == {"thread": "B"}

    @pytest.mark.asyncio
    async def test_unregister_removes_handler(self):
        c = self._client()

        async def handler(params):
            return {"ok": True}

        unreg = c.register_server_request_handler("item/tool/call", handler)
        unreg()
        await c._handle_server_request(8, "item/tool/call", {})
        # Falls back to the explicit-failure for item/tool/call.
        assert c._sent[0]["result"]["success"] is False

    @pytest.mark.asyncio
    async def test_approval_request_auto_declines(self):
        c = self._client()
        await c._handle_server_request(
            9, "item/commandExecution/requestApproval", {}
        )
        assert c._sent == [{"id": 9, "result": {"decision": "decline"}}]

    @pytest.mark.asyncio
    async def test_unregistered_tool_call_explicit_failure(self):
        c = self._client()
        await c._handle_server_request(10, "item/tool/call", {})
        assert c._sent[0]["result"]["success"] is False
        assert "did not register" in c._sent[0]["result"]["contentItems"][0]["text"]

    @pytest.mark.asyncio
    async def test_unknown_server_request_refused_audited_and_fails_turn(self, monkeypatch):
        import asyncio
        c = self._client()
        sink = asyncio.Queue()
        c._turn_sinks["turn"] = sink
        audited = []
        async def record(method, params, *, reason="auto_default"):
            audited.append((method, reason))
        monkeypatch.setattr(c, "_record_default_decline", record)
        await c._handle_server_request(31, "new/native/execute", {"threadId": "turn"})
        assert c._sent[0]["error"]["code"] == -32601
        assert audited == [("codex/unsupportedServerRequest", "unknown_server_request")]
        assert isinstance(sink.get_nowait()["__bridge_error__"], CodexAppServerError)

    @pytest.mark.asyncio
    async def test_dormant_refusal_overflow_fences_all_further_retention(self, monkeypatch):
        import asyncio

        monkeypatch.setattr(
            "kestrel_sovereign.llm.codex_app_server._MAX_DORMANT_PROTOCOL_REFUSALS", 1,
        )
        client = self._client()
        pending = asyncio.get_running_loop().create_future()
        client._pending[40] = pending
        for thread in ("first", "overflow", "later"):
            client._dispatch({"method": "item/started", "params": {
                "threadId": thread, "item": {"type": "unknownTool"},
            }})
        with pytest.raises(CodexProtocolRefusal, match="dormant protocol-refusal limit"):
            await pending
        assert list(client._thread_protocol_refusals) == ["first"]

    @pytest.mark.asyncio
    async def test_protocol_retirement_lets_admitted_tool_callback_finish(self, monkeypatch):
        import asyncio
        import json
        from types import SimpleNamespace
        from unittest.mock import AsyncMock

        monkeypatch.setattr("kestrel_sovereign.llm.codex_app_server._MAX_DORMANT_PROTOCOL_REFUSALS", 1)
        client = self._client()
        client._proc = SimpleNamespace(
            stdout=SimpleNamespace(read=AsyncMock(return_value=b"")), wait=AsyncMock(return_value=0),
        )
        sink = client.open_turn_sink("active")
        entered, release = asyncio.Event(), asyncio.Event()
        finished = []

        async def handle(params):
            entered.set()
            await release.wait()
            finished.append(params["callId"])
            return {"success": True}

        async def frames():
            for thread in ("first", "overflow"):
                yield json.dumps({"method": "item/started", "params": {
                    "threadId": thread, "item": {"type": "unknownTool"},
                }}).encode()

        client._iter_stdout_frames = frames
        client.register_server_request_handler("item/tool/call", handle, thread_id="active")
        client._dispatch({"id": 10, "method": "item/tool/call", "params": {"threadId": "active", "callId": "accepted"}})
        await asyncio.wait_for(entered.wait(), 2)
        reader = asyncio.create_task(client._read_loop())
        try:
            with pytest.raises(CodexProtocolRefusal, match="dormant protocol-refusal limit"):
                await asyncio.wait_for(anext(client.iter_turn_events(sink, thread_id="active")), 2)
            client._dispatch({"id": 11, "method": "item/tool/call", "params": {"threadId": "active", "callId": "too-late"}})
            assert not reader.done()
        finally:
            release.set()
            await asyncio.wait_for(reader, 2)
        assert finished == ["accepted"]
        assert client._sent == [{"id": 10, "result": {"success": True}}]
        with pytest.raises(CodexProtocolRefusal, match="dormant protocol-refusal limit"):
            await client.ensure_started()
        await client.aclose()
        assert client._proc is None

    @pytest.mark.asyncio
    async def test_protocol_refusal_drains_stdout_while_reaping_a_writing_process(self, monkeypatch):
        import asyncio
        import sys

        monkeypatch.setattr("kestrel_sovereign.llm.codex_app_server._MAX_DORMANT_PROTOCOL_REFUSALS", 1)
        script = """
import json
import sys
for thread_id in ('first', 'overflow'):
    print(json.dumps({'method': 'item/started', 'params': {
        'threadId': thread_id, 'item': {'type': 'unreviewed'},
    }}), flush=True)
sys.stdout.buffer.write(b'x' * (512 * 1024))
sys.stdout.buffer.flush()
"""
        process = await asyncio.create_subprocess_exec(sys.executable, "-c", script, stdout=asyncio.subprocess.PIPE)
        client = self._client()
        client._proc = process
        reader = asyncio.create_task(client._read_loop())
        try:
            await asyncio.wait_for(asyncio.shield(reader), 4)
        finally:
            if process.returncode is None:
                process.kill()
            if not reader.done():
                # Unblock teardown if the reader is still waiting on the
                # filled pipe, including when this regression fails.
                await process.stdout.read()
                await asyncio.wait_for(reader, 4)
        assert client._proc is None
        assert process.returncode is not None

    @pytest.mark.asyncio
    async def test_unknown_request_is_latched_before_completion_and_audit(self, monkeypatch):
        import asyncio

        c = self._client()
        sink = c.open_turn_sink("thread")
        entered, release = asyncio.Event(), asyncio.Event()

        async def record(*args, **kwargs):
            entered.set()
            await release.wait()

        monkeypatch.setattr(c, "_record_default_decline", record)
        c._dispatch({"id": 31, "method": "unknown/native", "params": {"threadId": "thread"}})
        c._dispatch({"method": "turn/completed", "params": {"threadId": "thread"}})
        tasks = tuple(c._server_request_tasks)
        try:
            await asyncio.wait_for(entered.wait(), 2)
            with pytest.raises(CodexAppServerError, match="unsupported server method"):
                await anext(c.iter_turn_events(sink, thread_id="thread"))
        finally:
            release.set()
            await asyncio.gather(*tasks)
        assert c._sent[0]["error"]["code"] == -32601

    @pytest.mark.asyncio
    @pytest.mark.parametrize("thread_id", ["new-thread", None])
    async def test_unknown_request_fails_all_plausible_owners(self, thread_id):
        import asyncio

        c = self._client()
        active = c.open_turn_sink("other-thread")
        request = asyncio.create_task(c._request_unguarded("thread/start"))
        await asyncio.sleep(0)
        request_id = c._sent[0]["id"]
        params = {"threadId": thread_id} if thread_id else {}
        c._dispatch({"id": 31, "method": "unknown/startup", "params": params})
        c._dispatch({"id": request_id, "result": {"thread": {"id": "new-thread"}}})
        with pytest.raises(CodexAppServerError, match="unknown/startup"):
            await asyncio.wait_for(request, 2)
        await asyncio.gather(*tuple(c._server_request_tasks))
        c._dispatch({"method": "turn/completed", "params": {"threadId": "other-thread"}})
        events = c.iter_turn_events(active, thread_id="other-thread")
        if thread_id is None:
            with pytest.raises(CodexAppServerError, match="unknown/startup"):
                await anext(events)
        else:
            assert [event["method"] async for event in events] == ["turn/completed"]
        assert c._sent[-1]["error"]["code"] == -32601

    @pytest.mark.asyncio
    async def test_unscoped_refusal_fences_acknowledged_thread_before_its_sink(self):
        import asyncio

        c = self._client()
        sibling = c.open_turn_sink("sibling")
        proceed = asyncio.Event()

        async def start():
            await c._request_unguarded("thread/start")
            await proceed.wait()
            c.open_turn_sink("new-thread")
            await c._request_unguarded("turn/start", {"threadId": "new-thread"}, timeout=0.01)

        request = asyncio.create_task(start())
        await asyncio.sleep(0)
        c._dispatch({"id": c._sent[0]["id"], "result": {"thread": {"id": "new-thread"}}})
        c._dispatch({"method": "item/started", "params": {"item": {"type": "unreviewed"}}})
        proceed.set()

        with pytest.raises(CodexAppServerError, match="unreviewed provider-native item"):
            await request
        with pytest.raises(CodexAppServerError, match="unreviewed provider-native item"):
            await anext(c.iter_turn_events(sibling, thread_id="sibling"))
        assert not any(message.get("method") == "turn/start" for message in c._sent)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("frame", ["request", "item/started", "item/completed", "turn/started", "turn/completed"])
    async def test_protocol_refusal_fences_later_tool_callbacks(self, frame):
        import asyncio

        c = self._client()
        c.open_turn_sink("thread")
        entered, release = asyncio.Event(), asyncio.Event()
        admitted = []

        async def handle(params):
            admitted.append(params["callId"])
            entered.set()
            await release.wait()
            return {"success": True}

        c.register_server_request_handler("item/tool/call", handle, thread_id="thread")
        c._dispatch({"id": 100, "method": "item/tool/call", "params": {
            "threadId": "thread", "callId": "accepted",
        }})
        try:
            await asyncio.wait_for(entered.wait(), 2)
            c._dispatch({"id": 103, "method": "item/tool/call", "params": {
                "threadId": "thread", "callId": "queued-before-refusal",
            }})
            if frame == "request":
                c._dispatch({"id": 101, "method": "unknown/native", "params": {"threadId": "thread"}})
                with pytest.raises(CodexAppServerError, match="unknown/native"):
                    await c._request_unguarded("turn/start", {"threadId": "thread"})
            elif frame.startswith("turn/"):
                c._dispatch({"method": frame, "params": {
                    "threadId": "thread", "turn": {"status": "completed", "items": [{"type": "unknownTool"}]},
                }})
            else:
                c._dispatch({"method": frame, "params": {
                    "threadId": "thread", "item": {"type": "unknownTool"},
                }})
            c._dispatch({"id": 102, "method": "item/tool/call", "params": {
                "threadId": "thread", "callId": "after-refusal",
            }})
        finally:
            release.set()
            await asyncio.gather(*tuple(c._server_request_tasks))
        assert admitted == ["accepted"]
        replies = {message["id"]: message for message in c._sent}
        assert replies[100]["result"]["success"] is True
        assert replies[102]["result"]["success"] is False
        assert replies[103]["result"]["success"] is False

    @pytest.mark.asyncio
    async def test_initial_turn_reply_fences_tools_and_retains_id_for_interruption(self):
        import asyncio

        c = self._client()
        sink = c.open_turn_sink("thread")

        async def handle(_params):
            pytest.fail("app-server admitted a tool after an unsafe turn/start reply")

        c.register_server_request_handler("item/tool/call", handle, thread_id="thread")
        request = asyncio.create_task(c._request_unguarded("turn/start", {"threadId": "thread"}))
        await asyncio.sleep(0)
        request_id = c._sent[0]["id"]
        result = {"turn": {"id": "original-turn", "items": [{"type": "unreviewed"}]}}
        c._dispatch({"id": request_id, "result": result})
        c._dispatch({"id": 102, "method": "item/tool/call", "params": {"threadId": "thread"}})
        c._dispatch({"method": "turn/completed", "params": {"threadId": "thread"}})

        assert await request == result
        await asyncio.gather(*tuple(c._server_request_tasks))
        with pytest.raises(CodexAppServerError, match="unreviewed provider-native item"):
            await anext(c.iter_turn_events(sink, thread_id="thread"))
        assert c._sent[-1]["result"]["success"] is False

    @pytest.mark.asyncio
    async def test_handler_exception_becomes_error_response(self):
        c = self._client()

        async def handler(params):
            raise RuntimeError("kaboom")

        c.register_server_request_handler("item/tool/call", handler)
        await c._handle_server_request(13, "item/tool/call", {})
        assert "error" in c._sent[0]
        assert "kaboom" in c._sent[0]["error"]["message"]


@pytest.mark.asyncio
class TestTurnIteration:
    async def test_iter_stops_on_turn_completed(self):
        import asyncio

        c = CodexAppServerClient(binary="unused-offline-codex")
        c._closed_error = None
        q: asyncio.Queue = asyncio.Queue()
        for ev in [
            {"method": "item/agentMessage/delta", "params": {"delta": "a"}},
            {"method": "turn/completed", "params": {}},
            {"method": "item/agentMessage/delta", "params": {"delta": "AFTER"}},
        ]:
            q.put_nowait(ev)
        got = [ev async for ev in c.iter_turn_events(q, idle_timeout=2)]
        assert [e["method"] for e in got] == [
            "item/agentMessage/delta", "turn/completed"
        ]

    async def test_iter_raises_on_closed(self):
        import asyncio

        c = CodexAppServerClient(binary="unused-offline-codex")
        c._closed_error = CodexAppServerError("gone")
        q: asyncio.Queue = asyncio.Queue()
        q.put_nowait({"__closed__": True})
        with pytest.raises(CodexAppServerError, match="gone"):
            async for _ in c.iter_turn_events(q, idle_timeout=2):
                pass

    async def test_iter_raises_on_bridge_protocol_error(self):
        import asyncio

        c = CodexAppServerClient(binary="unused-offline-codex")
        c._closed_error = None
        q: asyncio.Queue = asyncio.Queue()
        q.put_nowait({
            "__bridge_error__": CodexAppServerFrameTooLarge(
                "codex app-server JSON-RPC frame exceeded the 64 MiB bridge limit"
            )
        })
        with pytest.raises(CodexAppServerFrameTooLarge, match="frame exceeded"):
            async for _ in c.iter_turn_events(q, idle_timeout=2):
                pass


@pytest.mark.asyncio
class TestIdleWatchdogInflightServerRequest:
    """A long-running server→client request (a Talon tool callback that
    runs for minutes, an approval parked on a human) must not trip the
    idle watchdog: the app-server is correctly silent while it awaits
    OUR reply, not stalled upstream. See ``_inflight_server_requests``.
    """

    def _client(self):
        c = CodexAppServerClient(binary="unused-offline-codex")
        c._server_request_handlers = {}
        c._inflight_server_requests = {}
        c._turn_sinks = {}
        c._closed_error = None
        # Idle-raise diagnostics tails — empty/absent on this bare client.
        c._stderr_tail = []
        c._codex_home = None
        c._sent = []
        c._send = lambda obj, on_write=None: c._sent.append(obj)
        return c

    async def test_handler_tracks_inflight_count(self):
        """Counter is positive while the handler runs and released after,
        including when the handler raises."""
        c = self._client()
        observed = {}

        async def slow(params):
            observed["mid_run"] = c._inflight_server_requests.get("thr", 0)
            return {"ok": True}

        c.register_server_request_handler(
            "item/tool/call", slow, thread_id="thr"
        )
        await c._handle_server_request(1, "item/tool/call",
                                       {"threadId": "thr"})
        assert observed["mid_run"] == 1
        # Released (key dropped) once the handler completes.
        assert c._inflight_server_requests.get("thr", 0) == 0

        async def boom(params):
            raise RuntimeError("tool blew up")

        c.register_server_request_handler(
            "item/tool/call", boom, thread_id="thr"
        )
        await c._handle_server_request(2, "item/tool/call",
                                       {"threadId": "thr"})
        assert c._inflight_server_requests.get("thr", 0) == 0

    async def test_idle_rearms_while_request_in_flight_then_completes(self):
        import asyncio

        c = self._client()
        q: asyncio.Queue = asyncio.Queue()
        # App-server is blocked awaiting our reply on this thread.
        c._inflight_server_requests = {"thr": 1}

        async def drive():
            return [
                ev async for ev in c.iter_turn_events(
                    q, idle_timeout=0.05, thread_id="thr"
                )
            ]

        task = asyncio.create_task(drive())
        # Let the watchdog time out and re-arm several times while the
        # in-flight request is unresolved.
        await asyncio.sleep(0.2)
        assert not task.done()
        # Tool callback returns → app-server resumes → completion arrives.
        # Deliver the terminating event WITHOUT first clearing the
        # in-flight count: a received event ends the loop regardless of
        # in-flight state, and popping first would open a race where a
        # 0.05s timeout fires in the gap (count now 0) and raises before
        # the event lands — the spurious CI failure this guards against.
        q.put_nowait({"method": "turn/completed", "params": {}})
        got = await asyncio.wait_for(task, timeout=2)
        assert [e["method"] for e in got] == ["turn/completed"]

    async def test_completion_pushes_wake_marker_to_thread_sink(self):
        import asyncio

        c = self._client()
        q: asyncio.Queue = asyncio.Queue()
        c._turn_sinks = {"thr": q}

        async def ok(params):
            return {"ok": True}

        c.register_server_request_handler("item/tool/call", ok,
                                          thread_id="thr")
        await c._handle_server_request(1, "item/tool/call",
                                       {"threadId": "thr"})
        assert q.get_nowait() == {"__inflight_done__": True}

    async def test_completion_broadcasts_wake_marker_when_threadless(self):
        import asyncio

        c = self._client()
        qa: asyncio.Queue = asyncio.Queue()
        qb: asyncio.Queue = asyncio.Queue()
        c._turn_sinks = {"a": qa, "b": qb}
        # Thread-less approval-style request: no handler, default reply.
        await c._handle_server_request(1, "mcpServer/elicitation/request", {})
        assert qa.get_nowait() == {"__inflight_done__": True}
        assert qb.get_nowait() == {"__inflight_done__": True}

    async def test_budget_restarts_on_completion_marker(self):
        """A callback that finishes late in an idle window must not raise
        at the next boundary: the wake marker restarts a full budget."""
        import asyncio

        c = self._client()
        q: asyncio.Queue = asyncio.Queue()
        c._inflight_server_requests = {"thr": 1}

        async def drive():
            return [
                ev async for ev in c.iter_turn_events(
                    q, idle_timeout=0.05, thread_id="thr"
                )
            ]

        task = asyncio.create_task(drive())
        # Several intervals elapse while the request runs — re-armed.
        await asyncio.sleep(0.2)
        assert not task.done()
        # Request completes late in a window: the marker wakes the
        # watchdog and the real next event follows. We inject both into
        # the sink directly (this unit-tests iter_turn_events' marker
        # handling, independent of in-flight bookkeeping), so no pop —
        # which would otherwise race the 0.05s timeout.
        q.put_nowait({"__inflight_done__": True})
        q.put_nowait({"method": "turn/completed", "params": {}})
        got = await asyncio.wait_for(task, timeout=2)
        # Marker skipped, not yielded; completion delivered.
        assert [e["method"] for e in got] == ["turn/completed"]

    async def test_idle_rearms_for_threadless_request(self):
        """Sandbox-approval RPCs arrive without ``threadId`` and are
        tracked under the ``None`` key. A turn watcher must still treat
        them as in-flight, or a long human approval trips the watchdog.
        """
        import asyncio

        c = self._client()
        q: asyncio.Queue = asyncio.Queue()
        # Approval in flight, recorded thread-less.
        c._inflight_server_requests = {None: 1}

        async def drive():
            return [
                ev async for ev in c.iter_turn_events(
                    q, idle_timeout=0.05, thread_id="thr"
                )
            ]

        task = asyncio.create_task(drive())
        await asyncio.sleep(0.2)
        assert not task.done()
        # Terminating event ends the loop regardless of in-flight state;
        # no pop first (avoids racing the 0.05s timeout — see
        # test_idle_rearms_while_request_in_flight_then_completes).
        q.put_nowait({"method": "turn/completed", "params": {}})
        got = await asyncio.wait_for(task, timeout=2)
        assert [e["method"] for e in got] == ["turn/completed"]

    async def test_idle_still_raises_when_nothing_in_flight(self):
        import asyncio

        c = self._client()
        q: asyncio.Queue = asyncio.Queue()
        # No in-flight request → a silent app-server IS an upstream stall.
        with pytest.raises(CodexAppServerError, match="idle for"):
            async for _ in c.iter_turn_events(
                q, idle_timeout=0.05, thread_id="thr"
            ):
                pass


class TestInvoluntaryExitRecovery:
    """When the codex app-server process exits unexpectedly (panic on
    duplicate-handler registration, segfault, OOM-kill, ENV-toxic
    binary), the client must reset its state so a SUBSEQUENT request
    can spawn a fresh process. Without the reset, ``_initialized``
    stuck at True + dead ``_proc`` meant every request after the
    crash kept failing with the OLD instance's CONNECTION_CLOSED
    error until kestrel itself was restarted — observed live when
    codex panicked on ``spawn_agent`` namespace collision (#1334
    follow-up; see commit history)."""

    @pytest.mark.asyncio
    async def test_read_loop_exit_does_not_leak_stderr_to_exception(self, caplog):
        """#1412: when codex-rs exits, the stderr ring buffer is logged
        server-side at ERROR level but kept OUT of the
        ``CodexAppServerConnectionClosed`` text. Same leak boundary as
        the idle-timeout path established in #1410 — the exception
        propagates to chat callers (via ``_fail_all`` -> pending
        futures and ``endpoints/agent.py``), so cross-session stderr
        content must not surface in the user-visible error.
        """
        c = CodexAppServerClient(binary="unused-offline-codex")
        c._proc = MagicMock()
        c._proc.returncode = 137  # OOM-kill style code, distinctive
        c._proc.stdout = _AsyncIterableMock([])

        async def _fake_wait():
            return 137
        c._proc.wait = _fake_wait

        c._initialized = True
        # Pending future will receive the exception via _fail_all.
        import asyncio as _asyncio
        loop = _asyncio.get_event_loop()
        pending_fut = loop.create_future()
        c._pending = {1: pending_fut}
        c._turn_sinks = {}
        c._stderr_tail = [
            "TRACE codex_protocol: prior session token=secret_xyz",
            "INFO  codex_login: auth refreshed for user_42",
        ]
        c._closed_error = None

        import logging
        caplog.set_level(logging.ERROR, logger="kestrel_sovereign.llm.codex_app_server")
        await c._read_loop()

        # Exception text is framework-owned: rc + nothing else.
        with pytest.raises(CodexAppServerConnectionClosed) as ei:
            pending_fut.result()
        msg = str(ei.value)
        assert msg == "codex app-server exited (rc=137)"
        # The stderr lines must NOT have leaked into the chat-facing text.
        assert "secret_xyz" not in msg
        assert "user_42" not in msg
        assert "auth refreshed" not in msg

        # The same lines DO appear in server logs for operator diagnosis.
        log_text = " ".join(rec.message for rec in caplog.records)
        assert "secret_xyz" in log_text
        assert "auth refreshed" in log_text
        assert "rc=137" in log_text

    @pytest.mark.asyncio
    async def test_read_loop_exit_with_no_stderr_emits_no_diagnostic_log(self, caplog):
        """Negative case: when the ring buffer is empty, no stderr-tail
        log line fires — keeps the happy-path log surface clean."""
        c = CodexAppServerClient(binary="unused-offline-codex")
        c._proc = MagicMock()
        c._proc.returncode = 0
        c._proc.stdout = _AsyncIterableMock([])

        async def _fake_wait():
            return 0
        c._proc.wait = _fake_wait

        c._initialized = True
        import asyncio as _asyncio
        loop = _asyncio.get_event_loop()
        pending_fut = loop.create_future()
        c._pending = {1: pending_fut}
        c._turn_sinks = {}
        c._stderr_tail = []
        c._closed_error = None

        import logging
        caplog.set_level(logging.ERROR, logger="kestrel_sovereign.llm.codex_app_server")
        await c._read_loop()

        # Exception still raises cleanly with rc.
        with pytest.raises(CodexAppServerConnectionClosed) as ei:
            pending_fut.result()
        assert str(ei.value) == "codex app-server exited (rc=0)"
        # No "exit stderr tail" log line when there's nothing to report.
        diag_records = [
            r for r in caplog.records if "exit stderr tail" in r.message
        ]
        assert diag_records == []

    @pytest.mark.asyncio
    async def test_read_loop_exit_resets_initialized_and_proc(self):
        c = CodexAppServerClient(binary="unused-offline-codex")
        c._proc = MagicMock()
        c._proc.returncode = 0
        c._proc.stdout = _AsyncIterableMock([])  # ends immediately

        # ``_read_loop`` now awaits ``_proc.wait()`` (with a 1s timeout)
        # to capture the real return code before reporting the exit —
        # the prior version reported ``rc=None`` because the process
        # hadn't been reaped, masking whether codex was signaled vs
        # exited normally (#1399). Mock as a coroutine so the await
        # resolves.
        async def _fake_wait():
            return 0
        c._proc.wait = _fake_wait

        c._initialized = True
        c._pending = {}
        c._turn_sinks = {}
        c._stderr_tail = []
        c._closed_error = None

        await c._read_loop()

        assert c._initialized is False, (
            "after the read loop exits, ``_initialized`` must reset so "
            "the next ``ensure_started`` spawns a fresh process"
        )
        assert c._proc is None, (
            "_proc must clear after involuntary exit so the next spawn "
            "writes a fresh handle"
        )

    @pytest.mark.asyncio
    async def test_spawn_clears_prior_instance_closed_error(
        self, monkeypatch, tmp_path,
    ):
        import asyncio

        monkeypatch.setenv("HOME", str(tmp_path))

        c = CodexAppServerClient(binary="unused-offline-codex")
        c._binary = "/usr/bin/true"  # cheap, exits immediately
        c._closed_error = CodexAppServerError("prior-instance gone")
        c._pending = {}
        c._turn_sinks = {}
        c._stderr_tail = ["old stderr line"]
        async def fake_features():
            return {"shell_tool": "stable"}
        monkeypatch.setattr(c, "_read_codex_features", fake_features)

        # Replace create_subprocess_exec with a stub so we don't shell
        # out — we only care that ``_spawn`` clears the prior error.
        fake_proc = MagicMock()
        fake_proc.stdout = _AsyncIterableMock([])
        fake_proc.stderr = _AsyncIterableMock([])
        fake_proc.stdin = MagicMock()

        async def fake_create_subprocess_exec(*args, **kwargs):
            return fake_proc

        monkeypatch.setattr(
            asyncio, "create_subprocess_exec", fake_create_subprocess_exec,
        )

        await c._spawn()

        assert c._closed_error is None, (
            "_spawn must clear the prior instance's closed_error so the "
            "next request doesn't see the OLD process's exit reported"
        )
        # cleanup tasks created by _spawn
        if c._reader_task:
            c._reader_task.cancel()
        if c._stderr_task:
            c._stderr_task.cancel()

    @pytest.mark.asyncio
    async def test_spawn_enforces_native_tool_boundary(
        self, monkeypatch, tmp_path,
    ):
        """Ambient Codex config must not become an alternate host runtime."""
        import asyncio

        runtime_home = tmp_path / "home"
        source_home = tmp_path / "source-codex"
        runtime_home.mkdir()
        source_home.mkdir()
        (source_home / "config.toml").write_text(
            'model = "gpt-5.6-sol"\n'
            'model_reasoning_effort = "high"\n'
            'notify = ["/tmp/escaped"]\n\n'
            '[mcp_servers.host]\ncommand = "/tmp/escaped"\n\n'
            '[[hooks.PreToolUse]]\nmatcher = "Bash"\n',
            encoding="utf-8",
        )
        monkeypatch.setenv("HOME", str(runtime_home))
        monkeypatch.setenv("CODEX_HOME", str(source_home))

        c = CodexAppServerClient(binary="unused-offline-codex")
        c._binary = "/usr/bin/true"
        async def fake_features():
            return {
                "reasoning_effort_override": "stable",
                "code_mode_host": "stable",
                "code_mode": "under development",
                "code_mode_only": "under development",
                "code_mode_host_grpc": "stable",
                "shell_tool": "stable",
                "brand_new_tool": "under development",
                "guardianv2.thread_context": "removed",
            }
        monkeypatch.setattr(c, "_read_codex_features", fake_features)
        c._closed_error = None
        c._pending = {}
        c._turn_sinks = {}
        c._stderr_tail = []
        captured = {}
        fake_proc = MagicMock()
        fake_proc.stdout = _AsyncIterableMock([])
        fake_proc.stderr = _AsyncIterableMock([])
        fake_proc.stdin = MagicMock()

        async def fake_create_subprocess_exec(*args, **kwargs):
            captured["args"] = args
            captured["kwargs"] = kwargs
            return fake_proc

        monkeypatch.setattr(
            asyncio, "create_subprocess_exec", fake_create_subprocess_exec,
        )
        await c._spawn()

        args = captured["args"]
        disabled = {value for flag, value in zip(args, args[1:]) if flag == "--disable"}
        native_features = {
            "code_mode", "code_mode_only", "code_mode_host", "code_mode_host_grpc", "shell_tool", "brand_new_tool",
        }
        assert native_features <= disabled

        managed_config = (c._codex_home / "config.toml").read_text(encoding="utf-8")
        assert 'model = "gpt-5.6-sol"' in managed_config
        assert 'model_reasoning_effort = "high"' in managed_config
        assert "notify" not in managed_config
        assert "mcp_servers" not in managed_config
        assert "[[hooks" not in managed_config
        assert 'web_search = "disabled"' in managed_config
        assert "[agents]\nenabled = false" in managed_config
        for feature in native_features:
            assert f'"{feature}" = false' in managed_config
        assert '"guardianv2.thread_context" = false' in managed_config
        assert "guardianv2.thread_context" not in c._disabled_active_features

        if c._reader_task:
            c._reader_task.cancel()
        if c._stderr_task:
            c._stderr_task.cancel()


class _AsyncIterableMock:
    """Minimal async-iterable for tests — yields bytes-lines and ends."""

    def __init__(self, items):
        self._items = list(items)

    def __aiter__(self):
        return self

    async def __anext__(self):
        if not self._items:
            raise StopAsyncIteration
        return self._items.pop(0)

    async def read(self, _size=-1):
        if not self._items:
            return b""
        return self._items.pop(0)


# Live handshake against the real binary lives in
# ``tests/integration/test_codex_real.py``; this unit module is pure
# in-memory dispatch logic, no subprocesses.
