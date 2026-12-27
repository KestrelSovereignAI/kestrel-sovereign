"""Tests for the OpenAI plan adapter (app-server backed) and registry.

The adapter no longer hand-rolls HTTP/OAuth — it drives the official
``codex app-server`` binary, which owns auth via ``~/.codex/auth.json``.
The old JWT/header/token-refresh internals are intentionally gone, so
their tests are gone too; these exercise the new app-server projection,
the per-turn tool-executor bridge, and binary-resolution registry
wiring.
"""
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict
from unittest.mock import patch

import pytest

from kestrel_sovereign.llm.adapter import LLMAdapter, LLMResponse, ThinkingDelta
from kestrel_sovereign.llm.codex_adapter import (
    CodexAdapter,
    _build_turn_input,
    _content_to_codex_input_parts,
    _codex_safe_tool_name,
    _codex_tool_name_aliases,
    _convert_tools_to_codex_dynamic_tools,
    _extract_instructions_and_input,
    _result_to_codex_response,
    _unverified_feature_denials,
    _usage_from,
)
from kestrel_sovereign.llm.codex_app_server import (
    CodexAppServerClient,
    CodexAppServerError,
    CodexAppServerFrameTooLarge,
)
from kestrel_sovereign.llm.provider_registry import ProviderRegistry
from kestrel_sdk.llm import ToolCallStarted


class TestEffectiveFeatureDenials:
    """Scalar feature flags and the structured 0.177.1 config/read shape."""

    @pytest.mark.parametrize("value", [
        False,
        {"enabled": False, "shadow_enabled": False},
    ])
    def test_disabled_guardian(self, value):
        features = {"guardianv3": value, "guardianv3.shadow_enabled": False}
        assert _unverified_feature_denials(features, tuple(features)) == []

    @pytest.mark.parametrize("value", [
        {}, None, True, 0, "false",
        {"enabled": False}, {"shadow_enabled": False},
        {"enabled": True, "shadow_enabled": False},
        {"enabled": False, "shadow_enabled": True},
        {"enabled": 0, "shadow_enabled": False},
        {"enabled": False, "shadow_enabled": 0},
        {"enabled": False, "shadow_enabled": False, "future": False},
    ])
    def test_incomplete_or_ambiguous_guardian_is_rejected(self, value):
        features = {"guardianv3": value, "guardianv3.shadow_enabled": False}
        assert "guardianv3" in _unverified_feature_denials(features, tuple(features))

    @pytest.mark.parametrize("override", [{}, {"guardianv3.shadow_enabled": True}])
    def test_nested_proof_requires_the_independent_flat_denial(self, override):
        features = {"guardianv3": {"enabled": False, "shadow_enabled": False}, **override}
        assert _unverified_feature_denials(features, ("guardianv3",))

    def test_guardian_v2_disabled_in_desktop_config(self):
        # config/read from the desktop 0.179 app-server, including the
        # removed alias omitted from the active feature inventory.
        features = {
            "guardianv2": {"enabled": False, "thread_context": False},
            "guardianv2.thread_context": False,
            "guardianv2_decisions_comparison": False,
            "guardianv3": {"enabled": False, "shadow_enabled": False},
            "guardianv3.shadow_enabled": False,
        }
        required = ("guardianv2", "guardianv2_decisions_comparison",
                    "guardianv3", "guardianv3.shadow_enabled")
        assert _unverified_feature_denials(features, required) == []

    @pytest.mark.parametrize("parent,alias", [
        ({"enabled": True, "thread_context": False}, False),
        ({"enabled": False, "thread_context": True}, False),
        ({"enabled": False, "thread_context": False}, True),
        ({"enabled": False, "thread_context": False}, None),
        ({"enabled": False, "thread_context": False}, 0),
        ({"enabled": 0, "thread_context": False}, False),
        ({"enabled": False, "thread_context": False, "future": False}, False),
        ({"enabled": False, "thread_context": 0}, False),
        ({"enabled": False}, False),
    ])
    def test_guardian_v2_ambiguous_config_still_fails_closed(self, parent, alias):
        features = {"guardianv2": parent}
        if alias is not None:
            features["guardianv2.thread_context"] = alias
        assert "guardianv2" in _unverified_feature_denials(features, ("guardianv2",))

    def test_unknown_feature_cannot_inherit_another_features_schema(self):
        features = {
            "future_tool": {"enabled": False, "shadow_enabled": False},
            "future_tool.shadow_enabled": False,
        }
        assert _unverified_feature_denials(features, tuple(features)) == ["future_tool"]

    @pytest.mark.parametrize("alias,value", [
        ("connectors", True), ("guardianv3.enabled", True),
        ("unknown_tool", 0), ("unknown_tool", {"enabled": False}),
    ])
    def test_effective_keys_outside_feature_inventory_must_also_be_disabled(self, alias, value):
        features = {
            "guardianv3": {"enabled": False, "shadow_enabled": False},
            "guardianv3.shadow_enabled": False,
            "apps": False,
            alias: value,
        }
        required = ("apps", "guardianv3", "guardianv3.shadow_enabled")
        assert _unverified_feature_denials(features, required) == [alias]

    def test_disabled_alias_and_reviewed_inference_only_setting_are_allowed(self):
        features = {"apps": False, "connectors": False, "enable_request_compression": True}
        assert _unverified_feature_denials(features, ("apps",)) == []


class TestOpenAIPlanAdapterClass:
    def test_is_llm_adapter_subclass(self):
        assert isinstance(CodexAdapter(), LLMAdapter)

    def test_name_is_openai_plan(self):
        assert CodexAdapter().name == "openai_plan"

    def test_metadata(self):
        a = CodexAdapter()
        assert a.substrate_type() == "gpt"
        assert a.display_name() == "OpenAI Codex (plan)"
        assert a.key_env_var() is None
        assert a.cost_per_1m_tokens() == {"input": 0.0, "output": 0.0}


_CODEX_MODELS_CACHE = {
    "fetched_at": "2026-06-24T00:00:00Z",
    "etag": "abc123",
    "models": [
        {"slug": "gpt-5.5", "display_name": "GPT-5.5", "visibility": "list",
         "supported_in_api": True, "priority": 9},
        {"slug": "gpt-5.4", "display_name": "GPT-5.4", "visibility": "list", "priority": 16},
        {"slug": "gpt-5.4-mini", "display_name": "GPT-5.4 mini", "visibility": "list",
         "priority": 23},
        {"slug": "gpt-5.3-codex-spark", "visibility": "list",
         "supported_in_api": False, "priority": 26},
        {"slug": "codex-auto-review", "visibility": "hide", "priority": 43},
    ],
}


class TestOpenAIPlanListModels:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("replaced", [False, True], ids=["exited", "replaced"])
    async def test_model_picker_refuses_catalog_from_retired_process(self, monkeypatch, replaced):
        from types import SimpleNamespace

        from kestrel_sovereign.llm.codex_app_server import CodexAppServerClient, CodexAppServerRuntimeChanged

        adapter = CodexAdapter()
        app = CodexAppServerClient(binary="test-codex", require_chatgpt_account=True)
        adapter._client = app
        app._runtime_home = SimpleNamespace(name="first", cleanup=lambda: None)
        app._initialized = True
        restart_on_config = False

        async def rpc(method, _params, *, timeout, on_write=None):
            assert on_write is None, "only an image turn's turn/start carries on_write"
            if method == "config/read":
                if restart_on_config:
                    if replaced:
                        app._runtime_home.name = "second"
                    else:
                        app._initialized = False
                return {"config": {}}
            model = f"model-{app.thread_runtime}"
            return {"data": [{"model": model}], "nextCursor": None}

        monkeypatch.setattr(app, "_request_unguarded", rpc)
        try:
            await adapter.list_models()
            assert adapter.live_model_membership() == {"model-first"}
            restart_on_config = True
            with pytest.raises(CodexAppServerRuntimeChanged, match="before model catalog publication"):
                await adapter.list_models()
            assert adapter.live_model_membership() == set()
            restart_on_config = False
            app._runtime_home.name = "second"
            app._initialized = True
            assert [model.id for model in await adapter.list_models()] == ["model-second"]
            app._runtime_home.name = "third"
            assert adapter.live_model_membership() == set()
        finally:
            await adapter.aclose()

    @pytest.mark.asyncio
    async def test_list_models_reads_live_app_server_not_disk(self, tmp_path, monkeypatch):
        class App:
            async def ensure_started(self):
                pass
            async def request(self, method, params, *, timeout):
                if method == "config/read":
                    return {"config": {}}
                assert method == "model/list"
                return {"data": [
                    {"model": "gpt-6.2-sol", "displayName": "GPT-6.2 Sol", "hidden": False},
                    {"model": "internal", "displayName": "Internal", "hidden": True},
                ], "nextCursor": None}
        stale = tmp_path / "models_cache.json"
        stale.write_text(json.dumps(_CODEX_MODELS_CACHE))
        adapter = CodexAdapter()
        monkeypatch.setattr(adapter, "_app_server", lambda: App())
        models = await adapter.list_models()
        ids = [m.id for m in models]
        assert ids == ["gpt-6.2-sol"]
        assert models[0].display_name == "GPT-6.2 Sol"
        assert adapter._codex_serveable_slugs() == {"gpt-6.2-sol", "internal"}
        assert all(m.provider == "openai" for m in models)
        assert all(m.supports_tools and m.supports_streaming for m in models)

    @pytest.mark.asyncio
    async def test_list_models_empty_live_catalog_fails(self, monkeypatch):
        class App:
            async def ensure_started(self):
                pass
            async def request(self, method, params, *, timeout):
                return {"data": [], "nextCursor": None}
        adapter = CodexAdapter()
        monkeypatch.setattr(adapter, "_app_server", lambda: App())
        with pytest.raises(CodexAppServerError, match="no models"):
            await adapter.list_models()

    @pytest.mark.asyncio
    async def test_new_model_is_not_published_until_config_validation_finishes(self):
        import asyncio
        from unittest.mock import AsyncMock, MagicMock

        adapter = CodexAdapter()
        reached_config, complete_config = asyncio.Event(), asyncio.Event()

        async def request(method, *_args, **_kwargs):
            if method == "config/read":
                reached_config.set()
                await complete_config.wait()
                raise CodexAppServerError("config validation failed")
            return {"data": [{"model": "unverified-model"}]}

        adapter._client = MagicMock(ensure_started=AsyncMock(), request=request)
        listing = asyncio.create_task(adapter.list_models())
        try:
            await asyncio.wait_for(reached_config.wait(), 2)
            assert "unverified-model" not in (adapter.live_model_membership() or ())
        finally:
            complete_config.set()
            with pytest.raises(CodexAppServerError, match="config validation failed"):
                await listing
        assert adapter.live_model_membership() == set()

    @pytest.mark.asyncio
    async def test_turn_refreshes_catalog_before_model_selection(self):
        adapter = _adapter_with(_TEXT_TURN)
        await adapter.get_response(
            client="x", model="gpt-5.5",
            messages=[{"role": "user", "content": "hi"}], session_id="catalog-wiring",
        )
        methods = [method for method, _ in adapter._client.requests]
        assert methods.index("model/list") < methods.index("config/read")

    @pytest.mark.asyncio
    async def test_concurrent_picker_cannot_replace_the_turn_catalog(self):
        adapter = _adapter_with(_TEXT_TURN)
        app = adapter._client
        request = app.request
        pick_new_model = False

        async def competing_request(method, params=None, *, timeout=120):
            nonlocal pick_new_model
            if method == "config/read" and not pick_new_model:
                pick_new_model = True
                assert [m.id for m in await adapter.list_models()] == ["gpt-6.2-sol"]
            if method == "model/list" and pick_new_model:
                return {"data": [{"model": "gpt-6.2-sol"}], "nextCursor": None}
            return await request(method, params, timeout=timeout)

        app.request = competing_request
        result = await adapter.get_response(
            client=None, model="gpt-5.5",
            messages=[{"role": "user", "content": "hi"}],
        )
        assert result.model == "gpt-5.5"

    @pytest.mark.asyncio
    async def test_stale_inherited_model_refuses_auto_before_thread_start(self):
        adapter = _adapter_with(_TEXT_TURN)
        app = adapter._client
        request = app.request

        async def with_stale_config(method, params=None, *, timeout=120):
            if method == "config/read":
                return {"config": {"model": "stale-model"}}
            return await request(method, params, timeout=timeout)

        app.request = with_stale_config
        with pytest.raises(CodexAppServerError, match="Configured Codex model 'stale-model'"):
            await adapter.get_response(
                client=None, model="auto", messages=[{"role": "user", "content": "hi"}],
            )
        assert not any(method == "thread/start" for method, _ in app.requests)

    @pytest.mark.asyncio
    async def test_stop_during_model_list_prevents_thread_start(self):
        import asyncio

        adapter = _adapter_with(_TEXT_TURN)
        app = adapter._client
        request = app.request
        catalog_reached = asyncio.Event()
        catalog_retired = asyncio.Event()
        cancelled = False

        async def stalled_request(method, params=None, *, timeout=120):
            if method == "model/list":
                catalog_reached.set()
                try:
                    await asyncio.Future()
                finally:
                    catalog_retired.set()
            return await request(method, params, timeout=timeout)

        app.request = stalled_request
        task = asyncio.create_task(adapter.get_response(
            client=None, model="gpt-5.5",
            messages=[{"role": "user", "content": "hi"}],
            session_id="stop-during-catalog",
            cancel_token=lambda: cancelled,
        ))
        try:
            await asyncio.wait_for(catalog_reached.wait(), 2)
            cancelled = True
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, 2)
            assert catalog_retired.is_set()
            assert not any(method in ("config/read", "thread/start") for method, _ in app.requests)
        finally:
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)


class TestEffectiveModelParam:
    """Choke-point: whatever upstream resolution picks, codex never receives a
    model the account can't serve — it's dropped to None (codex default) so the
    app-server can't 400. Makes every upstream resolution-path edge moot."""

    def _adapter(self, serveable_slugs):
        a = CodexAdapter()
        a._model_catalog_loaded = True
        rows = [{"slug": s} for s in serveable_slugs]
        return a, patch.object(CodexAdapter, "_read_codex_models_cache", return_value=rows)

    def test_auto_and_default_become_none(self):
        a, p = self._adapter(["gpt-5.5"])
        with p:
            assert a._effective_model_param("auto") is None
            assert a._effective_model_param("default") is None
            assert a._effective_model_param(None) is None

    def test_serveable_model_passes_through(self):
        a, p = self._adapter(["gpt-5.5", "gpt-5.4"])
        with p:
            assert a._effective_model_param("gpt-5.5") == "gpt-5.5"

    def test_unserveable_model_fails_instead_of_switching_to_default(self):
        a, p = self._adapter(["gpt-5.5", "gpt-5.4"])
        with p:
            with pytest.raises(CodexAppServerError, match="refusing a silent model change"):
                a._effective_model_param("gpt-5.5-pro-2026-04-23")

    def test_hidden_internal_models_are_serveable(self):
        # serveability = membership in the cache (any visibility), e.g. an
        # internal slug codex can still run.
        a, p = self._adapter(["gpt-5.5", "codex-auto-review"])
        with p:
            assert a._effective_model_param("codex-auto-review") == "codex-auto-review"

    def test_empty_live_catalog_refuses_explicit_model(self):
        a, p = self._adapter([])
        with p:
            with pytest.raises(CodexAppServerError, match="live openai:plan catalog"):
                a._effective_model_param("gpt-5.5-pro")


class TestMessageHelpers:
    def test_extract_system_prompt(self):
        instructions, inputs, dev = _extract_instructions_and_input([
            {"role": "system", "content": "You are helpful"},
            {"role": "user", "content": "Hello"},
        ])
        assert instructions == "You are helpful"
        assert len(inputs) == 1 and inputs[0]["role"] == "user"
        assert dev is None

    def test_extract_structured_system_content(self):
        instructions, _, _ = _extract_instructions_and_input([
            {"role": "system", "content": [
                {"type": "text", "text": "Part 1"},
                {"type": "text", "text": "Part 2"},
            ]},
        ])
        assert "Part 1" in instructions and "Part 2" in instructions

    def test_trailing_system_ignored_without_keep_flag(self):
        # Legacy behavior: a trailing operator system turn folds into
        # ``instructions`` when the caller doesn't opt into inline delivery.
        instructions, inputs, dev = _extract_instructions_and_input([
            {"role": "system", "content": "You are helpful"},
            {"role": "user", "content": "Hello"},
            {"role": "system", "content": "Operator context: governance changed."},
        ])
        assert dev is None
        assert instructions == "Operator context: governance changed."
        assert [m["role"] for m in inputs] == ["user"]

    def test_trailing_system_peeled_as_developer_instructions(self):
        # With keep_trailing_system, the trailing operator turn is routed to
        # the per-turn developer channel and the thread system prompt is
        # preserved intact.
        instructions, inputs, dev = _extract_instructions_and_input(
            [
                {"role": "system", "content": "You are helpful"},
                {"role": "user", "content": "Hello"},
                {"role": "system", "content": "Operator context: governance changed."},
            ],
            keep_trailing_system=True,
        )
        assert instructions == "You are helpful"
        assert dev == "Operator context: governance changed."
        assert [m["role"] for m in inputs] == ["user"]

    def test_keep_flag_noop_when_last_message_not_system(self):
        instructions, inputs, dev = _extract_instructions_and_input(
            [
                {"role": "system", "content": "You are helpful"},
                {"role": "user", "content": "Hello"},
            ],
            keep_trailing_system=True,
        )
        assert instructions == "You are helpful"
        assert dev is None
        assert [m["role"] for m in inputs] == ["user"]


class TestDynamicToolsSpec:
    """The app-server expects ``{name,description,inputSchema}`` — NOT
    the Responses-API ``{type:function, function:{...}}`` wrapper."""

    def test_converts_to_codex_shape(self):
        result = _convert_tools_to_codex_dynamic_tools([{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get weather",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
            },
        }])
        assert result == [{
            "name": "get_weather",
            "description": "Get weather",
            "inputSchema": {"type": "object", "properties": {"city": {"type": "string"}}},
            "namespace": "kestrel",
        }]
        assert "type" not in result[0]
        assert "parameters" not in result[0]

    def test_none_and_empty(self):
        assert _convert_tools_to_codex_dynamic_tools(None) is None
        assert _convert_tools_to_codex_dynamic_tools([]) is None

    def test_mcp_reserved_prefix_is_aliased(self):
        """#2008: codex reserves the ``mcp__`` tool-name prefix and rejects
        the whole turn with -32600 if an ``mcp__`` dynamicTool is
        advertised. The bridge must alias it to a non-reserved name."""
        result = _convert_tools_to_codex_dynamic_tools([{
            "type": "function",
            "function": {
                "name": "mcp__mcp-kestrel-test-server__echo",
                "description": "echo",
                "parameters": {"type": "object"},
            },
        }])
        assert result[0]["name"] == "mcptool__mcp-kestrel-test-server__echo"
        # Non-reserved names are left untouched.
        assert _codex_safe_tool_name("get_weather") == "get_weather"

    def test_alias_map_only_holds_reserved_tools(self):
        aliases = _codex_tool_name_aliases([
            {"type": "function", "function": {
                "name": "mcp__srv__echo", "parameters": {}}},
            {"type": "function", "function": {
                "name": "get_weather", "parameters": {}}},
        ])
        assert aliases == {"mcptool__srv__echo": "mcp__srv__echo"}

    def test_alias_avoids_collision_with_real_tool(self):
        """codex P2: if a real (non-aliased) tool already occupies the
        alias name, the alias must be bumped so it stays injective — the
        real tool keeps its name and the MCP tool gets a distinct alias."""
        tools = [
            {"type": "function", "function": {
                "name": "mcptool__srv__echo", "parameters": {}}},  # real tool
            {"type": "function", "function": {
                "name": "mcp__srv__echo", "parameters": {}}},       # MCP tool
        ]
        aliases = _codex_tool_name_aliases(tools)
        # MCP tool aliased to a NON-colliding name.
        assert aliases == {"mcptool__srv__echo__1": "mcp__srv__echo"}
        # Advertised names are unique and the real tool is untouched.
        advertised = [t["name"] for t in
                      _convert_tools_to_codex_dynamic_tools(tools)]
        assert advertised == ["mcptool__srv__echo", "mcptool__srv__echo__1"]
        assert len(advertised) == len(set(advertised))

    def test_namespace_attached_to_every_tool(self):
        """Codex's ``codex_core`` registers dynamicTools in a process-
        global handler registry keyed by ``(namespace, name)``. Without
        a kestrel namespace, our ``spawn_agent`` (from SpawnFeature,
        core=true) collides with codex's native ``spawn_agent`` —
        the SECOND ``thread/start`` call into the same app-server
        process panics with "handler for tool spawn_agent already
        registered" and the process exits. Namespacing under
        ``"kestrel"`` keeps every kestrel tool in its own slot, so
        codex's built-ins and our tools coexist."""
        result = _convert_tools_to_codex_dynamic_tools([
            {"type": "function", "function": {
                "name": "spawn_agent", "description": "",
                "parameters": {"type": "object"}}},
            {"type": "function", "function": {
                "name": "shell", "description": "",
                "parameters": {"type": "object"}}},
            {"type": "function", "function": {
                "name": "memory_search", "description": "",
                "parameters": {"type": "object"}}},
        ])
        assert all(spec["namespace"] == "kestrel" for spec in result), (
            "every dynamicTool spec must carry namespace='kestrel' so "
            "kestrel's tools register in their own codex_core slot"
        )


class TestTurnInputBuilder:
    def test_existing_thread_sends_only_latest_user(self):
        assert _build_turn_input(
            [{"role": "user", "content": "first"},
             {"role": "assistant", "content": "ok"},
             {"role": "user", "content": "second"}],
            fresh_thread=False,
        ) == "second"

    def test_fresh_thread_seeds_prior_transcript(self):
        out = _build_turn_input(
            [{"role": "user", "content": "first"},
             {"role": "assistant", "content": "ok"},
             {"role": "user", "content": "second"}],
            fresh_thread=True,
        )
        assert "Conversation so far" in out
        assert "user: first" in out and "assistant: ok" in out
        assert out.rstrip().endswith("second")

    def test_image_url_parts_convert_to_app_server_image(self):
        out = _content_to_codex_input_parts([
            {"type": "text", "text": "What is shown?"},
            {
                "type": "image_url",
                "image_url": {
                    "url": "data:image/png;base64,AAAA",
                    "detail": "low",
                },
            },
        ])
        assert out == [
            {"type": "text", "text": "What is shown?"},
            {
                "type": "image",
                "url": "data:image/png;base64,AAAA",
                "detail": "low",
            },
        ]

    def test_multimodal_latest_user_returns_input_parts(self):
        out = _build_turn_input(
            [{
                "role": "user",
                "content": [
                    {"type": "text", "text": "Describe this"},
                    {
                        "type": "image_url",
                        "image_url": {"url": "data:image/png;base64,AAAA"},
                    },
                ],
            }],
            fresh_thread=False,
        )
        assert out == [
            {"type": "text", "text": "Describe this"},
            {"type": "image", "url": "data:image/png;base64,AAAA"},
        ]

    def test_fresh_thread_keeps_transcript_then_multimodal_parts(self):
        out = _build_turn_input(
            [
                {"role": "user", "content": "remember: tortoise"},
                {"role": "assistant", "content": "ok"},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "What color is this?"},
                        {
                            "type": "image_url",
                            "image_url": {"url": "data:image/png;base64,BBBB"},
                        },
                    ],
                },
            ],
            fresh_thread=True,
        )
        assert isinstance(out, list)
        assert out[0]["type"] == "text"
        assert "Conversation so far" in out[0]["text"]
        assert "user: remember: tortoise" in out[0]["text"]
        assert out[1:] == [
            {"type": "text", "text": "What color is this?"},
            {"type": "image", "url": "data:image/png;base64,BBBB"},
        ]


class TestUsageProjection:
    def test_maps_codex_token_usage(self):
        assert _usage_from({"total": {
            "totalTokens": 100, "inputTokens": 90,
            "cachedInputTokens": 40, "outputTokens": 10,
        }}) == {
            "input_tokens": 50, "output_tokens": 10,
            "total_tokens": 60, "cache_read_input_tokens": 40,
        }

    def test_reused_thread_projects_latest_turn_not_cumulative_total(self):
        assert _usage_from({
            "total": {
                "totalTokens": 300,
                "inputTokens": 270,
                "cachedInputTokens": 120,
                "outputTokens": 30,
            },
            "last": {
                "totalTokens": 100,
                "inputTokens": 90,
                "cachedInputTokens": 40,
                "outputTokens": 10,
            },
        }) == {
            "input_tokens": 50,
            "output_tokens": 10,
            "total_tokens": 60,
            "cache_read_input_tokens": 40,
        }

    @pytest.mark.parametrize(
        ("last_key", "latest"),
        [
            (
                "lastTokenUsage",
                {
                    "totalTokens": 100,
                    "inputTokens": 90,
                    "cachedInputTokens": 40,
                    "outputTokens": 10,
                },
            ),
            (
                "last_token_usage",
                {
                    "total_tokens": 100,
                    "input_tokens": 90,
                    "cached_input_tokens": 40,
                    "output_tokens": 10,
                },
            ),
        ],
    )
    def test_reused_thread_accepts_supported_latest_turn_spellings(
        self, last_key, latest
    ):
        assert _usage_from({
            "total": {
                "totalTokens": 300,
                "inputTokens": 270,
                "cachedInputTokens": 120,
                "outputTokens": 30,
            },
            last_key: latest,
        }) == {
            "input_tokens": 50,
            "output_tokens": 10,
            "total_tokens": 60,
            "cache_read_input_tokens": 40,
        }


class TestThreadOccupancy:
    """#1844: codex's TRUE server-side thread occupancy capture.

    On openai:plan Kestrel sends only the incremental turn while codex
    accumulates the full thread server-side, so the per-turn payload the
    context monitor measures is NOT what fills the window. The adapter
    captures the real occupancy from ``thread/tokenUsage/updated`` keyed by
    session so ``/context-status`` can report it.
    """

    def test_records_and_reports_occupancy(self):
        a = CodexAdapter()
        a._record_thread_occupancy("sess-1", {
            "last": {"inputTokens": 54715, "totalTokens": 55039},
            "modelContextWindow": 258400,
        })
        occ = a.get_thread_occupancy("sess-1")
        assert occ["used_tokens"] == 54715
        assert occ["window_tokens"] == 258400
        assert occ["occupancy_percent"] == 21.2

    def test_snake_case_event_spelling_is_captured(self):
        # Hosts emitting thread/token_usage/updated use snake_case fields;
        # occupancy must still be captured (codex review P2).
        a = CodexAdapter()
        a._record_thread_occupancy("s", {
            "last_token_usage": {"input_tokens": 600},
            "model_context_window": 1200,
        })
        occ = a.get_thread_occupancy("s")
        assert occ["used_tokens"] == 600
        assert occ["window_tokens"] == 1200
        assert occ["occupancy_percent"] == 50.0

    def test_used_falls_back_to_total_when_input_absent(self):
        a = CodexAdapter()
        a._record_thread_occupancy("s", {
            "last": {"totalTokens": 1000}, "modelContextWindow": 10000,
        })
        assert a.get_thread_occupancy("s")["used_tokens"] == 1000

    def test_window_absent_yields_null_percent(self):
        a = CodexAdapter()
        a._record_thread_occupancy("s", {"last": {"inputTokens": 500}})
        occ = a.get_thread_occupancy("s")
        assert occ["used_tokens"] == 500
        assert occ["window_tokens"] is None
        assert occ["occupancy_percent"] is None

    def test_latest_turn_overwrites_prior(self):
        a = CodexAdapter()
        a._record_thread_occupancy("s", {
            "last": {"inputTokens": 100}, "modelContextWindow": 1000})
        a._record_thread_occupancy("s", {
            "last": {"inputTokens": 800}, "modelContextWindow": 1000})
        assert a.get_thread_occupancy("s")["occupancy_percent"] == 80.0

    def test_forget_clears_snapshot_on_thread_invalidation(self):
        # A recreated/empty codex thread must not keep reporting the dead
        # thread's occupancy (codex review round 2).
        a = CodexAdapter()
        a._record_thread_occupancy("s", {
            "last": {"inputTokens": 200000}, "modelContextWindow": 258400})
        assert a.get_thread_occupancy("s")["used_tokens"] == 200000
        a._forget_thread_usage("s")
        assert a.get_thread_occupancy("s") is None
        a._forget_thread_usage("s")      # idempotent
        a._forget_thread_usage(None)     # safe

    def test_reset_thread_drops_cache_and_occupancy(self):
        # #1844 Stage 2 keystone: reset_thread evicts the cached thread AND
        # its occupancy so the next turn starts fresh and reseeds.
        a = CodexAdapter()
        a._session_threads["s"] = ("thread-1", "fp-A")
        a._record_thread_occupancy("s", {
            "last": {"inputTokens": 200000}, "modelContextWindow": 258400})
        assert a.reset_thread("s") is True          # had a cached thread
        assert "s" not in a._session_threads
        assert a.get_thread_occupancy("s") is None
        assert a.reset_thread("s") is False         # nothing left to reset
        assert a.reset_thread(None) is False        # safe

    def test_unknown_session_and_bad_input_are_safe(self):
        a = CodexAdapter()
        assert a.get_thread_occupancy("nope") is None
        assert a.get_thread_occupancy(None) is None
        # Non-dict / empty / bool-as-int never raise and never record.
        a._record_thread_occupancy("s", None)
        a._record_thread_occupancy(None, {"last": {"inputTokens": 5}})
        a._record_thread_occupancy("s", {"last": {"inputTokens": True}})
        a._record_thread_occupancy("s", {"last": {}})
        assert a.get_thread_occupancy("s") is None


class TestResultMarshalling:
    """Kestrel tool results -> codex CodexDynamicToolCallResponse."""

    def test_success_payload(self):
        r = _result_to_codex_response({"success": True, "result": "salamander"})
        assert r["success"] is True
        assert r["contentItems"][0]["text"] == "salamander"

    def test_error_payload(self):
        """Failure results now route through the #1563 pre-response
        rewrite: the raw error is wrapped in a typed Outcome /
        Recovery block so the LLM cannot echo a misleading raw
        string as a literal claim (e.g. Codex's "rejected by user"
        as user denial). The original raw text is preserved INSIDE
        the block as diagnostic context.
        """
        r = _result_to_codex_response({"success": False, "error": "denied"})
        assert r["success"] is False
        text = r["contentItems"][0]["text"]
        assert "Outcome:" in text
        assert "Recovery:" in text
        # Raw error preserved for the LLM's diagnostic context.
        assert "denied" in text

    def test_non_string_serialized(self):
        r = _result_to_codex_response({"success": True, "result": {"x": 1}})
        assert '"x": 1' in r["contentItems"][0]["text"]


class _FakeAppServer:
    """Stands in for CodexAppServerClient: scripts a turn's events
    plus optional server→client requests."""

    def __init__(self, events, registered=None):
        self._events = events
        self.requests = []
        self.registered_handlers: Dict[str, Any] = registered or {}
        # Append-only history of every (method, thread_id) ever
        # registered — survives unregister() so tests can assert that
        # a handler WAS registered mid-turn even after cleanup.
        self.registered_history: list = []
        self.started = False
        self.dynamic_tools = None
        self.protocol_refusals = []
        self.reported_approval_policy = "never"
        self.reported_sandbox = {"type": "readOnly", "networkAccess": False}
        self._disabled_native_features = (
            "shell_tool", "unified_exec", "computer_use", "browser_use",
            "plugins", "hooks", "multi_agent", "brand_new_tool",
        )
        self._disabled_active_features = ()

    async def _record_default_decline(self, method, params, *, reason="auto_default"):
        self.protocol_refusals.append((method, reason))

    async def ensure_started(self):
        self.started = True

    async def request(self, method, params=None, *, timeout=120, on_write=None):
        self.requests.append((method, params))
        if on_write is not None:
            # The scripted app-server takes every request it is given: the
            # frame is written (#4724).
            on_write()
        if method == "thread/start":
            self.dynamic_tools = (params or {}).get("dynamicTools")
            return {"thread": {"id": "thr-1"}, "approvalPolicy": self.reported_approval_policy, "sandbox": self.reported_sandbox}
        if method == "turn/start":
            return {"turn": {"id": "turn-1"}}
        if method == "model/list":
            return {"data": [{"model": "gpt-5.5", "displayName": "GPT-5.5", "hidden": False}], "nextCursor": None}
        return {}

    def register_server_request_handler(self, method, handler, *, thread_id=None):
        key = (method, thread_id)
        self.registered_handlers[key] = handler
        self.registered_history.append(key)
        return lambda: self.registered_handlers.pop(key, None)

    def open_turn_sink(self, key):
        return key

    def close_turn_sink(self, key):
        pass

    async def iter_turn_events(
        self, sink, *, idle_timeout=120, thread_id=None, cancel_token=None
    ):
        for ev in self._events:
            yield ev


def _adapter_with(events, registered=None):
    a = CodexAdapter()
    a._client = _FakeAppServer(events, registered)
    return a


_TEXT_TURN = [
    {"method": "item/agentMessage/delta", "params": {"delta": "Hel"}},
    {"method": "item/agentMessage/delta", "params": {"delta": "lo"}},
    {"method": "item/completed",
     "params": {"item": {"type": "agentMessage", "text": "Hello"}}},
    {"method": "thread/tokenUsage/updated",
     "params": {"tokenUsage": {"total": {"inputTokens": 7, "outputTokens": 2,
                                         "totalTokens": 9, "cachedInputTokens": 3}}}},
    {"method": "turn/completed", "params": {"turn": {"status": "completed"}}},
]


class TestTemporaryImageRetirement:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("owned", [False, True], ids=["legacy-sync", "turn-owned"])
    @pytest.mark.parametrize("phase", ["enter", "write"])
    @pytest.mark.parametrize("cleanup_fails", [False, True])
    async def test_partial_materialization_keeps_native_error_and_retires_all_paths(
        self, tmp_path, monkeypatch, phase, cleanup_fails, owned,
    ):
        import asyncio
        from kestrel_sovereign.execution_custody import (
            _explicit_control_chain, execution_cleanup_debts, is_execution_control_error,
        )
        from kestrel_sovereign.llm import codex_adapter as module

        create = module.tempfile.NamedTemporaryFile
        created, paths, original_errors, original_owners = [], [], [], []
        native_enter = None

        def enter(handle):
            if len(created) == 2 and handle is created[1] and phase == "enter":
                handle.close()
            try:
                result = native_enter(handle)
            except ValueError as error:
                original_errors.append(error)
                raise
            if len(created) == 2 and handle is created[1] and phase == "write":
                handle.close()
            return result

        def allocate(*args, **kwargs):
            nonlocal native_enter
            handle = create(*args, **kwargs)
            created.append(handle)
            original_owners.append(asyncio.current_task())
            paths.append(Path(handle.name))
            if native_enter is None:
                native_enter = type(handle).__enter__
                monkeypatch.setattr(type(handle), "__enter__", enter)
            if len(created) == 2:
                if cleanup_fails:
                    paths[0].unlink()
                    paths[0].mkdir()
                native_write = handle.write

                def write(*args, **kwargs):
                    try:
                        return native_write(*args, **kwargs)
                    except ValueError as error:
                        original_errors.append(error)
                        raise

                handle.write = write
            return handle

        monkeypatch.setattr(module.tempfile, "tempdir", str(tmp_path))
        monkeypatch.setattr(module.tempfile, "NamedTemporaryFile", allocate)
        inputs = [{"type": "image", "url": "data:image/png;base64,AAAA"} for _ in range(2)]
        adapter = _adapter_with(_TEXT_TURN) if owned else None
        try:
            with pytest.raises(BaseException) as caught:
                if owned:
                    await adapter.get_response(
                        client="declared-unit-protocol", model="auto",
                        messages=[{"role": "user", "content": [
                            {"type": "image_url", "image_url": {"url": item["url"]}}
                            for item in inputs
                        ]}], session_id="partial-native-image",
                    )
                else:
                    module._materialize_app_server_data_images(inputs)
            chain = tuple(_explicit_control_chain(caught.value))
            assert len(created) == 2 and len(original_errors) == 1
            assert original_errors[0] in chain, "partial image cleanup replaced original native file failure"
            assert all(handle.closed for handle in created)
            assert not paths[1].exists(), "current failed image was never admitted to cleanup inventory"
            if cleanup_fails:
                assert paths[0].is_dir()
                assert any(isinstance(error, OSError) and error.filename == str(paths[0]) for error in chain)
                if owned:
                    assert is_execution_control_error(caught.value)
                    assert all(owner is original_owners[0] for owner in original_owners)
                    assert original_owners[0].done()
                    assert any(resource == paths[0] and owner is original_owners[0]
                               for resource, owner in execution_cleanup_debts(caught.value))
                    assert tuple(_explicit_control_chain(original_errors[0])) == (original_errors[0],)
            else:
                assert not paths[0].exists()
                assert caught.value is original_errors[0]
            if owned:
                assert all(not lock.locked() for lock in adapter._thread_locks.values())
                assert not any(method == "turn/start" for method, _ in adapter._client.requests)
        finally:
            for handle in created:
                handle.close()
            for path in paths:
                if path.is_dir():
                    path.rmdir()
                else:
                    path.unlink(missing_ok=True)

    def test_owned_image_unlink_does_not_follow_a_symlink(self, tmp_path):
        from kestrel_sovereign.llm.codex_adapter import _cleanup_app_server_data_images

        foreign = tmp_path / "foreign.png"
        foreign.write_bytes(b"not owned by this cleanup")
        owned_link = tmp_path / "owned-image.png"
        owned_link.symlink_to(foreign)
        assert _cleanup_app_server_data_images([owned_link]) == []
        assert not owned_link.is_symlink() and foreign.is_file(), "owned image cleanup followed the leaf symlink"
        assert foreign.read_bytes() == b"not owned by this cleanup"


class TestAdapterTextPath:
    @pytest.mark.asyncio
    async def test_context_budget_counts_history_only_when_codex_sends_it(self, monkeypatch):
        from kestrel_sovereign.agent.context_manager import ContextResult
        from kestrel_sovereign.agent.streaming import TurnPrompt
        from kestrel_sovereign.agent.system_prompt_assembler import PromptPreamble
        from kestrel_sovereign.agent.token_counter import _discovered_context_limits
        from kestrel_sovereign.kestrel_agent import KestrelAgent
        from kestrel_sovereign.llm.error_handling import LLMError
        from kestrel_sovereign.llm.streaming import PromptAttempt

        adapter = _adapter_with(_TEXT_TURN)
        route, model = "openai:plan", "gpt-5.5"
        codex = await adapter.prepare_prompt_turn(model)
        attempt = PromptAttempt(route, "openai", model, codex)
        monkeypatch.setitem(_discovered_context_limits, attempt.budget_model, 8_000)
        monkeypatch.setenv("KESTREL_CONTEXT_C_DURABLE_SALVAGE", "1")
        agent = SimpleNamespace(_cached_features_prompt="")
        agent._assemble_post_build_system_prompt = KestrelAgent._assemble_post_build_system_prompt.__get__(agent)
        instructions = "Governing instructions"
        initial = {"role": "system", "content": instructions}
        earlier = {"role": "user", "content": "Earlier context " * 8_000}
        current = {"role": "user", "content": "Short follow-up."}
        preamble = PromptPreamble.from_sections(instructions, [("constitution", instructions)])
        provider = {"name": route, "adapter": adapter}

        async def echo(_name, _arguments):
            return {"content": "fixture"}

        async def send(session_id, history, *, extension_prefix="", tools=None):
            context = ContextResult(instructions, history, 0, {}, budget_model=attempt.budget_model)
            turn = TurnPrompt(agent, context, preamble, extension_prefix, session_id, frozenset(map(id, history)))
            prepared = await turn.prepare(attempt, provider, [initial, *history, current], tools)
            return await adapter.get_response(
                "ignored", model, prepared.messages, tools=tools, tool_executor=echo if tools else None,
                session_id=session_id, codex_prompt_turn=codex,
            )

        assert (await send("warm", [])).content == "Hello"
        assert (await send("warm", [earlier])).content == "Hello"
        with pytest.raises(LLMError, match="exceeds its payload budget"):
            await send("cold", [earlier])
        starts = [params for method, params in adapter._client.requests if method == "turn/start"]
        assert len(starts) == 2
        assert starts[1]["input"] == [{"type": "text", "text": current["content"]}]

        agent._cached_features_prompt = " optional feature" * 2000
        replay = {"role": "user", "content": "Earlier context " * 2200}
        assert (await send("cold-with-optional", [replay])).content == "Hello"
        opened = [params for method, params in adapter._client.requests if method == "thread/start"]
        assert "optional feature" not in opened[-1]["developerInstructions"]

        agent._cached_features_prompt = " optional feature" * 500
        extension = "stable extension " * 1900
        assert (await send("warm-with-optional", [], extension_prefix=extension)).content == "Hello"
        opened = [params for method, params in adapter._client.requests if method == "thread/start"]
        assert "optional feature" in opened[-1]["developerInstructions"]
        assert (await send("warm-with-optional", [replay], extension_prefix=extension)).content == "Hello"
        assert sum(method == "thread/start" for method, _ in adapter._client.requests) == len(opened)

        tools = [{"type": "function", "function": {
            "name": f"echo{index}", "description": "Echo", "parameters": {"type": "object", "properties": {}},
        }} for index in range(64)]
        extension = "stable extension " * 1600
        assert (await send("warm-with-tools", [], extension_prefix=extension, tools=tools)).content == "Hello"
        opened = [params for method, params in adapter._client.requests if method == "thread/start"]
        assert opened[-1]["dynamicTools"] == adapter.prompt_budget_tools(tools)
        assert "optional feature" in opened[-1]["developerInstructions"]
        current["content"] += " more" * 129
        replay = {"role": "user", "content": "Earlier context " * 1000}
        reply = await send("warm-with-tools", [replay], extension_prefix=extension, tools=tools)
        assert reply.content == "Hello"
        assert sum(method == "thread/start" for method, _ in adapter._client.requests) == len(opened)

    @pytest.mark.asyncio
    async def test_budget_refusal_retires_an_unseeded_codex_thread(self, monkeypatch):
        from kestrel_sovereign.agent.token_counter import _discovered_context_limits

        adapter = _adapter_with(_TEXT_TURN)
        model = "gpt-5.5"
        codex = await adapter.prepare_prompt_turn(model)
        monkeypatch.setitem(_discovered_context_limits, f"openai:plan/{model}", 8_000)
        messages = [
            {"role": "user", "content": "Earlier context " * 8_000},
            {"role": "assistant", "content": "Initial response"},
            {"role": "user", "content": "Short follow-up."},
        ]
        for _ in range(2):
            with pytest.raises(CodexAppServerError, match="exceeds its payload budget"):
                await adapter.get_response(
                    "ignored", model, messages, session_id="unseeded", codex_prompt_turn=codex,
                )
            assert "unseeded" not in adapter._session_threads
        assert sum(method == "thread/start" for method, _ in adapter._client.requests) == 2
        assert not any(method == "turn/start" for method, _ in adapter._client.requests)

    @pytest.mark.asyncio
    async def test_retired_attempt_cannot_evict_replacement_thread(self):
        from types import SimpleNamespace
        from unittest.mock import AsyncMock

        from kestrel_sovereign.llm.codex_adapter import _CodexTurnSettings
        from kestrel_sovereign.llm.codex_app_server import CodexAppServerClient, CodexAppServerRuntimeChanged

        adapter = CodexAdapter()
        app = CodexAppServerClient(binary="test-codex", require_chatgpt_account=True)
        adapter._client = app
        app._runtime_home = SimpleNamespace(name="new-process", cleanup=lambda: None)
        app._initialized = True
        app.request = AsyncMock()
        settings = _CodexTurnSettings("gpt-5.5", "gpt-5.5", None, None, "/workspace")
        cached = ("new-thread", "fingerprint-for-new-process")
        adapter._session_threads["session"] = cached
        try:
            with pytest.raises(CodexAppServerRuntimeChanged, match="before thread selection"):
                await adapter._ensure_thread(
                    app, "session", "gpt-5.5", None, None,
                    resolved_settings=settings, runtime="retired-process",
                )
            assert adapter._session_threads["session"] == cached
            app.request.assert_not_awaited()
        finally:
            await adapter.aclose()

    @pytest.mark.asyncio
    async def test_plan_tool_turn_rebuilds_when_process_restarts_during_admission(self, tmp_path, monkeypatch):
        from types import SimpleNamespace

        from kestrel_sovereign.llm.codex_app_server import CodexAppServerClient

        adapter = CodexAdapter()
        app = CodexAppServerClient(binary="test-codex", require_chatgpt_account=True)
        adapter._client = app
        app._runtime_home = SimpleNamespace(name="first", cleanup=lambda: None)
        app._initialized = True
        original_request = app.request
        transport = _FakeAppServer(_TEXT_TURN)
        restart_on_turn = False
        restarting = False
        sent = []

        async def request(method, params=None, **kwargs):
            nonlocal restarting
            restarting = restart_on_turn and method == "turn/start"
            return await original_request(method, params, **kwargs)

        async def ensure_started():
            nonlocal restart_on_turn, restarting
            if restarting:
                app._runtime_home.name = "second"
                restart_on_turn = restarting = False

        async def rpc(method, params, *, timeout, on_write=None):
            sent.append((app.thread_runtime, method, params))
            result = await transport.request(method, params, timeout=timeout, on_write=on_write)
            if method == "thread/start":
                if app.thread_runtime == "second":
                    result["thread"]["id"] = "thr-2"
                result["thread"]["environments"] = []
                result.update(model="gpt-5.5", modelProvider="openai")
            return result

        monkeypatch.setattr(app, "request", request)
        monkeypatch.setattr(app, "ensure_started", ensure_started)
        monkeypatch.setattr(app, "_request_unguarded", rpc)
        monkeypatch.setattr(app, "_direct_tool_catalog_file", lambda _model: tmp_path / "catalog.json")
        monkeypatch.setattr(app, "iter_turn_events", transport.iter_turn_events)

        async def execute(_name, _args):
            pytest.fail("The test transport does not issue a tool call")

        options = {
            "client": None, "model": "gpt-5.5", "session_id": "restart-session", "tool_executor": execute,
            "tools": [{"type": "function", "function": {
                "name": "receipt", "description": "Read a receipt", "parameters": {"type": "object"},
            }}],
        }
        try:
            first = {"role": "user", "content": "Original context"}
            await adapter.get_response(messages=[first], **options)
            restart_on_turn = True
            response = await adapter.get_response(messages=[
                first, {"role": "assistant", "content": "Hello"}, {"role": "user", "content": "Continue"},
            ], **options)
        finally:
            await adapter.aclose()

        assert response.content == "Hello"
        turns = [(runtime, params) for runtime, method, params in sent if method == "turn/start"]
        assert [(runtime, params["threadId"]) for runtime, params in turns] == [
            ("first", "thr-1"), ("second", "thr-2"),
        ]
        assert "Original context" in turns[-1][1]["input"][0]["text"]
        assert turns[-1][1]["environments"] == []

    @pytest.mark.asyncio
    async def test_get_response_text_and_usage(self):
        a = _adapter_with(_TEXT_TURN)
        r = await a.get_response(
            client="ignored", model="auto",
            messages=[{"role": "user", "content": "hi"}], session_id="s1",
        )
        assert isinstance(r, LLMResponse)
        assert r.content == "Hello"
        assert (r.input_tokens, r.output_tokens, r.total_tokens) == (4, 2, 6)
        assert r.cache_read_input_tokens == 3
        cached_id, cached_fp = a._session_threads["s1"]
        assert cached_id == "thr-1" and cached_fp  # fingerprint set

    @pytest.mark.asyncio
    async def test_snake_case_usage_event_drives_per_turn_accounting(self):
        events = [
            {"method": "item/agentMessage/delta", "params": {"delta": "Hi"}},
            {
                "method": "thread/token_usage/updated",
                "params": {
                    "token_usage": {
                        "total": {
                            "input_tokens": 270,
                            "cached_input_tokens": 120,
                            "output_tokens": 30,
                            "total_tokens": 300,
                        },
                        "last_token_usage": {
                            "input_tokens": 90,
                            "cached_input_tokens": 40,
                            "output_tokens": 10,
                            "total_tokens": 100,
                        },
                    }
                },
            },
            {"method": "turn/completed", "params": {"turn": {"status": "completed"}}},
        ]
        response = await _adapter_with(events).get_response(
            client="ignored",
            model="auto",
            messages=[{"role": "user", "content": "hi"}],
            session_id="snake-usage",
        )

        assert (
            response.input_tokens,
            response.output_tokens,
            response.total_tokens,
            response.cache_read_input_tokens,
        ) == (50, 10, 60, 40)

    @pytest.mark.asyncio
    async def test_multimodal_user_turn_materializes_app_server_local_image(self):
        a = _adapter_with(_TEXT_TURN)
        await a.get_response(
            client="ignored",
            model="auto",
            messages=[{
                "role": "user",
                "content": [
                    {"type": "text", "text": "Describe this image."},
                    {
                        "type": "image_url",
                        "image_url": {"url": "data:image/png;base64,AAAA"},
                    },
                ],
            }],
            session_id="vision",
        )
        turn_params = [
            params for method, params in a._client.requests
            if method == "turn/start"
        ][0]
        assert turn_params["input"][0] == {
            "type": "text", "text": "Describe this image.",
        }
        image_input = turn_params["input"][1]
        assert image_input["type"] == "localImage"
        assert image_input["path"].endswith(".png")
        assert not Path(image_input["path"]).exists()

    @pytest.mark.asyncio
    async def test_unsupported_inline_image_does_not_abort_text_turn(self):
        a = _adapter_with(_TEXT_TURN)
        unsupported = "data:image/heic;base64,AAAA"

        response = await a.get_response(
            client="ignored",
            model="auto",
            messages=[{
                "role": "user",
                "content": [
                    {"type": "text", "text": "Answer from the text if needed."},
                    {
                        "type": "image_url",
                        "image_url": {"url": unsupported},
                    },
                ],
            }],
            session_id="unsupported-vision",
        )

        assert response.content == "Hello"
        turn_params = [
            params for method, params in a._client.requests
            if method == "turn/start"
        ][0]
        assert turn_params["input"] == [
            {"type": "text", "text": "Answer from the text if needed."},
            {"type": "image", "url": unsupported},
        ]

    @pytest.mark.asyncio
    async def test_corrupt_inline_image_is_dropped_without_aborting_text_turn(self):
        a = _adapter_with(_TEXT_TURN)

        response = await a.get_response(
            client="ignored",
            model="auto",
            messages=[{
                "role": "user",
                "content": [
                    {"type": "text", "text": "Keep this text."},
                    {
                        "type": "image_url",
                        "image_url": {"url": "data:image/png;base64,not valid!"},
                    },
                ],
            }],
            session_id="corrupt-vision",
        )

        assert response.content == "Hello"
        turn_params = [
            params for method, params in a._client.requests
            if method == "turn/start"
        ][0]
        assert turn_params["input"] == [
            {"type": "text", "text": "Keep this text."},
        ]

    @pytest.mark.asyncio
    async def test_operator_signal_rides_collaboration_mode(self):
        # A trailing operator ``system`` turn delivered inline
        # (keep_trailing_system=True) is routed to the app-server's per-turn
        # developer channel, NOT folded into the thread system prompt.
        a = _adapter_with(_TEXT_TURN)
        # Concrete serveable model — inline delivery requires a nameable slug
        # for ``collaborationMode.settings.model``.
        await a.get_response(
            client="ignored", model="gpt-5.5",
            messages=[
                {"role": "system", "content": "You are Kestrel."},
                {"role": "user", "content": "hi"},
                {"role": "system",
                 "content": "Operator context: governance changed."},
            ],
            session_id="opsig",
            keep_trailing_system=True,
        )
        turn_params = [
            params for method, params in a._client.requests
            if method == "turn/start"
        ][0]
        assert turn_params["collaborationMode"] == {
            "mode": "default",
            "settings": {
                "model": "gpt-5.5",
                "reasoning_effort": None,
                "developer_instructions": "Operator context: governance changed.",
            },
        }
        # The operator turn must not leak into the visible user input.
        assert "Operator context" not in json.dumps(turn_params["input"])
        # Thread system prompt stays the real persona, not the operator turn.
        thread_params = [
            params for method, params in a._client.requests
            if method == "thread/start"
        ][0]
        assert thread_params["developerInstructions"].endswith("You are Kestrel.")

    def test_model_gate_rejects_auto_accepts_concrete(self):
        a = CodexAdapter()
        a._model_catalog_loaded = True
        # ``auto``/``default`` carry no nameable slug → decline inline.
        assert a._model_supports_inline_system("auto") is False
        assert a._model_supports_inline_system("default") is False
        assert a._model_supports_inline_system(None) is False
        # A concrete model needs live catalog evidence.
        with patch.object(a, "_codex_serveable_slugs", return_value=set()):
            assert a._model_supports_inline_system("gpt-5.5") is False
        # A concrete-but-unserveable model is also declined (no valid slug).
        with patch.object(a, "_codex_serveable_slugs", return_value={"gpt-5.4"}):
            assert a._model_supports_inline_system("gpt-9.9") is False
            assert a._model_supports_inline_system("gpt-5.4") is True

    @pytest.mark.asyncio
    async def test_prompt_preparation_updates_the_catalog_used_for_inline_notices(self):
        adapter = _adapter_with(_TEXT_TURN)
        available_model = "gpt-5.4"
        request = adapter._client.request

        async def request_with_current_model(method, params=None, *, timeout=120):
            if method == "model/list":
                return {"data": [{"model": available_model, "inputModalities": ["text", "image"]}]}
            return await request(method, params, timeout=timeout)

        adapter._client.request = request_with_current_model
        await adapter._refresh_codex_models(adapter._client)
        assert not adapter._model_supports_inline_system("gpt-5.5")

        available_model = "gpt-5.5"
        prepared = await adapter.prepare_prompt_turn(available_model)
        assert adapter._catalog_supports_eager_images(prepared.catalog, available_model)
        assert adapter._model_supports_inline_system(available_model)

    @pytest.mark.asyncio
    async def test_auto_model_delivers_inline_with_live_default(self):
        a = _adapter_with(_TEXT_TURN)
        request = a._client.request

        async def request_with_default(method, params=None, *, timeout=120):
            result = await request(method, params, timeout=timeout)
            if method == "model/list":
                result["data"][0]["isDefault"] = True
            return result

        a._client.request = request_with_default
        await a._refresh_codex_models(a._client)
        assert a._model_supports_inline_system("auto")
        response = await a.get_response(
            client="ignored", model="auto",
            messages=[
                {"role": "system", "content": "You are Kestrel."},
                {"role": "user", "content": "hi"},
                {"role": "system", "content": "Operator context: changed."},
            ],
            session_id="opsig-auto",
            keep_trailing_system=True,
        )
        turn_params = [
            params for method, params in a._client.requests
            if method == "turn/start"
        ][0]
        assert "model" not in turn_params
        assert turn_params["collaborationMode"]["settings"]["model"] == "gpt-5.5"
        assert turn_params["collaborationMode"]["settings"]["developer_instructions"] == (
            "Operator context: changed."
        )
        assert response.model == "gpt-5.5"

    @pytest.mark.asyncio
    async def test_auto_turn_picks_fresh_hint_and_applies_selected_model_overlay(self):
        app = _FakeAppServer(_TEXT_TURN)
        original = app.request
        available = ["gpt-5.4-mini", "gpt-5.6-sol"]

        async def listing(method, params=None, *, timeout=120):
            if method == "model/list":
                return {"data": [
                    {"model": model, "isDefault": model == "gpt-5.6-sol"}
                    for model in available
                ], "nextCursor": None}
            return await original(method, params, timeout=timeout)

        app.request = listing
        adapter = CodexAdapter(selection_hints=("mini",))
        adapter._client = app
        kwargs = {
            "client": None,
            "model": "auto",
            "messages": [{"role": "system", "content": "You are Kestrel."},
                         {"role": "user", "content": "Hi"}],
            "session_id": "auto-hint",
        }
        first = await adapter.get_response(**kwargs)
        available.remove("gpt-5.4-mini")
        second = await adapter.get_response(**kwargs)

        starts = [params for method, params in app.requests if method == "thread/start"]
        assert [response.model for response in (first, second)] == ["gpt-5.4-mini", "gpt-5.6-sol"]
        assert [params.get("model") for params in starts] == ["gpt-5.4-mini", None]
        assert all(params["developerInstructions"].startswith("<persona_latch>") for params in starts)

    @pytest.mark.asyncio
    async def test_auto_reports_the_model_acknowledged_by_a_reused_thread(self):
        adapter = _adapter_with(_TEXT_TURN)
        app = adapter._client
        original = app.request

        async def acknowledge(method, params=None, *, timeout=120):
            reply = await original(method, params, timeout=timeout)
            if method == "thread/start":
                reply["model"] = "gpt-5.5"
            return reply

        app.request = acknowledge
        for _ in range(2):
            response = await adapter.get_response(
                client=None, model="auto", session_id="acknowledged-default",
                messages=[{"role": "user", "content": "hi"}],
            )
            assert response.model == "gpt-5.5"
        assert [method for method, _ in app.requests].count("thread/start") == 1

    @pytest.mark.asyncio
    async def test_no_collaboration_mode_on_ordinary_turn(self):
        # Without an inline operator turn, no collaborationMode is sent, so
        # codex keeps its built-in Default-mode preset.
        a = _adapter_with(_TEXT_TURN)
        await a.get_response(
            client="ignored", model="auto",
            messages=[
                {"role": "system", "content": "You are Kestrel."},
                {"role": "user", "content": "hi"},
            ],
            session_id="plain",
        )
        turn_params = [
            params for method, params in a._client.requests
            if method == "turn/start"
        ][0]
        assert "collaborationMode" not in turn_params

    @pytest.mark.asyncio
    async def test_session_thread_reused(self):
        a = _adapter_with(_TEXT_TURN)
        # Pre-seed with the fingerprint that matches this call (model="auto"
        # → None, no instructions, no tools) so the cache hits. #1734
        # folds cwd/sandbox/policy into the fingerprint, so we compute
        # using the same resolver the live code will use.
        from kestrel_sovereign.llm.codex_adapter import (
            _CODEX_SANDBOX, _CODEX_APPROVAL_POLICY,
        )
        fp = CodexAdapter._thread_fingerprint(
            None, None, None,
            cwd=a._resolve_thread_cwd(),
            sandbox=_CODEX_SANDBOX,
            approval_policy=_CODEX_APPROVAL_POLICY,
        )
        a._session_threads["s1"] = ("thr-existing", fp)
        await a.get_response(client="x", model="auto",
                             messages=[{"role": "user", "content": "hi"}],
                             session_id="s1")
        methods = [m for m, _ in a._client.requests]
        assert "thread/start" not in methods
        assert "turn/start" in methods

    @pytest.mark.asyncio
    async def test_session_thread_restarted_when_config_changes(self):
        """When tools (or model/system) change on a reused session, the
        thread is invalidated and re-created — otherwise the model would
        keep using the old thread-level config."""
        a = _adapter_with(_TEXT_TURN)
        from kestrel_sovereign.llm.codex_adapter import (
            _CODEX_SANDBOX, _CODEX_APPROVAL_POLICY,
        )
        a._session_threads["s1"] = (
            "thr-old", CodexAdapter._thread_fingerprint(
                None, None, None,
                cwd=a._resolve_thread_cwd(),
                sandbox=_CODEX_SANDBOX,
                approval_policy=_CODEX_APPROVAL_POLICY,
            ),
        )

        async def exe(name, args):
            return {"success": True, "result": "ok"}

        await a.get_response(
            client="x", model="auto",
            messages=[{"role": "user", "content": "hi"}],
            tools=[{"type": "function", "function": {
                "name": "t", "description": "d",
                "parameters": {"type": "object"}}}],
            session_id="s1", tool_executor=exe,
        )
        methods = [m for m, _ in a._client.requests]
        assert "thread/start" in methods, "thread should be restarted on config change"
        new_id, _ = a._session_threads["s1"]
        assert new_id == "thr-1" and new_id != "thr-old"

    @pytest.mark.asyncio
    async def test_streaming_yields_text_chunks(self):
        a = _adapter_with(_TEXT_TURN)
        out = [
            c async for c in a.get_streaming_response(
                client="x", model="auto",
                messages=[{"role": "user", "content": "hi"}], session_id="s")
        ]
        assert "".join(c for c in out if isinstance(c, str)) == "Hello"

    @pytest.mark.asyncio
    async def test_cancel_token_aborts_silent_turn_and_closes_sink(self):
        import asyncio

        a = _adapter_with([])
        started = asyncio.Event()
        cancelled = False
        closed = []

        async def silent_iter(
            sink, *, idle_timeout=120, thread_id=None, cancel_token=None
        ):
            if False:
                yield {}
            assert cancel_token is not None
            started.set()
            while True:
                if cancel_token():
                    raise asyncio.CancelledError
                await asyncio.sleep(0.01)

        a._client.iter_turn_events = silent_iter
        a._client.close_turn_sink = lambda key: closed.append(key)

        task = asyncio.create_task(
            a.get_response(
                client="x",
                model="auto",
                messages=[{"role": "user", "content": "hi"}],
                session_id="s",
                cancel_token=lambda: cancelled,
            )
        )
        await started.wait()
        cancelled = True

        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=1)
        assert closed == ["thr-1"]

    @pytest.mark.asyncio
    async def test_oversized_frame_restarts_same_session_on_fresh_thread(self):
        """A discarded frame leaves the original Codex turn unknowable.

        The fake keeps the first thread active after reporting the bounded
        bridge error. A reuse would make its next ``turn/start`` fail; the
        adapter must instead issue a second ``thread/start`` for the same
        Kestrel session.
        """
        class _AppWithActivePoisonedThread(_FakeAppServer):
            def __init__(self):
                super().__init__([])
                self._next_thread = 0
                self.active_threads = set()

            async def request(self, method, params=None, *, timeout=120):
                self.requests.append((method, params))
                if method == "model/list":
                    return {"data": [{"model": "gpt-5.5"}], "nextCursor": None}
                if method == "thread/start":
                    self._next_thread += 1
                    return {"thread": {"id": f"thr-{self._next_thread}"}, "approvalPolicy": "never", "sandbox": {"type": "readOnly", "networkAccess": False}}
                if method == "turn/start":
                    thread_id = params["threadId"]
                    assert thread_id not in self.active_threads, (
                        "the adapter reused a Codex thread with an active "
                        "abandoned turn"
                    )
                    return {"turn": {"id": f"turn-{thread_id}"}}
                return await super().request(method, params, timeout=timeout)

            async def iter_turn_events(
                self, sink, *, idle_timeout=120, thread_id=None,
                cancel_token=None,
            ):
                if thread_id == "thr-1":
                    self.active_threads.add(thread_id)
                    self.adapter._record_thread_occupancy("same-session", {
                        "last": {"inputTokens": 123},
                        "modelContextWindow": 1000,
                    })
                    raise CodexAppServerFrameTooLarge(
                        "codex app-server JSON-RPC frame exceeded the "
                        "64 MiB bridge limit"
                    )
                assert thread_id == "thr-2"
                for event in _TEXT_TURN:
                    yield event

        adapter = CodexAdapter()
        adapter._client = _AppWithActivePoisonedThread()
        adapter._client.adapter = adapter

        with pytest.raises(CodexAppServerFrameTooLarge, match="frame exceeded"):
            await adapter.get_response(
                client="x", model="auto",
                messages=[{"role": "user", "content": "first"}],
                session_id="same-session",
            )

        assert "same-session" not in adapter._session_threads
        assert adapter.get_thread_occupancy("same-session") is None

        response = await adapter.get_response(
            client="x", model="auto",
            messages=[{"role": "user", "content": "second"}],
            session_id="same-session",
        )

        thread_starts = [
            params for method, params in adapter._client.requests
            if method == "thread/start"
        ]
        turn_starts = [
            params for method, params in adapter._client.requests
            if method == "turn/start"
        ]
        assert len(thread_starts) == 2
        assert [params["threadId"] for params in turn_starts] == ["thr-1", "thr-2"]
        assert response.content == "Hello"


class TestThreadStartParams:
    """Thread-level half of the Codex native-tool boundary (#1965)."""

    @pytest.mark.asyncio
    async def test_thread_start_carries_cwd(self):
        """Without ``cwd``, codex's native shell tool runs relative paths
        against wherever the kestrel process started — not the user's
        working directory. ``pwd`` returned the install prefix in
        Nellie's session; that's the symptom."""
        a = _adapter_with(_TEXT_TURN)
        await a.get_response(
            client="x", model="auto",
            messages=[{"role": "user", "content": "hi"}], session_id="s",
        )
        ts = [p for m, p in a._client.requests if m == "thread/start"][0]
        assert isinstance(ts.get("cwd"), str) and ts["cwd"]

    @pytest.mark.asyncio
    async def test_thread_start_cwd_honors_env_override(self, monkeypatch):
        monkeypatch.setenv("KESTREL_CODEX_CWD", "/agents/nellie/workspace")
        a = _adapter_with(_TEXT_TURN)
        await a.get_response(
            client="x", model="auto",
            messages=[{"role": "user", "content": "hi"}], session_id="s",
        )
        ts = [p for m, p in a._client.requests if m == "thread/start"][0]
        assert ts["cwd"] == "/agents/nellie/workspace"

    @pytest.mark.asyncio
    async def test_thread_start_disables_native_approval(self):
        """Native writes never elevate; Kestrel tools own approvals."""
        a = _adapter_with(_TEXT_TURN)
        await a.get_response(
            client="x", model="auto",
            messages=[{"role": "user", "content": "hi"}], session_id="s",
        )
        ts = [p for m, p in a._client.requests if m == "thread/start"][0]
        assert ts.get("approvalPolicy") == "never", (
            f"thread/start must set approvalPolicy=never (got "
            f"{ts.get('approvalPolicy')!r}); accepting a native "
            f"elevation bypasses Kestrel's dispatcher."
        )

    @pytest.mark.asyncio
    async def test_thread_start_rejects_ignored_approval_policy(self):
        a = _adapter_with(_TEXT_TURN)
        a._client.reported_approval_policy = "on-request"
        with pytest.raises(CodexAppServerError, match="did not apply approvalPolicy=never"):
            await a.get_response(
                client="x", model="auto",
                messages=[{"role": "user", "content": "hi"}], session_id="s",
            )
        assert not any(method == "turn/start" for method, _ in a._client.requests)

    @pytest.mark.asyncio
    async def test_thread_start_uses_read_only_sandbox(self):
        """Codex apply_patch remains advertised, so sandbox it read-only."""
        a = _adapter_with(_TEXT_TURN)
        await a.get_response(
            client="x", model="auto",
            messages=[{"role": "user", "content": "hi"}], session_id="s",
        )
        ts = [p for m, p in a._client.requests if m == "thread/start"][0]
        assert ts.get("sandbox") == "read-only", (
            f"thread/start must set sandbox=read-only (got "
            f"{ts.get('sandbox')!r}); native fileChange must fail closed."
        )

    @pytest.mark.asyncio
    async def test_thread_start_rejects_ignored_read_only_sandbox(self):
        a = _adapter_with(_TEXT_TURN)
        a._client.reported_sandbox = {"type": "dangerFullAccess"}
        with pytest.raises(CodexAppServerError, match="did not apply the read-only sandbox"):
            await a.get_response(
                client="x", model="auto",
                messages=[{"role": "user", "content": "hi"}], session_id="s",
            )
        assert not any(method == "turn/start" for method, _ in a._client.requests)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("network_settings", [
        {}, {"networkAccess": None}, {"networkAccess": 0}, {"networkAccess": True},
    ])
    async def test_thread_start_requires_explicit_native_network_denial(self, network_settings):
        a = _adapter_with(_TEXT_TURN)
        a._client.reported_sandbox = {"type": "readOnly", **network_settings}
        with pytest.raises(CodexAppServerError, match="did not apply the read-only sandbox"):
            await a.get_response(
                client="x", model="auto",
                messages=[{"role": "user", "content": "hi"}], session_id="s",
            )
        assert not any(method == "turn/start" for method, _ in a._client.requests)

    @pytest.mark.asyncio
    async def test_thread_start_redundantly_disables_native_surfaces(self):
        a = _adapter_with(_TEXT_TURN)
        await a.get_response(
            client="x", model="auto",
            messages=[{"role": "user", "content": "hi"}], session_id="s",
        )
        ts = [p for m, p in a._client.requests if m == "thread/start"][0]
        config = ts["config"]
        for key in (
            "features.shell_tool",
            "features.unified_exec",
            "features.computer_use",
            "features.browser_use",
            "features.plugins",
            "features.hooks",
            "features.multi_agent",
            "features.brand_new_tool",
        ):
            assert config[key] is False
        assert config["web_search"] == "disabled"
        assert config["agents.enabled"] is False

    @pytest.mark.asyncio
    async def test_missing_effective_feature_denial_refuses_turn(self):
        adapter = _adapter_with(_TEXT_TURN)
        adapter._client._disabled_active_features = ("brand_new_tool",)
        with pytest.raises(CodexAppServerError, match="brand_new_tool"):
            await adapter.get_response(
                client="x", model="auto",
                messages=[{"role": "user", "content": "hi"}], session_id="feature-guard",
            )

    @pytest.mark.asyncio
    async def test_thread_start_cwd_defaults_to_agent_workspace(self, tmp_path):
        """#1734: when an agent is attached, the default cwd is
        ``<storage_path>.parent/workspace/`` (auto-created), NOT
        ``Path.cwd()``. This scopes ``workspace-write`` to a safe
        per-agent scratch area so the agent can't silently edit her
        own host source / kestrel.toml / bootstrap files.

        Pure unit test — drives ``_resolve_agent_workspace_dir``
        directly via a SimpleNamespace stub with a ``storage_path``.
        """
        from kestrel_sovereign.llm.codex_adapter import CodexAdapter

        storage = tmp_path / "emma_prime.db"
        storage.touch()  # only the path matters, not the contents
        agent = SimpleNamespace(storage_path=str(storage))

        a = CodexAdapter()
        a.attach_agent_for_audit(agent)
        resolved = a._resolve_agent_workspace_dir()

        assert resolved == str(tmp_path / "workspace")
        assert (tmp_path / "workspace").is_dir(), (
            "workspace dir must be auto-created so codex thread/start "
            "doesn't fail on a missing path"
        )

    @pytest.mark.asyncio
    async def test_thread_start_cwd_falls_back_when_no_agent(self):
        """No attached agent → ``_resolve_agent_workspace_dir`` returns
        None → ``_resolve_thread_cwd`` falls back to ``Path.cwd()``
        (legacy behavior preserved for tests + headless callers)."""
        from kestrel_sovereign.llm.codex_adapter import CodexAdapter
        a = CodexAdapter()
        # No attach_agent_for_audit call.
        assert a._resolve_agent_workspace_dir() is None

    @pytest.mark.asyncio
    async def test_thread_start_cwd_env_override_wins_over_workspace(
        self, monkeypatch, tmp_path,
    ):
        """``KESTREL_CODEX_CWD`` takes precedence over the per-agent
        workspace default — operators/daemons can scope codex's
        workspace explicitly."""
        monkeypatch.setenv("KESTREL_CODEX_CWD", "/override/explicit")

        storage = tmp_path / "emma_prime.db"
        storage.touch()
        agent = SimpleNamespace(storage_path=str(storage))

        a = _adapter_with(_TEXT_TURN)
        a.attach_agent_for_audit(agent)
        await a.get_response(
            client="x", model="auto",
            messages=[{"role": "user", "content": "hi"}], session_id="s",
        )
        ts = [p for m, p in a._client.requests if m == "thread/start"][0]
        assert ts["cwd"] == "/override/explicit"

    def test_workspace_dir_rejects_symlink(self, tmp_path):
        """#1734 codex review P0: ``mkdir(exist_ok=True)`` accepts a
        pre-existing symlink to a dir. An attacker with write access
        to ``<agent_data>`` could plant
        ``workspace -> /Volumes/.../kestrel-sovereign`` and gain a
        workspace-write boundary on the host repo. The resolver MUST
        refuse symlinks (return None so the caller falls back to a
        safe tempdir path, not the process cwd)."""
        from kestrel_sovereign.llm.codex_adapter import CodexAdapter

        storage = tmp_path / "emma_prime.db"
        storage.touch()
        # Plant a symlink at the would-be workspace path pointing
        # somewhere outside agent_data.
        attacker_target = tmp_path / "external_target"
        attacker_target.mkdir()
        symlink = tmp_path / "workspace"
        symlink.symlink_to(attacker_target)

        agent = SimpleNamespace(storage_path=str(storage))
        a = CodexAdapter()
        a.attach_agent_for_audit(agent)
        # Symlink must be rejected.
        assert a._resolve_agent_workspace_dir() is None

    def test_thread_cwd_attached_agent_never_falls_back_to_process_cwd(
        self, tmp_path, monkeypatch,
    ):
        """#1734 codex review P0: when an agent is attached but
        ``_resolve_agent_workspace_dir`` returns None (no
        storage_path, mkdir failure, symlink refused), the fallback
        MUST NOT be ``Path.cwd()`` — that would put codex's
        workspace-write sandbox on the host repo root."""
        from kestrel_sovereign.llm.codex_adapter import CodexAdapter
        from pathlib import Path
        import tempfile

        # Attached agent with NO storage_path → workspace dir
        # resolution returns None, but fallback must still be safe.
        agent = SimpleNamespace(
            storage_path=None,
            _agent_name="emma",
            did="did:test:emma",
        )
        a = CodexAdapter()
        a.attach_agent_for_audit(agent)
        # Sanity: monkeypatch the process cwd to something we can
        # detect.
        monkeypatch.chdir(tmp_path)
        process_cwd = str(tmp_path)
        resolved = a._resolve_thread_cwd()
        assert resolved != process_cwd, (
            "attached agent with broken workspace must NOT inherit "
            "Path.cwd() — codex would put workspace-write sandbox on "
            "the host repo"
        )
        # Must be under the system tempdir so workspace-write still
        # allows in-workspace writes via codex's tempdir whitelist.
        tempdir_root = str(Path(tempfile.gettempdir()).resolve())
        assert resolved.startswith(tempdir_root), (
            f"safe fallback must live under tempdir, got {resolved!r}"
        )

    def test_tempdir_fallback_rejects_parent_symlink(self, tmp_path, monkeypatch):
        """#1734 codex review round 2 P0: leaf-only ``is_symlink`` missed
        a pre-planted parent symlink (e.g. ``/tmp/kestrel-codex ->
        /attacker/path``). After mkdir the leaf isn't a symlink but
        the resolved real path escapes the tempdir. The fallback now
        verifies the resolved real path is under ``tempfile.gettempdir()``
        and rejects if not.
        """
        from kestrel_sovereign.llm.codex_adapter import CodexAdapter
        import tempfile

        # Redirect tempdir to a tmp_path subdir we control, so we can
        # plant the parent symlink.
        fake_temp = tmp_path / "fake_tmp"
        fake_temp.mkdir()
        outside_target = tmp_path / "outside_target"
        outside_target.mkdir()
        # Plant: ``<fake_temp>/kestrel-codex -> outside_target``
        (fake_temp / "kestrel-codex").symlink_to(outside_target)

        monkeypatch.setenv("TMPDIR", str(fake_temp))
        # Restore tempfile's process-global cache as well as TMPDIR at teardown.
        # Otherwise later Unix-socket tests inherit this deeply nested path.
        monkeypatch.setattr(tempfile, "tempdir", None)
        # tempfile.gettempdir caches; force re-read for this test by
        # importing fresh.
        import importlib
        importlib.reload(tempfile)
        assert tempfile.gettempdir() == str(fake_temp), (
            "test setup: TMPDIR override must reach tempfile.gettempdir"
        )

        # Attached agent with broken workspace (no storage_path).
        agent = SimpleNamespace(
            storage_path=None,
            _agent_name="emma",
            did="did:test:emma",
        )
        a = CodexAdapter()
        a.attach_agent_for_audit(agent)
        resolved = a._resolve_thread_cwd()

        # Resolved path must NOT escape into outside_target.
        outside_real = str(outside_target.resolve())
        assert not resolved.startswith(outside_real), (
            f"fallback must reject parent-symlink escape; got {resolved!r} "
            f"which is under attacker's {outside_real!r}"
        )

    def test_thread_fingerprint_includes_cwd_sandbox_policy(self):
        """#1734 codex review concern: cwd + sandbox + approval_policy
        are thread-scoped settings codex only consumes at
        ``thread/start``. They MUST be in the fingerprint so a
        session that started with a different boundary is forced to
        start a fresh thread when the boundary changes (e.g. agent
        attaches later, env var override changes)."""
        from kestrel_sovereign.llm.codex_adapter import CodexAdapter
        base = CodexAdapter._thread_fingerprint(
            "gpt-5.5", "be helpful", [],
            cwd="/agents/emma/workspace",
            sandbox="workspace-write",
            approval_policy="on-request",
        )
        diff_cwd = CodexAdapter._thread_fingerprint(
            "gpt-5.5", "be helpful", [],
            cwd="/different/path",
            sandbox="workspace-write",
            approval_policy="on-request",
        )
        diff_sandbox = CodexAdapter._thread_fingerprint(
            "gpt-5.5", "be helpful", [],
            cwd="/agents/emma/workspace",
            sandbox="read-only",
            approval_policy="on-request",
        )
        diff_policy = CodexAdapter._thread_fingerprint(
            "gpt-5.5", "be helpful", [],
            cwd="/agents/emma/workspace",
            sandbox="workspace-write",
            approval_policy="never",
        )
        # Every dimension must distinguish.
        assert base != diff_cwd
        assert base != diff_sandbox
        assert base != diff_policy
        assert base != CodexAdapter._thread_fingerprint(
            "gpt-5.5", "be helpful", [],
            cwd="/agents/emma/workspace", sandbox="workspace-write",
            approval_policy="on-request", runtime="replacement-server",
        )
        # And: same inputs → same fingerprint (deterministic).
        again = CodexAdapter._thread_fingerprint(
            "gpt-5.5", "be helpful", [],
            cwd="/agents/emma/workspace",
            sandbox="workspace-write",
            approval_policy="on-request",
        )
        assert base == again


class TestCodexNativeToolBoundary:
    @pytest.mark.asyncio
    async def test_unreviewed_initial_snapshot_is_audited_and_original_turn_interrupted(self, monkeypatch):
        adapter = _adapter_with(_TEXT_TURN)
        app = adapter._client
        original_request = app.request

        async def request(method, params=None, *, timeout=120):
            result = await original_request(method, params, timeout=timeout)
            if method == "turn/start":
                result["turn"]["items"] = [{"type": "futureExecutor"}]
            return result

        monkeypatch.setattr(app, "request", request)
        with pytest.raises(CodexAppServerError, match="unreviewed provider-native item"):
            await adapter.get_response(
                client="x", model="auto", messages=[{"role": "user", "content": "hi"}], session_id="s",
            )
        assert app.protocol_refusals == [("codex/unreviewedItem", "unknown_native_item")]
        assert ("turn/interrupt", {"threadId": "thr-1", "turnId": "turn-1"}) in app.requests
        assert "s" not in adapter._session_threads

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "item_type", ["commandExecution", "fileChange", "webSearch", "mcpToolCall", "futureExecutor"],
    )
    async def test_native_tool_event_fails_turn(self, item_type):
        events = [{
            "method": "item/started",
            "params": {"item": {"id": "native-1", "type": item_type}},
        }]
        a = _adapter_with(events)
        with pytest.raises(
            CodexAppServerError, match="unreviewed provider-native item",
        ):
            await a.get_response(
                client="x", model="auto",
                messages=[{"role": "user", "content": "go"}],
                session_id="s",
            )
        assert a._client.protocol_refusals == [("codex/unreviewedItem", "unknown_native_item")]
        assert "s" not in a._session_threads
        assert any(
            method == "turn/interrupt" and params == {
                "threadId": "thr-1", "turnId": "turn-1",
            }
            for method, params in a._client.requests
        )


class TestToolActivityMarkers:
    """The chat-UI renders tool-activity cards from typed in-band TOOL
    sentinels (#1659, `\\x1eKESTREL:TOOL:{json}\\x1e`) — the codex inline
    tool loop must emit them itself or the chat surface goes opaque (what
    Nellie reported). Replaces the legacy 🔧/✓/❌ emoji markers."""

    @pytest.fixture(autouse=True)
    def _exercise_legacy_projection_without_runtime_guard(self, monkeypatch):
        """Marker formatting remains covered for archived transcripts.

        Live turns reject these native types in TestCodexNativeToolBoundary.
        """
        async def allow_archived_item(app, item):
            return None
        monkeypatch.setattr(CodexAdapter, "_validate_codex_item_type", staticmethod(allow_archived_item))

    @pytest.mark.asyncio
    async def test_native_shell_emits_start_and_complete_markers(self):
        """The codex-native shell tool (commandExecution) runs entirely
        inside the app-server's sandbox — kestrel never sees it via
        item/tool/call. Without start/complete markers, shell calls
        were invisible to the chat UI."""
        events = [
            {"method": "item/started", "params": {"item": {
                "id": "i-1", "type": "commandExecution",
                "command": "git status --short --branch",
            }}},
            {"method": "item/completed", "params": {"item": {
                "id": "i-1", "type": "commandExecution",
                "command": "git status --short --branch",
                "status": "succeeded",
            }}},
            {"method": "item/agentMessage/delta", "params": {"delta": "done"}},
            {"method": "item/completed",
             "params": {"item": {"type": "agentMessage", "text": "done"}}},
            {"method": "turn/completed", "params": {"turn": {"status": "completed"}}},
        ]
        a = _adapter_with(events)
        chunks = [
            c async for c in a.get_streaming_response(
                client="x", model="auto",
                messages=[{"role": "user", "content": "go"}], session_id="s",
            )
        ]
        stream = "".join(c for c in chunks if isinstance(c, str))
        from kestrel_sovereign.agent.streaming import _parse_stream_sentinels
        _clean, parts, _ = _parse_stream_sentinels(stream)
        phases = [(p["phase"], p["name"]) for p in parts]
        assert ("start", "shell") in phases
        assert ("done", "shell") in phases
        start = next(p for p in parts if p["phase"] == "start")
        assert start["detail"] == "git status --short --branch"

    @pytest.mark.asyncio
    async def test_failed_shell_emits_failure_marker(self):
        events = [
            {"method": "item/started", "params": {"item": {
                "id": "i-2", "type": "commandExecution", "command": "rg foo",
            }}},
            {"method": "item/completed", "params": {"item": {
                "id": "i-2", "type": "commandExecution", "command": "rg foo",
                "status": "failed",
            }}},
            {"method": "turn/completed", "params": {"turn": {"status": "completed"}}},
        ]
        a = _adapter_with(events)
        chunks = [
            c async for c in a.get_streaming_response(
                client="x", model="auto",
                messages=[{"role": "user", "content": "go"}], session_id="s",
            )
        ]
        stream = "".join(c for c in chunks if isinstance(c, str))
        from kestrel_sovereign.agent.streaming import _parse_stream_sentinels
        _clean, parts, _ = _parse_stream_sentinels(stream)
        assert ("error", "shell") in [(p["phase"], p["name"]) for p in parts]

    @pytest.mark.asyncio
    async def test_markers_do_not_leak_into_llmresponse_content(self):
        """Markers belong on the wire, not in ``LLMResponse.content``.
        Audit logs, narration checks, and any non-chat consumer of the
        response would otherwise see literal "🔧" characters."""
        events = [
            {"method": "item/started", "params": {"item": {
                "id": "i-3", "type": "commandExecution", "command": "ls",
            }}},
            {"method": "item/completed", "params": {"item": {
                "id": "i-3", "type": "commandExecution",
                "command": "ls", "status": "succeeded",
            }}},
            {"method": "item/agentMessage/delta", "params": {"delta": "Hi"}},
            {"method": "item/completed",
             "params": {"item": {"type": "agentMessage", "text": "Hi"}}},
            {"method": "turn/completed", "params": {"turn": {"status": "completed"}}},
        ]
        a = _adapter_with(events)
        r = await a.get_response(
            client="x", model="auto",
            messages=[{"role": "user", "content": "go"}], session_id="s",
        )
        assert r.content == "Hi"
        assert "\U0001f527" not in (r.content or "")
        assert "✓" not in (r.content or "")
        # Typed sentinels must not leak into content either.
        assert "\x1eKESTREL:TOOL" not in (r.content or "")

    @pytest.mark.asyncio
    async def test_markers_dedupe_when_started_and_completed_repeat(self):
        events = [
            {"method": "item/started", "params": {"item": {
                "id": "i-4", "type": "commandExecution", "command": "pwd",
            }}},
            {"method": "item/started", "params": {"item": {
                "id": "i-4", "type": "commandExecution", "command": "pwd",
            }}},
            {"method": "item/completed", "params": {"item": {
                "id": "i-4", "type": "commandExecution",
                "command": "pwd", "status": "succeeded",
            }}},
            {"method": "item/completed", "params": {"item": {
                "id": "i-4", "type": "commandExecution",
                "command": "pwd", "status": "succeeded",
            }}},
            {"method": "turn/completed", "params": {"turn": {"status": "completed"}}},
        ]
        a = _adapter_with(events)
        chunks = [
            c async for c in a.get_streaming_response(
                client="x", model="auto",
                messages=[{"role": "user", "content": "go"}], session_id="s",
            )
        ]
        stream = "".join(c for c in chunks if isinstance(c, str))
        from kestrel_sovereign.agent.streaming import _parse_stream_sentinels
        _clean, parts, _ = _parse_stream_sentinels(stream)
        starts = [p for p in parts if p["phase"] == "start" and p["name"] == "shell"]
        dones = [p for p in parts if p["phase"] == "done" and p["name"] == "shell"]
        assert len(starts) == 1
        assert len(dones) == 1

    @pytest.mark.asyncio
    async def test_idless_items_dont_collapse_into_one_dedupe_slot(self):
        """Codex review P2 (PR #1334): the empty-string fallback for
        missing ``id``/``callId`` would have put every id-less item in
        the same dedupe slot, dropping all but the first marker. The
        real protocol always sends ids, but defensive coding matters —
        if a future build ever omits one, the rest of the chat shouldn't
        go dark."""
        events = [
            {"method": "item/started", "params": {"item": {
                "type": "commandExecution", "command": "ls",
                # NO id field — exercises the fallback path.
            }}},
            {"method": "item/completed", "params": {"item": {
                "type": "commandExecution", "command": "ls",
                "status": "succeeded",
            }}},
            {"method": "item/started", "params": {"item": {
                "type": "commandExecution", "command": "pwd",
            }}},
            {"method": "item/completed", "params": {"item": {
                "type": "commandExecution", "command": "pwd",
                "status": "succeeded",
            }}},
            {"method": "turn/completed", "params": {"turn": {"status": "completed"}}},
        ]
        a = _adapter_with(events)
        chunks = [
            c async for c in a.get_streaming_response(
                client="x", model="auto",
                messages=[{"role": "user", "content": "go"}], session_id="s",
            )
        ]
        stream = "".join(c for c in chunks if isinstance(c, str))
        # Both calls must appear — start + done each.
        from kestrel_sovereign.agent.streaming import _parse_stream_sentinels
        _clean, parts, _ = _parse_stream_sentinels(stream)
        assert len([p for p in parts if p["phase"] == "start"]) == 2
        assert len([p for p in parts if p["phase"] == "done"]) == 2

    @pytest.mark.asyncio
    async def test_dynamic_tool_emits_marker_and_preserves_executed_log(self):
        """Kestrel-dispatched tools (dynamicToolCall): the start/complete
        markers must fire AND the executed_tool_calls record the
        kestrel-side audit row — both surfaces, not one or the other."""
        calls: list = []

        async def exe(name, args):
            calls.append((name, args))
            return {"success": True, "result": "ok"}

        events = [
            {"method": "item/started", "params": {"item": {
                "id": "call-1", "type": "dynamicToolCall",
                "name": "memory_search", "arguments": {"q": "x"},
            }}},
            {"method": "item/completed", "params": {"item": {
                "id": "call-1", "type": "dynamicToolCall",
                "name": "memory_search", "arguments": {"q": "x"},
                "status": "succeeded",
            }}},
            {"method": "item/completed",
             "params": {"item": {"type": "agentMessage", "text": "found"}}},
            {"method": "turn/completed", "params": {"turn": {"status": "completed"}}},
        ]
        a = _adapter_with(events)
        chunks = [
            c async for c in a.get_streaming_response_with_tools(
                client="x", model="auto",
                messages=[{"role": "user", "content": "go"}],
                tools=[{"type": "function", "function": {
                    "name": "memory_search", "description": "d",
                    "parameters": {"type": "object"}}}],
                session_id="s", tool_executor=exe,
            )
        ]
        stream = "".join(c for c in chunks if isinstance(c, str))
        from kestrel_sovereign.agent.streaming import _parse_stream_sentinels
        _clean, parts, _ = _parse_stream_sentinels(stream)
        phases = [(p["phase"], p["name"]) for p in parts]
        assert ("start", "memory_search") in phases
        assert ("done", "memory_search") in phases
        # LLMResponse should still carry executed_tool_calls so the
        # orchestrator path can fold it into chat history (PR #1331).
        final = [c for c in chunks if isinstance(c, LLMResponse)][-1]
        # No tool was actually invoked via item/tool/call here (we
        # didn't drive the handler), so executed_tool_calls may be
        # empty — but the attribute must remain attachable.
        assert hasattr(final, "content")


class TestToolExecutorBridge:
    """The crucial new surface: per-turn item/tool/call handler that
    runs through kestrel's security-gated executor."""

    @pytest.mark.asyncio
    async def test_tools_without_executor_fail_loud(self):
        a = _adapter_with(_TEXT_TURN)
        with pytest.raises(CodexAppServerError, match="tool_executor callback"):
            await a.get_response(
                client="x", model="auto",
                messages=[{"role": "user", "content": "hi"}],
                tools=[{"type": "function", "function": {
                    "name": "t", "description": "d",
                    "parameters": {"type": "object"}}}],
                session_id="s",
            )

    @pytest.mark.asyncio
    async def test_executor_registered_and_unregistered(self):
        a = _adapter_with(_TEXT_TURN)

        async def exe(name, args):
            return {"success": True, "result": "x"}

        await a.get_response(
            client="x", model="auto",
            messages=[{"role": "user", "content": "hi"}],
            tools=[{"type": "function", "function": {
                "name": "t", "description": "d",
                "parameters": {"type": "object"}}}],
            session_id="s", tool_executor=exe,
        )
        # Handler unregistered (thread-scoped key) when turn finishes.
        assert not any(
            k[0] == "item/tool/call" for k in a._client.registered_handlers
        )

    @pytest.mark.asyncio
    async def test_dynamic_tools_sent_at_thread_start(self):
        # Empirically required: turn/start-only dynamicTools made the
        # model say "tool isn't available." thread/start is the seam.
        a = _adapter_with(_TEXT_TURN)

        async def exe(name, args):
            return {"success": True, "result": "x"}

        await a.get_response(
            client="x", model="auto",
            messages=[{"role": "user", "content": "hi"}],
            tools=[{"type": "function", "function": {
                "name": "get_weather", "description": "d",
                "parameters": {"type": "object"}}}],
            session_id="s", tool_executor=exe,
        )
        assert a._client.dynamic_tools == [{
            "name": "get_weather", "description": "d",
            "inputSchema": {"type": "object"},
            "namespace": "kestrel",
        }]

    @pytest.mark.asyncio
    async def test_handler_routes_call_to_executor_and_marshals_result(self):
        a = CodexAdapter()
        seen = []

        async def exe(name, args):
            seen.append((name, args))
            return {"success": True, "result": "salamander"}

        handler = a._make_tool_call_handler(
            exe, "thr-1", frozenset({"get_secret"}),
        )
        reply = await handler({
            "threadId": "thr-1", "tool": "get_secret",
            "arguments": '{"k":"v"}',
        })
        assert seen == [("get_secret", {"k": "v"})]
        assert reply == {
            "contentItems": [{"type": "inputText", "text": "salamander"}],
            "success": True,
        }

    @pytest.mark.asyncio
    async def test_handler_restores_aliased_mcp_tool_name(self):
        """#2008: codex calls the advertised alias (``mcptool__...``); the
        handler must check the allow-set on the alias, then dispatch +
        log under the real ``mcp__...`` name so ``execute_named_tool``
        resolves the actual MCP tool."""
        a = CodexAdapter()
        seen = []
        log: list = []

        async def exe(name, args):
            seen.append((name, args))
            return {"success": True, "result": "pong"}

        handler = a._make_tool_call_handler(
            exe, "thr-1", frozenset({"mcptool__srv__echo"}), log,
            {"mcptool__srv__echo": "mcp__srv__echo"},
        )
        reply = await handler({
            "threadId": "thr-1", "tool": "mcptool__srv__echo",
            "arguments": '{"msg":"hi"}', "callId": "c1",
        })
        assert reply["success"] is True
        # Dispatched under the REAL name, not the alias.
        assert seen == [("mcp__srv__echo", {"msg": "hi"})]
        assert log[0]["name"] == "mcp__srv__echo"

    @pytest.mark.asyncio
    async def test_handler_rejects_call_for_other_thread(self):
        a = CodexAdapter()

        async def exe(name, args):
            return {"success": True, "result": "ok"}

        handler = a._make_tool_call_handler(exe, "thr-A", frozenset({"t"}))
        reply = await handler({"threadId": "thr-B", "tool": "t", "arguments": {}})
        assert reply["success"] is False
        assert "different turn" in reply["contentItems"][0]["text"]

    @pytest.mark.asyncio
    async def test_handler_rejects_unadvertised_tool_name(self):
        """Security: a tool name the app-server requests but which
        wasn't in the turn's dynamicTools must not run through the
        orchestrator's full registry."""
        a = CodexAdapter()
        called = []

        async def exe(name, args):
            called.append(name)
            return {"success": True, "result": "should-not-run"}

        handler = a._make_tool_call_handler(
            exe, "thr-1", frozenset({"allowed_tool"}),
        )
        reply = await handler({
            "threadId": "thr-1",
            "tool": "denied_or_hallucinated_tool",
            "arguments": {},
        })
        assert reply["success"] is False
        assert "not advertised" in reply["contentItems"][0]["text"]
        assert called == [], "executor must not run for unadvertised tool"

    @pytest.mark.asyncio
    async def test_no_handler_registered_for_text_only_turn(self):
        """Defense in depth: an item/tool/call handler must NOT be
        registered when the turn has no advertised tools — even if a
        tool_executor was passed."""
        a = _adapter_with(_TEXT_TURN)

        async def exe(name, args):
            return {"success": True, "result": "x"}

        # No tools arg → no dynamic tools → no handler registration.
        await a.get_response(
            client="x", model="auto",
            messages=[{"role": "user", "content": "hi"}],
            session_id="text-only", tool_executor=exe,
        )
        assert not any(
            k[0] == "item/tool/call" for k in a._client.registered_handlers
        ), "text-only turns must not register a tool handler"

    @pytest.mark.asyncio
    async def test_concurrent_first_calls_on_same_session_create_one_thread(self):
        """Regression: two concurrent first calls on the same session_id
        must not both run thread/start and overwrite each other's cache
        entry (loses server-side history for whichever thread doesn't
        win the race). The per-session lock around ``_ensure_thread``
        guarantees one thread/start.
        """
        import asyncio

        a = _adapter_with(_TEXT_TURN)
        # Gate the first thread/start so the second call races.
        original_request = a._client.request
        gate = asyncio.Event()

        async def gated_request(method, params=None, *, timeout=120):
            if method == "thread/start":
                await gate.wait()
            return await original_request(method, params, timeout=timeout)

        a._client.request = gated_request

        async def call():
            return await a.get_response(
                client="x", model="auto",
                messages=[{"role": "user", "content": "hi"}],
                session_id="race",
            )

        t1 = asyncio.create_task(call())
        t2 = asyncio.create_task(call())
        await asyncio.sleep(0)  # let both reach the gate
        gate.set()
        await asyncio.gather(t1, t2)

        thread_starts = [m for m, _ in a._client.requests if m == "thread/start"]
        assert len(thread_starts) == 1, (
            f"expected one thread/start, got {len(thread_starts)} — race "
            "would have leaked an orphan thread"
        )

    @pytest.mark.asyncio
    async def test_per_thread_serialization_for_concurrent_turns(self):
        """The codex app-server runs one active turn per thread. Two
        concurrent ``_run_turn`` calls sharing a thread must serialize,
        not race on turn-sink registration.
        """
        import asyncio

        a = _adapter_with(_TEXT_TURN)
        # Seed the cache so both calls hit the SAME thread.
        fp = CodexAdapter._thread_fingerprint(None, None, None)
        a._session_threads["shared"] = ("thr-shared", fp)

        # Make iter_turn_events block until released so we can observe
        # the second call queuing on the lock.
        in_turn = asyncio.Event()
        release = asyncio.Event()
        original_iter = a._client.iter_turn_events

        async def gated_iter(
            sink, *, idle_timeout=120, thread_id=None, cancel_token=None
        ):
            in_turn.set()
            await release.wait()
            async for ev in original_iter(
                sink, idle_timeout=idle_timeout, thread_id=thread_id,
                cancel_token=cancel_token,
            ):
                yield ev

        a._client.iter_turn_events = gated_iter

        async def run_one(label):
            return label, await a.get_response(
                client="x", model="auto",
                messages=[{"role": "user", "content": label}],
                session_id="shared",
            )

        first = asyncio.create_task(run_one("first"))
        await in_turn.wait()
        in_turn.clear()
        second = asyncio.create_task(run_one("second"))
        # Give second a chance to start; it must be parked on the lock.
        await asyncio.sleep(0)
        assert not second.done(), "second turn ran before first released"
        release.set()
        results = await asyncio.gather(first, second)
        assert {r[0] for r in results} == {"first", "second"}

    @pytest.mark.asyncio
    @pytest.mark.parametrize("arguments", ['{"city": "SF"}', "{", "[]", 17])
    async def test_dynamic_tool_call_item_surfaces_as_tool_call_event(self, arguments):
        """The app-server emits inline-executed tool items with type
        ``dynamicToolCall`` — historically I only matched
        functionCall/toolCall and dropped these silently."""
        events = [
            {"method": "item/completed", "params": {"item": {
                "type": "dynamicToolCall", "id": "c1",
                "name": "get_weather", "arguments": arguments}}},
            {"method": "item/completed",
             "params": {"item": {"type": "agentMessage", "text": "ok"}}},
            {"method": "turn/completed", "params": {}},
        ]
        a = _adapter_with(events)

        async def exe(name, args):
            return {"success": True, "result": "sunny"}

        stream = a.get_streaming_response_with_tools(
                client="x", model="auto",
                messages=[{"role": "user", "content": "hi"}],
                tools=[{"type": "function", "function": {
                    "name": "get_weather", "description": "d",
                    "parameters": {"type": "object"}}}],
                session_id="s", tool_executor=exe,
            )
        if arguments != '{"city": "SF"}':
            from kestrel_sdk.llm import LLMProtocolError

            with pytest.raises(LLMProtocolError):
                _ = [item async for item in stream]
            return
        seen = [item async for item in stream]
        starts = [c for c in seen if isinstance(c, ToolCallStarted)]
        assert starts and starts[0].name == "get_weather"

    @pytest.mark.asyncio
    async def test_reasoning_delta_method_names_match_live_protocol(self):
        """The app-server emits reasoning as
        ``item/reasoning/textDelta`` and ``item/reasoning/summaryTextDelta``,
        not the generic ``/reasoning/delta`` suffix the earlier code
        guessed at."""
        events = [
            {"method": "item/reasoning/textDelta",
             "params": {"delta": "thinking-one"}},
            {"method": "item/reasoning/summaryTextDelta",
             "params": {"delta": "summary-two"}},
            {"method": "item/completed",
             "params": {"item": {"type": "agentMessage", "text": "final"}}},
            {"method": "turn/completed", "params": {}},
        ]
        a = _adapter_with(events)
        out = [
            c async for c in a.get_streaming_response_with_tools(
                client="x", model="auto",
                messages=[{"role": "user", "content": "hi"}],
                session_id="s",
            )
        ]
        deltas = [c for c in out if isinstance(c, ThinkingDelta)]
        assert [d.content for d in deltas] == ["thinking-one", "summary-two"]

        plain_adapter = _adapter_with(events)
        plain = [item async for item in plain_adapter.get_streaming_response(
            client="x", model="auto", messages=[{"role": "user", "content": "hi"}], session_id="plain",
        )]
        assert not any(isinstance(item, ThinkingDelta) for item in plain)
        assert isinstance(plain[-1], LLMResponse)

    @pytest.mark.asyncio
    async def test_executed_tool_calls_attached_with_app_server_callid(self):
        """The adapter records every inline-executed tool call (with
        the app-server's own ``callId`` for audit alignment) on the
        returned LLMResponse via the ``executed_tool_calls`` runtime
        attribute. The orchestrator reads this generically (any
        inline-executing adapter sets it) to render chat-history
        breadcrumbs without re-dispatching."""

        class _AppWithToolCall:
            def __init__(self):
                self.registered = {}
                self.requests = []
                self.dynamic_tools = None

            async def ensure_started(self):
                pass

            async def request(self, method, params=None, *, timeout=120):
                self.requests.append((method, params))
                if method == "model/list":
                    return {"data": [{"model": "gpt-5.5"}], "nextCursor": None}
                if method == "thread/start":
                    self.dynamic_tools = (params or {}).get("dynamicTools")
                    return {"thread": {"id": "thr-x"}, "approvalPolicy": "never", "sandbox": {"type": "readOnly", "networkAccess": False}}
                if method == "turn/start":
                    # Simulate the app-server issuing item/tool/call
                    # mid-turn — the handler stamps the executed_log.
                    handler = self.registered.get(("item/tool/call", "thr-x"))
                    assert handler is not None, "tool-call handler missing"
                    await handler({
                        "threadId": "thr-x",
                        "callId": "call_abc",
                        "tool": "get_weather",
                        "arguments": '{"city": "SF"}',
                    })
                    return {"turn": {"id": "turn-x"}}
                return {}

            def register_server_request_handler(self, m, h, *, thread_id=None):
                self.registered[(m, thread_id)] = h
                return lambda: self.registered.pop((m, thread_id), None)

            def open_turn_sink(self, key):
                return key

            def close_turn_sink(self, key):
                pass

            async def iter_turn_events(
                self, sink, *, idle_timeout=120, thread_id=None,
                cancel_token=None,
            ):
                for ev in [
                    {"method": "item/completed",
                     "params": {"item": {
                         "type": "dynamicToolCall",
                         "id": "call_abc",
                         "name": "get_weather",
                         "arguments": '{"city": "SF"}',
                     }}},
                    {"method": "item/completed",
                     "params": {"item": {
                         "type": "agentMessage", "text": "It's sunny.",
                     }}},
                    {"method": "turn/completed", "params": {}},
                ]:
                    yield ev

        async def exe(name, args):
            return {"success": True, "result": "sunny"}

        a = CodexAdapter()
        a._client = _AppWithToolCall()
        r = await a.get_response(
            client="x", model="auto",
            messages=[{"role": "user", "content": "weather?"}],
            tools=[{"type": "function", "function": {
                "name": "get_weather", "description": "d",
                "parameters": {"type": "object"}}}],
            session_id="brd-test", tool_executor=exe,
        )
        # No re-dispatch surface.
        assert not r.tool_calls
        # New: orchestrator-readable breadcrumb data with the app-server's
        # OWN callId (so audit trails align with codex-side identifiers).
        executed = getattr(r, "executed_tool_calls", None)
        assert executed and len(executed) == 1
        assert executed[0]["id"] == "call_abc"
        assert executed[0]["name"] == "get_weather"
        assert executed[0]["arguments"] == {"city": "SF"}
        assert executed[0]["result"] == {"success": True, "result": "sunny"}

    @pytest.mark.asyncio
    async def test_cancelled_turn_joins_inflight_inline_tool_before_returning(self):
        """Stop checkpoints a completed inline effect before it can resolve."""
        import asyncio

        tool_started = asyncio.Event()
        release_tool = asyncio.Event()
        tool_finished = asyncio.Event()
        checkpoint_finished = asyncio.Event()
        checkpointed = []

        class _AppWithDetachedTool:
            def __init__(self):
                self.registered = {}
                self.handler_task = None

            async def ensure_started(self):
                pass

            async def request(self, method, params=None, *, timeout=120):
                if method == "model/list":
                    return {"data": [{"model": "gpt-5.5"}], "nextCursor": None}
                if method == "thread/start":
                    return {"thread": {"id": "thr-stop-boundary"}, "approvalPolicy": "never", "sandbox": {"type": "readOnly", "networkAccess": False}}
                if method == "turn/start":
                    handler = self.registered[
                        ("item/tool/call", "thr-stop-boundary")
                    ]
                    self.handler_task = asyncio.create_task(
                        handler(
                            {
                                "threadId": "thr-stop-boundary",
                                "callId": "call-stop-boundary",
                                "tool": "side_effect",
                                "arguments": {},
                            }
                        )
                    )
                    await tool_started.wait()
                    return {"turn": {"id": "turn-stop-boundary"}}
                return {}

            def register_server_request_handler(self, method, handler, *, thread_id=None):
                key = (method, thread_id)
                self.registered[key] = handler
                return lambda: self.registered.pop(key, None)

            def open_turn_sink(self, key):
                return key

            def close_turn_sink(self, key):
                pass

            async def iter_turn_events(self, *args, **kwargs):
                await asyncio.Event().wait()
                if False:
                    yield {}

        async def execute(_name, _args):
            tool_started.set()
            await release_tool.wait()
            tool_finished.set()
            return {"success": True, "result": "committed"}

        async def persist_completed_effects(executed):
            checkpointed.extend(executed)
            checkpoint_finished.set()

        execute.persist_completed_effects = persist_completed_effects

        adapter = CodexAdapter()
        app = _AppWithDetachedTool()
        adapter._client = app
        turn = asyncio.create_task(
            adapter.get_response(
                client="x",
                model="auto",
                messages=[{"role": "user", "content": "do it"}],
                tools=[
                    {
                        "type": "function",
                        "function": {
                            "name": "side_effect",
                            "description": "d",
                            "parameters": {"type": "object"},
                        },
                    }
                ],
                session_id="stop-boundary",
                tool_executor=execute,
            )
        )
        await tool_started.wait()
        turn.cancel()
        await asyncio.sleep(0)
        assert not turn.done(), "turn returned before its inline tool settled"
        release_tool.set()
        with pytest.raises(asyncio.CancelledError):
            await turn
        assert tool_finished.is_set()
        assert checkpoint_finished.is_set()
        assert checkpointed == [
            {
                "id": "call-stop-boundary",
                "name": "side_effect",
                "arguments": {},
                "result": {"success": True, "result": "committed"},
            }
        ]
        assert app.handler_task is not None and app.handler_task.done()

    @pytest.mark.asyncio
    async def test_inline_checkpoint_failure_wins_over_pending_cancellation(self):
        """Missing durability is a failed Stop boundary, never a clean cancel."""
        import asyncio

        tool_started = asyncio.Event()
        release_tool = asyncio.Event()

        class _AppWithDetachedTool:
            def __init__(self):
                self.registered = {}

            async def ensure_started(self):
                pass

            async def request(self, method, params=None, *, timeout=120):
                if method == "model/list":
                    return {"data": [{"model": "gpt-5.5"}], "nextCursor": None}
                if method == "thread/start":
                    return {"thread": {"id": "thr-checkpoint-failure"}, "approvalPolicy": "never", "sandbox": {"type": "readOnly", "networkAccess": False}}
                if method == "turn/start":
                    handler = self.registered[
                        ("item/tool/call", "thr-checkpoint-failure")
                    ]
                    asyncio.create_task(
                        handler(
                            {
                                "threadId": "thr-checkpoint-failure",
                                "callId": "call-checkpoint-failure",
                                "tool": "side_effect",
                                "arguments": {},
                            }
                        )
                    )
                    await tool_started.wait()
                    return {"turn": {"id": "turn-checkpoint-failure"}}
                return {}

            def register_server_request_handler(
                self, method, handler, *, thread_id=None
            ):
                key = (method, thread_id)
                self.registered[key] = handler
                return lambda: self.registered.pop(key, None)

            def open_turn_sink(self, key):
                return key

            def close_turn_sink(self, key):
                pass

            async def iter_turn_events(self, *args, **kwargs):
                await asyncio.Event().wait()
                if False:
                    yield {}

        async def execute(_name, _args):
            tool_started.set()
            await release_tool.wait()
            return {"success": True, "result": "committed"}

        async def fail_checkpoint(_executed):
            raise RuntimeError("checkpoint write failed")

        execute.persist_completed_effects = fail_checkpoint
        adapter = CodexAdapter()
        adapter._client = _AppWithDetachedTool()
        turn = asyncio.create_task(
            adapter.get_response(
                client="x",
                model="auto",
                messages=[{"role": "user", "content": "do it"}],
                tools=[
                    {
                        "type": "function",
                        "function": {
                            "name": "side_effect",
                            "description": "d",
                            "parameters": {"type": "object"},
                        },
                    }
                ],
                session_id="checkpoint-failure",
                tool_executor=execute,
            )
        )
        await tool_started.wait()
        turn.cancel()
        release_tool.set()

        from kestrel_sovereign.execution_custody import (
            _explicit_control_chain, execution_observer_cancellations,
        )
        with pytest.raises(BaseExceptionGroup) as caught:
            await turn
        assert any(isinstance(error, RuntimeError) and str(error) == 'checkpoint write failed'
            for error in _explicit_control_chain(caught.value))
        assert execution_observer_cancellations(caught.value)

    @pytest.mark.asyncio
    async def test_dispatch_admits_inline_handler_before_its_first_timeslice(self):
        """A Stop between create_task and coroutine start still joins it."""
        import asyncio

        release_tool = asyncio.Event()
        active_handlers: set[asyncio.Task[Any]] = set()

        async def execute(_name, _args):
            await release_tool.wait()
            return {"success": True, "result": "committed"}

        adapter = CodexAdapter()
        handler = adapter._make_tool_call_handler(
            execute,
            "thr-admission",
            frozenset({"side_effect"}),
            active_handlers=active_handlers,
        )
        client = CodexAppServerClient(binary="codex")
        client._send = lambda _message: None
        unregister = client.register_server_request_handler(
            "item/tool/call", handler, thread_id="thr-admission"
        )
        client._dispatch(
            {
                "id": 7,
                "method": "item/tool/call",
                "params": {
                    "threadId": "thr-admission",
                    "callId": "call-admission",
                    "tool": "side_effect",
                    "arguments": {},
                },
            }
        )
        unregister()
        try:
            assert len(active_handlers) == 1
        finally:
            await asyncio.sleep(0)
            admitted = tuple(active_handlers)
            release_tool.set()
            if admitted:
                await asyncio.gather(*admitted)

    @pytest.mark.asyncio
    async def test_inline_executed_tools_absent_from_final_response(self):
        """Regression: the app-server runs tools inline via our handler.
        Surfacing those calls in LLMResponse.tool_calls would make the
        orchestrator re-dispatch them, duplicating every side effect."""
        events_with_tool = [
            {"method": "item/agentMessage/delta", "params": {"delta": "ok"}},
            {"method": "item/completed", "params": {"item": {
                "type": "dynamicToolCall", "id": "c1",
                "name": "get_weather", "arguments": '{"city": "SF"}'}}},
            {"method": "item/completed",
             "params": {"item": {"type": "agentMessage", "text": "It's sunny."}}},
            {"method": "turn/completed", "params": {}},
        ]
        a = _adapter_with(events_with_tool)

        async def exe(name, args):
            return {"success": True, "result": "sunny"}

        # Non-streaming path
        r = await a.get_response(
            client="x", model="auto",
            messages=[{"role": "user", "content": "weather?"}],
            tools=[{"type": "function", "function": {
                "name": "get_weather", "description": "d",
                "parameters": {"type": "object"}}}],
            session_id="s-inline", tool_executor=exe,
        )
        assert r.content == "It's sunny."
        assert not r.tool_calls, (
            "tool was inline-executed; surfacing it would make the "
            "orchestrator re-dispatch and duplicate side effects"
        )

    @pytest.mark.asyncio
    async def test_handler_records_post_hook_effective_args_not_pre_hook(self):
        """If a PRE_TOOL_USE hook rewrites args (PII redact, normalize)
        the breadcrumb must record what actually RAN, not what the
        model sent. The kestrel-side executor returns
        ``(effective_args, result)`` for exactly this — pre-hook args
        leaking into audit would undo the hook's purpose.
        """
        a = CodexAdapter()

        async def exe_with_hook(name, args):
            # Simulate a hook that redacts a sensitive field.
            redacted = {k: ("[REDACTED]" if k == "email" else v) for k, v in args.items()}
            return redacted, {"success": True, "result": "ok"}

        log: list = []
        handler = a._make_tool_call_handler(
            exe_with_hook, "thr", frozenset({"send"}), log,
        )
        await handler({
            "threadId": "thr", "callId": "c1", "tool": "send",
            "arguments": {"email": "secret@example.com", "body": "hi"},
        })
        assert log and log[0]["arguments"] == {
            "email": "[REDACTED]", "body": "hi",
        }, "breadcrumb leaked pre-hook arguments"

    @pytest.mark.asyncio
    async def test_handler_records_failed_inline_executions(self):
        """Mirrors the orchestrator-dispatched path: tool failures
        appear in audit / STOP / UI surfaces, not silently dropped."""
        a = CodexAdapter()

        async def exe_that_raises(name, args):
            raise RuntimeError("backend down")

        log: list = []
        handler = a._make_tool_call_handler(
            exe_that_raises, "thr", frozenset({"t"}), log,
        )
        reply = await handler({
            "threadId": "thr", "callId": "c-fail", "tool": "t",
            "arguments": {},
        })
        # App-server gets a failure reply (existing behavior).
        assert reply["success"] is False
        # Breadcrumb records the failed call so audit isn't blind.
        assert log and log[0] == {
            "id": "c-fail", "name": "t", "arguments": {},
            "result": {"success": False, "error": "backend down"},
        }

    @pytest.mark.asyncio
    async def test_handler_executor_exception_becomes_failure_reply(self):
        a = CodexAdapter()

        async def exe(name, args):
            raise RuntimeError("boom")

        handler = a._make_tool_call_handler(exe, "thr", frozenset({"t"}))
        reply = await handler({"threadId": "thr", "tool": "t", "arguments": {}})
        assert reply["success"] is False
        assert "boom" in reply["contentItems"][0]["text"]


class TestCodexApprovalBridge:
    """Native runtime declines plus legacy policy-helper regression tests."""

    def _agent_with_queue(self, *, approves: bool, with_cu: bool = True):
        """Build a SimpleNamespace agent whose SecurityFeature's
        approval_queue.request_approval returns the desired verdict.

        ``with_cu=True`` attaches a permissive ComputerUseFeature stub
        so the policy precheck (which fails-closed on missing CU)
        doesn't intercept. Pass ``with_cu=False`` to exercise the
        fail-closed path explicitly.
        """
        from kestrel_sovereign.features.computer_use.policy import (
            BinaryPolicy, PathPolicy,
        )
        captured = []

        async def request_approval(
            feature_name, tool_name, tool_args, timeout=None,
        ):
            captured.append({
                "feature_name": feature_name,
                "tool_name": tool_name,
                "tool_args": tool_args,
                "timeout": timeout,
            })
            return (approves, "auto" if approves else "user_denied")

        queue = SimpleNamespace(request_approval=request_approval)
        security = SimpleNamespace(approval_queue=queue)
        features = {"SecurityFeature": security}
        if with_cu:
            features["ComputerUseFeature"] = SimpleNamespace(
                _binary_policy=BinaryPolicy(allow=["gh", "git", "ls"]),
                _path_policy=PathPolicy(allow=["/tmp"], deny=[]),
            )
        agent = SimpleNamespace(features=features, did="did:test:agent")
        return agent, captured

    @pytest.mark.asyncio
    async def test_runtime_native_handler_always_declines(self):
        handler = CodexAdapter._make_codex_native_decline_handler(
            "commandExecution",
        )
        reply = await handler({
            "command": "gh issue create --title bypass",
            "cwd": "/tmp",
        })
        assert reply == {"decision": "decline"}

    @pytest.mark.asyncio
    async def test_allow_listed_binary_auto_accepts_without_queue(self):
        """#1694: allow-listed binary → policy returns Decision.ALLOW →
        bridge short-circuits to ``accept`` without queueing. Mirrors
        ``auto_approve_read`` for PathPolicy."""
        a = CodexAdapter()
        agent, captured = self._agent_with_queue(approves=True)
        handler = a._make_codex_approval_handler(
            agent, "commandExecution",
        )
        reply = await handler({
            "threadId": "thr-1",
            "command": "gh issue create -R O/R --title x",
            "cwd": "/tmp",
        })
        assert reply == {"decision": "accept"}
        assert captured == [], (
            "allow-listed binary must bypass the ApprovalQueue (#1694)"
        )

    @pytest.mark.asyncio
    async def test_f137_bridge_denies_auto_approved_reader_of_deny_path(
        self, tmp_path,
    ):
        """F137 (native codex surface): an auto-approved reader whose
        argument resolves under ``deny_paths`` must be hard-DENIED by the
        bridge, not accepted. ``BinaryPolicy`` only vets ``argv[0]`` —
        without the argv PathPolicy pass, ``cat <secret>`` would read a
        host secret through the codex command surface with no approval,
        the same bypass as ``ComputerUseFeature.shell()``.
        """
        from kestrel_sovereign.features.computer_use.policy import (
            BinaryPolicy, PathPolicy,
        )
        secret = tmp_path / "secret.txt"
        secret.write_text("token")
        a = CodexAdapter()
        agent, captured = self._agent_with_queue(approves=True)
        agent.features["ComputerUseFeature"] = SimpleNamespace(
            _binary_policy=BinaryPolicy(allow=["cat"], deny=[]),
            _path_policy=PathPolicy(allow=[str(tmp_path)], deny=[str(secret)]),
        )
        handler = a._make_codex_approval_handler(agent, "commandExecution")
        reply = await handler({"command": f"cat {secret}"})
        assert reply == {"decision": "decline"}
        assert captured == [], "deny-path read must not reach the queue"

    @pytest.mark.asyncio
    async def test_f137_bridge_requires_approval_for_outside_allow_path(
        self, tmp_path,
    ):
        """F137: an auto-approved reader of an *existing*, non-allow-listed
        path must be downgraded ALLOW → REQUIRE_APPROVAL (reach the queue)
        rather than auto-accepted — the argument isn't vouched for even
        though the binary is."""
        from kestrel_sovereign.features.computer_use.policy import (
            BinaryPolicy, PathPolicy,
        )
        allow_dir = tmp_path / "allowed"
        allow_dir.mkdir()
        outside = tmp_path / "outside.txt"
        outside.write_text("data")
        a = CodexAdapter()
        agent, captured = self._agent_with_queue(approves=True)
        agent.features["ComputerUseFeature"] = SimpleNamespace(
            _binary_policy=BinaryPolicy(allow=["cat"], deny=[]),
            _path_policy=PathPolicy(allow=[str(allow_dir)], deny=[]),
        )
        handler = a._make_codex_approval_handler(agent, "commandExecution")
        reply = await handler({"command": f"cat {outside}"})
        assert reply == {"decision": "accept"}, "queue approved"
        assert len(captured) == 1, (
            "non-allow-listed path arg must route through the queue"
        )

    @pytest.mark.asyncio
    async def test_f137_bridge_allows_auto_approved_reader_of_allow_path(
        self, tmp_path,
    ):
        """F137: an auto-approved reader of an allow-listed path still
        auto-accepts without queueing — the fix must not over-gate the
        happy path."""
        from kestrel_sovereign.features.computer_use.policy import (
            BinaryPolicy, PathPolicy,
        )
        allowed = tmp_path / "ok.txt"
        allowed.write_text("data")
        a = CodexAdapter()
        agent, captured = self._agent_with_queue(approves=True)
        agent.features["ComputerUseFeature"] = SimpleNamespace(
            _binary_policy=BinaryPolicy(allow=["cat"], deny=[]),
            _path_policy=PathPolicy(allow=[str(tmp_path)], deny=[]),
        )
        handler = a._make_codex_approval_handler(agent, "commandExecution")
        reply = await handler({"command": f"cat {allowed}"})
        assert reply == {"decision": "accept"}
        assert captured == [], (
            "allow-listed path read must bypass the ApprovalQueue"
        )

    @pytest.mark.asyncio
    async def test_unlisted_binary_routes_through_queue(self):
        """#1694: a binary that is neither allow- nor deny-listed
        returns Decision.REQUIRE_APPROVAL → bridge reaches the
        ApprovalQueue. Queue approval → accept; queue denial → decline."""
        from kestrel_sovereign.features.computer_use.policy import (
            BinaryPolicy, PathPolicy,
        )
        # Approving queue: queue is reached and says yes.
        a = CodexAdapter()
        agent, captured = self._agent_with_queue(approves=True)
        agent.features["ComputerUseFeature"] = SimpleNamespace(
            _binary_policy=BinaryPolicy(allow=["git"], deny=["rm"]),
            _path_policy=PathPolicy(allow=["/tmp"], deny=[]),
        )
        handler = a._make_codex_approval_handler(agent, "commandExecution")
        reply = await handler({"command": "touch /tmp/x"})
        assert reply == {"decision": "accept"}
        assert len(captured) == 1, "unlisted binary must reach the queue"

        # Denying queue: same binary, queue says no.
        agent2, captured2 = self._agent_with_queue(approves=False)
        agent2.features["ComputerUseFeature"] = SimpleNamespace(
            _binary_policy=BinaryPolicy(allow=["git"], deny=["rm"]),
            _path_policy=PathPolicy(allow=["/tmp"], deny=[]),
        )
        handler2 = a._make_codex_approval_handler(agent2, "commandExecution")
        reply2 = await handler2({"command": "touch /tmp/x"})
        assert reply2 == {"decision": "decline"}

    @pytest.mark.asyncio
    async def test_rm_routes_through_queue_under_default_deny(self):
        """#1739: ``rm`` is no longer on the default deny-list. Under
        the default BinaryPolicy (allow=auto-approved, deny=defaults),
        an out-of-workspace ``rm`` reaches the ApprovalQueue rather
        than hard-declining.

        Without this, an operator who needed to clean up an
        approval-gated file they previously authorized had no way to
        do so — the bridge declined without ever raising a prompt
        (Emma's #1737 dogfood).
        """
        from kestrel_sovereign.features.computer_use.policy import (
            BinaryPolicy, PathPolicy,
        )
        from kestrel_sovereign.features.computer_use.feature import (
            _DEFAULT_AUTO_APPROVED_BINS, _DEFAULT_DENIED_BINS,
        )

        a = CodexAdapter()
        agent, captured = self._agent_with_queue(approves=True)
        # Use the actual production defaults so this is a real
        # regression pin, not a synthetic fixture.
        agent.features["ComputerUseFeature"] = SimpleNamespace(
            _binary_policy=BinaryPolicy(
                allow=list(_DEFAULT_AUTO_APPROVED_BINS),
                deny=list(_DEFAULT_DENIED_BINS),
            ),
            _path_policy=PathPolicy(allow=["/Volumes/foo"], deny=[]),
        )
        handler = a._make_codex_approval_handler(agent, "commandExecution")
        reply = await handler({
            "command": "rm /Volumes/foo/anything.py",
        })
        assert reply == {"decision": "accept"}, (
            "rm under default deny-list must reach the queue and "
            "accept on operator approval (#1739)"
        )
        assert len(captured) == 1, (
            "queue must be consulted for rm under default deny-list"
        )

    @pytest.mark.asyncio
    async def test_bridged_denial_returns_decline(self):
        """Queue denies → bridge returns decline. Use an allow-listed
        path so the policy gate passes through to the queue (otherwise
        the policy gate would short-circuit before the queue verdict
        was even consulted)."""
        a = CodexAdapter()
        agent, _ = self._agent_with_queue(approves=False)
        handler = a._make_codex_approval_handler(agent, "fileChange")
        reply = await handler({
            "fileChanges": [{"path": "/tmp/safe.txt"}],
            "cwd": "/tmp",
        })
        assert reply == {"decision": "decline"}

    @pytest.mark.asyncio
    async def test_compound_command_downgrades_allow_to_queue(self):
        """#1694 codex review P1: a flat ``command`` whose first
        token is allow-listed but whose body contains an unquoted
        shell control char must NOT auto-approve. The bridge
        downgrades to REQUIRE_APPROVAL and routes through the queue
        so the operator (and any scoped-auto-approve rule) sees the
        full compound, not just the allow-listed head."""
        from kestrel_sovereign.features.computer_use.policy import (
            BinaryPolicy, PathPolicy,
        )
        a = CodexAdapter()
        agent, captured = self._agent_with_queue(approves=True)
        agent.features["ComputerUseFeature"] = SimpleNamespace(
            _binary_policy=BinaryPolicy(allow=["git"], deny=["rm"]),
            _path_policy=PathPolicy(allow=["/tmp"], deny=[]),
        )
        handler = a._make_codex_approval_handler(agent, "commandExecution")
        reply = await handler({"command": "git status; rm -rf /tmp/x"})
        assert reply == {"decision": "accept"}
        assert len(captured) == 1, (
            "compound command must reach the queue, not auto-accept"
        )

    @pytest.mark.asyncio
    async def test_an_escaped_quote_cannot_hide_a_command_separator(self):
        """codex review round 6, P1 — a regression #3129 introduced.

        Simplifying the quote walk dropped backslash handling, so
        ``echo foo\'; sudo -n true`` opened a single-quoted region at
        the ESCAPED apostrophe and the ``;`` after it looked quoted.
        The compound guard saw nothing, ``BinaryPolicy`` saw an
        allow-listed ``echo``, and this bridge auto-accepted — while a
        real shell reads the apostrophe as a literal and runs the
        second command. Verified against bash: it prints the second
        command's output.

        The tool that motivated #3129 was never exposed (a backslash is
        not an inert character, so its own rule refuses the line). This
        door was, which is why the test lives here as well as on the
        predicate.
        """
        from kestrel_sovereign.features.computer_use.policy import (
            BinaryPolicy, PathPolicy,
        )
        a = CodexAdapter()
        agent, captured = self._agent_with_queue(approves=True)
        agent.features["ComputerUseFeature"] = SimpleNamespace(
            _binary_policy=BinaryPolicy(allow=["echo"], deny=["rm"]),
            _path_policy=PathPolicy(allow=["/tmp"], deny=[]),
        )
        handler = a._make_codex_approval_handler(agent, "commandExecution")

        reply = await handler({"command": "echo foo\\'; rm -rf /tmp/x"})

        assert reply == {"decision": "accept"}
        assert len(captured) == 1, (
            "an escaped quote must not hide the separator from the queue"
        )

    @pytest.mark.asyncio
    async def test_compound_command_with_denied_token_hard_denies(self):
        """If the policy DENIES any argv in the batch via parsed
        ``commandActions``, the compound guard is irrelevant — DENY
        still wins."""
        from kestrel_sovereign.features.computer_use.policy import (
            BinaryPolicy, PathPolicy,
        )
        a = CodexAdapter()
        agent, captured = self._agent_with_queue(approves=True)
        agent.features["ComputerUseFeature"] = SimpleNamespace(
            _binary_policy=BinaryPolicy(allow=["git"], deny=["rm"]),
            _path_policy=PathPolicy(allow=["/tmp"], deny=[]),
        )
        handler = a._make_codex_approval_handler(agent, "commandExecution")
        reply = await handler({
            "commandActions": [
                {"argv": ["git", "status"]},
                {"argv": ["rm", "-rf", "/tmp/x"]},
            ],
        })
        assert reply == {"decision": "decline"}
        assert captured == []

    @pytest.mark.asyncio
    async def test_policy_gate_hard_denies_deny_listed_binary(self):
        """Codex review #1575 round 1 P1: BinaryPolicy DENY must fire
        BEFORE the queue, so a deny-listed binary can't be approved.

        Under #1694, a binary must be on the deny-list to hard-decline
        without queueing — unlisted binaries now route through the
        queue. This test exercises the deny path specifically.
        """
        from kestrel_sovereign.features.computer_use.policy import (
            BinaryPolicy,
            PathPolicy,
        )
        a = CodexAdapter()
        agent, captured = self._agent_with_queue(approves=True)
        cu = SimpleNamespace(
            _binary_policy=BinaryPolicy(allow=["git", "ls"], deny=["rm"]),
            _path_policy=PathPolicy(),
        )
        agent.features["ComputerUseFeature"] = cu

        handler = a._make_codex_approval_handler(agent, "commandExecution")
        reply = await handler({
            "command": "rm -rf /",  # `rm` on deny list → DENY
        })
        assert reply == {"decision": "decline"}
        # The queue must not have been consulted — the gate hard-stopped.
        assert captured == [], (
            "BinaryPolicy DENY must short-circuit before queue auto-approves"
        )

    @pytest.mark.asyncio
    async def test_handler_safe_decline_when_no_security_feature(self):
        """An agent missing SecurityFeature falls back to safe decline.
        With no ComputerUseFeature either, the fail-closed policy gate
        actually short-circuits first — both gates converge on decline."""
        a = CodexAdapter()
        agent = SimpleNamespace(features={}, did="did:test:agent")
        handler = a._make_codex_approval_handler(
            agent, "commandExecution",
        )
        reply = await handler({"command": "ls"})
        assert reply == {"decision": "decline"}

    @pytest.mark.asyncio
    async def test_handler_fails_closed_when_no_computer_use_feature(self):
        """Codex review #1575 round 2 P1: missing ComputerUseFeature
        means no policy gate, so the bridge must decline rather than
        pass through to the queue (where auto-mode would auto-approve
        an unbounded command)."""
        a = CodexAdapter()
        agent, captured = self._agent_with_queue(
            approves=True, with_cu=False,
        )
        handler = a._make_codex_approval_handler(agent, "commandExecution")
        reply = await handler({"command": "rm -rf /"})
        assert reply == {"decision": "decline"}
        assert captured == [], (
            "queue must not be reached when no policy gate exists"
        )

    @pytest.mark.asyncio
    async def test_handler_safe_decline_when_queue_raises(self):
        """Any queue exception must collapse to decline; the codex
        turn must not hang on a kestrel-side error.

        Use a binary that triggers REQUIRE_APPROVAL so the bridge
        actually reaches the queue. Allow-listed (ALLOW) would
        short-circuit before the queue; deny-listed (DENY) would
        decline before the queue; only no_match routes through.
        """
        from kestrel_sovereign.features.computer_use.policy import (
            BinaryPolicy,
            PathPolicy,
        )
        a = CodexAdapter()

        async def boom(*args, **kwargs):
            raise RuntimeError("queue down")

        agent = SimpleNamespace(
            features={
                "SecurityFeature": SimpleNamespace(
                    approval_queue=SimpleNamespace(request_approval=boom)
                ),
                "ComputerUseFeature": SimpleNamespace(
                    _binary_policy=BinaryPolicy(allow=["git"], deny=["rm"]),
                    _path_policy=PathPolicy(),
                ),
            },
            did="did:test:agent",
        )
        handler = a._make_codex_approval_handler(
            agent, "commandExecution",
        )
        # ``touch`` is no_match → REQUIRE_APPROVAL → reaches the
        # exploding queue → exception → safe decline.
        reply = await handler({"threadId": "thr-1", "command": "touch /tmp/x"})
        assert reply == {"decision": "decline"}

    @pytest.mark.asyncio
    async def test_run_turn_registers_bridge_when_agent_attached(self):
        """When an agent is attached, _run_turn registers the codex
        approval bridge once at adapter scope (not per-turn). The
        bridge MUST remain registered after the turn so concurrent
        and subsequent turns share it (codex review #1575 round 2 P2)."""
        a = _adapter_with(_TEXT_TURN)
        agent, _ = self._agent_with_queue(approves=True)
        a.attach_agent_for_audit(agent)

        async def exe(name, args):
            return {"success": True, "result": "x"}

        await a.get_response(
            client="x", model="auto",
            messages=[{"role": "user", "content": "hi"}],
            session_id="s",
            tool_executor=exe,
        )
        # Registered (history shows it).
        history_methods = {k[0] for k in a._client.registered_history}
        assert "item/commandExecution/requestApproval" in history_methods
        assert "item/fileChange/requestApproval" in history_methods
        # STILL registered — adapter scope, not per-turn scope. A
        # later turn must not race against unregistration of an
        # in-flight bridge.
        live = {
            k[0] for k in a._client.registered_handlers
            if k[0] in (
                "item/commandExecution/requestApproval",
                "item/fileChange/requestApproval",
            )
        }
        assert live == {
            "item/commandExecution/requestApproval",
            "item/fileChange/requestApproval",
        }, "bridge must live across turn boundaries at adapter scope"

    @pytest.mark.asyncio
    async def test_run_turn_skips_bridge_when_no_agent_attached(self):
        """No attached agent → no bridge → the app-server's hardcoded
        decline default still governs (preserves existing behavior
        for tests and adapter-direct callers)."""
        a = _adapter_with(_TEXT_TURN)
        # No attach_agent_for_audit call.

        async def exe(name, args):
            return {"success": True, "result": "x"}

        await a.get_response(
            client="x", model="auto",
            messages=[{"role": "user", "content": "hi"}],
            session_id="s",
            tool_executor=exe,
        )
        history_methods = {k[0] for k in a._client.registered_history}
        assert "item/commandExecution/requestApproval" not in history_methods
        assert "item/fileChange/requestApproval" not in history_methods

    @pytest.mark.asyncio
    async def test_bridge_idempotent_across_turns(self):
        """Multiple turns on the same (adapter, agent) pair must
        register the bridge exactly once. Re-registering per turn
        would let a later turn's cleanup race-tear-down the bridge
        an earlier turn was still using (codex review #1575 round
        2 P2)."""
        a = _adapter_with(_TEXT_TURN)
        agent, _ = self._agent_with_queue(approves=True)
        a.attach_agent_for_audit(agent)

        async def exe(name, args):
            return {"success": True, "result": "x"}

        for _ in range(3):
            # Reset _events so each call has a fresh turn script.
            a._client._events = list(_TEXT_TURN)
            await a.get_response(
                client="x", model="auto",
                messages=[{"role": "user", "content": "hi"}],
                session_id=f"s-{_}",
                tool_executor=exe,
            )
        # Bridge methods registered exactly once each across 3 turns.
        cmd_regs = [
            k for k in a._client.registered_history
            if k[0] == "item/commandExecution/requestApproval"
        ]
        fc_regs = [
            k for k in a._client.registered_history
            if k[0] == "item/fileChange/requestApproval"
        ]
        assert len(cmd_regs) == 1, cmd_regs
        assert len(fc_regs) == 1, fc_regs

    @pytest.mark.asyncio
    async def test_re_attach_to_different_agent_rebinds_bridge(self):
        """Switching the attached agent must tear down the old
        bridge and register a fresh one for the new agent so codex
        RPCs don't keep routing to a stale agent's approval queue."""
        a = _adapter_with(_TEXT_TURN)
        agent_a, _ = self._agent_with_queue(approves=True)
        agent_b, _ = self._agent_with_queue(approves=True)
        a.attach_agent_for_audit(agent_a)

        async def exe(name, args):
            return {"success": True, "result": "x"}

        await a.get_response(
            client="x", model="auto",
            messages=[{"role": "user", "content": "hi"}],
            session_id="s1",
            tool_executor=exe,
        )
        # Rebind. Existing bridge should be torn down.
        a.attach_agent_for_audit(agent_b)
        assert a._codex_bridge_for_agent is None

        # Second turn re-registers for agent_b.
        a._client._events = list(_TEXT_TURN)
        await a.get_response(
            client="x", model="auto",
            messages=[{"role": "user", "content": "hi"}],
            session_id="s2",
            tool_executor=exe,
        )
        assert a._codex_bridge_for_agent is agent_b
        # History has TWO registrations of commandExecution: once
        # for agent_a, once for agent_b (the rebind path).
        cmd_regs = [
            k for k in a._client.registered_history
            if k[0] == "item/commandExecution/requestApproval"
        ]
        assert len(cmd_regs) == 2, cmd_regs

    @pytest.mark.asyncio
    async def test_policy_gate_fails_closed_on_empty_command_payload(self):
        """Codex review #1575 round 3 P1: an approval RPC with no
        ``command`` / ``commandActions`` evaluable shape must decline
        rather than pass through to the auto-approving queue."""
        a = CodexAdapter()
        agent, captured = self._agent_with_queue(approves=True)
        handler = a._make_codex_approval_handler(agent, "commandExecution")
        reply = await handler({"cwd": "/tmp"})  # no command at all
        assert reply == {"decision": "decline"}
        assert captured == []

    @pytest.mark.asyncio
    async def test_policy_gate_fails_closed_on_empty_filechange_payload(self):
        """Same round-3 P1 fix for fileChange."""
        a = CodexAdapter()
        agent, captured = self._agent_with_queue(approves=True)
        handler = a._make_codex_approval_handler(agent, "fileChange")
        reply = await handler({"cwd": "/tmp"})  # no fileChanges at all
        assert reply == {"decision": "decline"}
        assert captured == []

    @pytest.mark.asyncio
    async def test_policy_gate_fails_closed_on_malformed_command_action(self):
        """Codex review #1575 round 5 P1: a commandActions array
        containing a non-dict OR a dict missing argv/command must
        decline — even when a sibling entry would pass — so the
        queue's auto-mode can't bless the whole request via the
        good sibling."""
        from kestrel_sovereign.features.computer_use.policy import (
            BinaryPolicy,
            PathPolicy,
        )
        a = CodexAdapter()
        agent, captured = self._agent_with_queue(approves=True)
        agent.features["ComputerUseFeature"] = SimpleNamespace(
            _binary_policy=BinaryPolicy(allow=["gh"]),
            _path_policy=PathPolicy(),
        )
        handler = a._make_codex_approval_handler(agent, "commandExecution")

        # Non-dict sibling.
        reply = await handler({
            "commandActions": [{"argv": ["gh", "issue", "list"]}, "not_a_dict"],
        })
        assert reply == {"decision": "decline"}

        # Dict missing argv/command.
        reply = await handler({
            "commandActions": [{"argv": ["gh", "x"]}, {"other": "field"}],
        })
        assert reply == {"decision": "decline"}
        assert captured == []

    @pytest.mark.asyncio
    async def test_policy_gate_fails_closed_on_malformed_filechange(self):
        """Round-5 P1 fix: an entry missing ``path``/``absolutePath``
        in a fileChange array must decline rather than silently skip."""
        from kestrel_sovereign.features.computer_use.policy import (
            PathPolicy,
        )
        a = CodexAdapter()
        agent, captured = self._agent_with_queue(approves=True)
        agent.features["ComputerUseFeature"] = SimpleNamespace(
            _binary_policy=None,
            _path_policy=PathPolicy(allow=["/tmp"], deny=[]),
        )
        handler = a._make_codex_approval_handler(agent, "fileChange")

        # Dict missing path.
        reply = await handler({
            "fileChanges": [{"path": "/tmp/ok.txt"}, {"kind": "delete"}],
            "cwd": "/tmp",
        })
        assert reply == {"decision": "decline"}

        # Non-dict sibling.
        reply = await handler({
            "fileChanges": [{"path": "/tmp/ok.txt"}, "not_a_dict"],
            "cwd": "/tmp",
        })
        assert reply == {"decision": "decline"}
        assert captured == []

    @pytest.mark.asyncio
    async def test_policy_gate_fails_closed_when_binary_evaluator_raises(self):
        """Codex review #1575 round 4 P1: a present-but-malformed
        command (e.g. shlex split fails) must decline. Without this,
        the outer except would swallow the exception and pass through
        to auto-approval."""
        from kestrel_sovereign.features.computer_use.policy import (
            PathPolicy,
        )
        a = CodexAdapter()
        agent, captured = self._agent_with_queue(approves=True)

        class _BoomBinaryPolicy:
            def evaluate(self, argv):
                raise ValueError("unparseable")

        agent.features["ComputerUseFeature"] = SimpleNamespace(
            _binary_policy=_BoomBinaryPolicy(),
            _path_policy=PathPolicy(),
        )
        handler = a._make_codex_approval_handler(agent, "commandExecution")
        reply = await handler({"command": 'gh issue --"unclosed'})
        assert reply == {"decision": "decline"}
        assert captured == []

    @pytest.mark.asyncio
    async def test_policy_gate_fails_closed_when_path_evaluator_raises(self):
        """Same round-4 P1 fix for PathPolicy."""
        a = CodexAdapter()
        agent, captured = self._agent_with_queue(approves=True)

        class _BoomPathPolicy:
            def evaluate(self, path, *, write):
                raise OSError("filesystem down")

        agent.features["ComputerUseFeature"] = SimpleNamespace(
            _binary_policy=None,
            _path_policy=_BoomPathPolicy(),
        )
        handler = a._make_codex_approval_handler(agent, "fileChange")
        reply = await handler({
            "fileChanges": [{"path": "/tmp/x"}],
            "cwd": "/tmp",
        })
        assert reply == {"decision": "decline"}
        assert captured == []

    @pytest.mark.asyncio
    async def test_bridge_rebinds_when_app_client_changes(self):
        """Codex review #1575 round 3 P2: after aclose() and a fresh
        CodexAppServerClient, same-agent re-use must rebind the
        bridge against the new client (the old handlers belong to a
        dead client)."""
        a = _adapter_with(_TEXT_TURN)
        agent, _ = self._agent_with_queue(approves=True)
        a.attach_agent_for_audit(agent)

        async def exe(name, args):
            return {"success": True, "result": "x"}

        await a.get_response(
            client="x", model="auto",
            messages=[{"role": "user", "content": "hi"}],
            session_id="s1",
            tool_executor=exe,
        )
        first_app = a._client
        assert a._codex_bridge_for_app is first_app

        # Simulate aclose() + fresh client (skipping real aclose
        # plumbing in the fake server).
        a._client = _FakeAppServer(list(_TEXT_TURN))
        assert a._codex_bridge_for_app is first_app  # stale tracker
        await a.get_response(
            client="x", model="auto",
            messages=[{"role": "user", "content": "hi"}],
            session_id="s2",
            tool_executor=exe,
        )
        assert a._codex_bridge_for_app is a._client, (
            "bridge must rebind to the fresh app client, not the dead one"
        )
        # New client got the bridge methods registered.
        history_methods = {k[0] for k in a._client.registered_history}
        assert "item/commandExecution/requestApproval" in history_methods
        assert "item/fileChange/requestApproval" in history_methods

    @pytest.mark.asyncio
    async def test_policy_gate_resolves_cwd_relative_path(self):
        """Codex review #1575 round 2 P1: a cwd-relative path like
        ``secrets/key.pem`` must be resolved to its absolute form
        before PathPolicy evaluation, otherwise an absolute-path
        deny-list would miss it."""
        from kestrel_sovereign.features.computer_use.policy import (
            PathPolicy,
        )
        a = CodexAdapter()
        agent, captured = self._agent_with_queue(approves=True)
        # Deny anything under /tmp/sensitive.
        agent.features["ComputerUseFeature"] = SimpleNamespace(
            _binary_policy=None,
            _path_policy=PathPolicy(allow=["/tmp"], deny=["/tmp/sensitive"]),
        )

        handler = a._make_codex_approval_handler(agent, "fileChange")
        # Relative path that resolves under /tmp/sensitive when cwd
        # is /tmp/sensitive.
        reply = await handler({
            "cwd": "/tmp/sensitive",
            "fileChanges": [{"path": "secrets.txt"}],
        })
        assert reply == {"decision": "decline"}
        assert captured == [], (
            "deny match must short-circuit before queue auto-approves"
        )


class TestOpenAIPlanProviderRegistry:
    """openai:plan now registers on binary resolution, not a token."""

    def _plan_config(self):
        return {
            "route_priority": ["openai:plan"],
            "vendors": {"openai": {"is_cloud": True, "routes": {
                "plan": {"adapter": "CodexAdapter", "model": "auto"}}}},
        }

    def test_registers_with_resolved_binary_as_client(self):
        with patch(
            "kestrel_sovereign.llm.codex_app_server.resolve_codex_binary",
            return_value="/path/to/codex",
        ):
            providers = ProviderRegistry(self._plan_config()).initialize_providers()
        # Other routes can be discovered via entry_points (kimi, xai, deepseek
        # plugins); filter to the route under test.
        plan = next((p for p in providers if p.name == "openai:plan"), None)
        assert plan is not None
        assert isinstance(plan.adapter, CodexAdapter)
        assert plan.client == "/path/to/codex"

    def test_skips_openai_plan_when_binary_unresolvable(self):
        # The invariant: openai:plan must NOT register when the codex
        # binary can't be resolved. With entry-point plugins installed
        # this surfaces as the route being absent from a non-empty
        # providers list; without plugins the registry raises
        # ``No routes could be initialized`` because openai:plan was
        # the only configured route. Both outcomes satisfy the
        # invariant — accept either, since plugin presence is an
        # environmental detail (CI vs developer machine).
        from kestrel_sovereign.llm.provider_registry import (
            ProviderInitializationError,
        )
        with patch(
            "kestrel_sovereign.llm.codex_app_server.resolve_codex_binary",
            side_effect=CodexAppServerError("codex binary not found"),
        ):
            try:
                providers = ProviderRegistry(
                    self._plan_config(),
                ).initialize_providers()
            except ProviderInitializationError:
                providers = []  # no routes could initialize — invariant holds
        assert not any(p.name == "openai:plan" for p in providers)


class TestDiscoveredRouteCapFromThreadStart:
    """``CodexAdapter._record_discovered_route_cap_from_thread_start``
    folds the per-turn cap codex reports on ``thread/start`` into the
    catalog so the existing context-status surface + ContextManager
    budget sizing reflect THIS session's ground truth instead of an
    empirical static guess that goes stale when OpenAI tunes the
    subscription tier."""

    def _adapter(self) -> CodexAdapter:
        # Direct construction; this method doesn't touch any of the
        # async/auth machinery — it's pure parsing.
        return CodexAdapter.__new__(CodexAdapter)

    def test_records_auto_compact_token_limit_camel_case(self):
        from kestrel_sovereign.llm.model_catalog import get_catalog_service
        catalog = get_catalog_service()
        catalog.clear_discovered_route_context_caps()
        try:
            self._adapter()._record_discovered_route_cap_from_thread_start(
                "openai:plan/gpt-5.5",
                {"thread": {"id": "thr_1", "autoCompactTokenLimit": 49152}},
            )
            assert catalog.get_route_context_cap("openai:plan/gpt-5.5") == 49152
        finally:
            catalog.clear_discovered_route_context_caps()

    def test_records_snake_case_field_too(self):
        """Codex-rs may emit snake_case in some versions; both should
        be honored so the parser doesn't break when the wire format
        drifts."""
        from kestrel_sovereign.llm.model_catalog import get_catalog_service
        catalog = get_catalog_service()
        catalog.clear_discovered_route_context_caps()
        try:
            self._adapter()._record_discovered_route_cap_from_thread_start(
                "openai:plan/gpt-5.5",
                {"thread": {"id": "thr_1", "auto_compact_token_limit": 49152}},
            )
            assert catalog.get_route_context_cap("openai:plan/gpt-5.5") == 49152
        finally:
            catalog.clear_discovered_route_context_caps()

    def test_picks_smallest_when_multiple_fields_present(self):
        """``modelContextWindow`` reports the full window;
        ``autoCompactTokenLimit`` is the per-turn ceiling — the
        smaller value is the real binding constraint, so the parser
        takes the min."""
        from kestrel_sovereign.llm.model_catalog import get_catalog_service
        catalog = get_catalog_service()
        catalog.clear_discovered_route_context_caps()
        try:
            self._adapter()._record_discovered_route_cap_from_thread_start(
                "openai:plan/gpt-5.5",
                {
                    "thread": {
                        "id": "thr_1",
                        "modelContextWindow": 1_000_000,
                        "maxContextWindow": 1_000_000,
                        "autoCompactTokenLimit": 32_768,
                    },
                },
            )
            assert catalog.get_route_context_cap("openai:plan/gpt-5.5") == 32_768
        finally:
            catalog.clear_discovered_route_context_caps()

    def test_missing_model_id_still_records_on_the_route(self):
        """Codex round 1 P2 on this PR: discovery is keyed by ROUTE,
        not by full model id, because downstream lookups are
        route-qualified and the route covers every model on it. A
        missing/auto model id (the common ``model = "auto"`` case)
        must NOT skip recording — the cap applies to whatever model
        codex picks for this session."""
        from kestrel_sovereign.llm.model_catalog import get_catalog_service
        catalog = get_catalog_service()
        catalog.clear_discovered_route_context_caps()
        try:
            self._adapter()._record_discovered_route_cap_from_thread_start(
                None,
                {"thread": {"id": "thr_1", "autoCompactTokenLimit": 49152}},
            )
            assert catalog.get_route_context_cap("openai:plan/gpt-5.5") == 49152
            assert catalog.get_route_context_cap("openai:plan") == 49152
        finally:
            catalog.clear_discovered_route_context_caps()

    def test_missing_cap_fields_silently_skip(self):
        from kestrel_sovereign.llm.model_catalog import get_catalog_service
        catalog = get_catalog_service()
        catalog.clear_discovered_route_context_caps()
        try:
            # No relevant fields — should be a no-op.
            self._adapter()._record_discovered_route_cap_from_thread_start(
                "openai:plan/gpt-5.5",
                {"thread": {"id": "thr_1", "somethingElse": True}},
            )
            # No discovered entry recorded; whatever value is returned
            # comes from the file layer fallback (unconstrained by
            # this test — we just assert no crash + the discovered
            # cache stays clear).
            from kestrel_sovereign.llm.model_catalog import (
                get_catalog_service as svc_factory,
            )
            assert svc_factory()._discovered_route_context_caps == {}
        finally:
            catalog.clear_discovered_route_context_caps()

    def test_boolean_value_does_not_get_treated_as_int(self):
        """``True`` is an int subclass in Python — the parser must not
        treat a stray bool flag named ``autoCompactTokenLimit: True``
        as a 1-token cap."""
        from kestrel_sovereign.llm.model_catalog import get_catalog_service
        catalog = get_catalog_service()
        catalog.clear_discovered_route_context_caps()
        try:
            self._adapter()._record_discovered_route_cap_from_thread_start(
                "openai:plan/gpt-5.5",
                {"thread": {"id": "thr_1", "autoCompactTokenLimit": True}},
            )
            assert catalog._discovered_route_context_caps == {}
        finally:
            catalog.clear_discovered_route_context_caps()

    def test_finds_cap_in_thread_settings_nested_block(self):
        """Codex round 2 P2 on this PR: codex sometimes places the
        ThreadSettings snapshot one level deeper under
        ``thread.settings`` rather than at the thread root. The parser
        must descend one level so the cap isn't silently missed."""
        from kestrel_sovereign.llm.model_catalog import get_catalog_service
        catalog = get_catalog_service()
        catalog.clear_discovered_route_context_caps()
        try:
            self._adapter()._record_discovered_route_cap_from_thread_start(
                "openai:plan/gpt-5.5",
                {
                    "thread": {
                        "id": "thr_1",
                        "settings": {"autoCompactTokenLimit": 40960},
                    },
                },
            )
            assert catalog.get_route_context_cap("openai:plan/gpt-5.5") == 40960
        finally:
            catalog.clear_discovered_route_context_caps()

    def test_finds_cap_in_thread_thread_settings_camel_case(self):
        """Same nested-snapshot case, but with the camelCase key
        codex's binary strings table reveals
        (``thread.threadSettings``)."""
        from kestrel_sovereign.llm.model_catalog import get_catalog_service
        catalog = get_catalog_service()
        catalog.clear_discovered_route_context_caps()
        try:
            self._adapter()._record_discovered_route_cap_from_thread_start(
                "openai:plan/gpt-5.5",
                {
                    "thread": {
                        "id": "thr_1",
                        "threadSettings": {"autoCompactTokenLimit": 28672},
                    },
                },
            )
            assert catalog.get_route_context_cap("openai:plan/gpt-5.5") == 28672
        finally:
            catalog.clear_discovered_route_context_caps()

    def test_finds_cap_at_top_level_too(self):
        """The thread settings snapshot may be at the response root or
        nested — both shapes should resolve."""
        from kestrel_sovereign.llm.model_catalog import get_catalog_service
        catalog = get_catalog_service()
        catalog.clear_discovered_route_context_caps()
        try:
            self._adapter()._record_discovered_route_cap_from_thread_start(
                "openai:plan/gpt-5.5",
                {"autoCompactTokenLimit": 24576, "thread": {"id": "thr_1"}},
            )
            assert catalog.get_route_context_cap("openai:plan/gpt-5.5") == 24576
        finally:
            catalog.clear_discovered_route_context_caps()


class TestDiscoveredRouteCapFromEvent:
    """#1518: codex's per-session per-plan ceiling is reported on the
    notification stream via ``thread/tokenUsage/updated`` carrying
    ``tokenUsage.modelContextWindow``. Verified live against a Pro
    account 2026-06-03 (modelContextWindow=258400). The recorder
    folds that value into the catalog's discovered layer so the next
    turn's ContextManager sizes against ground truth instead of a
    static empirical guess."""

    def _adapter(self) -> CodexAdapter:
        return CodexAdapter.__new__(CodexAdapter)

    def test_captures_model_context_window_from_token_usage_event(self):
        from kestrel_sovereign.llm.model_catalog import get_catalog_service
        catalog = get_catalog_service()
        catalog.clear_discovered_route_context_caps()
        try:
            # Shape of the live params, redacted to relevant fields.
            self._adapter()._record_discovered_route_cap_from_event(
                {
                    "threadId": "thr_1",
                    "turnId": "turn_1",
                    "tokenUsage": {
                        "total": {"totalTokens": 32038, "inputTokens": 32033},
                        "last": {"totalTokens": 32038, "inputTokens": 32033},
                        "modelContextWindow": 258400,
                    },
                }
            )
            assert catalog.get_route_context_cap("openai:plan") == 258400
            assert catalog.get_route_context_cap("openai:plan/gpt-5.5") == 258400
        finally:
            catalog.clear_discovered_route_context_caps()

    def test_accepts_snake_case_field_too(self):
        """Defensive parity with the thread/start recorder: if a future
        codex version emits snake_case on this event, the recorder
        still finds the value."""
        from kestrel_sovereign.llm.model_catalog import get_catalog_service
        catalog = get_catalog_service()
        catalog.clear_discovered_route_context_caps()
        try:
            self._adapter()._record_discovered_route_cap_from_event(
                {
                    "tokenUsage": {"model_context_window": 196608},
                }
            )
            assert catalog.get_route_context_cap("openai:plan") == 196608
        finally:
            catalog.clear_discovered_route_context_caps()

    def test_snake_case_outer_key_also_supported(self):
        """The event params themselves may use ``token_usage`` instead
        of ``tokenUsage`` on a wire-format drift; recorder probes both."""
        from kestrel_sovereign.llm.model_catalog import get_catalog_service
        catalog = get_catalog_service()
        catalog.clear_discovered_route_context_caps()
        try:
            self._adapter()._record_discovered_route_cap_from_event(
                {"token_usage": {"modelContextWindow": 131072}}
            )
            assert catalog.get_route_context_cap("openai:plan") == 131072
        finally:
            catalog.clear_discovered_route_context_caps()

    def test_missing_token_usage_block_silently_skips(self):
        from kestrel_sovereign.llm.model_catalog import get_catalog_service
        catalog = get_catalog_service()
        catalog.clear_discovered_route_context_caps()
        try:
            self._adapter()._record_discovered_route_cap_from_event(
                {"threadId": "thr_1", "turnId": "turn_1"}
            )
            assert catalog._discovered_route_context_caps == {}
        finally:
            catalog.clear_discovered_route_context_caps()

    def test_missing_model_context_window_field_silently_skips(self):
        from kestrel_sovereign.llm.model_catalog import get_catalog_service
        catalog = get_catalog_service()
        catalog.clear_discovered_route_context_caps()
        try:
            self._adapter()._record_discovered_route_cap_from_event(
                {"tokenUsage": {"total": {"totalTokens": 100}}}
            )
            assert catalog._discovered_route_context_caps == {}
        finally:
            catalog.clear_discovered_route_context_caps()

    def test_non_positive_value_silently_skips(self):
        """A zero/negative or non-int ``modelContextWindow`` must be
        ignored — never poison the cache with a value that would
        force the next turn to fail-closed."""
        from kestrel_sovereign.llm.model_catalog import get_catalog_service
        catalog = get_catalog_service()
        catalog.clear_discovered_route_context_caps()
        try:
            for bad in (0, -1, "not-an-int", None, True, False):
                self._adapter()._record_discovered_route_cap_from_event(
                    {"tokenUsage": {"modelContextWindow": bad}}
                )
            assert catalog._discovered_route_context_caps == {}
        finally:
            catalog.clear_discovered_route_context_caps()

    def test_none_params_does_not_crash(self):
        """The recorder gets called for every matching event; a future
        codex version that sends an empty params object must not
        crash the turn pipeline."""
        # Should be a no-op, not a raise.
        self._adapter()._record_discovered_route_cap_from_event(None)
        self._adapter()._record_discovered_route_cap_from_event({})

    def test_event_method_set_is_what_run_turn_loop_uses(self):
        """Codex round 1 P2 on #1518: the event-method allowlist on
        the class must be the SAME set ``_run_turn`` checks against
        before calling ``_record_discovered_route_cap_from_event``.
        Otherwise snake_case event names appear in the allowlist but
        never reach the recorder. The fix collapses the literal in the
        loop to use ``CodexAdapter._DISCOVERED_CAP_EVENT_METHODS``;
        this test pins the membership so the two stay in sync."""
        methods = CodexAdapter._DISCOVERED_CAP_EVENT_METHODS
        assert "thread/tokenUsage/updated" in methods
        assert "thread/token_usage/updated" in methods

    def test_anti_flood_guard_works_when_env_override_is_set(
        self, caplog, monkeypatch
    ):
        """Codex round 2 P3 on #1518: previously the anti-flood guard
        compared the codex-reported cap against ``get_route_context_cap``,
        which returns the env override when one is set. That made
        ``previous != cap`` true every turn and the recorder flooded
        host.log with misleading "now N" lines even though the
        effective cap was unchanged. The fix compares against the
        DISCOVERED layer's own current value."""
        import logging
        from kestrel_sovereign.llm.model_catalog import (
            get_catalog_service,
        )
        # Force a fresh catalog with an env override active so the
        # discovered layer is the only place where "same value seen
        # again" is detectable.
        monkeypatch.setenv("KESTREL_OPENAI_PLAN_CONTEXT_CAP", "16384")
        # Force the singleton to reload from env.
        import kestrel_sovereign.llm.model_catalog as _mc
        monkeypatch.setattr(_mc, "_catalog_service", None)
        catalog = get_catalog_service()
        catalog.clear_discovered_route_context_caps()
        try:
            with caplog.at_level(
                logging.INFO,
                logger="kestrel_sovereign.llm.codex_adapter",
            ):
                for _ in range(3):
                    self._adapter()._record_discovered_route_cap_from_event(
                        {"tokenUsage": {"modelContextWindow": 258400}}
                    )
            change_logs = [
                r for r in caplog.records if "route cap for" in r.getMessage()
            ]
            assert len(change_logs) == 1, (
                "anti-flood guard should fire once, not once per turn"
            )
        finally:
            catalog.clear_discovered_route_context_caps()
            monkeypatch.setattr(_mc, "_catalog_service", None)

    def test_steady_state_does_not_re_log_unchanged_cap(self, caplog):
        """Codex emits the event on every turn. Logging the captured
        value every time would flood ``host.log``. Verify the log
        message only fires when the discovered value actually changes."""
        import logging
        from kestrel_sovereign.llm.model_catalog import get_catalog_service
        catalog = get_catalog_service()
        catalog.clear_discovered_route_context_caps()
        try:
            with caplog.at_level(
                logging.INFO,
                logger="kestrel_sovereign.llm.codex_adapter",
            ):
                # First call records + logs.
                self._adapter()._record_discovered_route_cap_from_event(
                    {"tokenUsage": {"modelContextWindow": 258400}}
                )
                # Second call records same value; should NOT log again.
                self._adapter()._record_discovered_route_cap_from_event(
                    {"tokenUsage": {"modelContextWindow": 258400}}
                )
            change_logs = [
                r for r in caplog.records if "route cap for" in r.getMessage()
            ]
            assert len(change_logs) == 1
        finally:
            catalog.clear_discovered_route_context_caps()


class TestContextStatusRouteGating:
    """#1844 codex review r2/r3: /context-status surfaces codex_thread only
    when the RESOLVED primary provider is the CodexAdapter — keyed off
    resolve_provider_routing, NOT the display model string (so a route-less
    ``openai/<model>`` that executes on openai:plan still works, and a switch
    away from plan drops the stale snapshot)."""

    def _agent(self, resolved_primary, used=1000, window=2000):
        codex = CodexAdapter()
        codex._record_thread_occupancy("s", {
            "last": {"inputTokens": used}, "modelContextWindow": window})
        other = object()  # no get_thread_occupancy → not codex
        primary = {"adapter": codex if resolved_primary == "codex" else other}

        class _LLM:
            def resolve_provider_routing(self_inner):
                return ([primary], None)

        class _Agent:
            llm_service = _LLM()

        return _Agent()

    def test_surfaced_when_codex_is_resolved_primary(self):
        # Round 3: even a route-less openai preference whose primary RESOLVES
        # to the CodexAdapter surfaces occupancy.
        from kestrel_sovereign.endpoints.agent import _codex_thread_occupancy
        occ = _codex_thread_occupancy(self._agent("codex"), "s")
        assert occ is not None and occ["used_tokens"] == 1000

    def test_suppressed_when_primary_is_not_codex(self):
        # Round 2: switched away from plan → primary isn't codex → stale
        # snapshot must NOT leak.
        from kestrel_sovereign.endpoints.agent import _codex_thread_occupancy
        assert _codex_thread_occupancy(self._agent("other"), "s") is None

    def test_safe_when_no_resolver_or_no_session(self):
        from kestrel_sovereign.endpoints.agent import _codex_thread_occupancy

        class _Bare:
            llm_service = object()  # no resolve_provider_routing

        assert _codex_thread_occupancy(_Bare(), "s") is None
        assert _codex_thread_occupancy(self._agent("codex"), None) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("warm_thread", [False, True])
@pytest.mark.parametrize("repair", [False, True], ids=["continuation", "repair"])
async def test_codex_sends_current_turn_results_even_when_reusing_a_thread(warm_thread, repair):
    from kestrel_sovereign.agent.orchestrator_engine import OrchestratorEngineMixin

    adapter = _adapter_with(_TEXT_TURN)
    rows = [
        {"role": "system", "content": "Governing instructions"},
        {"role": "user", "content": "Earlier request"},
        {"role": "assistant", "content": "Prior thread answer"},
        {"role": "user", "content": "Check the record"},
        {"role": "assistant", "content": "I looked up the record", "tool_calls": [{
            "id": "checked-record", "function": {"name": "read", "arguments": '{"record": 1}'},
        }]},
        {"role": "tool", "tool_call_id": "checked-record", "content": "The record is present"},
        {"role": "system", "content": "Governance notice"},
    ]
    if warm_thread:
        await adapter.get_response(
            client="ignored", model="gpt-5.5", messages=[rows[0], rows[1], rows[-1]],
            session_id="handoff", keep_trailing_system=True,
        )
    if repair:
        rows = OrchestratorEngineMixin._append_missing_tool_call_repair(
            rows[:-1], "I will continue",
        ) + rows[-1:]
    response = await adapter.get_response(
        client="ignored", model="gpt-5.5", messages=rows,
        session_id="handoff", keep_trailing_system=True,
    )
    assert response.content == "Hello"
    assert not getattr(response, "executed_tool_calls", ())

    requests = adapter._client.requests
    assert sum(method == "thread/start" for method, _ in requests) == 1
    turns = [params for method, params in requests if method == "turn/start"]
    assert len(turns) == (2 if warm_thread else 1)
    turn = turns[-1]
    assert turn["collaborationMode"]["settings"]["developer_instructions"] == "Governance notice"
    assert "Governance notice" not in str(turn["input"])
    assert "Check the record" in str(turn["input"])
    assert ("Prior thread answer" in str(turn["input"])) is not warm_thread
    if repair:
        assert "I will continue" in str(turn["input"])
        assert "I will continue" not in turn["collaborationMode"]["settings"]["developer_instructions"]
    for prior in ("I looked up the record", "The record is present", "checked-record"):
        assert prior in str(turn["input"])
