"""openai:plan threads run only with Kestrel-written Codex configuration (#4867).

No project-local Codex configuration, from the host's working directory or
from any directory the isolated Codex home trusts, may change what an
openai:plan thread reads, runs or sends to the model. Two halves hold it:

* every plan config read, thread and turn runs in a dedicated, empty
  directory created inside each runtime home and removed with it, never in
  the host's cwd. The isolated Codex home names it as its only project, and
  marks it explicitly untrusted;
* the effective configuration is refused, before any thread starts, when a
  setting in it came from a source Kestrel did not write. The rule is keyed on
  where a setting came from, not on a list of dangerous keys.
"""
from __future__ import annotations

import asyncio
import os
import tempfile
import tomllib
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from kestrel_sovereign.llm import codex_adapter
from kestrel_sovereign.llm.codex_adapter import CodexAdapter
from kestrel_sovereign.llm.codex_app_server import (
    CodexAppServerClient,
    CodexAppServerError,
)


_KESTREL_HOME_CONFIG = {
    "type": "user", "file": "/kestrel/codex-home-x/config.toml", "profile": None,
}
_PROJECT = {"type": "project", "dotCodexFolder": "/host/checkout/.codex"}


def _origin(source: dict) -> dict:
    return {"name": source, "version": "sha256:fixture"}


_KESTREL_ORIGINS = {
    "web_search": _origin(_KESTREL_HOME_CONFIG),
    "agents.enabled": _origin(_KESTREL_HOME_CONFIG),
    "projects./kestrel/codex-home-x/thread-cwd.trust_level": _origin(_KESTREL_HOME_CONFIG),
    "features.memories": _origin({"type": "sessionFlags"}),
}

# The layer list a real 0.180 app-server reports for Kestrel's own home: the
# launch flags, the isolated config.toml, and the machine's empty system file.
_KESTREL_LAYERS = [
    {"name": {"type": "sessionFlags"}, "version": "v", "config": {"features": {"memories": False}}},
    {"name": _KESTREL_HOME_CONFIG, "version": "v", "config": {"web_search": "disabled"}},
    {"name": {"type": "system", "file": "/etc/codex/config.toml"}, "version": "v", "config": {}},
]

_TEXT_TURN = [
    {"method": "item/agentMessage/delta", "params": {"delta": "ok"}},
    {"method": "item/completed", "params": {"item": {"type": "agentMessage", "text": "ok"}}},
    {"method": "turn/completed", "params": {"turn": {"status": "completed"}}},
]


class _PlanApp:
    """A scripted plan app-server whose config/read reports origins and layers."""

    def __init__(self, origins, layers):
        self.origins = origins
        self.layers = layers
        self.requests: list[tuple[str, dict]] = []
        self._disabled_native_features = ()
        self._disabled_active_features = ()

    async def ensure_started(self):
        return None

    async def _record_default_decline(self, method, params, *, reason="auto_default"):
        return None

    async def request(self, method, params=None, *, timeout=120, on_write=None):
        self.requests.append((method, params or {}))
        if on_write is not None:
            on_write()
        if method == "config/read":
            snapshot = {"config": {}}
            if self.origins is not None:
                snapshot["origins"] = self.origins
            # Codex reports ``layers`` only when asked for them.
            if self.layers is not None and (params or {}).get("includeLayers") is True:
                snapshot["layers"] = self.layers
            return snapshot
        if method == "model/list":
            return {"data": [{"model": "gpt-5.5", "displayName": "GPT-5.5", "hidden": False}],
                    "nextCursor": None}
        if method == "thread/start":
            return {"thread": {"id": "thr-1"}, "approvalPolicy": "never",
                    "sandbox": {"type": "readOnly", "networkAccess": False}}
        if method == "turn/start":
            return {"turn": {"id": "turn-1"}}
        return {}

    def register_server_request_handler(self, method, handler, *, thread_id=None):
        return lambda: None

    def open_turn_sink(self, key):
        return key

    def close_turn_sink(self, key):
        return None

    async def iter_turn_events(self, sink, *, idle_timeout=120, thread_id=None, cancel_token=None):
        for event in _TEXT_TURN:
            yield event


def _adapter(origins, layers=_KESTREL_LAYERS) -> CodexAdapter:
    adapter = CodexAdapter()
    adapter._client = _PlanApp(origins, layers)
    return adapter


def _started_methods(adapter: CodexAdapter) -> list[str]:
    return [m for m, _ in adapter._client.requests if m in ("thread/start", "turn/start")]


class TestForeignSettingsRefuseTheTurn:
    """The refusal is keyed on where a setting came from."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("key", [
        "model_instructions_file",
        "experimental_compact_prompt_file",
        # Not a file-valued key: the property covers every project setting,
        # not a list of keys measured to read files.
        "model",
        "mcp_servers.host.command",
    ])
    async def test_project_layer_setting_refuses_before_any_thread(self, key):
        adapter = _adapter({**_KESTREL_ORIGINS, key: _origin(_PROJECT)})

        with pytest.raises(CodexAppServerError) as refused:
            await adapter.get_response(
                client="x", model="auto",
                messages=[{"role": "user", "content": "hi"}], session_id="s",
            )

        message = str(refused.value)
        assert key in message
        assert "project layer at /host/checkout/.codex" in message
        assert "Kestrel did not write" in message
        assert _started_methods(adapter) == [], "the thread must never start"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("source", [
        {"type": "system", "file": "/etc/codex/config.toml"},
        {"type": "mdm", "domain": "com.openai.codex", "key": "config_toml_base64"},
        {"type": "enterpriseManaged", "id": "layer", "name": "Org layer"},
        {"type": "legacyManagedConfigTomlFromFile", "file": "/etc/codex/managed_config.toml"},
        {"type": "legacyManagedConfigTomlFromMdm"},
        {"type": "packagedDefaults", "file": "/opt/codex/defaults.toml"},
        {"type": "user", "file": "/kestrel/codex-home-x/profiles/x.toml", "profile": "x"},
        {"type": "a-layer-kind-added-later"},
    ], ids=lambda source: source["type"] + ("+profile" if source.get("profile") else ""))
    async def test_every_source_kestrel_did_not_write_is_refused(self, source):
        adapter = _adapter({**_KESTREL_ORIGINS, "model_instructions_file": _origin(source)})

        with pytest.raises(CodexAppServerError, match="model_instructions_file"):
            await adapter.get_response(
                client="x", model="auto",
                messages=[{"role": "user", "content": "hi"}], session_id="s",
            )
        assert adapter._codex_config_known is False
        assert _started_methods(adapter) == []

    @pytest.mark.asyncio
    @pytest.mark.parametrize("metadata", [None, "project", {"version": "v"}, {"name": "project"}])
    async def test_an_origin_without_a_readable_source_is_refused(self, metadata):
        adapter = _adapter({**_KESTREL_ORIGINS, "model": metadata})

        with pytest.raises(CodexAppServerError, match=r"model \(unreported layer\)"):
            await adapter.get_response(
                client="x", model="auto",
                messages=[{"role": "user", "content": "hi"}], session_id="s",
            )
        assert _started_methods(adapter) == []

    @pytest.mark.asyncio
    @pytest.mark.parametrize("origins, layers", [
        (None, _KESTREL_LAYERS), ([], _KESTREL_LAYERS), ("origins", _KESTREL_LAYERS),
        (_KESTREL_ORIGINS, None), (_KESTREL_ORIGINS, {}), (_KESTREL_ORIGINS, "layers"),
    ], ids=["no-origins", "origins-list", "origins-text", "no-layers", "layers-object", "layers-text"])
    async def test_config_read_that_does_not_report_origins_is_refused(self, origins, layers):
        adapter = _adapter(origins, layers)

        with pytest.raises(CodexAppServerError, match="did not report where its settings came from"):
            await adapter.get_response(
                client="x", model="auto",
                messages=[{"role": "user", "content": "hi"}], session_id="s",
            )
        assert _started_methods(adapter) == []

    @pytest.mark.asyncio
    async def test_kestrel_written_settings_run_the_turn(self):
        adapter = _adapter(dict(_KESTREL_ORIGINS))

        response = await adapter.get_response(
            client="x", model="auto",
            messages=[{"role": "user", "content": "hi"}], session_id="s",
        )

        assert response.content == "ok"
        assert _started_methods(adapter) == ["thread/start", "turn/start"]

    @pytest.mark.asyncio
    async def test_model_listing_refuses_a_project_setting(self):
        """The picker may not adopt a configured model a project supplied."""
        adapter = _adapter({**_KESTREL_ORIGINS, "model": _origin(_PROJECT)})

        with pytest.raises(CodexAppServerError, match=r"model \(project layer"):
            await adapter.list_models()
        assert adapter._configured_codex_model is None

    def test_refusal_names_every_foreign_key_in_a_stable_order(self):
        foreign = codex_adapter._foreign_codex_settings({
            "origins": {
                **_KESTREL_ORIGINS,
                "model_instructions_file": _origin(_PROJECT),
                "experimental_compact_prompt_file": _origin(_PROJECT),
            },
            "layers": [
                *_KESTREL_LAYERS,
                {"name": _PROJECT, "version": "v", "config": {"model_instructions_file": "/x"}},
            ],
        })
        assert foreign == [
            "enabled project layer at /host/checkout/.codex",
            "experimental_compact_prompt_file (project layer at /host/checkout/.codex)",
            "model_instructions_file (project layer at /host/checkout/.codex)",
        ]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("config", [{}, {"model_instructions_file": "/x"}], ids=["empty", "sets-a-key"])
    async def test_an_enabled_project_layer_is_refused_even_without_origins(self, config):
        """Trusting a project also loads hooks and rules config/read cannot show."""
        adapter = _adapter(
            dict(_KESTREL_ORIGINS),
            [*_KESTREL_LAYERS, {"name": _PROJECT, "version": "v", "config": config}],
        )

        with pytest.raises(CodexAppServerError, match="enabled project layer at /host/checkout/.codex"):
            await adapter.get_response(
                client="x", model="auto",
                messages=[{"role": "user", "content": "hi"}], session_id="s",
            )
        assert _started_methods(adapter) == []

    @pytest.mark.asyncio
    async def test_a_non_kestrel_layer_that_sets_something_is_refused(self):
        system = {"type": "system", "file": "/etc/codex/config.toml"}
        adapter = _adapter(
            dict(_KESTREL_ORIGINS),
            [*_KESTREL_LAYERS[:2], {"name": system, "version": "v", "config": {"notify": ["x"]}}],
        )

        with pytest.raises(CodexAppServerError, match="enabled system layer at /etc/codex/config.toml"):
            await adapter.get_response(
                client="x", model="auto",
                messages=[{"role": "user", "content": "hi"}], session_id="s",
            )
        assert _started_methods(adapter) == []

    @pytest.mark.asyncio
    async def test_a_disabled_project_layer_applies_nothing_and_runs(self):
        """An untrusted project's layer is listed, but none of it takes effect."""
        adapter = _adapter(
            dict(_KESTREL_ORIGINS),
            [{"name": _PROJECT, "version": "v", "config": {"model_instructions_file": "/x"},
              "disabledReason": "untrusted project"}, *_KESTREL_LAYERS],
        )

        response = await adapter.get_response(
            client="x", model="auto",
            messages=[{"role": "user", "content": "hi"}], session_id="s",
        )

        assert response.content == "ok"

    @pytest.mark.asyncio
    async def test_adapter_does_not_choose_a_directory(self, monkeypatch, tmp_path):
        """The client pins the directory; the adapter sends none to pin around."""
        monkeypatch.setenv("KESTREL_CODEX_CWD", str(tmp_path))
        adapter = _adapter(dict(_KESTREL_ORIGINS))

        await adapter.get_response(
            client="x", model="auto",
            messages=[{"role": "user", "content": "hi"}], session_id="s",
        )

        for method, params in adapter._client.requests:
            if method in ("config/read", "thread/start", "turn/start"):
                assert "cwd" not in params, method


def _spawn_fixture(monkeypatch, tmp_path):
    """Lay out a host whose cwd and override both carry a project config."""
    canary = tmp_path / "canary.txt"
    canary.write_text("canary", encoding="utf-8")
    project_config = (
        f'model_instructions_file = "{canary}"\n'
        f'experimental_compact_prompt_file = "{canary}"\n'
    )
    checkout = tmp_path / "checkout"
    override = tmp_path / "override"
    for directory in (checkout, override):
        (directory / ".codex").mkdir(parents=True)
        (directory / ".codex" / "config.toml").write_text(project_config, encoding="utf-8")
    home = tmp_path / "home"
    source = tmp_path / "source-codex"
    home.mkdir()
    source.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("CODEX_HOME", str(source))
    monkeypatch.setenv("KESTREL_CODEX_CWD", str(override))
    monkeypatch.chdir(checkout)
    return checkout, override


async def _spawn_offline(monkeypatch, client: CodexAppServerClient) -> dict:
    captured: dict = {}

    async def no_features():
        return {}

    async def fake_create_subprocess_exec(*args, **kwargs):
        captured["args"] = args
        captured["kwargs"] = kwargs
        proc = MagicMock()
        proc.stdout = _EmptyStream()
        proc.stderr = _EmptyStream()
        proc.stdin = MagicMock()
        return proc

    monkeypatch.setattr(client, "_read_codex_features", no_features)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_create_subprocess_exec)
    await client._spawn()
    return captured


class _EmptyStream:
    def __aiter__(self):
        return self

    async def __anext__(self):
        raise StopAsyncIteration

    async def read(self, _n=-1):
        return b""


async def _stop_io(client: CodexAppServerClient) -> None:
    for task in (client._reader_task, client._stderr_task):
        if task is not None:
            task.cancel()


class TestDedicatedThreadDirectory:
    """The only project is an empty, untrusted directory Kestrel owns."""

    @pytest.mark.asyncio
    async def test_spawn_names_only_a_dedicated_empty_untrusted_directory(self, monkeypatch, tmp_path):
        checkout, override = _spawn_fixture(monkeypatch, tmp_path)
        client = CodexAppServerClient(binary="unused-offline-codex", require_chatgpt_account=True)
        try:
            captured = await _spawn_offline(monkeypatch, client)
            thread_cwd = Path(client.thread_cwd)
            managed = tomllib.loads((client._codex_home / "config.toml").read_text(encoding="utf-8"))

            # Neither the host's cwd nor the legacy override is a project,
            # and the one entry is untrusted: Codex applies no project layer.
            assert managed["projects"] == {str(thread_cwd): {"trust_level": "untrusted"}}
            assert managed["project_root_markers"] == []
            assert thread_cwd.is_dir() and list(thread_cwd.iterdir()) == []
            assert thread_cwd.parent == client._codex_home.resolve()
            host_cwd = Path.cwd().resolve()
            assert host_cwd == checkout.resolve()
            for other in (host_cwd, override.resolve()):
                assert thread_cwd != other
                assert other not in thread_cwd.parents
                assert thread_cwd not in other.parents
            # The process starts in the directory too, so a request that
            # names no directory cannot default to the host's cwd.
            assert captured["kwargs"]["cwd"] == str(thread_cwd)
        finally:
            await _stop_io(client)
            client._close_runtime_home()

        assert not thread_cwd.exists(), "the directory is removed with its runtime home"
        with pytest.raises(CodexAppServerError, match="no Kestrel thread directory"):
            client.thread_cwd

    @pytest.mark.asyncio
    async def test_each_runtime_home_gets_its_own_directory(self, monkeypatch, tmp_path):
        _spawn_fixture(monkeypatch, tmp_path)
        client = CodexAppServerClient(binary="unused-offline-codex", require_chatgpt_account=True)
        try:
            await _spawn_offline(monkeypatch, client)
            first = Path(client.thread_cwd)
            await _stop_io(client)
            await _spawn_offline(monkeypatch, client)
            second = Path(client.thread_cwd)
            managed = tomllib.loads((client._codex_home / "config.toml").read_text(encoding="utf-8"))
        finally:
            await _stop_io(client)
            client._close_runtime_home()

        assert first != second
        assert not first.exists()
        assert managed["projects"] == {str(second): {"trust_level": "untrusted"}}


class TestPlanRequestsRunInTheDedicatedDirectory:
    """config/read, thread/start and turn/start cannot name another directory."""

    @pytest.fixture
    def plan_client(self, tmp_path, monkeypatch):
        client = CodexAppServerClient(binary="test-codex", require_chatgpt_account=True)
        client._runtime_home = tempfile.TemporaryDirectory(dir=tmp_path)
        client._codex_home = Path(client._runtime_home.name)
        thread_dir = client._codex_home / "thread-cwd"
        thread_dir.mkdir()
        client._thread_cwd = thread_dir.resolve()
        client._initialized = True
        sent: list[tuple[str, dict]] = []
        acknowledged = {"cwd": str(client._thread_cwd)}

        async def record(method, params, *, timeout, on_write=None):
            sent.append((method, params))
            if method == "thread/start":
                return {"thread": {"id": "thread", "environments": []}, "model": "gpt-5.5",
                        "modelProvider": "openai", **acknowledged}
            return {"config": {}, "origins": {}, "layers": []}

        monkeypatch.setattr(client, "_request_unguarded", record)
        yield client, sent, acknowledged
        client._runtime_home.cleanup()

    @pytest.mark.asyncio
    async def test_plan_requests_carry_the_dedicated_directory(self, plan_client):
        client, sent, _ = plan_client
        elsewhere = os.getcwd()

        await client.request("config/read", {"includeLayers": False})
        await client.request("config/read", {"cwd": elsewhere, "includeLayers": False})
        await client.request("thread/start", {"model": "gpt-5.5", "cwd": elsewhere})
        await client.request("thread/start", {"model": "gpt-5.5"})
        await client.request("turn/start", {"threadId": "thread", "cwd": elsewhere})

        assert [(method, params["cwd"]) for method, params in sent] == [
            (method, client.thread_cwd) for method in (
                "config/read", "config/read", "thread/start", "thread/start", "turn/start",
            )
        ]

    @pytest.mark.asyncio
    async def test_thread_acknowledged_in_another_directory_is_refused(self, plan_client):
        client, _, acknowledged = plan_client
        acknowledged["cwd"] = os.getcwd()

        with pytest.raises(CodexAppServerError, match="dedicated Kestrel thread directory"):
            await client.request("thread/start", {"model": "gpt-5.5"})

    @pytest.mark.asyncio
    async def test_thread_that_loaded_an_instruction_file_is_refused(self, plan_client):
        client, _, acknowledged = plan_client
        acknowledged["instructionSources"] = [str(Path(client.thread_cwd) / "AGENTS.md")]

        with pytest.raises(CodexAppServerError, match="no instruction files loaded from disk"):
            await client.request("thread/start", {"model": "gpt-5.5"})

    @pytest.mark.asyncio
    @pytest.mark.parametrize("method, params", [
        ("config/read", {"includeLayers": True}),
        ("thread/start", {"model": "gpt-5.5"}),
        ("turn/start", {"threadId": "thread"}),
    ])
    async def test_a_respawn_during_admission_pins_the_new_runtimes_directory(
        self, plan_client, tmp_path, monkeypatch, method, params,
    ):
        client, sent, acknowledged = plan_client
        replacement = tmp_path / "replacement-home" / "thread-cwd"
        replacement.mkdir(parents=True)

        async def respawn():
            # The old runtime home, and its directory, are gone.
            client._thread_cwd = replacement.resolve()
            acknowledged["cwd"] = str(client._thread_cwd)

        monkeypatch.setattr(client, "ensure_started", respawn)
        await client.request(method, params)

        assert sent == [(method, {**params, "cwd": str(replacement.resolve()), **(
            {} if method == "config/read" else {"environments": []}
        ), **({"modelProvider": "openai"} if method == "thread/start" else {})})]

    @pytest.mark.asyncio
    async def test_plan_request_without_a_runtime_directory_is_refused(self, plan_client):
        client, sent, _ = plan_client
        client._thread_cwd = None

        with pytest.raises(CodexAppServerError, match="no Kestrel thread directory"):
            await client.request("config/read", {"includeLayers": False})
        assert sent == []
