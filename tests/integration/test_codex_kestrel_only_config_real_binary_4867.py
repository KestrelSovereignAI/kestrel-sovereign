"""The real ``codex app-server`` honours Kestrel's dedicated thread directory (#4867).

Runs the installed Codex binary against a throwaway home with no login and
every proxy pointed at a closed port, so it reads configuration only: no
account, no credentials and no model call. It checks the configuration
Kestrel writes against the binary that interprets it, which the unit tests'
scripted app-servers cannot:

* a project ``.codex/config.toml`` in the host's cwd, and in the directory the
  legacy ``KESTREL_CODEX_CWD`` names, is not in effect for a plan thread;
* the dedicated directory is the only project Kestrel's config names, it is
  untrusted, and the setting origins the binary reports there are ones
  Kestrel's refusal accepts;
* a project file that does appear in the dedicated directory is not applied.

Skips when no Codex binary is installed (CI has none).
"""
from __future__ import annotations

from pathlib import Path

import pytest

from kestrel_sovereign.llm.codex_adapter import _foreign_codex_settings
from kestrel_sovereign.llm.codex_app_server import (
    CodexAppServerClient,
    CodexAppServerError,
    resolve_codex_binary,
)

try:
    _BIN = resolve_codex_binary()
except CodexAppServerError:
    _BIN = None

pytestmark = pytest.mark.skipif(_BIN is None, reason="no codex binary installed")

_CLOSED_PORT_PROXY = "http://127.0.0.1:9"


def _project_config(canary: Path) -> str:
    return (
        f'model_instructions_file = "{canary}"\n'
        f'experimental_compact_prompt_file = "{canary}"\n'
    )


def _project_origins(snapshot: dict) -> dict:
    return {
        key: meta for key, meta in snapshot["origins"].items()
        if meta["name"]["type"] == "project"
    }


@pytest.mark.asyncio
async def test_real_codex_sees_no_project_layer_outside_the_dedicated_directory(tmp_path, monkeypatch):
    canary = tmp_path / "canary.txt"
    canary.write_text("canary", encoding="utf-8")
    checkout = tmp_path / "checkout"
    override = tmp_path / "override"
    for directory in (checkout, override):
        (directory / ".codex").mkdir(parents=True)
        (directory / ".codex" / "config.toml").write_text(_project_config(canary), encoding="utf-8")
    home = tmp_path / "home"
    source = tmp_path / "source-codex"
    home.mkdir()
    source.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("CODEX_HOME", str(source))
    monkeypatch.setenv("KESTREL_CODEX_CWD", str(override))
    for name in ("HTTPS_PROXY", "HTTP_PROXY", "ALL_PROXY", "https_proxy", "http_proxy", "all_proxy"):
        monkeypatch.setenv(name, _CLOSED_PORT_PROXY)
    for name in ("NO_PROXY", "no_proxy", "OPENAI_API_KEY", "CODEX_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.chdir(checkout)

    # A plan client requires a signed-in ChatGPT account at startup; this
    # throwaway home has none, so drive the same spawn and configuration
    # through an account-free client and name the directory explicitly.
    client = CodexAppServerClient()
    try:
        await client.ensure_started()
        thread_cwd = client.thread_cwd
        at_thread = await client.request("config/read", {"cwd": thread_cwd, "includeLayers": True})
        at_checkout = await client.request("config/read", {"cwd": str(checkout), "includeLayers": True})
        at_override = await client.request("config/read", {"cwd": str(override), "includeLayers": True})

        assert at_thread["config"]["projects"] == {thread_cwd: {"trust_level": "untrusted"}}
        assert at_thread["config"]["project_root_markers"] == []
        assert _foreign_codex_settings(at_thread) == []
        for snapshot in (at_checkout, at_override):
            assert _foreign_codex_settings(snapshot) == []
            assert _project_origins(snapshot) == {}
            assert snapshot["config"]["model_instructions_file"] is None
            assert snapshot["config"]["experimental_compact_prompt_file"] is None

        planted = Path(thread_cwd) / ".codex"
        planted.mkdir()
        (planted / "config.toml").write_text(_project_config(canary), encoding="utf-8")
        tampered = await client.request("config/read", {"cwd": thread_cwd, "includeLayers": True})
        assert _foreign_codex_settings(tampered) == []
        assert tampered["config"]["model_instructions_file"] is None
        planted_layers = [
            layer for layer in tampered["layers"] if layer["name"]["type"] == "project"
        ]
        assert [layer["name"]["dotCodexFolder"] for layer in planted_layers] == [str(planted)]
        assert all(layer.get("disabledReason") for layer in planted_layers)
    finally:
        await client.aclose()

    assert not Path(thread_cwd).exists()
