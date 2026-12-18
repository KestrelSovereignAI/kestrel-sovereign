"""Check both Plan tool routes from the installed release wheel pair."""

import argparse
import asyncio
import hashlib
import json
import os
import sys
from importlib.metadata import distribution
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from uuid import uuid4
from zipfile import ZipFile

from kestrel_feature_mcp import MCPAgent
from kestrel_sovereign.llm.adapter import InlineToolOutcome, tool_call_history_entry
from kestrel_sovereign.llm.claude_cli_adapter import ClaudeCliAdapter, _tool_specifications, resolve_claude_cli
from kestrel_sovereign.llm.codex_adapter import (
    CodexAdapter,
    _convert_tools_to_codex_dynamic_tools,
    _unverified_feature_denials,
)
from kestrel_sovereign.llm.generation_gate import judge_generation
from kestrel_sovereign.llm.provider_registry import _ADAPTER_REGISTRY

_STEPS = (
    ("mcp_list_servers", {}),
    ("mcp_server_info", {"server_name": "time", "source": "local"}),
)
_PROMPT = (
    "First call mcp_list_servers once with no arguments. After that result, call mcp_server_info "
    "once with server_name 'time' and source 'local'. No other tools. "
    "After both results, return the two verification_receipt values verbatim."
)


def verify_install(wheel: Path, name: str, module: str) -> str:
    installed = distribution(name)
    origin = installed.locate_file(f"{module}/__init__.py").resolve()
    spec = find_spec(module)
    if not origin.is_relative_to(Path(sys.prefix).resolve()) or spec is None or Path(spec.origin or "").resolve() != origin:
        raise RuntimeError(f"{name} must import from the release wheel installed in this environment")
    with ZipFile(wheel) as archive:
        metadata, = (item for item in archive.namelist() if item.endswith(".dist-info/METADATA"))
        if archive.read(metadata) != installed.read_text("METADATA").encode():
            raise RuntimeError(f"Installed metadata differs from {wheel.name}")
        paths = [item for item in archive.infolist() if item.filename.startswith(f"{module}/") and not item.is_dir()]
        if not paths or any(archive.read(item) != installed.locate_file(item.filename).read_bytes() for item in paths):
            raise RuntimeError(f"Installed runtime files differ from {wheel.name}")
    with wheel.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_contracts(palette):
    if any(_ADAPTER_REGISTRY.get(adapter.__name__) is not adapter for adapter in (ClaudeCliAdapter, CodexAdapter)):
        raise RuntimeError("Provider registry is missing an official Plan CLI adapter")
    definitions, names = _tool_specifications(palette)
    if names != {definition.name for definition in definitions} or not set(dict(_STEPS)) <= names:
        raise RuntimeError("Claude SDK tool registration lost the original MCP management names")
    dynamic_tools = _convert_tools_to_codex_dynamic_tools(palette)
    if not set(dict(_STEPS)) <= {tool["name"] for tool in dynamic_tools}:
        raise RuntimeError("Codex dynamic tool registration lost the MCP management names")
    nested = {"guardianv2": {"enabled": False, "thread_context": False}, "guardianv2.thread_context": False}
    required = ("guardianv2",)
    if _unverified_feature_denials(nested, required):
        raise RuntimeError("Codex refused the observed disabled Guardian V2 configuration")
    nested["guardianv2"]["thread_context"] = True
    if _unverified_feature_denials(nested, required) != ["guardianv2"]:
        raise RuntimeError("Codex accepted an enabled Guardian V2 thread context")


class PlanToolCheck:
    def __init__(self, tools):
        self.tools = tools
        self.receipts = []
        self.attempts = 0

    async def execute(self, name, arguments):
        index = self.attempts
        self.attempts += 1
        if index != len(self.receipts) or index >= len(_STEPS) or (name, arguments) != _STEPS[index]:
            raise RuntimeError("Plan selected an unexpected tool, arguments, or order")
        result = await self.tools[name].execute(**arguments)
        if result["status"] != "ok":
            raise RuntimeError(f"{name} did not return a successful host tool result")
        receipt = uuid4().hex
        self.receipts.append(receipt)
        return result | {"data": {**result["data"], "verification_receipt": receipt}}

    def finish(self, response):
        if response.tool_calls or self.attempts != len(_STEPS) or len(self.receipts) != len(_STEPS):
            raise RuntimeError("Plan did not finish after both real MCP tool calls")
        if failure := judge_generation(response):
            raise failure
        if any(receipt not in (response.content or "") for receipt in self.receipts):
            raise RuntimeError("Plan did not consume both host tool results")
        return [name for name, _ in _STEPS]


async def check_claude(model, tools, palette):
    check = PlanToolCheck(tools)
    adapter = ClaudeCliAdapter(route="anthropic:plan")
    client = resolve_claude_cli()
    messages = [{"role": "user", "content": _PROMPT}]
    for _ in _STEPS:
        response = await adapter.get_response(client, model, messages, tools=palette)
        if len(response.tool_calls or []) != 1:
            raise RuntimeError("Claude Plan did not select exactly one tool for this step")
        call, = response.tool_calls
        result = await check.execute(call.name, call.arguments)
        messages.extend((
            {"role": "assistant", "content": response.content, "tool_calls": [tool_call_history_entry(call)]},
            {"role": "tool", "tool_call_id": call.id, "content": json.dumps(result)},
        ))
    return check.finish(await adapter.get_response(client, model, messages, tools=palette))


async def check_codex(model, tools, palette):
    check = PlanToolCheck(tools)

    async def execute(name, arguments):
        return InlineToolOutcome(arguments, await check.execute(name, arguments))

    with TemporaryDirectory(prefix="kestrel-release-codex-") as cwd:
        os.environ["KESTREL_CODEX_CWD"] = cwd
        adapter = CodexAdapter()
        try:
            response = await adapter.get_response(
                None, model, [{"role": "user", "content": _PROMPT}], tools=palette,
                session_id=uuid4().hex, tool_executor=execute,
            )
            return check.finish(response)
        finally:
            await adapter.aclose()


async def main(args):
    core_hash = verify_install(args.core_wheel, "kestrel-sovereign", "kestrel_sovereign")
    feature_hash = verify_install(args.feature_wheel, "kestrel-feature-mcp", "kestrel_feature_mcp")
    tools = {tool.name: tool for tool in MCPAgent(SimpleNamespace()).get_tools()}
    palette = [tool.schema.to_openai_format() for tool in tools.values()]
    check_contracts(palette)
    evidence = {"core_sha256": core_hash, "mcp_feature_sha256": feature_hash}
    browser_hashes = json.loads(args.browser_receipt.read_text())["wheel_sha256"]
    if browser_hashes != {args.core_wheel.name: core_hash, args.feature_wheel.name: feature_hash}:
        raise RuntimeError("Plan and MCP browser checks must use the same release wheels")
    if not args.contract_only:
        async with asyncio.timeout(120):
            evidence["anthropic:plan"] = await check_claude(args.claude_model, tools, palette)
            evidence["openai:plan"] = await check_codex(args.codex_model, tools, palette)
    print(json.dumps(evidence | {"mode": "contracts" if args.contract_only else "signed-in"}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--core-wheel", type=Path, required=True)
    parser.add_argument("--feature-wheel", type=Path, required=True)
    parser.add_argument("--browser-receipt", type=Path, required=True)
    parser.add_argument("--contract-only", action="store_true", help="Check installed contracts without Plan sign-ins")
    parser.add_argument("--claude-model", default="auto")
    parser.add_argument("--codex-model", default="auto")
    asyncio.run(main(parser.parse_args()))
