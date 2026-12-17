"""
Claude Max Subscription Adapter

Adapter for using Claude via a Max subscription ($100/$200/month)
using OAuth token authentication instead of API key billing.

Uses the standard Anthropic Python SDK with `auth_token` parameter,
which sends a Bearer token instead of an x-api-key header. This gives
full API access (multi-turn, native tool use, streaming, vision) using
subscription-included usage.

Requirements:
- pip install anthropic
- Active Claude Max subscription
- ANTHROPIC_AUTH_TOKEN env var set (from `claude login` / `claude setup-token`)

How it works:
1. Anthropic SDK is initialized with auth_token= instead of api_key=
2. All API calls use Bearer token auth automatically
3. Messages and streaming use AnthropicAdapter. Plan tool requests translate
   conflicting custom names, and replies restore the Kestrel registry names.
"""
import logging
from typing import Any

from .anthropic_adapter import AnthropicAdapter, anthropic_model_info
from kestrel_sdk.llm import LLMProtocolError
from kestrel_sovereign.execution_custody import retain_native_execution_http_client_close

logger = logging.getLogger(__name__)


class ClaudeMaxAdapter(AnthropicAdapter):
    """
    Adapter for Claude Max subscription using OAuth token auth.

    The provider registry configures OAuth. This adapter also translates
    conflicting tool names at the Plan Messages API boundary. Kestrel keeps
    the registered names for dispatch and permission checks.
    """

    def _uses_claude_code_identity(self) -> bool:
        """The plan route's ``sk-ant-oat`` token is rejected by Anthropic's
        subscription endpoint unless the request is shaped like Claude Code.
        See ``AnthropicAdapter._apply_oauth_request_shaping``."""
        return True

    def _has_platform_api_access(self) -> bool:
        """The OAuth/plan route authenticates with a consumer subscription
        token, which cannot reach api.anthropic.com platform/data-plane
        endpoints (count_tokens, batches, files). So this route advertises only
        the request-level v5 features (prompt caching, reasoning) inherited from
        AnthropicAdapter — not token counting or raw passthrough."""
        return False

    def _project_tool_names(
        self, params: dict[str, Any],
    ) -> tuple[dict[str, Any], dict[str, str]]:
        """Use Claude Plan's accepted names without changing Kestrel tool IDs."""
        tools = params.get("tools", [])
        advertised = {tool["name"] for tool in tools if "name" in tool}
        custom = {tool["name"] for tool in tools if "input_schema" in tool}
        history = {
            block["name"]
            for message in params["messages"]
            if message["role"] == "assistant" and isinstance(message["content"], list)
            for block in message["content"]
            if isinstance(block, dict) and block.get("type") == "tool_use"
        }
        occupied = advertised | history
        aliases: dict[str, str] = {}
        # A lowercase single underscore after "mcp" causes Plan to reject
        # ordinary function definitions. MCP connector names have two.
        for name in sorted(custom | history):
            if not name.startswith("mcp_") or name.startswith("mcp__"):
                continue
            # Preserve name length and avoid collisions with already advertised
            # tools and names used by earlier calls in this request.
            for prefix in ("MCP_", "Mcp_", "MCp_", "McP_", "mCP_", "mCp_", "mcP_"):
                alias = prefix + name.removeprefix("mcp_")
                if alias not in occupied:
                    aliases[name] = alias
                    occupied.add(alias)
                    break
            else:
                raise LLMProtocolError(f"No unambiguous Claude Plan tool name for {name!r}.")
        if not aliases:
            return params, {}

        def rename(block: dict[str, Any]) -> dict[str, Any]:
            name = block.get("name")
            return {**block, "name": aliases[name]} if name in aliases else block

        projected = dict(params)
        if tools:
            projected["tools"] = [
                rename(tool) if "input_schema" in tool else tool for tool in tools
            ]
        projected["messages"] = [
            {
                **message,
                "content": [
                    rename(block)
                    if isinstance(block, dict) and block.get("type") == "tool_use" else block
                    for block in message["content"]
                ],
            }
            if message["role"] == "assistant" and isinstance(message["content"], list)
            else message
            for message in params["messages"]
        ]
        choice = params.get("tool_choice")
        if isinstance(choice, dict) and choice.get("type") == "tool":
            projected["tool_choice"] = rename(choice)
        return projected, {aliases[name]: name for name in custom & aliases.keys()}

    async def list_models(self, client=None):
        """List models using this route's OAuth-authenticated SDK client."""
        if client is None:
            raise ValueError("Claude plan model discovery requires its Anthropic client")

        await self._ensure_fresh_oauth_token(client)
        retain_native_execution_http_client_close(getattr(client, "_client", None))
        page = await client.models.list()
        models = [anthropic_model_info(model) for model in page.data]
        self._learn_output_ceilings(models)
        logger.info("Anthropic OAuth returned %d models", len(models))
        return models

    # ---- Provider metadata (SDK 0.6.0) -------------------------------------
    #
    # substrate_type / deliberation_style inherit from AnthropicAdapter
    # ("claude" / "sequential") — those are correct for the plan route.
    # Override the cost/display/key fields where the plan diverges from
    # the canonical anthropic provider.

    def cost_per_1m_tokens(self):
        # Plan-included usage — no per-token billing. Returning
        # ``{"input": 0.0, "output": 0.0}`` rather than ``None`` so
        # cost-aware routing reflects "free at the margin" rather than
        # falling through to AnthropicAdapter's API pricing.
        return {"input": 0.0, "output": 0.0}

    def display_name(self):
        return "Claude (Max plan)"

    def key_env_var(self):
        return "ANTHROPIC_AUTH_TOKEN"
