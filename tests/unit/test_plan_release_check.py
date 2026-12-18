from types import SimpleNamespace

import pytest

from kestrel_sovereign.llm.adapter import LLMResponse
from kestrel_sovereign.llm.output_ceiling import OutputCapReachedError


@pytest.mark.asyncio
async def test_refused_tool_attempt_cannot_be_masked_by_valid_results():
    feature = pytest.importorskip("kestrel_feature_mcp")
    from scripts.release.check_plan_routes import PlanToolCheck

    tools = {tool.name: tool for tool in feature.MCPAgent(SimpleNamespace()).get_tools()}
    check = PlanToolCheck(tools)
    with pytest.raises(RuntimeError, match="unexpected tool"):
        await check.execute("mcp_server_info", {"server_name": "time", "source": "local"})
    with pytest.raises(RuntimeError, match="unexpected tool"):
        await check.execute("mcp_list_servers", {})
    with pytest.raises(RuntimeError, match="Plan did not finish"):
        check.finish(LLMResponse(content=""))
    assert check.receipts == []

    completed = PlanToolCheck(tools)
    await completed.execute("mcp_list_servers", {})
    await completed.execute("mcp_server_info", {"server_name": "time", "source": "local"})
    content = " ".join(completed.receipts)
    with pytest.raises(OutputCapReachedError):
        completed.finish(LLMResponse(content=content, stop_reason="max_tokens"))
    response = LLMResponse(content=content, stop_reason="end_turn")
    assert completed.finish(response) == ["mcp_list_servers", "mcp_server_info"]
    with pytest.raises(RuntimeError, match="unexpected tool"):
        await completed.execute("mcp_list_servers", {})
    with pytest.raises(RuntimeError, match="Plan did not finish"):
        completed.finish(response)
