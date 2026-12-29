"""A retained purge failure must never strand unrelated shutdown owners."""

import asyncio

import pytest

from kestrel_sovereign.execution_custody import (
    ExecutionAuthorityError,
    _explicit_control_chain,
)
from kestrel_sovereign.kestrel_agent import KestrelAgent
from kestrel_sovereign.llm.service import LLMService


@pytest.mark.asyncio
@pytest.mark.parametrize("failure_type", [ExecutionAuthorityError, OSError, asyncio.CancelledError])
async def test_retirement_failure_retained_after_llm_shutdown(tmp_path, failure_type):
    agent = KestrelAgent(
        did="did:test:retirement-failure",
        storage_path=str(tmp_path / "agent.db"),
    )
    service = LLMService(agent_data_dir=tmp_path)
    agent.llm_service = service
    failure = failure_type("retirement preparation failed")
    try:
        assert not service._remote_route_closed
        with pytest.raises(failure_type) as raised:
            await agent.shutdown(_ephemeral_retirement=failure)
        assert service._remote_route_closed
        assert failure in tuple(_explicit_control_chain(raised.value))
    finally:
        await service.close()
