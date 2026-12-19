"""An Ollama route can keep its embedding model loaded between turns (#4578).

Every turn embeds its query. With Ollama's default five-minute keep-alive, a
model shared with other workloads is evicted between turns and the next turn
waits for a reload: measured at 35 s and 242 s on the fleet host on 2026-12-19.
"""

import pytest

from kestrel_sovereign.llm.ollama_adapter import OllamaAdapter
from kestrel_sovereign.llm.provider_registry import ProviderRegistry


class _RecordingClient:
    def __init__(self):
        self.calls = []

    async def embed(self, **kwargs):
        self.calls.append(kwargs)
        inputs = kwargs["input"]
        count = len(inputs) if isinstance(inputs, list) else 1
        return {"embeddings": [[0.1, 0.2]] * count, "prompt_eval_count": 3}


@pytest.mark.asyncio
@pytest.mark.parametrize("keep_alive", ["24h", "1h30m", "0", "-5m", "+24h", ".5h", "2562047h", "1\u00b5s", -1, 3600, 0.5])
async def test_a_configured_keep_alive_rides_every_embedding_request(keep_alive):
    adapter = OllamaAdapter(
        embedding_model="qwen3-embedding:8b", embedding_dim=768, embedding_keep_alive=keep_alive
    )
    client = _RecordingClient()

    await adapter.aembed(client, "one query")
    await adapter.aembed_batch(client, ["a", "b"])

    assert [call["keep_alive"] for call in client.calls] == [keep_alive, keep_alive]
    assert [call["dimensions"] for call in client.calls] == [768, 768]


@pytest.mark.asyncio
async def test_an_unset_keep_alive_leaves_the_server_default():
    adapter = OllamaAdapter(embedding_model="qwen3-embedding:8b", embedding_dim=768)
    client = _RecordingClient()

    await adapter.aembed(client, "one query")
    await adapter.aembed_batch(client, ["a"])

    assert all("keep_alive" not in call for call in client.calls)


# Measured against Ollama on 2026-12-19: "-1" and "3600" as strings are refused
# ("missing unit in duration"); "1h30m", "24h", "0" and the numbers -1 and 3600
# are accepted.
@pytest.mark.parametrize("value", [
    "-1", "3600", "forever", "", "24 hours", "1d", True, [1], {"h": 24},
    float("inf"), float("nan"), "\u0663h", "2562048h", 10**10,
])
def test_a_keep_alive_ollama_would_not_understand_fails_the_route(value):
    with pytest.raises(ValueError, match="embedding_keep_alive"):
        OllamaAdapter(embedding_keep_alive=value)


def test_the_route_setting_reaches_the_adapter():
    registry = ProviderRegistry({})
    info = registry._build_route(
        "ollama", "local", {"local": True},
        {
            "adapter": "OllamaAdapter",
            "host": "http://localhost:11434",
            "model": "auto",
            "embedding_model": "qwen3-embedding:8b",
            "embedding_dim": 768,
            "embedding_keep_alive": "24h",
        },
    )
    assert info is not None
    assert info.adapter._embed_kwargs(None) == {"dimensions": 768, "keep_alive": "24h"}
