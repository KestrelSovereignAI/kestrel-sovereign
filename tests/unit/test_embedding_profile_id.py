"""End-to-end tests for #1477 embedding_profile_id stamping + kNN filter.

Covers:
- Deterministic profile id derivation.
- Profile id changes when any input changes (provider, model, dim,
  space_id, normalized).
- ``EmbeddingProfile.profile_id`` is 12 hex chars.
- ``ProviderEmbeddingService.describe()`` builds the right profile
  from capability metadata; returns None when metadata missing.
- ``EmbeddingService.describe()`` (legacy Ollama path) handles the
  two known models + returns None for unknown.
- ``upsert_embedding_profile`` writes the registry row idempotently;
  in-process cache prevents repeat UPSERTs.
- ``cosine_similarity`` length guard returns 0.0 instead of running.

These tests are pure-Python / SQLite — no real DB needed.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest

from kestrel_sovereign.llm.embedding_service import (
    EmbeddingService,
    ProviderEmbeddingService,
    aembed_retrieval_query,
    cosine_similarity,
    derive_embedding_profile,
)
from kestrel_sovereign.storage.sqla.embedding_profile import (
    upsert_embedding_profile,
)


# --- derive_embedding_profile ------------------------------------------------


def test_profile_id_is_deterministic():
    a = derive_embedding_profile(provider="openai", model="text-embedding-3-small", dim=1536)
    b = derive_embedding_profile(provider="openai", model="text-embedding-3-small", dim=1536)
    assert a.profile_id == b.profile_id


def test_profile_id_changes_on_provider_change():
    a = derive_embedding_profile(provider="openai", model="m", dim=768)
    b = derive_embedding_profile(provider="vertex", model="m", dim=768)
    assert a.profile_id != b.profile_id


def test_profile_id_changes_on_model_change():
    a = derive_embedding_profile(provider="openai", model="m1", dim=768)
    b = derive_embedding_profile(provider="openai", model="m2", dim=768)
    assert a.profile_id != b.profile_id


def test_profile_id_changes_on_dim_change():
    a = derive_embedding_profile(provider="openai", model="m", dim=768)
    b = derive_embedding_profile(provider="openai", model="m", dim=1536)
    assert a.profile_id != b.profile_id


def test_profile_id_changes_on_normalized_flag():
    a = derive_embedding_profile(provider="openai", model="m", dim=768, normalized=False)
    b = derive_embedding_profile(provider="openai", model="m", dim=768, normalized=True)
    assert a.profile_id != b.profile_id


def test_profile_id_changes_on_space_id_override():
    """Operators that force-merge two providers must change the id."""
    a = derive_embedding_profile(provider="openai", model="m", dim=768)
    b = derive_embedding_profile(
        provider="openai", model="m", dim=768, space_id="custom-merged-space"
    )
    assert a.profile_id != b.profile_id


def test_profile_id_is_12_hex_chars():
    p = derive_embedding_profile(provider="openai", model="m", dim=768)
    assert len(p.profile_id) == 12
    int(p.profile_id, 16)  # raises if non-hex


def test_derive_rejects_blank_fields():
    with pytest.raises(ValueError):
        derive_embedding_profile(provider="", model="m", dim=768)
    with pytest.raises(ValueError):
        derive_embedding_profile(provider="openai", model="", dim=768)
    with pytest.raises(ValueError):
        derive_embedding_profile(provider="openai", model="m", dim=0)
    with pytest.raises(ValueError):
        derive_embedding_profile(provider="openai", model="m", dim=-1)


def test_derive_space_id_defaults_to_provider_colon_model():
    p = derive_embedding_profile(provider="openai", model="my-model", dim=768)
    assert p.space_id == "openai:my-model"


def test_space_id_override_force_merges_distinct_providers():
    """#1477 codex P2 regression: two profiles with the SAME explicit
    ``space_id`` (override) must hash to the same id even when their
    provider / model labels differ. This is the whole point of the
    override — it tells the system "these two routes wrap the same
    upstream embedding space, treat their rows as compatible."
    """
    a = derive_embedding_profile(
        provider="openai",
        model="text-embedding-3-small",
        dim=1536,
        space_id="upstream-bge-large",
    )
    b = derive_embedding_profile(
        provider="openrouter",
        model="openai/text-embedding-3-small",
        dim=1536,
        space_id="upstream-bge-large",
    )
    assert a.profile_id == b.profile_id, (
        "space_id override must force-merge — same space_id + dim + "
        "normalized → same profile id regardless of provider/model labels."
    )


def test_same_space_id_but_different_dim_yields_different_ids():
    """Dim is part of the hash even under override — vectors of
    different lengths can never live in the same space."""
    a = derive_embedding_profile(provider="openai", model="m", dim=768, space_id="custom")
    b = derive_embedding_profile(provider="openai", model="m", dim=1536, space_id="custom")
    assert a.profile_id != b.profile_id


# --- ProviderEmbeddingService.describe ---------------------------------------


def _stub_provider(*, vendor="openai", model="text-embedding-3-small", dim=1536, **extra):
    return {
        "name": f"{vendor}:api",
        "vendor": vendor,
        "adapter": MagicMock(),
        "client": object(),
        "capabilities": {
            "embedding_model": model,
            "embedding_dim": dim,
            **extra,
        },
    }


def test_provider_embedding_service_describe_uses_capability_metadata():
    svc = ProviderEmbeddingService(_stub_provider())
    profile = svc.describe()
    assert profile is not None
    assert profile.provider == "openai"
    assert profile.model == "text-embedding-3-small"
    assert profile.dim == 1536
    assert profile.normalized is False
    assert profile.space_id == "openai:text-embedding-3-small"


def test_provider_embedding_service_describe_honors_normalized_flag():
    svc = ProviderEmbeddingService(
        _stub_provider(embedding_normalized=True)
    )
    profile = svc.describe()
    assert profile is not None
    assert profile.normalized is True


def test_provider_embedding_service_describe_honors_space_id_override():
    svc = ProviderEmbeddingService(
        _stub_provider(embedding_space_id="upstream-bge-base")
    )
    profile = svc.describe()
    assert profile is not None
    assert profile.space_id == "upstream-bge-base"


def test_provider_embedding_service_describe_returns_none_without_model():
    p = _stub_provider()
    p["capabilities"]["embedding_model"] = None
    svc = ProviderEmbeddingService(p)
    assert svc.describe() is None
    assert svc.current_profile_id() is None


def test_provider_embedding_service_describe_returns_none_without_dim():
    p = _stub_provider()
    p["capabilities"]["embedding_dim"] = None
    svc = ProviderEmbeddingService(p)
    assert svc.describe() is None


def test_provider_embedding_service_falls_back_to_name_when_no_vendor():
    p = _stub_provider()
    del p["vendor"]
    svc = ProviderEmbeddingService(p)
    profile = svc.describe()
    assert profile is not None
    assert profile.provider == "openai:api"  # falls back to ``name``


@pytest.mark.asyncio
async def test_qwen3_query_uses_documented_instruction_format():
    provider = _stub_provider(vendor="ollama", model="qwen3-embedding:0.6b", dim=1024)
    provider["adapter"].aembed = AsyncMock(return_value=[0.1, 0.2])
    service = ProviderEmbeddingService(provider)

    result = await service.aembed_query("unusual aquatic pet")

    assert result == [0.1, 0.2]
    provider["adapter"].aembed.assert_awaited_once_with(
        provider["client"],
        "<Instruct>: Retrieve conversation memories that are relevant to the query\n"
        "<Query>: unusual aquatic pet",
        model="qwen3-embedding:0.6b",
        dimensions=1024,
    )
    assert service.retrieval_similarity_floor() == pytest.approx(0.27)
    assert service.requires_answerability_gate() is True


@pytest.mark.asyncio
async def test_nomic_uses_asymmetric_retrieval_prefixes_and_new_profile():
    provider = _stub_provider(
        vendor="ollama", model="nomic-embed-text", dim=768
    )
    provider["adapter"].aembed = AsyncMock(return_value=[0.1])
    provider["adapter"].aembed_batch = AsyncMock(return_value=[[0.1]])
    service = ProviderEmbeddingService(provider)

    await service.aembed("stored memory")
    await service.aembed_batch(["first", "second"])
    await service.aembed_query("what do I remember?")

    calls = provider["adapter"].aembed.await_args_list
    assert calls[0].args[1] == "search_document: stored memory"
    assert calls[1].args[1] == "search_query: what do I remember?"
    assert provider["adapter"].aembed_batch.await_args.args[1] == [
        "search_document: first",
        "search_document: second",
    ]
    profile = service.describe()
    legacy = derive_embedding_profile(
        provider="ollama", model="nomic-embed-text", dim=768
    )
    assert profile is not None
    assert profile.space_id.endswith("|document=search_document:v1")
    assert profile.profile_id != legacy.profile_id
    assert service.requires_answerability_gate() is True


@pytest.mark.asyncio
async def test_provider_can_declare_server_side_nomic_document_formatting():
    provider = _stub_provider(
        vendor="managed-api", model="nomic-embed-text", dim=768
    )
    provider["capabilities"]["embedding_document_format"] = "raw"
    provider["adapter"].aembed = AsyncMock(return_value=[0.1])
    service = ProviderEmbeddingService(provider)

    await service.aembed("server formats this")

    provider["adapter"].aembed.assert_awaited_once_with(
        provider["client"],
        "server formats this",
        model="nomic-embed-text",
        dimensions=768,
    )
    assert service.describe().space_id == "managed-api:nomic-embed-text"


def test_provider_can_override_answerability_gate_model_default():
    provider = _stub_provider(
        vendor="managed-api", model="nomic-embed-text", dim=768
    )
    provider["capabilities"]["embedding_answerability_gate"] = False

    assert ProviderEmbeddingService(provider).requires_answerability_gate() is False


@pytest.mark.asyncio
async def test_symmetric_model_keeps_retrieval_query_unchanged():
    provider = _stub_provider()
    provider["adapter"].aembed = AsyncMock(return_value=[0.1])
    service = ProviderEmbeddingService(provider)

    await service.aembed_query("literal query")

    provider["adapter"].aembed.assert_awaited_once_with(
        provider["client"],
        "literal query",
        model="text-embedding-3-small",
        dimensions=1536,
    )
    assert service.retrieval_similarity_floor() == 0.0


@pytest.mark.asyncio
async def test_provider_can_disable_qwen_client_side_query_formatting():
    provider = _stub_provider(
        vendor="managed-api",
        model="qwen3-embedding-8b",
        dim=4096,
        embedding_query_format="raw",
        embedding_similarity_floor=0.31,
    )
    provider["adapter"].aembed = AsyncMock(return_value=[0.1])
    service = ProviderEmbeddingService(provider)

    await service.aembed_query("server formats this")

    provider["adapter"].aembed.assert_awaited_once_with(
        provider["client"],
        "server formats this",
        model="qwen3-embedding-8b",
        dimensions=4096,
    )
    assert service.retrieval_similarity_floor() == pytest.approx(0.31)


@pytest.mark.asyncio
async def test_aembed_forwards_pinned_dimension():  # 2371
    # The pinned embedding_dim is half the embedding-space identity
    # (``<model>@<dim>``), so it must ride every embed as the Matryoshka
    # ``dimensions`` param — not be left to the calling path (#2371).
    provider = _stub_provider(dim=768)
    provider["adapter"].aembed = AsyncMock(return_value=[0.1])
    provider["adapter"].aembed_batch = AsyncMock(return_value=[[0.1]])
    service = ProviderEmbeddingService(provider)

    await service.aembed("doc text")
    provider["adapter"].aembed.assert_awaited_once_with(
        provider["client"], "doc text", model="text-embedding-3-small", dimensions=768
    )

    await service.aembed_batch(["a", "b"])
    provider["adapter"].aembed_batch.assert_awaited_once_with(
        provider["client"], ["a", "b"], model="text-embedding-3-small", dimensions=768
    )


@pytest.mark.asyncio
async def test_aembed_omits_dimensions_when_unpinned():  # 2371
    # No pinned dim → no ``dimensions`` kwarg (adapters that don't support the
    # param must not receive it; the model returns its native width).
    provider = _stub_provider()
    provider["capabilities"]["embedding_dim"] = None
    provider["adapter"].aembed = AsyncMock(return_value=[0.1])
    provider["adapter"].aembed_batch = AsyncMock(return_value=[[0.1]])
    service = ProviderEmbeddingService(provider)

    await service.aembed("doc text")
    provider["adapter"].aembed.assert_awaited_once_with(
        provider["client"], "doc text", model="text-embedding-3-small"
    )

    await service.aembed_batch(["a"])
    provider["adapter"].aembed_batch.assert_awaited_once_with(
        provider["client"], ["a"], model="text-embedding-3-small"
    )


# --- EmbeddingService (legacy Ollama) describe --------------------------------


def test_embedding_service_describe_known_model_nomic():
    svc = EmbeddingService.__new__(EmbeddingService)
    svc.model = "nomic-embed-text"
    profile = svc.describe()
    assert profile is not None
    assert profile.provider == "ollama"
    assert profile.dim == 768


def test_embedding_service_describe_known_model_mxbai():
    svc = EmbeddingService.__new__(EmbeddingService)
    svc.model = "mxbai-embed-large"
    profile = svc.describe()
    assert profile is not None
    assert profile.dim == 1024


def test_embedding_service_describe_unknown_model_returns_none():
    svc = EmbeddingService.__new__(EmbeddingService)
    svc.model = "some-custom-model"
    assert svc.describe() is None
    assert svc.current_profile_id() is None


# --- cosine_similarity length guard ------------------------------------------


@pytest.mark.asyncio
async def test_legacy_nomic_service_without_query_api_fails_closed():
    class LegacyNomicService:
        model = "nomic-embed-text"
        aembed = AsyncMock(return_value=[1.0])

    service = LegacyNomicService()

    assert await aembed_retrieval_query(service, "where is the fact?") is None
    service.aembed.assert_not_awaited()


def test_cosine_similarity_mismatched_lengths_returns_zero():
    """#1477 defense-in-depth — mixed-dim vectors must not cosine."""
    assert cosine_similarity([1.0, 0.0], [1.0, 0.0, 0.0]) == 0.0
    assert cosine_similarity([1.0, 0.0, 0.0], [1.0, 0.0]) == 0.0


def test_cosine_similarity_empty_returns_zero():
    assert cosine_similarity([], [1.0]) == 0.0
    assert cosine_similarity([1.0], []) == 0.0
    assert cosine_similarity([], []) == 0.0


def test_cosine_similarity_normal_case():
    assert cosine_similarity([1.0, 0.0], [1.0, 0.0]) == pytest.approx(1.0)
    assert cosine_similarity([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.0)
    assert cosine_similarity([1.0, 0.0], [-1.0, 0.0]) == pytest.approx(-1.0)


# --- upsert_embedding_profile ------------------------------------------------


@pytest.mark.asyncio
async def test_upsert_handles_postgres_dialect():

    db = MagicMock()
    db.backend_type = "postgres"
    db.execute = AsyncMock()

    profile = derive_embedding_profile(provider="openai", model="m", dim=768)
    svc = MagicMock()
    svc.describe = MagicMock(return_value=profile)

    await upsert_embedding_profile(db, svc, profile.profile_id)
    sql = db.execute.call_args.args[0]
    assert "ON CONFLICT" in sql


@pytest.mark.asyncio
async def test_upsert_swallows_failure():
    """A failed upsert must NEVER bubble — registry is operator-visibility-only."""

    db = MagicMock()
    db.backend_type = "sqlite"
    db.execute = AsyncMock(side_effect=RuntimeError("table missing"))

    profile = derive_embedding_profile(provider="openai", model="m", dim=768)
    svc = MagicMock()
    svc.describe = MagicMock(return_value=profile)

    # Must not raise.
    await upsert_embedding_profile(db, svc, profile.profile_id)


@pytest.mark.asyncio
async def test_upsert_skips_when_service_describes_to_none():
    """A service that can't describe itself yields a no-op."""

    db = MagicMock()
    db.backend_type = "sqlite"
    db.execute = AsyncMock()

    svc = MagicMock()
    svc.describe = MagicMock(return_value=None)

    await upsert_embedding_profile(db, svc, "some-id")
    assert db.execute.await_count == 0


@pytest.mark.parametrize(
    "vendor, configured, chosen, expected_model",
    [
        ("ollama", "qwen3-embedding:8b", "qwen3-embedding:0.6b", "qwen3-embedding:0.6b"),
        ("openrouter", "qwen/model-a", "qwen/model-b", "model-b"),
    ],
)
def test_agent_embedding_selection_survives_moving_to_a_different_host(
    vendor, configured, chosen, expected_model
):
    """An agent pin must address the same documents on either host."""
    from kestrel_sovereign.llm.ollama_adapter import OllamaAdapter
    from kestrel_sovereign.llm.openrouter_adapter import OpenRouterAdapter

    adapter_type = {"ollama": OllamaAdapter, "openrouter": OpenRouterAdapter}[vendor]
    shared = adapter_type(embedding_model=configured, embedding_dim=768)
    original = adapter_type(embedding_model=chosen, embedding_dim=768)

    def profile(adapter, model, width, *, declared=None, verified=None):
        capabilities = {"embedding_model": model, "embedding_dim": width}
        if declared:
            capabilities["embedding_space_id"] = declared
        service = ProviderEmbeddingService(
            {
                "adapter": adapter,
                "client": None,
                "vendor": vendor,
                "capabilities": capabilities,
            },
            space_id_override=verified,
        )
        return service.describe()

    before = profile(original, chosen, 768)
    host = profile(shared, configured, 768)
    moved = profile(shared, chosen, 768)
    assert moved == before
    assert moved.space_id == f"{expected_model}@768"
    assert moved.profile_id != host.profile_id
    assert profile(shared, chosen, 512).space_id == f"{expected_model}@512"
    assert profile(shared, chosen, None) is None
    assert profile(shared, None, 768) is None
    assert profile(shared, chosen, 768, declared="explicit").space_id == "explicit"
    assert profile(
        shared, chosen, 768, declared="explicit", verified="verified"
    ).space_id == "verified"
    assert shared.embedding_space_id() == host.space_id
    assert profile(shared, configured, 768) == host
