"""Host attachment imports use the native file store and document search."""

import asyncio
import hashlib
import json
from base64 import b64encode
from types import SimpleNamespace

import httpx
import pytest
import pytest_asyncio
from fastapi import FastAPI
from itsdangerous import TimestampSigner
from starlette.middleware.sessions import SessionMiddleware

from kestrel_sovereign.endpoints.agent import router
from kestrel_sovereign.features.memory.feature import MemoryFeature
from kestrel_sovereign.llm.embedding_service import (
    DEFAULT_EMBEDDING_BATCH_SIZE,
    ProviderEmbeddingService,
    derive_embedding_profile,
)
from kestrel_sovereign.llm.google_adapter import GoogleAdapter
from kestrel_sovereign.llm.openai_adapter import OpenAIAdapter
from kestrel_sovereign.llm.openrouter_adapter import OpenRouterAdapter
from kestrel_sovereign.llm.vertex_adapter import VertexAIAdapter
from kestrel_sovereign.privacy import PrivacyMode
from kestrel_sovereign.storage.async_rag_store import IndexedChunk


_KEY = "test-document-import-api-key"
_SESSION_KEY = "test-document-import-session-key"
_URL = "/api/agents/kite/api/agent/attachments/import"
_CONTENT = "# Handover\nThe navigation calibration uses a quartz reference. Café records are attached."
_DIGEST = hashlib.sha256(_CONTENT.encode()).hexdigest()
_PROVENANCE = {
    "source": "operations handover",
    "imported_by": "operator",
    "imported_at": "2026-12-20T12:00:00+00:00",
    "source_session_id": "handover-session",
    "marked_imported": True,
}


class DocumentEmbeddings:
    document_batch_size = DEFAULT_EMBEDDING_BATCH_SIZE
    profile = derive_embedding_profile(
        provider="test", model="document-embedding", dim=2
    )

    def __init__(self):
        self.batches = 0
        self.barrier = None

    def describe(self):
        return self.profile

    def current_profile_id(self):
        return self.profile.profile_id if self.profile else None

    async def aembed_batch(self, chunks):
        self.batches += 1
        if self.barrier is not None:
            await asyncio.wait_for(self.barrier.wait(), timeout=5)
        return [[1.0, 0.0] for _ in chunks]

    async def aembed_query(self, _query, *, instruction):
        return [1.0, 0.0]


@pytest_asyncio.fixture
async def document_host(
    native_tool_effect_agent, isolated_process_rate_limiter, monkeypatch
):
    from kestrel_sovereign import server

    agent = await native_tool_effect_agent(did="did:test:document-import")
    memory = MemoryFeature(agent)
    await memory.initialize()
    embeddings = DocumentEmbeddings()
    agent._raw_storage.rag._llm_service = agent.llm_service
    monkeypatch.setattr(agent.llm_service, "get_embedding_service", lambda: embeddings)
    monkeypatch.setattr(server, "get_api_key", lambda: _KEY)
    app = FastAPI()
    app.state.agent_manager = SimpleNamespace(get_agent={"kite": agent}.get)
    app.include_router(router)
    app.add_middleware(server.MultiAgentAgentRoutingMiddleware)
    app.middleware("http")(server.auth_middleware)
    app.add_middleware(SessionMiddleware, secret_key=_SESSION_KEY)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://host.test"
    ) as client:
        yield SimpleNamespace(
            client=client, agent=agent, memory=memory, embeddings=embeddings
        )


async def _upload(
    host, *, content=_CONTENT.encode(), mime="text/markdown", key=_KEY, **provenance
):
    fields = {**_PROVENANCE, **provenance}
    return await host.client.post(
        _URL,
        headers={"X-API-Key": key} if key else {},
        files={"file": ("handover.md", content, mime)},
        data={field: value for field, value in fields.items() if value is not None},
    )


async def test_imported_document_is_found_by_document_search(document_host):
    response = await _upload(document_host)
    assert response.status_code == 200, response.text
    assert response.json() == {"success": True, "hash": _DIGEST, "chunks": 1}

    result = await document_host.memory.search_documents("compass tuning")
    assert [hit["full_content"] for hit in result.data["results"]] == [_CONTENT]


async def test_document_search_returns_import_provenance(document_host):
    response = await _upload(document_host, mime="text/plain")
    assert response.status_code == 200, response.text

    result = await document_host.memory.search_documents("navigation quartz")
    assert [hit["provenance"] for hit in result.data["results"]] == [_PROVENANCE]


@pytest.mark.parametrize("key", [None, "wrong-key"])
async def test_document_import_requires_host_api_key(document_host, key):
    response = await _upload(document_host, key=key)
    assert response.status_code == 401
    assert await document_host.agent.storage.retrieve_file(_DIGEST) is None


async def test_document_import_refuses_an_authenticated_oauth_session(document_host):
    session = b64encode(json.dumps({"user_email": "reader@example.test"}).encode())
    document_host.client.cookies.set(
        "session", TimestampSigner(_SESSION_KEY).sign(session).decode()
    )

    response = await _upload(document_host, key=None)
    assert response.status_code == 403, response.text
    assert "Sovereign API key is required" in response.text
    assert await document_host.agent.storage.retrieve_file(_DIGEST) is None


@pytest.mark.parametrize(
    "service_available", [True, False], ids=["undescribed", "unavailable"]
)
async def test_document_import_refuses_without_an_active_profile(
    document_host,
    service_available,
    monkeypatch,
):
    document_host.embeddings.profile = None
    if not service_available:
        monkeypatch.setattr(
            document_host.agent.llm_service, "get_embedding_service", lambda: None
        )
    response = await _upload(document_host)
    assert response.status_code == 503
    assert "No active embedding profile" in response.text
    assert await document_host.agent.storage.retrieve_file(_DIGEST) is None
    assert document_host.embeddings.batches == 0


async def test_document_import_accepts_provenance_without_a_source_session(
    document_host,
):
    response = await _upload(document_host, source_session_id=None)
    assert response.status_code == 200, response.text

    result = await document_host.memory.search_documents("navigation quartz")
    expected = {
        key: value for key, value in _PROVENANCE.items() if key != "source_session_id"
    }
    assert [hit["provenance"] for hit in result.data["results"]] == [expected]


@pytest.mark.parametrize(
    "mode",
    [PrivacyMode.EPHEMERAL, PrivacyMode.ISOLATED, PrivacyMode.DEIDENTIFIED, PrivacyMode.ANONYMOUS],
)
async def test_document_import_refuses_privacy_modes_that_forbid_verbatim_storage(document_host, mode):
    storage = document_host.agent.storage
    storage.set_privacy_mode(mode)
    response = await _upload(document_host)
    assert response.status_code == 403
    assert "privacy mode forbids" in response.text
    assert await storage.retrieve_file(_DIGEST) is None
    assert document_host.embeddings.batches == 0


async def test_privacy_transition_completes_while_document_embedding_waits(
    document_host, monkeypatch,
):
    agent = document_host.agent
    started, release = asyncio.Event(), asyncio.Event()

    async def blocked_embeddings(chunks):
        started.set()
        await release.wait()
        return [[1.0, 0.0] for _ in chunks]

    async def transition():
        async with agent.privacy_transition():
            agent.storage.set_privacy_mode(PrivacyMode.ISOLATED)

    monkeypatch.setattr(document_host.embeddings, "aembed_batch", blocked_embeddings)
    import_request = asyncio.create_task(_upload(document_host))
    try:
        await asyncio.wait_for(started.wait(), timeout=5)
        await asyncio.wait_for(transition(), timeout=5)
        assert not import_request.done()
    finally:
        release.set()
        response = await import_request

    assert response.status_code == 403, response.text
    assert "privacy mode forbids" in response.text
    assert await agent._raw_storage.retrieve_file(_DIGEST) is None
    assert await agent.storage.retrieve_file(_DIGEST) is None
    assert await agent._raw_storage.rag.get_chunks_for_file(_DIGEST) == []


async def test_document_import_refuses_changed_embedding_profile(document_host, monkeypatch):
    agent = document_host.agent
    replacement = DocumentEmbeddings()
    replacement.profile = derive_embedding_profile(
        provider="test", model="replacement-embedding", dim=2,
    )

    async def embeddings_before_profile_change(chunks):
        monkeypatch.setattr(agent.llm_service, "get_embedding_service", lambda: replacement)
        return [[1.0, 0.0] for _ in chunks]

    monkeypatch.setattr(
        document_host.embeddings, "aembed_batch", embeddings_before_profile_change,
    )
    response = await _upload(document_host)
    assert response.status_code == 503, response.text
    assert "active embedding profile changed" in response.text
    assert await agent._raw_storage.retrieve_file(_DIGEST) is None
    assert await agent._raw_storage.rag.get_chunks_for_file(_DIGEST) == []


async def test_document_import_holds_privacy_gate_during_file_and_index_writes(
    document_host, monkeypatch,
):
    agent = document_host.agent
    gate = agent._get_durable_persistence_gate()
    rag = agent._raw_storage.rag
    store_file = agent.storage.store_file
    store_index = rag.store_precomputed_chunks

    async def guarded_store_file(*args, **kwargs):
        assert gate.locked(), "the imported file write ran outside the privacy gate"
        return await store_file(*args, **kwargs)

    async def guarded_store_index(*args, **kwargs):
        assert gate.locked(), "the imported index write ran outside the privacy gate"
        return await store_index(*args, **kwargs)

    monkeypatch.setattr(agent.storage, "store_file", guarded_store_file)
    monkeypatch.setattr(rag, "store_precomputed_chunks", guarded_store_index)
    response = await _upload(document_host)
    assert response.status_code == 200, response.text


async def test_document_import_indexes_every_chunk_in_bounded_batches(document_host, monkeypatch):
    limit = DEFAULT_EMBEDDING_BATCH_SIZE
    content = "".join(f"{index:04d}".ljust(400, "x") for index in range(limit + 1))
    calls = []

    async def limited_embeddings(chunks):
        if len(chunks) > limit:
            raise ValueError("Too many inputs in one embedding request")
        calls.append(len(chunks))
        return [[float(chunk[:4]), 1.0] for chunk in chunks]

    monkeypatch.setattr(document_host.embeddings, "aembed_batch", limited_embeddings)
    response = await _upload(document_host, content=content.encode())
    assert response.status_code == 200, response.text
    assert response.json()["chunks"] == limit + 1
    assert calls == [limit, 1]
    indexed = await document_host.agent._raw_storage.rag.read_indexed_chunks(
        response.json()["hash"],
    )
    assert [chunk.content for chunk in indexed] == [
        content[start:start + 500] for start in range(0, len(content), 400)
    ]
    assert [chunk.embedding for chunk in indexed] == [
        [float(index), 1.0] for index in range(limit + 1)
    ]
    assert {chunk.profile_id for chunk in indexed} == {document_host.embeddings.current_profile_id()}


@pytest.mark.parametrize(
    "vectors", [[], [[1.0]], [[1.0, float("inf")]], [[1.0, 1e100]], [None]],
    ids=["count", "dimension", "finite", "float32-overflow", "missing"],
)
async def test_document_import_validates_later_batches_before_writing(
    document_host, monkeypatch, vectors,
):
    content = b"x" * 800
    digest = hashlib.sha256(content).hexdigest()

    async def incomplete_embeddings(chunks):
        document_host.embeddings.batches += 1
        if document_host.embeddings.batches == 1:
            return [[1.0, 0.0] for _ in chunks]
        return vectors

    monkeypatch.setattr(document_host.embeddings, "document_batch_size", 1)
    monkeypatch.setattr(document_host.embeddings, "aembed_batch", incomplete_embeddings)
    response = await _upload(document_host, content=content)
    assert response.status_code == 503, response.text
    assert "incomplete document vectors" in response.text
    assert document_host.embeddings.batches == 2
    assert await document_host.agent._raw_storage.retrieve_file(digest) is None


@pytest.mark.parametrize(
    ("adapter", "model", "limit"),
    [
        (OpenAIAdapter, "text-embedding-3-small", 100),
        (OpenRouterAdapter, "openai/text-embedding-3-small", 100),
        (GoogleAdapter, "gemini-embedding-001", 100),
        (GoogleAdapter, "models/gemini-embedding-2", 1),
        (VertexAIAdapter, "text-embedding-005", 5),
        (VertexAIAdapter, "gemini-embedding-001", 1),
    ],
)
def test_document_batch_size_honors_provider_request_limits(adapter, model, limit):
    # The batch limit uses only the adapter type and requested model.
    service = ProviderEmbeddingService({
        "adapter": adapter.__new__(adapter), "client": object(),
        "capabilities": {"embedding_model": model, "embedding_dim": 768},
    })
    assert service.document_batch_size == limit


@pytest.mark.parametrize(
    ("content", "mime", "reason"),
    [
        (b"%PDF-1.7", "application/pdf", "accepts UTF-8 text or Markdown"),
        (b"\xff\xfe", "text/plain", "requires valid UTF-8 text"),
        (b"text\x00binary", "text/plain", "binary control characters"),
        (b" \r\n", "text/plain", "requires nonempty text"),
    ],
    ids=["pdf", "invalid-utf8", "binary-controls", "blank"],
)
async def test_document_import_refuses_invalid_content(
    document_host, content, mime, reason
):
    response = await _upload(document_host, content=content, mime=mime)
    assert response.status_code == 400, response.text
    assert reason in response.text
    digest = hashlib.sha256(content).hexdigest()
    assert await document_host.agent.storage.retrieve_file(digest) is None
    assert document_host.embeddings.batches == 0


async def test_document_import_refuses_oversize_input(document_host):
    content = b"x" * (10 * 1024 * 1024 + 1)
    response = await _upload(document_host, content=content, mime="text/plain")
    assert response.status_code == 400, response.text
    assert "File too large" in response.text
    assert (
        await document_host.agent.storage.retrieve_file(
            hashlib.sha256(content).hexdigest()
        )
        is None
    )
    assert document_host.embeddings.batches == 0


#: One value per refused range, and both ends of each. A newline is only
#: possible in a form field: in a filename it would end the part's header.
_CONTROL_VALUES = {
    "nul": "a\x00b", "tab": "tab\there", "esc": "esc\x1b[31m", "c0-last": "us\x1f",
    "del": "del\x7f", "c1": "c1\x80", "c1-last": "c1-end\x9f",
    "line-separator": "sep\u2028line", "paragraph-separator": "para\u2029sep",
    "bidi-embedding": "embed\u202aed", "bidi-override": "rtl\u202eoverride",
    "bidi-isolate": "isolate\u2066start", "bidi-isolate-end": "isolate\u2069end",
}
_FIELD_CONTROL_VALUES = {**_CONTROL_VALUES, "newline": "two\nlines"}


def _multipart_with_raw_filename(filename: str) -> tuple[bytes, str]:
    """A multipart body whose file part carries ``filename`` byte for byte.
    httpx percent-encodes control characters in a filename, so a test that
    used it would never send one; another client may."""
    boundary = "kestrel-import-test-boundary"
    body = bytearray()
    for name, value in _PROVENANCE.items():
        body += (
            f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n'
            f"{str(value).lower() if isinstance(value, bool) else value}\r\n"
        ).encode()
    body += f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="'.encode()
    body += filename.encode() + b'"\r\nContent-Type: text/markdown\r\n\r\n'
    body += _CONTENT.encode() + f"\r\n--{boundary}--\r\n".encode()
    return bytes(body), f"multipart/form-data; boundary={boundary}"


@pytest.mark.parametrize(
    "value", list(_CONTROL_VALUES.values()), ids=list(_CONTROL_VALUES)
)
async def test_document_import_refuses_a_control_character_in_the_filename(
    document_host, value
):
    """The filename is stored as the document's name beside its provenance."""
    body, content_type = _multipart_with_raw_filename(f"{value}.md")
    response = await document_host.client.post(
        _URL, headers={"X-API-Key": _KEY, "Content-Type": content_type}, content=body,
    )
    assert response.status_code == 400, response.text
    assert "filename must be one line of text without control characters" in response.text
    assert await document_host.agent.storage.retrieve_file(_DIGEST) is None
    assert document_host.embeddings.batches == 0


async def test_a_raw_filename_body_is_accepted_when_the_name_is_clean(document_host):
    """The raw body above is a well-formed import: only the name refuses it."""
    body, content_type = _multipart_with_raw_filename("handover.md")
    response = await document_host.client.post(
        _URL, headers={"X-API-Key": _KEY, "Content-Type": content_type}, content=body,
    )
    assert response.status_code == 200, response.text


@pytest.mark.parametrize("field", ["source", "imported_by", "source_session_id"])
@pytest.mark.parametrize(
    "value", list(_FIELD_CONTROL_VALUES.values()), ids=list(_FIELD_CONTROL_VALUES)
)
async def test_document_import_refuses_a_control_character_in_provenance(
    document_host, field, value
):
    """#4630: a provenance field is one line of visible text. A NUL stored on
    SQLite is refused by Postgres jsonb, which would then refuse every later
    import of the same bytes; the rest would reach tool results raw."""
    response = await _upload(document_host, **{field: value})
    assert response.status_code == 400, response.text
    assert f"{field} must be one line of text without control characters" in response.text
    assert await document_host.agent.storage.retrieve_file(_DIGEST) is None
    assert document_host.embeddings.batches == 0


async def test_document_import_keeps_non_ascii_provenance(document_host):
    """The refusal is of controls, not of text outside ASCII."""
    response = await _upload(document_host, source="caf\u00e9 \u4e2d\u6587 notes", mime="text/plain")
    assert response.status_code == 200, response.text


async def test_document_import_rejects_false_import_marker(document_host):
    response = await _upload(document_host, marked_imported=False)
    assert response.status_code == 400
    assert "marked_imported must be true" in response.text
    assert await document_host.agent.storage.retrieve_file(_DIGEST) is None


async def test_document_reimport_is_idempotent_and_keeps_first_provenance(
    document_host,
):
    attachment = await document_host.client.post(
        _URL.removesuffix("/import"),
        files={"file": ("ordinary.txt", _CONTENT.encode(), "text/plain")},
        headers={"X-API-Key": _KEY},
    )
    first = await _upload(document_host)
    second = await _upload(document_host, imported_by="second operator")
    for response in (attachment, first, second):
        assert response.status_code == 200, response.text
        assert response.json()["hash"] == _DIGEST
    assert first.json() == second.json()
    attachment = await document_host.client.post(
        _URL.removesuffix("/import"),
        files={"file": ("ordinary-again.txt", _CONTENT.encode(), "text/plain")},
        headers={"X-API-Key": _KEY},
    )
    assert attachment.status_code == 200, attachment.text
    assert document_host.embeddings.batches == 1
    result = await document_host.memory.search_documents("navigation quartz")
    assert [hit["provenance"] for hit in result.data["results"]] == [_PROVENANCE]


async def test_document_reimport_recovers_partial_index(document_host):
    rag = document_host.agent._raw_storage.rag
    first = await _upload(document_host)
    assert first.status_code == 200, first.text
    await rag.store_precomputed_chunks(_DIGEST, [IndexedChunk(_CONTENT[:20])])
    resumed = await _upload(document_host, imported_by="retry operator")
    assert resumed.status_code == 200, resumed.text
    assert resumed.json()["hash"] == _DIGEST
    assert await rag.get_chunks_for_file(_DIGEST) == [_CONTENT]
    result = await document_host.memory.search_documents("navigation quartz")
    assert [hit["provenance"] for hit in result.data["results"]] == [_PROVENANCE]


async def test_concurrent_document_imports_share_one_index(document_host):
    document_host.embeddings.barrier = asyncio.Barrier(2)
    responses = await asyncio.gather(_upload(document_host), _upload(document_host))
    for response in responses:
        assert response.status_code == 200, response.text
        assert response.json() == {"success": True, "hash": _DIGEST, "chunks": 1}
    rag = document_host.agent._raw_storage.rag
    assert await rag.get_chunks_for_file(_DIGEST) == [_CONTENT]


async def test_document_import_rolls_back_an_incomplete_vector_write(
    document_host, monkeypatch
):
    rag = document_host.agent._raw_storage.rag

    async def omit_vector(*_args):
        pass

    with monkeypatch.context() as mutation:
        mutation.setattr(rag, "_write_embedding_vec", omit_vector)
        failed = await _upload(document_host)

    assert failed.status_code == 503, failed.text
    assert "Document vectors could not be stored" in failed.text
    assert await rag.get_chunks_for_file(_DIGEST) == []
    resumed = await _upload(document_host)
    assert resumed.status_code == 200, resumed.text
    assert await rag.get_chunks_for_file(_DIGEST) == [_CONTENT]
