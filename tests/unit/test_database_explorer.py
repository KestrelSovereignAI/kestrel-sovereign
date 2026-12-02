"""Security regressions for the read-only database explorer."""

import json
import sqlite3
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from kestrel_sovereign.endpoints.database import (
    ALLOWED_TABLES,
    list_database_tables,
    query_database_table,
)
from kestrel_sovereign.endpoints.memories import (
    delete_memory,
    get_memory_detail,
)
from kestrel_sovereign.endpoints.files import check_file, serve_file
from kestrel_sovereign.endpoints.sovereignty import get_storage_stats
from kestrel_sovereign.storage.async_graph_store import AsyncGraphStore, GraphNode
from kestrel_sovereign.storage.async_storage import AsyncStorage
from kestrel_sovereign.storage.db import TransactionError
from kestrel_sovereign.storage.privacy_wrapper import PrivacyEnforcingStorage
from kestrel_sovereign.privacy import PrivacyMode


def _request(storage, agent_id=None):
    agent = SimpleNamespace(storage=storage)
    if agent_id is not None:
        agent.agent_id = agent_id
    return SimpleNamespace(state=SimpleNamespace(agent=agent))


def _database_request(storage, agent_id):
    """Model the production endpoint contract with a tenant-bound facade."""
    bound_storage = SimpleNamespace(
        db=storage.db,
        agent_id=agent_id,
        privacy_config=getattr(storage, "privacy_config", None),
    )
    return _request(bound_storage, agent_id)


@pytest.mark.asyncio
async def test_shared_database_scopes_authorized_rows_and_blocks_documents(tmp_path):
    """Two agent consoles cannot cross either scoped or unowned boundaries."""
    storage = await AsyncStorage.create_sqlite(str(tmp_path / "shared.db"))
    agent_a = "did:test:agent-a"
    agent_b = "did:test:agent-b"
    hostile = '<img src=x onerror="globalThis.databaseXssExecuted = true">'
    unicode_long = "漢字🦅 café — Δοκιμή " * 40

    try:
        await storage.db.execute_many(
            """
            INSERT INTO conversation_history (agent_id, role, content, metadata)
            VALUES (?, ?, ?, ?)
            """,
            [
                (agent_a, "user", hostile, "{}"),
                (agent_a, "assistant", unicode_long, "{}"),
                (agent_b, "user", "agent-b-private-message", "{}"),
            ],
        )
        await storage.db.execute_many(
            """
            INSERT INTO graph_nodes (node_id, node_type, label, properties)
            VALUES (?, ?, ?, ?)
            """,
            [
                (agent_a, "agent", "Agent A", "{}"),
                ("node-a", "concept", "agent-a-node", f'{{"agent_id":"{agent_a}"}}'),
                (agent_b, "agent", "Agent B", "{}"),
                ("node-b", "concept", "agent-b-node", f'{{"agent_id":"{agent_b}"}}'),
            ],
        )
        await storage.db.execute_many(
            """
            INSERT INTO graph_edges (source_id, target_id, label, properties)
            VALUES (?, ?, ?, ?)
            """,
            [
                (agent_a, "node-a", "has_avatar", "{}"),
                (
                    agent_a,
                    "node-b",
                    "cross-tenant",
                    '{"secret":"agent-b-edge-payload"}',
                ),
            ],
        )
        await storage.db.execute_many(
            "INSERT INTO graph_node_owners (node_id, agent_id) VALUES (?, ?)",
            [
                (agent_a, agent_a),
                ("node-a", agent_a),
                (agent_b, agent_b),
                ("node-b", agent_b),
            ],
        )
        await storage.db.execute(
            """
            INSERT INTO graph_edge_owners
                (source_id, target_id, label, agent_id)
            VALUES (?, ?, ?, ?)
            """,
            (agent_a, "node-a", "has_avatar", agent_a),
        )
        await storage.db.execute(
            "INSERT INTO document_chunks (file_hash, content) VALUES (?, ?)",
            ("shared-file-hash", "unowned imported document text"),
        )

        result_a = await query_database_table(
            _database_request(storage, agent_a),
            "conversation_history",
            limit=50,
            offset=0,
            search=None,
        )
        assert result_a["total_rows"] == 2
        assert {row["agent_id"] for row in result_a["rows"]} == {agent_a}
        assert hostile in {row["content"] for row in result_a["rows"]}
        rendered_long = next(
            row["content"] for row in result_a["rows"] if row["role"] == "assistant"
        )
        assert rendered_long == unicode_long[:500] + "..."

        result_b = await query_database_table(
            _database_request(storage, agent_b),
            "conversation_history",
            limit=50,
            offset=0,
            search=None,
        )
        assert [row["content"] for row in result_b["rows"]] == [
            "agent-b-private-message"
        ]

        graph_a = await query_database_table(
            _database_request(storage, agent_a),
            "graph_nodes",
            limit=50,
            offset=0,
            search=None,
        )
        graph_b = await query_database_table(
            _database_request(storage, agent_b),
            "graph_nodes",
            limit=50,
            offset=0,
            search=None,
        )
        assert {row["label"] for row in graph_a["rows"]} == {
            "Agent A",
            "agent-a-node",
        }
        assert {row["label"] for row in graph_b["rows"]} == {
            "Agent B",
            "agent-b-node",
        }

        edges_a = await query_database_table(
            _database_request(storage, agent_a),
            "graph_edges",
            limit=50,
            offset=0,
            search=None,
        )
        assert [row["label"] for row in edges_a["rows"]] == ["has_avatar"]
        assert "node-b" not in repr(edges_a)
        assert "agent-b-edge-payload" not in repr(edges_a)

        listing = await list_database_tables(_database_request(storage, agent_a))
        chunks = next(
            table for table in listing["tables"] if table["name"] == "document_chunks"
        )
        edge_table = next(
            table for table in listing["tables"] if table["name"] == "graph_edges"
        )
        assert edge_table["row_count"] == 1
        assert chunks["queryable"] is False
        assert chunks["row_count"] == -1
        assert listing["db_size"] == -1
        assert listing["db_path"] is None
        assert str(tmp_path / "shared.db") not in repr(listing)

        for document_table in ("documents", "document_chunks", "fts_documents"):
            assert document_table not in ALLOWED_TABLES
            for agent_id in (agent_a, agent_b):
                with pytest.raises(HTTPException) as exc_info:
                    await query_database_table(
                        _database_request(storage, agent_id),
                        document_table,
                        limit=50,
                        offset=0,
                        search=None,
                    )
                assert exc_info.value.status_code == 403
    finally:
        await storage.close()


@pytest.mark.asyncio
async def test_legacy_graph_ownership_backfill_is_precise_and_idempotent(tmp_path):
    """Legacy message/governance edges survive without admitting cross-links."""
    db_path = tmp_path / "legacy-graph.db"
    agent_a = "did:test:legacy-a"
    agent_b = "did:test:legacy-b"
    constitution_hash = "constitution-hash-a"
    message_a = f"message:{agent_a}:m-1"
    concept_a = f"concept:{agent_a}:mom"
    concept_b = f"concept:{agent_b}:secret"
    parent = "did:test:legacy-parent"

    with sqlite3.connect(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE graph_nodes (
                node_id TEXT PRIMARY KEY,
                node_type TEXT NOT NULL,
                label TEXT NOT NULL,
                properties TEXT
            );
            CREATE TABLE graph_edges (
                source_id TEXT NOT NULL,
                target_id TEXT NOT NULL,
                label TEXT NOT NULL,
                properties TEXT,
                PRIMARY KEY (source_id, target_id, label)
            );
            """
        )
        conn.executemany(
            "INSERT INTO graph_nodes VALUES (?, ?, ?, ?)",
            [
                (
                    agent_a,
                    "agent",
                    "legacy-a-root",
                    json.dumps({"constitution_hash": constitution_hash}),
                ),
                (agent_b, "agent", "legacy-b-root", "{}"),
                (
                    constitution_hash,
                    "document",
                    "KESTREL_CONSTITUTION",
                    "{}",
                ),
                (message_a, "message", "legacy-message", "{}"),
                (
                    concept_a,
                    "concept",
                    "mom",
                    json.dumps({"agent_id": agent_a}),
                ),
                (
                    concept_b,
                    "concept",
                    "foreign-secret",
                    json.dumps({"agent_id": agent_b}),
                ),
            ],
        )
        conn.executemany(
            "INSERT INTO graph_edges VALUES (?, ?, ?, ?)",
            [
                (message_a, concept_a, "mentions", "{}"),
                (
                    message_a,
                    concept_b,
                    "cross_tenant",
                    json.dumps({"secret": "must-not-leak"}),
                ),
                (agent_a, constitution_hash, "governed_by", "{}"),
                (agent_a, parent, "spawned_by", '{"purpose":"legacy-child"}'),
            ],
        )

    storage = await AsyncStorage.create_sqlite(str(db_path))
    try:
        request = _database_request(storage, agent_a)
        nodes = await query_database_table(
            request, "graph_nodes", limit=50, offset=0, search=None
        )
        assert {row["label"] for row in nodes["rows"]} == {
            "KESTREL_CONSTITUTION",
            "legacy-a-root",
            "legacy-message",
            "mom",
        }

        edges = await query_database_table(
            request, "graph_edges", limit=50, offset=0, search=None
        )
        assert {row["label"] for row in edges["rows"]} == {
            "mentions",
            "governed_by",
            "spawned_by",
        }
        assert concept_b not in repr(edges)
        assert "must-not-leak" not in repr(edges)

        episode_id = "legacy-episode-a"
        await storage.db.execute(
            """
            INSERT INTO memory_episodes (id, agent_id, title)
            VALUES (?, ?, ?)
            """,
            (episode_id, agent_a, "legacy episode"),
        )
        await storage.db.execute(
            "INSERT INTO graph_nodes VALUES (?, ?, ?, ?)",
            (episode_id, "episode", "legacy-episode-node", "{}"),
        )
        await storage.db.execute(
            "INSERT INTO graph_edges (source_id, target_id, label, properties) "
            "VALUES (?, ?, ?, ?)",
            (agent_a, episode_id, "remembers", "{}"),
        )
        await storage.db._backfill_graph_ownership()
        backfilled_edges = await query_database_table(
            request, "graph_edges", limit=50, offset=0, search=None
        )
        assert {row["label"] for row in backfilled_edges["rows"]} == {
            "governed_by",
            "mentions",
            "remembers",
            "spawned_by",
        }
        node_owner_count = await storage.db.fetchone(
            "SELECT COUNT(*) FROM graph_node_owners WHERE agent_id = ?",
            (agent_a,),
        )
        edge_owner_count = await storage.db.fetchone(
            "SELECT COUNT(*) FROM graph_edge_owners WHERE agent_id = ?",
            (agent_a,),
        )
        assert node_owner_count[0] == 5
        assert edge_owner_count[0] == 4
    finally:
        await storage.close()


@pytest.mark.asyncio
async def test_legacy_shared_constitution_backfill_keeps_each_file_capability(
    tmp_path,
):
    """Every canonical root anchoring shared legacy bytes retains its own read grant."""
    storage = await AsyncStorage.create_sqlite(str(tmp_path / "legacy-shared.db"))
    agent_a = "did:test:legacy-constitution-a"
    agent_b = "did:test:legacy-constitution-b"
    constitution_hash = "legacy-shared-constitution"

    try:
        await storage.db.execute_many(
            "INSERT INTO graph_nodes (node_id, node_type, label, properties) "
            "VALUES (?, ?, ?, ?)",
            [
                (
                    agent_a,
                    "agent",
                    "A",
                    json.dumps({"constitution_hash": constitution_hash}),
                ),
                (
                    agent_b,
                    "agent",
                    "B",
                    json.dumps({"constitution_hash": constitution_hash}),
                ),
                (
                    constitution_hash,
                    "document",
                    "KESTREL_CONSTITUTION",
                    "{}",
                ),
            ],
        )
        await storage.db.execute_many(
            "INSERT INTO graph_edges (source_id, target_id, label, properties) "
            "VALUES (?, ?, ?, ?)",
            [
                (agent_a, constitution_hash, "governed_by", "{}"),
                (agent_b, constitution_hash, "governed_by", "{}"),
            ],
        )
        await storage.db.execute(
            "INSERT INTO files (content_hash, original_name, content, metadata) "
            "VALUES (?, ?, ?, ?)",
            (constitution_hash, "legacy.md", b"shared constitution", "{}"),
        )

        await storage.db._backfill_graph_ownership()
        await storage.db._backfill_file_ownership()

        assert await storage.db.fetchall(
            "SELECT agent_id FROM file_owners WHERE content_hash = ? "
            "ORDER BY agent_id",
            (constitution_hash,),
        ) == [(agent_a,), (agent_b,)]
    finally:
        await storage.close()


@pytest.mark.asyncio
async def test_shared_constitution_node_and_each_governed_edge_are_owned(tmp_path):
    """Content-addressed nodes can be shared without sharing private edges."""
    storage = await AsyncStorage.create_sqlite(str(tmp_path / "shared-graph.db"))
    agent_a = "did:test:constitution-a"
    agent_b = "did:test:constitution-b"
    constitution_hash = "same-constitution-hash"
    graph_a = AsyncGraphStore(storage.db, agent_id=agent_a)
    graph_b = AsyncGraphStore(storage.db, agent_id=agent_b)

    try:
        # Production stores the content reference before adding its document
        # node.  Both tenants possess the same bytes, so both references are
        # authorized to share the immutable content-addressed graph node.
        await storage.db.execute(
            "INSERT INTO files VALUES (?, 'constitution.md', ?, '{}')",
            (constitution_hash, b"same constitution"),
        )
        await storage.db.execute_many(
            "INSERT INTO file_owners VALUES (?, ?, 'constitution.md', '{}')",
            [
                (constitution_hash, agent_a),
                (constitution_hash, agent_b),
            ],
        )
        document = GraphNode(
            constitution_hash,
            "document",
            "KESTREL_CONSTITUTION",
            {
                "hash": constitution_hash,
                "type": "Constitution",
                "created_at": "2026-01-01T00:00:00+00:00",
            },
        )
        await graph_a.add_node(document)
        await graph_a.add_node(
            GraphNode(
                agent_a,
                "agent",
                "agent-a",
                {"constitution_hash": constitution_hash},
            )
        )
        await graph_a.add_edge(agent_a, constitution_hash, "governed_by")

        await graph_b.add_node(
            GraphNode(
                constitution_hash,
                "document",
                "KESTREL_CONSTITUTION",
                {
                    "hash": constitution_hash,
                    "type": "Constitution",
                    "created_at": "2026-02-01T00:00:00+00:00",
                },
            )
        )
        await graph_b.add_node(
            GraphNode(
                agent_b,
                "agent",
                "agent-b",
                {"constitution_hash": constitution_hash},
            )
        )
        await graph_b.add_edge(agent_b, constitution_hash, "governed_by")

        stored_document = await graph_a.get_node(constitution_hash)
        assert stored_document.properties["created_at"] == (
            "2026-01-01T00:00:00+00:00"
        )
        with pytest.raises(TransactionError, match="owned by another agent"):
            await graph_b.add_node(
                GraphNode(
                    constitution_hash,
                    "document",
                    "tampered-label",
                    {"hash": constitution_hash},
                )
            )

        for agent_id, own_source, foreign_source in (
            (agent_a, agent_a, agent_b),
            (agent_b, agent_b, agent_a),
        ):
            nodes = await query_database_table(
                _database_request(storage, agent_id),
                "graph_nodes",
                limit=50,
                offset=0,
                search=None,
            )
            assert constitution_hash in {row["node_id"] for row in nodes["rows"]}

            edges = await query_database_table(
                _database_request(storage, agent_id),
                "graph_edges",
                limit=50,
                offset=0,
                search=None,
            )
            assert [(row["source_id"], row["label"]) for row in edges["rows"]] == [
                (own_source, "governed_by")
            ]
            assert foreign_source not in repr(edges)
    finally:
        await storage.close()


@pytest.mark.asyncio
async def test_graph_and_file_backfills_never_grant_a_later_node_owner(tmp_path):
    """Restart inference handles only unowned legacy rows, never live grants."""
    db_path = str(tmp_path / "no-retroactive-grants.db")
    agent_a = "did:test:backfill-a"
    agent_b = "did:test:backfill-b"
    storage_a = AsyncStorage(db_path, agent_id=agent_a)
    storage_b = AsyncStorage(db_path, agent_id=agent_b)
    await storage_a.initialize()
    await storage_b.initialize()

    try:
        first = GraphNode("shared:backfill:first", "concept", "first", {})
        second = GraphNode("shared:backfill:second", "concept", "second", {})
        await storage_a.graph.add_node(first)
        await storage_a.graph.add_node(second)
        # Model a legacy shared-node ledger directly. New bound writers may no
        # longer acquire arbitrary foreign nodes by replaying their payload.
        await storage_a.db.execute_many(
            "INSERT INTO graph_node_owners (node_id, agent_id) VALUES (?, ?)",
            [(first.node_id, agent_b), (second.node_id, agent_b)],
        )
        await storage_a.graph.add_edge(first.node_id, second.node_id, "private-a")

        content = b"agent-a private file"
        content_hash = await storage_a.store_file(content, "private-a.txt")
        document = GraphNode(
            content_hash,
            "document",
            "private-a.txt",
            {"hash": content_hash},
        )
        await storage_a.graph.add_node(document)
        # Replaying a foreign document reference is not authority to acquire
        # either its graph metadata or its bytes.
        with pytest.raises(TransactionError, match="owned by another agent"):
            await storage_b.graph.add_node(document)
        with pytest.raises(TransactionError, match="owned by another agent"):
            await storage_b.graph.add_node(
                GraphNode(
                    content_hash,
                    "document",
                    "private-a.txt",
                    {"hash": content_hash, "created_at": "later"},
                )
            )

        await storage_a.db._backfill_graph_ownership()
        await storage_a.db._backfill_file_ownership()

        edge_owners = await storage_a.db.fetchall(
            "SELECT agent_id FROM graph_edge_owners "
            "WHERE source_id = ? AND target_id = ? AND label = ?",
            (first.node_id, second.node_id, "private-a"),
        )
        assert edge_owners == [(agent_a,)]
        file_owners = await storage_a.db.fetchall(
            "SELECT agent_id FROM file_owners WHERE content_hash = ?",
            (content_hash,),
        )
        assert file_owners == [(agent_a,)]
        assert await storage_b.retrieve_file(content_hash) is None
    finally:
        await storage_a.close()
        await storage_b.close()


@pytest.mark.asyncio
async def test_legacy_backfills_leave_ambiguous_file_and_chunks_unowned(tmp_path):
    """Shared or orphan graph nodes are not proof of legacy byte custody."""
    import hashlib

    agent_a = "did:test:ambiguous-a"
    agent_b = "did:test:ambiguous-b"
    storage_a = AsyncStorage(str(tmp_path / "ambiguous.db"), agent_id=agent_a)
    storage_b = AsyncStorage(str(tmp_path / "ambiguous.db"), agent_id=agent_b)
    await storage_a.initialize()
    await storage_b.initialize()
    content = b"ambiguous legacy body"
    content_hash = hashlib.sha256(content).hexdigest()
    orphan_content = b"foreign bytes named by one hostile graph node"
    orphan_hash = hashlib.sha256(orphan_content).hexdigest()

    try:
        await storage_a.db.execute(
            "INSERT INTO files (content_hash, original_name, content, metadata) "
            "VALUES (?, ?, ?, ?)",
            (content_hash, "legacy.txt", content, "{}"),
        )
        await storage_a.db.execute(
            "INSERT INTO graph_nodes (node_id, node_type, label, properties) "
            "VALUES (?, 'document', 'legacy.txt', ?)",
            (content_hash, json.dumps({"hash": content_hash})),
        )
        await storage_a.db.execute_many(
            "INSERT INTO graph_node_owners (node_id, agent_id) VALUES (?, ?)",
            [(content_hash, agent_a), (content_hash, agent_b)],
        )
        await storage_a.db.execute(
            "INSERT INTO document_chunks (file_hash, content) VALUES (?, ?)",
            (content_hash, "legacy-derived-secret"),
        )
        await storage_a.db.execute(
            "INSERT INTO files (content_hash, original_name, content, metadata) "
            "VALUES (?, ?, ?, ?)",
            (orphan_hash, "victim.txt", orphan_content, "{}"),
        )
        await storage_a.db.execute(
            "INSERT INTO graph_nodes (node_id, node_type, label, properties) "
            "VALUES (?, 'document', 'guessed-hash', ?)",
            (orphan_hash, json.dumps({"hash": orphan_hash})),
        )
        await storage_a.db.execute(
            "INSERT INTO graph_node_owners (node_id, agent_id) VALUES (?, ?)",
            (orphan_hash, agent_a),
        )

        await storage_a.db._backfill_file_ownership()
        await storage_a.db._backfill_document_chunk_ownership()

        assert await storage_a.retrieve_file(content_hash) is None
        assert await storage_b.retrieve_file(content_hash) is None
        assert await storage_a.retrieve_file(orphan_hash) is None
        assert await storage_a.rag.get_chunks_for_file(content_hash) == []
        assert await storage_b.rag.get_chunks_for_file(content_hash) == []
        assert await storage_a.db.fetchall(
            "SELECT agent_id FROM file_owners WHERE content_hash = ?",
            (content_hash,),
        ) == []
        assert await storage_a.db.fetchall(
            "SELECT agent_id FROM document_chunk_owners",
        ) == []
    finally:
        await storage_a.close()
        await storage_b.close()


@pytest.mark.asyncio
async def test_shared_file_owners_keep_chunk_plaintext_private(tmp_path):
    """Content deduplication never merges tenant-authored RAG plaintext."""
    agent_a = "did:test:chunk-owner-a"
    agent_b = "did:test:chunk-owner-b"
    storage_a = AsyncStorage(str(tmp_path / "shared-chunks.db"), agent_id=agent_a)
    storage_b = AsyncStorage(str(tmp_path / "shared-chunks.db"), agent_id=agent_b)
    await storage_a.initialize()
    await storage_b.initialize()

    try:
        content = b"identical shared file bytes"
        hash_a = await storage_a.store_file(content, "a.txt")
        hash_b = await storage_b.store_file(content, "b.txt")
        assert hash_a == hash_b

        await storage_a.rag.chunk_document(
            hash_a, "agent-a-private-annotation", compute_embeddings=False
        )
        await storage_b.rag.chunk_document(
            hash_b, "agent-b-private-annotation", compute_embeddings=False
        )
        await storage_a.db.execute(
            "INSERT INTO document_chunks (file_hash, content) VALUES (?, ?)",
            (hash_a, "ambiguous-ownerless-legacy-chunk"),
        )

        assert await storage_a.rag.get_chunks_for_file(hash_a) == [
            "agent-a-private-annotation"
        ]
        assert await storage_b.rag.get_chunks_for_file(hash_b) == [
            "agent-b-private-annotation"
        ]
        assert await storage_a.db.fetchone(
            "SELECT 1 FROM document_chunks "
            "WHERE file_hash = ? AND content = ?",
            (hash_a, "ambiguous-ownerless-legacy-chunk"),
        ) == (1,)
        assert await storage_a.rag._search_by_like("agent-b-private") == []
        assert await storage_b.rag._search_by_like("agent-a-private") == []

        await storage_a.rag.delete_chunks_for_file(hash_a)
        assert await storage_a.rag.get_chunks_for_file(hash_a) == []
        assert await storage_b.rag.get_chunks_for_file(hash_b) == [
            "agent-b-private-annotation"
        ]
        assert await storage_a.db.fetchone(
            "SELECT 1 FROM document_chunks "
            "WHERE file_hash = ? AND content = ?",
            (hash_a, "ambiguous-ownerless-legacy-chunk"),
        ) == (1,)
    finally:
        await storage_a.close()
        await storage_b.close()


@pytest.mark.asyncio
async def test_graph_replay_cannot_acquire_foreign_nodes_or_edges(tmp_path):
    """Guessing canonical graph payloads never creates an ownership witness."""
    agent_a = "did:test:graph-replay-a"
    agent_b = "did:test:graph-replay-b"
    storage_a = AsyncStorage(str(tmp_path / "graph-replay.db"), agent_id=agent_a)
    storage_b = AsyncStorage(str(tmp_path / "graph-replay.db"), agent_id=agent_b)
    await storage_a.initialize()
    await storage_b.initialize()

    try:
        private = GraphNode("concept:private", "concept", "private", {})
        await storage_a.graph.add_node(private)
        with pytest.raises(TransactionError, match="owned by another agent"):
            await storage_b.graph.add_node(private)

        left = GraphNode("concept:shared-left", "concept", "left", {})
        right = GraphNode("concept:shared-right", "concept", "right", {})
        await storage_a.graph.add_node(left)
        await storage_a.graph.add_node(right)
        await storage_a.db.execute_many(
            "INSERT INTO graph_node_owners (node_id, agent_id) VALUES (?, ?)",
            [(left.node_id, agent_b), (right.node_id, agent_b)],
        )
        await storage_a.graph.add_edge(left.node_id, right.node_id, "private")
        with pytest.raises(TransactionError, match="owned by another agent"):
            await storage_b.graph.add_edge(left.node_id, right.node_id, "private")

        # The constitution anchor is a *fleet-shared* shape (#2890/#2893): two
        # agents that each possess the bytes are meant to co-own one row, so
        # "B cannot touch A's anchor" is not the guarantee here and has not been
        # since #2890 — B stores the same file two lines up, which is precisely
        # what earns it a place on that row.
        #
        # What this case pins is the part that still holds: A cannot put private
        # metadata on such a node in the first place. The refusal is A's, before
        # any row exists, so there is no private payload for B to acquire by
        # guessing a canonical payload. Until #2893 this test passed for a
        # weaker reason — A's malformed ``created_at`` made its own row
        # unshareable, so B was turned away by A's mistake rather than by any
        # rule. A well-formed row would have admitted B all along.
        shared_hash = await storage_a.store_file(b"same constitution", "a.md")
        assert await storage_b.store_file(
            b"same constitution", "b.md"
        ) == shared_hash
        with pytest.raises(ValueError, match="fleet-shared"):
            await storage_a.graph.add_node(
                GraphNode(
                    shared_hash,
                    "document",
                    "KESTREL_CONSTITUTION",
                    {
                        "hash": shared_hash,
                        "type": "Constitution",
                        "created_at": "agent-a-private-metadata",
                    },
                )
            )

        assert await storage_b.graph.get_node(private.node_id) is None
        assert await storage_b.graph.get_node(shared_hash) is None
        assert await storage_a.db.fetchall(
            "SELECT agent_id FROM graph_node_owners WHERE node_id = ?",
            (private.node_id,),
        ) == [(agent_a,)]
        assert await storage_a.db.fetchall(
            "SELECT agent_id FROM graph_edge_owners "
            "WHERE source_id = ? AND target_id = ? AND label = 'private'",
            (left.node_id, right.node_id),
        ) == [(agent_a,)]
    finally:
        await storage_a.close()
        await storage_b.close()


@pytest.mark.asyncio
async def test_bound_graph_api_hides_foreign_documents_and_prevents_delete(tmp_path):
    """The live memories endpoint cannot bypass graph ownership via its facade."""
    db_path = str(tmp_path / "shared-live-memories.db")
    agent_a = "did:test:live-agent-a"
    agent_b = "did:test:live-agent-b"
    storage_a = AsyncStorage(db_path, agent_id=agent_a)
    storage_b = AsyncStorage(db_path, agent_id=agent_b)
    await storage_a.initialize()
    await storage_b.initialize()

    try:
        await storage_a.graph.add_node(GraphNode(agent_a, "agent", "Agent A", {}))
        await storage_b.graph.add_node(GraphNode(agent_b, "agent", "Agent B", {}))

        private_bytes = b"agent-b private document body"
        private_hash = await storage_b.store_file(private_bytes, "private-b.txt")
        await storage_b.graph.add_node(
            GraphNode(
                private_hash,
                "document",
                "Agent B private document",
                {"hash": private_hash},
            )
        )
        private_memory = "memory:agent-b-private"
        await storage_b.graph.add_node(
            GraphNode(private_memory, "memory", "Agent B private memory", {})
        )

        with pytest.raises(HTTPException) as document_error:
            await get_memory_detail(_request(storage_a, agent_a), private_hash)
        assert document_error.value.status_code == 404
        assert private_bytes.decode() not in str(document_error.value.detail)

        with pytest.raises(HTTPException) as delete_error:
            await delete_memory.__wrapped__(
                _request(storage_a, agent_a), private_memory
            )
        assert delete_error.value.status_code == 404
        assert await storage_b.graph.get_node(private_memory) is not None

        assert await storage_a.graph.get_node(private_hash) is None
        assert await storage_a.graph.get_nodes_by_type("document") == []
        assert await storage_a.graph.query_nodes_by_type_and_property(
            "document", order_by_created=False
        ) == []

        # The content-addressed blob has its own tenant capability. Knowing a
        # foreign hash cannot bypass either the storage facade or GET/HEAD.
        assert await storage_a.retrieve_file(private_hash) is None
        assert await storage_a.get_file_metadata(private_hash) is None
        assert not await storage_a.files.file_exists(private_hash)
        for endpoint in (serve_file, check_file):
            with pytest.raises(HTTPException) as file_error:
                await endpoint(private_hash, _request(storage_a, agent_a))
            assert file_error.value.status_code == 404

        assert await storage_b.retrieve_file(private_hash) == private_bytes
    finally:
        await storage_a.close()
        await storage_b.close()


@pytest.mark.asyncio
async def test_bound_rag_and_avatar_reads_cannot_cross_agents(tmp_path):
    """Every document and avatar read path honors the bound file capability."""
    db_path = str(tmp_path / "shared-rag-avatar.db")
    agent_a = "did:test:rag-a"
    agent_b = "did:test:rag-b"
    storage_a = AsyncStorage(db_path, agent_id=agent_a)
    storage_b = AsyncStorage(db_path, agent_id=agent_b)
    await storage_a.initialize()
    await storage_b.initialize()

    try:
        await storage_a.graph.add_node(GraphNode(agent_a, "agent", "A", {}))
        await storage_b.graph.add_node(GraphNode(agent_b, "agent", "B", {}))
        hash_a = await storage_a.store_file(b"alpha", "alpha.txt")
        hash_b = await storage_b.store_file(b"bravo", "bravo.txt")
        await storage_a.rag.chunk_document(
            hash_a, "alpha-private-token", compute_embeddings=False
        )
        await storage_b.rag.chunk_document(
            hash_b, "bravo-private-token", compute_embeddings=False
        )

        assert await storage_a.rag.get_chunks_for_file(hash_b) == []
        assert await storage_a.rag._search_by_like("bravo-private-token") == []
        assert await storage_a.rag.search_chunks("bravo-private-token") == []
        with pytest.raises(ValueError, match="outside the bound agent"):
            await storage_a.rag.chunk_document(
                hash_b, "attempted-copy", compute_embeddings=False
            )
        await storage_a.rag.delete_chunks_for_file(hash_b)
        assert await storage_b.rag.get_chunks_for_file(hash_b) == [
            "bravo-private-token"
        ]

        avatar_hash = await storage_b.files.store_avatar(
            b"private-avatar", agent_b, "primary"
        )
        assert avatar_hash
        with pytest.raises(ValueError, match="cannot read another agent"):
            await storage_a.files.get_agent_avatar(agent_b)
        with pytest.raises(ValueError, match="cannot read another agent"):
            await storage_a.files.get_agent_avatar_hash(agent_b)
        assert await storage_b.files.get_agent_avatar(agent_b) == b"private-avatar"
    finally:
        await storage_a.close()
        await storage_b.close()


@pytest.mark.asyncio
async def test_unowned_legacy_file_fails_closed_for_bound_storage(tmp_path):
    """A legacy generic blob cannot be claimed or read from a tenant store."""
    import hashlib

    storage = AsyncStorage(
        str(tmp_path / "legacy-unowned-file.db"),
        agent_id="did:test:file-owner",
    )
    await storage.initialize()
    content = b"legacy private bytes"
    content_hash = hashlib.sha256(content).hexdigest()
    try:
        await storage.db.execute(
            "INSERT INTO files (content_hash, original_name, content, metadata) "
            "VALUES (?, ?, ?, ?)",
            (
                content_hash,
                "legacy.txt",
                content,
                '{"agent_id":"did:test:file-owner"}',
            ),
        )

        await storage.db._backfill_file_ownership()
        assert await storage.retrieve_file(content_hash) is None
        assert not await storage.files.file_exists(content_hash)
        with pytest.raises(TransactionError, match="unowned legacy file"):
            await storage.store_file(content, "claim.txt")
    finally:
        await storage.close()


@pytest.mark.asyncio
async def test_upgrade_backfills_only_proven_legacy_file_references(tmp_path):
    """Owned document graph references survive; metadata-only blobs do not."""
    import hashlib

    db_path = tmp_path / "legacy-file-reference.db"
    agent_id = "did:test:legacy-file-owner"
    constitution = b"legacy constitution bytes"
    generic = b"legacy generic bytes"
    constitution_hash = hashlib.sha256(constitution).hexdigest()
    generic_hash = hashlib.sha256(generic).hexdigest()

    with sqlite3.connect(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE files (
                content_hash TEXT PRIMARY KEY,
                original_name TEXT NOT NULL,
                content BLOB,
                metadata TEXT
            );
            CREATE TABLE graph_nodes (
                node_id TEXT PRIMARY KEY,
                node_type TEXT NOT NULL,
                label TEXT NOT NULL,
                properties TEXT
            );
            CREATE TABLE graph_edges (
                source_id TEXT NOT NULL,
                target_id TEXT NOT NULL,
                label TEXT NOT NULL,
                properties TEXT,
                PRIMARY KEY (source_id, target_id, label)
            );
            """
        )
        conn.executemany(
            "INSERT INTO files VALUES (?, ?, ?, ?)",
            [
                (constitution_hash, "constitution.md", constitution, "{}"),
                (
                    generic_hash,
                    "generic.txt",
                    generic,
                    json.dumps({"agent_id": agent_id}),
                ),
            ],
        )
        conn.executemany(
            "INSERT INTO graph_nodes VALUES (?, ?, ?, ?)",
            [
                (
                    agent_id,
                    "agent",
                    "Legacy Agent",
                    json.dumps({"constitution_hash": constitution_hash}),
                ),
                (
                    constitution_hash,
                    "document",
                    "KESTREL_CONSTITUTION",
                    "{}",
                ),
            ],
        )
        conn.execute(
            "INSERT INTO graph_edges VALUES (?, ?, 'governed_by', '{}')",
            (agent_id, constitution_hash),
        )

    storage = AsyncStorage(str(db_path), agent_id=agent_id)
    await storage.initialize()
    try:
        assert await storage.retrieve_file(constitution_hash) == constitution
        assert await storage.retrieve_file(generic_hash) is None
        owners = await storage.db.fetchall(
            "SELECT content_hash, agent_id FROM file_owners ORDER BY content_hash"
        )
        assert owners == [(constitution_hash, agent_id)]
    finally:
        await storage.close()


@pytest.mark.asyncio
async def test_shared_storage_stats_are_tenant_scoped_and_hide_host_layout(tmp_path):
    db_path = str(tmp_path / "shared-stats.db")
    agent_a = "did:test:stats-a"
    agent_b = "did:test:stats-b"
    storage_a = AsyncStorage(db_path, agent_id=agent_a)
    storage_b = AsyncStorage(db_path, agent_id=agent_b)
    await storage_a.initialize()
    await storage_b.initialize()

    try:
        await storage_a.graph.add_node(GraphNode(agent_a, "agent", "A", {}))
        await storage_a.graph.add_node(
            GraphNode("memory:a", "memory", "A memory", {})
        )
        await storage_b.graph.add_node(GraphNode(agent_b, "agent", "B", {}))
        await storage_b.graph.add_node(
            GraphNode("memory:b", "memory", "B memory", {})
        )
        await storage_b.graph.add_node(
            GraphNode("memory:b2", "memory", "B memory 2", {})
        )
        await storage_a.add_conversation("user", "a-only")
        await storage_b.add_conversation("user", "b-one")
        await storage_b.add_conversation("assistant", "b-two")
        bytes_a = b"agent-a-file"
        bytes_b = b"agent-b-file-that-is-longer"
        await storage_a.store_file(bytes_a, "a.txt")
        await storage_b.store_file(bytes_b, "b.txt")

        stats_a = await get_storage_stats(_request(storage_a, agent_a))
        stats_b = await get_storage_stats(_request(storage_b, agent_b))

        assert stats_a["database"] == {"path": None, "size_bytes": -1}
        assert db_path not in repr(stats_a)
        assert stats_a["conversations"] == {"count": 1}
        assert stats_b["conversations"] == {"count": 2}
        assert stats_a["graph_nodes"] == {"agent": 1, "memory": 1}
        assert stats_b["graph_nodes"] == {"agent": 1, "memory": 2}
        # At-rest encryption can change physical byte length; the isolation
        # contract is one owned row per tenant, never the two-row aggregate.
        assert stats_a["files"]["count"] == 1
        assert stats_b["files"]["count"] == 1
        assert stats_a["files"]["size_bytes"] > 0
        assert stats_b["files"]["size_bytes"] > 0

        isolated_a = PrivacyEnforcingStorage(storage_a, PrivacyMode.ISOLATED)
        hidden = await get_storage_stats(_request(isolated_a, agent_a))
        assert hidden["conversations"] == {"count": 0}
        assert hidden["graph_nodes"] == {}
        assert hidden["files"] == {"count": 0, "size_bytes": 0}
    finally:
        await storage_a.close()
        await storage_b.close()


@pytest.mark.asyncio
async def test_bound_delete_releases_only_callers_shared_witnesses(tmp_path):
    """Deleting a shared node retains the peer's physical node and edge."""
    storage = await AsyncStorage.create_sqlite(str(tmp_path / "shared-delete.db"))
    agent_a = "did:test:delete-a"
    agent_b = "did:test:delete-b"
    graph_a = AsyncGraphStore(storage.db, agent_id=agent_a)
    graph_b = AsyncGraphStore(storage.db, agent_id=agent_b)
    first = GraphNode("shared:first", "concept", "first", {"stable": True})
    second = GraphNode("shared:second", "concept", "second", {"stable": True})

    try:
        await graph_a.add_node(first)
        await graph_a.add_node(second)
        await graph_a.add_edge(
            first.node_id,
            second.node_id,
            "related",
            {"stable": True},
        )
        # Legacy/explicitly-authorized shared witnesses can still exist; the
        # bound public writer simply cannot create them by payload replay.
        await storage.db.execute_many(
            "INSERT INTO graph_node_owners (node_id, agent_id) VALUES (?, ?)",
            [(first.node_id, agent_b), (second.node_id, agent_b)],
        )
        await storage.db.execute(
            "INSERT INTO graph_edge_owners "
            "(source_id, target_id, label, agent_id) VALUES (?, ?, ?, ?)",
            (first.node_id, second.node_id, "related", agent_b),
        )

        await graph_a.delete_node(first.node_id)

        assert await graph_a.get_node(first.node_id) is None
        assert await graph_a.get_edges(second.node_id, direction="in") == []
        assert await graph_b.get_node(first.node_id) == first
        assert [edge.label for edge in await graph_b.get_edges(
            second.node_id, direction="in"
        )] == ["related"]

        owners = await storage.db.fetchall(
            "SELECT agent_id FROM graph_node_owners WHERE node_id = ?",
            (first.node_id,),
        )
        assert owners == [(agent_b,)]
    finally:
        await storage.close()


@pytest.mark.asyncio
async def test_delete_preserves_foreign_trusted_external_reference(tmp_path):
    """Removing a parent node cannot erase a child's durable lineage edge."""
    storage = await AsyncStorage.create_sqlite(str(tmp_path / "lineage-delete.db"))
    parent = "did:test:lineage-parent"
    child = "did:test:lineage-child"
    parent_graph = AsyncGraphStore(storage.db, agent_id=parent)
    child_graph = AsyncGraphStore(storage.db, agent_id=child)

    try:
        await parent_graph.add_node(GraphNode(parent, "agent", "Parent", {}))
        await child_graph.add_node(GraphNode(child, "agent", "Child", {}))
        await child_graph.add_trusted_cross_agent_edge(
            child,
            parent,
            "spawned_by",
            {"purpose": "lineage"},
        )

        await parent_graph.delete_node(parent)

        assert await parent_graph.get_node(parent) is None
        edges = await child_graph.get_edges(child, direction="out")
        assert [(edge.target_id, edge.label) for edge in edges] == [
            (parent, "spawned_by")
        ]
        owner = await storage.db.fetchone(
            "SELECT agent_id FROM graph_edge_owners "
            "WHERE source_id = ? AND target_id = ? AND label = ?",
            (child, parent, "spawned_by"),
        )
        assert owner == (child,)
    finally:
        await storage.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("agent_id", [None, ""])
async def test_queryable_tables_fail_closed_without_proven_agent_identity(
    tmp_path, agent_id
):
    storage = await AsyncStorage.create_sqlite(str(tmp_path / "missing-owner.db"))
    try:
        await storage.db.execute(
            """
            INSERT INTO conversation_history (agent_id, role, content, metadata)
            VALUES (?, ?, ?, ?)
            """,
            ("did:test:owner", "user", "must-not-leak", "{}"),
        )

        with pytest.raises(HTTPException) as query_exc:
            await query_database_table(
                _request(storage, agent_id),
                "conversation_history",
                limit=50,
                offset=0,
                search=None,
            )
        assert query_exc.value.status_code == 503

        with pytest.raises(HTTPException) as list_exc:
            await list_database_tables(_request(storage, agent_id))
        assert list_exc.value.status_code == 503
    finally:
        await storage.close()


@pytest.mark.asyncio
async def test_database_explorer_rejects_cross_wired_storage_capability(tmp_path):
    storage = await AsyncStorage.create_sqlite(str(tmp_path / "cross-wired.db"))
    try:
        request = _request(
            SimpleNamespace(db=storage.db, agent_id="did:test:storage-b"),
            "did:test:request-a",
        )
        with pytest.raises(HTTPException) as query_exc:
            await query_database_table(
                request,
                "conversation_history",
                limit=50,
                offset=0,
                search=None,
            )
        assert query_exc.value.status_code == 503

        with pytest.raises(HTTPException) as list_exc:
            await list_database_tables(request)
        assert list_exc.value.status_code == 503
    finally:
        await storage.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "hostile_table",
    [
        "conversation_history; DROP TABLE conversation_history",
        "graph_nodes/<img src=x onerror=alert(1)>",
        'graph_edges" onclick="alert(1)',
        "表",
    ],
)
async def test_table_identifier_allowlist_rejects_hostile_names(hostile_table):
    with pytest.raises(HTTPException) as exc_info:
        await query_database_table(
            SimpleNamespace(),
            hostile_table,
            limit=50,
            offset=0,
            search=None,
        )
    assert exc_info.value.status_code == 403
