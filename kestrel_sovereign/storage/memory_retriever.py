"""
Human-like memory retrieval with weighted scoring.

Retrieves memories using human-like weighting:
- Semantic relevance (25%)
- Emotional congruence (20%)
- Importance (20%)
- Recency with decay (15%)
- Epistemic certainty (10%)
- Access frequency (10%)

This creates retrieval that feels like human memory:
emotionally charged, important events stick better.

WHEN TO USE THIS vs AsyncRAGStore
---------------------------------
Use MemoryRetriever (this module) when:
  - Searching CONVERSATION HISTORY and message-level memories
  - You want emotional weighting, importance, and Ebbinghaus decay applied
  - Content is experiential/episodic (what was said, felt, remembered)
  - Examples: "recall what we discussed about X", "find emotionally important moments",
    "what does the user typically feel about Y"

Use AsyncRAGStore (storage/async_rag_store.py) when:
  - Searching INDEXED DOCUMENTS (uploaded files, ingested knowledge bases)
  - You need vector similarity search over chunks of static content
  - Content is referential/factual (not conversational)
  - Examples: "find sections of the user guide about X", "search uploaded PDFs"

The two systems intentionally do NOT share an interface — they answer
different questions about different data. RAG = "what does the document say?"
Memory = "what did we experience together?"

See docs/architecture/MEMORY_SYSTEM.md for the full decision matrix.
"""
import asyncio
import functools
import logging
import math
import struct
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import (
    Collection,
    List, Dict, Any, FrozenSet, Iterable, Optional, Sequence, Tuple, Union,
)
import json

from kestrel_sovereign.execution_custody import (
    current_execution_custody,
    execution_commit_outcome,
    execution_denial_scopes,
    execution_terminal_error,
    is_execution_control_error,
    require_execution_work,
    retained_execution_error,
)
from kestrel_sovereign._async_ownership import (
    await_owned_task,
    create_owned_task,
    owned_task_error,
    run_blocking_operation,
)

from .memory_models import MemoryMetadata
from .async_conversation_store import (
    AsyncConversationStore,
    _TOKEN_MATCH_THRESHOLD,
    _strip_search_wrappers,
    _token_match_score,
    _tokenize_for_search,
)
from .associative_linker import AssociativeLinker
from .memory_answerability import (
    MAX_ANSWERABILITY_CANDIDATES,
    AnswerabilityCandidate,
    AnswerabilityGate,
    has_exact_lexical_evidence,
)
from kestrel_sovereign.security.input_guardrails import extract_raw_user_content

logger = logging.getLogger(__name__)

#: Set on the row :meth:`MemoryRetriever.retrieve` returned for ``extra_id``.
EXTRA_PLACE = "extra_place"

#: A candidate row, its total score and the components of that score.
_Scored = Tuple[Dict[str, Any], float, Dict[str, float]]


def _semantic_order(scored: List[_Scored]) -> List[_Scored]:
    return sorted(scored, key=lambda item: item[2]["semantic"], reverse=True)


_ECHO_EDGE_PUNCT = ".,;:!?\"'()[]{}"


def _normalize_for_echo_check(text: str) -> str:
    """Normalize for the near-duplicate echo guard.

    Tokenizes on whitespace, edge-strips sentence-ending punctuation
    and quotes/brackets from each token, collapses to a single space,
    lowercases. Used ONLY to drop a stored row whose content is
    effectively the same string as the current query — NOT for any
    scoring path.

    Edge-strip ONLY sentence punctuation + quotes/brackets, NOT
    operators or modifiers. ``C++`` and ``C`` must stay distinct;
    same for ``version 1.2`` vs ``version 12``. Trying to strip every
    punctuation byte conflates them. The narrower
    ``.,;:!?\"'()[]{}`` set is enough to drop the trivial variants
    the echo guard targets (``color?`` vs ``color``, ``"hello"`` vs
    ``hello``) without touching internal alphanumeric punctuation.
    (Codex P3 on #1481.)
    """
    if not text:
        return ""
    tokens = []
    for tok in text.split():
        tok = tok.strip(_ECHO_EDGE_PUNCT)
        if tok:
            tokens.append(tok.lower())
    return " ".join(tokens)


@dataclass(frozen=True)
class _RetrievalQuery:
    """A query's derived forms, computed once per ``retrieve()`` (#3745).

    Scoring compares the query with every candidate row. Deriving these forms
    for each row made one retrieval cost O(rows x query length): a 26k
    character message against ~700 rows held the event loop for 2.4 s.
    """

    text: str
    #: Search tokens of the wrapper-free query, deduplicated in first-seen order.
    tokens: Tuple[str, ...]
    token_set: FrozenSet[str]
    #: :func:`_normalize_for_echo_check` of the query.
    echo_form: str

    @classmethod
    def of(cls, query: Union[str, "_RetrievalQuery"]) -> "_RetrievalQuery":
        if isinstance(query, cls):
            return query
        tokens = tuple(dict.fromkeys(
            _tokenize_for_search(_strip_search_wrappers(query))
        ))
        return cls(
            text=query,
            tokens=tokens,
            token_set=frozenset(tokens),
            echo_form=_normalize_for_echo_check(query),
        )


_INTERROGATIVE_OPENERS = frozenset({
    "what", "which", "who", "whom", "whose", "how", "when", "where", "why",
    "do", "does", "did", "can", "could", "would", "should", "is", "are",
    "was", "were", "have", "has", "will",
})


def _is_user_query_echo(
    content: str, query: Union[str, _RetrievalQuery]
) -> bool:
    """Drop a prior user *question* that contains this retrieval query.

    Exact normalization remains the first guard.  The containment rule applies
    only to interrogative/request-shaped turns, so factual user memories remain
    eligible (``"my favorite color is blue"`` queried with ``"blue"``), while
    dogfood probes such as ``"Which memory mentions absentneedle?"`` cannot
    manufacture evidence for the later query ``"absentneedle"``.
    """
    query = _RetrievalQuery.of(query)
    if _normalize_for_echo_check(content) == query.echo_form:
        return True
    stripped = content.strip()
    first = (
        stripped.split(maxsplit=1)[0].strip(_ECHO_EDGE_PUNCT).lower()
        if stripped else ""
    )
    if "?" not in stripped and first not in _INTERROGATIVE_OPENERS:
        return False
    query_tokens = query.token_set
    content_tokens = set(_tokenize_for_search(_strip_search_wrappers(stripped)))
    if bool(query_tokens) and query_tokens <= content_tokens:
        return True
    # Adversarial/dogfood probes often suffix a nonce to prove that no stored
    # fact exists (``absentneedle-7f3c91``). The canonical tokenizer splits
    # that into a distinctive stem plus nonce. A prior question containing the
    # stem must not become its own evidence merely because the full query has
    # an extra token. Keep this deliberately narrow: a shared token must be
    # long enough to carry real identity, and this runs only on questions.
    return any(
        len(token) >= 8 and token in content_tokens
        for token in query_tokens
    )


def _cosine_unit(a: Sequence[float], b: Sequence[float]) -> Optional[float]:
    """Return positive cosine relevance in ``[0, 1]``.

    Returns ``None`` when the inputs are unusable (empty, length
    mismatch, zero norm) so the caller can fall back to keyword
    overlap for THIS row without mistaking "no signal" for
    "neutral score." Orthogonal and negatively-correlated vectors are
    irrelevant, not half-relevant, so both clamp to zero. This makes the
    vector signal comparable to lexical overlap, whose no-match value is
    also zero.

    Pure-Python (no numpy) — the retriever rescores ~1000 rows
    per call and a numpy import here adds a few ms of cold-start
    cost per agent boot for no win at this dimension count.
    """
    if not a or not b or len(a) != len(b):
        return None
    dot = 0.0
    norm_a = 0.0
    norm_b = 0.0
    for x, y in zip(a, b):
        dot += x * y
        norm_a += x * x
        norm_b += y * y
    if norm_a <= 0.0 or norm_b <= 0.0:
        return None
    raw = dot / math.sqrt(norm_a * norm_b)
    return max(0.0, min(1.0, raw))


def _pack_embedding(embedding: Sequence[float]) -> bytes:
    """Pack an embedding into the vector-backend float32 byte shape."""
    return struct.pack(f"<{len(embedding)}f", *embedding)


def _similarity_to_unit(similarity: float) -> float:
    """Normalize backend cosine to positive relevance in ``[0, 1]``."""
    return max(0.0, min(1.0, float(similarity)))


class MemoryRetriever:
    """
    Retrieves memories using human-like weighting.

    Scoring breakdown:
    - semantic: 25% - How relevant is this to the query
    - emotional: 20% - Does the emotional tone match
    - importance: 20% - How important was this marked
    - recency: 15% - How recent, with decay curve
    - certainty: 10% - How certain the claim is (epistemic weight)
    - access: 10% - How often accessed (rehearsal effect)
    """

    # Scoring weights (must sum to 1.0)
    WEIGHT_SEMANTIC = 0.25
    WEIGHT_EMOTIONAL = 0.20
    WEIGHT_IMPORTANCE = 0.20
    WEIGHT_RECENCY = 0.15
    WEIGHT_ACCESS = 0.10
    WEIGHT_CERTAINTY = 0.10

    # Decay parameters (Ebbinghaus-inspired)
    DECAY_HALF_LIFE_DAYS = 30  # Memory strength halves every 30 days
    RELATIVE_RELEVANCE_RATIO = 0.75

    def __init__(
        self,
        conversation_store: AsyncConversationStore,
        linker: Optional[AssociativeLinker] = None,
        answerability_gate: Optional[AnswerabilityGate] = None,
        answerability_enabled: bool = True,
    ):
        """
        Initialize retriever.

        Args:
            conversation_store: For accessing conversation history
            linker: Optional AssociativeLinker for concept expansion
        """
        self.conversations = conversation_store
        self.linker = linker
        self.answerability_gate = answerability_gate
        self.answerability_enabled = bool(answerability_enabled)
        self.answerability_stats = {
            "calls": 0,
            "failures": 0,
            "total_latency_ms": 0.0,
        }
        self._access_update_tasks: set[asyncio.Task[None]] = set()
        self._access_update_control: Optional[BaseException] = None
        self._sqla_factory_unavailable = False
        self._unprofiled_lexical_scan_warned = False

    async def retrieve(
        self,
        query: str,
        agent_id: str,
        emotional_context: Optional[MemoryMetadata] = None,
        limit: int = 10,
        min_score: float = 0.1,
        min_relevance: float = 0.2,
        read_only: bool = False,
        session_id: Optional[str] = None,
        exclude_ids: Collection[int] = (),
        extra_id: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """
        Retrieve memories with human-like weighting.

        Args:
            query: Search query
            agent_id: Agent ID for scoping
            emotional_context: Current emotional context for matching
            limit: Max results to return
            min_score: Minimum score threshold
            min_relevance: Independent semantic/lexical/associative eligibility
                floor. Salience signals cannot rescue a candidate below it.
            read_only: When True, skip access-count update scheduling so
                callers can estimate the memory block without rehearsal-effect
                writes.
            session_id: Chat session of the turn this retrieval serves. Pure
                span attribution (#2940) for the answerability judge's LLM
                call below — it selects nothing and scopes nothing. ``None``
                for retrieval outside a turn.
            exclude_ids: Row ids the caller already shows. They are left out
                before scoring, so they neither take a result slot nor raise
                the relevance other rows are compared with.
            extra_id: One row, excluded or not, that may be returned on top of
                ``limit``. It comes last, marked :data:`EXTRA_PLACE`, and only
                if it would be among the results were it an ordinary
                candidate. The other results are those of a call that
                excludes it.

        Returns:
            List of message dicts with 'score' field added,
            sorted by score descending
        """
        self._raise_access_update_control()
        # Get conversation history
        # Note: AsyncConversationStore's get_conversation_history doesn't take agent_id
        # because it's already scoped via self.agent_id in the store
        history = await self.conversations.get_conversation_history(limit=1000)
        query_embedding = await self._embed_query(query)
        vector_cosine_floor = self._query_similarity_floor()

        current_profile_id: Optional[str] = None
        embedding_service_for_profile = getattr(
            self.conversations, "embedding_service", None
        )
        if embedding_service_for_profile is not None and hasattr(
            embedding_service_for_profile, "current_profile_id"
        ):
            try:
                current_profile_id = (
                    embedding_service_for_profile.current_profile_id()
                )
            except Exception as exc:  # pragma: no cover - defensive
                if is_execution_control_error(exc):
                    raise
                logger.debug(
                    "current_profile_id() failed during retriever load: %s",
                    exc,
                )
        if (
            query_embedding is not None
            and current_profile_id is None
            and not self._unprofiled_lexical_scan_warned
        ):
            logger.warning(
                "Embedding service has no profile id; memory retrieval must "
                "lexically scan the full live corpus until the model is "
                "profiled or backfilled."
            )
            self._unprofiled_lexical_scan_warned = True

        # Recent history is only one candidate source. Pinned and important
        # rows must remain recallable after they age beyond that window.
        try:
            salient = await self.conversations.get_salient_memory_candidates(
                limit=max(100, limit * 10)
            )
            if not isinstance(salient, list):
                salient = []
        except Exception as exc:  # noqa: BLE001 - optional candidate source
            if is_execution_control_error(exc):
                raise
            logger.debug("Salient memory candidate generation unavailable: %s", exc)
            salient = []
        lexical: List[Dict[str, Any]] = []
        try:
            # Always cover rows outside the active vector space. A deployment
            # is commonly mixed during backfill/model migration; treating one
            # non-empty kNN result as proof that every row is embedded makes
            # exact legacy facts permanently invisible. When no query vector
            # exists, scan every live row as the complete fallback.
            lexical = await self.conversations.get_lexical_memory_candidates(
                query,
                limit=max(100, limit * 10),
                excluded_embedding_profile_id=(
                    current_profile_id if query_embedding is not None else None
                ),
            )
            if not isinstance(lexical, list):
                lexical = []
        except Exception as exc:  # noqa: BLE001 - candidate source is degradable
            if is_execution_control_error(exc):
                raise
            logger.warning("Lexical memory candidate generation unavailable: %s", exc)
            lexical = []
        excluded = {str(row_id) for row_id in exclude_ids} - {str(extra_id)}
        by_id = {
            str(row.get("id")): row
            for row in [*history, *salient, *lexical]
            if row.get("id") is not None and str(row.get("id")) not in excluded
        }
        history = list(by_id.values())

        if not history:
            return []

        # Get expanded concepts if linker available
        expanded_concepts: List[str] = []
        if self.linker:
            expanded_concepts = await self.linker.find_concepts_for_query(
                query, agent_id
            )

        # Compute the query embedding ONCE if the conversation store
        # has an embedding service. Done before the loop so we don't
        # pay an Ollama round-trip per row. Any failure → None, which
        # ``_score_semantic`` reads as "fall back to keyword overlap"
        # for every row in this call.
        # #1477 — only compare rows stamped with the current embedding
        # profile id. Cross-profile rows return as absent from the vector
        # signal and naturally fall through to keyword overlap.
        # If we have a query embedding, ask the sovereign vector backend for
        # per-row semantic similarities. We still score the full recent-history
        # slice below so emotional/importance/recency/access/certainty ranking
        # semantics stay unchanged; kNN only supplies the semantic component.
        semantic_similarities: Dict[str, float] = {}
        if query_embedding is not None:
            semantic_similarities = await self._semantic_similarities_via_vector_backend(
                query_embedding=query_embedding,
                agent_id=agent_id,
                current_profile_id=current_profile_id,
                k=max(200, limit * 20),
            )

            # Active-profile rows are represented by this bounded kNN source;
            # lexical scanning below deliberately covers rows *outside* that
            # space. Searching every active embedded row lexically would turn
            # every healthy encrypted-vector query into an O(total corpus)
            # decrypt pass. Keep k comfortably above the rendered result count
            # and rely on embedding backfill/profile audits for coverage.

            # Vector kNN searches the whole live corpus. Hydrate older hits so
            # reranking is not constrained to recent/salient seed rows.
            missing_vector_ids = [
                int(row_id) for row_id in semantic_similarities
                if row_id not in by_id
                and row_id not in excluded
                and str(row_id).isdigit()
            ]
            if missing_vector_ids:
                try:
                    vector_rows = await self.conversations.get_messages_by_ids(
                        missing_vector_ids
                    )
                except Exception as exc:  # noqa: BLE001 - vector hydration fallback
                    if is_execution_control_error(exc):
                        raise
                    logger.debug("Could not hydrate vector memory candidates: %s", exc)
                    vector_rows = []
                if isinstance(vector_rows, list):
                    for row in vector_rows:
                        by_id[str(row.get("id"))] = row
                    history = list(by_id.values())

        # SQLAlchemy/vector backend unavailable (in-memory SQLite, from_pool,
        # migration in progress, optional pgvector package missing, etc.) falls
        # back to the pre-#1448 batched row-embedding read and local cosine.
        row_embeddings: Dict[Any, List[float]] = {}
        if query_embedding is not None and not semantic_similarities:
            ids = [m.get("id") for m in history if m.get("id") is not None]
            try:
                row_embeddings = await self.conversations.get_message_embeddings(
                    ids, embedding_profile_id=current_profile_id,
                )
            except TypeError as error:
                if is_execution_control_error(error):
                    raise
                # Older store version without the keyword (defense
                # against in-process mismatch / tests that stub the
                # store). Fall through to the unfiltered legacy call.
                try:
                    row_embeddings = await self.conversations.get_message_embeddings(
                        ids
                    )
                except Exception as e:
                    if is_execution_control_error(e):
                        raise
                    logger.warning(
                        "Could not load row embeddings for vector cosine "
                        "(falling back to keyword overlap): %s", e,
                    )
            except Exception as e:
                if is_execution_control_error(e):
                    raise
                # Embedding load failure must NOT block retrieval —
                # the keyword path is a complete fallback.
                logger.warning(
                    "Could not load row embeddings for vector cosine "
                    "(falling back to keyword overlap): %s", e,
                )

        retrieval_query = _RetrievalQuery.of(query)
        # Scoring is pure CPU over in-memory rows, linear in each row's size,
        # and rows can be megabytes. In a worker thread it cannot stall the
        # event loop that every agent's turns, and the Stop owner's lease
        # renewal, share (#3745).
        scored = await run_blocking_operation(functools.partial(
            self._score_candidates,
            history,
            retrieval_query,
            emotional_context=emotional_context,
            expanded_concepts=expanded_concepts,
            query_embedding=query_embedding,
            row_embeddings=row_embeddings,
            semantic_similarities=semantic_similarities,
            vector_cosine_floor=vector_cosine_floor,
            min_relevance=min_relevance,
            min_score=min_score,
        ))

        extra = next((
            item for item in scored
            if extra_id is not None and str(item[0].get("id")) == str(extra_id)
        ), None)
        candidates, scored = scored, [item for item in scored if item is not extra]

        # Salience reranks genuinely competitive memories; it must not let a
        # merely-above-threshold fresh/important row outrank the query's much
        # stronger semantic match. The relative gate adapts to each query and
        # embedding model while the absolute ``min_relevance`` gate still
        # provides abstention. Empirical suite v1 selected 0.75: all 15
        # answerable Qwen-8B and Nomic cases remained recallable/top-1 while
        # high-salience distractors stopped winning.
        scored = self._competitive(scored)

        # Some embedding models form useful topical neighborhoods but cannot
        # reliably tell whether a candidate contains the requested attribute.
        # Batch the competitive vector candidates through one evidence check.
        # Lexical-only operation deliberately bypasses this gate; if the judge
        # fails, retain only canonical lexical evidence rather than inventing
        # an answer or making exact offline recall unavailable.
        judging = (
            query_embedding is not None
            and self.answerability_enabled
            and self._answerability_required()
        )
        judge_failed = False
        if scored and judging:
            answered = await self._judge_answerable(
                retrieval_query, scored, session_id=session_id
            )
            judge_failed = answered is None
            scored = (
                await self._lexical_evidence(retrieval_query, scored)
                if judge_failed else answered
            )

        # Sort competitive candidates by human-like salience score.
        scored.sort(key=lambda x: x[1], reverse=True)

        chosen = scored[:limit]
        if extra is not None:
            chosen += await self._extra_place(
                retrieval_query, extra, candidates, scored, limit=limit,
                judging=judging, judge_failed=judge_failed, session_id=session_id,
            )

        # Return top results with scores
        results = []
        for item in chosen:
            msg, score, components = item
            result = dict(msg)
            if item is extra:
                result[EXTRA_PLACE] = True
            result["retrieval_score"] = round(score, 4)
            result["relevance_score"] = round(components["semantic"], 4)
            result["retrieval_components"] = {
                key: round(value, 4) for key, value in components.items()
            }
            results.append(result)

        if not read_only:
            await self.record_accesses(
                (result["id"] for result in results if result.get("id") is not None),
                agent_id,
            )

        return results

    @staticmethod
    def _is_withheld(metadata: Dict[str, Any]) -> bool:
        """Whether a row must not reach the model through recall."""
        # A canonical fact deletion marks only its exact derived turn
        # artifacts as excluded. Candidate sources intentionally include
        # history, salient, lexical, vector-hydrated and by-id rows, so this
        # central gate is the final backstop for every retrieval path.
        if metadata.get("excluded_from_context"):
            return True
        # Operator/signal transport and explicit commands are control plane
        # records, not autobiographical memories. They can contain vocabulary
        # that spuriously dominates kNN (especially the query embedded in a
        # prior !memory command), so fail closed here.
        return bool(metadata.get("operator_signal") or metadata.get("signal_wake"))

    @staticmethod
    def _is_user_command(role: Optional[str], raw_content: str) -> bool:
        """Whether a row is a ``!command`` a person typed, which is not a memory."""
        return role == "user" and raw_content.lstrip().startswith("!")

    async def load_recallable(self, message_id: int) -> Optional[Dict[str, Any]]:
        """Load one row by id, or None when recall could not show it.

        A row that was folded into a later summary resolves to that summary,
        through the link the fold recorded. A superseded row is returned: the
        caller shows it with a label, where query recall leaves it out.
        """
        visited: set[int] = set()
        while message_id not in visited:
            visited.add(message_id)
            rows = await self.conversations.get_messages_by_ids([message_id])
            if not rows:
                return None
            row, metadata = rows[0], rows[0].get("metadata") or {}
            if not self._is_withheld(metadata):
                raw_content = extract_raw_user_content(row["content"])
                return None if self._is_user_command(row["role"], raw_content) else row
            successor = str(metadata.get("summarized_into") or "")
            if not successor.isdigit():
                return None
            message_id = int(successor)
        return None

    def _score_candidates(
        self,
        history: Sequence[Dict[str, Any]],
        query: _RetrievalQuery,
        *,
        emotional_context: Optional[MemoryMetadata],
        expanded_concepts: List[str],
        query_embedding: Optional[List[float]],
        row_embeddings: Dict[Any, List[float]],
        semantic_similarities: Dict[str, float],
        vector_cosine_floor: float,
        min_relevance: float,
        min_score: float,
    ) -> List[Tuple[Dict[str, Any], float, Dict[str, float]]]:
        """Score every candidate row and keep those past both floors.

        Pure: it reads only its arguments, so ``retrieve`` runs it off the
        event loop.
        """
        scored: List[Tuple[Dict[str, Any], float, Dict[str, float]]] = []

        for msg in history:
            content = msg.get("content", "")
            metadata = msg.get("metadata", {}) or {}

            if self._is_withheld(metadata):
                continue
            # Structured claim tools already hide superseded decisions/action
            # items by default. General recall must honor the same explicit
            # stale marker or it can inject an obsolete fact beside its
            # replacement and ask the LLM to guess which one is current.
            if metadata.get("superseded_by"):
                continue
            raw_user_content = (
                extract_raw_user_content(content)
                if msg.get("role") == "user" else content
            )
            if self._is_user_command(msg.get("role"), raw_user_content):
                continue

            # Skip messages that are near-duplicates of the current query.
            # This is the ONLY echo guard now — the prior blanket
            # ``role=user`` skip from #271 was over-broad: it threw out
            # every user-stated biographical fact ("I love sailing on
            # Lake Michigan", "My birthday is April 3rd") along with
            # the questions it was trying to suppress. The injection
            # format in ``agent/memory_manager.py`` now prefixes each
            # memory with ``User:`` / ``Assistant:`` so the LLM reads
            # surfaced user-role content with explicit provenance and
            # won't confuse it with its own prior thoughts. See #1481.
            #
            # User turns are persisted wrapped via ``wrap_user_input``
            # (``<user_input>\n...\n</user_input>``) — strip the wrapper
            # before comparing so the echo guard fires on production
            # rows, not just on synthetic test data. (Codex P2 on PR-1481.)
            #
            # The normalization is aggressive enough to catch trivial variants
            # (punctuation, whitespace, casing) without conflating genuinely
            # different sentences. (Codex P2 round 2 on #1481.) A user row's
            # question check begins with the same exact comparison.
            if msg.get("role") == "user":
                if _is_user_query_echo(raw_user_content, query):
                    continue
            elif _normalize_for_echo_check(content) == query.echo_form:
                continue

            components = self._calculate_score_components(
                content=content,
                query=query,
                metadata=metadata,
                emotional_context=emotional_context,
                created_at=msg.get("created_at"),
                expanded_concepts=expanded_concepts,
                query_embedding=query_embedding,
                content_embedding=row_embeddings.get(msg.get("id")),
                semantic_similarity=semantic_similarities.get(str(msg.get("id"))),
                vector_cosine_floor=vector_cosine_floor,
            )

            relevance = components["semantic"]
            score = components["total"]
            logger.debug(
                "memory candidate id=%s relevance=%.4f total=%.4f "
                "components=%s eligible=%s",
                msg.get("id"), relevance, score, components,
                relevance >= min_relevance and score >= min_score,
            )
            if relevance >= min_relevance and score >= min_score:
                scored.append((msg, score, components))

        return scored

    def _competitive(self, scored: List[_Scored]) -> List[_Scored]:
        """The candidates close enough in relevance to the strongest one."""
        if not scored:
            return []
        strongest_relevance = max(item[2]["semantic"] for item in scored)
        competitive_floor = strongest_relevance * self.RELATIVE_RELEVANCE_RATIO
        return [item for item in scored if item[2]["semantic"] >= competitive_floor]

    async def _extra_place(
        self,
        query: _RetrievalQuery,
        extra: _Scored,
        candidates: List[_Scored],
        kept: List[_Scored],
        *,
        limit: int,
        judging: bool,
        judge_failed: bool,
        session_id: Optional[str],
    ) -> List[_Scored]:
        """The extra row, alone, if it would rank among the first ``limit``.

        ``candidates`` are all scored rows, the extra one included, and
        ``kept`` those of the others that passed every gate. The row faces the
        same relevance floor and rank. The answerability judge is asked about
        it in a call of its own: beside the others it could change the judge's
        answer on them, or crowd one out of the judge's candidate limit. If
        that call fails in any way, the row is held to the rule for a judge
        that failed. The others are already chosen, and stay.
        """
        rivals = self._competitive(candidates)
        passed = {id(item) for item in [*kept, extra]}
        ranked = sorted(
            (item for item in rivals if id(item) in passed),
            key=lambda item: item[1], reverse=True,
        )
        if not any(item is extra for item in ranked[:limit]):
            return []
        if not judging:
            return [extra]
        if judge_failed:
            return await self._lexical_evidence(query, [extra])
        ahead = sum(item[2]["semantic"] > extra[2]["semantic"] for item in rivals)
        if ahead >= MAX_ANSWERABILITY_CANDIDATES:
            return []
        try:
            return await self._filter_answerable(query, [extra], session_id=session_id)
        except Exception as exc:  # noqa: BLE001 - it must not cost the other rows
            if is_execution_control_error(exc):
                raise
            self.answerability_stats["failures"] += 1
            logger.warning(
                "Memory answerability judge failed on row %s: %s", extra[0].get("id"), exc
            )
            return await self._lexical_evidence(query, [extra])

    def _answerability_required(self) -> bool:
        service = getattr(self.conversations, "embedding_service", None)
        required = getattr(type(service), "requires_answerability_gate", None)
        return bool(required(service)) if callable(required) else False

    async def _filter_answerable(
        self,
        query: Union[str, _RetrievalQuery],
        scored: List[_Scored],
        *,
        session_id: Optional[str] = None,
    ) -> List[_Scored]:
        """The candidates the judge says answer, or exact evidence if it failed."""
        query = _RetrievalQuery.of(query)
        answered = await self._judge_answerable(query, scored, session_id=session_id)
        return await self._lexical_evidence(query, scored) if answered is None else answered

    async def _lexical_evidence(
        self, query: _RetrievalQuery, scored: List[_Scored]
    ) -> List[_Scored]:
        """The candidates holding every query token, most relevant first."""
        return await run_blocking_operation(
            self._lexically_supported, query, _semantic_order(scored)
        )

    async def _judge_answerable(
        self,
        query: _RetrievalQuery,
        scored: List[_Scored],
        *,
        session_id: Optional[str] = None,
    ) -> Optional[List[_Scored]]:
        """The candidates the judge says answer, or None when it gave no verdict."""
        semantic_order = _semantic_order(scored)
        if self.answerability_gate is None:
            self.answerability_stats["failures"] += 1
            logger.warning(
                "Embedding model requires answerability filtering but no judge "
                "is configured; retaining lexical evidence only"
            )
            return None
        decision = await self.answerability_gate.filter(
            query.text,
            [
                AnswerabilityCandidate(
                    memory_id=str(item[0].get("id")),
                    content=str(item[0].get("content", "")),
                )
                for item in semantic_order
            ],
            session_id=session_id,
        )
        self.answerability_stats["calls"] += 1
        self.answerability_stats["total_latency_ms"] += decision.latency_ms
        logger.info(
            "Memory answerability gate completed=%s kept=%d/%d latency_ms=%.3f reason=%s",
            decision.completed,
            len(decision.answerable_ids),
            len(semantic_order),
            decision.latency_ms,
            decision.reason,
        )
        if not decision.completed:
            self.answerability_stats["failures"] += 1
            logger.warning(
                "Memory answerability degraded to exact lexical evidence: %s",
                decision.reason,
            )
            return None
        return [
            item for item in semantic_order
            if str(item[0].get("id")) in decision.answerable_ids
        ]

    @staticmethod
    def _lexically_supported(
        query: _RetrievalQuery,
        scored: List[Tuple[Dict[str, Any], float, Dict[str, float]]],
    ) -> List[Tuple[Dict[str, Any], float, Dict[str, float]]]:
        """Candidates holding every query token; pure, so run off the loop."""
        return [
            item for item in scored
            if has_exact_lexical_evidence(
                query.token_set, str(item[0].get("content", ""))
            )
        ]

    def _schedule_access_update(self, message_id: int, agent_id: str) -> asyncio.Task[None]:
        """Own rehearsal-effect bookkeeping tasks so shutdown can await them."""
        self._raise_access_update_control()
        backend = getattr(getattr(self.conversations, "db", None), "backend", None)
        admissions = current_execution_custody(backend)
        task = create_owned_task(
            self.update_access(message_id, agent_id),
            name=f"memory-access-update-{message_id}",
            retain_originals=True,
        )
        # Immutable membership captured BEFORE child dispatch, not inferred
        # from a later reader or a callback's mutable ambient context.
        task._kestrel_memory_access_admissions = admissions
        self._access_update_tasks.add(task)
        task.add_done_callback(self._access_update_done)
        return task

    def _raise_access_update_control(self) -> None:
        control = self._access_update_control
        if control is not None:
            raise retained_execution_error(control)

    def _access_update_done(self, task: asyncio.Task[None]) -> None:
        error = owned_task_error(task)
        if error is not None and is_execution_control_error(error):
            denied = execution_denial_scopes(error)
            admissions = getattr(task, "_kestrel_memory_access_admissions", ())
            original_scope_only = (
                bool(denied)
                and execution_commit_outcome(error) is None
                and all(scope in admissions for scope in denied)
            )
            if not original_scope_only:
                # Opaque/foreign, commit or retirement control is runtime
                # evidence. A pure denial proven ONLY to this child's exact
                # originals stays on its Task, not unrelated future turns.
                self._access_update_control = execution_terminal_error(
                    self._access_update_control, error
                )
        elif error is not None and not isinstance(error, asyncio.CancelledError):
            logger.warning("Memory access update failed: %s", error)
        self._access_update_tasks.discard(task)

    async def record_accesses(self, message_ids: Iterable[int], agent_id: str) -> None:
        """Record rehearsal only for memories a caller actually surfaced."""
        self._raise_access_update_control()
        accepted = []
        try:
            for message_id in dict.fromkeys(message_ids):
                accepted.append(self._schedule_access_update(message_id, agent_id))
            backend = getattr(getattr(self.conversations, "db", None), "backend", None)
            if current_execution_custody(backend):
                # Original scoped work may not outlive context publication.
                # Legacy unbound callers retain background behavior.
                await self._drain_access_update_tasks(accepted, require_completed=True)
        except BaseException as error:
            try:
                await self._drain_access_update_tasks(accepted, cancel=True)
            except BaseException as cleanup:
                raise execution_terminal_error(error, cleanup, retain_originals=True)
            raise

    async def drain_access_updates(self, *, cancel: bool = False) -> None:
        """Wait for scheduled access-count updates before storage lifecycle changes."""
        await self._drain_access_update_tasks(self._access_update_tasks, cancel=cancel)

    async def _drain_access_update_tasks(
        self,
        tasks: Iterable[asyncio.Task[None]],
        *,
        cancel: bool = False,
        require_completed: bool = False,
    ) -> None:
        """Join only the supplied owner's children; lifecycle drains supply all.

        A request cannot borrow another request's cancellation or scope-local
        receipt. Its own child must finish successfully before publication,
        including when a concurrent lifecycle shutdown cancelled that child.
        Explicit lifecycle cancellation still tolerates plain child withdrawal.
        """
        tasks = set(tasks)
        if cancel:
            for task in tasks:
                if not task.done():
                    task.cancel()

        cancellation = None
        child_controls = []
        for task in tasks:
            outcome = await await_owned_task(
                task, cancellation, cancel_on_caller_cancellation=True
            )
            cancellation = outcome.cancellation
            self._access_update_done(task)
            if outcome.error is not None and (
                require_completed or is_execution_control_error(outcome.error)
            ):
                child_controls.append(outcome.error)
        self._access_update_tasks.difference_update(tasks)
        originals = []
        for error in (self._access_update_control, *child_controls, cancellation):
            if error is not None and not any(error is prior for prior in originals):
                originals.append(error)
        if len(originals) > 1:
            # Finite child/caller originals do not mutate the hot receipt or
            # turn a narrow old request denial into a runtime-wide lifetime.
            raise BaseExceptionGroup("original memory access retirement", originals)
        if originals:
            raise retained_execution_error(originals[0])

    async def shutdown(self) -> None:
        """Cancel pending rehearsal-effect writes during component shutdown."""
        await self.drain_access_updates(cancel=True)

    def _calculate_score(
        self,
        content: str,
        query: Union[str, _RetrievalQuery],
        metadata: Dict[str, Any],
        emotional_context: Optional[MemoryMetadata],
        created_at: Optional[str | datetime],
        expanded_concepts: List[str],
        query_embedding: Optional[List[float]] = None,
        content_embedding: Optional[List[float]] = None,
        semantic_similarity: Optional[float] = None,
        vector_cosine_floor: float = 0.0,
    ) -> float:
        """
        Calculate weighted retrieval score.

        Components:
        - semantic: 25% (keyword + concept overlap, OR vector cosine
          when both query/content embeddings are present)
        - emotional: 20% (mood match)
        - importance: 20% (from metadata)
        - recency: 15% (with decay)
        - certainty: 10% (epistemic weight)
        - access: 10% (rehearsal effect)
        """
        return self._calculate_score_components(
            content=content,
            query=query,
            metadata=metadata,
            emotional_context=emotional_context,
            created_at=created_at,
            expanded_concepts=expanded_concepts,
            query_embedding=query_embedding,
            content_embedding=content_embedding,
            semantic_similarity=semantic_similarity,
            vector_cosine_floor=vector_cosine_floor,
        )["total"]

    def _calculate_score_components(
        self,
        content: str,
        query: Union[str, _RetrievalQuery],
        metadata: Dict[str, Any],
        emotional_context: Optional[MemoryMetadata],
        created_at: Optional[str | datetime],
        expanded_concepts: List[str],
        query_embedding: Optional[List[float]] = None,
        content_embedding: Optional[List[float]] = None,
        semantic_similarity: Optional[float] = None,
        vector_cosine_floor: float = 0.0,
    ) -> Dict[str, float]:
        """Return calibrated component scores and their weighted total."""
        # Parse metadata if string
        if isinstance(metadata, str):
            try:
                metadata = json.loads(metadata)
            except (json.JSONDecodeError, TypeError):
                metadata = {}

        # 1. Semantic score — vector cosine when we have embeddings
        # for BOTH sides, keyword overlap otherwise. Cosine is a
        # strict upgrade over keyword overlap (semantic similarity
        # without literal token co-occurrence requirement), so a
        # row with an embedding will score higher / lower
        # correctly relative to keyword-only rows in the same call.
        semantic = self._score_semantic(
            content, query, expanded_concepts,
            query_embedding=query_embedding,
            content_embedding=content_embedding,
            semantic_similarity=semantic_similarity,
            vector_cosine_floor=vector_cosine_floor,
        )

        # 2. Emotional score (mood congruence)
        emotional = self._score_emotional(metadata, emotional_context)

        # 3. Importance score (from metadata)
        importance = metadata.get("importance", 0.5)

        # Pinned memory boost -- agent-pinned memories always score high
        if metadata.get("decay_protected"):
            importance = max(importance, 0.9)

        # 4. Recency score (with decay)
        recency = self._score_recency(created_at, importance)

        # 5. Access score (rehearsal effect)
        access = self._score_access(metadata)

        # 6. Certainty score (epistemic weight)
        certainty = self._score_certainty(metadata)

        # Weighted combination
        total = (
            semantic * self.WEIGHT_SEMANTIC +
            emotional * self.WEIGHT_EMOTIONAL +
            importance * self.WEIGHT_IMPORTANCE +
            recency * self.WEIGHT_RECENCY +
            access * self.WEIGHT_ACCESS +
            certainty * self.WEIGHT_CERTAINTY
        )

        return {
            "semantic": semantic,
            "emotional": emotional,
            "importance": importance,
            "recency": recency,
            "access": access,
            "certainty": certainty,
            "total": total,
        }

    def _score_semantic(
        self,
        content: str,
        query: Union[str, _RetrievalQuery],
        expanded_concepts: List[str],
        query_embedding: Optional[List[float]] = None,
        content_embedding: Optional[List[float]] = None,
        semantic_similarity: Optional[float] = None,
        vector_cosine_floor: float = 0.0,
    ) -> float:
        """
        Score semantic relevance.

        Two paths:

        1. **Vector cosine** when both ``query_embedding`` and
           ``content_embedding`` are present (Ollama nomic-embed-text
           or whatever the conversation store is configured for).
           Combined 70% cosine + 30% concept-bonus so the
           concept-expansion path from :class:`AssociativeLinker` still
           rewards related-concept matches the embedding might miss
           on short utterances.
        2. **Tokenized lexical overlap** fallback when embeddings aren't
           available. It reuses conversation search's canonical wrapper,
           punctuation, stopword, and negation semantics rather than a second
           whitespace tokenizer.

        Mixing both paths within a single ``retrieve()`` call is
        intentional: rows written before the Phase-2 migration / while
        Ollama was down get keyword scores; new rows get cosine. The
        scores use the same no-match=0 and exact-match=1 calibration so this doesn't
        produce a discontinuity in the final ranking.
        """
        projected_content = _strip_search_wrappers(content)
        lexical = _token_match_score(
            _RetrievalQuery.of(query).tokens, projected_content.lower()
        )
        # Candidate generation deliberately accepts any overlap so it cannot
        # hide an old exact fact before final scoring. Eligibility uses the
        # canonical match threshold: a single shared word in a two-token
        # unknown query ("favorite planet" → "favorite breakfast") is noise,
        # not 50%-relevant memory evidence.
        if lexical < _TOKEN_MATCH_THRESHOLD:
            lexical = 0.0

        if semantic_similarity is not None:
            calibrated_vector = max(
                0.0,
                (semantic_similarity - vector_cosine_floor)
                / (1.0 - vector_cosine_floor),
            )
            core_relevance = max(lexical, min(1.0, calibrated_vector))
            content_lower = projected_content.lower()
            concept_score = 0.0
            if expanded_concepts:
                concept_matches = sum(
                    1 for c in expanded_concepts if c in content_lower
                )
                concept_score = min(1.0, concept_matches / len(expanded_concepts))
            return core_relevance * 0.7 + concept_score * 0.3

        if query_embedding is not None and content_embedding is not None:
            cosine = _cosine_unit(query_embedding, content_embedding)
            if cosine is not None:
                calibrated_vector = max(
                    0.0,
                    (cosine - vector_cosine_floor)
                    / (1.0 - vector_cosine_floor),
                )
                core_relevance = max(lexical, min(1.0, calibrated_vector))
                content_lower = projected_content.lower()
                concept_score = 0.0
                if expanded_concepts:
                    concept_matches = sum(
                        1 for c in expanded_concepts if c in content_lower
                    )
                    concept_score = min(
                        1.0, concept_matches / len(expanded_concepts)
                    )
                # Same 70/30 split the keyword path uses — keeps the
                # weighting between "core signal" and "concept-expansion
                # bonus" consistent across paths.
                return core_relevance * 0.7 + concept_score * 0.3

        content_lower = projected_content.lower()

        # Concept match bonus
        concept_score = 0.0
        if expanded_concepts:
            concept_matches = sum(
                1 for c in expanded_concepts if c in content_lower
            )
            concept_score = min(1.0, concept_matches / len(expanded_concepts))

        # Combine: 70% keyword, 30% concept
        return lexical * 0.7 + concept_score * 0.3

    def _get_vector_session_factory(self):
        """Build/reuse the SQLAlchemy factory backing vector search."""
        db = getattr(self.conversations, "db", None)
        execution_owner = getattr(db, "backend", None)
        require_execution_work(execution_owner)
        if db is None:
            self._sqla_factory_unavailable = True
            return None
        if self._sqla_factory_unavailable:
            return None

        try:
            from kestrel_sovereign.storage.sqla import make_session_factory

            return make_session_factory(db, native_read_fallback=True)
        except Exception as e:
            if is_execution_control_error(e):
                raise
            logger.info(
                "SQLAlchemy session factory unavailable for memory retrieval "
                "vector search (%s); falling back to legacy row embeddings.",
                e,
            )
            self._sqla_factory_unavailable = True
            return None

    async def _semantic_similarities_via_vector_backend(
        self,
        query_embedding: List[float],
        agent_id: str,
        current_profile_id: Optional[str],
        k: int,
    ) -> Dict[str, float]:
        """Return normalized semantic similarities from the vector backend.

        Empty dict means "no vector signal"; the caller falls back to the
        existing keyword/row-embedding path.
        """
        if k <= 0:
            return {}

        session_factory = self._get_vector_session_factory()
        if session_factory is None:
            return {}

        try:
            from kestrel_sovereign.storage.sqla import build_conversation_message_spec
            from kestrel_sovereign.storage.vector import get_vector_backend

            spec = build_conversation_message_spec(dimension=len(query_embedding))
            backend = get_vector_backend(session_factory, spec)
            filter_kwargs: Dict[str, Any] = {
                "agent_id": agent_id,
                "deleted_at": None,
                "archived_at": None,
            }
            if current_profile_id is not None:
                filter_kwargs["embedding_profile_id"] = current_profile_id

            top_k = await backend.knn(
                _pack_embedding(query_embedding),
                k=k,
                filter=filter_kwargs,
            )
        except Exception as e:
            if is_execution_control_error(e):
                raise
            logger.warning(
                "Vector-backend memory retrieval failed (%s); falling back to "
                "legacy row-embedding path.", e,
            )
            return {}

        return {
            str(row_id): _similarity_to_unit(similarity)
            for row_id, similarity in top_k
        }

    async def _embed_query(self, query: str) -> Optional[List[float]]:
        """Embed the retrieval query with the conversation store's
        configured embedding service.

        Returns ``None`` (and the retriever silently falls back to
        keyword overlap for every row this call) when:

        - The conversation store has no embedding service (opted out
          via ``KESTREL_DISABLE_CONVERSATION_EMBEDDINGS=true``, or
          lazy-acquire failed).
        - The service raises (Ollama outage, model missing, timeout).
        - The query is empty / whitespace.

        Critically the SAME embedding service that WROTE the row
        embeddings must produce the QUERY embedding — different
        models would render cosine meaningless. We pull it from the
        conversation store directly to guarantee that.
        """
        service = getattr(self.conversations, "embedding_service", None)
        if service is None:
            return None
        if not query or not query.strip():
            return None
        try:
            from kestrel_sovereign.llm.embedding_service import (
                aembed_retrieval_query,
            )

            embedding = await aembed_retrieval_query(service, query)
        except Exception as e:
            if is_execution_control_error(e):
                raise
            logger.warning(
                "Query embedding failed (falling back to keyword "
                "overlap for this retrieve): %s", e,
            )
            return None
        if not embedding:
            return None
        return list(embedding)

    def _query_similarity_floor(self) -> float:
        """Read model-specific cosine calibration from the embedding service."""
        service = getattr(self.conversations, "embedding_service", None)
        floor_getter = getattr(service, "retrieval_similarity_floor", None)
        if not callable(floor_getter):
            return 0.0
        try:
            floor = float(floor_getter())
        except (TypeError, ValueError):
            return 0.0
        return max(0.0, min(0.99, floor))

    def _score_emotional(
        self,
        metadata: Dict[str, Any],
        emotional_context: Optional[MemoryMetadata]
    ) -> float:
        """
        Score emotional congruence.

        Memories matching current emotional state are retrieved easier
        (mood-congruent recall).
        """
        if not emotional_context:
            return 0.5  # Neutral if no context

        memory_valence = metadata.get("emotional_valence", 0.0)
        # New tagger rows carry attribution confidence. Legacy rows omit it
        # and retain their historical full-strength behavior.
        confidence = metadata.get("emotional_confidence")
        if confidence is not None:
            try:
                memory_valence *= max(0.0, min(1.0, float(confidence)))
            except (TypeError, ValueError):
                memory_valence = 0.0
        context_valence = emotional_context.emotional_valence

        # Same-direction valence is a match
        # Both positive or both negative
        if memory_valence * context_valence > 0:
            # Stronger match for stronger emotions
            match_strength = min(abs(memory_valence), abs(context_valence))
            return 0.5 + match_strength * 0.5
        elif memory_valence * context_valence < 0:
            # Opposite valence lowers recall in proportion to reliable
            # evidence. Confidence has already attenuated memory_valence;
            # using only the sign here would give a 1%-confidence third-party
            # emotion the same full penalty as a certain first-person one.
            mismatch_strength = min(abs(memory_valence), abs(context_valence))
            return 0.5 - mismatch_strength * 0.2
        else:
            # One or both neutral
            return 0.5

    def _score_recency(
        self,
        created_at: Optional[str | datetime],
        importance: float
    ) -> float:
        """
        Score recency with Ebbinghaus-inspired decay.

        Important memories decay slower (higher importance = longer half-life).

        ``created_at`` is ISO text on SQLite and asyncpg's native naive-UTC
        ``datetime`` on PostgreSQL. Both must score as the same stored instant,
        as :func:`calculate_decay` already does (#4522): passing the PostgreSQL
        datetime through unchanged raised ``TypeError`` against the aware
        ``now`` and every memory fell back to the neutral 0.5, so recency had
        no effect on ranking there.
        """
        if not created_at:
            return 0.5  # Neutral if no timestamp

        try:
            from .timestamps import timestamp_column_value

            created = timestamp_column_value(created_at)
            if created.tzinfo is None:
                # Stored timestamps are UTC on both backends.
                created = created.replace(tzinfo=timezone.utc)

            now = datetime.now(timezone.utc)
            days_old = (now - created).total_seconds() / 86400

            # Importance extends half-life: 1.0 to 3.0x multiplier
            half_life = self.DECAY_HALF_LIFE_DAYS * (1.0 + importance * 2.0)

            # Exponential decay: strength = 0.5 ^ (days / half_life)
            decay = 0.5 ** (days_old / half_life)

            return decay

        except (ValueError, TypeError) as e:
            logger.debug(f"Could not parse timestamp {created_at}: {e}")
            return 0.5

    def _score_access(self, metadata: Dict[str, Any]) -> float:
        """
        Score based on access frequency (rehearsal effect).

        Frequently accessed memories are easier to retrieve.
        """
        access_count = metadata.get("access_count", 0)

        # Logarithmic scaling (diminishing returns)
        # 0 accesses = 0.0, 10 accesses = ~0.77, 100 accesses = ~1.0
        import math
        if access_count <= 0:
            return 0.0
        return min(1.0, math.log10(access_count + 1) / 2)

    def _score_certainty(self, metadata: Dict[str, Any]) -> float:
        """Score based on epistemic certainty.

        Higher-certainty claims score higher — the agent is more
        confident in them and they should surface more readily.
        Messages without epistemic metadata get a neutral 0.5.
        """
        claim_certainty = metadata.get("claim_certainty")
        if claim_certainty is None:
            return 0.5
        return float(claim_certainty)

    async def retrieve_by_emotion(
        self,
        agent_id: str,
        emotion: str,
        limit: int = 10
    ) -> List[Dict[str, Any]]:
        """
        Retrieve memories tagged with specific emotion.

        Args:
            agent_id: Agent ID
            emotion: Emotion category (e.g., "joy", "sadness")
            limit: Max results

        Returns:
            List of matching messages sorted by importance
        """
        self._raise_access_update_control()
        history = await self.conversations.get_conversation_history(limit=1000)

        matching = []
        for msg in history:
            metadata = msg.get("metadata", {})
            if isinstance(metadata, str):
                try:
                    metadata = json.loads(metadata)
                except (json.JSONDecodeError, TypeError):
                    metadata = {}

            categories = metadata.get("emotional_categories", [])
            if emotion in categories:
                msg_copy = dict(msg)
                msg_copy["importance"] = metadata.get("importance", 0.5)
                matching.append(msg_copy)

        # Sort by importance descending
        matching.sort(key=lambda x: x.get("importance", 0.5), reverse=True)

        return matching[:limit]

    async def retrieve_important(
        self,
        agent_id: str,
        min_importance: float = 0.7,
        limit: int = 10
    ) -> List[Dict[str, Any]]:
        """
        Retrieve highly important memories.

        Args:
            agent_id: Agent ID
            min_importance: Minimum importance threshold
            limit: Max results

        Returns:
            List of important messages sorted by importance
        """
        self._raise_access_update_control()
        history = await self.conversations.get_conversation_history(limit=1000)

        important = []
        for msg in history:
            metadata = msg.get("metadata", {})
            if isinstance(metadata, str):
                try:
                    metadata = json.loads(metadata)
                except (json.JSONDecodeError, TypeError):
                    metadata = {}

            importance = metadata.get("importance", 0.5)
            if importance >= min_importance:
                msg_copy = dict(msg)
                msg_copy["importance"] = importance
                msg_copy["importance_reasons"] = metadata.get("importance_reasons", [])
                important.append(msg_copy)

        # Sort by importance descending
        important.sort(key=lambda x: x.get("importance", 0.5), reverse=True)

        return important[:limit]

    async def update_access(
        self,
        message_id: int,
        agent_id: str
    ) -> None:
        """
        Update access count for a retrieved message.

        Called when a message is retrieved to strengthen the memory.
        This implements the rehearsal effect — accessed memories
        decay slower (see calculate_decay below).

        Uses the store's atomic JSON-set increment under the hood so
        two concurrent retrievals of the same memory both register
        instead of racing on a read-modify-write of the same counter.

        Args:
            message_id: Database ID of the message
            agent_id: Agent ID for verification (currently unused; store is
                      already agent-scoped)
        """
        self._raise_access_update_control()
        if not self.conversations or message_id is None:
            return

        try:
            await self.conversations.atomic_increment_metadata_counter(
                message_id,
                counter_field="access_count",
                timestamp_field="last_accessed",
            )
        except Exception as e:
            if is_execution_control_error(e):
                raise
            # Never let rehearsal-effect bookkeeping break retrieval
            logger.warning(f"update_access failed for message {message_id}: {e}")

    async def update_applied(
        self,
        message_id: int,
        agent_id: str,
    ) -> bool:
        """
        Record that a retrieved memory was demonstrably applied.

        Distinct from ``update_access``: access is incremented when the
        retriever scores a memory into the context window, applied is
        incremented when the agent's downstream loop (typically the
        reflection / pre-sleep hook) attests that the memory was
        load-bearing for the decision that followed.  Without this
        distinction, decoration that's retrieved every session is
        indistinguishable from memory that's actually steering the
        agent.

        Auto-detection of "applied" is intentionally out of scope of
        this primitive; this method is the write path and reflection
        decides when to call it.  See #1326.

        Uses the same atomic increment helper ``update_access`` uses so
        concurrent reflection hooks marking the same memory as applied
        can't lose increments to a read-modify-write race.

        Unlike ``update_access``, a failed write propagates (#3544). An
        attestation is a judgment its caller made and will not remake once
        it has moved past the retrieval, so the caller must learn when the
        increment was lost.

        Args:
            message_id: Database ID of the message
            agent_id: Agent ID for verification (currently unused; store
                is already agent-scoped, parameter matches
                ``update_access`` shape so the two write paths feel
                symmetric to callers).

        Returns:
            ``True`` once the increment is written; ``False`` when
            nothing was written: no store, no id, or no row of this agent
            with that id.
        """
        self._raise_access_update_control()
        if not self.conversations or message_id is None:
            return False

        return await self.conversations.atomic_increment_metadata_counter(
            message_id,
            counter_field="applied_count",
            timestamp_field="last_applied",
        )


def calculate_decay(
    created_at: str | datetime,
    importance: float = 0.5,
    access_count: int = 0,
    decay_protected: bool = False,
    half_life_days: int = 30,
    applied_count: int = 0,
) -> float:
    """
    Calculate current memory strength based on decay.

    Standalone function for use in consolidation and other contexts.

    The ``access_count`` and ``applied_count`` parameters carry distinct
    signal:

    * ``access_count`` — the memory was retrieved into the agent's
      context window.  This is the rehearsal-effect signal from
      Ebbinghaus and is correctly modest in magnitude — every load
      shouldn't materially extend a memory's lifespan.
    * ``applied_count`` — the memory demonstrably changed what the
      agent did next (populated via ``MemorySystem.mark_applied`` from
      reflection / pre-sleep hooks; see #1326).  A higher boost
      coefficient than ``access_count`` rewards load-bearing memories
      over ones that merely keep getting recalled.

    Concretely the boost curves are:

    * access:  ``1.0 + log10(n + 1) * 0.5``  (n=1 → +0.15, n=10 → +0.52, n=100 → +1.0)
    * applied: ``1.0 + log10(n + 1) * 1.0``  (n=1 → +0.30, n=10 → +1.00, n=100 → +2.00)

    The boosts multiply, so a memory that's been both accessed and
    applied compounds — the system rewards being *useful* over being
    *familiar*, but doesn't punish familiarity either.

    Args:
        created_at: ISO text or native database datetime of memory creation
        importance: Importance score (0.0 to 1.0)
        access_count: Number of times retrieved
        decay_protected: If True, returns 1.0 (no decay)
        half_life_days: Base half-life in days
        applied_count: Number of times the memory was demonstrably
            applied to a downstream decision.  Defaults to 0 so existing
            callers that pre-date #1326 get unchanged behavior.

    Returns:
        Memory strength from 0.0 to 1.0
    """
    if decay_protected:
        return 1.0

    try:
        # Native PostgreSQL TIMESTAMP values are naive UTC datetimes; SQLite
        # retains ISO text. Both must decay as the same stored instant.
        from .timestamps import timestamp_column_value

        created = timestamp_column_value(created_at)
        if created.tzinfo is None:
            created = created.replace(tzinfo=timezone.utc)

        now = datetime.now(timezone.utc)
        days_old = (now - created).total_seconds() / 86400

        # Importance extends half-life
        effective_half_life = half_life_days * (1.0 + importance * 2.0)

        # Access boosts half-life (rehearsal effect — modest)
        if access_count > 0:
            import math
            access_boost = 1.0 + math.log10(access_count + 1) * 0.5
            effective_half_life *= access_boost

        # Applied boosts half-life more strongly than access — being
        # load-bearing is a stronger signal than being retrieved.
        if applied_count > 0:
            import math
            applied_boost = 1.0 + math.log10(applied_count + 1) * 1.0
            effective_half_life *= applied_boost

        # Exponential decay
        decay = 0.5 ** (days_old / effective_half_life)

        return decay

    except (ValueError, TypeError):
        return 0.5
