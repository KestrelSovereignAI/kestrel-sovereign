"""
OpenRouter LLM Adapter

Adapter for OpenRouter - a meta-provider aggregating multiple LLM providers.
Extends OpenAIAdapter since OpenRouter uses OpenAI-compatible API.

OpenRouter provides access to models from:
- Anthropic (Claude)
- OpenAI (GPT-4, etc.)
- Google (Gemini)
- Meta (Llama)
- Mistral
- And many more...

Key features:
- Dynamic model discovery from OpenRouter's /models endpoint
- Rich model metadata (pricing, context length, capabilities)
- OpenAI-compatible chat completions API
"""

from contextlib import aclosing
import os
import logging
from contextlib import asynccontextmanager
from kestrel_sovereign.execution_custody import (
    close_native_execution_stream,
    owned_native_http_client,
    owned_execution_stream, retain_native_execution_http_client_close, is_execution_control_error,
    execution_cleanup_debts,
)
from dataclasses import replace
import httpx
from typing import List, Optional, Dict, Any, Type, AsyncIterator, TYPE_CHECKING, Union
import openai

if TYPE_CHECKING:
    from .embedding_discovery import EmbeddingModelInfo

from pydantic import BaseModel

from .adapter import LLMResponse, ReportedUsage
from kestrel_sdk.llm import ProviderCapabilities
from kestrel_sdk.llm.decisions import (
    DecisionModelInfo,
    DecisionTransportError,
    ValidatedDecisionRequest,
)
from .decisions.http import post_systemone, systemone_body
from .openai_adapter import OpenAIAdapter
from .model_metadata import ModelInfo, ModelCategory
from .output_ceiling import reported_token_limit
from kestrel_sovereign.kestrel_config.constants import HTTP_TIMEOUT_DEFAULT
from kestrel_sovereign.kestrel_config.defaults import get_openrouter_api_base

logger = logging.getLogger(__name__)


class OpenRouterAdapter(OpenAIAdapter):
    """
    Adapter for OpenRouter - a meta-provider aggregating multiple LLM providers.

    OpenRouter provides a unified OpenAI-compatible API for accessing models from
    many providers. This adapter extends OpenAIAdapter with OpenRouter-specific
    model discovery.

    Environment variables:
        OPENROUTER_API_KEY: Required API key for OpenRouter
        OPENROUTER_SITE_URL: Optional site URL for leaderboard attribution
        OPENROUTER_APP_NAME: Optional app name for leaderboard attribution
    """

    def __init__(
        self,
        *,
        embedding_model: Optional[str] = None,
        embedding_dim: Optional[int] = None,
        supports_embeddings: Optional[bool] = None,
    ):
        # Start from the base with embeddings OFF; OpenRouter must NOT inherit
        # OpenAI's ``text-embedding-3-small`` default. As a meta-provider it
        # only embeds when a route explicitly configures an embedding model
        # (#2288) — advertising what the ROUTE serves, not what the vendor's
        # catalog theoretically offers.
        super().__init__(name="openrouter", supports_embeddings=False)
        self._embedding_model = str(embedding_model) if embedding_model else None
        self._embedding_dim = int(embedding_dim) if embedding_dim else None
        if supports_embeddings is None:
            supports_embeddings = bool(self._embedding_model)
        # A route can't claim embeddings without a model to serve them.
        self._supports_embeddings = bool(supports_embeddings) and bool(
            self._embedding_model
        )

        self.base_url = get_openrouter_api_base()

        # Get API key
        self.api_key = os.environ.get("OPENROUTER_API_KEY")

        # Optional attribution headers
        self.site_url = os.environ.get("OPENROUTER_SITE_URL", "https://kestrel.ai")
        self.app_name = os.environ.get("OPENROUTER_APP_NAME", "Kestrel")

    def provider_capabilities(self) -> ProviderCapabilities:
        capabilities = super().provider_capabilities()
        return replace(
            capabilities,
            # Truthful, ROUTE-scoped embedding advertisement (#2288): only when
            # an embedding model is actually configured for this route.
            supports_embeddings=self._supports_embeddings,
            # Decision models are served on their own systemone surface; which
            # ones exist is discovery state, not this static flag (#3424).
            supports_decisions=True,
            embedding_model=self._embedding_model,
            embedding_dim=self._embedding_dim,
            model_dependent=("tools", "vision", "structured_output"),
            notes=(
                "OpenRouter forwards requests to many upstream providers; per-model support is authoritative.",
                "The adapter can send OpenAI-compatible tools, images, and response_format payloads.",
            ),
        )

    def embedding_space_id(self) -> Optional[str]:
        """Model-keyed embedding space id for the meta-provider route (#2288).

        OpenRouter is a meta-provider, so the coordinate space a vector lives
        in is determined by the *upstream* model, not by "openrouter". Two
        different upstream models reached through the same route are different
        spaces; the SAME upstream model reached through OpenRouter or directly
        is the same space. Key on the upstream model id (stripped of the
        ``vendor/`` routing prefix) plus the served dimension — e.g.
        ``qwen/qwen3-embedding-0.6b`` at 768 dims → ``qwen3-embedding-0.6b@768``.
        Matryoshka truncation makes the same model at a different dimension a
        different space, so the dim is part of the key. Returns ``None`` when no
        embedding model / dimension is configured (nothing to stamp).
        """
        if not self._embedding_model or not self._embedding_dim:
            return None
        upstream = self._embedding_model.split("/", 1)[-1]
        return f"{upstream}@{int(self._embedding_dim)}"

    async def aembed(
        self,
        client: openai.AsyncOpenAI,
        text: str,
        *,
        model: Optional[str] = None,
        dimensions: Optional[int] = None,
        usage_sink: Optional[ReportedUsage] = None,
        **kwargs: Any,
    ) -> Optional[List[float]]:
        """Embed one text via OpenRouter's OpenAI-compatible ``/v1/embeddings``.

        No hardcoded default model: a meta-provider embedding call requires an
        explicit model (route config ``embedding_model`` or the ``model`` arg).
        Forwards the configured ``dimensions`` for Matryoshka-capable models.
        """
        model = model or self._embedding_model
        if not model:
            raise ValueError(
                "OpenRouter embeddings require an explicit embedding model "
                "(set route-level 'embedding_model', e.g. "
                "'qwen/qwen3-embedding-0.6b'); no default is assumed for a "
                "meta-provider."
            )
        if dimensions is None:
            dimensions = self._embedding_dim
        return await super().aembed(
            client,
            text,
            model=model,
            dimensions=dimensions,
            usage_sink=usage_sink,
            **kwargs,
        )

    async def aembed_batch(
        self,
        client: openai.AsyncOpenAI,
        texts: List[str],
        *,
        model: Optional[str] = None,
        dimensions: Optional[int] = None,
        usage_sink: Optional[ReportedUsage] = None,
        **kwargs: Any,
    ) -> List[Optional[List[float]]]:
        model = model or self._embedding_model
        if not model:
            raise ValueError(
                "OpenRouter embeddings require an explicit embedding model "
                "(set route-level 'embedding_model', e.g. "
                "'qwen/qwen3-embedding-0.6b'); no default is assumed for a "
                "meta-provider."
            )
        if dimensions is None:
            dimensions = self._embedding_dim
        return await super().aembed_batch(
            client,
            texts,
            model=model,
            dimensions=dimensions,
            usage_sink=usage_sink,
            **kwargs,
        )

    def _get_client(self) -> openai.AsyncOpenAI:
        """Create an OpenAI client configured for OpenRouter."""
        if not self.api_key:
            raise ValueError("OPENROUTER_API_KEY environment variable not set")

        return openai.AsyncOpenAI(
            api_key=self.api_key,
            base_url=self.base_url,
            default_headers={
                "HTTP-Referer": self.site_url,
                "X-Title": self.app_name,
            },
            # max_retries=0: llm/retry.py is the single retry owner.
            max_retries=0,
        )

    def _prepare_chat_completion_request(self, request_kwargs, *, model, options=None):
        from ..services.sponsor_dispatch import current_dispatch
        from .sponsor_transport import SponsorTransport

        result = super()._prepare_chat_completion_request(request_kwargs, model=model, options=options)
        dispatch = current_dispatch()
        return SponsorTransport(dispatch).options(model, result) if dispatch else result

    @asynccontextmanager
    async def _client_lifetime(self, client):
        """A supplied route is borrowed; an implicit SDK is request-owned."""
        from ..services.sponsor_dispatch import current_dispatch
        from .sponsor_transport import SponsorTransport

        dispatch = current_dispatch()
        if dispatch is not None:
            # A borrowed route client can carry the owner's BYOK credential.
            endpoint = str(client.base_url) if client is not None else self.base_url
            client = SponsorTransport(dispatch).client(endpoint)
        elif client is not None:
            yield client
            return
        else:
            client = self._get_client()
        try:
            yield client
        finally:
            await close_native_execution_stream(client)

    @staticmethod
    def _with_usage_accounting(kwargs: Dict[str, Any]) -> Dict[str, Any]:
        """Inject OpenRouter's ``usage: {include: true}`` into ``extra_body``.

        Surfaces the exact per-generation ``usage.cost`` (USD) so the metering
        callback can bill actual cost (+ margin) instead of recomputing from a
        models-pricing table that drifts from the real charge. Merges rather
        than clobbers a caller-supplied ``extra_body``.
        See kestrel #1806 / frinz #359.
        """
        kwargs = dict(kwargs)
        extra_body = dict(kwargs.pop("extra_body", None) or {})
        usage_opt = dict(extra_body.get("usage") or {})
        usage_opt.setdefault("include", True)
        extra_body["usage"] = usage_opt
        kwargs["extra_body"] = extra_body
        return kwargs

    async def get_response(
        self,
        client: Optional[openai.AsyncOpenAI],
        model: str,
        messages: List[Dict[str, Any]],
        format: Optional[str] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
        response_format: Optional[Type[BaseModel]] = None,
        **kwargs
    ) -> LLMResponse:
        """
        Get a response from an OpenRouter model.

        If no client is provided, creates one configured for OpenRouter.
        """
        async with self._client_lifetime(client) as client:
            return await super().get_response(
                client=client,
                model=model,
                messages=messages,
                format=format,
                tools=tools,
                response_format=response_format,
                **self._with_usage_accounting(kwargs)
            )

    async def get_streaming_response(
        self,
        client: Optional[openai.AsyncOpenAI],
        model: str,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        response_format: Optional[Type[BaseModel]] = None,
        **kwargs
    ) -> AsyncIterator[Union[str, LLMResponse]]:
        """Yield plain text and one terminal response from the canonical stream."""
        async with aclosing(self._plain_stream(
            client=client, model=model, messages=messages, tools=tools,
            response_format=response_format, **kwargs,
        )) as stream:
            async for item in stream:
                yield item

    async def get_streaming_response_with_tools(
        self,
        client: Optional[openai.AsyncOpenAI],
        model: str,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        response_format: Optional[Type[BaseModel]] = None,
        **kwargs
    ) -> AsyncIterator[Union[str, LLMResponse]]:
        """Get a streaming response with tool call detection."""
        async with self._client_lifetime(client) as client:
            async with owned_execution_stream(self, super().get_streaming_response_with_tools(
                client=client,
                model=model,
                messages=messages,
                tools=tools,
                response_format=response_format,
                **self._with_usage_accounting(kwargs)
            )) as owned_stream:
                async for item in owned_stream:
                    yield item

    async def list_models(self, client: Any = None) -> List[ModelInfo]:
        """Fetch models from OpenRouter API with rich metadata.

        ``client`` is accepted for contract symmetry with
        :meth:`get_response` (SDK 0.5.0). OpenRouter's catalog is
        served from a fixed URL with bearer-token auth that this
        adapter manages via its own ``httpx.AsyncClient``, so the
        parameter is ignored here.

        OpenRouter's /models endpoint returns detailed information including:
        - Model ID (e.g., "anthropic/claude-3-opus")
        - Display name
        - Description
        - Context length (``context_length``) and output ceiling
          (``top_provider.max_completion_tokens``); a limit the catalog does
          not report stays ``None`` rather than becoming a guessed number
        - Pricing (per token)
        - Supported features (vision, tools, etc.)

        Returns:
            List of ModelInfo objects for all available OpenRouter models
        """
        if not self.api_key:
            logger.warning("OPENROUTER_API_KEY not set, returning empty model list")
            return []

        try:
            async with owned_native_http_client(httpx.AsyncClient()) as http_client:
                retain_native_execution_http_client_close(http_client)
                response = await http_client.get(
                    f"{self.base_url}/models",
                    headers={"Authorization": f"Bearer {self.api_key}"},
                    timeout=HTTP_TIMEOUT_DEFAULT
                )
                response.raise_for_status()
                data = response.json()

            models = []
            for m in data.get("data", []):
                model_id = m.get("id", "")
                if not model_id:
                    continue

                # Extract underlying provider from model ID (e.g., "anthropic/claude-3-opus")
                underlying_provider = model_id.split("/")[0] if "/" in model_id else None

                # Parse capabilities
                architecture = m.get("architecture", {})
                supported_params = m.get("supported_parameters", [])
                input_modalities = architecture.get("input_modalities", [])

                supports_vision = "image" in input_modalities
                supports_tools = "tools" in supported_params or "tool_choice" in supported_params

                # Parse pricing (OpenRouter uses per-token pricing)
                # #2814: neither local is read — ModelInfo has no pricing field,
                # so this conversion is discarded and OpenRouter cost is never
                # surfaced. Either wire pricing onto ModelInfo or drop the block;
                # kept for now so the unfinished intent stays visible.
                pricing = m.get("pricing", {})
                # OpenRouter prices are strings like "0.00001" per token
                try:
                    input_price = float(pricing.get("prompt", "0")) * 1_000_000  # noqa: F841 - see #2814
                    output_price = float(pricing.get("completion", "0")) * 1_000_000  # noqa: F841 - see #2814
                except (ValueError, TypeError):
                    input_price = 0.0  # noqa: F841 - see #2814
                    output_price = 0.0  # noqa: F841 - see #2814

                # Determine category
                category = ModelCategory.CHAT
                if "embedding" in model_id.lower():
                    category = ModelCategory.EMBEDDING
                elif "image" in model_id.lower() or "vision" in model_id.lower():
                    category = ModelCategory.IMAGE

                models.append(ModelInfo(
                    id=model_id,
                    provider="openrouter",
                    display_name=m.get("name", model_id),
                    description=m.get("description"),
                    category=category,
                    is_featured=False,  # Will be enriched from catalog
                    is_hidden=False,
                    # #3355: a record without ``context_length`` has an
                    # unknown window, not a 4,096-token one. ``None`` lets
                    # the catalog override apply and the token counter name
                    # the model as unknown; a number here would be persisted
                    # to the discovered-limits cache as if reported.
                    context_limit=reported_token_limit(m.get("context_length")),
                    output_limit=reported_token_limit(
                        (m.get("top_provider") or {}).get("max_completion_tokens")
                    ),
                    supports_vision=supports_vision,
                    supports_tools=supports_tools,
                    supports_streaming=True,  # OpenRouter streams every chat route
                    # Carry the upstream substrate (e.g. ``anthropic`` from
                    # ``anthropic/claude-3-opus``) so UI can facet the
                    # meta-provider catalog without re-parsing ids (#2262).
                    underlying_provider=underlying_provider,
                ))

            logger.info(f"OpenRouter: discovered {len(models)} models")
            return models

        except httpx.HTTPError as e:
            if is_execution_control_error(e) or execution_cleanup_debts(e):
                raise
            logger.warning(f"OpenRouter HTTP error during model discovery: {e}")
            return []
        except Exception as e:
            if is_execution_control_error(e) or execution_cleanup_debts(e):
                raise
            logger.warning(f"OpenRouter model discovery failed: {e}")
            return []

    #: OpenRouter's generic ``/models`` listing OMITS embedding models, so it
    #: cannot derive embeddings from the chat listing — it makes a dedicated
    #: ``/embeddings/models`` call instead (#2433). Overrides the OpenAI base.
    derives_embeddings_from_chat_listing: bool = False

    async def list_embedding_models(
        self, client: Any = None, chat_models: Any = None
    ) -> List["EmbeddingModelInfo"]:
        """Discover OpenRouter embedding models from the DEDICATED endpoint (#2338).

        OpenRouter serves embedding models from ``GET /api/v1/embeddings/models``,
        NOT the generic ``/models`` list (which omits them entirely, and
        ``?category=embedding`` returns empty). Verified live 2026-07-10: 26
        models with metadata (gemini-embedding-2, pplx-embed-v1,
        qwen3-embedding-8b, gte, e5, ...).

        ``client``/``chat_models`` are accepted for contract symmetry;
        OpenRouter's catalog is fetched with this adapter's own bearer-token
        ``httpx.AsyncClient`` and the chat listing carries no embedding ids.

        A dedicated-endpoint FAILURE is NOT swallowed here (#2433): it
        propagates to :meth:`ModelDiscoveryMixin._discover_embedding_for_route`,
        which is the layer that knows whether the route explicitly claims
        embedding support — and therefore whether the failure is a loud ERROR
        (claiming route) or an expected-unsupported INFO. Returning ``[]`` here
        would erase that distinction and bury every failure as a warning. Only a
        genuinely-unconfigured route (no ``api_key``) short-circuits to ``[]``.
        """
        from .embedding_discovery import EmbeddingModelInfo

        if not self.api_key:
            logger.warning(
                "OPENROUTER_API_KEY not set, returning empty embedding model list"
            )
            return []

        url = f"{self.base_url}/embeddings/models"
        async with owned_native_http_client(httpx.AsyncClient()) as http_client:
            retain_native_execution_http_client_close(http_client)
            response = await http_client.get(
                url,
                headers={"Authorization": f"Bearer {self.api_key}"},
                timeout=HTTP_TIMEOUT_DEFAULT,
            )
            response.raise_for_status()
            payload = response.json()

        results: List[EmbeddingModelInfo] = []
        for m in payload.get("data", []):
            model_id = m.get("id") or m.get("canonical_slug") or ""
            if not model_id:
                continue
            native_dim, dim_options = self._parse_openrouter_embedding_dims(m)
            results.append(EmbeddingModelInfo(
                id=model_id,
                provider="openrouter",
                display_name=m.get("name") or model_id,
                native_dim=native_dim,
                dim_options=dim_options,
                context_limit=m.get("context_length"),
                description=m.get("description"),
            ))

        logger.info(f"OpenRouter: discovered {len(results)} embedding models")
        return results

    async def adecide(
        self,
        client: Any,
        model: str,
        request: ValidatedDecisionRequest,
        *,
        timeout: float,
    ) -> Dict[str, Any]:
        """Answer a decision request via OpenRouter's ``/systemone`` passthrough (#3424).

        OpenRouter serves decision models only on this typed surface; they are
        not chat-completions models. The canonical systemone request is sent
        as-is with the model id; the raw response (including OpenRouter's
        ``usage.cost``) is returned for the framework to normalise.
        """
        if not self.api_key:
            raise DecisionTransportError("openrouter: OPENROUTER_API_KEY is not set")
        return await post_systemone(
            f"{self.base_url}/systemone",
            systemone_body(model, request),
            timeout=timeout,
            headers={"Authorization": f"Bearer {self.api_key}"},
            route="openrouter",
        )

    async def list_decision_models(self, client: Any = None) -> List[DecisionModelInfo]:
        """Discover decision models from the catalog's ``decisions`` output modality.

        ``GET /models?output_modalities=decisions`` returns exactly the
        ``text->decisions`` models (verified live 2026-10-02). The plain
        ``/models`` listing omits them, so they never appear as chat models.
        Failures propagate so discovery can mark the route stale.
        """
        if not self.api_key:
            return []
        async with owned_native_http_client(httpx.AsyncClient()) as http_client:
            retain_native_execution_http_client_close(http_client)
            response = await http_client.get(
                f"{self.base_url}/models",
                params={"output_modalities": "decisions"},
                headers={"Authorization": f"Bearer {self.api_key}"},
                timeout=HTTP_TIMEOUT_DEFAULT,
            )
            response.raise_for_status()
            payload = response.json()

        results: List[DecisionModelInfo] = []
        for entry in payload.get("data", []):
            model_id = entry.get("id")
            modality = (entry.get("architecture") or {}).get("modality") or ""
            if not model_id or not str(modality).endswith("decisions"):
                continue
            created = entry.get("created")
            results.append(DecisionModelInfo(
                id=str(model_id),
                vendor="openrouter",
                route="",
                context_limit=reported_token_limit(entry.get("context_length")),
                created_at=str(created) if created is not None else None,
            ))
        logger.info(f"OpenRouter: discovered {len(results)} decision models")
        return results

    @staticmethod
    def _parse_openrouter_embedding_dims(model_data: Dict[str, Any]):
        """Extract (native_dim, dim_options) from an OpenRouter embedding entry.

        The dedicated endpoint reports dimensions in a few shapes across models:
        a scalar ``output_dimensions`` / ``dimensions`` for fixed-size models,
        and a ``[min, max]`` (or explicit list) Matryoshka range for MRL models.
        Missing dims are fine — the set-time probe (#2326) proves the served
        size before use.
        """
        arch = model_data.get("architecture") or {}
        raw = (
            model_data.get("output_dimensions")
            or model_data.get("dimensions")
            or arch.get("output_dimensions")
            or arch.get("dimensions")
        )
        native_dim: Optional[int] = None
        dim_options: List[int] = []
        if isinstance(raw, (int, float)):
            native_dim = int(raw)
        elif isinstance(raw, dict):
            hi = raw.get("max") or raw.get("default")
            if hi is not None:
                native_dim = int(hi)
            dim_options = [int(v) for v in raw.values() if isinstance(v, (int, float))]
        elif isinstance(raw, (list, tuple)) and raw:
            nums = [int(v) for v in raw if isinstance(v, (int, float))]
            if nums:
                native_dim = max(nums)
                dim_options = sorted(set(nums))
        return native_dim, dim_options

    def _extract_tags(self, model_data: Dict[str, Any]) -> List[str]:
        """Extract tags from OpenRouter model data."""
        tags = []

        architecture = model_data.get("architecture", {})

        # Add modality tags
        for modality in architecture.get("input_modalities", []):
            if modality != "text":  # text is assumed
                tags.append(modality)

        # Add capability tags
        if "tools" in model_data.get("supported_parameters", []):
            tags.append("function-calling")

        # Add size/speed indicators from model ID
        model_id = model_data.get("id", "").lower()
        if "mini" in model_id or "small" in model_id:
            tags.append("fast")
        if "large" in model_id or "opus" in model_id:
            tags.append("powerful")

        return tags

    # ---- Provider metadata (SDK 0.6.0) -------------------------------------
    #
    # OpenRouterAdapter inherits from OpenAIAdapter, so substrate_type
    # / display_name / key_env_var must be re-overridden to avoid
    # reporting "gpt" / "OpenAI" / "OPENAI_API_KEY" for what is in
    # fact a meta-aggregator pointing at many vendors.

    def cost_per_1m_tokens(self) -> Optional[Dict[str, float]]:
        # Per-model pricing comes through ModelInfo from OpenRouter's
        # /models endpoint; the adapter-level rate is meaningless for
        # an aggregator.
        return None

    def substrate_type(self) -> Optional[str]:
        # OpenRouter routes to many substrates (claude, gpt, gemini,
        # llama). Substrate-aware paths read the per-model id (e.g.
        # ``anthropic/claude-3.5-sonnet``) rather than the route's
        # adapter substrate.
        return None

    def display_name(self) -> Optional[str]:
        return "OpenRouter"

    def key_env_var(self) -> Optional[str]:
        return "OPENROUTER_API_KEY"
