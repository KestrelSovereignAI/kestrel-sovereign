"""One live dispatch scope for a claimed sponsor operation, inherited by child tasks."""

from collections.abc import Awaitable, Callable, Iterator, Mapping
from contextlib import AbstractAsyncContextManager, asynccontextmanager, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import UTC, datetime
from hashlib import sha256
from typing import Literal

import asyncpg
from kestrel_sdk.spending import InferenceTariff, SpendingWindow, validate_micros
from pydantic import BaseModel, ConfigDict, Field, SecretStr, model_validator

from .sponsor_budget import SponsorBudget


class DispatchDenied(RuntimeError):
    """No current authority to make this provider or tool call."""


class ToolAllowance(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)
    feature: str = Field(min_length=1)
    tool: str = Field(min_length=1)
    micros: int = Field(ge=0)


class SponsorPolicy(BaseModel):
    """Verified limits for a sponsor-controlled OpenRouter account and reviewed tools."""

    model_config = ConfigDict(
        frozen=True, extra="forbid", hide_input_in_errors=True, strict=True
    )
    model: str = Field(pattern=r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
    # Contract must cover this complete routing prefix, including new variants.
    provider_slug: str = Field(
        pattern=r"^[a-z0-9][a-z0-9._-]*(/[a-z0-9][a-z0-9._-]*)*$"
    )
    credential: SecretStr = Field(min_length=16)
    # Independent upper bound from the provider contract, across all eligible
    # upstreams. Never substitute a caller's requested prompt size for this.
    provider_context_tokens: int = Field(gt=0)
    tariff: InferenceTariff
    tools: tuple[ToolAllowance, ...] = ()
    region: Literal["global", "us"] = "global"

    @property
    def base_url(self) -> str:
        if self.region == "us":
            return "https://us.openrouter.ai/api/v1"
        return "https://openrouter.ai/api/v1"

    def allowance(self, registration: object) -> ToolAllowance | None:
        return next(
            (rule for rule in self.tools if registration == [rule.feature, rule.tool]),
            None,
        )

    @model_validator(mode="after")
    def check_limits(self):
        if self.tariff.context_tokens < self.provider_context_tokens:
            raise ValueError("Tariff must cover the provider's full context")
        if (
            self.model == "openrouter/auto"
            or not self.credential.get_secret_value().strip()
        ):
            raise ValueError("Require a concrete model and sponsor credential")
        if len({(rule.feature, rule.tool) for rule in self.tools}) != len(self.tools):
            raise ValueError("Duplicate sponsored tool")
        for rule in self.tools:
            validate_micros(rule.micros)
        return self


@dataclass(frozen=True, slots=True)
class DispatchAuthority:
    pool: asyncpg.Pool
    budget: SponsorBudget
    window: SpendingWindow
    operation: bytes
    binding: bytes
    expires_at: datetime
    revalidate: Callable[[asyncpg.Connection], Awaitable[bool]]
    checkout: Callable[[], AbstractAsyncContextManager[asyncpg.Connection]] | None = (
        None
    )

    @asynccontextmanager
    async def transaction(self):
        # A channel worker already holds a session advisory lock. Never wait
        # for another pool slot while a second worker could own the last one.
        source = self.checkout() if self.checkout is not None else self.pool.acquire()
        committed = False
        async with source as conn:
            if conn.is_in_transaction():
                raise DispatchDenied("Dispatch requires a top-level commit")
            async with conn.transaction(isolation="read_committed"):
                yield conn
            committed = True
        # A host's checkout manager may have suppressed a denial or SQL error.
        if not committed:
            raise DispatchDenied("Sponsor debit did not commit")

    @property
    def reference(self) -> str:
        """Opaque, stable statement key. No participant or conversation identifiers."""
        campaign = sha256(self.budget.campaign.encode()).digest()
        return sha256(b"sponsor-model-v2:" + campaign + self.operation).hexdigest()


class SponsoredDispatch:
    def __init__(self, authority: DispatchAuthority, policy: SponsorPolicy):
        self.authority = authority
        self.policy = policy
        self.closed = False

    def require_live(self, deadline: datetime) -> None:
        if self.closed or datetime.now(UTC) >= deadline:
            raise DispatchDenied("Sponsor turn closed or expired")

    async def authorize(self, amount: int) -> datetime:
        a = self.authority
        if self.closed:
            raise DispatchDenied("Sponsor turn closed")
        async with a.transaction() as conn:
            if self.closed or not await a.revalidate(conn):
                raise DispatchDenied("Sponsor authorization unavailable")
            deadline = await a.budget.authorize_dispatch(
                conn,
                a.window,
                a.operation,
                a.binding,
                amount,
                expires_at=a.expires_at,
            )
            if deadline is None:
                raise DispatchDenied("Sponsor authorization unavailable")
        # An inherited context can outlive the parent while waiting for SQL.
        self.require_live(deadline)
        return deadline

    async def tool(self, registration: object) -> None:
        rule = self.policy.allowance(registration)
        if rule is None:
            raise DispatchDenied("Tool has no approved spending bound")
        await self.authorize(rule.micros)


_active: ContextVar[SponsoredDispatch | None] = ContextVar(
    "sponsored_dispatch", default=None
)


def current_dispatch() -> SponsoredDispatch | None:
    return _active.get()


def require_sponsor_adapter(
    adapter: object,
    model: str | None = None,
    *,
    route: Mapping[str, object] | None = None,
    force_local_only: bool | None = None,
) -> None:
    """All adapter leaves, including explicit-model and streaming attempts."""
    dispatch = current_dispatch()
    if dispatch is None:
        return
    from ..llm.openrouter_adapter import OpenRouterAdapter
    from ..llm.sponsor_transport import SponsorTransport

    if force_local_only or (route and (route.get("is_local") or route.get("local"))):
        raise DispatchDenied("A local route cannot dispatch to OpenRouter")
    if dispatch.closed or type(adapter) is not OpenRouterAdapter:
        raise DispatchDenied("Provider has no sponsor dispatch policy")
    if route is not None:
        transport = SponsorTransport(dispatch)
        if base_url := route.get("base_url"):
            transport.require_endpoint(str(base_url))
        client = route.get("client")
        if dispatch.policy.region == "us":
            actual_base = (
                getattr(client, "base_url", None)
                if client is not None
                else base_url or adapter.base_url
            )
            transport.require_endpoint(str(actual_base))
    if model is not None and model != dispatch.policy.model:
        raise DispatchDenied("Unapproved sponsor model")


def sponsor_routes(routes: list[dict]) -> list[dict]:
    """Filter before choosing a model route. Keep the final transport guard."""
    if current_dispatch() is None:
        return routes
    eligible = []
    for route in routes:
        try:
            require_sponsor_adapter(route.get("adapter"), route=route)
        except DispatchDenied:
            continue
        eligible.append(route)
    return eligible


@contextmanager
def sponsored_dispatch(
    authority: DispatchAuthority, policy: SponsorPolicy
) -> Iterator[None]:
    if current_dispatch() is not None:
        raise DispatchDenied("Nested sponsor authorities")
    dispatch = SponsoredDispatch(authority, policy)
    token = _active.set(dispatch)
    try:
        yield
    finally:
        dispatch.closed = True
        _active.reset(token)
