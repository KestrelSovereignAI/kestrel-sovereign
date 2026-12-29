"""Provider-neutral orchestration for owner-scoped inference leases.

The SDK defines the wire contract.  This module owns provider discovery,
quote selection, crash-recoverable orchestration, and the hand-off to
``LLMService``.  Infrastructure packages remain responsible for all billable
provider mutations and durable provider state.

Terminal routing state is not permanent evidence of provider absence. Restore,
status, release and replacement acquisition recheck the original provider; new
cleanup debt can invalidate a terminal cache to RELEASING, never revive work or
credentials. Missing or unavailable original evidence must not authorize a
replacement provider or imply physical absence or financial closure.
"""

from __future__ import annotations

import asyncio
import inspect
import hashlib
import json
import logging
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from decimal import Decimal
from importlib import metadata as importlib_metadata
from typing import Any

from kestrel_sdk.llm import (
    INFERENCE_LEASE_PROVIDER_ENTRY_POINT_GROUP,
    InferenceInputModality,
    InferenceLease,
    InferenceLeaseConstraintError,
    InferenceLeaseNotFoundError,
    InferenceLeaseProvider,
    InferenceLeaseProviderUnavailableError,
    InferenceLeaseProvisioningError,
    InferenceLeaseQuote,
    InferenceLeaseRequest,
    InferenceLeaseState,
    InferenceModelStatement,
    InferenceModelStatementBasis,
    InferencePrivacy,
)

from kestrel_sovereign.execution_custody import (
    bind_execution_runtime,
    is_execution_control_error,
    require_execution_work,
)

logger = logging.getLogger(__name__)

PersistLeaseState = Callable[[Mapping[str, Any] | None], Awaitable[None]]


class InferenceLeaseProviderDiscoveryError(InferenceLeaseProviderUnavailableError):
    """Installed provider entry points are ambiguous or invalid."""


@dataclass(frozen=True)
class PreparedInferenceLeaseOffer:
    """One actor-bound original request and read-only provider offer."""

    request: InferenceLeaseRequest
    quote: InferenceLeaseQuote

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "request": self.request.to_public_dict(),
            "quote": self.quote.to_public_dict(),
            "offer_digest": self.digest,
        }

    @property
    def digest(self) -> str:
        contents = json.dumps(
            {"contract": "kestrel-inference-lease-offer-v1", "owner_id": self.request.owner_id,
             "request": self.request.to_public_dict(), "quote": self.quote.to_public_dict()},
            sort_keys=True, separators=(",", ":"), allow_nan=False,
        )
        return "sha256:" + hashlib.sha256(contents.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class PersistedModelStatement:
    """What a restored READY lease's provider had stated, kept for comparison.

    ``statement`` is ``None`` when the provider had stated nothing, or when the
    stored statement could not be rebuilt. It never admits anything: only the
    re-fetched READY lease's own statement does (rv-4698-1 item 6).
    """

    statement: InferenceModelStatement | None


@dataclass(frozen=True)
class InferenceLeaseRecord:
    """The non-secret state needed to resume one provider operation.

    ``restored_statement`` is set only on a record rebuilt from a persisted
    READY lease, until the provider's re-fetched lease is applied.
    """

    provider_name: str
    request: InferenceLeaseRequest
    quote: InferenceLeaseQuote
    lease: InferenceLease | None = None
    prepared_offer_digest: str | None = None
    restored_statement: PersistedModelStatement | None = None

    def to_persisted_dict(self) -> dict[str, Any]:
        """Return a credential-free record safe for agent metadata storage."""

        return {
            "schema_version": 1,
            "provider_name": self.provider_name,
            "request": self.request.to_public_dict(),
            "quote": self.quote.to_public_dict(),
            "lease": self.lease.to_public_dict() if self.lease else None,
            **({"prepared_offer_digest": self.prepared_offer_digest} if self.prepared_offer_digest else {}),
        }

    @classmethod
    def from_persisted_dict(
        cls,
        payload: Mapping[str, Any],
        *,
        owner_id: str,
    ) -> InferenceLeaseRecord:
        """Rebuild a record without ever persisting a route or credentials."""

        if payload.get("schema_version") != 1:
            raise InferenceLeaseProvisioningError(
                "unsupported persisted inference lease state"
            )
        provider_name = payload.get("provider_name")
        request_payload = payload.get("request")
        quote_payload = payload.get("quote")
        lease_payload = payload.get("lease")
        prepared_offer_digest = payload.get("prepared_offer_digest")
        if (
            not isinstance(provider_name, str)
            or not isinstance(request_payload, Mapping)
            or not isinstance(quote_payload, Mapping)
            or (lease_payload is not None and not isinstance(lease_payload, Mapping))
        ):
            raise InferenceLeaseProvisioningError(
                "persisted inference lease state is malformed"
            )

        try:
            request = _request_from_public_dict(request_payload, owner_id=owner_id)
            quote = _quote_from_public_dict(quote_payload)
            lease = (
                _lease_reference_from_public_dict(lease_payload, owner_id=owner_id)
                if lease_payload is not None
                else None
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise InferenceLeaseProvisioningError(
                "persisted inference lease state is malformed"
            ) from exc
        restored_statement = (
            _persisted_model_statement(lease_payload, lease)
            if lease is not None
            else None
        )

        if quote.provider_name != provider_name:
            raise InferenceLeaseProvisioningError(
                "persisted inference provider does not match its quote"
            )
        if prepared_offer_digest is not None and prepared_offer_digest != PreparedInferenceLeaseOffer(
            request, quote,
        ).digest:
            raise InferenceLeaseProvisioningError(
                "persisted prepared offer does not match its request and quote"
            )
        if lease is not None:
            lease.validate_for(request, quote)
        return cls(
            provider_name=provider_name,
            request=request,
            quote=quote,
            lease=lease,
            prepared_offer_digest=prepared_offer_digest,
            restored_statement=restored_statement,
        )


_PERSISTED_STATEMENT_KEYS = frozenset({"lease_id", "model", "input_modalities", "basis"})


def _persisted_model_statement(
    payload: Mapping[str, Any],
    reference: InferenceLease,
) -> PersistedModelStatement | None:
    """Rebuild what a persisted READY lease's provider had stated (#4698).

    ``None`` for a lease persisted in any other state: only a READY lease
    carries a statement. A statement is rebuilt only through the SDK's
    :class:`InferenceModelStatement` constructor and only when it is bound to
    the persisted lease's own ``lease_id`` and ``model``. One that cannot be
    rebuilt counts as absent and does not fail the restore (rv-4698-2 item 2);
    the log names the lease and never a stored value.
    """
    raw = payload.get("model_statement")
    if payload.get("state") != InferenceLeaseState.READY.value:
        if raw is not None:
            logger.warning(
                "Persisted model statement for inference lease %s is on a lease that "
                "was not ready; ignored", reference.lease_id,
            )
        return None
    if raw is None:
        return PersistedModelStatement(None)
    try:
        if not isinstance(raw, Mapping) or set(raw) != _PERSISTED_STATEMENT_KEYS:
            raise ValueError("persisted model statement has unexpected fields")
        if not isinstance(raw["input_modalities"], list):
            raise TypeError("persisted input_modalities must be a list")
        statement = InferenceModelStatement(
            lease_id=raw["lease_id"],
            model=raw["model"],
            input_modalities=tuple(InferenceInputModality(value) for value in raw["input_modalities"]),
            basis=InferenceModelStatementBasis(raw["basis"]),
        )
        if statement.lease_id != reference.lease_id or statement.model != reference.model:
            raise ValueError("persisted model statement is bound to another lease")
    except (TypeError, ValueError) as exc:
        logger.warning(
            "Persisted model statement for inference lease %s could not be rebuilt "
            "(%s); counted as absent", reference.lease_id, type(exc).__name__,
        )
        return PersistedModelStatement(None)
    return PersistedModelStatement(statement)


def _statement_difference(
    persisted: InferenceModelStatement | None,
    current: InferenceModelStatement | None,
) -> str | None:
    """How a re-fetched READY lease's statement differs from the persisted one."""
    if persisted == current:
        return None
    if persisted is None:
        return "added"
    if current is None:
        return "withdrawn"
    return "changed"


def _parse_timestamp(value: Any) -> datetime:
    if not isinstance(value, str):
        raise TypeError("timestamp must be an ISO-8601 string")
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError("timestamp must be timezone-aware")
    return parsed.astimezone(UTC)


def _request_from_public_dict(
    payload: Mapping[str, Any],
    *,
    owner_id: str,
) -> InferenceLeaseRequest:
    return InferenceLeaseRequest(
        request_id=payload["request_id"],
        owner_id=owner_id,
        model=payload["model"],
        runtime=payload["runtime"],
        max_hourly_cost_usd=Decimal(payload["max_hourly_cost_usd"]),
        max_total_cost_usd=Decimal(payload["max_total_cost_usd"]),
        privacy=InferencePrivacy(payload["privacy"]),
        capabilities=tuple(payload.get("capabilities") or ()),
        allowed_regions=tuple(payload.get("allowed_regions") or ()),
        expected_concurrency=payload["expected_concurrency"],
        expected_session_seconds=payload["expected_session_seconds"],
        idle_ttl_seconds=payload["idle_ttl_seconds"],
        ready_deadline_seconds=payload["ready_deadline_seconds"],
        requested_at=_parse_timestamp(payload["requested_at"]),
        metadata=payload.get("metadata") or {},
    )


def _quote_from_public_dict(payload: Mapping[str, Any]) -> InferenceLeaseQuote:
    return InferenceLeaseQuote(
        quote_id=payload["quote_id"],
        request_id=payload["request_id"],
        provider_name=payload["provider_name"],
        runtime=payload["runtime"],
        region=payload["region"],
        privacy=InferencePrivacy(payload["privacy"]),
        hourly_cost_usd=Decimal(payload["hourly_cost_usd"]),
        estimated_total_cost_usd=Decimal(payload["estimated_total_cost_usd"]),
        estimated_ready_seconds=payload["estimated_ready_seconds"],
        expires_at=_parse_timestamp(payload["expires_at"]),
        metadata=payload.get("metadata") or {},
    )


def _lease_reference_from_public_dict(
    payload: Mapping[str, Any],
    *,
    owner_id: str,
) -> InferenceLease:
    """Rebuild only non-ready leases; ready routes must be re-fetched."""

    state = InferenceLeaseState(payload["state"])
    if state is InferenceLeaseState.READY:
        # The public serializer intentionally omits the addressable route.  A
        # restart must ask the provider for fresh in-memory credentials before
        # activating anything.
        state = InferenceLeaseState.PENDING
    failure_payload = payload.get("failure")
    failure = None
    if failure_payload is not None:
        from kestrel_sdk.llm import InferenceLeaseFailure

        failure = InferenceLeaseFailure(
            code=failure_payload["code"],
            message=failure_payload["message"],
            retryable=failure_payload.get("retryable", False),
            metadata=failure_payload.get("metadata") or {},
        )
    if state is not InferenceLeaseState.FAILED:
        failure = None
    return InferenceLease(
        lease_id=payload["lease_id"],
        quote_id=payload["quote_id"],
        request_id=payload["request_id"],
        owner_id=owner_id,
        provider_name=payload["provider_name"],
        state=state,
        model=payload["model"],
        runtime=payload["runtime"],
        privacy=InferencePrivacy(payload["privacy"]),
        created_at=_parse_timestamp(payload["created_at"]),
        updated_at=_parse_timestamp(payload["updated_at"]),
        expires_at=_parse_timestamp(payload["expires_at"]),
        region=payload.get("region"),
        hourly_cost_usd=(
            Decimal(payload["hourly_cost_usd"])
            if payload.get("hourly_cost_usd") is not None
            else None
        ),
        estimated_total_cost_usd=(
            Decimal(payload["estimated_total_cost_usd"])
            if payload.get("estimated_total_cost_usd") is not None
            else None
        ),
        failure=failure,
        metadata=payload.get("metadata") or {},
    )


def _entry_points_for_group() -> Sequence[Any]:
    entry_points = importlib_metadata.entry_points()
    if hasattr(entry_points, "select"):
        return tuple(
            entry_points.select(group=INFERENCE_LEASE_PROVIDER_ENTRY_POINT_GROUP)
        )
    return tuple(entry_points.get(INFERENCE_LEASE_PROVIDER_ENTRY_POINT_GROUP, ()))


def discover_inference_lease_providers() -> dict[str, InferenceLeaseProvider]:
    """Discover a deterministic, validated provider map from entry points."""

    providers: dict[str, InferenceLeaseProvider] = {}
    claims: dict[str, list[str]] = {}
    loaded: list[tuple[str, str, InferenceLeaseProvider]] = []

    for entry_point in sorted(
        _entry_points_for_group(),
        key=lambda item: (item.name.lower(), str(item.value)),
    ):
        try:
            candidate = entry_point.load()
            if inspect.isclass(candidate):
                candidate = candidate()
        except Exception as exc:
            if is_execution_control_error(exc):
                raise
            raise InferenceLeaseProviderDiscoveryError(
                f"inference provider entry point {entry_point.name!r} could not load"
            ) from exc
        # The SDK owns conformance. ``InferenceLeaseProvider`` is
        # ``@runtime_checkable`` and contract 6 made ``touch`` a required
        # member, so a 0.34-era provider that lacks it - or declares it as
        # ``None`` - already fails this check. Re-testing individual members
        # here would duplicate an invariant that is not ours to define.
        if not isinstance(candidate, InferenceLeaseProvider):
            raise InferenceLeaseProviderDiscoveryError(
                f"inference provider entry point {entry_point.name!r} does not "
                "implement the SDK contract"
            )
        provider_name = candidate.provider_name.strip().lower()
        entry_name = entry_point.name.strip().lower()
        if provider_name != entry_name:
            raise InferenceLeaseProviderDiscoveryError(
                f"inference provider entry point {entry_name!r} reports a "
                "different provider name"
            )
        distribution = getattr(getattr(entry_point, "dist", None), "name", None)
        owner = str(distribution or entry_point.value)
        claims.setdefault(provider_name, []).append(owner)
        loaded.append((provider_name, owner, candidate))

    duplicates = {
        name: sorted(set(owners)) for name, owners in claims.items() if len(owners) > 1
    }
    if duplicates:
        details = "; ".join(
            f"{name}: {', '.join(owners)}"
            for name, owners in sorted(duplicates.items())
        )
        raise InferenceLeaseProviderDiscoveryError(
            f"duplicate inference provider entry points: {details}"
        )
    for provider_name, _owner, provider in loaded:
        providers[provider_name] = provider
    return providers


_ALLOWED_TRANSITIONS: dict[InferenceLeaseState, frozenset[InferenceLeaseState]] = {
    InferenceLeaseState.PENDING: frozenset(
        {
            InferenceLeaseState.PENDING,
            InferenceLeaseState.READY,
            InferenceLeaseState.FAILED,
            InferenceLeaseState.RELEASING,
            InferenceLeaseState.RELEASED,
            InferenceLeaseState.EXPIRED,
        }
    ),
    InferenceLeaseState.READY: frozenset(
        {
            InferenceLeaseState.READY,
            InferenceLeaseState.FAILED,
            InferenceLeaseState.RELEASING,
            InferenceLeaseState.RELEASED,
            InferenceLeaseState.EXPIRED,
        }
    ),
    InferenceLeaseState.RELEASING: frozenset(
        {
            InferenceLeaseState.RELEASING,
            InferenceLeaseState.RELEASED,
            InferenceLeaseState.EXPIRED,
            InferenceLeaseState.FAILED,
        }
    ),
    # Terminal routing state cannot certify permanent provider absence. A
    # provider may invalidate old cleanup evidence after reconciliation, but
    # must never revive terminal work or credentials.
    InferenceLeaseState.FAILED: frozenset(
        {InferenceLeaseState.FAILED, InferenceLeaseState.RELEASING}
    ),
    InferenceLeaseState.RELEASED: frozenset(
        {InferenceLeaseState.RELEASED, InferenceLeaseState.RELEASING}
    ),
    InferenceLeaseState.EXPIRED: frozenset(
        {InferenceLeaseState.EXPIRED, InferenceLeaseState.RELEASING}
    ),
}


class InferenceLeaseCoordinator:
    """Coordinate exactly one owner-scoped route for one ``LLMService``."""

    def __init__(
        self,
        *,
        llm_service: Any,
        owner_id: str,
        providers: Mapping[str, InferenceLeaseProvider] | None = None,
        persist_state: PersistLeaseState | None = None,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self._llm_service = llm_service
        self._owner_id = owner_id
        self._providers = dict(
            providers if providers is not None else discover_inference_lease_providers()
        )
        self._persist_state = persist_state
        self._clock = clock if clock is not None else lambda: datetime.now(UTC)
        self._record: InferenceLeaseRecord | None = None
        self._prepared_offer: PreparedInferenceLeaseOffer | None = None
        self._submitted_acquisition: InferenceLeaseRecord | None = None
        self._lock = asyncio.Lock()

    @property
    def current_record(self) -> InferenceLeaseRecord | None:
        return self._record

    async def _persist(self) -> None:
        if self._persist_state is None:
            raise InferenceLeaseProvisioningError(
                "durable inference lease storage is unavailable"
            )
        try:
            await self._persist_state(
                self._record.to_persisted_dict() if self._record else None
            )
        except InferenceLeaseProvisioningError:
            raise
        except Exception as exc:
            if is_execution_control_error(exc):
                raise
            raise InferenceLeaseProvisioningError(
                "durable inference lease state could not be saved"
            ) from exc

    def _provider(self, name: str) -> InferenceLeaseProvider:
        provider = self._providers.get(name)
        if provider is None:
            raise InferenceLeaseProviderUnavailableError(
                f"inference provider {name!r} is not installed"
            )
        return provider

    @staticmethod
    def _validate_transition(
        previous: InferenceLease | None,
        current: InferenceLease,
    ) -> None:
        if previous is None:
            return
        if current.lease_id != previous.lease_id:
            raise InferenceLeaseConstraintError(
                "provider changed the inference lease identifier"
            )
        if current.state not in _ALLOWED_TRANSITIONS[previous.state]:
            raise InferenceLeaseConstraintError(
                f"invalid inference lease transition from {previous.state.value} "
                f"to {current.state.value}"
            )
        if current.updated_at < previous.updated_at:
            raise InferenceLeaseConstraintError(
                "provider returned stale inference lease state"
            )

    async def _apply_provider_lease(
        self,
        record: InferenceLeaseRecord,
        lease: InferenceLease,
    ) -> InferenceLease:
        lease.assert_owner(self._owner_id)
        lease.validate_for(record.request, record.quote)
        self._validate_transition(record.lease, lease)
        restored = record.restored_statement
        if restored is not None and lease.state is InferenceLeaseState.READY:
            # rv-4698-1 item 6, compared before the persisted record is
            # overwritten: the re-fetched lease's statement governs, and a
            # difference is recorded by kind only (rv-4698-2 item 2).
            current = lease.model_statement if type(lease) is InferenceLease else None
            kind = _statement_difference(restored.statement, current)
            if kind is not None:
                logger.warning(
                    "Inference lease %s model statement differs from the persisted one "
                    "(%s); the provider's current statement governs", lease.lease_id, kind,
                )
        self._record = replace(record, lease=lease, restored_statement=None)
        await self._persist()

        if lease.state is InferenceLeaseState.READY:
            await self._llm_service.activate_inference_lease(
                lease,
                capabilities=record.request.capabilities,
                touch_lease=self.touch,
            )
        elif lease.state in {
            InferenceLeaseState.FAILED,
            InferenceLeaseState.RELEASING,
            InferenceLeaseState.RELEASED,
            InferenceLeaseState.EXPIRED,
        }:
            await self._llm_service.deactivate_inference_lease(
                lease.lease_id,
                require_active=False,
            )
        return lease

    async def _refresh_provider_lease(
        self,
        record: InferenceLeaseRecord,
        *,
        failure_context: str,
    ) -> InferenceLease:
        """Recheck original provider evidence without authorizing new work.

        Work entry points retain their admission checks; exact-owned release
        may reconcile cleanup without acquiring a replacement work admission.
        Missing provider evidence is an error, never proof of absence.
        """
        previous = record.lease
        if previous is None:
            raise InferenceLeaseNotFoundError("inference lease has no provider identity")
        provider = self._provider(record.provider_name)
        try:
            lease = await provider.status(self._owner_id, previous.lease_id)
        except Exception as exc:
            if is_execution_control_error(exc):
                raise
            raise InferenceLeaseProvisioningError(
                f"inference provider {record.provider_name!r} could not {failure_context}"
            ) from exc
        return await self._apply_provider_lease(record, lease)

    async def restore(self, payload: Mapping[str, Any] | None) -> InferenceLease | None:
        """Resume an interrupted acquire or reconcile a persisted lease."""

        if payload is None:
            return None
        with bind_execution_runtime(self._llm_service):
            return await self._restore_under_runtime(payload)

    async def _restore_under_runtime(self, payload: Mapping[str, Any]) -> InferenceLease | None:
        async with self._lock:
            require_execution_work()
            record = InferenceLeaseRecord.from_persisted_dict(
                payload,
                owner_id=self._owner_id,
            )
            self._record = record
            if record.lease is not None:
                return await self._refresh_provider_lease(
                    record,
                    failure_context="reconcile persisted state",
                )
            # Every durable pending record may have reached its provider,
            # even if the original plugin cannot be loaded during this boot.
            self._submitted_acquisition = record
            provider = self._provider(record.provider_name)
            try:
                require_execution_work()
                # The original durable intent may have reached the provider.
                # After expiry only its reconciliation capability may act.
                lease = await self._dispatch_acquisition(provider, record)
            except Exception as exc:
                if is_execution_control_error(exc):
                    raise
                raise InferenceLeaseProvisioningError(
                    f"inference provider {record.provider_name!r} could not "
                    "reconcile persisted state"
                ) from exc
            return await self._apply_provider_lease(record, lease)

    async def _quote_provider(
        self,
        provider: InferenceLeaseProvider,
        request: InferenceLeaseRequest,
    ) -> InferenceLeaseQuote | None:
        try:
            if not provider.is_available():
                return None
            if not any(
                capability.satisfies(request) for capability in provider.capabilities()
            ):
                return None
            require_execution_work(self._llm_service)
            quote = await provider.quote(request)
            quote.validate_for(request, now=self._clock())
            if quote.provider_name != provider.provider_name.strip().lower():
                raise InferenceLeaseConstraintError(
                    "quote provider does not match selected provider"
                )
            return quote
        except (InferenceLeaseConstraintError, InferenceLeaseProviderUnavailableError) as exc:
            if is_execution_control_error(exc):
                raise
            return None
        # Third-party provider adapters may raise arbitrary client-library
        # exceptions. A bad quote is isolated so another provider can win.
        except Exception as exc:  # noqa: BLE001
            if is_execution_control_error(exc):
                raise
            logger.warning(
                "Inference provider %s could not produce a valid quote (%s)",
                provider.provider_name,
                type(exc).__name__,
            )
            return None

    async def acquire(self, request: InferenceLeaseRequest) -> InferenceLease:
        """Select the cheapest valid quote, then acquire exactly that provider."""

        request_owner = request.owner_id
        if request_owner != self._owner_id:
            raise InferenceLeaseConstraintError(
                "inference request owner does not match this agent"
            )
        with bind_execution_runtime(self._llm_service):
            return await self._acquire_under_runtime(request)

    async def prepare_offer(self, request: InferenceLeaseRequest) -> PreparedInferenceLeaseOffer:
        """Select one read-only quote without starting or durably staging a lease."""
        if request.owner_id != self._owner_id:
            raise InferenceLeaseConstraintError("inference request owner does not match this agent")
        with bind_execution_runtime(self._llm_service):
            async with self._lock:
                require_execution_work()
                record = self._record
                if (record is not None and record.lease is None
                        and self._submitted_acquisition is not record
                        and record.quote.expires_at <= self._clock()):
                    # No provider call was admitted in this lifetime. Retire
                    # the original stale plan only after storage acknowledges it.
                    cleared = False
                    self._record = None
                    try:
                        await self._persist()
                        cleared = True
                    finally:
                        if not cleared:
                            self._record = record
                    self._prepared_offer = None
                if self._record is not None and (
                    self._record.lease is None or not self._record.lease.is_terminal
                ):
                    raise InferenceLeaseProvisioningError("an inference lease is already active or pending")
                quote = await self._choose_offer(request)
                offer = PreparedInferenceLeaseOffer(request=request, quote=quote)
                self._prepared_offer = offer
                return offer

    async def acquire_prepared(self, request_id: str, offer_digest: str) -> InferenceLease:
        """Acquire a current offer or reconcile its exact original submission."""
        with bind_execution_runtime(self._llm_service):
            async with self._lock:
                require_execution_work()
                offer = self._prepared_offer
                pending = self._record
                if (pending is not None and pending.lease is None
                        and pending.request.request_id == request_id
                        and pending.prepared_offer_digest == offer_digest):
                    # Startup may have loaded or failed to reconcile this
                    # original attempt before any new offer can exist.
                    offer = PreparedInferenceLeaseOffer(pending.request, pending.quote)
                if offer is None or offer.request.request_id != request_id or offer.digest != offer_digest:
                    raise InferenceLeaseConstraintError("prepared inference offer does not match the approval")
                lease = await self._acquire_locked(offer.request, offer=offer)
                self._prepared_offer = None
                return lease

    async def is_current_prepared_offer(self, offer: PreparedInferenceLeaseOffer) -> bool:
        """Confirm the original offer still exists without extending its lifetime."""
        with bind_execution_runtime(self._llm_service):
            async with self._lock:
                require_execution_work()
                record = self._record
                return (
                    self._prepared_offer is offer and offer.quote.expires_at > self._clock()
                    and (record is None or (record.lease is not None and record.lease.is_terminal))
                )

    async def _choose_offer(self, request: InferenceLeaseRequest) -> InferenceLeaseQuote:
        from kestrel_sovereign._async_ownership import gather_owned
        quotes = await gather_owned(self._quote_provider(provider, request) for _name, provider in sorted(self._providers.items()))
        valid_quotes = [quote for quote in quotes if quote is not None]
        if not valid_quotes:
            raise InferenceLeaseProviderUnavailableError(
                "no inference provider satisfies the requested privacy, "
                "capability, region, readiness, and cost constraints"
            )
        return min(
            valid_quotes,
            key=lambda item: (
                item.estimated_total_cost_usd,
                item.estimated_ready_seconds,
                item.hourly_cost_usd,
                item.provider_name,
            ),
        )

    async def _acquire_under_runtime(self, request: InferenceLeaseRequest) -> InferenceLease:
        async with self._lock:
            return await self._acquire_locked(request)

    async def _dispatch_acquisition(
        self, provider: InferenceLeaseProvider, record: InferenceLeaseRecord,
    ) -> InferenceLease:
        now = self._clock()
        if record.quote.expires_at <= now and self._submitted_acquisition is record:
            reconcile = getattr(provider, "reconcile_expired_acquisition", None)
            if not callable(reconcile):
                raise InferenceLeaseProvisioningError(
                    "provider does not support reconciliation of this expired acquisition"
                )
            return await reconcile(record.request, record.quote)
        record.quote.validate_for(record.request, now=now)
        self._submitted_acquisition = record
        return await provider.acquire(record.request, record.quote)

    async def _acquire_locked(
        self, request: InferenceLeaseRequest, *, offer: PreparedInferenceLeaseOffer | None = None,
    ) -> InferenceLease:
        require_execution_work()
        if self._record is not None:
            previous = self._record
            if previous.lease is None:
                # requested_at is assigned by the host on every tool call;
                # every caller-controlled field and the exact consent lane
                # must still match the original pending operation.
                if (previous.request != replace(request, requested_at=previous.request.requested_at)
                        or previous.prepared_offer_digest != (offer.digest if offer is not None else None)):
                    raise InferenceLeaseProvisioningError(
                        "an inference acquisition is already in progress"
                    )
                provider = self._provider(previous.provider_name)
                # A refused prior persistence is not authorization to start
                # the pending acquisition. Confirm the same record again.
                if self._submitted_acquisition is not previous:
                    previous.quote.validate_for(previous.request, now=self._clock())
                await self._persist()
                try:
                    require_execution_work()
                    lease = await self._dispatch_acquisition(provider, previous)
                except Exception as exc:
                    if is_execution_control_error(exc):
                        raise
                    raise InferenceLeaseProvisioningError(
                        f"inference provider {previous.provider_name!r} could not "
                        "resume acquisition"
                    ) from exc
                return await self._apply_provider_lease(previous, lease)
            lease = previous.lease
            if lease.is_terminal:
                lease = await self._refresh_provider_lease(
                    previous,
                    failure_context="reconcile original lease before replacement",
                )
            if not lease.is_terminal:
                raise InferenceLeaseProvisioningError(
                    "release the current inference lease before acquiring another"
                )

        quote = offer.quote if offer is not None else await self._choose_offer(request)
        quote.validate_for(request, now=self._clock())
        record = InferenceLeaseRecord(
            provider_name=quote.provider_name,
            request=request,
            quote=quote,
            prepared_offer_digest=offer.digest if offer is not None else None,
        )
        # Persist the idempotency request and selected quote before the
        # first billable mutation.  A crash can then resume acquire with
        # the exact same request identifier.
        if offer is None:
            # A different acquisition invalidates any outstanding read-only
            # offer rather than reusing a stale preflight after release.
            self._prepared_offer = None
        self._record = record
        await self._persist()
        provider = self._provider(quote.provider_name)
        try:
            require_execution_work()
            lease = await self._dispatch_acquisition(provider, record)
        except Exception as exc:
            if is_execution_control_error(exc):
                raise
            raise InferenceLeaseProvisioningError(
                f"inference provider {quote.provider_name!r} could not acquire "
                "capacity; retry with the same request_id"
            ) from exc
        return await self._apply_provider_lease(record, lease)

    def _record_for_lease(self, lease_id: str) -> InferenceLeaseRecord:
        record = self._record
        if record is None or record.lease is None or record.lease.lease_id != lease_id:
            raise InferenceLeaseNotFoundError(
                "inference lease was not found for this agent"
            )
        record.lease.assert_owner(self._owner_id)
        return record

    async def status(self, lease_id: str) -> InferenceLease:
        with bind_execution_runtime(self._llm_service):
            return await self._status_under_runtime(lease_id)

    async def _status_under_runtime(self, lease_id: str) -> InferenceLease:
        async with self._lock:
            require_execution_work()
            record = self._record_for_lease(lease_id)
            require_execution_work()
            return await self._refresh_provider_lease(
                record,
                failure_context="report lease status",
            )

    async def touch(self, lease_id: str) -> InferenceLease:
        """Renew a ready lease from real LLM traffic and persist the result.

        The coordinator lock serializes touch with status and release. A
        provider therefore cannot renew a lease after release has begun, while
        durable state is updated before the caller sends inference traffic.
        """

        with bind_execution_runtime(self._llm_service):
            async with self._lock:
                record = self._record_for_lease(lease_id)
                previous = record.lease
                assert previous is not None
                if previous.state is not InferenceLeaseState.READY:
                    raise InferenceLeaseProvisioningError(
                        "only a ready inference lease can be renewed"
                    )
                provider = self._provider(record.provider_name)
                require_execution_work(self._llm_service)
                try:
                    lease = await provider.touch(self._owner_id, lease_id)
                except Exception as exc:
                    if is_execution_control_error(exc):
                        raise
                    raise InferenceLeaseProvisioningError(
                        f"inference provider {record.provider_name!r} could not "
                        "renew the lease idle deadline"
                    ) from exc
                # A shortened expiry is accepted, deliberately. Nothing in the SDK
                # contract makes expires_at monotonic across touch, and a provider
                # that models its idle deadline as
                # min(now + idle_ttl, authorized_cap) legitimately returns a nearer
                # expiry on its first renewal. Shortening TIGHTENS the authorization
                # envelope; the direction that threatens it - extension - is already
                # rejected by validate_for's absolute ceiling in
                # _apply_provider_lease. Rejecting the safe direction here also
                # discarded the safer value, leaving the coordinator advertising an
                # expiry the provider no longer honours while every subsequent call
                # on that route failed, with no way for the agent to take a turn and
                # release it. status has no equivalent guard, so this also keeps the
                # two reconciliation paths agreeing on what is legal.
                return await self._apply_provider_lease(record, lease)

    async def release(self, lease_id: str) -> InferenceLease:
        """Remove routing, drain calls, then request idempotent provider release."""

        async with self._lock:
            record = self._record_for_lease(lease_id)
            assert record.lease is not None
            current = record.lease
            if current.is_terminal:
                current = await self._refresh_provider_lease(
                    record,
                    failure_context="reconcile original cleanup state",
                )
            if current.state in {
                InferenceLeaseState.RELEASED,
                InferenceLeaseState.EXPIRED,
            }:
                return current

            await self._llm_service.deactivate_inference_lease(
                lease_id,
                require_active=False,
            )
            releasing = replace(
                current,
                state=InferenceLeaseState.RELEASING,
                route=None,
                failure=None,
                updated_at=datetime.now(UTC),
            )
            releasing_record = replace(record, lease=releasing)
            self._record = releasing_record
            await self._persist()
            provider = self._provider(record.provider_name)
            try:
                lease = await provider.release(self._owner_id, lease_id)
            except Exception as exc:
                if is_execution_control_error(exc):
                    raise
                raise InferenceLeaseProvisioningError(
                    f"inference provider {record.provider_name!r} could not release "
                    "capacity; retry release with the same lease_id"
                ) from exc
            return await self._apply_provider_lease(releasing_record, lease)


__all__ = [
    "InferenceLeaseCoordinator",
    "InferenceLeaseProviderDiscoveryError",
    "InferenceLeaseRecord",
    "discover_inference_lease_providers",
]
